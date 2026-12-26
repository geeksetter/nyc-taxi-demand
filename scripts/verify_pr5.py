"""Проверки API, повтора, блокировки и транзакции на отдельной базе."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import argparse
import json
import platform
import resource
import sys
import unittest
from urllib.parse import urlencode
from urllib.request import urlopen

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from src.api import create_app
from src.registry import switch
from src.service import ROOT,active_version,connect,future_model,history,ingest,load_model,sha,snapshot


def counts(path):
    with closing(connect(path)) as c:
        return {t:c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
                for t in ('batches','actual','replay','forecasts','kpis','alerts','runs')}


class API(unittest.TestCase):
    def setUp(self):
        self.api=TestClient(create_app(DB,REG))
        with closing(connect(DB)) as c:
            self.latest=snapshot(c)
        self.hour=self.latest['forecast'][0]['hour']

    def test_ready(self):
        r=self.api.get('/health')
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['last_batch']['filename'],'batch_04.csv')

    def test_metrics_history(self):
        r=self.api.get('/metrics')
        self.assertEqual(r.status_code,200)
        self.assertEqual(len(r.json()['batches']),4)
        self.assertEqual(len(r.json()['zones']),20)
        self.assertAlmostEqual(sum(x['share'] for x in r.json()['zones']),100)

    def test_city_prediction_matches_batch(self):
        r=self.api.get('/predict',params={'hour':self.hour,'zone':0,'horizon':1})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['prediction'],self.latest['forecast'][0]['prediction'])
        self.assertEqual(r.json()['version'],'v1')

    def test_zonal_prediction_uses_seasonal(self):
        r=self.api.get('/predict',params={'hour':self.hour,'zone':self.latest['zones'][0]['id'],'horizon':1})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['method'],'lag_168')

    def test_query_validation(self):
        for params in ({'hour':'2024-07-01T04:00:00','zone':0},
                       {'hour':self.hour,'horizon':25},{'hour':self.hour,'zone':-1},
                       {'hour':'2024-07-01T04:03:00Z'}):
            self.assertEqual(self.api.get('/predict',params=params).status_code,422)

    def test_missing_forecast(self):
        self.assertEqual(self.api.get('/predict',params={'hour':'2024-01-01T05:00:00Z'}).status_code,404)

    def test_cutoff(self):
        first=self.latest['batches'][0]['last_utc']
        r=self.api.get('/metrics',params={'before':first})
        self.assertEqual(len(r.json()['batches']),1)
        self.assertEqual(r.json()['latest']['metrics']['matured_live_h1_n'],0)


def run(db,reg,url):
    global DB,REG
    DB,REG=db,reg
    test_suite=unittest.defaultTestLoader.loadTestsFromTestCase(API)
    result=unittest.TextTestRunner(verbosity=2).run(test_suite)
    assert result.wasSuccessful()
    original=counts(db)
    b1=ROOT/'data/incoming/batch_01.csv'
    b2=ROOT/'data/incoming/batch_02.csv'
    corrupt=ROOT/'reports/pr4/batch_01_corrupt.csv'
    with TemporaryDirectory() as folder:
        probe=Path(folder)/'probe.sqlite'
        first=ingest(b1,probe,reg)
        assert first['status']=='ok'
        before=counts(probe)
        duplicate=ingest(b1,probe,reg)
        assert duplicate['status']=='duplicate'
        assert counts(probe)==dict(before,runs=before['runs']+1)
        # Повреждённую первую порцию подаём до её нормальной версии.
        rejected_db=Path(folder)/'reject.sqlite'
        reject=ingest(corrupt,rejected_db,reg)
        assert reject['status']=='rejected'
        invalid=counts(rejected_db)
        assert (invalid['actual'],invalid['batches'],invalid['forecasts'],invalid['runs'])==(2620,0,0,1)
        failed=ingest(b2,probe,reg,fail_before_commit=True)
        assert failed['status']=='error'
        assert counts(probe)==dict(before,runs=before['runs']+2)
        r=TestClient(create_app(probe,reg)).get('/health').json()
        assert r['last_batch']['filename']=='batch_01.csv'
        pq=Path(folder)/'batch_01.parquet'
        pd.read_csv(b1).to_parquet(pq,index=False)
        parquet_db=Path(folder)/'parquet.sqlite'
        parquet=ingest(pq,parquet_db,reg)
        assert parquet['status']=='ok'
        with closing(connect(parquet_db)) as c:
            stored=c.execute('SELECT id,raw FROM batches').fetchone()
            assert stored['raw']==pq.read_bytes() and stored['id']==sha(stored['raw'])
        with closing(connect(probe)) as x, closing(connect(parquet_db)) as y:
            assert x.execute('SELECT hour,prediction FROM replay ORDER BY hour').fetchall()==y.execute(
                'SELECT hour,prediction FROM replay ORDER BY hour').fetchall()
        # На одинаковом наборе признаков предсказания совпадают с ПР 4.
    with closing(connect(db)) as c:
        s=snapshot(c)
        actual=pd.read_sql_query('SELECT r.hour,r.prediction,a.trips FROM replay r JOIN actual a USING(hour) ORDER BY r.hour',c)
        expected=pd.read_csv(ROOT/'reports/pr4/batch_predictions.csv')
        assert len(actual)==len(expected)==1747
        assert pd.to_datetime(actual.hour,utc=True).equals(pd.to_datetime(expected.hour_utc,utc=True))
        np.testing.assert_allclose(actual.prediction,expected.E049,rtol=0,atol=1e-8)
        matched=c.execute('SELECT f.prediction,r.prediction FROM forecasts f JOIN replay r USING(hour) '
                          'WHERE f.horizon=1 AND f.zone=0').fetchall()
        assert len(matched)==3
        assert max(abs(r[0]-r[1]) for r in matched)<1e-8
        ma=[b['metrics']['batch_mae'] for b in s['batches']]
        np.testing.assert_allclose(ma,[m['scores']['mae'] for m in json.loads(
            (ROOT/'reports/pr4/evaluation.json').read_text())['batches']],rtol=0,atol=1e-8)
        past=history(c,171)
    assert original['actual']==4367 and original['forecasts']==2016
    timing={}
    if url:
        query=url+'/predict?'+urlencode({'hour':s['forecast'][0]['hour'],'zone':0,'horizon':1})
        with urlopen(query,timeout=5) as u:
            expected_answer=json.load(u)
        ms=[]
        for _ in range(100):
            start=perf_counter()
            with urlopen(query,timeout=5) as u:
                assert json.load(u)==expected_answer
            ms.append((perf_counter()-start)*1000)
        timing=dict(n=len(ms),median=float(np.median(ms)),p95=float(np.quantile(ms,.95)),maximum=max(ms))
    stages=[active_version(reg)]
    projection={}
    if stages==['v1']:
        api=TestClient(create_app(db,reg))
        switch(reg,'promote')
        stages.append(api.get('/health').json()['active_model'])
        assert api.get('/predict',params={'hour':s['forecast'][0]['hour']}).json()['version']=='v1'
        projection['v2']=future_model(past,load_model(reg,active_version(reg))[0])[0][2]
        switch(reg,'rollback')
        stages.append(api.get('/health').json()['active_model'])
        projection['v1_after_rollback']=future_model(past,load_model(reg,active_version(reg))[0])[0][2]
        assert projection['v1_after_rollback']==s['forecast'][0]['prediction']
        assert abs(projection['v2']-projection['v1_after_rollback'])>1e-6
        assert stages==['v1','v2','v1'] and counts(db)==original
    summary=dict(api_tests=result.testsRun,counts=original,duplicate=duplicate,reject=reject,rollback_test=failed,
                 parquet=parquet,projection=projection,
                 transition=stages,batches=s['batches'],latest_zones=s['zones'],latest_forecast=s['forecast'],
                 api_ms=timing,machine=dict(system=platform.system(),arch=platform.machine(),
                                            python=platform.python_version(),
                                            tests_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--db', type=Path,required=True)
    p.add_argument('--registry',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--url')
    a=p.parse_args()
    out=run(a.db,a.registry,a.url)
    a.output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(out['counts'],out['api_ms'],out['transition'])
