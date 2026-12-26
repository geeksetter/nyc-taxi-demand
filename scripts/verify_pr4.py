"""Независимый пересчёт метрик и контроль состава частей."""
import csv
import json
from hashlib import sha256
from collections import Counter
from datetime import datetime, timedelta
from math import isclose, sqrt
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root/'reports/pr4'
result = json.loads((out/'evaluation.json').read_text())


def read(file):
    with open(file, newline='', encoding='utf-8') as fp:
        return list(csv.DictReader(fp))


def compare(rows, column, ref):
    obs = [float(r['actual']) for r in rows]
    e = [float(r[column])-y for r,y in zip(rows,obs)]
    m = [sum(abs(v) for v in e)/len(e),sqrt(sum(v*v for v in e)/len(e)),
         100*sum(abs(v) for v in e)/sum(obs),sum(e)/len(e)]
    for key,v in zip(('mae','rmse','wape','bias'),m):
        assert isclose(ref[key], v, rel_tol=1e-12, abs_tol=1e-11), (key, ref[key], v)


test = read(out/'holdout_predictions.csv')
future = read(out/'batch_predictions.csv')
assert len(test)==524 and len(future)==1747
time = [datetime.fromisoformat(r['hour_utc']) for r in test+future]
assert all(b-a==timedelta(hours=1) for a,b in zip(time,time[1:]))
assert Counter(r['batch'] for r in future)==dict(batch_01=437,batch_02=437,batch_03=437,batch_04=436)
for key, ref in result['holdout'].items():
    compare(test,key,ref)
for b in result['batches']:
    subset = [r for r in future if r['batch']==b['batch']]
    compare(subset,'E049',b['scores'])
    compare(subset,'E001',b['baseline'])
    assert not b['issues']
for i, w in enumerate(result['weekly']):
    subset = future[i*168:i*168+168]
    assert subset[0]['hour']==w['start'] and subset[-1]['hour']==w['end']
    mae = sum(abs(float(r['E049'])-float(r['actual'])) for r in subset)/168
    assert isclose(mae,w['mae'],rel_tol=1e-13)
for relative, key in [('models/model_v1.joblib','model_sha256'),('data/initial/initial.csv','source_sha256'),
                      ('config/pr4_protocol.json','protocol_sha256')]:
    assert sha256((root/relative).read_bytes()).hexdigest()==result[key]
assert all(result['gates'].values()) and result['consecutive_alert']
print('Сверены 524 тестовых часа, 1 747 часов порций, 10 окон, метрики и SHA-256.')
