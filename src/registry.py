"""Обучение кандидата и управляемая смена версии."""
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from scripts.train_pr3 import estimator
from src.features import make_pipeline, prepare_frame
from src.service import CFG,LIMIT,active_version,connect,dump,history,load_model,mae,sha


def write_atomic(path,value):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(mode='w',dir=path.parent,encoding='utf-8',delete=False) as fp:
        fp.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
        name=fp.name
    Path(name).replace(path)


def summarize(y,p):
    e=abs(np.asarray(y)-np.asarray(p))
    return dict(mae=float(e.mean()), wape=float(100*e.sum()/np.sum(y)),
                worst_week=float(max(np.mean(e[i:i+168]) for i in range(0,len(e)-167,168))))


def train(db, registry):
    registry=Path(registry)
    registry.mkdir(exist_ok=True,parents=True)
    with connect(db) as c:
        if not c.execute("SELECT 1 FROM alerts WHERE code='RETRAIN'").fetchone():
            raise ValueError('Нет сигнала для переобучения')
        all_data=history(c)
        batches=[dict(b) for b in c.execute('SELECT id, filename, version, first_utc,last_utc FROM batches ORDER BY last_utc')]
    expected=CFG['candidate_training_cutoff']
    train_raw=all_data.loc[all_data.hour<=pd.Timestamp(expected)].reset_index(drop=True)
    valid_raw=all_data.loc[all_data.hour>pd.Timestamp(expected)].reset_index(drop=True)
    if len(batches)!=4 or len(valid_raw)!=436 or train_raw.hour.iloc[-1]!=pd.Timestamp(expected):
        raise ValueError('Для сравнения требуется полный архивный прогон из четырёх порций')
    if (batches[-1]['filename']!='batch_04.csv'
        or pd.Timestamp(batches[-1]['first_utc'])!=valid_raw.hour.iloc[0]
        or pd.Timestamp(batches[-1]['last_utc'])!=valid_raw.hour.iloc[-1]):
        raise ValueError('Проверка должна совпадать с полной четвёртой порцией')
    x=prepare_frame(train_raw)
    v=prepare_frame(valid_raw,train_raw.tail(171))
    current=active_version(registry)
    if current!='v1':
        raise ValueError('Этот эксперимент сравнивает кандидата с v1')
    old,meta=load_model(registry,current)
    params=json.loads(meta['chosen']['params'])
    candidate=make_pipeline(estimator('boosting',params),'full')
    with threadpool_limits(1):
        candidate.fit(x,x.trips)
        y1,y2=old.predict(v),candidate.predict(v)
    baseline=mae(v.trips,v.lag_168)
    c1,c2=summarize(v.trips,y1),summarize(v.trips,y2)
    gain=100*(1-c2['mae']/c1['mae'])
    baseline_gain=100*(1-c2['mae']/baseline)
    ok=(gain>=CFG['candidate_min_gain_pct'] and c2['mae']<=LIMIT
        and baseline_gain>=CFG['candidate_min_seasonal_gain_pct']
        and c2['wape']<=c1['wape']+CFG['candidate_max_wape_increase_pp']
        and c2['worst_week']<=c1['worst_week']*(1+CFG['candidate_max_worst_week_increase_pct']/100))
    model_path=registry/'model_v2.joblib'
    if model_path.exists() or (registry/'model_v2.json').exists():
        raise ValueError('Версия v2 уже записана; для повторного эксперимента задайте отдельный registry')
    joblib.dump(candidate,model_path,compress=3)
    result=dict(version='v2',parent=current,origin_cutoff=expected,train_raw=len(train_raw),train_rows=len(x),
                train_start=train_raw.hour.iloc[0].isoformat(),train_end=train_raw.hour.iloc[-1].isoformat(),
                valid_rows=len(v),valid_start=v.hour_utc.iloc[0].isoformat(),valid_end=v.hour_utc.iloc[-1].isoformat(),
                training_sha256=sha(train_raw.to_csv(index=False).encode()),
                validation_sha256=batches[-1]['id'], source_batches=[b['id'] for b in batches],
                feature_columns=candidate.named_steps['prep'].get_feature_names_out().tolist(),
                model_sha256=sha(model_path.read_bytes()), params=params, scikit_learn=sklearn.__version__,
                quality_v1=c1,quality_v2=c2,seasonal_mae=baseline,gain_pct=gain,seasonal_gain_pct=baseline_gain,
                eligible=bool(ok))
    write_atomic(registry/'model_v2.json',result)
    pd.DataFrame(dict(hour=v.hour_utc,actual=v.trips,v1=y1,v2=y2,seasonal=v.lag_168)).to_csv(registry/'comparison.csv',index=False)
    return result


def switch(registry,mode):
    registry=Path(registry)
    current=active_version(registry)
    if mode=='promote':
        if current!='v1':
            raise ValueError('Для замены должна быть активна v1')
        _,meta=load_model(registry,'v2')
        if not meta['eligible']:
            raise ValueError('v2 не прошла правило замены')
        target='v2'
    elif mode=='rollback':
        if current!='v2':
            raise ValueError('Нет активной v2 для отката')
        load_model(registry,'v1')
        target='v1'
    else:
        raise ValueError('Неизвестный режим')
    record=dict(at=datetime.now(UTC).isoformat(),previous=current,version=target,action=mode)
    write_atomic(registry/'current.json',record)
    with (registry/'switches.jsonl').open('a',encoding='utf-8') as fp:
        fp.write(dump(record)+'\n')
    return record
