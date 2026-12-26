"""SQLite, пакетная обработка, прогнозы и мониторинг для ПР 5."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from time import perf_counter
from datetime import UTC, datetime
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from threadpoolctl import threadpool_limits

from src.features import WEATHER, clean, prepare_frame, utc_frame
from src.quality_pr4 import report, verify_causality

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'config/pr5.json').read_text())
PR4 = json.loads((ROOT/'reports/pr4/evaluation.json').read_text())
LIMIT = PR4['holdout']['E049']['mae'] * CFG['mae_limit_multiplier']
TOP = PR4['top']
INIT = ROOT/'data/initial/initial.csv'
SCHEMA = """
CREATE TABLE IF NOT EXISTS batches(
  id TEXT PRIMARY KEY, filename TEXT NOT NULL, raw BLOB NOT NULL,
  first_utc TEXT NOT NULL UNIQUE, last_utc TEXT NOT NULL UNIQUE,
  n INTEGER NOT NULL, version TEXT NOT NULL, quality TEXT NOT NULL, seconds REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS actual(
  hour TEXT PRIMARY KEY, batch_id TEXT REFERENCES batches(id),
  trips INTEGER NOT NULL, temp REAL, precip REAL, wind REAL, snow REAL
);
CREATE TABLE IF NOT EXISTS replay(
  hour TEXT PRIMARY KEY REFERENCES actual(hour), batch_id TEXT NOT NULL REFERENCES batches(id),
  origin TEXT NOT NULL, version TEXT NOT NULL, prediction REAL NOT NULL, seasonal REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS forecasts(
  batch_id TEXT NOT NULL REFERENCES batches(id), hour TEXT NOT NULL, origin TEXT NOT NULL,
  zone INTEGER NOT NULL, horizon INTEGER NOT NULL, version TEXT NOT NULL, method TEXT NOT NULL,
  prediction REAL NOT NULL, PRIMARY KEY(batch_id,hour,zone)
);
CREATE INDEX IF NOT EXISTS forecast_hour ON forecasts(hour,zone,horizon);
CREATE TABLE IF NOT EXISTS kpis(
  batch_id TEXT NOT NULL REFERENCES batches(id), key TEXT NOT NULL, value REAL, unit TEXT NOT NULL,
  PRIMARY KEY(batch_id,key)
);
CREATE TABLE IF NOT EXISTS runs(
  seq INTEGER PRIMARY KEY, started TEXT NOT NULL, filename TEXT NOT NULL,
  batch_id TEXT, status TEXT NOT NULL, rows INTEGER NOT NULL, seconds REAL NOT NULL, message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts(
  batch_id TEXT NOT NULL REFERENCES batches(id), code TEXT NOT NULL, detail TEXT NOT NULL,
  PRIMARY KEY(batch_id,code)
);
"""


def stamp(t):
    return pd.Timestamp(t).isoformat()


def dump(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def connect(path, write=False):
    conn = sqlite3.connect(path if write else Path(path).resolve().as_uri()+'?mode=ro', uri=not write, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys=ON')
    return conn


def init(path):
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    with connect(path, True) as c:
        c.execute('PRAGMA journal_mode=WAL')
        c.executescript(SCHEMA)
        if not c.execute('SELECT 1 FROM actual LIMIT 1').fetchone():
            c.executemany('INSERT INTO actual VALUES (?,?,?,?,?,?,?)', actual_rows(pd.read_csv(INIT), None))


def actual_rows(raw, batch_id):
    d = utc_frame(raw)
    for row in d[['hour','trips',*WEATHER]].itertuples(index=False,name=None):
        yield (stamp(row[0]), batch_id, int(row[1]),
               *(None if pd.isna(x) else float(x) for x in row[2:]))


def history(conn, limit=None):
    sql = 'SELECT hour,trips,temp,precip,wind,snow FROM actual ORDER BY hour DESC'
    if limit:
        sql += ' LIMIT '+str(int(limit))
    d = pd.read_sql_query(sql,conn).iloc[::-1].reset_index(drop=True)
    d['hour'] = pd.to_datetime(d.hour, utc=True)
    return d


@lru_cache(maxsize=1)
def zone_data():
    z = pd.read_parquet(ROOT/'data/raw/hourly_zone.parquet', columns=['hour','PULocationID','trips'])
    z['hour'] = pd.to_datetime(z.hour)
    lookup = pd.read_csv(ROOT/'data/raw/taxi_zone_lookup.csv')
    top = pd.read_csv(ROOT/'reports/top_zones_initial.csv').head(20)
    return z, lookup.LocationID, dict(zip(top.PULocationID.astype(int),top.Zone))


@lru_cache(maxsize=1)
def psi_reference():
    return pd.read_csv(ROOT/'reports/pr3/train_features.csv',usecols=TOP)


def psi(reference, incoming):
    q = np.unique(np.quantile(reference,np.linspace(0,1,11)))
    edges = np.r_[-np.inf,q[1:-1],np.inf]
    a,b=[np.histogram(x,bins=edges)[0]+.5 for x in (reference,incoming)]
    a,b=a/a.sum(),b/b.sum()
    return float(np.sum((b-a)*np.log(b/a)))


def active_version(registry):
    path=Path(registry)/'current.json'
    return json.loads(path.read_text())['version'] if path.exists() else 'v1'


def model_files(registry, version):
    if version=='v1':
        folder = ROOT/'models'
    elif version=='v2':
        folder = Path(registry)
    else:
        raise ValueError('Неизвестная версия')
    return folder/f'model_{version}.joblib', folder/f'model_{version}.json'


def load_model(registry,version):
    model, metadata=model_files(registry,version)
    meta=json.loads(metadata.read_text())
    if sha(model.read_bytes())!=meta['model_sha256']:
        raise ValueError('SHA-256 модели не совпал')
    return joblib.load(model), meta


def future_model(past, model):
    # Рекурсия без фактов после origin. Погода фиксируется на последнем известном часе.
    d=clean(past.tail(171))
    y=d.trips.astype(float).tolist()
    last=d.iloc[-1]
    hours=pd.date_range(last.hour_utc+pd.Timedelta(hours=1), periods=CFG['forecast_hours'], freq='h')
    local=hours.tz_convert('America/New_York')
    days=local.tz_localize(None).normalize()
    calendar=USFederalHolidayCalendar().holidays(days.min(),days.max())
    answer=[]
    with threadpool_limits(1):
        for i,t in enumerate(local):
            row=dict(hour_of_day=t.hour,dow=t.dayofweek,is_holiday=int(days[i] in calendar),
                     weather_imputed=int(last.weather_imputed_now) if i==0 else 0,
                     lag_1=y[-1],lag_24=y[-24],lag_168=y[-168],
                     roll_mean_24=np.mean(y[-24:]),roll_std_24=np.std(y[-24:],ddof=1))
            row.update({f'{key}_lag_1':last[key] for key in WEATHER})
            pred=float(model.predict(pd.DataFrame([row]))[0])
            y.append(pred)
            answer.append((stamp(hours[i]),i+1,pred))
    return answer


def future_zones(origin, zones, top, targets):
    out=[]
    for hour,horizon,_ in targets:
        previous=pd.Timestamp(hour)-pd.Timedelta(hours=168)
        assert previous<=origin
        local=previous.tz_convert('America/New_York').tz_localize(None)
        values=zones.loc[zones.hour.eq(local)&zones.PULocationID.isin(top)].set_index('PULocationID').trips
        if not zones.hour.eq(local).any():
            raise ValueError('Нет зональной истории на '+str(local))
        for zone in top:
            out.append((hour,zone,horizon,float(values.get(zone,0))))
    return out


def mae(y,yhat):
    return float(np.mean(np.abs(np.asarray(y)-np.asarray(yhat))))


def metrics_rows(c, bid, frame, raw, futures, quality, elapsed):
    a=c.execute('SELECT AVG(ABS(r.prediction-a.trips)), COUNT(*) FROM replay r JOIN actual a USING(hour) '
                'WHERE r.hour IN (SELECT hour FROM replay ORDER BY hour DESC LIMIT 168)').fetchone()
    previous=c.execute('SELECT COUNT(*), AVG(ABS(f.prediction-a.trips)) FROM forecasts f JOIN actual a USING(hour) '
                       'WHERE f.zone=0 AND f.horizon=1 AND f.batch_id<>?',(bid,)).fetchone()
    y,p=frame.trips,frame.prediction
    values = {
        'fact24':(float(c.execute('SELECT SUM(trips) FROM (SELECT trips FROM actual ORDER BY hour DESC LIMIT 24)').fetchone()[0]),'поездок'),
        'forecast24':(sum(v for _,_,v in futures),'поездок'),
        'weekly_replay_mae':(a[0] if a[1]==168 else None,'поездок/ч'),
        'acceptance':(100.,'%'),
        'hours':(len(frame),'ч'),
        'raw_missing_pct':(float(raw[['hour','trips',*WEATHER]].isna().to_numpy().mean()*100),'%'),
        'batch_mae':(mae(y,p),'поездок/ч'),
        'batch_rmse':(float(np.sqrt(np.mean((y-p)**2))),'поездок/ч'),
        'batch_wape':(float(100*abs(y-p).sum()/y.sum()) if y.sum() else None,'%'),
        'batch_bias':(float((p-y).mean()),'поездок/ч'),
        'baseline_mae':(mae(y,frame.lag_168),'поездок/ч'),
        'matured_live_h1_n':(previous[0],'ч'),
        'matured_live_h1_mae':(previous[1],'поездок/ч'),
        'elapsed_seconds':(elapsed,'с'),
    }
    values.update({f'psi_{key}':(psi(psi_reference()[key],frame[key]),'') for key in TOP})
    for key,(value,unit) in values.items():
        c.execute('INSERT INTO kpis VALUES (?,?,?,?)',(bid,key,value,unit))
    return values


def monitoring(c,bid,v,issues):
    alerts={}
    for key in TOP:
        if v[f'psi_{key}'][0]>CFG['psi_limit']:
            alerts[f'PSI_{key}']=f'PSI {key} = {v[f"psi_{key}"][0]:.3f}; проверить источник'
    if v['batch_mae'][0]>LIMIT or v['batch_mae'][0]>=v['baseline_mae'][0]:
        alerts['BATCH_MAE']='MAE порции выше допуска или не лучше недельного ориентира'
    if issues:
        alerts['DQ_WARN']=f'Предупреждения входного контроля: {len(issues)}'
    weekly=pd.read_sql_query('SELECT r.hour, ABS(r.prediction-a.trips) AS err,r.version '
                             'FROM replay r JOIN actual a USING(hour) ORDER BY r.hour',c)
    end=len(weekly)//168
    if end>=2:
        windows=[weekly.iloc[(i-1)*168:i*168] for i in range(1,end+1)]
        for left,right in zip(windows,windows[1:]):
            if left.version.nunique()==right.version.nunique()==1 and left.version.iloc[0]==right.version.iloc[0] and left.err.mean()>LIMIT and right.err.mean()>LIMIT:
                alerts['RETRAIN']=f'Два недельных окна выше {LIMIT:.1f}: {left.err.mean():.1f} и {right.err.mean():.1f}. Подготовить кандидата.'
    if v['elapsed_seconds'][0] > 60:
        alerts['WORKER_TIME']='Обработка заняла больше 60 с'
    c.executemany('INSERT INTO alerts VALUES (?,?,?)', [(bid,k,s) for k,s in alerts.items()])
    return alerts


def ingest(path, db, registry, fail_before_commit=False):
    start=perf_counter()
    at=datetime.now(UTC).isoformat()
    file=Path(path)
    raw_bytes=file.read_bytes()
    bid=sha(raw_bytes)
    init(db)
    c=connect(db,True)
    n=0
    try:
        c.execute('BEGIN IMMEDIATE')
        if c.execute('SELECT id FROM batches WHERE id=?',(bid,)).fetchone():
            status,message='duplicate','Такой SHA-256 уже принят'
        else:
            if file.suffix.lower() not in ('.csv','.parquet'):
                raise ValueError('Поддерживаются CSV и Parquet')
            raw=(pd.read_csv if file.suffix.lower()=='.csv' else pd.read_parquet)(BytesIO(raw_bytes))
            n=len(raw)
            if n>CFG['max_hourly_upload_rows']:
                raise ValueError('Порция больше 10 000 строк')
            past=history(c,171)
            zones,ids,top=zone_data()
            checked=report(raw,past,zones,ids)
            if any(item['severity']=='block' for item in checked):
                status,message='rejected',dump(checked)
            else:
                version=active_version(registry)
                model,meta=load_model(registry,version)
                frame=prepare_frame(raw,past)
                if len(frame)!=len(utc_frame(raw)):
                    raise ValueError('D-10: не для всех часов построены признаки')
                real=utc_frame(raw).sort_values('hour').reset_index(drop=True)
                verify_causality(past,real,frame,model,prepare_frame,meta['feature_columns'])
                with threadpool_limits(1):
                    frame['prediction']=model.predict(frame)
                first,origin=frame.hour_utc.iloc[[0,-1]]
                c.execute('INSERT INTO batches VALUES (?,?,?,?,?,?,?,?,?)',
                          (bid,file.name,raw_bytes,stamp(first),stamp(origin),len(frame),version,dump(checked),0))
                c.executemany('INSERT INTO actual VALUES (?,?,?,?,?,?,?)',actual_rows(raw,bid))
                c.executemany('INSERT INTO replay VALUES (?,?,?,?,?,?)',
                              [(stamp(t),bid,stamp(t-pd.Timedelta(hours=1)),version,float(y),float(base))
                               for t,y,base in zip(frame.hour_utc,frame.prediction,frame.lag_168)])
                future=future_model(history(c,171), model)
                city=[(h,0,k,y,version,'gradient_boosting') for h,k,y in future]
                zonal=[(h,z,k,y,'seasonal-v1','lag_168') for h,z,k,y in future_zones(origin,zones,top,future)]
                c.executemany('INSERT INTO forecasts VALUES (?,?,?,?,?,?,?,?)',
                              [(bid,h,stamp(origin),z,k,v,m,y) for h,z,k,y,v,m in city+zonal])
                for z, value in zone_priority(c,bid).items():
                    c.execute('INSERT INTO kpis VALUES (?,?,?,?)',(bid,f'zone_share_{z}',value['share'],'%'))
                elapsed=perf_counter()-start
                values=metrics_rows(c,bid,frame,raw,future,checked,elapsed)
                alerts=monitoring(c,bid,values,checked)
                c.execute('UPDATE batches SET seconds=? WHERE id=?',(perf_counter()-start,bid))
                if fail_before_commit:
                    raise RuntimeError('Тестовый сбой перед фиксацией')
                status,message='ok',dump(alerts)
        c.execute('INSERT INTO runs(started,filename,batch_id,status,rows,seconds,message) VALUES (?,?,?,?,?,?,?)',
                  (at,file.name,bid,status,n,perf_counter()-start,message))
        c.commit()
    except Exception as error:
        c.rollback()
        status,message='error',str(error)
        c.execute('INSERT INTO runs(started,filename,batch_id,status,rows,seconds,message) VALUES (?,?,?,?,?,?,?)',
                  (at,file.name,bid,status,n,perf_counter()-start,message))
        c.commit()
    finally:
        c.close()
    return dict(status=status,batch_id=bid,rows=n,seconds=perf_counter()-start,message=message)


def zone_priority(c,bid):
    top=zone_data()[2]
    rows=c.execute('SELECT zone,SUM(prediction) AS v FROM forecasts WHERE batch_id=? AND zone>0 '
                   'GROUP BY zone ORDER BY v DESC,zone',(bid,)).fetchall()
    total=sum(r['v'] for r in rows)
    return {r['zone']:dict(name=top.get(r['zone'],str(r['zone'])),forecast=r['v'],
                          share=100*r['v']/total if total else None) for r in rows}


def snapshot(c, cutoff=None):
    sql='SELECT id,filename,first_utc,last_utc,n,version,seconds,quality FROM batches '
    args=()
    if cutoff is not None:
        sql+='WHERE last_utc<=? '
        args=(cutoff,)
    entries=[dict(x) for x in c.execute(sql+'ORDER BY last_utc',args)]
    for b in entries:
        b['metrics']={x['key']:x['value'] for x in c.execute('SELECT * FROM kpis WHERE batch_id=?',(b['id'],))}
        b['alerts']={x['code']:x['detail'] for x in c.execute('SELECT * FROM alerts WHERE batch_id=?',(b['id'],))}
    if not entries:
        return dict(batches=[], latest=None, forecast=[], zones=[], limit=LIMIT, psi_limit=CFG['psi_limit'])
    bid=entries[-1]['id']
    city=[dict(row) for row in c.execute('SELECT hour,horizon,prediction FROM forecasts WHERE batch_id=? AND zone=0 ORDER BY hour',(bid,))]
    return dict(batches=entries, latest=entries[-1], forecast=city,
                zones=[dict(id=k,**v) for k,v in zone_priority(c,bid).items()], limit=LIMIT, psi_limit=CFG['psi_limit'])
