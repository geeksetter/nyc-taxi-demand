"""Подготовка порций и EDA только на исходных 60 % городского ряда."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys

# Дополнительные библиотеки используются только в текущей среде автора.
if os.environ.get('TIMO_EXTRA_LIBS'):
    sys.path.insert(0, os.environ['TIMO_EXTRA_LIBS'])
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DST_HOUR = pd.Timestamp('2024-03-10 02:00:00')
SEED = 42

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main(source=None):
    for folder in ['data/raw','data/initial','data/incoming','reports/figures']:
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    if source:
        source=Path(source)
        files={
            'results/city_hourly_dataset.csv':'city_hourly.csv',
            'data/hourly_zone.parquet':'hourly_zone.parquet',
            'data/weather.json':'weather.json',
            'data/taxi_zone_lookup.csv':'taxi_zone_lookup.csv',
        }
        for src,dst in files.items():
            target=ROOT/'data/raw'/dst
            if target.exists() and sha(target)!=sha(source/src):
                raise RuntimeError('Исходный файл уже существует с другой контрольной суммой')
            if not target.exists():
                shutil.copy2(source/src,target)
    raw=ROOT/'data/raw/city_hourly.csv'
    previous_manifest=ROOT/'data/manifest.json'
    if previous_manifest.exists():
        prior=json.loads(previous_manifest.read_text(encoding='utf-8'))
        for name,item in prior['raw'].items():
            if sha(ROOT/'data/raw'/name)!=item['sha256']:
                raise RuntimeError(f'Неизменяемый вход изменён: {name}')
    d=pd.read_csv(raw,parse_dates=['hour']).sort_values('hour').reset_index(drop=True)
    assert len(d)==4368 and not d.hour.duplicated().any()
    cut=round(len(d)*0.60)
    blocks=[('initial.csv',d.iloc[:cut],ROOT/'data/initial')]
    for i,ix in enumerate(np.array_split(np.arange(cut,len(d)),4),1):
        blocks.append((f'batch_{i:02d}.csv',d.iloc[ix],ROOT/'data/incoming'))
    manifest=[]
    for name,frame,folder in blocks:
        path=folder/name
        frame.to_csv(path,index=False,date_format='%Y-%m-%d %H:%M:%S')
        manifest.append({'file':str(path.relative_to(ROOT)),'rows':len(frame),'start':str(frame.hour.min()),'end':str(frame.hour.max()),'share_percent':len(frame)/len(d)*100,'sha256':sha(path)})
    a=d.iloc[:cut].copy()
    q={
        'nulls':a.isna().sum().to_dict(),'duplicate_rows':int(a.duplicated().sum()),
        'duplicate_hours':int(a.hour.duplicated().sum()),
        'negative_trips':int((a.trips<0).sum()),
        'noninteger_trips':int((a.trips%1!=0).sum()),
        'zero_trips':int((a.trips==0).sum()),
        'negative_weather':int(((a[['precip','wind','snow']]<0).any(axis=1)).sum()),
        'synthetic_hours':int(a.hour.eq(DST_HOUR).sum()),
    }
    # Результаты EDA относятся только к реально существовавшим локальным часам.
    e=a.loc[a.hour.ne(DST_HOUR)].copy()
    e['hour_utc']=e.hour.dt.tz_localize('America/New_York',nonexistent='raise',ambiguous='raise').dt.tz_convert('UTC')
    q['real_utc_missing_hours']=len(pd.date_range(e.hour_utc.min(),e.hour_utc.max(),freq='h').difference(pd.DatetimeIndex(e.hour_utc)))
    target=e.trips
    stat=target.describe(percentiles=[.05,.25,.5,.75,.95]).to_dict()
    q1,q3=target.quantile([.25,.75]); lo=q1-1.5*(q3-q1); hi=q3+1.5*(q3-q1)
    q['iqr_bounds']=[lo,hi]; q['iqr_flags']=int(((target<lo)|(target>hi)).sum())
    q['missing_corr']={}
    cal=pd.DataFrame({
        'hour_of_day':e.hour.dt.hour,'dow':e.hour.dt.dayofweek,'month':e.hour.dt.month,
        'day':e.hour.dt.day,'week':e.hour.dt.isocalendar().week.astype(int),
        'is_weekend':(e.hour.dt.dayofweek>=5).astype(int),
        'is_holiday':e.hour.dt.normalize().isin(pd.to_datetime(['2024-01-01','2024-01-15','2024-02-19','2024-05-27','2024-06-19'])).astype(int),
    })
    q['calendar_mismatches']={c:int((e[c]!=cal[c]).sum()) for c in cal}
    e['is_rain']=(e.precip>.5).astype(int)
    weekday=e.loc[e.is_weekend.eq(0)].groupby('hour_of_day').trips.mean()
    weekend=e.loc[e.is_weekend.eq(1)].groupby('hour_of_day').trips.mean()
    profiles=pd.DataFrame({'weekday':weekday,'weekend':weekend})
    profiles.to_csv(ROOT/'reports/daily_profile.csv')
    night=e.hour_of_day.between(0,3)
    rain=e.loc[e.is_rain.eq(1),'trips']; dry=e.loc[e.is_rain.eq(0),'trips']
    strata=[]
    for _,g in e.groupby(['month','dow','hour_of_day']):
        wet=g.loc[g.is_rain.eq(1),'trips']; no=g.loc[g.is_rain.eq(0),'trips']
        if len(wet) and len(no):
            strata.append((len(wet),wet.mean(),no.mean()))
    weights=np.array([x[0] for x in strata]); adjusted_rain=float(np.average([x[1] for x in strata],weights=weights)); adjusted_dry=float(np.average([x[2] for x in strata],weights=weights))
    hypotheses={
        'weekday_peak_hour':int(weekday.idxmax()),'weekday_peak_mean':float(weekday.max()),
        'weekday_low_hour':int(weekday.idxmin()),'weekday_low_mean':float(weekday.min()),
        'peak_low_ratio':float(weekday.max()/weekday.min()),
        'night_weekday_mean':float(e.loc[night & e.is_weekend.eq(0),'trips'].mean()),
        'night_weekend_mean':float(e.loc[night & e.is_weekend.eq(1),'trips'].mean()),
        'night_weekday_n':int((night & e.is_weekend.eq(0)).sum()),
        'night_weekend_n':int((night & e.is_weekend.eq(1)).sum()),
        'corr_lag_1':float(target.corr(target.shift(1))),
        'corr_lag_24':float(target.corr(target.shift(24))),
        'corr_lag_168':float(target.corr(target.shift(168))),
        'lag_168_pairs':int(target.shift(168).notna().sum()),
        'corr_temp':float(target.corr(e.temp)),'corr_precip':float(target.corr(e.precip)),
        'rain_n':len(rain),'dry_n':len(dry),'rain_mean':float(rain.mean()),'dry_mean':float(dry.mean()),
        'rain_adjusted':adjusted_rain,'dry_adjusted':adjusted_dry,'rain_common_strata':len(strata),
        'rain_matched_n':int(weights.sum()),
        'holiday_n':int(e.is_holiday.sum()),'holiday_mean':float(e.loc[e.is_holiday.eq(1),'trips'].mean()),
        'nonholiday_mean':float(e.loc[e.is_holiday.eq(0),'trips'].mean()),
    }
    corr=e[['trips','temp','precip','wind','snow','is_weekend','is_holiday']].corr()
    corr.to_csv(ROOT/'reports/correlations.csv')
    z=pd.read_parquet(ROOT/'data/raw/hourly_zone.parquet')
    z0=z.loc[z.hour<=a.hour.max()].copy()
    lookup=pd.read_csv(ROOT/'data/raw/taxi_zone_lookup.csv')
    top=z0.groupby('PULocationID').trips.sum().sort_values(ascending=False).head(20)
    top_table=top.rename('trips').reset_index().merge(lookup,left_on='PULocationID',right_on='LocationID',validate='one_to_one')
    top_table.to_csv(ROOT/'reports/top_zones_initial.csv',index=False)
    totals=z.groupby('hour').trips.sum().rename('trips_source')
    joined=e.merge(totals,on='hour',validate='one_to_one')
    q['source_trip_mismatches']=int((joined.trips!=joined.trips_source).sum())
    q['zone_nulls']=int(z0.isna().sum().sum()); q['zone_duplicate_keys']=int(z0.duplicated(['hour','PULocationID']).sum())
    q['unknown_zone_ids']=int((~z0.PULocationID.isin(lookup.LocationID)).sum())
    q['negative_average_fare']=int((z0.fare<0).sum()); q['negative_average_distance']=int((z0.dist<0).sum())
    hypotheses['top20_share']=float(top.sum()/z0.trips.sum()*100)
    columns=[]
    for c in d.columns:
        columns.append({'name':c,'dtype':str(d[c].dtype),'unique_initial':int(a[c].nunique()),'min':str(a[c].min()),'max':str(a[c].max())})
    summary={
        'rows':len(d),'initial_rows':len(a),'eda_rows':len(e),'initial_end':str(a.hour.max()),
        'actual_sum_full':int(z.trips.sum()),'csv_sum_full':int(d.trips.sum()),
        'synthetic_trip_count':int(a.loc[a.hour.eq(DST_HOUR),'trips'].sum()),
        'initial_actual_trips':int(target.sum()),'zone_initial_rows':len(z0),
        'stats':stat,'quality':q,'hypotheses':hypotheses,'batches':manifest,'columns':columns,
        'source_hashes':{p.name:sha(p) for p in (ROOT/'data/raw').iterdir()},
        'source':'Почасовые агрегаты NYC TLC и погода Open-Meteo из учебного проекта taxi_demand',
        'seed':SEED,'eda_excludes':'Искусственный локальный час 2024-03-10 02:00:00',
    }
    (ROOT/'reports/eda_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    raw_meta={
        'city_hourly.csv':{'rows':len(d),'columns':len(d.columns),'source':'Курсовая работа: results/city_hourly_dataset.csv'},
        'hourly_zone.parquet':{'rows':len(z),'columns':len(z.columns),'source':'Курсовая работа: data/hourly_zone.parquet; агрегация NYC TLC'},
        'weather.json':{'rows':len(json.loads((ROOT/'data/raw/weather.json').read_text())['hourly']['time']),'source':'Курсовая работа: data/weather.json; Open-Meteo'},
        'taxi_zone_lookup.csv':{'rows':len(lookup),'source':'Курсовая работа: data/taxi_zone_lookup.csv; NYC TLC'},
    }
    for name,item in raw_meta.items(): item['sha256']=summary['source_hashes'][name]
    (ROOT/'data/manifest.json').write_text(json.dumps({'raw':raw_meta,'parts':manifest,'split':'chronological 60 percent plus four parts','source':summary['source']},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Готово: {len(a)} исходных строк; четыре порции; EDA {len(e)} реальных часов. Подробности: reports/eda_summary.json')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--source',help='Каталог исходного набора taxi_demand')
    main(parser.parse_args().source)
