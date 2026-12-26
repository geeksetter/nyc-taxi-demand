"""Independent checks of immutable inputs, chronology and reported test results.

Uses csv/datetime and scalar enumeration rather than the pandas/NumPy
implementation in test_hypotheses.py. Does not claim to test future ML/API code.
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from collections import defaultdict
from itertools import product
import csv
import hashlib
import json
import math
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def mean(values):
    return math.fsum(values)/len(values)


def run():
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    files=[{'file':'data/raw/'+name,**item} for name,item in manifest['raw'].items()]+manifest['parts']
    for item in files:
        assert hashlib.sha256((ROOT/item['file']).read_bytes()).hexdigest()==item['sha256'],item['file']
    raw=read(ROOT/'data/raw/city_hourly.csv')
    parts=[read(ROOT/item['file']) for item in manifest['parts']]
    assert [len(x) for x in parts]==[2621,437,437,437,436]
    combined=[row for part in parts for row in part]
    for a,b in zip(combined,raw):
        assert a['hour']==b['hour']
        for col in a:
            if col!='hour': assert math.isclose(float(a[col]),float(b[col]),rel_tol=0,abs_tol=1e-10),(a['hour'],col)
    assert len({row['hour'] for row in raw})==4368
    assert all(a['hour']<b['hour'] for a,b in zip(combined,combined[1:]))
    initial=[row for row in parts[0] if row['hour']!='2024-03-10 02:00:00']
    assert len(initial)==2620
    assert sum(int(float(row['trips'])) for row in initial)==11756168
    observations={}
    groups=defaultdict(lambda:defaultdict(list))
    for row in initial:
        dt=datetime.fromisoformat(row['hour']); y=float(row['trips'])
        utc=dt.replace(tzinfo=ZoneInfo('America/New_York')).astimezone(timezone.utc)
        observations[utc]=(dt,y)
        week=(dt-timedelta(days=dt.weekday())).date()
        if week>datetime(2024,4,8).date(): continue
        if dt.weekday()<5 and 17<=dt.hour<=19: groups[week]['evening'].append(y)
        if dt.weekday()<5 and 2<=dt.hour<=4: groups[week]['night'].append(y)
        if 0<=dt.hour<=3: groups[week]['weekend' if dt.weekday()>=5 else 'weekday'].append(y)
    utc_sorted=sorted(observations)
    assert all(b-a==timedelta(hours=1) for a,b in zip(utc_sorted,utc_sorted[1:]))
    differences=[[],[],[]]
    for g in groups.values():
        differences[0].append(mean(g['evening'])-mean(g['night']))
        differences[1].append(mean(g['weekend'])-mean(g['weekday']))
    errors=defaultdict(lambda:[[],[]]); count=0
    for utc,(dt,y) in observations.items():
        if not datetime(2024,1,8)<=dt<datetime(2024,4,15): continue
        week=(dt-timedelta(days=dt.weekday())).date()
        for i,lag in enumerate([24,168]):
            errors[week][i].append(abs(y-observations[utc-timedelta(hours=lag)][1]))
        count+=1
    assert count==2351
    differences[2]=[mean(a)-mean(b) for a,b in errors.values()]
    tests=json.loads((ROOT/'reports/hypothesis_tests.json').read_text())['tests']
    pvalues=[]
    for delta,item in zip(differences,tests):
        assert len(delta)==item['n_weeks']
        observed=abs(math.fsum(delta))
        exceed=sum(abs(math.fsum(sign*x for sign,x in zip(signs,delta)))>=observed-1e-8 for signs in product([-1,1],repeat=len(delta)))
        p=exceed/(2**len(delta)); pvalues.append(p)
        assert math.isclose(p,item['p_raw'],abs_tol=1e-12)
        assert math.isclose(mean(delta),item['effect'],abs_tol=1e-8)
    order=sorted(range(3),key=lambda i:pvalues[i]); previous=0.
    for rank,i in enumerate(order):
        previous=max(previous,min(1.,(3-rank)*pvalues[i]))
        assert math.isclose(previous,tests[i]['p_holm'],abs_tol=1e-12)
    blob=subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:data/raw/city_hourly.csv'])
    assert hashlib.sha256(blob).hexdigest()==manifest['raw']['city_hourly.csv']['sha256']
    print('PASS: raw hashes; exact row partition; chronological order; DST exclusion; real-hour continuity; target total; independent weekly effects; exact p-values; Holm correction; Git raw bytes.')


if __name__=='__main__':
    run()
