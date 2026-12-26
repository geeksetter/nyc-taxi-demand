"""Exploratory paired tests on complete calendar weeks of the initial data only.

Hourly observations are not treated as independent replicates. Exact sign-flip
tests use weekly paired differences, with Holm correction for three tests.
The symmetry and between-week independence assumptions remain limitations.
"""
from pathlib import Path
import json
import os
import sys

if os.environ.get('TIMO_EXTRA_LIBS'):
    sys.path.insert(0, os.environ['TIMO_EXTRA_LIBS'])
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def exact_signflip(values):
    values = np.asarray(values, dtype=float)
    assert 2 <= len(values) <= 20 and np.isfinite(values).all()
    patterns = np.arange(2 ** len(values), dtype=np.uint32)[:, None]
    signs = 2 * ((patterns >> np.arange(len(values))) & 1).astype(float) - 1
    permuted = signs @ values / len(values)
    observed = float(values.mean())
    p = float(np.mean(np.abs(permuted) >= abs(observed) - 1e-10))
    rng = np.random.default_rng(42)
    boot = rng.choice(values, (10000, len(values)), replace=True).mean(axis=1)
    return dict(n_weeks=len(values), effect=observed, p_raw=p,
                permutations=len(permuted), positive_weeks=int((values > 0).sum()),
                ci95=list(np.quantile(boot, [.025, .975]).astype(float)))


def main():
    d = pd.read_csv(ROOT / 'data/initial/initial.csv', parse_dates=['hour'])
    d = d.loc[d.hour.ne(pd.Timestamp('2024-03-10 02:00'))].copy()
    d['week_start'] = d.hour.dt.to_period('W-SUN').dt.start_time
    # Only weeks whose entire calendar interval precedes the source cutoff.
    w = d.loc[d.week_start + pd.Timedelta(days=7) <= d.hour.max()].copy()
    assert w.week_start.nunique() == 15
    w['dow'] = w.hour.dt.dayofweek
    w['hod'] = w.hour.dt.hour
    wd = w.loc[w.dow < 5]
    evening = wd.loc[wd.hod.between(17, 19)].groupby('week_start').trips.mean()
    night = wd.loc[wd.hod.between(2, 4)].groupby('week_start').trips.mean()
    h1 = exact_signflip(evening - night)
    h1.update(id='H1', group_a=float(evening.mean()), group_b=float(night.mean()),
              definition='Будни 17:00-19:00 против 02:00-04:00',
              unit='поездки/ч')

    wn = w.loc[w.hod.between(0, 3)]
    weekend = wn.loc[wn.dow >= 5].groupby('week_start').trips.mean()
    weekday = wn.loc[wn.dow < 5].groupby('week_start').trips.mean()
    h2 = exact_signflip(weekend - weekday)
    h2.update(id='H2', group_a=float(weekend.mean()), group_b=float(weekday.mean()),
              definition='Ночь 00:00-03:00 в выходные против будней',
              unit='поездки/ч')

    # Real-hour lags: local 02:00 at the DST transition is not an observation.
    d['utc'] = d.hour.dt.tz_localize('America/New_York').dt.tz_convert('UTC')
    s = d.set_index('utc').trips
    errors = pd.DataFrame({'hour': d.hour.to_numpy(),
        'e24': np.abs(s.to_numpy() - s.shift(24).to_numpy()),
        'e168': np.abs(s.to_numpy() - s.shift(168).to_numpy())})
    errors['week_start'] = errors.hour.dt.to_period('W-SUN').dt.start_time
    errors = errors.loc[errors.week_start.isin(w.week_start.unique())]
    # First week has no complete prior 168-hour context and is not compared.
    errors = errors.loc[errors.week_start >= pd.Timestamp('2024-01-08')]
    assert not errors[['e24', 'e168']].isna().any().any()
    weekly = errors.groupby('week_start')[['e24', 'e168']].mean()
    h3 = exact_signflip(weekly.e24 - weekly.e168)
    h3.update(id='H3', group_a=float(weekly.e24.mean()),
              group_b=float(weekly.e168.mean()),
              definition='Ошибка суточного сезонного ориентира минус недельного',
              unit='поездки/ч', evaluated_hours=len(errors))

    tests = [h1, h2, h3]
    order = np.argsort([h['p_raw'] for h in tests])
    adjusted = 0.
    for rank, index in enumerate(order):
        adjusted = max(adjusted, (len(tests) - rank) * tests[index]['p_raw'])
        tests[index]['p_holm'] = min(1., adjusted)
        tests[index]['supported'] = bool(tests[index]['p_holm'] < .05
                                        and tests[index]['effect'] > 0)
    output = {
        'method': 'exact two-sided paired sign-flip of weekly differences',
        'multiplicity': 'Holm over H1, H2, H3', 'alpha': .05, 'seed': 42,
        'scope': 'initial data only; complete local weeks 2024-01-01..2024-04-14',
        'limitations': 'Exploratory, not preregistered; weekly differences assumed independent and symmetric under H0; no causal interpretation.',
        'tests': tests,
        'rain': 'Descriptive calendar-adjusted association only; no significance claim.'}
    (ROOT / 'reports/hypothesis_tests.json').write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(tests).drop(columns=['ci95']).to_csv(
        ROOT / 'reports/hypothesis_tests.csv', index=False)
    weekly.to_csv(ROOT / 'reports/seasonal_errors_by_week.csv')
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
