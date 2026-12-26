"""Оценка замороженной модели ПР 3 на отложенном тесте и архивных порциях."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_pr3 import estimator
from src.features import BASE_NUM, CAT, LAG_NUM, WEATHER, make_pipeline, prepare_frame
from src.quality_pr4 import report, verify_causality

OUT = ROOT / 'reports/pr4'
PLAN = ROOT / 'config/pr4_protocol.json'
P = json.loads(PLAN.read_text())
COLS = BASE_NUM + LAG_NUM + CAT + ['weather_imputed']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(actual, prediction):
    y, yhat = np.asarray(actual), np.asarray(prediction)
    e = yhat - y
    return dict(mae=float(abs(e).mean()), rmse=float(np.sqrt(np.mean(e**2))),
                wape=float(100*abs(e).sum()/abs(y).sum()) if y.sum() else None,
                bias=float(e.mean()))


def ci(sample):
    return [float(k) for k in np.quantile(sample, [.025, .975])]


def block_bootstrap(frame, block=24):
    rng = np.random.default_rng(P['seed'])
    n = len(frame)
    starts = rng.integers(0, n, size=(P['bootstrap_repeats'], (n + block - 1)//block))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    actual = frame.actual.to_numpy()[indices]
    errors = {key: abs(frame[key].to_numpy()[indices] - actual) for key in frame if key.startswith('E')}
    res = {key: dict(mae=ci(e.mean(1)), rmse=ci(np.sqrt((e**2).mean(1))),
                     wape=ci(100*e.sum(1)/abs(actual).sum(1))) for key, e in errors.items()}
    diff = {key: ci((e-errors[P['model']]).mean(1)) for key, e in errors.items() if key != P['model']}
    return dict(intervals=res, paired_mae_gain=diff)


def psi(ref, sample):
    q = np.unique(np.quantile(ref, np.linspace(0, 1, P['psi_bins']+1)))
    edges = np.r_[-np.inf, q[1:-1], np.inf]
    a, b = [np.histogram(x, bins=edges)[0] + P['psi_additive_count'] for x in (ref, sample)]
    a, b = a/a.sum(), b/b.sum()
    return float(np.sum((b-a)*np.log(b/a)))


def predict_frame(x, model):
    return pd.DataFrame(dict(hour=x.hour, hour_utc=x.hour_utc, actual=x.trips,
                             E049=model.predict(x), E001=x.lag_168))


def slices(x, pred):
    masks = {}
    for lo, hi in ((0, 5), (6, 9), (10, 15), (16, 20), (21, 23)):
        masks[f'{lo:02}:00-{hi:02}:59'] = x.hour_of_day.between(lo, hi)
    masks['Будни'] = x.dow < 5
    masks['Выходные'] = x.dow >= 5
    masks['Осадки > 0,5 мм'] = x.precip_lag_1 > .5
    masks['Осадки ≤ 0,5 мм'] = x.precip_lag_1 <= .5
    return [dict(slice=key, count=int(mask.sum()), actual_mean=float(pred.actual[mask].mean()),
                 lag_mae=score(pred.actual[mask], pred.E001[mask])['mae'],
                 **score(pred.actual[mask], pred.E049[mask])) for key, mask in masks.items() if mask.any()]


def interpret(model, train, test, preds):
    X = test[COLS].copy()
    rank = permutation_importance(model, X, test.trips, scoring='neg_mean_absolute_error',
                                  n_repeats=P['permutation_repeats'], random_state=P['seed'])
    result = pd.DataFrame(dict(feature=COLS, delta_mae=rank.importances_mean, sd=rank.importances_std))
    result = result.sort_values('delta_mae', ascending=False, ignore_index=True)
    result.to_csv(OUT/'importance.csv', index=False)
    top = result.feature[:3].tolist()
    pdp = []
    for col in top:
        grid = (np.sort(train[col].unique()) if col in CAT else
                np.unique(np.quantile(train[col], np.linspace(.05, .95, 19))))
        for value in grid:
            change = X.assign(**{col: value})
            pdp.append(dict(feature=col, value=float(value), mean=float(model.predict(change).mean())))
    pd.DataFrame(pdp).to_csv(OUT/'pdp.csv', index=False)
    examples = []
    error = (preds.E049-preds.actual).abs()
    for name, idx in [('Малая ошибка', error.idxmin()), ('Крупная ошибка', error.idxmax())]:
        base = X.loc[[idx]].copy()
        impacts = []
        for col in top:
            reference = train[col].mode().iloc[0] if col in CAT else train[col].median()
            modified = float(model.predict(base.assign(**{col: reference}))[0])
            impacts.append(dict(feature=col, value=float(base[col].iloc[0]), typical=float(reference),
                                alternative=modified, delta=modified-float(preds.E049[idx])))
        examples.append(dict(name=name, hour=str(test.hour[idx]), fact=int(test.trips[idx]),
                             prediction=float(preds.E049[idx]), baseline=float(preds.E001[idx]), impacts=impacts))
    return result.to_dict('records'), top, examples


def stress(model, train, test, preds):
    rng = np.random.default_rng(P['seed']+10)
    # Возмущения на входе готовых признаков, отдельно от входного контроля D-07.
    cols = ['lag_1', 'lag_24', 'lag_168', 'temp_lag_1']
    X = test[COLS].copy()
    base_mae = score(preds.actual, preds.E049)['mae']
    res = []
    for mode, levels in [('noise', P['stress_noise_sd']), ('missing', P['stress_missing_share'])]:
        for level in levels:
            mae = []
            for _ in range(P['stress_repeats']):
                x = X.copy()
                for c in cols:
                    x[c] = x[c].astype(float)
                    if mode == 'noise':
                        x[c] = x[c] + rng.normal(0, level*train[c].std(), len(x))
                        if c.startswith('lag_'):
                            x[c] = x[c].clip(lower=0)
                    else:
                        x.loc[rng.choice(len(x), round(level*len(x)), replace=False), c] = np.nan
                mae.append(score(preds.actual, model.predict(x))['mae'])
            res.append(dict(mode=mode, level=level, mae=float(np.mean(mae)),
                            sd=float(np.std(mae, ddof=1)), delta_pct=float(100*(np.mean(mae)/base_mae-1))))
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT/'models/model_v1.json').read_text())
    source, model_path = ROOT/'data/initial/initial.csv', ROOT/'models/model_v1.joblib'
    assert sha(source) == meta['data_sha256'] and sha(model_path) == meta['model_sha256']
    manifest = json.loads((ROOT/'data/manifest.json').read_text())
    for item in manifest['parts']:
        assert sha(ROOT/item['file']) == item['sha256'], item['file']
    for filename in ['hourly_zone.parquet', 'taxi_zone_lookup.csv']:
        assert sha(ROOT/'data/raw'/filename) == manifest['raw'][filename]['sha256'], filename
    raw = pd.read_csv(source)
    real = raw.loc[raw.hour.ne('2024-03-10 02:00:00')].reset_index(drop=True)
    train_raw, test_raw = [x.reset_index(drop=True) for x in
                           (real.iloc[:2096], real.iloc[2096:])]
    assert train_raw.iloc[-1].hour == meta['split']['train_end_local']
    assert test_raw.hour.iloc[[0, -1]].tolist() == [meta['split']['holdout_start_local'], meta['split']['holdout_end_local']]
    past = pd.read_csv(ROOT/'models/context_tail.csv')
    pd.testing.assert_frame_equal(train_raw.tail(168).reset_index(drop=True), past)
    train, test = prepare_frame(train_raw), prepare_frame(test_raw, past)
    assert (len(train), len(test)) == (1928, 524)
    model = joblib.load(model_path)
    verify_causality(past, test_raw, test, model, prepare_frame, meta['feature_columns'])
    preds = predict_frame(test, model)
    experiments = pd.read_csv(ROOT/'reports/pr3/experiments.csv').sort_values('mae_mean')
    assert experiments.iloc[0].experiment == P['model']
    runner = experiments.iloc[1]
    other = experiments.loc[~experiments.family.isin(['seasonal', 'boosting'])].iloc[0]
    for row in [runner, other]:
        fit = make_pipeline(estimator(row.family, json.loads(row.params)), row.features)
        fit.fit(train, train.trips)
        preds[row.experiment] = fit.predict(test)
    all_ids = [P['model'], P['baseline'], runner.experiment, other.experiment]
    holdout = {key: score(preds.actual, preds[key]) for key in all_ids}
    preds.to_csv(OUT/'holdout_predictions.csv', index=False)
    boot = block_bootstrap(preds, P['bootstrap_block_hours'])
    sensitivity = block_bootstrap(preds, P['bootstrap_sensitivity_hours'])['paired_mae_gain']
    segment = slices(test, preds)
    importance, top, examples = interpret(model, train, test, preds)
    stress_results = stress(model, train, test, preds)

    zone = pd.read_parquet(ROOT/'data/raw/hourly_zone.parquet', columns=['hour','PULocationID','trips'])
    zone['hour'] = pd.to_datetime(zone.hour)
    ids = pd.read_csv(ROOT/'data/raw/taxi_zone_lookup.csv').LocationID
    batches = []
    all_batch_pred = []
    past = real.copy()
    test_mae = holdout[P['model']]['mae']
    for path in sorted((ROOT/'data/incoming').glob('batch_*.csv')):
        batch = pd.read_csv(path)
        tail = past.tail(168)
        issues = report(batch, tail, zone, ids)
        assert not any(i['severity']=='block' for i in issues), (path, issues)
        data = prepare_frame(batch, tail)
        assert len(data) == len(batch)
        verify_causality(tail, batch, data, model, prepare_frame, meta['feature_columns'])
        prediction = predict_frame(data, model).assign(batch=path.stem)
        all_batch_pred.append(prediction)
        values = score(prediction.actual, prediction.E049)
        baseline = score(prediction.actual, prediction.E001)
        drift = {key: psi(train[key], data[key]) for key in top}
        batches.append(dict(batch=path.stem, n=len(data), start=str(data.hour.iloc[0]), end=str(data.hour.iloc[-1]),
                            sha256=sha(path), scores=values, baseline=baseline, psi=drift, issues=issues,
                            gain=100*(1-values['mae']/baseline['mae']),
                            passes=bool(values['mae'] <= test_mae*P['batch_max_mae_test_multiplier']
                                        and values['mae'] < baseline['mae']),
                            drift_alert=any(v>P['psi_alert_above'] for v in drift.values())))
        past = pd.concat([past, batch], ignore_index=True)
    batch_predictions = pd.concat(all_batch_pred, ignore_index=True)
    assert len(batch_predictions) == 1747 and batch_predictions.hour_utc.is_unique
    batch_predictions.to_csv(OUT/'batch_predictions.csv', index=False)

    first = pd.read_csv(ROOT/'data/incoming/batch_01.csv')
    damaged = first.drop(index=11).reset_index(drop=True)
    damaged.loc[20,'hour'] = damaged.loc[19,'hour']
    damaged.loc[3,'trips'] = -5
    damaged.loc[5,'hour_of_day'] = 99
    damaged.loc[30:39,'temp'] = 120
    damaged.to_csv(OUT/'batch_01_corrupt.csv', index=False)
    damaged_issues = report(damaged, real.tail(168))
    assert set(i['rule'] for i in damaged_issues) >= {'D-02','D-03','D-04','D-06','D-07','D-08'}
    badtime = first.copy()
    badtime.loc[3,'hour'] = 'bad-time'
    badtime.to_csv(OUT/'batch_01_invalid_time.csv', index=False)
    assert report(badtime, real.tail(168))[0]['rule'] == 'D-01'
    isolated = first.copy()
    isolated.loc[3,'temp'] = 120
    repair = report(isolated, real.tail(168))
    repaired = prepare_frame(isolated, real.tail(168))
    assert not any(i['severity']=='block' for i in repair)
    assert repaired.loc[4,'weather_imputed']==1 and repaired.loc[4,'temp_lag_1']==first.loc[2,'temp']
    first_zones = zone[zone.hour.isin(pd.to_datetime(first.hour))].reset_index(drop=True).copy()
    first_zones.loc[0,'PULocationID'] = 99999
    first_zones.loc[0,'trips'] += 100
    corrupted_zone = report(first, real.tail(168), first_zones, ids)
    assert {i['rule'] for i in corrupted_zone} >= {'D-05','D-09'}
    assert any(i['rule']=='D-02' for i in report(first, first.tail(168)))
    drift_weeks = []
    for i in range(0, len(batch_predictions)-167, 168):
        w = batch_predictions.iloc[i:i+168]
        drift_weeks.append(dict(start=str(w.hour.iloc[0]), end=str(w.hour.iloc[-1]),
                                mae=score(w.actual, w.E049)['mae'],
                                baseline_mae=score(w.actual, w.E001)['mae']))
    limit = test_mae*P['batch_max_mae_test_multiplier']
    consecutive = any(a['mae']>limit and b['mae']>limit for a,b in zip(drift_weeks,drift_weeks[1:]))
    cv = experiments.set_index('experiment').loc[all_ids, ['family','mae_mean','rmse_mean','wape_mean']].to_dict('index')
    gain = 100*(1-test_mae/holdout[P['baseline']]['mae'])
    gates = dict(mae=test_mae<=cv[P['model']]['mae_mean']*P['test_max_mae_cv_multiplier'],
                 gain=gain>=P['test_min_gain_pct'], interval=boot['paired_mae_gain'][P['baseline']][0]>0)
    result = dict(protocol=P, protocol_sha256=sha(PLAN), model_sha256=sha(model_path),
                  source_sha256=sha(source), runner=runner.experiment, other=other.experiment,
                  train_rows=len(train), test_rows=len(test), test_start=str(test.hour.iloc[0]), test_end=str(test.hour.iloc[-1]),
                  fit_meta=meta, holdout=holdout, cv=cv, gain=gain, gates=gates, boot=boot,
                  sensitivity_48=sensitivity, slices=segment, importance=importance, top=top, local=examples,
                  stress=stress_results, batches=batches, corrupt=damaged_issues, repair=repair,
                  corrupt_zone=corrupted_zone,
                  weekly=drift_weeks, consecutive_alert=consecutive)
    (OUT/'evaluation.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    pd.DataFrame(segment).to_csv(OUT/'slices.csv', index=False)
    print(json.dumps(dict(holdout=holdout, gain=gain, gates=gates, top=top, batches=batches), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
