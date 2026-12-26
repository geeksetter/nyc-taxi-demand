"""Независимая сверка метрик и проверки причинности признаков."""
from pathlib import Path
import sys, csv, math, json, hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from src.features import prepare_frame, add_static_features, make_pipeline, FEATURE_SETS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/pr3'

def main():
    meta = json.loads((ROOT/'models/model_v1.json').read_text())
    raw = pd.read_csv(ROOT/'data/initial/initial.csv')
    raw = raw.loc[raw.hour != '2024-03-10 02:00:00'].iloc[:2096].reset_index(drop=True)
    a, b = prepare_frame(raw), prepare_frame(raw)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    # Скалярный расчёт лагов и окон без функции подготовки и pandas.shift.
    scalar = list(csv.DictReader((ROOT/'data/initial/initial.csv').open()))
    scalar = [r for r in scalar if r['hour'] != '2024-03-10 02:00:00'][:2096]
    y = [float(r['trips']) for r in scalar]
    for j, row in enumerate(a.itertuples(), 168):
        for lag in [1, 24, 168]:
            assert abs(getattr(row, f'lag_{lag}') - y[j-lag]) < 1e-10
        window = y[j-24:j]; avg = sum(window)/24
        std = math.sqrt(sum((x-avg)**2 for x in window)/23)
        assert abs(row.roll_mean_24 - avg) < 1e-8
        assert abs(row.roll_std_24 - std) < 1e-8
    # DST не создаёт пропущенного реального часа.
    utc = [datetime.fromisoformat(r['hour']).replace(tzinfo=ZoneInfo('America/New_York')).timestamp() for r in scalar]
    assert all(t-s == 3600 for s,t in zip(utc, utc[1:]))
    context = raw.iloc[832:1000]
    portion = prepare_frame(raw.iloc[1000:1024], context)
    expected = a.loc[a.hour.isin(pd.to_datetime(raw.hour.iloc[1000:1024]))].reset_index(drop=True)
    pd.testing.assert_frame_equal(portion, expected, check_exact=False, atol=1e-8, rtol=1e-10)
    # Изменения текущего и будущих фактов не меняют признаки текущего часа.
    altered = raw.copy()
    altered.loc[1000:, 'trips'] += 100000
    altered.loc[1000:, 'temp'] = 40
    changed = prepare_frame(altered)
    cols = FEATURE_SETS['full'] + ['hour_of_day', 'dow']
    aa, bb = add_static_features(a), add_static_features(changed)
    pd.testing.assert_frame_equal(aa[cols].iloc[:833], bb[cols].iloc[:833], check_exact=True)
    # Причинное заполнение погоды и сдвиг флага восстановления.
    weather_gap = raw.copy(); weather_gap.loc[1000, 'temp'] = np.nan
    filled = add_static_features(prepare_frame(weather_gap))
    ix = filled.index[filled.hour == pd.Timestamp(raw.hour.iloc[1001])][0]
    assert filled.loc[ix, 'weather_imputed'] == 1
    assert filled.loc[ix, 'temp_lag_1'] == raw.temp.iloc[999]
    for kind in ['duplicate', 'negative', 'gap', 'long_weather_gap']:
        bad = raw.copy()
        if kind == 'duplicate': bad = pd.concat([bad, bad.iloc[[10]]])
        if kind == 'negative': bad.loc[10, 'trips'] = -1
        if kind == 'gap': bad = bad.drop(index=10)
        if kind == 'long_weather_gap': bad.loc[1000:1002, 'temp'] = np.nan
        try:
            prepare_frame(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Не отклонено нарушение ' + kind)
    # Оценки масштаба в первом блоке рассчитаны только по его train.
    first_train = a.iloc[:728]
    pipe = make_pipeline(Ridge()).fit(first_train, first_train.trips)
    actual_mean = pipe.named_steps['prep'].named_transformers_['num'].named_steps['scale'].mean_
    independent_mean = add_static_features(first_train)[FEATURE_SETS['full']].mean().to_numpy()
    np.testing.assert_allclose(actual_mean, independent_mean, rtol=0, atol=1e-10)
    # Метрики всех 250 блоков из сохранённых прогнозов - обычные скалярные суммы.
    groups = {}
    for r in csv.DictReader((OUT/'cv_predictions.csv').open()):
        groups.setdefault((r['experiment'], r['fold']), []).append(r)
    for r in csv.DictReader((OUT/'fold_metrics.csv').open()):
        points = groups[(r['experiment'], r['fold'])]
        assert len(points) == 240
        yy = [float(p['actual']) for p in points]
        pp = [float(p['prediction']) for p in points]
        assert all(p >= 0 for p in pp)
        errors = [abs(x-p) for x,p in zip(yy, pp)]
        independent = {'mae':sum(errors)/240, 'rmse':math.sqrt(sum(e*e for e in errors)/240),
                       'wape':100*sum(errors)/sum(yy)}
        for key, value in independent.items():
            assert math.isclose(value, float(r[key]), rel_tol=1e-9, abs_tol=1e-7)
        for point in points:
            ts = pd.Timestamp(point['hour_utc'])
            assert ts <= a.hour_utc.max()
    exps = pd.read_csv(OUT/'experiments.csv')
    eligible = exps.loc[exps.features == 'full']
    threshold = eligible.mae_mean.min()*1.01
    order = json.loads((ROOT/'config/pr3_plan.json').read_text())['simplicity_order']
    eligible = eligible.loc[eligible.mae_mean <= threshold].copy()
    eligible['priority'] = eligible.family.map(order.index)
    chosen = eligible.sort_values(['priority','mae_mean']).iloc[0]
    assert chosen.experiment == meta['chosen']['experiment']
    path = ROOT/'models/model_v1.joblib'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['model_sha256']
    m = joblib.load(path)
    assert np.array_equal(m.predict(a.tail(24)), m.predict(a.tail(24)))
    assert not meta['split']['holdout_used'] and not meta['split']['incoming_used']
    result = {'status': 'passed', 'feature_rows': len(a), 'independent_metric_groups': len(groups),
              'checks': ['repeatable features', 'scalar lags and rolling statistics', 'DST continuity',
                         'portion with 168-hour history', 'current and future target/weather isolation',
                         'weather imputation flag', 'invalid input rejection', 'fold-local scaling',
                         'scalar MAE/RMSE/WAPE for every CV block', 'selection rule', 'model SHA-256'],
              'test_evaluation': 'not performed; reserved for practical 4'}
    (OUT/'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
