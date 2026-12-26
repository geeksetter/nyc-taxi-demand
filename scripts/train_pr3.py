"""Сравнение моделей только на train. Запуск: python scripts/train_pr3.py."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[name] = '1'
from pathlib import Path
import sys, json, time, hashlib, platform, subprocess, warnings
from datetime import datetime, timezone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from src.features import clean, prepare_frame, make_pipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/pr3'
PLAN = json.loads((ROOT/'config/pr3_plan.json').read_text())
SEED = PLAN['seed']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metrics(y, pred):
    e = np.asarray(y) - np.asarray(pred)
    return {'mae': float(np.mean(abs(e))), 'rmse': float(np.sqrt(np.mean(e**2))),
            'wape': float(100*np.sum(abs(e))/np.sum(abs(y)))}

def estimator(family, params=None):
    params = params or {}
    choices = {
        'ridge': lambda: Ridge(alpha=1.),
        'lasso': lambda: Lasso(alpha=1., max_iter=100000, tol=1e-5, selection='cyclic'),
        'knn': lambda: KNeighborsRegressor(n_neighbors=25, weights='distance', n_jobs=1),
        'tree': lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=SEED),
        'forest': lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=1, random_state=SEED),
        'boosting': lambda: HistGradientBoostingRegressor(learning_rate=.05, max_iter=250,
                    max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1,
                    early_stopping=False, random_state=SEED)
    }
    return choices[family]().set_params(**params)

def train_data():
    # Holdout не передаётся ни в признаки, ни в подбор параметров.
    raw = pd.read_csv(ROOT/'data/initial/initial.csv')
    raw = raw.loc[raw.hour != '2024-03-10 02:00:00'].reset_index(drop=True)
    assert len(raw) == PLAN['initial_real_rows']
    train_raw = raw.iloc[:PLAN['train_real_rows']].copy()
    holdout_times = raw.hour.iloc[PLAN['train_real_rows']:]
    assert len(holdout_times) == PLAN['holdout_real_rows']
    train = prepare_frame(train_raw)
    assert len(train) == PLAN['train_real_rows'] - PLAN['warmup_hours']
    split_info = {'train_raw_rows': len(train_raw), 'feature_rows': len(train),
                  'warmup_rows': PLAN['warmup_hours'], 'train_start_local': train_raw.hour.iloc[0],
                  'train_end_local': train_raw.hour.iloc[-1], 'feature_start_local': str(train.hour.iloc[0]),
                  'holdout_rows': len(holdout_times), 'holdout_start_local': holdout_times.iloc[0],
                  'holdout_end_local': holdout_times.iloc[-1], 'holdout_used': False,
                  'incoming_used': False}
    return train_raw, train, split_info

def main():
    OUT.mkdir(parents=True, exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
    raw, data, split_info = train_data()
    data.to_csv(OUT/'train_features.csv', index=False, float_format='%.12g')
    raw.tail(168).to_csv(ROOT/'models/context_tail.csv', index=False)
    split = list(TimeSeriesSplit(n_splits=PLAN['cv_splits'],
                test_size=PLAN['cv_validation_hours'], gap=PLAN['cv_gap_hours']).split(data))
    folds = []
    for i, (tr, va) in enumerate(split, 1):
        assert data.hour_utc.iloc[tr[-1]] < data.hour_utc.iloc[va[0]]
        folds.append({'fold': i, 'train_rows': len(tr), 'validation_rows': len(va),
                      'train_start': str(data.hour.iloc[tr[0]]), 'train_end': str(data.hour.iloc[tr[-1]]),
                      'validation_start': str(data.hour.iloc[va[0]]), 'validation_end': str(data.hour.iloc[va[-1]])})
    pd.DataFrame(folds).to_csv(OUT/'cv_splits.csv', index=False)
    rows, detail, predictions, warning_rows = [], [], [], []
    cache = {}

    def evaluate(family, params=None, features='full', stage='main'):
        params = params or {}
        key = (family, json.dumps(params, sort_keys=True), features)
        if key in cache:
            return cache[key]
        ident = f'E{len(rows)+1:03d}'
        fold_results, nonzero = [], []
        for k, (tr, va) in enumerate(split, 1):
            xtr, xva = data.iloc[tr], data.iloc[va]
            ytr, yva = xtr.trips.to_numpy(), xva.trips.to_numpy()
            start = time.perf_counter()
            if family == 'seasonal':
                pva = xva.lag_168.to_numpy(); ptr = xtr.lag_168.to_numpy()
                fit_time = 0.
            else:
                model = make_pipeline(estimator(family, params), features)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model.fit(xtr, ytr)
                warning_rows.extend({'experiment': ident, 'fold': k, 'warning': str(w.message)} for w in caught)
                fit_time = time.perf_counter()-start
                pva = model.predict(xva); ptr = model.predict(xtr)
                fitted = model.named_steps['model'].estimator_
                if hasattr(fitted, 'coef_'):
                    nonzero.append(int(np.count_nonzero(abs(fitted.coef_) > 1e-8)))
            result = {'experiment': ident, 'family': family, 'stage': stage, 'features': features,
                      'params': json.dumps(params, sort_keys=True), 'fold': k,
                      **metrics(yva, pva), 'train_mae': metrics(ytr, ptr)['mae'], 'fit_seconds': fit_time}
            fold_results.append(result); detail.append(result)
            for hour, true, pred in zip(xva.hour_utc.astype(str), yva, pva):
                predictions.append({'experiment': ident, 'fold': k, 'hour_utc': hour,
                                    'actual': true, 'prediction': pred})
        z = pd.DataFrame(fold_results)
        record = {'experiment': ident, 'family': family, 'stage': stage, 'features': features,
                  'params': json.dumps(params, sort_keys=True),
                  'mae_mean': z.mae.mean(), 'mae_std': z.mae.std(ddof=1),
                  'rmse_mean': z.rmse.mean(), 'wape_mean': z.wape.mean(),
                  'train_mae_mean': z.train_mae.mean(), 'fit_seconds_mean': z.fit_seconds.mean(),
                  'nonzero_mean': float(np.mean(nonzero)) if nonzero else None}
        rows.append(record); cache[key] = record
        print(ident, family, stage, params, round(record['mae_mean'], 3), flush=True)
        return record

    main_ids = [evaluate('seasonal')['experiment']]
    families = ['ridge', 'lasso', 'knn', 'tree', 'forest', 'boosting']
    for family in families:
        main_ids.append(evaluate(family)['experiment'])
    regularization = []
    for family in ['ridge', 'lasso']:
        for alpha in PLAN['regularization_alphas']:
            r = evaluate(family, {'alpha': alpha}, stage='regularization')
            regularization.append({**r, 'alpha': alpha})
    depths = []
    for depth in PLAN['tree_depths']:
        r = evaluate('tree', {'max_depth': depth}, stage='depth')
        depths.append({**r, 'depth': 'unlimited' if depth is None else str(depth)})
    ablation = []
    for family in ['ridge', 'boosting']:
        for features in ['base', 'lags', 'full']:
            ablation.append(evaluate(family, features=features, stage='ablation'))
    # Выбор двух семейств для поиска основан только на исходном сравнении CV.
    initial = [r for r in rows if r['stage'] == 'main' and r['family'] != 'seasonal']
    best_families = [r['family'] for r in sorted(initial, key=lambda r: r['mae_mean'])[:PLAN['tuning_families']]]
    grids = {
        'ridge': {'alpha': PLAN['regularization_alphas']},
        'lasso': {'alpha': PLAN['regularization_alphas']},
        'knn': {'n_neighbors': [5, 15, 25, 50], 'weights': ['uniform', 'distance']},
        'tree': {'max_depth': [4, 6, 8, 10], 'min_samples_leaf': [5, 10, 20]},
        'forest': {'n_estimators': [150, 300], 'max_depth': [8, None], 'min_samples_leaf': [2, 5]},
        'boosting': {'learning_rate': [.03, .08], 'max_iter': [200, 400],
                     'max_leaf_nodes': [7, 15], 'l2_regularization': [1., 10.]}
    }
    tuning = []
    for family in best_families:
        for params in ParameterGrid(grids[family]):
            tuning.append(evaluate(family, params, stage='tuning'))
    eligible = [r for r in rows if r['features'] == 'full']
    minimum = min(r['mae_mean'] for r in eligible)
    near = [r for r in eligible if r['mae_mean'] <= minimum*(1+PLAN['selection_tolerance_relative'])]
    order = PLAN['simplicity_order']
    chosen = min(near, key=lambda r: (order.index(r['family']), r['mae_mean']))
    params = json.loads(chosen['params'])
    if chosen['family'] == 'seasonal':
        raise RuntimeError('Сезонный ориентир оказался лучшим: требуется сохранить его отдельный интерфейс')
    final = make_pipeline(estimator(chosen['family'], params), 'full').fit(data, data.trips)
    path = ROOT/'models/model_v1.joblib'
    joblib.dump(final, path, compress=3)
    restored = joblib.load(path)
    delta = float(np.max(abs(final.predict(data.tail(24)) - restored.predict(data.tail(24)))))
    assert delta == 0
    # Коэффициенты лучшей модели каждого линейного семейства, только на train.
    coefs = []
    for family in ['ridge', 'lasso']:
        winner = min((r for r in eligible if r['family'] == family), key=lambda r:r['mae_mean'])
        m = make_pipeline(estimator(family, json.loads(winner['params']))).fit(data, data.trips)
        for name, val in zip(m.named_steps['prep'].get_feature_names_out(), m.named_steps['model'].estimator_.coef_):
            coefs.append({'family': family, 'experiment': winner['experiment'], 'feature': name, 'coefficient': float(val)})
    pd.DataFrame(rows).to_csv(OUT/'experiments.csv', index=False)
    pd.DataFrame(detail).to_csv(OUT/'fold_metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(OUT/'cv_predictions.csv', index=False, float_format='%.12g')
    pd.DataFrame(regularization).to_csv(OUT/'regularization.csv', index=False)
    pd.DataFrame(depths).to_csv(OUT/'tree_depth.csv', index=False)
    pd.DataFrame(ablation).to_csv(OUT/'ablation.csv', index=False)
    pd.DataFrame(tuning).to_csv(OUT/'tuning.csv', index=False)
    pd.DataFrame(coefs).to_csv(OUT/'coefficients.csv', index=False)
    pd.DataFrame(warning_rows, columns=['experiment', 'fold', 'warning']).to_csv(OUT/'warnings.csv', index=False)
    meta = {'version': 'v1', 'trained_at_utc': datetime.now(timezone.utc).isoformat(),
            'source_commit': subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'], text=True).strip(),
            'data_sha256': sha(ROOT/'data/initial/initial.csv'), 'plan_sha256': sha(ROOT/'config/pr3_plan.json'),
            'python': platform.python_version(), 'platform': platform.platform(), 'scikit_learn': sklearn.__version__,
            'numpy': np.__version__, 'pandas': pd.__version__, 'seed': SEED, 'threads': 1,
            'split': split_info, 'chosen': chosen, 'minimum_mae': minimum,
            'selected_families_for_tuning': best_families,
            'tuning_grids': {f:grids[f] for f in best_families},
            'experiment_count': len(rows), 'fold_fit_count': len(detail)-5,
            'warnings_count': len(warning_rows), 'reload_prediction_max_abs_delta': delta,
            'model_sha256': sha(path), 'feature_columns': final.named_steps['prep'].get_feature_names_out().tolist(),
            'main_experiment_ids': main_ids, 'rule': PLAN['selection_rule'],
            'forecast_mode': PLAN['validation_mode'],
            'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in [ROOT/'src/features.py', ROOT/'scripts/train_pr3.py', ROOT/'config/pr3_plan.json']}}
    (ROOT/'models/model_v1.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    (OUT/'summary.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print('SELECTED', chosen, flush=True)

if __name__ == '__main__':
    main()
