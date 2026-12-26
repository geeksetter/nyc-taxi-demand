"""Причинные признаки городского ряда для прогноза на один час."""
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

WEATHER = ['temp', 'precip', 'wind', 'snow']
CAT = ['hour_of_day', 'dow']
BASE_NUM = ['is_holiday', 'temp_lag_1', 'precip_lag_1', 'wind_lag_1', 'snow_lag_1']
LAG_NUM = ['lag_1', 'lag_24', 'lag_168', 'roll_mean_24', 'roll_std_24']
NEW_NUM = ['weekend_night', 'is_rain_lag_1', 'is_snow_lag_1', 'hour_sin', 'hour_cos', 'weather_imputed']
FEATURE_SETS = {'base': BASE_NUM, 'lags': BASE_NUM + LAG_NUM,
                'full': BASE_NUM + LAG_NUM + NEW_NUM}

def utc_frame(raw):
    d = raw.copy()
    d['hour'] = pd.to_datetime(d['hour'], errors='raise')
    if d['hour'].dt.tz is None:
        d = d.loc[d.hour != pd.Timestamp('2024-03-10 02:00')].copy()
        d['hour'] = d.hour.dt.tz_localize('America/New_York', ambiguous='raise', nonexistent='raise')
    d['hour'] = d.hour.dt.tz_convert('UTC')
    return d

def clean(raw):
    """Проверить ряд, исключить несуществующий час, пересчитать календарь."""
    d = raw.copy()
    required = ['hour', 'trips'] + WEATHER
    if not set(required).issubset(d):
        raise ValueError('Отсутствуют обязательные поля')
    d = utc_frame(d)
    d['hour_utc'] = d.hour
    d['hour'] = d.hour_utc.dt.tz_convert('America/New_York').dt.tz_localize(None)
    d = d.sort_values('hour_utc').reset_index(drop=True)
    if d.empty or d.hour_utc.duplicated().any():
        raise ValueError('Пустой ряд или повторные часы')
    if not d.hour_utc.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Разрыв реальных часов')
    d['trips'] = pd.to_numeric(d.trips, errors='raise')
    observed = d.trips.dropna()
    if not np.isfinite(observed).all() or (observed < 0).any() or not (observed % 1 == 0).all():
        raise ValueError('Некорректный trips')
    bounds = {'temp': (-40, 50), 'precip': (0, 150), 'wind': (0, 200), 'snow': (0, 30)}
    missing = pd.DataFrame(index=d.index)
    for col in WEATHER:
        d[col] = pd.to_numeric(d[col], errors='coerce')
        lo, hi = bounds[col]
        d.loc[~d[col].between(lo, hi), col] = np.nan
        missing[col] = d[col].isna()
        if missing[col].mean() > .01:
            raise ValueError('Покрытие погоды ниже 99%: ' + col)
        d[col] = d[col].ffill(limit=2)
        if d[col].isna().any():
            raise ValueError('Погодный разрыв нельзя заполнить прошлым значением: ' + col)
    d['weather_imputed_now'] = missing.any(axis=1).astype(int)
    local = d.hour_utc.dt.tz_convert('America/New_York')
    d['hour_of_day'] = local.dt.hour
    d['dow'] = local.dt.dayofweek
    d['is_weekend'] = (d.dow >= 5).astype(int)
    dates = local.dt.tz_localize(None).dt.normalize()
    holidays = USFederalHolidayCalendar().holidays(dates.min(), dates.max())
    d['is_holiday'] = dates.isin(holidays).astype(int)
    return d

def prepare_frame(raw, history=None):
    """Обработать файл с предысторией; вернуть строки файла, готовые для модели.

    Метки будущего часа не участвуют в его признаках. Для последовательной
    порции факт предыдущего часа становится доступен после завершения часа.
    """
    requested = utc_frame(raw)
    if history is not None and len(history):
        past = utc_frame(history)
        if past.hour.max() >= requested.hour.min():
            raise ValueError('Предыстория пересекается с обрабатываемым файлом')
        d = clean(pd.concat([past, requested], ignore_index=True))
    else:
        d = clean(requested)
    for lag in [1, 24, 168]:
        d[f'lag_{lag}'] = d.trips.shift(lag)
    shifted = d.trips.shift(1)
    d['roll_mean_24'] = shifted.rolling(24, min_periods=24).mean()
    d['roll_std_24'] = shifted.rolling(24, min_periods=24).std(ddof=1)
    for col in WEATHER:
        d[col + '_lag_1'] = d[col].shift(1)
    d['weather_imputed'] = d.weather_imputed_now.shift(1)
    ready = d[LAG_NUM + [c+'_lag_1' for c in WEATHER]].notna().all(axis=1)
    return d.loc[ready & d.hour_utc.isin(requested.hour)].reset_index(drop=True)

def prepare_file(path, history_path=None):
    """Единая точка входа для CSV и Parquet."""
    def read(p):
        return pd.read_parquet(p) if Path(p).suffix == '.parquet' else pd.read_csv(p)
    return prepare_frame(read(path), read(history_path) if history_path else None)

def add_static_features(frame):
    d = frame.copy()
    d['hour_sin'] = np.sin(2*np.pi*d.hour_of_day/24)
    d['hour_cos'] = np.cos(2*np.pi*d.hour_of_day/24)
    d['weekend_night'] = ((d.dow >= 5) & (d.hour_of_day <= 3)).astype(int)
    d['is_rain_lag_1'] = (d.precip_lag_1 > .5).astype(int)
    d['is_snow_lag_1'] = (d.snow_lag_1 > 0).astype(int)
    return d

class ClippedRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.maximum(0, self.estimator_.predict(X))

def make_pipeline(estimator, feature_set='full'):
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')),
                        ('scale', StandardScaler())])
    prep = ColumnTransformer([
        ('num', numeric, FEATURE_SETS[feature_set]),
        ('cat', OneHotEncoder(categories=[list(range(24)), list(range(7))],
                              handle_unknown='ignore', sparse_output=False), CAT)
    ], remainder='drop', verbose_feature_names_out=False)
    return Pipeline([('features', FunctionTransformer(add_static_features, validate=False)),
                     ('prep', prep), ('model', ClippedRegressor(estimator))])
