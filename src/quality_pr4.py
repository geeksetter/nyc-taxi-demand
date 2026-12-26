"""Проверки городского часового ряда перед расчётом прогноза."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pytz.exceptions import InvalidTimeError
from src.features import WEATHER, utc_frame

BOUNDS = dict(zip(WEATHER, [(-40, 50), (0, 150), (0, 200), (0, 30)]))


def report(raw, history=None, zones=None, zone_ids=None):
    issues = []

    def issue(rule, severity, count, reason):
        if count:
            issues.append(dict(rule=rule, severity=severity, count=int(count), reason=reason))

    missing = {'hour', 'trips', *WEATHER} - set(raw.columns)
    if raw.empty or missing:
        issue('D-01', 'block', 1, 'Пустая порция или отсутствуют поля: ' + ', '.join(sorted(missing)))
        return issues
    try:
        local_stamp = pd.to_datetime(raw.hour, errors='raise')
        if local_stamp.isna().any():
            raise ValueError('Пустая метка')
        city = utc_frame(raw)
        t = city.hour.reset_index(drop=True)
        if not len(t) or not t.eq(t.dt.floor('h')).all():
            raise ValueError('Пустой ряд или метка вне начала часа')
        issue('D-01', 'warn', len(raw) - len(city), 'Синтетический час DST исключён')
    except (ValueError, TypeError, AttributeError, KeyError, InvalidTimeError) as error:
        issue('D-01', 'block', 1, f'Некорректная метка времени: {error}')
        return issues
    past = utc_frame(history).sort_values('hour') if history is not None else None
    overlap = int(t.isin(past.hour).sum()) if past is not None else 0
    issue('D-02', 'block', int(t.duplicated().sum()) + overlap, 'Повтор ключа или пересечение с историей')
    y = pd.to_numeric(city.trips, errors='coerce')
    issue('D-03', 'block', (~(np.isfinite(y) & y.ge(0) & y.mod(1).eq(0))).sum(),
          'Число поездок отсутствует, отрицательно или нецелое')
    diff = t.drop_duplicates().sort_values().diff().dropna()
    gap = int((diff != pd.Timedelta(hours=1)).sum())
    if past is not None and t.min() - past.hour.max() != pd.Timedelta(hours=1):
        gap += 1
    issue('D-04', 'block', gap, 'Разрыв часовой сетки внутри порции или на её границе')
    ordered = city.sort_values('hour')
    invalid = 0
    bad_weather = 0
    for col, (lo, hi) in BOUNDS.items():
        value = pd.to_numeric(ordered[col], errors='coerce')
        invalid += int((ordered[col].notna() & ~value.between(lo, hi)).sum())
        clean = value.where(value.between(lo, hi))
        seed = (pd.to_numeric(past[col], errors='coerce').iloc[-2:] if past is not None
                else pd.Series([], dtype=float))
        seed = seed.where(seed.between(lo, hi))
        corrected = pd.concat([seed, clean], ignore_index=True).ffill(limit=2).iloc[len(seed):]
        if clean.isna().mean() > 0.01 or corrected.isna().any():
            bad_weather += 1
    issue('D-06', 'warn', invalid, 'Погода вне диапазона считается пропущенной')
    issue('D-07', 'block', bad_weather, 'Покрытие погоды ниже 99% или разрыв не заполняется из прошлого')
    local = city.hour.dt.tz_convert('America/New_York').dt.tz_localize(None)
    date = local.dt.normalize()
    holidays = USFederalHolidayCalendar().holidays(date.min(), date.max())
    cal = dict(hour_of_day=local.dt.hour, dow=local.dt.dayofweek, day=local.dt.day,
               month=local.dt.month, week=local.dt.isocalendar().week,
               is_weekend=(local.dt.dayofweek >= 5).astype(int), is_holiday=date.isin(holidays).astype(int))
    mismatch = pd.Series(False, index=city.index)
    for key, val in cal.items():
        if key in city:
            mismatch |= pd.to_numeric(city[key], errors='coerce').ne(val).fillna(True)
    issue('D-08', 'warn', mismatch.sum(), 'Календарь пересчитывается из времени')
    if zones is not None:
        z = zones.loc[zones.hour.isin(local)]
        issue('D-05', 'block', (~z.PULocationID.isin(zone_ids)).sum(), 'Зона отсутствует в справочнике')
        issue('D-02', 'block', z.duplicated(['hour', 'PULocationID']).sum(), 'Повтор зонального ключа')
        actual = z.groupby('hour').trips.sum().reindex(local)
        issue('D-09', 'block', np.count_nonzero(actual.to_numpy() != y.to_numpy()),
              'Городской факт не совпадает с суммой по зонам')
    return issues


def verify_causality(raw_history, raw_current, frame, model, build, expected_features):
    """Изменение факта t и позже не должно менять строку признаков t."""
    for i in sorted({0, len(raw_current)//2, len(raw_current)-1}):
        changed = raw_current.copy()
        changed.loc[changed.index[i:], 'trips'] *= 2
        changed.loc[changed.index[i:], 'temp'] = 0.0
        other = build(changed, raw_history)
        cols = [c for c in frame.columns if c.startswith(('lag_', 'roll_')) or c.endswith('_lag_1')]
        np.testing.assert_allclose(frame.loc[i, cols].astype(float), other.loc[i, cols].astype(float), rtol=0, atol=0)
    schema = model.named_steps['prep'].get_feature_names_out().tolist()
    assert schema == expected_features, 'D-10: схема модели изменилась'
