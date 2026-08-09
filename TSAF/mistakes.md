# Анализ лабораторной работы TSAF - Ошибки и рекомендации

## Критические ошибки

### 1. Task 3.2.2 - Неп[removed for public release]ная настройка сезонности Prophet (cell-111)

**Проблема**: В задании требовалось "additive weekly seasonality" и "multiplicative yearly seasonality", но текущая реализация использует `seasonality_mode='multiplicative'` для всех сезонностей.

**Текущий код**:
```python
model_prophet = Prophet(
    seasonality_mode='multiplicative',
    yearly_seasonality=True,
    weekly_seasonality=True,
    ...
)
```

**Исправление**: Использовать `add_seasonality()` для явного указания режима каждой сезонности:
```python
model_prophet = Prophet(
    yearly_seasonality=False,  # Отключить автоматическую
    weekly_seasonality=False,  # Отключить автоматическую
    daily_seasonality=False,
    holidays=holidays_df
)

# Добавить сезонности с разными режимами
model_prophet.add_seasonality(name='weekly', period=7, fourier_order=3, mode='additive')
model_prophet.add_seasonality(name='yearly', period=365.25, fourier_order=10, mode='multiplicative')
```

---

### 2. Cross Validation для MSTL имеет только 1 fold (cell-149, cell-150)

**Проблема**: `cv_metrics_mstl.std()` показывает `nan`, что означает только одну точку данных. CV не репрезентативен.

**Причина**: Параметры CV (initial='730 days', period='90 days', horizon='365 days') с данными 2019-2021 (train) дают только 1 cutoff.

**Результат**:
```
Prophet CV RMSE (mean): 10806.71
MSTL CV RMSE (mean): 9933.31  # Только 1 значение!
```

**Исправление**: Уменьшить initial или horizon для получения большего числа folds:
```python
# Вариант 1: Уменьшить initial
df_cv = cross_validation(model, initial='365 days', period='90 days', horizon='365 days')

# Вариант 2: Уменьшить horizon
df_cv = cross_validation(model, initial='730 days', period='90 days', horizon='180 days')
```

---

### 3. MSTL не использует регрессоры (cell-137, cell-139)

**Проблема**: statsforecast MSTL с `trend_forecaster=AutoARIMA()` не передает внешние регрессоры во внутренний AutoARIMA.

**Текущий код**:
```python
sf = StatsForecast(
    models=[MSTL(
        season_length=[7, 365],
        trend_forecaster=AutoARIMA()
    )],
    freq='D'
)
```

**Исправление**: Использовать `statsforecast` версию AutoARIMA напрямую или другой подход для учета регрессоров:
```python
from statsforecast.models import AutoARIMA as SF_AutoARIMA

# Вариант 1: Использовать AutoARIMA напрямую с регрессорами
sf = StatsForecast(
    models=[SF_AutoARIMA()],
    freq='D'
)
# И передать регрессоры через exogenous параметры

# Вариант 2: Использовать MSTL без регрессоров (честно признать ограничение)
```

---

## Значительные ошибки

### 4. Уравнение ARIMAX написано неточно (cell-74)

**Текущий ответ**: Уравнение содержит ошибки в записи.

**П[removed for public release]ное уравнение для ARIMA(2,1,0) с регрессором**:
```
(1 - φ₁B - φ₂B²)(1-B)y_t = c + β·COVID_t + ε_t

Или в развернутом виде:
∆y_t = c + φ₁∆y_{t-1} + φ₂∆y_{t-2} + β·COVID_t + ε_t

Где с конкретными коэффициентами из summary:
∆y_t = 3.19 + 0.894·∆y_{t-1} + 0.093·∆y_{t-2} - 0.03·COVID_t + ε_t
```

---

### 5. Неполная интерпретация тестов остатков (cell-62)

**Проблема**: Ljung-Box тест показывает p-value = 0, что указывает на **сильную автокорреляцию** в остатках. Декомпозиция НЕ полностью успешна.

**Текущий ответ**: Слишком общий, не интерпретирует конкретные результаты.

**Исправление**:
```markdown
Результаты тестов:
1. **Ljung-Box (p-value = 0)**: Отвергаем H0 об отсутствии автокорреляции.
   Остатки имеют значительную автокорреляцию - декомпозиция неполная.

2. **ADF (p-value = 0.003)**: Отвергаем H0 о наличии единичного корня.
   Остатки стационарны - это хорошо.

3. **KPSS (p-value = 0.1)**: Не отвергаем H0 о стационарности.
   Подтверждает стационарность остатков.

Вывод: Остатки стационарны, но содержат автокорреляцию,
что указывает на неполностью извлеченные паттерны из данных.
```

---

### 6. Выбор модели не соответствует результатам на тесте (cell-154, cell-159)

**Проблема**: MSTL выбран как лучшая модель по CV, но на тестовых данных показывает значительно худший результат:

| Модель | CV RMSE | Test RMSE |
|--------|---------|-----------|
| Prophet | 10806.71 | 19558.64 |
| MSTL | 9933.31 | 33064.75 |

**Рекомендация**: В ответе нужно явно указать это противоречие и обосновать выбор. Возможно, Prophet был бы лучшим выбором для финального прогноза.

---

## Мелкие ошибки

### 7. Закомментированный assert (cell-92)

**Проблема**: Assert закомментирован, что указывает на несоответствие данных ожидаемым размерам.

```python
#assert train.shape == (1096, 7)  # Закомментировано
assert test.shape == (365, 7)
```

**Причина**: В исходных данных 1445 строк вместо 1461 (пропущены 16 дат).

**Рекомендация**: Добавить комментарий объясняющий причину или исправить assert:
```python
# Данные содержат 1445 строк (некоторые даты пропущены), а не 1461
assert train.shape == (1080, 7)  # Исправленное значение
```

---

### 8. Несовпадение длин массивов (cell-80)

**Проблема**: `trend_reg` имеет 1461 значение, а `regressors` - 1445. Используется срез, который может привести к несоответствию дат.

**Текущий код**:
```python
regressors['DAU'] = trend_reg.values[:len(regressors)]
```

**Рекомендация**: Использовать merge по датам для корректного соединения:
```python
# Создать DataFrame с трендом и датами
trend_df = pd.DataFrame({'ds': reg['dt'], 'DAU': trend_reg.values})

# Merge по датам
regressors = regressors.merge(trend_df, on='ds', how='left')
```

---

### 9. Неиспользуемая переменная `forecast_horizon` (cell-89)

**Проблема**: Переменная `forecast_horizon` создается, но потом используется `len(test)` напрямую.

**Рекомендация**: Использовать переменную консистентно:
```python
forecast_mstl = sf.predict(h=forecast_horizon, X_df=test_sf)
```

---

## Рекомендации по улучшению

1. **Добавить анализ пропущенных дат**: Выяснить, какие даты пропущены и почему.

2. **Улучшить Cross Validation**: Использовать больше folds для надежной оценки.

3. **Добавить визуализацию CV результатов**: Построить графики CV RMSE по cutoffs.

4. **Рассмотреть другие модели**: Например, XGBoost, LightGBM для сравнения.

5. **Добавить доверительные интервалы**: На финальных графиках показать uncertainty.

---

*Анализ выполнен: 2026-01-29*
