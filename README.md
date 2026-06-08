# Прогноз дефицита курьеров на дарксторах

Регрессионная задача: для каждого даркстора спрогнозировать на будущую неделю
число курьеров, которых нужно **дополнительно нанять** (дефицит). Метрика — **WAPE**.

> **Лучший результат на LB (top 5): WAPE 0.178** (с baseline 0.215, улучшение ≈17%).

---

## Данные

Данные соревнования не выкладываются (лицензия Kaggle). Ниже — схема, чтобы код был понятен.

| Файл | Описание |
|---|---|
| `train.csv` / `test.csv` | Целевые строки: `calendar_dt` (понедельник недели), `store_id`, `target` (дефицит; в test отсутствует) |
| `facts.csv` | Фактические показатели стора по неделям (лагированные): заказы, доступные курьеры, курьеры со сменами, текучесть (`fact_staff_churn`), опоздания, маркетинговые расходы |
| `shifts_prediction.csv` | Прогнозы сервиса: `predicted_staff_value`, `predicted_num_orders`, `predicted_load_factor` |

Доп. поля: `city_nm` (город), `store_lifetime_in_days` (возраст стора).
Особенность таргета: ~30% наблюдений с `target = 0` (zero-inflated).

---

## Подход

**Time-based валидация.** Тест — одна будущая неделя, поэтому валидация = rolling CV
на двух последних известных неделях (10.11 и 17.11.2025). Случайный split давал
расхождение с LB ~0.015, rolling CV — ~0.008.

**Feature engineering:**
- Лаги и роллинги (1, 2, 4 недели; mean/std за 4 недели) — строятся из **полной истории**, а не только из train, чтобы покрыть сторы с короткой историей.
- Лаги по таргету (`target_lag1/2`, `target_roll4_mean/max`) и тренды.
- Сигналы дефицита: разрыв план/факт (`staff_gap_*`), текучесть (`churn_rate`), отказ от смен (`courier_no_show_rate`).
- Календарь праздников РФ: выходные на неделе, дни до/после праздника, флаги пред-/постпраздничной недели.
- Агрегаты по городу (считаются только по train — без утечки).

**Ансамбль:**
- `CatBoost(loss='MAE')` — seed-bag из 5 сидов, главная модель (MAE напрямую оптимизирует числитель WAPE).
- `LightGBM(objective='tweedie')` — хорошо работает на zero-inflated таргете.
- `XGBoost(objective='reg:absoluteerror')`.
- Гиперпараметры — Optuna (цель = средний WAPE по фолдам rolling CV); веса бленда подбираются на OOF-предсказаниях.

---

## Прогресс по LB

| Этап | LB WAPE |
|---|---|
| Baseline (CatBoost + LightGBM, random split) | 0.2146 |
| Time-based CV + MAE + бленд | 0.2002 |
| Без калибровки | 0.1989 |
| Tweedie + Optuna | 0.1936 |
| + тренды и календарь | 0.1868 |
| + XGBoost + seed-bag CatBoost | 0.1808 |
| Округление прогноза | **0.1781** |

**Основные приросты дали:** time-based валидация (починила корреляцию OOF↔LB),
календарные фичи и тренды, XGBoost MAE (сильнейшая одиночная модель, OOF 0.172),
seed-bag CatBoost (снизил дисперсию).

---

## Структура

```
courier-deficit/
├── README.md
├── requirements.txt
└── notebooks/
    └── courier-deficit-notebook.ipynb
```

## Запуск

```bash
pip install -r requirements.txt
jupyter notebook notebooks/ecom-reg-intern.ipynb
```

Данные нужно положить в `data/` (структуру см. в разделе «Данные»).

## Стек

Python, pandas, NumPy, CatBoost, LightGBM, XGBoost, Optuna, scipy, matplotlib.
