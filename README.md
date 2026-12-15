# MLP на табличных данных: эксперименты и ансамбль с CatBoost

Учебный проект по прогнозированию удовлетворённости пассажиров авиаперелётом.
Собрана своя MLP на PyTorch: `nn.Module`, `DataLoader` и цикл обучения.
Проверены изменения архитектуры, предобработки и обучения, затем MLP сравнена
с CatBoost и их смесью на одинаковых фолдах.

**Итог — ансамбль 50% MLP + 50% CatBoost: OOF ROC AUC 0.958489, public 0.95795, private 0.95883.**

- Соревнование: [Predicting Airline Satisfaction — S6E10](https://www.kaggle.com/competitions/playground-series-s6e10).
- Задача: бинарная классификация, целевой столбец `satisfaction`.
- Метрика: ROC AUC, больше — лучше.
- В submission записывается вероятность класса 1 для каждого `id`.
- [Блокнот с кодом, пояснениями и выводами](%D0%9A%D0%BE%D0%BF%D0%B8%D1%8F_%D0%B1%D0%BB%D0%BE%D0%BA%D0%BD%D0%BE%D1%82%D0%B0_%22study_notebook_improve_mlp_for_table_data_%28HW1%29_ipynb%22.ipynb).

## Валидация

Используется `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
У MLP и CatBoost одинаковые train/validation-индексы. Предобработка MLP
обучается только на train-части своего фолда.

Каждый OOF-прогноз получен моделью, которая не обучалась на соответствующей строке.
Основная оценка для выбора — **ROC AUC по всем OOF-прогнозам**.
Прогноз test усредняется по пяти моделям каждого семейства.
В финальных запусках training seed равен `42`; ансамбля по сидам нет.

`mean_fold_auc` — среднее пяти отдельных AUC, `std_fold_auc` — их разброс.
Среднее по фолдам и общий OOF AUC могут различаться.
В новых экспериментах выполнен один training seed, поэтому `std_seed_auc`
остаётся пустым: разброс между инициализациями ещё не измерен.

## Архитектура MLP

В финальном сравнении используется конфигурация `COMBINED_30_RECHECK`:

```text
Подготовленные признаки
  → Linear(d, 128) → LayerNorm → ReLU → Dropout(0.1)
  → Linear(128, 64) → LayerNorm → ReLU → Dropout(0.1)
  → Linear(64, 32)  → LayerNorm → ReLU → Dropout(0.1)
  → Linear(32, 1)
  → logit
```

`d` — число столбцов после предобработки. При предсказании logit преобразуется
в вероятность через sigmoid. Функция потерь — `BCEWithLogitsLoss`.

| Параметр | Значение |
|---|---|
| Оптимизатор | Adam |
| Learning rate | 0.001 |
| Weight decay | 0 |
| Batch size | 1024 |
| Максимум эпох | 30 |
| Early stopping | По validation AUC, patience=5, min_delta=1e-5 |
| Scheduler | Не используется |

Числовые признаки заполняются медианой и масштабируются через `StandardScaler`.
Категории и рейтинги кодируются через one-hot; пропуски категорий заполняются
самым частым значением. Для пропуска в задержке прибытия добавляется индикатор.
Статистики и категории для преобразований определяются внутри train-части фолда.
Внешние строки данных в финальную MLP не добавляются.

## Эксперименты

В первой серии проверялись число эпох, learning rate, batch size, scheduler,
ширина и глубина сети, активации, нормализация, регуляризация и признаки.
Полная история находится в [all_experiments.csv](results/rework/all_experiments.csv).

Несколько опорных результатов первого запуска:

| Эксперимент | OOF ROC AUC |
|---|---:|
| BASELINE_10 | 0.956423 |
| DEEP | 0.956781 |
| RATINGS_ONEHOT | 0.956854 |
| EARLY_STOPPING | 0.956935 |
| COMBINED_30 | 0.957539 |

OOF-прогнозы старого `COMBINED_30` не сохранились. Для сравнения с CatBoost
его конфигурация была обучена повторно под именем `COMBINED_30_RECHECK`.
Старые и новые измерения различаются столбцом `source`:
`previous_run` и `rework`.

### Дополнительные проверки комбинированной MLP

Варианты сравниваются с `COMBINED_30_RECHECK` на тех же фолдах и seed=42.

| Эксперимент | Изменение относительно контроля | OOF ROC AUC | Изменение AUC |
|---|---|---:|---:|
| COMBINED_30_RECHECK | Контроль | 0.957504 | — |
| COMBO_DROP005 | Dropout 0.05 вместо 0.1 | 0.957517 | +0.000013 |
| COMBO_ADAMW | AdamW и weight_decay=1e-4 | 0.957539 | +0.000035 |
| COMBO_FREQ | Частоты категорий по train-части фолда | 0.957607 | +0.000102 |

У `COMBO_FREQ` лучший результат среди новых MLP на одном seed.
Проверка на дополнительных сидах не запускалась (`CONFIRM_NEW_CANDIDATE=False`),
поэтому улучшение осталось предварительным. Для финального сравнения
и смеси сохранена контрольная `COMBINED_30_RECHECK`.

В `COMBO_ADAMW` оптимизатор и weight decay меняются вместе.
Для отдельного вывода об оптимизаторе потребуется контрольный Adam
с таким же weight decay.

Реальные запуски записаны в [seed_comparison.csv](results/rework/seed_comparison.csv),
их число и сводные метрики — в [seed_summary.csv](results/rework/seed_summary.csv).

## CatBoost и смесь моделей

CatBoost обучается на исходных числовых и категориальных признаках,
без масштабирования и без добавления внешних строк.
Параметры: глубина `6`, до `2000` итераций, learning rate `0.05`,
функция потерь `Logloss`, выбор лучшей итерации по validation AUC,
early stopping после `150` итераций без улучшения, seed `42`.
Сохранённый запуск выполнен на GPU.

Для ансамбля проверены веса MLP `0.25`, `0.50` и `0.75`:

```python
p_blend = weight * p_mlp + (1 - weight) * p_catboost
```

Усредняются вероятности, затем по ним заново считается AUC.
Вес `1` соответствует отдельной MLP, вес `0` — отдельному CatBoost.

### Финалисты

| Модель | OOF ROC AUC | Public score | Private score | CSV |
|---|---:|---:|---:|---|
| MLP: COMBINED_30_RECHECK | 0.957504 | 0.95721 | 0.95813 | [submission_mlp.csv](results/rework/submission_mlp.csv) |
| CatBoost | 0.958272 | 0.95781 | 0.95868 | [submission_catboost.csv](results/rework/submission_catboost.csv) |
| **50% MLP + 50% CatBoost** | **0.958489** | **0.95795** | **0.95883** | [submission_blend.csv](results/rework/submission_blend.csv) |

CV-оценки взяты из [model_comparison.csv](results/rework/model_comparison.csv),
public/private — со [скриншота страницы Submissions](screenshots/submissions.png).
В таблице сравнения также сохранены все пять fold AUC и результаты остальных весов.

Финальный вариант выбран по максимальному OOF ROC AUC среди MLP и смесей
с её участием. CatBoost используется как ориентир и компонент ансамбля.
Public/private score служат для отчёта после выбора по CV.

Смесь 50/50 улучшила OOF AUC относительно MLP на **0.000985**,
относительно CatBoost — на **0.000217**. Выбор веса на той же CV может
немного завышать оценку победителя; устойчивость небольшого прироста
требует отдельной проверки.

![Результаты отправок на Kaggle](screenshots/submissions.png)

## Какой файл выбран для отправки

**[submission.csv](results/rework/submission.csv) — точная копия
[submission_blend.csv](results/rework/submission_blend.csv): 50% MLP + 50% CatBoost.**

Это зафиксировано в [final_report.json](results/rework/final_report.json).
Соответствие каждого финалиста его CSV и контрольной сумме находится
в [finalists.csv](results/rework/finalists.csv).

## Структура репозитория

```text
.
├── README.md
├── files_manifest.csv
├── *.ipynb                          # код, пояснения и сохранённые выводы
├── screenshots/
│   └── submissions.png
└── results/rework/
    ├── all_experiments.csv          # история и новые запуски
    ├── previous_results.csv         # метрики первого запуска
    ├── seed_comparison.csv
    ├── seed_summary.csv
    ├── model_comparison.csv         # MLP, CatBoost и проверенные смеси
    ├── finalists.csv                # соответствие моделей и CSV
    ├── final_report.json
    ├── report.md
    ├── submission_mlp.csv
    ├── submission_catboost.csv
    ├── submission_blend.csv
    ├── submission.csv
    ├── learning_experiments/        # config, fold metrics, история эпох MLP
    └── catboost/                    # config и fold metrics CatBoost
```

## Запуск в Google Colab

1. Открыть блокнот проекта в Colab и выбрать среду с GPU.
2. Подготовить библиотеки: PyTorch, NumPy, pandas, scikit-learn,
   matplotlib, seaborn, CatBoost, Kaggle API и kagglehub.
   Недостающие пакеты устанавливаются в ячейках блокнота.
3. Подключить файлы соревнования `train.csv`, `test.csv`, `sample_submission.csv`.
   В текущих путях они находятся в `/content/data`.
   Ключи Kaggle задаются через Colab Secrets.
4. Начальная загрузка также читает исходный датасет
   `/content/data/binary-aviation-satisfaction-129k/data.csv`.
   Нужно подключить этот файл или сделать его чтение условным при отсутствии.
   В финальных конфигурациях `extra_data=False`, поэтому его строки
   не добавляются в обучение.
5. Для загрузки прошлых метрик скачать
   [previous_results.csv](results/rework/previous_results.csv),
   загрузить его в Colab и изменить путь в разделе 11:

   ```python
   HISTORY_FILE = Path('/content/previous_results.csv')
   ```

6. Выполнить подготовку данных и определения из разделов **1–9**.
   Для повтора новых экспериментов перейти к разделу **11 и далее**.
   Историческую лестницу из раздела 10 повторять необязательно.
7. В `EXTRA_EXPERIMENTS` выбрать дополнительные проверки:

   ```python
   EXTRA_EXPERIMENTS = ['COMBO_DROP005', 'COMBO_ADAMW', 'COMBO_FREQ']
   ```

   Проверка новых кандидатов на дополнительных сидах включается отдельно
   через `CONFIRM_NEW_CANDIDATE=True`.
8. Выполнить обучение CatBoost, сравнение смесей и экспорт.
   Новые результаты сохраняются на Drive в `/content/drive/MyDrive/HW1_rework`.

Для просмотра готовых результатов обучение повторять не требуется.
Загрузка CSV с метриками восстанавливает только таблицу:
переменные `train`, `folds` и массивы прогнозов из неё не появляются.
Версии библиотек и устройство могут влиять на точное совпадение повторного запуска.

## Сохранение прогнозов

Блокнот сохраняет OOF и test-прогнозы финалистов в файлы
`submission_*_predictions.npz`. Вместе с ними записываются ID строк,
target и номера фолдов. Модели CatBoost сохраняются отдельно в `.cbm`.
Эти артефакты собираются в отдельный `artifacts.zip` и не входят в обычную историю Git.

CSV с метриками достаточно для просмотра отчёта.
Для повторного расчёта смеси без обучения нужны сохранённые массивы прогнозов.

## Выводы

- Комбинация one-hot рейтингов, трёх скрытых слоёв, LayerNorm, Dropout
  и ранней остановки дала более высокий OOF AUC, чем исходный baseline.
  Этот результат относится к сочетанию приёмов.
- В новых проверках лучший AUC MLP получен с частотами категорий.
  Разница небольшая, а повторов по сидам нет, поэтому вариант остался кандидатом.
- Лучший результат среди проверенных финалистов дала смесь 50/50.
  Она выбрана по OOF AUC; отдельные прогнозы MLP, CatBoost и смеси сохранены
  под разными именами.
