# Лабораторные работы 1–5. Классические алгоритмы машинного обучения

Жиденко Виктория Александровна, группа М8О-407Б-23.

Пять лабораторных по одной паре задач: классификация функции щитовидной железы и прогноз удельной цены жилья. В каждой работе есть бейзлайн `sklearn`, улучшенный бейзлайн и собственная реализация алгоритма на NumPy. Отдельный ноутбук сравнивает все семейства моделей.

## Данные

| Задача | Набор | Что предсказываем | Почему этот набор |
| --- | --- | --- | --- |
| Классификация | [UCI Thyroid Disease](https://archive.ics.uci.edu/dataset/102/thyroid+disease), файл `new-thyroid` | normal / hyper / hypo по 5 анализам крови | Законченная клиническая задача, 215 пациентов, пропусков нет, все признаки числовые — расстояние в KNN осмысленно |
| Регрессия | [Real Estate Valuation](https://archive.ics.uci.edu/dataset/477/real+estate+valuation) (Yeh, 2018, CC BY 4.0) | цена единицы площади, 10 000 TWD/пин | Реальная оценка жилья в Синьдяне по возрасту дома, метро и окружению, 414 сделки, пропусков нет |

Файлы лежат в `data/`. Идентификатор строки жилья не используется как признак.

## Метрики

- Классификация: основная метрика **F1-macro**. Класс normal — около 70% выборки, поэтому accuracy завышает качество. Рядом считаются balanced accuracy, accuracy и F1-weighted.
- Регрессия: основная метрика **RMSE** (те же единицы, что и цена). Рядом MAE и R².

Разбиение общее для всех работ: 75/25, `random_state=42`, для классификации стратифицированное. Гиперпараметры выбираются 5-fold кросс-валидацией только на обучении.

## Структура

```
README.md
requirements.txt
data/                          исходные таблицы
src/models.py                  KNN, линейная и логистическая регрессия, дерево, лес, бустинг
src/data_utils.py              загрузка, одинаковое разбиение, новые признаки
src/metrics.py                 метрики и кросс-валидация
notebooks/lab1_knn.ipynb
notebooks/lab2_linear_logistic.ipynb
notebooks/lab3_decision_tree.ipynb
notebooks/lab4_random_forest.ipynb
notebooks/lab5_gradient_boosting.ipynb
notebooks/comparison.ipynb     сводка по всем алгоритмам
results/                       json с метриками, его пишет каждый ноутбук
```

В каждой кодовой ячейке есть комментарий, что она считает. Реализация алгоритма вставлена в ноутбук и продублирована в `src/models.py`.

Лабораторная 1 закрывает пункт методички про выбор данных и метрик. Лабораторные 2–5 повторяют пункты 2–4: бейзлайн, улучшение, собственная реализация и та же улучшенная подготовка данных. Ноутбук `comparison.ipynb` — требуемое сравнение всех алгоритмов.

## Как запустить

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/lab1_knn.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/lab2_linear_logistic.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/lab3_decision_tree.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/lab4_random_forest.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/lab5_gradient_boosting.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/comparison.ipynb
```

Ноутбуки уже выполнены, таблицы и графики сохранены в выходах ячеек. Порядок важен для сравнения: `comparison.ipynb` читает `results/lab*.json`.

## Что улучшали

- KNN и линейные модели: `StandardScaler`, потому что расстояние и скалярное произведение зависят от масштаба.
- Щитовидная железа: отношение тироксина к трийодтиронину и логарифм TSH.
- Жильё: `log1p` расстояния до метро — у признака длинный правый хвост.
- Деревья, лес и бустинг: глубина, размер листа, число деревьев и шаг бустинга. Масштаб им почти не нужен.
- Классификация: `class_weight='balanced'` там, где модель это поддерживает.

Собственный лес и бустинг используют меньше деревьев, чем sklearn: реализация на чистом Python. Бустинг классификации сделан как one-vs-rest с логистической потерей, а не как мультиномиальный бустинг sklearn. Оба отличия прямо написаны в ноутбуках.

