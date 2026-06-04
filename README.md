# Fake News Classification on WELFake

Бинарная классификация новостей на `fake` / `real` по датасету WELFake.

Проект собран как последовательность шагов:

1. [EDA.ipynb](./EDA.ipynb)
2. [baseline.ipynb](./baseline.ipynb)
3. [improvements.ipynb](./improvements.ipynb)
4. [hyperparam_tuning.ipynb](./hyperparam_tuning.ipynb)

Подробные объяснения и графики оставлены в ноутбуках. В README только итоговая структура, основные результаты и команды для воспроизводимости.

## Постановка задачи

- Цель: по тексту новости определить, относится ли она к `fake news`.
- Target: `label`
- `1` = fake
- `0` = real
- Основной текстовый признак: `content = title + text`

## Датасет

- Источник: [WELFake Dataset on Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)
- В коде используется автоматическая загрузка CSV через зеркало Zenodo, если файла нет локально
- Базовый путь: `data/WELFake_Dataset.csv`

## Структура

- [EDA.ipynb](./EDA.ipynb): разведочный анализ сырого корпуса
- [baseline.ipynb](./baseline.ipynb): честный raw baseline на простых классических моделях
- [improvements.ipynb](./improvements.ipynb): очистка данных, ablation и расширенный пул классических моделей
- [hyperparam_tuning.ipynb](./hyperparam_tuning.ipynb): tuning одной классической ветки
- [welfake_utils.py](./welfake_utils.py): загрузка датасета, сборка `content`, базовые утилиты
- [text_experiments.py](./text_experiments.py): CV-оценка, извлечение top-features, tuning search
- [run_glove_model.py](./run_glove_model.py): отдельный сценарий с усредненными GloVe-эмбеддингами
- [run_transformer_model.py](./run_transformer_model.py): универсальный CLI для BERT / RoBERTa / DeBERTa / DistilBERT и optional Longformer
- [run_transformer_inference.py](./run_transformer_inference.py): inference-only сценарий для внешних fine-tuned checkpoint-ов и zero-shot моделей
- [compare_transformers.py](./compare_transformers.py): сборка общей таблицы по `artifacts/transformer/*/metrics.json`
- [requirements.txt](./requirements.txt): зависимости проекта
- [Makefile](./Makefile): короткие команды для запуска основных шагов
- [FINAL_CHECKLIST.md](./FINAL_CHECKLIST.md): финальная проверка проекта

## запуск

Установка зависимостей:

```bash
python -m pip install -r requirements.txt
```

По шагам:

```bash
jupyter nbconvert --to notebook --execute --inplace EDA.ipynb
jupyter nbconvert --to notebook --execute --inplace baseline.ipynb
jupyter nbconvert --to notebook --execute --inplace improvements.ipynb
jupyter nbconvert --to notebook --execute --inplace hyperparam_tuning.ipynb
python run_glove_model.py
python run_transformer_model.py --model-name distilbert-base-uncased --sample-size 1000 --batch-size 4 --dry-run
python run_transformer_inference.py --mode checkpoint --model-name chathurab1120/bert-fake-news-detector --sample-size 200 --max-length 256 --batch-size 8
python run_transformer_inference.py --mode zero-shot --model-name MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli --sample-size 100 --max-length 256 --batch-size 1 --candidate-labels "real news" "fake news"
python compare_transformers.py --artifacts-dir artifacts/transformer --output-path artifacts/transformer/comparison.csv
```

То же самое есть в [Makefile](./Makefile).

## параметры

- Random seed: `42`
- Основные метрики: `F1`, `ROC-AUC`, `accuracy`, `precision`, `recall`
- Основная схема оценки для classical NLP: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Ноутбуки сейчас исполнены и сохранены с outputs
- Для быстрых ноутбучных экспериментов используется `sample_size=12000`
- EDA использует `sample_size=20000`
- Transformer dry-run, который реально сохранен в артефактах, использует `sample_size=1000`, `max_length=256`, `batch_size=4`

Версии Python:

- `python` в shell: `3.8.8`
- локальный Jupyter kernel, через который исполнялись ноутбуки: `3.12.2`

Для чистого воспроизводимого окружения лучше использовать один свежий Python `3.10+` и заново поставить зависимости из `requirements.txt`.

## EDA выводы

Источник: [EDA.ipynb](./EDA.ipynb)

- Пропуски в `title` и `text` есть, но их доля небольшая; простое `fillna("")` выглядит достаточным.
- Классы на сэмпле близки к балансу, поэтому `StratifiedKFold` подходит естественно.
- Коротких текстов `<10` слов немного; этот фильтр выглядит как аккуратное удаление шумных объектов, а не как агрессивная чистка.
- Exact duplicates по `content` есть, поэтому их лучше убирать до финальных сравнений.
- Есть и кандидаты в near-duplicates, то есть часть корпуса может содержать переупаковки близких новостей.
- Длина текста сама по себе дает только умеренный сигнал; основной источник качества, скорее всего, лексический.
- По униграммам, биграммам и log-frequency ratio классы различаются заметно, поэтому `TF-IDF` и n-grams здесь оправданы.
- Тексты длинные, так что transformer-модели имеют смысл как отдельная contextual baseline / comparison branch.

## Результаты бейзлайна

Источник: [baseline.ipynb](./baseline.ipynb), артефакт [artifacts/cv/baseline_cv.csv](./artifacts/cv/baseline_cv.csv)

Условия:

- raw / minimally prepared data
- без удаления коротких текстов
- без удаления дубликатов
- `sample_size=12000`

| Model | F1 | ROC-AUC | Accuracy | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `count_logreg` | 0.9379 | 0.9727 | 0.9359 | 0.9352 | 0.9407 |
| `tfidf_logreg` | 0.9223 | 0.9741 | 0.9192 | 0.9125 | 0.9323 |
| `hashing_logreg` | 0.9039 | 0.9641 | 0.8997 | 0.8910 | 0.9172 |
| `dummy_most_frequent` | 0.6794 | 0.5000 | 0.5144 | 0.5144 | 1.0000 |

Что из этого важно:

- даже raw baseline сильно лучше `DummyClassifier`
- простой мешок слов уже очень силен на этой задаче
- baseline нужен именно как нижняя граница для следующих шагов, а не как финальная версия решения

## Улучшения

Источник: [improvements.ipynb](./improvements.ipynb)

Артефакты:

- [artifacts/cv/improvements_ablation_cv.csv](./artifacts/cv/improvements_ablation_cv.csv)
- [artifacts/cv/improvements_cv.csv](./artifacts/cv/improvements_cv.csv)

Что меняется в данных:

- `fillna` для `title` и `text`
- `content = title + text`
- фильтр `word_count >= 10`
- удаление exact duplicates по `content`

Лучшая конфигурация в ablation-блоке:

| Experiment | Changed Component | F1 | ROC-AUC | Delta F1 vs control |
|---|---|---:|---:|---:|
| `tfidf_bigrams_df_sublinear_balanced_logreg` | `class_weight=balanced` поверх strong TF-IDF | 0.9324 | 0.9828 | +0.0133 |
| `tfidf_bigrams_df_sublinear_logreg` | `sublinear_tf` | 0.9318 | 0.9826 | +0.0128 |
| `tfidf_bigrams_df_sublinear_selectk_logreg` | `SelectKBest(chi2)` | 0.9270 | 0.9796 | +0.0080 |
| `tfidf_bigrams_df_sublinear_svd_logreg` | `TruncatedSVD(300)` | 0.9245 | 0.9780 | +0.0055 |
| `tfidf_bigrams_df_logreg` | `stop_words + min_df/max_df` | 0.9218 | 0.9746 | +0.0028 |
| `control_tfidf_logreg` | none | 0.9190 | 0.9739 | +0.0000 |
| `tfidf_bigrams_logreg` | `ngram_range=(1,2)` alone | 0.9116 | 0.9706 | -0.0074 |

Что помогло по текущему прогону:

- processed dataset сам по себе помогает сделать сравнение честнее
- у `TF-IDF` полезно сочетание `stop_words`, `min_df/max_df`, `sublinear_tf`
- `class_weight=balanced` дал небольшой, но реальный прирост

Что не выглядело убедительно:

- голые биграммы без остальных ограничений оказались слабее control

Сравнение пулов классических моделей на одной strong TF-IDF конфигурации:

| Model | F1 | ROC-AUC | Accuracy | Delta F1 vs control |
|---|---:|---:|---:|---:|
| `sgd_hinge_strong_tfidf` | 0.9502 | 0.9897 | 0.9501 | +0.0312 |
| `linear_svc_strong_tfidf` | 0.9501 | 0.9900 | 0.9500 | +0.0311 |
| `svd_mlp_strong_tfidf` | 0.9438 | 0.9874 | 0.9437 | +0.0248 |
| `sgd_logloss_strong_tfidf` | 0.9335 | 0.9832 | 0.9330 | +0.0145 |
| `logreg_strong_tfidf` | 0.9318 | 0.9826 | 0.9313 | +0.0128 |
| `complement_nb_strong_tfidf` | 0.8769 | 0.9481 | 0.8764 | -0.0422 |

Итог по improvements:

- прогресс относительно baseline есть и он не сводится к “просто другой модели”
- заметная часть улучшения приходит из более сильной TF-IDF-конфигурации
- среди untuned classical моделей сильнее всего выглядят `SGDClassifier(loss="hinge")` и `LinearSVC`

## Hyperparameter Tuning

Источник: [hyperparam_tuning.ipynb](./hyperparam_tuning.ipynb)

Артефакты:

- [artifacts/cv/tuning_top10.csv](./artifacts/cv/tuning_top10.csv)
- [artifacts/cv/tuning_best_params.json](./artifacts/cv/tuning_best_params.json)
- [artifacts/cv/tuned_cv.csv](./artifacts/cv/tuned_cv.csv)

Сейчас материализован именно tuning ветки `TF-IDF + LinearSVC`.

Лучшие параметры:

- `classifier__C = 6.5412`
- `vectorizer__max_df = 0.95`
- `vectorizer__min_df = 10`
- `vectorizer__ngram_range = (1, 2)`
- `vectorizer__sublinear_tf = True`

Итоговый CV после tuning:

| Model Branch | F1 | ROC-AUC | Accuracy |
|---|---:|---:|---:|
| tuned `TF-IDF + LinearSVC` | 0.9532 | 0.9912 | 0.9578 |

Важно:

- на текущем `improvements.ipynb` untuned `SGD hinge` и `LinearSVC` идут очень близко
- tuning пока выполнен только для ветки `LinearSVC`
- отдельный следующий шаг, который еще не сделан, это аналогичный tuning для `SGD hinge`

## Transformer Experiments

Код:

- [run_transformer_model.py](./run_transformer_model.py)
- [compare_transformers.py](./compare_transformers.py)

Поддерживаемые модели одним и тем же CLI:

- `distilbert-base-uncased`
- `bert-base-uncased`
- `roberta-base`
- `microsoft/deberta-v3-small`
- `microsoft/deberta-v3-base`
- `allenai/longformer-base-4096` как optional long-text experiment

Что реально сохранено сейчас:

- успешный dry-run для DistilBERT:
  [artifacts/transformer/distilbert-base-uncased_20260604T184016Z/dry_run_summary.json](./artifacts/transformer/distilbert-base-uncased_20260604T184016Z/dry_run_summary.json)
- внешний fine-tuned checkpoint на WELFake:
  [artifacts/transformer_inference/checkpoint_chathurab1120_bert-fake-news-detector_20260604T192717Z/metrics.json](./artifacts/transformer_inference/checkpoint_chathurab1120_bert-fake-news-detector_20260604T192717Z/metrics.json)
- zero-shot прогон через NLI-модель:
  [artifacts/transformer_inference/zero-shot_MoritzLaurer_DeBERTa-v3-base-mnli-fever-anli_20260604T192717Z/metrics.json](./artifacts/transformer_inference/zero-shot_MoritzLaurer_DeBERTa-v3-base-mnli-fever-anli_20260604T192717Z/metrics.json)

Статус:

- загрузка данных, токенизация и сбор batch проверены
- полноценный fine-tuning в этом окружении не запускался, потому что нет GPU
- скрипт в train-режиме честно завершает работу с понятным сообщением, если CUDA недоступна
- отдельный inference-only сценарий уже проверен на CPU без дообучения

Быстрый ориентир по внешним моделям:

- `chathurab1120/bert-fake-news-detector`: `accuracy=1.00`, `F1=1.00`, `ROC-AUC=1.00` на `40` eval-объектах из `sample_size=200`
- `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` в zero-shot режиме: `accuracy=0.55`, `F1=0.00`, `ROC-AUC=0.7374` на `20` eval-объектах из `sample_size=100`

Как это читать:

- первый результат нельзя считать независимым финальным benchmark, потому что checkpoint уже обучен на WELFake
- zero-shot здесь полезен скорее как sanity check и внешний ориентир, а не как конкурент tuned classical модели

Почему эта ветка нужна:

- в отличие от `BoW` / `TF-IDF`, BERT-like модели используют contextual embeddings
- для длинных новостей это потенциально важно, потому что смысл зависит не только от отдельных токенов, но и от контекста
- обратная сторона: обычные BERT-like модели режут текст по `max_length`, поэтому выбор `max_length` и optional `Longformer` здесь действительно часть эксперимента, а не просто техническая настройка

## Additional Neural Baseline: GloVe

Источник: [run_glove_model.py](./run_glove_model.py), артефакт [artifacts/glove/metrics.json](./artifacts/glove/metrics.json)

| Model | F1 | ROC-AUC | Accuracy |
|---|---:|---:|---:|
| `glove-wiki-gigaword-100_avg_logreg` | 0.8227 | 0.9093 | 0.8400 |

Это заметно слабее лучших classical TF-IDF моделей. Артефакт сохранился от отдельного быстрого запуска; в самом `metrics.json` не записан `sample_size`, так что этот результат стоит читать как дополнительный ориентир, а не как идеально оформленный финальный benchmark.

## Final Comparison

Таблица ниже собирает вместе основные реально сохраненные результаты:

| Stage | Model / Branch | F1 | ROC-AUC | Accuracy | Status |
|---|---|---:|---:|---:|---|
| raw baseline | `count_logreg` | 0.9379 | 0.9727 | 0.9359 | executed |
| processed control | `control_tfidf_logreg` | 0.9190 | 0.9739 | 0.9180 | executed |
| best ablation | `tfidf_bigrams_df_sublinear_balanced_logreg` | 0.9324 | 0.9828 | 0.9319 | executed |
| best untuned classical pool | `sgd_hinge_strong_tfidf` | 0.9502 | 0.9897 | 0.9501 | executed |
| tuned classical branch | tuned `TF-IDF + LinearSVC` | 0.9532 | 0.9912 | 0.9578 | executed |
| GloVe branch | `glove-wiki-gigaword-100_avg_logreg` | 0.8227 | 0.9093 | 0.8400 | executed, legacy artifact |
| transformer branch | `distilbert-base-uncased` | n/a | n/a | n/a | dry-run only |

## Limitations

- Transformer fine-tuning в текущем окружении не материализован в метрики, потому что нет GPU.
- Ветка tuning сейчас оформлена только для `LinearSVC`; `SGD hinge` стоит проверить отдельно.
- GloVe-артефакт сохранен корректно по метрикам, но без полного run-config в самом `metrics.json`.
- Локально проект запускался в смешанной среде Python `3.8` / Jupyter kernel `3.12`; для чистого воспроизведения лучше собрать одно новое окружение.

## Next Steps

- Прогнать хотя бы один полноценный GPU-запуск для `distilbert-base-uncased` или `roberta-base`.
- Сравнить tuned `LinearSVC` с tuned `SGD hinge`.
- При наличии ресурсов проверить `Longformer` или более длинный `max_length` для длинных новостей.
- Привести legacy GloVe-артефакт к тому же уровню логирования, что и transformer CLI.
