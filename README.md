# Fake News Classification on WELFake

Здесь я решаю задачу бинарной классификации новостей на `fake` / `real` на датасете WELFake.

Проект собран как обычная учебная цепочка:

1. [EDA.ipynb](./EDA.ipynb)
2. [baseline.ipynb](./baseline.ipynb)
3. [improvements.ipynb](./improvements.ipynb)
4. [hyperparam_tuning.ipynb](./hyperparam_tuning.ipynb)

Подробные графики и промежуточные выводы оставлены в ноутбуках. Здесь я держу только структуру проекта, основные результаты и команды для запуска.

## Задача

- Нужно по тексту новости определить, относится ли она к `fake news`.
- Target: `label`
- `1` = fake
- `0` = real
- Основной текстовый признак: `content = title + text`

## Датасет

- Источник: [WELFake Dataset on Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)
- Если локального CSV нет, код скачивает его через зеркало Zenodo
- Основной путь: `data/WELFake_Dataset.csv`

## Структура

- [EDA.ipynb](./EDA.ipynb): разбор сырого корпуса
- [baseline.ipynb](./baseline.ipynb): простая отправная точка без финальной очистки
- [improvements.ipynb](./improvements.ipynb): очистка данных, ablation и сравнение более сильных классических моделей
- [hyperparam_tuning.ipynb](./hyperparam_tuning.ipynb): настройка лучшей классической модели
- [welfake_utils.py](./welfake_utils.py): загрузка датасета, сборка `content`, базовые утилиты
- [text_experiments.py](./text_experiments.py): CV-оценка, top-features, tuning search
- [run_glove_model.py](./run_glove_model.py): отдельный запуск с усредненными GloVe-эмбеддингами
- [run_transformer_model.py](./run_transformer_model.py): CLI для BERT / RoBERTa / DeBERTa / DistilBERT и optional Longformer
- [run_transformer_inference.py](./run_transformer_inference.py): inference-only сценарий для внешних fine-tuned checkpoint-ов и zero-shot моделей
- [compare_transformers.py](./compare_transformers.py): сбор результатов по transformer artifacts
- [requirements.txt](./requirements.txt): зависимости проекта
- [Makefile](./Makefile): короткие команды для основных запусков
- [FINAL_CHECKLIST.md](./FINAL_CHECKLIST.md): финальная самопроверка проекта

## Запуск

Установка зависимостей:

```bash
python -m pip install -r requirements.txt
```

Основные команды:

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

Те же команды есть в [Makefile](./Makefile).

## Reproducibility

- Random seed: `42`
- Основные метрики: `F1`, `ROC-AUC`, `accuracy`, `precision`, `recall`
- Основная схема оценки для classical NLP: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Ноутбуки сейчас сохранены с outputs
- Для быстрых ноутбучных запусков используется `sample_size=12000`
- В EDA используется `sample_size=20000`
- Сохраненный transformer dry-run использует `sample_size=1000`, `max_length=256`, `batch_size=4`

Версии Python:

- `python` в shell: `3.8.8`
- Jupyter kernel, через который исполнялись ноутбуки: `3.12.2`

Чтобы не ловить расхождения по окружению, лучше собирать один свежий Python `3.10+` и ставить зависимости заново из `requirements.txt`.

## Что показал EDA

Источник: [EDA.ipynb](./EDA.ipynb)

- Пропуски в `title` и `text` есть, но их немного, так что `fillna("")` здесь достаточно.
- Классы на сэмпле близки к балансу, поэтому `StratifiedKFold` выглядит естественным выбором.
- Текстов короче `10` слов мало, так что этот фильтр скорее убирает шум, чем сильно перекраивает выборку.
- Exact duplicates по `content` есть, поэтому перед финальными сравнениями их лучше убирать.
- Есть и near-duplicates, то есть часть новостей в корпусе очень похожа по содержанию.
- Одна только длина текста дает слабый или умеренный сигнал, основная разница между классами скорее лексическая.
- По униграммам, биграммам и log-frequency ratio видно, что `TF-IDF` и n-grams здесь действительно имеют смысл.
- Тексты часто длинные, поэтому transformer-модели здесь интересны как отдельная ветка сравнения.

## Baseline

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

Что тут важно:

- даже raw baseline заметно лучше `DummyClassifier`
- мешок слов уже очень хорошо работает на этой задаче
- baseline нужен именно как нормальная точка отсчета для следующих шагов

## Improvements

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

Что помогло:

- сама обработанная выборка делает сравнение аккуратнее
- у `TF-IDF` хорошо сработала комбинация `stop_words`, `min_df/max_df`, `sublinear_tf`
- `class_weight=balanced` дал небольшой, но реальный прирост

Что не помогло:

- одни только биграммы без остальных ограничений оказались слабее control

Сравнение классических моделей на одной strong TF-IDF конфигурации:

| Model | F1 | ROC-AUC | Accuracy | Delta F1 vs control |
|---|---:|---:|---:|---:|
| `sgd_hinge_strong_tfidf` | 0.9502 | 0.9897 | 0.9501 | +0.0312 |
| `linear_svc_strong_tfidf` | 0.9501 | 0.9900 | 0.9500 | +0.0311 |
| `svd_mlp_strong_tfidf` | 0.9438 | 0.9874 | 0.9437 | +0.0248 |
| `sgd_logloss_strong_tfidf` | 0.9335 | 0.9832 | 0.9330 | +0.0145 |
| `logreg_strong_tfidf` | 0.9318 | 0.9826 | 0.9313 | +0.0128 |
| `complement_nb_strong_tfidf` | 0.8769 | 0.9481 | 0.8764 | -0.0422 |

Вывод по этому шагу:

- улучшение относительно baseline есть, и оно не сводится к замене одной модели на другую
- заметная часть прироста пришла из более сильной TF-IDF настройки
- среди untuned classical моделей лучше всего выглядят `SGDClassifier(loss="hinge")` и `LinearSVC`

## Hyperparameter Tuning

Источник: [hyperparam_tuning.ipynb](./hyperparam_tuning.ipynb)

Артефакты:

- [artifacts/cv/tuning_top10.csv](./artifacts/cv/tuning_top10.csv)
- [artifacts/cv/tuning_best_params.json](./artifacts/cv/tuning_best_params.json)
- [artifacts/cv/tuned_cv.csv](./artifacts/cv/tuned_cv.csv)

Здесь я донастраивал только `TF-IDF + LinearSVC`.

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

Что важно не потерять:

- в `improvements.ipynb` untuned `SGD hinge` и `LinearSVC` идут почти вровень
- tuning пока сделан только для `LinearSVC`
- отдельным следующим шагом можно так же проверить tuning для `SGD hinge`

## Transformer Experiments

Код:

- [run_transformer_model.py](./run_transformer_model.py)
- [run_transformer_inference.py](./run_transformer_inference.py)
- [compare_transformers.py](./compare_transformers.py)

Поддерживаемые модели одним и тем же CLI:

- `distilbert-base-uncased`
- `bert-base-uncased`
- `roberta-base`
- `microsoft/deberta-v3-small`
- `microsoft/deberta-v3-base`
- `allenai/longformer-base-4096` как optional long-text experiment

Что реально сохранено:

- dry-run для DistilBERT:
  [artifacts/transformer/distilbert-base-uncased_20260604T184016Z/dry_run_summary.json](./artifacts/transformer/distilbert-base-uncased_20260604T184016Z/dry_run_summary.json)
- внешний fine-tuned checkpoint на WELFake:
  [artifacts/transformer_inference/checkpoint_chathurab1120_bert-fake-news-detector_20260604T192717Z/metrics.json](./artifacts/transformer_inference/checkpoint_chathurab1120_bert-fake-news-detector_20260604T192717Z/metrics.json)
- zero-shot прогон через NLI-модель:
  [artifacts/transformer_inference/zero-shot_MoritzLaurer_DeBERTa-v3-base-mnli-fever-anli_20260604T192717Z/metrics.json](./artifacts/transformer_inference/zero-shot_MoritzLaurer_DeBERTa-v3-base-mnli-fever-anli_20260604T192717Z/metrics.json)

Статус:

- загрузка данных, токенизация и сбор batch проверены
- полноценный fine-tuning в этом окружении не запускался, потому что нет GPU
- train-режим скрипта честно останавливается с понятным сообщением, если CUDA недоступна
- inference-only сценарий уже проверен на CPU без дообучения

Быстрый ориентир по внешним моделям:

- `chathurab1120/bert-fake-news-detector`: `accuracy=1.00`, `F1=1.00`, `ROC-AUC=1.00` на `40` eval-объектах из `sample_size=200`
- `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` в zero-shot режиме: `accuracy=0.55`, `F1=0.00`, `ROC-AUC=0.7374` на `20` eval-объектах из `sample_size=100`

Как это стоит читать:

- первый результат нельзя считать независимым финальным benchmark, потому что checkpoint уже обучен на WELFake
- zero-shot здесь полезен скорее как внешний ориентир и sanity check, а не как конкурент tuned classical модели

Почему эта ветка вообще нужна:

- в отличие от `BoW` / `TF-IDF`, BERT-like модели дают contextual embeddings
- для длинных новостей это может быть полезно, потому что смысл зависит не только от отдельных токенов
- обратная сторона в том, что обычные BERT-like модели режут текст по `max_length`, поэтому длина входа здесь действительно часть эксперимента

## Additional Neural Baseline: GloVe

Источник: [run_glove_model.py](./run_glove_model.py), артефакт [artifacts/glove/metrics.json](./artifacts/glove/metrics.json)

| Model | F1 | ROC-AUC | Accuracy |
|---|---:|---:|---:|
| `glove-wiki-gigaword-100_avg_logreg` | 0.8227 | 0.9093 | 0.8400 |

Этот результат заметно слабее лучших classical TF-IDF моделей. Артефакт остался от отдельного быстрого запуска; в самом `metrics.json` не записан `sample_size`, поэтому его лучше читать как дополнительный ориентир, а не как идеально оформленный финальный benchmark.

## Final Comparison

Ниже собраны основные реально сохраненные результаты:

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

- Transformer fine-tuning в текущем окружении не доведен до метрик, потому что нет GPU.
- Tuning пока отдельно оформлен только для `LinearSVC`; `SGD hinge` еще стоит проверить.
- GloVe-артефакт сохранен по метрикам корректно, но без полного run-config в самом `metrics.json`.
- Локально проект запускался в смешанной среде Python `3.8` / Jupyter kernel `3.12`; для чистого воспроизведения лучше собрать одно новое окружение.

## Next Steps

- Прогнать хотя бы один полноценный GPU-запуск для `distilbert-base-uncased` или `roberta-base`.
- Сравнить tuned `LinearSVC` с tuned `SGD hinge`.
- При наличии ресурсов проверить `Longformer` или более длинный `max_length` для длинных новостей.
- Привести legacy GloVe-артефакт к тому же уровню логирования, что и transformer CLI.
