.PHONY: eda baseline improvements tuning transformer-dry-run transformer-inference-checkpoint transformer-inference-zero-shot compare-transformers

eda:
	jupyter nbconvert --to notebook --execute --inplace EDA.ipynb

baseline:
	jupyter nbconvert --to notebook --execute --inplace baseline.ipynb

improvements:
	jupyter nbconvert --to notebook --execute --inplace improvements.ipynb

tuning:
	jupyter nbconvert --to notebook --execute --inplace hyperparam_tuning.ipynb

transformer-dry-run:
	python run_transformer_model.py --model-name distilbert-base-uncased --sample-size 1000 --batch-size 4 --dry-run

transformer-inference-checkpoint:
	python run_transformer_inference.py --mode checkpoint --model-name chathurab1120/bert-fake-news-detector --sample-size 200 --max-length 256 --batch-size 8

transformer-inference-zero-shot:
	python run_transformer_inference.py --mode zero-shot --model-name MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli --sample-size 100 --max-length 256 --batch-size 1 --candidate-labels "real news" "fake news"

compare-transformers:
	python compare_transformers.py --artifacts-dir artifacts/transformer --output-path artifacts/transformer/comparison.csv
