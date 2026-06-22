.PHONY: install train infer test lint tensorboard clean

install:
	pip install -r requirements.txt
	pre-commit install

train:
	python -m src.train

infer:
	python -m src.infer

test:
	pytest -v

lint:
	ruff check .
	ruff format --check .

tensorboard:
	tensorboard --logdir logs

clean:
	rm -rf logs/* data/MNIST .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
