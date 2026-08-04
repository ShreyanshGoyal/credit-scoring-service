.PHONY: all data train serve test lint docker clean

all: lint test

data:
	python scripts/generate_data.py

train: data
	python src/training/train.py

serve:
	uvicorn src.serving.app:app --host 127.0.0.1 --port 8000 --reload

test:
	PYTHONPATH=. pytest tests/

lint:
	ruff check src/ tests/ scripts/

docker: train
	docker build -t credit-scoring-service:latest .

clean:
	rm -rf data/*.csv artifacts/* .pytest_cache/
