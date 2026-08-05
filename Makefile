.PHONY: all data train serve demo test lint docker clean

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
	ruff check src/ tests/ scripts/ deploy/

# The image trains its own model at build time, so no `train` prerequisite.
docker:
	docker build -t credit-scoring-service:latest .

demo: docker
	docker run --rm -p 8000:8000 credit-scoring-service:latest

clean:
	rm -rf data/*.csv artifacts/* .pytest_cache/
