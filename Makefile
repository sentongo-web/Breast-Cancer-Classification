.PHONY: install data train evaluate api app docker clean test

install:
	pip install -r requirements.txt

data:
	python -c "from src.data.synthetic_generator import AUROASyntheticGenerator; AUROASyntheticGenerator(42).generate(output_dir='data/raw')"

train:
	python scripts/train.py --trials 30

train-fast:
	python scripts/train.py --trials 10 --no-fusion

evaluate:
	python scripts/train.py --trials 5 --no-fusion

api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

app:
	streamlit run app/streamlit_app.py

mlflow-ui:
	mlflow ui --backend-store-uri mlruns --port 5000

docker-build:
	docker build -t aurora-bc-classifier .

docker-run:
	docker-compose up

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

clean:
	rm -rf models/*.pkl reports/figures/*.png mlruns/ __pycache__ .pytest_cache

init-dvc:
	dvc init
	dvc run -n generate_data
