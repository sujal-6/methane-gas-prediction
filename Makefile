	.PHONY: install lint fmt typecheck test train evaluate serve dashboard

install:
	pip install -e ".[serve,dashboard,dev]"
	pre-commit install

lint:
	ruff check .
	ruff format --check .

fmt:
	ruff check --fix .
	ruff format .

typecheck:
	mypy

test:
	pytest -m "not slow"

train:
	methane train --config configs/default.yaml

evaluate:
	methane evaluate --config configs/default.yaml --model tcn

serve:
	methane serve --host 0.0.0.0 --port 8000

dashboard:
	streamlit run src/methane_prediction/dashboard/app.py