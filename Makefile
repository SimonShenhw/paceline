.PHONY: help install dev fmt lint type test cov clean

help:
	@echo "make install   install runtime deps (editable)"
	@echo "make dev       install dev+ml+geo+viz extras and pre-commit hooks"
	@echo "make fmt       ruff format"
	@echo "make lint      ruff check"
	@echo "make type      mypy"
	@echo "make test      pytest fast suite"
	@echo "make cov       pytest with coverage"
	@echo "make clean     remove caches and build artifacts"

install:
	pip install -e ".[ml]"

dev:
	pip install -e ".[dev,ml,geo,viz]"
	pre-commit install

fmt:
	ruff format .

lint:
	ruff check .

type:
	mypy

test:
	pytest -m "not slow and not gpu and not network"

cov:
	pytest --cov=paceline --cov-report=term --cov-report=html

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
