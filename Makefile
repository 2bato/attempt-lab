.PHONY: download etl audit test lint all

download:
	uv run python -m attempt_lab.data.download

etl:
	uv run python -m attempt_lab.data.etl

audit:
	uv run python -m attempt_lab.analysis.audit

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

all: download etl audit test lint
