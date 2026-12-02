.PHONY: download etl audit baseline test lint all

download:
	uv run python -m attempt_lab.data.download

etl:
	uv run python -m attempt_lab.data.etl

audit:
	uv run python -m attempt_lab.analysis.audit

baseline:
	uv run --locked --extra modeling python -m attempt_lab.models.naive

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

all: download etl audit test lint
