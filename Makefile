.PHONY: download etl audit baseline strength strength-figure monotonic structural attempt-context attempt-calibration cold-bodyweight attempt-longitudinal test lint all

download:
	uv run python -m attempt_lab.data.download

etl:
	uv run python -m attempt_lab.data.etl

audit:
	uv run python -m attempt_lab.analysis.audit

baseline:
	uv run --locked --extra modeling python -m attempt_lab.models.naive

strength:
	uv run --locked python -m attempt_lab.eval.strength

strength-figure: strength
	uv run --locked python -m attempt_lab.analysis.strength

monotonic: strength
	uv run --locked --extra modeling python -m attempt_lab.eval.monotonic

structural: strength
	uv run --locked python -m attempt_lab.eval.structural

attempt-context: strength
	uv run --locked --extra modeling python -m attempt_lab.eval.attempt_context

attempt-calibration:
	uv run --locked --extra modeling python -m attempt_lab.eval.attempt_calibration

cold-bodyweight:
	uv run --locked --extra modeling python -m attempt_lab.eval.cold_bodyweight

attempt-longitudinal: strength
	uv run --locked --extra modeling python -m attempt_lab.eval.longitudinal

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

all: download etl audit test lint
