.PHONY: download etl audit baseline strength strength-figure strength-v2 strength-v2-figure monotonic structural attempt-context attempt-calibration cold-bodyweight attempt-longitudinal load-response attempt-capacity attempt-v2 attempt-v2-figure attempt-s1v2 attempt-effort attempt-reliability smooth-response model-alternatives attempt-small-jump attempt-recency attempt-blend sequence-net planner-correction planner-correction-figure test lint all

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

strength-v2: strength
	uv run --locked --extra modeling python -m attempt_lab.eval.strength_v2

strength-v2-figure: strength-v2
	uv run --locked python -m attempt_lab.analysis.strength_v2_figure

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

load-response:
	uv run --locked --extra modeling python -m attempt_lab.eval.load_response

attempt-capacity:
	uv run --locked --extra modeling python -m attempt_lab.eval.capacity

attempt-v2:
	uv run --locked --extra modeling python -m attempt_lab.eval.attempt_v2

attempt-v2-figure: attempt-v2
	uv run --locked --extra modeling python -m attempt_lab.analysis.attempt_v2_figure

attempt-s1v2: strength-v2
	uv run --locked --extra modeling python -m attempt_lab.eval.attempt_stage1_v2

planner-correction:
	uv run --locked --extra modeling python -m attempt_lab.eval.planner_correction

planner-correction-figure: planner-correction
	uv run --locked python -m attempt_lab.analysis.planner_correction_figure

attempt-effort:
	uv run --locked --extra modeling python -m attempt_lab.eval.attempt_effort

attempt-reliability:
	uv run --locked --extra modeling python -m attempt_lab.eval.attempt_reliability

smooth-response:
	uv run --locked --extra modeling python -m attempt_lab.eval.smooth_response

model-alternatives:
	uv run --locked --extra modeling python -m attempt_lab.eval.model_alternatives

attempt-small-jump:
	uv run --locked --extra modeling python -m attempt_lab.eval.training_tweaks --experiment small-jump

attempt-recency:
	uv run --locked --extra modeling python -m attempt_lab.eval.training_tweaks --experiment recency

attempt-blend:
	uv run --locked --extra modeling python -m attempt_lab.eval.training_tweaks --experiment blend

sequence-net:
	uv run --locked --extra modeling --extra sequence python -m attempt_lab.eval.sequence_net

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

all: download etl audit test lint
