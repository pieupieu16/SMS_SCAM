.PHONY: ci test test-fast verify-weights lint run pitch

ci:
	bash scripts/run_ci_local.sh

verify-weights:
	python3 scripts/ci_verify_weights.py

lint:
	python3 -m compileall -q app scripts tests
	python3 -m flake8 app tests scripts/ci_verify_weights.py --count --select=E9,F63,F7,F82 --show-source --statistics

test:
	PYTHONPATH=. python3 -m pytest tests/ -v

test-fast:
	PYTHONPATH=. python3 -m pytest -m "not real_weights" tests/ -v

run:
	python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
