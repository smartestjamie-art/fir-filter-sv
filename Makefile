# One-command flow: design -> simulate -> verify -> plot
PY ?= python3
SIM ?= icarus

.PHONY: all design test plot clean

all: test plot

design:
	$(PY) scripts/design_filter.py --out-dir build

test:
	SIM=$(SIM) $(PY) -m pytest -v tests/test_runner.py

plot:
	$(PY) scripts/plot_results.py

clean:
	rm -rf build results/*.png tests/__pycache__ model/__pycache__ .pytest_cache
