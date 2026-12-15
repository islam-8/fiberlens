PY ?= python3
export PYTHONPATH := src

.PHONY: help install test validate validate-quick examples figures clean

help:
	@echo "make install         pip install -e .[plots]   (optional: everything also runs straight from the checkout)"
	@echo "make test            run the unit/scenario tests (about 5 s)"
	@echo "make validate        full Monte-Carlo validation, writes results/ (about 2 min)"
	@echo "make validate-quick  smoke test of the validation harness (about 10 s)"
	@echo "make examples        regenerate the synthetic example traces and acceptance reports"
	@echo "make figures         regenerate docs/images/*.png"
	@echo "make clean           remove generated files"

install:
	$(PY) -m pip install -e ".[plots]"

test:
	$(PY) -m unittest discover -s tests

validate:
	$(PY) -m fiberlens validate run --outdir results

validate-quick:
	$(PY) -m fiberlens validate run --quick --outdir results-quick

examples:
	sh scripts/make_examples.sh

figures:
	$(PY) scripts/make_figures.py

clean:
	rm -rf results results-quick build dist *.egg-info src/*.egg-info .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
