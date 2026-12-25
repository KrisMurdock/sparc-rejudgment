.PHONY: install test lint check paper clean

install:
	python -m pip install -e ".[dev]"

test:
	python -m unittest discover -s tests -q

lint:
	ruff check sparc tests

check: lint test

paper:
	./scripts/build_paper.sh

clean:
	rm -rf build dist .pytest_cache .ruff_cache *.egg-info
