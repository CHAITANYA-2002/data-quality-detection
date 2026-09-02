.DEFAULT_GOAL := help
PYTHON ?= python

.PHONY: help install install-dev lint format test cov profile train evaluate report scan serve docker clean

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install the package and its runtime dependencies
	$(PYTHON) -m pip install -e .

install-dev: ## Install with test, lint and plotting extras
	$(PYTHON) -m pip install -e ".[dev]"

lint: ## Run ruff
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format: ## Apply ruff formatting and autofixes
	$(PYTHON) -m ruff check --fix src tests
	$(PYTHON) -m ruff format src tests

test: ## Run the test suite
	$(PYTHON) -m pytest

cov: ## Run the test suite with a coverage report (fails under 80%)
	$(PYTHON) -m pytest --cov=dqd --cov-report=term-missing --cov-report=xml

profile: ## Profile the reference dataset against the contract
	$(PYTHON) -m dqd.cli profile

train: ## Train the detector and persist it to artifacts/
	$(PYTHON) -m dqd.cli train

evaluate: ## Print every evaluation table
	$(PYTHON) -m dqd.cli evaluate

report: ## Train, persist artifacts and regenerate every README figure
	$(PYTHON) -m dqd.cli report

scan: ## Scan a CSV: make scan FILE=path/to/data.csv
	$(PYTHON) -m dqd.cli scan $(FILE)

serve: ## Run the scoring API on http://127.0.0.1:8000
	$(PYTHON) -m dqd.cli serve

docker: ## Build the container image
	docker build -t dqd:latest .

clean: ## Remove caches and generated outputs
	rm -rf .pytest_cache .ruff_cache .coverage coverage.xml htmlcov build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name "*.egg-info" -prune -exec rm -rf {} +
