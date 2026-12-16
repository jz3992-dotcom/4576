PY ?= python
CONFIG ?= configs/config.yaml

.PHONY: all data dataset replicate extend test lint clean

# One command: raw files in data/raw -> panel -> three models -> tables and figures.
all: dataset replicate

# Optional: download CRSP and the risk-free rate from WRDS (asks for a WRDS login).
data:
	$(PY) scripts/01_get_data.py --config $(CONFIG)

# datashare.csv (3.8 GB) is converted to parquet once, then the panel is built.
dataset:
	test -f data/raw/datashare.parquet || $(PY) scripts/00_csv_to_parquet.py
	$(PY) scripts/02_build_dataset.py --config $(CONFIG)

replicate:
	$(PY) scripts/03_replicate.py --config $(CONFIG)

extend:
	$(PY) scripts/04_extend.py --config $(CONFIG)

test:
	$(PY) -m pytest -q

lint:
	ruff check src scripts tests

# Deletes generated results only; raw and processed data are kept.
clean:
	find results -type f ! -name .gitkeep -delete
