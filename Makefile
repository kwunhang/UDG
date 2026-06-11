PYTHON ?= python3
CMAKE ?= cmake
BUILD_JOBS ?= 8

.PHONY: build run prepare-nasdaq check clean

build:
	$(CMAKE) -S USG -B USG/build
	$(CMAKE) --build USG/build -j $(BUILD_JOBS)

run:
	$(PYTHON) run_experiment.py

prepare-nasdaq:
	$(PYTHON) create_dataset_usg.py --dataset nsqadq --query_semantics both --k 20 --num_threads 16

check: build
	./USG/build/benchmark/test_usg_interval_relation_mapping
	$(PYTHON) run_experiment.py --dry-run
	$(PYTHON) run_experiment.py --dataset nsqadq --relation overlap --dry-run

clean:
	$(CMAKE) -E rm -rf USG/build Hi-PNG/bin perf logs data/usg_data __pycache__
