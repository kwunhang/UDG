# Unified Dominance Graph for Interval-Predicate Approximate Nearest Neighbor Search

This repository contains the method code and experiment runner for Unified Dominance Graph for Interval-Predicate
Approximate Nearest Neighbor Search. 

Check out our papers to learn more:\
[**Unified Dominance Graph for Interval-Predicate Approximate Nearest Neighbor Search**](https://arxiv.org/abs/2606.24204)

## Layout

```text
USG/                  C++ method implementation and benchmark binaries
data_collect/         vector, interval, and workload-generation utilities
Hi-PNG/               auxiliary ground-truth/PostFilter source subset
create_dataset_usg.py USG workload and ground-truth generator
run_experiment.py     compact method-only USG runner
```

Notebooks, plots, logs, paper result artifacts, private Git metadata, generated
data, and external baseline repositories are excluded.

## Requirements

- CMake 3.14 or newer
- C++17 compiler with OpenMP
- Python 3 with `numpy`

The public datasets are not bundled. Generate them locally with
`create_dataset_usg.py`.

## Build

```bash
make build
```

This builds the USG interval binaries under `USG/build/benchmark/`.

## Prepare Data

Default SIFT workload:

```bash
python create_dataset_usg.py \
  --dataset sift-128-euclidean \
  --query_semantics both \
  --k 20 \
  --num_threads 16
```

Other public datasets use the same command with a different dataset name:

```bash
python create_dataset_usg.py --dataset deep-image-96-angular --query_semantics both --k 20 --num_threads 16
python create_dataset_usg.py --dataset dbpedia-openai-1000k-angular --query_semantics both --k 20 --num_threads 16
```

Generated workloads and ground truth are written to `data/usg_data/` and are
ignored by Git.

## Run Experiments

Default run: SIFT, overlap and containment.

```bash
python run_experiment.py
```

Useful variants:

```bash
python run_experiment.py --dataset deep --relation overlap
python run_experiment.py --dataset dbpedia --relation contain
python run_experiment.py --dataset nsqadq --bucket s1pct
python run_experiment.py --dataset nsqadq --bucket s10pct --relation overlap
```

To build, prepare, and run from one command:

```bash
python run_experiment.py --build --prepare-data
```

Preview commands without executing:

```bash
python run_experiment.py --dry-run
```

Results are written under `perf/`.

## Acknowledgements

USG builds on the segment-graph implementation ideas and source structure from
[SeRF](https://github.com/rutgers-db/SeRF). The workload-generation and
ground-truth path uses auxiliary source adapted from
[Hi-PNG](https://github.com/PUITAR/Hi-PNG). We acknowledge both upstream
projects in this supplement; the proposed method code for this submission is
under `USG/`.
