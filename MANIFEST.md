# Supplement Manifest

## Included

- `USG/`: proposed method source and CMake benchmark targets.
- `run_experiment.py`: compact method-only public runner, defaulting to SIFT.
- `create_dataset_usg.py`, `create_dataset.py`, `generate_overlap_gt.py`:
  dataset, workload, and ground-truth generation entrypoints.
- `data_collect/`: vector IO and interval/workload utilities.
- `Hi-PNG/`: trimmed auxiliary source for ground-truth/PostFilter support.
- `scripts/prepare_nsqadq_dataset.py`: optional Stage-1 Nasdaq embedding
  regeneration helper.

## Excluded

- `.git/` and private remote metadata.
- External baseline repositories.
- Large Nasdaq/NSQADQ Stage-1 embeddings and train intervals under
  `data/nsqadq/`; upload them separately or add them later with Git LFS.
- Generated workloads and ground truth under `data/usg_data/`.
- `perf/`, `logs/`, notebooks, plots, and paper result artifacts.
- Generated build directories and Python caches.
