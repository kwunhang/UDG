import argparse
import csv
import json
import os
import subprocess
import shutil

import numpy as np

from data_collect.binary import fvecs_read, fvecs_save, ivecs_read, ivecs_save
from data_collect.interval_usg import (
    ADDITIONAL_RELATIONS,
    BOTH_AFTER,
    BOTH_BEFORE,
    CONTAIN,
    OVERLAP,
    QUERY_WITHIN_DATA,
    SUPPORTED_RELATIONS,
    build_bucket_report,
    bucketed_query_intervals,
    compute_interval_selectivity,
    make_base_intervals,
    paired_query_intervals,
    prepare_selectivity,
    semantics_selectivity_bucket_defs,
    selectivity_bucket_tag,
    set_selectivity_bucket_filter,
    summarize_query_selectivity,
    transform_intervals_for_relation,
)
from repo_paths import (
    DATA_DIR,
    REPO_ROOT,
    ensure_dir,
    ensure_hipng_binary,
)


HIPNG_REFERENCE_DATASETS = [
    "glove-200-angular",
    "sift-128-euclidean",
    "gist-960-euclidean",
    "fashion-mnist-784-euclidean",
    "deep-image-96-angular",
    "ucf-crime-4096-euclidean",
    "dbpedia-openai-1000k-angular",
]

NSQADQ_DATASET = "nsqadq-bge-base-768-euclidean"
STOCK_DATASET = "us-stock-384-euclidean"

REAL_TEMPORAL_DATASET_ALIASES = {
    "nasdaq": NSQADQ_DATASET,
    "nsqadq": NSQADQ_DATASET,
    "nsqadq-bge": NSQADQ_DATASET,
    NSQADQ_DATASET: NSQADQ_DATASET,
    "sp500": STOCK_DATASET,
    "s&p500": STOCK_DATASET,
    "s&p-500": STOCK_DATASET,
    "stock": STOCK_DATASET,
    "us-stock": STOCK_DATASET,
    STOCK_DATASET: STOCK_DATASET,
}

REAL_TEMPORAL_DATASETS = (NSQADQ_DATASET, STOCK_DATASET)


def build_train_distribution_name(args: argparse.Namespace) -> str:
  if args.train_length_distribution == "uniform":
    return (
        f"uniform-short-{args.base_max_len_ratio:.4f}-"
        f"{args.timeline_left}-{args.timeline_right}"
    )
  return (
      f"zipf-fullspan-{args.timeline_left}-{args.timeline_right}-mandelbrot-a{args.zipf_alpha:.4f}"
      f"-b{args.zipf_beta:.4f}-bins{args.zipf_bins}"
  )


def build_query_distribution_name(semantics: str,
                                  query_pairing: str,
                                  left: float,
                                  right: float) -> str:
  return f"usg-{semantics}-{query_pairing}-buckets-{left}-{right}"


def build_paired_bucket_distribution_name(semantics: str,
                                          bucket_tag: str,
                                          left: float,
                                          right: float) -> str:
  return f"usg-{semantics}-paired-bucket-{bucket_tag}-{left}-{right}"


def build_query_vector_path(usg_dir: str,
                            dataset: str,
                            train_dn: str,
                            query_dn: str) -> str:
  return os.path.join(usg_dir, ".".join([dataset, train_dn, query_dn, "test", "fvecs"]))


def build_query_interval_path(usg_dir: str,
                              dataset: str,
                              train_dn: str,
                              query_dn: str) -> str:
  return os.path.join(usg_dir, ".".join([dataset, train_dn, query_dn, "test", "itv"]))


def build_query_metadata_path(usg_dir: str,
                              dataset: str,
                              train_dn: str,
                              query_dn: str) -> str:
  return os.path.join(usg_dir, ".".join([dataset, train_dn, query_dn, "query_metadata", "csv"]))


def build_workload_manifest_path(usg_dir: str,
                                 dataset: str,
                                 train_dn: str,
                                 query_dn: str,
                                 semantics: str) -> str:
  return os.path.join(
      usg_dir,
      ".".join([dataset, train_dn, query_dn, semantics, "workload_manifest", "csv"]),
  )


def build_gt_path(usg_dir: str,
                  dataset: str,
                  train_dn: str,
                  query_dn: str,
                  semantics: str) -> str:
  return os.path.join(usg_dir, ".".join([dataset, train_dn, query_dn, semantics, "gt"]))


def build_transformed_train_interval_path(usg_dir: str,
                                          dataset: str,
                                          train_dn: str,
                                          semantics: str) -> str:
  return os.path.join(
      usg_dir,
      ".".join([dataset, train_dn, semantics, "contain-transform", "train", "itv"]),
  )


def build_transformed_query_interval_path(usg_dir: str,
                                          dataset: str,
                                          train_dn: str,
                                          query_dn: str,
                                          semantics: str) -> str:
  return os.path.join(
      usg_dir,
      ".".join([dataset, train_dn, query_dn, semantics, "contain-transform", "test", "itv"]),
  )


def meta_payload(args: argparse.Namespace,
                 dataset: str,
                 semantics: str,
                 n_base: int,
                 n_original_query: int,
                 n_query: int,
                 max_len: float,
                 timeline_left: float,
                 timeline_right: float,
                 train_dn: str,
                 query_dn: str,
                 query_sel: np.ndarray,
                 bucket_report: list[dict],
                 base_itv_file: str,
                 query_vec_file: str,
                 query_itv_file: str,
                 metadata_file: str,
                 gt_file: str,
                 legacy_gt_file: str | None,
                 paired_bucket_workloads: list[dict] | None = None,
                 workload_manifest_file: str | None = None,
                 source_info: dict | None = None,
                 validation: dict | None = None) -> dict:
  source_kind = (source_info or {}).get("kind", "synthetic")
  ratio_applied = (
      source_kind == "synthetic" and args.train_length_distribution == "uniform"
  )
  paths = {
      "base_itv": base_itv_file,
      "query_vec": query_vec_file,
      "query_itv": query_itv_file,
      "query_metadata": metadata_file,
      "gt": gt_file,
  }
  if legacy_gt_file is not None:
    paths["legacy_gt"] = legacy_gt_file
  if workload_manifest_file is not None:
    paths["workload_manifest"] = workload_manifest_file

  if source_kind == "real_temporal":
    train_length_distribution = {
        "name": "real_temporal_source",
        "length_support": "source_train_intervals",
        "source_base_interval_path": source_info["paths"]["base_itv"],
    }
  else:
    train_length_distribution = {
        "name": args.train_length_distribution,
        "length_support": "ratio_capped" if ratio_applied else "full_timeline",
    }
    if args.train_length_distribution == "uniform":
      train_length_distribution.update({
          "sampling": (
              "start/end rejection: "
              "start~Uniform(left,right), end~Uniform(start,right), "
              "accept min_len<=end-start<=max_len"
          ),
          "min_len_abs": 1.0,
      })
    else:
      train_length_distribution.update({
          "zipf_alpha": float(args.zipf_alpha),
          "zipf_beta": float(args.zipf_beta),
          "zipf_bins": int(args.zipf_bins),
          "bounded_sampling": "normalized CDF over [1, zipf_bins] with np.searchsorted",
      })

  payload = {
      "dataset": dataset,
      "semantics": semantics,
      "timeline": [timeline_left, timeline_right],
      "n_base": int(n_base),
      "n_original_query": int(n_original_query),
      "n_query": int(n_query),
      "gt_k": int(args.k),
      "query_pairing": args.query_pairing,
      "base_max_len_ratio": float(args.base_max_len_ratio),
      "base_max_len_ratio_applied": ratio_applied,
      "base_max_len_abs": float(max_len),
      "train_distribution_name": train_dn,
      "query_distribution_name": query_dn,
      "seed": {
          "base": int(args.seed),
          "overlap_query": int(args.seed + 1),
          "contain_query": int(args.seed + 2),
          "query_within_data_query": int(args.seed + 3),
          "both_before_query": int(args.seed + 4),
          "both_after_query": int(args.seed + 5),
      },
      "source": source_info or {"kind": "synthetic"},
      "train_length_distribution": train_length_distribution,
      "selectivity_buckets": semantics_selectivity_bucket_defs(semantics),
      "query_selectivity_summary": summarize_query_selectivity(query_sel),
      "bucket_report": bucket_report,
      "paths": paths,
  }
  if validation is not None:
    payload["validation"] = validation
  if paired_bucket_workloads is not None:
    payload["paired_bucket_workloads"] = paired_bucket_workloads
  return payload


def save_meta(meta_file: str, payload: dict) -> None:
  with open(meta_file, "w", encoding="utf-8") as fp:
    json.dump(payload, fp, indent=2)
  print(f"Saved selectivity meta: {meta_file}")


def vecs_meta(path: str) -> tuple[int, int]:
  file_size = os.path.getsize(path)
  with open(path, "rb") as fp:
    d_buf = fp.read(4)
  if len(d_buf) < 4:
    raise RuntimeError(f"Corrupted vecs header in {path}")
  dim = int.from_bytes(d_buf, byteorder="little", signed=True)
  if dim <= 0:
    raise RuntimeError(f"Invalid vecs dim in {path}: {dim}")
  row_bytes = 4 + 4 * dim
  if file_size % row_bytes != 0:
    raise RuntimeError(
        f"Corrupted vecs file {path}: size {file_size} is not divisible by row size {row_bytes}"
    )
  return file_size // row_bytes, dim


def save_query_metadata(metadata_file: str, rows: list[dict]) -> None:
  fieldnames = [
      "expanded_query_id",
      "original_query_id",
      "bucket",
      "target_selectivity",
      "actual_selectivity",
      "left",
      "right",
  ]
  with open(metadata_file, "w", encoding="utf-8", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
  print(f"Saved query row metadata: {metadata_file}")


def validate_query_metadata_file(metadata_file: str,
                                 row_meta: list[dict],
                                 query_itv: np.ndarray,
                                 query_sel: np.ndarray) -> None:
  with open(metadata_file, "r", encoding="utf-8", newline="") as fp:
    rows = list(csv.DictReader(fp))
  if len(rows) != len(row_meta) or len(rows) != query_itv.shape[0]:
    raise RuntimeError(
        f"Invalid query metadata rows in {metadata_file}: csv={len(rows)}, "
        f"metadata={len(row_meta)}, intervals={query_itv.shape[0]}"
    )
  for i, (saved, expected) in enumerate(zip(rows, row_meta)):
    for field in ["expanded_query_id", "original_query_id"]:
      if int(saved[field]) != int(expected[field]):
        raise RuntimeError(
            f"Query metadata {field} mismatch at row {i}: "
            f"csv={saved[field]}, expected={expected[field]}"
        )
    if saved["bucket"] != expected["bucket"]:
      raise RuntimeError(
          f"Query metadata bucket mismatch at row {i}: "
          f"csv={saved['bucket']}, expected={expected['bucket']}"
      )
    numeric_checks = [
        ("target_selectivity", float(expected["target_selectivity"])),
        ("actual_selectivity", float(query_sel[i])),
        ("left", float(query_itv[i, 0])),
        ("right", float(query_itv[i, 1])),
    ]
    for field, expected_value in numeric_checks:
      if not np.isclose(float(saved[field]), expected_value, rtol=1e-5, atol=1e-7):
        raise RuntimeError(
            f"Query metadata {field} mismatch at row {i}: "
            f"csv={saved[field]}, expected={expected_value}"
        )


def save_workload_manifest(manifest_file: str, rows: list[dict]) -> None:
  fieldnames = [
      "scope",
      "bucket",
      "bucket_tag",
      "semantics",
      "train_dn",
      "query_distribution_name",
      "query_vec",
      "query_itv",
      "query_metadata",
      "gt",
      "selectivity_meta",
      "query_rows",
      "actual_selectivity_min",
      "actual_selectivity_mean",
      "actual_selectivity_max",
  ]
  with open(manifest_file, "w", encoding="utf-8", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
      writer.writerow(row)
  print(f"Saved workload manifest: {manifest_file}")


def validate_workload_manifest_file(manifest_file: str,
                                    expected_rows: int) -> None:
  with open(manifest_file, "r", encoding="utf-8", newline="") as fp:
    rows = list(csv.DictReader(fp))
  if len(rows) != expected_rows:
    raise RuntimeError(
        f"Invalid workload manifest rows in {manifest_file}: "
        f"got {len(rows)}, expected {expected_rows}"
    )
  for row in rows:
    for field in ["query_vec", "query_itv", "query_metadata", "gt", "selectivity_meta"]:
      if row[field] and not os.path.exists(row[field]):
        raise RuntimeError(
            f"Workload manifest {manifest_file} points to missing {field}: {row[field]}"
        )


def bucket_for_selectivity(sel: float, semantics: str) -> dict:
  for bucket in semantics_selectivity_bucket_defs(semantics):
    if bucket["low"] <= sel < bucket["high"]:
      return bucket
  raise ValueError(f"No {semantics} selectivity bucket contains value {sel}")


def build_balanced_metadata(query_itv: np.ndarray,
                            query_sel: np.ndarray,
                            semantics: str) -> list[dict]:
  rows = []
  for i, (query_interval, actual_selectivity) in enumerate(zip(query_itv, query_sel)):
    bucket = bucket_for_selectivity(float(actual_selectivity), semantics)
    rows.append({
        "expanded_query_id": int(i),
        "original_query_id": int(i),
        "bucket": bucket["label"],
        "target_selectivity": float(bucket["target"]),
        "actual_selectivity": float(actual_selectivity),
        "left": float(query_interval[0]),
        "right": float(query_interval[1]),
    })
  return rows


def build_paired_metadata(query_itv: np.ndarray,
                          query_sel: np.ndarray,
                          q_count: int,
                          semantics: str) -> list[dict]:
  rows = []
  buckets = semantics_selectivity_bucket_defs(semantics)
  expected = q_count * len(buckets)
  if query_itv.shape[0] != expected or query_sel.shape[0] != expected:
    raise RuntimeError(
        f"Invalid paired {semantics} query rows: intervals={query_itv.shape[0]}, "
        f"selectivity={query_sel.shape[0]}, expected={expected}"
    )

  expanded_query_id = 0
  for bucket_idx, bucket in enumerate(buckets):
    start = bucket_idx * q_count
    stop = start + q_count
    for original_query_id, (query_interval, actual_selectivity) in enumerate(
        zip(query_itv[start:stop], query_sel[start:stop])
    ):
      rows.append({
          "expanded_query_id": int(expanded_query_id),
          "original_query_id": int(original_query_id),
          "bucket": bucket["label"],
          "target_selectivity": float(bucket["target"]),
          "actual_selectivity": float(actual_selectivity),
          "left": float(query_interval[0]),
          "right": float(query_interval[1]),
      })
      expanded_query_id += 1
  return rows


def print_bucket_report(semantics: str, bucket_report: list[dict]) -> None:
  print(f"{semantics} achieved selectivity by bucket:")
  for row in bucket_report:
    print(
        f"  {row['bucket']}: count={row.get('count_generated', row.get('count'))}, "
        f"min={row['achieved_min']}, mean={row['achieved_mean']}, max={row['achieved_max']}"
    )


def canonical_dataset_name(dataset: str) -> str:
  return REAL_TEMPORAL_DATASET_ALIASES.get(dataset.lower(), dataset)


def resolve_dataset_source_kind(args: argparse.Namespace, dataset: str) -> str:
  if args.dataset_source != "auto":
    return args.dataset_source
  return "real_temporal" if dataset in REAL_TEMPORAL_DATASETS else "synthetic"


def raw_vector_paths(data_dir: str, dataset: str) -> tuple[str, str]:
  return (
      os.path.join(data_dir, ".".join([dataset, "train", "fvecs"])),
      os.path.join(data_dir, ".".join([dataset, "test", "fvecs"])),
  )


def raw_vectors_exist(data_dir: str, dataset: str) -> bool:
  base_file, test_file = raw_vector_paths(data_dir, dataset)
  return os.path.exists(base_file) and os.path.exists(test_file)


def nsqadq_stage1_dir(args: argparse.Namespace, data_dir: str) -> str:
  return os.path.abspath(args.nsqadq_dir or os.path.join(data_dir, "nsqadq"))


def real_temporal_source_paths(args: argparse.Namespace,
                               data_dir: str,
                               dataset: str) -> dict:
  if dataset == NSQADQ_DATASET:
    stage1_dir = nsqadq_stage1_dir(args, data_dir)
    return {
        "kind": "real_temporal",
        "dataset_family": "nsqadq",
        "description": "NSQADQ/Nasdaq Stage-1 event embeddings and train intervals",
        "paths": {
            "base_vec": os.path.join(stage1_dir, f"{dataset}.train.fvecs"),
            "query_vec": os.path.join(stage1_dir, f"{dataset}.test.fvecs"),
            "base_itv": os.path.join(stage1_dir, f"{dataset}.train.itv"),
        },
        "query_interval_policy": "generated_selectivity_controlled",
    }

  if dataset == STOCK_DATASET:
    return {
        "kind": "real_temporal",
        "dataset_family": "sp500_stock",
        "description": "Hi-PNG S&P500/us-stock embeddings with 2024 price-range train intervals",
        "paths": {
            "base_vec": os.path.join(data_dir, f"{dataset}.train.fvecs"),
            "query_vec": os.path.join(data_dir, f"{dataset}.test.fvecs"),
            "base_itv": os.path.join(data_dir, f"{dataset}..train.itv"),
        },
        "ignored_source_query_interval_path": os.path.join(data_dir, f"{dataset}..test.itv"),
        "query_interval_policy": "generated_selectivity_controlled",
    }

  raise ValueError(f"Unsupported real temporal dataset: {dataset}")


def validate_required_files(paths: list[str], context: str) -> None:
  missing = [path for path in paths if not os.path.exists(path)]
  if missing:
    raise FileNotFoundError(
        f"Missing {context} file(s):\n  " + "\n  ".join(missing)
    )


def materialize_runner_alias(src: str, dst: str, force: bool) -> str:
  src_abs = os.path.abspath(src)
  dst_abs = os.path.abspath(dst)
  if src_abs == dst_abs:
    return dst_abs

  ensure_dir(os.path.dirname(dst_abs))
  if os.path.lexists(dst_abs):
    try:
      if os.path.samefile(src_abs, dst_abs):
        return dst_abs
    except OSError:
      pass
    src_rows, src_dim = vecs_meta(src_abs)
    dst_rows, dst_dim = vecs_meta(dst_abs)
    if not force:
      raise RuntimeError(
          f"Runner alias {dst_abs} already exists with rows={dst_rows}, dim={dst_dim}; "
          f"source has rows={src_rows}, dim={src_dim}, but it is not the same file. "
          "Pass --force to replace it."
      )
    os.remove(dst_abs)

  try:
    os.link(src_abs, dst_abs)
    print(f"Linked runner vector alias: {dst_abs} -> {src_abs}")
  except OSError:
    try:
      rel_src = os.path.relpath(src_abs, os.path.dirname(dst_abs))
      os.symlink(rel_src, dst_abs)
      print(f"Symlinked runner vector alias: {dst_abs} -> {rel_src}")
    except OSError:
      shutil.copyfile(src_abs, dst_abs)
      print(f"Copied runner vector alias: {dst_abs} <- {src_abs}")
  return dst_abs


def validate_interval_array(intervals: np.ndarray, path: str) -> None:
  if intervals.ndim != 2 or intervals.shape[1] != 2:
    raise RuntimeError(f"Invalid interval shape in {path}: {intervals.shape}, expected (*, 2)")
  if intervals.shape[0] == 0:
    raise RuntimeError(f"Interval file has no rows: {path}")
  if not np.all(np.isfinite(intervals)):
    raise RuntimeError(f"Interval file contains non-finite values: {path}")
  bad = np.flatnonzero(intervals[:, 1] < intervals[:, 0])
  if bad.size:
    raise RuntimeError(
        f"Interval file {path} has {bad.size} rows with right < left; "
        f"first bad row={int(bad[0])}"
    )


def validate_base_vectors_and_intervals(base_vec_file: str,
                                        base_itv_file: str) -> tuple[int, int]:
  base_rows, base_dim = vecs_meta(base_vec_file)
  itv_rows, itv_dim = vecs_meta(base_itv_file)
  if itv_dim != 2:
    raise RuntimeError(f"Invalid base interval dim in {base_itv_file}: got {itv_dim}, expected 2")
  if base_rows != itv_rows:
    raise RuntimeError(
        f"Base vector/interval row mismatch: vectors={base_rows}, intervals={itv_rows}"
    )
  return int(base_rows), int(base_dim)


def validate_selectivity_meta_file(meta_file: str,
                                   expected_dataset: str,
                                   expected_semantics: str,
                                   expected_n_base: int,
                                   expected_n_query: int,
                                   expected_k: int,
                                   expected_metadata_file: str) -> None:
  with open(meta_file, "r", encoding="utf-8") as fp:
    payload = json.load(fp)
  checks = [
      ("dataset", payload.get("dataset"), expected_dataset),
      ("semantics", payload.get("semantics"), expected_semantics),
      ("n_base", int(payload.get("n_base", -1)), int(expected_n_base)),
      ("n_query", int(payload.get("n_query", -1)), int(expected_n_query)),
      ("gt_k", int(payload.get("gt_k", -1)), int(expected_k)),
  ]
  for field, got, expected in checks:
    if got != expected:
      raise RuntimeError(
          f"Invalid selectivity meta {field} in {meta_file}: got {got}, expected {expected}"
      )
  if payload.get("paths", {}).get("query_metadata") != expected_metadata_file:
    raise RuntimeError(f"Selectivity meta query_metadata path mismatch in {meta_file}")
  total = 0
  for row in payload.get("bucket_report", []):
    total += int(row.get("count_generated", row.get("count", 0)) or 0)
  if total != expected_n_query:
    raise RuntimeError(
        f"Selectivity meta bucket count mismatch in {meta_file}: got {total}, "
        f"expected {expected_n_query}"
    )


def resolve_datasets(args: argparse.Namespace) -> list[str]:
  if args.dataset_group is None:
    return [canonical_dataset_name(args.dataset)]

  if args.dataset_group == "hipng-reference":
    return HIPNG_REFERENCE_DATASETS.copy()

  if args.dataset_group == "real-temporal":
    return list(REAL_TEMPORAL_DATASETS)

  raise ValueError(f"Unsupported dataset group: {args.dataset_group}")


def run_groundtruth(binary_name: str,
                    base_file: str,
                    test_file: str,
                    base_itv_file: str,
                    query_itv_file: str,
                    gt_file: str,
                    k: int,
                    num_threads: int) -> None:
  binary = ensure_hipng_binary(binary_name)
  subprocess.run([
      binary,
      base_file,
      test_file,
      base_itv_file,
      query_itv_file,
      gt_file,
      str(k),
      str(num_threads),
  ], check=True)


def materialize_transformed_interval_file(src_itv_file: str,
                                          dst_itv_file: str,
                                          semantics: str,
                                          force: bool) -> str:
  if semantics not in ADDITIONAL_RELATIONS:
    return src_itv_file
  if force or not os.path.exists(dst_itv_file):
    src = fvecs_read(src_itv_file).astype(np.float32)
    transformed = transform_intervals_for_relation(src, semantics)
    fvecs_save(dst_itv_file, transformed)
    print(f"Saved transformed {semantics} containment intervals: {dst_itv_file}")
  else:
    rows, dim = vecs_meta(dst_itv_file)
    src_rows, _ = vecs_meta(src_itv_file)
    if rows != src_rows or dim != 2:
      raise RuntimeError(
          f"Invalid transformed interval file {dst_itv_file}: rows={rows}, dim={dim}; "
          f"expected rows={src_rows}, dim=2"
      )
    print(f"Transformed {semantics} containment intervals already exist: {dst_itv_file}")
  return dst_itv_file


def generate_queries(query_itv_file: str,
                     q_count: int,
                     left: float,
                     right: float,
                     base_itv: np.ndarray,
                     semantics: str,
                     query_pairing: str,
                     rng: np.random.Generator,
                     force: bool) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict]]:
  if force or not os.path.exists(query_itv_file):
    print(f"Generating {semantics} {query_pairing} query intervals...")
    if query_pairing == "paired":
      query_itv, query_sel, row_meta, bucket_report = paired_query_intervals(
          q_count=q_count,
          left=left,
          right=right,
          base_itv=base_itv,
          semantics=semantics,
          rng=rng,
      )
    elif query_pairing == "balanced":
      query_itv, query_sel, bucket_report = bucketed_query_intervals(
          q_count=q_count,
          left=left,
          right=right,
          base_itv=base_itv,
          semantics=semantics,
          rng=rng,
      )
      row_meta = build_balanced_metadata(query_itv, query_sel, semantics)
    else:
      raise ValueError(f"Unsupported query pairing: {query_pairing}")
    fvecs_save(query_itv_file, query_itv)
    return query_itv, query_sel, row_meta, bucket_report

  print(f"{semantics} {query_pairing} query interval already exist.")
  query_itv = fvecs_read(query_itv_file).astype(np.float32)
  prepared = prepare_selectivity(base_itv=base_itv, semantics=semantics)
  query_sel = compute_interval_selectivity(prepared, query_itv)
  if query_pairing == "paired":
    row_meta = build_paired_metadata(query_itv, query_sel, q_count, semantics)
  elif query_pairing == "balanced":
    row_meta = build_balanced_metadata(query_itv, query_sel, semantics)
  else:
    raise ValueError(f"Unsupported query pairing: {query_pairing}")
  return query_itv, query_sel, row_meta, build_bucket_report(query_sel, semantics)


def generate_gt(semantics: str,
                      base_file: str,
                      test_file: str,
                      base_itv_file: str,
                      query_itv_file: str,
                      gt_file: str,
                      force: bool,
                      k: int,
                      num_threads: int) -> None:
  if not (force or not os.path.exists(gt_file)):
    print(f"{semantics} groundtruth {gt_file} already exist.")
    return

  print(f"Generating {semantics} groundtruth {gt_file}...")
  binary_name = "groundtruth_overlap" if semantics == OVERLAP else "groundtruth"
  run_groundtruth(
      binary_name=binary_name,
      base_file=base_file,
      test_file=test_file,
      base_itv_file=base_itv_file,
      query_itv_file=query_itv_file,
      gt_file=gt_file,
      k=k,
      num_threads=num_threads,
  )


def materialize_query_vector_file(raw_query_vec: np.ndarray,
                                  query_vec_file: str,
                                  query_pairing: str,
                                  force: bool,
                                  semantics: str,
                                  materialize_balanced: bool = False) -> str:
  if query_pairing == "balanced":
    if materialize_balanced:
      if force or not os.path.exists(query_vec_file):
        fvecs_save(query_vec_file, raw_query_vec.astype(np.float32))
        print(f"Saved balanced query vectors: {query_vec_file}")
      else:
        rows, dim = vecs_meta(query_vec_file)
        if rows != raw_query_vec.shape[0] or dim != raw_query_vec.shape[1]:
          raise RuntimeError(
              f"Invalid balanced query vector file {query_vec_file}: rows={rows}, dim={dim}, "
              f"expected rows={raw_query_vec.shape[0]}, dim={raw_query_vec.shape[1]}"
          )
        saved = fvecs_read(query_vec_file).astype(np.float32)
        if not np.array_equal(saved, raw_query_vec):
          raise RuntimeError(
              f"Balanced query vector file {query_vec_file} does not match the "
              "selected raw query vectors. Regenerate with --force or delete the stale file."
          )
        print(f"Balanced query vector already exists: {query_vec_file}")
    return query_vec_file

  if query_pairing != "paired":
    raise ValueError(f"Unsupported query pairing: {query_pairing}")

  buckets = semantics_selectivity_bucket_defs(semantics)
  expected_rows = raw_query_vec.shape[0] * len(buckets)
  if force or not os.path.exists(query_vec_file):
    expanded = np.concatenate([raw_query_vec for _ in buckets], axis=0).astype(np.float32)
    fvecs_save(query_vec_file, expanded)
    print(f"Saved expanded paired query vectors: {query_vec_file}")
  else:
    rows, dim = vecs_meta(query_vec_file)
    if rows != expected_rows or dim != raw_query_vec.shape[1]:
      raise RuntimeError(
          f"Invalid paired query vector file {query_vec_file}: rows={rows}, dim={dim}, "
          f"expected rows={expected_rows}, dim={raw_query_vec.shape[1]}"
      )
    print(f"Expanded paired query vector already exists: {query_vec_file}")

  return query_vec_file


def validate_paired_query_vectors(query_vec_file: str,
                                  raw_query_vec: np.ndarray,
                                  semantics: str) -> None:
  buckets = semantics_selectivity_bucket_defs(semantics)
  expanded = fvecs_read(query_vec_file).astype(np.float32)
  expected_rows = raw_query_vec.shape[0] * len(buckets)
  if expanded.shape != (expected_rows, raw_query_vec.shape[1]):
    raise RuntimeError(
        f"Invalid paired query vector shape in {query_vec_file}: got {expanded.shape}, "
        f"expected {(expected_rows, raw_query_vec.shape[1])}"
    )
  for bucket_idx, bucket in enumerate(buckets):
    start = bucket_idx * raw_query_vec.shape[0]
    stop = start + raw_query_vec.shape[0]
    if not np.array_equal(expanded[start:stop], raw_query_vec):
      raise RuntimeError(
          f"Paired query vectors for bucket {bucket['label']} do not match raw query vectors"
      )


def validate_query_workload(query_pairing: str,
                            query_vec_file: str,
                            raw_query_vec: np.ndarray,
                            query_itv: np.ndarray,
                            query_sel: np.ndarray,
                            row_meta: list[dict],
                            semantics: str) -> int:
  q_count = raw_query_vec.shape[0]
  query_vec_rows, _ = vecs_meta(query_vec_file)
  if query_vec_rows != query_itv.shape[0]:
    raise RuntimeError(
        f"Query vector/interval row mismatch: vectors={query_vec_rows}, "
        f"intervals={query_itv.shape[0]}"
    )
  if query_itv.shape[0] != query_sel.shape[0] or query_itv.shape[0] != len(row_meta):
    raise RuntimeError(
        f"Query interval/selectivity/metadata row mismatch: intervals={query_itv.shape[0]}, "
        f"selectivity={query_sel.shape[0]}, metadata={len(row_meta)}"
    )

  buckets = semantics_selectivity_bucket_defs(semantics)
  if query_pairing == "paired":
    expected_rows = q_count * len(buckets)
    if query_itv.shape[0] != expected_rows:
      raise RuntimeError(
          f"Invalid paired query interval rows: got {query_itv.shape[0]}, expected {expected_rows}"
      )
    validate_paired_query_vectors(query_vec_file, raw_query_vec, semantics)
    for bucket_idx, bucket in enumerate(buckets):
      start = bucket_idx * q_count
      stop = start + q_count
      labels = [row["bucket"] for row in row_meta[start:stop]]
      original_ids = [row["original_query_id"] for row in row_meta[start:stop]]
      if labels != [bucket["label"]] * q_count:
        raise RuntimeError(f"Metadata bucket order mismatch for {bucket['label']}")
      if original_ids != list(range(q_count)):
        raise RuntimeError(f"Metadata original_query_id coverage mismatch for {bucket['label']}")
      sel = query_sel[start:stop]
      out = np.flatnonzero((sel < bucket["low"]) | (sel >= bucket["high"]))
      if out.size > 0:
        raise RuntimeError(
            f"Paired {semantics} bucket {bucket['label']} has {out.size} rows outside "
            f"[{bucket['low']}, {bucket['high']})"
        )
  elif query_pairing == "balanced":
    if query_itv.shape[0] != q_count:
      raise RuntimeError(
          f"Invalid balanced query interval rows: got {query_itv.shape[0]}, expected {q_count}"
      )
    unbucketed = 0
    for sel in query_sel:
      try:
        bucket_for_selectivity(float(sel), semantics)
      except ValueError:
        unbucketed += 1
    if unbucketed:
      raise RuntimeError(f"Balanced {semantics} workload has {unbucketed} unbucketed rows")
  else:
    raise ValueError(f"Unsupported query pairing: {query_pairing}")

  return int(query_vec_rows)


def validate_gt_file(gt_file: str, expected_rows: int, expected_k: int) -> None:
  rows, dim = vecs_meta(gt_file)
  if rows != expected_rows or dim != expected_k:
    raise RuntimeError(
        f"Invalid groundtruth file {gt_file}: got rows={rows}, k={dim}; "
        f"expected rows={expected_rows}, k={expected_k}. "
        "Regenerate with --force or delete the stale GT file."
    )


def workload_validation_payload(base_vec_file: str,
                                base_itv_file: str,
                                query_vec_file: str,
                                query_itv_file: str,
                                gt_file: str,
                                metadata_file: str,
                                expected_k: int) -> dict:
  base_vec_rows, base_dim = vecs_meta(base_vec_file)
  base_itv_rows, base_itv_dim = vecs_meta(base_itv_file)
  query_vec_rows, query_dim = vecs_meta(query_vec_file)
  query_itv_rows, query_itv_dim = vecs_meta(query_itv_file)
  gt_rows, gt_dim = vecs_meta(gt_file)
  with open(metadata_file, "r", encoding="utf-8", newline="") as fp:
    metadata_rows = sum(1 for _ in csv.DictReader(fp))
  checks = {
      "base_vector_rows_eq_base_interval_rows": base_vec_rows == base_itv_rows,
      "query_vector_rows_eq_query_interval_rows": query_vec_rows == query_itv_rows,
      "groundtruth_rows_eq_query_rows": gt_rows == query_vec_rows,
      "groundtruth_dim_eq_k": gt_dim == expected_k,
      "query_metadata_rows_eq_query_rows": metadata_rows == query_vec_rows,
      "base_interval_dim_eq_2": base_itv_dim == 2,
      "query_interval_dim_eq_2": query_itv_dim == 2,
  }
  failed = [name for name, ok in checks.items() if not ok]
  if failed:
    raise RuntimeError(f"Workload validation failed for {query_itv_file}: {failed}")
  return {
      "status": "passed",
      "checks": checks,
      "base_rows": int(base_vec_rows),
      "base_vector_dim": int(base_dim),
      "query_rows": int(query_vec_rows),
      "query_vector_dim": int(query_dim),
      "groundtruth_rows": int(gt_rows),
      "groundtruth_k": int(gt_dim),
      "query_metadata_rows": int(metadata_rows),
  }


def workload_manifest_row(scope: str,
                          bucket: str,
                          bucket_tag: str,
                          semantics: str,
                          train_dn: str,
                          query_dn: str,
                          query_vec_file: str,
                          query_itv_file: str,
                          metadata_file: str,
                          gt_file: str,
                          meta_file: str,
                          query_rows: int,
                          query_sel: np.ndarray) -> dict:
  return {
      "scope": scope,
      "bucket": bucket,
      "bucket_tag": bucket_tag,
      "semantics": semantics,
      "train_dn": train_dn,
      "query_distribution_name": query_dn,
      "query_vec": query_vec_file,
      "query_itv": query_itv_file,
      "query_metadata": metadata_file,
      "gt": gt_file,
      "selectivity_meta": meta_file,
      "query_rows": int(query_rows),
      "actual_selectivity_min": float(np.min(query_sel)) if query_sel.size else "",
      "actual_selectivity_mean": float(np.mean(query_sel)) if query_sel.size else "",
      "actual_selectivity_max": float(np.max(query_sel)) if query_sel.size else "",
  }


def bucket_report_for_slice(bucket: dict, query_sel: np.ndarray) -> dict:
  return {
      "bucket": bucket["label"],
      "low": float(bucket["low"]),
      "high": float(bucket["high"]),
      "target": float(bucket["target"]),
      "count_generated": int(query_sel.shape[0]),
      "achieved_min": float(np.min(query_sel)),
      "achieved_mean": float(np.mean(query_sel)),
      "achieved_max": float(np.max(query_sel)),
  }


def paired_bucket_metadata_rows(source_rows: list[dict]) -> list[dict]:
  rows = []
  for local_id, row in enumerate(source_rows):
    new_row = dict(row)
    new_row["expanded_query_id"] = int(local_id)
    rows.append(new_row)
  return rows


def validate_bucket_query_vector_file(query_vec_file: str,
                                      raw_query_vec: np.ndarray,
                                      bucket_label: str) -> None:
  rows, dim = vecs_meta(query_vec_file)
  if rows != raw_query_vec.shape[0] or dim != raw_query_vec.shape[1]:
    raise RuntimeError(
        f"Invalid {bucket_label} query vector file {query_vec_file}: "
        f"rows={rows}, dim={dim}, expected rows={raw_query_vec.shape[0]}, "
        f"dim={raw_query_vec.shape[1]}"
    )
  saved = fvecs_read(query_vec_file).astype(np.float32)
  if not np.array_equal(saved, raw_query_vec):
    raise RuntimeError(
        f"Per-setting query vectors for bucket {bucket_label} do not match raw query vectors"
    )


def materialize_paired_bucket_workloads(args: argparse.Namespace,
                                        usg_dir: str,
                                        dataset: str,
                                        train_dn: str,
                                        semantics: str,
                                        raw_query_vec: np.ndarray,
                                        base_vec_file: str,
                                        base_itv_file: str,
                                        query_itv: np.ndarray,
                                        query_sel: np.ndarray,
                                        row_meta: list[dict],
                                        combined_gt_file: str,
                                        max_len: float,
                                        tl: float,
                                        tr: float,
                                        n_base: int,
                                        source_info: dict | None) -> list[dict]:
  q_count = raw_query_vec.shape[0]
  buckets = semantics_selectivity_bucket_defs(semantics)
  expected_rows = q_count * len(buckets)
  if query_itv.shape[0] != expected_rows or query_sel.shape[0] != expected_rows:
    raise RuntimeError(
        f"Cannot materialize paired bucket workloads for {semantics}: "
        f"got intervals={query_itv.shape[0]}, selectivity={query_sel.shape[0]}, "
        f"expected {expected_rows}"
    )
  combined_gt = ivecs_read(combined_gt_file)
  if combined_gt.shape[0] != expected_rows:
    raise RuntimeError(
        f"Combined GT row count mismatch for {combined_gt_file}: "
        f"got {combined_gt.shape[0]}, expected {expected_rows}"
    )

  workloads = []
  for bucket_idx, bucket in enumerate(buckets):
    bucket_tag = selectivity_bucket_tag(bucket["label"])
    bucket_dn = build_paired_bucket_distribution_name(
        semantics=semantics,
        bucket_tag=bucket_tag,
        left=tl,
        right=tr,
    )
    start = bucket_idx * q_count
    stop = start + q_count
    bucket_itv = query_itv[start:stop].astype(np.float32)
    bucket_sel = query_sel[start:stop]
    bucket_meta_rows = paired_bucket_metadata_rows(row_meta[start:stop])
    bucket_report = [bucket_report_for_slice(bucket, bucket_sel)]

    out_of_bucket = np.flatnonzero((bucket_sel < bucket["low"]) | (bucket_sel >= bucket["high"]))
    if out_of_bucket.size:
      raise RuntimeError(
          f"Bucket workload {bucket_dn} has {out_of_bucket.size} rows outside "
          f"[{bucket['low']}, {bucket['high']})"
      )
    original_ids = [row["original_query_id"] for row in bucket_meta_rows]
    if original_ids != list(range(q_count)):
      raise RuntimeError(f"Bucket workload {bucket_dn} does not cover original query ids 0..Q-1")

    bucket_vec_file = build_query_vector_path(usg_dir, dataset, train_dn, bucket_dn)
    bucket_itv_file = build_query_interval_path(usg_dir, dataset, train_dn, bucket_dn)
    bucket_gt_file = build_gt_path(usg_dir, dataset, train_dn, bucket_dn, semantics)
    bucket_legacy_gt_file = None
    if semantics == CONTAIN:
      bucket_legacy_gt_file = os.path.join(usg_dir, ".".join([dataset, train_dn, bucket_dn, "gt"]))
    bucket_metadata_file = build_query_metadata_path(usg_dir, dataset, train_dn, bucket_dn)
    bucket_meta_file = os.path.join(usg_dir, ".".join([dataset, train_dn, bucket_dn, "selectivity", "json"]))

    if args.force or not os.path.exists(bucket_vec_file):
      fvecs_save(bucket_vec_file, raw_query_vec.astype(np.float32))
      print(f"Saved paired bucket query vectors: {bucket_vec_file}")
    validate_bucket_query_vector_file(bucket_vec_file, raw_query_vec, bucket["label"])

    if args.force or not os.path.exists(bucket_itv_file):
      fvecs_save(bucket_itv_file, bucket_itv)
      print(f"Saved paired bucket query intervals: {bucket_itv_file}")
    bucket_itv_saved = fvecs_read(bucket_itv_file).astype(np.float32)
    if bucket_itv_saved.shape != bucket_itv.shape:
      raise RuntimeError(
          f"Invalid paired bucket interval rows in {bucket_itv_file}: "
          f"got {bucket_itv_saved.shape}, expected {bucket_itv.shape}"
      )
    if not np.array_equal(bucket_itv_saved, bucket_itv):
      raise RuntimeError(
          f"Paired bucket interval file {bucket_itv_file} does not match the "
          "combined paired workload slice. Regenerate with --force or delete the stale file."
      )
    prepared = prepare_selectivity(base_itv=fvecs_read(base_itv_file).astype(np.float32), semantics=semantics)
    bucket_sel_saved = compute_interval_selectivity(prepared, bucket_itv_saved)
    out_saved = np.flatnonzero((bucket_sel_saved < bucket["low"]) | (bucket_sel_saved >= bucket["high"]))
    if out_saved.size:
      raise RuntimeError(
          f"Saved bucket workload {bucket_dn} has {out_saved.size} rows outside "
          f"[{bucket['low']}, {bucket['high']})"
      )

    if args.force or not os.path.exists(bucket_gt_file):
      ivecs_save(bucket_gt_file, combined_gt[start:stop])
      print(f"Saved paired bucket GT: {bucket_gt_file}")
    validate_gt_file(bucket_gt_file, expected_rows=q_count, expected_k=args.k)
    bucket_gt_saved = ivecs_read(bucket_gt_file)
    if not np.array_equal(bucket_gt_saved, combined_gt[start:stop]):
      raise RuntimeError(
          f"Paired bucket GT file {bucket_gt_file} does not match the combined "
          "paired GT slice. Regenerate with --force or delete the stale file."
      )
    if bucket_legacy_gt_file is not None:
      shutil.copyfile(bucket_gt_file, bucket_legacy_gt_file)
      print(f"Updated paired bucket legacy containment GT alias: {bucket_legacy_gt_file}")

    save_query_metadata(bucket_metadata_file, bucket_meta_rows)
    validate_query_metadata_file(
        metadata_file=bucket_metadata_file,
        row_meta=bucket_meta_rows,
        query_itv=bucket_itv_saved,
        query_sel=bucket_sel_saved,
    )
    validation = workload_validation_payload(
        base_vec_file=base_vec_file,
        base_itv_file=base_itv_file,
        query_vec_file=bucket_vec_file,
        query_itv_file=bucket_itv_file,
        gt_file=bucket_gt_file,
        metadata_file=bucket_metadata_file,
        expected_k=args.k,
    )
    save_meta(
        meta_file=bucket_meta_file,
        payload=meta_payload(
            args=args,
            dataset=dataset,
            semantics=semantics,
            n_base=n_base,
            n_original_query=q_count,
            n_query=q_count,
            max_len=max_len,
            timeline_left=tl,
            timeline_right=tr,
            train_dn=train_dn,
            query_dn=bucket_dn,
            query_sel=bucket_sel_saved,
            bucket_report=bucket_report,
            base_itv_file=base_itv_file,
            query_vec_file=bucket_vec_file,
            query_itv_file=bucket_itv_file,
            metadata_file=bucket_metadata_file,
            gt_file=bucket_gt_file,
            legacy_gt_file=bucket_legacy_gt_file,
            source_info=source_info,
            validation=validation,
        ),
    )
    validate_selectivity_meta_file(
        meta_file=bucket_meta_file,
        expected_dataset=dataset,
        expected_semantics=semantics,
        expected_n_base=n_base,
        expected_n_query=q_count,
        expected_k=args.k,
        expected_metadata_file=bucket_metadata_file,
    )

    workloads.append({
        "bucket": bucket["label"],
        "bucket_tag": bucket_tag,
        "target_selectivity": float(bucket["target"]),
        "actual_selectivity_min": float(np.min(bucket_sel_saved)),
        "actual_selectivity_mean": float(np.mean(bucket_sel_saved)),
        "actual_selectivity_max": float(np.max(bucket_sel_saved)),
        "query_distribution_name": bucket_dn,
        "query_vec": bucket_vec_file,
        "query_itv": bucket_itv_file,
        "query_metadata": bucket_metadata_file,
        "gt": bucket_gt_file,
        "selectivity_meta": bucket_meta_file,
        "query_rows": int(q_count),
    })

  return workloads


def prepare_dataset_source(args: argparse.Namespace,
                           dataset: str,
                           datasets: dict,
                           get_dataset_path,
                           data_dir: str) -> tuple[str, str, str | None, dict]:
  source_kind = resolve_dataset_source_kind(args, dataset)
  if source_kind == "synthetic":
    if dataset not in datasets:
      raise ValueError(
          f"Dataset {dataset} is not available in data_collect.rawdata for synthetic source. "
          "Use --dataset_source real_temporal for supported real temporal datasets."
      )
    if raw_vectors_exist(data_dir, dataset):
      print(f"Raw data already exist for {dataset}.")
    else:
      print(f"Downloading raw data for {dataset}...")
      fn = get_dataset_path(dataset)
      datasets[dataset](fn)
    base_file, test_file = raw_vector_paths(data_dir, dataset)
    source_info = {
        "kind": "synthetic",
        "paths": {
            "base_vec": base_file,
            "query_vec": test_file,
        },
        "query_interval_policy": "generated_selectivity_controlled",
    }
    return base_file, test_file, None, source_info

  if source_kind != "real_temporal":
    raise ValueError(f"Unsupported dataset source: {source_kind}")

  source_info = real_temporal_source_paths(args, data_dir, dataset)
  paths = source_info["paths"]
  required = [paths["base_vec"], paths["query_vec"], paths["base_itv"]]
  missing = [path for path in required if not os.path.exists(path)]
  should_prepare_real_source = (
      args.prepare_real_source
      and dataset in datasets
      and (bool(missing) or args.force)
  )
  if should_prepare_real_source:
    if args.force and not missing:
      print(f"Rebuilding real temporal source data for {dataset} because --force is set.")
    if os.path.abspath(data_dir) != os.path.abspath(DATA_DIR):
      raise RuntimeError(
          "--prepare_real_source only supports the default data directory because "
          "the Hi-PNG stock builder writes to data/."
      )
    print(f"Preparing real temporal source data for {dataset} with Hi-PNG rawdata path...")
    datasets[dataset](get_dataset_path(dataset))
    missing = [path for path in required if not os.path.exists(path)]
  elif missing and args.prepare_real_source:
    if dataset not in datasets:
      raise FileNotFoundError(
          "NSQADQ/Nasdaq Stage-1 files are missing. Put the generated Stage-1 "
          "files under data/nsqadq/ or rebuild them with "
          "scripts/prepare_nsqadq_dataset.py, then rerun workload generation."
      )
  validate_required_files(required, f"{dataset} real temporal source")

  base_file = paths["base_vec"]
  test_file = paths["query_vec"]
  if not args.skip_runner_aliases:
    base_alias, test_alias = raw_vector_paths(data_dir, dataset)
    base_file = materialize_runner_alias(paths["base_vec"], base_alias, args.force)
    test_file = materialize_runner_alias(paths["query_vec"], test_alias, args.force)
    source_info["paths"]["runner_base_vec"] = base_file
    source_info["paths"]["runner_query_vec"] = test_file

  source_info["paths"]["effective_base_vec"] = base_file
  source_info["paths"]["effective_query_vec"] = test_file
  return base_file, test_file, paths["base_itv"], source_info


def resolve_real_timeline(args: argparse.Namespace,
                          base_itv: np.ndarray,
                          source_kind: str) -> tuple[float, float]:
  if source_kind == "real_temporal" and args.real_timeline == "train_bounds":
    left = float(np.min(base_itv[:, 0]))
    right = float(np.max(base_itv[:, 1]))
  else:
    left = float(args.timeline_left)
    right = float(args.timeline_right)
  if not np.isfinite(left) or not np.isfinite(right) or left >= right:
    raise ValueError(f"Invalid query timeline bounds: left={left}, right={right}")
  return left, right


def materialize_base_intervals(args: argparse.Namespace,
                               dataset: str,
                               source_info: dict,
                               source_base_itv_file: str | None,
                               base_file: str,
                               base_itv_file: str,
                               train_dn: str,
                               rng_base: np.random.Generator) -> tuple[np.ndarray, float]:
  source_kind = source_info["kind"]
  if source_kind == "real_temporal":
    source_base_itv = fvecs_read(source_base_itv_file).astype(np.float32)
    validate_interval_array(source_base_itv, source_base_itv_file)
    base_rows, _ = vecs_meta(base_file)
    if source_base_itv.shape[0] != base_rows:
      raise RuntimeError(
          f"Real train interval/vector row mismatch for {dataset}: "
          f"vectors={base_rows}, intervals={source_base_itv.shape[0]}"
      )
    if args.force or not os.path.exists(base_itv_file):
      fvecs_save(base_itv_file, source_base_itv)
      print(f"Saved real temporal train intervals for {dataset}: {base_itv_file}")
      base_itv = source_base_itv
    else:
      print(f"Real temporal train interval already exists for {dataset}: {base_itv_file}")
      base_itv = fvecs_read(base_itv_file).astype(np.float32)
      validate_interval_array(base_itv, base_itv_file)
      if not np.array_equal(base_itv, source_base_itv):
        raise RuntimeError(
            f"Existing real temporal train intervals at {base_itv_file} do not match "
            f"source {source_base_itv_file}. Pass --force to regenerate."
        )
    max_len = float(np.max(base_itv[:, 1] - base_itv[:, 0]))
    return base_itv, max_len

  n, _ = vecs_meta(base_file)
  tl = float(args.timeline_left)
  tr = float(args.timeline_right)
  timeline_len = tr - tl
  if args.train_length_distribution == "uniform":
    max_len = args.base_max_len_ratio * timeline_len
  else:
    max_len = timeline_len
  if args.force or not os.path.exists(base_itv_file):
    print(f"Generating {args.train_length_distribution} train intervals for {dataset}...")
    base_itv = make_base_intervals(
        n=n,
        left=tl,
        right=tr,
        max_len=max_len,
        distribution=args.train_length_distribution,
        zipf_alpha=args.zipf_alpha,
        zipf_beta=args.zipf_beta,
        zipf_bins=args.zipf_bins,
        rng=rng_base,
    )
    fvecs_save(base_itv_file, base_itv)
  else:
    print(f"Train interval already exist for {dataset}.")
    base_itv = fvecs_read(base_itv_file).astype(np.float32)
  validate_interval_array(base_itv, base_itv_file)
  return base_itv, float(max_len)


def process_dataset(args: argparse.Namespace,
                    dataset: str,
                    datasets: dict,
                    get_dataset_path) -> None:
  data_dir = ensure_dir(os.path.abspath(args.data_dir))
  base_file, test_file, source_base_itv_file, source_info = prepare_dataset_source(
      args=args,
      dataset=dataset,
      datasets=datasets,
      get_dataset_path=get_dataset_path,
      data_dir=data_dir,
  )

  source_kind = source_info["kind"]
  n, _ = vecs_meta(base_file)
  raw_query_vec_all = fvecs_read(test_file).astype(np.float32)
  n_original_query = raw_query_vec_all.shape[0]
  if args.max_query_rows > 0:
    if args.max_query_rows > n_original_query:
      raise ValueError(
          f"--max_query_rows={args.max_query_rows} exceeds available query vectors "
          f"({n_original_query}) for {dataset}"
      )
    raw_query_vec = raw_query_vec_all[:args.max_query_rows].copy()
  else:
    raw_query_vec = raw_query_vec_all
  q = raw_query_vec.shape[0]
  if q <= 0:
    raise RuntimeError(f"No query vectors available for {dataset}")

  rng_base = np.random.default_rng(args.seed)
  query_rngs = {
      OVERLAP: np.random.default_rng(args.seed + 1),
      CONTAIN: np.random.default_rng(args.seed + 2),
      QUERY_WITHIN_DATA: np.random.default_rng(args.seed + 3),
      BOTH_BEFORE: np.random.default_rng(args.seed + 4),
      BOTH_AFTER: np.random.default_rng(args.seed + 5),
  }

  usg_dir = ensure_dir(os.path.join(data_dir, "usg_data"))
  train_dn = args.real_train_dn.strip() if source_kind == "real_temporal" else build_train_distribution_name(args)
  base_itv_file = os.path.join(usg_dir, ".".join([dataset, train_dn, "train", "itv"]))
  base_itv, max_len = materialize_base_intervals(
      args=args,
      dataset=dataset,
      source_info=source_info,
      source_base_itv_file=source_base_itv_file,
      base_file=base_file,
      base_itv_file=base_itv_file,
      train_dn=train_dn,
      rng_base=rng_base,
  )
  validate_base_vectors_and_intervals(base_file, base_itv_file)
  tl, tr = resolve_real_timeline(args, base_itv, source_kind)

  semantics_list = [OVERLAP, CONTAIN] if args.query_semantics == "both" else [args.query_semantics]
  materialize_balanced_query_vectors = (
      source_kind == "real_temporal" or args.max_query_rows > 0
  )

  for semantics in semantics_list:
    query_dn = build_query_distribution_name(
        semantics=semantics,
        query_pairing=args.query_pairing,
        left=tl,
        right=tr,
    )
    generated_query_vec_file = build_query_vector_path(usg_dir, dataset, train_dn, query_dn)
    query_vec_file = (
        generated_query_vec_file
        if args.query_pairing == "paired" or materialize_balanced_query_vectors
        else test_file
    )
    query_itv_file = build_query_interval_path(usg_dir, dataset, train_dn, query_dn)
    gt_file = build_gt_path(usg_dir, dataset, train_dn, query_dn, semantics)
    legacy_gt_file = None
    if semantics == CONTAIN:
      legacy_gt_file = os.path.join(usg_dir, ".".join([dataset, train_dn, query_dn, "gt"]))
    gt_base_itv_file = base_itv_file
    gt_query_itv_file = query_itv_file
    meta_file = os.path.join(usg_dir, ".".join([dataset, train_dn, query_dn, "selectivity", "json"]))
    metadata_file = build_query_metadata_path(usg_dir, dataset, train_dn, query_dn)
    manifest_file = build_workload_manifest_path(usg_dir, dataset, train_dn, query_dn, semantics)

    query_itv, query_sel, row_meta, bucket_report = generate_queries(
        query_itv_file=query_itv_file,
        q_count=q,
        left=tl,
        right=tr,
        base_itv=base_itv,
        semantics=semantics,
        query_pairing=args.query_pairing,
        rng=query_rngs[semantics],
        force=args.force,
    )
    query_vec_file = materialize_query_vector_file(
        raw_query_vec=raw_query_vec,
        query_vec_file=query_vec_file,
        query_pairing=args.query_pairing,
        force=args.force,
        semantics=semantics,
        materialize_balanced=materialize_balanced_query_vectors,
    )
    query_rows = validate_query_workload(
        query_pairing=args.query_pairing,
        query_vec_file=query_vec_file,
        raw_query_vec=raw_query_vec,
        query_itv=query_itv,
        query_sel=query_sel,
        row_meta=row_meta,
        semantics=semantics,
    )
    save_query_metadata(metadata_file, row_meta)
    validate_query_metadata_file(
        metadata_file=metadata_file,
        row_meta=row_meta,
        query_itv=query_itv,
        query_sel=query_sel,
    )
    print_bucket_report(semantics, bucket_report)

    if semantics in ADDITIONAL_RELATIONS:
      gt_base_itv_file = materialize_transformed_interval_file(
          src_itv_file=base_itv_file,
          dst_itv_file=build_transformed_train_interval_path(
              usg_dir, dataset, train_dn, semantics
          ),
          semantics=semantics,
          force=args.force,
      )
      gt_query_itv_file = materialize_transformed_interval_file(
          src_itv_file=query_itv_file,
          dst_itv_file=build_transformed_query_interval_path(
              usg_dir, dataset, train_dn, query_dn, semantics
          ),
          semantics=semantics,
          force=args.force,
      )

    generate_gt(
        semantics=semantics,
        base_file=base_file,
        test_file=query_vec_file,
        base_itv_file=gt_base_itv_file,
        query_itv_file=gt_query_itv_file,
        gt_file=gt_file,
        force=args.force,
        k=args.k,
        num_threads=args.num_threads,
    )
    validate_gt_file(gt_file, expected_rows=query_rows, expected_k=args.k)

    if legacy_gt_file is not None:
      shutil.copyfile(gt_file, legacy_gt_file)
      print(f"Updated legacy containment GT alias: {legacy_gt_file}")

    paired_bucket_workloads = None
    if args.query_pairing == "paired":
      paired_bucket_workloads = materialize_paired_bucket_workloads(
          args=args,
          usg_dir=usg_dir,
          dataset=dataset,
          train_dn=train_dn,
          semantics=semantics,
          raw_query_vec=raw_query_vec,
          base_vec_file=base_file,
          base_itv_file=base_itv_file,
          query_itv=query_itv,
          query_sel=query_sel,
          row_meta=row_meta,
          combined_gt_file=gt_file,
          max_len=max_len,
          tl=tl,
          tr=tr,
          n_base=n,
          source_info=source_info,
      )

    validation = workload_validation_payload(
        base_vec_file=base_file,
        base_itv_file=base_itv_file,
        query_vec_file=query_vec_file,
        query_itv_file=query_itv_file,
        gt_file=gt_file,
        metadata_file=metadata_file,
        expected_k=args.k,
    )
    save_meta(
        meta_file=meta_file,
        payload=meta_payload(
            args=args,
            dataset=dataset,
            semantics=semantics,
            n_base=n,
            n_original_query=n_original_query,
            n_query=query_rows,
            max_len=max_len,
            timeline_left=tl,
            timeline_right=tr,
            train_dn=train_dn,
            query_dn=query_dn,
            query_sel=query_sel,
            bucket_report=bucket_report,
            base_itv_file=base_itv_file,
            query_vec_file=query_vec_file,
            query_itv_file=query_itv_file,
            metadata_file=metadata_file,
            gt_file=gt_file,
            legacy_gt_file=legacy_gt_file,
            paired_bucket_workloads=paired_bucket_workloads,
            workload_manifest_file=manifest_file,
            source_info=source_info,
            validation=validation,
        ),
    )
    validate_selectivity_meta_file(
        meta_file=meta_file,
        expected_dataset=dataset,
        expected_semantics=semantics,
        expected_n_base=n,
        expected_n_query=query_rows,
        expected_k=args.k,
        expected_metadata_file=metadata_file,
    )

    manifest_rows = [
        workload_manifest_row(
            scope="combined",
            bucket="all",
            bucket_tag="all",
            semantics=semantics,
            train_dn=train_dn,
            query_dn=query_dn,
            query_vec_file=query_vec_file,
            query_itv_file=query_itv_file,
            metadata_file=metadata_file,
            gt_file=gt_file,
            meta_file=meta_file,
            query_rows=query_rows,
            query_sel=query_sel,
        )
    ]
    for workload in paired_bucket_workloads or []:
      manifest_rows.append({
          "scope": "bucket",
          "bucket": workload["bucket"],
          "bucket_tag": workload["bucket_tag"],
          "semantics": semantics,
          "train_dn": train_dn,
          "query_distribution_name": workload["query_distribution_name"],
          "query_vec": workload["query_vec"],
          "query_itv": workload["query_itv"],
          "query_metadata": workload["query_metadata"],
          "gt": workload["gt"],
          "selectivity_meta": workload["selectivity_meta"],
          "query_rows": workload["query_rows"],
          "actual_selectivity_min": workload["actual_selectivity_min"],
          "actual_selectivity_mean": workload["actual_selectivity_mean"],
          "actual_selectivity_max": workload["actual_selectivity_max"],
      })
    save_workload_manifest(manifest_file, manifest_rows)
    validate_workload_manifest_file(manifest_file, expected_rows=len(manifest_rows))


if __name__ == "__main__":
  # Keep this local import. `data_collect.rawdata` has heavy module-level setup.
  # Importing it globally makes `import create_dataset_usg` trigger side effects.
  from data_collect.rawdata import DATASETS, get_dataset_fn

  os.chdir(REPO_ROOT)
  ensure_dir(DATA_DIR)

  parser = argparse.ArgumentParser(
      description="Create USG datasets with separate overlap/contain query sets and GT."
  )
  dataset_choices = sorted(set(DATASETS.keys()) | set(REAL_TEMPORAL_DATASET_ALIASES.keys()))
  parser.add_argument("--dataset", choices=dataset_choices, help="Single dataset to prepare.")
  parser.add_argument(
      "--dataset_group",
      choices=["hipng-reference", "real-temporal"],
      help=(
          "Named dataset bundle. `hipng-reference` covers the current "
          "Euclidean/angular USG reference batch. `real-temporal` covers "
          "NSQADQ/Nasdaq and Hi-PNG S&P500/us-stock."
      ),
  )
  parser.add_argument(
      "--data_dir",
      default=DATA_DIR,
      help="Directory containing raw vectors and receiving usg_data outputs.",
  )
  parser.add_argument(
      "--dataset_source",
      choices=["auto", "synthetic", "real_temporal"],
      default="auto",
      help=(
          "auto uses real train intervals for NSQADQ/us-stock and synthetic "
          "train intervals for reference vector datasets."
      ),
  )
  parser.add_argument(
      "--real_train_dn",
      default="real-temporal",
      help="Train distribution name used when copying real temporal train intervals into usg_data.",
  )
  parser.add_argument(
      "--real_timeline",
      choices=["train_bounds", "args"],
      default="train_bounds",
      help="For real temporal datasets, derive query-generation bounds from train intervals or CLI bounds.",
  )
  parser.add_argument(
      "--nsqadq_dir",
      default="",
      help="Directory containing NSQADQ Stage-1 files; defaults to <data_dir>/nsqadq.",
  )
  parser.add_argument(
      "--prepare_real_source",
      action="store_true",
      help="Build missing Hi-PNG real temporal source files when supported (stock only).",
  )
  parser.add_argument(
      "--skip_runner_aliases",
      action="store_true",
      help="Do not create data/<dataset>.train/test.fvecs aliases for nested real sources.",
  )
  parser.add_argument(
      "--max_query_rows",
      type=int,
      default=0,
      help="Use only the first N query vectors for workload generation; 0 uses all queries.",
  )
  parser.add_argument("--timeline_left", type=float, default=0.0)
  parser.add_argument("--timeline_right", type=float, default=100000.0)
  parser.add_argument(
      "--base_max_len_ratio",
      type=float,
      default=0.01,
      help="Max base interval length ratio for uniform train lengths only. Default 0.01 (1%%).",
  )
  parser.add_argument("--train_length_distribution", choices=["uniform", "zipf"], default="uniform")
  parser.add_argument("--zipf_alpha", type=float, default=1.5)
  parser.add_argument("--zipf_beta", type=float, default=50.0)
  parser.add_argument("--zipf_bins", type=int, default=4096)
  parser.add_argument("--query_semantics", choices=list(SUPPORTED_RELATIONS) + ["both"], default="both")
  parser.add_argument("--query_pairing", choices=["paired", "balanced"], default="paired")
  parser.add_argument(
      "--selectivity_buckets",
      default="",
      help=(
          "Comma-separated selectivity bucket labels/tags to generate, e.g. "
          "'1%%,10%%' or 's1pct,s10pct'. Default: all buckets."
      ),
  )
  parser.add_argument("--seed", type=int, default=38)
  parser.add_argument("--k", type=int, default=10)
  parser.add_argument("--num_threads", type=int, default=1)
  parser.add_argument("--force", action="store_true", help="Overwrite existing interval/gt files.")
  args = parser.parse_args()

  if (args.dataset is None) == (args.dataset_group is None):
    raise ValueError("Pass exactly one of --dataset or --dataset_group")

  if args.timeline_left >= args.timeline_right:
    raise ValueError("--timeline_left must be smaller than --timeline_right")
  if not (0.0 < args.base_max_len_ratio <= 1.0):
    raise ValueError("--base_max_len_ratio must be in (0, 1]")
  if args.zipf_bins <= 0:
    raise ValueError("--zipf_bins must be > 0")
  if args.max_query_rows < 0:
    raise ValueError("--max_query_rows must be >= 0")
  if not args.real_train_dn.strip():
    raise ValueError("--real_train_dn must not be empty")
  selected_buckets = set_selectivity_bucket_filter(
      args.selectivity_buckets.split(",") if args.selectivity_buckets.strip() else None
  )
  print(f"Selectivity buckets: {selected_buckets}")

  for dataset in resolve_datasets(args):
    print(f"\n=== Processing dataset: {dataset} ===")
    process_dataset(
        args=args,
        dataset=dataset,
        datasets=DATASETS,
        get_dataset_path=get_dataset_fn,
    )
