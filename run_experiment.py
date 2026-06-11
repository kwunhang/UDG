#!/usr/bin/env python3
"""Run USG interval experiments from a compact public entrypoint."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from dataclasses import dataclass

from metric_utils import usg_supported_metric
from repo_paths import resolve_usg_binary


ROOT = os.path.dirname(os.path.abspath(__file__))

DATASET_ALIASES = {
    "sift": "sift-128-euclidean",
    "sift-128-euclidean": "sift-128-euclidean",
    "deep": "deep-image-96-angular",
    "deep-image-96-angular": "deep-image-96-angular",
    "dbpedia": "dbpedia-openai-1000k-angular",
    "dbpedia-openai-1000k-angular": "dbpedia-openai-1000k-angular",
    "nasdaq": "nsqadq-bge-base-768-euclidean",
    "nsqadq": "nsqadq-bge-base-768-euclidean",
    "nsqadq-bge-base-768-euclidean": "nsqadq-bge-base-768-euclidean",
}

REAL_TEMPORAL_BOUNDS = {
    "nsqadq-bge-base-768-euclidean": (0.0, 473385600.0),
}

RELATION_TO_BINARY = {
    "overlap": "usg_interval_overlap",
    "contain": "usg_interval_contain",
}


@dataclass(frozen=True)
class WorkloadSpec:
    train_dn: str
    test_dn: str
    mode: str


def canonical_dataset(name: str) -> str:
    return DATASET_ALIASES.get(name, name)


def relation_list(value: str) -> list[str]:
    return ["overlap", "contain"] if value == "both" else [value]


def is_real_temporal(dataset: str) -> bool:
    return dataset in REAL_TEMPORAL_BOUNDS


def public_workload(relation: str) -> WorkloadSpec:
    left = 0.0
    right = 100000.0
    return WorkloadSpec(
        train_dn=f"uniform-short-0.0100-{left:.1f}-{right:.1f}",
        test_dn=f"usg-{relation}-paired-buckets-{left:.1f}-{right:.1f}",
        mode="sweep",
    )


def real_workload(dataset: str, relation: str, bucket: str) -> WorkloadSpec:
    left, right = REAL_TEMPORAL_BOUNDS[dataset]
    if bucket == "all":
        return WorkloadSpec(
            train_dn="real-temporal",
            test_dn=f"usg-{relation}-paired-buckets-{left:.1f}-{right:.1f}",
            mode="sweep",
        )
    return WorkloadSpec(
        train_dn="real-temporal",
        test_dn=f"usg-{relation}-paired-bucket-{bucket}-{left:.1f}-{right:.1f}",
        mode="single",
    )


def fvecs_count(path: str) -> int:
    size = os.path.getsize(path)
    with open(path, "rb") as fp:
        dim = int.from_bytes(fp.read(4), byteorder="little", signed=True)
    if dim <= 0:
        raise RuntimeError(f"Invalid fvecs dimension in {path}: {dim}")
    rec_size = 4 + dim * 4
    if size % rec_size != 0:
        raise RuntimeError(f"Corrupted fvecs file: {path}")
    return size // rec_size


def require_file(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(path)


def maybe_prepare_data(args: argparse.Namespace, dataset: str, relations: list[str]) -> None:
    if not args.prepare_data:
        return
    semantics = "both" if relations == ["overlap", "contain"] else relations[0]
    cmd = [
        sys.executable,
        "create_dataset_usg.py",
        "--dataset",
        dataset,
        "--query_semantics",
        semantics,
        "--k",
        str(args.gt_k),
        "--num_threads",
        str(args.gt_threads),
    ]
    if args.selectivity_buckets:
        cmd.extend(["--selectivity_buckets", args.selectivity_buckets])
    if args.force_data:
        cmd.append("--force")
    run(cmd, args.dry_run)


def run(cmd: list[str], dry_run: bool) -> None:
    print("Running:", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


def single_workload_paths(dataset: str, spec: WorkloadSpec, relation: str) -> dict[str, str]:
    prefix = os.path.join("data", "usg_data", f"{dataset}.{spec.train_dn}.{spec.test_dn}")
    gt_suffix = "overlap.gt" if relation == "overlap" else "contain.gt"
    gt_path = f"{prefix}.{gt_suffix}"
    if relation == "contain" and not os.path.exists(os.path.join(ROOT, gt_path)):
        legacy = f"{prefix}.gt"
        if os.path.exists(os.path.join(ROOT, legacy)):
            gt_path = legacy
    return {
        "query_path": f"{prefix}.test.fvecs",
        "query_intervals_path": f"{prefix}.test.itv",
        "groundtruth_path": gt_path,
    }


def manifest_path(dataset: str, spec: WorkloadSpec, relation: str) -> str:
    return os.path.join(
        "data",
        "usg_data",
        f"{dataset}.{spec.train_dn}.{spec.test_dn}.{relation}.workload_manifest.csv",
    )


def first_manifest_query_count(path: str) -> int:
    with open(path, "r", newline="") as fp:
        reader = csv.DictReader(fp)
        first = next(reader, None)
    if not first:
        raise RuntimeError(f"Empty workload manifest: {path}")
    return int(first["query_num"])


def usg_binary(name: str, dry_run: bool) -> str:
    if dry_run:
        return os.path.join("USG", "build", "benchmark", name)
    return resolve_usg_binary(name)


def experiment_command(args: argparse.Namespace, dataset: str, relation: str) -> list[str]:
    spec = real_workload(dataset, relation, args.bucket) if is_real_temporal(dataset) else public_workload(relation)
    metric, note = usg_supported_metric(dataset)
    print(f"{dataset}: {note}")

    base_vec = os.path.join("data", f"{dataset}.train.fvecs")
    base_itv = os.path.join("data", "usg_data", f"{dataset}.{spec.train_dn}.train.itv")
    output_dir = os.path.join(args.perf_dir, relation, dataset)
    if not args.dry_run:
        os.makedirs(os.path.join(ROOT, output_dir), exist_ok=True)

    binary = usg_binary(RELATION_TO_BINARY[relation], args.dry_run)
    if not args.dry_run:
        require_file(os.path.join(ROOT, base_vec))
        require_file(os.path.join(ROOT, base_itv))
    n_base = 0 if args.dry_run else fvecs_count(os.path.join(ROOT, base_vec))
    q_count = 0

    cmd = [
        binary,
        "-dataset",
        "deep",
        "-N",
        str(n_base),
        "-Q",
        "0",
        "-k",
        str(args.eval_k),
        "-dataset_path",
        base_vec,
        "-point_intervals_path",
        base_itv,
        "-index_k",
        args.index_k,
        "-ef_con",
        args.ef_con,
        "-ef_max",
        args.ef_max,
        "-ef_search",
        args.ef_search,
        "-leap_type",
        args.usg_leap_type,
        "-repair_mode",
        args.usg_repair_mode,
        "-repair_pool_factor",
        str(args.usg_repair_pool_factor),
        "-metric",
        metric,
        "-num_threads",
        str(args.threads),
        "-build_num_threads",
        str(args.build_threads),
        "-run_id",
        str(args.run_id),
        "-result_path",
        os.path.join(output_dir, f"{dataset}.{relation}.csv"),
        "-query_result_path",
        os.path.join(output_dir, f"{dataset}.{relation}.query_detail.csv"),
    ]

    if spec.mode == "sweep":
        manifest = manifest_path(dataset, spec, relation)
        if not args.dry_run:
            require_file(os.path.join(ROOT, manifest))
            q_count = first_manifest_query_count(os.path.join(ROOT, manifest))
        cmd.extend(["-workload_manifest", manifest])
    else:
        paths = single_workload_paths(dataset, spec, relation)
        if not args.dry_run:
            for path in paths.values():
                require_file(os.path.join(ROOT, path))
            q_count = fvecs_count(os.path.join(ROOT, paths["query_path"]))
        cmd.extend([
            "-query_path",
            paths["query_path"],
            "-query_intervals_path",
            paths["query_intervals_path"],
            "-groundtruth_path",
            paths["groundtruth_path"],
            "-selectivity_result_path",
            os.path.join(output_dir, f"{dataset}.{relation}.recall_selectivity.csv"),
        ])

    cmd[cmd.index("-Q") + 1] = str(q_count)
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run USG interval method-only experiments. Defaults to SIFT."
    )
    parser.add_argument("--dataset", default="sift", help="Dataset alias or full dataset name.")
    parser.add_argument("--relation", choices=["both", "overlap", "contain"], default="both")
    parser.add_argument("--bucket", default="s1pct", help="Nasdaq bucket tag, e.g. s1pct, s10pct, or all.")
    parser.add_argument("--prepare-data", action="store_true", help="Generate USG workloads before running.")
    parser.add_argument("--selectivity-buckets", default="", help="Buckets for --prepare-data, e.g. s1pct,s10pct.")
    parser.add_argument("--force-data", action="store_true", help="Overwrite generated workload files.")
    parser.add_argument("--build", action="store_true", help="Build USG before running.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--build-threads", type=int, default=16)
    parser.add_argument("--gt-threads", type=int, default=16)
    parser.add_argument("--eval-k", type=int, default=10)
    parser.add_argument("--gt-k", type=int, default=20)
    parser.add_argument("--run-id", type=int, default=0)
    parser.add_argument("--index-k", default="32")
    parser.add_argument("--ef-con", default="128")
    parser.add_argument("--ef-max", default="800")
    parser.add_argument(
        "--ef-search",
        default="16,24,32,48,56,64,80,96,128,158,196,216,256,386,512,768,1024,1280,2048,5000",
    )
    parser.add_argument("--usg-leap-type", default="MaxLeap")
    parser.add_argument("--usg-repair-mode", default="LifetimeAnchorPoolDistancePrunedK")
    parser.add_argument("--usg-repair-pool-factor", type=int, default=8)
    parser.add_argument("--perf-dir", default="perf")
    args = parser.parse_args()

    dataset = canonical_dataset(args.dataset)
    relations = relation_list(args.relation)

    if args.build:
        run(["make", "build"], args.dry_run)
    maybe_prepare_data(args, dataset, relations)
    for relation in relations:
        run(experiment_command(args, dataset, relation), args.dry_run)


if __name__ == "__main__":
    main()
