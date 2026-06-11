from __future__ import annotations

import os
import subprocess


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
HIPNG_ROOT = os.path.join(REPO_ROOT, "Hi-PNG")
USG_ROOT = os.path.join(REPO_ROOT, "USG")
DATA_DIR = os.path.join(REPO_ROOT, "data")
PERF_DIR = os.path.join(REPO_ROOT, "perf")
FIGURE_DIR = os.path.join(REPO_ROOT, "figures")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def run(cmd: list[str], cwd: str | None = None) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cwd)


def ensure_hipng_binary(name: str) -> str:
    source_files = {
        "groundtruth": "groundtruth.cpp",
        "groundtruth_overlap": "groundtruth_overlap.cpp",
        "test_postfilter_hnsw": "test_postfilter_hnsw.cpp",
        "test_postfilter_hcnng": "test_postfilter_hcnng.cpp",
        "test_quad_tree": "test_quad_tree.cpp",
    }
    if name not in source_files:
        raise ValueError(f"Unsupported Hi-PNG binary target: {name}")

    binary_path = os.path.join(HIPNG_ROOT, "bin", name)
    if os.path.exists(binary_path):
        return binary_path

    ensure_dir(os.path.dirname(binary_path))
    source_path = os.path.join(HIPNG_ROOT, "cplusplus", source_files[name])
    run(
        [
            "g++",
            "-std=c++17",
            "-Ofast",
            "-march=native",
            "-mtune=native",
            "-flto=auto",
            "-fopenmp",
            "-I",
            os.path.join(HIPNG_ROOT, "anns", "include"),
            "-I",
            os.path.join(HIPNG_ROOT, "interval"),
            source_path,
            "-o",
            binary_path,
        ]
    )
    return binary_path


def resolve_usg_binary(name: str, usg_root: str = USG_ROOT) -> str:
    candidates = [
        os.path.join(usg_root, "build", "benchmark", name),
        os.path.join(usg_root, "build_intret", "benchmark", name),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"USG binary not found: {name}. Expected one of: {', '.join(candidates)}"
    )

def query_interval_candidates(
    data_dir: str,
    dataset: str,
    train_dn: str,
    test_dn: str,
) -> list[str]:
    return [
        os.path.join(data_dir, f"{dataset}.{train_dn}.{test_dn}.test.itv"),
        os.path.join(data_dir, f"{dataset}.{test_dn}.test.itv"),
    ]


def query_vector_candidates(
    data_root: str,
    data_dir: str,
    dataset: str,
    train_dn: str,
    test_dn: str,
) -> list[str]:
    return [
        os.path.join(data_dir, f"{dataset}.{train_dn}.{test_dn}.test.fvecs"),
        os.path.join(data_dir, f"{dataset}.{test_dn}.test.fvecs"),
        os.path.join(data_root, f"{dataset}.test.fvecs"),
    ]


def resolve_query_interval_path(
    data_dir: str,
    dataset: str,
    train_dn: str,
    test_dn: str,
) -> str:
    candidates = query_interval_candidates(data_dir, dataset, train_dn, test_dn)
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "Query interval file not found. Tried: " + ", ".join(candidates)
    )


def resolve_query_vector_path(
    data_root: str,
    data_dir: str,
    dataset: str,
    train_dn: str,
    test_dn: str,
) -> str:
    candidates = query_vector_candidates(data_root, data_dir, dataset, train_dn, test_dn)
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "Query vector file not found. Tried: " + ", ".join(candidates)
    )
