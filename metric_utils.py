"""Shared metric and evaluation helpers for USG experiment runners.

Keep metric inference aligned with Hi-PNG's experiment/grid_search.py so
dataset-name-based experiment scripts do not silently drift.
"""


MAGIC_ID = 0x3f3f3f3f


FORCE_EUCLIDEAN_DATASETS = {
    # SIFT is a native Euclidean dataset. Keep it in the force list so the
    # target set reports the same explicit L2 metric policy.
    "sift-128-euclidean",
    # Verified unit-normalized by scripts/check_target_vector_normalization.sh.
    # For unit vectors, squared L2 distance = 2 - 2 * cosine_similarity, so
    # Euclidean/L2 and cosine/angular produce the same nearest-neighbor order.
    "deep-image-96-angular",
    "dbpedia-openai-1000k-angular",
}


def infer_metric_from_name(name: str) -> str:
    """Infer the vector-space metric from a dataset/experiment name."""
    if "euclidean" in name:
        return "euclidean"
    if "hamming" in name:
        return "hamming"
    if "angular" in name:
        return "angular"
    if "dot" in name:
        return "dot"
    raise ValueError(f"Unknown metric in name: {name}")


def experiment_metric(name: str) -> tuple[str, str]:
    """Return the metric used by experiment runners for this dataset."""
    metric = infer_metric_from_name(name)
    if name in FORCE_EUCLIDEAN_DATASETS:
        if metric == "euclidean":
            return (
                "euclidean",
                f"{name} is configured for forced euclidean/L2 search.",
            )
        if metric == "angular":
            return (
                "euclidean",
                f"{name} is unit-normalized; forcing euclidean/L2 as a cosine proxy.",
            )
        raise ValueError(
            f"{name} is configured for forced euclidean/L2 search, but its "
            f"inferred metric is '{metric}', not euclidean/angular."
        )
    if metric in ("euclidean", "angular"):
        return (
            metric,
            f"Dataset metric is {metric}; USG uses the same metric.",
        )
    raise ValueError(
        f"{name} uses metric '{metric}', but the current USG interval runner "
        "support only dense-float euclidean/angular datasets."
    )


def usg_supported_metric(name: str) -> tuple[str, str]:
    """Return the metric supported by the USG interval runner."""
    return experiment_metric(name)


def valid_result_ids(row, topk: int, n_base: int | None = None) -> list[int]:
    """Return valid non-placeholder IDs from a result row."""
    out: list[int] = []
    for raw in list(row)[:topk]:
        idx = int(raw)
        if idx == MAGIC_ID:
            continue
        if n_base is not None and not (0 <= idx < n_base):
            continue
        out.append(idx)
    return out


def recall_at_k_ids(gt_row, pred_row, topk: int, n_base: int | None = None) -> float:
    """Recall@k that never gives credit for padded MAGIC_ID entries.

    If a query has fewer than k true valid answers, the denominator is the
    number of valid ground-truth answers. If it has no valid answer, returning
    no valid prediction is treated as perfect for that query.
    """
    if topk <= 0:
        return 0.0
    gt_valid = valid_result_ids(gt_row, topk, n_base)
    pred_valid = valid_result_ids(pred_row, topk, n_base)
    denom = min(topk, len(gt_valid))
    if denom == 0:
        return 1.0 if len(pred_valid) == 0 else 0.0
    return len(set(gt_valid).intersection(set(pred_valid))) / float(denom)
