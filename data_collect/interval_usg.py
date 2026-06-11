import numpy as np


OVERLAP = "overlap"
CONTAIN = "contain"
QUERY_WITHIN_DATA = "query_within_data"
BOTH_BEFORE = "both_before"
BOTH_AFTER = "both_after"

ADDITIONAL_RELATIONS = (QUERY_WITHIN_DATA, BOTH_BEFORE, BOTH_AFTER)
SUPPORTED_RELATIONS = (OVERLAP, CONTAIN) + ADDITIONAL_RELATIONS
_SELECTIVITY_BUCKET_LABEL_FILTER = None


def selectivity_bucket_defs(semantics: str | None = None):
  return [
      {"label": "0.1%", "low": 0.0, "high": 0.005, "target": 0.001},
      {"label": "1%", "low": 0.005, "high": 0.020, "target": 0.010},
      {"label": "5%", "low": 0.020, "high": 0.075, "target": 0.050},
      {"label": "10%", "low": 0.075, "high": 0.150, "target": 0.100},
      {"label": "50%", "low": 0.400, "high": 0.600, "target": 0.500},
  ]


def semantics_selectivity_bucket_defs(semantics: str):
  if semantics in SUPPORTED_RELATIONS:
    buckets = selectivity_bucket_defs(semantics)
    if _SELECTIVITY_BUCKET_LABEL_FILTER is not None:
      buckets = [
          bucket for bucket in buckets
          if bucket["label"] in _SELECTIVITY_BUCKET_LABEL_FILTER
      ]
      if not buckets:
        raise ValueError("Selectivity bucket filter removed all buckets")
    return buckets
  raise ValueError(f"Unsupported semantics: {semantics}")


def selectivity_bucket_tag(label: str) -> str:
  mapping = {
      "0.1%": "s0_1pct",
      "1%": "s1pct",
      "5%": "s5pct",
      "10%": "s10pct",
      "50%": "s50pct",
  }
  if label not in mapping:
    raise ValueError(f"Unsupported selectivity bucket label: {label}")
  return mapping[label]


def set_selectivity_bucket_filter(tokens: list[str] | None) -> list[str]:
  """Restrict bucket generation to a stable subset of bucket labels.

  Tokens may be canonical labels ("1%"), tags ("s1pct"), or compact numeric
  aliases ("1", "10"). Passing None or an empty list resets to all buckets.
  """
  global _SELECTIVITY_BUCKET_LABEL_FILTER
  if not tokens:
    _SELECTIVITY_BUCKET_LABEL_FILTER = None
    return [bucket["label"] for bucket in selectivity_bucket_defs()]

  buckets = selectivity_bucket_defs()
  aliases = {}
  for bucket in buckets:
    label = bucket["label"]
    tag = selectivity_bucket_tag(label)
    aliases[label.lower()] = label
    aliases[tag.lower()] = label
    aliases[label.rstrip("%").lower()] = label

  selected = []
  for token in tokens:
    key = token.strip().lower()
    if not key:
      continue
    if key not in aliases:
      valid = ", ".join(bucket["label"] for bucket in buckets)
      valid_tags = ", ".join(selectivity_bucket_tag(bucket["label"]) for bucket in buckets)
      raise ValueError(
          f"Unknown selectivity bucket '{token}'. Valid labels: {valid}; "
          f"valid tags: {valid_tags}"
      )
    label = aliases[key]
    if label not in selected:
      selected.append(label)

  if not selected:
    raise ValueError("Selectivity bucket filter is empty")
  _SELECTIVITY_BUCKET_LABEL_FILTER = tuple(selected)
  return selected


class FenwickTree:
  def __init__(self, size: int):
    self.tree = np.zeros(size + 1, dtype=np.int64)

  def add(self, index: int, delta: int) -> None:
    i = index + 1
    while i < self.tree.size:
      self.tree[i] += delta
      i += i & -i

  def prefix_sum(self, index: int) -> int:
    if index < 0:
      return 0
    total = 0
    i = index + 1
    while i > 0:
      total += int(self.tree[i])
      i -= i & -i
    return total


def interval_overlaps(query_left: float, query_right: float,
                      base_left: np.ndarray, base_right: np.ndarray) -> np.ndarray:
  return (base_right >= query_left) & (base_left <= query_right)


def interval_contains_base(query_left: float, query_right: float,
                           base_left: np.ndarray, base_right: np.ndarray) -> np.ndarray:
  return (query_left <= base_left) & (base_right <= query_right)


def interval_relation_match(query_left: float, query_right: float,
                            base_left: np.ndarray, base_right: np.ndarray,
                            semantics: str) -> np.ndarray:
  if semantics == OVERLAP:
    return interval_overlaps(query_left, query_right, base_left, base_right)
  if semantics == CONTAIN:
    return interval_contains_base(query_left, query_right, base_left, base_right)
  if semantics == QUERY_WITHIN_DATA:
    return (base_left <= query_left) & (query_right <= base_right)
  if semantics == BOTH_BEFORE:
    return (base_left <= query_left) & (base_right <= query_right)
  if semantics == BOTH_AFTER:
    return (query_left <= base_left) & (query_right <= base_right)
  raise ValueError(f"Unsupported semantics: {semantics}")


def transform_intervals_for_relation(intervals: np.ndarray, semantics: str) -> np.ndarray:
  intervals = np.asarray(intervals, dtype=np.float32)
  if intervals.size == 0:
    return np.empty((0, 2), dtype=np.float32)
  left = intervals[:, 0]
  right = intervals[:, 1]
  if semantics == CONTAIN:
    out = np.stack([left, right], axis=1)
  elif semantics == OVERLAP:
    out = np.stack([right, left], axis=1)
  elif semantics == QUERY_WITHIN_DATA:
    out = np.stack([-left, -right], axis=1)
  elif semantics == BOTH_BEFORE:
    out = np.stack([-left, right], axis=1)
  elif semantics == BOTH_AFTER:
    out = np.stack([left, -right], axis=1)
  else:
    raise ValueError(f"Unsupported semantics: {semantics}")
  return out.astype(np.float32)


def compute_bucket_counts(q_count: int, n_bucket: int) -> list[int]:
  per_bucket = [q_count // n_bucket] * n_bucket
  for i in range(q_count % n_bucket):
    per_bucket[i] += 1
  return per_bucket


def min_interval_length(left: float, right: float, max_len: float) -> float:
  return min(max_len, max(1.0, np.finfo(np.float32).eps))


def sample_mstg_uniform_intervals(n: int,
                                  left: float,
                                  right: float,
                                  max_len: float,
                                  rng: np.random.Generator) -> np.ndarray:
  """Uniform ranges: sample start/end, then reject by length."""
  timeline_len = right - left
  max_len = min(max_len, timeline_len)
  min_len = min_interval_length(left=left, right=right, max_len=max_len)
  if max_len <= min_len:
    starts = rng.uniform(left, right - max_len, size=n)
    ends = starts + max_len
    return np.stack([starts, ends], axis=1).astype(np.float32)

  out = np.empty((n, 2), dtype=np.float64)
  filled = 0

  # For 0.01T this rejection sampler accepts only a few percent of draws.
  # Use large vectorized chunks so the distribution is reproducible without a
  # Python loop per interval.
  min_batch = 8192
  max_batch = 4_000_000
  accept_est = max((max_len - min_len) / timeline_len, 1e-4)

  while filled < n:
    remaining = n - filled
    batch = int(np.ceil(remaining / accept_est * 1.10))
    batch = min(max_batch, max(min_batch, batch))

    starts = rng.uniform(left, right, size=batch)
    ends = starts + rng.random(batch) * (right - starts)
    lengths = ends - starts
    keep = np.flatnonzero((lengths >= min_len) & (lengths <= max_len))
    if keep.size == 0:
      continue
    take = min(remaining, int(keep.size))
    chosen = keep[:take]
    out[filled:filled + take, 0] = starts[chosen]
    out[filled:filled + take, 1] = ends[chosen]
    filled += take

  return out.astype(np.float32)


def build_bounded_zipf_cdf(zipf_bins: int, alpha: float, beta: float) -> np.ndarray:
  if zipf_bins <= 0:
    raise ValueError("--zipf_bins must be > 0")
  if alpha <= 0.0:
    raise ValueError("--zipf_alpha must be > 0")
  if beta < 0.0:
    raise ValueError("--zipf_beta must be >= 0")

  ranks = np.arange(1, zipf_bins + 1, dtype=np.float64)
  weights = np.power(ranks + beta, -alpha, dtype=np.float64)
  weights /= np.sum(weights)
  cdf = np.cumsum(weights, dtype=np.float64)
  cdf[-1] = 1.0
  return cdf


def sample_bounded_zipf_ranks(batch: int, cdf: np.ndarray,
                              rng: np.random.Generator) -> np.ndarray:
  u = rng.random(batch)
  ranks = np.searchsorted(cdf, u, side="left")
  ranks = np.clip(ranks, 0, cdf.size - 1)
  return ranks + 1


def sample_train_lengths(n: int,
                         left: float,
                         right: float,
                         max_len: float,
                         distribution: str,
                         zipf_alpha: float,
                         zipf_beta: float,
                         zipf_bins: int,
                         rng: np.random.Generator) -> np.ndarray:
  min_len = min_interval_length(left=left, right=right, max_len=max_len)
  if max_len <= min_len:
    return np.full(n, max_len, dtype=np.float64)

  if distribution == "uniform":
    return rng.uniform(min_len, max_len, size=n)

  if distribution != "zipf":
    raise ValueError(f"Unsupported train length distribution: {distribution}")

  cdf = build_bounded_zipf_cdf(zipf_bins=zipf_bins, alpha=zipf_alpha, beta=zipf_beta)
  ranks = sample_bounded_zipf_ranks(batch=n, cdf=cdf, rng=rng)
  candidates = np.linspace(min_len, max_len, num=zipf_bins, dtype=np.float64)
  return candidates[ranks - 1]


def make_base_intervals(n: int,
                        left: float,
                        right: float,
                        max_len: float,
                        distribution: str,
                        zipf_alpha: float,
                        zipf_beta: float,
                        zipf_bins: int,
                        rng: np.random.Generator) -> np.ndarray:
  timeline_len = right - left
  if timeline_len <= 0.0:
    raise ValueError("right must be greater than left")
  if max_len <= 0.0:
    raise ValueError("max_len must be positive")

  if distribution == "uniform":
    return sample_mstg_uniform_intervals(
        n=n,
        left=left,
        right=right,
        max_len=max_len,
        rng=rng,
    )

  lengths = sample_train_lengths(
      n=n,
      left=left,
      right=right,
      max_len=max_len,
      distribution=distribution,
      zipf_alpha=zipf_alpha,
      zipf_beta=zipf_beta,
      zipf_bins=zipf_bins,
      rng=rng,
  )
  if np.any(lengths > timeline_len):
    raise ValueError("sampled interval length exceeds the timeline length")
  starts = rng.uniform(left, right - lengths, size=n)
  ends = starts + lengths
  return np.stack([starts, ends], axis=1).astype(np.float32)


def prepare_overlap_selectivity(base_itv: np.ndarray) -> dict:
  return {
      "n": int(base_itv.shape[0]),
      "base_left": base_itv[:, 0].astype(np.float64),
      "base_right": base_itv[:, 1].astype(np.float64),
      "base_left_sorted": np.sort(base_itv[:, 0].astype(np.float64)),
      "base_right_sorted": np.sort(base_itv[:, 1].astype(np.float64)),
  }


def compute_overlap_selectivity(prepared: dict,
                                q_left: np.ndarray,
                                q_right: np.ndarray) -> np.ndarray:
  q_left = np.asarray(q_left, dtype=np.float64)
  q_right = np.asarray(q_right, dtype=np.float64)
  n = prepared["n"]
  num_end_before = np.searchsorted(prepared["base_right_sorted"], q_left, side="left")
  num_start_after = n - np.searchsorted(prepared["base_left_sorted"], q_right, side="right")
  overlap = n - (num_end_before + num_start_after)
  return overlap.astype(np.float64) / float(n)


def prepare_containment_selectivity(base_itv: np.ndarray) -> dict:
  base_left = base_itv[:, 0].astype(np.float64)
  base_right = base_itv[:, 1].astype(np.float64)
  right_values = np.sort(np.unique(base_right))
  return {
      "n": int(base_itv.shape[0]),
      "base_left": base_left,
      "base_right": base_right,
      "base_left_desc_order": np.argsort(-base_left, kind="mergesort"),
      "base_right_rank": np.searchsorted(right_values, base_right, side="left"),
      "right_values": right_values,
  }


def compute_containment_selectivity(prepared: dict,
                                    q_left: np.ndarray,
                                    q_right: np.ndarray) -> np.ndarray:
  q_left = np.asarray(q_left, dtype=np.float64)
  q_right = np.asarray(q_right, dtype=np.float64)
  order = np.argsort(-q_left, kind="mergesort")
  ft = FenwickTree(prepared["right_values"].size)
  out = np.zeros(q_left.shape[0], dtype=np.float64)

  base_ptr = 0
  base_order = prepared["base_left_desc_order"]
  base_left = prepared["base_left"]
  base_right_rank = prepared["base_right_rank"]

  for qi in order:
    ql = q_left[qi]
    while base_ptr < base_order.size and base_left[base_order[base_ptr]] >= ql:
      base_idx = int(base_order[base_ptr])
      ft.add(int(base_right_rank[base_idx]), 1)
      base_ptr += 1

    right_pos = np.searchsorted(prepared["right_values"], q_right[qi], side="right") - 1
    if right_pos >= 0:
      out[qi] = ft.prefix_sum(int(right_pos)) / float(prepared["n"])

  return out


def prepare_transformed_dominance_selectivity(base_itv: np.ndarray,
                                             semantics: str) -> dict:
  transformed = transform_intervals_for_relation(base_itv, semantics).astype(np.float64)
  base_x = transformed[:, 0]
  base_y = transformed[:, 1]
  y_values = np.sort(np.unique(base_y))
  return {
      "n": int(base_itv.shape[0]),
      "base_x": base_x,
      "base_y": base_y,
      "base_x_desc_order": np.argsort(-base_x, kind="mergesort"),
      "base_y_rank": np.searchsorted(y_values, base_y, side="left"),
      "y_values": y_values,
  }


def compute_transformed_dominance_selectivity(prepared: dict,
                                             q_left: np.ndarray,
                                             q_right: np.ndarray) -> np.ndarray:
  query_itv = np.stack([
      np.asarray(q_left, dtype=np.float32),
      np.asarray(q_right, dtype=np.float32),
  ], axis=1)
  transformed = transform_intervals_for_relation(
      query_itv, prepared["semantics"]
  ).astype(np.float64)
  q_x = transformed[:, 0]
  q_y = transformed[:, 1]
  order = np.argsort(-q_x, kind="mergesort")
  ft = FenwickTree(prepared["y_values"].size)
  out = np.zeros(q_x.shape[0], dtype=np.float64)

  base_ptr = 0
  base_order = prepared["base_x_desc_order"]
  base_x = prepared["base_x"]
  base_y_rank = prepared["base_y_rank"]

  for qi in order:
    qx = q_x[qi]
    while base_ptr < base_order.size and base_x[base_order[base_ptr]] >= qx:
      base_idx = int(base_order[base_ptr])
      ft.add(int(base_y_rank[base_idx]), 1)
      base_ptr += 1

    y_pos = np.searchsorted(prepared["y_values"], q_y[qi], side="right") - 1
    if y_pos >= 0:
      out[qi] = ft.prefix_sum(int(y_pos)) / float(prepared["n"])

  return out


def prepare_selectivity(base_itv: np.ndarray, semantics: str) -> dict:
  if semantics == OVERLAP:
    prepared = prepare_overlap_selectivity(base_itv)
  elif semantics == CONTAIN:
    prepared = prepare_containment_selectivity(base_itv)
  elif semantics in ADDITIONAL_RELATIONS:
    prepared = prepare_transformed_dominance_selectivity(base_itv, semantics)
  else:
    raise ValueError(f"Unsupported semantics: {semantics}")
  prepared["semantics"] = semantics
  return prepared


def compute_selectivity(prepared: dict,
                        q_left: np.ndarray,
                        q_right: np.ndarray) -> np.ndarray:
  if prepared["semantics"] == OVERLAP:
    return compute_overlap_selectivity(prepared, q_left, q_right)
  if prepared["semantics"] == CONTAIN:
    return compute_containment_selectivity(prepared, q_left, q_right)
  return compute_transformed_dominance_selectivity(prepared, q_left, q_right)


def compute_interval_selectivity(prepared: dict, query_itv: np.ndarray) -> np.ndarray:
  query_itv = np.asarray(query_itv, dtype=np.float32)
  if query_itv.size == 0:
    return np.empty((0,), dtype=np.float64)
  return compute_selectivity(
      prepared,
      query_itv[:, 0].astype(np.float64),
      query_itv[:, 1].astype(np.float64),
  )


def draw_overlap_candidate_queries(batch: int,
                                   left: float,
                                   right: float,
                                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  timeline_len = right - left
  q_left = rng.uniform(left, right, size=batch)
  mode = rng.random(size=batch)
  width = np.empty(batch, dtype=np.float64)

  m0 = mode < 0.25
  width[m0] = 0.0

  m1 = (mode >= 0.25) & (mode < 0.60)
  width[m1] = rng.uniform(0.0, 0.03 * timeline_len, size=int(np.sum(m1)))

  m2 = (mode >= 0.60) & (mode < 0.85)
  width[m2] = rng.uniform(0.03 * timeline_len, 0.30 * timeline_len, size=int(np.sum(m2)))

  m3 = mode >= 0.85
  if np.any(m3):
    w3 = rng.uniform(0.30 * timeline_len, timeline_len, size=int(np.sum(m3)))
    max_left = np.maximum(left, right - w3)
    q_left[m3] = rng.uniform(left, max_left)
    width[m3] = w3

  q_right = np.minimum(q_left + width, right)
  return q_left, q_right


def draw_containment_candidate_queries(batch: int,
                                       left: float,
                                       right: float,
                                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  timeline_len = right - left
  min_len = max(1e-6 * timeline_len, np.finfo(np.float32).eps)
  center_low = left + 0.5 * min_len
  center_high = right - 0.5 * min_len
  if center_low < center_high:
    center = rng.uniform(center_low, center_high, size=batch)
  else:
    center = np.full(batch, 0.5 * (left + right), dtype=np.float64)

  mode = rng.random(size=batch)
  width = np.empty(batch, dtype=np.float64)

  m0 = mode < 0.40
  width[m0] = rng.uniform(min_len, 0.05 * timeline_len, size=int(np.sum(m0)))

  m1 = (mode >= 0.40) & (mode < 0.80)
  width[m1] = rng.uniform(0.05 * timeline_len, 0.30 * timeline_len, size=int(np.sum(m1)))

  m2 = mode >= 0.80
  width[m2] = rng.uniform(0.30 * timeline_len, timeline_len, size=int(np.sum(m2)))

  half_width = 0.5 * width
  half_width = np.minimum(half_width, np.minimum(center - left, right - center))
  half_width = np.maximum(half_width, 0.5 * min_len)

  q_left = np.maximum(left, center - half_width)
  q_right = np.minimum(right, center + half_width)
  return q_left, q_right


def draw_query_within_data_candidate_queries(batch: int,
                                             left: float,
                                             right: float,
                                             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  timeline_len = right - left
  center = rng.uniform(left, right, size=batch)
  mode = rng.random(size=batch)
  width = np.empty(batch, dtype=np.float64)

  m0 = mode < 0.35
  width[m0] = 0.0

  m1 = (mode >= 0.35) & (mode < 0.70)
  width[m1] = rng.uniform(0.0, 0.05 * timeline_len, size=int(np.sum(m1)))

  m2 = (mode >= 0.70) & (mode < 0.90)
  width[m2] = rng.uniform(0.05 * timeline_len, 0.30 * timeline_len, size=int(np.sum(m2)))

  m3 = mode >= 0.90
  width[m3] = rng.uniform(0.30 * timeline_len, timeline_len, size=int(np.sum(m3)))

  half_width = 0.5 * width
  q_left = np.maximum(left, center - half_width)
  q_right = np.minimum(right, center + half_width)
  return q_left, q_right


def draw_endpoint_dominance_candidate_queries(batch: int,
                                             left: float,
                                             right: float,
                                             semantics: str,
                                             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  timeline_len = right - left
  mode = rng.random(size=batch)
  a = np.empty(batch, dtype=np.float64)
  b = np.empty(batch, dtype=np.float64)

  uniform = mode < 0.45
  a[uniform] = rng.uniform(left, right, size=int(np.sum(uniform)))
  b[uniform] = rng.uniform(left, right, size=int(np.sum(uniform)))

  edge = (mode >= 0.45) & (mode < 0.80)
  if np.any(edge):
    count = int(np.sum(edge))
    if semantics == BOTH_BEFORE:
      scaled = rng.beta(0.7, 2.5, size=(count, 2))
    elif semantics == BOTH_AFTER:
      scaled = rng.beta(2.5, 0.7, size=(count, 2))
    else:
      raise ValueError(f"Unsupported semantics: {semantics}")
    a[edge] = left + timeline_len * scaled[:, 0]
    b[edge] = left + timeline_len * scaled[:, 1]

  # Low-selectivity endpoint-dominance queries live at the timeline edge.
  # Sample that region directly so full SIFT paired buckets do not depend on
  # rare rejection-sampling hits.
  extreme = mode >= 0.80
  if np.any(extreme):
    count = int(np.sum(extreme))
    if semantics == BOTH_BEFORE:
      scaled = rng.uniform(0.0, 0.01, size=(count, 2))
    elif semantics == BOTH_AFTER:
      scaled = rng.uniform(0.99, 1.0, size=(count, 2))
    else:
      raise ValueError(f"Unsupported semantics: {semantics}")
    a[extreme] = left + timeline_len * scaled[:, 0]
    b[extreme] = left + timeline_len * scaled[:, 1]

  q_left = np.minimum(a, b)
  q_right = np.maximum(a, b)
  return q_left, q_right


def draw_candidate_queries(batch: int,
                           left: float,
                           right: float,
                           semantics: str,
                           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  if semantics == OVERLAP:
    return draw_overlap_candidate_queries(batch=batch, left=left, right=right, rng=rng)
  if semantics == CONTAIN:
    return draw_containment_candidate_queries(batch=batch, left=left, right=right, rng=rng)
  if semantics == QUERY_WITHIN_DATA:
    return draw_query_within_data_candidate_queries(
        batch=batch, left=left, right=right, rng=rng
    )
  if semantics in (BOTH_BEFORE, BOTH_AFTER):
    return draw_endpoint_dominance_candidate_queries(
        batch=batch, left=left, right=right, semantics=semantics, rng=rng
    )
  raise ValueError(f"Unsupported semantics: {semantics}")


def search_interval_around_centers(centers: np.ndarray,
                                   bucket: dict,
                                   left: float,
                                   right: float,
                                   prepared: dict,
                                   min_width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  timeline_len = right - left
  eps = max(1e-6 * timeline_len, np.finfo(np.float32).eps)
  low = np.zeros(centers.shape[0], dtype=np.float64)
  high = np.full(centers.shape[0], timeline_len, dtype=np.float64)
  best_gap = np.full(centers.shape[0], np.inf, dtype=np.float64)
  best_left = np.full(centers.shape[0], left, dtype=np.float64)
  best_right = np.full(centers.shape[0], left, dtype=np.float64)
  best_sel = np.full(centers.shape[0], 0.0, dtype=np.float64)
  active = np.ones(centers.shape[0], dtype=bool)
  accepted = np.zeros(centers.shape[0], dtype=bool)

  for _ in range(48):
    active_idx = np.flatnonzero(active)
    if active_idx.size == 0:
      break

    mid = 0.5 * (low[active_idx] + high[active_idx])
    q_left = np.maximum(left, centers[active_idx] - mid)
    q_right = np.minimum(right, centers[active_idx] + mid)

    if min_width > 0.0:
      too_short = (q_right - q_left) < min_width
      if np.any(too_short):
        half = 0.5 * min_width
        c = centers[active_idx[too_short]]
        q_left[too_short] = np.maximum(left, c - half)
        q_right[too_short] = np.minimum(right, c + half)

    sel = compute_selectivity(prepared, q_left, q_right)
    gap = np.abs(sel - bucket["target"])

    better = gap < best_gap[active_idx]
    if np.any(better):
      keep_idx = active_idx[better]
      best_gap[keep_idx] = gap[better]
      best_left[keep_idx] = q_left[better]
      best_right[keep_idx] = q_right[better]
      best_sel[keep_idx] = sel[better]

    in_bucket = (sel >= bucket["low"]) & (sel < bucket["high"])
    if np.any(in_bucket):
      accepted[active_idx[in_bucket]] = True

    below_target = sel < bucket["target"]
    low[active_idx[below_target]] = mid[below_target]
    high[active_idx[~below_target]] = mid[~below_target]

    converged = (high[active_idx] - low[active_idx]) < eps
    active[active_idx[in_bucket | converged]] = False

  return (
      np.stack([best_left, best_right], axis=1).astype(np.float32),
      best_sel,
      accepted,
  )


def targeted_queries_for_bucket(need: int,
                                bucket: dict,
                                left: float,
                                right: float,
                                prepared: dict,
                                rng: np.random.Generator,
                                min_width: float) -> tuple[np.ndarray, np.ndarray]:
  if need <= 0:
    return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float64)

  chosen_q = []
  chosen_s = []
  attempts = 0

  while len(chosen_q) < need and attempts < 10:
    attempts += 1
    batch = max((need - len(chosen_q)) * 32, 512)
    centers = rng.uniform(left, right, size=batch)
    q_batch, _, accepted = search_interval_around_centers(
        centers=centers,
        bucket=bucket,
        left=left,
        right=right,
        prepared=prepared,
        min_width=min_width,
    )

    idx = np.flatnonzero(accepted)
    if idx.size == 0:
      continue

    rng.shuffle(idx)
    q_candidate = q_batch[idx].astype(np.float32)
    s_candidate = compute_interval_selectivity(prepared, q_candidate)
    valid = np.flatnonzero((s_candidate >= bucket["low"]) & (s_candidate < bucket["high"]))
    if valid.size == 0:
      continue

    take = min(need - len(chosen_q), valid.size)
    valid = valid[:take]
    chosen_q.extend(q_candidate[valid].tolist())
    chosen_s.extend(s_candidate[valid].tolist())

  if chosen_q:
    return np.asarray(chosen_q, dtype=np.float32), np.asarray(chosen_s, dtype=np.float64)
  return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float64)


def nearest_target_fallback(need: int,
                            bucket: dict,
                            left: float,
                            right: float,
                            semantics: str,
                            prepared: dict,
                            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  if need <= 0:
    return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float64)

  chosen_q = []
  chosen_s = []
  attempts = 0

  while len(chosen_q) < need and attempts < 12:
    attempts += 1
    batch = max((need - len(chosen_q)) * 256, 32768)
    q_left, q_right = draw_candidate_queries(
        batch=batch,
        left=left,
        right=right,
        semantics=semantics,
        rng=rng,
    )
    sel = compute_selectivity(prepared, q_left, q_right)
    in_bucket = (sel >= bucket["low"]) & (sel < bucket["high"])
    idx = np.flatnonzero(in_bucket)
    if idx.size == 0:
      continue

    q_candidate = np.stack([q_left[idx], q_right[idx]], axis=1).astype(np.float32)
    s_candidate = compute_interval_selectivity(prepared, q_candidate)
    valid = np.flatnonzero((s_candidate >= bucket["low"]) & (s_candidate < bucket["high"]))
    if valid.size == 0:
      continue

    order = valid[np.argsort(np.abs(s_candidate[valid] - bucket["target"]))]
    take = min(need - len(chosen_q), order.size)
    pick = order[:take]
    chosen_q.extend(q_candidate[pick].tolist())
    chosen_s.extend(s_candidate[pick].tolist())

  if chosen_q:
    return np.asarray(chosen_q, dtype=np.float32), np.asarray(chosen_s, dtype=np.float64)
  return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float64)


def sample_queries_for_bucket(need: int,
                              bucket: dict,
                              left: float,
                              right: float,
                              semantics: str,
                              prepared: dict,
                              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  if need <= 0:
    return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float64)

  min_width = 0.0
  if semantics == CONTAIN:
    min_width = max(1e-6 * (right - left), np.finfo(np.float32).eps)

  chosen_q = []
  chosen_s = []
  rounds = 0
  max_rounds = 24 if semantics in ADDITIONAL_RELATIONS else 12
  batch_factor = 32 if semantics in ADDITIONAL_RELATIONS else 12
  while len(chosen_q) < need and rounds < max_rounds:
    rounds += 1
    batch = max((need - len(chosen_q)) * batch_factor, 4096)
    q_left, q_right = draw_candidate_queries(
        batch=batch,
        left=left,
        right=right,
        semantics=semantics,
        rng=rng,
    )
    sel = compute_selectivity(prepared, q_left, q_right)
    mask = (sel >= bucket["low"]) & (sel < bucket["high"])
    idx = np.flatnonzero(mask)
    if idx.size == 0:
      continue

    q_candidate = np.stack([q_left[idx], q_right[idx]], axis=1).astype(np.float32)
    s_candidate = compute_interval_selectivity(prepared, q_candidate)
    valid = np.flatnonzero((s_candidate >= bucket["low"]) & (s_candidate < bucket["high"]))
    if valid.size == 0:
      continue

    take = min(need - len(chosen_q), valid.size)
    valid = valid[:take]
    chosen_q.extend(q_candidate[valid].tolist())
    chosen_s.extend(s_candidate[valid].tolist())

  if len(chosen_q) < need and semantics not in ADDITIONAL_RELATIONS:
    q_targeted, s_targeted = targeted_queries_for_bucket(
        need=need - len(chosen_q),
        bucket=bucket,
        left=left,
        right=right,
        prepared=prepared,
        rng=rng,
        min_width=min_width,
    )
    if q_targeted.size > 0:
      chosen_q.extend(q_targeted.tolist())
      chosen_s.extend(s_targeted.tolist())

  if len(chosen_q) < need:
    q_fallback, s_fallback = nearest_target_fallback(
        need=need - len(chosen_q),
        bucket=bucket,
        left=left,
        right=right,
        semantics=semantics,
        prepared=prepared,
        rng=rng,
    )
    chosen_q.extend(q_fallback.tolist())
    chosen_s.extend(s_fallback.tolist())

  if len(chosen_q) < need:
    raise RuntimeError(
        f"Failed to generate {need} in-range queries for {semantics} bucket "
        f"{bucket['label']} in [{bucket['low']}, {bucket['high']}). "
        f"Generated only {len(chosen_q)}."
    )

  q = np.asarray(chosen_q, dtype=np.float32)
  s = np.asarray(chosen_s, dtype=np.float64)
  out_of_range = np.sum((s < bucket["low"]) | (s >= bucket["high"]))
  if out_of_range > 0:
    raise RuntimeError(
        f"{semantics} bucket {bucket['label']} has {int(out_of_range)}/{len(s)} "
        f"queries outside target range [{bucket['low']}, {bucket['high']})"
    )
  return q, s


def summarize_query_selectivity(query_sel: np.ndarray) -> dict:
  return {
      "count": int(query_sel.shape[0]),
      "min": float(np.min(query_sel)),
      "mean": float(np.mean(query_sel)),
      "max": float(np.max(query_sel)),
      "p50": float(np.percentile(query_sel, 50)),
      "p90": float(np.percentile(query_sel, 90)),
      "p99": float(np.percentile(query_sel, 99)),
  }


def build_bucket_report(query_sel: np.ndarray, semantics: str) -> list[dict]:
  report = []
  for bucket in semantics_selectivity_bucket_defs(semantics):
    mask = (query_sel >= bucket["low"]) & (query_sel < bucket["high"])
    values = query_sel[mask]
    report.append({
        "bucket": bucket["label"],
        "target_range": [bucket["low"], bucket["high"]],
        "target_selectivity": float(bucket["target"]),
        "count": int(np.sum(mask)),
        "achieved_min": float(np.min(values)) if values.size else None,
        "achieved_mean": float(np.mean(values)) if values.size else None,
        "achieved_max": float(np.max(values)) if values.size else None,
    })
  return report


def _generated_bucket_report(bucket: dict,
                             count_requested: int,
                             s_bucket: np.ndarray) -> dict:
  in_bucket = (s_bucket >= bucket["low"]) & (s_bucket < bucket["high"])
  return {
      "bucket": bucket["label"],
      "target_range": [bucket["low"], bucket["high"]],
      "target_selectivity": float(bucket["target"]),
      "count_requested": int(count_requested),
      "count_generated": int(s_bucket.size),
      "count_in_bucket": int(np.sum(in_bucket)),
      "achieved_min": float(np.min(s_bucket)) if s_bucket.size else None,
      "achieved_mean": float(np.mean(s_bucket)) if s_bucket.size else None,
      "achieved_max": float(np.max(s_bucket)) if s_bucket.size else None,
  }


def paired_query_intervals(q_count: int,
                           left: float,
                           right: float,
                           base_itv: np.ndarray,
                           semantics: str,
                           rng: np.random.Generator,
                           ) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict]]:
  buckets = semantics_selectivity_bucket_defs(semantics)
  prepared = prepare_selectivity(base_itv=base_itv, semantics=semantics)

  all_q = []
  all_s = []
  row_meta = []
  report = []
  expanded_query_id = 0

  for bucket in buckets:
    q_bucket, s_bucket = sample_queries_for_bucket(
        need=q_count,
        bucket=bucket,
        left=left,
        right=right,
        semantics=semantics,
        prepared=prepared,
        rng=rng,
    )
    all_q.append(q_bucket)
    all_s.append(s_bucket)
    report.append(_generated_bucket_report(bucket, q_count, s_bucket))

    for original_query_id, (query_itv, actual_selectivity) in enumerate(zip(q_bucket, s_bucket)):
      row_meta.append({
          "expanded_query_id": int(expanded_query_id),
          "original_query_id": int(original_query_id),
          "bucket": bucket["label"],
          "target_selectivity": float(bucket["target"]),
          "actual_selectivity": float(actual_selectivity),
          "left": float(query_itv[0]),
          "right": float(query_itv[1]),
      })
      expanded_query_id += 1

  return (
      np.concatenate(all_q, axis=0).astype(np.float32),
      np.concatenate(all_s, axis=0),
      row_meta,
      report,
  )


def bucketed_query_intervals(q_count: int,
                             left: float,
                             right: float,
                             base_itv: np.ndarray,
                             semantics: str,
                             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, list[dict]]:
  buckets = semantics_selectivity_bucket_defs(semantics)
  prepared = prepare_selectivity(base_itv=base_itv, semantics=semantics)
  per_bucket = compute_bucket_counts(q_count=q_count, n_bucket=len(buckets))

  all_q = []
  all_s = []
  report = []
  for bucket, cnt in zip(buckets, per_bucket):
    q_bucket, s_bucket = sample_queries_for_bucket(
        need=cnt,
        bucket=bucket,
        left=left,
        right=right,
        semantics=semantics,
        prepared=prepared,
        rng=rng,
    )
    all_q.append(q_bucket)
    all_s.append(s_bucket)
    report.append(_generated_bucket_report(bucket, cnt, s_bucket))

  return (
      np.concatenate(all_q, axis=0).astype(np.float32),
      np.concatenate(all_s, axis=0),
      report,
  )
