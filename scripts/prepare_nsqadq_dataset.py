#!/usr/bin/env python3
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import math
import os
import struct
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

try:
  from repo_paths import DATA_DIR, ensure_dir
except ImportError:
  DATA_DIR = str(REPO_ROOT / "data")

  def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


DEFAULT_LFS_URL = ""
DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_METRIC = "euclidean"
DEFAULT_DATASET_NAME = "nsqadq-bge-base-768-euclidean"
DEFAULT_EMBEDDING_PREFIX = ""

# NSQADQ/Nasdaq source news is concentrated in 2012-2022, while extracted
# temporal annotations can use open-bound sentinels such as 0001/9999. The
# paper protocol clips only true open bounds to this fixed observation window;
# finite endpoints outside the window are treated as extraction noise and dropped.
NSQADQ_MIN_TS = "2010-01-01T00:00:00"
NSQADQ_MAX_TS = "2024-12-31T23:59:59"


@dataclass(frozen=True)
class EventRecord:
  stable_id: str
  split_key: str
  uid: str
  corpus_id: str
  chunk_number: str
  event_index: int
  event_text: str
  entity: list[str]
  begin_iso: str
  end_iso: str
  begin_ts: float
  end_ts: float
  begin_was_open: bool
  end_was_open: bool
  chunk_text: str | None


@dataclass(frozen=True)
class EventCandidate:
  stable_id: str
  split_key: str
  uid: str
  corpus_id: str
  chunk_number: str
  event_index: int
  event_text: str
  entity: list[str]
  begin_iso: str
  end_iso: str
  begin_ts: float
  end_ts: float
  chunk_text: str | None


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          "Prepare the NSQADQ/Nasdaq temporal-event dataset from TA-RAG "
          "extracted_time_interval.json for interval-filtered ANNS experiments."
      )
  )
  parser.add_argument(
      "--input_json",
      default="",
      help=(
          "Path to extracted_time_interval.json. If absent with --download, "
          "the Git LFS object is downloaded first."
      ),
  )
  parser.add_argument(
      "--download",
      action="store_true",
      help="Download extracted_time_interval.json from --download_url.",
  )
  parser.add_argument(
      "--download_url",
      default=DEFAULT_LFS_URL,
      help="URL for extracted_time_interval.json. No URL is bundled by default.",
  )
  parser.add_argument("--dataset_name", default=DEFAULT_DATASET_NAME)
  parser.add_argument("--output_dir", default=os.path.join(DATA_DIR, "nsqadq"))
  parser.add_argument("--model_name", default=DEFAULT_MODEL)
  parser.add_argument(
      "--metric",
      choices=["euclidean", "angular"],
      default=DEFAULT_METRIC,
      help=(
          "Experiment distance metric. The dataset name must contain this token "
          "so downstream workload/ground-truth generation selects the intended "
          "metric from the vector-file path."
      ),
  )
  parser.add_argument(
      "--device",
      default="auto",
      help="Embedding device: auto, cpu, cuda, cuda:0, cuda:1, ...",
  )
  parser.add_argument(
      "--allow_cpu_fallback",
      action="store_true",
      help="Allow CPU if --device requests CUDA but CUDA is unavailable.",
  )
  parser.add_argument("--batch_size", type=int, default=128)
  parser.add_argument(
      "--trust_remote_code",
      action=argparse.BooleanOptionalAction,
      default=False,
      help="Passed to SentenceTransformer. The default BGE model does not require it.",
  )
  parser.add_argument(
      "--normalize_embeddings",
      action=argparse.BooleanOptionalAction,
      default=False,
      help="Normalize embeddings. Disabled by default for the Euclidean workload so raw BGE embeddings are evaluated with L2; enable for angular/cosine evaluation.",
  )
  parser.add_argument(
      "--embedding_prefix",
      default=DEFAULT_EMBEDDING_PREFIX,
      help="Text prefix used before embedding event text.",
  )
  parser.add_argument(
      "--text_mode",
      choices=["event", "event_entity", "event_with_chunk_title"],
      default="event",
      help="Text material sent to the embedding model.",
  )
  parser.add_argument(
      "--split_unit",
      choices=["corpus", "chunk", "event"],
      default="corpus",
      help=(
          "Unit used for stable train/test splitting. Data objects are still "
          "individual events; this only controls leakage-safe grouping."
      ),
  )
  parser.add_argument("--test_fraction", type=float, default=0.10)
  parser.add_argument("--seed", type=int, default=2027)
  parser.add_argument("--max_events", type=int, default=0, help="0 means no cap.")
  parser.add_argument("--max_train", type=int, default=0, help="0 means no cap.")
  parser.add_argument(
      "--max_test",
      type=int,
      default=10000,
      help=(
          "Target query-event count. When >0, whole split groups are randomly "
          "selected with a fixed seed until this target is reached, and all "
          "remaining groups stay in train. 0 falls back to --test_fraction."
      ),
  )
  parser.add_argument(
      "--keep_both_open_intervals",
      action="store_true",
      help=(
          "Keep intervals whose two bounds are both open by mapping them to "
          "the full observation window. The paper-quality default drops them "
          "because they carry no temporal selectivity."
      ),
  )
  parser.add_argument("--min_interval_seconds", type=float, default=1.0)
  parser.add_argument(
      "--include_chunk_text_metadata",
      action="store_true",
      help="Store full chunk_text in JSONL metadata. This can be very large.",
  )
  parser.add_argument("--k", type=int, default=10, help=argparse.SUPPRESS)
  parser.add_argument("--num_threads", type=int, default=16, help=argparse.SUPPRESS)
  parser.add_argument(
      "--generate_groundtruth",
      action="store_true",
      help=(
          "Deprecated. Stage-2 workload generation now owns query intervals "
          "and ground truth; this preparation script only writes Stage-1 data."
      ),
  )
  parser.add_argument(
      "--force",
      action="store_true",
      help="Overwrite existing output files.",
  )
  parser.add_argument(
      "--dry_run",
      action="store_true",
      help="Parse/count records and report metadata without embedding or writing fvecs.",
  )
  return parser.parse_args()


def normalize_numeric_timestamp(value: float) -> float | None:
  if math.isnan(value):
    return None
  if math.isinf(value):
    return value

  # Some source rows use epoch milliseconds. Convert them to seconds when the
  # value is too large to be a valid Python/ISO Unix-second timestamp.
  max_unix_seconds = 253402300799.0  # 9999-12-31T23:59:59Z
  if abs(value) > max_unix_seconds and abs(value / 1000.0) <= max_unix_seconds:
    value = value / 1000.0
  return value if math.isfinite(value) else None


def parse_iso_time_to_timestamp(value: Any) -> float | None:
  if value is None:
    return None
  if isinstance(value, (int, float)):
    return normalize_numeric_timestamp(float(value))
  if not isinstance(value, str):
    return None
  text = value.strip()
  if not text:
    return None
  lower = text.lower()
  if lower in {"-inf", "-infinity"}:
    return -math.inf
  if lower in {"inf", "+inf", "infinity", "+infinity"}:
    return math.inf
  if text.startswith("0001-"):
    return -math.inf
  if text.startswith("9999-"):
    return math.inf
  try:
    if text.endswith("Z"):
      dt = datetime.fromisoformat(text[:-1] + "+00:00")
    else:
      dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
      dt = dt.replace(tzinfo=timezone.utc)
    else:
      dt = dt.astimezone(timezone.utc)
    parsed = float(dt.timestamp())
    return normalize_numeric_timestamp(parsed)
  except ValueError:
    try:
      parsed = float(text)
    except ValueError:
      return None
    return normalize_numeric_timestamp(parsed)


def parse_partial_date_bound(text: str, is_end: bool) -> float | None:
  """Expand date-only interval bounds according to their stated granularity."""
  try:
    if len(text) == 4 and text.isdigit():
      year = int(text)
      if not 1 <= year <= 9999:
        return None
      month = 12 if is_end else 1
      day = 31 if is_end else 1
    elif (
        len(text) == 7
        and text[4] == "-"
        and text[:4].isdigit()
        and text[5:7].isdigit()
    ):
      year = int(text[:4])
      month = int(text[5:7])
      if not (1 <= year <= 9999 and 1 <= month <= 12):
        return None
      day = calendar.monthrange(year, month)[1] if is_end else 1
    elif (
        len(text) == 10
        and text[4] == "-"
        and text[7] == "-"
        and text[:4].isdigit()
        and text[5:7].isdigit()
        and text[8:10].isdigit()
    ):
      year = int(text[:4])
      month = int(text[5:7])
      day = int(text[8:10])
      datetime(year, month, day, tzinfo=timezone.utc)
    else:
      return None

    if is_end:
      dt = datetime(year, month, day, 23, 59, 59, tzinfo=timezone.utc)
    else:
      dt = datetime(year, month, day, 0, 0, 0, tzinfo=timezone.utc)
    return float(dt.timestamp())
  except ValueError:
    return None


def parse_interval_bound_to_timestamp(value: Any, is_end: bool) -> float | None:
  if isinstance(value, str):
    text = value.strip()
    if text.startswith("0001-") or text.startswith("9999-"):
      return parse_iso_time_to_timestamp(text)
    partial = parse_partial_date_bound(text, is_end)
    if partial is not None:
      return partial
  return parse_iso_time_to_timestamp(value)


def parse_fixed_window(begin: str, end: str) -> tuple[float, float]:
  begin_ts = parse_iso_time_to_timestamp(begin)
  end_ts = parse_iso_time_to_timestamp(end)
  if begin_ts is None or end_ts is None:
    raise ValueError("Cannot parse NSQADQ_MIN_TS/NSQADQ_MAX_TS.")
  if not (math.isfinite(begin_ts) and math.isfinite(end_ts)):
    raise ValueError("The fixed observation window must use finite timestamps.")
  if end_ts <= begin_ts:
    raise ValueError("NSQADQ_MAX_TS must be later than NSQADQ_MIN_TS.")
  return float(begin_ts), float(end_ts)


def iso_utc(ts: float) -> str:
  return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def is_lfs_pointer(path: Path) -> bool:
  with path.open("rb") as fp:
    head = fp.read(128)
  return head.startswith(b"version https://git-lfs.github.com/spec/")


def download_file(url: str, dst: Path, force: bool) -> None:
  if not url:
    raise ValueError("Pass --download_url when using --download.")
  if dst.exists() and not force:
    print(f"Source JSON already exists: {dst}")
    return
  ensure_dir(str(dst.parent))
  tmp = dst.with_suffix(dst.suffix + ".tmp")
  print(f"Downloading {url}")
  with urllib.request.urlopen(url) as response, tmp.open("wb") as out:
    total = int(response.headers.get("Content-Length") or 0)
    done = 0
    last_report = time.time()
    while True:
      chunk = response.read(1024 * 1024)
      if not chunk:
        break
      out.write(chunk)
      done += len(chunk)
      now = time.time()
      if now - last_report >= 5:
        if total:
          print(f"  downloaded {done / (1024 ** 2):.1f}/{total / (1024 ** 2):.1f} MiB")
        else:
          print(f"  downloaded {done / (1024 ** 2):.1f} MiB")
        last_report = now
  tmp.replace(dst)
  print(f"Saved source JSON: {dst}")


def iter_json_array(path: Path, chunk_size: int = 1024 * 1024) -> Iterator[dict[str, Any]]:
  decoder = json.JSONDecoder()
  with path.open("r", encoding="utf-8") as fp:
    buffer = ""
    in_array = False
    done = False

    while not done:
      more = fp.read(chunk_size)
      if more:
        buffer += more
      elif not buffer:
        break

      pos = 0
      while True:
        while pos < len(buffer) and buffer[pos].isspace():
          pos += 1
        if not in_array:
          if pos >= len(buffer):
            break
          if buffer[pos] != "[":
            raise ValueError(f"Expected JSON array in {path}")
          in_array = True
          pos += 1
          continue

        while pos < len(buffer) and buffer[pos].isspace():
          pos += 1
        if pos < len(buffer) and buffer[pos] == ",":
          pos += 1
          continue
        if pos < len(buffer) and buffer[pos] == "]":
          done = True
          pos += 1
          break
        if pos >= len(buffer):
          break

        try:
          obj, end = decoder.raw_decode(buffer, pos)
        except json.JSONDecodeError:
          if more:
            break
          raise
        if not isinstance(obj, dict):
          raise ValueError(f"Expected object entries in {path}")
        yield obj
        pos = end

      buffer = buffer[pos:]
      if not more:
        if buffer.strip() and not done:
          raise ValueError(f"Trailing or incomplete JSON content in {path}")
        break


def stable_hash_unit(text: str, seed: int) -> float:
  payload = f"{seed}:{text}".encode("utf-8", errors="replace")
  digest = hashlib.sha256(payload).digest()
  value = int.from_bytes(digest[:8], byteorder="big", signed=False)
  return value / float(1 << 64)


def entity_list(value: Any) -> list[str]:
  if not isinstance(value, list):
    return []
  out = []
  for item in value:
    if isinstance(item, str) and item.strip():
      out.append(item.strip())
  return out


def build_text(record: EventRecord, mode: str) -> str:
  if mode == "event":
    return record.event_text
  if mode == "event_entity":
    if record.entity:
      return record.event_text + " Entities: " + ", ".join(record.entity)
    return record.event_text
  if mode == "event_with_chunk_title":
    if not record.chunk_text:
      return record.event_text
    first_line = record.chunk_text.strip().splitlines()[0][:300]
    return record.event_text + " Context: " + first_line
  raise ValueError(f"Unsupported text_mode: {mode}")


def split_key_for(obj: dict[str, Any], event_index: int, split_unit: str) -> str:
  uid = str(obj.get("uid", ""))
  corpus_id = str(obj.get("corpus_id", obj.get("corpus_uid", uid)))
  chunk_number = str(obj.get("chunk_number", ""))
  if split_unit == "corpus":
    return corpus_id or uid
  if split_unit == "chunk":
    return f"{corpus_id}:{uid}:{chunk_number}"
  if split_unit == "event":
    return f"{corpus_id}:{uid}:{chunk_number}:{event_index}"
  raise ValueError(f"Unsupported split_unit: {split_unit}")


def iter_event_candidates(path: Path,
                          split_unit: str,
                          include_chunk_text: bool) -> Iterator[EventCandidate]:
  for obj in iter_json_array(path):
    chunk_time_info = obj.get("chunk_time_info", [])
    if not isinstance(chunk_time_info, list):
      continue
    uid = str(obj.get("uid", ""))
    corpus_id = str(obj.get("corpus_id", obj.get("corpus_uid", uid)))
    chunk_number = str(obj.get("chunk_number", ""))
    raw_chunk_text = obj.get("chunk_text")
    chunk_text = raw_chunk_text if isinstance(raw_chunk_text, str) else None

    for event_index, event_info in enumerate(chunk_time_info):
      if not isinstance(event_info, dict):
        continue
      event_text = event_info.get("event")
      if not isinstance(event_text, str) or not event_text.strip():
        continue
      interval = event_info.get("event_time_interval")
      if not isinstance(interval, dict):
        continue
      begin_iso = interval.get("begin")
      end_iso = interval.get("end")
      begin_ts = parse_interval_bound_to_timestamp(begin_iso, is_end=False)
      end_ts = parse_interval_bound_to_timestamp(end_iso, is_end=True)
      if begin_ts is None or end_ts is None:
        continue
      stable_id = f"{corpus_id}:{uid}:{chunk_number}:{event_index}"
      yield EventCandidate(
          stable_id=stable_id,
          split_key=split_key_for(obj, event_index, split_unit),
          uid=uid,
          corpus_id=corpus_id,
          chunk_number=chunk_number,
          event_index=event_index,
          event_text=event_text.strip(),
          entity=entity_list(event_info.get("entity")),
          begin_iso=str(begin_iso),
          end_iso=str(end_iso),
          begin_ts=float(begin_ts),
          end_ts=float(end_ts),
          chunk_text=chunk_text if include_chunk_text else None,
      )


def clipped_interval(candidate: EventCandidate,
                     clip_min_ts: float,
                     clip_max_ts: float,
                     min_interval_seconds: float,
                     keep_both_open_intervals: bool = False
                     ) -> tuple[float, float, bool, bool, str | None]:
  begin_ts = candidate.begin_ts
  end_ts = candidate.end_ts
  begin_was_open = math.isinf(begin_ts) and begin_ts < 0
  end_was_open = math.isinf(end_ts) and end_ts > 0

  # +inf as a left bound and -inf as a right bound do not define a meaningful
  # event interval under the TA-RAG open-bound convention.
  if math.isinf(begin_ts) and begin_ts > 0:
    return begin_ts, end_ts, begin_was_open, end_was_open, "bad_open_direction"
  if math.isinf(end_ts) and end_ts < 0:
    return begin_ts, end_ts, begin_was_open, end_was_open, "bad_open_direction"
  if begin_was_open and end_was_open and not keep_both_open_intervals:
    return begin_ts, end_ts, begin_was_open, end_was_open, "both_bounds_open"

  begin = clip_min_ts if begin_was_open else begin_ts
  end = clip_max_ts if end_was_open else end_ts
  if not (math.isfinite(begin) and math.isfinite(end)):
    return begin, end, begin_was_open, end_was_open, "nonfinite_after_clipping"
  if end < begin:
    return begin, end, begin_was_open, end_was_open, "reversed_interval"

  # Finite extracted endpoints outside the observation window are treated as
  # extraction noise and dropped, not silently clipped. Only true open bounds
  # are clipped to the fixed window.
  if not begin_was_open and begin < clip_min_ts:
    return begin, end, begin_was_open, end_was_open, "finite_outside_window"
  if not end_was_open and end > clip_max_ts:
    return begin, end, begin_was_open, end_was_open, "finite_outside_window"

  status = None
  if end == begin:
    if end + min_interval_seconds <= clip_max_ts:
      end = end + min_interval_seconds
    elif begin - min_interval_seconds >= clip_min_ts:
      begin = begin - min_interval_seconds
    else:
      return begin, end, begin_was_open, end_was_open, "zero_width_outside_window"
    status = "zero_width_expanded"
  return float(begin), float(end), begin_was_open, end_was_open, status


def iter_event_records(path: Path,
                       split_unit: str,
                       min_interval_seconds: float,
                       include_chunk_text: bool,
                       clip_min_ts: float,
                       clip_max_ts: float,
                       keep_both_open_intervals: bool) -> Iterator[EventRecord]:
  for candidate in iter_event_candidates(path, split_unit, include_chunk_text):
    clipped = clipped_interval(
        candidate=candidate,
        clip_min_ts=clip_min_ts,
        clip_max_ts=clip_max_ts,
        min_interval_seconds=min_interval_seconds,
        keep_both_open_intervals=keep_both_open_intervals,
    )
    begin_ts, end_ts, begin_was_open, end_was_open, status = clipped
    if status not in (None, "zero_width_expanded"):
      continue
    yield EventRecord(
        stable_id=candidate.stable_id,
        split_key=candidate.split_key,
        uid=candidate.uid,
        corpus_id=candidate.corpus_id,
        chunk_number=candidate.chunk_number,
        event_index=candidate.event_index,
        event_text=candidate.event_text,
        entity=candidate.entity,
        begin_iso=candidate.begin_iso,
        end_iso=candidate.end_iso,
        begin_ts=begin_ts,
        end_ts=end_ts,
        begin_was_open=begin_was_open,
        end_was_open=end_was_open,
        chunk_text=candidate.chunk_text,
    )


def select_test_split_keys(group_counts: dict[str, int],
                           seed: int,
                           test_fraction: float,
                           max_test: int) -> tuple[set[str], dict[str, Any]]:
  if not group_counts:
    return set(), {
        "strategy": "empty",
        "target_test_events": int(max_test),
        "selected_test_events": 0,
        "selected_test_groups": 0,
        "total_groups": 0,
    }

  if max_test > 0:
    selected: set[str] = set()
    selected_events = 0
    for key in sorted(group_counts, key=lambda item: (stable_hash_unit(item, seed), item)):
      if selected_events >= max_test:
        break
      selected.add(key)
      selected_events += group_counts[key]
    return selected, {
        "strategy": "fixed-seed random whole-group target",
        "target_test_events": int(max_test),
        "selected_test_events": int(selected_events),
        "selected_test_groups": int(len(selected)),
        "total_groups": int(len(group_counts)),
        "selection_seed": int(seed),
        "test_fraction_fallback": float(test_fraction),
        "note": (
            "Groups are ordered by a deterministic hash of (seed, split key). "
            "Whole groups are added to test until the event target is reached; "
            "all remaining groups stay in train."
        ),
    }

  selected = {
      key for key in group_counts
      if stable_hash_unit(key, seed) < test_fraction
  }
  return selected, {
      "strategy": "fixed-seed random whole-group fraction",
      "target_test_events": None,
      "selected_test_events": int(sum(group_counts[key] for key in selected)),
      "selected_test_groups": int(len(selected)),
      "total_groups": int(len(group_counts)),
      "selection_seed": int(seed),
      "test_fraction": float(test_fraction),
  }


def split_for_key(split_key: str, test_split_keys: set[str]) -> str:
  return "test" if split_key in test_split_keys else "train"


def compute_test_split_keys(args: argparse.Namespace,
                            source_path: Path,
                            clip_min_ts: float,
                            clip_max_ts: float) -> tuple[set[str], dict[str, Any]]:
  group_counts: Counter[str] = Counter()
  seen = 0
  for record in iter_event_records(
      source_path,
      split_unit=args.split_unit,
      min_interval_seconds=args.min_interval_seconds,
      include_chunk_text=False,
      clip_min_ts=clip_min_ts,
      clip_max_ts=clip_max_ts,
      keep_both_open_intervals=args.keep_both_open_intervals,
  ):
    if args.max_events and seen >= args.max_events:
      break
    seen += 1
    group_counts[record.split_key] += 1
  return select_test_split_keys(
      dict(group_counts),
      seed=args.seed,
      test_fraction=args.test_fraction,
      max_test=args.max_test,
  )


def first_pass(args: argparse.Namespace, source_path: Path) -> dict[str, Any]:
  candidates: list[EventCandidate] = []
  for candidate in iter_event_candidates(
      source_path,
      split_unit=args.split_unit,
      include_chunk_text=args.include_chunk_text_metadata,
  ):
    candidates.append(candidate)

  clip_min_ts, clip_max_ts = parse_fixed_window(
      NSQADQ_MIN_TS,
      NSQADQ_MAX_TS,
  )
  stats = {
      "raw_event_candidates": len(candidates),
      "valid_events": 0,
      "train_candidates": 0,
      "test_candidates": 0,
      "min_begin_ts": None,
      "max_end_ts": None,
      "min_interval_seconds": None,
      "max_interval_seconds": None,
      "sum_interval_seconds": 0.0,
      "entities_nonempty": 0,
      "open_left_clipped": 0,
      "open_right_clipped": 0,
      "both_bounds_open_clipped": 0,
      "zero_width_expanded": 0,
      "invalid_after_clipping": 0,
      "drop_reasons": {},
      "clip_min_ts": clip_min_ts,
      "clip_max_ts": clip_max_ts,
  }
  valid_candidates: list[tuple[EventCandidate, tuple[float, float, bool, bool, str | None]]] = []
  drop_reasons: Counter[str] = Counter()

  for candidate in candidates:
    clipped = clipped_interval(
        candidate=candidate,
        clip_min_ts=clip_min_ts,
        clip_max_ts=clip_max_ts,
        min_interval_seconds=args.min_interval_seconds,
        keep_both_open_intervals=args.keep_both_open_intervals,
    )
    begin_ts, end_ts, begin_was_open, end_was_open, status = clipped
    if status not in (None, "zero_width_expanded"):
      drop_reasons[status or "unknown"] += 1
      stats["invalid_after_clipping"] += 1
      continue
    if args.max_events and stats["valid_events"] >= args.max_events:
      break
    valid_candidates.append((candidate, clipped))
    stats["valid_events"] += 1

  group_counts: Counter[str] = Counter(candidate.split_key for candidate, _ in valid_candidates)
  test_split_keys, split_meta = select_test_split_keys(
      dict(group_counts),
      seed=args.seed,
      test_fraction=args.test_fraction,
      max_test=args.max_test,
  )
  stats["split_selection"] = split_meta
  stats["drop_reasons"] = dict(drop_reasons)

  for candidate, clipped in valid_candidates:
    begin_ts, end_ts, begin_was_open, end_was_open, status = clipped
    split = split_for_key(candidate.split_key, test_split_keys)
    stats[f"{split}_candidates"] += 1
    if begin_was_open:
      stats["open_left_clipped"] += 1
    if end_was_open:
      stats["open_right_clipped"] += 1
    if begin_was_open and end_was_open:
      stats["both_bounds_open_clipped"] += 1
    if status == "zero_width_expanded":
      stats["zero_width_expanded"] += 1
    stats["min_begin_ts"] = (
        begin_ts if stats["min_begin_ts"] is None
        else min(stats["min_begin_ts"], begin_ts)
    )
    stats["max_end_ts"] = (
        end_ts if stats["max_end_ts"] is None
        else max(stats["max_end_ts"], end_ts)
    )
    width = end_ts - begin_ts
    stats["min_interval_seconds"] = (
        width if stats["min_interval_seconds"] is None
        else min(stats["min_interval_seconds"], width)
    )
    stats["max_interval_seconds"] = (
        width if stats["max_interval_seconds"] is None
        else max(stats["max_interval_seconds"], width)
    )
    stats["sum_interval_seconds"] += width
    if candidate.entity:
      stats["entities_nonempty"] += 1

  if stats["valid_events"] == 0:
    raise RuntimeError("No valid event records with parseable intervals were found.")
  stats["mean_interval_seconds"] = (
      stats["sum_interval_seconds"] / float(stats["valid_events"])
  )
  return stats


def resolve_device(device_arg: str, allow_cpu_fallback: bool) -> tuple[str, dict[str, Any]]:
  try:
    import torch
  except ImportError as exc:
    if device_arg.startswith("cuda"):
      raise RuntimeError("PyTorch is required for CUDA embedding but is not installed.") from exc
    return "cpu", {"torch_available": False, "cuda_available": False}

  info = {
      "torch_available": True,
      "torch_version": getattr(torch, "__version__", ""),
      "cuda_available": bool(torch.cuda.is_available()),
      "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
      "cuda_devices": [],
  }
  if info["cuda_available"]:
    for idx in range(info["cuda_device_count"]):
      props = torch.cuda.get_device_properties(idx)
      info["cuda_devices"].append({
          "index": idx,
          "name": props.name,
          "total_memory_bytes": int(props.total_memory),
      })

  requested = device_arg.lower()
  if requested == "auto":
    return ("cuda" if info["cuda_available"] else "cpu"), info
  if requested == "cpu":
    return "cpu", info
  if requested == "cuda" or requested.startswith("cuda:"):
    if not info["cuda_available"]:
      if allow_cpu_fallback:
        return "cpu", info
      raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    if requested.startswith("cuda:"):
      try:
        index = int(requested.split(":", 1)[1])
      except ValueError as exc:
        raise ValueError(f"Invalid CUDA device specifier: {device_arg}") from exc
      if index < 0 or index >= info["cuda_device_count"]:
        raise RuntimeError(
            f"Requested {device_arg}, but only {info['cuda_device_count']} CUDA device(s) are visible."
        )
    return requested, info
  raise ValueError(f"Unsupported --device value: {device_arg}")


def load_sentence_transformer(model_name: str,
                              device: str,
                              trust_remote_code: bool):
  from sentence_transformers import SentenceTransformer

  print(f"Loading SentenceTransformer model={model_name} device={device}")
  return SentenceTransformer(
      model_name,
      device=device,
      trust_remote_code=trust_remote_code,
  )


def write_fvecs_batch(fp, values: np.ndarray) -> None:
  values = np.asarray(values, dtype=np.float32)
  if values.ndim != 2:
    raise ValueError(f"fvecs batch must be 2D, got shape={values.shape}")
  dim = int(values.shape[1])
  for row in values:
    fp.write(struct.pack("<i", dim))
    fp.write(row.astype(np.float32, copy=False).tobytes(order="C"))


def fvecs_meta(path: Path) -> tuple[int, int]:
  file_size = path.stat().st_size
  with path.open("rb") as fp:
    buf = fp.read(4)
  if len(buf) != 4:
    raise RuntimeError(f"Corrupted or empty fvecs file: {path}")
  dim = struct.unpack("<i", buf)[0]
  if dim <= 0:
    raise RuntimeError(f"Invalid fvecs dimension {dim} in {path}")
  row_bytes = 4 + 4 * dim
  if file_size % row_bytes != 0:
    raise RuntimeError(f"File size mismatch for {path}: {file_size} bytes")
  return file_size // row_bytes, dim


def metadata_payload(record: EventRecord,
                     vector_id: int,
                     split: str,
                     stored_begin: float,
                     stored_end: float) -> dict[str, Any]:
  payload = {
      "vector_id": vector_id,
      "split": split,
      "stable_id": record.stable_id,
      "split_key": record.split_key,
      "uid": record.uid,
      "corpus_id": record.corpus_id,
      "chunk_number": record.chunk_number,
      "event_index": record.event_index,
      "event": record.event_text,
      "entity": record.entity,
      "begin_iso": record.begin_iso,
      "end_iso": record.end_iso,
      "begin_unix_seconds": record.begin_ts,
      "end_unix_seconds": record.end_ts,
      "begin_was_open": record.begin_was_open,
      "end_was_open": record.end_was_open,
      "stored_begin_seconds": stored_begin,
      "stored_end_seconds": stored_end,
  }
  if record.chunk_text is not None:
    payload["chunk_text"] = record.chunk_text
  return payload


def init_output_paths(output_dir: Path, dataset_name: str) -> dict[str, Path]:
  return {
      "train_vec": output_dir / f"{dataset_name}.train.fvecs",
      "test_vec": output_dir / f"{dataset_name}.test.fvecs",
      "train_itv": output_dir / f"{dataset_name}.train.itv",
      "train_meta": output_dir / f"{dataset_name}.train.metadata.jsonl",
      "test_meta": output_dir / f"{dataset_name}.test.metadata.jsonl",
      "dataset_meta": output_dir / f"{dataset_name}.dataset_meta.json",
  }


def check_overwrite(paths: Iterable[Path], force: bool) -> None:
  existing = [str(path) for path in paths if path.exists()]
  if existing and not force:
    raise FileExistsError(
        "Output files already exist. Pass --force to overwrite:\n  " +
        "\n  ".join(existing)
    )


def validate_metric_name(dataset_name: str, metric: str) -> None:
  if metric not in dataset_name:
    raise ValueError(
        f"--dataset_name must contain '{metric}' so existing ground-truth "
        f"binaries select the intended metric. Got: {dataset_name}"
    )
  other = "angular" if metric == "euclidean" else "euclidean"
  if other in dataset_name:
    raise ValueError(
        f"--dataset_name contains both '{metric}' and '{other}', which makes "
        "metric selection ambiguous."
    )


def encode_records(args: argparse.Namespace,
                   source_path: Path,
                   paths: dict[str, Path],
                   origin_ts: float,
                   device: str,
                   cuda_info: dict[str, Any],
                   first_pass_stats: dict[str, Any]) -> dict[str, Any]:
  model = load_sentence_transformer(args.model_name, device, args.trust_remote_code)
  test_split_keys, split_selection = compute_test_split_keys(
      args=args,
      source_path=source_path,
      clip_min_ts=first_pass_stats["clip_min_ts"],
      clip_max_ts=first_pass_stats["clip_max_ts"],
  )

  counts = {"train": 0, "test": 0, "skipped_by_cap": 0}
  interval_widths = {"train": [], "test": []}
  scheduled_test_events = 0
  text_batch: list[str] = []
  rec_batch: list[tuple[EventRecord, str, float, float]] = []

  with (
      paths["train_vec"].open("wb") as train_vec_fp,
      paths["test_vec"].open("wb") as test_vec_fp,
      paths["train_itv"].open("wb") as train_itv_fp,
      paths["train_meta"].open("w", encoding="utf-8") as train_meta_fp,
      paths["test_meta"].open("w", encoding="utf-8") as test_meta_fp,
  ):
    vec_fps = {"train": train_vec_fp, "test": test_vec_fp}
    meta_fps = {"train": train_meta_fp, "test": test_meta_fp}

    def flush() -> None:
      nonlocal text_batch, rec_batch
      if not text_batch:
        return
      embeddings = model.encode(
          text_batch,
          batch_size=args.batch_size,
          convert_to_numpy=True,
          normalize_embeddings=args.normalize_embeddings,
          show_progress_bar=False,
      )
      embeddings = np.asarray(embeddings, dtype=np.float32)
      if embeddings.shape[0] != len(rec_batch):
        raise RuntimeError("Embedding batch row count mismatch.")

      by_split: dict[str, list[int]] = {"train": [], "test": []}
      for idx, (_, split, _, _) in enumerate(rec_batch):
        by_split[split].append(idx)

      for split, indices in by_split.items():
        if not indices:
          continue
        split_embeddings = embeddings[indices]
        write_fvecs_batch(vec_fps[split], split_embeddings)
        if split == "train":
          intervals = np.asarray(
              [[rec_batch[i][2], rec_batch[i][3]] for i in indices],
              dtype=np.float32,
          )
          write_fvecs_batch(train_itv_fp, intervals)
        for i in indices:
          record, _, stored_begin, stored_end = rec_batch[i]
          vector_id = counts[split]
          counts[split] += 1
          interval_widths[split].append(stored_end - stored_begin)
          meta_fps[split].write(json.dumps(
              metadata_payload(record, vector_id, split, stored_begin, stored_end),
              ensure_ascii=False,
          ) + "\n")

      text_batch = []
      rec_batch = []

    seen = 0
    for record in iter_event_records(
        source_path,
        split_unit=args.split_unit,
        min_interval_seconds=args.min_interval_seconds,
        include_chunk_text=args.include_chunk_text_metadata,
        clip_min_ts=first_pass_stats["clip_min_ts"],
        clip_max_ts=first_pass_stats["clip_max_ts"],
        keep_both_open_intervals=args.keep_both_open_intervals,
    ):
      if args.max_events and seen >= args.max_events:
        break
      seen += 1
      split = split_for_key(record.split_key, test_split_keys)
      if split == "test" and args.max_test > 0:
        if scheduled_test_events >= args.max_test:
          split = "train"
        else:
          scheduled_test_events += 1

      if split == "train" and args.max_train and counts["train"] >= args.max_train:
        counts["skipped_by_cap"] += 1
        continue

      stored_begin = record.begin_ts - origin_ts
      stored_end = record.end_ts - origin_ts
      if stored_end <= stored_begin:
        stored_end = stored_begin + args.min_interval_seconds
      text = args.embedding_prefix + build_text(record, args.text_mode)
      text_batch.append(text)
      rec_batch.append((record, split, float(stored_begin), float(stored_end)))
      if len(text_batch) >= args.batch_size:
        flush()
    flush()

  train_rows, dim = fvecs_meta(paths["train_vec"])
  test_rows, test_dim = fvecs_meta(paths["test_vec"])
  train_itv_rows, train_itv_dim = fvecs_meta(paths["train_itv"])
  if train_rows != counts["train"] or test_rows != counts["test"]:
    raise RuntimeError("Vector row count mismatch after writing.")
  if train_itv_rows != train_rows:
    raise RuntimeError("Train interval/vector row count mismatch after writing.")
  if test_dim != dim or train_itv_dim != 2:
    raise RuntimeError("Invalid output dimensions after writing.")

  return {
      "model_name": args.model_name,
      "embedding_dimension": int(dim),
      "embedding_prefix": args.embedding_prefix,
      "text_mode": args.text_mode,
      "normalize_embeddings": bool(args.normalize_embeddings),
      "requested_device": args.device,
      "resolved_device": device,
      "cuda": cuda_info,
      "counts": counts,
      "split_selection": split_selection,
      "first_pass": first_pass_stats,
      "interval_width_seconds": {
          split: summarize_numeric(np.asarray(widths, dtype=np.float64))
          for split, widths in interval_widths.items()
      },
  }


def summarize_numeric(values: np.ndarray) -> dict[str, float | int | None]:
  if values.size == 0:
    return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
  return {
      "count": int(values.size),
      "min": float(np.min(values)),
      "mean": float(np.mean(values)),
      "p50": float(np.percentile(values, 50)),
      "p95": float(np.percentile(values, 95)),
      "max": float(np.max(values)),
  }


def write_dataset_meta(paths: dict[str, Path],
                       args: argparse.Namespace,
                       source_path: Path,
                       origin_ts: float,
                       build_meta: dict[str, Any]) -> None:
  train_rows, train_dim = fvecs_meta(paths["train_vec"])
  test_rows, test_dim = fvecs_meta(paths["test_vec"])
  payload = {
      "dataset_name": args.dataset_name,
      "source": {
          "input_json": str(source_path),
          "download_url": args.download_url,
      },
      "stage": {
          "name": "dataset_preparation",
          "outputs": (
              "Train embeddings, train intervals, test embeddings, and metadata. "
              "Query/test intervals and ground truth are intentionally deferred "
              "to Stage-2 controlled workload generation."
          ),
      },
      "time_encoding": {
          "raw_parse": (
              "ISO-8601 to UTC Unix seconds; date-only interval ends are expanded "
              "to the end of their stated day/month/year."
          ),
          "stored_unit": "seconds relative to timestamp_origin_unix_seconds",
          "observation_window_policy": (
              "Fixed Nasdaq source-window slack; finite extracted endpoints "
              "outside this window are dropped. The bounds are configured by "
              "NSQADQ_MIN_TS/NSQADQ_MAX_TS in the preparation script."
          ),
          "open_interval_policy": (
              "Single open bounds are clipped to the fixed observation window; "
              "both-open intervals are dropped unless --keep_both_open_intervals is set."
          ),
          "t_min_unix_seconds": float(build_meta["first_pass"]["clip_min_ts"]),
          "t_min_utc": iso_utc(build_meta["first_pass"]["clip_min_ts"]),
          "t_max_unix_seconds": float(build_meta["first_pass"]["clip_max_ts"]),
          "t_max_utc": iso_utc(build_meta["first_pass"]["clip_max_ts"]),
          "timestamp_origin_unix_seconds": float(origin_ts),
          "timestamp_origin_utc": iso_utc(origin_ts),
          "min_interval_seconds": float(args.min_interval_seconds),
          "keep_both_open_intervals": bool(args.keep_both_open_intervals),
      },
      "split": {
          "data_object_unit": "event",
          "unit": args.split_unit,
          "policy": (
              "Data objects are event-level. Split groups are selected with a "
              "fixed-seed random order; whole groups enter the query set until "
              "the max_test event target is reached, and all remaining groups "
              "stay in train."
          ),
          "test_fraction": float(args.test_fraction),
          "seed": int(args.seed),
          "max_events": int(args.max_events),
          "max_train": int(args.max_train),
          "max_test": int(args.max_test),
          "split_selection": build_meta["split_selection"],
      },
      "embedding": {
          "model_name": build_meta["model_name"],
          "dimension": build_meta["embedding_dimension"],
          "embedding_prefix": build_meta["embedding_prefix"],
          "text_mode": build_meta["text_mode"],
          "normalize_embeddings": build_meta["normalize_embeddings"],
          "trust_remote_code": bool(args.trust_remote_code),
          "requested_device": build_meta["requested_device"],
          "resolved_device": build_meta["resolved_device"],
          "cuda": build_meta["cuda"],
      },
      "metric": {
          "name": args.metric,
          "selected_by": "dataset/vector file path token used by existing Hi-PNG binaries",
      },
      "artifacts": {
          "train_vectors": str(paths["train_vec"]),
          "test_vectors": str(paths["test_vec"]),
          "train_intervals": str(paths["train_itv"]),
          "test_intervals": None,
          "train_metadata": str(paths["train_meta"]),
          "test_metadata": str(paths["test_meta"]),
          "native_workload_manifest": None,
          "contain_groundtruth": None,
          "overlap_groundtruth": None,
      },
      "counts": {
          "train": int(train_rows),
          "test": int(test_rows),
          "dimension": int(train_dim),
          "test_dimension": int(test_dim),
          "skipped_by_cap": int(build_meta["counts"]["skipped_by_cap"]),
      },
      "statistics": {
          "first_pass": build_meta["first_pass"],
          "interval_width_seconds": build_meta["interval_width_seconds"],
      },
      "recommended_benchmark": {
          "stage2_required": True,
          "metric_arg": args.metric,
          "note": (
              "Run a separate controlled workload-generation stage to create "
              "query intervals and ground truth, e.g. target selectivity 1% and 10%. "
              "The output file name keeps the metric token so downstream GT/search "
              "binaries select the intended distance."
          ),
      },
  }
  with paths["dataset_meta"].open("w", encoding="utf-8") as fp:
    json.dump(payload, fp, indent=2)
  print(f"Saved dataset metadata: {paths['dataset_meta']}")


def main() -> int:
  args = parse_args()
  if not (0.0 < args.test_fraction < 1.0):
    raise ValueError("--test_fraction must be in (0, 1)")
  if args.batch_size <= 0:
    raise ValueError("--batch_size must be > 0")
  if args.k <= 0:
    raise ValueError("--k must be > 0")
  if args.min_interval_seconds <= 0:
    raise ValueError("--min_interval_seconds must be > 0")
  validate_metric_name(args.dataset_name, args.metric)
  if args.generate_groundtruth:
    raise ValueError(
        "--generate_groundtruth is no longer supported in dataset preparation. "
        "Generate query intervals, manifests, and ground truth in the Stage-2 "
        "controlled workload-generation pipeline."
    )

  output_dir = Path(args.output_dir)
  ensure_dir(str(output_dir))
  source_path = Path(args.input_json) if args.input_json else output_dir / "source" / "extracted_time_interval.json"
  if args.download:
    download_file(args.download_url, source_path, args.force)
  if not source_path.exists():
    raise FileNotFoundError(
        f"Input JSON not found: {source_path}. Pass --input_json or use --download."
    )
  if is_lfs_pointer(source_path):
    raise RuntimeError(
        f"{source_path} is a Git LFS pointer, not the real JSON. "
        "Use --download or download the LFS media object first."
    )

  paths = init_output_paths(output_dir, args.dataset_name)
  files_to_write = [
      paths["train_vec"],
      paths["test_vec"],
      paths["train_itv"],
      paths["train_meta"],
      paths["test_meta"],
      paths["dataset_meta"],
  ]
  check_overwrite(files_to_write, args.force)

  print("First pass: validating event intervals and computing time origin.")
  stats = first_pass(args, source_path)
  origin_ts = float(stats["clip_min_ts"])
  stats["min_begin_utc"] = iso_utc(stats["min_begin_ts"])
  stats["max_end_utc"] = iso_utc(stats["max_end_ts"])
  stats["clip_min_utc"] = iso_utc(stats["clip_min_ts"])
  stats["clip_max_utc"] = iso_utc(stats["clip_max_ts"])
  stats["timestamp_origin_utc"] = iso_utc(origin_ts)
  print(json.dumps(stats, indent=2))
  if args.dry_run:
    print("Dry run complete; no embeddings or dataset files were written.")
    return 0

  device, cuda_info = resolve_device(args.device, args.allow_cpu_fallback)
  build_meta = encode_records(
      args=args,
      source_path=source_path,
      paths=paths,
      origin_ts=origin_ts,
      device=device,
      cuda_info=cuda_info,
      first_pass_stats=stats,
  )

  write_dataset_meta(paths, args, source_path, origin_ts, build_meta)
  train_rows, dim = fvecs_meta(paths["train_vec"])
  test_rows, _ = fvecs_meta(paths["test_vec"])
  print(
      f"Prepared {args.dataset_name}: train={train_rows}, test={test_rows}, dim={dim}, "
      f"device={build_meta['resolved_device']}"
  )
  print(
      "Stage-1 complete. Generate controlled query intervals and ground truth "
      "in Stage 2 before benchmarking."
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
