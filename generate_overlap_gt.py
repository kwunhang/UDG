#!/usr/bin/env python3
import argparse
import os
import subprocess
from repo_paths import DATA_DIR, REPO_ROOT, ensure_dir, ensure_hipng_binary

def run(cmd, cwd=None):
  print("Running:", " ".join(cmd))
  subprocess.run(cmd, check=True, cwd=cwd)


def distr_name(distribution, left, right, mean, std, lam) -> str:
  if distribution == "uniform":
    return f"uniform-{left}-{right}"
  if distribution == "normal":
    return f"normal-{mean}-{std}"
  if distribution == "poisson":
    return f"poisson-{lam}"
  raise ValueError(f"Invalid distribution: {distribution}")


def parse_distr_spec(spec: str, cur_left: float, cur_right: float,
                     cur_mean: float, cur_std: float, cur_lam: float):
  parts = spec.split("-")
  if len(parts) <= 1:
    return spec, cur_left, cur_right, cur_mean, cur_std, cur_lam
  kind = parts[0]
  if kind == "uniform" and len(parts) == 3:
    return kind, float(parts[1]), float(parts[2]), cur_mean, cur_std, cur_lam
  if kind == "normal" and len(parts) == 3:
    return kind, cur_left, cur_right, float(parts[1]), float(parts[2]), cur_lam
  if kind == "poisson" and len(parts) == 2:
    return kind, cur_left, cur_right, cur_mean, cur_std, float(parts[1])
  return spec, cur_left, cur_right, cur_mean, cur_std, cur_lam


if __name__ == "__main__":
  os.chdir(REPO_ROOT)
  ensure_dir(DATA_DIR)
  parser = argparse.ArgumentParser()
  parser.add_argument("--dataset", required=True)
  parser.add_argument("--train_distr", default="uniform")
  parser.add_argument("--train_left", type=float, default=0)
  parser.add_argument("--train_right", type=float, default=1000)
  parser.add_argument("--train_mean", type=float, default=0)
  parser.add_argument("--train_std", type=float, default=1)
  parser.add_argument("--train_lam", type=float, default=1)
  parser.add_argument("--test_distr", default="uniform")
  parser.add_argument("--test_left", type=float, default=0)
  parser.add_argument("--test_right", type=float, default=100)
  parser.add_argument("--test_mean", type=float, default=0)
  parser.add_argument("--test_std", type=float, default=1)
  parser.add_argument("--test_lam", type=float, default=1)
  parser.add_argument("--k", type=int, default=100)
  parser.add_argument("--num_threads", type=int, default=8)
  parser.add_argument("--N", type=int, default=0)
  parser.add_argument("--Q", type=int, default=0)
  parser.add_argument("--prepare_data", action="store_true")
  args = parser.parse_args()

  args.train_distr, args.train_left, args.train_right, args.train_mean, args.train_std, args.train_lam = parse_distr_spec(
      args.train_distr, args.train_left, args.train_right, args.train_mean, args.train_std, args.train_lam
  )
  args.test_distr, args.test_left, args.test_right, args.test_mean, args.test_std, args.test_lam = parse_distr_spec(
      args.test_distr, args.test_left, args.test_right, args.test_mean, args.test_std, args.test_lam
  )

  data_dir = DATA_DIR

  train_dn = distr_name(args.train_distr, args.train_left, args.train_right,
                        args.train_mean, args.train_std, args.train_lam)
  test_dn = distr_name(args.test_distr, args.test_left, args.test_right,
                       args.test_mean, args.test_std, args.test_lam)

  base_vec = os.path.join(data_dir, f"{args.dataset}.train.fvecs")
  query_vec = os.path.join(data_dir, f"{args.dataset}.test.fvecs")
  base_itv = os.path.join(data_dir, f"{args.dataset}.{train_dn}.train.itv")
  query_itv = os.path.join(data_dir, f"{args.dataset}.{test_dn}.test.itv")
  overlap_gt = os.path.join(data_dir, f"{args.dataset}.{train_dn}.{test_dn}.overlap.gt")

  # if args.prepare_data:
  #   run([
  #       sys.executable,
  #       "create_dataset.py",
  #       "--dataset", args.dataset,
  #       "--train_distr", args.train_distr,
  #       "--train_left", str(args.train_left),
  #       "--train_right", str(args.train_right),
  #       "--train_mean", str(args.train_mean),
  #       "--train_std", str(args.train_std),
  #       "--train_lam", str(args.train_lam),
  #       "--test_distr", args.test_distr,
  #       "--test_left", str(args.test_left),
  #       "--test_right", str(args.test_right),
  #       "--test_mean", str(args.test_mean),
  #       "--test_std", str(args.test_std),
  #       "--test_lam", str(args.test_lam),
  #       "--k", str(args.k),
  #       "--num_threads", str(args.num_threads),
  #   ], cwd=project_root)

  for p in [base_vec, query_vec, base_itv, query_itv]:
    if not os.path.exists(p):
      raise FileNotFoundError(f"Required file not found: {p}")

  gt_bin = ensure_hipng_binary("groundtruth_overlap")
  cmd = [
      gt_bin,
      base_vec,
      query_vec,
      base_itv,
      query_itv,
      overlap_gt,
      str(args.k),
      str(args.num_threads),
  ]
  if args.N > 0 and args.Q > 0:
    cmd.extend([str(args.N), str(args.Q)])
  run(cmd)
  print(f"Saved overlap groundtruth: {overlap_gt}")
