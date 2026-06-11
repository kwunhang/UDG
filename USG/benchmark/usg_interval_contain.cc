/**
 * @file usg_interval_contain.cc
 * @brief Benchmark IntervalSegmentGraph on Hi-PNG IF-ANNS style datasets.
 */

#include <sys/time.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "data_wrapper.h"
#include "index_base.h"
#include "reader.h"
#include "usg_interval_contain.h"
#include "utils.h"

using std::cout;
using std::endl;
using std::ofstream;
using std::string;
using std::vector;

namespace {

constexpr int kMagicId = 0x3f3f3f3f;

BaseIndex::IndexParams::Recursion_Type_t ParseLeapType(const string &name) {
  if (name == "MinLeap") return BaseIndex::IndexParams::MIN_POS;
  if (name == "MidLeap") return BaseIndex::IndexParams::MID_POS;
  if (name == "MaxLeap") return BaseIndex::IndexParams::MAX_POS;
  if (name == "SmallLeftLeap") return BaseIndex::IndexParams::SMALL_LEFT_POS;
  throw std::runtime_error(
      "Unsupported leap type '" + name +
      "'. Expected one of: MinLeap, MidLeap, MaxLeap, SmallLeftLeap");
}

BaseIndex::IndexParams::RepairSelectionMode_t ParseRepairMode(
    const string &name) {
  if (name == "NoRepair" || name == "NoPatchEdge")
    return BaseIndex::IndexParams::NO_REPAIR;
  if (name == "PreviousK") return BaseIndex::IndexParams::PREVIOUS_K;
  if (name == "LifetimeDirectK")
    return BaseIndex::IndexParams::LIFETIME_DIRECT_K;
  if (name == "LifetimePoolDistanceK")
    return BaseIndex::IndexParams::LIFETIME_POOL_DISTANCE_K;
  if (name == "LifetimePoolDistancePrunedK")
    return BaseIndex::IndexParams::LIFETIME_POOL_DISTANCE_PRUNED_K;
  if (name == "LifetimeAnchorPoolDistancePrunedK")
    return BaseIndex::IndexParams::LIFETIME_ANCHOR_POOL_DISTANCE_PRUNED_K;
  throw std::runtime_error(
      "Unsupported repair mode '" + name +
      "'. Expected one of: NoRepair, NoPatchEdge, PreviousK, "
      "LifetimeDirectK, LifetimePoolDistanceK, "
      "LifetimePoolDistancePrunedK, LifetimeAnchorPoolDistancePrunedK");
}

const char *RepairModeName(
    BaseIndex::IndexParams::RepairSelectionMode_t mode) {
  switch (mode) {
    case BaseIndex::IndexParams::NO_REPAIR:
      return "NoRepair";
    case BaseIndex::IndexParams::PREVIOUS_K:
      return "PreviousK";
    case BaseIndex::IndexParams::LIFETIME_DIRECT_K:
      return "LifetimeDirectK";
    case BaseIndex::IndexParams::LIFETIME_POOL_DISTANCE_K:
      return "LifetimePoolDistanceK";
    case BaseIndex::IndexParams::LIFETIME_POOL_DISTANCE_PRUNED_K:
      return "LifetimePoolDistancePrunedK";
    case BaseIndex::IndexParams::LIFETIME_ANCHOR_POOL_DISTANCE_PRUNED_K:
      return "LifetimeAnchorPoolDistancePrunedK";
  }
  return "UnknownRepairMode";
}

std::unique_ptr<base_hnsw::SpaceInterface<float>> MakeMetricSpace(
    const string &metric, size_t dim) {
  if (metric == "euclidean") {
    return std::make_unique<base_hnsw::L2Space>(dim);
  }
  if (metric == "angular") {
    return std::make_unique<base_hnsw::CosineSpace>(dim);
  }
  throw std::runtime_error(
      "Unsupported -metric '" + metric + "'. Expected one of: euclidean, angular");
}

vector<vector<int>> LoadIvecsTopK(const string &path, int topk) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("failed to open ivecs file: " + path);
  }
  vector<vector<int>> out;
  while (true) {
    int dim = 0;
    in.read(reinterpret_cast<char *>(&dim), sizeof(int));
    if (!in.good()) {
      break;
    }
    if (dim <= 0) {
      throw std::runtime_error("invalid ivecs row dim in " + path);
    }
    vector<int> row(dim);
    in.read(reinterpret_cast<char *>(row.data()), sizeof(int) * dim);
    if (!in.good()) {
      throw std::runtime_error("corrupted ivecs payload in " + path);
    }
    row.resize(std::min(topk, dim));
    out.emplace_back(std::move(row));
  }
  return out;
}

double RecallAtK(const vector<int> &truth, const vector<int> &pred, int k) {
  if (k <= 0) {
    return 0.0;
  }
  std::set<int> truth_set;
  const int truth_len = std::min(static_cast<int>(truth.size()), k);
  for (int i = 0; i < truth_len; ++i) {
    if (truth[i] == kMagicId) {
      continue;
    }
    truth_set.insert(truth[i]);
  }
  const int denom = std::min(k, static_cast<int>(truth_set.size()));
  if (denom == 0) {
    for (int i = 0; i < k && i < static_cast<int>(pred.size()); ++i) {
      if (pred[i] != kMagicId) {
        return 0.0;
      }
    }
    return 1.0;
  }

  int hit = 0;
  std::set<int> seen_pred;
  for (int i = 0; i < k; ++i) {
    const int pid = (i < static_cast<int>(pred.size())) ? pred[i] : kMagicId;
    if (pid == kMagicId) {
      continue;
    }
    if (seen_pred.insert(pid).second &&
        truth_set.find(pid) != truth_set.end()) {
      ++hit;
    }
  }
  return static_cast<double>(hit) / static_cast<double>(denom);
}

struct FenwickTree {
  explicit FenwickTree(int n) : bit(n + 1, 0) {}

  void Add(int idx, int delta) {
    for (int i = idx + 1; i < static_cast<int>(bit.size()); i += i & -i) {
      bit[i] += delta;
    }
  }

  int PrefixSum(int idx) const {
    int out = 0;
    for (int i = idx + 1; i > 0; i -= i & -i) {
      out += bit[i];
    }
    return out;
  }

  vector<int> bit;
};

vector<int> ReorderByIntervalEndThenStart(DataWrapper &data_wrapper) {
  const int n = static_cast<int>(data_wrapper.nodes.size());
  vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::sort(perm.begin(), perm.end(), [&](int a, int b) {
    const auto &ia = data_wrapper.point_intervals[a];
    const auto &ib = data_wrapper.point_intervals[b];
    if (ia.second != ib.second) return ia.second < ib.second;
    if (ia.first != ib.first) return ia.first < ib.first;
    return a < b;
  });

  vector<int> old_to_new(n, -1);
  for (int new_id = 0; new_id < n; ++new_id) {
    old_to_new[perm[new_id]] = new_id;
  }

  vector<vector<float>> new_nodes(n);
  vector<std::pair<float, float>> new_itv(n);
  for (int new_id = 0; new_id < n; ++new_id) {
    const int old_id = perm[new_id];
    new_nodes[new_id] = std::move(data_wrapper.nodes[old_id]);
    new_itv[new_id] = data_wrapper.point_intervals[old_id];
  }
  data_wrapper.nodes.swap(new_nodes);
  data_wrapper.point_intervals.swap(new_itv);

  return old_to_new;
}

void RemapGroundtruth(vector<vector<int>> &gt, const vector<int> &old_to_new) {
  const int n = static_cast<int>(old_to_new.size());
  for (auto &row : gt) {
    for (auto &id : row) {
      if (id >= 0 && id < n) {
        id = old_to_new[id];
      }
    }
  }
}

vector<int> InvertIdMap(const vector<int> &old_to_new) {
  vector<int> new_to_old(old_to_new.size(), -1);
  for (int old_id = 0; old_id < static_cast<int>(old_to_new.size());
       ++old_id) {
    const int new_id = old_to_new[old_id];
    if (new_id >= 0 && new_id < static_cast<int>(new_to_old.size())) {
      new_to_old[new_id] = old_id;
    }
  }
  return new_to_old;
}

int ToOriginalId(int id, const vector<int> &new_to_old) {
  if (id >= 0 && id < static_cast<int>(new_to_old.size()) &&
      new_to_old[id] >= 0) {
    return new_to_old[id];
  }
  return id;
}

string JoinTopKIds(const vector<int> &ids, int k, const vector<int> &new_to_old) {
  std::ostringstream oss;
  for (int i = 0; i < k; ++i) {
    if (i > 0) {
      oss << ';';
    }
    const int id = (i < static_cast<int>(ids.size())) ? ids[i] : kMagicId;
    oss << ToOriginalId(id, new_to_old);
  }
  return oss.str();
}

string TrimCsvCell(string cell) {
  while (!cell.empty() && (cell.back() == '\r' || cell.back() == '\n' ||
                           cell.back() == ' ' || cell.back() == '\t')) {
    cell.pop_back();
  }
  size_t start = 0;
  while (start < cell.size() &&
         (cell[start] == ' ' || cell[start] == '\t')) {
    ++start;
  }
  return cell.substr(start);
}

vector<string> SplitCsvLine(const string &line) {
  vector<string> out;
  std::stringstream ss(line);
  string item;
  while (std::getline(ss, item, ',')) {
    out.push_back(TrimCsvCell(item));
  }
  return out;
}

int ColumnIndex(const vector<string> &header, const string &name) {
  for (int i = 0; i < static_cast<int>(header.size()); ++i) {
    if (header[i] == name) return i;
  }
  throw std::runtime_error("workload manifest missing column: " + name);
}

vector<std::pair<float, float>> LoadIntervalFvecs(const string &path,
                                                  int expect_n) {
  auto rows = ReadTopN(path, "fvecs", expect_n);
  vector<std::pair<float, float>> out;
  out.reserve(rows.size());
  for (const auto &row : rows) {
    if (row.size() < 2) {
      throw std::runtime_error("interval row dim < 2 in " + path);
    }
    out.emplace_back(std::min(row[0], row[1]), std::max(row[0], row[1]));
  }
  if (expect_n >= 0 && static_cast<int>(out.size()) != expect_n) {
    throw std::runtime_error("interval row count mismatch in " + path);
  }
  return out;
}

struct BenchmarkWorkload {
  string bucket = "all";
  string bucket_tag = "all";
  string test_dn = "single";
  string query_path;
  string query_intervals_path;
  string groundtruth_path;
  int query_num = 0;
  vector<vector<float>> querys;
  vector<std::pair<float, float>> query_intervals;
  vector<vector<int>> groundtruth;
  vector<double> query_selectivity;
};

void LoadWorkloadPayload(BenchmarkWorkload &workload, int query_k) {
  workload.querys = ReadTopN(workload.query_path, "fvecs", workload.query_num);
  workload.query_intervals =
      LoadIntervalFvecs(workload.query_intervals_path, workload.query_num);
  workload.groundtruth = LoadIvecsTopK(workload.groundtruth_path, query_k);
  if (workload.query_num <= 0) {
    workload.query_num = static_cast<int>(workload.querys.size());
  }
  if (static_cast<int>(workload.querys.size()) != workload.query_num ||
      static_cast<int>(workload.query_intervals.size()) != workload.query_num ||
      static_cast<int>(workload.groundtruth.size()) != workload.query_num) {
    throw std::runtime_error(
        "workload row count mismatch for " + workload.test_dn +
        ": querys=" + std::to_string(workload.querys.size()) +
        " intervals=" + std::to_string(workload.query_intervals.size()) +
        " gt=" + std::to_string(workload.groundtruth.size()) +
        " expected=" + std::to_string(workload.query_num));
  }
}

vector<BenchmarkWorkload> LoadWorkloadManifest(const string &path,
                                               int query_k) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("failed to open workload manifest: " + path);
  }
  string line;
  if (!std::getline(in, line)) {
    throw std::runtime_error("empty workload manifest: " + path);
  }
  const auto header = SplitCsvLine(line);
  const int bucket_col = ColumnIndex(header, "bucket");
  const int bucket_tag_col = ColumnIndex(header, "bucket_tag");
  const int test_dn_col = ColumnIndex(header, "test_dn");
  const int query_col = ColumnIndex(header, "query_path");
  const int interval_col = ColumnIndex(header, "query_intervals_path");
  const int gt_col = ColumnIndex(header, "groundtruth_path");
  const int q_col = ColumnIndex(header, "query_num");

  vector<BenchmarkWorkload> workloads;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto cols = SplitCsvLine(line);
    if (static_cast<int>(cols.size()) <= q_col) {
      throw std::runtime_error("invalid workload manifest row: " + line);
    }
    BenchmarkWorkload workload;
    workload.bucket = cols[bucket_col];
    workload.bucket_tag = cols[bucket_tag_col];
    workload.test_dn = cols[test_dn_col];
    workload.query_path = cols[query_col];
    workload.query_intervals_path = cols[interval_col];
    workload.groundtruth_path = cols[gt_col];
    workload.query_num = std::atoi(cols[q_col].c_str());
    LoadWorkloadPayload(workload, query_k);
    workloads.emplace_back(std::move(workload));
  }
  if (workloads.empty()) {
    throw std::runtime_error("workload manifest has no rows: " + path);
  }
  const int q0 = workloads.front().query_num;
  for (const auto &workload : workloads) {
    if (workload.query_num != q0) {
      throw std::runtime_error("all manifest workloads must have identical query_num");
    }
  }
  return workloads;
}

vector<double> ComputeContainSelectivity(
    const vector<std::pair<float, float>> &point_intervals,
    const vector<std::pair<float, float>> &query_intervals,
    int data_size) {
  vector<float> starts;
  vector<float> ends;
  starts.reserve(point_intervals.size());
  ends.reserve(point_intervals.size());
  for (const auto &itv : point_intervals) {
    starts.push_back(itv.first);
    ends.push_back(itv.second);
  }

  vector<int> base_order(starts.size());
  std::iota(base_order.begin(), base_order.end(), 0);
  std::sort(base_order.begin(), base_order.end(), [&](int a, int b) {
    if (starts[a] != starts[b]) return starts[a] > starts[b];
    if (ends[a] != ends[b]) return ends[a] < ends[b];
    return a < b;
  });

  vector<float> right_values = ends;
  std::sort(right_values.begin(), right_values.end());
  right_values.erase(std::unique(right_values.begin(), right_values.end()),
                     right_values.end());

  vector<int> point_right_rank(ends.size(), 0);
  for (size_t i = 0; i < ends.size(); ++i) {
    point_right_rank[i] = static_cast<int>(
        std::lower_bound(right_values.begin(), right_values.end(), ends[i]) -
        right_values.begin());
  }

  vector<int> query_order(query_intervals.size());
  std::iota(query_order.begin(), query_order.end(), 0);
  std::sort(query_order.begin(), query_order.end(), [&](int a, int b) {
    const auto &qa = query_intervals[a];
    const auto &qb = query_intervals[b];
    if (qa.first != qb.first) return qa.first > qb.first;
    if (qa.second != qb.second) return qa.second < qb.second;
    return a < b;
  });

  vector<double> out(query_intervals.size(), 0.0);
  FenwickTree contain_tree(static_cast<int>(right_values.size()));
  size_t base_ptr = 0;
  for (const int qid : query_order) {
    const auto interval = query_intervals[qid];
    while (base_ptr < base_order.size() &&
           starts[base_order[base_ptr]] >= interval.first) {
      contain_tree.Add(point_right_rank[base_order[base_ptr]], 1);
      ++base_ptr;
    }
    const auto right_it =
        std::upper_bound(right_values.begin(), right_values.end(), interval.second);
    if (right_it == right_values.begin()) {
      out[qid] = 0.0;
      continue;
    }
    const int right_pos = static_cast<int>(right_it - right_values.begin()) - 1;
    out[qid] = static_cast<double>(contain_tree.PrefixSum(right_pos)) /
               static_cast<double>(data_size);
  }
  return out;
}

}  // namespace

int main(int argc, char **argv) {
  string dataset = "deep";
  string search_mode = "inrange";
  string metric = "euclidean";
  int data_size = 10000;
  int query_num = 100;
  int query_k = 10;
  string dataset_path;
  string query_path;
  string point_intervals_path;
  string query_intervals_path;
  string gt_path;
  string result_path;
  string query_result_path;
  string selectivity_result_path;
  string index_output_path;
  string workload_manifest_path;
  string indexk_str = "8,16,32,64";
  string ef_con_str = "64,128,256,512";
  string ef_max_str = "512,800,1000,1500";
  string ef_search_str = "16,32,64,128,256,512,1024";
  string leap_type_str = "MaxLeap";
  string repair_mode_str = "PreviousK";
  unsigned repair_pool_factor = 8;
  int num_threads = 0;
  int build_num_threads = 0;
  int run_id = 0;

  for (int i = 1; i < argc; ++i) {
    string arg = argv[i];
    if (arg == "-dataset" && i + 1 < argc) dataset = argv[++i];
    else if (arg == "-N" && i + 1 < argc) data_size = std::atoi(argv[++i]);
    else if (arg == "-Q" && i + 1 < argc) query_num = std::atoi(argv[++i]);
    else if (arg == "-k" && i + 1 < argc) query_k = std::atoi(argv[++i]);
    else if (arg == "-dataset_path" && i + 1 < argc) dataset_path = argv[++i];
    else if (arg == "-query_path" && i + 1 < argc) query_path = argv[++i];
    else if (arg == "-point_intervals_path" && i + 1 < argc)
      point_intervals_path = argv[++i];
    else if (arg == "-query_intervals_path" && i + 1 < argc)
      query_intervals_path = argv[++i];
    else if (arg == "-groundtruth_path" && i + 1 < argc) gt_path = argv[++i];
    else if (arg == "-result_path" && i + 1 < argc) result_path = argv[++i];
    else if (arg == "-query_result_path" && i + 1 < argc)
      query_result_path = argv[++i];
    else if (arg == "-selectivity_result_path" && i + 1 < argc)
      selectivity_result_path = argv[++i];
    else if (arg == "-index_output_path" && i + 1 < argc)
      index_output_path = argv[++i];
    else if (arg == "-workload_manifest" && i + 1 < argc)
      workload_manifest_path = argv[++i];
    else if (arg == "-index_k" && i + 1 < argc) indexk_str = argv[++i];
    else if (arg == "-ef_con" && i + 1 < argc) ef_con_str = argv[++i];
    else if (arg == "-ef_max" && i + 1 < argc) ef_max_str = argv[++i];
    else if (arg == "-ef_search" && i + 1 < argc) ef_search_str = argv[++i];
    else if (arg == "-leap_type" && i + 1 < argc) leap_type_str = argv[++i];
    else if (arg == "-repair_mode" && i + 1 < argc) repair_mode_str = argv[++i];
    else if (arg == "-repair_pool_factor" && i + 1 < argc)
      repair_pool_factor = static_cast<unsigned>(std::atoi(argv[++i]));
    else if (arg == "-search_mode" && i + 1 < argc) search_mode = argv[++i];
    else if (arg == "-metric" && i + 1 < argc) metric = argv[++i];
    else if (arg == "-num_threads" && i + 1 < argc) {
      num_threads = std::atoi(argv[++i]);
    }
    else if (arg == "-build_num_threads" && i + 1 < argc) {
      build_num_threads = std::atoi(argv[++i]);
    }
    else if (arg == "-run_id" && i + 1 < argc) run_id = std::atoi(argv[++i]);
  }

  const bool manifest_mode = !workload_manifest_path.empty();
  if (dataset_path.empty() || point_intervals_path.empty() || result_path.empty() ||
      (!manifest_mode &&
       (query_path.empty() || query_intervals_path.empty() || gt_path.empty()))) {
    std::cerr << "Required: -dataset_path -point_intervals_path -result_path and "
                 "either -workload_manifest or "
                 "-query_path -query_intervals_path -groundtruth_path\n";
    return 1;
  }

  vector<int> index_k_list = str2vec(indexk_str);
  vector<int> ef_construction_list = str2vec(ef_con_str);
  vector<int> ef_max_list = str2vec(ef_max_str);
  vector<int> ef_search_list = str2vec(ef_search_str);
  const auto recursion_type = ParseLeapType(leap_type_str);
  const auto repair_mode = ParseRepairMode(repair_mode_str);
  if (index_k_list.empty() || ef_construction_list.empty() || ef_max_list.empty() ||
      ef_search_list.empty()) {
    std::cerr << "empty parameter list among index_k/ef_con/ef_max/ef_search\n";
    return 1;
  }
  if (repair_pool_factor == 0) {
    std::cerr << "-repair_pool_factor must be >= 1\n";
    return 1;
  }
  if (search_mode != "inrange" && search_mode != "outbound") {
    std::cerr << "Unsupported -search_mode '" << search_mode
              << "'. Expected one of: inrange, outbound\n";
    return 1;
  }
  if (metric != "euclidean" && metric != "angular") {
    std::cerr << "Unsupported -metric '" << metric
              << "'. Expected one of: euclidean, angular\n";
    return 1;
  }

  vector<BenchmarkWorkload> workloads;
  if (manifest_mode) {
    workloads = LoadWorkloadManifest(workload_manifest_path, query_k);
    query_path = workloads.front().query_path;
    query_intervals_path = workloads.front().query_intervals_path;
    gt_path = workloads.front().groundtruth_path;
    query_num = workloads.front().query_num;
  } else {
    BenchmarkWorkload workload;
    workload.query_path = query_path;
    workload.query_intervals_path = query_intervals_path;
    workload.groundtruth_path = gt_path;
    workload.query_num = query_num;
    LoadWorkloadPayload(workload, query_k);
    workloads.emplace_back(std::move(workload));
  }

  DataWrapper data_wrapper(query_num, query_k, dataset, data_size);
  data_wrapper.readData(dataset_path, query_path);
  data_wrapper.readPointIntervals(point_intervals_path);
  data_wrapper.querys = workloads.front().querys;
  data_wrapper.query_intervals = workloads.front().query_intervals;
  timeval preprocess_t1, preprocess_t2;
  gettimeofday(&preprocess_t1, NULL);
  const vector<int> old_to_new = ReorderByIntervalEndThenStart(data_wrapper);
  gettimeofday(&preprocess_t2, NULL);
  const double preprocess_time_sec = CountTime(preprocess_t1, preprocess_t2);
  for (auto &workload : workloads) {
    RemapGroundtruth(workload.groundtruth, old_to_new);
    workload.query_selectivity = ComputeContainSelectivity(
        data_wrapper.point_intervals, workload.query_intervals, data_wrapper.data_size);
  }
  const vector<int> new_to_old = InvertIdMap(old_to_new);

  if (workloads.front().query_num <= 0) {
    std::cerr << "no valid queries to evaluate\n";
    return 1;
  }

  auto space = MakeMetricSpace(metric, data_wrapper.data_dim);
  ofstream out(result_path);
  if (!out.is_open()) {
    std::cerr << "failed to open result file: " << result_path << "\n";
    return 1;
  }
  cout << "Using leap type: " << leap_type_str << endl;
  cout << "Using repair mode: " << RepairModeName(repair_mode)
       << " pool_factor=" << repair_pool_factor << endl;
  cout << "Using search mode: " << search_mode << endl;
  cout << "Using metric: " << metric << endl;
  int effective_num_threads = num_threads;
#ifdef _OPENMP
  if (effective_num_threads <= 0) {
    effective_num_threads = omp_get_max_threads();
  }
#else
  effective_num_threads = 1;
#endif
  int effective_build_num_threads = build_num_threads;
  if (effective_build_num_threads <= 0) {
    effective_build_num_threads = effective_num_threads;
  }
#ifndef _OPENMP
  effective_build_num_threads = 1;
#endif
  cout << "Using run_id=" << run_id
       << " num_threads=" << effective_num_threads
       << " build_num_threads=" << effective_build_num_threads << endl;
  out << "run_id,num_threads,metric,method,leap_type,repair_mode,repair_pool_factor,index_k,"
         "ef_construction,ef_max,search_ef,selectivity_bucket,selectivity_bucket_tag,"
         "workload_dn,recall,qps,avg_comparison,"
         "index_size_bytes,build_time_sec,raw_build_time_sec,"
         "preprocess_time_sec,query_num,build_num_threads\n";

  ofstream query_out;
  if (!query_result_path.empty()) {
    query_out.open(query_result_path);
    if (!query_out.is_open()) {
      std::cerr << "failed to open query_result_path: " << query_result_path << "\n";
      return 1;
    }
    query_out
        << "run_id,num_threads,metric,method,leap_type,repair_mode,repair_pool_factor,index_k,"
           "ef_construction,ef_max,search_ef,selectivity_bucket,selectivity_bucket_tag,"
           "workload_dn,query_id,query_start,query_end,"
           "selectivity,recall,query_time_sec,comparison,prediction_ids,"
           "groundtruth_ids\n";
  }

  ofstream sel_out;
  if (!selectivity_result_path.empty()) {
    sel_out.open(selectivity_result_path);
    if (!sel_out.is_open()) {
      std::cerr << "failed to open selectivity_result_path: "
                << selectivity_result_path << "\n";
      return 1;
    }
    sel_out
        << "run_id,num_threads,metric,method,leap_type,repair_mode,repair_pool_factor,index_k,"
           "ef_construction,ef_max,search_ef,selectivity_bucket,selectivity_bucket_tag,"
           "workload_dn,query_count,mean_selectivity,mean_recall,overall_qps\n";
  }

  for (int index_k : index_k_list) {
    for (int ef_max : ef_max_list) {
      for (int ef_con : ef_construction_list) {
        BaseIndex::IndexParams i_params(index_k, ef_con, ef_con, ef_max);
        i_params.recursion_type = recursion_type;
        i_params.repair_selection_mode = repair_mode;
        i_params.repair_pool_factor = repair_pool_factor;
        USG::IndexSegmentGraphIntervalContain index(space.get(), &data_wrapper);
        BaseIndex::SearchInfo search_info(&data_wrapper, &i_params,
                                          "IntervalSegmentGraph", "benchmark");

#ifndef NO_PARALLEL_BUILD
#ifdef _OPENMP
        omp_set_num_threads(effective_build_num_threads);
#endif
#endif

        index.buildIndex(&i_params);
        const size_t index_size_bytes = index.index_size_bytes();
        const double raw_build_time_sec = index.index_info->index_time;
        const double build_time_sec = raw_build_time_sec + preprocess_time_sec;
        if (!index_output_path.empty()) {
          index.save(index_output_path);
          cout << "Saved index artifact to " << index_output_path << endl;
        }

        BaseIndex::SearchParams s_params;
        s_params.query_K = query_k;

        for (int search_ef : ef_search_list) {
          s_params.search_ef = search_ef;
          for (const auto &workload : workloads) {
            data_wrapper.querys = workload.querys;
            data_wrapper.query_intervals = workload.query_intervals;
            const int eval_queries = workload.query_num;
            vector<double> recall_per_query(eval_queries, 0.0);
            vector<double> query_time_per_query(eval_queries, 0.0);
            vector<double> comparison_per_query(eval_queries, 0.0);
            vector<vector<int>> predictions(eval_queries);
            timeval wall_t1, wall_t2;
#ifdef _OPENMP
            omp_set_num_threads(effective_num_threads);
#endif
            gettimeofday(&wall_t1, NULL);

#ifndef NO_PARALLEL_BUILD
#pragma omp parallel for schedule(monotonic : dynamic)
#endif
            for (int qid = 0; qid < eval_queries; ++qid) {
              BaseIndex::SearchParams local_s_params = s_params;
              BaseIndex::SearchInfo local_search_info = search_info;
              const auto interval = data_wrapper.query_intervals[qid];
              // const float interval_width =
              //     std::max(0.0f, interval.second - interval.first);
              // local_s_params.query_range =
              //     static_cast<unsigned>(std::ceil(interval_width));
              vector<int> pred;
              pred = index.intervalFilteringSearchInRange(
                  &local_s_params, &local_search_info, data_wrapper.querys[qid],
                  interval);
              predictions[qid] = std::move(pred);
              query_time_per_query[qid] = local_search_info.internal_search_time;
              comparison_per_query[qid] =
                  static_cast<double>(local_search_info.total_comparison);
            }
            gettimeofday(&wall_t2, NULL);

            double recall_sum = 0.0;
            double total_query_time = 0.0;
            double total_comparison = 0.0;
            double selectivity_sum = 0.0;
            for (int qid = 0; qid < eval_queries; ++qid) {
              recall_per_query[qid] =
                  RecallAtK(workload.groundtruth[qid], predictions[qid], query_k);
              const double q_recall = recall_per_query[qid];
              const double q_sel = workload.query_selectivity[qid];
              recall_sum += q_recall;
              selectivity_sum += q_sel;
              total_query_time += query_time_per_query[qid];
              total_comparison += comparison_per_query[qid];

              if (query_out.is_open()) {
                const auto interval = data_wrapper.query_intervals[qid];
                query_out << run_id << "," << effective_num_threads << ","
                          << metric << ","
                          << "IntervalSegmentGraph," << leap_type_str << ","
                          << RepairModeName(repair_mode) << ","
                          << repair_pool_factor << "," << index_k << ","
                          << ef_con << "," << ef_max << "," << search_ef << ","
                          << workload.bucket << "," << workload.bucket_tag << ","
                          << workload.test_dn << ","
                          << qid << "," << std::setprecision(10)
                          << interval.first << "," << interval.second << ","
                          << q_sel << "," << q_recall << ","
                          << query_time_per_query[qid] << ","
                          << comparison_per_query[qid] << ","
                          << JoinTopKIds(predictions[qid], query_k, new_to_old)
                          << ","
                          << JoinTopKIds(workload.groundtruth[qid], query_k, new_to_old)
                          << "\n";
              }
            }

            const double avg_recall = recall_sum / static_cast<double>(eval_queries);
            const double mean_selectivity =
                selectivity_sum / static_cast<double>(eval_queries);
            const double wall_query_time = CountTime(wall_t1, wall_t2);
            const double qps =
                (wall_query_time > 0.0)
                    ? (static_cast<double>(eval_queries) / wall_query_time)
                    : 0.0;
            const double avg_comparison =
                total_comparison / static_cast<double>(eval_queries);

            cout << "workload=" << workload.bucket << " search_ef=" << search_ef
                 << " recall=" << std::fixed << std::setprecision(4)
                 << avg_recall << " qps=" << std::setprecision(2) << qps
                 << " avg_comp=" << std::setprecision(1) << avg_comparison
                 << endl;

            out << run_id << "," << effective_num_threads << ","
                << metric << ","
                << "IntervalSegmentGraph," << leap_type_str << ","
                << RepairModeName(repair_mode) << "," << repair_pool_factor
                << "," << index_k << "," << ef_con << "," << ef_max << ","
                << search_ef << "," << workload.bucket << ","
                << workload.bucket_tag << "," << workload.test_dn << ","
                << std::setprecision(8) << avg_recall << "," << qps << ","
                << avg_comparison << "," << index_size_bytes << ","
                << build_time_sec << "," << raw_build_time_sec << ","
                << preprocess_time_sec << "," << eval_queries << ","
                << effective_build_num_threads << "\n";

            if (sel_out.is_open()) {
              sel_out << run_id << "," << effective_num_threads << ","
                      << metric << ","
                      << "IntervalSegmentGraph," << leap_type_str << ","
                      << RepairModeName(repair_mode) << ","
                      << repair_pool_factor << "," << index_k << "," << ef_con
                      << "," << ef_max << "," << search_ef << ","
                      << workload.bucket << "," << workload.bucket_tag << ","
                      << workload.test_dn << "," << eval_queries << ","
                      << std::setprecision(10) << mean_selectivity << ","
                      << avg_recall << "," << qps << "\n";
            }
          }
        }
      }
    }
  }

  out.close();
  if (query_out.is_open()) {
    query_out.close();
  }
  if (sel_out.is_open()) {
    sel_out.close();
  }
  cout << "Saved results to " << result_path << endl;
  return 0;
}
