/**
 * @author Ming Yang
 * @date 2026/03/20
 * @brief Overlap groundtruth generator for OvANNS.
 *
 * Keep CLI and evaluation setup aligned with groundtruth.cpp for fair comparison:
 *   (1) Base Vector File Name
 *   (2) Query Vector File Name
 *   (3) Base Interval File Name
 *   (4) Query Interval File Name
 *   (5) Ground Truth File Name
 *   (6) The number of nearest neighbors
 *   (7) The number of threads
 */
#include <anns.hpp>
#include <distance.hpp>
#include <interval.hpp>
#include <utils/binary.hpp>
#include <utils/resize.hpp>
#include <utils/timer.hpp>

#include <cstring>
#include <iostream>
#include <queue>
#include <vector>

const static char help[] =
    "The Program needs exact 7 parameters (or 9 with limits)\n\
    (1) Base Vector File Name               \n\
    (2) Query Vector File Name              \n\
    (3) Base Interval File Name             \n\
    (4) Query Interval File Name            \n\
    (5) Ground Truth File Name              \n\
    (6) The number of nearest neighbors     \n\
    (7) The number of threads               \n\
    (8) [Optional] max base points (N)      \n\
    (9) [Optional] max query points (Q)     \n";

inline bool overlap_itv(const anns::interval::Interval &a,
                        const anns::interval::Interval &b) {
  return a.second >= b.first && a.first <= b.second;
}

int main(int argc, char **argv) {
  if (argc != 1 + 7 && argc != 1 + 9) {
    std::cerr << help;
    exit(-1);
  }

  using data_t = float;  // current only support float
  using namespace anns::interval;
  using namespace anns;
  using namespace anns::utils;

  float (*distance)(const data_t *, const data_t *, size_t) = nullptr;
  if (strstr(argv[1], "euclidean")) {
    distance = anns::metrics::euclidean;
  } else if (strstr(argv[1], "hamming")) {
    distance = anns::metrics::hamming;
  } else if (strstr(argv[1], "angular")) {
    distance = anns::metrics::cosine;
  } else {
    std::cerr << "Unknown Metric" << std::endl;
    exit(-1);
  }

  DataSetWrapper<data_t> base(argv[1]), query(argv[2]);
  IntervalSetWrapper base_attr(argv[3]), query_attr(argv[4]);
  size_t k = std::atoi(argv[6]);
  size_t nt = std::atoi(argv[7]);
  size_t n_base = base.num_;
  size_t n_query = query.num_;
  if (argc == 1 + 9) {
    n_base = std::min(n_base, static_cast<size_t>(std::atoll(argv[8])));
    n_query = std::min(n_query, static_cast<size_t>(std::atoll(argv[9])));
  }
  std::vector<int> gt(n_query * k, MAGIC_ID);

  Timer timer;
  timer.start();

#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
  for (size_t i = 0; i < n_query; i++) {
    const data_t *q = query[i];
    const auto &qitv = query_attr[i];
    std::priority_queue<std::pair<float, size_t>> pq;
    for (size_t j = 0; j < n_base; j++) {
      if (overlap_itv(qitv, base_attr[j])) {
        pq.emplace(distance(base[j], q, base.dim_), j);
        if (pq.size() > k) pq.pop();
      }
    }
    while (pq.size() < k) {
      pq.emplace(MAGIC_DIST, MAGIC_ID);
    }
    for (int j = static_cast<int>(k) - 1; j >= 0; j--) {
      gt[i * k + j] = static_cast<int>(pq.top().second);
      pq.pop();
    }
  }

  timer.stop();
  std::cout << "Time: " << timer.get() << " s" << std::endl;
  write_to_file(gt, {n_query, k}, argv[5]);

  return 0;
}
