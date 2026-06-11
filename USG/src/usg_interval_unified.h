/**
 * @file usg_interval_unified.h
 * @brief Unified interval segment graph index for interval-filter ANNS.
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <ctime>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

using std::string;
using std::vector;

#include "base_hnsw/hnswalg.h"
#include "base_hnsw/hnswlib.h"
#include "data_wrapper.h"
#include "index_base.h"
#include "utils.h"

using namespace base_hnsw;

namespace USG {

#ifndef USG_INTERVAL_UNIFIED_RELATION_DEFINED
#define USG_INTERVAL_UNIFIED_RELATION_DEFINED

enum class IntervalRelation {
  CONTAINMENT,
  OVERLAP,
  QUERY_WITHIN_DATA,
  BOTH_BEFORE,
  BOTH_AFTER
};

enum class IntervalEndpoint { START, END };

struct SignedEndpointSelector {
  IntervalEndpoint endpoint = IntervalEndpoint::START;
  float sign = 1.0f;
};

struct IntervalRelationSpec {
  IntervalRelation relation = IntervalRelation::CONTAINMENT;
  SignedEndpointSelector data_x;
  SignedEndpointSelector query_x;
  SignedEndpointSelector data_y;
  SignedEndpointSelector query_y;
  const char *name = "containment";
};

inline float SelectIntervalEndpoint(const std::pair<float, float> &interval,
                                    IntervalEndpoint endpoint) {
  return endpoint == IntervalEndpoint::START ? interval.first : interval.second;
}

inline float ApplySignedSelector(const SignedEndpointSelector &selector,
                                 const std::pair<float, float> &interval) {
  return selector.sign * SelectIntervalEndpoint(interval, selector.endpoint);
}

inline IntervalRelationSpec GetIntervalRelationSpec(IntervalRelation relation) {
  switch (relation) {
    case IntervalRelation::CONTAINMENT:
      return {relation,
              {IntervalEndpoint::START, 1.0f},
              {IntervalEndpoint::START, 1.0f},
              {IntervalEndpoint::END, 1.0f},
              {IntervalEndpoint::END, 1.0f},
              "containment"};
    case IntervalRelation::OVERLAP:
      return {relation,
              {IntervalEndpoint::END, 1.0f},
              {IntervalEndpoint::START, 1.0f},
              {IntervalEndpoint::START, 1.0f},
              {IntervalEndpoint::END, 1.0f},
              "overlap"};
    case IntervalRelation::QUERY_WITHIN_DATA:
      return {relation,
              {IntervalEndpoint::END, 1.0f},
              {IntervalEndpoint::END, 1.0f},
              {IntervalEndpoint::START, 1.0f},
              {IntervalEndpoint::START, 1.0f},
              "query_within_data"};
    case IntervalRelation::BOTH_BEFORE:
      return {relation,
              {IntervalEndpoint::START, -1.0f},
              {IntervalEndpoint::START, -1.0f},
              {IntervalEndpoint::END, 1.0f},
              {IntervalEndpoint::END, 1.0f},
              "both_before"};
    case IntervalRelation::BOTH_AFTER:
      return {relation,
              {IntervalEndpoint::START, 1.0f},
              {IntervalEndpoint::START, 1.0f},
              {IntervalEndpoint::END, -1.0f},
              {IntervalEndpoint::END, -1.0f},
              "both_after"};
  }
  throw std::runtime_error("unknown interval relation");
}

inline std::string NormalizeIntervalRelationName(std::string name) {
  std::transform(name.begin(), name.end(), name.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return name;
}

inline IntervalRelation ParseIntervalRelation(const std::string &raw_name) {
  const std::string name = NormalizeIntervalRelationName(raw_name);
  if (name == "containment" || name == "contain") {
    return IntervalRelation::CONTAINMENT;
  }
  if (name == "overlap") {
    return IntervalRelation::OVERLAP;
  }
  if (name == "query_within_data" || name == "data_contains_query") {
    return IntervalRelation::QUERY_WITHIN_DATA;
  }
  if (name == "both_before" || name == "before") {
    return IntervalRelation::BOTH_BEFORE;
  }
  if (name == "both_after" || name == "after") {
    return IntervalRelation::BOTH_AFTER;
  }
  throw std::runtime_error(
      "Unsupported interval relation '" + raw_name +
      "'. Expected one of: containment, overlap, query_within_data, "
      "both_before, both_after");
}

inline const char *IntervalRelationName(IntervalRelation relation) {
  return GetIntervalRelationSpec(relation).name;
}

inline std::pair<float, float> TransformDataInterval(
    const IntervalRelationSpec &spec,
    const std::pair<float, float> &interval) {
  return {ApplySignedSelector(spec.data_x, interval),
          ApplySignedSelector(spec.data_y, interval)};
}

inline std::pair<float, float> TransformQueryInterval(
    const IntervalRelationSpec &spec,
    const std::pair<float, float> &interval) {
  return {ApplySignedSelector(spec.query_x, interval),
          ApplySignedSelector(spec.query_y, interval)};
}

inline bool SatisfiesTransformedDominance(
    const IntervalRelationSpec &spec, const std::pair<float, float> &data,
    const std::pair<float, float> &query) {
  const auto xy = TransformDataInterval(spec, data);
  const auto qxy = TransformQueryInterval(spec, query);
  return xy.first >= qxy.first && xy.second <= qxy.second;
}

#endif  // USG_INTERVAL_UNIFIED_RELATION_DEFINED

#ifndef USG_INTERVAL_STRUCTS_DEFINED
#define USG_INTERVAL_STRUCTS_DEFINED

struct IntervalOneSegNeighbors {
  IntervalOneSegNeighbors() : batch(0) {}
  IntervalOneSegNeighbors(unsigned num) : batch(num) {}
  IntervalOneSegNeighbors(unsigned num, int start, int end)
      : batch(num), start(start), end(end) {}

  vector<int> nns_id;
  unsigned batch;
  int start = -1;
  int end = -2;
  const unsigned size() const { return nns_id.size(); }
};

struct IntervalDirectedNeighbors {
  vector<IntervalOneSegNeighbors> forward_nns;
  vector<int> reverse_nns;
};

#endif  // USG_INTERVAL_STRUCTS_DEFINED

#ifndef USG_INTERVAL_INDEX_SIZE_HELPERS_DEFINED
#define USG_INTERVAL_INDEX_SIZE_HELPERS_DEFINED

template <typename T>
inline size_t VectorStorageBytes(const vector<T> &values) {
  return sizeof(values) + values.size() * sizeof(T);
}

inline size_t SegmentGraphStorageBytes(
    const vector<IntervalDirectedNeighbors> &graph) {
  size_t sz = sizeof(graph) + graph.size() * sizeof(IntervalDirectedNeighbors);
  for (const auto &segment : graph) {
    sz += segment.forward_nns.size() * sizeof(IntervalOneSegNeighbors);
    for (const auto &batch : segment.forward_nns) {
      sz += batch.nns_id.size() * sizeof(int);
    }
    sz += segment.reverse_nns.size() * sizeof(int);
  }
  return sz;
}

#endif  // USG_INTERVAL_INDEX_SIZE_HELPERS_DEFINED

template <typename dist_t>
class SegmentGraphIntervalUnifiedHNSW : public HierarchicalNSW<float> {
 public:
  SegmentGraphIntervalUnifiedHNSW(const BaseIndex::IndexParams &index_params,
                                  SpaceInterface<float> *s,
                                  size_t max_elements, string dataset_name_,
                                  size_t M = 16, size_t ef_construction = 200,
                                  size_t random_seed = 100)
      : HierarchicalNSW(s, max_elements, M, index_params.ef_construction,
                        random_seed) {
    params = &index_params;
    ef_max_ = index_params.ef_max;
    dataset_name = dataset_name_;
  }

  const BaseIndex::IndexParams *params;
  vector<IntervalDirectedNeighbors> *segment_graph;
  const vector<int> *x_group_first_rank_by_point = nullptr;
  const vector<int> *x_group_last_rank_by_point = nullptr;
  // rank -> external_id permutation sorted by X-value. Used by lifetime repair
  // selection.
  const vector<int> *ids_by_x = nullptr;
  const vector<int> *ids_by_y = nullptr;
  const vector<int> *y_rank_by_point = nullptr;
  const DataWrapper *data_wrapper_for_forward_distance = nullptr;
  // Build-only cache aligned with segment_graph[external_id].forward_nns.
  // It is consumed by processReverseNeighbors() and is not saved in the index.
  std::vector<std::vector<float>> *forward_neighbor_distances = nullptr;

  // Lock-free external label -> internal id map used by repair selection during
  // parallel construction. Base HNSW's label_lookup_ is an unordered_map whose
  // reads are unsafe during concurrent addPoint() writes.
  std::vector<std::atomic<int>> external_to_internal_alt;
  string dataset_name;

  virtual std::priority_queue<std::pair<dist_t, tableint>,
                              std::vector<std::pair<dist_t, tableint>>,
                              CompareByFirst>
  searchBaseLayerLevel0(tableint ep_id, const void *data_point, int layer) {
    VisitedList *vl = visited_list_pool_->getFreeVisitedList();
    vl_type *visited_array = vl->mass;
    vl_type visited_array_tag = vl->curV;

    std::priority_queue<std::pair<dist_t, tableint>,
                        std::vector<std::pair<dist_t, tableint>>,
                        CompareByFirst>
        top_candidates;
    std::priority_queue<std::pair<dist_t, tableint>,
                        std::vector<std::pair<dist_t, tableint>>,
                        CompareByFirst>
        candidateSet;

    std::vector<pair<dist_t, tableint>> deleted_list;

    size_t ef_construction = ef_max_;
    dist_t lowerBound;
    if (!isMarkedDeleted(ep_id)) {
      dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id),
                                 dist_func_param_);
      top_candidates.emplace(dist, ep_id);
      lowerBound = dist;
      candidateSet.emplace(-dist, ep_id);
    } else {
      lowerBound = std::numeric_limits<dist_t>::max();
      candidateSet.emplace(-lowerBound, ep_id);
    }
    visited_array[ep_id] = visited_array_tag;

    while (!candidateSet.empty()) {
      std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
      if ((-curr_el_pair.first) > lowerBound) {
        break;
      }
      candidateSet.pop();

      tableint curNodeNum = curr_el_pair.second;
      std::unique_lock<std::mutex> lock(link_list_locks_[curNodeNum]);

      int *data;
      if (layer == 0) {
        data = (int *)get_linklist0(curNodeNum);
      } else {
        data = (int *)get_linklist(curNodeNum, layer);
      }
      size_t size = getListCount((linklistsizeint *)data);
      tableint *datal = (tableint *)(data + 1);
#ifdef USE_SSE
      if (size > 0) {
        _mm_prefetch((char *)(visited_array + datal[0]), _MM_HINT_T0);
        _mm_prefetch((char *)(visited_array + datal[0] + 64), _MM_HINT_T0);
        _mm_prefetch(getDataByInternalId(datal[0]), _MM_HINT_T0);
      }
      if (size > 1) {
        _mm_prefetch(getDataByInternalId(datal[1]), _MM_HINT_T0);
      }
#endif

      for (size_t j = 0; j < size; j++) {
        tableint candidate_id = *(datal + j);
#ifdef USE_SSE
        if (j + 1 < size) {
          _mm_prefetch((char *)(visited_array + datal[j + 1]), _MM_HINT_T0);
          _mm_prefetch(getDataByInternalId(datal[j + 1]), _MM_HINT_T0);
        }
#endif
        if (visited_array[candidate_id] == visited_array_tag) continue;
        visited_array[candidate_id] = visited_array_tag;
        char *currObj1 = (getDataByInternalId(candidate_id));

        dist_t dist1 = fstdistfunc_(data_point, currObj1, dist_func_param_);
        if (top_candidates.size() < ef_construction || lowerBound > dist1) {
          candidateSet.emplace(-dist1, candidate_id);
#ifdef USE_SSE
          _mm_prefetch(getDataByInternalId(candidateSet.top().second),
                       _MM_HINT_T0);
#endif

          if (!isMarkedDeleted(candidate_id))
            top_candidates.emplace(dist1, candidate_id);

          if (top_candidates.size() > ef_construction) {
            deleted_list.emplace_back(top_candidates.top());
            top_candidates.pop();
          }
          if (!top_candidates.empty()) lowerBound = top_candidates.top().first;
        }
      }
    }
    visited_list_pool_->releaseVisitedList(vl);
    for (auto deleted_candidate : deleted_list) {
      top_candidates.emplace(deleted_candidate);
    }
    return top_candidates;
  }

  // Helper function for computing the end of a segment batch, to support MinLeap, MidLeap, MaxLeap
  int computeSegmentBatchEnd(
      BaseIndex::IndexParams::Recursion_Type_t leap_type,
      int start_rank_left_most, int batch_min_rank,
      const std::vector<int> &accepted_group_last_ranks,
      int last_batch_left_most, bool has_accepted_candidates) const {
    if (!has_accepted_candidates) {
      return last_batch_left_most + 1;
    }
    if (leap_type == BaseIndex::IndexParams::MIN_POS) {
      return (batch_min_rank != std::numeric_limits<int>::max())
                 ? batch_min_rank
                 : (last_batch_left_most + 1);
    }
    if (leap_type == BaseIndex::IndexParams::MID_POS) {
      std::vector<int> sorted_ranks = accepted_group_last_ranks;
      std::sort(sorted_ranks.begin(), sorted_ranks.end());
      return sorted_ranks.empty() ? (last_batch_left_most + 1)
                                  : sorted_ranks[sorted_ranks.size() / 2];
    }
    // MAX_POS (also handles SMALL_LEFT_POS as fallback).
    return start_rank_left_most;
  }

  struct RepairCandidate {
    int external_id = -1;
    tableint internal_id = 0;
    int lifetime_rank = -1;
    dist_t distance = std::numeric_limits<dist_t>::max();
  };

  std::vector<int> buildPreviousKRepairSelection(int external_id,
                                                 size_t repair_degree) const {
    std::vector<int> selection;
    if (repair_degree == 0) {
      return selection;
    }

    if (ids_by_y != nullptr && y_rank_by_point != nullptr && external_id >= 0 &&
        external_id < static_cast<int>(y_rank_by_point->size())) {
      const int y_rank = y_rank_by_point->at(external_id);
      if (y_rank <= 0) {
        return selection;
      }
      const int repair_neighbor_begin =
          std::max(0, y_rank - static_cast<int>(repair_degree));
      selection.reserve(static_cast<size_t>(y_rank - repair_neighbor_begin));
      for (int rank = y_rank - 1; rank >= repair_neighbor_begin; --rank) {
        selection.emplace_back(ids_by_y->at(rank));
      }
      return selection;
    }

    if (external_id <= 0) {
      return selection;
    }

    const int repair_neighbor_begin =
        std::max(0, external_id - static_cast<int>(repair_degree));
    selection.reserve(static_cast<size_t>(external_id - repair_neighbor_begin));
    for (int repair_ext = external_id - 1; repair_ext >= repair_neighbor_begin;
         --repair_ext) {
      selection.emplace_back(repair_ext);
    }
    return selection;
  }

  std::vector<RepairCandidate> collectLifetimeOrderedRepairCandidates(
      int external_id, int repair_start, size_t max_candidates) const {
    std::vector<RepairCandidate> candidates;
    if (max_candidates == 0 || external_id < 0 || ids_by_x == nullptr ||
        x_group_last_rank_by_point == nullptr || ids_by_x->empty() ||
        x_group_last_rank_by_point->empty()) {
      return candidates;
    }

    candidates.reserve(max_candidates);
    for (int rank = static_cast<int>(ids_by_x->size()) - 1; rank >= 0; --rank) {
      const int candidate_ext = ids_by_x->at(rank);
      if (candidate_ext < 0 || candidate_ext >=
                                   static_cast<int>(
                                       x_group_last_rank_by_point->size())) {
        continue;
      }

      const int candidate_last_rank =
          x_group_last_rank_by_point->at(candidate_ext);
      if (candidate_last_rank < repair_start) {
        break;
      }
      if (candidate_ext == external_id) {
        continue;
      }
      if (candidate_ext < 0 ||
          candidate_ext >= static_cast<int>(external_to_internal_alt.size())) {
        continue;
      }

      const int raw_internal = external_to_internal_alt[candidate_ext].load(
          std::memory_order_acquire);
      if (raw_internal < 0) {
        continue;
      }

      RepairCandidate candidate;
      candidate.external_id = candidate_ext;
      candidate.internal_id = static_cast<tableint>(raw_internal);
      candidate.lifetime_rank = candidate_last_rank;
      candidates.emplace_back(candidate);
      if (candidates.size() >= max_candidates) {
        break;
      }
    }
    return candidates;
  }

  std::vector<int> buildLifetimeRepairSelection(const void *data_point,
                                                int external_id,
                                                int repair_start,
                                                size_t repair_degree) const {
    std::vector<int> selection;
    if (repair_degree == 0 || external_id < 0) {
      return selection;
    }

    const auto repair_selection_mode =
        (params != nullptr) ? params->repair_selection_mode
                            : BaseIndex::IndexParams::LIFETIME_DIRECT_K;
    const bool use_distance_pool =
        repair_selection_mode ==
            BaseIndex::IndexParams::LIFETIME_POOL_DISTANCE_K ||
        repair_selection_mode ==
            BaseIndex::IndexParams::LIFETIME_POOL_DISTANCE_PRUNED_K ||
        repair_selection_mode ==
            BaseIndex::IndexParams::LIFETIME_ANCHOR_POOL_DISTANCE_PRUNED_K;
    const bool use_anchor_pruning =
        repair_selection_mode ==
        BaseIndex::IndexParams::LIFETIME_ANCHOR_POOL_DISTANCE_PRUNED_K;
    const bool use_pruning =
        repair_selection_mode ==
        BaseIndex::IndexParams::LIFETIME_POOL_DISTANCE_PRUNED_K;

    size_t candidate_limit = repair_degree;
    if (use_distance_pool) {
      candidate_limit *=
          std::max<size_t>(1, static_cast<size_t>(params->repair_pool_factor));
    }

    auto candidates = collectLifetimeOrderedRepairCandidates(
        external_id, repair_start, candidate_limit);
    if (candidates.empty()) {
      return selection;
    }

    if (use_distance_pool) {
      for (auto &candidate : candidates) {
        candidate.distance = fstdistfunc_(
            data_point, getDataByInternalId(candidate.internal_id),
            dist_func_param_);
      }
    }

    if (use_anchor_pruning) {
      const size_t kLifetimeAnchorCount = 2;
      const size_t anchor_count =
          std::min(repair_degree,
                   std::min(kLifetimeAnchorCount, candidates.size()));

      std::vector<RepairCandidate> lifetime_ordered = candidates;
      std::stable_sort(lifetime_ordered.begin(), lifetime_ordered.end(),
                       [](const RepairCandidate &lhs,
                          const RepairCandidate &rhs) {
                         if (lhs.lifetime_rank != rhs.lifetime_rank) {
                           return lhs.lifetime_rank > rhs.lifetime_rank;
                         }
                         return lhs.distance < rhs.distance;
                       });

      std::vector<RepairCandidate> anchors;
      anchors.reserve(anchor_count);
      for (const auto &candidate : lifetime_ordered) {
        anchors.emplace_back(candidate);
        if (anchors.size() >= anchor_count) {
          break;
        }
      }

      auto is_selected = [](const std::vector<RepairCandidate> &selected,
                            int external_id) -> bool {
        for (const auto &candidate : selected) {
          if (candidate.external_id == external_id) {
            return true;
          }
        }
        return false;
      };

      std::vector<RepairCandidate> distance_candidates;
      distance_candidates.reserve(candidates.size() - anchors.size());
      for (const auto &candidate : candidates) {
        if (!is_selected(anchors, candidate.external_id)) {
          distance_candidates.emplace_back(candidate);
        }
      }

      std::stable_sort(distance_candidates.begin(), distance_candidates.end(),
                       [](const RepairCandidate &lhs,
                          const RepairCandidate &rhs) {
                         return lhs.distance < rhs.distance;
                       });

      const size_t target_degree = repair_degree - anchors.size();
      std::vector<RepairCandidate> metric_candidates;
      metric_candidates.reserve(
          std::min(target_degree, distance_candidates.size()));
      for (const auto &candidate : distance_candidates) {
        if (metric_candidates.size() >= target_degree) {
          break;
        }
        bool good = true;
        for (const auto &selected_candidate : metric_candidates) {
          dist_t curdist = fstdistfunc_(
              getDataByInternalId(selected_candidate.internal_id),
              getDataByInternalId(candidate.internal_id), dist_func_param_);
          if (curdist < candidate.distance) {
            good = false;
            break;
          }
        }
        if (good) {
          metric_candidates.emplace_back(candidate);
          if (metric_candidates.size() >= target_degree) {
            break;
          }
        }
      }

      if (metric_candidates.size() < target_degree) {
        for (const auto &candidate : distance_candidates) {
          if (metric_candidates.size() >= target_degree) {
            break;
          }
          if (is_selected(metric_candidates, candidate.external_id)) {
            continue;
          }
          metric_candidates.emplace_back(candidate);
        }
      }

      selection.reserve(anchors.size() + metric_candidates.size());
      for (const auto &candidate : anchors) {
        selection.emplace_back(candidate.external_id);
      }
      for (const auto &candidate : metric_candidates) {
        selection.emplace_back(candidate.external_id);
      }
      return selection;
    }

    if (use_distance_pool) {
      std::stable_sort(candidates.begin(), candidates.end(),
                       [](const RepairCandidate &lhs,
                          const RepairCandidate &rhs) {
                         return lhs.distance < rhs.distance;
                       });
    }

    if (use_pruning) {
      std::vector<RepairCandidate> pruned_candidates;
      pruned_candidates.reserve(std::min(repair_degree, candidates.size()));
      for (const auto &candidate : candidates) {
        bool good = true;
        for (const auto &selected_candidate : pruned_candidates) {
          dist_t curdist = fstdistfunc_(
              getDataByInternalId(selected_candidate.internal_id),
              getDataByInternalId(candidate.internal_id), dist_func_param_);
          if (curdist < candidate.distance) {
            good = false;
            break;
          }
        }
        if (good) {
          pruned_candidates.emplace_back(candidate);
          if (pruned_candidates.size() >= repair_degree) {
            break;
          }
        }
      }

      selection.reserve(pruned_candidates.size());
      for (const auto &candidate : pruned_candidates) {
        selection.emplace_back(candidate.external_id);
      }
      return selection;
    }

    if (candidates.size() > repair_degree) {
      candidates.resize(repair_degree);
    }

    selection.reserve(candidates.size());
    for (const auto &candidate : candidates) {
      selection.emplace_back(candidate.external_id);
    }
    return selection;
  }

  std::vector<int> buildRepairSelection(const void *data_point, int external_id,
                                        int repair_start,
                                        size_t repair_degree) const {
    if (params != nullptr &&
        params->repair_selection_mode == BaseIndex::IndexParams::NO_REPAIR) {
      return {};
    }
    if (params == nullptr ||
        params->repair_selection_mode == BaseIndex::IndexParams::PREVIOUS_K) {
      return buildPreviousKRepairSelection(external_id, repair_degree);
    }
    return buildLifetimeRepairSelection(data_point, external_id, repair_start,
                                        repair_degree);
  }

  void recordForwardNeighborDistanceBatch(
      int external_id,
      const std::vector<std::pair<dist_t, tableint>> &return_list) {
    if (forward_neighbor_distances == nullptr || external_id < 0 ||
        external_id >=
            static_cast<int>(forward_neighbor_distances->size())) {
      return;
    }
    auto &distances = forward_neighbor_distances->at(external_id);
    reserveDistanceAppend(distances, return_list.size());
    for (const auto &neighbor : return_list) {
      distances.emplace_back(static_cast<float>(-neighbor.first));
    }
  }

  void recordRepairNeighborDistanceBatch(
      const void *data_point, int external_id,
      const std::vector<int> &external_neighbors) {
    if (forward_neighbor_distances == nullptr ||
        data_wrapper_for_forward_distance == nullptr || external_id < 0 ||
        external_id >=
            static_cast<int>(forward_neighbor_distances->size())) {
      return;
    }
    auto &distances = forward_neighbor_distances->at(external_id);
    reserveDistanceAppend(distances, external_neighbors.size());
    for (int neighbor_id : external_neighbors) {
      if (neighbor_id < 0 ||
          neighbor_id >=
              static_cast<int>(
                  data_wrapper_for_forward_distance->nodes.size())) {
        return;
      }
      distances.emplace_back(static_cast<float>(fstdistfunc_(
          data_point,
          data_wrapper_for_forward_distance->nodes[neighbor_id].data(),
          dist_func_param_)));
    }
  }

  void reserveDistanceAppend(std::vector<float> &distances,
                             size_t append_size) const {
    if (append_size == 0) {
      return;
    }
    const size_t needed = distances.size() + append_size;
    if (needed <= distances.capacity()) {
      return;
    }
    const size_t doubled = distances.capacity() == 0
                               ? append_size
                               : distances.capacity() * 2;
    distances.reserve(std::max(needed, doubled));
  }

  virtual tableint mutuallyConnectNewElementLevel0(
      const void *data_point, tableint cur_c,
      std::priority_queue<std::pair<dist_t, tableint>,
                          std::vector<std::pair<dist_t, tableint>>,
                          CompareByFirst> &top_candidates,
      int level, bool isUpdate) {
    size_t Mcurmax = maxM0_;
    int external_id = getExternalLabel(cur_c);
    // check is it still need
    const int external_x_rank_first =
        (x_group_first_rank_by_point && external_id >= 0 &&
         external_id < static_cast<int>(x_group_first_rank_by_point->size()))
            ? x_group_first_rank_by_point->at(external_id) // use operator [] for efficiency, especially we checked the bounds
            : external_id;
    const int external_x_rank_last =
        (x_group_last_rank_by_point && external_id >= 0 &&
         external_id < static_cast<int>(x_group_last_rank_by_point->size()))
            ? x_group_last_rank_by_point->at(external_id) // use operator [] for efficiency, especially we checked the bounds
            : external_x_rank_first;
    tableint next_closest_entry_point = 0;

    // Publish our (external_id -> cur_c) mapping before repair selection may
    // read it from another insertion thread.
    if (external_id >= 0 &&
        external_id < static_cast<int>(external_to_internal_alt.size())) {
      external_to_internal_alt[external_id].store(
          static_cast<int>(cur_c), std::memory_order_release);
    }

    std::vector<tableint> selectedNeighbors;
    selectedNeighbors.reserve(M_);
    {
      // Leap optimization: select batch boundary i' per-batch based on
      // recursion_type (MAX_POS = MaxLeap, MID_POS = MidLeap, MIN_POS =
      // MinLeap).
      const auto leap_type = params->recursion_type;

      // reverse top_candidates, from cloest to farthest
      std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
      while (top_candidates.size() > 0) {
        const tableint seed_id = top_candidates.top().second;
        queue_closest.emplace(-top_candidates.top().first, seed_id);
        // visited_array[seed_id] = visited_array_tag;
        top_candidates.pop();
      }

      int start_rank_left_most = -1;
      int last_batch_left_most = -1;

      // Tracks the minimum rank of accepted (post-prune) candidates in the
      // current batch.  Used by MIN_POS as the leap boundary i', and by both
      // MIN_POS and MID_POS as the buffer-add threshold.
      int batch_min_rank = std::numeric_limits<int>::max();
      unsigned iter_counter = 0;
      unsigned batch_counter = 0;
      int normal_last_end = -1;
      std::vector<std::pair<dist_t, tableint>> return_list;
      std::vector<int> return_external_list;
      // Stores accepted candidate x-ranks; populated only for MID_POS to
      // compute the median leap boundary at flush.
      std::vector<int> return_rank_list;

      // Need a buffer candidates to store neighbors (external_id, dist_t,
      // internal_id)
      vector<pair<int, pair<dist_t, tableint>>> buffer_candidates;

      while (queue_closest.size()) {
        // If return list size meet M or current window exceed ef_construction,
        // end this batch, enter the new batch
        if (return_list.size() >= Mcurmax ||
            iter_counter >= ef_basic_construction_) {
          // reset batch, add current batch;
          // no breaking because recursivly visiting the candidates.

          if (batch_counter == 0 && !return_list.empty()) {
            // The first batch, also use for original HNSW constructing
            next_closest_entry_point = return_list.front().second;
            for (std::pair<dist_t, tableint> curent_pair : return_list) {
              selectedNeighbors.emplace_back(curent_pair.second);
            }
          }

          // Compute leap boundary i' for this batch based on strategy.
          // All three leap rules operate on each accepted candidate's
          // GROUP-LAST rank (the last rank sharing the same transformed X value).
          // Using group-first here would let batch_end fall inside a tied-X
          // group, which breaks containment semantics: queries at sq_idx in
          // (group_first, group_last] are identical to sq_idx = group_first,
          // but a batch ending at group_first would force them into the next
          // batch and return the wrong neighbor set.
          //   MAX_POS: i' = max(group_last) — widest coverage, fewest batches.
          //   MIN_POS: i' = min(group_last) — narrowest coverage, most batches.
          //   MID_POS: i' = median(group_last) — middle ground.
          const int batch_end = computeSegmentBatchEnd(
              leap_type, start_rank_left_most, batch_min_rank,
              return_rank_list, last_batch_left_most,
              !return_list.empty());

          for (pair<int, pair<dist_t, tableint>> curent_buffer :
               buffer_candidates) {
            if (curent_buffer.first > batch_end) {
              queue_closest.emplace(curent_buffer.second);
            }
          }

          IntervalOneSegNeighbors one_segment(
              batch_counter, last_batch_left_most + 1, batch_end);
          one_segment.nns_id.swap(return_external_list);
          segment_graph->at(external_id).forward_nns.emplace_back(one_segment);
          recordForwardNeighborDistanceBatch(external_id, return_list);
          normal_last_end = batch_end;

          return_list.clear();
          return_external_list.clear();
          return_rank_list.clear();
          iter_counter = 0;
          batch_counter++;
          last_batch_left_most = batch_end;

          // Reset per-batch minimum for next batch (MIN_POS and MID_POS).
          if (leap_type == BaseIndex::IndexParams::MIN_POS ||
              leap_type == BaseIndex::IndexParams::MID_POS) {
            batch_min_rank = std::numeric_limits<int>::max();
          }
        }

        std::pair<dist_t, tableint> curent_pair = queue_closest.top();
        dist_t dist_to_query = -curent_pair.first;
        queue_closest.pop();

        int curent_external_id = getExternalLabel(curent_pair.second);
        const int current_x_rank_first =
            (x_group_first_rank_by_point && curent_external_id >= 0 &&
             curent_external_id <
                 static_cast<int>(x_group_first_rank_by_point->size()))
                ? x_group_first_rank_by_point->at(curent_external_id) // use operator [] for efficiency, especially we checked the bounds
                : curent_external_id;
        // Group-last rank of the same tied-X group. Used for leap-boundary
        // tracking so a batch never ends inside a group.
        const int current_x_rank_last =
            (x_group_last_rank_by_point && curent_external_id >= 0 &&
             curent_external_id <
                 static_cast<int>(x_group_last_rank_by_point->size()))
                ? x_group_last_rank_by_point->at(curent_external_id)
                : current_x_rank_first;
        if (current_x_rank_first <= last_batch_left_most) {  // check use <= or <. But the buffer_candidate handling expected to filter the candiidate already/
          continue;
        }
        iter_counter++;
        bool good = true;

        // pruning
        for (std::pair<dist_t, tableint> second_pair : return_list) {
          dist_t curdist = fstdistfunc_(getDataByInternalId(second_pair.second),
                                        getDataByInternalId(curent_pair.second),
                                        dist_func_param_);
          if (curdist < dist_to_query) {
            good = false;
            break;
          }
        }
        if (good) {
          return_list.emplace_back(curent_pair);
          return_external_list.emplace_back(curent_external_id);
          // All leap-boundary tracking below uses GROUP-LAST so that
          // batch_end never splits a tied-X group (see comment near
          // batch_end computation above).
          if (current_x_rank_last > start_rank_left_most) {
            start_rank_left_most = current_x_rank_last;
          }
          // Track min group-last rank (MIN_POS / MID_POS) and collect
          // group-last ranks for MID_POS median computation.
          if (leap_type == BaseIndex::IndexParams::MIN_POS ||
              leap_type == BaseIndex::IndexParams::MID_POS) {
            if (current_x_rank_last < batch_min_rank) {
              batch_min_rank = current_x_rank_last;
            }
            if (leap_type == BaseIndex::IndexParams::MID_POS) {
              return_rank_list.emplace_back(current_x_rank_last);
            }
          }
        }
        // Buffer check runs for ALL candidates (good and bad alike).
        // buf_threshold is a GROUP-LAST rank (see leap tracking above);
        // current_x_rank_first is the candidate's GROUP-FIRST rank. The
        // test `group_first > group_last_threshold` is true iff the
        // candidate lives in a strictly later group than everything
        // accepted so far, so it must be re-queued for a future batch.
        // MAX_POS: buf_threshold = start_rank_left_most = max(group_last).
        //   Good candidates have group_last <= max(group_last) after the
        //   update, and group_first <= group_last, so this never fires for
        //   them — MaxLeap behaviour unchanged.
        // MIN_POS / MID_POS: buf_threshold = batch_min_rank = min(group_last).
        //   Good candidates in a later group than the min have
        //   group_first > min(group_last) and must be re-queued for a
        //   later batch whose batch_end >= their group_first; otherwise
        //   they would be invisible to queries in that range.
        {
          int buf_threshold;
          if (leap_type == BaseIndex::IndexParams::MIN_POS ||
              leap_type == BaseIndex::IndexParams::MID_POS) {
            buf_threshold = batch_min_rank;
          } else {
            buf_threshold = start_rank_left_most;  // MAX_POS
          }
          if (current_x_rank_first > buf_threshold) {
            buffer_candidates.emplace_back(
                make_pair(current_x_rank_first, curent_pair));
          }
        }
      }

      if (batch_counter == 0 && !return_list.empty()) {
        // The first batch, also use for original HNSW constructing
        next_closest_entry_point = return_list.front().second;
        for (std::pair<dist_t, tableint> curent_pair : return_list) {
          selectedNeighbors.emplace_back(curent_pair.second);
        }
      }
      if (!return_list.empty()) {
        const int batch_end = computeSegmentBatchEnd(
            leap_type, start_rank_left_most, batch_min_rank,
            return_rank_list, last_batch_left_most, !return_list.empty());
        IntervalOneSegNeighbors one_segment(batch_counter,
                                            last_batch_left_most + 1,
                                            batch_end);
        one_segment.nns_id.swap(return_external_list);
        segment_graph->at(external_id).forward_nns.emplace_back(one_segment);
        recordForwardNeighborDistanceBatch(external_id, return_list);
        normal_last_end = batch_end;
        last_batch_left_most = batch_end;
        batch_counter++;
      }

      const int repair_start = normal_last_end + 1;
      const int repair_end = external_x_rank_last;
      if (repair_start <= repair_end && external_id >= 0) {
        std::vector<int> repair_external_ids = buildRepairSelection(
            data_point, external_id, repair_start, static_cast<size_t>(M_));
        if (!repair_external_ids.empty()) {
          IntervalOneSegNeighbors repair_segment(batch_counter, repair_start,
                                                 repair_end);
          repair_segment.nns_id = std::move(repair_external_ids);
          segment_graph->at(external_id).forward_nns.emplace_back(
              repair_segment);
          recordRepairNeighborDistanceBatch(
              data_point, external_id,
              segment_graph->at(external_id).forward_nns.back().nns_id);
        }
      }
    }

    {
      linklistsizeint *ll_cur;
      ll_cur = get_linklist0(cur_c);
      if (*ll_cur && !isUpdate) {
        throw std::runtime_error(
            "The newly inserted element should have blank link list");
      }
      setListCount(ll_cur, selectedNeighbors.size());
      tableint *data = (tableint *)(ll_cur + 1);
      for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
        if (data[idx] && !isUpdate)
          throw std::runtime_error("Possible memory corruption");
        if (level > element_levels_[selectedNeighbors[idx]])
          throw std::runtime_error(
              "Trying to make a link on a non-existent level");
        data[idx] = selectedNeighbors[idx];
      }
    }

    for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
      // only keep half m, for removing duplicates for wiki-image and yt8m-audio
      // duplicates for wiki-image and yt8m-audio, just randomly pick a
      // threshold.
      // TODO: better duplicate strategy during graph contruction
      // if (idx > (maxM0_ * 0.7)) {
      //   break;
      // }
      std::unique_lock<std::mutex> lock(
          link_list_locks_[selectedNeighbors[idx]]);

      linklistsizeint *ll_other;
      ll_other = get_linklist0(selectedNeighbors[idx]);
      size_t sz_link_list_other = getListCount(ll_other);
      if (sz_link_list_other > Mcurmax)
        throw std::runtime_error("Bad value of sz_link_list_other");
      if (selectedNeighbors[idx] == cur_c)
        throw std::runtime_error("Trying to connect an element to itself");
      if (level > element_levels_[selectedNeighbors[idx]])
        throw std::runtime_error(
            "Trying to make a link on a non-existent level");

      tableint *data = (tableint *)(ll_other + 1);
      bool is_cur_c_present = false;
      if (isUpdate) {
        for (size_t j = 0; j < sz_link_list_other; j++) {
          if (data[j] == cur_c) {
            is_cur_c_present = true;
            break;
          }
        }
      }

      if (!is_cur_c_present) {
        if (sz_link_list_other < Mcurmax) {
          data[sz_link_list_other] = cur_c;
          setListCount(ll_other, sz_link_list_other + 1);
        } else {
          dist_t d_max = fstdistfunc_(
              getDataByInternalId(cur_c),
              getDataByInternalId(selectedNeighbors[idx]), dist_func_param_);
          std::priority_queue<std::pair<dist_t, tableint>,
                              std::vector<std::pair<dist_t, tableint>>,
                              CompareByFirst>
              candidates;
          candidates.emplace(d_max, cur_c);
          for (size_t j = 0; j < sz_link_list_other; j++) {
            candidates.emplace(
                fstdistfunc_(getDataByInternalId(data[j]),
                             getDataByInternalId(selectedNeighbors[idx]),
                             dist_func_param_),
                data[j]);
          }
          getNeighborsByHeuristic2(candidates, Mcurmax);
          int indx = 0;
          while (candidates.size() > 0) {
            data[indx] = candidates.top().second;
            candidates.pop();
            indx++;
          }
          setListCount(ll_other, indx);
        }
      }
    }

    return next_closest_entry_point;
  }
};

class IndexSegmentGraphIntervalUnified : public BaseIndex {
 public:
  vector<IntervalDirectedNeighbors> directed_indexed_arr;

  IndexSegmentGraphIntervalUnified(base_hnsw::SpaceInterface<float> *s,
                                   const DataWrapper *data,
                                   IntervalRelation relation =
                                       IntervalRelation::CONTAINMENT,
                                   const string &version_name = "")
      : BaseIndex(data), relation_(relation),
        relation_spec_(GetIntervalRelationSpec(relation)) {
    space_ = s;
    fstdistfunc_ = s->get_dist_func();
    dist_func_param_ = s->get_dist_func_param();
    index_info = new IndexInfo();
    index_info->index_version_type =
        version_name.empty()
            ? string("IndexSegmentGraphIntervalUnified-") +
                  IntervalRelationName(relation_)
            : version_name;
  }

  base_hnsw::SpaceInterface<float> *space_;
  base_hnsw::DISTFUNC<float> fstdistfunc_;
  void *dist_func_param_;

  VisitedListPool *visited_list_pool_ = nullptr;
  IndexInfo *index_info;
  const BaseIndex::IndexParams *index_params_ = nullptr;
  IntervalRelation relation_;
  IntervalRelationSpec relation_spec_;
  vector<float> point_x_;
  vector<float> point_y_;
  vector<int> ids_by_y_;
  vector<int> ids_by_x_;
  vector<float> x_vals_;
  vector<float> y_vals_;
  vector<int> x_group_first_rank_by_point_;
  vector<int> x_group_last_rank_by_point_;
  vector<int> y_rank_by_point_;
  vector<int> ep_cold_;

  inline bool isDominanceValid(
      int candidate_id,
      const std::pair<float, float> &query_interval) const {
    const auto qxy = TransformQueryInterval(relation_spec_, query_interval);
    if (candidate_id >= 0 && candidate_id < static_cast<int>(point_x_.size()) &&
        candidate_id < static_cast<int>(point_y_.size())) {
      return point_x_[candidate_id] >= qxy.first &&
             point_y_[candidate_id] <= qxy.second;
    }
    return SatisfiesTransformedDominance(
        relation_spec_, data_wrapper->point_intervals[candidate_id],
        query_interval);
  }

  void prepareColdStartEntries() {
    const int n = data_wrapper->data_size;
    point_x_.resize(n);
    point_y_.resize(n);
    for (int i = 0; i < n; ++i) {
      const auto xy =
          TransformDataInterval(relation_spec_, data_wrapper->point_intervals[i]);
      point_x_[i] = xy.first;
      point_y_[i] = xy.second;
    }

    ids_by_y_.resize(n);
    ids_by_x_.resize(n);
    std::iota(ids_by_y_.begin(), ids_by_y_.end(), 0);
    std::iota(ids_by_x_.begin(), ids_by_x_.end(), 0);

    std::sort(ids_by_y_.begin(), ids_by_y_.end(), [&](int a, int b) {
      if (point_y_[a] != point_y_[b]) return point_y_[a] < point_y_[b];
      if (point_x_[a] != point_x_[b]) return point_x_[a] < point_x_[b];
      return a < b;
    });

    std::sort(ids_by_x_.begin(), ids_by_x_.end(), [&](int a, int b) {
      if (point_x_[a] != point_x_[b]) return point_x_[a] < point_x_[b];
      if (point_y_[a] != point_y_[b]) return point_y_[a] < point_y_[b];
      return a < b;
    });

    x_vals_.resize(n);
    y_vals_.resize(n);
    y_rank_by_point_.assign(n, -1);
    x_group_first_rank_by_point_.assign(n, -1);
    x_group_last_rank_by_point_.assign(n, -1);
    ep_cold_.assign(n, -1);
    for (int i = 0; i < n; ++i) {
      x_vals_[i] = point_x_[ids_by_x_[i]];
      y_vals_[i] = point_y_[ids_by_y_[i]];
      y_rank_by_point_[ids_by_y_[i]] = i;
    }
    int group_begin = 0;
    while (group_begin < n) {
      int group_end = group_begin;
      while (group_end + 1 < n && x_vals_[group_end + 1] == x_vals_[group_begin]) {
        group_end++;
      }
      for (int r = group_begin; r <= group_end; ++r) {
        const int pid = ids_by_x_[r];
        x_group_first_rank_by_point_[pid] = group_begin;
        x_group_last_rank_by_point_[pid] = group_end;
      }
      group_begin = group_end + 1;
    }
    if (n == 0) {
      return;
    }

    // ep_cold[i] stores the first-inserted vector in suffix i..n-1:
    // the one with minimum transformed Y among nodes with X >= x_vals_[i].
    ep_cold_[n - 1] = ids_by_x_[n - 1];
    for (int i = n - 2; i >= 0; --i) {
      const int cur = ids_by_x_[i];
      const int best_next = ep_cold_[i + 1];
      ep_cold_[i] = (point_y_[cur] <= point_y_[best_next]) ? cur : best_next;
    }
  }

  // Fast path used in search: sq_idx is computed once per query.
  vector<IntervalOneSegNeighbors>::const_iterator decompressIntForwardPathByRank(
      const vector<IntervalOneSegNeighbors> &forward_nns,
      int sq_idx) const {
    if (sq_idx < 0 || sq_idx >= static_cast<int>(x_vals_.size())) {
      return forward_nns.end();
    }

    auto forward_batch_it = std::lower_bound(
        forward_nns.begin(), forward_nns.end(), sq_idx,
        [](const IntervalOneSegNeighbors &segment, int rank) {
          return segment.end < rank;
        });
    if (forward_batch_it == forward_nns.end() ||
        forward_batch_it->start > sq_idx) {
      return forward_batch_it;
    }

    // The next-batch advance is only needed for MID_POS / MIN_POS, where
    // adjacent batches may overlap and we may prefer the latest batch whose
    // start is still <= sq_idx. For the paper-standard MaxLeap path, batches
    // are disjoint, so returning the first batch with end >= sq_idx avoids an
    // extra lookup in the hot query loop.
    // auto next_batch_it = std::upper_bound(
    //     forward_batch_it, forward_nns.end(), sq_idx,
    //     [](int rank, const IntervalOneSegNeighbors &segment) {
    //       return rank < segment.start;
    //     });
    // if (next_batch_it != forward_batch_it) {
    //   --next_batch_it;
    // }
    // return next_batch_it;
    return forward_batch_it;
  }

  // Current construction already uses group-first/group-last ranks
  // It can be removed. But it is kept as a correctness/compatibility guard.
  void normalizeForwardRankLabelsByTimestampGroup() {
    if (x_vals_.empty()) {
      return;
    }
    const int n = static_cast<int>(x_vals_.size());
    for (auto &node : directed_indexed_arr) {
      for (auto &seg : node.forward_nns) {
        if (seg.start < 0 || seg.end < 0) {
          continue;
        }
        int start_rank = std::max(0, std::min(seg.start, n - 1));
        int end_rank = std::max(0, std::min(seg.end, n - 1));
        const float start_ts = x_vals_[start_rank];
        const float end_ts = x_vals_[end_rank];
        start_rank =
            std::lower_bound(x_vals_.begin(), x_vals_.end(), start_ts) -
            x_vals_.begin();
        end_rank =
            std::upper_bound(x_vals_.begin(), x_vals_.end(), end_ts) -
                x_vals_.begin() -
            1;
        if (start_rank > end_rank) {
          std::swap(start_rank, end_rank);
        }
        seg.start = start_rank;
        seg.end = end_rank;
      }
    }
  }

  void sortReverseNeighborsByDistance() {
    std::vector<std::pair<float, int>> distance_order;
    for (size_t node_id = 0; node_id < directed_indexed_arr.size();
         ++node_id) {
      auto &reverse_nns = directed_indexed_arr[node_id].reverse_nns;
      if (reverse_nns.size() <= 1) {
        continue;
      }

      distance_order.clear();
      distance_order.reserve(reverse_nns.size());
      const float *node_data = data_wrapper->nodes[node_id].data();
      for (int candidate_id : reverse_nns) {
        const float dist =
            fstdistfunc_(node_data, data_wrapper->nodes[candidate_id].data(),
                         dist_func_param_);
        distance_order.emplace_back(dist, candidate_id);
      }

      std::sort(distance_order.begin(), distance_order.end());
      for (size_t i = 0; i < distance_order.size(); ++i) {
        reverse_nns[i] = distance_order[i].second;
      }
    }
  }

  bool buildReverseNeighborsFromCachedDistances(
      const std::vector<std::vector<float>> &forward_neighbor_distances) {
    const size_t n = data_wrapper->data_size;
    if (forward_neighbor_distances.size() != n) {
      return false;
    }
    const long long node_count = static_cast<long long>(n);

    std::vector<std::atomic<size_t>> reverse_counts_atomic(n);
#ifndef NO_PARALLEL_BUILD
#pragma omp parallel for schedule(static)
#endif
    for (long long node_id = 0; node_id < node_count; ++node_id) {
      reverse_counts_atomic[static_cast<size_t>(node_id)].store(
          0, std::memory_order_relaxed);
    }

    std::atomic<bool> cache_valid(true);
#ifndef NO_PARALLEL_BUILD
#pragma omp parallel for schedule(static)
#endif
    for (long long source_id = 0; source_id < node_count; ++source_id) {
      if (!cache_valid.load(std::memory_order_relaxed)) {
        continue;
      }
      const size_t source = static_cast<size_t>(source_id);
      const auto &forward_batches = directed_indexed_arr.at(source).forward_nns;
      size_t expected_distances = 0;
      for (size_t batch_id = 0; batch_id < forward_batches.size();
           ++batch_id) {
        const auto &forward_nns = forward_batches[batch_id].nns_id;
        expected_distances += forward_nns.size();
        for (int nn : forward_nns) {
          if (nn < 0 || nn >= static_cast<int>(n)) {
            cache_valid.store(false, std::memory_order_relaxed);
            continue;
          }
          reverse_counts_atomic[static_cast<size_t>(nn)].fetch_add(
              1, std::memory_order_relaxed);
        }
      }
      if (forward_neighbor_distances.at(source).size() != expected_distances) {
        cache_valid.store(false, std::memory_order_relaxed);
      }
    }
    if (!cache_valid.load(std::memory_order_relaxed)) {
      return false;
    }

    std::vector<size_t> reverse_counts(n, 0);
    std::vector<size_t> reverse_distance_offsets(n, 0);
    size_t total_reverse_edges = 0;
    for (size_t node = 0; node < n; ++node) {
      reverse_counts[node] =
          reverse_counts_atomic[node].load(std::memory_order_relaxed);
      reverse_distance_offsets[node] = total_reverse_edges;
      total_reverse_edges += reverse_counts[node];
    }
    std::vector<float> reverse_distances(total_reverse_edges);
#ifndef NO_PARALLEL_BUILD
#pragma omp parallel for schedule(static)
#endif
    for (long long node_id = 0; node_id < node_count; ++node_id) {
      const size_t node = static_cast<size_t>(node_id);
      directed_indexed_arr[node].reverse_nns.clear();
      directed_indexed_arr[node].reverse_nns.resize(reverse_counts[node]);
    }

    std::vector<std::atomic<size_t>> reverse_offsets(n);
#ifndef NO_PARALLEL_BUILD
#pragma omp parallel for schedule(static)
#endif
    for (long long node_id = 0; node_id < node_count; ++node_id) {
      reverse_offsets[static_cast<size_t>(node_id)].store(
          0, std::memory_order_relaxed);
    }

    std::atomic<bool> scatter_valid(true);
#ifndef NO_PARALLEL_BUILD
#pragma omp parallel for schedule(static)
#endif
    for (long long source_id = 0; source_id < node_count; ++source_id) {
      const size_t source = static_cast<size_t>(source_id);
      const auto &forward_batches = directed_indexed_arr.at(source).forward_nns;
      const auto &distances = forward_neighbor_distances.at(source);
      size_t distance_offset = 0;
      for (size_t batch_id = 0; batch_id < forward_batches.size();
           ++batch_id) {
        const auto &forward_nns = forward_batches[batch_id].nns_id;
        for (size_t nn_idx = 0; nn_idx < forward_nns.size(); ++nn_idx) {
          const size_t nn = static_cast<size_t>(forward_nns[nn_idx]);
          const size_t slot =
              reverse_offsets[nn].fetch_add(1, std::memory_order_relaxed);
          if (slot >= reverse_counts[nn]) {
            scatter_valid.store(false, std::memory_order_relaxed);
            continue;
          }
          directed_indexed_arr[nn].reverse_nns[slot] =
              static_cast<int>(source);
          reverse_distances[reverse_distance_offsets[nn] + slot] =
              distances[distance_offset + nn_idx];
        }
        distance_offset += forward_nns.size();
      }
    }
    if (!scatter_valid.load(std::memory_order_relaxed)) {
      return false;
    }

#ifndef NO_PARALLEL_BUILD
#pragma omp parallel
#endif
    {
      std::vector<std::pair<float, int>> distance_order;
#ifndef NO_PARALLEL_BUILD
#pragma omp for schedule(dynamic)
#endif
      for (long long node_id = 0; node_id < node_count; ++node_id) {
        const size_t node = static_cast<size_t>(node_id);
        auto &reverse_nns = directed_indexed_arr[node].reverse_nns;
        if (reverse_nns.size() <= 1) {
          continue;
        }
        distance_order.clear();
        distance_order.reserve(reverse_nns.size());
        for (size_t edge_id = 0; edge_id < reverse_nns.size(); ++edge_id) {
          distance_order.emplace_back(
              reverse_distances[reverse_distance_offsets[node] + edge_id],
              reverse_nns[edge_id]);
        }
        std::sort(distance_order.begin(), distance_order.end());
        for (size_t edge_id = 0; edge_id < distance_order.size(); ++edge_id) {
          reverse_nns[edge_id] = distance_order[edge_id].second;
        }
      }
    }
    return true;
  }

  void processReverseNeighbors(SegmentGraphIntervalUnifiedHNSW<float> &hnsw) {
    if (hnsw.forward_neighbor_distances != nullptr &&
        buildReverseNeighborsFromCachedDistances(
            *hnsw.forward_neighbor_distances)) {
      return;
    }

    std::vector<size_t> reverse_counts(data_wrapper->data_size, 0);
    for (size_t i = 0; i < data_wrapper->data_size; ++i) {
      for (const auto &batch : directed_indexed_arr.at(i).forward_nns) {
        for (int nn : batch.nns_id) {
          ++reverse_counts.at(nn);
        }
      }
    }
    for (size_t i = 0; i < data_wrapper->data_size; ++i) {
      directed_indexed_arr[i].reverse_nns.clear();
      directed_indexed_arr[i].reverse_nns.reserve(reverse_counts[i]);
    }
    for (size_t i = 0; i < data_wrapper->data_size; ++i) {
      for (const auto &batch : directed_indexed_arr.at(i).forward_nns) {
        for (int nn : batch.nns_id) {
          directed_indexed_arr.at(nn).reverse_nns.emplace_back(
              static_cast<int>(i));
        }
      }
    }
    sortReverseNeighborsByDistance();
  }

  void findEntryPoints(const vector<float> &query,
                       const std::pair<float, float> &query_interval,
                       std::priority_queue<pair<float, int>> &candidate_set,
                       vl_type *visited_array,
                       vl_type visited_array_tag) {
    const int n = data_wrapper->data_size;
    if (n == 0 || ids_by_x_.empty() || ep_cold_.empty()) {
      return;
    }

    const auto qxy = TransformQueryInterval(relation_spec_, query_interval);
    const float xq = qxy.first;
    const float yq = qxy.second;
    int idx = std::lower_bound(x_vals_.begin(), x_vals_.end(), xq) -
              x_vals_.begin();
    int added = 0;

    // 1) First entry from ep_cold suffix-min transformed Y.
    if (idx < n) {
      const int ep = ep_cold_[idx];
      if (ep >= 0 && point_y_[ep] <= yq &&
          visited_array[ep] != visited_array_tag &&
          isDominanceValid(ep, query_interval)) {
        const float dist =
            fstdistfunc_(query.data(), data_wrapper->nodes[ep].data(),
                         dist_func_param_);
        candidate_set.emplace(-dist, ep);
        visited_array[ep] = visited_array_tag;
        added = 1;
      }
    }

    // 2) Add up to two more seeds by ordered scan over valid points.
    for (int walk = idx; walk < n && added < 3; ++walk) {
      const int point = ids_by_x_[walk];
      if (visited_array[point] == visited_array_tag) {
        continue;
      }
      if (!isDominanceValid(point, query_interval)) {
        continue;
      }
      const float dist =
          fstdistfunc_(query.data(), data_wrapper->nodes[point].data(),
                       dist_func_param_);
      candidate_set.emplace(-dist, point);
      visited_array[point] = visited_array_tag;
      added++;
    }
  }

  void buildIndex(const IndexParams *index_params) override {
    static const char *const kLeapNames[] = {"MinLeap", "MidLeap", "MaxLeap",
                                             "SmallLeftLeap"};
    const int rt = static_cast<int>(index_params->recursion_type);
    cout << "Building Index using " << index_info->index_version_type << " ["
         << kLeapNames[rt] << "]" << endl;
    timeval tt1, tt2;
    gettimeofday(&tt1, NULL);

    index_params_ = index_params;
    prepareColdStartEntries();
    visited_list_pool_ =
        new base_hnsw::VisitedListPool(1, data_wrapper->data_size);

    SegmentGraphIntervalUnifiedHNSW<float> hnsw(
        *index_params, space_, 2 * data_wrapper->data_size,
        data_wrapper->dataset, index_params->K, index_params->ef_construction,
        index_params->random_seed);

    directed_indexed_arr.clear();
    directed_indexed_arr.resize(data_wrapper->data_size);
    std::vector<std::vector<float>> forward_neighbor_distances;
    forward_neighbor_distances.resize(data_wrapper->data_size);
    hnsw.segment_graph = &directed_indexed_arr;
    hnsw.x_group_first_rank_by_point = &x_group_first_rank_by_point_;
    hnsw.x_group_last_rank_by_point = &x_group_last_rank_by_point_;
    // ids_by_x_ is populated by prepareColdStartEntries() above and used by
    // lifetime repair selection.
    hnsw.ids_by_x = &ids_by_x_;
    hnsw.ids_by_y = &ids_by_y_;
    hnsw.y_rank_by_point = &y_rank_by_point_;
    hnsw.data_wrapper_for_forward_distance = data_wrapper;
    hnsw.forward_neighbor_distances = &forward_neighbor_distances;
    // Lock-free ext->internal map used by repair selection. Sized to the
    // dataset (labels are 0..N-1). Default value -1 means "not yet inserted".
    {
      std::vector<std::atomic<int>> fresh(data_wrapper->data_size);
      for (auto &slot : fresh) slot.store(-1, std::memory_order_relaxed);
      hnsw.external_to_internal_alt.swap(fresh);
    }

    // The unified benchmark reorders points by transformed-Y before build, so
    // the external ids already follow the same axis convention used by repair.
#ifndef NO_PARALLEL_BUILD
#pragma omp parallel for schedule(monotonic : dynamic)
    for (size_t i = 0; i < data_wrapper->data_size; ++i) {
      hnsw.addPoint(data_wrapper->nodes.at(i).data(), i);
    }
#else
    for (size_t i = 0; i < data_wrapper->data_size; ++i) {
      hnsw.addPoint(data_wrapper->nodes.at(i).data(), i);
    }
#endif

    // Use as a correctness/compatibility guard.
    normalizeForwardRankLabelsByTimestampGroup();
    // Build reverse_nns after insertion. The cached-distance path parallelizes
    // count/scatter/sort; the fallback recomputes exact distances.
    processReverseNeighbors(hnsw);
    gettimeofday(&tt2, NULL);
    index_info->index_time = CountTime(tt1, tt2);
    countNeighbors();
    if (index_params->print_one_batch) {
      printOneBatch();
    }
  }

  vector<int> intervalFilteringSearchInRange(
      const SearchParams *search_params, SearchInfo *search_info,
      const vector<float> &query,
      const std::pair<float, float> query_interval) override {
    timeval tt3, tt4;
    search_info->total_comparison = 0;
    search_info->internal_search_time = 0;
    search_info->cal_dist_time = 0;
    search_info->fetch_nns_time = 0;

    const auto qxy = TransformQueryInterval(relation_spec_, query_interval);
    const int sq_idx = static_cast<int>(
        std::lower_bound(x_vals_.begin(), x_vals_.end(), qxy.first) -
        x_vals_.begin());
    if (sq_idx >= static_cast<int>(x_vals_.size()) ||
        std::upper_bound(y_vals_.begin(), y_vals_.end(), qxy.second) ==
            y_vals_.begin()) {
      return {};
    }
    VisitedList *vl = visited_list_pool_->getFreeVisitedList();
    vl_type *visited_array = vl->mass;
    vl_type visited_array_tag = vl->curV;
    float lower_bound = std::numeric_limits<float>::max();
    std::priority_queue<pair<float, int>> top_candidates;
    std::priority_queue<pair<float, int>> candidate_set;
    auto ef = search_params->search_ef;

    int local_search_comparison = 0;

    findEntryPoints(query, query_interval, candidate_set, visited_array,
                    visited_array_tag);
    if (ef > 0) {
      auto seeded_candidates = candidate_set;
      while (!seeded_candidates.empty()) {
        const auto seed = seeded_candidates.top();
        seeded_candidates.pop();
        const float seed_dist = -seed.first;
        const int seed_id = seed.second;
        if (top_candidates.size() < ef) {
          top_candidates.emplace(seed_dist, seed_id);
        } else if (seed_dist < top_candidates.top().first) {
          top_candidates.emplace(seed_dist, seed_id);
          top_candidates.pop();
        }
      }
      if (!top_candidates.empty()) {
        lower_bound = top_candidates.top().first;
      }
    }
    gettimeofday(&tt3, NULL);

    while (!candidate_set.empty()) {
      std::pair<float, int> current_node_pair = candidate_set.top();
      int current_node_id = current_node_pair.second;
      if (-current_node_pair.first > lower_bound) {
        break;
      }
      candidate_set.pop();

      vector<const vector<int> *> neighbor_iterators;
      auto forward_it = decompressIntForwardPathByRank(
          directed_indexed_arr[current_node_id].forward_nns, sq_idx);
      if (forward_it != directed_indexed_arr[current_node_id].forward_nns.end()) {
        neighbor_iterators.emplace_back(&forward_it->nns_id);
      }
      // Update: update the reverse structure
      neighbor_iterators.emplace_back(
          &directed_indexed_arr[current_node_id].reverse_nns);

            
      // if the current forward_it most of the edge is outbound, try to go to next batch
      // test more neighbour to go
      // if (forward_it != directed_indexed_arr[current_node_id].forward_nns.end()) {
      //   int count = 0;
      //   for (auto candidate_id : forward_it->nns_id) {
      //     if (!isDominanceValid(candidate_id, query_interval)) {
      //       continue;
      //     } else {
      //       count++;
      //     }
      //   }
      //   if (count > forward_it->nns_id.size() / 2) {
      //     // check the next batch is valid, if not, try to go to next next batch
      //     if (forward_it + 1 != directed_indexed_arr[current_node_id].forward_nns.end()) {
      //       neighbor_iterators.emplace_back(&(forward_it + 1)->nns_id);
      //     }
      //   }
      // }
      
      for (auto batch_it : neighbor_iterators) {
        unsigned visited_nn_num = 0;
        for (auto candidate_id : *batch_it) {
          if (!isDominanceValid(candidate_id, query_interval)) {
            continue;
          }
          visited_nn_num++;
          if (visited_nn_num > 2 * index_params_->K) {
            break;
          }
          if (visited_array[candidate_id] == visited_array_tag) {
            continue;
          }
          visited_array[candidate_id] = visited_array_tag;

          float dist = fstdistfunc_(query.data(),
                                    data_wrapper->nodes[candidate_id].data(),
                                    dist_func_param_);
          local_search_comparison++;

          if (top_candidates.size() < ef) {
            candidate_set.emplace(-dist, candidate_id);
            top_candidates.emplace(dist, candidate_id);
            lower_bound = top_candidates.top().first;
          } else if (dist < lower_bound) {
            candidate_set.emplace(-dist, candidate_id);
            top_candidates.emplace(dist, candidate_id);
            top_candidates.pop();
            lower_bound = top_candidates.top().first;
          }
        }
      }
    }

    vector<int> res;
    while (top_candidates.size() > search_params->query_K) {
      top_candidates.pop();
    }
    while (!top_candidates.empty()) {
      res.emplace_back(top_candidates.top().second);
      top_candidates.pop();
    }
    search_info->total_comparison += local_search_comparison;
    visited_list_pool_->releaseVisitedList(vl);
    gettimeofday(&tt4, NULL);
    CountTime(tt3, tt4, search_info->internal_search_time);
    return res;
  }

  // a new implementation, different in logic. It would still visit the nodes that avaible in the edge batch, add it to candidate list, but not add it to the top_candidates list.
  vector<int> intervalFilteringSearchOutBound(
      const SearchParams *search_params, SearchInfo *search_info,
      const vector<float> &query,
      const std::pair<float, float> query_interval) override {
    timeval tt3, tt4;
    search_info->total_comparison = 0;
    search_info->internal_search_time = 0;
    search_info->cal_dist_time = 0;
    search_info->fetch_nns_time = 0;

    const auto qxy = TransformQueryInterval(relation_spec_, query_interval);
    const int sq_idx = static_cast<int>(
      std::lower_bound(x_vals_.begin(), x_vals_.end(), qxy.first) -
      x_vals_.begin());
    if (sq_idx >= static_cast<int>(x_vals_.size()) ||
        std::upper_bound(y_vals_.begin(), y_vals_.end(), qxy.second) ==
            y_vals_.begin()) {
      return {};
    }
    VisitedList *vl = visited_list_pool_->getFreeVisitedList();
    vl_type *visited_array = vl->mass;
    vl_type visited_array_tag = vl->curV;
    float lower_bound = std::numeric_limits<float>::max();
    std::priority_queue<pair<float, int>> top_candidates;
    std::priority_queue<pair<float, int>> candidate_set;
    auto ef = search_params->search_ef;

    int local_search_comparison = 0;

    findEntryPoints(query, query_interval, candidate_set, visited_array,
                    visited_array_tag);
    if (ef > 0) {
      auto seeded_candidates = candidate_set;
      // since dist in candidate_set is negative, so we need to negative once more to convert it to positive.
      while (!seeded_candidates.empty()) {
        const auto seed = seeded_candidates.top();
        seeded_candidates.pop();
        const float seed_dist = -seed.first;
        const int seed_id = seed.second;
        if (top_candidates.size() < ef) {
          top_candidates.emplace(seed_dist, seed_id);
        } else if (seed_dist < top_candidates.top().first) {
          top_candidates.emplace(seed_dist, seed_id);
          top_candidates.pop();
        }
      }
      if (!top_candidates.empty()) {
        lower_bound = top_candidates.top().first;
      }
    }
    gettimeofday(&tt3, NULL);

    while (!candidate_set.empty()) {
      std::pair<float, int> current_node_pair = candidate_set.top();
      int current_node_id = current_node_pair.second;
      if (-current_node_pair.first > lower_bound) {
        break;
      }
      candidate_set.pop();

      vector<const vector<int> *> neighbor_iterators;
      auto forward_it = decompressIntForwardPathByRank(
          directed_indexed_arr[current_node_id].forward_nns, sq_idx);
      if (forward_it != directed_indexed_arr[current_node_id].forward_nns.end()) {
        neighbor_iterators.emplace_back(&forward_it->nns_id);
      }
      // Update: update the reverse structure
      neighbor_iterators.emplace_back(
          &directed_indexed_arr[current_node_id].reverse_nns);
      
      for (auto batch_it : neighbor_iterators) {
        unsigned visited_nn_num = 0;
        for (auto candidate_id : *batch_it) {
          // OutBound logic: still add it to the candidate list, but not add it to the top_candidates list.
          // if (!isDominanceValid(candidate_id, query_interval)) {
          //   continue;
          // }
          auto valid_candidate = isDominanceValid(candidate_id, query_interval);

          visited_nn_num++;
          // visiting more than K neighbors, break. for reverse nn. Limit the number of neighbors to visit.
          if (visited_nn_num > 2 * index_params_->K) {
            break;
          }
          if (visited_array[candidate_id] == visited_array_tag) {
            continue;
          }
          visited_array[candidate_id] = visited_array_tag;

          float dist = fstdistfunc_(query.data(),
                                    data_wrapper->nodes[candidate_id].data(),
                                    dist_func_param_);
          local_search_comparison++;

          // use ef to limit the number of neighbors to visit. We would still visit the out bound neighbors, but not add them to the top_candidates list.
          // Due to this cause, our ef_search would still compare with the size of top_candidates or candidate_set?
          // By itself, that does weaken ef's latency role when the filter is selective, because out-of-interval nodes escape the lower_bound prune.
          // Fix it not by changing what ef compares to, but by gating out-of-interval pushes into candidate_set with the same lower_bound rule, and (recommended) adding an explicit visit/expansion budget as a second knob. This cleanly restores the recall–latency tradeoff without conflating result quality with frontier size.
          if (top_candidates.size() < ef) {
            candidate_set.emplace(-dist, candidate_id);
            if (valid_candidate) {
              top_candidates.emplace(dist, candidate_id);
              lower_bound = top_candidates.top().first;
            }
          } else if (dist < lower_bound) {
            candidate_set.emplace(-dist, candidate_id);
            if (valid_candidate) {
              top_candidates.emplace(dist, candidate_id);
              top_candidates.pop();
              lower_bound = top_candidates.top().first;
            }
          }
        }
      }
    }

    vector<int> res;
    while (top_candidates.size() > search_params->query_K) {
      top_candidates.pop();
    }
    while (!top_candidates.empty()) {
      res.emplace_back(top_candidates.top().second);
      top_candidates.pop();
    }
    search_info->total_comparison += local_search_comparison;
    visited_list_pool_->releaseVisitedList(vl);
    gettimeofday(&tt4, NULL);
    CountTime(tt3, tt4, search_info->internal_search_time);
    return res;
  }

  vector<int> rangeFilteringSearchInRange(
      const SearchParams *search_params, SearchInfo *search_info,
      const vector<float> &query,
      const std::pair<int, int> query_bound) override {
    const std::pair<float, float> query_interval(
        static_cast<float>(query_bound.first),
        static_cast<float>(query_bound.second));
    return intervalFilteringSearchInRange(search_params, search_info, query,
                                          query_interval);
  }

  vector<int> rangeFilteringSearchOutBound(
      const SearchParams *search_params, SearchInfo *search_info,
      const vector<float> &query,
      const std::pair<int, int> query_bound) override {
    const std::pair<float, float> query_interval(
        static_cast<float>(query_bound.first),
        static_cast<float>(query_bound.second));
    return intervalFilteringSearchInRange(search_params, search_info, query,
                                          query_interval);
  }

  void printOneBatch(int pos = -1) {
    if (data_wrapper->data_size == 0) {
      return;
    }
    if (pos < 0 || pos >= data_wrapper->data_size) {
      pos = data_wrapper->data_size / 2;
    }
    for (auto &nns : directed_indexed_arr[pos].forward_nns) {
      cout << "Forward batch: " << nns.batch << "(" << nns.start << ","
           << nns.end << ")" << endl;
      print_set(nns.nns_id);
      cout << endl;
    }
    cout << "Reverse batch: " << endl;
    print_set(directed_indexed_arr[pos].reverse_nns);
    cout << endl;
  }

  size_t index_size_bytes() const {
    // Logical in-memory index bytes: segment labels plus filter metadata and
    // derived rank/entry structures. Raw vector payloads and query scratch are
    // intentionally excluded; synchronization-only storage and allocator spare
    // capacity/metadata are not counted.
    size_t sz = index_params_ ? sizeof(*index_params_) : 0;
    sz += VectorStorageBytes(data_wrapper->point_intervals);
    sz += SegmentGraphStorageBytes(directed_indexed_arr);
    sz += VectorStorageBytes(point_x_);
    sz += VectorStorageBytes(point_y_);
    sz += VectorStorageBytes(ids_by_y_);
    sz += VectorStorageBytes(ids_by_x_);
    sz += VectorStorageBytes(x_vals_);
    sz += VectorStorageBytes(y_vals_);
    sz += VectorStorageBytes(x_group_first_rank_by_point_);
    sz += VectorStorageBytes(x_group_last_rank_by_point_);
    sz += VectorStorageBytes(y_rank_by_point_);
    sz += VectorStorageBytes(ep_cold_);
    return sz;
  }

  void countNeighbors() {
    double batch_counter = 0;
    size_t max_reverse_nn = 0;
    index_info->nodes_amount = 0;
    if (!directed_indexed_arr.empty()) {
      for (unsigned j = 0; j < directed_indexed_arr.size(); j++) {
        int temp_size = 0;
        for (auto &nns : directed_indexed_arr[j].forward_nns) {
          temp_size += nns.nns_id.size();
        }
        batch_counter += directed_indexed_arr[j].forward_nns.size();
        index_info->nodes_amount += temp_size;
      }
    }
    index_info->avg_forward_nns =
        index_info->nodes_amount / (float)data_wrapper->data_size;
    if (isLog) {
      cout << "Avg. forward nn #: " << index_info->avg_forward_nns << endl;
      cout << "Avg. forward batch #: "
           << batch_counter / (float)data_wrapper->data_size << endl;
    }

    int reverse_node_amount = 0;
    if (!directed_indexed_arr.empty()) {
      for (unsigned j = 0; j < directed_indexed_arr.size(); j++) {
        reverse_node_amount += directed_indexed_arr[j].reverse_nns.size();
        max_reverse_nn = std::max(max_reverse_nn,
                                  directed_indexed_arr[j].reverse_nns.size());
      }
    }
    index_info->nodes_amount += reverse_node_amount;
    index_info->avg_reverse_nns =
        reverse_node_amount / (float)data_wrapper->data_size;
    if (isLog) {
      cout << "Max. reverse nn #: " << max_reverse_nn << endl;
      cout << "Avg. reverse nn #: " << index_info->avg_reverse_nns << endl;
      cout << "Avg. total nn #: "
           << index_info->nodes_amount / (float)data_wrapper->data_size << endl;
    }
  }

  void save(const string &save_path) {
    std::ofstream output(save_path, std::ios::binary);
    for (auto &segment : directed_indexed_arr) {
      base_hnsw::writeBinaryPOD(output, (int)segment.forward_nns.size());
      base_hnsw::writeBinaryPOD(output, (int)segment.reverse_nns.size());
      for (auto &nn : segment.forward_nns) {
        base_hnsw::writeBinaryPOD(output, nn.batch);
        base_hnsw::writeBinaryPOD(output, nn.start);
        base_hnsw::writeBinaryPOD(output, nn.end);
        base_hnsw::writeBinaryPOD(output, (int)nn.nns_id.size());
        for (auto &nn_id : nn.nns_id) {
          base_hnsw::writeBinaryPOD(output, nn_id);
        }
      }
      for (auto &nn_id : segment.reverse_nns) {
        base_hnsw::writeBinaryPOD(output, nn_id);
      }
    }
  }

  void load(const string &load_path) {
    std::ifstream input(load_path, std::ios::binary);
    if (!input.is_open()) throw std::runtime_error("Cannot open file");
    directed_indexed_arr.clear();
    directed_indexed_arr.resize(data_wrapper->data_size);
    for (size_t i = 0; i < data_wrapper->data_size; i++) {
      int forward_num = 0;
      int reverse_num = 0;
      base_hnsw::readBinaryPOD(input, forward_num);
      base_hnsw::readBinaryPOD(input, reverse_num);

      vector<IntervalOneSegNeighbors> neighbors;
      for (int j = 0; j < forward_num; j++) {
        int batch_num = 0;
        int start_pos = 0;
        int end_pos = 0;
        int nn_size = 0;
        base_hnsw::readBinaryPOD(input, batch_num);
        base_hnsw::readBinaryPOD(input, start_pos);
        base_hnsw::readBinaryPOD(input, end_pos);
        base_hnsw::readBinaryPOD(input, nn_size);
        vector<int> forward_nns;
        for (int k = 0; k < nn_size; k++) {
          int one_nn = 0;
          base_hnsw::readBinaryPOD(input, one_nn);
          forward_nns.emplace_back(one_nn);
        }
        IntervalOneSegNeighbors one_forward_segment(batch_num, start_pos,
                                                    end_pos);
        one_forward_segment.nns_id.swap(forward_nns);
        neighbors.emplace_back(one_forward_segment);
      }

      vector<int> reverse_nns;
      for (int j = 0; j < reverse_num; j++) {
        int one_nn = 0;
        base_hnsw::readBinaryPOD(input, one_nn);
        reverse_nns.emplace_back(one_nn);
      }
      directed_indexed_arr[i].forward_nns.swap(neighbors);
      directed_indexed_arr[i].reverse_nns.swap(reverse_nns);
    }

    prepareColdStartEntries();
    // Use as a correctness/compatibility guard.
    normalizeForwardRankLabelsByTimestampGroup();
    sortReverseNeighborsByDistance();
    countNeighbors();
  }

  ~IndexSegmentGraphIntervalUnified() {
    delete index_info;
    directed_indexed_arr.clear();
    if (visited_list_pool_) delete visited_list_pool_;
  }
};

}  // namespace USG
