/**
 * @file usg_interval_overlap.h
 * @brief Interval Segment Graph index for interval-overlap ANNS (OvANNS).
 *
 * This file implements OvANNS (Interval-Overlap Filtering).
 *   Filter semantics : t_v >= s_q  AND  s_v <= t_q
 *     (a data interval [s_v, t_v] overlaps query interval [s_q, t_q]).
 *   Coordinate mapping (abstract 2-D quadrant-dominance framing):
 *     X_v = t_v  (end time   — inner / X-axis sort key; condition: X_v >= s_q)
 *     Y_v = s_v  (start time — outer / Y-axis sort key; condition: Y_v <= t_q)
 *   Query thresholds (invariant across containment and overlap variants):
 *     threshold_X = s_q  (query start, lower-bounds X_v = t_v)
 *     threshold_Y = t_q  (query end,   upper-bounds Y_v = s_v)
 *   No coordinate remapping is needed at query time; s_q and t_q are used
 *   directly.  The preprocessing swap (X_v = t_v, Y_v = s_v) is the sole
 *   difference from the containment variant.
 *
 * Reference: `usg_interval_contain.h` for the containment variant
 *   (X_v = s_v, Y_v = t_v).  All algorithmic structure — the double-loop
 *   construction, beam search, edge-label assignment, and entry-point
 *   precomputation — is identical; only the sort keys are swapped.
 *
 * NOTE on query canonicalization
 * --------------------------------
 * Before graph traversal the raw query values are snapped to the nearest
 * valid dataset coordinate:
 *   s_q_up   = first value in U_X (unique sorted t_v values) that is >= s_q
 *   t_q_down = last  value in U_Y (unique sorted s_v values) that is <= t_q
 * If either value is undefined the function returns an empty result immediately.
 * This guard is present in this file.  It is NOT present in the containment
 * file (`usg_interval_contain.h`), which relies solely on the
 * implicit X-axis snap performed by the lower_bound call inside
 * decompressIntForwardPath.  Consider adding the explicit Y-axis early-exit
 * to that file as well.
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <ctime>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <vector>

#include "base_hnsw/hnswalg.h"
#include "base_hnsw/hnswlib.h"
#include "data_wrapper.h"
#include "index_base.h"
#include "utils.h"

using namespace base_hnsw;

namespace USG {

// ---------------------------------------------------------------------------
// Shared neighbor-list structures (identical to those in
// usg_interval_contain.h).  The macro guard allows both headers to
// be included in the same translation unit without duplicate-definition errors.
// ---------------------------------------------------------------------------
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

#endif  // USG_INTERVAL_STRUCTS_DEFINED

// ---------------------------------------------------------------------------
// HNSW subclass — wraps mutuallyConnectNewElementLevel0 with the segment-graph
// side-structure update.  Structurally identical to the containment variant;
// only the class name differs so that both can coexist in one binary.
// ---------------------------------------------------------------------------
template <typename dist_t>
class SegmentGraphIntervalOverlapHNSW : public HierarchicalNSW<float> {
 public:
  SegmentGraphIntervalOverlapHNSW(const BaseIndex::IndexParams &index_params,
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
  // start_group_* map each point to its rank-group in the t_v-sorted (inner) order.
  // For OvANNS the inner sort key is t_v, so groups are by equal t_v values.
  const vector<int> *start_group_first_rank_by_point = nullptr;
  const vector<int> *start_group_last_rank_by_point = nullptr;
  const vector<int> *ids_by_t = nullptr;
  const DataWrapper *data_wrapper_for_forward_distance = nullptr;
  // Build-only cache aligned with segment_graph[external_id].forward_nns.
  // It is consumed by processReverseNeighbors() and is not saved in the index.
  std::vector<std::vector<float>> *forward_neighbor_distances = nullptr;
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
      _mm_prefetch((char *)(visited_array + *(data + 1)), _MM_HINT_T0);
      _mm_prefetch((char *)(visited_array + *(data + 1) + 64), _MM_HINT_T0);
      _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
      _mm_prefetch(getDataByInternalId(*(datal + 1)), _MM_HINT_T0);
#endif

      for (size_t j = 0; j < size; j++) {
        tableint candidate_id = *(datal + j);
#ifdef USE_SSE
        _mm_prefetch((char *)(visited_array + *(datal + j + 1)), _MM_HINT_T0);
        _mm_prefetch(getDataByInternalId(*(datal + j + 1)), _MM_HINT_T0);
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
    if (repair_degree == 0 || external_id <= 0) {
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
    if (max_candidates == 0 || external_id < 0 || ids_by_t == nullptr ||
        start_group_last_rank_by_point == nullptr || ids_by_t->empty() ||
        start_group_last_rank_by_point->empty()) {
      return candidates;
    }

    candidates.reserve(max_candidates);
    for (int rank = static_cast<int>(ids_by_t->size()) - 1; rank >= 0; --rank) {
      const int candidate_ext = ids_by_t->at(rank);
      if (candidate_ext < 0 || candidate_ext >=
                                   static_cast<int>(
                                       start_group_last_rank_by_point->size())) {
        continue;
      }

      const int candidate_last_rank =
          start_group_last_rank_by_point->at(candidate_ext);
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
    // For OvANNS, start_group_* is built on t_v ranks (inner axis).
    const int external_t_rank_first =
        (start_group_first_rank_by_point && external_id >= 0 &&
         external_id < static_cast<int>(start_group_first_rank_by_point->size()))
            ? start_group_first_rank_by_point->at(external_id)
            : external_id;
    const int external_t_rank_last =
        (start_group_last_rank_by_point && external_id >= 0 &&
         external_id < static_cast<int>(start_group_last_rank_by_point->size()))
            ? start_group_last_rank_by_point->at(external_id)
            : external_t_rank_first;
    tableint next_closest_entry_point = 0;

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

      // reverse top_candidates, from closest to farthest
      std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
      while (top_candidates.size() > 0) {
        queue_closest.emplace(-top_candidates.top().first,
                              top_candidates.top().second);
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
      // Stores accepted candidate t-ranks; populated only for MID_POS to
      // compute the median leap boundary at flush.
      std::vector<int> return_rank_list;

      // Buffer candidates store neighbors (t-rank, (dist_t, internal_id))
      vector<pair<int, pair<dist_t, tableint>>> buffer_candidates;

      while (queue_closest.size()) {
        // If return list size meets M or current window exceeds ef_construction,
        // end this batch and enter the new batch
        if (return_list.size() >= Mcurmax ||
            iter_counter >= ef_basic_construction_) {
          // reset batch, add current batch;
          // no breaking because recursively visiting the candidates.

          if (batch_counter == 0 && !return_list.empty()) {
            // The first batch, also used for original HNSW constructing
            next_closest_entry_point = return_list.front().second;
            for (std::pair<dist_t, tableint> curent_pair : return_list) {
              selectedNeighbors.emplace_back(curent_pair.second);
            }
          }

          // Compute leap boundary i' for this batch based on strategy.
          // All three leap rules operate on each accepted candidate's
          // GROUP-LAST rank (the last rank sharing the same t_v value).
          // Using group-first here would let batch_end fall inside a tied
          // t_v group, which breaks overlap semantics: queries at sq_idx
          // in (group_first, group_last] are identical to sq_idx =
          // group_first, but a batch ending at group_first would force
          // them into the next batch and return the wrong neighbor set.
          //   MAX_POS: i' = max(group_last) — widest coverage, fewest batches.
          //   MIN_POS: i' = min(group_last) — narrowest coverage, most batches.
          //   MID_POS: i' = median(group_last) — middle ground.
          const int batch_end = computeSegmentBatchEnd(
              leap_type, start_rank_left_most, batch_min_rank,
              return_rank_list, last_batch_left_most, !return_list.empty());

          for (pair<int, pair<dist_t, tableint>> curent_buffer :
               buffer_candidates) {
            // Re-queue only if the candidate lies beyond the current batch end.
            if (curent_buffer.first > batch_end) {
              queue_closest.emplace(curent_buffer.second);
            }
          }

          // current segment: [last i' + 1, current i']
          IntervalOneSegNeighbors one_segment(
              batch_counter, last_batch_left_most + 1, batch_end);
          // The persistent forward segment keeps IDs only; distances are cached
          // temporarily for reverse-neighbor ordering.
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
        const int current_t_rank_first =
            (start_group_first_rank_by_point && curent_external_id >= 0 &&
             curent_external_id <
                 static_cast<int>(start_group_first_rank_by_point->size()))
                ? start_group_first_rank_by_point->at(curent_external_id)
                : curent_external_id;
        // Group-last rank of the same tied-t_v group. Used for leap-
        // boundary tracking so a batch never ends inside a group.
        const int current_t_rank_last =
            (start_group_last_rank_by_point && curent_external_id >= 0 &&
             curent_external_id <
                 static_cast<int>(start_group_last_rank_by_point->size()))
                ? start_group_last_rank_by_point->at(curent_external_id)
                : current_t_rank_first;
        if (current_t_rank_first <= last_batch_left_most) {  // check use <= or <. But the buffer_candidate handling expected to filter the candiidate already/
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
          // batch_end never splits a tied-t_v group (see comment near
          // batch_end computation above).
          if (current_t_rank_last > start_rank_left_most) {
            start_rank_left_most = current_t_rank_last;
          }
          // Track min group-last rank (MIN_POS / MID_POS) and collect
          // group-last ranks for MID_POS median computation.
          if (leap_type == BaseIndex::IndexParams::MIN_POS ||
              leap_type == BaseIndex::IndexParams::MID_POS) {
            if (current_t_rank_last < batch_min_rank) {
              batch_min_rank = current_t_rank_last;
            }
            if (leap_type == BaseIndex::IndexParams::MID_POS) {
              return_rank_list.emplace_back(current_t_rank_last);
            }
          }
        }
        // Buffer check runs for ALL candidates (good and bad alike).
        // buf_threshold is a GROUP-LAST rank (see leap tracking above);
        // current_t_rank_first is the candidate's GROUP-FIRST rank. The
        // test `group_first > group_last_threshold` is true iff the
        // candidate lives in a strictly later t_v group than everything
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
            // buf_threshold = batch_min_rank;
            // since the previous point may not good in some error case. To prevent the error case.
            buf_threshold = (batch_min_rank != std::numeric_limits<int>::max())
                            ? batch_min_rank
                            : (last_batch_left_most + 1);
          } else {
            buf_threshold = start_rank_left_most;  // MAX_POS
          }
          if (current_t_rank_first > buf_threshold) {
            buffer_candidates.emplace_back(
                make_pair(current_t_rank_first, curent_pair));
          }
        }
      }

      if (batch_counter == 0 && !return_list.empty()) {
        // The first batch, also used for original HNSW constructing
        next_closest_entry_point = return_list.front().second;
        for (std::pair<dist_t, tableint> curent_pair : return_list) {
          selectedNeighbors.emplace_back(curent_pair.second);
        }
      }
      if (!return_list.empty()) {
        const int batch_end = computeSegmentBatchEnd(
            leap_type, start_rank_left_most, batch_min_rank, return_rank_list,
            last_batch_left_most, !return_list.empty());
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
      const int repair_end = external_t_rank_last;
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

// ---------------------------------------------------------------------------
// Main index class
// ---------------------------------------------------------------------------
class IndexSegmentGraphIntervalOverlap : public BaseIndex {
 public:
  vector<IntervalDirectedNeighbors> directed_indexed_arr;

  IndexSegmentGraphIntervalOverlap(base_hnsw::SpaceInterface<float> *s,
                                   const DataWrapper *data)
      : BaseIndex(data) {
    space_ = s;
    fstdistfunc_ = s->get_dist_func();
    dist_func_param_ = s->get_dist_func_param();
    index_info = new IndexInfo();
    index_info->index_version_type = "IndexSegmentGraphIntervalOverlap";
  }

  base_hnsw::SpaceInterface<float> *space_;
  base_hnsw::DISTFUNC<float> fstdistfunc_;
  void *dist_func_param_;

  VisitedListPool *visited_list_pool_ = nullptr;
  IndexInfo *index_info;
  const BaseIndex::IndexParams *index_params_ = nullptr;

  // OvANNS coordinate mapping:
  //   X_v = t_v  (end time)   — inner sort key; condition: t_v >= s_q
  //   Y_v = s_v  (start time) — outer sort key; condition: s_v <= t_q
  //
  // ids_by_t_[i] : point id at rank i in t_v-ascending (inner) order
  // ids_by_s_[i] : point id at rank i in s_v-ascending (outer) order
  // t_vals_[i]   : t_v value of ids_by_t_[i]  (U_X — unique inner-axis values)
  // s_vals_[i]   : s_v value of ids_by_s_[i]  (U_Y — unique outer-axis values)
  vector<int> ids_by_t_;   // sorted by t_v ascending (inner order for OvANNS)
  vector<int> ids_by_s_;   // sorted by s_v ascending (outer order for OvANNS)
  vector<float> t_vals_;   // t_v values parallel to ids_by_t_
  vector<float> s_vals_;   // s_v values parallel to ids_by_s_

  // Inner-axis (t_v) rank groups: points with equal t_v share a group.
  // Used by mutuallyConnectNewElementLevel0 for batch-boundary tracking.
  vector<int> start_group_first_rank_by_point_;
  vector<int> start_group_last_rank_by_point_;

  // ep_cold_[i]: the point in suffix i..n-1 of ids_by_t_ (t_v-sorted order)
  // that minimises s_v.  Used to seed the cold-start entry point.
  vector<int> ep_cold_;

  // Overlap filter: t_v >= s_q  AND  s_v <= t_q
  inline bool isIntervalOverlap(
      int candidate_id,
      const std::pair<float, float> &query_interval) const {
    const auto &pt = data_wrapper->point_intervals[candidate_id];
    // pt.second = t_v >= s_q  (X condition)
    // pt.first  = s_v <= t_q  (Y condition)
    return pt.second >= query_interval.first &&
           pt.first  <= query_interval.second;
  }

  // -------------------------------------------------------------------------
  // prepareColdStartEntries
  //
  // Builds all auxiliary structures needed for query-time entry-point
  // selection and forward-path decompression.
  //
  // For OvANNS (relative to the containment variant):
  //   - ids_by_t_ is sorted by t_v  (inner sort; was ids_by_s_ sorted by s_v in containment)
  //   - ids_by_s_ is sorted by s_v  (outer sort; was ids_by_t_ sorted by t_v in containment)
  //   - t_vals_ stores t_v values   (inner-axis values; was s_vals_ with s_v in containment)
  //   - s_vals_ stores s_v values   (outer-axis values; new, used for canonicalization)
  //   - start_group_* groups by t_v (was: grouped by s_v in containment)
  //   - ep_cold_ suffix-argmin key is s_v  (was: t_v in containment)
  // -------------------------------------------------------------------------
  void prepareColdStartEntries() {
    const int n = data_wrapper->data_size;
    ids_by_t_.resize(n);
    ids_by_s_.resize(n);
    std::iota(ids_by_t_.begin(), ids_by_t_.end(), 0);
    std::iota(ids_by_s_.begin(), ids_by_s_.end(), 0);

    // Inner order: sort by t_v ascending (end time — inner sort key for OvANNS)
    std::sort(ids_by_t_.begin(), ids_by_t_.end(), [&](int a, int b) {
      const auto &ia = data_wrapper->point_intervals[a];
      const auto &ib = data_wrapper->point_intervals[b];
      if (ia.second != ib.second) return ia.second < ib.second;  // t_v asc
      if (ia.first  != ib.first)  return ia.first  < ib.first;   // s_v tiebreak
      return a < b;
    });

    // Outer order: sort by s_v ascending (start time — outer sort key for OvANNS)
    std::sort(ids_by_s_.begin(), ids_by_s_.end(), [&](int a, int b) {
      const auto &ia = data_wrapper->point_intervals[a];
      const auto &ib = data_wrapper->point_intervals[b];
      if (ia.first  != ib.first)  return ia.first  < ib.first;   // s_v asc
      if (ia.second != ib.second) return ia.second < ib.second;  // t_v tiebreak
      return a < b;
    });

    // t_vals_[i] = t_v of the point at inner-rank i  (U_X for OvANNS)
    t_vals_.resize(n);
    for (int i = 0; i < n; ++i) {
      t_vals_[i] = data_wrapper->point_intervals[ids_by_t_[i]].second;
    }

    // s_vals_[i] = s_v of the point at outer-rank i  (U_Y for OvANNS)
    s_vals_.resize(n);
    for (int i = 0; i < n; ++i) {
      s_vals_[i] = data_wrapper->point_intervals[ids_by_s_[i]].first;
    }

    // Build inner-axis (t_v) rank groups (grouped by equal t_v value).
    // start_group_first_rank_by_point_[pid] = first rank in ids_by_t_ that
    // shares the same t_v as pid.
    start_group_first_rank_by_point_.assign(n, -1);
    start_group_last_rank_by_point_.assign(n, -1);
    int group_begin = 0;
    while (group_begin < n) {
      int group_end = group_begin;
      while (group_end + 1 < n &&
             t_vals_[group_end + 1] == t_vals_[group_begin]) {
        group_end++;
      }
      for (int r = group_begin; r <= group_end; ++r) {
        const int pid = ids_by_t_[r];
        start_group_first_rank_by_point_[pid] = group_begin;
        start_group_last_rank_by_point_[pid]  = group_end;
      }
      group_begin = group_end + 1;
    }

    if (n == 0) {
      return;
    }

    // ep_cold_[i]: the point in suffix i..n-1 of ids_by_t_ (t_v-sorted)
    // with minimum s_v.  This serves as the cold-start entry point for
    // queries whose threshold falls at inner-rank >= i.
    ep_cold_.assign(n, -1);
    ep_cold_[n - 1] = ids_by_t_[n - 1];
    for (int i = n - 2; i >= 0; --i) {
      const int cur       = ids_by_t_[i];
      const int best_next = ep_cold_[i + 1];
      // Choose the point with smaller s_v — it is "easiest" to reach
      // from a cold start because it satisfies s_v <= t_q most broadly.
      const float cur_s  = data_wrapper->point_intervals[cur].first;
      const float next_s = data_wrapper->point_intervals[best_next].first;
      ep_cold_[i] = (cur_s <= next_s) ? cur : best_next;
    }
  }

  // -------------------------------------------------------------------------
  // decompressIntForwardPath
  //
  // Finds the first forward-neighbor batch that is active for the query.
  // Edge labels store (start, end) as indices into the inner-sorted array
  // (ids_by_t_, keyed by t_v for OvANNS).  A batch is active when the
  // query's inner-rank (lower_bound of s_q in t_vals_) falls at or before
  // the batch's end rank.
  //
  // query_interval.first = s_q  (threshold for t_v:  t_v >= s_q)
  // -------------------------------------------------------------------------
  // stale and using decompressIntForwardPathByRank instead
  // vector<IntervalOneSegNeighbors>::const_iterator decompressIntForwardPath(
  //     const vector<IntervalOneSegNeighbors> &forward_nns,
  //     const std::pair<float, float> &query_interval) const {
  //   // sq_idx: first inner-rank with t_vals_[sq_idx] >= s_q
  //   // i.e., first t_v value satisfying the overlap condition t_v >= s_q
  //   const int sq_idx =
  //       std::lower_bound(t_vals_.begin(), t_vals_.end(), query_interval.first) -
  //       t_vals_.begin();
  //   if (sq_idx >= static_cast<int>(t_vals_.size())) {
  //     // s_q exceeds all t_v values — no overlap possible
  //     return forward_nns.end();
  //   }
  //   auto forward_batch_it = forward_nns.begin();
  //   // Skip batches that end before the query rank.
  //   while (forward_batch_it != forward_nns.end() &&
  //          forward_batch_it->end < sq_idx) {
  //     forward_batch_it++;
  //   }
  //   if (forward_batch_it == forward_nns.end() ||
  //       forward_batch_it->start > sq_idx) {
  //     return forward_batch_it;
  //   }

  //   auto next_batch_it = forward_batch_it;
  //   next_batch_it++;
  //   // Prefer the latest covering batch whose start is still <= sq_idx.
  //   while (next_batch_it != forward_nns.end() && next_batch_it->start <= sq_idx) {
  //     // if (sq_idx <= next_batch_it->end) {
  //     forward_batch_it = next_batch_it;
  //     // }
  //     next_batch_it++;
  //   }
  //   return forward_batch_it;
  // }

  // Fast path used in search: sq_idx is computed once per query.
  vector<IntervalOneSegNeighbors>::const_iterator decompressIntForwardPathByRank(
      const vector<IntervalOneSegNeighbors> &forward_nns,
      int sq_idx) const {
    if (sq_idx < 0 || sq_idx >= static_cast<int>(t_vals_.size())) {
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

  // -------------------------------------------------------------------------
  // normalizeForwardRankLabelsByTimestampGroup
  //
  // Snaps each segment's (start, end) rank labels to the boundaries of the
  // inner-axis (t_v) coordinate group that contains them.  For OvANNS the
  // inner axis is t_v, so t_vals_ is used (vs. s_vals_ in containment).
  // Used as a correctness/compatibility guard after construction or load.
  // -------------------------------------------------------------------------
  void normalizeForwardRankLabelsByTimestampGroup() {
    if (t_vals_.empty()) {
      return;
    }
    const int n = static_cast<int>(t_vals_.size());
    for (auto &node : directed_indexed_arr) {
      for (auto &seg : node.forward_nns) {
        if (seg.start < 0 || seg.end < 0) {
          continue;
        }
        int start_rank = std::max(0, std::min(seg.start, n - 1));
        int end_rank   = std::max(0, std::min(seg.end,   n - 1));
        const float start_ts = t_vals_[start_rank];
        const float end_ts   = t_vals_[end_rank];
        start_rank =
            std::lower_bound(t_vals_.begin(), t_vals_.end(), start_ts) -
            t_vals_.begin();
        end_rank =
            std::upper_bound(t_vals_.begin(), t_vals_.end(), end_ts) -
                t_vals_.begin() -
            1;
        if (start_rank > end_rank) {
          std::swap(start_rank, end_rank);
        }
        seg.start = start_rank;
        seg.end   = end_rank;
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

  void processReverseNeighbors(SegmentGraphIntervalOverlapHNSW<float> &hnsw) {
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

  // -------------------------------------------------------------------------
  // findEntryPoints
  //
  // Seeds the beam search with 1–3 valid overlap candidates.
  //
  // For OvANNS:
  //   - idx = first inner-rank with t_vals_[idx] = t_v >= s_q
  //   - ep_cold_[idx] has minimum s_v in that suffix — checked against
  //     the outer threshold: s_v <= t_q
  //   - Fallback scan walks ids_by_t_ from idx, checking isIntervalOverlap.
  // -------------------------------------------------------------------------
  void findEntryPoints(const vector<float> &query,
                       const std::pair<float, float> &query_interval,
                       const int sq_idx,
                       std::priority_queue<pair<float, int>> &candidate_set,
                       vl_type *visited_array,
                       vl_type visited_array_tag) {
    const int n = data_wrapper->data_size;
    if (n == 0 || ids_by_t_.empty() || ep_cold_.empty()) {
      return;
    }
    if (sq_idx < 0 || sq_idx >= n) {
      return;
    }

    const float tq = query_interval.second;  // t_q: upper bound on s_v
    const float *query_data = query.data();

    // sq_idx is the first inner-rank where t_v >= s_q.
    const int idx = sq_idx;
    int added = 0;

    // 1) Primary seed: ep_cold_[idx] minimises s_v in suffix idx..n-1.
    //    Valid if s_v <= t_q (outer condition satisfied).
    if (idx < n) {
      const int ep = ep_cold_[idx];
      // ep_cold_ is -1 only when n == 0, guarded above; check just in case.
      if (ep >= 0 &&
          data_wrapper->point_intervals[ep].first <= tq &&   // s_v <= t_q
          visited_array[ep] != visited_array_tag &&
          isIntervalOverlap(ep, query_interval)) {
        const float dist =
            fstdistfunc_(query_data, data_wrapper->nodes[ep].data(),
                         dist_func_param_);
        candidate_set.emplace(-dist, ep);
        visited_array[ep] = visited_array_tag;
        added = 1;
      }
    }

    // 2) Add up to two more seeds by scanning ids_by_t_ from idx onward.
    //    ids_by_t_ is sorted by t_v, so all walks have t_v >= t_vals_[idx] >= s_q.
    for (int walk = idx; walk < n && added < 3; ++walk) {
      const int point = ids_by_t_[walk];
      if (visited_array[point] == visited_array_tag) {
        continue;
      }
      if (!isIntervalOverlap(point, query_interval)) {
        // t_v condition is already satisfied (walk >= idx); the only way
        // isIntervalOverlap can fail here is s_v > t_q.  Keep scanning
        // because later points (larger t_v) may still have small s_v.
        continue;
      }
      const float dist =
          fstdistfunc_(query_data, data_wrapper->nodes[point].data(),
                       dist_func_param_);
      candidate_set.emplace(-dist, point);
      visited_array[point] = visited_array_tag;
      added++;
    }
  }

  // -------------------------------------------------------------------------
  // buildIndex
  // -------------------------------------------------------------------------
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

    SegmentGraphIntervalOverlapHNSW<float> hnsw(
        *index_params, space_, 2 * data_wrapper->data_size,
        data_wrapper->dataset, index_params->K, index_params->ef_construction,
        index_params->random_seed);

    directed_indexed_arr.clear();
    directed_indexed_arr.resize(data_wrapper->data_size);
    std::vector<std::vector<float>> forward_neighbor_distances;
    forward_neighbor_distances.resize(data_wrapper->data_size);
    hnsw.segment_graph = &directed_indexed_arr;
    // Inner-axis (t_v) rank groups for OvANNS
    hnsw.start_group_first_rank_by_point = &start_group_first_rank_by_point_;
    hnsw.start_group_last_rank_by_point  = &start_group_last_rank_by_point_;
    hnsw.ids_by_t = &ids_by_t_;
    hnsw.data_wrapper_for_forward_distance = data_wrapper;
    hnsw.forward_neighbor_distances = &forward_neighbor_distances;
    {
      std::vector<std::atomic<int>> fresh(data_wrapper->data_size);
      for (auto &slot : fresh) slot.store(-1, std::memory_order_relaxed);
      hnsw.external_to_internal_alt.swap(fresh);
    }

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
    // Historical deterministic insertion path, kept as a reference for the
    // cold-start invariant.
    // for (size_t j = 0; j < ids_by_s_.size(); ++j) {
    //   const int point_id = ids_by_s_[j];
    //   hnsw.addPoint(data_wrapper->nodes.at(point_id).data(), point_id);
    // }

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

  // -------------------------------------------------------------------------
  // intervalFilteringSearchInRange
  //
  // Beam search with overlap filter: t_v >= s_q  AND  s_v <= t_q.
  //
  // Step 0 — Query canonicalization (early-exit guards):
  //   s_q_up   = first t_v in t_vals_ >= s_q  (inner lower-bound snap)
  //   t_q_down = last  s_v in s_vals_ <= t_q  (outer upper-bound snap)
  //   If either is undefined, no data point can satisfy both conditions.
  //
  // Step 1 — Seed the candidate set via findEntryPoints.
  // Step 2 — Greedy beam search expanding along active forward/reverse edges.
  //   An edge (forward batch) is active when decompressIntForwardPath returns
  //   a valid iterator (sq_idx <= batch.end, where sq_idx is the inner-rank of s_q).
  //   Each neighbour is post-filtered by isIntervalOverlap before admission.
  // -------------------------------------------------------------------------
  vector<int> intervalFilteringSearchInRange(
      const SearchParams *search_params, SearchInfo *search_info,
      const vector<float> &query,
      const std::pair<float, float> query_interval) override {
    timeval tt3, tt4;
    const float sq = query_interval.first;
    const float tq = query_interval.second;
    const float *query_data = query.data();
    const int sq_idx = static_cast<int>(
        std::lower_bound(t_vals_.begin(), t_vals_.end(), sq) - t_vals_.begin());

    // --- Query canonicalization ---
    // Redundant for correctness and latency. findEntryPoints reuses sq_idx and
    // handles the out-of-range case without recomputing this lower_bound.
    // Inner axis (t_v): snap s_q up to the nearest t_v value >= s_q.
    // If s_q exceeds all t_v values, no data interval can satisfy t_v >= s_q.
    // {
    //   auto t_it = std::lower_bound(t_vals_.begin(), t_vals_.end(),
    //                                query_interval.first);
    //   if (t_it == t_vals_.end()) {
    //     return {};
    //   }
    // }


    // Outer axis (s_v): snap t_q down to the nearest s_v value <= t_q.
    // If t_q is below all s_v values, no data interval can satisfy s_v <= t_q.
    {
      auto s_it = std::upper_bound(s_vals_.begin(), s_vals_.end(),
                                   tq);
      if (s_it == s_vals_.begin()) {
        return {};
      }
    }

    VisitedList *vl = visited_list_pool_->getFreeVisitedList();
    vl_type *visited_array = vl->mass;
    vl_type visited_array_tag = vl->curV;
    float lower_bound = std::numeric_limits<float>::max();
    std::priority_queue<pair<float, int>> top_candidates;
    std::priority_queue<pair<float, int>> candidate_set;
    auto ef = search_params->search_ef;

    search_info->total_comparison = 0;
    search_info->internal_search_time = 0;
    search_info->cal_dist_time = 0;
    search_info->fetch_nns_time = 0;
    int local_search_comparison = 0;

    // Seed the beam with valid overlap candidates
    findEntryPoints(query, query_interval, sq_idx, candidate_set, visited_array,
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
    // gettimeofday(&tt3, NULL);

    while (!candidate_set.empty()) {
      std::pair<float, int> current_node_pair = candidate_set.top();
      int current_node_id = current_node_pair.second;
      if (-current_node_pair.first > lower_bound) {
        break;
      }
      candidate_set.pop();

      // Forward edges: active batch selected by inner-rank of s_q in t_vals_.
      auto forward_it = decompressIntForwardPathByRank(
          directed_indexed_arr[current_node_id].forward_nns, sq_idx);
      if (forward_it != directed_indexed_arr[current_node_id].forward_nns.end()) {
        unsigned visited_nn_num = 0;
        for (int candidate_id : forward_it->nns_id) {
          const auto &pt = data_wrapper->point_intervals[candidate_id];
          if (pt.second < sq || pt.first > tq) {
            // We can try to add extension. To let the point is explorable (candidate list) but not able as top_candidates list
            // To let the candidate more and reduce problem of graph disconnect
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

          float dist = fstdistfunc_(query_data,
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

      // Reverse edges are always traversed.
      {
        unsigned visited_nn_num = 0;
        for (int candidate_id : directed_indexed_arr[current_node_id].reverse_nns) {
          const auto &pt = data_wrapper->point_intervals[candidate_id];
          if (pt.second < sq || pt.first > tq) {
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

          float dist = fstdistfunc_(query_data,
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
    // gettimeofday(&tt4, NULL);
    // CountTime(tt3, tt4, search_info->internal_search_time);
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
    sz += VectorStorageBytes(ids_by_t_);
    sz += VectorStorageBytes(ids_by_s_);
    sz += VectorStorageBytes(t_vals_);
    // ids_by_s_ is mainly used to construct s_vals_, and not in use for search
    sz += VectorStorageBytes(s_vals_);
    sz += VectorStorageBytes(start_group_first_rank_by_point_);
    sz += VectorStorageBytes(start_group_last_rank_by_point_);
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
        int end_pos   = 0;
        int nn_size   = 0;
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
    // normalizeForwardRankLabelsByTimestampGroup();
    sortReverseNeighborsByDistance();
    countNeighbors();
  }

  ~IndexSegmentGraphIntervalOverlap() {
    delete index_info;
    directed_indexed_arr.clear();
    if (visited_list_pool_) delete visited_list_pool_;
  }
};

}  // namespace USG
