#include <cassert>
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

using std::vector;

#include "usg_interval_unified.h"

namespace {

std::vector<int> ValidIds(
    USG::IntervalRelation relation,
    const std::vector<std::pair<float, float>> &intervals,
    const std::pair<float, float> &query) {
  const auto spec = USG::GetIntervalRelationSpec(relation);
  std::vector<int> out;
  for (int i = 0; i < static_cast<int>(intervals.size()); ++i) {
    if (USG::SatisfiesTransformedDominance(spec, intervals[i], query)) {
      out.emplace_back(i);
    }
  }
  return out;
}

std::vector<int> CanonicalValidIds(
    USG::IntervalRelation relation,
    const std::vector<std::pair<float, float>> &intervals,
    const std::pair<float, float> &query) {
  const auto spec = USG::GetIntervalRelationSpec(relation);
  vector<float> xs;
  vector<float> ys;
  xs.reserve(intervals.size());
  ys.reserve(intervals.size());
  for (const auto &interval : intervals) {
    const auto xy = USG::TransformDataInterval(spec, interval);
    xs.emplace_back(xy.first);
    ys.emplace_back(xy.second);
  }
  std::sort(xs.begin(), xs.end());
  xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
  std::sort(ys.begin(), ys.end());
  ys.erase(std::unique(ys.begin(), ys.end()), ys.end());

  const auto qxy = USG::TransformQueryInterval(spec, query);
  const auto x_it = std::lower_bound(xs.begin(), xs.end(), qxy.first);
  const auto y_it = std::upper_bound(ys.begin(), ys.end(), qxy.second);
  if (x_it == xs.end() || y_it == ys.begin()) {
    return {};
  }
  const float canonical_x = *x_it;
  const float canonical_y = *(y_it - 1);

  vector<int> out;
  for (int i = 0; i < static_cast<int>(intervals.size()); ++i) {
    const auto xy = USG::TransformDataInterval(spec, intervals[i]);
    if (xy.first >= canonical_x && xy.second <= canonical_y) {
      out.emplace_back(i);
    }
  }
  return out;
}

void AssertCanonicalEquivalence(
    USG::IntervalRelation relation,
    const std::vector<std::pair<float, float>> &intervals,
    const std::vector<std::pair<float, float>> &queries) {
  for (const auto &query : queries) {
    assert(ValidIds(relation, intervals, query) ==
           CanonicalValidIds(relation, intervals, query));
  }
}

double BruteSelectivity(
    USG::IntervalRelation relation,
    const std::vector<std::pair<float, float>> &intervals,
    const std::pair<float, float> &query) {
  return static_cast<double>(ValidIds(relation, intervals, query).size()) /
         static_cast<double>(intervals.size());
}

void AssertReverseNeighborsDistanceSorted(
    const USG::IndexSegmentGraphIntervalUnified &index,
    const DataWrapper &data_wrapper) {
  for (size_t node_id = 0; node_id < index.directed_indexed_arr.size();
       ++node_id) {
    const auto &reverse_nns = index.directed_indexed_arr[node_id].reverse_nns;
    bool has_previous = false;
    float previous_dist = 0.0f;
    int previous_id = -1;
    const float *node_data = data_wrapper.nodes[node_id].data();

    for (const int candidate_id : reverse_nns) {
      assert(candidate_id >= 0 &&
             candidate_id < static_cast<int>(data_wrapper.nodes.size()));
      const float dist = index.fstdistfunc_(
          node_data, data_wrapper.nodes[candidate_id].data(),
          index.dist_func_param_);
      if (has_previous) {
        assert(previous_dist <= dist);
        if (previous_dist == dist) {
          assert(previous_id <= candidate_id);
        }
      }
      has_previous = true;
      previous_dist = dist;
      previous_id = candidate_id;
    }
  }
}

void AssertIndexReturnsOnlyValid(
    USG::IntervalRelation relation,
    const std::vector<std::pair<float, float>> &intervals,
    const std::pair<float, float> &query_interval,
    const std::pair<float, float> &empty_by_x,
    const std::pair<float, float> &empty_by_y) {
  DataWrapper data_wrapper(1, 1, "unit", static_cast<int>(intervals.size()));
  data_wrapper.nodes = {{0.0f, 0.0f}, {1.0f, 0.0f}, {2.0f, 0.0f},
                        {3.0f, 0.0f}};
  data_wrapper.point_intervals = intervals;
  data_wrapper.data_dim = 2;

  base_hnsw::L2Space space(2);
  BaseIndex::IndexParams index_params(2, 16, 16, 16);
  index_params.recursion_type = BaseIndex::IndexParams::MAX_POS;
  USG::IndexSegmentGraphIntervalUnified index(&space, &data_wrapper,
                                               relation);
  index.isLog = false;
  index.buildIndex(&index_params);
  AssertReverseNeighborsDistanceSorted(index, data_wrapper);

  BaseIndex::SearchParams search_params;
  search_params.query_K = 1;
  search_params.search_ef = 4;
  BaseIndex::SearchInfo search_info(&data_wrapper, &index_params, "unit",
                                    "unit");
  const vector<float> query = {0.0f, 0.0f};
  const auto result = index.intervalFilteringSearchInRange(
      &search_params, &search_info, query, query_interval);
  assert(!result.empty());
  const auto spec = USG::GetIntervalRelationSpec(relation);
  for (const int id : result) {
    assert(id >= 0 && id < static_cast<int>(intervals.size()));
    assert(USG::SatisfiesTransformedDominance(
        spec, data_wrapper.point_intervals[id], query_interval));
  }

  assert(index.intervalFilteringSearchInRange(&search_params, &search_info,
                                              query, empty_by_x)
             .empty());
  assert(index.intervalFilteringSearchInRange(&search_params, &search_info,
                                              query, empty_by_y)
             .empty());
}

}  // namespace

int main() {
  const std::vector<std::pair<float, float>> intervals = {
      {1.0f, 5.0f}, {3.0f, 7.0f}, {6.0f, 9.0f}, {8.0f, 12.0f}};

  assert(USG::ParseIntervalRelation("contain") ==
         USG::IntervalRelation::CONTAINMENT);
  assert(USG::ParseIntervalRelation("data_contains_query") ==
         USG::IntervalRelation::QUERY_WITHIN_DATA);
  assert(USG::ParseIntervalRelation("before") ==
         USG::IntervalRelation::BOTH_BEFORE);
  assert(USG::ParseIntervalRelation("after") ==
         USG::IntervalRelation::BOTH_AFTER);

  const auto query_within_spec =
      USG::GetIntervalRelationSpec(USG::IntervalRelation::QUERY_WITHIN_DATA);
  assert(USG::TransformDataInterval(query_within_spec, {4.0f, 7.0f}) ==
         (std::pair<float, float>{7.0f, 4.0f}));
  assert(USG::TransformQueryInterval(query_within_spec, {4.0f, 7.0f}) ==
         (std::pair<float, float>{7.0f, 4.0f}));

  assert((ValidIds(USG::IntervalRelation::CONTAINMENT, intervals,
                   {2.0f, 10.0f}) == std::vector<int>{1, 2}));
  assert((ValidIds(USG::IntervalRelation::OVERLAP, intervals,
                   {4.0f, 7.0f}) == std::vector<int>{0, 1, 2}));
  assert((ValidIds(USG::IntervalRelation::QUERY_WITHIN_DATA, intervals,
                   {4.0f, 7.0f}) == std::vector<int>{1}));
  assert((ValidIds(USG::IntervalRelation::BOTH_BEFORE, intervals,
                   {4.0f, 7.0f}) == std::vector<int>{0, 1}));
  assert((ValidIds(USG::IntervalRelation::BOTH_AFTER, intervals,
                   {4.0f, 7.0f}) == std::vector<int>{2, 3}));

  const std::vector<std::pair<float, float>> duplicate_intervals = {
      {1.0f, 5.0f}, {1.0f, 5.0f}, {3.0f, 7.0f},
      {6.0f, 9.0f}, {8.0f, 12.0f}};
  const std::vector<std::pair<float, float>> queries = {
      {2.0f, 10.0f}, {4.0f, 7.0f}, {0.0f, 4.0f},
      {9.0f, 13.0f}, {20.0f, 30.0f}, {-30.0f, -20.0f}};
  for (const auto relation : {
           USG::IntervalRelation::CONTAINMENT,
           USG::IntervalRelation::OVERLAP,
           USG::IntervalRelation::QUERY_WITHIN_DATA,
           USG::IntervalRelation::BOTH_BEFORE,
           USG::IntervalRelation::BOTH_AFTER}) {
    AssertCanonicalEquivalence(relation, duplicate_intervals, queries);
  }

  assert(std::fabs(BruteSelectivity(USG::IntervalRelation::CONTAINMENT,
                                    intervals, {2.0f, 10.0f}) -
                   0.5) < 1e-9);
  assert(std::fabs(BruteSelectivity(USG::IntervalRelation::OVERLAP, intervals,
                                    {4.0f, 7.0f}) -
                   0.75) < 1e-9);
  assert(std::fabs(BruteSelectivity(USG::IntervalRelation::QUERY_WITHIN_DATA,
                                    intervals, {4.0f, 7.0f}) -
                   0.25) < 1e-9);

  AssertIndexReturnsOnlyValid(USG::IntervalRelation::CONTAINMENT, intervals,
                              {2.0f, 10.0f}, {20.0f, 30.0f},
                              {-30.0f, -20.0f});
  AssertIndexReturnsOnlyValid(USG::IntervalRelation::OVERLAP, intervals,
                              {4.0f, 7.0f}, {20.0f, 30.0f},
                              {-30.0f, -20.0f});
  AssertIndexReturnsOnlyValid(USG::IntervalRelation::QUERY_WITHIN_DATA,
                              intervals, {4.0f, 7.0f}, {-30.0f, -20.0f},
                              {20.0f, 30.0f});
  AssertIndexReturnsOnlyValid(USG::IntervalRelation::BOTH_BEFORE, intervals,
                              {4.0f, 7.0f}, {-30.0f, -20.0f},
                              {-30.0f, 0.0f});
  AssertIndexReturnsOnlyValid(USG::IntervalRelation::BOTH_AFTER, intervals,
                              {4.0f, 7.0f}, {20.0f, 30.0f},
                              {20.0f, 30.0f});

  return 0;
}
