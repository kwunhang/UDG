#pragma once

#include "interval.hpp"

#include <anns.hpp>

#include <atomic>
#include <algorithm>
#include <cassert>
#include <limits>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

namespace anns
{

  namespace interval
  {

    struct PreFilterContainmentSemantics
    {
      inline static std::pair<float, float> index_point(const Interval &b)
      {
        return {b.first, b.second};
      }

      inline static bool valid(const Interval &q, const Interval &b)
      {
        return q.first <= b.first && b.second <= q.second;
      }
    };

    struct PreFilterOverlapSemantics
    {
      inline static std::pair<float, float> index_point(const Interval &b)
      {
        return {b.second, b.first};
      }

      inline static bool valid(const Interval &q, const Interval &b)
      {
        return b.second >= q.first && b.first <= q.second;
      }
    };

    template <typename data_t,
              float (*distance)(const data_t *, const data_t *, size_t),
              typename Semantics>
    class PreFilterRTreeBruteForceImpl : public IntervalBaseIndex<data_t>
    {
    private:
      struct RangePoint
      {
        float x;
        float y;
        size_t id;
      };

      using node_value_t = std::pair<float, size_t>;

      DataSet<data_t> base_;
      std::vector<Interval> attrs_;
      std::vector<RangePoint> points_;
      std::vector<std::vector<node_value_t>> range_tree_;
      size_t leaf_count_{1};
      size_t num_threads_{1};
      std::atomic<size_t> comparison_{0};

      inline static bool point_less(const RangePoint &a, const RangePoint &b)
      {
        if (a.x != b.x)
          return a.x < b.x;
        if (a.y != b.y)
          return a.y < b.y;
        return a.id < b.id;
      }

      void build_range_tree()
      {
        std::sort(points_.begin(), points_.end(), point_less);
        leaf_count_ = 1;
        while (leaf_count_ < points_.size())
          leaf_count_ <<= 1;

        range_tree_.clear();
        range_tree_.resize(leaf_count_ * 2);
        for (size_t i = 0; i < points_.size(); i++)
        {
          range_tree_[leaf_count_ + i].emplace_back(points_[i].y, points_[i].id);
        }
        for (size_t node = leaf_count_ - 1; node > 0; node--)
        {
          const auto &left = range_tree_[node * 2];
          const auto &right = range_tree_[node * 2 + 1];
          auto &merged = range_tree_[node];
          merged.resize(left.size() + right.size());
          std::merge(left.begin(), left.end(), right.begin(), right.end(), merged.begin());
        }
      }

      size_t lower_bound_x(float min_x) const
      {
        return static_cast<size_t>(
            std::lower_bound(
                points_.begin(), points_.end(), min_x,
                [](const RangePoint &p, float value)
                { return p.x < value; }) -
            points_.begin());
      }

      void append_node_matches(size_t node, float max_y, std::vector<size_t> &out) const
      {
        const auto &values = range_tree_[node];
        const auto end = std::upper_bound(
            values.begin(), values.end(),
            std::make_pair(max_y, std::numeric_limits<size_t>::max()));
        for (auto it = values.begin(); it != end; ++it)
        {
          out.emplace_back(it->second);
        }
      }

      void query_range(float min_x, float max_y, std::vector<size_t> &out) const
      {
        if (points_.empty())
          return;
        size_t left = lower_bound_x(min_x);
        size_t right = points_.size();
        left += leaf_count_;
        right += leaf_count_;
        while (left < right)
        {
          if (left & 1)
            append_node_matches(left++, max_y, out);
          if (right & 1)
            append_node_matches(--right, max_y, out);
          left >>= 1;
          right >>= 1;
        }
      }

    public:
      PreFilterRTreeBruteForceImpl() = default;

      void build(const DataSet<data_t> &base, const IntervalSet &attrs) override
      {
        assert(base.num_ == attrs.num_);
        base_ = base;
        attrs_.resize(attrs.num_);

        points_.clear();
        points_.reserve(attrs.num_);
        for (size_t i = 0; i < attrs.num_; i++)
        {
          attrs_[i] = attrs[i];
          const auto p = Semantics::index_point(attrs_[i]);
          points_.push_back({p.first, p.second, i});
        }
        build_range_tree();
        comparison_.store(0);
      }

      res_t search(const DataSet<data_t> &query, const IntervalSet &attrs,
                   size_t k, const std::vector<float> &params) override
      {
        (void)params;
        assert(base_.dim_ == query.dim_);
        assert(query.num_ == attrs.num_);

        knn_t knn(query.num_ * k, MAGIC_ID);
        dis_t dis(query.num_ * k, MAGIC_DIST);
        if (k == 0)
        {
          return {dis, knn};
        }

#pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads_)
        for (size_t i = 0; i < query.num_; i++)
        {
          const auto &qitv = attrs[i];
          std::vector<size_t> candidates;
          query_range(qitv.first, qitv.second, candidates);

          size_t local_comparison = 0;
          std::priority_queue<std::pair<float, int>> pq;
          for (const auto id : candidates)
          {
            if (!Semantics::valid(qitv, attrs_[id]))
            {
              continue;
            }
            pq.emplace(distance(base_[static_cast<int>(id)], query[i], base_.dim_),
                       static_cast<int>(id));
            local_comparison++;
            if (pq.size() > k)
            {
              pq.pop();
            }
          }

          while (pq.size() < k)
          {
            pq.emplace(MAGIC_DIST, MAGIC_ID);
          }
          for (int j = static_cast<int>(k) - 1; j >= 0; j--)
          {
            std::tie(dis[i * k + j], knn[i * k + j]) = pq.top();
            pq.pop();
          }
          comparison_.fetch_add(local_comparison, std::memory_order_relaxed);
        }
        return {dis, knn};
      }

      size_t get_num_threads() const override
      {
        return num_threads_;
      }

      void set_num_threads(size_t num_threads) override
      {
        num_threads_ = num_threads;
      }

      size_t get_comparison_and_clear() override
      {
        return comparison_.exchange(0);
      }

      size_t index_size() const override
      {
        size_t sz = sizeof(*this) +
                    attrs_.size() * sizeof(Interval) +
                    points_.size() * sizeof(RangePoint) +
                    range_tree_.size() * sizeof(std::vector<node_value_t>);
        for (const auto &node : range_tree_)
        {
          sz += node.size() * sizeof(node_value_t);
        }
        return sz;
      }
    };

    template <typename data_t, float (*distance)(const data_t *, const data_t *, size_t)>
    using PreFilterRTreeBruteForce =
        PreFilterRTreeBruteForceImpl<data_t, distance, PreFilterContainmentSemantics>;

    template <typename data_t, float (*distance)(const data_t *, const data_t *, size_t)>
    using PreFilterRTreeBruteForceOverlap =
        PreFilterRTreeBruteForceImpl<data_t, distance, PreFilterOverlapSemantics>;

  }

}
