#pragma once

#include <anns.hpp>
#include <algorithm>
#include <vector>
#include <stdlib.h>
#include <omp.h>
#include <unordered_set>

namespace anns
{

  namespace utils
  {

    /// @brief get the recall of the results
    /// @param knn
    /// @param gt
    /// @param dgt the dimension of the gt vector (cause the `gt` is save in ivec(vector) file?)
    /// @return
    double recall(size_t k, size_t dgt, const knn_t &gt, const knn_t &knn)
    {
      assert(k <= dgt && "k must be less than or equal to dgt");
      const size_t nq = knn.size() / k;
      if (nq == 0)
      {
        return 0.0;
      }
      double recall_sum = 0.0;
#pragma omp parallel for reduction(+ : recall_sum)
      for (size_t q = 0; q < nq; q++)
      {
        std::unordered_set<int> st;
        for (size_t i = 0; i < k; i++)
        {
          const int id = gt[q * dgt + i];
          if (id != MAGIC_ID)
          {
            st.insert(id);
          }
        }
        const size_t denom = std::min(k, st.size());
        if (denom == 0)
        {
          bool has_valid_prediction = false;
          for (size_t i = 0; i < k; i++)
          {
            if (knn[q * k + i] != MAGIC_ID)
            {
              has_valid_prediction = true;
              break;
            }
          }
          recall_sum += has_valid_prediction ? 0.0 : 1.0;
          continue;
        }
        size_t ok = 0;
        std::unordered_set<int> seen;
        for (size_t i = 0; i < k; i++)
        {
          const int id = knn[q * k + i];
          if (id == MAGIC_ID)
          {
            continue;
          }
          if (seen.insert(id).second && st.count(id))
          {
            ok++;
          }
        }
        recall_sum += double(ok) / double(denom);
      }
      return recall_sum / double(nq);
    }

    struct GroundTruth: public DataSetWrapper<int>
    {
      using DataSetWrapper<int>::base_;
      using DataSetWrapper<int>::dim_;
      using DataSetWrapper<int>::load;

      GroundTruth(const std::string &fname): DataSetWrapper<int>(fname) {}

      inline double recall(size_t k, const knn_t &knn) const 
      {
        return utils::recall(k, dim_, base_, knn);
      }
      
    };

  }
}
