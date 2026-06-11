#pragma once

#include <cmath>
#include <limits>

#include "hnswlib.h"

namespace base_hnsw {

static float FinishCosineDistance(float dot, float norm1, float norm2) {
  if (norm1 <= 0.0f || norm2 <= 0.0f) {
    return std::numeric_limits<float>::max();
  }
  return -dot / std::sqrt(norm1 * norm2);
}

static float CosineDistance(const void *pVect1v, const void *pVect2v,
                            const void *qty_ptr) {
  const float *pVect1 = static_cast<const float *>(pVect1v);
  const float *pVect2 = static_cast<const float *>(pVect2v);
  const size_t qty = *static_cast<const size_t *>(qty_ptr);

  float dot = 0.0f;
  float norm1 = 0.0f;
  float norm2 = 0.0f;
  for (size_t i = 0; i < qty; ++i) {
    const float x = pVect1[i];
    const float y = pVect2[i];
    dot += x * y;
    norm1 += x * x;
    norm2 += y * y;
  }
  return FinishCosineDistance(dot, norm1, norm2);
}

#if defined(USE_AVX)
static float CosineDistanceSIMD(const void *pVect1v, const void *pVect2v,
                                const void *qty_ptr) {
  const float *pVect1 = static_cast<const float *>(pVect1v);
  const float *pVect2 = static_cast<const float *>(pVect2v);
  size_t qty = *static_cast<const size_t *>(qty_ptr);

  __m256 dot_sum = _mm256_setzero_ps();
  __m256 norm1_sum = _mm256_setzero_ps();
  __m256 norm2_sum = _mm256_setzero_ps();
  while (qty >= 8) {
    const __m256 x = _mm256_loadu_ps(pVect1);
    const __m256 y = _mm256_loadu_ps(pVect2);
    dot_sum = _mm256_add_ps(dot_sum, _mm256_mul_ps(x, y));
    norm1_sum = _mm256_add_ps(norm1_sum, _mm256_mul_ps(x, x));
    norm2_sum = _mm256_add_ps(norm2_sum, _mm256_mul_ps(y, y));
    pVect1 += 8;
    pVect2 += 8;
    qty -= 8;
  }

  float PORTABLE_ALIGN32 dot_buf[8];
  float PORTABLE_ALIGN32 norm1_buf[8];
  float PORTABLE_ALIGN32 norm2_buf[8];
  _mm256_store_ps(dot_buf, dot_sum);
  _mm256_store_ps(norm1_buf, norm1_sum);
  _mm256_store_ps(norm2_buf, norm2_sum);

  float dot = dot_buf[0] + dot_buf[1] + dot_buf[2] + dot_buf[3] +
              dot_buf[4] + dot_buf[5] + dot_buf[6] + dot_buf[7];
  float norm1 = norm1_buf[0] + norm1_buf[1] + norm1_buf[2] + norm1_buf[3] +
                norm1_buf[4] + norm1_buf[5] + norm1_buf[6] + norm1_buf[7];
  float norm2 = norm2_buf[0] + norm2_buf[1] + norm2_buf[2] + norm2_buf[3] +
                norm2_buf[4] + norm2_buf[5] + norm2_buf[6] + norm2_buf[7];

  while (qty > 0) {
    const float x = *pVect1++;
    const float y = *pVect2++;
    dot += x * y;
    norm1 += x * x;
    norm2 += y * y;
    --qty;
  }
  return FinishCosineDistance(dot, norm1, norm2);
}
#elif defined(USE_SSE)
static float CosineDistanceSIMD(const void *pVect1v, const void *pVect2v,
                                const void *qty_ptr) {
  const float *pVect1 = static_cast<const float *>(pVect1v);
  const float *pVect2 = static_cast<const float *>(pVect2v);
  size_t qty = *static_cast<const size_t *>(qty_ptr);

  __m128 dot_sum = _mm_setzero_ps();
  __m128 norm1_sum = _mm_setzero_ps();
  __m128 norm2_sum = _mm_setzero_ps();
  while (qty >= 4) {
    const __m128 x = _mm_loadu_ps(pVect1);
    const __m128 y = _mm_loadu_ps(pVect2);
    dot_sum = _mm_add_ps(dot_sum, _mm_mul_ps(x, y));
    norm1_sum = _mm_add_ps(norm1_sum, _mm_mul_ps(x, x));
    norm2_sum = _mm_add_ps(norm2_sum, _mm_mul_ps(y, y));
    pVect1 += 4;
    pVect2 += 4;
    qty -= 4;
  }

  float PORTABLE_ALIGN32 dot_buf[4];
  float PORTABLE_ALIGN32 norm1_buf[4];
  float PORTABLE_ALIGN32 norm2_buf[4];
  _mm_store_ps(dot_buf, dot_sum);
  _mm_store_ps(norm1_buf, norm1_sum);
  _mm_store_ps(norm2_buf, norm2_sum);

  float dot = dot_buf[0] + dot_buf[1] + dot_buf[2] + dot_buf[3];
  float norm1 = norm1_buf[0] + norm1_buf[1] + norm1_buf[2] + norm1_buf[3];
  float norm2 = norm2_buf[0] + norm2_buf[1] + norm2_buf[2] + norm2_buf[3];

  while (qty > 0) {
    const float x = *pVect1++;
    const float y = *pVect2++;
    dot += x * y;
    norm1 += x * x;
    norm2 += y * y;
    --qty;
  }
  return FinishCosineDistance(dot, norm1, norm2);
}
#endif

class CosineSpace : public SpaceInterface<float> {
  DISTFUNC<float> fstdistfunc_;
  size_t data_size_;
  size_t dim_;

 public:
  explicit CosineSpace(size_t dim) {
    fstdistfunc_ = CosineDistance;
#if defined(USE_SSE) || defined(USE_AVX)
    fstdistfunc_ = CosineDistanceSIMD;
#endif
    data_size_ = dim * sizeof(float);
    dim_ = dim;
  }

  size_t get_data_size() { return data_size_; }

  DISTFUNC<float> get_dist_func() { return fstdistfunc_; }

  void *get_dist_func_param() { return &dim_; }

  ~CosineSpace() {}
};

}  // namespace base_hnsw
