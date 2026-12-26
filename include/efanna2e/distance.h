//
// Created by 付聪 on 2017/6/21.
//

#ifndef EFANNA2E_DISTANCE_H
#define EFANNA2E_DISTANCE_H

#include <x86intrin.h>
#include <iostream>
namespace efanna2e{
  enum Metric{
    L2 = 0,
    INNER_PRODUCT = 1,
    FAST_L2 = 2,
    PQ = 3
  };

#ifdef __GNUC__
  namespace detail {
#ifdef __AVX__
    static inline float hsum256_ps(__m256 v) {
      __m128 vlow  = _mm256_castps256_ps128(v);
      __m128 vhigh = _mm256_extractf128_ps(v, 1);
      vlow = _mm_add_ps(vlow, vhigh);
      __m128 shuf = _mm_movehl_ps(vlow, vlow);
      __m128 sums = _mm_add_ps(vlow, shuf);
      shuf = _mm_shuffle_ps(sums, sums, 1);
      sums = _mm_add_ss(sums, shuf);
      return _mm_cvtss_f32(sums);
    }
#elif defined(__SSE2__)
    static inline float hsum128_ps(__m128 v) {
      __m128 shuf = _mm_movehl_ps(v, v);
      __m128 sums = _mm_add_ps(v, shuf);
      shuf = _mm_shuffle_ps(sums, sums, 1);
      sums = _mm_add_ss(sums, shuf);
      return _mm_cvtss_f32(sums);
    }
#endif
  }  // namespace detail

#ifdef __FMA__
  #define EFANNA2E_AVX_FMADD(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
  #define EFANNA2E_AVX_FMADD(a, b, c) _mm256_add_ps((c), _mm256_mul_ps((a), (b)))
#endif
#endif

    class Distance {
    public:
        virtual float compare(const float* a, const float* b, unsigned length) const = 0;
        virtual ~Distance() {}
    };

    class DistanceL2 : public Distance{
    public:
        float compare(const float* a, const float* b, unsigned size) const {
            float result = 0;

#ifdef __GNUC__
#ifdef __AVX512F__
      unsigned D = (size + 7) & ~7U;
      unsigned i = 0;
      __m512 sum0 = _mm512_setzero_ps();
      __m512 sum1 = _mm512_setzero_ps();
      __m512 sum2 = _mm512_setzero_ps();
      __m512 sum3 = _mm512_setzero_ps();
      unsigned D64 = D & ~63U;
      for (; i < D64; i += 64) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48));
        sum0 = _mm512_fmadd_ps(d0, d0, sum0);
        sum1 = _mm512_fmadd_ps(d1, d1, sum1);
        sum2 = _mm512_fmadd_ps(d2, d2, sum2);
        sum3 = _mm512_fmadd_ps(d3, d3, sum3);
      }
      unsigned D16 = D & ~15U;
      for (; i < D16; i += 16) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        sum0 = _mm512_fmadd_ps(d0, d0, sum0);
      }
      sum0 = _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));
      result = _mm512_reduce_add_ps(sum0);
      if (i < D) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        result += detail::hsum256_ps(_mm256_mul_ps(d, d));
      }
#elif defined(__AVX__)
      unsigned D = (size + 7) & ~7U;
      unsigned i = 0;
      __m256 sum0 = _mm256_setzero_ps();
      __m256 sum1 = _mm256_setzero_ps();
      __m256 sum2 = _mm256_setzero_ps();
      __m256 sum3 = _mm256_setzero_ps();
      unsigned D32 = D & ~31U;
      for (; i < D32; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        sum0 = EFANNA2E_AVX_FMADD(d0, d0, sum0);
        sum1 = EFANNA2E_AVX_FMADD(d1, d1, sum1);
        sum2 = EFANNA2E_AVX_FMADD(d2, d2, sum2);
        sum3 = EFANNA2E_AVX_FMADD(d3, d3, sum3);
      }
      for (; i < D; i += 8) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        sum0 = EFANNA2E_AVX_FMADD(d0, d0, sum0);
      }
      sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
      result = detail::hsum256_ps(sum0);
#elif defined(__SSE2__)
      unsigned D = (size + 3) & ~3U;
      unsigned i = 0;
      __m128 sum0 = _mm_setzero_ps();
      __m128 sum1 = _mm_setzero_ps();
      __m128 sum2 = _mm_setzero_ps();
      __m128 sum3 = _mm_setzero_ps();
      unsigned D16 = D & ~15U;
      for (; i < D16; i += 16) {
        __m128 d0 = _mm_sub_ps(_mm_loadu_ps(a + i),      _mm_loadu_ps(b + i));
        __m128 d1 = _mm_sub_ps(_mm_loadu_ps(a + i + 4),  _mm_loadu_ps(b + i + 4));
        __m128 d2 = _mm_sub_ps(_mm_loadu_ps(a + i + 8),  _mm_loadu_ps(b + i + 8));
        __m128 d3 = _mm_sub_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12));
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(d0, d0));
        sum1 = _mm_add_ps(sum1, _mm_mul_ps(d1, d1));
        sum2 = _mm_add_ps(sum2, _mm_mul_ps(d2, d2));
        sum3 = _mm_add_ps(sum3, _mm_mul_ps(d3, d3));
      }
      for (; i < D; i += 4) {
        __m128 d0 = _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(d0, d0));
      }
      sum0 = _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));
      result = detail::hsum128_ps(sum0);
#else
      float diff0, diff1, diff2, diff3;
      const float* last = a + size;
      const float* unroll_group = last - 3;

      /* Process 4 items with each loop for efficiency. */
      while (a < unroll_group) {
          diff0 = a[0] - b[0];
          diff1 = a[1] - b[1];
          diff2 = a[2] - b[2];
          diff3 = a[3] - b[3];
          result += diff0 * diff0 + diff1 * diff1 + diff2 * diff2 + diff3 * diff3;
          a += 4;
          b += 4;
      }
      /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
      while (a < last) {
          diff0 = *a++ - *b++;
          result += diff0 * diff0;
      }
#endif
#endif

            return result;
        }
    };

  class DistanceInnerProduct : public Distance{
  public:
    float compare(const float* a, const float* b, unsigned size) const {
      float result = 0;
#ifdef __GNUC__
#ifdef __AVX512F__
      unsigned D = (size + 7) & ~7U;
      unsigned i = 0;
      __m512 sum0 = _mm512_setzero_ps();
      __m512 sum1 = _mm512_setzero_ps();
      __m512 sum2 = _mm512_setzero_ps();
      __m512 sum3 = _mm512_setzero_ps();
      unsigned D64 = D & ~63U;
      for (; i < D64; i += 64) {
        sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      sum0);
        sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), sum1);
        sum2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), sum2);
        sum3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), sum3);
      }
      unsigned D16 = D & ~15U;
      for (; i < D16; i += 16) {
        sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), sum0);
      }
      sum0 = _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));
      result = _mm512_reduce_add_ps(sum0);
      if (i < D) {
        result += detail::hsum256_ps(_mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
      }
#elif defined(__AVX__)
      unsigned D = (size + 7) & ~7U;
      unsigned i = 0;
      __m256 sum0 = _mm256_setzero_ps();
      __m256 sum1 = _mm256_setzero_ps();
      __m256 sum2 = _mm256_setzero_ps();
      __m256 sum3 = _mm256_setzero_ps();
      unsigned D32 = D & ~31U;
      for (; i < D32; i += 32) {
        sum0 = EFANNA2E_AVX_FMADD(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      sum0);
        sum1 = EFANNA2E_AVX_FMADD(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  sum1);
        sum2 = EFANNA2E_AVX_FMADD(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), sum2);
        sum3 = EFANNA2E_AVX_FMADD(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), sum3);
      }
      for (; i < D; i += 8) {
        sum0 = EFANNA2E_AVX_FMADD(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
      }
      sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
      result = detail::hsum256_ps(sum0);
#elif defined(__SSE2__)
      unsigned D = (size + 3) & ~3U;
      unsigned i = 0;
      __m128 sum0 = _mm_setzero_ps();
      __m128 sum1 = _mm_setzero_ps();
      __m128 sum2 = _mm_setzero_ps();
      __m128 sum3 = _mm_setzero_ps();
      unsigned D16 = D & ~15U;
      for (; i < D16; i += 16) {
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(_mm_loadu_ps(a + i),      _mm_loadu_ps(b + i)));
        sum1 = _mm_add_ps(sum1, _mm_mul_ps(_mm_loadu_ps(a + i + 4),  _mm_loadu_ps(b + i + 4)));
        sum2 = _mm_add_ps(sum2, _mm_mul_ps(_mm_loadu_ps(a + i + 8),  _mm_loadu_ps(b + i + 8)));
        sum3 = _mm_add_ps(sum3, _mm_mul_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12)));
      }
      for (; i < D; i += 4) {
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
      }
      sum0 = _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));
      result = detail::hsum128_ps(sum0);
#else
      float dot0, dot1, dot2, dot3;
      const float* last = a + size;
      const float* unroll_group = last - 3;

      /* Process 4 items with each loop for efficiency. */
      while (a < unroll_group) {
          dot0 = a[0] * b[0];
          dot1 = a[1] * b[1];
          dot2 = a[2] * b[2];
          dot3 = a[3] * b[3];
          result += dot0 + dot1 + dot2 + dot3;
          a += 4;
          b += 4;
      }
      /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
      while (a < last) {
          result += *a++ * *b++;
      }
#endif
#endif
      return result;
    }

  };
  class DistanceFastL2 : public DistanceInnerProduct{
   public:
    float norm(const float* a, unsigned size) const{
      float result = 0;
#ifdef __GNUC__
#ifdef __AVX512F__
      unsigned D = (size + 7) & ~7U;
      unsigned i = 0;
      __m512 sum0 = _mm512_setzero_ps();
      __m512 sum1 = _mm512_setzero_ps();
      __m512 sum2 = _mm512_setzero_ps();
      __m512 sum3 = _mm512_setzero_ps();
      unsigned D64 = D & ~63U;
      for (; i < D64; i += 64) {
        __m512 v0 = _mm512_loadu_ps(a + i);
        __m512 v1 = _mm512_loadu_ps(a + i + 16);
        __m512 v2 = _mm512_loadu_ps(a + i + 32);
        __m512 v3 = _mm512_loadu_ps(a + i + 48);
        sum0 = _mm512_fmadd_ps(v0, v0, sum0);
        sum1 = _mm512_fmadd_ps(v1, v1, sum1);
        sum2 = _mm512_fmadd_ps(v2, v2, sum2);
        sum3 = _mm512_fmadd_ps(v3, v3, sum3);
      }
      unsigned D16 = D & ~15U;
      for (; i < D16; i += 16) {
        __m512 v0 = _mm512_loadu_ps(a + i);
        sum0 = _mm512_fmadd_ps(v0, v0, sum0);
      }
      sum0 = _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));
      result = _mm512_reduce_add_ps(sum0);
      if (i < D) {
        __m256 v = _mm256_loadu_ps(a + i);
        result += detail::hsum256_ps(_mm256_mul_ps(v, v));
      }
#elif defined(__AVX__)
      unsigned D = (size + 7) & ~7U;
      unsigned i = 0;
      __m256 sum0 = _mm256_setzero_ps();
      __m256 sum1 = _mm256_setzero_ps();
      __m256 sum2 = _mm256_setzero_ps();
      __m256 sum3 = _mm256_setzero_ps();
      unsigned D32 = D & ~31U;
      for (; i < D32; i += 32) {
        __m256 v0 = _mm256_loadu_ps(a + i);
        __m256 v1 = _mm256_loadu_ps(a + i + 8);
        __m256 v2 = _mm256_loadu_ps(a + i + 16);
        __m256 v3 = _mm256_loadu_ps(a + i + 24);
        sum0 = EFANNA2E_AVX_FMADD(v0, v0, sum0);
        sum1 = EFANNA2E_AVX_FMADD(v1, v1, sum1);
        sum2 = EFANNA2E_AVX_FMADD(v2, v2, sum2);
        sum3 = EFANNA2E_AVX_FMADD(v3, v3, sum3);
      }
      for (; i < D; i += 8) {
        __m256 v0 = _mm256_loadu_ps(a + i);
        sum0 = EFANNA2E_AVX_FMADD(v0, v0, sum0);
      }
      sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
      result = detail::hsum256_ps(sum0);
#elif defined(__SSE2__)
      unsigned D = (size + 3) & ~3U;
      unsigned i = 0;
      __m128 sum0 = _mm_setzero_ps();
      __m128 sum1 = _mm_setzero_ps();
      __m128 sum2 = _mm_setzero_ps();
      __m128 sum3 = _mm_setzero_ps();
      unsigned D16 = D & ~15U;
      for (; i < D16; i += 16) {
        __m128 v0 = _mm_loadu_ps(a + i);
        __m128 v1 = _mm_loadu_ps(a + i + 4);
        __m128 v2 = _mm_loadu_ps(a + i + 8);
        __m128 v3 = _mm_loadu_ps(a + i + 12);
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(v0, v0));
        sum1 = _mm_add_ps(sum1, _mm_mul_ps(v1, v1));
        sum2 = _mm_add_ps(sum2, _mm_mul_ps(v2, v2));
        sum3 = _mm_add_ps(sum3, _mm_mul_ps(v3, v3));
      }
      for (; i < D; i += 4) {
        __m128 v0 = _mm_loadu_ps(a + i);
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(v0, v0));
      }
      sum0 = _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));
      result = detail::hsum128_ps(sum0);
#else
      float dot0, dot1, dot2, dot3;
      const float* last = a + size;
      const float* unroll_group = last - 3;

      /* Process 4 items with each loop for efficiency. */
      while (a < unroll_group) {
          dot0 = a[0] * a[0];
          dot1 = a[1] * a[1];
          dot2 = a[2] * a[2];
          dot3 = a[3] * a[3];
          result += dot0 + dot1 + dot2 + dot3;
          a += 4;
      }
      /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
      while (a < last) {
          result += (*a) * (*a);
          a++;
      }
#endif
#endif
      return result;
    }
    using DistanceInnerProduct::compare;
    float compare(const float* a, const float* b, float norm, unsigned size) const {//not implement
      float result = -2 * DistanceInnerProduct::compare(a, b, size);
      result += norm;
      return result;
    }
  };

#ifdef EFANNA2E_AVX_FMADD
  #undef EFANNA2E_AVX_FMADD
#endif
}



#endif //EFANNA2E_DISTANCE_H
