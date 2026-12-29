/*
 * Host SIMD fast paths for single-precision vector helpers
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * This extends the hardfloat idea of fpu/softfloat.c to whole vectors:
 * compute four lanes at once with the host's SIMD unit, and use softfloat
 * for the whole group of lanes when any of them might need special handling
 * (NaN or infinite results, denormals, underflow).
 *
 * Each hard_*() function computes one group and returns true if the result
 * is exactly what softfloat would produce, whatever the flush-to-zero and
 * default-NaN settings are. Their inputs must not be denormal: the callers
 * replace denormals by zero first, which is also good for performance as
 * the host can be very slow at handling them. Functions which round must only
 * be used when vec_can_use_fpu() is true.
 *
 * While the inexact flag is clear, they also check whether all lanes are
 * exact, for vec_finish() to raise the flag. Afterwards this isn't needed.
 */

#ifndef TARGET_ARM_VEC_HARDFLOAT_H
#define TARGET_ARM_VEC_HARDFLOAT_H

#if defined(__x86_64__) && !defined(__FAST_MATH__)

#include <immintrin.h>

/* The host rounds to nearest even. */
static inline bool vec_can_use_fpu(const float_status *s)
{
    return likely(get_float_rounding_mode(s) == float_round_nearest_even);
}

/* What to do about the exception flags if the fast path succeeds */
typedef struct VecFlags {
    /* The inexact flag is clear, so .inexact is needed. */
    bool check;
    /* Lanes with a denormal input which has been replaced by zero */
    __m128i den;
    /* Non-zero in some part of the lanes whose result is inexact */
    __m128i inexact;
} VecFlags;

static inline VecFlags vec_flags_init(const float_status *s)
{
    return (VecFlags){
        .check = !(get_float_exception_flags(s) & float_flag_inexact),
        .den = _mm_setzero_si128(),
        .inexact = _mm_setzero_si128(),
    };
}

/* Load or store the 8 or 16 bytes of a group; the unused lanes read as 0. */
static inline __m128i vec_ld(const void *p, intptr_t len)
{
    __m128i r = _mm_loadl_epi64(p);

    /*
     * Guest code often fills a Q register with two 64-bit writes, which the
     * host can't forward to a single 128-bit load, so use two loads.
     */
    if (len == 16) {
        r = _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(r), p + 8));
    }
    return r;
}

static inline void vec_st(void *p, __m128i v, intptr_t len)
{
    if (len == 16) {
        _mm_storeu_si128(p, v);
    } else {
        _mm_storel_epi64(p, v);
    }
}

static inline bool vec_any(__m128i mask)
{
    return unlikely(_mm_movemask_epi8(mask));
}

static inline __m128i vec_abs(__m128i a)
{
    return _mm_and_si128(a, _mm_set1_epi32(INT32_MAX));
}

static inline __m128i vec_is_zero(__m128i a)
{
    return _mm_cmpeq_epi32(vec_abs(a), _mm_setzero_si128());
}

/* Non-zero and smaller than the smallest normal number */
static inline __m128i vec_is_denormal(__m128i a)
{
    __m128i abs = vec_abs(a);

    return _mm_andnot_si128(_mm_cmpeq_epi32(abs, _mm_setzero_si128()),
                            _mm_cmpgt_epi32(_mm_set1_epi32(0x00800000), abs));
}

/* Replace denormals by zeros of the same sign and record them. */
static inline __m128i vec_flush(__m128i a, VecFlags *f)
{
    __m128i mask = vec_is_denormal(a);

    f->den = _mm_or_si128(f->den, mask);
    return _mm_andnot_si128(vec_abs(mask), a);
}

/* The same for integer inputs, which need nothing */
static inline __m128i vec_noflush(__m128i a, VecFlags *f)
{
    return a;
}

/*
 * Raise the exception flags, or return false if replacing the denormals was
 * wrong. Call this last, when the result is otherwise known to be good.
 */
static inline bool vec_finish(const VecFlags *f, float_status *s)
{
    if (vec_any(f->den)) {
        if (!get_flush_inputs_to_zero(s)) {
            return false;
        }
        float_raise(float_flag_input_denormal_flushed, s);
    }
    if (unlikely(f->check) && vec_any(f->inexact)) {
        float_raise(float_flag_inexact, s);
    }
    return true;
}

/* Record the lanes in which a and b differ. */
static inline void vec_check_eq(VecFlags *f, __m128 a, __m128 b)
{
    f->inexact = _mm_or_si128(f->inexact,
                              _mm_castps_si128(_mm_cmpneq_ps(a, b)));
}

/* As f32_add_exact() in softfloat.c, for r = a + b */
static inline void vec_check_add(VecFlags *f, __m128 a, __m128 b, __m128 r)
{
    __m128 bb = _mm_sub_ps(r, a);
    __m128 err = _mm_add_ps(_mm_sub_ps(a, _mm_sub_ps(r, bb)),
                            _mm_sub_ps(b, bb));

    vec_check_eq(f, err, _mm_setzero_ps());
}

/* The product is exact in double. */
static inline void vec_check_mul(VecFlags *f, __m128 a, __m128 b, __m128 r)
{
    __m128d lo = _mm_mul_pd(_mm_cvtps_pd(a), _mm_cvtps_pd(b));
    __m128d hi = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(a, a)),
                            _mm_cvtps_pd(_mm_movehl_ps(b, b)));

    lo = _mm_cmpneq_pd(lo, _mm_cvtps_pd(r));
    hi = _mm_cmpneq_pd(hi, _mm_cvtps_pd(_mm_movehl_ps(r, r)));
    f->inexact = _mm_or_si128(f->inexact,
                              _mm_castpd_si128(_mm_or_pd(lo, hi)));
}

static inline __m128i vec_is_nan(__m128i a)
{
    return _mm_cmpgt_epi32(vec_abs(a), _mm_set1_epi32(0x7f800000));
}

static inline __m128i vec_is_nan_or_inf(__m128i a)
{
    return _mm_cmpgt_epi32(vec_abs(a), _mm_set1_epi32(0x7f7fffff));
}

/*
 * Results no larger than the smallest normal number: whether these underflow
 * depends on when tininess is detected, so leave them to softfloat.
 */
static inline __m128i vec_is_tiny(__m128i a)
{
    return _mm_cmpgt_epi32(_mm_set1_epi32(0x00800001), vec_abs(a));
}

/*
 * Sum or difference: a zero result is always exact here. NaN and infinite
 * inputs give NaN or infinite results, so they need no check of their own.
 */
static inline bool vec_sum_ok(__m128i r)
{
    __m128i bad = _mm_andnot_si128(vec_is_zero(r), vec_is_tiny(r));

    return !vec_any(_mm_or_si128(bad, vec_is_nan_or_inf(r)));
}

static inline bool hard_add(__m128i *r, __m128i n, __m128i m, VecFlags *f)
{
    __m128 fn = _mm_castsi128_ps(n), fm = _mm_castsi128_ps(m);
    __m128 fr = _mm_add_ps(fn, fm);

    if (unlikely(f->check)) {
        vec_check_add(f, fn, fm, fr);
    }
    *r = _mm_castps_si128(fr);
    return vec_sum_ok(*r);
}

static inline bool hard_sub(__m128i *r, __m128i n, __m128i m, VecFlags *f)
{
    __m128 fn = _mm_castsi128_ps(n), fm = _mm_castsi128_ps(m);
    __m128 fr = _mm_sub_ps(fn, fm);

    if (unlikely(f->check)) {
        vec_check_add(f, fn, _mm_xor_ps(fm, _mm_set1_ps(-0.0f)), fr);
    }
    *r = _mm_castps_si128(fr);
    return vec_sum_ok(*r);
}

static inline bool hard_abd(__m128i *r, __m128i n, __m128i m, VecFlags *f)
{
    bool ok = hard_sub(r, n, m, f);

    *r = vec_abs(*r);
    return ok;
}

static inline bool hard_mul(__m128i *r, __m128i n, __m128i m, VecFlags *f)
{
    __m128 fn = _mm_castsi128_ps(n), fm = _mm_castsi128_ps(m);
    __m128 fr = _mm_mul_ps(fn, fm);
    __m128i zero = _mm_or_si128(vec_is_zero(n), vec_is_zero(m));
    __m128i bad;

    if (unlikely(f->check)) {
        vec_check_mul(f, fn, fm, fr);
    }
    *r = _mm_castps_si128(fr);
    /* A tiny product is exact only if one of the operands is zero. */
    bad = _mm_andnot_si128(zero, vec_is_tiny(*r));
    return !vec_any(_mm_or_si128(bad, vec_is_nan_or_inf(*r)));
}

/* d + n * m, with the product rounded */
static inline bool hard_muladd_nf(__m128i *r, __m128i d, __m128i n, __m128i m,
                                  VecFlags *f)
{
    __m128i t;

    return hard_mul(&t, n, m, f) && hard_add(r, d, t, f);
}

static inline bool hard_mulsub_nf(__m128i *r, __m128i d, __m128i n, __m128i m,
                                  VecFlags *f)
{
    __m128i t;

    return hard_mul(&t, n, m, f) && hard_sub(r, d, t, f);
}

/* 2 - n * m; infinity times zero is a NaN here, so softfloat handles it */
static inline bool hard_recps_nf(__m128i *r, __m128i n, __m128i m,
                                 VecFlags *f)
{
    return hard_mulsub_nf(r, _mm_castps_si128(_mm_set1_ps(2.0f)), n, m, f);
}

/* (3 - n * m) / 2; the halving is exact as the difference is never tiny */
static inline bool hard_rsqrts_nf(__m128i *r, __m128i n, __m128i m,
                                  VecFlags *f)
{
    bool ok = hard_mulsub_nf(r, _mm_castps_si128(_mm_set1_ps(3.0f)), n, m, f);

    *r = _mm_castps_si128(_mm_mul_ps(_mm_castsi128_ps(*r),
                                     _mm_set1_ps(0.5f)));
    return ok;
}

/*
 * Without NaNs, comparing sign-magnitude values as integers orders them as
 * minimum and maximum want it, including -0 < +0.
 */
static inline __m128i vec_order_key(__m128i a)
{
    return _mm_xor_si128(a, _mm_srli_epi32(_mm_srai_epi32(a, 31), 1));
}

static inline bool vec_cmp_ok(__m128i n, __m128i m)
{
    return !vec_any(_mm_or_si128(vec_is_nan(n), vec_is_nan(m)));
}

static inline bool hard_max(__m128i *r, __m128i n, __m128i m, VecFlags *f)
{
    __m128i gt = _mm_cmpgt_epi32(vec_order_key(n), vec_order_key(m));

    *r = _mm_or_si128(_mm_and_si128(gt, n), _mm_andnot_si128(gt, m));
    return vec_cmp_ok(n, m);
}

static inline bool hard_min(__m128i *r, __m128i n, __m128i m, VecFlags *f)
{
    __m128i gt = _mm_cmpgt_epi32(vec_order_key(n), vec_order_key(m));

    *r = _mm_or_si128(_mm_and_si128(gt, m), _mm_andnot_si128(gt, n));
    return vec_cmp_ok(n, m);
}

#define HARD_CMP(NAME, INTRIN, MOD)                                        \
static inline bool hard_##NAME(__m128i *r, __m128i n, __m128i m,           \
                               VecFlags *f)                                \
{                                                                          \
    *r = _mm_castps_si128(INTRIN(_mm_castsi128_ps(MOD(n)),                 \
                                 _mm_castsi128_ps(MOD(m))));               \
    return vec_cmp_ok(n, m);                                               \
}

HARD_CMP(ceq, _mm_cmpeq_ps, )
HARD_CMP(cge, _mm_cmpge_ps, )
HARD_CMP(cgt, _mm_cmpgt_ps, )
HARD_CMP(acge, _mm_cmpge_ps, vec_abs)
HARD_CMP(acgt, _mm_cmpgt_ps, vec_abs)

#undef HARD_CMP

#define HARD_CMP0(NAME, INTRIN)                                            \
static inline bool hard_##NAME(__m128i *r, __m128i n, int shift,           \
                               VecFlags *f)                                \
{                                                                          \
    *r = _mm_castps_si128(INTRIN(_mm_castsi128_ps(n), _mm_setzero_ps()));  \
    return !vec_any(vec_is_nan(n));                                        \
}

HARD_CMP0(ceq0, _mm_cmpeq_ps)
HARD_CMP0(cge0, _mm_cmpge_ps)
HARD_CMP0(cgt0, _mm_cmpgt_ps)
HARD_CMP0(cle0, _mm_cmple_ps)
HARD_CMP0(clt0, _mm_cmplt_ps)

#undef HARD_CMP0

/* 2^n for -126 <= n <= 127 */
static inline __m128 vec_pow2(int n)
{
    return _mm_castsi128_ps(_mm_set1_epi32((127 + n) << 23));
}

/*
 * Conversions, with 0 <= shift <= 32 fraction bits on the integer side.
 * Scaling the result of an integer conversion can't underflow, so there is
 * only one rounding.
 */
static inline bool hard_sitof(__m128i *r, __m128i n, int shift,
                              VecFlags *f)
{
    __m128 fr = _mm_cvtepi32_ps(n);

    if (unlikely(f->check)) {
        /* INT32_MAX rounds up, which converts to INT32_MIN. */
        __m128i eq = _mm_cmpeq_epi32(_mm_cvttps_epi32(fr), n);

        f->inexact = _mm_or_si128(f->inexact,
                                  _mm_andnot_si128(eq, _mm_set1_epi32(-1)));
    }
    *r = _mm_castps_si128(_mm_mul_ps(fr, vec_pow2(-shift)));
    return true;
}

static inline bool hard_uitof(__m128i *r, __m128i n, int shift,
                              VecFlags *f)
{
    /* Both halves convert exactly, so only the addition rounds. */
    __m128 hi = _mm_cvtepi32_ps(_mm_srli_epi32(n, 16));
    __m128 lo = _mm_cvtepi32_ps(_mm_and_si128(n, _mm_set1_epi32(0xffff)));

    __m128 fr;

    hi = _mm_mul_ps(hi, vec_pow2(16));
    fr = _mm_add_ps(hi, lo);
    if (unlikely(f->check)) {
        vec_check_add(f, hi, lo, fr);
    }
    *r = _mm_castps_si128(_mm_mul_ps(fr, vec_pow2(-shift)));
    return true;
}

static inline bool hard_ftosi_rz(__m128i *r, __m128i n, int shift,
                                 VecFlags *f)
{
    __m128 fn = _mm_mul_ps(_mm_castsi128_ps(n), vec_pow2(shift));

    /* The host returns INT32_MIN for NaN and out of range values. */
    *r = _mm_cvttps_epi32(fn);
    if (unlikely(f->check)) {
        vec_check_eq(f, _mm_cvtepi32_ps(*r), fn);
    }
    return !vec_any(_mm_cmpeq_epi32(*r, _mm_set1_epi32(INT32_MIN)));
}

static inline bool hard_ftoui_rz(__m128i *r, __m128i n, int shift,
                                 VecFlags *f)
{
    const __m128i msb = _mm_set1_epi32(INT32_MIN);
    __m128 fn = _mm_mul_ps(_mm_castsi128_ps(n), vec_pow2(shift));
    __m128 big = _mm_cmpge_ps(fn, vec_pow2(31));
    __m128i t, bad;

    /* Bring values from 2^31 up into the signed range; this is exact. */
    fn = _mm_sub_ps(fn, _mm_and_ps(big, vec_pow2(31)));
    t = _mm_cvttps_epi32(fn);
    if (unlikely(f->check)) {
        vec_check_eq(f, _mm_cvtepi32_ps(t), fn);
    }
    /* Leave all negative values to softfloat. */
    bad = _mm_or_si128(_mm_cmpeq_epi32(t, msb), _mm_srai_epi32(n, 31));
    *r = _mm_xor_si128(t, _mm_and_si128(_mm_castps_si128(big), msb));
    return !vec_any(bad);
}

/* Whether desc is for a Q register, without SVE's extra bits to clear */
static inline bool vec_desc_is_q(uint32_t desc)
{
    return likely(simd_oprsz(desc) == 16 && simd_maxsz(desc) == 16);
}

/*
 * Helper definitions. FUNC is the softfloat version of one lane, HARD the
 * function above for a group, and INEXACT is whether it needs
 * vec_can_use_fpu(). FLUSH is vec_flush or, for integers, vec_noflush.
 *
 * Those with 3 operands have a separate function for Q registers while the
 * inexact flag is clear: checking for exact results needs more registers,
 * which are slow to save where the ABI has callee-saved SIMD registers.
 */
#define DO_2OP_HARD(NAME, FUNC, TYPE, HARD, INEXACT, FLUSH)                \
void HELPER(NAME)(void *vd, void *vn, float_status *stat, uint32_t desc)   \
{                                                                          \
    intptr_t i, j, oprsz = simd_oprsz(desc);                               \
    for (i = 0; i < oprsz; i += 16) {                                      \
        intptr_t len = MIN(oprsz - i, 16);                                 \
        TYPE *d = vd + i, *n = vn + i;                                     \
        VecFlags f = vec_flags_init(stat);                                 \
        __m128i r;                                                         \
        if ((!(INEXACT) || vec_can_use_fpu(stat)) &&                       \
            likely(HARD(&r, FLUSH(vec_ld(n, len), &f), 0, &f) &&           \
                   vec_finish(&f, stat))) {                                \
            vec_st(d, r, len);                                             \
            continue;                                                      \
        }                                                                  \
        for (j = 0; j < len / sizeof(TYPE); j++) {                         \
            d[j] = FUNC(n[j], stat);                                       \
        }                                                                  \
    }                                                                      \
    clear_tail(vd, oprsz, simd_maxsz(desc));                               \
}

#define DO_VCVT_FIXED_HARD(NAME, FUNC, TYPE, HARD, FLUSH)                  \
void HELPER(NAME)(void *vd, void *vn, float_status *stat, uint32_t desc)   \
{                                                                          \
    intptr_t i, j, oprsz = simd_oprsz(desc);                               \
    int shift = simd_data(desc);                                           \
    for (i = 0; i < oprsz; i += 16) {                                      \
        intptr_t len = MIN(oprsz - i, 16);                                 \
        TYPE *d = vd + i, *n = vn + i;                                     \
        VecFlags f = vec_flags_init(stat);                                 \
        __m128i r;                                                         \
        if (vec_can_use_fpu(stat) &&                                       \
            likely(HARD(&r, FLUSH(vec_ld(n, len), &f), shift, &f) &&       \
                   vec_finish(&f, stat))) {                                \
            vec_st(d, r, len);                                             \
            continue;                                                      \
        }                                                                  \
        for (j = 0; j < len / sizeof(TYPE); j++) {                         \
            d[j] = FUNC(n[j], shift, stat);                                \
        }                                                                  \
    }                                                                      \
    clear_tail(vd, oprsz, simd_maxsz(desc));                               \
}

#define DO_3OP_HARD(NAME, FUNC, TYPE, HARD, INEXACT)                       \
static void __attribute__((noinline))                                      \
NAME##_loop(void *vd, void *vn, void *vm,                                  \
            float_status *stat, uint32_t desc)                             \
{                                                                          \
    intptr_t i, j, oprsz = simd_oprsz(desc);                               \
    for (i = 0; i < oprsz; i += 16) {                                      \
        intptr_t len = MIN(oprsz - i, 16);                                 \
        TYPE *d = vd + i, *n = vn + i, *m = vm + i;                        \
        VecFlags f = vec_flags_init(stat);                                 \
        __m128i r;                                                         \
        if ((!(INEXACT) || vec_can_use_fpu(stat)) &&                       \
            likely(HARD(&r, vec_flush(vec_ld(n, len), &f),                 \
                        vec_flush(vec_ld(m, len), &f), &f) &&              \
                   vec_finish(&f, stat))) {                                \
            vec_st(d, r, len);                                             \
            continue;                                                      \
        }                                                                  \
        for (j = 0; j < len / sizeof(TYPE); j++) {                         \
            d[j] = FUNC(n[j], m[j], stat);                                 \
        }                                                                  \
    }                                                                      \
    clear_tail(vd, oprsz, simd_maxsz(desc));                               \
}                                                                          \
static inline __attribute__((always_inline)) bool                          \
NAME##_q(void *vd, void *vn, void *vm, float_status *stat, bool check)     \
{                                                                          \
    VecFlags f = vec_flags_init(stat);                                     \
    __m128i r;                                                             \
    f.check = check;                                                       \
    if (unlikely(!HARD(&r,                                                 \
                      vec_flush(vec_ld(vn, 16), &f),                       \
                      vec_flush(vec_ld(vm, 16), &f),                       \
                      &f) || !vec_finish(&f, stat))) {                     \
        return false;                                                      \
    }                                                                      \
    vec_st(vd, r, 16);                                                     \
    return true;                                                           \
}                                                                          \
static bool __attribute__((noinline))                                      \
NAME##_q_check(void *vd, void *vn, void *vm, float_status *stat)           \
{                                                                          \
    return NAME##_q(vd, vn, vm, stat, true);                               \
}                                                                          \
void HELPER(NAME)(void *vd, void *vn, void *vm,                            \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    if (vec_desc_is_q(desc) && (!(INEXACT) || vec_can_use_fpu(stat)) &&    \
        likely(unlikely(vec_flags_init(stat).check) ?                      \
               NAME##_q_check(vd, vn, vm, stat) :                          \
               NAME##_q(vd, vn, vm, stat, false))) {                       \
        return;                                                            \
    }                                                                      \
    NAME##_loop(vd, vn, vm, stat, desc);                                   \
}

#define DO_MULADD_HARD(NAME, FUNC, TYPE, HARD)                             \
static void __attribute__((noinline))                                      \
NAME##_loop(void *vd, void *vn, void *vm,                                  \
            float_status *stat, uint32_t desc)                             \
{                                                                          \
    intptr_t i, j, oprsz = simd_oprsz(desc);                               \
    for (i = 0; i < oprsz; i += 16) {                                      \
        intptr_t len = MIN(oprsz - i, 16);                                 \
        TYPE *d = vd + i, *n = vn + i, *m = vm + i;                        \
        VecFlags f = vec_flags_init(stat);                                 \
        __m128i r;                                                         \
        if (vec_can_use_fpu(stat) &&                                       \
            likely(HARD(&r, vec_flush(vec_ld(d, len), &f),                 \
                        vec_flush(vec_ld(n, len), &f),                     \
                        vec_flush(vec_ld(m, len), &f), &f) &&              \
                   vec_finish(&f, stat))) {                                \
            vec_st(d, r, len);                                             \
            continue;                                                      \
        }                                                                  \
        for (j = 0; j < len / sizeof(TYPE); j++) {                         \
            d[j] = FUNC(d[j], n[j], m[j], stat);                           \
        }                                                                  \
    }                                                                      \
    clear_tail(vd, oprsz, simd_maxsz(desc));                               \
}                                                                          \
static inline __attribute__((always_inline)) bool                          \
NAME##_q(void *vd, void *vn, void *vm, float_status *stat, bool check)     \
{                                                                          \
    VecFlags f = vec_flags_init(stat);                                     \
    __m128i r;                                                             \
    f.check = check;                                                       \
    if (unlikely(!HARD(&r,                                                 \
                      vec_flush(vec_ld(vd, 16), &f),                       \
                      vec_flush(vec_ld(vn, 16), &f),                       \
                      vec_flush(vec_ld(vm, 16), &f),                       \
                      &f) || !vec_finish(&f, stat))) {                     \
        return false;                                                      \
    }                                                                      \
    vec_st(vd, r, 16);                                                     \
    return true;                                                           \
}                                                                          \
static bool __attribute__((noinline))                                      \
NAME##_q_check(void *vd, void *vn, void *vm, float_status *stat)           \
{                                                                          \
    return NAME##_q(vd, vn, vm, stat, true);                               \
}                                                                          \
void HELPER(NAME)(void *vd, void *vn, void *vm,                            \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    if (vec_desc_is_q(desc) && vec_can_use_fpu(stat) &&                    \
        likely(unlikely(vec_flags_init(stat).check) ?                      \
               NAME##_q_check(vd, vn, vm, stat) :                          \
               NAME##_q(vd, vn, vm, stat, false))) {                       \
        return;                                                            \
    }                                                                      \
    NAME##_loop(vd, vn, vm, stat, desc);                                   \
}

/*
 * By element; the multiplier comes from the same 16 byte segment of vm.
 * FLUSH_D is vec_noflush if the operation does not use d as an input.
 */
#define DO_FMUL_IDX_HARD(NAME, ADD, MUL, TYPE, H, HARD, FLUSH_D)           \
void HELPER(NAME)(void *vd, void *vn, void *vm,                            \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    intptr_t i, j, oprsz = simd_oprsz(desc);                               \
    intptr_t idx = simd_data(desc);                                        \
    for (i = 0; i < oprsz; i += 16) {                                      \
        intptr_t len = MIN(oprsz - i, 16);                                 \
        TYPE *d = vd + i, *n = vn + i;                                     \
        TYPE mm = ((TYPE *)(vm + i))[H(idx)];                              \
        VecFlags f = vec_flags_init(stat);                                 \
        __m128i r;                                                         \
        if (vec_can_use_fpu(stat) &&                                       \
            likely(HARD(&r, FLUSH_D(vec_ld(d, len), &f),                   \
                        vec_flush(vec_ld(n, len), &f),                     \
                        vec_flush(_mm_set1_epi32(mm), &f), &f) &&          \
                   vec_finish(&f, stat))) {                                \
            vec_st(d, r, len);                                             \
            continue;                                                      \
        }                                                                  \
        for (j = 0; j < len / sizeof(TYPE); j++) {                         \
            d[j] = ADD(d[j], MUL(n[j], mm, stat), stat);                   \
        }                                                                  \
    }                                                                      \
    clear_tail(vd, oprsz, simd_maxsz(desc));                               \
}

static inline bool hard_mul_idx(__m128i *r, __m128i d, __m128i n, __m128i m,
                                VecFlags *f)
{
    /* With an infinite multiplier, the unused lanes would be NaN. */
    return hard_mul(r, n, m, f);
}

/*
 * Fused multiply-add needs FMA3, which x86_64 doesn't guarantee, so these
 * are complete helpers of which the fast part is a separate function. There
 * is no check for exact results, so the inexact flag must be set already.
 */
#define HARD_FMA(NAME, INTRIN)                                             \
static bool __attribute__((target("fma"), noinline))                       \
NAME(void *vd, const void *vn, const void *vm, intptr_t len,               \
     float_status *stat)                                                   \
{                                                                          \
    VecFlags f = vec_flags_init(stat);                                     \
    __m128i d = vec_flush(vec_ld(vd, len), &f);                            \
    __m128i n = vec_flush(vec_ld(vn, len), &f);                            \
    __m128i m = vec_flush(vec_ld(vm, len), &f);                            \
    __m128i zero = _mm_or_si128(vec_is_zero(n), vec_is_zero(m));           \
    __m128i r = _mm_castps_si128(INTRIN(_mm_castsi128_ps(n),               \
                                        _mm_castsi128_ps(m),               \
                                        _mm_castsi128_ps(d)));             \
    /* As for hard_mul(); if the product is zero, the result is d. */      \
    __m128i bad = _mm_andnot_si128(zero, vec_is_tiny(r));                  \
    if (vec_any(_mm_or_si128(bad, vec_is_nan_or_inf(r))) ||                \
        !vec_finish(&f, stat)) {                                           \
        return false;                                                      \
    }                                                                      \
    vec_st(vd, r, len);                                                    \
    return true;                                                           \
}

HARD_FMA(hard_vfma, _mm_fmadd_ps)
HARD_FMA(hard_vfms, _mm_fnmadd_ps)

#undef HARD_FMA

#define DO_FMA_HARD(NAME, FUNC, TYPE, HARD)                                \
void HELPER(NAME)(void *vd, void *vn, void *vm,                            \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    intptr_t i, j, oprsz = simd_oprsz(desc);                               \
    bool have_fma = __builtin_cpu_supports("fma");                         \
    for (i = 0; i < oprsz; i += 16) {                                      \
        intptr_t len = MIN(oprsz - i, 16);                                 \
        TYPE *d = vd + i, *n = vn + i, *m = vm + i;                        \
        if (have_fma && vec_can_use_fpu(stat) && !vec_flags_init(stat).check &&\
            likely(HARD(d, n, m, len, stat))) {                            \
            continue;                                                      \
        }                                                                  \
        for (j = 0; j < len / sizeof(TYPE); j++) {                         \
            d[j] = FUNC(d[j], n[j], m[j], stat);                           \
        }                                                                  \
    }                                                                      \
    clear_tail(vd, oprsz, simd_maxsz(desc));                               \
}

#else /* no host SIMD: softfloat only */

#define DO_2OP_HARD(NAME, FUNC, TYPE, HARD, INEXACT, FLUSH) \
    DO_2OP(NAME, FUNC, TYPE)
#define DO_VCVT_FIXED_HARD(NAME, FUNC, TYPE, HARD, FLUSH) \
    DO_VCVT_FIXED(NAME, FUNC, TYPE)
#define DO_3OP_HARD(NAME, FUNC, TYPE, HARD, INEXACT) DO_3OP(NAME, FUNC, TYPE)
#define DO_MULADD_HARD(NAME, FUNC, TYPE, HARD) DO_MULADD(NAME, FUNC, TYPE)
#define DO_FMUL_IDX_HARD(NAME, ADD, MUL, TYPE, H, HARD, FLUSH_D) \
    DO_FMUL_IDX(NAME, ADD, MUL, TYPE, H)
#define DO_FMA_HARD(NAME, FUNC, TYPE, HARD) DO_MULADD(NAME, FUNC, TYPE)

#endif

#endif /* TARGET_ARM_VEC_HARDFLOAT_H */
