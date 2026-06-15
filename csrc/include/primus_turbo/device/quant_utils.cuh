// Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
//
// See LICENSE for license information.
//
// Quant helpers shared by tensorwise and rowwise kernels.
//
//   * QuantOpBase / QuantOp  : the (x * scale) -> clamp(min,max) op used by all
//                              FP8 quant paths.
//   * compute_scale_from_amax_device_kernel : per-element amax -> scale on device.
//   * compute_scale_from_amax_kernel        : __global__ over a [n] amax buffer.
//   * compute_scale_from_amax               : host wrapper that launches the
//                                             kernel above.
//
// All entries are header-only template definitions; the corresponding host
// wrappers are launched directly from including .cu files, and the explicit
// instantiation of `compute_scale_from_amax<float>` lives in
// quantization_tensorwise.cu so the symbol is exported by libprimus_turbo.

#pragma once

#include <hip/hip_runtime.h>
#include <type_traits>

#include "primus_turbo/common.h"
#include "primus_turbo/device/utils.cuh"
#include "primus_turbo/quantization.h"

namespace primus_turbo {

// ---------------------------------------------------------------------------
// QuantOp: y = clamp(x * scale, clip_min, clip_max)
// ---------------------------------------------------------------------------
template <typename ComputeType = float> struct QuantOpBase {
    static PRIMUS_TURBO_HOST_DEVICE ComputeType quant(const ComputeType x, const ComputeType scale,
                                                      const ComputeType clip_min,
                                                      const ComputeType clip_max) {
        const ComputeType v = x * scale;
        return fmax(fmin(v, clip_max), clip_min);
    }
};

template <typename ComputeType = float> struct QuantOp : QuantOpBase<ComputeType> {
    ComputeType clip_min;
    ComputeType clip_max;

    PRIMUS_TURBO_HOST_DEVICE ComputeType operator()(const ComputeType x,
                                                    const ComputeType scale) const {
        return QuantOpBase<ComputeType>::quant(x, scale, clip_min, clip_max);
    }
};

// ---------------------------------------------------------------------------
// amax -> scale conversion
// ---------------------------------------------------------------------------
template <typename T = float>
PRIMUS_TURBO_DEVICE T compute_scale_from_amax_device_kernel(const T amax, const T q_max,
                                                            const float eps) {
    float amax_t = fmax(static_cast<float>(amax), eps);
    return static_cast<T>(static_cast<float>(q_max) / amax_t);
}

template <typename T>
__global__ void compute_scale_from_amax_kernel(const T *amax_ptr, const T q_max, T *scale_ptr,
                                               T *scale_inv_ptr, const int64_t n, const float eps) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) {
        float amax         = static_cast<float>(amax_ptr[tid]);
        amax               = fmax(amax, eps);
        float scale        = static_cast<float>(q_max) / amax;
        float scale_inv    = 1.0f / scale;
        scale_ptr[tid]     = static_cast<T>(scale);
        scale_inv_ptr[tid] = static_cast<T>(scale_inv);
    }
}

// Host wrapper. Defined here so that any TU including this header can launch
// the kernel; the explicit instantiation of `compute_scale_from_amax<float>`
// lives in quantization_tensorwise.cu so external linkers can find a single
// symbol for it. (The default value for `eps` is declared in
// primus_turbo/quantization.h.)
template <typename T>
void compute_scale_from_amax(const T *amax, const T q_max, T *scale, T *scale_inv, const int64_t n,
                             hipStream_t stream, const float eps) {
    constexpr int64_t BLOCK_SIZE = 512;
    const int64_t     GRID_SIZE  = DIVUP<int64_t>(n, BLOCK_SIZE);
    compute_scale_from_amax_kernel<T>
        <<<GRID_SIZE, BLOCK_SIZE, 0, stream>>>(amax, q_max, scale, scale_inv, n, eps);
}

// ===========================================================================
// MX block-scaled quantization helpers (shared by MXFP4 / MXFP8 kernels)
// ===========================================================================

// E8M0 (8-bit exponent, power-of-two) block scale from the block absolute max.
// ---------------------------------------------------------------------------
// The only per-format differences are the target format's mantissa-bit count
// and target max power-of-two, both selected at compile time from ``OType``
// (float8_e5m2 / float8_e4m3 / float4x2_e2m1). E8M0 = exponent only (no
// mantissa), representing powers of 2.
template <typename OType>
__device__ __forceinline__ void compute_tile_scale(float r_amax, float &r_scale_native,
                                                   uint8_t &r_scale_e8m0) {
    using namespace primus_turbo::detail;

    constexpr int hp_mbits    = FP32_MANTISSA_BITS;
    constexpr int hp_ebits    = FP32_EXPONENT_BITS;
    constexpr int hp_exp_bias = FP32_EXPONENT_EXP_BIAS;

    constexpr bool kIsE5M2 = std::is_same_v<OType, dtype::float8_e5m2>;
    constexpr bool kIsE4M3 = std::is_same_v<OType, dtype::float8_e4m3>;
    constexpr bool kIsFP4  = std::is_same_v<OType, dtype::float4x2_e2m1>;
    static_assert(kIsE5M2 || kIsE4M3 || kIsFP4, "compute_tile_scale: unsupported OType");

    constexpr int mbits              = kIsE5M2   ? FP8E5M2_MANTISSA_BITS
                                       : kIsE4M3 ? FP8E4M3_MANTISSA_BITS
                                                 : FP4_MANTISSA_BITS;
    constexpr int target_max_pow2    = kIsE5M2   ? FP8E5M2_TARGET_MAX_POW2
                                       : kIsE4M3 ? FP8E4M3_TARGET_MAX_POW2
                                                 : FP4_TARGET_MAX_POW2;
    constexpr int e8m0_exponent_bias = E8M0_EXPONENT_BIAS;

    uint32_t amax_bits = float_as_uint(r_amax);

    // round even (adaptive)
    int val_to_add     = 1 << (hp_mbits - mbits - 1);
    int hp_exp_mask    = (1 << (hp_ebits + 1)) - 1;
    int extracted_pow2 = (((amax_bits + val_to_add) >> hp_mbits) & hp_exp_mask) - hp_exp_bias;
    extracted_pow2     = extracted_pow2 - target_max_pow2;

    // Clamp to exponents that can be represented in e8m0.
    // Add 1 to upper bound to preserve NaN encoding behavior.
    int scale_e8m0_unbiased = extracted_pow2;
    scale_e8m0_unbiased =
        scale_e8m0_unbiased > -e8m0_exponent_bias ? scale_e8m0_unbiased : -e8m0_exponent_bias;
    scale_e8m0_unbiased   = scale_e8m0_unbiased < (e8m0_exponent_bias + 1) ? scale_e8m0_unbiased
                                                                           : (e8m0_exponent_bias + 1);
    int scale_e8m0_biased = scale_e8m0_unbiased + e8m0_exponent_bias;

    // Store scale
    r_scale_e8m0   = (uint8_t) scale_e8m0_biased;
    r_scale_native = uint_as_float((uint32_t) scale_e8m0_biased << hp_mbits);
}

// FP32x4 -> FP8x4 (packed in 32 bits), with E8M0-derived ``scale`` applied as
// fval / scale during conversion. ``OType`` selects E4M3 (fp8) or E5M2 (bf8).
// ---------------------------------------------------------------------------
// gfx950 : two 2-wide ``v_cvt_scalef32_pk_{fp8,bf8}_f32`` ops.
// gfx1250: the 2-wide ops do not exist; use the 8-wide builtin
//          ``v_cvt_scalef32_pk8_{fp8,bf8}_f32`` with 4 active lanes (upper 4
//          zeroed) and keep the low 32 bits -- element i in byte i, identical
//          packing to gfx950. Same fval/scale semantics; overflow -> NaN for
//          CVT_SCALE ops, so the E4M3 soft-clamp is preserved.
template <typename OType>
__device__ __forceinline__ uint32_t cvt_f32x4_to_fp8x4(float v0, float v1, float v2, float v3,
                                                       float scale) {
    using namespace primus_turbo::detail;
#if defined(__gfx1250__)
    typedef float float8_vec __attribute__((ext_vector_type(8)));
    float8_vec    v;
    if constexpr (std::is_same_v<OType, dtype::float8_e4m3>) {
        // If fval / scale > max fp8, the conversion returns NaN. Soft-clamp to avoid it.
        const float lim = FP8E4M3_MAX * scale;
        v[0]            = fminf(fmaxf(v0, -lim), lim);
        v[1]            = fminf(fmaxf(v1, -lim), lim);
        v[2]            = fminf(fmaxf(v2, -lim), lim);
        v[3]            = fminf(fmaxf(v3, -lim), lim);
    } else {
        v[0] = v0;
        v[1] = v1;
        v[2] = v2;
        v[3] = v3;
    }
    v[4] = v[5] = v[6] = v[7] = 0.f;

    uint64_t packed8;
    if constexpr (std::is_same_v<OType, dtype::float8_e4m3>) {
        auto r = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(v, scale);
        __builtin_memcpy(&packed8, &r, sizeof(packed8));
    } else if constexpr (std::is_same_v<OType, dtype::float8_e5m2>) {
        auto r = __builtin_amdgcn_cvt_scalef32_pk8_bf8_f32(v, scale);
        __builtin_memcpy(&packed8, &r, sizeof(packed8));
    }
    // Low 32 bits = bytes [0..3] = fp8(v0..v3), matching the gfx950 packing.
    return static_cast<uint32_t>(packed8);
#elif defined(__gfx950__)
    uint32_t result = 0;
    if constexpr (std::is_same_v<OType, dtype::float8_e4m3>) {
        // If fval / scale > max fp8, returns Nan, Do soft clamping to avoid NaN.
        const float lim = FP8E4M3_MAX * scale;
        const float v0c = fminf(fmaxf(v0, -lim), lim);
        const float v1c = fminf(fmaxf(v1, -lim), lim);
        const float v2c = fminf(fmaxf(v2, -lim), lim);
        const float v3c = fminf(fmaxf(v3, -lim), lim);

        uint16_t tmp0 = 0;
        asm volatile("v_cvt_scalef32_pk_fp8_f32 %0, %1, %2, %3"
                     : "+v"(tmp0)
                     : "v"(v0c), "v"(v1c), "v"(scale));

        uint16_t tmp1 = 0;
        asm volatile("v_cvt_scalef32_pk_fp8_f32 %0, %1, %2, %3"
                     : "+v"(tmp1)
                     : "v"(v2c), "v"(v3c), "v"(scale));

        result = tmp1;
        result = (result << 16) | tmp0;
    } else if constexpr (std::is_same_v<OType, dtype::float8_e5m2>) {
        uint16_t tmp0 = 0;
        // Convert first pair (v0, v1) to 16-bit packed BF8 (E5M2)
        asm volatile("v_cvt_scalef32_pk_bf8_f32 %0, %1, %2, %3"
                     : "+v"(tmp0)
                     : "v"(v0), "v"(v1), "v"(scale));

        // Convert second pair (v2, v3) to 16-bit packed BF8 (E5M2)
        uint16_t tmp1 = 0;
        asm volatile("v_cvt_scalef32_pk_bf8_f32 %0, %1, %2, %3"
                     : "+v"(tmp1)
                     : "v"(v2), "v"(v3), "v"(scale));

        // Combine into 32-bit result: [v0, v1] in low 16 bits, [v2, v3] in high 16 bits
        result = tmp1;
        result = (result << 16) | tmp0;
    }

    return result;
#else
    __builtin_trap();
    return 0;
#endif
}

// FP32x8 -> FP8x8 (packed in 64 bits), fval / scale applied during conversion.
// On gfx1250 this is the native 8-wide instruction (no wasted lanes, unlike
// feeding 4 values into pk8). On gfx950 it falls back to two 4-wide converts.
template <typename OType>
__device__ __forceinline__ uint64_t cvt_f32x8_to_fp8x8(float v0, float v1, float v2, float v3,
                                                       float v4, float v5, float v6, float v7,
                                                       float scale) {
    using namespace primus_turbo::detail;
#if defined(__gfx1250__)
    typedef float float8_vec __attribute__((ext_vector_type(8)));
    float8_vec    v;
    if constexpr (std::is_same_v<OType, dtype::float8_e4m3>) {
        const float lim = FP8E4M3_MAX * scale;
        v[0]            = fminf(fmaxf(v0, -lim), lim);
        v[1]            = fminf(fmaxf(v1, -lim), lim);
        v[2]            = fminf(fmaxf(v2, -lim), lim);
        v[3]            = fminf(fmaxf(v3, -lim), lim);
        v[4]            = fminf(fmaxf(v4, -lim), lim);
        v[5]            = fminf(fmaxf(v5, -lim), lim);
        v[6]            = fminf(fmaxf(v6, -lim), lim);
        v[7]            = fminf(fmaxf(v7, -lim), lim);
    } else {
        v[0] = v0;
        v[1] = v1;
        v[2] = v2;
        v[3] = v3;
        v[4] = v4;
        v[5] = v5;
        v[6] = v6;
        v[7] = v7;
    }
    uint64_t packed8;
    if constexpr (std::is_same_v<OType, dtype::float8_e4m3>) {
        auto r = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(v, scale);
        __builtin_memcpy(&packed8, &r, sizeof(packed8));
    } else {
        auto r = __builtin_amdgcn_cvt_scalef32_pk8_bf8_f32(v, scale);
        __builtin_memcpy(&packed8, &r, sizeof(packed8));
    }
    return packed8;
#else
    const uint32_t lo = cvt_f32x4_to_fp8x4<OType>(v0, v1, v2, v3, scale);
    const uint32_t hi = cvt_f32x4_to_fp8x4<OType>(v4, v5, v6, v7, scale);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
#endif
}

// FP32x4 -> FP4x4 (E2M1, packed in 16 bits), round-to-nearest-even, with
// E8M0-derived ``scale`` applied as fval / scale during conversion.
// gfx950 only (the 2-wide ``v_cvt_scalef32_pk_fp4_f32`` op); traps elsewhere.
__device__ __forceinline__ uint16_t cvt_f32x4_to_fp4x4(float v0, float v1, float v2, float v3,
                                                       float scale) {
#if defined(__gfx950__)
    uint16_t result = 0;

    // Convert first pair (v0, v1) to 8-bit packed FP4
    asm volatile("v_cvt_scalef32_pk_fp4_f32 %0, %1, %2, %3"
                 : "+v"(result)
                 : "v"(v0), "v"(v1), "v"(scale));

    // Convert second pair (v2, v3) to 8-bit packed FP4
    uint16_t tmp = 0;
    asm volatile("v_cvt_scalef32_pk_fp4_f32 %0, %1, %2, %3"
                 : "+v"(tmp)
                 : "v"(v2), "v"(v3), "v"(scale));

    // Combine into 16-bit result (4 FP4 values)
    result |= (tmp << 8);
    return result;
#else
    __builtin_trap();
    return 0;
#endif
}

// FP32x4 -> FP4x4 (E2M1) with stochastic rounding from ``rng``.
// gfx950 only (the 2-wide ``v_cvt_scalef32_sr_pk_fp4_f32`` op); traps elsewhere.
__device__ __forceinline__ uint16_t cvt_f32x4_to_fp4x4_sr(float v0, float v1, float v2, float v3,
                                                          float scale, uint32_t rng) {
#if defined(__gfx950__)
    uint16_t result = 0;

    uint64_t v0_v1_packed = ((uint64_t) float_as_uint(v1) << 32) | (uint64_t) float_as_uint(v0);
    uint64_t v2_v3_packed = ((uint64_t) float_as_uint(v3) << 32) | (uint64_t) float_as_uint(v2);

    // Convert first pair (v0, v1) to 8-bit packed FP4
    asm volatile("v_cvt_scalef32_sr_pk_fp4_f32 %0, %1, %2, %3"
                 : "+v"(result)
                 : "v"(v0_v1_packed), "v"(rng), "v"(scale));

    // Convert second pair (v2, v3) to 8-bit packed FP4
    uint16_t tmp = 0;
    asm volatile("v_cvt_scalef32_sr_pk_fp4_f32 %0, %1, %2, %3"
                 : "+v"(tmp)
                 : "v"(v2_v3_packed), "v"(rng), "v"(scale));

    // Combine into 16-bit result (4 FP4 values)
    result |= (tmp << 8);
    return result;
#else
    __builtin_trap();
    return 0;
#endif
}

} // namespace primus_turbo
