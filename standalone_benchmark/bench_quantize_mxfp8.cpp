// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Standalone benchmark for primus_turbo::quantize_mxfp8_impl.
// ============================================================
//
// This driver ONLY contains the benchmarking logic. The actual kernel is NOT
// duplicated here: the build compiles the real translation unit
//   csrc/kernels/quantization/quantization_mxfp8.cu
// alongside this file and links against its explicit template instantiations.
//
// The only project dependency pulled in is the public header
// "primus_turbo/quantization.h" (which transitively brings the dtype / recipe
// definitions). No PyTorch / Python dependency is required.
//
// Build & run:
//   make            # builds ./bench_quantize_mxfp8 for gfx1250 by default
//   ./bench_quantize_mxfp8                 # default shape sweep
//   ./bench_quantize_mxfp8 4096 4096 1 0   # M N axis use_2d_block [iters] [dtype]
//
// Args (all optional):
//   M N            input shape (rows x cols), bf16/fp16 input
//   axis           1 = ROWWISE (default), 0 = COLWISE
//   use_2d_block   0 / 1   (per-tile single scale vs per-group)
//   iters          timed iterations (default 100)
//   dtype          e4m3 (default) | e5m2 ; prefix with "fp16:" for half input
// ---------------------------------------------------------------------------

#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "primus_turbo/quantization.h"

using namespace primus_turbo;
using primus_turbo::detail::E8M0_EXPONENT_BIAS;
using primus_turbo::detail::MXFP8_BLOCK_SIZE;
using primus_turbo::detail::MXFP8_PADDING_ALIGN_SIZE;
using primus_turbo::detail::QuantizeMode;
using primus_turbo::detail::ScalingRecipe;

#define HIP_CHECK(expr)                                                                            \
    do {                                                                                           \
        hipError_t _e = (expr);                                                                    \
        if (_e != hipSuccess) {                                                                    \
            fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

static inline int64_t cdiv(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

// Host conversion helper from float into the input element type.
template <typename T> static inline T to_itype(float v);
template <> inline dtype::bfloat16    to_itype<dtype::bfloat16>(float v) {
    return dtype::bfloat16(v);
}
template <> inline dtype::float16 to_itype<dtype::float16>(float v) {
    return __float2half(v);
}

// Host conversion from the input element type back to float.
template <typename T> static inline float from_itype(T v);
template <> inline float                  from_itype<dtype::bfloat16>(dtype::bfloat16 v) {
    return static_cast<float>(v);
}
template <> inline float from_itype<dtype::float16>(dtype::float16 v) {
    return __half2float(v);
}

// ---------------------------------------------------------------------------
// Host reference for the bitwise precision test.
// ---------------------------------------------------------------------------

// Bit-exact copy of the device compute_tile_scale: E8M0 (power-of-two) block
// scale from the block amax. `mbits` / `tmax` select the FP8 format.
static void host_tile_scale(float amax, int mbits, int tmax, float &scale_native, uint8_t &e8m0) {
    constexpr int hp_mbits = 23, hp_ebits = 8, hp_bias = 127, e8m0_bias = 127;
    uint32_t      amax_bits;
    std::memcpy(&amax_bits, &amax, sizeof(amax_bits));

    int val_to_add  = 1 << (hp_mbits - mbits - 1);
    int hp_exp_mask = (1 << (hp_ebits + 1)) - 1;
    int extracted   = (((amax_bits + val_to_add) >> hp_mbits) & hp_exp_mask) - hp_bias;
    extracted -= tmax;

    int u      = extracted;
    u          = u > -e8m0_bias ? u : -e8m0_bias;
    u          = u < (e8m0_bias + 1) ? u : (e8m0_bias + 1);
    int biased = u + e8m0_bias;

    e8m0        = static_cast<uint8_t>(biased);
    uint32_t sb = static_cast<uint32_t>(biased) << hp_mbits;
    std::memcpy(&scale_native, &sb, sizeof(scale_native));
}

// fval / scale -> FP8 byte, using the host OCP FP8 cast (RNE, matching the
// hardware v_cvt_scalef32 conversion). E4M3 applies the same soft-clamp as the
// device to avoid the overflow->NaN behavior of the scaled-convert instruction.
template <bool E5M2> static inline uint8_t host_to_fp8(float v, float scale) {
    uint8_t byte;
    // Degenerate all-zero block: scale_native is 0 (amax==0). The device emits 0;
    // a host division here would be 0/0 = NaN, so short-circuit to match.
    if (scale == 0.0f)
        return 0;
    if constexpr (E5M2) {
        __hip_fp8_e5m2 q(v / scale);
        std::memcpy(&byte, &q, 1);
    } else {
        const float    lim = static_cast<float>(primus_turbo::detail::FP8E4M3_MAX) * scale;
        const float    vc  = fminf(fmaxf(v, -lim), lim);
        __hip_fp8_e4m3 q(vc / scale);
        std::memcpy(&byte, &q, 1);
    }
    return byte;
}

struct BenchResult {
    double avg_ms;
    double min_ms;
    double gbps;
    double mib; // total DRAM traffic (read input + write fp8 + write scales)
};

template <typename IType, typename OType>
BenchResult bench_one(int M, int N, int axis, bool use_2d_block, int iters, int warmup) {
    const int64_t pad   = MXFP8_PADDING_ALIGN_SIZE;
    const int64_t M_pad = cdiv(M, pad) * pad;
    const int64_t N_pad = cdiv(N, pad) * pad;

    const QuantizeMode mode       = (axis == 0) ? QuantizeMode::COLWISE : QuantizeMode::ROWWISE;
    const bool         is_rowwise = (mode == QuantizeMode::ROWWISE);

    // Mirror the parameter computation in the PyTorch binding (non-shuffle path).
    const int64_t scale_outer = is_rowwise ? M : N;
    const int64_t scale_N =
        is_rowwise ? cdiv(N_pad, MXFP8_BLOCK_SIZE) : cdiv(M_pad, MXFP8_BLOCK_SIZE);
    const int64_t scale_M_pad  = cdiv(scale_outer, 256) * 256;
    const int64_t scale_N_pad  = cdiv(scale_N, 8) * 8;
    const int64_t scale_stride = scale_N;

    const int64_t out_rows = is_rowwise ? M : N;
    const int64_t out_cols = is_rowwise ? N_pad : M_pad;

    const size_t in_elems    = static_cast<size_t>(M) * N;
    const size_t out_elems   = static_cast<size_t>(out_rows) * out_cols;
    const size_t scale_elems = static_cast<size_t>(scale_outer) * scale_N;

    // Host input: standard-normal so per-block amax is realistic.
    std::vector<IType>              h_in(in_elems);
    std::mt19937                    rng(0);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (size_t i = 0; i < in_elems; ++i)
        h_in[i] = to_itype<IType>(dist(rng));

    IType   *d_in    = nullptr;
    OType   *d_out   = nullptr;
    uint8_t *d_scale = nullptr;
    HIP_CHECK(hipMalloc(&d_in, in_elems * sizeof(IType)));
    HIP_CHECK(hipMalloc(&d_out, out_elems * sizeof(OType)));
    HIP_CHECK(hipMalloc(&d_scale, scale_elems * sizeof(uint8_t)));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), in_elems * sizeof(IType), hipMemcpyHostToDevice));

    ScalingRecipe recipe;
    recipe.use_2d_block = use_2d_block;

    auto launch = [&]() {
        quantize_mxfp8_impl<IType, OType>(d_in, d_out, d_scale, mode, M, N, static_cast<int>(M_pad),
                                          static_cast<int>(N_pad), static_cast<int>(scale_stride),
                                          static_cast<int>(scale_N), static_cast<int>(scale_M_pad),
                                          static_cast<int>(scale_N_pad), recipe, /*stream=*/0);
    };

    for (int i = 0; i < warmup; ++i)
        launch();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev_start, ev_stop;
    HIP_CHECK(hipEventCreate(&ev_start));
    HIP_CHECK(hipEventCreate(&ev_stop));

    // Batch timing: enqueue all iterations back-to-back and synchronize once, so
    // per-iteration CPU launch/sync overhead does not pollute the average. A few
    // batches are run to also report the fastest batch (least system jitter).
    const int num_batches = 5;
    double    sum_ms      = 0.0;
    double    min_ms      = 1e30;
    for (int b = 0; b < num_batches; ++b) {
        HIP_CHECK(hipEventRecord(ev_start, 0));
        for (int i = 0; i < iters; ++i)
            launch();
        HIP_CHECK(hipEventRecord(ev_stop, 0));
        HIP_CHECK(hipEventSynchronize(ev_stop));
        float ms = 0.f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
        const double per_iter = ms / iters;
        sum_ms += per_iter;
        if (per_iter < min_ms)
            min_ms = per_iter;
    }
    const double avg_ms = sum_ms / num_batches;

    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_stop));
    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_scale));

    // Effective traffic: read input + write fp8 (valid region) + write scales.
    const double bytes = static_cast<double>(in_elems) * sizeof(IType) +
                         static_cast<double>(out_elems) * sizeof(OType) +
                         static_cast<double>(scale_elems);
    const double gbps = bytes / (avg_ms * 1e-3) / 1e9;
    const double mib  = bytes / (1024.0 * 1024.0);

    return BenchResult{avg_ms, min_ms, gbps, mib};
}

template <typename IType, typename OType>
void run_and_print(const char *itype_name, const char *otype_name, int M, int N, int axis,
                   bool use_2d_block, int iters, int warmup) {
    BenchResult r = bench_one<IType, OType>(M, N, axis, use_2d_block, iters, warmup);
    printf("%-7s -> %-5s | %6d x %-6d | %-7s | 2d=%d | %8.1f MiB | avg %8.3f us | min %8.3f us | "
           "%8.1f GB/s\n",
           itype_name, otype_name, M, N, (axis == 1 ? "rowwise" : "colwise"), use_2d_block ? 1 : 0,
           r.mib, r.avg_ms * 1e3, r.min_ms * 1e3, r.gbps);
}

// ---------------------------------------------------------------------------
// Bitwise precision test: compare device FP8 bytes + E8M0 scales against a host
// reference, byte for byte. Only the 1D (per-group) path is checked.
// ---------------------------------------------------------------------------
template <typename IType, typename OType>
bool verify_bitwise(const char *itype_name, const char *otype_name, int M, int N, int axis) {
    constexpr bool E5M2  = std::is_same_v<OType, dtype::float8_e5m2>;
    constexpr int  mbits = E5M2 ? 2 : 3;
    constexpr int  tmax  = E5M2 ? 15 : 8;

    const int64_t pad   = MXFP8_PADDING_ALIGN_SIZE;
    const int64_t M_pad = cdiv(M, pad) * pad;
    const int64_t N_pad = cdiv(N, pad) * pad;

    const QuantizeMode mode       = (axis == 0) ? QuantizeMode::COLWISE : QuantizeMode::ROWWISE;
    const bool         is_rowwise = (mode == QuantizeMode::ROWWISE);

    const int64_t scale_outer = is_rowwise ? M : N;
    const int64_t scale_N =
        is_rowwise ? cdiv(N_pad, MXFP8_BLOCK_SIZE) : cdiv(M_pad, MXFP8_BLOCK_SIZE);
    const int64_t scale_M_pad  = cdiv(scale_outer, 256) * 256;
    const int64_t scale_N_pad  = cdiv(scale_N, 8) * 8;
    const int64_t scale_stride = scale_N;

    const int64_t out_rows = is_rowwise ? M : N;
    const int64_t out_cols = is_rowwise ? N_pad : M_pad;

    const size_t in_elems    = static_cast<size_t>(M) * N;
    const size_t out_elems   = static_cast<size_t>(out_rows) * out_cols;
    const size_t scale_elems = static_cast<size_t>(scale_outer) * scale_N;

    // Host input (same RNG/seed as the timing path).
    std::vector<IType>              h_in(in_elems);
    std::vector<float>              f_in(in_elems);
    std::mt19937                    rng(0);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (size_t i = 0; i < in_elems; ++i) {
        h_in[i] = to_itype<IType>(dist(rng));
        f_in[i] = from_itype<IType>(h_in[i]);
    }

    // Device run (single launch).
    IType   *d_in    = nullptr;
    OType   *d_out   = nullptr;
    uint8_t *d_scale = nullptr;
    HIP_CHECK(hipMalloc(&d_in, in_elems * sizeof(IType)));
    HIP_CHECK(hipMalloc(&d_out, out_elems * sizeof(OType)));
    HIP_CHECK(hipMalloc(&d_scale, scale_elems * sizeof(uint8_t)));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), in_elems * sizeof(IType), hipMemcpyHostToDevice));
    // Poison outputs so any unwritten byte shows up as a mismatch.
    HIP_CHECK(hipMemset(d_out, 0xCD, out_elems * sizeof(OType)));
    HIP_CHECK(hipMemset(d_scale, 0xCD, scale_elems * sizeof(uint8_t)));

    ScalingRecipe recipe; // use_2d_block = false (1D)
    quantize_mxfp8_impl<IType, OType>(d_in, d_out, d_scale, mode, M, N, static_cast<int>(M_pad),
                                      static_cast<int>(N_pad), static_cast<int>(scale_stride),
                                      static_cast<int>(scale_N), static_cast<int>(scale_M_pad),
                                      static_cast<int>(scale_N_pad), recipe, /*stream=*/0);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint8_t> dev_out(out_elems), dev_scale(scale_elems);
    HIP_CHECK(hipMemcpy(dev_out.data(), d_out, out_elems, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(dev_scale.data(), d_scale, scale_elems, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_scale));

    // Host reference.
    std::vector<uint8_t> ref_out(out_elems, 0), ref_scale(scale_elems, 0);
    const int            BLK = MXFP8_BLOCK_SIZE;
    if (is_rowwise) {
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t nb = 0; nb < scale_N; ++nb) {
                float amax = 0.f;
                for (int j = 0; j < BLK; ++j) {
                    int64_t c = nb * BLK + j;
                    float   v = (c < N) ? f_in[r * N + c] : 0.f;
                    amax      = fmaxf(amax, fabsf(v));
                }
                float   sn;
                uint8_t e8;
                host_tile_scale(amax, mbits, tmax, sn, e8);
                ref_scale[r * scale_N + nb] = e8;
                for (int j = 0; j < BLK; ++j) {
                    int64_t c = nb * BLK + j;
                    if (c < N_pad) {
                        float v                = (c < N) ? f_in[r * N + c] : 0.f;
                        ref_out[r * N_pad + c] = host_to_fp8<E5M2>(v, sn);
                    }
                }
            }
        }
    } else {
        for (int64_t c = 0; c < N; ++c) {
            for (int64_t mb = 0; mb < scale_N; ++mb) {
                float amax = 0.f;
                for (int j = 0; j < BLK; ++j) {
                    int64_t r = mb * BLK + j;
                    float   v = (r < M) ? f_in[r * N + c] : 0.f;
                    amax      = fmaxf(amax, fabsf(v));
                }
                float   sn;
                uint8_t e8;
                host_tile_scale(amax, mbits, tmax, sn, e8);
                ref_scale[c * scale_N + mb] = e8;
                for (int j = 0; j < BLK; ++j) {
                    int64_t r = mb * BLK + j;
                    if (r < M_pad) {
                        float v                = (r < M) ? f_in[r * N + c] : 0.f;
                        ref_out[c * M_pad + r] = host_to_fp8<E5M2>(v, sn);
                    }
                }
            }
        }
    }

    // Compare.
    size_t  out_mismatch = 0, scale_mismatch = 0;
    int64_t first_out = -1, first_scale = -1;
    for (size_t i = 0; i < out_elems; ++i)
        if (dev_out[i] != ref_out[i]) {
            if (first_out < 0)
                first_out = static_cast<int64_t>(i);
            ++out_mismatch;
        }
    for (size_t i = 0; i < scale_elems; ++i)
        if (dev_scale[i] != ref_scale[i]) {
            if (first_scale < 0)
                first_scale = static_cast<int64_t>(i);
            ++scale_mismatch;
        }

    const bool ok = (out_mismatch == 0 && scale_mismatch == 0);
    printf("%-7s -> %-5s | %6d x %-6d | %-7s | fp8 %8zu/%-10zu | scale %6zu/%-8zu | %s\n",
           itype_name, otype_name, M, N, (is_rowwise ? "rowwise" : "colwise"), out_mismatch,
           out_elems, scale_mismatch, scale_elems, ok ? "PASS" : "FAIL");
    if (!ok) {
        if (first_out >= 0)
            printf("    first fp8 diff @ %ld: dev=0x%02X ref=0x%02X\n", (long) first_out,
                   dev_out[first_out], ref_out[first_out]);
        if (first_scale >= 0)
            printf("    first scale diff @ %ld: dev=0x%02X ref=0x%02X\n", (long) first_scale,
                   dev_scale[first_scale], ref_scale[first_scale]);
    }
    return ok;
}

static bool verify_dispatch(int M, int N, int axis, bool in_fp16, bool dest_e5m2) {
    if (!in_fp16 && !dest_e5m2)
        return verify_bitwise<dtype::bfloat16, dtype::float8_e4m3>("bf16", "e4m3", M, N, axis);
    if (!in_fp16 && dest_e5m2)
        return verify_bitwise<dtype::bfloat16, dtype::float8_e5m2>("bf16", "e5m2", M, N, axis);
    if (in_fp16 && !dest_e5m2)
        return verify_bitwise<dtype::float16, dtype::float8_e4m3>("fp16", "e4m3", M, N, axis);
    return verify_bitwise<dtype::float16, dtype::float8_e5m2>("fp16", "e5m2", M, N, axis);
}

// dtype string -> (input_is_fp16, dest e5m2). Returns false if unrecognized.
static bool parse_dtype(const std::string &s, bool &in_fp16, bool &dest_e5m2) {
    std::string t = s;
    in_fp16       = false;
    if (t.rfind("fp16:", 0) == 0) {
        in_fp16 = true;
        t       = t.substr(5);
    } else if (t.rfind("bf16:", 0) == 0) {
        t = t.substr(5);
    }
    if (t == "e4m3") {
        dest_e5m2 = false;
        return true;
    }
    if (t == "e5m2") {
        dest_e5m2 = true;
        return true;
    }
    return false;
}

static void dispatch(int M, int N, int axis, bool use_2d_block, int iters, int warmup, bool in_fp16,
                     bool dest_e5m2) {
    if (!in_fp16 && !dest_e5m2)
        run_and_print<dtype::bfloat16, dtype::float8_e4m3>("bf16", "e4m3", M, N, axis, use_2d_block,
                                                           iters, warmup);
    else if (!in_fp16 && dest_e5m2)
        run_and_print<dtype::bfloat16, dtype::float8_e5m2>("bf16", "e5m2", M, N, axis, use_2d_block,
                                                           iters, warmup);
    else if (in_fp16 && !dest_e5m2)
        run_and_print<dtype::float16, dtype::float8_e4m3>("fp16", "e4m3", M, N, axis, use_2d_block,
                                                          iters, warmup);
    else
        run_and_print<dtype::float16, dtype::float8_e5m2>("fp16", "e5m2", M, N, axis, use_2d_block,
                                                          iters, warmup);
}

int main(int argc, char **argv) {
    int device = 0;
    HIP_CHECK(hipSetDevice(device));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, device));
    printf("# Device: %s (gcnArch %s)\n", prop.name, prop.gcnArchName);

    const int warmup = 20;

    // Bitwise precision test mode: `./bench_quantize_mxfp8 check [M N [axis]]`.
    if (argc >= 2 && std::string(argv[1]) == "check") {
        printf("# Bitwise precision test (device vs host reference, 1D scaling)\n");
        printf("%-7s    %-5s | %-15s | %-7s | %-20s | %-16s | %s\n", "in", "out", "shape", "mode",
               "fp8 mismatch", "scale mismatch", "result");
        bool all_ok = true;
        if (argc >= 4) {
            const int M = std::atoi(argv[2]);
            const int N = std::atoi(argv[3]);
            for (int axis : {1, 0}) {
                all_ok &= verify_dispatch(M, N, axis, /*in_fp16=*/false, /*dest_e5m2=*/false);
                all_ok &= verify_dispatch(M, N, axis, /*in_fp16=*/false, /*dest_e5m2=*/true);
            }
        } else {
            // Llama3-8B shapes + a couple of unaligned shapes (exercise padding).
            const int shapes[][2] = {
                {6144, 4096}, {4096, 4096},  {28672, 4096}, {4096, 14336},
                {4096, 4096}, {4096, 14336}, {100, 256},    {130, 4096},
            };
            for (auto &sh : shapes) {
                for (int axis : {1, 0}) {
                    all_ok &= verify_dispatch(sh[0], sh[1], axis, false, false);
                    all_ok &= verify_dispatch(sh[0], sh[1], axis, false, true);
                }
            }
        }
        printf("# %s\n", all_ok ? "ALL PASS" : "SOME FAILED");
        return all_ok ? 0 : 1;
    }

    if (argc >= 3) {
        const int   M            = std::atoi(argv[1]);
        const int   N            = std::atoi(argv[2]);
        const int   axis         = (argc >= 4) ? std::atoi(argv[3]) : 1;
        const bool  use_2d_block = (argc >= 5) ? (std::atoi(argv[4]) != 0) : false;
        const int   iters        = (argc >= 6) ? std::atoi(argv[5]) : 100;
        std::string dtype_s      = (argc >= 7) ? argv[6] : "e4m3";

        bool in_fp16 = false, dest_e5m2 = false;
        if (!parse_dtype(dtype_s, in_fp16, dest_e5m2)) {
            fprintf(stderr, "Unknown dtype '%s' (use e4m3|e5m2, optional fp16:/bf16: prefix)\n",
                    dtype_s.c_str());
            return 1;
        }
        printf("# iters=%d warmup=%d\n", iters, warmup);
        printf("%-7s    %-5s | %-15s | %-7s | %-4s | %-10s | %-15s | %-14s | %-10s\n", "in", "out",
               "shape", "mode", "2d", "traffic", "avg", "min", "bw");
        dispatch(M, N, axis, use_2d_block, iters, warmup, in_fp16, dest_e5m2);
        return 0;
    }

    // Default sweep: Llama3-8B GEMM shapes, 1D (per-group) scaling only.
    const int iters = 100;
    printf("# iters=%d warmup=%d (Llama3-8B shapes, bf16->e4m3, 1D scaling)\n", iters, warmup);
    printf("%-7s    %-5s | %-15s | %-7s | %-4s | %-10s | %-15s | %-14s | %-10s\n", "in", "out",
           "shape", "mode", "2d", "traffic", "avg", "min", "bw");

    // Llama3-8B (hidden=4096, intermediate=14336, qkv_out=6144 [q4096 + kv2048]).
    // T = example token count (batch * seq) for activation quantization.
    const int T           = 4096;
    const int shapes[][2] = {
        // ---- weights [out_features, in_features] ----
        {6144, 4096},  // qkv_proj
        {4096, 4096},  // o_proj
        {28672, 4096}, // gate_up_proj (2 x 14336)
        {4096, 14336}, // down_proj
        // ---- activations [tokens, in_features] ----
        {T, 4096},  // attn-in / mlp-in
        {T, 14336}, // down_proj input
    };
    for (auto &sh : shapes) {
        for (int axis : {1, 0}) {
            dispatch(sh[0], sh[1], axis, /*use_2d_block=*/false, iters, warmup, /*in_fp16=*/false,
                     /*dest_e5m2=*/false);
        }
    }
    return 0;
}
