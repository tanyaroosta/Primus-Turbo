// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// See LICENSE for license information.

/*
 * MXFP8 Quantization Kernel (CUDA/HIP)
 * =========================================
 *
 * This kernel performs fused casting to MXFP8 format with optional transpose,
 * supporting both rowwise and colwise quantization.
 *
 * Block/Tile Structure:
 *   - Block size: 128x32 (BLOCK_M x BLOCK_N)
 *   - MXFP8 tile: 32x32 elements per quantization block
 *   - Thread block: 256 threads (4 warps of 64 threads each)
 *
 * Memory Layout:
 *   - Input: bfloat16 or half matrix (M x N)
 *   - Rowwise output: FP8 (M x N) + E8M0 scales (M x N/32)
 *   - Colwise output: FP8 (N x M) + E8M0 scales (N x M/32)
 */

#include "primus_turbo/common.h"
#include "primus_turbo/device/quant_utils.cuh"
#include "primus_turbo/device/reduce.cuh"
#include "primus_turbo/device/shuffle.cuh"
#include "primus_turbo/device/utils.cuh"
#include "primus_turbo/memory_pack.h"
#include "primus_turbo/quantization.h"

namespace primus_turbo {

using namespace primus_turbo::dtype;
using namespace primus_turbo::detail;

// ============================================================================
// CONSTANTS - Block and Tile Dimensions
// ============================================================================

// Hardware architecture parameters
constexpr int WARP_SIZE = THREADS_PER_WARP; // AMD wavefront size

// Tile dimensions for main kernel loop. Overridable at compile time (e.g. for
// autotuning sweeps) via -DMXFP8_BLOCK_M / -DMXFP8_BLOCK_N. Must be multiples of
// MXFP8_BLOCK_SIZE (32).
// Default 32x128: a block spans 128 contiguous columns (the inner, row-major
// dimension), which maximizes DRAM/L2 read contiguity. Autotuned on gfx1250
// (8192x8192: rowwise +13%, colwise +5% vs the old 128x32).
#ifndef MXFP8_BLOCK_M
#define MXFP8_BLOCK_M 32
#endif
#ifndef MXFP8_BLOCK_N
#define MXFP8_BLOCK_N 128
#endif
constexpr int BLOCK_M = MXFP8_BLOCK_M; // rows per thread block
constexpr int BLOCK_N = MXFP8_BLOCK_N; // cols per thread block

// Derived tile counts
constexpr int NUM_CHUNKS_M = BLOCK_M / MXFP8_BLOCK_SIZE;
constexpr int NUM_CHUNKS_N = BLOCK_N / MXFP8_BLOCK_SIZE;
constexpr int TOTAL_CHUNKS = NUM_CHUNKS_M * NUM_CHUNKS_N;

// One warp owns exactly one 32x32 chunk -> WARPS_PER_BLOCK == TOTAL_CHUNKS, so
// no warp is idle on any wavefront width or block shape. THREADS_PER_BLOCK is
// the device-pass value (drives __launch_bounds__ / smem sizing); the host
// launch computes the matching count at runtime.
constexpr int THREADS_PER_BLOCK = TOTAL_CHUNKS * WARP_SIZE;
constexpr int WARPS_PER_BLOCK   = TOTAL_CHUNKS;

inline int quantize_mxfp8_threads_per_block() {
    return TOTAL_CHUNKS * warp_size();
}

// Thread work distribution within 32-element rows
constexpr int ELEMS_PER_THREAD = 4; // Elements per thread
constexpr int THREADS_PER_ROW =
    MXFP8_BLOCK_SIZE / ELEMS_PER_THREAD; // Threads cooperating on one row

// Shared memory optimization
constexpr int SMEM_PADDING = 2; // Padding to avoid bank conflicts

/*
 * MXFP8 Single-Direction Quantization Kernel
 * ----------------------------------------------
 * Supports rowwise (horizontal) or colwise (vertical) quantization,
 * selected at compile-time via the MODE template parameter.
 *
 * Template Parameters (compile-time):
 *   IType:          Data type of input (float16 or bfloat16)
 *   OType:          Data type of output (float8_e5m2 or float8_e4m3)
 *   MODE:           QuantizeMode::ROWWISE or QuantizeMode::COLWISE
 *   USE_2D_BLOCK:   Use 2D block (tile-level) r_amax reduction for scale computation
 *
 * Rowwise mode:  reads from registers horizontally, stores FP8 in row-major layout.
 * Colwise mode:  reads from shared memory (transposed), stores FP8 in col-major layout.
 */
template <typename IType, typename OType, QuantizeMode MODE, bool USE_2D_BLOCK = false>
__global__ __launch_bounds__(THREADS_PER_BLOCK, 4) void quantize_mxfp8_kernel(
    const IType *__restrict__ input, OType *__restrict__ out_fp8, uint8_t *__restrict__ out_scale,
    const int M, const int N, const int M_pad, const int N_pad, const int scale_stride,
    const int scale_N, const int scale_M_pad, const int scale_N_pad, const bool shuffle_out,
    const bool shuffle_scale) {
    // ========================================================================
    // Thread and Block Identification
    // ========================================================================
    constexpr bool kIsHalf    = std::is_same_v<IType, dtype::float16>;
    constexpr bool kIsRowwise = (MODE == QuantizeMode::ROWWISE);

    // Wide access: 8 elements/thread => 16B (uint4) loads + 8B (uint64) FP8
    // stores, and on gfx1250 the native 8-wide cvt (no wasted lanes). Local to
    // this kernel; the dual kernel keeps the 4-wide layout.
    constexpr int EPT = 8;                      // elements per thread
    constexpr int TPR = MXFP8_BLOCK_SIZE / EPT; // threads cooperating on one row (=4)
    constexpr int RPP = WARP_SIZE / TPR;        // rows processed per pass
    constexpr int PPT = MXFP8_BLOCK_SIZE / RPP; // passes per 32x32 tile

    const int tid           = threadIdx.x;
    const int warp_id       = tid / WARP_SIZE;
    const int lane_id       = tid % WARP_SIZE;
    const int row_in_warp   = lane_id / TPR;
    const int thread_in_row = lane_id % TPR;

    const int block_m = blockIdx.x;
    const int block_n = blockIdx.y;
    const int base_m  = block_m * BLOCK_M;
    const int base_n  = block_n * BLOCK_N;

    // FP8: 1 byte per element. Output stride is the padded dimension.
    const int output_packed_stride = kIsRowwise ? N_pad : M_pad;

    constexpr int TOTAL_CHUNKS = NUM_CHUNKS_M * NUM_CHUNKS_N;

    // Shared memory for colwise transposed reads (minimized for rowwise mode)
    constexpr int       s_tile_DEPTH = kIsRowwise ? 1 : (MXFP8_BLOCK_SIZE + SMEM_PADDING);
    __shared__ uint16_t s_tile[WARPS_PER_BLOCK][MXFP8_BLOCK_SIZE][s_tile_DEPTH];

    const auto *input_u16 = reinterpret_cast<const uint16_t *>(input);

    // Load this thread's 8 raw bf16/fp16 elements of row `global_row` into a
    // uint4 (zero-padded out of bounds). Used directly for the colwise LDS
    // transpose, and unpacked to floats for rowwise.
    auto load8_raw = [&](int global_row, int global_col) -> uint4 {
        uint4 p = {0, 0, 0, 0};
        if (global_row >= M)
            return p;
        const int64_t off = static_cast<int64_t>(global_row) * N + global_col;
        if (global_col + EPT - 1 < N) {
            p = __ldg(reinterpret_cast<const uint4 *>(&input_u16[off]));
        } else {
            uint16_t e[EPT] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < EPT; ++i)
                if (global_col + i < N)
                    e[i] = __ldg(&input_u16[off + i]);
            __builtin_memcpy(&p, e, sizeof(p));
        }
        return p;
    };

    // ========================================================================
    // Main Loop - Each Warp Processes One 32x32 Chunk Independently
    // ========================================================================
    for (int round = 0; round < TOTAL_CHUNKS; round += WARPS_PER_BLOCK) {
        const int chunk_index = round + warp_id;
        if (chunk_index >= TOTAL_CHUNKS)
            break;

        const int chunk_m = chunk_index / NUM_CHUNKS_N;
        const int chunk_n = chunk_index % NUM_CHUNKS_N;
        const int tile_m  = base_m + chunk_m * MXFP8_BLOCK_SIZE;
        const int tile_n  = base_n + chunk_n * MXFP8_BLOCK_SIZE;

        // ================================================================
        // Load Tile: Global → registers (rowwise) or LDS transpose (colwise)
        // ================================================================
        float r_vals[PPT][EPT];

        if constexpr (kIsRowwise) {
            const int col_base   = thread_in_row * EPT;
            const int global_col = tile_n + col_base;
#pragma unroll
            for (int pass = 0; pass < PPT; pass++) {
                const int global_row = tile_m + pass * RPP + row_in_warp;
                uint4     p          = load8_raw(global_row, global_col);
                uint64_t  lo, hi;
                __builtin_memcpy(&lo, &p.x, 8);
                __builtin_memcpy(&hi, &p.z, 8);
                packed_uint16x4_to_floatx4<kIsHalf>(lo, r_vals[pass][0], r_vals[pass][1],
                                                    r_vals[pass][2], r_vals[pass][3]);
                packed_uint16x4_to_floatx4<kIsHalf>(hi, r_vals[pass][4], r_vals[pass][5],
                                                    r_vals[pass][6], r_vals[pass][7]);
            }
        } else {
            // Colwise: raw load -> transposed LDS tile, then read columns back.
            const int col_base   = thread_in_row * EPT;
            const int global_col = tile_n + col_base;
#pragma unroll
            for (int pass = 0; pass < PPT; pass++) {
                const int local_row = pass * RPP + row_in_warp;
                uint4     p         = load8_raw(tile_m + local_row, global_col);
                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base + 0]) = p.x;
                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base + 2]) = p.y;
                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base + 4]) = p.z;
                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base + 6]) = p.w;
            }
            __syncthreads();

            const int row_base = thread_in_row * EPT;
#pragma unroll
            for (int pass = 0; pass < PPT; pass++) {
                const int local_col = pass * RPP + row_in_warp;
                const int gcol      = tile_n + local_col;
#pragma unroll
                for (int i = 0; i < EPT; ++i)
                    r_vals[pass][i] =
                        (gcol < N)
                            ? uint16_to_float<kIsHalf>(s_tile[warp_id][row_base + i][local_col])
                            : 0.f;
            }
        }

        // ================================================================
        // Step 1+2: per-pass amax (reduce over TPR=4 threads) + scale
        // ================================================================
        float   r_scale_native[PPT];
        uint8_t r_scale_e8m0[PPT];
        float   r_amax[PPT];
#pragma unroll
        for (int pass = 0; pass < PPT; pass++) {
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < EPT; ++i)
                a = fmaxf(a, fabsf(r_vals[pass][i]));
            r_amax[pass] = warp_reduce_max_4_dpp(a);
        }

        if constexpr (USE_2D_BLOCK) {
            float tile_amax = 0.f;
#pragma unroll
            for (int pass = 0; pass < PPT; pass++)
                tile_amax = fmaxf(tile_amax, r_amax[pass]);
            tile_amax = warp_reduce_max_all_dpp(tile_amax);
            float   sn;
            uint8_t e8;
            compute_tile_scale<OType>(tile_amax, sn, e8);
#pragma unroll
            for (int pass = 0; pass < PPT; pass++) {
                r_scale_native[pass] = sn;
                r_scale_e8m0[pass]   = e8;
            }
        } else {
#pragma unroll
            for (int pass = 0; pass < PPT; pass++)
                compute_tile_scale<OType>(r_amax[pass], r_scale_native[pass], r_scale_e8m0[pass]);
        }

        // ================================================================
        // Step 3: Quantize (8-wide) + Store FP8 (uint64) and Scale
        // ================================================================
#pragma unroll
        for (int pass = 0; pass < PPT; pass++) {
            uint64_t fp8x8 = cvt_f32x8_to_fp8x8<OType>(
                r_vals[pass][0], r_vals[pass][1], r_vals[pass][2], r_vals[pass][3], r_vals[pass][4],
                r_vals[pass][5], r_vals[pass][6], r_vals[pass][7], r_scale_native[pass]);

            if constexpr (kIsRowwise) {
                const int col_base   = thread_in_row * EPT;
                const int global_col = tile_n + col_base;
                const int global_row = tile_m + pass * RPP + row_in_warp;

                if (global_row < M) {
                    if (global_col < N_pad) {
                        if (shuffle_out) {
                            int idx0 = compute_shuffled_index<OType>(global_row, global_col,
                                                                     output_packed_stride);
                            int idx1 = compute_shuffled_index<OType>(global_row, global_col + 4,
                                                                     output_packed_stride);
                            *reinterpret_cast<uint32_t *>(out_fp8 + idx0) = (uint32_t) fp8x8;
                            *reinterpret_cast<uint32_t *>(out_fp8 + idx1) =
                                (uint32_t) (fp8x8 >> 32);
                        } else {
                            *reinterpret_cast<uint64_t *>(
                                out_fp8 + static_cast<int64_t>(global_row) * output_packed_stride +
                                global_col) = fp8x8;
                        }
                    }

                    if (thread_in_row == 0) {
                        int scale_col = block_n * NUM_CHUNKS_N + chunk_n;
                        if (shuffle_scale) {
                            if (global_row < scale_M_pad && scale_col < scale_N_pad) {
                                int scale_index =
                                    compute_shuffle_scale_index(global_row, scale_col, scale_N_pad);
                                out_scale[scale_index] =
                                    (scale_col < scale_N) ? r_scale_e8m0[pass] : E8M0_EXPONENT_BIAS;
                            }
                        } else {
                            if (scale_col < scale_N)
                                out_scale[global_row * scale_stride + scale_col] =
                                    r_scale_e8m0[pass];
                        }
                    }
                }

                if (shuffle_scale && thread_in_row == 0 && global_row >= M &&
                    global_row < scale_M_pad) {
                    int scale_col = block_n * NUM_CHUNKS_N + chunk_n;
                    if (scale_col < scale_N_pad) {
                        int scale_index =
                            compute_shuffle_scale_index(global_row, scale_col, scale_N_pad);
                        out_scale[scale_index] = E8M0_EXPONENT_BIAS;
                    }
                }
            } else {
                const int row_base        = thread_in_row * EPT;
                const int global_row_base = tile_m + row_base;
                const int local_col       = pass * RPP + row_in_warp;
                const int global_col      = tile_n + local_col;

                if (global_col < N) {
                    if (global_row_base < M_pad) {
                        if (shuffle_out) {
                            int idx0 = compute_shuffled_index<OType>(global_col, global_row_base,
                                                                     output_packed_stride);
                            int idx1 = compute_shuffled_index<OType>(
                                global_col, global_row_base + 4, output_packed_stride);
                            *reinterpret_cast<uint32_t *>(out_fp8 + idx0) = (uint32_t) fp8x8;
                            *reinterpret_cast<uint32_t *>(out_fp8 + idx1) =
                                (uint32_t) (fp8x8 >> 32);
                        } else {
                            *reinterpret_cast<uint64_t *>(
                                out_fp8 + static_cast<int64_t>(global_col) * output_packed_stride +
                                global_row_base) = fp8x8;
                        }
                    }

                    if (thread_in_row == 0) {
                        int scale_col = block_m * NUM_CHUNKS_M + chunk_m;
                        if (shuffle_scale) {
                            if (global_col < scale_M_pad && scale_col < scale_N_pad) {
                                int scale_index =
                                    compute_shuffle_scale_index(global_col, scale_col, scale_N_pad);
                                out_scale[scale_index] =
                                    (scale_col < scale_N) ? r_scale_e8m0[pass] : E8M0_EXPONENT_BIAS;
                            }
                        } else {
                            if (scale_col < scale_N)
                                out_scale[global_col * scale_stride + scale_col] =
                                    r_scale_e8m0[pass];
                        }
                    }
                }

                if (shuffle_scale && thread_in_row == 0 && global_col >= N &&
                    global_col < scale_M_pad) {
                    int scale_col = block_m * NUM_CHUNKS_M + chunk_m;
                    if (scale_col < scale_N_pad) {
                        int scale_index =
                            compute_shuffle_scale_index(global_col, scale_col, scale_N_pad);
                        out_scale[scale_index] = E8M0_EXPONENT_BIAS;
                    }
                }
            }
        }
    }
}

/*
 * MXFP8 Quantization Kernel with dual mode
 * ----------------------------------------------
 * Template Parameters (compile-time):
 *   IType:                                       Data type of input
 *   OType:                                       Data type of output
 *   ROWWISE_USE_2D_BLOCK / COLWISE_USE_2D_BLOCK: Use 2D block for r_amax reduction
 */
template <typename IType, typename OType, bool ROWWISE_USE_2D_BLOCK = false,
          bool COLWISE_USE_2D_BLOCK = false>
__global__ __launch_bounds__(THREADS_PER_BLOCK, 4) void quantize_mxfp8_dual_kernel(
    const IType *__restrict__ input, OType *__restrict__ rowwise_fp8,
    uint8_t *__restrict__ rowwise_scale, OType *__restrict__ colwise_fp8,
    uint8_t *__restrict__ colwise_scale, const int M, const int N, const int M_pad, const int N_pad,
    const int rowwise_scale_stride, const int colwise_scale_stride, const int rowwise_scale_N,
    const int rowwise_scale_M_pad, const int rowwise_scale_N_pad, const int colwise_scale_M,
    const int colwise_scale_N, const int colwise_scale_M_pad, const int colwise_scale_N_pad,
    const bool shuffle_rowwise, const bool shuffle_colwise, const bool shuffle_rowwise_scale,
    const bool shuffle_colwise_scale) {
    // ========================================================================
    // Thread and Block Identification
    // ========================================================================
    constexpr bool kIshalf = std::is_same_v<IType, dtype::float16>;

    const int tid     = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    // Within each warp: 8 rows, each processed by 8 threads
    const int row_in_warp   = lane_id / THREADS_PER_ROW;
    const int thread_in_row = lane_id % THREADS_PER_ROW;

    // Block indices in the grid
    const int block_m = blockIdx.x;
    const int block_n = blockIdx.y;

    // Base coordinates for this block's tile
    const int base_m = block_m * BLOCK_M;
    const int base_n = block_n * BLOCK_N;

    // FP8: 1 byte per element. Output stride is the padded dimension.
    // Rowwise: output is [M, N_pad], stride = N_pad
    // Colwise: output is [N, M_pad], stride = M_pad
    const int K_packed = N_pad;
    const int M_packed = M_pad;

    constexpr int ROWS_PER_PASS   = WARP_SIZE / THREADS_PER_ROW;
    constexpr int PASSES_PER_TILE = MXFP8_BLOCK_SIZE / ROWS_PER_PASS;
    constexpr int TOTAL_CHUNKS    = NUM_CHUNKS_M * NUM_CHUNKS_N;

    // ========================================================================
    // Shared Memory - Per-Warp 32x32 Tiles
    // ========================================================================
    __shared__ uint16_t s_tile[WARPS_PER_BLOCK][MXFP8_BLOCK_SIZE][MXFP8_BLOCK_SIZE + SMEM_PADDING];
    // LDS buffer for colwise FP8 write coalescing:
    // Layout: [N_chunk][column_within_chunk][m_chunk * 8 + thread_in_row]
    __shared__ uint32_t
        s_colwise_fp8[NUM_CHUNKS_N][MXFP8_BLOCK_SIZE][NUM_CHUNKS_M * THREADS_PER_ROW];
    // LDS buffer for colwise scale write coalescing.
    // Layout: [N_chunk][column_within_chunk][m_chunk]
    __shared__ uint8_t s_colwise_scale[NUM_CHUNKS_N][MXFP8_BLOCK_SIZE][NUM_CHUNKS_M];

    // ========================================================================
    // Main Loop - Each Warp Processes One 32x32 Chunk Independently
    // ========================================================================
    // 4 warps process 4 chunks in parallel.
    for (int round = 0; round < TOTAL_CHUNKS; round += WARPS_PER_BLOCK) {
        const int chunk_idx = round + warp_id;
        if (chunk_idx >= TOTAL_CHUNKS)
            break;

        const int chunk_m = chunk_idx / NUM_CHUNKS_N;
        const int chunk_n = chunk_idx % NUM_CHUNKS_N;
        const int tile_m  = base_m + chunk_m * MXFP8_BLOCK_SIZE;
        const int tile_n  = base_n + chunk_n * MXFP8_BLOCK_SIZE;

        // ================================================================
        // Load Tile: Global → smem + packed regs
        // ================================================================
        uint64_t r_tile[PASSES_PER_TILE];

        {
            const auto *input_u16  = reinterpret_cast<const uint16_t *>(input);
            const int   col_base   = thread_in_row * ELEMS_PER_THREAD;
            const int   global_col = tile_n + col_base;

#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_row = tile_m + local_row;

                uint64_t packed = 0;
                if (global_row < M) {
                    const int64_t row_offset = static_cast<int64_t>(global_row) * N + global_col;
                    if (global_col + ELEMS_PER_THREAD - 1 < N) {
                        packed = __ldg(reinterpret_cast<const uint64_t *>(&input_u16[row_offset]));
                    } else {
                        uint16_t s0 = (global_col < N) ? __ldg(&input_u16[row_offset]) : 0;
                        uint16_t s1 = (global_col + 1 < N) ? __ldg(&input_u16[row_offset + 1]) : 0;
                        uint16_t s2 = (global_col + 2 < N) ? __ldg(&input_u16[row_offset + 2]) : 0;
                        uint16_t s3 = (global_col + 3 < N) ? __ldg(&input_u16[row_offset + 3]) : 0;
                        packed = (uint64_t) s0 | ((uint64_t) s1 << 16) | ((uint64_t) s2 << 32) |
                                 ((uint64_t) s3 << 48);
                    }
                }

                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base]) =
                    (uint32_t) packed;
                *reinterpret_cast<uint32_t *>(&s_tile[warp_id][local_row][col_base + 2]) =
                    (uint32_t) (packed >> 32);

                r_tile[pass] = packed;
            }
        }

        // ================================================================
        // Rowwise Quantization (Horizontal Processing)
        // Step 1: Unpack values + compute per-row r_amax
        // ================================================================
        float r_rowwise_vals[PASSES_PER_TILE][ELEMS_PER_THREAD];
        float r_rowwise_amax[PASSES_PER_TILE];

        {
// Repeat PASSES_PER_TILE times for each warp
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int global_row = tile_m + pass * ROWS_PER_PASS + row_in_warp;

                r_rowwise_vals[pass][0] = r_rowwise_vals[pass][1] = r_rowwise_vals[pass][2] =
                    r_rowwise_vals[pass][3]                       = 0.f;
                r_rowwise_amax[pass]                              = 0.f;

                if (global_row < M) {
                    packed_uint16x4_to_floatx4<kIshalf>(
                        r_tile[pass], r_rowwise_vals[pass][0], r_rowwise_vals[pass][1],
                        r_rowwise_vals[pass][2], r_rowwise_vals[pass][3]);

                    float local_amax = fmaxf(
                        fmaxf(fabsf(r_rowwise_vals[pass][0]), fabsf(r_rowwise_vals[pass][1])),
                        fmaxf(fabsf(r_rowwise_vals[pass][2]), fabsf(r_rowwise_vals[pass][3])));
                    r_rowwise_amax[pass] = warp_reduce_max_8_dpp(local_amax);
                }
            }
        }

        // ================================================================
        // Rowwise Quantization (Horizontal Processing)
        // Step 2: Compute scale — per-row or per-tile (2D Block)
        // ================================================================
        float   r_rowwise_scale_native[PASSES_PER_TILE];
        uint8_t r_rowwise_scale_e8m0[PASSES_PER_TILE];

        if constexpr (ROWWISE_USE_2D_BLOCK) {
            float tile_amax = 0.f;
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                tile_amax = fmaxf(tile_amax, r_rowwise_amax[p]);
            tile_amax = warp_reduce_max_all_dpp(tile_amax);
            float   r_scale_native;
            uint8_t r_scale_e8m0;
            compute_tile_scale<OType>(tile_amax, r_scale_native, r_scale_e8m0);
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++) {
                r_rowwise_scale_native[p] = r_scale_native;
                r_rowwise_scale_e8m0[p]   = r_scale_e8m0;
            }
        } else {
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                compute_tile_scale<OType>(r_rowwise_amax[p], r_rowwise_scale_native[p],
                                          r_rowwise_scale_e8m0[p]);
        }

        // ================================================================
        // Rowwise Quantization (Horizontal Processing)
        // Step 3: Quantize from regs + Store FP8 / Scale
        // ================================================================
        {
            const int col_base   = thread_in_row * ELEMS_PER_THREAD;
            const int global_col = tile_n + col_base;

// Repeat PASSES_PER_TILE times for each warp
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_row  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_row = tile_m + local_row;

                if (global_row < M) {
                    uint32_t fp8x4;
                    fp8x4 = cvt_f32x4_to_fp8x4<OType>(
                        r_rowwise_vals[pass][0], r_rowwise_vals[pass][1], r_rowwise_vals[pass][2],
                        r_rowwise_vals[pass][3], r_rowwise_scale_native[pass]);

                    if (global_col < N_pad) {
                        if (shuffle_rowwise) {
                            int shuffled_idx =
                                compute_shuffled_index<OType>(global_row, global_col, K_packed);
                            *reinterpret_cast<uint32_t *>(rowwise_fp8 + shuffled_idx) = fp8x4;
                        } else {
                            *reinterpret_cast<uint32_t *>(
                                rowwise_fp8 + static_cast<int64_t>(global_row) * K_packed +
                                global_col) = fp8x4;
                        }
                    }

                    if (thread_in_row == 0) {
                        int scale_col = block_n * NUM_CHUNKS_N + chunk_n;
                        if (shuffle_rowwise_scale) {
                            if (scale_col < rowwise_scale_N && global_row < rowwise_scale_M_pad &&
                                scale_col < rowwise_scale_N_pad) {
                                int idx = compute_shuffle_scale_index(global_row, scale_col,
                                                                      rowwise_scale_N_pad);
                                rowwise_scale[idx] = r_rowwise_scale_e8m0[pass];
                            }
                        } else {
                            if (scale_col < rowwise_scale_N) {
                                rowwise_scale[global_row * rowwise_scale_stride + scale_col] =
                                    r_rowwise_scale_e8m0[pass];
                            }
                        }
                    }
                }
            }
        }

        // Colwise quantization read val from smem. Need  wait smem write to finish.
        __syncthreads();

        // ================================================================
        // Colwise Quantization (Vertical Processing)
        // Step 1: Read smem (transposed) + compute per-col r_amax
        // ================================================================
        float r_colwise_vals[PASSES_PER_TILE][ELEMS_PER_THREAD];
        float r_colwise_amax[PASSES_PER_TILE];

        {
            const int row_base = thread_in_row * ELEMS_PER_THREAD;

// Repeat PASSES_PER_TILE times for each warp
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_col  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_col = tile_n + local_col;

                r_colwise_vals[pass][0] = r_colwise_vals[pass][1] = r_colwise_vals[pass][2] =
                    r_colwise_vals[pass][3]                       = 0.f;
                r_colwise_amax[pass]                              = 0.f;

                if (global_col < N) {
                    r_colwise_vals[pass][0] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base][local_col]);
                    r_colwise_vals[pass][1] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base + 1][local_col]);
                    r_colwise_vals[pass][2] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base + 2][local_col]);
                    r_colwise_vals[pass][3] =
                        uint16_to_float<kIshalf>(s_tile[warp_id][row_base + 3][local_col]);

                    float local_amax = fmaxf(
                        fmaxf(fabsf(r_colwise_vals[pass][0]), fabsf(r_colwise_vals[pass][1])),
                        fmaxf(fabsf(r_colwise_vals[pass][2]), fabsf(r_colwise_vals[pass][3])));
                    r_colwise_amax[pass] = warp_reduce_max_8_dpp(local_amax);
                }
            }
        }

        // ================================================================
        // Colwise Quantization (Vertical Processing)
        // Step 2: Compute scale — per-col or per-tile (2D Block)
        // ================================================================
        float   r_colwise_scale_native[PASSES_PER_TILE];
        uint8_t r_colwise_scale_e8m0[PASSES_PER_TILE];

        if constexpr (COLWISE_USE_2D_BLOCK) {
            float tile_amax = 0.f;
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                tile_amax = fmaxf(tile_amax, r_colwise_amax[p]);
            tile_amax = warp_reduce_max_all_dpp(tile_amax);
            float   r_scale_native;
            uint8_t r_scale_e8m0;
            compute_tile_scale<OType>(tile_amax, r_scale_native, r_scale_e8m0);
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++) {
                r_colwise_scale_native[p] = r_scale_native;
                r_colwise_scale_e8m0[p]   = r_scale_e8m0;
            }
        } else {
#pragma unroll
            for (int p = 0; p < PASSES_PER_TILE; p++)
                compute_tile_scale<OType>(r_colwise_amax[p], r_colwise_scale_native[p],
                                          r_colwise_scale_e8m0[p]);
        }

        // ================================================================
        // Colwise Quantization (Vertical Processing)
        // Step 3: Quantize from regs + Store FP8 / Scale
        // ================================================================
        {
            const int row_base        = thread_in_row * ELEMS_PER_THREAD;
            const int global_row_base = tile_m + row_base;

// Repeat PASSES_PER_TILE times for each warp
#pragma unroll
            for (int pass = 0; pass < PASSES_PER_TILE; pass++) {
                const int local_col  = pass * ROWS_PER_PASS + row_in_warp;
                const int global_col = tile_n + local_col;

                if (global_col < N) {
                    // Convert packed FP32 to FP8
                    uint32_t fp8x4 = cvt_f32x4_to_fp8x4<OType>(
                        r_colwise_vals[pass][0], r_colwise_vals[pass][1], r_colwise_vals[pass][2],
                        r_colwise_vals[pass][3], r_colwise_scale_native[pass]);

                    if (global_row_base < M_pad) {
                        if (shuffle_colwise) {
                            int shuffled_idx = compute_shuffled_index<OType>(
                                global_col, global_row_base, M_packed);
                            *reinterpret_cast<uint32_t *>(colwise_fp8 + shuffled_idx) = fp8x4;
                        } else {
                            s_colwise_fp8[chunk_n][pass * ROWS_PER_PASS + row_in_warp]
                                         [chunk_m * THREADS_PER_ROW + thread_in_row] = fp8x4;
                        }
                    }

                    if (thread_in_row == 0) {
                        int scale_col = block_m * NUM_CHUNKS_M + chunk_m;
                        if (shuffle_colwise_scale) {
                            if (scale_col < colwise_scale_N && global_col < colwise_scale_M_pad &&
                                scale_col < colwise_scale_N_pad) {
                                int idx = compute_shuffle_scale_index(global_col, scale_col,
                                                                      colwise_scale_N_pad);
                                colwise_scale[idx] = r_colwise_scale_e8m0[pass];
                            }
                        } else {
                            s_colwise_scale[chunk_n][pass * ROWS_PER_PASS + row_in_warp][chunk_m] =
                                (scale_col < colwise_scale_N) ? r_colwise_scale_e8m0[pass]
                                                              : E8M0_EXPONENT_BIAS;
                        }
                    }
                }
            }
        }
    }

    // ========================================================================
    // Coalesced Colwise FP8/Scale Write-out from LDS Buffer (non-shuffle path)
    // ========================================================================
    {
        if (!shuffle_colwise || !shuffle_colwise_scale) {
            __syncthreads();
        }

        if (!shuffle_colwise_scale) {
            constexpr int SCALE_ITEMS = NUM_CHUNKS_N * MXFP8_BLOCK_SIZE * NUM_CHUNKS_M;
            static_assert(SCALE_ITEMS <= THREADS_PER_BLOCK,
                          "Scale write mapping expects <= one item per thread");
            if (tid < SCALE_ITEMS) {
                const int n_chunk      = tid / (MXFP8_BLOCK_SIZE * NUM_CHUNKS_M);
                const int local_tid    = tid % (MXFP8_BLOCK_SIZE * NUM_CHUNKS_M);
                const int col_in_chunk = local_tid / NUM_CHUNKS_M;
                const int m_chunk      = local_tid % NUM_CHUNKS_M;

                const int global_col = base_n + n_chunk * MXFP8_BLOCK_SIZE + col_in_chunk;
                const int scale_col  = block_m * NUM_CHUNKS_M + m_chunk;

                if (scale_col < colwise_scale_N && global_col < N) {
                    const uint8_t scale_val = s_colwise_scale[n_chunk][col_in_chunk][m_chunk];
                    colwise_scale[global_col * colwise_scale_stride + scale_col] = scale_val;
                }
            }
        }

        if (!shuffle_colwise) {
            constexpr int ITEMS_PER_COL = NUM_CHUNKS_M * THREADS_PER_ROW;
            constexpr int SEGS_PER_COL  = ITEMS_PER_COL / 4; // uint4 segments per column
            static_assert(ITEMS_PER_COL % 4 == 0, "ITEMS_PER_COL must be divisible by 4");
            constexpr int TOTAL_SEGS = NUM_CHUNKS_N * MXFP8_BLOCK_SIZE * SEGS_PER_COL;

            // Grid-stride over all uint4 segments so the loop works for any block
            // size (e.g. wave32 launches 128 threads but there are 256 segments).
            for (int item = tid; item < TOTAL_SEGS; item += blockDim.x) {
                const int n_chunk      = item / (MXFP8_BLOCK_SIZE * SEGS_PER_COL);
                const int local_tid    = item % (MXFP8_BLOCK_SIZE * SEGS_PER_COL);
                const int col_in_chunk = local_tid / SEGS_PER_COL;
                const int seg          = local_tid % SEGS_PER_COL;

                const int global_col = base_n + n_chunk * MXFP8_BLOCK_SIZE + col_in_chunk;
                if (global_col < N) {
                    const uint4 data = *reinterpret_cast<const uint4 *>(
                        &s_colwise_fp8[n_chunk][col_in_chunk][seg * 4]);
                    const int row_start = base_m + seg * (4 * ELEMS_PER_THREAD);
                    if (row_start < M_pad) {
                        *reinterpret_cast<uint4 *>(
                            colwise_fp8 + static_cast<int64_t>(global_col) * M_packed + row_start) =
                            data;
                    }
                }
            }
        }
    }
}

template <typename IType, typename OType>
void quantize_mxfp8_dual_impl(const IType *input, OType *rowwise_output, uint8_t *rowwise_scale,
                              OType *colwise_output, uint8_t *colwise_scale, int M, int N,
                              int M_pad, int N_pad, int rowwise_scale_stride,
                              int colwise_scale_stride, int rowwise_scale_N,
                              int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M,
                              int colwise_scale_N, int colwise_scale_M_pad, int colwise_scale_N_pad,
                              ScalingRecipe rowwise_recipe, ScalingRecipe colwise_recipe,
                              hipStream_t stream) {
    dim3 grid((M_pad + BLOCK_M - 1) / BLOCK_M, (N_pad + BLOCK_N - 1) / BLOCK_N);
    dim3 block(quantize_mxfp8_threads_per_block());

    PRIMUS_TURBO_CHECK(rowwise_recipe.use_rht == false, "MXFP8 not support RHT");
    PRIMUS_TURBO_CHECK(colwise_recipe.use_rht == false, "MXFP8 not support RHT");
    PRIMUS_TURBO_CHECK(rowwise_recipe.use_sr == false, "MXFP8 not support SR");
    PRIMUS_TURBO_CHECK(colwise_recipe.use_sr == false, "MXFP8 not support SR");

#define QUANTIZE_MXFP8_DUAL                                                                        \
    input, rowwise_output, rowwise_scale, colwise_output, colwise_scale, M, N, M_pad, N_pad,       \
        rowwise_scale_stride, colwise_scale_stride, rowwise_scale_N, rowwise_scale_M_pad,          \
        rowwise_scale_N_pad, colwise_scale_M, colwise_scale_N, colwise_scale_M_pad,                \
        colwise_scale_N_pad, rowwise_recipe.shuffle_out, colwise_recipe.shuffle_out,               \
        rowwise_recipe.shuffle_scale, colwise_recipe.shuffle_scale

#define QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(ROWWISE_USE_2D_BLOCK, COLWISE_USE_2D_BLOCK)              \
    quantize_mxfp8_dual_kernel<IType, OType, ROWWISE_USE_2D_BLOCK, COLWISE_USE_2D_BLOCK>           \
        <<<grid, block, 0, stream>>>(QUANTIZE_MXFP8_DUAL)

#define DISPATCH_QUANTIZE_MXFP8_DUAL_WITH_2D()                                                     \
    if (rowwise_recipe.use_2d_block) {                                                             \
        if (colwise_recipe.use_2d_block) {                                                         \
            QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(true, true);                                         \
        } else {                                                                                   \
            QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(true, false);                                        \
        }                                                                                          \
    } else {                                                                                       \
        if (colwise_recipe.use_2d_block) {                                                         \
            QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(false, true);                                        \
        } else {                                                                                   \
            QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL(false, false);                                       \
        }                                                                                          \
    }
    // launch kernel
    DISPATCH_QUANTIZE_MXFP8_DUAL_WITH_2D()

#undef DISPATCH_QUANTIZE_MXFP8_DUAL_WITH_2D
#undef QUANTIZE_MXFP8_DUAL_LAUNCH_KERNEL
#undef QUANTIZE_MXFP8_DUAL
}

template void quantize_mxfp8_dual_impl<dtype::float16, dtype::float8_e5m2>(
    const dtype::float16 *x, dtype::float8_e5m2 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e5m2 *colwise_output, uint8_t *colwise_scale, int M, int N, int M_pad, int N_pad,
    int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, ScalingRecipe rowwise_recipe,
    ScalingRecipe colwise_recipe, hipStream_t stream);
template void quantize_mxfp8_dual_impl<dtype::bfloat16, dtype::float8_e5m2>(
    const dtype::bfloat16 *x, dtype::float8_e5m2 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e5m2 *colwise_output, uint8_t *colwise_scale, int M, int N, int M_pad, int N_pad,
    int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, ScalingRecipe rowwise_recipe,
    ScalingRecipe colwise_recipe, hipStream_t stream);
template void quantize_mxfp8_dual_impl<dtype::float16, dtype::float8_e4m3>(
    const dtype::float16 *x, dtype::float8_e4m3 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e4m3 *colwise_output, uint8_t *colwise_scale, int M, int N, int M_pad, int N_pad,
    int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, ScalingRecipe rowwise_recipe,
    ScalingRecipe colwise_recipe, hipStream_t stream);
template void quantize_mxfp8_dual_impl<dtype::bfloat16, dtype::float8_e4m3>(
    const dtype::bfloat16 *x, dtype::float8_e4m3 *rowwise_output, uint8_t *rowwise_scale,
    dtype::float8_e4m3 *colwise_output, uint8_t *colwise_scale, int M, int N, int M_pad, int N_pad,
    int rowwise_scale_stride, int colwise_scale_stride, int rowwise_scale_N,
    int rowwise_scale_M_pad, int rowwise_scale_N_pad, int colwise_scale_M, int colwise_scale_N,
    int colwise_scale_M_pad, int colwise_scale_N_pad, ScalingRecipe rowwise_recipe,
    ScalingRecipe colwise_recipe, hipStream_t stream);

// ============================================================================
// Contiguous rowwise MXFP8 quantization (per-group scale, non-2D).
// ----------------------------------------------------------------------------
// One thread owns exactly one 32-element MX block (32 contiguous columns of a
// row). It reads the 32 values contiguously (4x uint4), computes amax serially
// (no cross-lane reduction needed since a whole block lives in one thread),
// converts to 32 FP8 and writes them contiguously. Consecutive threads handle
// consecutive blocks in memory, so the whole read/write stream is fully
// coalesced -- avoiding the 2D strided access of the chunk-tiled kernel (which
// profiled ~50% slower than a flat copy on gfx1250).
// ============================================================================
template <typename IType, typename OType>
__global__ void
quantize_mxfp8_rowwise_kernel(const IType *__restrict__ input, OType *__restrict__ out_fp8,
                              uint8_t *__restrict__ out_scale, const int M, const int N,
                              const int N_pad, const int scale_stride, const int scale_N,
                              const int scale_M_pad, const int scale_N_pad, const bool shuffle_out,
                              const bool shuffle_scale) {
    constexpr bool kIsHalf = std::is_same_v<IType, dtype::float16>;
    constexpr int  BLK     = MXFP8_BLOCK_SIZE; // 32 elements per MX block

    const int     CB    = N_pad / BLK;                     // col-blocks per row (== scale_N)
    const int     R     = shuffle_scale ? scale_M_pad : M; // rows to cover
    const int64_t total = static_cast<int64_t>(R) * CB;
    const auto   *in16  = reinterpret_cast<const uint16_t *>(input);

    // NOTE: one block per thread (not grouped). The non-shuffle scale store is
    // already coalesced -- thread idx writes out_scale[idx] (consecutive bytes),
    // which the hardware merges into one transaction. Processing multiple blocks
    // per thread to emit a wider scale store was measured ~3x SLOWER because it
    // cut the thread count (and thus latency-hiding parallelism) by that factor;
    // scale traffic is only ~1/32 of the output, so it is not worth it.
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(idx / CB);
        const int cb  = static_cast<int>(idx % CB);

        // Padding rows (only when shuffle_scale): write the BIAS scale and skip.
        if (row >= M) {
            if (cb < scale_N_pad)
                out_scale[compute_shuffle_scale_index(row, cb, scale_N_pad)] = E8M0_EXPONENT_BIAS;
            continue;
        }

        const int     col = cb * BLK;
        const int64_t off = static_cast<int64_t>(row) * N + col;

        float v[BLK];
        if (col + BLK - 1 < N) {
#pragma unroll
            for (int j = 0; j < BLK; j += 8) {
                uint4    p = __ldg(reinterpret_cast<const uint4 *>(&in16[off + j]));
                uint64_t lo, hi;
                __builtin_memcpy(&lo, &p.x, 8);
                __builtin_memcpy(&hi, &p.z, 8);
                packed_uint16x4_to_floatx4<kIsHalf>(lo, v[j], v[j + 1], v[j + 2], v[j + 3]);
                packed_uint16x4_to_floatx4<kIsHalf>(hi, v[j + 4], v[j + 5], v[j + 6], v[j + 7]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < BLK; ++i)
                v[i] = (col + i < N) ? uint16_to_float<kIsHalf>(__ldg(&in16[off + i])) : 0.f;
        }

        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < BLK; ++i)
            amax = fmaxf(amax, fabsf(v[i]));

        float   scale_native;
        uint8_t e8m0;
        compute_tile_scale<OType>(amax, scale_native, e8m0);

#pragma unroll
        for (int j = 0; j < BLK; j += 8) {
            uint64_t  o    = cvt_f32x8_to_fp8x8<OType>(v[j], v[j + 1], v[j + 2], v[j + 3], v[j + 4],
                                                       v[j + 5], v[j + 6], v[j + 7], scale_native);
            const int gcol = col + j;
            if (shuffle_out) {
                int i0 = compute_shuffled_index<OType>(row, gcol, N_pad);
                int i1 = compute_shuffled_index<OType>(row, gcol + 4, N_pad);
                *reinterpret_cast<uint32_t *>(out_fp8 + i0) = (uint32_t) o;
                *reinterpret_cast<uint32_t *>(out_fp8 + i1) = (uint32_t) (o >> 32);
            } else {
                *reinterpret_cast<uint64_t *>(out_fp8 + static_cast<int64_t>(row) * N_pad + gcol) =
                    o;
            }
        }

        if (shuffle_scale) {
            if (cb < scale_N_pad)
                out_scale[compute_shuffle_scale_index(row, cb, scale_N_pad)] =
                    (cb < scale_N) ? e8m0 : E8M0_EXPONENT_BIAS;
        } else {
            if (cb < scale_N)
                out_scale[static_cast<int64_t>(row) * scale_stride + cb] = e8m0;
        }
    }
}

// ============================================================================
// Register-transpose colwise MXFP8 quantization (per-group scale, non-2D).
// ----------------------------------------------------------------------------
// A warp owns a 32-col x 32-row tile. It loops over the 32 rows; on row r every
// lane reads one element (lane L -> column base_col+L), so each row read is a
// coalesced 64B burst and after 32 rows lane L holds its whole column in
// registers -- the transpose happens implicitly via the read mapping, with no
// LDS and no __syncthreads (avoiding the two-phase staging overhead). Lane L
// then computes amax over its column and writes 32 contiguous FP8 bytes down it.
// ============================================================================
template <typename IType, typename OType>
__global__ void
quantize_mxfp8_colwise_kernel(const IType *__restrict__ input, OType *__restrict__ out_fp8,
                              uint8_t *__restrict__ out_scale, const int M, const int N,
                              const int M_pad, const int scale_stride, const int scale_N,
                              const int scale_M_pad, const int scale_N_pad, const bool shuffle_out,
                              const bool shuffle_scale) {
    constexpr bool kIsHalf = std::is_same_v<IType, dtype::float16>;
    constexpr int  BLK     = MXFP8_BLOCK_SIZE; // 32

    const int     n_col_tiles = (N + BLK - 1) / BLK;
    const int     lane        = threadIdx.x % WARP_SIZE;
    const int64_t total_tiles = static_cast<int64_t>(M_pad / BLK) * n_col_tiles;
    const int64_t warp_base =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int64_t warp_step = (static_cast<int64_t>(gridDim.x) * blockDim.x) / WARP_SIZE;
    const auto   *in16      = reinterpret_cast<const uint16_t *>(input);

    for (int64_t warp_gid = warp_base; warp_gid < total_tiles; warp_gid += warp_step) {
        const int  row_block = static_cast<int>(warp_gid / n_col_tiles);
        const int  col_tile  = static_cast<int>(warp_gid % n_col_tiles);
        const int  base_row  = row_block * BLK;
        const int  col       = col_tile * BLK + lane; // this lane's column
        const bool col_ok    = col < N;

        // Build this lane's column (32 rows) via 32 coalesced per-row reads.
        float v[BLK];
#pragma unroll
        for (int r = 0; r < BLK; ++r) {
            const int gr = base_row + r;
            v[r]         = (col_ok && gr < M)
                               ? uint16_to_float<kIsHalf>(__ldg(&in16[static_cast<int64_t>(gr) * N + col]))
                               : 0.f;
        }

        float amax = 0.f;
#pragma unroll
        for (int r = 0; r < BLK; ++r)
            amax = fmaxf(amax, fabsf(v[r]));

        float   scale_native;
        uint8_t e8m0;
        compute_tile_scale<OType>(amax, scale_native, e8m0);

        if (col_ok) {
            const int stride = M_pad; // colwise output is [N, M_pad]
#pragma unroll
            for (int j = 0; j < BLK; j += 8) {
                uint64_t o = cvt_f32x8_to_fp8x8<OType>(v[j], v[j + 1], v[j + 2], v[j + 3], v[j + 4],
                                                       v[j + 5], v[j + 6], v[j + 7], scale_native);
                const int grow = base_row + j;
                if (shuffle_out) {
                    int i0 = compute_shuffled_index<OType>(col, grow, stride);
                    int i1 = compute_shuffled_index<OType>(col, grow + 4, stride);
                    *reinterpret_cast<uint32_t *>(out_fp8 + i0) = (uint32_t) o;
                    *reinterpret_cast<uint32_t *>(out_fp8 + i1) = (uint32_t) (o >> 32);
                } else {
                    *reinterpret_cast<uint64_t *>(out_fp8 + static_cast<int64_t>(col) * stride +
                                                  grow) = o;
                }
            }
        }

        if (shuffle_scale) {
            if (col < scale_M_pad && row_block < scale_N_pad)
                out_scale[compute_shuffle_scale_index(col, row_block, scale_N_pad)] =
                    (row_block < scale_N && col_ok) ? e8m0 : E8M0_EXPONENT_BIAS;
        } else if (col_ok && row_block < scale_N) {
            out_scale[static_cast<int64_t>(col) * scale_stride + row_block] = e8m0;
        }
    }
}

template <typename IType, typename OType>
void quantize_mxfp8_impl(const IType *input, OType *output, uint8_t *scale, QuantizeMode mode,
                         int M, int N, int M_pad, int N_pad, int scale_stride, int scale_N,
                         int scale_M_pad, int scale_N_pad, ScalingRecipe recipe,
                         hipStream_t stream) {
    dim3 grid((M_pad + BLOCK_M - 1) / BLOCK_M, (N_pad + BLOCK_N - 1) / BLOCK_N);
    dim3 block(quantize_mxfp8_threads_per_block());

    // Fast path: contiguous rowwise quant (per-group scale). One thread = one
    // 32-col block; work items = rows * CB.
    if (mode == QuantizeMode::ROWWISE && !recipe.use_2d_block) {
        const int      CB    = N_pad / MXFP8_BLOCK_SIZE;
        const int64_t  total = static_cast<int64_t>(recipe.shuffle_scale ? scale_M_pad : M) * CB;
        const int      blk   = 256;
        const int64_t  need  = (total + blk - 1) / blk;
        const unsigned gx    = static_cast<unsigned>(need < 65535 ? need : 65535);
        quantize_mxfp8_rowwise_kernel<IType, OType><<<dim3(gx), dim3(blk), 0, stream>>>(
            input, output, scale, M, N, N_pad, scale_stride, scale_N, scale_M_pad, scale_N_pad,
            recipe.shuffle_out, recipe.shuffle_scale);
        return;
    }

    // NOTE: colwise stays on the chunk-tiled kernel below -- it is the best of
    // the options tried on gfx1250 (8192x8192 GPU-side):
    //   tiled (uint4 reads + small-chunk LDS transpose) : ~3140 GB/s
    //   contiguous LDS staging (32xT slab, 2-phase)     : ~2120 GB/s (low occ.)
    //   register transpose (per-row gather, no LDS)     : ~1150 GB/s (2B loads)
    // The transpose's strided reads are intrinsic; wide reads + a small LDS
    // transpose with many warps in flight win over both staging and register/
    // shuffle transposes here.

    PRIMUS_TURBO_CHECK(recipe.use_rht == false, "MXFP8 not support RHT");
    PRIMUS_TURBO_CHECK(recipe.use_sr == false, "MXFP8 not support SR");

#define QUANTIZE_MXFP8_KERNEL_ARGS                                                                 \
    input, output, scale, M, N, M_pad, N_pad, scale_stride, scale_N, scale_M_pad, scale_N_pad,     \
        recipe.shuffle_out, recipe.shuffle_scale

#define QUANTIZE_MXFP8_LAUNCH_KERNEL(USE_2D_BLOCK)                                                 \
    if (mode == QuantizeMode::ROWWISE) {                                                           \
        quantize_mxfp8_kernel<IType, OType, QuantizeMode::ROWWISE, USE_2D_BLOCK>                   \
            <<<grid, block, 0, stream>>>(QUANTIZE_MXFP8_KERNEL_ARGS);                              \
    } else {                                                                                       \
        quantize_mxfp8_kernel<IType, OType, QuantizeMode::COLWISE, USE_2D_BLOCK>                   \
            <<<grid, block, 0, stream>>>(QUANTIZE_MXFP8_KERNEL_ARGS);                              \
    }

#define DISPATCH_QUANTIZE_MXFP8_WITH_2D()                                                          \
    if (recipe.use_2d_block) {                                                                     \
        QUANTIZE_MXFP8_LAUNCH_KERNEL(true);                                                        \
    } else {                                                                                       \
        QUANTIZE_MXFP8_LAUNCH_KERNEL(false);                                                       \
    }

    // launch kernel
    DISPATCH_QUANTIZE_MXFP8_WITH_2D()

#undef DISPATCH_QUANTIZE_MXFP8_WITH_2D
#undef QUANTIZE_MXFP8_LAUNCH_KERNEL
#undef QUANTIZE_MXFP8_KERNEL_ARGS
}

template void quantize_mxfp8_impl<dtype::float16, dtype::float8_e5m2>(
    const dtype::float16 *x, dtype::float8_e5m2 *output, uint8_t *scale, QuantizeMode mode, int M,
    int N, int M_pad, int N_pad, int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
    ScalingRecipe recipe, hipStream_t stream);
template void quantize_mxfp8_impl<dtype::bfloat16, dtype::float8_e5m2>(
    const dtype::bfloat16 *x, dtype::float8_e5m2 *output, uint8_t *scale, QuantizeMode mode, int M,
    int N, int M_pad, int N_pad, int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
    ScalingRecipe recipe, hipStream_t stream);
template void quantize_mxfp8_impl<dtype::float16, dtype::float8_e4m3>(
    const dtype::float16 *x, dtype::float8_e4m3 *output, uint8_t *scale, QuantizeMode mode, int M,
    int N, int M_pad, int N_pad, int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
    ScalingRecipe recipe, hipStream_t stream);
template void quantize_mxfp8_impl<dtype::bfloat16, dtype::float8_e4m3>(
    const dtype::bfloat16 *x, dtype::float8_e4m3 *output, uint8_t *scale, QuantizeMode mode, int M,
    int N, int M_pad, int N_pad, int scale_stride, int scale_N, int scale_M_pad, int scale_N_pad,
    ScalingRecipe recipe, hipStream_t stream);

} // namespace primus_turbo
