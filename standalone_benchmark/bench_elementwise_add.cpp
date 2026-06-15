// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Standalone peak-bandwidth probe via an elementwise add kernel (C = A + B).
// ==========================================================================
//
// This is a self-contained HIP program (NO project dependency at all). It is a
// STREAM-add style memory-bandwidth microbenchmark used to measure the
// achievable HBM bandwidth limit of the device (e.g. MI455 / gfx1250).
//
// Each element touches 3 * sizeof(T) bytes of DRAM traffic (2 loads + 1 store).
// The kernel is fully memory bound: vectorized 128-bit (float4) access with a
// grid-stride loop so a modest grid saturates the memory system.
//
// Build & run:
//   make bench_elementwise_add        # gfx1250 by default (make ARCH=... to override)
//   ./bench_elementwise_add           # default size sweep
//   ./bench_elementwise_add 268435456 300   # N_elements iters
// ---------------------------------------------------------------------------

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define HIP_CHECK(expr)                                                                            \
    do {                                                                                           \
        hipError_t _e = (expr);                                                                    \
        if (_e != hipSuccess) {                                                                    \
            fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

// Vectorized (128-bit) elementwise add with a grid-stride loop. Operating on
// float4 maximizes per-thread memory transaction width, which is what lets the
// kernel reach the DRAM bandwidth ceiling.
__global__ void add_vec4_kernel(const float4 *__restrict__ a, const float4 *__restrict__ b,
                                float4 *__restrict__ c, size_t n4) {
    size_t       idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        float4 av = a[i];
        float4 bv = b[i];
        float4 cv;
        cv.x = av.x + bv.x;
        cv.y = av.y + bv.y;
        cv.z = av.z + bv.z;
        cv.w = av.w + bv.w;
        c[i] = cv;
    }
}

// Tail kernel for the (few) trailing scalars when N is not a multiple of 4.
__global__ void add_scalar_tail(const float *a, const float *b, float *c, size_t start, size_t n) {
    size_t i = start + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}

struct BenchResult {
    double avg_ms;
    double min_ms;
    double gbps;
};

static BenchResult bench_add(size_t n, int iters, int warmup, int block, int grid_blocks) {
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    HIP_CHECK(hipMalloc(&d_a, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_c, n * sizeof(float)));

    // Initialize A/B with random data. Uniform (memset) data can be transparently
    // compressed by the memory subsystem (DCC) and skew the measured bandwidth
    // upward, so use random values to get the true uncompressed DRAM bandwidth.
    {
        std::vector<float>                    h(n);
        std::mt19937                          rng(0);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (size_t i = 0; i < n; ++i)
            h[i] = dist(rng);
        HIP_CHECK(hipMemcpy(d_a, h.data(), n * sizeof(float), hipMemcpyHostToDevice));
        for (size_t i = 0; i < n; ++i)
            h[i] = dist(rng);
        HIP_CHECK(hipMemcpy(d_b, h.data(), n * sizeof(float), hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipMemset(d_c, 0, n * sizeof(float)));

    const size_t n4   = n / 4;
    const size_t tail = n4 * 4;

    auto launch = [&]() {
        if (n4 > 0) {
            dim3 grid(grid_blocks);
            dim3 blk(block);
            add_vec4_kernel<<<grid, blk, 0, 0>>>(reinterpret_cast<const float4 *>(d_a),
                                                 reinterpret_cast<const float4 *>(d_b),
                                                 reinterpret_cast<float4 *>(d_c), n4);
        }
        if (tail < n) {
            const size_t rem     = n - tail;
            const int    tblocks = static_cast<int>((rem + block - 1) / block);
            add_scalar_tail<<<tblocks, block, 0, 0>>>(d_a, d_b, d_c, tail, n);
        }
    };

    for (int i = 0; i < warmup; ++i)
        launch();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev_start, ev_stop;
    HIP_CHECK(hipEventCreate(&ev_start));
    HIP_CHECK(hipEventCreate(&ev_stop));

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
    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_c));

    // 2 reads + 1 write per element.
    const double bytes = 3.0 * static_cast<double>(n) * sizeof(float);
    const double gbps  = bytes / (min_ms * 1e-3) / 1e9;
    return BenchResult{avg_ms, min_ms, gbps};
}

int main(int argc, char **argv) {
    const int device = 0;
    HIP_CHECK(hipSetDevice(device));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, device));

    // Grid sized to several blocks per CU; the grid-stride loop then covers any N.
    const int block = 256;
    const int grid  = prop.multiProcessorCount * 32;

    printf("# Device: %s (%s), CUs=%d\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    printf("# C = A + B (fp32, float4 vectorized), traffic = 3 * N * 4 bytes\n");

    if (argc >= 2) {
        const size_t n     = static_cast<size_t>(std::strtoull(argv[1], nullptr, 10));
        const int    iters = (argc >= 3) ? std::atoi(argv[2]) : 200;
        printf("%-14s | %-12s | %-12s | %-10s | %-8s\n", "N(elems)", "MiB/array", "avg(us)",
               "min(us)", "GB/s");
        BenchResult r = bench_add(n, iters, 30, block, grid);
        printf("%-14zu | %12.1f | %12.3f | %10.3f | %8.1f\n", n,
               n * sizeof(float) / (1024.0 * 1024.0), r.avg_ms * 1e3, r.min_ms * 1e3, r.gbps);
        return 0;
    }

    const int iters = 200;
    printf("# iters=%d, grid=%d blocks x %d threads (grid-stride)\n", iters, grid, block);
    printf("%-14s | %-12s | %-12s | %-10s | %-8s\n", "N(elems)", "MiB/array", "avg(us)", "min(us)",
           "GB/s");

    double peak = 0.0;
    // Sweep array sizes from a few MiB up to ~1 GiB/array.
    for (size_t mib = 4; mib <= 1024; mib *= 2) {
        const size_t n = (mib * 1024 * 1024) / sizeof(float);
        BenchResult  r = bench_add(n, iters, 30, block, grid);
        printf("%-14zu | %12zu | %12.3f | %10.3f | %8.1f\n", n, mib, r.avg_ms * 1e3, r.min_ms * 1e3,
               r.gbps);
        if (r.gbps > peak)
            peak = r.gbps;
    }
    printf("# Peak achieved bandwidth: %.1f GB/s\n", peak);
    return 0;
}
