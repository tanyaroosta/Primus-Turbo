# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL fp8 per-tensor (TENSORWISE) GROUPED GEMM — M-grouped operator.

Covers the forward (NT: out = a @ b^T) and dgrad (NN: grad_a = grad_out @ b)
of grouped/MoE GEMM, where A is [M_total, K] (groups concatenated along M),
B is [G, N, K] (per-group weights), out is [M_total, N], and
``group_offs`` [G+1] int32 splits M_total into G groups.

Design (CPU-sync-free, reuses the dense kernel body verbatim):
  * Grid is over-launched to a host upper bound
    ``(ceil(M_total/BLOCK_M) + G) * n_blocks`` (no device read of group_lens);
    each WG computes the true ``total_tiles`` on-device via an O(G) scan and
    returns early (whole body guarded by ``if pid < total_tiles``) when its
    pid is past the end.
  * The same O(G) scan maps pid -> (group_idx, local tile) -> (local_block_m,
    block_n). Per-group addressing needs NO base-pointer shift:
      - A/B loads add the group element offset (m_start*K / group_idx*N*K); the
        full-tensor SRD clamps the last over-read to 0.
      - the C store passes ``c_rows = group_offs[group_idx+1]`` (the ABSOLUTE
        group-end row) so its SRD bound clamps a partial M-tile's extra rows
        (which belong to the next group) out — no spill across groups.
  * Per-tensor scale = scalar a_scale/b_scale (reused StoreCPerTensor).

Built on the dense kernel's primitives; see gemm_fp8_kernel.py for the K-loop /
K-tail / barrier rationale (identical here).
"""
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects.fly_rocdl import TargetAddressSpace
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils.fp8_gemm_helper import (
    G2SLoader,
    Mfma16x16x128,
    S2RLoader,
    S2RLoaderTr,
    StoreCPerTensor,
    asm_mma_do,
    ceildiv,
    compute_global_swizzle,
    compute_global_swizzle_nn,
    make_fp8_buffer_tensor,
    make_value_attrs,
    mask_a_tail,
    wait_barrier,
    xcd_remap_pid,
)


def _load_i32(div, idx):
    """Read one int32 scalar group_offs[idx] from a buffer view (per-lane,
    uniform across the WG since idx is uniform)."""
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
    fx.copy(atom, fx.slice(div, (None, fx.Int32(idx))), reg)
    return Vec(fx.memref_load_vec(reg))[0]


def compile_grouped_nt(
    *,
    K: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    waves_per_eu: int = 2,
    nt_vmcnt: int = 3,
    num_xcd: int = 8,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
):
    """Grouped NT forward: out[g] = a[g] @ b[g]^T, M-grouped, per-tensor scale.

    G = number of groups (compile-time, kernel specialised per call).
    N is runtime (c_n). group_offs is an int32 [G+1] device tensor.
    """
    BLOCK_K = 128
    assert BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert G >= 1

    K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
    K_TAIL = K % BLOCK_K
    assert K_ITERS >= 2, f"K_ITERS={K_ITERS} too small; need K >= 129 (ceil(K/128) >= 2)"

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B

    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)

    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_nt(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,  # int32 [G+1]
        c_n: fx.Int32,
    ):
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16
        n_blocks = ceildiv(c_n, BLOCK_N)

        go = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 4)
        go_div = fx.logical_divide(go, fx.make_layout(1, 1))

        pid = fx.block_idx.x  # xcd remap deferred (pid->group scan handles dispatch)

        # O(G) scan: total_tiles + (group_idx, tile_start) for this pid.
        total_tiles = fx.Int32(0)
        group_idx = fx.Int32(0)
        tile_start = fx.Int32(0)
        prev_off = _load_i32(go_div, 0)
        for g in range_constexpr(G):
            nxt_off = _load_i32(go_div, g + 1)
            m_g = nxt_off - prev_off
            tiles_g = ceildiv(m_g, BLOCK_M) * n_blocks
            new_cum = total_tiles + tiles_g
            in_this = (pid >= total_tiles) & (pid < new_cum)
            group_idx = arith.select(in_this, fx.Int32(g), group_idx)
            tile_start = arith.select(in_this, total_tiles, tile_start)
            total_tiles = new_cum
            prev_off = nxt_off

        if pid < total_tiles:
            m_start = _load_i32(go_div, group_idx)
            m_end = _load_i32(go_div, group_idx + 1)
            local = pid - tile_start
            local_block_m = local // n_blocks
            block_n = local % n_blocks

            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            a_cur0 = lds.A_lds_cur_0
            a_cur1 = lds.A_lds_cur_1
            a_next0 = lds.A_lds_next_0
            a_next1 = lds.A_lds_next_1
            b_cur0 = lds.B_lds_cur_0
            b_cur1 = lds.B_lds_cur_1
            b_next0 = lds.B_lds_next_0
            b_next1 = lds.B_lds_next_1

            lane_id = fx.thread_idx.x % 64
            wave_id = fx.thread_idx.x // 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4

            m_row = m_start + local_block_m * BLOCK_M
            A0_gl_offset = m_row * K
            A1_gl_offset = (m_row + LDS_BLOCK_M) * K
            B0_gl_offset = (group_idx * c_n + block_n * BLOCK_N) * K
            B1_gl_offset = (group_idx * c_n + block_n * BLOCK_N + LDS_BLOCK_N) * K

            gA = make_fp8_buffer_tensor(A, F8_IR_t)
            gB = make_fp8_buffer_tensor(B_T, F8_IR_t)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

            gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)

            mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
            if cbsz or blgp:
                _ea = fx.Float8E5M2 if cbsz else fx.Float8E4M3FN
                _eb = fx.Float8E5M2 if blgp else fx.Float8E4M3FN
                mfma.atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, _ea, _eb))

            a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            b_s2r = S2RLoader(wave_n, N_TILES_B)
            # c_rows = m_end (absolute group end) -> SRD clamps partial-tile rows
            # belonging to the next group; c_cols = c_n.
            store_c = StoreCPerTensor(
                A_scale, B_scale, C, m_end, c_n, mfma.idx, N_TILES_A, N_TILES_B, _out_ty
            )

            c00_frag = [mfma.zero_value] * N_ACCUMS
            c01_frag = [mfma.zero_value] * N_ACCUMS
            c10_frag = [mfma.zero_value] * N_ACCUMS
            c11_frag = [mfma.zero_value] * N_ACCUMS

            # Prelude.
            b_g2s.load(b_cur0, B0_gl_offset + 0 * BLOCK_K)
            a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
            b_g2s.load(b_cur1, B1_gl_offset + 0 * BLOCK_K)
            a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)
            if wave_m == 1:
                rocdl.s_barrier()
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
            b_g2s.load(b_next0, B0_gl_offset + 1 * BLOCK_K)
            a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
            b_g2s.load(b_next1, B1_gl_offset + 1 * BLOCK_K)
            wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

            # Main K-loop (identical to dense NT).
            for k in range_constexpr(K_ITERS - 2):
                b0_frag = b_s2r.load(b_cur0)
                a0_frag = a_s2r.load(a_cur0)
                a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b1_frag = b_s2r.load(b_cur1)
                b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                a1_frag = a_s2r.load(a_cur1)
                a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * BLOCK_K)
                wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)
                rocdl.s_setprio(1)
                c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                if nt_vmcnt >= 0:
                    _llvm.inline_asm(
                        res=None,
                        operands_=[],
                        asm_string=f"s_waitcnt vmcnt({nt_vmcnt})",
                        constraints="",
                        has_side_effects=True,
                    )
                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1

            # Epilog 1.
            k = K_ITERS - 2
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b0_frag = b_s2r.load(b_next0)
            a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

            # Epilog 2 (K-tail).
            a0_frag = a_s2r.load(a_cur0)
            a0_frag = mask_a_tail(a0_frag, lane_id, K_TAIL)
            wait_barrier(0)
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            a1_frag = mask_a_tail(a1_frag, lane_id, K_TAIL)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            # Scale + store (base_row absolute -> group-end SRD clamp).
            wave_n_offset = wave_n * (N_TILES_B * 16)
            wave_m_offset = wave_m * (N_TILES_A * 16)
            base_row = m_row + wave_m_offset
            base_col = block_n * BLOCK_N + wave_n_offset
            store_c.store(c00_frag, base_row + 0, base_col + 0)
            store_c.store(c01_frag, base_row + 0, base_col + LDS_BLOCK_N)
            store_c.store(c10_frag, base_row + LDS_BLOCK_M, base_col + 0)
            store_c.store(c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)

    @flyc.jit
    def launch_grouped_nt(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        m_total: int,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        # Host upper bound on tiles (no device read of group_lens): each group
        # contributes <= ceil(m_g/BM)+1 ... summed <= ceil(M_total/BM)+G blocks.
        n_blocks = ceildiv(c_n, BLOCK_N)
        grid_x = (ceildiv(m_total, BLOCK_M) + G) * n_blocks
        attrs = make_value_attrs(waves_per_eu, 0, "512,512")
        kernel_grouped_nt(
            A,
            B_T,
            C,
            A_scale,
            B_scale,
            group_offs,
            c_n,
            value_attrs=attrs,
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_nt


def compile_grouped_nn(
    *,
    K: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    waves_per_eu: int = 2,
    nt_vmcnt: int = 3,
    num_xcd: int = 8,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
):
    """Grouped NN dgrad: C[M,N] = A[M,K] @ B[K,N], M-grouped, per-tensor scale.

    For MoE dgrad (grad_a = grad_out @ b): dense-K = model-N (contraction),
    dense-N (c_n) = model-K (output cols). A = grad_out [M_total, K]; B = b
    [G, K, c_n] (group g = [K, c_n]); C = grad_a [M_total, c_n].
    Same grouped dispatch as NT; B uses NN [K,N] addressing + transpose-load.
    """
    BLOCK_K = 128
    assert BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert G >= 1
    K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
    K_TAIL = K % BLOCK_K
    assert K_ITERS >= 2, f"K_ITERS={K_ITERS} too small; need K >= 129 (ceil(K/128) >= 2)"

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_nn(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,  # int32 [G+1]
        c_n: fx.Int32,
    ):
        _ = str(fx.thread_idx.x)  # materialize before S2RLoaderTr (dense NN note)
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16
        n_blocks = ceildiv(c_n, BLOCK_N)

        go = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 4)
        go_div = fx.logical_divide(go, fx.make_layout(1, 1))
        pid = fx.block_idx.x

        total_tiles = fx.Int32(0)
        group_idx = fx.Int32(0)
        tile_start = fx.Int32(0)
        prev_off = _load_i32(go_div, 0)
        for g in range_constexpr(G):
            nxt_off = _load_i32(go_div, g + 1)
            m_g = nxt_off - prev_off
            tiles_g = ceildiv(m_g, BLOCK_M) * n_blocks
            new_cum = total_tiles + tiles_g
            in_this = (pid >= total_tiles) & (pid < new_cum)
            group_idx = arith.select(in_this, fx.Int32(g), group_idx)
            tile_start = arith.select(in_this, total_tiles, tile_start)
            total_tiles = new_cum
            prev_off = nxt_off

        if pid < total_tiles:
            m_start = _load_i32(go_div, group_idx)
            m_end = _load_i32(go_div, group_idx + 1)
            local = pid - tile_start
            local_block_m = local // n_blocks
            block_n = local % n_blocks

            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            a_cur0 = lds.A_lds_cur_0
            a_cur1 = lds.A_lds_cur_1
            a_next0 = lds.A_lds_next_0
            a_next1 = lds.A_lds_next_1
            b_cur0 = lds.B_lds_cur_0
            b_cur1 = lds.B_lds_cur_1
            b_next0 = lds.B_lds_next_0
            b_next1 = lds.B_lds_next_1

            lane_id = fx.thread_idx.x % 64
            wave_id = fx.thread_idx.x // 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4

            m_row = m_start + local_block_m * BLOCK_M
            A0_gl_offset = m_row * K
            A1_gl_offset = (m_row + LDS_BLOCK_M) * K
            # B is [G, K, c_n]; group base = group_idx*K*c_n; N-col = block_n*BLOCK_N.
            b_grp = group_idx * K * c_n
            B0_gl_offset = b_grp + block_n * BLOCK_N
            B1_gl_offset = b_grp + block_n * BLOCK_N + LDS_BLOCK_N

            gA = make_fp8_buffer_tensor(A, F8_IR_t)
            gB = make_fp8_buffer_tensor(B, F8_IR_t)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

            gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle_nn(lane_id, wave_id, c_n, N_LDS_ROUNDS)

            mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
            if cbsz or blgp:
                _ea = fx.Float8E5M2 if cbsz else fx.Float8E4M3FN
                _eb = fx.Float8E5M2 if blgp else fx.Float8E4M3FN
                mfma.atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, _ea, _eb))

            a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            b_s2r = S2RLoaderTr(wave_n, N_TILES_B, 32)
            store_c = StoreCPerTensor(
                A_scale, B_scale, C, m_end, c_n, mfma.idx, N_TILES_A, N_TILES_B, _out_ty
            )

            c00_frag = [mfma.zero_value] * N_ACCUMS
            c01_frag = [mfma.zero_value] * N_ACCUMS
            c10_frag = [mfma.zero_value] * N_ACCUMS
            c11_frag = [mfma.zero_value] * N_ACCUMS

            # Prelude.
            b_g2s.load(b_cur0, B0_gl_offset + 0 * BLOCK_K * c_n)
            a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
            b_g2s.load(b_cur1, B1_gl_offset + 0 * BLOCK_K * c_n)
            a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)
            if wave_m == 1:
                rocdl.s_barrier()
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
            b_g2s.load(b_next0, B0_gl_offset + 1 * BLOCK_K * c_n)
            a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
            b_g2s.load(b_next1, B1_gl_offset + 1 * BLOCK_K * c_n)
            wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

            for k in range_constexpr(K_ITERS - 2):
                b0_frag = b_s2r.load(b_cur0)
                a0_frag = a_s2r.load(a_cur0)
                a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b1_frag = b_s2r.load(b_cur1)
                b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * BLOCK_K * c_n)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                a1_frag = a_s2r.load(a_cur1)
                a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * BLOCK_K * c_n)
                wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)
                rocdl.s_setprio(1)
                c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                if nt_vmcnt >= 0:
                    _llvm.inline_asm(
                        res=None,
                        operands_=[],
                        asm_string=f"s_waitcnt vmcnt({nt_vmcnt})",
                        constraints="",
                        has_side_effects=True,
                    )
                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1

            # Epilog 1.
            k = K_ITERS - 2
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b0_frag = b_s2r.load(b_next0)
            a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

            # Epilog 2 (K-tail).
            a0_frag = a_s2r.load(a_cur0)
            a0_frag = mask_a_tail(a0_frag, lane_id, K_TAIL)
            wait_barrier(0)
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            a1_frag = mask_a_tail(a1_frag, lane_id, K_TAIL)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            wave_n_offset = wave_n * (N_TILES_B * 16)
            wave_m_offset = wave_m * (N_TILES_A * 16)
            base_row = m_row + wave_m_offset
            base_col = block_n * BLOCK_N + wave_n_offset
            store_c.store(c00_frag, base_row + 0, base_col + 0)
            store_c.store(c01_frag, base_row + 0, base_col + LDS_BLOCK_N)
            store_c.store(c10_frag, base_row + LDS_BLOCK_M, base_col + 0)
            store_c.store(c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)

    @flyc.jit
    def launch_grouped_nn(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        m_total: int,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        n_blocks = ceildiv(c_n, BLOCK_N)
        grid_x = (ceildiv(m_total, BLOCK_M) + G) * n_blocks
        attrs = make_value_attrs(waves_per_eu, 0, "512,512")
        kernel_grouped_nn(
            A,
            B,
            C,
            A_scale,
            B_scale,
            group_offs,
            c_n,
            value_attrs=attrs,
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_nn


# ──────────────────────────────────────────────────────────────────────
#  PERSISTENT grouped NN dgrad (CPU-sync-free, fixed grid = min(tiles, num_cus))
#
#  Replaces the over-launch "one tile per WG + G*n_blocks wasted WGs" dispatch
#  with a Triton-style persistent loop: a fixed grid of ``num_sms`` WGs each
#  strides ``for t in range(pid, total_tiles, num_sms)`` over the tile space,
#  computing ``total_tiles`` on-device (O(G) scan, no host read of group lens).
#  The whole per-tile body is a module-level free function so the scf.for body
#  only calls a free function (the ast_rewriter would otherwise mis-collect the
#  per-tile loader objects as loop-carried iter_args; see wgrad note). The LDS
#  is allocated once at the WG top and reused across tiles — the per-tile
#  s_barrier at body entry isolates the previous tile's LDS reads from the next
#  tile's G2S writes (all waves run the same iteration count, so it is balanced).
# ──────────────────────────────────────────────────────────────────────
_NUM_CUS_CACHE = None


def _num_cus():
    global _NUM_CUS_CACHE
    if _NUM_CUS_CACHE is None:
        _NUM_CUS_CACHE = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _NUM_CUS_CACHE


def compile_grouped_nn_persistent(
    *,
    K: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    waves_per_eu: int = 2,
    nt_vmcnt: int = 3,
    num_xcd: int = 8,
    agpr_inplace: bool = True,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
):
    """Persistent (CPU-sync-free) grouped NN dgrad. Same math as
    compile_grouped_nn but a fixed grid of ``num_sms`` WGs strides over the
    tile space via scf.for, eliminating the over-launch wasted WGs and
    amortising the per-WG fixed cost (O(G) scan + prelude + epilog)."""
    BLOCK_K = 128
    assert BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert G >= 1
    K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
    K_TAIL = K % BLOCK_K
    assert K_ITERS >= 2, f"K_ITERS={K_ITERS} too small; need K >= 129 (ceil(K/128) >= 2)"

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_nn_persistent(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,  # int32 [G+1]
        c_n: fx.Int32,
    ):
        _ = str(fx.thread_idx.x)  # materialize before S2RLoaderTr (dense NN note)
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16
        n_blocks = ceildiv(c_n, BLOCK_N)

        go = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 4)
        go_div = fx.logical_divide(go, fx.make_layout(1, 1))

        # total_tiles on-device (O(G) scan; no host read of group lens).
        total_tiles = fx.Int32(0)
        prev_off = _load_i32(go_div, 0)
        for g in range_constexpr(G):
            nxt_off = _load_i32(go_div, g + 1)
            m_g = nxt_off - prev_off
            total_tiles = total_tiles + ceildiv(m_g, BLOCK_M) * n_blocks
            prev_off = nxt_off

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        pid = fx.block_idx.x
        nsms = fx.grid_dim.x  # persistent stride = number of launched WGs

        # Persistent loop: each WG strides over the tile space. The whole per-tile
        # body is INLINED here (not a free function) so it is ast-rewritten (native
        # `if wave_m==1` + range_constexpr unroll => correct for large K). The
        # loaders/mfma/store are created INSIDE the loop, so they are not in the
        # pre-loop active-symbol set and are NOT mis-collected as scf.for iter_args
        # (see _collect_assigned_vars: only active-symbol method-bases/assignments
        # become iter_args). go_div/lds/A/B/C are only read or passed as call args.
        for t in range(pid, total_tiles, nsms):
            # XCD remap of the tile id (bijection; identity when num_xcd<=1) —
            # same-group tiles cluster on one XCD for per-XCD L2 reuse of B[g]
            # (mirrors NT; +2.2pp there).
            tt = xcd_remap_pid(t, total_tiles, num_xcd)
            # tt -> (group_idx, tile_start) via O(G) scan.
            cum = fx.Int32(0)
            group_idx = fx.Int32(0)
            tile_start = fx.Int32(0)
            p2 = _load_i32(go_div, 0)
            for g in range_constexpr(G):
                nx = _load_i32(go_div, g + 1)
                mg = nx - p2
                tg = ceildiv(mg, BLOCK_M) * n_blocks
                nc = cum + tg
                inq = (tt >= cum) & (tt < nc)
                group_idx = arith.select(inq, fx.Int32(g), group_idx)
                tile_start = arith.select(inq, cum, tile_start)
                cum = nc
                p2 = nx

            m_start = _load_i32(go_div, group_idx)
            m_end = _load_i32(go_div, group_idx + 1)
            local = tt - tile_start
            local_block_m = local // n_blocks
            block_n = local % n_blocks

            a_cur0 = lds.A_lds_cur_0
            a_cur1 = lds.A_lds_cur_1
            a_next0 = lds.A_lds_next_0
            a_next1 = lds.A_lds_next_1
            b_cur0 = lds.B_lds_cur_0
            b_cur1 = lds.B_lds_cur_1
            b_next0 = lds.B_lds_next_0
            b_next1 = lds.B_lds_next_1

            lane_id = fx.thread_idx.x % 64
            wave_id = fx.thread_idx.x // 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4

            m_row = m_start + local_block_m * BLOCK_M
            A0_gl_offset = m_row * K
            A1_gl_offset = (m_row + LDS_BLOCK_M) * K
            b_grp = group_idx * K * c_n
            B0_gl_offset = b_grp + block_n * BLOCK_N
            B1_gl_offset = b_grp + block_n * BLOCK_N + LDS_BLOCK_N

            gA = make_fp8_buffer_tensor(A, F8_IR_t)
            gB = make_fp8_buffer_tensor(B, F8_IR_t)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

            gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle_nn(lane_id, wave_id, c_n, N_LDS_ROUNDS)

            mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
            if cbsz or blgp:
                _ea = fx.Float8E5M2 if cbsz else fx.Float8E4M3FN
                _eb = fx.Float8E5M2 if blgp else fx.Float8E4M3FN
                mfma.atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, _ea, _eb))
            if agpr_inplace:
                # Accumulate in AGPR (asm-inplace mode "2") -> off the VGPR file,
                # kills the register spill (see NT note). Requires agpr_alloc>0.
                mfma._do_mma = lambda _a, _b, _c: asm_mma_do(_a, _b, _c, mode="2", cbsz=cbsz, blgp=blgp)

            a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            # B transpose-load via inline-asm ds_read_b64_tr_b8 (Path J): the
            # intrinsic forces the backend's SIInsertWaitcnts to emit a vmcnt(0)
            # drain before every wave-coop transpose read; the opaque asm hides
            # the reads so the backend keeps load/mfma overlap. Requires
            # agpr_alloc>0 (set by agpr_inplace) + matching chunk_stride/n_waves
            # (G2SLoader default 1024 / 8 waves). Mirrors dense NN Path J (+5.8pp).
            b_s2r = S2RLoaderTr(wave_n, N_TILES_B, 32, inline_asm=agpr_inplace)
            store_c = StoreCPerTensor(
                A_scale, B_scale, C, m_end, c_n, mfma.idx, N_TILES_A, N_TILES_B, _out_ty
            )

            c00_frag = [mfma.zero_value] * N_ACCUMS
            c01_frag = [mfma.zero_value] * N_ACCUMS
            c10_frag = [mfma.zero_value] * N_ACCUMS
            c11_frag = [mfma.zero_value] * N_ACCUMS

            # Prelude.
            b_g2s.load(b_cur0, B0_gl_offset + 0 * BLOCK_K * c_n)
            a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
            b_g2s.load(b_cur1, B1_gl_offset + 0 * BLOCK_K * c_n)
            a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)
            # dense uses divergent `if wave_m==1: s_barrier()`; in a persistent
            # (multi-tile-per-WG) loop that desyncs the WG barrier phase across
            # tiles (wave_m==1 does one extra s_barrier per tile) -> race. Use an
            # unconditional barrier so all waves stay in phase across tiles.
            rocdl.s_barrier()
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
            b_g2s.load(b_next0, B0_gl_offset + 1 * BLOCK_K * c_n)
            a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
            b_g2s.load(b_next1, B1_gl_offset + 1 * BLOCK_K * c_n)
            wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

            for k in range_constexpr(K_ITERS - 2):
                b0_frag = b_s2r.load(b_cur0)
                a0_frag = a_s2r.load(a_cur0)
                a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b1_frag = b_s2r.load(b_cur1)
                b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * BLOCK_K * c_n)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                a1_frag = a_s2r.load(a_cur1)
                a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * BLOCK_K * c_n)
                wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)
                rocdl.s_setprio(1)
                c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                if nt_vmcnt >= 0:
                    _llvm.inline_asm(
                        res=None,
                        operands_=[],
                        asm_string=f"s_waitcnt vmcnt({nt_vmcnt})",
                        constraints="",
                        has_side_effects=True,
                    )
                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1

            # Epilog 1.
            k = K_ITERS - 2
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b0_frag = b_s2r.load(b_next0)
            a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

            # Epilog 2 (K-tail).
            a0_frag = a_s2r.load(a_cur0)
            a0_frag = mask_a_tail(a0_frag, lane_id, K_TAIL)
            wait_barrier(0)
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            a1_frag = mask_a_tail(a1_frag, lane_id, K_TAIL)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            wave_n_offset = wave_n * (N_TILES_B * 16)
            wave_m_offset = wave_m * (N_TILES_A * 16)
            base_row = m_row + wave_m_offset
            base_col = block_n * BLOCK_N + wave_n_offset
            store_c.store(c00_frag, base_row + 0, base_col + 0)
            store_c.store(c01_frag, base_row + 0, base_col + LDS_BLOCK_N)
            store_c.store(c10_frag, base_row + LDS_BLOCK_M, base_col + 0)
            store_c.store(c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)

    @flyc.jit
    def launch_grouped_nn_persistent(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        m_total: int,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        n_blocks = ceildiv(c_n, BLOCK_N)
        upper = (ceildiv(m_total, BLOCK_M) + G) * n_blocks
        # grid_x = min(upper, num_cus); upper is a traced value so use arith.select
        # (python min() would call __bool__ on a dynamic Boolean during tracing).
        # num_cus inlined (no mutable module global -> avoids @flyc.jit drift check).
        ncus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        grid_x = arith.select(upper < ncus, upper, fx.Int32(ncus))
        # agpr_alloc=128 when accumulating in AGPR (asm-inplace mode "2").
        attrs = make_value_attrs(waves_per_eu, 128 if agpr_inplace else 0, "512,512")
        kernel_grouped_nn_persistent(
            A,
            B,
            C,
            A_scale,
            B_scale,
            group_offs,
            c_n,
            value_attrs=attrs,
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_nn_persistent


def compile_grouped_nt_persistent(
    *,
    K: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    waves_per_eu: int = 2,
    nt_vmcnt: int = 3,
    num_xcd: int = 1,
    agpr_inplace: bool = True,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
):
    """Persistent (CPU-sync-free) grouped NT forward (out = a @ b^T). Same math
    as compile_grouped_nt but a fixed grid of ``num_sms`` WGs strides over the
    tile space via scf.for (see compile_grouped_nn_persistent for the rationale
    of the inlined body + INSIDE-loop loader creation that avoids the scf.for
    iter_arg mis-collection).

    ``num_xcd`` optionally remaps the global tile id (bijection over
    [0,total_tiles)) so same-XCD WGs cluster on contiguous tiles for per-XCD L2
    reuse; num_xcd<=1 = identity (plain row-major scan, the default — XCD remap
    measured neutral here). A GROUP_M super-block swizzle was tried and removed
    (pure int-div/mod overhead, no L2 benefit on grouped shapes)."""
    BLOCK_K = 128
    assert BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert G >= 1
    K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
    K_TAIL = K % BLOCK_K
    assert K_ITERS >= 2, f"K_ITERS={K_ITERS} too small; need K >= 129 (ceil(K/128) >= 2)"

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_nt_persistent(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,  # int32 [G+1]
        c_n: fx.Int32,
    ):
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16
        n_blocks = ceildiv(c_n, BLOCK_N)

        go = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 4)
        go_div = fx.logical_divide(go, fx.make_layout(1, 1))

        # total_tiles on-device (O(G) scan; no host read of group lens). NOTE:
        # register-hoisting the G+1 offsets out of the loop REGRESSED perf
        # (0.97->0.88: ~2*(G+1) values live across the whole persistent loop ->
        # register pressure / occupancy loss). The per-tile global re-scan is
        # L1-cached and cheaper. (HK caches in LDS to get both; not worth it here
        # — the scan is not the bottleneck, the MMA-pipeline body is.)
        total_tiles = fx.Int32(0)
        prev_off = _load_i32(go_div, 0)
        for g in range_constexpr(G):
            nxt_off = _load_i32(go_div, g + 1)
            m_g = nxt_off - prev_off
            total_tiles = total_tiles + ceildiv(m_g, BLOCK_M) * n_blocks
            prev_off = nxt_off

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        pid = fx.block_idx.x
        nsms = fx.grid_dim.x  # persistent stride = number of launched WGs

        for t in range(pid, total_tiles, nsms):
            # XCD remap of the tile id (bijection; identity when num_xcd<=1).
            tt = xcd_remap_pid(t, total_tiles, num_xcd)
            cum = fx.Int32(0)
            group_idx = fx.Int32(0)
            tile_start = fx.Int32(0)
            p2 = _load_i32(go_div, 0)
            for g in range_constexpr(G):
                nx = _load_i32(go_div, g + 1)
                mg = nx - p2
                tg = ceildiv(mg, BLOCK_M) * n_blocks
                nc = cum + tg
                inq = (tt >= cum) & (tt < nc)
                group_idx = arith.select(inq, fx.Int32(g), group_idx)
                tile_start = arith.select(inq, cum, tile_start)
                cum = nc
                p2 = nx

            m_start = _load_i32(go_div, group_idx)
            m_end = _load_i32(go_div, group_idx + 1)
            # Simple row-major tile mapping (GROUP_M swizzle removed: ~4 int
            # div/mod per tile, no measurable L2 benefit on grouped shapes).
            local = tt - tile_start
            local_block_m = local // n_blocks
            block_n = local % n_blocks

            a_cur0 = lds.A_lds_cur_0
            a_cur1 = lds.A_lds_cur_1
            a_next0 = lds.A_lds_next_0
            a_next1 = lds.A_lds_next_1
            b_cur0 = lds.B_lds_cur_0
            b_cur1 = lds.B_lds_cur_1
            b_next0 = lds.B_lds_next_0
            b_next1 = lds.B_lds_next_1

            lane_id = fx.thread_idx.x % 64
            wave_id = fx.thread_idx.x // 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4

            m_row = m_start + local_block_m * BLOCK_M
            A0_gl_offset = m_row * K
            A1_gl_offset = (m_row + LDS_BLOCK_M) * K
            # B_T is [G, N, K]; group base = group_idx*c_n*K, N-row = block_n*BLOCK_N,
            # each N-row is K-contiguous.
            B0_gl_offset = (group_idx * c_n + block_n * BLOCK_N) * K
            B1_gl_offset = (group_idx * c_n + block_n * BLOCK_N + LDS_BLOCK_N) * K

            gA = make_fp8_buffer_tensor(A, F8_IR_t)
            gB = make_fp8_buffer_tensor(B_T, F8_IR_t)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

            gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)

            mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
            if cbsz or blgp:
                _ea = fx.Float8E5M2 if cbsz else fx.Float8E4M3FN
                _eb = fx.Float8E5M2 if blgp else fx.Float8E4M3FN
                mfma.atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, _ea, _eb))
            if agpr_inplace:
                # Accumulate in AGPR (asm-inplace MFMA mode "2": dst/srcC=AGPR,
                # srcA/srcB=VGPR). Moves the 128 fp32/lane accumulators off the
                # VGPR file -> kills the register spill (PMC: VGPR 128/scratch 52
                # -> spill-free) and raises occupancy. Requires agpr_alloc>0.
                mfma._do_mma = lambda _a, _b, _c: asm_mma_do(_a, _b, _c, mode="2", cbsz=cbsz, blgp=blgp)

            a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            b_s2r = S2RLoader(wave_n, N_TILES_B)
            store_c = StoreCPerTensor(
                A_scale, B_scale, C, m_end, c_n, mfma.idx, N_TILES_A, N_TILES_B, _out_ty
            )

            c00_frag = [mfma.zero_value] * N_ACCUMS
            c01_frag = [mfma.zero_value] * N_ACCUMS
            c10_frag = [mfma.zero_value] * N_ACCUMS
            c11_frag = [mfma.zero_value] * N_ACCUMS

            # Prelude.
            b_g2s.load(b_cur0, B0_gl_offset + 0 * BLOCK_K)
            a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
            b_g2s.load(b_cur1, B1_gl_offset + 0 * BLOCK_K)
            a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)
            # unconditional barrier (persistent phase-correctness; see NN note).
            rocdl.s_barrier()
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
            b_g2s.load(b_next0, B0_gl_offset + 1 * BLOCK_K)
            a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
            b_g2s.load(b_next1, B1_gl_offset + 1 * BLOCK_K)
            wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

            for k in range_constexpr(K_ITERS - 2):
                b0_frag = b_s2r.load(b_cur0)
                a0_frag = a_s2r.load(a_cur0)
                a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b1_frag = b_s2r.load(b_cur1)
                b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                a1_frag = a_s2r.load(a_cur1)
                a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * BLOCK_K)
                wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)
                rocdl.s_setprio(1)
                c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                if nt_vmcnt >= 0:
                    _llvm.inline_asm(
                        res=None,
                        operands_=[],
                        asm_string=f"s_waitcnt vmcnt({nt_vmcnt})",
                        constraints="",
                        has_side_effects=True,
                    )
                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1

            # Epilog 1.
            k = K_ITERS - 2
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b0_frag = b_s2r.load(b_next0)
            a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

            # Epilog 2 (K-tail).
            a0_frag = a_s2r.load(a_cur0)
            a0_frag = mask_a_tail(a0_frag, lane_id, K_TAIL)
            wait_barrier(0)
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            a1_frag = mask_a_tail(a1_frag, lane_id, K_TAIL)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            wave_n_offset = wave_n * (N_TILES_B * 16)
            wave_m_offset = wave_m * (N_TILES_A * 16)
            base_row = m_row + wave_m_offset
            base_col = block_n * BLOCK_N + wave_n_offset
            store_c.store(c00_frag, base_row + 0, base_col + 0)
            store_c.store(c01_frag, base_row + 0, base_col + LDS_BLOCK_N)
            store_c.store(c10_frag, base_row + LDS_BLOCK_M, base_col + 0)
            store_c.store(c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)

    @flyc.jit
    def launch_grouped_nt_persistent(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        m_total: int,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        n_blocks = ceildiv(c_n, BLOCK_N)
        upper = (ceildiv(m_total, BLOCK_M) + G) * n_blocks
        ncus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        grid_x = arith.select(upper < ncus, upper, fx.Int32(ncus))
        # agpr_alloc=128 when accumulating in AGPR (asm-inplace mode "2").
        attrs = make_value_attrs(waves_per_eu, 128 if agpr_inplace else 0, "512,512")
        kernel_grouped_nt_persistent(
            A,
            B_T,
            C,
            A_scale,
            B_scale,
            group_offs,
            c_n,
            value_attrs=attrs,
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_nt_persistent


# ──────────────────────────────────────────────────────────────────────
#  wgrad: variable-K grouped GEMM (TN, contraction = m_g, runtime per group)
#
#  C[g] = lhs[offs[g]:offs[g+1]]^T @ rhs[offs[g]:offs[g+1]]  (per-tensor scale)
#    lhs [M_total, OUT_M] fp8, rhs [M_total, OUT_N] fp8, out [G, OUT_M, OUT_N].
#  The contraction dim (m_g rows) is variable per group, so the K-loop is a
#  runtime ``scf.for`` (FlyDSL dynamic for) over ``ceil(m_g / BLOCK_K)``.
#
#  Layout maps to the dense TN kernel (A [K,M], B [K,N], C [M,N] = A^T@B) with
#  K = m_g, M = OUT_M, N = OUT_N: both operands are K-row-major so both go
#  through the wave-coop ds_read_b64_tr_b8 transpose loaders (S2RLoaderTr for
#  A, S2RLoaderTr for B), exactly as dense TN.
#
#  Differences from dense TN that the grouped contraction forces:
#    * runtime K-loop (scf.for). The dense pipelined body (compile-time unroll +
#      ping-pong) cannot be expressed as a runtime loop, so v1 is SINGLE-BUFFER
#      (load -> barrier -> transpose-load -> mma -> barrier per K-tile).
#    * accumulators live in register-memory (rmem) tensors, not SSA lists: an
#      scf.for can only loop-carry MLIR Values (lists fail), and the loop body
#      is delegated to the module-level ``_wgrad_loop_body`` free function so the
#      ast_rewriter does not mis-collect loader objects as loop-carried iter_args
#      (see project memory: "scf.for 循环体内禁用 obj.method()"). The free function
#      mutates the rmem accumulators in place -> the loop carries NOTHING.
#    * K-tail (m_g % 128 != 0) clamp is PER-GROUP: A/B buffer SRDs are bound to
#      ``m_end * OUT_M`` / ``m_end * OUT_N`` so the last K-tile's over-read into
#      the NEXT group's rows clamps to 0 (dense TN clamps at the whole-tensor end
#      instead; the grouped contraction would otherwise pull in a sibling group).
# ──────────────────────────────────────────────────────────────────────


def _make_fp8_buf_nr(arg_i8, fp8_ir_t, num_records_bytes):
    """make_fp8_buffer_tensor with an explicit (runtime) num_records bound, so the
    buffer SRD clamps reads past the bound to 0 — used for the per-group A/B
    K-tail clamp (bound = m_end * OUT_{M,N})."""
    t_i8 = fx.rocdl.make_buffer_tensor(arg_i8, max_size=False, num_records_bytes=num_records_bytes)
    iter_i8 = fx.get_iter(t_i8)
    f8_buf_ptr_ty = fx.PointerType.get(
        elem_ty=fp8_ir_t,
        address_space=TargetAddressSpace.BufferDesc,
        alignment=fx.PointerType(iter_i8.type).alignment,
    )
    iter_f8 = fx.recast_iter(f8_buf_ptr_ty, iter_i8)
    return fx.Tensor(fx.make_view(iter_f8, fx.get_layout(t_i8)))


def _wg_accum(mfma, a_frags, b_frags, acc_regs):
    """One quadrant's mma accumulate, reading/writing the rmem accumulators
    in place (so the value survives the scf.for iteration boundary). Plain
    free function -> may use obj.method() (mfma.call); only the kernel-level
    scf.for body is forbidden from doing so."""
    c = [Vec(fx.memref_load_vec(r)) for r in acc_regs]
    c = mfma.call(a_frags, b_frags, c)
    for idx in range_constexpr(len(acc_regs)):
        fx.memref_store_vec(c[idx], acc_regs[idx])


def _wgrad_loop_body(
    k,
    a_g2s,
    b_g2s,
    a_s2r,
    b_s2r,
    mfma,
    a_cur0,
    a_cur1,
    b_cur0,
    b_cur1,
    acc00,
    acc01,
    acc10,
    acc11,
    A0_off,
    A1_off,
    B0_off,
    B1_off,
    out_m,
    out_n,
    n_lds_a,
    n_lds_b,
):
    """Single K-tile of the runtime contraction loop (module-level so the
    ast_rewriter does NOT collect the loader objects as scf.for iter_args).

    Single-buffer: G2S the A/B K-tile into LDS, drain + barrier, transpose-load
    both operands, mma-accumulate the 2x2 quadrants into rmem, then a trailing
    barrier so no wave overwrites LDS while another is still reading it."""
    BLOCK_K = 128
    ka = k * BLOCK_K * out_m
    kb = k * BLOCK_K * out_n
    a_g2s.load(a_cur0, A0_off + ka)
    a_g2s.load(a_cur1, A1_off + ka)
    b_g2s.load(b_cur0, B0_off + kb)
    b_g2s.load(b_cur1, B1_off + kb)
    wait_barrier(0)  # vmcnt(0) + s_barrier: LDS writes landed + all waves synced
    a0 = a_s2r.load(a_cur0)
    a1 = a_s2r.load(a_cur1)
    b0 = b_s2r.load(b_cur0)
    b1 = b_s2r.load(b_cur1)
    _wg_accum(mfma, a0, b0, acc00)
    _wg_accum(mfma, a0, b1, acc01)
    _wg_accum(mfma, a1, b0, acc10)
    _wg_accum(mfma, a1, b1, acc11)
    rocdl.s_barrier()  # all reads done before the next iter's G2S overwrites LDS


def compile_grouped_tn_wgrad(
    *,
    OUT_M: int,
    OUT_N: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    waves_per_eu: int = 2,
    num_xcd: int = 8,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
):
    """Variable-K grouped TN: out[g] = lhs[g]^T @ rhs[g], contraction = m_g.

    OUT_M, OUT_N, G are compile-time (kernel specialised per call). group_offs
    is an int32 [G+1] device tensor; m_g = group_offs[g+1]-group_offs[g] is the
    (runtime) contraction length, looped via scf.for."""
    BLOCK_K = 128
    assert BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert G >= 1

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    # TN A path uses wave-coop tr8 (K=128) -> force >= 2 G2S rounds = 16K slot
    # (matches S2RLoaderTr K=128 expectation), same as dense TN.
    N_LDS_STEPS_A = max(LDS_BLOCK_M // 64, 2)
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    # Bank-spread LDS chunk stride (same load-bearing constant as dense TN; both
    # the G2S writer and the S2R reader must agree).
    _LDS_CS = 1056
    a_lds_size = max(LDS_BLOCK_M * BLOCK_K, 2 * 8 * 1024) // 1024 * _LDS_CS
    b_lds_size = (LDS_BLOCK_N * BLOCK_K) // 1024 * _LDS_CS

    # Output tiling is over the per-group [OUT_M, OUT_N] slab — same tile count
    # for EVERY group (OUT_M/OUT_N are compile-time), so the grid is exactly
    # G * tiles_per_group with no over-launch / on-device scan needed.
    N_BLOCKS_M = (OUT_M + BLOCK_M - 1) // BLOCK_M
    N_BLOCKS_N = (OUT_N + BLOCK_N - 1) // BLOCK_N
    TILES_PER_GROUP = N_BLOCKS_M * N_BLOCKS_N

    @fx.struct
    class SharedStorage:
        A_lds_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_tn(
        A: fx.Tensor,  # lhs [M_total, OUT_M] fp8 (i8 view)
        B: fx.Tensor,  # rhs [M_total, OUT_N] fp8 (i8 view)
        C: fx.Tensor,  # out [G, OUT_M, OUT_N] (flat)
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,  # int32 [G+1]
    ):
        _ = str(fx.thread_idx.x)  # materialize before S2RLoaderTr (dense TN/NN note)
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16

        go = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 4)
        go_div = fx.logical_divide(go, fx.make_layout(1, 1))

        # XCD remap (bijection over [0, G*TILES_PER_GROUP)): clusters a whole
        # group's tiles onto one physical XCD so the group's shared lhs/rhs
        # contraction rows stay L2-resident within that XCD (mirrors fwd/dgrad
        # XCD win; for balanced groups per_xcd == TILES_PER_GROUP -> one group
        # per XCD). identity when num_xcd<=1.
        pid = xcd_remap_pid(fx.block_idx.x, G * TILES_PER_GROUP, num_xcd)
        group_idx = pid // TILES_PER_GROUP
        local = pid % TILES_PER_GROUP
        block_m = local // N_BLOCKS_N
        block_n = local % N_BLOCKS_N

        m_start = _load_i32(go_div, group_idx)
        m_end = _load_i32(go_div, group_idx + 1)
        m_g = m_end - m_start
        k_iters = (m_g + (BLOCK_K - 1)) // BLOCK_K  # runtime -> scf.for bound

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_cur0 = lds.A_lds_0
        a_cur1 = lds.A_lds_1
        b_cur0 = lds.B_lds_0
        b_cur1 = lds.B_lds_1

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4

        # Per-group A/B SRD bound -> K-tail over-read into the next group clamps
        # to 0 (fp8 = 1 byte/elem). A is [m, OUT_M], B is [m, OUT_N].
        a_nr = m_end * OUT_M
        b_nr = m_end * OUT_N
        gA = _make_fp8_buf_nr(A, F8_IR_t, a_nr)
        gB = _make_fp8_buf_nr(B, F8_IR_t, b_nr)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

        # Both A+B K-strided (TN): A stride OUT_M/K-row, B stride OUT_N/K-row.
        gl_off_a = compute_global_swizzle_nn(lane_id, wave_id, OUT_M, N_LDS_ROUNDS)
        gl_off_b = compute_global_swizzle_nn(lane_id, wave_id, OUT_N, N_LDS_ROUNDS)

        mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
        if cbsz or blgp:
            _ea = fx.Float8E5M2 if cbsz else fx.Float8E4M3FN
            _eb = fx.Float8E5M2 if blgp else fx.Float8E4M3FN
            mfma.atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, _ea, _eb))

        a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id, chunk_stride=_LDS_CS)
        b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id, chunk_stride=_LDS_CS)
        a_s2r = S2RLoaderTr(wave_m, N_TILES_A, LDS_BLOCK_M // 2, inline_asm=False, chunk_stride=_LDS_CS)
        b_s2r = S2RLoaderTr(wave_n, N_TILES_B, 32, inline_asm=False, chunk_stride=_LDS_CS)

        # rmem accumulators (in-place mutated by the loop body; not loop-carried).
        acc00 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
        acc01 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
        acc10 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
        acc11 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
        for q in (acc00, acc01, acc10, acc11):
            for r in q:
                fx.memref_store_vec(mfma.zero_value, r)

        # A is [K, M=OUT_M]: M-cols block_m*BLOCK_M (+LDS half), group K base = m_start.
        A0_off = m_start * OUT_M + block_m * BLOCK_M
        A1_off = A0_off + LDS_BLOCK_M
        # B is [K, N=OUT_N]: N-cols block_n*BLOCK_N (+LDS half), group K base = m_start.
        B0_off = m_start * OUT_N + block_n * BLOCK_N
        B1_off = B0_off + LDS_BLOCK_N

        for k in range(k_iters):  # runtime contraction loop -> scf.for
            _wgrad_loop_body(
                k,
                a_g2s,
                b_g2s,
                a_s2r,
                b_s2r,
                mfma,
                a_cur0,
                a_cur1,
                b_cur0,
                b_cur1,
                acc00,
                acc01,
                acc10,
                acc11,
                A0_off,
                A1_off,
                B0_off,
                B1_off,
                OUT_M,
                OUT_N,
                N_LDS_STEPS_A,
                N_LDS_STEPS_B,
            )

        # Store: treat C as a flat [G*OUT_M, OUT_N] 2D tensor. base_row carries
        # the group offset (group_idx*OUT_M); c_rows = group-end row so the SRD
        # clamps both the partial M-tail and any spill into the next group.
        store_c = StoreCPerTensor(
            A_scale, B_scale, C, (group_idx + 1) * OUT_M, OUT_N, mfma.idx, N_TILES_A, N_TILES_B, _out_ty
        )
        c00 = [Vec(fx.memref_load_vec(r)) for r in acc00]
        c01 = [Vec(fx.memref_load_vec(r)) for r in acc01]
        c10 = [Vec(fx.memref_load_vec(r)) for r in acc10]
        c11 = [Vec(fx.memref_load_vec(r)) for r in acc11]
        wave_n_offset = wave_n * (N_TILES_B * 16)
        wave_m_offset = wave_m * (N_TILES_A * 16)
        base_row = group_idx * OUT_M + block_m * BLOCK_M + wave_m_offset
        base_col = block_n * BLOCK_N + wave_n_offset
        store_c.store(c00, base_row + 0, base_col + 0)
        store_c.store(c01, base_row + 0, base_col + LDS_BLOCK_N)
        store_c.store(c10, base_row + LDS_BLOCK_M, base_col + 0)
        store_c.store(c11, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)

    @flyc.jit
    def launch_grouped_tn(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,
        stream: fx.Stream,
    ):
        grid_x = G * TILES_PER_GROUP
        attrs = make_value_attrs(waves_per_eu, 0, "512,512")
        kernel_grouped_tn(
            A,
            B,
            C,
            A_scale,
            B_scale,
            group_offs,
            value_attrs=attrs,
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_tn


# Compilation cache: (K, G, trans_b, out_fp16, cbsz, blgp) -> compiled launch.
# This caches the COMPILED KERNEL (not any result/quant/transpose) — keeping
# kernel reuse across calls without re-tracing; the Rule-11 ban is on result
# caches, not compilation.
_GROUPED_LAUNCH_CACHE: dict = {}

# Dispatch knobs are read ONCE at import (config, not results — Rule-11 safe).
# 5 per-call os.environ.get() lookups were ~5us of fixed CPU dispatch overhead,
# which dominates small/short-K shapes (e.g. qwen B4 M2048: wrapper ~16us of a
# 100us call). Set GROUPED_NT_FORCE_ENV=1 to re-read env per call (for the rare
# per-call env-toggle diagnostic).
_GRP_NT_PERSISTENT = os.environ.get("GROUPED_NT_PERSISTENT", "1") == "1"
_GRP_NN_PERSISTENT = os.environ.get("GROUPED_NN_PERSISTENT", "1") == "1"
_GRP_NT_XCD = int(os.environ.get("GROUPED_NT_XCD", "8"))
_GRP_NN_XCD = int(os.environ.get("GROUPED_NN_XCD", "8"))
_GRP_AGPR = os.environ.get("GROUPED_AGPR", "1") == "1"
_GRP_WGRAD_XCD = int(os.environ.get("GROUPED_WGRAD_XCD", "8"))
_GRP_FORCE_ENV = os.environ.get("GROUPED_NT_FORCE_ENV", "0") == "1"


def grouped_gemm_fp8_tensorwise_flydsl_kernel(
    a: "torch.Tensor",
    b: "torch.Tensor",
    a_scale: "torch.Tensor",
    b_scale: "torch.Tensor",
    group_offs: "torch.Tensor",
    trans_b: bool = False,
    out_dtype=torch.bfloat16,
) -> "torch.Tensor":
    """FlyDSL per-tensor grouped fp8 GEMM (M-grouped), matching the Triton entry.

    out[offs[g]:offs[g+1], :] = a[offs[g]:offs[g+1], :] @ B_view[g] * a_scale * b_scale
      trans_b=True  (forward): b [G, N, K] (b[g]^T); NT kernel.
      trans_b=False (dgrad)  : b [G, K, N];          NN kernel.
    a [M_total, K] fp8; a_scale/b_scale scalar fp32; group_offs [G+1] int.
    """
    assert a.ndim == 2 and b.ndim == 3
    M_total, K = a.shape
    G = b.shape[0]
    N = b.shape[1] if trans_b else b.shape[2]
    K_b = b.shape[2] if trans_b else b.shape[1]
    assert K == K_b, f"K mismatch a={K} b={K_b}"

    out = torch.empty((M_total, N), device=a.device, dtype=out_dtype)
    go32 = group_offs if group_offs.dtype == torch.int32 else group_offs.to(torch.int32)
    out_fp16 = out_dtype == torch.float16
    cbsz = 1 if a.dtype == torch.float8_e5m2 else 0
    blgp = 1 if b.dtype == torch.float8_e5m2 else 0

    # Dispatch knobs read once at import (see module top). fwd (NT) / dgrad (NN)
    # use the persistent CPU-sync-free kernels; XCD-remap default 8 (per-XCD L2
    # reuse, +2.2pp fwd / +1.3pp dgrad); AGPR-inplace accum default on.
    if _GRP_FORCE_ENV:
        nt_persistent = os.environ.get("GROUPED_NT_PERSISTENT", "1") == "1"
        nn_persistent = os.environ.get("GROUPED_NN_PERSISTENT", "1") == "1"
        nt_xcd = int(os.environ.get("GROUPED_NT_XCD", "8"))
        nn_xcd = int(os.environ.get("GROUPED_NN_XCD", "8"))
        grp_agpr = os.environ.get("GROUPED_AGPR", "1") == "1"
    else:
        nt_persistent, nn_persistent = _GRP_NT_PERSISTENT, _GRP_NN_PERSISTENT
        nt_xcd, nn_xcd, grp_agpr = _GRP_NT_XCD, _GRP_NN_XCD, _GRP_AGPR
    persistent = nt_persistent if trans_b else nn_persistent
    key = (K, G, trans_b, out_fp16, cbsz, blgp, persistent, nt_xcd, nn_xcd, grp_agpr)
    launch = _GROUPED_LAUNCH_CACHE.get(key)
    if launch is None:
        if trans_b:
            if persistent:
                launch = compile_grouped_nt_persistent(
                    K=K, G=G, num_xcd=nt_xcd, agpr_inplace=grp_agpr, out_fp16=out_fp16, cbsz=cbsz, blgp=blgp
                )
            else:
                launch = compile_grouped_nt(K=K, G=G, out_fp16=out_fp16, cbsz=cbsz, blgp=blgp)
        else:
            if persistent:
                launch = compile_grouped_nn_persistent(
                    K=K, G=G, num_xcd=nn_xcd, agpr_inplace=grp_agpr, out_fp16=out_fp16, cbsz=cbsz, blgp=blgp
                )
            else:
                launch = compile_grouped_nn(K=K, G=G, out_fp16=out_fp16, cbsz=cbsz, blgp=blgp)
        _GROUPED_LAUNCH_CACHE[key] = launch

    a_i8 = a.view(torch.int8).reshape(-1)
    b_i8 = b.view(torch.int8).reshape(-1)
    launch(
        a_i8,
        b_i8,
        out.view(-1),
        a_scale.float().reshape(1),
        b_scale.float().reshape(1),
        go32,
        M_total,
        N,
        torch.cuda.current_stream(),
    )
    return out


# wgrad compilation cache: (OUT_M, OUT_N, G, out_fp16, cbsz, blgp) -> launch.
_GROUPED_WGRAD_LAUNCH_CACHE: dict = {}


def grouped_gemm_fp8_variable_k_tensorwise_flydsl_kernel(
    lhs: "torch.Tensor",
    rhs: "torch.Tensor",
    lhs_scale: "torch.Tensor",
    rhs_scale: "torch.Tensor",
    group_offs: "torch.Tensor",
    out_dtype=torch.bfloat16,
) -> "torch.Tensor":
    """FlyDSL per-tensor variable-K grouped fp8 GEMM (wgrad), matching the
    Triton variable-K entry.

    C[g] = lhs[offs[g]:offs[g+1]]^T @ rhs[offs[g]:offs[g+1]] * lhs_scale * rhs_scale
    lhs [M_total, OUT_M] fp8, rhs [M_total, OUT_N] fp8, out [G, OUT_M, OUT_N].
    lhs_scale/rhs_scale scalar fp32; group_offs [G+1] int. The caller (backend)
    has already applied the trans_c lhs/rhs swap.
    """
    assert lhs.ndim == 2 and rhs.ndim == 2
    assert lhs.shape[0] == rhs.shape[0], f"M_total mismatch lhs={lhs.shape[0]} rhs={rhs.shape[0]}"
    OUT_M = lhs.shape[1]
    OUT_N = rhs.shape[1]
    G = group_offs.shape[0] - 1

    out = torch.empty((G, OUT_M, OUT_N), device=lhs.device, dtype=out_dtype)
    go32 = group_offs.to(torch.int32)
    out_fp16 = out_dtype == torch.float16
    cbsz = 1 if lhs.dtype == torch.float8_e5m2 else 0
    blgp = 1 if rhs.dtype == torch.float8_e5m2 else 0

    wgrad_xcd = int(os.environ.get("GROUPED_WGRAD_XCD", "8")) if _GRP_FORCE_ENV else _GRP_WGRAD_XCD
    key = (OUT_M, OUT_N, G, out_fp16, cbsz, blgp, wgrad_xcd)
    launch = _GROUPED_WGRAD_LAUNCH_CACHE.get(key)
    if launch is None:
        launch = compile_grouped_tn_wgrad(
            OUT_M=OUT_M, OUT_N=OUT_N, G=G, num_xcd=wgrad_xcd, out_fp16=out_fp16, cbsz=cbsz, blgp=blgp
        )
        _GROUPED_WGRAD_LAUNCH_CACHE[key] = launch

    lhs_i8 = lhs.view(torch.int8).reshape(-1)
    rhs_i8 = rhs.view(torch.int8).reshape(-1)
    launch(
        lhs_i8,
        rhs_i8,
        out.view(-1),
        lhs_scale.float().reshape(1),
        rhs_scale.float().reshape(1),
        go32,
        torch.cuda.current_stream(),
    )
    return out
