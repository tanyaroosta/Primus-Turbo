###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shared per-tile emit API for the dense FP8 GEMM kernels (FlyDSL).

Decouples the per-tile compute (prelude -> uniform-K pipeline -> epilog -> store)
from the per-kernel scheduler/launch so the GEMM tile is written once and reused
by the NT, NN and TN layouts. Design follows ``docs/TILE_API.md``:

  - ``make_tile_spec(...)`` is host-side (``@lru_cache``); it resolves the
    compile-time geometry + the ``@fx.struct`` shared storage + the layout policy.
  - ``TileSpec.emit(...)`` runs at trace time inside ``@flyc.kernel`` and splices
    the exact op sequence inline -> bit-identical IR vs the standalone kernels
    (perf-neutral by construction; see ``docs/TILE_API.md`` section 5/7).

The op sequence here is moved verbatim from ``gemm_fp8_kernel.py``'s
``_compile_dense_{nt,nn,tn}``; the only seams are compile-time layout/dtype
policy (loaders, swizzle, base offsets, k-step unit, LDS layout, inplace MFMA,
K-tail mask, end-of-iter drain). This module must NOT contain
``from __future__ import annotations`` (it would stringify the ``@fx.struct``
field annotations and break the LDS layout computation)."""

import functools

# isort: off
from primus_turbo.flydsl.utils.gemm_helper import (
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
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.ast_rewriter import ReplaceIfWithDispatch
from flydsl.expr import arith
from flydsl.expr import range_constexpr, rocdl

# isort: on


def _emit_if_then(cond, then_fn):
    """Emit a runtime (dynamic-cond) ``if cond: then_fn()`` from a free function.

    The ``@flyc.kernel`` AST transform rewrites a lexical ``if`` on a dynamic
    value into ``scf_if_dispatch(cond, then_fn)``; that rewrite is body-only, so
    inside this shared free function we must call the same primitive directly.
    Emits the identical scf.if -> bit-identical IR vs the standalone kernels."""
    ReplaceIfWithDispatch.scf_if_dispatch(cond, then_fn)


BLOCK_K = 128
# TN bank-spread LDS chunk stride: 1056 (=1024+32) un-aligns the per-wave chunk
# base across LDS banks to remove the transpose-read bank conflict; the G2S
# writer and the S2R reader must use the same value.
_LDS_CS = 1056


# ──────────────────────────────────────────────────────────────────────
# Scheduler (caller-side tile-id mapping; trace-time expr builder). One helper
# for all layouts: group_n==0 is the 1D GROUP_M swizzle used by NT/NN (and by
# TN's default); group_n>0 is TN's 2D band. The emitted block_m/block_n
# arithmetic matches the standalone kernels.
# ──────────────────────────────────────────────────────────────────────
def _schedule(c_m, n_blocks, block_m_size, GROUP_M, group_n, num_xcd):
    """tile-id -> (block_m, block_n) after the XCD-aware PID remap. group_n==0:
    1D GROUP_M super-row swizzle for L2 reuse; group_n>0: 2D band (N split into
    width-group_n bands, GROUP_M inside each). group_size clamps the last band so
    any GROUP_M/group_n >= 1 is correct (arith.select = integer min). Bijection."""
    num_pid_m = ceildiv(c_m, block_m_size)
    pid = xcd_remap_pid(fx.block_idx.x, num_pid_m * n_blocks, num_xcd)
    if group_n > 0:
        band_tiles = num_pid_m * group_n
        band = pid // band_tiles
        pid_in_band = pid % band_tiles
        band_n0 = band * group_n
        rem_n = n_blocks - band_n0
        band_w = arith.select(rem_n < group_n, rem_n, fx.Int32(group_n))
        nig = GROUP_M * band_w
        gid = pid_in_band // nig
        pig = pid_in_band % nig
        fpm = gid * GROUP_M
        rem_m = num_pid_m - fpm
        gsm = arith.select(rem_m < GROUP_M, rem_m, fx.Int32(GROUP_M))
        return fpm + (pig % gsm), band_n0 + (pig // gsm)
    nig = GROUP_M * n_blocks
    gid = pid // nig
    pig = pid % nig
    fpm = gid * GROUP_M
    rem_m = num_pid_m - fpm
    gsm = arith.select(rem_m < GROUP_M, rem_m, fx.Int32(GROUP_M))
    return fpm + (pig % gsm), pig // gsm


# ──────────────────────────────────────────────────────────────────────
# Tile spec: compile-time geometry + layout policy + shared storage.
# ──────────────────────────────────────────────────────────────────────
class TileSpec:
    """Compile-time tile geometry + layout/dtype policy + ``@fx.struct`` shared
    storage. Built host-side by ``make_tile_spec``; ``emit`` splices the tile
    inline inside ``@flyc.kernel``."""

    def __init__(
        self,
        *,
        layout,
        K,
        BLOCK_M,
        BLOCK_N,
        GROUP_M,
        num_xcd,
        group_n,
        nt_vmcnt,
        vmcnt_hint,
        b_inline_asm_load,
        cbsz,
        blgp,
        out_fp16,
    ):
        assert layout in ("nt", "nn", "tn")
        assert BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
        # Odd-K native K-tail: ceil(K/128) iters; last iter length K_TAIL (0 = exact
        # multiple). NT/NN mask the tail's invalid A K-columns; TN's K-rows are OOB.
        K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
        K_TAIL = K % BLOCK_K
        assert K_ITERS >= 2, f"K_ITERS={K_ITERS} too small; need K >= 129 (ceil(K/128) >= 2)"

        N_TILES_A = BLOCK_M // 64
        N_TILES_B = BLOCK_N // 128
        N_ACCUMS = N_TILES_A * N_TILES_B
        assert N_ACCUMS > 0
        LDS_BLOCK_M = BLOCK_M // 2
        LDS_BLOCK_N = BLOCK_N // 2

        if layout == "tn":
            # TN A path uses the wave-coop tr8 transpose load, whose K_log spans
            # [0, 128) and needs 2 G2S rounds; force >= 2 / 16K slot for BM=128.
            N_LDS_STEPS_A = max(LDS_BLOCK_M // 64, 2)
            N_LDS_STEPS_B = LDS_BLOCK_N // 64
            chunk_stride = _LDS_CS
            # a_lds_size: N rounds x 8 waves x chunk_stride, padded to stride.
            a_lds_size = max(LDS_BLOCK_M * BLOCK_K, 2 * 8 * 1024) // 1024 * _LDS_CS
            b_lds_size = (LDS_BLOCK_N * BLOCK_K) // 1024 * _LDS_CS
        else:
            N_LDS_STEPS_A = LDS_BLOCK_M // 64
            N_LDS_STEPS_B = LDS_BLOCK_N // 64
            chunk_stride = 1024
            a_lds_size = LDS_BLOCK_M * BLOCK_K
            b_lds_size = LDS_BLOCK_N * BLOCK_K
        N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)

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

        self.layout = layout
        self.K = K
        self.BLOCK_M = BLOCK_M
        self.BLOCK_N = BLOCK_N
        self.GROUP_M = GROUP_M
        self.num_xcd = num_xcd
        self.group_n = group_n
        self.nt_vmcnt = nt_vmcnt
        self.vmcnt_hint = vmcnt_hint
        self.b_inline_asm_load = b_inline_asm_load
        self.cbsz = cbsz
        self.blgp = blgp
        self.out_fp16 = out_fp16

        self.K_ITERS = K_ITERS
        self.K_TAIL = K_TAIL
        self.N_TILES_A = N_TILES_A
        self.N_TILES_B = N_TILES_B
        self.N_ACCUMS = N_ACCUMS
        self.LDS_BLOCK_M = LDS_BLOCK_M
        self.LDS_BLOCK_N = LDS_BLOCK_N
        self.N_LDS_STEPS_A = N_LDS_STEPS_A
        self.N_LDS_STEPS_B = N_LDS_STEPS_B
        self.N_LDS_ROUNDS = N_LDS_ROUNDS
        self.chunk_stride = chunk_stride
        self.shared_storage = SharedStorage

        # Layout policy seams.
        self.materialize_tid = layout in ("nn", "tn")  # tr16 S2R load-order fix
        self.mask_a_in_tail = layout in ("nt", "nn")  # A [M,K] tail K-cols in-bounds
        self.end_iter_drain = nt_vmcnt if layout == "nt" else None  # NT G2S race fix
        self.main_b0_no_drain = layout == "tn"  # TN b0 covered by following a0 drain
        self.inplace_mma = layout == "tn"  # asm-inplace MFMA (accum in AGPR)

        # JIT cache-key discriminator: all geometry lives in this one opaque spec,
        # which FlyDSL's cache-key collector cannot hash; the kernel closure
        # references this scalar tuple so distinct specs hash distinctly. See
        # flydsl jit_function._collect_closure_scalar_vals.
        self.cache_tag = (
            layout,
            K,
            BLOCK_M,
            BLOCK_N,
            GROUP_M,
            num_xcd,
            group_n,
            nt_vmcnt,
            vmcnt_hint,
            b_inline_asm_load,
            cbsz,
            blgp,
            out_fp16,
        )

    # ──────────────────────────────────────────────────────────────────
    def emit(self, *, A, B, C, A_scale, B_scale, c_m, c_n):
        """Splice the whole tile inline: scheduler -> setup -> pipeline -> store.
        Call inside ``@flyc.kernel`` with the (flattened) tensors and dims."""
        layout = self.layout
        BLOCK_M = self.BLOCK_M
        BLOCK_N = self.BLOCK_N
        K = self.K
        LDS_BLOCK_M = self.LDS_BLOCK_M
        LDS_BLOCK_N = self.LDS_BLOCK_N
        N_TILES_A = self.N_TILES_A
        N_TILES_B = self.N_TILES_B
        N_LDS_ROUNDS = self.N_LDS_ROUNDS

        # Materialize thread_idx.x before any lazy tr16 S2R use (nn/tn).
        if self.materialize_tid:
            _ = str(fx.thread_idx.x)
        F8_IR_t = fx.Float8E4M3FN.ir_type

        n_blocks = ceildiv(c_n, BLOCK_N)

        lds = fx.SharedAllocator().allocate(self.shared_storage).peek()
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

        # Scheduler (caller-side tile-id mapping; xcd swizzle). group_n is 0 for
        # NT/NN (1D GROUP_M swizzle) and the configured band width for TN.
        block_m, block_n = _schedule(c_m, n_blocks, BLOCK_M, self.GROUP_M, self.group_n, self.num_xcd)

        # Base offsets + k-step unit (the layout seam: NT/NN A row-major K-contig
        # -> *K base & unit BLOCK_K; TN A [K,M] & NN/TN B [K,N] -> K-row strided).
        if layout == "nt":
            A0_gl_offset = (block_m * BLOCK_M) * K
            A1_gl_offset = (block_m * BLOCK_M + LDS_BLOCK_M) * K
            B0_gl_offset = (block_n * BLOCK_N) * K
            B1_gl_offset = (block_n * BLOCK_N + LDS_BLOCK_N) * K
            a_k_mult = 1
            b_k_mult = 1
        elif layout == "nn":
            A0_gl_offset = (block_m * BLOCK_M) * K
            A1_gl_offset = (block_m * BLOCK_M + LDS_BLOCK_M) * K
            B0_gl_offset = block_n * BLOCK_N + 0
            B1_gl_offset = block_n * BLOCK_N + LDS_BLOCK_N
            a_k_mult = 1
            b_k_mult = c_n
        else:  # tn
            A0_gl_offset = block_m * BLOCK_M + 0
            A1_gl_offset = block_m * BLOCK_M + LDS_BLOCK_M
            B0_gl_offset = block_n * BLOCK_N + 0
            B1_gl_offset = block_n * BLOCK_N + LDS_BLOCK_N
            a_k_mult = c_m
            b_k_mult = c_n

        gA = make_fp8_buffer_tensor(A, F8_IR_t)
        gB = make_fp8_buffer_tensor(B, F8_IR_t)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

        # Global-load swizzle (NT row-major K-contig; NN/TN K-row strided byte view).
        if layout == "nt":
            gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
        elif layout == "nn":
            gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle_nn(lane_id, wave_id, c_n, N_LDS_ROUNDS)
        else:  # tn
            gl_off_a = compute_global_swizzle_nn(lane_id, wave_id, c_m, N_LDS_ROUNDS)
            gl_off_b = compute_global_swizzle_nn(lane_id, wave_id, c_n, N_LDS_ROUNDS)

        mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
        if self.inplace_mma:
            # asm-inplace MFMA (accum in AGPR); cbsz/blgp select srcA/srcB fp8 fmt.
            _mm = "2"
            _cbsz = self.cbsz
            _blgp = self.blgp
            mfma._do_mma = lambda _a, _b, _c, _m=_mm: asm_mma_do(_a, _b, _c, mode=_m, cbsz=_cbsz, blgp=_blgp)
        elif self.cbsz or self.blgp:
            # E5M2 / hybrid: rebuild the MFMA atom with per-operand fp8 fmt
            # (cbsz->srcA, blgp->srcB). Same instruction family / frag layout.
            _ea = fx.Float8E5M2 if self.cbsz else fx.Float8E4M3FN
            _eb = fx.Float8E5M2 if self.blgp else fx.Float8E4M3FN
            mfma.atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, _ea, _eb))

        cs = self.chunk_stride
        if layout == "nt":
            a_g2s = G2SLoader(a_div, gl_off_a, self.N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = G2SLoader(b_div, gl_off_b, self.N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            b_s2r = S2RLoader(wave_n, N_TILES_B)
        elif layout == "nn":
            a_g2s = G2SLoader(a_div, gl_off_a, self.N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = G2SLoader(b_div, gl_off_b, self.N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            b_s2r = S2RLoaderTr(
                wave_n, N_TILES_B, 32, inline_asm=self.b_inline_asm_load, vmcnt_hint=self.vmcnt_hint
            )
        else:  # tn
            a_g2s = G2SLoader(a_div, gl_off_a, self.N_LDS_STEPS_A, F8_IR_t, wave_id, chunk_stride=cs)
            b_g2s = G2SLoader(b_div, gl_off_b, self.N_LDS_STEPS_B, F8_IR_t, wave_id, chunk_stride=cs)
            a_s2r = S2RLoaderTr(
                wave_m,
                N_TILES_A,
                LDS_BLOCK_M // 2,
                inline_asm=True,
                vmcnt_hint=self.vmcnt_hint,
                chunk_stride=cs,
            )
            b_s2r = S2RLoaderTr(
                wave_n, N_TILES_B, 32, inline_asm=True, vmcnt_hint=self.vmcnt_hint, chunk_stride=cs
            )

        _out_ty = fx.Float16 if self.out_fp16 else fx.BFloat16
        store_c = StoreCPerTensor(A_scale, B_scale, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B, _out_ty)

        self._pipeline(
            a_g2s=a_g2s,
            b_g2s=b_g2s,
            a_s2r=a_s2r,
            b_s2r=b_s2r,
            mfma=mfma,
            store_c=store_c,
            a_cur0=a_cur0,
            a_cur1=a_cur1,
            a_next0=a_next0,
            a_next1=a_next1,
            b_cur0=b_cur0,
            b_cur1=b_cur1,
            b_next0=b_next0,
            b_next1=b_next1,
            A0_gl_offset=A0_gl_offset,
            A1_gl_offset=A1_gl_offset,
            B0_gl_offset=B0_gl_offset,
            B1_gl_offset=B1_gl_offset,
            a_k_mult=a_k_mult,
            b_k_mult=b_k_mult,
            lane_id=lane_id,
            wave_m=wave_m,
            wave_n=wave_n,
            block_m=block_m,
            block_n=block_n,
        )

    # ──────────────────────────────────────────────────────────────────
    def _pipeline(
        self,
        *,
        a_g2s,
        b_g2s,
        a_s2r,
        b_s2r,
        mfma,
        store_c,
        a_cur0,
        a_cur1,
        a_next0,
        a_next1,
        b_cur0,
        b_cur1,
        b_next0,
        b_next1,
        A0_gl_offset,
        A1_gl_offset,
        B0_gl_offset,
        B1_gl_offset,
        a_k_mult,
        b_k_mult,
        lane_id,
        wave_m,
        wave_n,
        block_m,
        block_n,
    ):
        """The uniform-K software pipeline: prelude -> main K-loop -> epilog1 ->
        epilog2 (K-tail) -> scale+store. Op sequence is identical across NT/NN/TN;
        the seams are (a_k_mult, b_k_mult) k-step units, the K-tail A mask, the
        TN main-loop b0 ``drain=False``, and the NT end-of-iter G2S drain."""
        N_LDS_STEPS_A = self.N_LDS_STEPS_A
        N_LDS_STEPS_B = self.N_LDS_STEPS_B
        N_TILES_A = self.N_TILES_A
        N_TILES_B = self.N_TILES_B
        N_ACCUMS = self.N_ACCUMS
        LDS_BLOCK_M = self.LDS_BLOCK_M
        LDS_BLOCK_N = self.LDS_BLOCK_N
        BLOCK_M = self.BLOCK_M
        BLOCK_N = self.BLOCK_N
        K_ITERS = self.K_ITERS
        K_TAIL = self.K_TAIL
        end_iter_drain = self.end_iter_drain
        main_b0_no_drain = self.main_b0_no_drain
        mask_a = self.mask_a_in_tail

        c00_frag = [mfma.zero_value] * N_ACCUMS
        c01_frag = [mfma.zero_value] * N_ACCUMS
        c10_frag = [mfma.zero_value] * N_ACCUMS
        c11_frag = [mfma.zero_value] * N_ACCUMS

        # Prelude: k=0 -> cur, k=1 -> next (a_next1 lazily on first main iter).
        b_g2s.load(b_cur0, B0_gl_offset + 0 * BLOCK_K * b_k_mult)
        a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K * a_k_mult)
        b_g2s.load(b_cur1, B1_gl_offset + 0 * BLOCK_K * b_k_mult)
        a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K * a_k_mult)

        _emit_if_then(wave_m == 1, lambda: rocdl.s_barrier())

        wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)

        b_g2s.load(b_next0, B0_gl_offset + 1 * BLOCK_K * b_k_mult)
        a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K * a_k_mult)
        b_g2s.load(b_next1, B1_gl_offset + 1 * BLOCK_K * b_k_mult)

        wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

        # Main K-loop. Each iter: s2r {a0,b0,b1,a1} -> 4 mma (c00->c01->c10->c11)
        # interleaved with k+1 (a_next1) and k+2 (a_cur0, b_cur0, b_cur1) prefetches.
        for k in range_constexpr(K_ITERS - 2):
            if main_b0_no_drain:
                # b0 drain=False: covered by the following a0 load's lgkmcnt(0)
                # before c00 consumes b0 (TN).
                b0_frag = b_s2r.load(b_cur0, drain=False)
            else:
                b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K * a_k_mult)
            rocdl.s_barrier()

            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            b1_frag = b_s2r.load(b_cur1)
            b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * BLOCK_K * b_k_mult)
            rocdl.s_barrier()

            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            a1_frag = a_s2r.load(a_cur1)
            a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K * a_k_mult)
            rocdl.s_barrier()

            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * BLOCK_K * b_k_mult)
            wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)

            rocdl.s_setprio(1)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            if end_iter_drain is not None and end_iter_drain >= 0:
                _llvm.inline_asm(
                    res=None,
                    operands_=[],
                    asm_string=f"s_waitcnt vmcnt({end_iter_drain})",
                    constraints="",
                    has_side_effects=True,
                )  # end-of-iter G2S drain (race fix)
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

        # Epilog 1 (k = K_ITERS - 2). The a_g2s.load(a_next1, A1 + (k+1)*step)
        # line is the c10/c11 stale-a1 pipeline fix.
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
        a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K * a_k_mult)  # stale-a1 fix
        rocdl.s_barrier()

        rocdl.s_setprio(1)
        c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
        rocdl.s_setprio(0)
        rocdl.s_barrier()

        a_cur0, a_next0 = a_next0, a_cur0
        a_cur1, a_next1 = a_next1, a_cur1
        b_cur0, b_next0 = b_next0, b_cur0
        b_cur1, b_next1 = b_next1, b_cur1

        # Epilog 2 (k = K_ITERS - 1) -- the K-tail block. NT/NN mask the A operand
        # so invalid K-columns (>= K_TAIL) contribute 0 (no-op when K_TAIL==0);
        # TN needs no mask (its A K-rows are fully OOB and clamp to 0).
        a0_frag = a_s2r.load(a_cur0)
        if mask_a:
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
        if mask_a:
            a1_frag = mask_a_tail(a1_frag, lane_id, K_TAIL)
        rocdl.s_barrier()

        rocdl.s_setprio(1)
        c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)
        c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
        rocdl.s_setprio(0)
        rocdl.s_barrier()

        # Scale + store.
        wave_n_offset = wave_n * (N_TILES_B * 16)
        wave_m_offset = wave_m * (N_TILES_A * 16)
        base_row = block_m * BLOCK_M + wave_m_offset
        base_col = block_n * BLOCK_N + wave_n_offset

        store_c.store(c00_frag, base_row + 0, base_col + 0)
        store_c.store(c01_frag, base_row + 0, base_col + LDS_BLOCK_N)
        store_c.store(c10_frag, base_row + LDS_BLOCK_M, base_col + 0)
        store_c.store(c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)


@functools.lru_cache(maxsize=256)
def make_tile_spec(
    *,
    layout,
    K,
    BLOCK_M=256,
    BLOCK_N=256,
    GROUP_M=1,
    num_xcd=8,
    group_n=0,
    nt_vmcnt=3,
    vmcnt_hint=2,
    b_inline_asm_load=False,
    cbsz=0,
    blgp=0,
    out_fp16=False,
):
    """Host-side tile spec factory (cached). ``layout`` in {nt, nn, tn}."""
    return TileSpec(
        layout=layout,
        K=K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        GROUP_M=GROUP_M,
        num_xcd=num_xcd,
        group_n=group_n,
        nt_vmcnt=nt_vmcnt,
        vmcnt_hint=vmcnt_hint,
        b_inline_asm_load=b_inline_asm_load,
        cbsz=cbsz,
        blgp=blgp,
        out_fp16=out_fp16,
    )


# ──────────────────────────────────────────────────────────────────────
# Tiled kernel builders. Drop-in replacements for the standalone
# ``_compile_dense_{nt,nn,tn}`` (same signature / returned launcher) that build
# the kernel from the shared TileSpec.emit.
# ──────────────────────────────────────────────────────────────────────
def _make_tiled_launch(spec, waves_per_eu, agpr_alloc):
    """Wrap ``spec.emit`` in a ``@flyc.kernel`` + ``@flyc.jit`` launch (one body
    for all layouts; the layout policy is entirely inside ``spec``). The kernel
    references ``spec.cache_tag`` so the JIT cache distinguishes configs; its
    __name__ matches the standalone (``kernel_dense_<layout>``) so the emitted
    symbol is identical."""
    tag = spec.cache_tag

    def kernel(A, B, C, A_scale, B_scale, c_m: fx.Int32, c_n: fx.Int32):
        _ = tag  # JIT cache-key discriminator; emits no IR
        spec.emit(A=A, B=B, C=C, A_scale=A_scale, B_scale=B_scale, c_m=c_m, c_n=c_n)

    kernel.__name__ = "kernel_dense_" + spec.layout
    kernel.__qualname__ = kernel.__name__
    kernel = flyc.kernel(kernel, known_block_size=[512, 1, 1])

    @flyc.jit
    def launch(A, B, C, A_scale, B_scale, c_m: fx.Int32, c_n: fx.Int32, stream: fx.Stream):
        grid_x = ceildiv(c_m, spec.BLOCK_M) * ceildiv(c_n, spec.BLOCK_N)
        kernel(
            A,
            B,
            C,
            A_scale,
            B_scale,
            c_m,
            c_n,
            value_attrs=make_value_attrs(waves_per_eu, agpr_alloc, "512,512"),
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


@functools.lru_cache(maxsize=256)
def compile_dense_nt_tiled(
    K: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    GROUP_M: int = 1,
    waves_per_eu: int = 2,
    agpr_alloc: int = 0,
    nt_vmcnt: int = 3,
    num_xcd: int = 8,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
):
    """NT: A [M,K] K-contig, B_T [N,K] K-contig (= B^T of [K,N]), C [M,N]."""
    spec = make_tile_spec(
        layout="nt",
        K=K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        GROUP_M=GROUP_M,
        num_xcd=num_xcd,
        nt_vmcnt=nt_vmcnt,
        cbsz=cbsz,
        blgp=blgp,
        out_fp16=out_fp16,
    )
    return _make_tiled_launch(spec, waves_per_eu, agpr_alloc)


@functools.lru_cache(maxsize=128)
def compile_dense_nn_tiled(
    K: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    GROUP_M: int = 4,
    num_xcd: int = 8,
    waves_per_eu: int = 2,
    agpr_alloc: int = 0,
    b_inline_asm_load: bool = False,
    vmcnt_hint: int = 2,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
):
    """NN: A [M,K], B [K,N], C [M,N]."""
    if b_inline_asm_load and agpr_alloc == 0:
        raise ValueError(
            "b_inline_asm_load=True requires agpr_alloc > 0 (a compiler-decided "
            "AGPR count conflicts with the inline-asm operand constraints); "
            "pin AGPR to a nonzero value such as 32."
        )
    spec = make_tile_spec(
        layout="nn",
        K=K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        GROUP_M=GROUP_M,
        num_xcd=num_xcd,
        vmcnt_hint=vmcnt_hint,
        b_inline_asm_load=b_inline_asm_load,
        cbsz=cbsz,
        blgp=blgp,
        out_fp16=out_fp16,
    )
    return _make_tiled_launch(spec, waves_per_eu, agpr_alloc)


@functools.lru_cache(maxsize=128)
def compile_dense_tn_tiled(
    K: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    GROUP_M: int = 4,
    waves_per_eu: int = 2,
    vmcnt_hint: int = 3,
    group_n: int = 0,
    num_xcd: int = 8,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
):
    """TN: A [K,M], B [K,N], C [M,N] = A^T @ B. Forces 128 AGPRs (inplace MFMA)."""
    spec = make_tile_spec(
        layout="tn",
        K=K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        GROUP_M=GROUP_M,
        num_xcd=num_xcd,
        group_n=group_n,
        vmcnt_hint=vmcnt_hint,
        cbsz=cbsz,
        blgp=blgp,
        out_fp16=out_fp16,
    )
    return _make_tiled_launch(spec, waves_per_eu, agpr_alloc=128)
