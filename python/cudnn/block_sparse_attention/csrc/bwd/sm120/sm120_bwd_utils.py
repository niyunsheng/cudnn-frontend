# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared SM120 CuTe DSL primitives, preprocess, window-16 bitset KV matcher, Two-Tier LPT scheduler, and postprocess."""

import math
from typing import Optional, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Int32, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from cudnn._cutlass_compat import SmemAllocator
from cudnn.block_sparse_attention.csrc.utils.sm90_barriers import named_barrier_arrive, named_barrier_sync

LOG2_E = 1.44269504088896340736
MAX_SORT_CHUNK = 2048  # power of two; 2048 * 8B = 16 KiB SMEM
MAX_K2Q_SORT_LEN = 2048  # power of two; 2048 * 4B = 8 KiB SMEM
MATCH_WINDOW_KV = 16  # 16 KV64 blocks -> 16 x 16 = 256 candidate slots (1 per thread)
BITSET_WORDS = 64  # 64 x 32 = 2048 Q-blocks per bucket


@dsl_user_op
def red_add_v2_f32(gmem_ptr: cute.Pointer, a, b, *, loc=None, ip=None) -> None:
    """Issue a 64-bit vectorized global FP32 atomic reduction into L2."""
    llvm.inline_asm(
        None,
        [
            gmem_ptr.llvm_ptr,
            Float32(a).ir_value(loc=loc, ip=ip),
            Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "red.global.add.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def mbarrier_inval(mbar_ptr: cute.Pointer, *, loc=None, ip=None) -> None:
    """Invalidate a shared-memory mbarrier."""
    llvm.inline_asm(
        None,
        [mbar_ptr.toint(loc=loc, ip=ip).ir_value()],
        "mbarrier.inval.shared::cta.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def smem_atomic_or_u32(smem_ptr: cute.Pointer, mask, *, loc=None, ip=None) -> Uint32:
    """Atomically OR a 32-bit mask into shared memory and return the old 32-bit word."""
    res = llvm.inline_asm(
        Uint32.mlir_type,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(),
            Uint32(mask).ir_value(loc=loc, ip=ip),
        ],
        "atom.shared.or.b32 $0, [$1], $2;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return Uint32(res)


@dsl_user_op
def popc_u32(x, *, loc=None, ip=None) -> Int32:
    """Count set bits in a 32-bit word."""
    res = llvm.inline_asm(
        Int32.mlir_type,
        [Uint32(x).ir_value(loc=loc, ip=ip)],
        "popc.b32 $0, $1;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return Int32(res)


@dsl_user_op
def ctz_u32(x, *, loc=None, ip=None) -> Int32:
    """Return index (0..31) of the least-significant set bit in non-zero 32-bit word x."""
    res = llvm.inline_asm(
        Int32.mlir_type,
        [Uint32(x).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return Int32(res)


def get_smem_layout_atom(dtype: Type[cutlass.Numeric], k_dim: int) -> cute.ComposedLayout:
    """Swizzled row-major SMEM atom compatible with warp-level ldmatrix / stmatrix."""
    dtype_byte = const_expr(dtype.width // 8)
    bytes_per_row = const_expr(k_dim * dtype_byte)
    smem_k_block_size = (
        const_expr(128 if bytes_per_row % 128 == 0 else (64 if bytes_per_row % 64 == 0 else (32 if bytes_per_row % 32 == 0 else 16))) // dtype_byte
    )
    swizzle_bits = 4 if smem_k_block_size == 128 else (3 if smem_k_block_size == 64 else (2 if smem_k_block_size == 32 else 1))
    swizzle_base = 2 if dtype_byte == 4 else (3 if dtype_byte == 2 else 4)
    return cute.make_composed_layout(
        cute.make_swizzle(swizzle_bits, swizzle_base, swizzle_base),
        0,
        cute.make_ordered_layout(
            (8 if const_expr(k_dim % 32 == 0) else 16, smem_k_block_size),
            order=(1, 0),
        ),
    )


def tma_smem_layout_atom(dtype: Type[cutlass.Numeric], major_dim: int) -> cute.ComposedLayout:
    """K-major SMEM atom accepted by both TMA TensorMap loads and warp-MMA LDSM views."""
    major_mode_bits = major_dim * dtype.width
    contiguous_bits, swizzle_bits = next((c, b) for c, b in ((1024, 3), (512, 2), (256, 1), (128, 0)) if major_mode_bits % c == 0)
    contiguous_elems = contiguous_bits // dtype.width
    return cute.make_composed_layout(
        cute.make_swizzle(swizzle_bits, 4, 3),
        0,
        cute.make_layout((8, contiguous_elems), stride=(contiguous_elems, 1)),
    )


def mma_make_fragment_A(smem: cute.Tensor, thr_mma: cute.ThrMma) -> cute.Tensor:
    return thr_mma.make_fragment_A(thr_mma.partition_A(smem))


def mma_make_fragment_B(smem: cute.Tensor, thr_mma: cute.ThrMma) -> cute.Tensor:
    return thr_mma.make_fragment_B(thr_mma.partition_B(smem))


@cute.jit
def gemm_ss(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCsA: cute.Tensor,
    tCsB: cute.Tensor,
    smem_thr_copy_A: cute.TiledCopy,
    smem_thr_copy_B: cute.TiledCopy,
) -> None:
    """Pipelined SMEM x SMEM warp-MMA GEMM."""
    tCrA_copy_view = smem_thr_copy_A.retile(tCrA)
    tCrB_copy_view = smem_thr_copy_B.retile(tCrB)
    cute.copy(smem_thr_copy_A, tCsA[None, None, 0], tCrA_copy_view[None, None, 0])
    cute.copy(smem_thr_copy_B, tCsB[None, None, 0], tCrB_copy_view[None, None, 0])
    for k in cutlass.range_constexpr(cute.size(tCsA.shape[2])):
        if const_expr(k < cute.size(tCsA.shape[2]) - 1):
            cute.copy(smem_thr_copy_A, tCsA[None, None, k + 1], tCrA_copy_view[None, None, k + 1])
            cute.copy(smem_thr_copy_B, tCsB[None, None, k + 1], tCrB_copy_view[None, None, k + 1])
        cute.gemm(tiled_mma, acc, tCrA[None, None, k], tCrB[None, None, k], acc)


@cute.jit
def gemm_rs(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCsB: cute.Tensor,
    smem_thr_copy_B: cute.TiledCopy,
) -> None:
    """Pipelined RMEM x SMEM warp-MMA GEMM."""
    tCrB_copy_view = smem_thr_copy_B.retile(tCrB)
    cute.copy(smem_thr_copy_B, tCsB[None, None, 0], tCrB_copy_view[None, None, 0])
    for k in cutlass.range_constexpr(cute.size(tCrA.shape[2])):
        if const_expr(k < cute.size(tCrA.shape[2]) - 1):
            cute.copy(smem_thr_copy_B, tCsB[None, None, k + 1], tCrB_copy_view[None, None, k + 1])
        cute.gemm(tiled_mma, acc, tCrA[None, None, k], tCrB[None, None, k], acc)


@cute.jit
def release_to_producer(barrier_id: int, number_of_threads: int) -> None:
    """Order each consumer's last shared loads before it permits a TMA refill."""
    cute.arch.fence_proxy("async.shared", space="cta")
    named_barrier_arrive(barrier_id=barrier_id, number_of_threads=number_of_threads)


@cute.jit
def acquire_from_consumers(barrier_id: int, number_of_threads: int) -> None:
    """Wait until consumers finish generic-proxy reads before TMA async-proxy refill."""
    named_barrier_sync(barrier_id=barrier_id, number_of_threads=number_of_threads)
    cute.arch.fence_proxy("async.shared", space="cta")


@cute.jit
def dq_tile_offset(row: Int32, col: Int32) -> Int32:
    """FP32 element offset within a 32-row dQ tile, with contiguous 32 x 8 panels."""
    # Each MMA lane reduces two adjacent columns. Group the eight columns
    # covered by four lanes so consecutive rows in the warp stay adjacent.
    return (col // 8) * (32 * 8) + row * 8 + col % 8


def unpack_workspace(
    problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
    workspace: cute.Tensor,
    sparse_block_size: int,
    direct_kv: bool,
) -> Tuple[cute.Tensor, cute.Tensor, cute.Tensor, Optional[cute.Tensor], Optional[cute.Tensor]]:
    """View flat FP32 workspace as (dPsum, lse_log2, dQaccum, dKaccum, dVaccum)."""
    sq, sk, d, hb = problem_shape
    h, b = cute.size(hb[0]), cute.size(hb[1])
    d_pad = cute.round_up(d, 64)
    q_pad = cute.round_up(sq, sparse_block_size)
    k_pad = cute.round_up(sk, sparse_block_size)
    q_i64 = cutlass.Int64(q_pad)
    k_i64 = cutlass.Int64(k_pad)
    d_i64 = cutlass.Int64(d_pad)
    h_i64 = cutlass.Int64(h)
    b_i64 = cutlass.Int64(b)

    dPsum_elems = cute.assume(b_i64 * h_i64 * q_i64, divby=4)
    lse_elems = cute.assume(b_i64 * h_i64 * q_i64, divby=4)
    dQ_elems = cute.assume(b_i64 * h_i64 * q_i64 * d_i64, divby=4)

    dPsum_iter = workspace.iterator
    lse_iter = dPsum_iter + dPsum_elems
    dQ_iter = lse_iter + lse_elems

    dPsum = cute.make_tensor(dPsum_iter, cute.make_layout((b, h, q_pad), stride=(h_i64 * q_i64, q_i64, 1)))
    lse_log2 = cute.make_tensor(lse_iter, cute.make_layout((b, h, q_pad), stride=(h_i64 * q_i64, q_i64, 1)))
    dQaccum = cute.make_tensor(
        dQ_iter,
        cute.make_layout((b, h, q_pad * d_pad), stride=(h_i64 * q_i64 * d_i64, q_i64 * d_i64, 1)),
    )
    if const_expr(direct_kv):
        return dPsum, lse_log2, dQaccum, None, None

    dK_elems = cute.assume(b_i64 * h_i64 * k_i64 * d_i64, divby=4)
    dK_iter = dQ_iter + dQ_elems
    dV_iter = dK_iter + dK_elems
    dKaccum = cute.make_tensor(
        dK_iter,
        cute.make_layout((b, h, k_pad * d_pad), stride=(h_i64 * k_i64 * d_i64, k_i64 * d_i64, 1)),
    )
    dVaccum = cute.make_tensor(
        dV_iter,
        cute.make_layout((b, h, k_pad * d_pad), stride=(h_i64 * k_i64 * d_i64, k_i64 * d_i64, 1)),
    )
    return dPsum, lse_log2, dQaccum, dKaccum, dVaccum


class Sm120BwdAuxKernels:
    """Fused SM120 preprocess, window-16 bitset matcher & parallel partitioner, Two-Tier LPT scheduler, and converter."""

    vec_elems = 8  # 8 x BF16/FP16 = 16B (128-bit); 8 x FP32 = 32B (2 x 128-bit)
    preprocess_threads = 256
    match_threads = 256
    sort_threads = 256
    k2q_sort_threads = 128
    convert_threads = 256

    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        head_dim: int,
        sparse_block_size: int = 128,
        block_sizes_rank: int = 0,
        use_pdl: bool = True,
    ):
        self.dtype = dtype
        self.head_dim = head_dim
        self.head_dim_padded = int(math.ceil(head_dim / 64) * 64)
        self.sparse_block_size = sparse_block_size
        self.threads_per_row = self.head_dim_padded // self.vec_elems  # 16 for D=128, 8 for D=64
        self.preprocess_rows_per_cta = self.preprocess_threads // self.threads_per_row  # 16 or 32
        self.convert_rows_per_cta = self.convert_threads // self.threads_per_row  # 16 or 32
        self.block_sizes_rank = block_sizes_rank
        self.use_pdl = use_pdl

    @cute.kernel
    def preprocess_kernel(
        self,
        mO: cute.Tensor,  # (B, H, Sq, D)
        mdO: cute.Tensor,  # (B, H, Sq, D)
        mLSE: cute.Tensor,  # (B, H, Sq)
        mdPsum: cute.Tensor,  # (B, H, Sq_pad)
        mLSElog2: cute.Tensor,  # (B, H, Sq_pad)
        mdQaccum: cute.Tensor,  # (B, H, Sq_pad * D_pad)
        seqlen_q: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row_blk, head_idx, batch_idx = cute.arch.block_idx()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        q_pad = mdPsum.shape[2]
        d_pad = const_expr(self.head_dim_padded)
        vec = const_expr(self.vec_elems)
        threads_per_row = const_expr(self.threads_per_row)
        local_row = tidx // threads_per_row
        lane_in_row = tidx % threads_per_row
        row = row_blk * self.preprocess_rows_per_cta + local_row

        if row < q_pad:
            # Clear the entire padded buffer linearly, independent of the dQ layout.
            c0 = lane_in_row * vec
            row_col_i64 = cutlass.Int64(row) * d_pad + c0
            dq_ptr = cute.make_ptr(
                Float32,
                (mdQaccum.iterator + cute.crd2idx((batch_idx, head_idx, row_col_i64), mdQaccum.layout)).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            gZero = cute.make_tensor(dq_ptr, cute.make_layout((vec,)))
            rZero = cute.make_rmem_tensor((vec,), Float32)
            rZero.fill(0.0)
            cute.autovec_copy(rZero, gZero)

            acc_sum = Float32(0.0)
            if row < seqlen_q and c0 < self.head_dim:
                o_ptr = cute.make_ptr(
                    self.dtype,
                    (mO.iterator + cute.crd2idx((batch_idx, head_idx, row, c0), mO.layout)).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                do_ptr = cute.make_ptr(
                    self.dtype,
                    (mdO.iterator + cute.crd2idx((batch_idx, head_idx, row, c0), mdO.layout)).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                gO = cute.make_tensor(o_ptr, cute.make_layout((vec,)))
                gdO = cute.make_tensor(do_ptr, cute.make_layout((vec,)))
                rO = cute.make_rmem_tensor((vec,), self.dtype)
                rdO = cute.make_rmem_tensor((vec,), self.dtype)
                cute.autovec_copy(gO, rO)
                cute.autovec_copy(gdO, rdO)
                for c in cutlass.range_constexpr(vec):
                    acc_sum = acc_sum + Float32(rO[c]) * Float32(rdO[c])

            if const_expr(threads_per_row >= 16):
                acc_sum = acc_sum + cute.arch.shuffle_sync_bfly(acc_sum, offset=8)
            if const_expr(threads_per_row >= 8):
                acc_sum = acc_sum + cute.arch.shuffle_sync_bfly(acc_sum, offset=4)
            acc_sum = acc_sum + cute.arch.shuffle_sync_bfly(acc_sum, offset=2)
            acc_sum = acc_sum + cute.arch.shuffle_sync_bfly(acc_sum, offset=1)

            if lane_in_row == 0:
                lse_out = Float32(0.0)
                dpsum_out = Float32(0.0)
                if row < seqlen_q:
                    raw_lse = mLSE[batch_idx, head_idx, row]
                    is_finite_lse = (raw_lse > -Float32.inf) and (raw_lse == raw_lse)
                    if is_finite_lse:
                        lse_out = raw_lse * Float32(LOG2_E)
                        dpsum_out = acc_sum
                mdPsum[batch_idx, head_idx, row] = dpsum_out
                mLSElog2[batch_idx, head_idx, row] = lse_out

    @cute.jit
    def _warp_write_words_ascending(
        self,
        lane: Int32,
        w0: Uint32,
        w1: Uint32,
        q_begin: Int32,
        mInd_bh: cute.Tensor,
        out_base: Int32,
    ) -> Int32:
        """Write set bits of (w0 = words[0..31], w1 = words[32..63]) in ascending Q-block order across 32 lanes."""
        total_written = Int32(0)
        for half in cutlass.range_constexpr(2):
            word = w0 if const_expr(half == 0) else w1
            cnt = popc_u32(word)
            pref = cnt
            for d in cutlass.range_constexpr(5):
                step = const_expr(1 << d)
                other = cute.arch.shuffle_sync_up(pref, step, mask_and_clamp=0)
                if lane >= step:
                    pref = pref + other
            round_total = cute.arch.shuffle_sync(pref, 31)
            if round_total > 0:
                write_pos = out_base + total_written + (pref - cnt)
                q_word_base = q_begin + (const_expr(half * 32) + lane) * 32
                rem = word
                while rem != Uint32(0):
                    bit = ctz_u32(rem)
                    mInd_bh[write_pos] = q_word_base + bit
                    write_pos = write_pos + 1
                    rem = rem & (rem - Uint32(1))
                total_written = total_written + round_total
        return total_written

    @cute.jit
    def _cta_bitonic_sort_smem(self, tidx: Int32, sArr: cute.Tensor, length: Int32):
        """Sort sArr[0..length-1] ascending in SMEM across match_threads (256 threads)."""
        n_pow2 = Int32(2)
        while n_pow2 < length:
            n_pow2 = n_pow2 * 2
        for i in cutlass.range(tidx + length, n_pow2, self.match_threads):
            sArr[i] = Int32(0x7FFFFFFF)
        cute.arch.barrier()

        k_step = Int32(2)
        while k_step <= n_pow2:
            j_step = k_step // 2
            while j_step > 0:
                for pair_i in cutlass.range(tidx, n_pow2 // 2, self.match_threads):
                    low_mask = j_step - 1
                    i0 = ((pair_i & (~low_mask)) << 1) | (pair_i & low_mask)
                    i1 = i0 ^ j_step
                    a = sArr[i0]
                    b = sArr[i1]
                    asc = (i0 & k_step) == 0
                    swap = (a > b) if asc else (a < b)
                    if swap:
                        sArr[i0] = b
                        sArr[i1] = a
                cute.arch.barrier()
                j_step = j_step // 2
            k_step = k_step * 2

    @cute.kernel
    def match_and_partition_blk64_kernel(
        self,
        mOffsets: cute.Tensor,  # (B, H, G, N_kv + 1)
        mIndices: cute.Tensor,  # (B, H, total_edges)
        mBlockSizes: cute.Tensor,
        mPairTable: cute.Tensor,  # (B, G, total_pairs, 4): kv_a, kv_b, n_common, pair_cost
        seqlen_k: Int32,
        num_q_blocks: Int32,
        bucket_size_blocks: Int32,
    ):
        """Window-16 maximum-intersection KV64 matcher + warp-parallel bitset partitioner."""
        tidx, _, _ = cute.arch.thread_idx()
        win_group_idx, h_idx, batch_idx = cute.arch.block_idx()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class MatchPartShared:
            sBits: cute.struct.Align[cute.struct.MemRange[Uint32, MATCH_WINDOW_KV * BITSET_WORDS], 16]
            sMeta: cute.struct.Align[cute.struct.MemRange[Int32, MATCH_WINDOW_KV * 4], 16]
            sScores: cute.struct.Align[cute.struct.MemRange[Int32, MATCH_WINDOW_KV * MATCH_WINDOW_KV], 16]
            sPairs: cute.struct.Align[cute.struct.MemRange[Int32, (MATCH_WINDOW_KV // 2) * 2], 16]
            sAnyDup: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            sA: cute.struct.Align[cute.struct.MemRange[Int32, MAX_K2Q_SORT_LEN], 16]
            sB: cute.struct.Align[cute.struct.MemRange[Int32, MAX_K2Q_SORT_LEN], 16]

        smem = SmemAllocator()
        storage = smem.allocate(MatchPartShared)
        sBits = storage.sBits.get_tensor(cute.make_layout((MATCH_WINDOW_KV * BITSET_WORDS,)))
        sMeta = storage.sMeta.get_tensor(cute.make_layout((MATCH_WINDOW_KV, 4)))
        sScores = storage.sScores.get_tensor(cute.make_layout((MATCH_WINDOW_KV * MATCH_WINDOW_KV,)))
        sPairs = storage.sPairs.get_tensor(cute.make_layout((MATCH_WINDOW_KV // 2, 2)))
        sAnyDup = storage.sAnyDup.get_tensor(cute.make_layout((4,)))
        sA = storage.sA.get_tensor(cute.make_layout((MAX_K2Q_SORT_LEN,)))
        sB = storage.sB.get_tensor(cute.make_layout((MAX_K2Q_SORT_LEN,)))
        sBits_ptr = storage.sBits.data_ptr()

        num_kv_blocks = mOffsets.shape[3] - 1
        # Fold Q groups into grid.x, since grid.y cannot hold H * G for small buckets.
        num_windows = cute.ceil_div(num_kv_blocks, MATCH_WINDOW_KV)
        g_idx = win_group_idx // num_windows
        win_idx = win_group_idx - g_idx * num_windows

        kv_base = win_idx * MATCH_WINDOW_KV
        m = cute.max(Int32(0), cute.min(Int32(MATCH_WINDOW_KV), num_kv_blocks - kv_base))
        num_pairs_per_head = (num_kv_blocks + 1) // 2
        pair_base = h_idx * num_pairs_per_head + win_idx * (MATCH_WINDOW_KV // 2)
        num_win_pairs = (m + 1) // 2

        q_begin = g_idx * bucket_size_blocks
        q_rem = cute.max(Int32(0), cute.min(bucket_size_blocks, num_q_blocks - q_begin))
        n_words = cute.min(Int32(BITSET_WORDS), (q_rem + 31) // 32)

        # 1. Clear bitsets and load KV block metadata for the 16-block window
        for idx in cutlass.range(tidx, MATCH_WINDOW_KV * BITSET_WORDS, self.match_threads):
            sBits[idx] = Uint32(0)
        if tidx < MATCH_WINDOW_KV:
            deg = Int32(0)
            valid_k = Int32(0)
            edge_start = Int32(0)
            if tidx < m:
                kv_id = kv_base + tidx
                phys_k = cute.max(Int32(0), cute.min(Int32(64), seqlen_k - kv_id * 64))
                valid_k = phys_k
                if const_expr(self.block_sizes_rank == 1):
                    valid_k = cute.min(phys_k, cute.max(Int32(0), mBlockSizes[kv_id]))
                elif const_expr(self.block_sizes_rank == 2):
                    valid_k = cute.min(phys_k, cute.max(Int32(0), mBlockSizes[batch_idx, kv_id]))
                elif const_expr(self.block_sizes_rank == 3):
                    valid_k = cute.min(phys_k, cute.max(Int32(0), mBlockSizes[batch_idx, h_idx, kv_id]))
                edge_start = mOffsets[batch_idx, h_idx, g_idx, kv_id]
                deg = mOffsets[batch_idx, h_idx, g_idx, kv_id + 1] - edge_start
            sMeta[tidx, 0] = deg
            sMeta[tidx, 1] = valid_k
            sMeta[tidx, 2] = edge_start
        cute.arch.barrier()

        mInd_bh = mIndices[batch_idx, h_idx, None]
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)

        # 8 warps populate bitsets for up to 16 KV blocks (2 KV blocks per warp) and detect duplicate edges
        for half_i in cutlass.range_constexpr(2):
            loc_i = warp_id + const_expr(half_i * 8)
            # Slots beyond the last KV are zeroed above. Each warp publishes one
            # flag per slot without reading that same shared location first.
            deg_i = sMeta[loc_i, 0]
            val_i = sMeta[loc_i, 1]
            edge_i = sMeta[loc_i, 2]
            found_dup = Int32(0)
            if val_i > 0 and deg_i > 0:
                if deg_i > MAX_K2Q_SORT_LEN or q_rem > MAX_K2Q_SORT_LEN:
                    found_dup = Int32(1)
                else:
                    for e in cutlass.range(lane, deg_i, 32):
                        q_blk = mInd_bh[edge_i + e]
                        rel = q_blk - q_begin
                        if rel >= 0 and rel < MAX_K2Q_SORT_LEN:
                            w_off = loc_i * BITSET_WORDS + (rel >> Int32(5))
                            b_mask = Uint32(1) << Uint32(rel & Int32(31))
                            old_w = smem_atomic_or_u32(sBits_ptr + w_off, b_mask)
                            if (old_w & b_mask) != Uint32(0):
                                found_dup = Int32(1)
                        else:
                            found_dup = Int32(1)
            fallback = cute.arch.vote_any_sync(found_dup != 0)
            if lane == 0:
                sMeta[loc_i, 3] = Int32(fallback)
        cute.arch.barrier()

        # 2. All 256 threads = 16 x 16 matrix score every candidate pair (i, j) with i < j < m
        cand_i = tidx >> Int32(4)
        cand_j = tidx & Int32(15)
        score = Int32(-2100000000)
        if cand_i < cand_j and cand_j < m:
            deg_ci = sMeta[cand_i, 0]
            val_ci = sMeta[cand_i, 1]
            dup_ci = sMeta[cand_i, 3]
            deg_cj = sMeta[cand_j, 0]
            val_cj = sMeta[cand_j, 1]
            dup_cj = sMeta[cand_j, 3]
            act_i = (val_ci > 0) and (deg_ci > 0)
            act_j = (val_cj > 0) and (deg_cj > 0)
            dist = cand_j - cand_i
            if (not act_i) and (not act_j):
                score = Int32(2000000) - dist
            elif act_i != act_j:
                score = Int32(-2000000) - dist
            elif dup_ci != 0 or dup_cj != 0:
                diff_d = (deg_ci - deg_cj) if deg_ci >= deg_cj else (deg_cj - deg_ci)
                score = Int32(1000) - diff_d * 2 - dist
            else:
                inter = Int32(0)
                base_bi = cand_i * BITSET_WORDS
                base_bj = cand_j * BITSET_WORDS
                for w in cutlass.range(0, n_words, 1):
                    inter = inter + popc_u32(sBits[base_bi + w] & sBits[base_bj + w])
                diff = (deg_ci - deg_cj) if deg_ci >= deg_cj else (deg_cj - deg_ci)
                adj_pen = Int32(0) if dist == 1 else Int32(1)
                score = inter * 8 - diff * 2 - adj_pen
        sScores[tidx] = score
        cute.arch.barrier()

        # Warp 0 greedily selects m // 2 maximum-overlap disjoint pairs
        if warp_id == 0:
            # Each KV has one writer above. Reduce the flags once for the entire window.
            any_fallback = cute.arch.vote_any_sync(sMeta[lane % MATCH_WINDOW_KV, 3] != 0)
            if lane == 0:
                sAnyDup[0] = Int32(any_fallback)
            n_full_pairs = m // 2
            used_mask = Int32(0)
            for p in cutlass.range(0, n_full_pairs, 1):
                best_sc = Int32(-2100000000)
                best_idx = Int32(255)
                for k in cutlass.range_constexpr(8):
                    idx = lane + const_expr(k * 32)
                    ci = idx >> Int32(4)
                    cj = idx & Int32(15)
                    avail = (((used_mask >> ci) & Int32(1)) == 0) and (((used_mask >> cj) & Int32(1)) == 0) and (ci < cj) and (cj < m)
                    if avail:
                        sc = sScores[idx]
                        if sc > best_sc or (sc == best_sc and idx < best_idx):
                            best_sc = sc
                            best_idx = idx
                for d in cutlass.range_constexpr(5):
                    step = const_expr(1 << d)
                    oth_sc = cute.arch.shuffle_sync_bfly(best_sc, offset=step)
                    oth_idx = cute.arch.shuffle_sync_bfly(best_idx, offset=step)
                    if oth_sc > best_sc or (oth_sc == best_sc and oth_idx < best_idx):
                        best_sc = oth_sc
                        best_idx = oth_idx
                sel_i = best_idx >> Int32(4)
                sel_j = best_idx & Int32(15)
                used_mask = used_mask | (Int32(1) << sel_i) | (Int32(1) << sel_j)
                if lane == 0:
                    sPairs[p, 0] = sel_i
                    sPairs[p, 1] = sel_j
            if (m & Int32(1)) == 1 and lane == 0:
                rem_mask = ((Int32(1) << m) - Int32(1)) ^ used_mask
                lone_i = ctz_u32(Uint32(rem_mask))
                sPairs[n_full_pairs, 0] = lone_i
                sPairs[n_full_pairs, 1] = Int32(-1)
        cute.arch.barrier()

        # 3. Partition and write back ascending K2Q lists + mPairTable
        any_dup = sAnyDup[0]
        if any_dup == 0:
            # Fast path (all standard unique sparse graphs): 8 warps partition 8 pairs in parallel via bitsets
            if warp_id < num_win_pairs:
                ia = sPairs[warp_id, 0]
                ib = sPairs[warp_id, 1]
                deg_a = sMeta[ia, 0]
                val_a = sMeta[ia, 1]
                edge_a = sMeta[ia, 2]
                act_a = (val_a > 0) and (deg_a > 0)

                deg_b = Int32(0)
                val_b = Int32(0)
                edge_b = Int32(0)
                if ib >= 0:
                    deg_b = sMeta[ib, 0]
                    val_b = sMeta[ib, 1]
                    edge_b = sMeta[ib, 2]
                act_b = (ib >= 0) and (val_b > 0) and (deg_b > 0)

                w_a0 = sBits[ia * BITSET_WORDS + lane] if (act_a and lane < n_words) else Uint32(0)
                w_a1 = sBits[ia * BITSET_WORDS + 32 + lane] if (act_a and (32 + lane) < n_words) else Uint32(0)
                w_b0 = sBits[ib * BITSET_WORDS + lane] if (act_b and lane < n_words) else Uint32(0)
                w_b1 = sBits[ib * BITSET_WORDS + 32 + lane] if (act_b and (32 + lane) < n_words) else Uint32(0)

                nc = Int32(0)
                if act_a and act_b:
                    nc = self._warp_write_words_ascending(lane, w_a0 & w_b0, w_a1 & w_b1, q_begin, mInd_bh, edge_a)
                    self._warp_write_words_ascending(lane, w_a0 & (~w_b0), w_a1 & (~w_b1), q_begin, mInd_bh, edge_a + nc)
                    self._warp_write_words_ascending(lane, w_b0 & (~w_a0), w_b1 & (~w_a1), q_begin, mInd_bh, edge_b)
                else:
                    if act_a:
                        self._warp_write_words_ascending(lane, w_a0, w_a1, q_begin, mInd_bh, edge_a)
                    if act_b:
                        self._warp_write_words_ascending(lane, w_b0, w_b1, q_begin, mInd_bh, edge_b)

                eff_a = deg_a if act_a else Int32(0)
                eff_b = deg_b if act_b else Int32(0)
                rem_max = cute.max(eff_a - nc, eff_b - nc)
                cost = nc + cute.max(Int32(0), rem_max)
                if lane == 0:
                    out_p = pair_base + warp_id
                    mPairTable[batch_idx, g_idx, out_p, 0] = kv_base + ia
                    mPairTable[batch_idx, g_idx, out_p, 1] = (kv_base + ib) if ib >= 0 else Int32(-1)
                    mPairTable[batch_idx, g_idx, out_p, 2] = nc
                    mPairTable[batch_idx, g_idx, out_p, 3] = cost
        else:
            # Exact multiset fallback for duplicate indices or bucket_size_blocks > 2048
            for p in cutlass.range(0, num_win_pairs, 1):
                ia = sPairs[p, 0]
                ib = sPairs[p, 1]
                deg_a = sMeta[ia, 0]
                val_a = sMeta[ia, 1]
                edge_a = sMeta[ia, 2]
                act_a = (val_a > 0) and (deg_a > 0)

                deg_b = Int32(0)
                val_b = Int32(0)
                edge_b = Int32(0)
                if ib >= 0:
                    deg_b = sMeta[ib, 0]
                    val_b = sMeta[ib, 1]
                    edge_b = sMeta[ib, 2]
                act_b = (ib >= 0) and (val_b > 0) and (deg_b > 0)

                if act_a and deg_a > 1 and deg_a <= MAX_K2Q_SORT_LEN:
                    for i in cutlass.range(tidx, deg_a, self.match_threads):
                        sA[i] = mInd_bh[edge_a + i]
                    cute.arch.barrier()
                    self._cta_bitonic_sort_smem(tidx, sA, deg_a)
                    for i in cutlass.range(tidx, deg_a, self.match_threads):
                        mInd_bh[edge_a + i] = sA[i]
                    cute.arch.barrier()

                if act_b and deg_b > 1 and deg_b <= MAX_K2Q_SORT_LEN:
                    for i in cutlass.range(tidx, deg_b, self.match_threads):
                        sB[i] = mInd_bh[edge_b + i]
                    cute.arch.barrier()
                    self._cta_bitonic_sort_smem(tidx, sB, deg_b)
                    for i in cutlass.range(tidx, deg_b, self.match_threads):
                        mInd_bh[edge_b + i] = sB[i]
                    cute.arch.barrier()

                can_merge = act_a and act_b and (deg_a <= MAX_K2Q_SORT_LEN) and (deg_b <= MAX_K2Q_SORT_LEN)
                if can_merge:
                    for i in cutlass.range(tidx, deg_a, self.match_threads):
                        sA[i] = mInd_bh[edge_a + i]
                    for i in cutlass.range(tidx, deg_b, self.match_threads):
                        sB[i] = mInd_bh[edge_b + i]
                    cute.arch.barrier()
                    if tidx == 0:
                        pa = Int32(0)
                        pb = Int32(0)
                        nc_m = Int32(0)
                        na_m = Int32(0)
                        nb_m = Int32(0)
                        while pa < deg_a and pb < deg_b:
                            va = sA[pa]
                            vb = sB[pb]
                            if va == vb:
                                mInd_bh[edge_a + nc_m] = va
                                nc_m = nc_m + 1
                                pa = pa + 1
                                pb = pb + 1
                            elif va < vb:
                                sA[na_m] = va
                                na_m = na_m + 1
                                pa = pa + 1
                            else:
                                mInd_bh[edge_b + nb_m] = vb
                                nb_m = nb_m + 1
                                pb = pb + 1
                        while pa < deg_a:
                            sA[na_m] = sA[pa]
                            na_m = na_m + 1
                            pa = pa + 1
                        while pb < deg_b:
                            mInd_bh[edge_b + nb_m] = sB[pb]
                            nb_m = nb_m + 1
                            pb = pb + 1
                        for k in cutlass.range(0, na_m, 1):
                            mInd_bh[edge_a + nc_m + k] = sA[k]
                        sAnyDup[1] = nc_m
                    cute.arch.barrier()
                    nc_val = sAnyDup[1]
                    if tidx == 0:
                        out_p = pair_base + p
                        cost_m = nc_val + cute.max(deg_a - nc_val, deg_b - nc_val)
                        mPairTable[batch_idx, g_idx, out_p, 0] = kv_base + ia
                        mPairTable[batch_idx, g_idx, out_p, 1] = kv_base + ib
                        mPairTable[batch_idx, g_idx, out_p, 2] = nc_val
                        mPairTable[batch_idx, g_idx, out_p, 3] = cost_m
                    cute.arch.barrier()
                else:
                    if tidx == 0:
                        eff_a = deg_a if act_a else Int32(0)
                        eff_b = deg_b if act_b else Int32(0)
                        out_p = pair_base + p
                        mPairTable[batch_idx, g_idx, out_p, 0] = kv_base + ia
                        mPairTable[batch_idx, g_idx, out_p, 1] = (kv_base + ib) if ib >= 0 else Int32(-1)
                        mPairTable[batch_idx, g_idx, out_p, 2] = Int32(0)
                        mPairTable[batch_idx, g_idx, out_p, 3] = cute.max(eff_a, eff_b)
                    cute.arch.barrier()

    @cute.kernel
    def sort_blk64_pairs_lpt_kernel(
        self,
        mPairTable: cute.Tensor,  # (B, G, total_pairs, 4)
        mOutPairIds: cute.Tensor,  # (B, G, total_pairs)
        mChunkCounts: cute.Tensor,  # (B, G, num_chunks, 4): n_heavy, n_normal, n_empty, out_base
        l2_heads: Int32,
        chunks_per_l2_group: Int32,
        num_heads: Int32,
        num_pairs_per_head: Int32,
        num_q_blocks: Int32,
        bucket_size_blocks: Int32,
    ):
        """Two-Tier LPT sorter for KV64 pairs within each L2 head group."""
        tidx, _, _ = cute.arch.thread_idx()
        work_idx, q_group_idx, batch_idx = cute.arch.block_idx()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class PairSortShared:
            keys: cute.struct.Align[cute.struct.MemRange[Uint64, MAX_SORT_CHUNK], 16]
            counts: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

        smem = SmemAllocator()
        storage = smem.allocate(PairSortShared)
        sKeys = storage.keys.get_tensor(cute.make_layout((MAX_SORT_CHUNK,)))
        sCounts = storage.counts.get_tensor(cute.make_layout((4,)))

        if tidx < 4:
            sCounts[tidx] = Int32(0)

        l2_group_idx = work_idx // chunks_per_l2_group
        chunk_idx = work_idx - l2_group_idx * chunks_per_l2_group
        head_start = l2_group_idx * l2_heads
        heads_in_grp = cute.min(l2_heads, num_heads - head_start)
        total_grp_pairs = heads_in_grp * num_pairs_per_head
        chunk_pair_start = chunk_idx * MAX_SORT_CHUNK
        valid_count = cute.max(Int32(0), cute.min(Int32(MAX_SORT_CHUNK), total_grp_pairs - chunk_pair_start))
        out_base = head_start * num_pairs_per_head + chunk_pair_start

        q_begin = q_group_idx * bucket_size_blocks
        bucket_eff = cute.max(Int32(1), cute.min(bucket_size_blocks, num_q_blocks - q_begin))
        heavy_thresh = cute.max(Int32(32), (bucket_eff * 3) // 5)

        for idx in cutlass.range(tidx, MAX_SORT_CHUNK, self.sort_threads):
            key = Uint64(0)
            if idx < valid_count:
                pair_id = out_base + idx
                cost = mPairTable[batch_idx, q_group_idx, pair_id, 3]
                tier = Int32(0)
                cost_bkt = Int32(0)
                if cost > 0:
                    tier = Int32(2) if cost >= heavy_thresh else Int32(1)
                    cost_bkt = ((cost + 3) >> Int32(2)) + Int32(1)
                hi_key = (Uint64(Uint32(tier)) << Uint64(48)) | (Uint64(Uint32(cost_bkt)) << Uint64(32))
                inv_id = Uint64(Uint32(0xFFFFFFFF) ^ Uint32(pair_id))
                key = hi_key | inv_id
            sKeys[idx] = key
        cute.arch.barrier()

        n_pow2 = Int32(2)
        while n_pow2 < valid_count and n_pow2 < MAX_SORT_CHUNK:
            n_pow2 = n_pow2 * 2

        k_step = Int32(2)
        while k_step <= n_pow2:
            j_step = k_step // 2
            while j_step > 0:
                for pair_i in cutlass.range(tidx, n_pow2 // 2, self.sort_threads):
                    low_mask = j_step - 1
                    i0 = ((pair_i & (~low_mask)) << 1) | (pair_i & low_mask)
                    i1 = i0 ^ j_step
                    a = sKeys[i0]
                    b = sKeys[i1]
                    desc = (i0 & k_step) == 0
                    swap = (a < b) if desc else (a > b)
                    if swap:
                        sKeys[i0] = b
                        sKeys[i1] = a
                cute.arch.barrier()
                j_step = j_step // 2
            k_step = k_step * 2

        for idx in cutlass.range(tidx, valid_count, self.sort_threads):
            key = sKeys[idx]
            inv_id = Uint32(key & Uint64(0xFFFFFFFF))
            pair_id = Int32(Uint32(0xFFFFFFFF) ^ inv_id)
            mOutPairIds[batch_idx, q_group_idx, out_base + idx] = pair_id
            t_cur = Int32(key >> Uint64(48))
            t_next = Int32(sKeys[idx + 1] >> Uint64(48)) if (idx + 1) < valid_count else Int32(-1)
            if t_cur == 2 and t_next < 2:
                sCounts[0] = idx + 1
            if t_cur >= 1 and t_next < 1:
                sCounts[1] = idx + 1
        cute.arch.barrier()

        if tidx == 0:
            n_heavy = sCounts[0]
            n_non_empty = sCounts[1]
            mChunkCounts[batch_idx, q_group_idx, work_idx, 0] = n_heavy
            mChunkCounts[batch_idx, q_group_idx, work_idx, 1] = n_non_empty - n_heavy
            mChunkCounts[batch_idx, q_group_idx, work_idx, 2] = valid_count - n_non_empty
            mChunkCounts[batch_idx, q_group_idx, work_idx, 3] = out_base

    @cute.kernel
    def concat_tiers_kernel(
        self,
        mTmpIds: cute.Tensor,  # (B, G, total_items)
        mChunkCounts: cute.Tensor,  # (B, G, num_chunks, 4)
        mSortedIds: cute.Tensor,  # (B, G, total_items)
        num_chunks: Int32,
    ):
        """Schedule high-cost tasks across L2 groups before the remaining tasks."""
        tidx, _, _ = cute.arch.thread_idx()
        chunk_idx, q_group_idx, batch_idx = cute.arch.block_idx()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class ConcatShared:
            offs: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]

        smem = SmemAllocator()
        storage = smem.allocate(ConcatShared)
        sOffs = storage.offs.get_tensor(cute.make_layout((8,)))

        if tidx == 0:
            tot_h = Int32(0)
            tot_n = Int32(0)
            pre_h = Int32(0)
            pre_n = Int32(0)
            pre_e = Int32(0)
            for c in cutlass.range(0, num_chunks, 1):
                ch = mChunkCounts[batch_idx, q_group_idx, c, 0]
                cn = mChunkCounts[batch_idx, q_group_idx, c, 1]
                ce = mChunkCounts[batch_idx, q_group_idx, c, 2]
                if c < chunk_idx:
                    pre_h = pre_h + ch
                    pre_n = pre_n + cn
                    pre_e = pre_e + ce
                tot_h = tot_h + ch
                tot_n = tot_n + cn
            sOffs[0] = mChunkCounts[batch_idx, q_group_idx, chunk_idx, 0]
            sOffs[1] = mChunkCounts[batch_idx, q_group_idx, chunk_idx, 1]
            sOffs[2] = mChunkCounts[batch_idx, q_group_idx, chunk_idx, 2]
            sOffs[3] = mChunkCounts[batch_idx, q_group_idx, chunk_idx, 3]
            sOffs[4] = pre_h
            sOffs[5] = tot_h + pre_n
            sOffs[6] = tot_h + tot_n + pre_e
        cute.arch.barrier()

        my_h = sOffs[0]
        my_n = sOffs[1]
        my_e = sOffs[2]
        src_base = sOffs[3]
        dst_h = sOffs[4]
        dst_n = sOffs[5]
        dst_e = sOffs[6]

        for i in cutlass.range(tidx, my_h, self.sort_threads):
            mSortedIds[batch_idx, q_group_idx, dst_h + i] = mTmpIds[batch_idx, q_group_idx, src_base + i]
        for i in cutlass.range(tidx, my_n, self.sort_threads):
            mSortedIds[batch_idx, q_group_idx, dst_n + i] = mTmpIds[batch_idx, q_group_idx, src_base + my_h + i]
        for i in cutlass.range(tidx, my_e, self.sort_threads):
            mSortedIds[batch_idx, q_group_idx, dst_e + i] = mTmpIds[batch_idx, q_group_idx, src_base + my_h + my_n + i]

    @cute.kernel
    def sort_k2q_indices_kernel(
        self,
        mOffsets: cute.Tensor,  # (B, H, G, N_kv + 1)
        mIndices: cute.Tensor,  # (B, H, total_edges)
    ):
        """Sort each KV128 block's K2Q Q-block list in ascending order for lockstep L2 cache traversal."""
        tidx, _, _ = cute.arch.thread_idx()
        kv_group_idx, h_idx, batch_idx = cute.arch.block_idx()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class K2QSortShared:
            idx: cute.struct.Align[cute.struct.MemRange[Int32, MAX_K2Q_SORT_LEN], 16]

        smem = SmemAllocator()
        storage = smem.allocate(K2QSortShared)
        sIdx = storage.idx.get_tensor(cute.make_layout((MAX_K2Q_SORT_LEN,)))

        num_kv_blocks = mOffsets.shape[3] - 1
        g_idx = kv_group_idx // num_kv_blocks
        kv_idx = kv_group_idx - g_idx * num_kv_blocks
        start = mOffsets[batch_idx, h_idx, g_idx, kv_idx]
        end = mOffsets[batch_idx, h_idx, g_idx, kv_idx + 1]
        deg = end - start

        if deg > 1 and deg <= MAX_K2Q_SORT_LEN:
            n_pow2 = Int32(2)
            while n_pow2 < deg:
                n_pow2 = n_pow2 * 2

            for i in cutlass.range(tidx, n_pow2, self.k2q_sort_threads):
                sIdx[i] = mIndices[batch_idx, h_idx, start + i] if i < deg else Int32(0x7FFFFFFF)
            cute.arch.barrier()

            k_step = Int32(2)
            while k_step <= n_pow2:
                j_step = k_step // 2
                while j_step > 0:
                    for pair_i in cutlass.range(tidx, n_pow2 // 2, self.k2q_sort_threads):
                        low_mask = j_step - 1
                        i0 = ((pair_i & (~low_mask)) << 1) | (pair_i & low_mask)
                        i1 = i0 ^ j_step
                        a = sIdx[i0]
                        b = sIdx[i1]
                        asc = (i0 & k_step) == 0
                        swap = (a > b) if asc else (a < b)
                        if swap:
                            sIdx[i0] = b
                            sIdx[i1] = a
                    cute.arch.barrier()
                    j_step = j_step // 2
                k_step = k_step * 2

            for i in cutlass.range(tidx, deg, self.k2q_sort_threads):
                mIndices[batch_idx, h_idx, start + i] = sIdx[i]

    @cute.kernel
    def sort_lpt_tasks_kernel(
        self,
        mOffsets: cute.Tensor,  # (B, H, G, N_kv + 1)
        mSortedTasks: cute.Tensor,  # (B, G, max_tasks_per_bg)
        mChunkCounts: cute.Tensor,  # (B, G, num_chunks, 4)
        l2_heads: Int32,
        chunks_per_l2_group: Int32,
        num_q_blocks: Int32,
        bucket_size_blocks: Int32,
    ):
        """Two-Tier LPT sorter for KV128 tasks within each L2 head group."""
        tidx, _, _ = cute.arch.thread_idx()
        work_idx, q_group_idx, batch_idx = cute.arch.block_idx()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class SortShared:
            keys: cute.struct.Align[cute.struct.MemRange[Uint64, MAX_SORT_CHUNK], 16]
            counts: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

        smem = SmemAllocator()
        storage = smem.allocate(SortShared)
        sKeys = storage.keys.get_tensor(cute.make_layout((MAX_SORT_CHUNK,)))
        sCounts = storage.counts.get_tensor(cute.make_layout((4,)))
        if tidx < 4:
            sCounts[tidx] = Int32(0)

        num_heads = mOffsets.shape[1]
        num_kv_blocks = mOffsets.shape[3] - 1
        l2_group_idx = work_idx // chunks_per_l2_group
        chunk_idx = work_idx - l2_group_idx * chunks_per_l2_group

        head_start = l2_group_idx * l2_heads
        heads_in_grp = cute.min(l2_heads, num_heads - head_start)
        total_grp_tasks = heads_in_grp * num_kv_blocks
        chunk_task_start = chunk_idx * MAX_SORT_CHUNK
        valid_count = cute.max(Int32(0), cute.min(Int32(MAX_SORT_CHUNK), total_grp_tasks - chunk_task_start))
        out_base = head_start * num_kv_blocks + chunk_task_start

        q_begin = q_group_idx * bucket_size_blocks
        bucket_eff = cute.max(Int32(1), cute.min(bucket_size_blocks, num_q_blocks - q_begin))
        heavy_thresh = cute.max(Int32(16), (bucket_eff * 3) // 5)

        deg_shift = const_expr(4 if self.sparse_block_size == 64 else 3)
        deg_round = const_expr((1 << deg_shift) - 1)

        for idx in cutlass.range(tidx, MAX_SORT_CHUNK, self.sort_threads):
            key = Uint64(0)
            if idx < valid_count:
                rel = chunk_task_start + idx
                h_rel = rel // num_kv_blocks
                kv_idx = rel - h_rel * num_kv_blocks
                h_idx = head_start + h_rel
                deg = mOffsets[batch_idx, h_idx, q_group_idx, kv_idx + 1] - mOffsets[batch_idx, h_idx, q_group_idx, kv_idx]
                task_id = Uint32(out_base + idx)
                tier = Int32(0)
                deg_bucket = Int32(0)
                if deg > 0:
                    tier = Int32(2) if deg >= heavy_thresh else Int32(1)
                    deg_bucket = ((deg + deg_round) >> deg_shift) + Int32(1)
                hi_key = (Uint64(Uint32(tier)) << Uint64(48)) | (Uint64(Uint32(deg_bucket)) << Uint64(32))
                inv_id = Uint64(Uint32(0xFFFFFFFF) ^ task_id)
                key = hi_key | inv_id
            sKeys[idx] = key
        cute.arch.barrier()

        n_pow2 = Int32(2)
        while n_pow2 < valid_count and n_pow2 < MAX_SORT_CHUNK:
            n_pow2 = n_pow2 * 2

        k_step = Int32(2)
        while k_step <= n_pow2:
            j_step = k_step // 2
            while j_step > 0:
                for pair_i in cutlass.range(tidx, n_pow2 // 2, self.sort_threads):
                    low_mask = j_step - 1
                    i0 = ((pair_i & (~low_mask)) << 1) | (pair_i & low_mask)
                    i1 = i0 ^ j_step
                    a = sKeys[i0]
                    b = sKeys[i1]
                    desc = (i0 & k_step) == 0
                    swap = (a < b) if desc else (a > b)
                    if swap:
                        sKeys[i0] = b
                        sKeys[i1] = a
                cute.arch.barrier()
                j_step = j_step // 2
            k_step = k_step * 2

        for idx in cutlass.range(tidx, valid_count, self.sort_threads):
            key = sKeys[idx]
            inv_id = Uint32(key & Uint64(0xFFFFFFFF))
            task_id = Int32(Uint32(0xFFFFFFFF) ^ inv_id)
            mSortedTasks[batch_idx, q_group_idx, out_base + idx] = task_id
            t_cur = Int32(key >> Uint64(48))
            t_next = Int32(sKeys[idx + 1] >> Uint64(48)) if (idx + 1) < valid_count else Int32(-1)
            if t_cur == 2 and t_next < 2:
                sCounts[0] = idx + 1
            if t_cur >= 1 and t_next < 1:
                sCounts[1] = idx + 1
        cute.arch.barrier()

        if tidx == 0:
            n_heavy = sCounts[0]
            n_non_empty = sCounts[1]
            mChunkCounts[batch_idx, q_group_idx, work_idx, 0] = n_heavy
            mChunkCounts[batch_idx, q_group_idx, work_idx, 1] = n_non_empty - n_heavy
            mChunkCounts[batch_idx, q_group_idx, work_idx, 2] = valid_count - n_non_empty
            mChunkCounts[batch_idx, q_group_idx, work_idx, 3] = out_base

    @cute.kernel
    def convert_grad_kernel(
        self,
        mAccum: cute.Tensor,  # (B, H, S_pad * D_pad)
        mOut: cute.Tensor,  # (B, H, S, D)
        scale: Float32,
        tiled_dq: cutlass.Constexpr[bool] = False,
    ):
        """Coalesced 128-bit vectorized FP32 -> BF16/FP16 gradient conversion."""
        tidx, _, _ = cute.arch.thread_idx()
        # The last scheduled heads are most likely to have accumulators still in L2.
        row_blk, rev_head, rev_batch = cute.arch.block_idx()
        head_idx = mOut.shape[1] - 1 - rev_head
        batch_idx = mOut.shape[0] - 1 - rev_batch
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        seqlen = mOut.shape[2]
        d_pad = const_expr(self.head_dim_padded)
        vec = const_expr(self.vec_elems)
        threads_per_row = const_expr(self.threads_per_row)
        local_row = tidx // threads_per_row
        lane_in_row = tidx % threads_per_row
        row = row_blk * self.convert_rows_per_cta + local_row
        c0 = lane_in_row * vec

        if row < seqlen and c0 < self.head_dim:
            if const_expr(tiled_dq):
                # Undo the MMA panel layout while converting. Each thread
                # still reads one contiguous vector of eight FP32 values.
                row_col_i64 = cutlass.Int64(row // 32) * (32 * d_pad) + dq_tile_offset(row % 32, c0)
            else:
                row_col_i64 = cutlass.Int64(row) * d_pad + c0
            acc_ptr = cute.make_ptr(
                Float32,
                (mAccum.iterator + cute.crd2idx((batch_idx, head_idx, row_col_i64), mAccum.layout)).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            out_ptr = cute.make_ptr(
                self.dtype,
                (mOut.iterator + cute.crd2idx((batch_idx, head_idx, row, c0), mOut.layout)).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            gAcc = cute.make_tensor(acc_ptr, cute.make_layout((vec,)))
            gOut = cute.make_tensor(out_ptr, cute.make_layout((vec,)))
            rAcc = cute.make_rmem_tensor((vec,), Float32)
            rOut = cute.make_rmem_tensor((vec,), self.dtype)
            cute.autovec_copy(gAcc, rAcc)
            rOut.store((rAcc.load() * scale).to(self.dtype))
            cute.autovec_copy(rOut, gOut)


class Sm120BwdMetadataBuilder:
    """Standalone CuTe DSL launcher for SM120 block_sparse_attention_backward_metadata."""

    def __init__(self, sparse_block_size: int = 64, block_sizes_rank: int = 0):
        self.sparse_block_size = sparse_block_size
        self.block_sizes_rank = block_sizes_rank
        self.use_pdl = True
        self.aux = Sm120BwdAuxKernels(
            cutlass.BFloat16,
            128,
            sparse_block_size=sparse_block_size,
            block_sizes_rank=block_sizes_rank,
            use_pdl=True,
        )

    @cute.jit
    def __call__(
        self,
        mOffsets: cute.Tensor,
        mIndices: cute.Tensor,
        mBlockSizes: cute.Tensor,
        mPairTable: cute.Tensor,
        mSortedOut: cute.Tensor,
        mSortTmp: cute.Tensor,
        mChunkCounts: cute.Tensor,
        seqlen_k: Int32,
        num_q_blocks: Int32,
        bucket_size_blocks: Int32,
        l2_heads: Int32,
        chunks_per_l2_group: Int32,
        multi_chunk: cutlass.Constexpr[bool],
        stream: cuda.CUstream,
    ):
        batch_size = mOffsets.shape[0]
        num_heads = mOffsets.shape[1]
        num_q_groups = mOffsets.shape[2]
        num_kv_blocks = mOffsets.shape[3] - 1
        num_l2_groups = cute.ceil_div(num_heads, l2_heads)
        num_chunks = num_l2_groups * chunks_per_l2_group
        first_stage_out = mSortTmp if const_expr(multi_chunk) else mSortedOut

        if const_expr(self.sparse_block_size == 64):
            num_pairs_per_head = (num_kv_blocks + 1) // 2
            num_windows = cute.ceil_div(num_kv_blocks, MATCH_WINDOW_KV)
            self.aux.match_and_partition_blk64_kernel(
                mOffsets,
                mIndices,
                mBlockSizes,
                mPairTable,
                seqlen_k,
                num_q_blocks,
                bucket_size_blocks,
            ).launch(
                grid=(num_windows * num_q_groups, num_heads, batch_size),
                block=(self.aux.match_threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
            self.aux.sort_blk64_pairs_lpt_kernel(
                mPairTable,
                first_stage_out,
                mChunkCounts,
                l2_heads,
                chunks_per_l2_group,
                num_heads,
                num_pairs_per_head,
                num_q_blocks,
                bucket_size_blocks,
            ).launch(
                grid=(num_chunks, num_q_groups, batch_size),
                block=(self.aux.sort_threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            self.aux.sort_k2q_indices_kernel(mOffsets, mIndices).launch(
                grid=(num_kv_blocks * num_q_groups, num_heads, batch_size),
                block=(self.aux.k2q_sort_threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
            self.aux.sort_lpt_tasks_kernel(
                mOffsets,
                first_stage_out,
                mChunkCounts,
                l2_heads,
                chunks_per_l2_group,
                num_q_blocks,
                bucket_size_blocks,
            ).launch(
                grid=(num_chunks, num_q_groups, batch_size),
                block=(self.aux.sort_threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        if const_expr(multi_chunk):
            self.aux.concat_tiers_kernel(
                mSortTmp,
                mChunkCounts,
                mSortedOut,
                num_chunks,
            ).launch(
                grid=(num_chunks, num_q_groups, batch_size),
                block=(self.aux.sort_threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
