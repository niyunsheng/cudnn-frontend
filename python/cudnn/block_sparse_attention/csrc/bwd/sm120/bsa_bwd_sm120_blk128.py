# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120 native blk128 warp-specialized block-sparse attention backward kernel."""

from typing import Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, const_expr
from cutlass.cute.nvgpu import cpasync, warp

from cudnn._cutlass_compat import SmemAllocator
from cudnn.block_sparse_attention.csrc.utils import copy_utils, kernel_utils as utils, layout_utils
from cudnn.block_sparse_attention.csrc.utils.cute_dsl_utils import assume_tensor_aligned
from cudnn.block_sparse_attention.csrc.utils.sm90_barriers import named_barrier_arrive, named_barrier_sync
from .sm120_bwd_utils import (
    LOG2_E,
    Sm120BwdAuxKernels,
    acquire_from_consumers,
    dq_tile_offset,
    release_to_producer,
    gemm_rs,
    gemm_ss,
    get_smem_layout_atom,
    mma_make_fragment_A,
    mma_make_fragment_B,
    red_add_v2_f32,
    tma_smem_layout_atom,
    unpack_workspace,
)

# Named barrier IDs for 1-CTA/SM 8-consumer-warp + 1-TMA-warp out-of-phase pipeline
# Q/LSE (QE) and dO/dPsum (DE) are TMA-refilled. Consumers fence their
# shared reads in release_to_producer before arriving on the empty barrier.
_TW_QE = 1  # + stage (0, 1): both groups done reading Q stage (256 + 32 = 288 threads)
_TW_DE = 3  # both groups done reading dO (288 threads)
_TW_A_S = 4  # Group A finished S(i) GEMM -> Group B starts S(i) (256 threads)
_TW_A_DS = 5  # Group A stored dS(i) half (256 threads)
_TW_B_DS = 6  # Group B stored dS(i) half (256 threads)
_TW_B_END = 7  # + it % 2 (7, 8): Group B finished dQ(i) reads of sdS (256 threads)
_TW_CBAR = 9  # 256 consumer threads (epilogue SMEM store sync)
_TW_INIT = 10  # 288 threads (warps 0..8): mbarrier init sync

_PRODUCER_REGS = 24
_CONSUMER_REGS = 240


class BlockSparseAttnBackwardSm120Blk128:
    """Warp-specialized SM120 block-sparse attention backward for sparse_block_size=128."""

    arch = 120
    sparse_block_size = 128
    n_block_size = 128
    num_mma_warps = 8
    num_mma_threads = 256
    active_threads = 288  # 8 consumer warps + 1 TMA producer warp (warp 8)
    total_threads = 384
    num_stages_Q = 2
    num_stages_dO = 1

    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        head_dim: int,
        direct_kv: bool = True,
        block_sizes_rank: int = 0,
    ):
        assert dtype in (cutlass.BFloat16, cutlass.Float16)
        assert head_dim in (64, 128), f"SM120 blk128 backward supports head_dim in {{64, 128}}, got {head_dim}"
        assert block_sizes_rank in (0, 1, 2, 3)

        self.dtype = dtype
        self.head_dim = head_dim
        self.head_dim_padded = head_dim
        self.m_block_size = 64 if head_dim == 64 else 32
        self.q_subtile_factor = self.sparse_block_size // self.m_block_size
        self.dq_chunk = 64
        self.dq_accum_hdim = head_dim
        self.direct_kv = direct_kv
        self.block_sizes_rank = block_sizes_rank
        self.use_pdl = True
        self.aux = Sm120BwdAuxKernels(dtype, head_dim, sparse_block_size=128, block_sizes_rank=block_sizes_rank, use_pdl=True)

    def _setup_attributes(self):
        self.sQ_layout = cute.tile_to_shape(
            tma_smem_layout_atom(self.dtype, self.head_dim_padded),
            (self.m_block_size, self.head_dim_padded, self.num_stages_Q),
            (0, 1, 2),
        )
        self.sdO_layout = cute.tile_to_shape(
            tma_smem_layout_atom(self.dtype, self.head_dim_padded),
            (self.m_block_size, self.head_dim_padded, self.num_stages_dO),
            (0, 1, 2),
        )
        sKV_atom = get_smem_layout_atom(self.dtype, self.head_dim_padded)
        self.sK_layout = cute.tile_to_shape(sKV_atom, (self.n_block_size, self.head_dim_padded), (0, 1))
        self.sV_layout = cute.tile_to_shape(sKV_atom, (self.n_block_size, self.head_dim_padded), (0, 1))
        self.sPdS_layout = cute.tile_to_shape(
            get_smem_layout_atom(self.dtype, self.m_block_size),
            (self.n_block_size, self.m_block_size),
            (0, 1),
        )
        self.sLSE_layout = cute.make_layout(
            (self.m_block_size, self.num_stages_Q),
            stride=(1, cute.round_up(self.m_block_size, 64)),
        )
        self.sdPsum_layout = cute.make_layout(
            (self.m_block_size, self.num_stages_dO),
            stride=(1, cute.round_up(self.m_block_size, 64)),
        )

        universal_bits = 128
        copy_elems = universal_bits // self.dtype.width
        atom_async = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.dtype,
            num_bits_per_copy=universal_bits,
        )
        atom_univ = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.dtype,
            num_bits_per_copy=universal_bits,
        )
        threads_per_row = sKV_atom.outer.shape[1] // copy_elems
        thr_layout = cute.make_ordered_layout((self.num_mma_threads // threads_per_row, threads_per_row), order=(1, 0))
        val_layout = cute.make_layout((1, copy_elems))
        self.gmem_tiled_copy_KV = cute.make_tiled_copy_tv(atom_async, thr_layout, val_layout)
        self.gmem_tiled_copy_dKV = cute.make_tiled_copy_tv(atom_univ, thr_layout, val_layout)

    def _get_tiled_mma(self):
        tiled_mma_sdp = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16)),
            (self.num_mma_warps, 1, 1),
            permutation_mnk=(self.num_mma_warps * 16, 16, 16),
        )
        tiled_mma_dkv = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16)),
            (self.num_mma_warps, 1, 1),
            permutation_mnk=(self.num_mma_warps * 16, 16, 16),
        )
        tiled_mma_dq = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16)),
            (2, 4, 1),
            permutation_mnk=(32, 64, 16),
        )
        return tiled_mma_sdp, tiled_mma_dkv, tiled_mma_dq

    def _get_shared_storage_cls(self):
        sK_struct, sV_struct, sQ_struct, sdO_struct, sdS_struct = [
            cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(lay)], 1024]
            for lay in (self.sK_layout, self.sV_layout, self.sQ_layout, self.sdO_layout, self.sPdS_layout)
        ]
        sLSE_struct = cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(self.sLSE_layout)], 128]
        sdPsum_struct = cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(self.sdPsum_layout)], 128]

        @cute.struct
        class SharedStorage:
            sK: sK_struct
            sV: sV_struct
            sQ: sQ_struct
            sdO: sdO_struct
            sdS: sdS_struct
            sLSE: sLSE_struct
            sdPsum: sdPsum_struct
            mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 3], 16]

        return SharedStorage

    @cute.jit
    def __call__(
        self,
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
        mdO: cute.Tensor,
        mO: cute.Tensor,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mLSE: cute.Tensor,
        mdQ: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
        mOffsets: cute.Tensor,
        mIndices: cute.Tensor,
        mBlockSizes: cute.Tensor,
        mSortedTasks: cute.Tensor,
        mSortTmp: cute.Tensor,
        mChunkCounts: cute.Tensor,
        mWorkspace: cute.Tensor,
        softmax_scale: Float32,
        bucket_size_blocks: Int32,
        l2_heads: Int32,
        chunks_per_l2_group: Int32,
        run_metadata: cutlass.Constexpr[bool],
        multi_chunk: cutlass.Constexpr[bool],
        stream: cuda.CUstream,
    ):
        self._setup_attributes()
        mdO, mO, mQ, mK, mV, mdQ, mdK, mdV = [assume_tensor_aligned(t) for t in (mdO, mO, mQ, mK, mV, mdQ, mdK, mdV)]
        sq, sk, d, hb = problem_shape
        num_heads, batch_size = hb[0], hb[1]
        mdPsum, mLSElog2, mdQaccum, mdKaccum, mdVaccum = unpack_workspace(problem_shape, mWorkspace, self.sparse_block_size, self.direct_kv)

        # 1. Preprocess: dPsum, LSE_log2, and zero dQaccum
        q_pad = mdPsum.shape[2]
        pre_blocks = cute.ceil_div(q_pad, self.aux.preprocess_rows_per_cta)
        self.aux.preprocess_kernel(mO, mdO, mLSE, mdPsum, mLSElog2, mdQaccum, sq).launch(
            grid=(pre_blocks, num_heads, batch_size),
            block=(self.aux.preprocess_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

        # 2. Sort each KV block's K2Q Q-block indices ascending + Two-Tier LPT task sort
        num_q_groups = mOffsets.shape[2]
        num_kv_blocks = mOffsets.shape[3] - 1
        num_q_blocks = cute.ceil_div(sq, self.sparse_block_size)

        if const_expr(run_metadata):
            self.aux.sort_k2q_indices_kernel(mOffsets, mIndices).launch(
                grid=(num_kv_blocks * num_q_groups, num_heads, batch_size),
                block=(self.aux.k2q_sort_threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
            num_l2_groups = cute.ceil_div(num_heads, l2_heads)
            num_chunks = num_l2_groups * chunks_per_l2_group
            first_stage_out = mSortTmp if const_expr(multi_chunk) else mSortedTasks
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
                    mSortedTasks,
                    num_chunks,
                ).launch(
                    grid=(num_chunks, num_q_groups, batch_size),
                    block=(self.aux.sort_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

        # 3. Build TMA descriptors for Q, dO, LSElog2, dPsum
        g2s = cpasync.CopyBulkTensorTileG2SOp()
        m, hd = self.m_block_size, self.head_dim_padded
        tQ_view = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 3, 1, 0]))
        tdO_view = cute.make_tensor(mdO.iterator, cute.select(mdO.layout, mode=[2, 3, 1, 0]))
        tLSE_view = cute.make_tensor(mLSElog2.iterator, cute.select(mLSElog2.layout, mode=[2, 1, 0]))
        tdPsum_view = cute.make_tensor(mdPsum.iterator, cute.select(mdPsum.layout, mode=[2, 1, 0]))

        tma_atom_Q, tma_Q = cpasync.make_tiled_tma_atom(g2s, tQ_view, cute.select(self.sQ_layout, mode=[0, 1]), (m, hd), 1)
        tma_atom_dO, tma_dO = cpasync.make_tiled_tma_atom(g2s, tdO_view, cute.select(self.sdO_layout, mode=[0, 1]), (m, hd), 1)
        tma_atom_LSE, tma_LSE = cpasync.make_tiled_tma_atom(g2s, tLSE_view, cute.select(self.sLSE_layout, mode=[0]), (m,), 1)
        tma_atom_dPsum, tma_dPsum = cpasync.make_tiled_tma_atom(g2s, tdPsum_view, cute.select(self.sdPsum_layout, mode=[0]), (m,), 1)

        tiled_mma_sdp, tiled_mma_dkv, tiled_mma_dq = self._get_tiled_mma()
        SharedStorage = self._get_shared_storage_cls()
        softmax_scale_log2 = softmax_scale * Float32(LOG2_E)

        mdK_target = mdK if const_expr(self.direct_kv) else mdKaccum
        mdV_target = mdV if const_expr(self.direct_kv) else mdVaccum

        self.main_kernel(
            mK,
            mV,
            mdQaccum,
            mdK_target,
            mdV_target,
            mOffsets,
            mIndices,
            mBlockSizes,
            mSortedTasks,
            sq,
            sk,
            softmax_scale,
            softmax_scale_log2,
            self.sQ_layout,
            self.sK_layout,
            self.sV_layout,
            self.sdO_layout,
            self.sPdS_layout,
            self.sLSE_layout,
            self.sdPsum_layout,
            self.gmem_tiled_copy_KV,
            self.gmem_tiled_copy_dKV,
            tiled_mma_sdp,
            tiled_mma_dkv,
            tiled_mma_dq,
            SharedStorage,
            tma_atom_Q,
            tma_Q,
            tma_atom_dO,
            tma_dO,
            tma_atom_LSE,
            tma_LSE,
            tma_atom_dPsum,
            tma_dPsum,
        ).launch(
            grid=(num_heads * num_kv_blocks, num_q_groups, batch_size),
            block=(self.total_threads, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

        # 4. Postprocess dQ (and dK/dV when multi-bucket) with PDL overlap
        dq_blocks = cute.ceil_div(sq, self.aux.convert_rows_per_cta)
        self.aux.convert_grad_kernel(mdQaccum, mdQ, softmax_scale, tiled_dq=True).launch(
            grid=(dq_blocks, num_heads, batch_size),
            block=(self.aux.convert_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )
        if const_expr(not self.direct_kv):
            dkv_blocks = cute.ceil_div(sk, self.aux.convert_rows_per_cta)
            self.aux.convert_grad_kernel(mdKaccum, mdK, softmax_scale).launch(
                grid=(dkv_blocks, num_heads, batch_size),
                block=(self.aux.convert_threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
            self.aux.convert_grad_kernel(mdVaccum, mdV, Float32(1.0)).launch(
                grid=(dkv_blocks, num_heads, batch_size),
                block=(self.aux.convert_threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def _valid_kv_rows(
        self,
        mBlockSizes: cute.Tensor,
        batch_idx: Int32,
        head_idx: Int32,
        kv_block: Int32,
        seqlen_k: Int32,
    ) -> Tuple[Int32, Int32]:
        phys_valid = cute.max(Int32(0), cute.min(Int32(self.n_block_size), seqlen_k - kv_block * self.n_block_size))
        valid_k = phys_valid
        if const_expr(self.block_sizes_rank == 1):
            valid_k = cute.min(phys_valid, cute.max(Int32(0), mBlockSizes[kv_block]))
        elif const_expr(self.block_sizes_rank == 2):
            valid_k = cute.min(phys_valid, cute.max(Int32(0), mBlockSizes[batch_idx, kv_block]))
        elif const_expr(self.block_sizes_rank == 3):
            valid_k = cute.min(phys_valid, cute.max(Int32(0), mBlockSizes[batch_idx, head_idx, kv_block]))
        return phys_valid, valid_k

    @cute.jit
    def _load_kv_tile(
        self,
        gmem_thr_copy: cute.TiledCopy,
        tXgX: cute.Tensor,
        tXsX: cute.Tensor,
        valid_k_rows: Int32,
    ):
        # Zero-fill logical padding too. Masking scores alone leaves 0 * NaN in dS and dQ.
        if valid_k_rows >= self.n_block_size:
            cute.copy(gmem_thr_copy, tXgX, tXsX)
        else:
            cX = cute.make_identity_tensor((self.n_block_size, self.head_dim_padded))
            tXcX = gmem_thr_copy.partition_S(cX)
            tXpX = utils.predicate_k(tXcX, limit=self.head_dim_padded)
            for n in cutlass.range_constexpr(cute.size(tXsX.shape[1])):
                pred_n = tXcX[0, n, 0][0] < valid_k_rows
                pred = cute.make_fragment_like(tXpX[None, 0, None])
                pred.fill(pred_n)
                cute.copy(gmem_thr_copy, tXgX[None, n, None], tXsX[None, n, None], pred=pred)

    @cute.jit
    def _zero_direct_dkv(
        self,
        mdK_cur: cute.Tensor,
        mdV_cur: cute.Tensor,
        gmem_tiled_copy_dKV: cute.TiledCopy,
        kv_block: Int32,
        phys_valid: Int32,
        tidx: Int32,
    ):
        gK = cute.local_tile(mdK_cur, (self.n_block_size, self.head_dim_padded), (kv_block, 0))
        gV = cute.local_tile(mdV_cur, (self.n_block_size, self.head_dim_padded), (kv_block, 0))
        gmem_thr = gmem_tiled_copy_dKV.get_slice(tidx)
        tKgK = gmem_thr.partition_D(gK)
        tVgV = gmem_thr.partition_D(gV)
        rZero = cute.make_fragment_like(tKgK, self.dtype)
        rZero.fill(0)
        cX = cute.make_identity_tensor((self.n_block_size, self.head_dim_padded))
        tXcX = gmem_thr.partition_S(cX)
        for m in cutlass.range_constexpr(cute.size(rZero.shape[1])):
            if tXcX[0, m, 0][0] < phys_valid:
                cute.copy(gmem_tiled_copy_dKV, rZero[None, m, None], tKgK[None, m, None])
                cute.copy(gmem_tiled_copy_dKV, rZero[None, m, None], tVgV[None, m, None])

    @cute.jit
    def _store_direct_dkv_one(
        self,
        acc: cute.Tensor,
        mX_cur: cute.Tensor,
        sX: cute.Tensor,
        gmem_tiled_copy_dKV: cute.TiledCopy,
        tiled_mma_dkv: cute.TiledMma,
        tidx: Int32,
        kv_block: Int32,
        phys_valid: Int32,
    ):
        rX = cute.make_fragment_like(acc, self.dtype)
        rX.store(acc.load().to(self.dtype))
        cute.arch.barrier(barrier_id=_TW_CBAR, number_of_threads=self.num_mma_threads)
        smem_copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=2 * self.dtype.width)
        smem_thr_copy = cute.make_tiled_copy_C(smem_copy_atom, tiled_mma_dkv).get_slice(tidx)
        cute.copy(smem_copy_atom, smem_thr_copy.retile(rX), smem_thr_copy.partition_D(sX))
        cute.arch.barrier(barrier_id=_TW_CBAR, number_of_threads=self.num_mma_threads)

        gX = cute.local_tile(mX_cur, (self.n_block_size, self.head_dim_padded), (kv_block, 0))
        gmem_thr = gmem_tiled_copy_dKV.get_slice(tidx)
        tXsX = gmem_thr.partition_S(sX)
        tXgX = gmem_thr.partition_D(gX)
        tXrX = cute.make_fragment_like(tXgX, self.dtype)
        cute.autovec_copy(tXsX, tXrX)
        if phys_valid >= self.n_block_size:
            cute.copy(gmem_tiled_copy_dKV, tXrX, tXgX)
        else:
            cX = cute.make_identity_tensor((self.n_block_size, self.head_dim_padded))
            tXcX = gmem_thr.partition_S(cX)
            for m in cutlass.range_constexpr(cute.size(tXrX.shape[1])):
                if tXcX[0, m, 0][0] < phys_valid:
                    cute.copy(gmem_tiled_copy_dKV, tXrX[None, m, None], tXgX[None, m, None])

    @cute.jit
    def _reduce_dkv_accum(
        self,
        acc: cute.Tensor,
        mAccum_cur: cute.Tensor,
        thr_mma: cute.ThrMma,
        kv_block: Int32,
    ):
        row_stride = const_expr(self.dq_accum_hdim)
        gX = cute.local_tile(mAccum_cur, (self.n_block_size * row_stride,), (kv_block,))
        tXcX = thr_mma.partition_C(cute.make_identity_tensor((self.n_block_size, self.head_dim_padded)))
        for i in cutlass.range_constexpr(cute.size(acc) // 2):
            row, col = tXcX[2 * i]
            red_add_v2_f32(utils.elem_pointer(gX, (row * row_stride + col,)), acc[2 * i], acc[2 * i + 1])

    @cute.jit
    def _tma_produce(
        self,
        mbar: cute.Pointer,
        tma_atom_Q: cute.CopyAtom,
        tma_Q: cute.Tensor,
        tma_atom_dO: cute.CopyAtom,
        tma_dO: cute.Tensor,
        tma_atom_LSE: cute.CopyAtom,
        tma_LSE: cute.Tensor,
        tma_atom_dPsum: cute.CopyAtom,
        tma_dPsum: cute.Tensor,
        sQ: cute.Tensor,
        sdO: cute.Tensor,
        sLSE: cute.Tensor,
        sdPsum: cute.Tensor,
        mIndices_bh: cute.Tensor,
        edge_start: Int32,
        n_iter: Int32,
        head_idx: Int32,
        batch_idx: Int32,
    ):
        m, hd = self.m_block_size, self.head_dim_padded
        q_sub = const_expr(self.q_subtile_factor)
        q_bytes = const_expr(m * hd * self.dtype.width // 8 + m * 4)
        do_bytes = const_expr(m * hd * self.dtype.width // 8 + m * 4)
        empty = const_expr(self.active_threads)  # 288

        gQ = cute.local_tile(tma_Q[None, None, head_idx, batch_idx], (m, hd), (None, 0))
        gdO = cute.local_tile(tma_dO[None, None, head_idx, batch_idx], (m, hd), (None, 0))
        gLSE = cute.local_tile(tma_LSE[None, head_idx, batch_idx], (m,), (None,))
        gdPsum = cute.local_tile(tma_dPsum[None, head_idx, batch_idx], (m,), (None,))

        copy_Q, _, _ = copy_utils.tma_get_copy_fn(tma_atom_Q, 0, cute.make_layout(1), gQ, sQ)
        copy_dO, _, _ = copy_utils.tma_get_copy_fn(tma_atom_dO, 0, cute.make_layout(1), gdO, sdO)
        copy_LSE, _, _ = copy_utils.tma_get_copy_fn(tma_atom_LSE, 0, cute.make_layout(1), gLSE, sLSE)
        copy_dPsum, _, _ = copy_utils.tma_get_copy_fn(tma_atom_dPsum, 0, cute.make_layout(1), gdPsum, sdPsum)

        q_blk0 = mIndices_bh[edge_start]
        src0 = q_blk0 * q_sub
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar + 0, q_bytes)
        copy_Q(src_idx=src0, dst_idx=0, tma_bar_ptr=mbar + 0)
        copy_LSE(src_idx=src0, dst_idx=0, tma_bar_ptr=mbar + 0)

        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar + 2, do_bytes)
        copy_dO(src_idx=src0, dst_idx=0, tma_bar_ptr=mbar + 2)
        copy_dPsum(src_idx=src0, dst_idx=0, tma_bar_ptr=mbar + 2)

        for j in cutlass.range(1, n_iter, unroll=1):
            stage = j % 2
            q_blk = mIndices_bh[edge_start + (j // q_sub)]
            src_j = q_blk * q_sub + (j % q_sub)
            if j >= 2:
                acquire_from_consumers(_TW_QE + stage, empty)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mbar + stage, q_bytes)
            copy_Q(src_idx=src_j, dst_idx=stage, tma_bar_ptr=mbar + stage)
            copy_LSE(src_idx=src_j, dst_idx=stage, tma_bar_ptr=mbar + stage)

            acquire_from_consumers(_TW_DE, empty)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mbar + 2, do_bytes)
            copy_dO(src_idx=src_j, dst_idx=0, tma_bar_ptr=mbar + 2)
            copy_dPsum(src_idx=src_j, dst_idx=0, tma_bar_ptr=mbar + 2)

    @cute.kernel
    def main_kernel(
        self,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mdQaccum: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
        mOffsets: cute.Tensor,
        mIndices: cute.Tensor,
        mBlockSizes: cute.Tensor,
        mSortedTasks: cute.Tensor,
        seqlen_q: Int32,
        seqlen_k: Int32,
        softmax_scale: Float32,
        softmax_scale_log2: Float32,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sdO_layout: cute.ComposedLayout,
        sPdS_layout: cute.ComposedLayout,
        sLSE_layout: cute.Layout,
        sdPsum_layout: cute.Layout,
        gmem_tiled_copy_KV: cute.TiledCopy,
        gmem_tiled_copy_dKV: cute.TiledCopy,
        tiled_mma_sdp: cute.TiledMma,
        tiled_mma_dkv: cute.TiledMma,
        tiled_mma_dq: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        tma_atom_Q: cute.CopyAtom,
        tma_Q: cute.Tensor,
        tma_atom_dO: cute.CopyAtom,
        tma_dO: cute.Tensor,
        tma_atom_LSE: cute.CopyAtom,
        tma_LSE: cute.Tensor,
        tma_atom_dPsum: cute.CopyAtom,
        tma_dPsum: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tidx = cute.arch.shuffle_sync(tidx, cute.arch.lane_idx())
        task_idx, q_group_idx, batch_idx = cute.arch.block_idx()

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        task_id = mSortedTasks[batch_idx, q_group_idx, task_idx]
        num_kv_blocks = mOffsets.shape[3] - 1
        head_idx = task_id // num_kv_blocks
        kv_block = task_id - head_idx * num_kv_blocks

        phys_valid, valid_k_rows = self._valid_kv_rows(mBlockSizes, batch_idx, head_idx, kv_block, seqlen_k)
        edge_start = mOffsets[batch_idx, head_idx, q_group_idx, kv_block]
        edge_end = mOffsets[batch_idx, head_idx, q_group_idx, kv_block + 1]
        n_edges = cute.max(Int32(0), edge_end - edge_start) if valid_k_rows > 0 else Int32(0)
        q_sub = const_expr(self.q_subtile_factor)
        n_iter = n_edges * q_sub

        if n_iter == 0:
            if const_expr(self.direct_kv):
                if tidx < self.num_mma_threads and phys_valid > 0:
                    self._zero_direct_dkv(
                        mdK[batch_idx, head_idx, None, None],
                        mdV[batch_idx, head_idx, None, None],
                        gmem_tiled_copy_dKV,
                        kv_block,
                        phys_valid,
                        tidx,
                    )
        else:
            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
            sdO = storage.sdO.get_tensor(sdO_layout.outer, swizzle=sdO_layout.inner)
            sK = storage.sK.get_tensor(sK_layout)
            sV = storage.sV.get_tensor(sV_layout)
            sdSt = storage.sdS.get_tensor(sPdS_layout)
            sLSE = storage.sLSE.get_tensor(sLSE_layout)
            sdPsum = storage.sdPsum.get_tensor(sdPsum_layout)
            mbar_base = storage.mbar.data_ptr()

            sQt = layout_utils.transpose_view(sQ)
            sdOt = layout_utils.transpose_view(sdO)
            sdS = layout_utils.transpose_view(sdSt)
            sKt = layout_utils.transpose_view(sK)

            empty = const_expr(self.active_threads)  # 288
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx >= self.num_mma_warps:
                cute.arch.setmaxregister_decrease(_PRODUCER_REGS)
                if warp_idx == self.num_mma_warps:
                    lane = cute.arch.lane_idx()
                    if lane < 3:
                        cute.arch.mbarrier_init(mbar_base + lane, 1)
                    cute.arch.mbarrier_init_fence()
                    named_barrier_sync(barrier_id=_TW_INIT, number_of_threads=empty)
                    self._tma_produce(
                        mbar_base,
                        tma_atom_Q,
                        tma_Q,
                        tma_atom_dO,
                        tma_dO,
                        tma_atom_LSE,
                        tma_LSE,
                        tma_atom_dPsum,
                        tma_dPsum,
                        sQ,
                        sdO,
                        sLSE,
                        sdPsum,
                        mIndices[batch_idx, head_idx, None],
                        edge_start,
                        n_iter,
                        head_idx,
                        batch_idx,
                    )
            else:
                cute.arch.setmaxregister_increase(_CONSUMER_REGS)
                is_a = tidx < (self.num_mma_threads // 2)
                cta = const_expr(self.num_mma_threads)  # 256

                mK_cur = mK[batch_idx, head_idx, None, None]
                mV_cur = mV[batch_idx, head_idx, None, None]
                gK = cute.local_tile(mK_cur, (self.n_block_size, self.head_dim_padded), (kv_block, 0))
                gV = cute.local_tile(mV_cur, (self.n_block_size, self.head_dim_padded), (kv_block, 0))
                gmem_thr_kv = gmem_tiled_copy_KV.get_slice(tidx)
                self._load_kv_tile(gmem_thr_kv, gmem_thr_kv.partition_S(gV), gmem_thr_kv.partition_D(sV), valid_k_rows)
                self._load_kv_tile(gmem_thr_kv, gmem_thr_kv.partition_S(gK), gmem_thr_kv.partition_D(sK), valid_k_rows)
                cute.arch.cp_async_commit_group()

                thr_mma_sdp = tiled_mma_sdp.get_slice(tidx)
                thr_mma_dkv = tiled_mma_dkv.get_slice(tidx)
                thr_mma_dq = tiled_mma_dq.get_slice(tidx)

                acc_dK = cute.make_rmem_tensor(thr_mma_dkv.partition_shape_C((self.n_block_size, self.head_dim_padded)), Float32)
                acc_dV = cute.make_rmem_tensor(thr_mma_dkv.partition_shape_C((self.n_block_size, self.head_dim_padded)), Float32)
                acc_dK.fill(0.0)
                acc_dV.fill(0.0)

                tSrK = mma_make_fragment_A(sK, thr_mma_sdp)
                tSrQ = mma_make_fragment_B(sQ[None, None, 0], thr_mma_sdp)
                tdPrV = mma_make_fragment_A(sV, thr_mma_sdp)
                tdPrdO = mma_make_fragment_B(sdO[None, None, 0], thr_mma_sdp)
                tdVrdO = mma_make_fragment_B(sdOt[None, None, 0], thr_mma_dkv)
                tdKrQ = mma_make_fragment_B(sQt[None, None, 0], thr_mma_dkv)

                tSsLSE = layout_utils.mma_partition_C_vec(sLSE, thr_mma_sdp, expand_shape=self.n_block_size, is_colvec=False)
                tSsdPsum = layout_utils.mma_partition_C_vec(sdPsum, thr_mma_sdp, expand_shape=self.n_block_size, is_colvec=False)

                smem_atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype)
                smem_atom_t = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype)

                smem_thr_copy_KV = utils.make_tiled_copy_A(smem_atom, tiled_mma_sdp).get_slice(tidx)
                smem_thr_copy_QdO = utils.make_tiled_copy_B(smem_atom, tiled_mma_sdp).get_slice(tidx)
                smem_thr_copy_QdOt = utils.make_tiled_copy_B(smem_atom_t, tiled_mma_dkv).get_slice(tidx)
                smem_thr_copy_dS = utils.make_tiled_copy_A(smem_atom_t, tiled_mma_dq).get_slice(tidx)
                smem_thr_copy_Kt = utils.make_tiled_copy_B(smem_atom_t, tiled_mma_dq).get_slice(tidx)

                tSsK = smem_thr_copy_KV.partition_S(sK)
                tdPsV = smem_thr_copy_KV.partition_S(sV)
                tSsQ = copy_utils.partition_S_position_independent(smem_thr_copy_QdO, sQ)
                tdPsdO = copy_utils.partition_S_position_independent(smem_thr_copy_QdO, sdO)
                tdVsdOt = copy_utils.partition_S_position_independent(smem_thr_copy_QdOt, sdOt)
                tdKsQt = copy_utils.partition_S_position_independent(smem_thr_copy_QdOt, sQt)

                r2s_thr_copy_dS = cute.make_tiled_copy_C(
                    cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=2 * self.dtype.width),
                    tiled_mma_sdp,
                ).get_slice(tidx)

                tdQrdS = mma_make_fragment_A(sdS, thr_mma_dq)
                tdQsdS = smem_thr_copy_dS.partition_S(sdS)
                chunk_shape = (self.m_block_size, self.dq_chunk)
                tdQcdQ = thr_mma_dq.partition_C(cute.make_identity_tensor(chunk_shape))
                tScS = thr_mma_sdp.partition_C(cute.make_identity_tensor((self.n_block_size, self.m_block_size)))

                gdQaccum_all = cute.local_tile(
                    mdQaccum[batch_idx, head_idx, None],
                    (self.m_block_size * self.dq_accum_hdim,),
                    (None,),
                )
                mIndices_bh = mIndices[batch_idx, head_idx, None]

                cute.arch.cp_async_wait_group(0)
                named_barrier_sync(barrier_id=_TW_INIT, number_of_threads=empty)

                acc_shape_sdp = thr_mma_sdp.partition_shape_C((self.n_block_size, self.m_block_size))
                is_full_kv = valid_k_rows >= self.n_block_size

                for it in cutlass.range(0, n_iter, unroll=1):
                    stage_q = it % 2
                    phase_q = (it // 2) % 2
                    phase_do = it % 2
                    q_blk = mIndices_bh[edge_start + (it // q_sub)]
                    m_tile = q_blk * q_sub + (it % q_sub)
                    q_row_base = m_tile * self.m_block_size

                    acc_S = cute.make_rmem_tensor(acc_shape_sdp, Float32)
                    acc_S.fill(0.0)
                    cute.arch.mbarrier_wait(mbar_base + stage_q, phase_q)
                    if not is_a:
                        named_barrier_sync(barrier_id=_TW_A_S, number_of_threads=cta)

                    gemm_ss(
                        tiled_mma_sdp,
                        acc_S,
                        tSrK,
                        tSrQ,
                        tSsK,
                        tSsQ[None, None, None, stage_q],
                        smem_thr_copy_KV,
                        smem_thr_copy_QdO,
                    )
                    if is_a:
                        named_barrier_arrive(barrier_id=_TW_A_S, number_of_threads=cta)

                    acc_S.store(acc_S.load() * softmax_scale_log2)
                    if not (is_full_kv and (q_row_base + self.m_block_size <= seqlen_q)):
                        for idx_s in cutlass.range_constexpr(cute.size(acc_S)):
                            k_local, q_local = tScS[idx_s]
                            if k_local >= valid_k_rows or (q_row_base + q_local) >= seqlen_q:
                                acc_S[idx_s] = -Float32.inf

                    acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S, transpose=True)
                    tLSErLSE = cute.make_fragment_like(tSsLSE[None, 0])
                    cute.autovec_copy(tSsLSE[None, stage_q], tLSErLSE)
                    for r in cutlass.range(cute.size(acc_S_mn, mode=[0]), unroll_full=True):
                        acc_S_mn[r, None].store(cute.math.exp2(acc_S_mn[r, None].load() - tLSErLSE[r], fastmath=True))

                    acc_dP = cute.make_rmem_tensor(acc_shape_sdp, Float32)
                    acc_dP.fill(0.0)
                    cute.arch.mbarrier_wait(mbar_base + 2, phase_do)

                    gemm_ss(
                        tiled_mma_sdp,
                        acc_dP,
                        tdPrV,
                        tdPrdO,
                        tdPsV,
                        tdPsdO[None, None, None, 0],
                        smem_thr_copy_KV,
                        smem_thr_copy_QdO,
                    )
                    acc_dP_mn = layout_utils.reshape_acc_to_mn(acc_dP, transpose=True)
                    tLSErdPsum = cute.make_fragment_like(tSsdPsum[None, 0])
                    cute.autovec_copy(tSsdPsum[None, 0], tLSErdPsum)
                    for r in cutlass.range(cute.size(acc_dP_mn, mode=[0]), unroll_full=True):
                        acc_dP_mn[r, None].store(acc_S_mn[r, None].load() * (acc_dP_mn[r, None].load() - tLSErdPsum[r]))

                    rP = cute.make_fragment_like(acc_S, self.dtype)
                    rP.store(acc_S.load().to(self.dtype))
                    rdS = cute.make_fragment_like(acc_dP, self.dtype)
                    rdS.store(acc_dP.load().to(self.dtype))

                    if is_a:
                        if it >= 1:
                            named_barrier_sync(barrier_id=_TW_B_END + (it - 1) % 2, number_of_threads=cta)
                    cute.copy(r2s_thr_copy_dS, r2s_thr_copy_dS.retile(rdS), r2s_thr_copy_dS.partition_D(sdSt))
                    if is_a:
                        named_barrier_arrive(barrier_id=_TW_A_DS, number_of_threads=cta)
                    else:
                        named_barrier_arrive(barrier_id=_TW_B_DS, number_of_threads=cta)

                    gemm_rs(
                        tiled_mma_dkv,
                        acc_dV,
                        layout_utils.reshape_acc_to_frgA(rP),
                        tdVrdO,
                        tdVsdOt[None, None, None, 0],
                        smem_thr_copy_QdOt,
                    )
                    if it + 1 < n_iter:
                        release_to_producer(barrier_id=_TW_DE, number_of_threads=empty)

                    gemm_rs(
                        tiled_mma_dkv,
                        acc_dK,
                        layout_utils.reshape_acc_to_frgA(rdS),
                        tdKrQ,
                        tdKsQt[None, None, None, stage_q],
                        smem_thr_copy_QdOt,
                    )
                    if it + 2 < n_iter:
                        release_to_producer(barrier_id=_TW_QE + stage_q, number_of_threads=empty)

                    if is_a:
                        named_barrier_sync(barrier_id=_TW_B_DS, number_of_threads=cta)
                    else:
                        named_barrier_sync(barrier_id=_TW_A_DS, number_of_threads=cta)

                    if q_row_base < seqlen_q:
                        gdQaccum = gdQaccum_all[None, m_tile]
                        for c in cutlass.range_constexpr(self.head_dim_padded // self.dq_chunk):
                            sKt_c = cute.local_tile(sKt, (self.dq_chunk, self.n_block_size), (c, 0))
                            tdQrKt = mma_make_fragment_B(sKt_c, thr_mma_dq)
                            tdQsKt = smem_thr_copy_Kt.partition_S(sKt_c)
                            acc_dQ = cute.make_rmem_tensor(thr_mma_dq.partition_shape_C(chunk_shape), Float32)
                            acc_dQ.fill(0.0)
                            gemm_ss(
                                tiled_mma_dq,
                                acc_dQ,
                                tdQrdS,
                                tdQrKt,
                                tdQsdS,
                                tdQsKt,
                                smem_thr_copy_dS,
                                smem_thr_copy_Kt,
                            )
                            for idx_dq in cutlass.range_constexpr(cute.size(acc_dQ) // 2):
                                row, col = tdQcdQ[2 * idx_dq]
                                red_add_v2_f32(
                                    utils.elem_pointer(
                                        gdQaccum,
                                        ((row // 32) * (32 * self.dq_accum_hdim) + dq_tile_offset(row % 32, c * self.dq_chunk + col),),
                                    ),
                                    acc_dQ[2 * idx_dq],
                                    acc_dQ[2 * idx_dq + 1],
                                )

                    if not is_a and it + 1 < n_iter:
                        named_barrier_arrive(barrier_id=_TW_B_END + it % 2, number_of_threads=cta)

                # Epilogue: direct scaled BF16 store or FP32 global atomic reduction
                if const_expr(self.direct_kv):
                    acc_dK.store(acc_dK.load() * softmax_scale)
                    self._store_direct_dkv_one(acc_dK, mdK[batch_idx, head_idx, None, None], sK, gmem_tiled_copy_dKV, tiled_mma_dkv, tidx, kv_block, phys_valid)
                    self._store_direct_dkv_one(acc_dV, mdV[batch_idx, head_idx, None, None], sV, gmem_tiled_copy_dKV, tiled_mma_dkv, tidx, kv_block, phys_valid)
                else:
                    self._reduce_dkv_accum(acc_dK, mdK[batch_idx, head_idx, None], thr_mma_dkv, kv_block)
                    self._reduce_dkv_accum(acc_dV, mdV[batch_idx, head_idx, None], thr_mma_dkv, kv_block)
