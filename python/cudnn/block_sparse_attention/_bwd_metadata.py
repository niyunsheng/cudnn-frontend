# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prebuilt backward metadata for SM90 blk64 and SM120 blk64/blk128.

:func:`block_sparse_attention_backward_metadata` builds the bucketed K-to-Q CSR and any pairing or scheduling
data once per sparse pattern. Backward calls over that pattern can reuse the result across different Q/K/V/dO values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor


def _tensor_identity(t: Optional[Tensor]) -> Optional[tuple]:
    """Storage address, shape, strides, dtype and device of a metadata tensor, plus its in-place version counter."""
    if t is None:
        return None
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device, t._version)


def metadata_source(q2k_block_index: Tensor, block_sparse_num: Optional[int], block_sizes: Optional[Tensor], q2k_block_nums: Optional[Tensor]) -> tuple:
    """Identity of the metadata arguments a prepared backward was built from.

    The prepared object remembers it so a backward call that passes it with other metadata, or with the same tensors
    after an in-place change, is rejected instead of silently walking the wrong pattern. ``block_sparse_num`` only
    matters with fixed counts (``q2k_block_nums=None``).
    """
    if q2k_block_nums is not None:
        block_sparse_num = None
    elif block_sparse_num is None:
        block_sparse_num = int(q2k_block_index.shape[-1])
    return (_tensor_identity(q2k_block_index), block_sparse_num, _tensor_identity(block_sizes), _tensor_identity(q2k_block_nums))


def source_mismatch(built: tuple, current: tuple) -> Optional[str]:
    """None when ``current`` names the metadata ``built`` was made from, else what differs ("different" or "modified")."""
    for name, a, b in zip(("q2k_block_index", "block_sparse_num", "block_sizes", "q2k_block_nums"), built, current):
        if isinstance(a, tuple) and isinstance(b, tuple):
            if a[:5] != b[:5]:
                return f"a different {name} tensor (storage, shape, strides, dtype or device)"
            if a[5] != b[5]:
                return f"{name} modified in place since the metadata was prepared (version counter {a[5]} -> {b[5]})"
        elif a != b:
            return f"a different {name} ({a!r} vs {b!r})"
    return None


@dataclass(eq=False)
class BsaBackwardMetadata:
    """One sparse pattern for ``block_sparse_attention_backward(..., metadata=...)`` on SM90 blk64 or SM120 blk64/blk128.

    :func:`block_sparse_attention_backward_metadata` fixes the device, geometry, block and bucket sizes, and
    sparse pattern. It keeps the metadata tensors alive and records their storage, shape, strides and in-place
    version counters. Rebuild after changing the pattern.
    """

    device: torch.device
    batch_size: int
    num_heads: int
    seqlen_q: int
    seqlen_k: int
    bucket_size_blocks: int
    num_q_groups: int
    use_paired_kv: bool  # Whether a task can own a pair of KV blocks.
    direct_kv: bool  # Store dK/dV directly without FP32 accumulators. SM120 needs only a single Q group.
    has_kv_tail: bool
    _offsets: Tensor  # Bucketed K2Q CSR offsets (batch, heads, num_q_groups, num_kv_blocks + 1).
    _indices: Tensor  # bucketed K2Q CSR Q-block ids (batch, heads, max_edges)
    _block_sizes: Optional[Tensor]  # SM90 uses a per-batch view. SM120 keeps the original rank 1, 2 or 3 tensor.
    _q2k_block_index: Tensor  # Source Q-to-KV indices.
    _pair_nums: Optional[Tensor]  # Per-row counts, synthesized for eligible fixed-count lists on SM90.
    _pair_tensors: Optional[Tuple[Tensor, ...]]  # SM90 pairing buffers or SM120 (pair table or placeholder, sorted task IDs).
    _pair_sync: Optional[Tensor]  # Per-call dK/dV arrival bookkeeping template for paired SM90 only.
    _source: tuple  # metadata_source(...) of the arguments this was built from
    _keep_alive: tuple  # the caller's metadata tensors, so their storage cannot be recycled behind _source
    _pairing_ready: bool = False  # All required metadata kernels have been issued for objects returned by the public API.
    sparse_block_size: int = 64
    arch: int = 90

    def __repr__(self) -> str:
        path = "paired" if self.use_paired_kv else ("direct_kv" if self.direct_kv else "regular")
        return (
            f"BsaBackwardMetadata(batch_size={self.batch_size}, num_heads={self.num_heads}, seqlen_q={self.seqlen_q}, "
            f"seqlen_k={self.seqlen_k}, bucket_size_blocks={self.bucket_size_blocks}, num_q_groups={self.num_q_groups}, path={path}, device={self.device})"
        )
