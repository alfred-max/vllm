# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention-metadata bridge for DDTree tree rows.

The runner already has a supported way to hand extra keyword arguments to a
specific attention metadata builder: `model_specific_attn_metadata.
get_extra_attn_kwargs`, which `build_attn_metadata` consults per builder. DDTree
uses it instead of widening `build_attn_metadata`'s signature, so no builder that
does not implement tree masks is affected.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

# Keyword arguments the flex attention builder accepts for a tree mask.
_TREE_KWARGS = ("ddtree_parent_ids", "ddtree_num_tree_tokens_cpu")

# Whether a builder type accepts the tree kwargs. Keyed by type, so the
# signature is inspected once per builder class.
_ACCEPTS_TREE_KWARGS: dict[type, bool] = {}


def builder_supports_tree_mask(attn_metadata_builder: Any) -> bool:
    """Whether a builder's `build` accepts the DDTree keyword arguments.

    Duck-typed rather than an isinstance check against flex attention, so this
    module does not import an attention backend and keeps working if a backend is
    renamed. A builder that does not accept them means the tree cannot be
    expressed as a mask -- which the caller must treat as an error, not a no-op.
    """

    builder_type = type(attn_metadata_builder)
    cached = _ACCEPTS_TREE_KWARGS.get(builder_type)
    if cached is not None:
        return cached

    build = getattr(attn_metadata_builder, "build", None)
    supported = False
    if build is not None:
        try:
            parameters = inspect.signature(build).parameters
        except (TypeError, ValueError):
            parameters = {}
        supported = all(name in parameters for name in _TREE_KWARGS)

    _ACCEPTS_TREE_KWARGS[builder_type] = supported
    return supported


class DDTreeAttnMetadata:
    """Supplies DDTree parent rows to a builder that can use them.

    Args:
        parent_ids: `[num_reqs, max_slots]` int32 on the host; slot 0 is the
            anchor row and `-1` means "reads only the committed prefix".
        num_tree_tokens_cpu: `[num_reqs]` int32 on the host; tree nodes per
            request, 0 for a request without a tree.
    """

    def __init__(
        self,
        *,
        parent_ids: "torch.Tensor",
        num_tree_tokens_cpu: "torch.Tensor",
    ) -> None:
        if parent_ids.ndim != 2:
            raise ValueError(
                f"parent_ids must be 2-D, got {tuple(parent_ids.shape)}"
            )
        if num_tree_tokens_cpu.ndim != 1:
            raise ValueError(
                "num_tree_tokens_cpu must be 1-D, got "
                f"{tuple(num_tree_tokens_cpu.shape)}"
            )
        if parent_ids.shape[0] != num_tree_tokens_cpu.shape[0]:
            raise ValueError(
                "parent_ids and num_tree_tokens_cpu must agree on num_reqs: "
                f"{parent_ids.shape[0]} vs {num_tree_tokens_cpu.shape[0]}"
            )
        self.parent_ids = parent_ids
        self.num_tree_tokens_cpu = num_tree_tokens_cpu

    def get_extra_common_attn_kwargs(
        self, kv_cache_group_id: int, num_reqs: int
    ) -> dict[str, Any]:
        return {}

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if not builder_supports_tree_mask(attn_metadata_builder):
            return {}
        return {
            "ddtree_parent_ids": self.parent_ids[:num_reqs],
            "ddtree_num_tree_tokens_cpu": self.num_tree_tokens_cpu[:num_reqs],
        }
