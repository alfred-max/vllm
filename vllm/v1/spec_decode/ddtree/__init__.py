# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DDTree speculative decoding: draft trees, payloads, and verification.

DDTree replaces the flat draft chain of DFlash-style parallel drafting with a
tree. One drafter forward pass predicts a distribution per depth; instead of
keeping only the top-1 chain, a prefix-closed tree of the highest-scoring
candidate paths is verified in a single target forward pass. Acceptance is then
the longest path the target agrees with, so more draft tokens survive per
verifier step.

The package is split so that each stage can be tested in isolation:

* `ddtree.tree` -- pure-Python tree builder and greedy walk (no torch).
* `ddtree.payload` -- turns a draft logits block into per-request payloads.
* `ddtree.metadata` -- compact verifier row layout and tree attention mask.
* `ddtree.verify` -- greedy verification of a payload against target rows.
* `ddtree.parent_metadata` -- root-plus-tree parent rows for state replay.
* `ddtree.tree_rows` -- verifier row plan, and one step's verification plan.
* `ddtree.compact` -- accepted path -> KV slot copies.
* `ddtree.accept` -- the greedy tree walk the runner commits from.
* `ddtree.runtime` -- one step, from rows to committed tokens and KV copies.
* `ddtree.attn` -- supplies parent rows to an attention metadata builder.
"""

from vllm.v1.spec_decode.ddtree.accept import (
    DDTreeWalkResult,
    accepted_depth,
    greedy_accept,
    greedy_accept_batch,
)
from vllm.v1.spec_decode.ddtree.attn import (
    DDTreeAttnMetadata,
    builder_supports_tree_mask,
)
from vllm.v1.spec_decode.ddtree.compact import (
    DDTreeAcceptance,
    accepted_rows,
    compaction_pairs,
    num_accepted_tokens,
    validate_accepted_path,
)
from vllm.v1.spec_decode.ddtree.metadata import (
    BatchedDDTreeVerifierMetadata,
    DDTreeVerifierMetadata,
    greedy_sample_from_compact_logits,
    greedy_sample_from_compact_top_tokens,
    make_batched_metadata,
    make_prefill_tree_attention_mask,
)
from vllm.v1.spec_decode.ddtree.parent_metadata import (
    DDTreeParentMetadata,
    build_padded_parent_ids,
    full_parent_ids_from_payload,
)
from vllm.v1.spec_decode.ddtree.payload import (
    DDTreeDraftPayload,
    build_ddtree_payloads_from_logits,
    build_ddtree_payloads_from_topk,
    payload_from_tree,
    tree_from_payload,
)
from vllm.v1.spec_decode.ddtree.runtime import (
    DDTreeStepOutcome,
    build_step_outcome,
)
from vllm.v1.spec_decode.ddtree.tree import (
    DDTree,
    DDTreeBuildMode,
    DDTreeNode,
    DraftCandidate,
    GreedyDDTreeWalk,
    build_ddtree,
    greedy_tree_walk,
)
from vllm.v1.spec_decode.ddtree.tree_rows import (
    DDTreeRowPlan,
    DDTreeVerifyStep,
    ancestor_rows,
    plan_parent_rows,
    plan_tree_rows,
    plan_verify_step,
    visibility_pairs,
)
from vllm.v1.spec_decode.ddtree.verify import (
    DDTreeAttentionVerifierInputs,
    DDTreeVerificationResult,
    greedy_verify_payload_from_compact_logits,
    greedy_verify_payload_from_compact_top_tokens,
    greedy_verify_payload_from_target_tokens,
    make_attention_verifier_inputs,
    metadata_from_payload,
)

__all__ = [
    "DDTree",
    "DDTreeAcceptance",
    "DDTreeAttnMetadata",
    "DDTreeAttentionVerifierInputs",
    "DDTreeBuildMode",
    "DDTreeDraftPayload",
    "DDTreeNode",
    "DDTreeParentMetadata",
    "DDTreeRowPlan",
    "DDTreeStepOutcome",
    "DDTreeVerificationResult",
    "DDTreeVerifierMetadata",
    "DDTreeVerifyStep",
    "DDTreeWalkResult",
    "BatchedDDTreeVerifierMetadata",
    "DraftCandidate",
    "GreedyDDTreeWalk",
    "accepted_depth",
    "accepted_rows",
    "ancestor_rows",
    "build_ddtree",
    "build_ddtree_payloads_from_logits",
    "build_ddtree_payloads_from_topk",
    "build_padded_parent_ids",
    "build_step_outcome",
    "builder_supports_tree_mask",
    "compaction_pairs",
    "full_parent_ids_from_payload",
    "greedy_sample_from_compact_logits",
    "greedy_sample_from_compact_top_tokens",
    "greedy_accept",
    "greedy_accept_batch",
    "greedy_tree_walk",
    "greedy_verify_payload_from_compact_logits",
    "greedy_verify_payload_from_compact_top_tokens",
    "greedy_verify_payload_from_target_tokens",
    "make_attention_verifier_inputs",
    "make_batched_metadata",
    "make_prefill_tree_attention_mask",
    "metadata_from_payload",
    "num_accepted_tokens",
    "payload_from_tree",
    "plan_parent_rows",
    "plan_tree_rows",
    "plan_verify_step",
    "tree_from_payload",
    "validate_accepted_path",
    "visibility_pairs",
]
