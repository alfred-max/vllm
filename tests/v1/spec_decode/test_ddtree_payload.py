# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.spec_decode.ddtree.metadata import (
    DDTreeVerifierMetadata,
    greedy_sample_from_compact_logits,
    greedy_sample_from_compact_top_tokens,
    make_batched_metadata,
    make_prefill_tree_attention_mask,
)
from vllm.v1.spec_decode.ddtree.parent_metadata import (
    ROOT_PARENT,
    build_padded_parent_ids,
    full_parent_ids_from_payload,
)
from vllm.v1.spec_decode.ddtree.payload import (
    DDTreeDraftPayload,
    build_ddtree_payloads_from_logits,
    tree_from_payload,
)
from vllm.v1.spec_decode.ddtree.tree import build_ddtree
from vllm.v1.spec_decode.ddtree.verify import (
    greedy_verify_payload_from_compact_logits,
    greedy_verify_payload_from_compact_top_tokens,
    make_attention_verifier_inputs,
    metadata_from_payload,
)

VOCAB = 128


def _logits_from_top_tokens(rows: list[dict[int, float]]) -> torch.Tensor:
    logits = torch.full((len(rows), VOCAB), -100.0, dtype=torch.float32)
    for row, entries in enumerate(rows):
        for token_id, value in entries.items():
            logits[row, token_id] = value
    return logits


def _chain_logits(tokens: tuple[int, ...] = (11, 21, 31)) -> torch.Tensor:
    return _logits_from_top_tokens([{token: 10.0} for token in tokens])


def _branch_logits() -> torch.Tensor:
    return _logits_from_top_tokens(
        [
            {11: 10.0, 12: 9.8},
            {21: 10.0, 22: 9.7},
            {31: 10.0, 32: 5.0},
        ]
    )


def _chain_payload() -> DDTreeDraftPayload:
    return DDTreeDraftPayload(
        tree_token_ids=(11, 21, 31),
        parent_indices=(-1, 0, 1),
        node_depths=(1, 2, 3),
        node_scores=(-0.1, -0.2, -0.3),
        top1_chain_token_ids=(11, 21, 31),
        flat_draft_token_ids=(11, 21, 31),
        budget=3,
        top_k=1,
        chain_seed=True,
    )


def test_topk_one_payload_matches_flat_dflash_chain() -> None:
    batch_size = 2
    num_speculative_tokens = 4
    flat_draft_token_ids = torch.tensor(
        [[11, 12, 13, 14], [21, 22, 23, 24]],
        dtype=torch.int64,
    )
    logits = torch.full(
        (batch_size * num_speculative_tokens, VOCAB),
        -100.0,
        dtype=torch.float32,
    )
    for row, token_id in enumerate(flat_draft_token_ids.flatten()):
        logits[row, int(token_id.item())] = 10.0

    payloads = build_ddtree_payloads_from_logits(
        logits=logits,
        batch_size=batch_size,
        num_speculative_tokens=num_speculative_tokens,
        budget=num_speculative_tokens,
        top_k=1,
        chain_seed=True,
        flat_draft_token_ids=flat_draft_token_ids,
    )

    assert len(payloads) == batch_size
    for payload, flat_chain in zip(
        payloads,
        flat_draft_token_ids.tolist(),
        strict=True,
    ):
        assert payload.tree_token_ids == tuple(flat_chain)
        assert payload.parent_indices == (-1, 0, 1, 2)
        assert payload.node_depths == (1, 2, 3, 4)
        assert payload.top1_chain_token_ids == tuple(flat_chain)
        assert payload.flat_chain_matches_top1()
        assert payload.is_flat_chain()


def test_payload_builds_sibling_branch_from_topk_logits() -> None:
    payload = build_ddtree_payloads_from_logits(
        logits=_branch_logits(),
        batch_size=1,
        num_speculative_tokens=3,
        budget=5,
        top_k=2,
        chain_seed=True,
    )[0]

    assert payload.tree_token_ids[:3] == (11, 21, 31)
    assert payload.parent_indices[:3] == (-1, 0, 1)
    assert payload.num_tree_nodes == 5
    assert 12 in payload.tree_token_ids
    assert payload.top1_chain_token_ids == (11, 21, 31)
    assert not payload.is_flat_chain()


def test_payload_top_k_none_matches_reference_budget_width() -> None:
    torch.manual_seed(0)
    logits = torch.randn(6, 64)

    payload = build_ddtree_payloads_from_logits(
        logits=logits,
        batch_size=1,
        num_speculative_tokens=6,
        budget=16,
        top_k=None,
        chain_seed=False,
    )[0]

    assert payload.budget == 16
    assert payload.top_k == 16
    assert all(
        len(depth_tokens) == 16 for depth_tokens in payload.topk_token_ids_by_depth
    )


def test_payload_root_leaf_mode_preserves_spine_and_leaf_alternatives() -> None:
    payload = build_ddtree_payloads_from_logits(
        logits=_logits_from_top_tokens(
            [
                {11: 10.0, 12: 9.8},
                {21: 10.0, 22: 9.9},
                {31: 10.0, 32: 9.7},
            ]
        ),
        batch_size=1,
        num_speculative_tokens=3,
        budget=6,
        top_k=2,
        chain_seed=False,
        tree_mode="root_leaf",
    )[0]

    assert payload.tree_token_ids[:3] == (11, 21, 31)
    assert payload.parent_indices[:3] == (-1, 0, 1)
    assert payload.node_depths[:3] == (1, 2, 3)
    assert payload.tree_mode == "root_leaf"
    for verifier_parent in payload.parent_indices[3:]:
        assert verifier_parent in (-1, 0, 1)


def test_payload_rejects_mismatched_logits_rows() -> None:
    with pytest.raises(ValueError, match="logits row mismatch"):
        build_ddtree_payloads_from_logits(
            logits=_chain_logits(),
            batch_size=2,
            num_speculative_tokens=3,
            budget=3,
            top_k=1,
            chain_seed=True,
        )


def test_payload_rebuilds_tree_and_metadata() -> None:
    payload = _chain_payload()

    tree = tree_from_payload(payload)
    metadata = metadata_from_payload(prompt_len=7, payload=payload)

    assert tree.token_ids_for_verifier() == (11, 21, 31)
    assert tree.parent_indices_for_verifier() == (-1, 0, 1)
    assert metadata.tree_token_ids == payload.tree_token_ids
    assert metadata.compact_logits_indices == (6, 7, 8, 9)


def test_greedy_verify_payload_full_accept() -> None:
    payload = _chain_payload()
    compact_logits = torch.full((payload.num_tree_nodes + 1, VOCAB), -100.0)
    compact_logits[0, 11] = 1.0
    compact_logits[1, 21] = 1.0
    compact_logits[2, 31] = 1.0
    compact_logits[3, 99] = 1.0

    result = greedy_verify_payload_from_compact_logits(
        payload=payload,
        compact_logits=compact_logits,
    )

    assert result.accepted_node_indices == (0, 1, 2, 3)
    assert result.accepted_token_ids == (11, 21, 31)
    assert result.bonus_token_id == 99
    assert result.output_token_ids == (11, 21, 31, 99)


def test_greedy_verify_payload_from_top_tokens_full_accept() -> None:
    result = greedy_verify_payload_from_compact_top_tokens(
        payload=_chain_payload(),
        compact_top_tokens=torch.tensor([11, 21, 31, 99], dtype=torch.int64),
    )

    assert result.accepted_node_indices == (0, 1, 2, 3)
    assert result.accepted_token_ids == (11, 21, 31)
    assert result.bonus_token_id == 99
    assert result.output_token_ids == (11, 21, 31, 99)


def test_greedy_verify_payload_accepts_sibling_branch() -> None:
    payload = build_ddtree_payloads_from_logits(
        logits=_branch_logits(),
        batch_size=1,
        num_speculative_tokens=3,
        budget=5,
        top_k=2,
        chain_seed=True,
    )[0]
    tree = tree_from_payload(payload)
    sibling_node = tree.child_by_token(0)[12]

    compact_logits = torch.full((payload.num_tree_nodes + 1, VOCAB), -100.0)
    compact_logits[0, 12] = 1.0
    compact_logits[sibling_node, 99] = 1.0

    result = greedy_verify_payload_from_compact_logits(
        payload=payload,
        compact_logits=compact_logits,
    )

    assert result.accepted_node_indices == (0, sibling_node)
    assert result.accepted_token_ids == (12,)
    assert result.bonus_token_id == 99
    assert result.output_token_ids == (12, 99)


def test_make_attention_verifier_inputs_hides_siblings() -> None:
    payload = build_ddtree_payloads_from_logits(
        logits=_branch_logits(),
        batch_size=1,
        num_speculative_tokens=3,
        budget=5,
        top_k=2,
        chain_seed=True,
    )[0]
    prompt_token_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int64)

    inputs = make_attention_verifier_inputs(
        prompt_token_ids=prompt_token_ids,
        payload=payload,
        mask_dtype=torch.float32,
    )
    tree = tree_from_payload(payload)
    node_11 = tree.child_by_token(0)[11]
    node_12 = tree.child_by_token(0)[12]
    node_21 = tree.child_by_token(node_11)[21]
    prompt_len = int(prompt_token_ids.numel())
    row_child = prompt_len + node_21 - 1
    col_sibling = prompt_len + node_12 - 1

    assert inputs.input_ids.tolist() == [1, 2, 3, 4] + list(payload.tree_token_ids)
    assert inputs.position_ids.shape == inputs.input_ids.shape
    assert inputs.compact_logits_indices.tolist()[0] == 3
    assert inputs.attention_mask.shape == (
        1,
        1,
        prompt_len + payload.num_tree_nodes,
        prompt_len + payload.num_tree_nodes,
    )
    assert inputs.attention_mask[0, 0, row_child, col_sibling].item() < 0


def _make_tree():
    # Equal-scoring siblings at every depth, best_first: the tie-break by
    # insertion order puts the sibling before the child, so the root has two
    # children and node 1 has a child. Used for sibling-visibility tests.
    return build_ddtree(
        [
            [(11, -0.1), (12, -0.2)],
            [(21, -0.1), (22, -0.2)],
            [(31, -0.1), (32, -0.2)],
        ],
        budget=5,
        top_k=2,
    )


def _chain_tree():
    # A pure chain: node i is node i-1's only child. Used where the assertion is
    # about compact-row indexing, which is easiest to state on a chain.
    return build_ddtree(
        [
            [(11, -0.1), (12, -0.2)],
            [(21, -0.1), (22, -0.2)],
            [(31, -0.1), (32, -0.2)],
        ],
        budget=3,
        top_k=1,
        chain_seed=True,
    )


def test_single_request_metadata_indices() -> None:
    tree = _chain_tree()
    metadata = DDTreeVerifierMetadata.from_tree(prompt_len=7, tree=tree)

    assert metadata.tree_token_ids[:3] == (11, 21, 31)
    assert metadata.parent_indices[:3] == (-1, 0, 1)
    assert metadata.compact_logits_indices[0] == 6
    assert metadata.compact_logits_indices[1] == 7
    assert metadata.node_compact_indices == tuple(
        range(1, tree.non_root_nodes[-1].index + 1)
    )
    assert metadata.edge_parent_compact_indices[0] == 0
    assert metadata.edge_parent_compact_indices[1] == 1
    assert metadata.tree_position_ids[:3] == (7, 8, 9)


def test_attention_mask_hides_siblings() -> None:
    tree = _make_tree()
    prompt_len = 5
    mask = make_prefill_tree_attention_mask(
        prompt_len=prompt_len,
        tree=tree,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )[0, 0]

    node_11 = tree.child_by_token(0)[11]
    node_12 = tree.child_by_token(0)[12]
    node_21 = tree.child_by_token(node_11)[21]
    row_child = prompt_len + node_21 - 1
    col_parent = prompt_len + node_11 - 1
    col_sibling = prompt_len + node_12 - 1

    assert mask[row_child, :prompt_len].eq(0).all()
    assert mask[row_child, col_parent].item() == 0
    assert mask[row_child, col_sibling].item() < 0


def test_batched_metadata_offsets() -> None:
    left = _chain_tree()
    right = build_ddtree(
        [
            [(41, -0.1), (42, -0.2)],
            [(51, -0.1), (52, -0.2)],
            [(61, -0.1), (62, -0.2)],
        ],
        budget=3,
        top_k=1,
        chain_seed=True,
    )

    batch = make_batched_metadata(
        prompt_lens=[5, 8],
        trees=[left, right],
        device=torch.device("cpu"),
    )

    left_nodes = len(left.non_root_nodes)
    assert batch.cu_num_tree_nodes.tolist() == [left_nodes, left_nodes + 3]
    right_parent_indices = batch.parent_indices[left_nodes:].tolist()
    # Right's root children keep -1; its deeper parents are shifted by the
    # left tree's node count.
    assert right_parent_indices[0] == -1
    assert right_parent_indices[1] == left_nodes
    assert batch.tree_token_ids[:3].tolist() == [11, 21, 31]


def test_greedy_sample_from_compact_logits() -> None:
    tree = _make_tree()
    node_11 = tree.child_by_token(0)[11]
    node_21 = tree.child_by_token(node_11)[21]
    logits = torch.full((len(tree.non_root_nodes) + 1, VOCAB), -1000.0)
    logits[0, 11] = 1.0
    logits[node_11, 21] = 1.0
    logits[node_21, 99] = 1.0

    walk = greedy_sample_from_compact_logits(tree=tree, compact_logits=logits)

    assert walk.accepted_token_ids == (11, 21)
    assert walk.bonus_token_id == 99
    assert walk.output_token_ids == (11, 21, 99)


def test_greedy_sample_from_compact_top_tokens() -> None:
    tree = _make_tree()
    node_11 = tree.child_by_token(0)[11]
    node_21 = tree.child_by_token(node_11)[21]
    top_tokens = torch.zeros(len(tree.non_root_nodes) + 1, dtype=torch.int64)
    top_tokens[0] = 11
    top_tokens[node_11] = 21
    top_tokens[node_21] = 99

    walk = greedy_sample_from_compact_top_tokens(
        tree=tree,
        compact_top_tokens=top_tokens,
    )

    assert walk.accepted_token_ids == (11, 21)
    assert walk.bonus_token_id == 99
    assert walk.output_token_ids == (11, 21, 99)


def _parent_payload() -> DDTreeDraftPayload:
    return DDTreeDraftPayload(
        tree_token_ids=(11, 21, 22, 31),
        parent_indices=(-1, 0, 0, 2),
        node_depths=(1, 2, 2, 3),
        node_scores=(0.0, -0.1, -0.2, -0.3),
        top1_chain_token_ids=(11, 21, 31),
        flat_draft_token_ids=(11, 21, 31),
        budget=4,
        top_k=2,
        chain_seed=True,
    )


def test_full_parent_ids_from_payload_adds_synthetic_root() -> None:
    assert full_parent_ids_from_payload(_parent_payload()) == (
        ROOT_PARENT,
        ROOT_PARENT,
        1,
        1,
        3,
    )


def test_build_padded_parent_ids_aligns_to_request_ids() -> None:
    metadata = build_padded_parent_ids(
        ["req-a", "req-b"],
        {"req-b": _parent_payload()},
        device="cpu",
        pad_to=6,
    )

    assert metadata is not None
    assert metadata.request_ids == ("req-a", "req-b")
    assert metadata.num_tree_tokens_cpu.tolist() == [0, 4]
    assert metadata.parent_ids.shape == (2, 6)
    assert metadata.parent_ids[0].tolist() == [0, 0, 0, 0, 0, 0]
    assert metadata.parent_ids[1].tolist() == [-1, -1, 1, 1, 3, 0]


def test_build_padded_parent_ids_returns_none_without_payloads() -> None:
    assert build_padded_parent_ids(["req-a"], None, device="cpu") is None
    assert build_padded_parent_ids(["req-a"], {}, device="cpu") is None


def test_build_padded_parent_ids_rejects_too_small_pad_to() -> None:
    with pytest.raises(ValueError, match="pad_to"):
        build_padded_parent_ids(
            ["req-a"],
            {"req-a": _parent_payload()},
            device="cpu",
            pad_to=3,
        )


def test_build_padded_parent_ids_honors_device_and_dtype() -> None:
    metadata = build_padded_parent_ids(
        ["req-a"],
        {"req-a": _parent_payload()},
        device="cpu",
        dtype=torch.int64,
    )

    assert metadata is not None
    assert metadata.parent_ids.dtype == torch.int64
    assert metadata.num_tree_tokens_cpu.dtype == torch.int32
