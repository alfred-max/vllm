# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for greedy tree acceptance."""

import pytest

from vllm.v1.spec_decode.ddtree.accept import (
    greedy_accept,
    greedy_accept_batch,
)
from vllm.v1.spec_decode.ddtree.payload import DDTreeDraftPayload
from vllm.v1.spec_decode.ddtree.verify import (
    greedy_verify_payload_from_target_tokens,
)


def _payload(
    tokens: tuple[int, ...],
    parents: tuple[int, ...],
    depths: tuple[int, ...],
) -> DDTreeDraftPayload:
    return DDTreeDraftPayload(
        tree_token_ids=tokens,
        parent_indices=parents,
        node_depths=depths,
        node_scores=tuple(-0.1 * (i + 1) for i in range(len(tokens))),
        top1_chain_token_ids=tokens,
        flat_draft_token_ids=tokens,
        budget=len(tokens),
        top_k=1,
        chain_seed=False,
    )


def _branched() -> DDTreeDraftPayload:
    # Rows: [anchor, 11, 12, 21]; 21 is a child of 11.
    return _payload((11, 12, 21), (-1, -1, 0), (1, 1, 2))


def _chain() -> DDTreeDraftPayload:
    return _payload((11, 21, 31), (-1, 0, 1), (1, 2, 3))


def test_chain_accepts_everything_then_bonus() -> None:
    result = greedy_accept(_chain(), [11, 21, 31, 99])

    assert result.accepted_token_ids == (11, 21, 31)
    assert result.bonus_token_id == 99


def test_branched_accepts_the_sibling_branch() -> None:
    # The target proposes 12 at the anchor row, so the walk takes that sibling
    # and stops: 12's row proposes 99, which no child carries.
    result = greedy_accept(_branched(), [12, 0, 99, 0])

    assert result.accepted_token_ids == (12,)
    assert result.bonus_token_id == 99


def test_branched_accepts_the_deep_branch() -> None:
    result = greedy_accept(_branched(), [11, 21, 0, 99])

    assert result.accepted_token_ids == (11, 21)
    assert result.bonus_token_id == 99


def test_rejecting_at_the_root_emits_the_target_token() -> None:
    result = greedy_accept(_branched(), [55, 0, 0, 0])

    assert result.accepted_token_ids == ()
    assert result.bonus_token_id == 55


def test_anchor_row_offset() -> None:
    result = greedy_accept(_chain(), [0, 0, 11, 21, 31, 99], anchor_row=2)

    assert result.accepted_token_ids == (11, 21, 31)
    assert result.bonus_token_id == 99


def test_batch_mixes_tree_and_chain_requests() -> None:
    acceptance, bonuses = greedy_accept_batch(
        [_branched(), None],
        [11, 21, 0, 99, 77],
        anchor_rows=[0, 4],
    )

    # 11 then 21 along the deep branch; the chain-less request keeps nothing.
    assert acceptance.accepted_node_indices == ((0, 2), ())
    assert bonuses == (99, 77)


def test_rejects_input_shorter_than_the_tree() -> None:
    with pytest.raises(ValueError, match="tree needs"):
        greedy_accept(_chain(), [11, 21])


@pytest.mark.parametrize(
    "tokens,parents,depths",
    [
        ((11, 12, 21), (-1, -1, 0), (1, 1, 2)),
        ((11, 21, 31), (-1, 0, 1), (1, 2, 3)),
        ((11, 12, 21, 22), (-1, -1, 0, 0), (1, 1, 2, 2)),
    ],
)
def test_agrees_with_ddtree_verify(
    tokens: tuple[int, ...],
    parents: tuple[int, ...],
    depths: tuple[int, ...],
) -> None:
    """Two independent walks must pick the same path and bonus.

    `ddtree.verify` counts the root as a node row, so its indices are ours + 1.
    """

    payload = _payload(tokens, parents, depths)
    for pick in range(7):
        target_tokens = [(pick * 13 + row * 7) % 100 for row in range(1 + len(tokens))]
        ours = greedy_accept(payload, target_tokens)
        theirs = greedy_verify_payload_from_target_tokens(
            payload=payload,
            target_tokens=target_tokens,
        )

        assert tuple(node + 1 for node in ours.accepted_node_indices) == (
            theirs.accepted_node_indices[1:]
        )
        assert ours.accepted_token_ids == theirs.accepted_token_ids
        assert ours.bonus_token_id == theirs.bonus_token_id
