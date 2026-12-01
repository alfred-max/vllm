# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the one-step DDTree outcome (acceptance plus KV copies)."""

import pytest

from vllm.v1.spec_decode.ddtree.payload import DDTreeDraftPayload
from vllm.v1.spec_decode.ddtree.runtime import build_step_outcome


def _branched() -> DDTreeDraftPayload:
    # Rows: [anchor, 11, 12, 21]; 21 is a child of 11.
    return DDTreeDraftPayload(
        tree_token_ids=(11, 12, 21),
        parent_indices=(-1, -1, 0),
        node_depths=(1, 1, 2),
        node_scores=(-0.1, -0.2, -0.3),
        top1_chain_token_ids=(11, 21),
        flat_draft_token_ids=(11, 21),
        budget=3,
        top_k=2,
        chain_seed=False,
    )


def _slot_for_position(request: int, position: int) -> int:
    return request * 10000 + position


def test_accepts_a_two_node_path_and_commits_it() -> None:
    outcome = build_step_outcome(
        payloads=[_branched()],
        anchor_rows=[0],
        anchor_positions=[100],
        row_argmax=[11, 21, 0, 99],
        row_slots=[500, 501, 502, 503],
        slot_for_position=_slot_for_position,
        draft_widths=[4],
    )

    assert outcome.decided == (True,)
    assert outcome.accepted_token_ids == ((11, 21),)
    assert outcome.bonus_token_ids == (99,)
    assert outcome.num_sampled == (3,)
    assert outcome.num_rejected == (2,)
    # Node 0 is at depth 1 -> position 101; node 2 at depth 2 -> 102.
    assert outcome.kv_copies == ((501, 101), (503, 102))


def test_rejecting_at_the_root_keeps_only_the_bonus() -> None:
    outcome = build_step_outcome(
        payloads=[_branched()],
        anchor_rows=[0],
        anchor_positions=[100],
        row_argmax=[55, 0, 0, 0],
        row_slots=[500, 501, 502, 503],
        slot_for_position=_slot_for_position,
        draft_widths=[4],
    )

    assert outcome.accepted_token_ids == ((),)
    assert outcome.bonus_token_ids == (55,)
    assert outcome.num_sampled == (1,)
    assert outcome.num_rejected == (4,)
    assert outcome.kv_copies == ()


def test_a_request_without_a_tree_is_not_decided() -> None:
    outcome = build_step_outcome(
        payloads=[_branched(), None],
        anchor_rows=[0, 4],
        anchor_positions=[100, 200],
        row_argmax=[11, 21, 0, 99, 77],
        row_slots=[500, 501, 502, 503, 600],
        slot_for_position=_slot_for_position,
        draft_widths=[4, 4],
    )

    assert outcome.decided == (True, False)
    assert outcome.any_decided
    # The caller keeps the engine's own counts for the second request.
    assert outcome.num_sampled[1] == 0


def test_mixed_batch_copies_only_the_tree_request() -> None:
    outcome = build_step_outcome(
        payloads=[_branched(), None],
        anchor_rows=[0, 4],
        anchor_positions=[100, 200],
        row_argmax=[11, 21, 0, 99, 77],
        row_slots=[500, 501, 502, 503, 600],
        slot_for_position=_slot_for_position,
        draft_widths=[4, 4],
    )

    assert all(src < 600 for src, _ in outcome.kv_copies)


def test_rejects_mismatched_anchor_rows() -> None:
    with pytest.raises(ValueError, match="anchor_rows"):
        build_step_outcome(
            payloads=[_branched()],
            anchor_rows=[0, 1],
            anchor_positions=[100],
            row_argmax=[0, 0, 0, 0],
            row_slots=[0, 1, 2, 3],
            slot_for_position=_slot_for_position,
            draft_widths=[4],
        )


def test_rejects_an_anchor_row_out_of_range() -> None:
    with pytest.raises(ValueError, match="out of range"):
        build_step_outcome(
            payloads=[_branched()],
            anchor_rows=[9],
            anchor_positions=[100],
            row_argmax=[0, 0, 0, 0],
            row_slots=[0, 1, 2, 3],
            slot_for_position=_slot_for_position,
            draft_widths=[4],
        )
