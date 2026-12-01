# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DDTree verifier row planning and accepted-path compaction.

These are pure index tests: no model, no GPU, no torch tensors.
"""

import pytest

from vllm.v1.spec_decode.ddtree.compact import (
    DDTreeAcceptance,
    accepted_rows,
    compaction_pairs,
    num_accepted_tokens,
    validate_accepted_path,
)
from vllm.v1.spec_decode.ddtree.payload import DDTreeDraftPayload
from vllm.v1.spec_decode.ddtree.tree_rows import (
    NOT_A_TREE_NODE,
    PREFIX_PARENT_ROW,
    ancestor_rows,
    plan_parent_rows,
    plan_tree_rows,
    visibility_pairs,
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
        chain_seed=True,
    )


def _chain_payload() -> DDTreeDraftPayload:
    return _payload((11, 21, 31), (-1, 0, 1), (1, 2, 3))


def _branched_payload() -> DDTreeDraftPayload:
    # root children 11 and 12; 21 is a child of 11.
    return _payload((11, 12, 21), (-1, -1, 0), (1, 1, 2))


def test_chain_layout_is_linear() -> None:
    plan = plan_tree_rows(
        payloads=[_chain_payload()],
        anchor_token_ids=[100],
        anchor_positions=[5],
    )

    assert plan.num_rows == 4
    assert plan.token_ids == (100, 11, 21, 31)
    assert plan.positions == (5, 6, 7, 8)
    assert plan.parent_rows == (PREFIX_PARENT_ROW, 0, 1, 2)
    assert plan.depths == (0, 1, 2, 3)
    assert plan.compact_index == (NOT_A_TREE_NODE, 0, 1, 2)
    assert plan.anchor_row(0) == 0
    assert plan.tree_row(0, 2) == 3
    assert plan.num_tree_nodes(0) == 3


def test_branched_siblings_share_a_position() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload()],
        anchor_token_ids=[100],
        anchor_positions=[5],
    )

    assert plan.token_ids == (100, 11, 12, 21)
    # Siblings 11 and 12 both sit one past the anchor.
    assert plan.positions[1] == plan.positions[2] == 6
    assert plan.positions[3] == 7
    # 21's parent is 11's row, not the anchor and not its sibling.
    assert plan.parent_rows[3] == 1
    assert plan.parent_rows[1] == plan.parent_rows[2] == 0


def test_plan_parent_rows_for_branched_tree() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload()],
        anchor_token_ids=[100],
        anchor_positions=[10],
    )

    slots, counts = plan_parent_rows(plan)

    # Slot 0 is the anchor (-1: prefix only). Nodes 11 and 12 are root children,
    # so their parent is the anchor (slot 0). Node 21's parent is node 11 (slot 1).
    assert slots == ((-1, 0, 0, 1),)
    assert counts == (3,)


def test_plan_parent_rows_for_flat_tree_is_a_chain() -> None:
    plan = plan_tree_rows(
        payloads=[_chain_payload()],
        anchor_token_ids=[100],
        anchor_positions=[10],
    )

    slots, counts = plan_parent_rows(plan)

    assert slots == ((-1, 0, 1, 2),)
    assert counts == (3,)


def test_plan_parent_rows_pads_a_mixed_batch() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload(), None],
        anchor_token_ids=[100, 200],
        anchor_positions=[10, 50],
        chain_token_ids=[None, (41, 42)],
    )

    slots, counts = plan_parent_rows(plan)

    # A request with no payload reports 0 tree nodes, so the mask leaves its
    # causal rows alone; its row is padded to the batch width.
    assert counts == (3, 0)
    assert len(slots[0]) == len(slots[1]) == 4
    assert slots[1][3] == PREFIX_PARENT_ROW


def test_plan_parent_rows_without_a_tree() -> None:
    plan = plan_tree_rows(
        payloads=[None],
        anchor_token_ids=[7],
        anchor_positions=[0],
    )

    slots, counts = plan_parent_rows(plan)

    assert slots == ((-1,),)
    assert counts == (0,)


def test_visibility_excludes_siblings() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload()],
        anchor_token_ids=[100],
        anchor_positions=[5],
    )

    assert ancestor_rows(plan, 3) == (0, 1)
    pairs = set(visibility_pairs(plan))
    assert (3, 1) in pairs
    assert (3, 0) in pairs
    assert (3, 3) in pairs
    # 12 is 21's uncle: never visible.
    assert (3, 2) not in pairs
    # Nor does a row see itself twice.
    assert sum(1 for pair in visibility_pairs(plan) if pair == (3, 3)) == 1


def test_mixed_batch_keeps_requests_contiguous() -> None:
    plan = plan_tree_rows(
        payloads=[_chain_payload(), None, None],
        anchor_token_ids=[100, 200, 300],
        anchor_positions=[5, 40, 90],
        chain_token_ids=[None, (41, 42), ()],  # type: ignore[list-item]
    )

    assert plan.num_rows_per_request == (4, 3, 1)
    assert plan.request_rows(0) == range(0, 4)
    assert plan.request_rows(1) == range(4, 7)
    assert plan.request_rows(2) == range(7, 8)
    assert plan.token_ids == (100, 11, 21, 31, 200, 41, 42, 300)
    assert plan.positions == (5, 6, 7, 8, 40, 41, 42, 90)
    assert plan.parent_rows[5] == 4
    assert plan.parent_rows[6] == 5
    assert all(
        plan.compact_index[row] == NOT_A_TREE_NODE for row in (4, 5, 6, 7)
    )


def test_plan_rejects_inconsistent_payload() -> None:
    broken = DDTreeDraftPayload(
        tree_token_ids=(11, 21),
        parent_indices=(-1,),
        node_depths=(1, 2),
        node_scores=(-0.1, -0.2),
        top1_chain_token_ids=(11, 21),
        flat_draft_token_ids=(11, 21),
        budget=2,
        top_k=1,
        chain_seed=True,
    )
    with pytest.raises(ValueError, match="length mismatch"):
        plan_tree_rows(
            payloads=[broken],
            anchor_token_ids=[100],
            anchor_positions=[5],
        )


def test_plan_rejects_forward_parent_reference() -> None:
    broken = _payload((11, 21), (1, -1), (1, 2))
    with pytest.raises(ValueError, match="earlier node"):
        plan_tree_rows(
            payloads=[broken],
            anchor_token_ids=[100],
            anchor_positions=[5],
        )


def test_validate_accepted_path_accepts_a_real_path() -> None:
    payload = _branched_payload()

    validate_accepted_path(payload, (0, 2))
    validate_accepted_path(payload, ())
    validate_accepted_path(payload, (1,))


def test_validate_accepted_path_rejects_non_paths() -> None:
    payload = _branched_payload()

    # 2's parent is 0, so accepting 2 without 0 is not a downward path.
    with pytest.raises(ValueError, match="expected -1"):
        validate_accepted_path(payload, (2,))
    # 1 and 2 are cousins, not a parent/child pair.
    with pytest.raises(ValueError, match="expected 1"):
        validate_accepted_path(payload, (1, 2))
    with pytest.raises(ValueError, match="out of range"):
        validate_accepted_path(payload, (3,))
    with pytest.raises(ValueError, match="repeated"):
        validate_accepted_path(payload, (0, 0))


def test_compaction_pairs_follow_committed_positions() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload()],
        anchor_token_ids=[100],
        anchor_positions=[5],
    )
    # The verifier wrote rows into dummy tree slots 900..903.
    row_slots = [900, 901, 902, 903]

    pairs = compaction_pairs(
        plan=plan,
        acceptance=DDTreeAcceptance(accepted_node_indices=((0, 2),)),
        payloads=[_branched_payload()],
        row_slots=row_slots,
        slot_for_position=lambda request, position: request * 1000 + position,
    )

    # Node 0 is at depth 1 -> committed position 6; node 2 at depth 2 -> 7.
    assert pairs == ((901, 6), (903, 7))


def test_compaction_pairs_empty_when_nothing_accepted() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload()],
        anchor_token_ids=[100],
        anchor_positions=[5],
    )

    pairs = compaction_pairs(
        plan=plan,
        acceptance=DDTreeAcceptance(accepted_node_indices=((),)),
        payloads=[_branched_payload()],
        row_slots=[900, 901, 902, 903],
        slot_for_position=lambda request, position: position,
    )

    assert pairs == ()


def test_compaction_rejects_mismatched_row_slots() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload()],
        anchor_token_ids=[100],
        anchor_positions=[5],
    )

    with pytest.raises(ValueError, match="row_slots"):
        compaction_pairs(
            plan=plan,
            acceptance=DDTreeAcceptance(accepted_node_indices=((0,),)),
            payloads=[_branched_payload()],
            row_slots=[900, 901],
            slot_for_position=lambda request, position: position,
        )


def test_num_accepted_tokens_counts_the_bonus() -> None:
    acceptance = DDTreeAcceptance(accepted_node_indices=((0, 2), (), (1,)))

    assert num_accepted_tokens(acceptance) == (3, 1, 2)
    assert num_accepted_tokens(acceptance, include_bonus=False) == (2, 0, 1)


def test_accepted_rows_and_tokens() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload(), _chain_payload()],
        anchor_token_ids=[100, 200],
        anchor_positions=[5, 40],
    )
    acceptance = DDTreeAcceptance(accepted_node_indices=((0, 2), (0,)))

    assert accepted_rows(plan, acceptance, 0) == (1, 3)
    assert accepted_rows(plan, acceptance, 1) == (5,)
    assert acceptance.accepted_tokens(
        [_branched_payload(), _chain_payload()]
    ) == ((11, 21), (11,))
