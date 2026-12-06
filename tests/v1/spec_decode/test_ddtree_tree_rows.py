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
from vllm.v1.spec_decode.ddtree.drafter_context import path_permutation
from vllm.v1.spec_decode.ddtree.payload import DDTreeDraftPayload
from vllm.v1.spec_decode.ddtree.runtime import build_step_outcome
from vllm.v1.spec_decode.ddtree.tree_rows import (
    NOT_A_TREE_NODE,
    PREFIX_PARENT_ROW,
    ancestor_rows,
    plan_parent_rows,
    plan_tree_rows,
    plan_verify_step,
    plan_visible_bits,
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


def test_visible_bits_for_a_branched_tree() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload()],
        anchor_token_ids=[100],
        anchor_positions=[5],
    )

    # Slots: 0 anchor, 1 = 11, 2 = 12 (a root child), 3 = 21 (a child of 11).
    bits = plan_visible_bits(plan)

    assert bits == ((0b0001, 0b0011, 0b0101, 0b1011),)
    # Bit 2 is 12's slot and must not be set for 21's row: that is the sibling
    # leakage the causal mask would allow.
    assert bits[0][3] & (1 << 2) == 0
    assert bits[0][3] & (1 << 1) != 0


def test_visible_bits_match_ancestor_only_visibility() -> None:
    branched = plan_tree_rows(
        payloads=[_branched_payload()],
        anchor_token_ids=[100],
        anchor_positions=[5],
    )
    chain = plan_tree_rows(
        payloads=[_chain_payload()],
        anchor_token_ids=[100],
        anchor_positions=[5],
    )

    for plan in (branched, chain):
        (bits,) = plan_visible_bits(plan)
        anchor = plan.anchor_row(0)
        for row in plan.request_rows(0):
            slot = row - anchor
            readable = {0, slot}
            readable.update(ancestor - anchor for ancestor in ancestor_rows(plan, row))
            expected = 0
            for readable_slot in readable:
                expected |= 1 << readable_slot
            assert bits[slot] == expected


def test_visible_bits_pad_a_mixed_batch() -> None:
    plan = plan_tree_rows(
        payloads=[_branched_payload(), None],
        anchor_token_ids=[100, 200],
        anchor_positions=[5, 40],
        chain_token_ids=[None, (41, 42)],
    )

    bits = plan_visible_bits(plan)

    assert len(bits[0]) == len(bits[1]) == 4
    # A request without a tree is never read as a tree row (its count is 0), so
    # its padded table is unused.
    assert bits[1] == (0, 0, 0, 0)


def test_verify_step_exposes_visible_bits() -> None:
    step = _verify_step(
        ["r0"], {"r0": _branched_payload()}, [4], [[11, 12, 21]], [100]
    )

    assert step.visible_bits == ((0b0001, 0b0011, 0b0101, 0b1011),)
    assert len(step.visible_bits[0]) == len(step.parent_ids[0])


def test_a_prefill_chunk_does_not_widen_the_tree_tables() -> None:
    # A prefill chunk next to a tree request has hundreds of rows and no tree.
    # It must neither widen the mask tables nor hit the slot limit: its rows are
    # never read as tree rows.
    step = _verify_step(
        ["r0", "r1"],
        {"r0": _branched_payload()},
        [4, 100],
        [[11, 12, 21], []],
        [100, 0],
    )

    assert step.payloads[0] is not None
    assert step.payloads[1] is None
    assert step.anchor_rows == (0, 4)
    # One anchor slot plus three nodes.
    assert len(step.visible_bits[0]) == 4
    assert step.visible_bits[1] == (0, 0, 0, 0)
    assert len(step.parent_ids[0]) == len(step.parent_ids[1]) == 4
    assert step.num_tree_tokens == (3, 0)


def test_a_tree_at_the_mask_slot_limit_is_verified() -> None:
    nodes = 63
    tokens = tuple(range(1, nodes + 1))
    payload = _payload(
        tokens, (-1,) + tuple(range(nodes - 1)), tuple(range(1, nodes + 1))
    )

    step = _verify_step(["r0"], {"r0": payload}, [nodes + 1], [list(tokens)], [100])

    # 1 anchor slot + 63 nodes = exactly the 64 slots a 64-bit mask addresses.
    assert step.any_verified
    assert len(step.visible_bits[0]) == 64
    assert step.num_tree_tokens == (nodes,)


def test_a_tree_wider_than_the_mask_falls_back_to_chain() -> None:
    nodes = 64
    tokens = tuple(range(1, nodes + 1))
    payload = _payload(
        tokens, (-1,) + tuple(range(nodes - 1)), tuple(range(1, nodes + 1))
    )

    step = _verify_step(["r0"], {"r0": payload}, [nodes + 1], [list(tokens)], [100])

    # 65 slots do not fit the mask, so the request is verified as a chain instead
    # of raising: a wide tree is a configuration problem, not a fatal one.
    assert not step.any_verified
    assert step.num_tree_tokens == (0,)
    assert len(step.visible_bits[0]) == 1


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


def _verify_step(
    req_ids: list[str],
    payloads: dict[str, DDTreeDraftPayload],
    rows: list[int],
    drafts: list[list[int]],
    anchors: list[int],
):
    return plan_verify_step(
        req_ids=req_ids,
        payload_by_req_id=payloads,
        num_scheduled_tokens=rows,
        draft_tokens=drafts,
        anchor_positions=anchors,
    )


def test_verify_step_rewrites_a_branched_tree() -> None:
    # Rows: [anchor, 11, 12, 21]. 11 and 12 are root children, 21 is 11's child.
    step = _verify_step(
        ["r0"], {"r0": _branched_payload()}, [4], [[11, 12, 21]], [100]
    )

    assert step.any_verified
    assert step.branched
    assert step.anchor_rows == (0,)
    assert step.draft_widths == (3,)
    # Every node row needs its own token; the batch was scheduled with the
    # drafter's chain, which for a branches-first tree is the same token order
    # here but not necessarily a path.
    assert step.token_overrides == ((1, 11), (2, 12), (3, 21))
    # 12 sits one row after the position its depth calls for, and so does 21, so
    # both get -1. Deltas, not positions: the plan's anchor can be ahead of the
    # rows the batch actually computes, and only the offset is exact.
    assert step.position_overrides == ((2, -1), (3, -1))
    # Slot 0 is the anchor, root children read it, and 21 reads slot 1.
    assert step.parent_ids == ((-1, 0, 0, 1),)
    assert step.num_tree_tokens == (3,)


def test_position_deltas_do_not_depend_on_the_anchor_position() -> None:
    """The anchor is a scheduling estimate; the layout must not depend on it.

    A stale-by-k anchor used to shift every rewritten row's RoPE position by k,
    which produced plausible-but-wrong logits at exactly the rows a branched tree
    moves.
    """

    payloads = {"r0": _branched_payload()}
    early = _verify_step(["r0"], payloads, [4], [[11, 12, 21]], [7])
    late = _verify_step(["r0"], payloads, [4], [[11, 12, 21]], [100])

    assert early.position_overrides == late.position_overrides == ((2, -1), (3, -1))
    assert early.token_overrides == late.token_overrides


def test_a_tree_narrower_than_the_scheduled_rows_is_still_verified() -> None:
    """`ddtree_budget` may be smaller than the draft width.

    The tree used every scheduled row before, so a narrower budget silently fell
    back to chain verification. The rows a tree does not use keep their chain
    layout, are never part of an accepted path, and the mask leaves them causal.
    """

    # Three nodes in four draft rows: the fourth row is not part of the tree.
    step = _verify_step(
        ["r0"], {"r0": _branched_payload()}, [5], [[11, 12, 21, 31]], [100]
    )

    assert step.any_verified
    assert step.branched
    assert step.draft_widths == (4,)
    assert step.num_tree_tokens == (3,)
    assert step.parent_ids == ((-1, 0, 0, 1),)
    # Only the tree's own rows are rewritten; the fourth keeps whatever it had.
    assert [row for row, _ in step.token_overrides] == [1, 2, 3]
    assert [row for row, _ in step.position_overrides] == [2, 3]


def test_a_tree_wider_than_the_scheduled_rows_still_falls_back() -> None:
    step = _verify_step(
        ["r0"], {"r0": _branched_payload()}, [3], [[11, 12]], [100]
    )

    assert not step.any_verified
    assert step.branched is False


def test_verify_step_leaves_a_flat_tree_alone() -> None:
    step = _verify_step(["r0"], {"r0": _chain_payload()}, [4], [[11, 21, 31]], [100])

    assert step.any_verified
    assert not step.branched
    # A flat tree's rows already carry its tokens at its depth positions, so it
    # must not be rewritten: that is what keeps output identical to the chain.
    assert step.token_overrides == ()
    assert step.position_overrides == ()
    assert step.num_tree_tokens == (3,)


def test_verify_step_falls_back_when_the_tree_is_wider_than_the_rows() -> None:
    # The request carries four draft rows, the tree only three nodes.
    step = _verify_step(
        ["r0"], {"r0": _branched_payload()}, [5], [[11, 12, 21, 31]], [100]
    )

    assert not step.any_verified
    assert step.payloads == (None,)
    assert step.num_tree_tokens == (0,)
    assert step.token_overrides == ()


def test_verify_step_falls_back_when_the_drafts_changed() -> None:
    # The tree was built for a chain the row no longer carries.
    step = _verify_step(
        ["r0"], {"r0": _branched_payload()}, [4], [[11, 99, 98]], [100]
    )

    assert not step.any_verified
    assert step.payloads == (None,)


def test_verify_step_aligns_rows_in_a_mixed_batch() -> None:
    step = _verify_step(
        ["r0", "r1"],
        {"r0": _branched_payload()},
        [4, 3],
        [[11, 12, 21], [41, 42]],
        [100, 200],
    )

    assert step.payloads[0] is not None
    assert step.payloads[1] is None
    assert step.anchor_rows == (0, 4)
    assert step.num_tree_tokens == (3, 0)
    assert len(step.parent_ids[0]) == len(step.parent_ids[1]) == 4
    assert step.parent_ids[1][3] == PREFIX_PARENT_ROW
    # The chain request keeps its layout; only the tree request moves.
    assert all(row < 4 for row, _ in step.token_overrides)
    assert all(row < 4 for row, _ in step.position_overrides)


def test_verify_step_pads_a_row_that_is_not_a_speculative_tail() -> None:
    # A prefill chunk: many rows, four draft tokens. It cannot be a tree (a tree
    # must fill its rows) and its extra rows carry no draft, so they only need to
    # keep the plan row-aligned.
    step = _verify_step(["r0"], {}, [8], [[11, 12, 21, 31]], [100])

    assert not step.any_verified
    assert step.draft_widths == (7,)
    assert step.num_tree_tokens == (0,)
    assert step.token_overrides == ()


def test_flat_tree_outcome_matches_chain_verification() -> None:
    step = _verify_step(["r0"], {"r0": _chain_payload()}, [4], [[11, 21, 31]], [100])
    row_slots = [900, 901, 902, 903]

    outcome = build_step_outcome(
        payloads=step.payloads,
        anchor_rows=step.anchor_rows,
        anchor_positions=step.anchor_positions,
        row_argmax=[11, 21, 99, 0],
        row_slots=row_slots,
        slot_for_position=_slot_for_row_slot(step, row_slots),
        draft_widths=step.draft_widths,
    )

    # A chain accepts the matching prefix plus one bonus token, which is exactly
    # what the engine's own verification counts.
    assert outcome.decided == (True,)
    assert outcome.accepted_token_ids == ((11, 21),)
    assert outcome.bonus_token_ids == (99,)
    assert outcome.num_sampled == (3,)
    assert outcome.num_rejected == (1,)
    # Every accepted token is already at its committed position.
    assert outcome.kv_copies == ((901, 901), (902, 902))


def test_branched_outcome_moves_the_accepted_branch_into_place() -> None:
    step = _verify_step(
        ["r0"], {"r0": _branched_payload()}, [4], [[11, 12, 21]], [100]
    )
    row_slots = [900, 901, 902, 903]

    outcome = build_step_outcome(
        payloads=step.payloads,
        anchor_rows=step.anchor_rows,
        anchor_positions=step.anchor_positions,
        # The target picks 11 at the anchor, then 21 at 11's row: a branch that
        # row order does not describe.
        row_argmax=[11, 21, 0, 99],
        row_slots=row_slots,
        slot_for_position=_slot_for_row_slot(step, row_slots),
        draft_widths=step.draft_widths,
    )

    assert outcome.accepted_token_ids == ((11, 21),)
    assert outcome.bonus_token_ids == (99,)
    assert outcome.num_sampled == (3,)
    assert outcome.num_rejected == (1,)
    # 11 stays at slot 901 (position 101). 21 was written to row 3's slot 903
    # and commits at position 102, which is row 1's slot 901's position.
    assert outcome.kv_copies == ((901, 901), (903, 902))


def _slot_for_row_slot(step, row_slots: list[int]):
    """Resolve a committed position through the batch's own row slots.

    The runner does exactly this: position ``anchor + d`` is row offset ``d`` of
    the same request, so its slot is already known from the row's slot mapping.
    """

    def slot_for_position(request: int, position: int) -> int:
        offset = position - step.anchor_positions[request]
        assert 0 <= offset <= step.draft_widths[request]
        return row_slots[step.anchor_rows[request] + offset]

    return slot_for_position


def test_drafter_permutation_puts_the_accepted_path_first() -> None:
    """The drafter reads its context as a prefix, so a branch must be reordered.

    A chain accept already is a prefix and must produce an identity permutation:
    that is what keeps every non-tree step byte-for-byte unchanged.
    """

    chain = path_permutation(
        anchor_rows=[0],
        accepted_node_indices=[[0, 1, 2]],
        tree_nodes=[3],
        max_slots=4,
    )
    assert chain.source == chain.destination == (0, 1, 2, 3)
    assert chain.moved == 0

    # Rows 2 and 4 were accepted: they must land at offsets 1 and 2.
    branch = path_permutation(
        anchor_rows=[10],
        accepted_node_indices=[[1, 3]],
        tree_nodes=[4],
        max_slots=5,
    )
    assert branch.source == (10, 12, 14, 10, 10)
    assert branch.destination == (10, 11, 12, 10, 10)
    assert branch.moved == 2


def test_drafter_permutation_keeps_each_request_inside_its_own_rows() -> None:
    mixed = path_permutation(
        anchor_rows=[0, 6],
        accepted_node_indices=[[2], [0, 1]],
        tree_nodes=[3, 3],
        max_slots=4,
    )

    assert mixed.destination[:4] == (0, 1, 0, 0)
    assert mixed.destination[4:] == (6, 7, 8, 6)
    # Request 1 accepted node 2, i.e. row 3 past its own anchor.
    assert mixed.source[1] == 3


def test_drafter_permutation_rejects_a_path_outside_its_tree() -> None:
    with pytest.raises(ValueError, match="node 9"):
        path_permutation(
            anchor_rows=[0],
            accepted_node_indices=[[9]],
            tree_nodes=[3],
            max_slots=4,
        )
    with pytest.raises(ValueError, match="does not fit"):
        path_permutation(
            anchor_rows=[0],
            accepted_node_indices=[[0, 1, 2]],
            tree_nodes=[3],
            max_slots=2,
        )
