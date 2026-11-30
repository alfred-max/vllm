# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accepted-path compaction for DDTree.

Tree verification writes KV for every node, but only the accepted path may
survive into the next step. The committed sequence is
``prefix + accepted tokens + bonus token``, which occupies dense positions, while
the verifier wrote them into scattered tree slots (nodes are placed at
depth-based positions, siblings share a position, and rejected branches hold
garbage).

Compaction is therefore a list of ``(source_slot, destination_slot)`` copies.
This module computes the index arithmetic; the caller supplies physical slots,
because only the block table knows them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.spec_decode.ddtree.tree_rows import DDTreeRowPlan

if TYPE_CHECKING:
    from vllm.v1.spec_decode.ddtree.payload import DDTreeDraftPayload

# ``slot_for_position(request, position) -> int``.
SlotForPosition = Callable[[int, int], int]


@dataclass(frozen=True)
class DDTreeAcceptance:
    """What the verifier accepted, per request, in payload coordinates.

    ``accepted_node_indices[r]`` lists node indices of ``payloads[r]`` in path
    order, root child first. An empty tuple means only the bonus token is kept.
    """

    accepted_node_indices: tuple[tuple[int, ...], ...]

    def accepted_tokens(
        self, payloads: Sequence[DDTreeDraftPayload | None]
    ) -> tuple[tuple[int, ...], ...]:
        """The accepted draft token ids per request."""
        if len(payloads) != len(self.accepted_node_indices):
            raise ValueError("acceptance must match payloads length")
        tokens: list[tuple[int, ...]] = []
        for payload, nodes in zip(
            payloads, self.accepted_node_indices, strict=True
        ):
            if payload is None:
                if nodes:
                    raise ValueError("accepted nodes given for a request with no tree")
                tokens.append(())
                continue
            tokens.append(tuple(payload.tree_token_ids[node] for node in nodes))
        return tuple(tokens)


def validate_accepted_path(
    payload: DDTreeDraftPayload, accepted_node_indices: Sequence[int]
) -> None:
    """Check that ``accepted_node_indices`` is a real path through ``payload``.

    A verifier walk can only accept a contiguous downward path, so a set that
    skips a level or jumps branches means the walk and the payload disagree.
    Failing here is much cheaper than copying KV for a path that cannot exist.

    Raises:
        ValueError: If an index is out of range, repeated, or not the child of
            the previous accepted node.
    """

    expected_parent = -1
    seen: set[int] = set()
    for node in accepted_node_indices:
        if node < 0 or node >= payload.num_tree_nodes:
            raise ValueError(f"accepted node {node} out of range")
        if node in seen:
            raise ValueError(f"accepted node {node} repeated")
        if payload.parent_indices[node] != expected_parent:
            raise ValueError(
                f"accepted node {node} has parent "
                f"{payload.parent_indices[node]}, expected {expected_parent}"
            )
        seen.add(node)
        expected_parent = node


def compaction_pairs(
    *,
    plan: DDTreeRowPlan,
    acceptance: DDTreeAcceptance,
    payloads: Sequence[DDTreeDraftPayload | None],
    row_slots: Sequence[int],
    slot_for_position: SlotForPosition,
) -> tuple[tuple[int, int], ...]:
    """Compute the KV copies that commit the accepted paths.

    For every accepted node, the KV the verifier wrote at its tree row is copied
    to the slot of its committed position. Committed positions are dense:
    ``anchor_position + depth`` with increasing depth along the path.

    Args:
        plan: The row plan the verifier ran with.
        acceptance: Accepted node indices per request.
        payloads: The payloads the plan was built from, for path validation.
        row_slots: Global row -> KV slot the verifier wrote.
        slot_for_position: Resolves a committed position to its physical slot.

    Returns:
        ``(source_slot, destination_slot)`` pairs, path order within a request.

    Raises:
        ValueError: If the inputs disagree in length or an accepted path is not
            a path through its payload.
    """

    if len(payloads) != len(acceptance.accepted_node_indices):
        raise ValueError("acceptance must match payloads length")
    if len(row_slots) != plan.num_rows:
        raise ValueError(
            f"row_slots must have {plan.num_rows} entries, got {len(row_slots)}"
        )

    pairs: list[tuple[int, int]] = []
    for request, (payload, nodes) in enumerate(
        zip(payloads, acceptance.accepted_node_indices, strict=True)
    ):
        if not nodes:
            continue
        if payload is None:
            raise ValueError("accepted nodes given for a request with no tree")
        validate_accepted_path(payload, nodes)
        anchor_position = plan.positions[plan.anchor_row(request)]
        max_depth = plan.max_depth()
        for node in nodes:
            depth = payload.node_depths[node]
            if depth > max_depth:
                raise ValueError(f"node {node} depth {depth} exceeds the plan")
            row = plan.tree_row(request, node)
            pairs.append(
                (
                    int(row_slots[row]),
                    int(slot_for_position(request, anchor_position + depth)),
                )
            )
    return tuple(pairs)


def num_accepted_tokens(
    acceptance: DDTreeAcceptance,
    *,
    include_bonus: bool = True,
) -> tuple[int, ...]:
    """Tokens each request commits this step.

    The bonus token always follows the accepted path, so the default count is
    ``len(path) + 1``. For a flat chain this reproduces the usual
    "accepted drafts plus one sampled token".
    """

    bonus = 1 if include_bonus else 0
    return tuple(len(nodes) + bonus for nodes in acceptance.accepted_node_indices)


def accepted_rows(
    plan: DDTreeRowPlan,
    acceptance: DDTreeAcceptance,
    request: int,
) -> tuple[int, ...]:
    """Global rows holding ``request``'s accepted nodes, in path order."""

    nodes = acceptance.accepted_node_indices[request]
    return tuple(plan.tree_row(request, node) for node in nodes)
