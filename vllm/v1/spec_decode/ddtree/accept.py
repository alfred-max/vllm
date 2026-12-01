# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy tree acceptance.

Given the target model's argmax token at every verifier row, decide which draft
nodes survive. This is the tree counterpart of prefix matching: instead of "how
long is the matching prefix", the answer is "which path through the tree does the
target agree with".

The reference walk here is pure Python and is the specification. The vectorized
version below is the same algorithm expressed in tensor ops, for a batched GPU
step where a Python loop per request would be far too slow.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.v1.spec_decode.ddtree.compact import DDTreeAcceptance, validate_accepted_path

if TYPE_CHECKING:
    from vllm.v1.spec_decode.ddtree.payload import DDTreeDraftPayload


@dataclass(frozen=True)
class DDTreeWalkResult:
    """One request's accepted path."""

    accepted_node_indices: tuple[int, ...]
    accepted_token_ids: tuple[int, ...]
    bonus_token_id: int


def greedy_accept(
    payload: DDTreeDraftPayload,
    row_top1: Sequence[int],
    *,
    anchor_row: int = 0,
) -> DDTreeWalkResult:
    """Walk a payload against the target's per-row argmax tokens.

    Row ``anchor_row`` holds the last committed token; row ``anchor_row + 1 + i``
    holds payload node ``i``. A node is accepted when the target's argmax at its
    parent's row equals its own token, so the walk follows one path and stops as
    soon as the target proposes a token no child carries. That token becomes the
    bonus.

    Args:
        payload: The draft tree.
        row_top1: Target argmax token per verifier row.
        anchor_row: Index of the request's anchor row in ``row_top1``.

    Returns:
        The accepted path and the bonus token.

    Raises:
        ValueError: If ``row_top1`` is too short for the tree.
    """

    needed = anchor_row + 1 + payload.num_tree_nodes
    if len(row_top1) < needed:
        raise ValueError(
            f"row_top1 has {len(row_top1)} row(s), tree needs {needed}"
        )

    # (parent row, token) -> child row. Candidates within a depth are distinct,
    # so a parent never has two children with the same token.
    child_of: dict[tuple[int, int], int] = {}
    for node in range(payload.num_tree_nodes):
        row = anchor_row + 1 + node
        parent = payload.parent_indices[node]
        parent_row = anchor_row if parent < 0 else anchor_row + 1 + parent
        key = (parent_row, payload.tree_token_ids[node])
        if key in child_of:
            raise ValueError(f"duplicate child edge at node {node}")
        child_of[key] = row

    accepted: list[int] = []
    cursor = anchor_row
    while True:
        suggested = int(row_top1[cursor])
        row = child_of.get((cursor, suggested))
        if row is None:
            bonus = suggested
            break
        accepted.append(row - anchor_row - 1)
        cursor = row

    validate_accepted_path(payload, accepted)
    return DDTreeWalkResult(
        accepted_node_indices=tuple(accepted),
        accepted_token_ids=tuple(payload.tree_token_ids[node] for node in accepted),
        bonus_token_id=bonus,
    )


def greedy_accept_batch(
    payloads: Sequence[DDTreeDraftPayload | None],
    row_top1: Sequence[int],
    *,
    anchor_rows: Sequence[int],
) -> tuple[DDTreeAcceptance, tuple[int, ...]]:
    """Per-request greedy acceptance for a mixed batch.

    A request without a payload keeps its flat chain: the walk degenerates to
    prefix matching, because a chain is a tree of one child per depth.

    Returns:
        The acceptance (for `ddtree.compact.compaction_pairs`) and the bonus
        token per request.
    """
    if len(payloads) != len(anchor_rows):
        raise ValueError("payloads and anchor_rows must have the same length")

    accepted: list[tuple[int, ...]] = []
    bonuses: list[int] = []
    for payload, anchor_row in zip(payloads, anchor_rows, strict=True):
        if payload is None:
            accepted.append(())
            bonuses.append(int(row_top1[anchor_row]))
            continue
        result = greedy_accept(payload, row_top1, anchor_row=anchor_row)
        accepted.append(result.accepted_node_indices)
        bonuses.append(result.bonus_token_id)
    return DDTreeAcceptance(accepted_node_indices=tuple(accepted)), tuple(bonuses)


def accepted_depth(
    parent_ids: torch.Tensor,
    match: torch.Tensor,
) -> torch.Tensor:
    """Vectorized accepted depth per request.

    `match[r, slot]` is whether the target's argmax at slot's parent row equals
    slot's own token. A node is on the accepted path only if every ancestor also
    matches, which this propagates from the anchor outward in a fixed number of
    steps (the parent table's width), so it is graph-safe.

    Args:
        parent_ids: `[num_reqs, max_slots]`, slot 0 is the anchor, `-1` means the
            parent is the committed prefix.
        match: `[num_reqs, max_slots]` bool, slot 0 ignored.

    Returns:
        `[num_reqs]` int32: how many tree nodes the accepted path holds.

    Note:
        Must agree with `greedy_accept`; that is what a batched step has to
        preserve, and `greedy_accept` is the version under test.
    """

    if parent_ids.shape != match.shape:
        raise ValueError("parent_ids and match must have the same shape")

    alive = match
    # The anchor row is always on the path, so its ancestors are trivially met.
    alive[:, 0] = True
    parent_slot = parent_ids.clamp(min=0)
    for _ in range(parent_ids.shape[1]):
        parent_alive = torch.gather(alive, 1, parent_slot)
        # A parent slot of -1 reads the committed prefix, which always matches.
        parent_alive = torch.where(
            parent_ids < 0, torch.ones_like(parent_alive), parent_alive
        )
        alive = alive & parent_alive
    return alive[:, 1:].sum(dim=1).to(torch.int32)
