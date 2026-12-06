# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drafter context alignment for a branched accept.

The block drafter (`prepare_dflash_inputs`) treats the first ``num_ctx -
num_rejected`` rows of a request's target rows as its *context*: it projects those
rows' hidden states into its own K/V cache at the slot of each row's RoPE position,
and it anchors its ``[bonus, MASK, ...]`` query block one position past the last of
them. That is correct when acceptance is a prefix, which it is for chain
verification.

A branched accept is not a prefix: the committed nodes can be rows 2 and 4 of the
request while rows 1 and 3 were rejected. The drafter would then keep the rejected
rows as context and anchor at the wrong position, which costs acceptance on later
steps (the target still verifies its own tree, so it never costs correctness).

This module computes the permutation that fixes it without touching the kernel: put
the accepted rows first, in path order, so the prefix the drafter reads *is* the
committed path. Permuting the row axis of the positions and hidden-state buffers is
enough; the kernel's prefix logic then does the right thing, and no tensor shape
changes (see `pad_permutation`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PathPermutation:
    """Row copies that put a request's committed path at the front of its rows.

    ``source[i]`` and ``destination[i]`` are absolute rows of the batch: the row
    axis of the positions and hidden-state buffers must be read from ``source`` and
    written to ``destination``, in this order, as one gather followed by one
    scatter. Both are padded to a fixed length so a captured graph sees one shape.
    """

    source: tuple[int, ...]
    destination: tuple[int, ...]
    # Rows that actually move; the rest of the tuple is padding (source == dest).
    moved: int


def path_permutation(
    *,
    anchor_rows: Sequence[int],
    accepted_node_indices: Sequence[Sequence[int]],
    tree_nodes: Sequence[int],
    max_slots: int,
) -> PathPermutation:
    """Build the permutation for a whole batch.

    Args:
        anchor_rows: Absolute row of each request's anchor, in request order.
        accepted_node_indices: Accepted payload node indices per request, path
            order. A request without a tree passes an empty sequence and is left
            alone.
        tree_nodes: Payload node count per request, used only to bound the rows
            this function may emit.
        max_slots: Fixed width, i.e. ``1 + max tree nodes``, so the emitted index
            tuples keep one shape across steps.

    Returns:
        The permutation, padded to ``max_slots`` entries per request.

    Raises:
        ValueError: If the inputs disagree in length, or an accepted index is not a
            node of its tree, or the padding cannot hold the path.
    """

    if not (
        len(anchor_rows) == len(accepted_node_indices) == len(tree_nodes)
    ):
        raise ValueError(
            "anchor_rows, accepted_node_indices and tree_nodes must have the "
            "same length"
        )
    if max_slots < 1:
        raise ValueError("max_slots must be at least 1 (the anchor row)")

    source: list[int] = []
    destination: list[int] = []
    moved = 0
    for anchor_row, accepted, nodes in zip(
        anchor_rows, accepted_node_indices, tree_nodes, strict=True
    ):
        anchor_row = int(anchor_row)
        if len(accepted) + 1 > max_slots:
            raise ValueError(
                f"request at row {anchor_row} accepts {len(accepted)} node(s), "
                f"which does not fit max_slots={max_slots}"
            )
        rows = [anchor_row]
        for node in accepted:
            node = int(node)
            if node < 0 or node >= nodes:
                raise ValueError(
                    f"request at row {anchor_row} accepted node {node}, but its "
                    f"tree has {nodes} node(s)"
                )
            rows.append(anchor_row + 1 + node)
        # The anchor stays put even when nothing was accepted.
        for offset, row in enumerate(rows):
            source.append(row)
            destination.append(anchor_row + offset)
            if row != anchor_row + offset:
                moved += 1
        for _ in range(len(rows), max_slots):
            # Padding: copy the anchor row onto itself, which moves nothing and
            # keeps every index in range for a graph replay.
            source.append(anchor_row)
            destination.append(anchor_row)
    return PathPermutation(
        source=tuple(source), destination=tuple(destination), moved=moved
    )
