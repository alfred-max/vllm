# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verifier row planning for DDTree.

A DDTree payload describes draft nodes in *verifier coordinates* (non-root nodes
only, ``-1`` meaning "the root"). The target forward, however, needs a flat list
of rows, each with one token, one RoPE position, and one parent row. This module
converts one into the other.

Row layout per request
----------------------
A request that verifies a tree occupies ``1 + num_tree_nodes`` rows:

* **row 0, the anchor row** carries the last committed token. Its logits verify
  the tokens of the root's children, exactly like the "bonus" row of flat
  speculative decoding.
* **row ``1 + i``** carries tree node ``i``'s token. Its logits verify that
  node's children.

So for a request, payload node ``i`` lives at row ``1 + i`` relative to its
anchor row. Positions are **depth based**: node ``i`` sits at
``anchor_position + node_depths[i]``, which makes siblings share a position and
is what lets an ancestor-only mask be sufficient.

A request without a payload still gets rows, laid out as a linear chain, so a
mixed batch needs no special case.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.spec_decode.ddtree.payload import DDTreeDraftPayload

# Parent of a row that reads only the committed prefix.
PREFIX_PARENT_ROW = -1
# Compact index marking a row that is not a tree node (the anchor, or a chain row).
NOT_A_TREE_NODE = -1


@dataclass(frozen=True)
class DDTreeRowPlan:
    """Flat verifier rows for one step's batch, in batch order.

    Every field is indexed by global row index. Rows are grouped by request, in
    request order, so a request's rows are contiguous.
    """

    # Row -> request slot.
    request_index: tuple[int, ...]
    # Row -> token id to feed the model.
    token_ids: tuple[int, ...]
    # Row -> RoPE position.
    positions: tuple[int, ...]
    # Row -> global parent row, or PREFIX_PARENT_ROW for the prefix.
    parent_rows: tuple[int, ...]
    # Row -> tree depth; 0 for the anchor row.
    depths: tuple[int, ...]
    # Row -> index of the payload node it carries, or NOT_A_TREE_NODE.
    compact_index: tuple[int, ...]
    # Number of rows per request, in request order.
    num_rows_per_request: tuple[int, ...]

    @property
    def num_rows(self) -> int:
        return len(self.token_ids)

    def request_rows(self, request: int) -> range:
        """The global row range of ``request``."""
        start = sum(self.num_rows_per_request[:request])
        return range(start, start + self.num_rows_per_request[request])

    def anchor_row(self, request: int) -> int:
        """Global row of ``request``'s anchor (its last committed token)."""
        return sum(self.num_rows_per_request[:request])

    def tree_row(self, request: int, compact_index: int) -> int:
        """Global row carrying payload node ``compact_index`` of ``request``."""
        if compact_index < 0:
            raise ValueError("compact_index must be a non-negative node index")
        row = self.anchor_row(request) + 1 + compact_index
        if self.compact_index[row] != compact_index:
            raise ValueError(
                f"request {request} has no tree node {compact_index} "
                f"(row {row} holds {self.compact_index[row]})"
            )
        return row

    def max_depth(self) -> int:
        return max(self.depths, default=0)

    def num_tree_nodes(self, request: int) -> int:
        rows = self.request_rows(request)
        return sum(
            1 for row in rows if self.compact_index[row] != NOT_A_TREE_NODE
        )


def plan_tree_rows(
    *,
    payloads: Sequence[DDTreeDraftPayload | None],
    anchor_token_ids: Sequence[int],
    anchor_positions: Sequence[int],
    chain_token_ids: Sequence[Sequence[int]] | None = None,
) -> DDTreeRowPlan:
    """Lay out verifier rows for a batch of payloads.

    Args:
        payloads: One payload per request, or ``None`` for a request that keeps
            the flat chain.
        anchor_token_ids: The last committed token id per request (row 0's
            token).
        anchor_positions: The anchor token's RoPE position per request.
        chain_token_ids: For requests without a payload, the flat draft chain to
            lay out linearly. Optional; a request without both a payload and a
            chain gets only its anchor row.

    Returns:
        The row plan, with rows grouped by request in request order.

    Raises:
        ValueError: If the per-request inputs disagree in length, or a payload's
            node arrays are inconsistent.
    """

    num_requests = len(payloads)
    if len(anchor_token_ids) != num_requests:
        raise ValueError("anchor_token_ids must match payloads length")
    if len(anchor_positions) != num_requests:
        raise ValueError("anchor_positions must match payloads length")
    if chain_token_ids is not None and len(chain_token_ids) != num_requests:
        raise ValueError("chain_token_ids must match payloads length")

    request_index: list[int] = []
    token_ids: list[int] = []
    positions: list[int] = []
    parent_rows: list[int] = []
    depths: list[int] = []
    compact_index: list[int] = []
    num_rows_per_request: list[int] = []

    for request, (payload, anchor_token, anchor_position) in enumerate(
        zip(payloads, anchor_token_ids, anchor_positions, strict=True)
    ):
        anchor_position = int(anchor_position)
        start_row = len(token_ids)
        request_index.append(request)
        token_ids.append(int(anchor_token))
        positions.append(anchor_position)
        parent_rows.append(PREFIX_PARENT_ROW)
        depths.append(0)
        compact_index.append(NOT_A_TREE_NODE)

        if payload is not None:
            num_nodes = payload.num_tree_nodes
            for name, values in (
                ("parent_indices", payload.parent_indices),
                ("node_depths", payload.node_depths),
            ):
                if len(values) != num_nodes:
                    raise ValueError(
                        f"request {request}: payload {name} length mismatch"
                    )
            for node, (node_token, parent, depth) in enumerate(
                zip(
                    payload.tree_token_ids,
                    payload.parent_indices,
                    payload.node_depths,
                    strict=True,
                )
            ):
                if depth < 1:
                    raise ValueError(
                        f"request {request}: node {node} has depth {depth} < 1"
                    )
                if parent < -1 or parent >= node:
                    raise ValueError(
                        f"request {request}: node {node} parent {parent} "
                        "does not reference an earlier node"
                    )
                # Row 0 is the anchor, so payload node `parent` is at
                # start_row + 1 + parent; a root child reads the anchor row.
                parent_row = start_row if parent < 0 else start_row + 1 + parent
                request_index.append(request)
                token_ids.append(int(node_token))
                positions.append(anchor_position + int(depth))
                parent_rows.append(parent_row)
                depths.append(int(depth))
                compact_index.append(node)
        elif chain_token_ids is not None:
            previous_row = start_row
            for offset, chain_token in enumerate(chain_token_ids[request], start=1):
                request_index.append(request)
                token_ids.append(int(chain_token))
                positions.append(anchor_position + offset)
                parent_rows.append(previous_row)
                depths.append(offset)
                compact_index.append(NOT_A_TREE_NODE)
                previous_row = len(token_ids) - 1

        num_rows_per_request.append(len(token_ids) - start_row)

    return DDTreeRowPlan(
        request_index=tuple(request_index),
        token_ids=tuple(token_ids),
        positions=tuple(positions),
        parent_rows=tuple(parent_rows),
        depths=tuple(depths),
        compact_index=tuple(compact_index),
        num_rows_per_request=tuple(num_rows_per_request),
    )


def ancestor_rows(plan: DDTreeRowPlan, row: int) -> tuple[int, ...]:
    """Rows ``row`` may attend to among the draft rows, nearest ancestor last.

    The committed prefix is every request's common ancestor and is not listed;
    this returns only the in-batch rows, which is what a tree mask needs.
    """

    ancestors: list[int] = []
    cursor = plan.parent_rows[row]
    while cursor != PREFIX_PARENT_ROW:
        ancestors.append(cursor)
        cursor = plan.parent_rows[cursor]
    ancestors.reverse()
    return tuple(ancestors)


def plan_parent_rows(
    plan: DDTreeRowPlan,
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Per-request parent slots and tree node counts, padded to one width.

    Slot 0 is the request's anchor row. Slot ``i >= 1`` is tree node ``i - 1``,
    and its value is the slot of its parent, or ``-1`` when that row reads only
    the committed prefix. This is exactly the ``(ddtree_parent_ids,
    ddtree_num_tree_tokens)`` contract of the flex attention metadata.

    Args:
        plan: The row plan the batch was laid out with.

    Returns:
        ``(parent_slots, num_tree_tokens)``. Every parent row is padded to the
        widest request with ``-1``; a request without a payload has
        ``num_tree_tokens == 0``, so the mask leaves its causal rows alone.
    """

    num_requests = len(plan.num_rows_per_request)
    per_request: list[tuple[int, ...]] = []
    counts: list[int] = []
    for request in range(num_requests):
        anchor = plan.anchor_row(request)
        parents: list[int] = []
        tree_nodes = 0
        for row in plan.request_rows(request):
            parent = plan.parent_rows[row]
            # Rows are numbered from the anchor, so slot == row - anchor.
            parents.append(
                PREFIX_PARENT_ROW if parent == PREFIX_PARENT_ROW else parent - anchor
            )
            if plan.compact_index[row] != NOT_A_TREE_NODE:
                tree_nodes += 1
        per_request.append(tuple(parents))
        counts.append(tree_nodes)

    width = max((len(parents) for parents in per_request), default=1)
    width = max(width, 1)
    padded = tuple(
        parents + (PREFIX_PARENT_ROW,) * (width - len(parents))
        for parents in per_request
    )
    return padded, tuple(counts)


def visibility_pairs(plan: DDTreeRowPlan) -> tuple[tuple[int, int], ...]:
    """``(query_row, key_row)`` pairs a tree mask must allow.

    Only in-batch draft rows are listed; the prefix is always visible and is the
    caller's concern. Returned sorted by query then key so it can be compared
    directly in tests.
    """

    pairs: list[tuple[int, int]] = []
    for row in range(plan.num_rows):
        for ancestor in ancestor_rows(plan, row):
            pairs.append((row, ancestor))
        pairs.append((row, row))
    return tuple(pairs)
