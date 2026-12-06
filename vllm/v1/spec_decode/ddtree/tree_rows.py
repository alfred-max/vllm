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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.spec_decode.ddtree.payload import DDTreeDraftPayload

# Parent of a row that reads only the committed prefix.
PREFIX_PARENT_ROW = -1
# Compact index marking a row that is not a tree node (the anchor, or a chain row).
NOT_A_TREE_NODE = -1
# Placeholder token for a caller that plans rows without knowing the anchor's
# token, e.g. a runner whose anchor token only exists on the device.
UNKNOWN_ANCHOR_TOKEN = -1
# Slots a visibility bitset can address: one per bit of the int64 the mask reads.
MAX_VISIBLE_SLOTS = 64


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
    anchor_token_ids: Sequence[int] | None,
    anchor_positions: Sequence[int],
    chain_token_ids: Sequence[Sequence[int]] | None = None,
) -> DDTreeRowPlan:
    """Lay out verifier rows for a batch of payloads.

    Args:
        payloads: One payload per request, or ``None`` for a request that keeps
            the flat chain.
        anchor_token_ids: The last committed token id per request (row 0's
            token), or ``None`` for a caller that only needs the layout: the
            anchor's token column then holds `UNKNOWN_ANCHOR_TOKEN`.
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
    if anchor_token_ids is not None and len(anchor_token_ids) != num_requests:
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

    for request, (payload, anchor_position) in enumerate(
        zip(payloads, anchor_positions, strict=True)
    ):
        anchor_token = (
            UNKNOWN_ANCHOR_TOKEN
            if anchor_token_ids is None
            else int(anchor_token_ids[request])
        )
        anchor_position = int(anchor_position)
        start_row = len(token_ids)
        request_index.append(request)
        token_ids.append(anchor_token)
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
    the committed prefix. `plan_visible_bits` turns these rows into the visibility
    table the flex attention mask reads; the parent rows themselves describe the
    tree (and are what the tests and logs show).

    The width comes from the **tree** requests only. A request without a tree can
    have thousands of rows (a prefill chunk) and is never read as a tree row --
    its ``num_tree_tokens`` is 0 -- so widening the table for it would size the
    mask by the batch's longest prefill.

    Args:
        plan: The row plan the batch was laid out with.

    Returns:
        ``(parent_slots, num_tree_tokens)``. Every parent row is padded to the
        widest tree with ``-1``; a request without a payload has
        ``num_tree_tokens == 0``, so the mask leaves its causal rows alone.
    """

    num_requests = len(plan.num_rows_per_request)
    per_request: dict[int, tuple[int, ...]] = {}
    counts: list[int] = []
    width = 1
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
        counts.append(tree_nodes)
        if tree_nodes:
            per_request[request] = tuple(parents)
            width = max(width, len(parents))

    rows: list[tuple[int, ...]] = []
    for request in range(num_requests):
        parents = per_request.get(request, ())
        rows.append(parents + (PREFIX_PARENT_ROW,) * (width - len(parents)))
    return tuple(rows), tuple(counts)


def plan_visible_bits(plan: DDTreeRowPlan) -> tuple[tuple[int, ...], ...]:
    """Per-request visibility tables for the tree mask, as 64-bit bitsets.

    Bit ``k`` of slot ``s`` is set when slot ``s``'s query row may read slot
    ``k``'s KV: the anchor (slot 0), its own ancestors, and itself. A request
    without a tree gets zero rows, which the mask never reads because its
    `num_tree_tokens` is 0.

    Why a table instead of the parent rows themselves: the flex mask is compiled
    into a pointwise subgraph, and walking a parent chain there means a gather
    whose index depends on an earlier gather. One table lookup per (query row, key
    row) is a single gather, keeps the mask loop-free, and is cheaper.

    Args:
        plan: The row plan the batch was laid out with.

    Returns:
        One tuple of int64-sized bitmasks per request, padded to one width.

    Raises:
        ValueError: If a tree holds more slots than a 64-bit mask can address.
    """

    num_requests = len(plan.num_rows_per_request)
    per_request: dict[int, tuple[int, ...]] = {}
    width = 1
    for request in range(num_requests):
        if plan.num_tree_nodes(request) == 0:
            # Never read as a tree row, and it may be a whole prefill chunk: its
            # row count says nothing about how wide the table must be.
            continue
        anchor = plan.anchor_row(request)
        bits: list[int] = []
        for row in plan.request_rows(request):
            slot = row - anchor
            mask = (1 << 0) | (1 << slot)
            cursor = plan.parent_rows[row]
            while cursor != PREFIX_PARENT_ROW and cursor >= anchor:
                mask |= 1 << (cursor - anchor)
                cursor = plan.parent_rows[cursor]
            bits.append(mask)
        if len(bits) > MAX_VISIBLE_SLOTS:
            raise ValueError(
                f"request {request} verifies {len(bits) - 1} tree node(s); a tree "
                f"mask addresses at most {MAX_VISIBLE_SLOTS - 1}"
            )
        per_request[request] = tuple(bits)
        width = max(width, len(bits))

    rows: list[tuple[int, ...]] = []
    for request in range(num_requests):
        bits = per_request.get(request, ())
        rows.append(bits + (0,) * (width - len(bits)))
    return tuple(rows)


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


@dataclass(frozen=True)
class DDTreeVerifyStep:
    """One step's tree verification plan, in batch order.

    A request is verified as a tree only when its payload exactly fills the
    draft rows the scheduler gave it. Every other request keeps its flat chain,
    so a mixed batch needs no special case downstream.

    Attributes:
        req_ids: Request ids in batch order.
        payloads: Verified payload per request, ``None`` for a chain request.
        anchor_rows: Global row of each request's anchor (last committed token).
        anchor_positions: That token's position.
        draft_widths: Draft rows the scheduler gave each request.
        parent_ids: `[num_reqs, 1 + max_tree_tokens]` parent slots for the tree
            mask; slot 0 is the anchor, and a request without a tree has 0 tree
            tokens, so the mask leaves its rows alone.
        visible_bits: `[num_reqs, 1 + max_tree_tokens]` visibility bitsets, what
            the flex mask actually reads (bit `k` of slot `s`: slot `s` may read
            slot `k`).
        num_tree_tokens: Tree nodes per request, 0 for a chain request.
        token_overrides: ``(global row, token)`` the batch must carry instead of
            the flat chain's token.
        position_overrides: ``(global row, delta)`` for rows whose RoPE position
            is depth based rather than row based: the row's position must have
            ``delta`` added. A delta, not an absolute position, because the
            anchor's position comes from a scheduling estimate that can run ahead
            of the rows actually being computed; only the offset between a row
            and its successors is exact.
        branched: Whether any verified tree branches, i.e. whether an
            ancestor-only mask is needed at all.
    """

    req_ids: tuple[str, ...]
    payloads: tuple[DDTreeDraftPayload | None, ...]
    anchor_rows: tuple[int, ...]
    anchor_positions: tuple[int, ...]
    draft_widths: tuple[int, ...]
    parent_ids: tuple[tuple[int, ...], ...]
    visible_bits: tuple[tuple[int, ...], ...]
    num_tree_tokens: tuple[int, ...]
    token_overrides: tuple[tuple[int, int], ...]
    position_overrides: tuple[tuple[int, int], ...]
    branched: bool

    @property
    def any_verified(self) -> bool:
        return any(payload is not None for payload in self.payloads)


def plan_verify_step(
    *,
    req_ids: Sequence[str],
    payload_by_req_id: Mapping[str, DDTreeDraftPayload],
    num_scheduled_tokens: Sequence[int],
    draft_tokens: Sequence[Sequence[int]],
    anchor_positions: Sequence[int],
) -> DDTreeVerifyStep:
    """Plan a batch's tree verification, per request.

    A payload is verified when it fits the rows this step scheduled: its node
    count must not exceed the request's draft-row count, and its flat chain must
    be a prefix of the drafts the row carries. Anything else (a tree wider than
    the scheduled rows, a trimmed batch, drafts replaced since the tree was built,
    a tree too large for the mask's 64-bit slots) falls back to chain
    verification, which is always correct -- it just accepts a prefix instead of a
    path.

    A tree narrower than the rows is fine and is the reason `ddtree_budget` may be
    smaller than the draft width: the unused rows keep their chain layout and the
    mask never treats them as tree rows.

    Args:
        req_ids: Request ids in batch order.
        payload_by_req_id: Trees the drafter built for these drafts.
        num_scheduled_tokens: Rows the scheduler gave each request. A
            speculative row set is ``1 + drafts`` (the anchor plus the drafts).
        draft_tokens: The flat chain each request's draft rows carry. A row
            shorter than ``num_scheduled_tokens - 1`` is padded: it is not a
            speculative tail (a prefill chunk), and it can never be verified as a
            tree because a tree must fill its rows exactly.
        anchor_positions: Each request's anchor row position.

    Returns:
        The step plan.

    Raises:
        ValueError: If the per-request inputs disagree in length, or a request is
            scheduled no rows at all.
    """

    num_requests = len(req_ids)
    for name, values in (
        ("num_scheduled_tokens", num_scheduled_tokens),
        ("draft_tokens", draft_tokens),
        ("anchor_positions", anchor_positions),
    ):
        if len(values) != num_requests:
            raise ValueError(f"{name} must match req_ids length")

    anchor_rows: list[int] = []
    payloads: list[DDTreeDraftPayload | None] = []
    widths: list[int] = []
    anchors: list[int] = []
    chain_token_ids: list[tuple[int, ...]] = []
    branched = False
    row = 0
    for request, req_id in enumerate(req_ids):
        rows = int(num_scheduled_tokens[request])
        if rows < 1:
            raise ValueError(
                f"request {req_id} has {rows} scheduled row(s); a speculative "
                "request needs at least its anchor row"
            )
        width = rows - 1
        drafts = tuple(int(token) for token in draft_tokens[request][:width])
        if len(drafts) < width:
            # A row that is not a speculative tail, e.g. a prefill chunk. Its
            # extra rows carry no draft, and since it is never verified as a tree
            # their placeholders are never written anywhere.
            drafts += (-1,) * (width - len(drafts))
        payload = payload_by_req_id.get(req_id)
        if payload is not None and (
            # A tree may use fewer rows than the step scheduled: the rows it does
            # not use keep their chain layout, are never part of an accepted path,
            # and the mask leaves them causal. It may not use more.
            payload.num_tree_nodes > width
            # One anchor slot plus one slot per node must fit a 64-bit mask.
            or payload.num_tree_nodes >= MAX_VISIBLE_SLOTS
            or len(payload.flat_draft_token_ids) > width
            or drafts[: len(payload.flat_draft_token_ids)]
            != payload.flat_draft_token_ids
        ):
            payload = None
        if payload is not None:
            branched = branched or not payload.is_flat_chain()
        anchor_rows.append(row)
        payloads.append(payload)
        widths.append(width)
        anchors.append(int(anchor_positions[request]))
        chain_token_ids.append(drafts)
        row += rows

    plan = plan_tree_rows(
        payloads=payloads,
        anchor_token_ids=None,
        anchor_positions=anchors,
        chain_token_ids=chain_token_ids,
    )
    parent_rows, counts = plan_parent_rows(plan)
    visible_bits = plan_visible_bits(plan)

    token_overrides: list[tuple[int, int]] = []
    position_overrides: list[tuple[int, int]] = []
    for request, payload in enumerate(payloads):
        if payload is None or payload.is_flat_chain():
            # A flat tree's rows already carry its tokens at its positions, so
            # the batch needs no rewrite at all.
            continue
        anchor_row = anchor_rows[request]
        anchor_position = anchors[request]
        for tree_row in plan.request_rows(request):
            if plan.compact_index[tree_row] == NOT_A_TREE_NODE:
                continue
            token_overrides.append((tree_row, plan.token_ids[tree_row]))
            linear_position = anchor_position + tree_row - anchor_row
            delta = plan.positions[tree_row] - linear_position
            if delta:
                position_overrides.append((tree_row, delta))

    return DDTreeVerifyStep(
        req_ids=tuple(req_ids),
        payloads=tuple(payloads),
        anchor_rows=tuple(anchor_rows),
        anchor_positions=tuple(anchors),
        draft_widths=tuple(widths),
        parent_ids=parent_rows,
        visible_bits=visible_bits,
        num_tree_tokens=counts,
        token_overrides=tuple(token_overrides),
        position_overrides=tuple(position_overrides),
        branched=branched,
    )
