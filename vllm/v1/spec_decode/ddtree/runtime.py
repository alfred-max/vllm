# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One DDTree verification step, from rows to committed output.

This module is the seam between the runner and the DDTree logic. It takes plain
Python data -- the payloads, each request's anchor row and position, the target's
argmax token for every verifier row, and the KV slot each row was written to --
and returns exactly what a postprocess step needs:

* the tokens to commit (accepted path plus bonus),
* how many tokens were sampled and rejected,
* the ``(source slot, destination slot)`` KV copies that commit the path.

Everything here is torch-free so it can be tested without a GPU. The runner's job
is only to gather the inputs and write the outputs back; the decisions live here.

Why the two halves belong together: a branched tree accepted without its KV copies
would read the wrong cache on the next step, and KV copies made without the
acceptance would commit a path the target never agreed with. Neither half is
meaningful alone.

Requests that were not verified as a tree are reported with
`DDTreeStepOutcome.decided == False`, and the caller must keep the engine's own
sampled/rejected counts for them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.spec_decode.ddtree.accept import greedy_accept
from vllm.v1.spec_decode.ddtree.compact import validate_accepted_path

if TYPE_CHECKING:
    from vllm.v1.spec_decode.ddtree.payload import DDTreeDraftPayload

# ``slot_for_position(request, position) -> int``.
SlotForPosition = Callable[[int, int], int]


@dataclass(frozen=True)
class DDTreeStepOutcome:
    """What one verified batch commits.

    All tuples are per request, in request order.
    """

    # Whether this outcome governs the request (it was verified as a tree).
    decided: tuple[bool, ...]
    # Accepted draft tokens, path order.
    accepted_token_ids: tuple[tuple[int, ...], ...]
    # Accepted payload node indices, path order. The drafter needs these: after a
    # branched accept the committed rows are not a prefix, and the drafter reads
    # its context as one.
    accepted_node_indices: tuple[tuple[int, ...], ...]
    # The token the target proposed past the accepted path.
    bonus_token_ids: tuple[int, ...]
    # Draft tokens kept, including the bonus.
    num_sampled: tuple[int, ...]
    # Draft rows dropped.
    num_rejected: tuple[int, ...]
    # KV copies that place the accepted path at its committed positions.
    kv_copies: tuple[tuple[int, int], ...]

    @property
    def any_decided(self) -> bool:
        return any(self.decided)


def build_step_outcome(
    *,
    payloads: Sequence["DDTreeDraftPayload | None"],
    anchor_rows: Sequence[int],
    anchor_positions: Sequence[int],
    row_argmax: Sequence[int],
    row_slots: Sequence[int],
    slot_for_position: SlotForPosition,
    draft_widths: Sequence[int],
) -> DDTreeStepOutcome:
    """Decide one batch's accepted paths and the KV copies that commit them.

    Args:
        payloads: Per request, the tree that was verified, or None for a request
            verified as a flat chain.
        anchor_rows: Per request, the verifier row holding its last committed
            token. The rows after it carry the tree's nodes in payload order.
        anchor_positions: Per request, that token's committed position.
        row_argmax: Target argmax token for every verifier row.
        row_slots: KV slot every verifier row was written to.
        slot_for_position: Resolves a committed position to its physical slot.
        draft_widths: Per request, how many draft rows it scheduled.

    Returns:
        The tokens to commit, the sampled/rejected counts, and the KV copies.

    Raises:
        ValueError: If the per-request inputs disagree in length, a row is out of
            range, or an accepted path is not a path through its payload.
    """

    num_requests = len(payloads)
    for name, values in (
        ("anchor_rows", anchor_rows),
        ("anchor_positions", anchor_positions),
        ("draft_widths", draft_widths),
    ):
        if len(values) != num_requests:
            raise ValueError(f"{name} must match payloads length")

    decided: list[bool] = []
    accepted_tokens: list[tuple[int, ...]] = []
    accepted_nodes: list[tuple[int, ...]] = []
    bonuses: list[int] = []
    sampled: list[int] = []
    rejected: list[int] = []
    copies: list[tuple[int, int]] = []

    for request in range(num_requests):
        payload = payloads[request]
        width = int(draft_widths[request])

        if payload is None:
            # Not a tree, so this module decides nothing about it.
            decided.append(False)
            accepted_tokens.append(())
            accepted_nodes.append(())
            bonuses.append(-1)
            sampled.append(0)
            rejected.append(width)
            continue

        anchor = int(anchor_rows[request])
        if anchor < 0 or anchor >= len(row_argmax):
            raise ValueError(
                f"request {request}: anchor row {anchor} out of range"
            )

        result = greedy_accept(payload, row_argmax, anchor_row=anchor)
        validate_accepted_path(payload, result.accepted_node_indices)

        anchor_position = int(anchor_positions[request])
        for node in result.accepted_node_indices:
            row = anchor + 1 + node
            if row >= len(row_slots):
                raise ValueError(
                    f"request {request}: node {node} row {row} out of range"
                )
            depth = payload.node_depths[node]
            copies.append(
                (
                    int(row_slots[row]),
                    int(slot_for_position(request, anchor_position + depth)),
                )
            )

        decided.append(True)
        accepted_tokens.append(result.accepted_token_ids)
        accepted_nodes.append(result.accepted_node_indices)
        bonuses.append(result.bonus_token_id)
        sampled.append(len(result.accepted_token_ids) + 1)
        rejected.append(max(width - len(result.accepted_token_ids), 0))

    return DDTreeStepOutcome(
        decided=tuple(decided),
        accepted_token_ids=tuple(accepted_tokens),
        accepted_node_indices=tuple(accepted_nodes),
        bonus_token_ids=tuple(bonuses),
        num_sampled=tuple(sampled),
        num_rejected=tuple(rejected),
        kv_copies=tuple(copies),
    )
