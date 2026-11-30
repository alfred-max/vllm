# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DDTree draft payload construction.

A DFlash drafter produces one block of logits per request: ``[batch * k, vocab]``
where ``k`` is the proposal depth. This module turns that block into one
`DDTreeDraftPayload` per request. It is the only place where a draft model's
distribution becomes tree topology, so the scheduler side never has to look at
logits.

The current implementation materializes top-k candidates on the host and builds
the heap in Python. That is the reference-correct path; a graph-safe GPU builder
is a separate performance change.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.v1.spec_decode.ddtree.tree import (
    DDTree,
    DDTreeBuildMode,
    DDTreeNode,
    build_ddtree,
)


@dataclass(frozen=True)
class DDTreeDraftPayload:
    """A flattened, per-request DDTree produced by a draft model.

    All node arrays are in verifier coordinates (non-root nodes only, ``-1``
    meaning "root parent") and share one length, so row ``i`` of every array
    describes the same node.
    """

    tree_token_ids: tuple[int, ...]
    parent_indices: tuple[int, ...]
    node_depths: tuple[int, ...]
    node_scores: tuple[float, ...]
    top1_chain_token_ids: tuple[int, ...]
    flat_draft_token_ids: tuple[int, ...]
    budget: int
    top_k: int
    chain_seed: bool
    tree_mode: DDTreeBuildMode = "best_first"
    topk_token_ids_by_depth: tuple[tuple[int, ...], ...] = ()
    topk_logprobs_by_depth: tuple[tuple[float, ...], ...] = ()

    @property
    def num_tree_nodes(self) -> int:
        return len(self.tree_token_ids)

    def flat_chain_matches_top1(self) -> bool:
        return self.flat_draft_token_ids == self.top1_chain_token_ids

    def is_flat_chain(self) -> bool:
        """Whether the verifier nodes are exactly the linear draft chain.

        Callers use this to decide whether a tree-aware path is needed at all.
        Token equality is not sufficient: a chain-shaped tree also has parent
        ``-1, 0, 1, ...`` and depths ``1, 2, 3, ...``.
        """

        num_nodes = self.num_tree_nodes
        expected_parents = () if num_nodes == 0 else (-1,) + tuple(range(num_nodes - 1))
        expected_depths = tuple(range(1, num_nodes + 1))
        return (
            self.tree_token_ids == self.flat_draft_token_ids
            and self.parent_indices == expected_parents
            and self.node_depths == expected_depths
        )


def payload_from_tree(
    *,
    tree: DDTree,
    top1_chain_token_ids: tuple[int, ...],
    flat_draft_token_ids: tuple[int, ...],
    budget: int,
    top_k: int,
    chain_seed: bool,
    tree_mode: DDTreeBuildMode = "best_first",
    topk_token_ids_by_depth: tuple[tuple[int, ...], ...] = (),
    topk_logprobs_by_depth: tuple[tuple[float, ...], ...] = (),
) -> DDTreeDraftPayload:
    """Flatten a `DDTree` into a verifier-coordinate payload."""

    return DDTreeDraftPayload(
        tree_token_ids=tree.token_ids_for_verifier(),
        parent_indices=tree.parent_indices_for_verifier(),
        node_depths=tree.node_depths_for_verifier(),
        node_scores=tuple(node.score for node in tree.non_root_nodes),
        top1_chain_token_ids=top1_chain_token_ids,
        flat_draft_token_ids=flat_draft_token_ids,
        budget=budget,
        top_k=top_k,
        chain_seed=chain_seed,
        tree_mode=tree_mode,
        topk_token_ids_by_depth=topk_token_ids_by_depth,
        topk_logprobs_by_depth=topk_logprobs_by_depth,
    )


def tree_from_payload(
    payload: DDTreeDraftPayload,
    *,
    root_token_id: int = -1,
) -> DDTree:
    """Rebuild a `DDTree` from verifier-coordinate payload arrays.

    The payload's ordering guarantee -- a parent always precedes its children --
    is re-validated here, along with each node's depth, because downstream
    verification indexes by these relations.

    Raises:
        ValueError: If an array length differs, a parent does not reference an
            earlier node, or a node's depth disagrees with its parent's.
    """

    num_nodes = len(payload.tree_token_ids)
    if len(payload.parent_indices) != num_nodes:
        raise ValueError("payload parent_indices length mismatch")
    if len(payload.node_depths) != num_nodes:
        raise ValueError("payload node_depths length mismatch")
    if len(payload.node_scores) != num_nodes:
        raise ValueError("payload node_scores length mismatch")

    nodes: list[DDTreeNode] = [
        DDTreeNode(
            index=0,
            parent_index=None,
            token_id=root_token_id,
            depth=0,
            score=0.0,
        )
    ]
    for verifier_index, (
        token_id,
        parent_index,
        depth,
        score,
    ) in enumerate(
        zip(
            payload.tree_token_ids,
            payload.parent_indices,
            payload.node_depths,
            payload.node_scores,
            strict=True,
        ),
        start=1,
    ):
        if parent_index < -1 or parent_index >= verifier_index - 1:
            raise ValueError(
                "payload parent_indices must reference an earlier verifier node"
            )
        tree_parent_index = 0 if parent_index == -1 else parent_index + 1
        expected_depth = nodes[tree_parent_index].depth + 1
        if depth != expected_depth:
            raise ValueError(
                f"payload depth mismatch for node {verifier_index}: "
                f"expected {expected_depth}, got {depth}"
            )
        nodes.append(
            DDTreeNode(
                index=verifier_index,
                parent_index=tree_parent_index,
                token_id=token_id,
                depth=depth,
                score=score,
            )
        )

    return DDTree(nodes=tuple(nodes))


def _payloads_from_topk_cpu(
    *,
    topk_token_ids_cpu: torch.Tensor,
    topk_logprobs_cpu: torch.Tensor,
    flat_draft_token_ids_cpu: torch.Tensor,
    batch_size: int,
    num_speculative_tokens: int,
    budget: int,
    effective_top_k: int,
    chain_seed: bool,
    tree_mode: DDTreeBuildMode,
) -> tuple[DDTreeDraftPayload, ...]:
    """Shared host-side tree build for both payload entry points.

    Inputs are already shaped ``[batch, k, top_k]`` on the host, which is the
    only representation the Python builder can consume.
    """

    topk_token_ids_list = topk_token_ids_cpu.tolist()
    topk_logprobs_list = topk_logprobs_cpu.tolist()
    flat_draft_token_ids_list = flat_draft_token_ids_cpu.tolist()

    payloads: list[DDTreeDraftPayload] = []
    for req_idx in range(batch_size):
        req_topk_token_ids = topk_token_ids_list[req_idx]
        req_topk_logprobs = topk_logprobs_list[req_idx]
        candidates_by_depth = [
            [
                (int(token_id), float(logprob))
                for token_id, logprob in zip(depth_token_ids, depth_logprobs)
            ]
            for depth_token_ids, depth_logprobs in zip(
                req_topk_token_ids, req_topk_logprobs
            )
        ]
        topk_token_ids_by_depth = tuple(
            tuple(token_id for token_id, _ in candidates)
            for candidates in candidates_by_depth
        )
        topk_logprobs_by_depth = tuple(
            tuple(logprob for _, logprob in candidates)
            for candidates in candidates_by_depth
        )
        tree = build_ddtree(
            candidates_by_depth,
            budget=budget,
            top_k=effective_top_k,
            chain_seed=chain_seed,
            tree_mode=tree_mode,
        )
        top1_chain = tuple(
            int(depth_token_ids[0]) for depth_token_ids in req_topk_token_ids
        )
        flat_chain = tuple(
            int(token_id) for token_id in flat_draft_token_ids_list[req_idx]
        )
        payloads.append(
            payload_from_tree(
                tree=tree,
                top1_chain_token_ids=top1_chain,
                flat_draft_token_ids=flat_chain,
                budget=budget,
                top_k=effective_top_k,
                chain_seed=chain_seed,
                tree_mode=tree_mode,
                topk_token_ids_by_depth=topk_token_ids_by_depth,
                topk_logprobs_by_depth=topk_logprobs_by_depth,
            )
        )
    return tuple(payloads)


def _check_common_args(
    *,
    batch_size: int,
    num_speculative_tokens: int,
    budget: int,
    num_rows: int,
    row_kind: str,
) -> None:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if num_speculative_tokens < 1:
        raise ValueError("num_speculative_tokens must be >= 1")
    if budget < 1:
        raise ValueError("budget must be >= 1")
    expected_rows = batch_size * num_speculative_tokens
    if num_rows != expected_rows:
        raise ValueError(
            f"{row_kind} row mismatch: expected {expected_rows}, got {num_rows}"
        )


def _resolve_flat_draft_token_ids_cpu(
    flat_draft_token_ids: torch.Tensor | None,
    *,
    topk_token_ids_cpu: torch.Tensor,
    batch_size: int,
    num_speculative_tokens: int,
) -> torch.Tensor:
    """Return the flat chain on the host.

    When the caller already sampled a flat chain we must carry *that* one, not
    the top-1 candidate, so the payload can be matched against what the engine
    actually scheduled.
    """

    if flat_draft_token_ids is None:
        return topk_token_ids_cpu[:, :, 0]
    if flat_draft_token_ids.shape != (batch_size, num_speculative_tokens):
        raise ValueError(
            "flat_draft_token_ids must have shape "
            f"[{batch_size}, {num_speculative_tokens}]"
        )
    return flat_draft_token_ids.detach().cpu()


def build_ddtree_payloads_from_logits(
    *,
    logits: torch.Tensor,
    batch_size: int,
    num_speculative_tokens: int,
    budget: int,
    top_k: int | None,
    chain_seed: bool,
    tree_mode: DDTreeBuildMode = "best_first",
    flat_draft_token_ids: torch.Tensor | None = None,
) -> tuple[DDTreeDraftPayload, ...]:
    """Build per-request DDTree payloads from DFlash first-pass logits.

    Args:
        logits: Draft distribution, shape ``[batch_size * num_speculative_tokens,
            vocab]``, with rows ordered request-major then by depth.
        batch_size: Number of active requests.
        num_speculative_tokens: DFlash proposal depth.
        budget: Maximum number of non-root DDTree verifier nodes.
        top_k: Candidate count per depth. ``None`` uses ``budget``, matching the
            DDTree reference implementation.
        chain_seed: Whether to seed the tree with the top-1 chain.
        tree_mode: DDTree topology. ``best_first`` is the reference expansion.
            ``root_leaf``/``spine_leaf`` keep the top-1 spine and attach
            alternative candidates only as leaves under it.
        flat_draft_token_ids: Existing flat draft output, shape ``[batch_size,
            num_speculative_tokens]``. Carried for parity checks; it does not
            change tree topology.

    Returns:
        One payload per request, in request order.
    """

    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch * k, vocab]")
    _check_common_args(
        batch_size=batch_size,
        num_speculative_tokens=num_speculative_tokens,
        budget=budget,
        num_rows=logits.shape[0],
        row_kind="logits",
    )
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1")

    vocab_size = logits.shape[1]
    requested_top_k = budget if top_k is None else top_k
    effective_top_k = min(requested_top_k, vocab_size)

    float_logits = logits.float()
    topk_logits, topk_token_ids = torch.topk(
        float_logits,
        k=effective_top_k,
        dim=-1,
    )
    # Normalize over the full vocabulary, not just the kept candidates, so a
    # node's score stays a true log-probability and scores from different depths
    # remain comparable.
    log_normalizer = torch.logsumexp(float_logits, dim=-1, keepdim=True)
    topk_logprobs = topk_logits - log_normalizer

    view_shape = (batch_size, num_speculative_tokens, effective_top_k)
    topk_token_ids_cpu = topk_token_ids.view(view_shape).detach().cpu()
    topk_logprobs_cpu = topk_logprobs.view(view_shape).detach().cpu()
    flat_draft_token_ids_cpu = _resolve_flat_draft_token_ids_cpu(
        flat_draft_token_ids,
        topk_token_ids_cpu=topk_token_ids_cpu,
        batch_size=batch_size,
        num_speculative_tokens=num_speculative_tokens,
    )

    return _payloads_from_topk_cpu(
        topk_token_ids_cpu=topk_token_ids_cpu,
        topk_logprobs_cpu=topk_logprobs_cpu,
        flat_draft_token_ids_cpu=flat_draft_token_ids_cpu,
        batch_size=batch_size,
        num_speculative_tokens=num_speculative_tokens,
        budget=budget,
        effective_top_k=effective_top_k,
        chain_seed=chain_seed,
        tree_mode=tree_mode,
    )


def build_ddtree_payloads_from_topk(
    *,
    topk_token_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    batch_size: int,
    num_speculative_tokens: int,
    budget: int,
    chain_seed: bool,
    tree_mode: DDTreeBuildMode = "best_first",
    flat_draft_token_ids: torch.Tensor | None = None,
) -> tuple[DDTreeDraftPayload, ...]:
    """Build per-request DDTree payloads from precomputed top-k candidates.

    This is the cheaper entry point when the sampler already produced top-k
    ids and logprobs, since it skips the second top-k pass.

    Args:
        topk_token_ids: Shape ``[batch_size * num_speculative_tokens, top_k]``.
        topk_logprobs: Same shape as ``topk_token_ids``.
        batch_size: Number of active requests.
        num_speculative_tokens: DFlash proposal depth.
        budget: Maximum number of non-root DDTree verifier nodes.
        chain_seed: Whether to seed the tree with the top-1 chain.
        tree_mode: DDTree topology.
        flat_draft_token_ids: Existing flat draft output, shape ``[batch_size,
            num_speculative_tokens]``.

    Returns:
        One payload per request, in request order.
    """

    if topk_token_ids.ndim != 2:
        raise ValueError("topk_token_ids must have shape [batch * k, top_k]")
    if topk_logprobs.shape != topk_token_ids.shape:
        raise ValueError("topk_logprobs must match topk_token_ids shape")
    _check_common_args(
        batch_size=batch_size,
        num_speculative_tokens=num_speculative_tokens,
        budget=budget,
        num_rows=topk_token_ids.shape[0],
        row_kind="top-k",
    )

    effective_top_k = int(topk_token_ids.shape[1])
    if effective_top_k < 1:
        raise ValueError("top-k candidate count must be >= 1")

    view_shape = (batch_size, num_speculative_tokens, effective_top_k)
    topk_token_ids_cpu = topk_token_ids.view(view_shape).detach().cpu()
    topk_logprobs_cpu = topk_logprobs.view(view_shape).detach().cpu()
    flat_draft_token_ids_cpu = _resolve_flat_draft_token_ids_cpu(
        flat_draft_token_ids,
        topk_token_ids_cpu=topk_token_ids_cpu,
        batch_size=batch_size,
        num_speculative_tokens=num_speculative_tokens,
    )

    return _payloads_from_topk_cpu(
        topk_token_ids_cpu=topk_token_ids_cpu,
        topk_logprobs_cpu=topk_logprobs_cpu,
        flat_draft_token_ids_cpu=flat_draft_token_ids_cpu,
        batch_size=batch_size,
        num_speculative_tokens=num_speculative_tokens,
        budget=budget,
        effective_top_k=effective_top_k,
        chain_seed=chain_seed,
        tree_mode=tree_mode,
    )
