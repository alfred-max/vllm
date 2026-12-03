# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator that drafts a DDTree.

Why this is built on `DSparkSpeculator` and not on `DFlashSpeculator`: on a
DSpark-architecture checkpoint whose Markov and confidence heads are switched
off, the DFlash drafter still produced drafts the target rejected (measured
acceptance ~0%, versus ~66% through the DSpark path). So the drafting has to stay
on DSpark's path; DDTree only adds tree topology on top of it.

Capture point
-------------
`_sample_logits` is where DSpark hands one draft step's final logits to the
sampler. Those logits are already in target vocabulary and already carry the
Markov bias, so they are exactly the per-depth distributions a tree needs. Taking
top-k there means no eager-forcing and no CUDA-graph surgery -- unlike the DFlash
variant, which had to read host-side logits.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.v1.spec_decode.ddtree.payload import build_ddtree_payloads_from_topk
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

logger = init_logger(__name__)


class DSparkDDTreeSpeculator(DSparkSpeculator):
    """`method="dspark_ddtree"`: DSpark drafting with DDTree payloads."""

    _speculator_name = "DSparkDDTree"

    def __init__(self, vllm_config, device: torch.device):
        super().__init__(vllm_config, device)
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.ddtree_enabled = speculative_config.use_ddtree_tree_verify()
        self.ddtree_budget = speculative_config.ddtree_resolved_budget()
        self.ddtree_top_k = speculative_config.ddtree_resolved_top_k()
        self.ddtree_chain_seed = speculative_config.ddtree_chain_seed
        self.ddtree_tree_mode = speculative_config.ddtree_tree_mode

        steps = self.num_speculative_steps
        top_k = self.ddtree_top_k
        # Per-(request, step) candidates, captured in `_sample_logits`.
        self._topk_ids = torch.zeros(
            (self.max_num_reqs, steps, top_k),
            dtype=torch.int64,
            device=device,
        )
        self._topk_logprobs = torch.zeros(
            (self.max_num_reqs, steps, top_k),
            dtype=torch.float32,
            device=device,
        )
        self._capture_topk = False
        self._ddtree_req_ids: tuple[str, ...] = ()
        self._ddtree_payloads: dict[str, Any] = {}
        self._ddtree_reported = False

    def _sample_logits(
        self,
        logits: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        step: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._capture_topk and 0 <= step < self.num_speculative_steps:
            rows = logits.shape[0]
            if rows <= self.max_num_reqs:
                log_probs = torch.log_softmax(logits.float(), dim=-1)
                values, ids = torch.topk(
                    log_probs, k=self.ddtree_top_k, dim=-1
                )
                self._topk_ids[:rows, step, :] = ids
                self._topk_logprobs[:rows, step, :] = values
        return super()._sample_logits(logits, idx_map, sample_pos, step, bias)

    @torch.inference_mode()
    def propose(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        # `input_batch` is always the first positional argument of `propose`.
        input_batch = args[0] if args else kwargs["input_batch"]
        num_reqs = input_batch.num_reqs
        capture = (
            self.ddtree_enabled
            and not kwargs.get("dummy_run", False)
            and not kwargs.get("is_profile", False)
            and kwargs.get("num_speculative_tokens") != 0
        )
        self._capture_topk = capture
        self._ddtree_req_ids = tuple(input_batch.req_ids[:num_reqs])
        self._ddtree_payloads = {}
        try:
            return super().propose(*args, **kwargs)
        finally:
            self._capture_topk = False
            if capture:
                self._build_payloads(num_reqs)

    def _build_payloads(self, num_reqs: int) -> None:
        steps = self.num_speculative_steps
        top_k = self.ddtree_top_k
        rows = num_reqs * steps
        if rows == 0 or len(self._ddtree_req_ids) != num_reqs:
            return
        payloads = build_ddtree_payloads_from_topk(
            topk_token_ids=self._topk_ids[:num_reqs].reshape(rows, top_k),
            topk_logprobs=self._topk_logprobs[:num_reqs].reshape(rows, top_k),
            batch_size=num_reqs,
            num_speculative_tokens=steps,
            budget=self.ddtree_budget,
            chain_seed=self.ddtree_chain_seed,
            tree_mode=self.ddtree_tree_mode,
            # The engine's flat chain, so the payload records what was scheduled.
            flat_draft_token_ids=self.draft_tokens[:num_reqs],
        )
        self._ddtree_payloads = dict(
            zip(self._ddtree_req_ids, payloads, strict=True)
        )
        if not self._ddtree_reported and payloads:
            first = payloads[0]
            self._ddtree_reported = True
            logger.info(
                "DDTree payloads active (DSpark drafter): budget=%d top_k=%d "
                "chain_seed=%s mode=%s; first tree has %d nodes over %d depths, "
                "flat=%s.",
                first.budget,
                first.top_k,
                first.chain_seed,
                first.tree_mode,
                first.num_tree_nodes,
                max(first.node_depths, default=0),
                first.is_flat_chain(),
            )

    def take_ddtree_payloads(self) -> dict[str, Any]:
        """This step's payloads by request id, and clear them."""

        payloads = self._ddtree_payloads
        self._ddtree_payloads = {}
        return payloads
