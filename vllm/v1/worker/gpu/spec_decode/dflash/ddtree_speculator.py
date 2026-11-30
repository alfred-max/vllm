# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash speculator that verifies a DDTree instead of a flat draft chain.

The drafter is unchanged: one parallel DFlash forward still predicts a
distribution per depth. What changes is what is done with it. Instead of keeping
only the top-1 chain, this speculator turns the same logits block into a
prefix-closed draft tree and publishes it as a per-request
`DDTreeDraftPayload` side channel.

Why the payload is a side channel
---------------------------------
`propose` returns packed draft token ids, which the engine schedules and the
target verifies as a linear chain. A tree is not expressible in that tensor. So
the tree travels out of band, keyed by request id, and only the requests whose
scheduled flat tokens still match the payload's top-1 chain may use it. This
keeps the flat path intact and makes a mismatch a drop, not a corruption.

Why the draft has to run eagerly
--------------------------------
The tree builder ranks candidates on the host, so it needs the draft logits in
Python. A captured FULL CUDA graph replays the whole draft forward without
executing `compute_draft_logits`, so no host-side logits would exist. This
speculator therefore forces the draft pass to stay eager.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.spec_decode.ddtree import (
    DDTreeDraftPayload,
    build_ddtree_payloads_from_logits,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

logger = init_logger(__name__)


class DFlashDDTreeSpeculator(DFlashSpeculator):
    """`method="dflash_ddtree"`: DFlash drafting with DDTree payloads."""

    _speculator_name = "DFlashDDTree"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        # `ddtree_disable_tree_verify` is the escape hatch back to plain DFlash:
        # the drafter keeps running, but no payload is published.
        self.ddtree_enabled = speculative_config.use_ddtree_tree_verify()
        self.ddtree_budget = speculative_config.ddtree_resolved_budget()
        # None means "use the budget", which the builder resolves.
        self.ddtree_top_k = speculative_config.ddtree_top_k
        self.ddtree_chain_seed = speculative_config.ddtree_chain_seed
        self.ddtree_tree_mode = speculative_config.ddtree_tree_mode

        if self.use_local_argmax_reduction:
            # That path only returns argmax tokens, so there is no per-depth
            # distribution to build a tree from.
            logger.warning(
                "dflash_ddtree needs full draft logits; disabling "
                "use_local_argmax_reduction for the DDTree drafter."
            )
            self.use_local_argmax_reduction = False

        self._ddtree_capture = False
        self._ddtree_draft_logits: torch.Tensor | None = None
        self._ddtree_payloads: dict[str, DDTreeDraftPayload] = {}
        self._ddtree_reported = False

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        super().init_cudagraph_manager(cudagraph_mode)
        manager = self.query_cudagraph_manager
        if not self.ddtree_enabled or manager is None:
            return
        if manager.cudagraph_mode == CUDAGraphMode.NONE:
            return
        logger.warning(
            "dflash_ddtree builds payloads from host-side draft logits, which "
            "cannot run inside a captured graph; running the %s draft eagerly.",
            self._speculator_name,
        )
        self.query_cudagraph_manager = DFlashCudaGraphManager(
            self.vllm_config,
            self.device,
            CUDAGraphMode.NONE,
            decode_query_lens={self.num_query_per_req: self.max_num_reqs},
        )

    def compute_draft_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int
    ) -> torch.Tensor:
        logits = super().compute_draft_logits(hidden_states, spec_step_idx)
        if self._ddtree_capture:
            self._ddtree_draft_logits = logits
        return logits

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        # [num_tokens, hidden_size]
        last_hidden_states: torch.Tensor,
        # num_layers x [num_tokens, hidden_size]
        aux_hidden_states: list[torch.Tensor] | None,
        # [num_reqs]
        num_sampled: torch.Tensor,
        # [num_reqs]
        num_rejected: torch.Tensor,
        # [max_num_reqs]
        last_sampled: torch.Tensor,
        # [num_prefill_lookahead, max_num_reqs]
        next_prefill_tokens: torch.Tensor,
        # [max_num_reqs]
        temperature: torch.Tensor,
        # [max_num_reqs]
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        # Only a real, drafting step publishes payloads. A dummy/profile run has
        # no request to attach them to and may not have real buffers.
        capture = (
            self.ddtree_enabled
            and not dummy_run
            and not is_profile
            and not self.context_kv_only
            and num_speculative_tokens != 0
        )
        self._ddtree_capture = capture
        self._ddtree_draft_logits = None
        # Drop last step's payloads: none may survive into a step whose drafts
        # they do not describe.
        self._ddtree_payloads = {}
        try:
            draft_tokens = super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )
        finally:
            self._ddtree_capture = False
        if capture:
            self._build_ddtree_payloads(input_batch)
        return draft_tokens

    def _build_ddtree_payloads(self, input_batch: InputBatch) -> None:
        logits = self._ddtree_draft_logits
        if logits is None:
            # The draft forward did not produce host-side logits, so there is no
            # tree to build. Leave the payloads empty rather than guessing.
            return

        num_reqs = input_batch.num_reqs
        num_steps = self.num_speculative_steps
        num_rows = num_reqs * num_steps
        req_ids = input_batch.req_ids[:num_reqs]
        if num_rows == 0 or len(req_ids) != num_reqs or logits.shape[0] < num_rows:
            return

        payloads = build_ddtree_payloads_from_logits(
            # Rows are request-major then by depth, which is the same order the
            # sampled tokens are reshaped to [num_reqs, num_steps] in.
            logits=logits[:num_rows],
            batch_size=num_reqs,
            num_speculative_tokens=num_steps,
            budget=self.ddtree_budget,
            top_k=self.ddtree_top_k,
            chain_seed=self.ddtree_chain_seed,
            tree_mode=self.ddtree_tree_mode,
            # The engine's flat chain, so the payload records exactly what was
            # scheduled for the chain-shaped verification path.
            flat_draft_token_ids=self.draft_tokens[:num_reqs],
        )
        self._ddtree_payloads = dict(zip(req_ids, payloads, strict=True))

        # Report the first tree once. Without this, a payload that is built and
        # then dropped (no consumer yet) is indistinguishable from one that was
        # never built, so a run that "works" proves nothing about the tree.
        if not self._ddtree_reported and payloads:
            first = payloads[0]
            self._ddtree_reported = True
            logger.info(
                "DDTree payloads active: budget=%d top_k=%d chain_seed=%s "
                "mode=%s; first tree has %d nodes over %d depths, flat=%s.",
                first.budget,
                first.top_k,
                first.chain_seed,
                first.tree_mode,
                first.num_tree_nodes,
                max(first.node_depths, default=0),
                first.is_flat_chain(),
            )

    def take_ddtree_payloads(self) -> dict[str, DDTreeDraftPayload]:
        """Return this step's payloads by request id, and clear them.

        The consumer is the runner that turns a scheduler step into target
        verification rows. Taking (rather than reading) the payloads makes a
        stale tree impossible: a payload is used for at most one step.
        """

        payloads = self._ddtree_payloads
        self._ddtree_payloads = {}
        return payloads
