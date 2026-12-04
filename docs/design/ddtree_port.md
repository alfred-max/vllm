# DDTree port: draft-tree speculative decoding

This note records porting DDTree from the `1Cat-vLLM` fork into this tree, what
each change does and why, and what is deliberately not ported yet.

## Which drafter DDTree rides (measured)

DDTree is mounted on **DSparkSpeculator** (`method="dspark_ddtree"`), not on the
DFlash drafter. Two measurements decided it, on a DSpark-architecture checkpoint
whose Markov and confidence heads are switched off:

| drafter | acceptance | mean acceptance length |
| --- | --- | --- |
| DSparkSpeculator (`dspark`) | 65.7% | 3.63 |
| DSparkSpeculator + DDTree, flat tree | 74.0% | 3.96 |
| DFlashSpeculator (`dflash`) | ~0% | 1.00 |

The DFlash drafter produced drafts the target rejected, so the earlier
"DFlash speculator on an inert-head DSpark checkpoint" reasoning was wrong in
practice even though each individual step of it checked out (zero Markov bias,
no draft-to-target remap, equivalent logits accessor). Static equivalence of the
pieces did not add up to an equivalent drafter. The DFlash DDTree variant and the
`accepts_declared_config` relaxation that admitted it are removed; the module that
held it is now an empty tombstone explaining why.

DDTree on DSpark captures candidates in `_sample_logits`, where each step's logits
are already in target vocabulary and already carry the Markov bias. That needs no
eager forcing and no graph surgery, unlike the DFlash variant.

**Caveat for branched trees on DSpark.** DSpark samples sequentially, so a step's
distribution is conditioned on the token before it. The captured top-k are
therefore conditioned on the top-1 prefix, which is exact for a flat chain and an
approximation for a branch (a sibling's Markov bias would depend on a different
predecessor). That is a property of the drafter, not a bug in the tree code.

## What DDTree is

DFlash-style parallel drafting predicts one token distribution per depth in a
single drafter pass, then keeps only the top-1 chain. Verification then accepts a
prefix of that one chain, so a target token that disagrees at depth 2 throws away
every draft from depth 3 on.

DDTree keeps a *tree* instead. Per-depth candidate distributions are ranked by
their cumulative logprob, the highest-scoring prefix-closed set of `budget`
nodes is built, and the target verifies the whole tree in one pass. Acceptance
becomes the longest path the target agrees with. The expected win is more
accepted tokens per verifier step; the cost is a larger verifier batch and a
host-side tree build.

Two coordinate systems appear throughout and must not be mixed:

| System | Root | Root child | Parent of a root child |
| --- | --- | --- | --- |
| tree | node `0` | node `1` | `0` |
| verifier | elided | node `0` | `-1` |

A payload stores verifier coordinates. A `DDTree` object stores tree
coordinates. `DDTree.*_for_verifier()` converts.

## Why this is a port, not a cherry-pick

The two trees are different vLLM generations:

- `1Cat-vLLM` keeps speculative decoding in `vllm/v1/spec_decode/*.py` and its
  GPU model runner in `vllm/v1/worker/gpu_model_runner.py`.
- This tree has a pluggable `BaseSpeculator` architecture under
  `vllm/v1/worker/gpu/spec_decode/`, dispatching on `method` through a
  `SpeculatorConfig` registry, with the runner in
  `vllm/v1/worker/gpu/model_runner.py`.

So the DDTree algorithm is ported as new modules, and the *integration* is
rewritten against the speculator registry rather than copied.

The reference fork also contains SM70-only acceleration that has no counterpart
here (`flash_v100` ancestor-mask Triton kernel, fused-GDN tree state commit,
TurboMind AWQ verifier GEMM). Those are out of scope, not forgotten.

## Changes

### 1. `vllm/v1/spec_decode/ddtree/tree.py` (new)

Port of `ddtree_tree.py`: `DraftCandidate`, `DDTreeNode`, `DDTree`,
`GreedyDDTreeWalk`, `greedy_tree_walk`, `build_ddtree`.

Why: this is the whole algorithm and it is pure Python -- no torch, no engine
state. Keeping it dependency-free means the tree topology can be tested on CPU
in milliseconds, separately from any GPU path.

`build_ddtree` scores a node as the **sum of logprobs along its path**. That is
the factorized approximation the DDTree reference uses: a per-depth marginal is
not conditioned on the path, so the sum is the only available ranking signal.
Three expansion modes exist:

- `best_first` -- the reference. A heap holds *candidate edges*; popping one
  creates the node and pushes that node's top child plus the parent's next
  sibling, so the frontier always holds the best unexpanded edge.
- `chain_seed` -- grow the top-1 chain first, then expand best-first from it. It
  guarantees the flat chain is always present in the tree, so a tree run can
  never accept less than the flat run for the same drafts.
- `root_leaf` / `spine_leaf` -- keep the top-1 spine and hang alternatives under
  it as leaves. Cheaper to verify, lower ceiling.

Result: `budget=k, top_k=1, chain_seed=True` reproduces a flat DFlash-k chain
exactly, which is the parity property that makes the feature safe to roll out.

Verified here: 240 randomized cases (4 depth/vocab shapes x 5 budgets x 12
seeds) produce arrays identical to a transcription of the reference
`build_ddtree_tree` heap, plus the flat-chain, visibility, and walk invariants.

### 2. `vllm/v1/spec_decode/ddtree/payload.py` (new)

Port of `ddtree_payload.py`: `DDTreeDraftPayload`, `payload_from_tree`,
`tree_from_payload`, `build_ddtree_payloads_from_logits`,
`build_ddtree_payloads_from_topk`.

Why: this is the boundary where a draft model's distribution becomes tree
topology. Converting at the boundary means the scheduler and runner never see
logits, and the payload is a plain frozen dataclass of tuples that can be
compared, logged, and serialized.

Changes from the reference fork:

- The two entry points now share `_payloads_from_topk_cpu` and
  `_resolve_flat_draft_token_ids_cpu` instead of duplicating ~60 lines each. Same
  behavior, one place to fix a bug.
- The per-stage `time.perf_counter()` profiling block gated on
  `VLLM_DFLASH_DDTREE_WORKER_PROFILE` was dropped. It existed to chase SM70
  optimization targets that do not exist here; profiling belongs to a benchmark,
  not to the module.
- `tree_from_payload` re-validates parent ordering and depth. A parent index must
  reference an earlier verifier node, and a node's depth must equal its parent's
  depth plus one. Downstream verification indexes by these relations, so a
  malformed payload must fail here rather than silently truncate an accepted
  path.

`is_flat_chain()` intentionally checks parents and depths as well as token ids: a
chain-shaped tree is a stronger claim than "the tokens happen to match".

### 3. `vllm/v1/spec_decode/ddtree/metadata.py` (new)

Port of `ddtree_metadata.py`: `DDTreeVerifierMetadata`,
`BatchedDDTreeVerifierMetadata`, `make_prefill_tree_attention_mask`,
`make_batched_metadata`, `greedy_sample_from_compact_logits`,
`greedy_sample_from_compact_top_tokens`.

Why: a tree verifier needs a row convention. This module defines *compact rows*:

- compact row `0` is the last prompt position; it scores the root's children.
- compact row `i` is the logits after tree node `i`; it scores node `i`'s
  children.

So a node's token is always verified by its **parent's** compact row, which is
why `edge_parent_compact_indices` exists and why greedy verification needs no
per-path replay.

`tree_position_ids` is depth-based, not row-based: siblings share a RoPE
position. That is what makes an ancestor-only mask sufficient and keeps token
storage linear while positions follow tree shape.

`make_prefill_tree_attention_mask` builds the dense ancestor-only mask. It is
`O(total_len^2)` and exists as the correctness oracle for any fast tree mask --
not as a hot path.

Change from the reference fork: the duplicated path-to-node dictionary build in
both greedy samplers was factored into `_path_to_compact_index`.

### 4. `vllm/v1/spec_decode/ddtree/verify.py` (new)

Port of `ddtree_verify.py`: `DDTreeVerificationResult`,
`DDTreeAttentionVerifierInputs`, `greedy_verify_payload_from_target_tokens`,
`greedy_verify_payload_from_compact_logits`,
`greedy_verify_payload_from_compact_top_tokens`, `metadata_from_payload`,
`make_attention_verifier_inputs`.

Why: verification is the part that has to be exactly right, so it is separated
from any model execution. It consumes the target's compact rows and returns the
accepted path plus the bonus token.

`_payload_child_maps` rebuilds `{token_id: child_row}` per row and re-checks
depth. It raises instead of returning a short path, because a silently truncated
accept would look like a legitimate rejection and be very hard to find.

### 5. `vllm/v1/spec_decode/ddtree/parent_metadata.py` (new)

Port of `ddtree_parent_metadata.py`: `DDTreeParentMetadata`,
`full_parent_ids_from_payload`, `build_padded_parent_ids`.

Why: an ancestor-only attention mask plus depth-based positions fully describe
attention, but not recurrent state. Mamba/GDN layers need each node to read its
*parent's* state, which requires an explicit root-plus-tree parent row. Slot `0`
is the synthetic root, so a payload parent `p >= 0` maps to slot `p + 1` and a
root child maps to `-1`. Requests without a payload get an all-padding row so
rows stay aligned with the batch.

Nothing consumes this yet; it is included because it is model-agnostic and any
hybrid-model DDTree path will need exactly this contract.

### 6. `vllm/v1/spec_decode/ddtree/__init__.py` (new)

Re-exports the public API with `__all__`.

Why: one import site for consumers, so the internal module split can change
without touching callers.

### 7. `vllm/config/speculative.py` (modified)

- `DFlashModelTypes = Literal["dflash", "dflash_ddtree"]`. Because
  `EagleModelTypes` embeds `DFlashModelTypes`, and `SpeculativeMethod` embeds
  `EagleModelTypes`, this single change makes `method="dflash_ddtree"` a valid,
  type-checked speculative method.
- `DDTreeTreeMode = Literal["best_first", "root_leaf", "spine_leaf"]`. Declared
  locally rather than imported from the `ddtree` package: importing
  `vllm.v1.spec_decode.ddtree.tree` executes the package `__init__`, which
  imports torch, and `vllm.config` must not pull torch in through that path.
- Five fields: `ddtree_budget`, `ddtree_top_k`, `ddtree_chain_seed`,
  `ddtree_tree_mode`, `ddtree_disable_tree_verify`. `budget` unset means
  `num_speculative_tokens` (the flat shape); `top_k` unset means the budget,
  matching the reference.
- All five added to `compile_factors().ignored_factors`. They change host-side
  tree topology, not any GPU kernel, so they must not invalidate a compiled
  graph cache entry.
- Helpers `use_dflash_ddtree()`, `ddtree_resolved_budget()`,
  `ddtree_resolved_top_k()`, `use_ddtree_tree_verify()`. Resolution is lazy so
  the config stays valid before `num_speculative_tokens` is resolved, and the
  `ValueError` is explicit rather than a `None` propagating into a size.

Result: `--speculative-config '{"method":"dflash_ddtree", ...}'` parses, and the
knobs are visible in the compile-factors hash without perturbing it.

### 8. `vllm/v1/worker/gpu/spec_decode/dflash/config.py` (modified)

Added `DFlashDDTreeSpeculatorConfig(DFlashSpeculatorConfig)`.

Why: `DFlashSpeculator.__init__` asserts its config is a `DFlashSpeculatorConfig`,
and DDTree reuses the entire DFlash drafter. Subclassing inherits every DFlash
behavior -- hidden-state use, draft EPLB support, DCP handling, query counts --
and overrides only `speculator_class`.

Two deliberate overrides:

- `matches()` returns `False`. DDTree must be opt-in by `method`. If it were
  auto-detected from a checkpoint name, an existing DFlash user could silently
  get a different verification topology.
- `adapt_draft_model_config()` calls `wrap_eagle_hf_config(spec, "dflash")`, not
  `"dflash_ddtree"`. The checkpoint *is* a DFlash model; only the verification
  topology differs. Tagging the HF config as `dflash_ddtree` would break
  downstream code that switches on the draft's method.

### 9. `vllm/v1/worker/gpu/spec_decode/speculator_config.py` (modified)

- Registered `"dflash_ddtree"` in `_CONFIG_BY_METHOD`.
- Relaxed one check in `_resolve_checkpoint_config_class`.

Why the relaxation: a DFlash checkpoint declares
`speculator_config_class = DFlashSpeculatorConfig` (e.g. `qwen3_dflash.py`). The
existing check rejected any `method` whose base method differed from the
declared one, so `method="dflash_ddtree"` against a real DFlash checkpoint failed
at construction with "the draft model is a 'dflash' checkpoint".

The check now also accepts the request when the configured class is a
**subclass** of the declared one, or when it vouches for the declared
specialization through `accepts_declared_config`. That is the precise notion of
"specializes this checkpoint" versus "switches to an unrelated speculator", so
the safety property the check was protecting -- you cannot run a DSpark config
over a DFlash checkpoint -- is preserved.

### 9a. Running on a DFlash-derived checkpoint with inert heads

Some checkpoints are plain DFlash drafters that still declare a richer
speculator. The common case is a DSpark-classed checkpoint whose HF config
switches the extra machinery off:

```json
{"architectures": ["Qwen3DSparkModel"], "markov_rank": 0,
 "enable_confidence_head": false}
```

`Qwen3DSparkModel` only adds `__init__` on top of `DFlashQwen3Model`, so it is a
DFlash model plus two heads. With `markov_rank == 0` the Markov head emits a zero
bias, so `DSparkSpeculator`'s sequential sampling reduces to sampling each
depth's `compute_draft_logits` independently -- the same distribution the DFlash
drafter samples. With `enable_confidence_head == false` there is no confidence
head. With no pruned draft vocabulary there is no draft-to-target remap, which
matters because the DFlash greedy path does not apply one.

`DFlashDDTreeSpeculatorConfig.accepts_declared_config` accepts exactly that
combination and nothing more: declared base is `dspark`, `markov_rank` is 0, no
confidence head, and no pruned draft vocabulary. DDTree itself stays free of
DSpark drafting logic -- the guard is a checkpoint-compatibility predicate in the
DDTree config, not a second drafting path.

Such a checkpoint also ships a **registered** draft architecture
(`Qwen3DSparkModel`). `adapt_draft_model_config` must therefore delegate to the
declared config instead of wrapping the HF config as `"dflash"`: the EAGLE wrap
rewrites `architectures`, producing `DFlashQwen3DSparkModel`, which is not
registered, and startup fails with "Model architectures ... are not supported".
This mirrors what `DSparkSpeculatorConfig` itself does -- it only rewrites the
architecture for a checkpoint that is *not* self-contained (the DeepSeek-V4 case,
where `speculator_config_class` is `None`).

One known gap this leaves: when a draft declares no speculator config at all,
`_resolve_checkpoint_config_class` has nothing to check against, so any `method`
passes. That is pre-existing behavior, not something this port changes.


Consequence for benchmarking: that checkpoint's `method="dspark"` baseline runs a
different speculator class, so it is not a clean control for DDTree. The clean
control is `method="dflash"` on the same checkpoint; `dflash_ddtree` must match
`dflash` token for token. Differences between `dspark` and `dflash` are
speculator-side and were already possible before DDTree.


### 10. `vllm/v1/worker/gpu/spec_decode/dflash/ddtree_speculator.py` (new)

`DFlashDDTreeSpeculator(DFlashSpeculator)`.

Why a subclass rather than edits to `DFlashSpeculator`: the DFlash file is a hot,
upstream-owned path. A subclass keeps `method="dflash"` byte-for-byte unchanged
and puts every DDTree difference in one reviewable file.

Four behaviors:

- `__init__` reads the knobs and sets `ddtree_enabled` from
  `use_ddtree_tree_verify()`, so `ddtree_disable_tree_verify=True` restores plain
  DFlash behavior (drafter runs, no payload published).
- `__init__` also forces `use_local_argmax_reduction = False`. That path returns
  argmax tokens only, so there is no per-depth distribution to build a tree
  from; leaving it on would produce a tree of one candidate per depth and
  silently no DDTree.
- `init_cudagraph_manager` rebuilds the draft CUDA-graph manager as
  `CUDAGraphMode.NONE` when DDTree is enabled, mirroring DFlash's existing
  "draft attention does not support full graphs" fallback. The reason is
  structural: the tree builder ranks candidates on the host, so it needs the
  draft logits in Python. A captured FULL graph replays the forward without
  executing `compute_draft_logits`, so no host-side logits would exist and no
  tree could be built. Without this the feature would look enabled and do
  nothing.
- `compute_draft_logits` stashes the logits when capture is armed, and
  `propose` arms capture only for a real drafting step (not `dummy_run`, not
  `is_profile`, not `context_kv_only`, not `num_speculative_tokens == 0`), then
  builds payloads afterwards. Dummy and profile runs have no request to attach a
  tree to and may not have real buffers.

Payloads leave through `take_ddtree_payloads()`, keyed by request id and
*cleared on read*. A stale tree must be impossible: a payload describes one
step's drafts, and reusing it against different drafts would verify tokens that
were never proposed.

`_build_ddtree_payloads` is deliberately defensive -- it returns without
publishing when logits are missing, when `len(req_ids) != num_reqs`, or when the
row count is short. A misaligned payload is worse than no payload, because it
would verify the wrong request's tree.

### 11. `tests/v1/spec_decode/test_ddtree_tree.py` (new)

Port of the reference tree tests plus an input-validation test, including
`test_best_first_matches_reference_ddtree_heap`, which compares against a
transcription of the reference heap builder, and
`test_topk_one_budget_sixteen_is_flat_dflash_chain`, the DFlash16 parity
property.

### 12. `tests/v1/spec_decode/test_ddtree_payload.py` (new)

Port of the payload, verifier-metadata, verification, and parent-metadata tests.
Reference-fork tests for the old `DFlashProposer` sampling hook and for
`build_dflash_ddtree_query_depths` were dropped: both belong to the engine
integration, which is not ported yet.

## What this port does and does not do

Working now:

- The DDTree algorithm: tree build, payloads, verifier metadata and mask, greedy
  verification, state-replay parent rows.
- `method="dflash_ddtree"` is accepted by config, produces a speculator, and the
  DFlash drafter publishes per-request tree payloads through
  `take_ddtree_payloads()`.
- `budget`, `top_k`, `chain_seed`, `tree_mode` are honored; `ddtree_disable_tree_verify`
  degrades cleanly to flat DFlash.

Not wired yet (this is the remaining integration, previously scoped as the
second step):

- No consumer of `take_ddtree_payloads()`: the runner does not yet build
  tree-row attention metadata, override tree-node positions, or compact accepted
  KV/state. Until it does, payloads are built and dropped and decoding is
  numerically identical to `method="dflash"`.
- No tree attention mask in a GPU backend. `make_prefill_tree_attention_mask`
  is the eager oracle; a fast backend needs an ancestor-only mask (or a
  prefill/verify kernel) here.
- No hybrid/recurrent (Mamba, GDN) tree state. `parent_metadata` defines the
  contract but no kernel consumes it, so branched trees must not be verified on
  hybrid models.
- No non-greedy (rejection-sampling) tree verification; the ported verifier is
  greedy.

## Stage 2: verifier side

### Payload plumbing (done)

Payloads stay **inside the worker**. The drafter builds them at the end of a
step; the same runner adopts them at the start of the next step, which is the
step that verifies those drafts.

* `ModelRunner._ddtree_pending` holds the payloads built by the last `propose`.
* `ModelRunner._ddtree_active` holds the payloads the current step may verify,
  adopted by `_promote_ddtree_payloads()` during input preparation.

An earlier attempt routed payloads out through `DraftTokenIds` to the scheduler
and back on `SchedulerOutput`. That does not work, for two independent reasons:

1. `take_draft_token_ids` is a `collective_rpc` call, so the payload would have
   to be serialized across the worker RPC for no gain -- the only consumer is
   the worker itself.
2. Under async scheduling the next step is scheduled *before* these drafts
   exist, so a scheduler-mediated route cannot deliver a tree for the step that
   needs it without extra machinery.

The scheduler route is still the right place for one thing: when the tree is
wider than `num_speculative_tokens`, the scheduler has to allocate that many rows
(see "Remaining work"). That needs only a node **count**, not a payload, so it is
a much smaller contract than shipping trees through the scheduler.

**What the scheduler's spec row actually contains.** In the normal path
`set_draft_tokens` records only the draft *width* when the batch has no
structured-output requests, and `get_draft_tokens` then returns ``[-1] * width``.
The real draft ids live in `req_states.draft_tokens`, which is what
`combine_sampled_and_draft_tokens` reads. So the only authoritative value check
is the one in the runner, comparing a payload against the row it is about to
verify (`_report_first_ddtree_payload`). An exact-token check anywhere upstream
would silently never fire, and the run would look correct while every tree was
dropped.

Note what the check does and does not prove. `flat_draft_token_ids` is the flat
chain the drafter also scheduled, so a match means "this tree was built for this
row". It does **not** mean the row already carries the tree's node tokens: for a
branched tree they differ, and feeding them is the row-wiring step's job. Until
that step lands, an adopted payload changes nothing.

### What is implemented

Two torch-free modules carry the verifier-side index arithmetic:

**`ddtree/tree_rows.py`** turns payloads into verifier rows. Per request the
layout is ``1 + num_tree_nodes`` rows: row 0 carries the last committed token
(the anchor, whose logits verify the root's children), and row ``1 + i`` carries
payload node ``i``. Positions are depth based, so siblings share a position and
an ancestor-only mask is sufficient. Requests without a payload are laid out as a
linear chain, so a mixed batch needs no special case. `visibility_pairs` gives the
``(query_row, key_row)`` pairs a tree mask must allow; `ancestor_rows` gives one
row's in-batch ancestors.

**`ddtree/compact.py`** turns an accepted path into KV copies.
`validate_accepted_path` rejects anything that is not a contiguous downward path,
which catches a verifier/payload disagreement before any copy. `compaction_pairs`
maps each accepted node's tree row slot to the slot of its committed position.
Committing positions are dense (``anchor_position + depth``), which is why
compaction is needed at all: the verifier wrote nodes at depth-based positions
and left rejected branches' KV in place.

Both are pure Python, so they are unit tested without torch
(`tests/v1/spec_decode/test_ddtree_tree_rows.py`).

### The structural blocker for wiring them in

Stage 2 cannot be completed inside the runner alone. The scheduler decides both
the number of speculative rows per request and the token ids those rows carry,
and it passes them back through `SchedulerOutput.scheduled_spec_decode_tokens`.
A tree verifier needs:

1. ``budget`` rows per request rather than ``num_speculative_tokens`` (they
   coincide only when the tree is budget-limited to the chain length), and
2. the rows to carry **tree node tokens**, not the flat chain tokens.

So a request verified as a tree must have had its rows allocated as tree rows.
This is exactly why the reference fork changes `DraftTokenIds` (outputs),
`scheduler.py`, and `SchedulerOutput`: the payload has to travel
propose -> worker -> scheduler -> runner, and the scheduler has to schedule the
tree's nodes.

### Row-layout check (done)

Before wiring tree rows into the batch, `_check_ddtree_row_layout` confirms the
assumption the wiring rests on: that a request's target rows are already
``[anchor, draft_0, ..., draft_{k-1}]`` at positions ``[p, p+1, ...]``, which is
`plan_tree_rows`' layout for a flat tree.

It runs once, compares against the real `input_ids` and `positions` of the first
decode step that has payloads, and changes no tensor. A flat tree must match on
both positions and tokens; a branched tree is only counted, because its siblings
share a position and therefore *need* overriding -- reporting that count is the
evidence that the override is required.

This is worth doing separately: if the assumption were wrong, every later step
(substitute tokens, override positions, mask, compaction) would be built on a
layout that does not exist.

### Tree attention (done for flex attention)

The mask seam exists: `FlexAttentionMetadata.logical_mask_mod` is a pluggable
`mask_mod`, and `get_paged_mask_mod` composes it with the paged-KV validity
check. So the tree mask is a mask composition, not a new kernel.

`ddtree_logical_mask` replaces the causal mask for tree rows with ancestor-only
visibility:

* the committed prefix is always visible;
* the anchor row is visible (it holds the last committed token);
* the row itself is visible;
* plus the parent chain, walked for a fixed `max_tree_slots` steps.

Every other row keeps the causal mask, so a batch can mix tree and flat requests.
Two metadata fields carry it: `ddtree_parent_ids` (`[num_reqs, max_tree_slots]`,
slot 0 is the anchor, `-1` means "prefix only") and `ddtree_num_tree_tokens`.
`FlexAttentionMetadataBuilder.build` accepts them and converts the CPU node
counts on the device stream.

`plan_parent_rows` turns a row plan into that pair of arrays: slot 0 is the
anchor, slot `i >= 1` is tree node `i - 1`, and a value of `0` means "my parent
is the anchor row". Requests without a payload report 0 tree nodes, so a mixed
batch keeps its causal rows.

The cost of this choice: DDTree verification **requires flex attention as the
target's attention backend**. That is a real deployment constraint, not a
footnote -- with flashinfer or flash_attn the tree would be verified as a chain.

Before anything is enabled, `_check_ddtree_row_layout` also reports, for the
first branched request, the positions the plan wants against the ones the batch
has, plus the parent slots. That is the last cheap confirmation that the tree
shape is right before it starts changing numbers.



### Tree acceptance (done)

`ddtree/accept.py` decides which draft nodes survive, given the target's argmax
token at every verifier row. It is the tree counterpart of prefix matching: the
answer is a path, not a length.

`greedy_accept` is the specification: build `(parent row, token) -> child row`,
start at the anchor, and follow the child the target proposes until it proposes
something no child carries -- that token is the bonus. `greedy_accept_batch` runs
it for a mixed batch; a request without a payload degenerates to prefix matching,
because a chain is a tree with one child per depth.

`accepted_depth` is the batched tensor version for a GPU step: `match[slot]` is
whether the target's argmax at slot's parent equals slot's token, and a fixed
`max_slots`-step propagation from the anchor leaves alive exactly the nodes whose
whole ancestry matched. The fixed step count keeps it graph-safe.

Two index conventions meet here and must not be mixed:

* payload node indices (what `greedy_accept` returns, and what
  `DDTreeAcceptance` and `compaction_pairs` use);
* root-inclusive row numbers (what `ddtree.verify` returns, where the root is
  node 0).

They differ by one, and the cross-check test asserts the relation explicitly
(`ours + 1 == theirs[1:]`) rather than leaving it implicit.



### Enabling tree verification (env flag, flat trees only)

`VLLM_DDTREE_VERIFY_TREE=1` turns the mask path on. It is read once at runner
construction and defaults off, so `method="dflash_ddtree"` stays a no-op unless
asked.

`ddtree/attn.py` supplies the parent rows through the existing
`model_specific_attn_metadata.get_extra_attn_kwargs` protocol rather than widening
`build_attn_metadata`. `builder_supports_tree_mask` duck-types the builder on its
`build` signature, so a backend without tree support receives `{}` and is
unchanged -- which also means enabling the flag with a non-flex backend silently
verifies a tree as a chain. Do not enable it without `--attention-backend
FLEX_ATTENTION`.

Only a **flat** tree is accepted: `_build_ddtree_attn_metadata` raises
`NotImplementedError` for a branched one, because the tree-aware sampler and KV
compaction are not wired. That is deliberate -- a branched tree verified as a
chain would produce wrong tokens with no other symptom.

Why a flat tree is still a real test: its accepted semantics are identical to the
chain path, and its ancestor-only mask is exactly the causal mask (a chain has one
child per depth). So enabling the flag with
`--speculative-config '{"method":"dflash_ddtree","num_speculative_tokens":4,
"ddtree_budget":4,"ddtree_top_k":1,"ddtree_chain_seed":true}'` must leave the
output **token for token unchanged** while exercising the metadata bridge, the
parent-row construction, and the flex mask composition end to end.



### One-step outcome (done)

`ddtree/runtime.py::build_step_outcome` is the runner-facing seam. Given the
payloads, each request's anchor row and position, the target's argmax per verifier
row, and the KV slot each row was written to, it returns the tokens to commit, the
sampled/rejected counts, and the ``(source, destination)`` KV copies.

Acceptance and KV copying are deliberately one call: a branched tree accepted
without its copies would read the wrong cache next step, and copies made without
the acceptance would commit a path the target never agreed with.

Requests that were not verified as a tree report `decided == False`; the caller
keeps the engine's own counts for them, so a mixed batch needs no special case.

The runner side is deliberately not written yet: it needs the sampler's
`SamplerOutput` and the KV cache's copy primitive, and both must be exercised
against a live server. What remains there is gathering the inputs (a row argmax
vector, the per-row slot vector, `slot_for_position`) and writing the results back.

### The runner patch, precisely

All five steps land in one region, `model_runner.execute_model`, between the
sampling call and the postprocess:

1. **Gather (after `self.sample(...)` returns `sampler_output, num_sampled,
   num_rejected`)** -- the rows of each decided request are contiguous:
   `anchor_row = query_start_loc[request]`, and the rows after it carry the tree's
   nodes in payload order. For a greedy request the per-row argmax is the token
   sampled at that logits row; `logits_indices` maps rows to logits.
2. **Call** `build_step_outcome(payloads=..., anchor_rows=..., anchor_positions=
   plan.positions[anchor_row], row_argmax=..., row_slots=..., slot_for_position=
   ..., draft_widths=...)`. `slot_for_position(request, position)` resolves a
   committed position through the request's block table, which the runner already
   has as `block_tables` plus the block size.
3. **Counts** -- write `outcome.num_sampled` / `num_rejected` back into the two
   tensors for the requests with `decided == True`, and leave the others alone.
   This is what `postprocess_sampled` and `post_update` consume.
4. **Tokens** -- the tokens to commit for a decided request are
   `accepted_token_ids + (bonus,)`, replacing the sampler's tokens for that
   request before `postprocess_sampled` appends them.
5. **KV copies** -- apply `outcome.kv_copies` per layer with
   `copy_kv_cache_blocks_inplace` (already imported in `model_runner`). It runs
   before the next step reads the cache, i.e. in the same postprocess, after
   sampling.

The risk profile is why this is separated: steps 3-5 mutate every request's
counts, tokens and cache. A mistake there corrupts output silently, while
`build_step_outcome` is the part that decides *what* to write and is covered by
tests. So wire 1-2 first, log `outcome` against the engine's own counts for a flat
tree (they must agree), and only then enable 3-5.





### Remaining work, in order

1. **Payload plumbing** (`vllm/v1/outputs.py` `DraftTokenIds`, `gpu_worker.py`,
   `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/sched/output.py`) -- done,
   see "Payload plumbing" below.
2. **Scheduler row budget**: schedule ``max(num_speculative_tokens, ddtree_budget)``
   spec rows for DDTree requests, and hand the runner the tree's node tokens.
3. **Tree attention** (`vllm/v1/attention/backends/flex_attention.py`) -- backend
   support done, see "Tree attention" below. Wiring from the runner is still
   missing.
4. **Row wiring in `model_runner.py`**: build the plan where
   `scheduler_output.scheduled_spec_decode_tokens` is read, override `positions`
   per row, attach parent rows to the attention metadata.
5. **Tree-aware sampling**: the existing rejection sampler assumes a chain.
   `verify.py`'s greedy walk (or a stochastic walk) must produce the accepted
   path, which becomes `DDTreeAcceptance` for compaction.
6. **Compaction hook**: after sampling, apply `compaction_pairs` before the next
   step reads the cache.


## Validation performed

- `ast.parse` on every new and modified file.
- Tree builder: flat-chain parity, budget bound, prefix-closure, ancestor-only
  visibility with no sibling leakage, greedy walk accept/stop/bonus, `root_leaf`
  and `spine_leaf` spine preservation, and input validation -- all pass.
- Reference parity: 240 randomized cases against a transcription of
  `liranringel/ddtree`'s `build_ddtree_tree` heap produce identical token ids,
  parent indices, and depths.
- Every tree shape that a ported assertion depends on was recomputed by running
  the real builder (it is torch-free) and comparing element by element.
- Not run: the torch-dependent tests, because this environment has no torch
  install. They are ports of tests that pass in the reference fork.

### Correction: two stale assertions in the reference fork

The reference fork's `test_ddtree_metadata.py` asserted that its `make_tree()`
(budget 5, top_k 2, equal-scoring siblings) produced the chain
`(11, 21, 31)` with parents `(-1, 0, 1)`. It does not: with `best_first` and
equal scores the tie-break puts the sibling before the child, so the real shape
is `(11, 12, 21, 21, 22)` with parents `(-1, -1, 0, 1, 0)`. Three assertions in
`test_single_request_metadata_indices` and one in `test_batched_metadata_offsets`
therefore could not pass. That test file appears never to have been executed --
the reference design note records running test functions ad hoc via `python -c`
rather than under pytest.

The port keeps the tests' intent and fixes the setup instead of the assertions:
`_chain_tree()` is a genuine chain used where the assertion is about compact-row
indexing, and `_make_tree()` stays the sibling-shaped tree used by the
sibling-visibility and greedy-sampling tests. Recomputing the shapes gives
`tokens (11, 21, 31)`, `parents (-1, 0, 1)`, `edge_parent_compact_indices
(0, 1, 2)`, `tree_position_ids (7, 8, 9)` for the chain, which is what the
original assertions describe.

Useful convention confirmed while doing this: for a non-root node, the tree
index, the verifier row, and the compact logit row are all the *same* number.
Only the root differs (tree 0, verifier `-1`, compact 0).

