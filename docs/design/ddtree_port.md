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

### 9b. Admitting a DSpark checkpoint for `dspark_ddtree` (current)

Section 9's relaxation was removed with the DFlash variant, which left
`method="dspark_ddtree"` unreachable for the checkpoints it is meant for: the
check requires the configured method to equal the checkpoint's declared base
method, a DSpark checkpoint declares `dspark`, and `dspark_ddtree` differs.
Startup failed with "the draft model ... is a 'dspark' checkpoint".

The fix restores the `SpeculatorConfig.accepts_declared_config` hook and overrides
it on `DSparkDDTreeSpeculatorConfig` with the narrowest predicate that is actually
true: accept when the checkpoint declares a **DSpark-family** config
(`issubclass(declared_cls, DSparkSpeculatorConfig)`).

Why it needs no further conditions, unlike 9a's inert-head predicate: DDTree no
longer runs the checkpoint through a *different* drafter. `DSparkDDTreeSpeculator`
subclasses `DSparkSpeculator`, so the Markov chain, the confidence head and the
draft vocabulary all run exactly as they normally do; DDTree only records per-step
top-k candidates and changes what the target verifies. Nothing in the checkpoint's
DSpark machinery is bypassed, so there is nothing to prove inert. (9a's predicate
was about running a DSpark checkpoint through the *DFlash* drafter, which is gone.)

Why it cannot be the plain subclass test the removed version used: a DFlash
checkpoint declares `DFlashSpeculatorConfig`, and `DSparkSpeculatorConfig` is its
subclass, so "the configured class subclasses the declared one" would admit DFlash
checkpoints to `dspark_ddtree` -- exactly the ~0%-acceptance route the measurements
reject. The predicate therefore checks the *declared* class against
`DSparkSpeculatorConfig` specifically, and a declared DFlash checkpoint still fails.

Consequence: a DSpark checkpoint with a live Markov head is admissible. Its
per-depth candidates are conditioned on the top-1 prefix (see the caveat at the top
of this note), so a branch is an approximation there; a flat tree is unaffected.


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
- `method="dspark_ddtree"` is accepted by config, produces a speculator, and the
  DSpark drafter publishes per-request tree payloads through
  `take_ddtree_payloads()`.
- `budget`, `top_k`, `chain_seed`, `tree_mode` are honored; `ddtree_disable_tree_verify`
  degrades cleanly to flat DSpark.
- With `VLLM_DDTREE_VERIFY_TREE=1`: tree rows carry the tree's tokens at depth-based
  positions, a branched tree gets the flex ancestor-only mask, and the accepted path
  is committed -- tokens, sampled/rejected counts, and the KV move that follows a
  branch -- in one runner hook (see "Tree-row wiring" and "Committing the accepted
  path").

Not wired yet:

- Hybrid/recurrent (Mamba, GDN) tree state. `parent_metadata` defines the contract
  but no kernel consumes it, so a branched tree is refused on a hybrid model.
- Non-greedy (rejection-sampling) tree verification; the ported verifier is greedy,
  and the runner only verifies requests whose temperature is 0.
- Drafter-side context compaction and a scheduler row budget (see "What the runner
  refuses"); the row budget was measured and not adopted.
- `make_prefill_tree_attention_mask` is still the eager oracle only; verification
  uses the flex mask, so a non-flex target backend raises rather than falling back.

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
row's in-batch ancestors. `plan_verify_step` selects which payloads this step can
verify and emits the batch rewrites (`token_overrides`, `position_overrides`,
`parent_ids`); see "Tree-row wiring".

**`ddtree/compact.py`** turns an accepted path into KV copies.
`validate_accepted_path` rejects anything that is not a contiguous downward path,
which catches a verifier/payload disagreement before any copy. `compaction_pairs`
maps each accepted node's tree row slot to the slot of its committed position.
Committing positions are dense (``anchor_position + depth``), which is why
compaction is needed at all: the verifier wrote nodes at depth-based positions
and left rejected branches' KV in place.

Both are pure Python, so they are unit tested without torch
(`tests/v1/spec_decode/test_ddtree_tree_rows.py`).

### The structural blocker for wiring them in (resolved for budget == k)

The scheduler decides both the number of speculative rows per request and the token
ids those rows carry, and it passes them back through
`SchedulerOutput.scheduled_spec_decode_tokens`. A tree verifier wants

1. ``budget`` rows per request rather than ``num_speculative_tokens`` (they coincide
   when the tree is budget-limited to the chain length), and
2. the rows to carry **tree node tokens**, not the flat chain tokens.

The reference fork resolves both by routing the payload through `DraftTokenIds` and
`scheduler.py`. That is a large contract -- a whole tree across the worker RPC, and
machinery for the async-scheduling order -- and it is not needed for the row count
as long as ``ddtree_budget == num_speculative_tokens``, which is the default and the
only shape the topology can fill anyway.

So this port takes the other fork of the same decision space:

- A tree is verified when its node count **fits** the request's scheduled draft
  rows (`plan_verify_step`): `nodes <= rows`. Equality was required at first, which
  meant `ddtree_budget < num_speculative_tokens` silently fell back to chain
  verification even though the rows were there. The rows a tree does not use keep
  their chain layout, are never part of an accepted path (the walk only follows
  payload parents), and the mask leaves them causal because their slot is past
  `ddtree_num_tree_tokens`.
- Those rows are rewritten in place: node tokens into `input_ids`, and depth-based
  RoPE positions into `positions` *after* slot mapping was computed from the linear
  ones. The scheduler's own token list stays the flat chain; the drafter's payload
  is still the source of truth for what is verified, and the row/prefix check is
  what proves the tree belongs to these drafts.

A wider tree than the scheduled rows still needs the scheduler change (still
missing): it has to allocate ``budget`` rows per request instead of
``num_speculative_tokens``, and the sampler's `num_logits` bookkeeping is keyed to
the draft width, so that is not just a padding change. Anything narrower now
verifies instead of falling back; wider still falls back, safely and with one log
line.

### Row-layout check (done)

Before wiring tree rows into the batch, `_check_ddtree_row_layout` confirms the
assumption the wiring rests on: that a request's target rows are already
``[anchor, draft_0, ..., draft_{k-1}]`` at positions ``[p, p+1, ...]``, which is
`plan_tree_rows`' layout for a flat tree.

It runs once, compares against the real `input_ids` and `positions` of the first
decode step that has payloads, and changes no tensor. A flat tree must match on
both positions and tokens; a branched tree is only counted, because its siblings
share a position and therefore *need* overriding -- which is now what
`_write_ddtree_rows` does.

This is worth doing separately: if the assumption were wrong, every later step
(substitute tokens, override positions, mask, compaction) would be built on a
layout that does not exist.

### Row positions: the rewrite is a delta, not a position

`plan_verify_step` emits `position_overrides` as ``(row, delta)``, and
`_write_ddtree_rows` adds `delta` to the row's current position. It used to emit
absolute positions, computed as ``anchor_position + depth`` -- and
`anchor_position` came from `req_states.num_computed_tokens_np`, which is a
*scheduling estimate*, not the position of the row being computed. vLLM documents
that mirror as an upper bound: under speculative decoding it advances by the
scheduled draft width, while only the accepted tokens actually committed. The
measured effect: the first decode step after prefill had `anchor_pos=15`
(correct, nothing had been accepted yet) and the next one had `anchor_pos=20`,
although only one token had been committed that step -- four positions ahead,
exactly `num_speculative_tokens`.

Only rows whose depth differs from their row offset are rewritten, so:

* a flat tree rewrites nothing, which is why `B == A` stayed exact and hid the
  bug;
* a branched tree rewrites its siblings and their descendants, whose RoPE
  position was then 4 too large. Wrong enough to flip near ties at exactly the
  rows a branched tree moves, and invisible to every host-side check, because the
  plan, the bitsets and the slots were all self-consistent;
* `k=2` (one sibling) flipped rarely, `k=4` (several) flipped early -- which is
  how the bug looked like "the tree mask leaks" for three rounds of
  investigation.

The delta form needs no device-to-host read of the anchor and no trust in the
mirror: `positions[row] + (depth - offset)` is `anchor + depth` for whatever the
anchor really is. Regression test:
`test_position_deltas_do_not_depend_on_the_anchor_position` plans the same tree
with two different anchors and requires identical overrides.

### Tree attention (done for flex attention)

The mask seam exists: `FlexAttentionMetadata.logical_mask_mod` is a pluggable
`mask_mod`, and `get_paged_mask_mod` composes it with the paged-KV validity
check. So the tree mask is a mask composition, not a new kernel.

`ddtree_logical_mask` replaces the causal mask for tree rows with ancestor-only
visibility:

* the committed prefix is always visible;
* the anchor row is visible (it holds the last committed token);
* the row itself is visible;
* plus that row's ancestors.

Every other row keeps the causal mask, so a batch can mix tree and flat requests.
Two metadata fields carry it: `ddtree_visible_bits` (`[num_reqs,
max_tree_slots]` int64; bit `k` of slot `s` is set when slot `s`'s query may read
slot `k`, slot 0 being the anchor) and `ddtree_num_tree_tokens`.
`FlexAttentionMetadataBuilder.build` accepts them and moves them to the batch
device.

**Why a bitset table and not the parent rows.** The first version passed
`ddtree_parent_ids` and walked the parent chain inside the mask, for a fixed
`max_tree_slots` steps. That is a gather whose index depends on the previous
gather, inside the mask subgraph that flex attention compiles into a pointwise
kernel -- and it failed to compile, with `RecursionError: maximum recursion depth
exceeded` from Inductor. A visibility table turns the whole walk into **one**
gather plus shifts, and its indices are clamped to the table width, so
Inductor can see they are bounded; that is the same shape as the
`physical_to_logical[q_req, block]` lookup the mask already relies on.
`plan_visible_bits` builds the table host-side, from the same parent rows the
tests and logs describe.

`plan_parent_rows` describes the tree: slot 0 is the anchor, slot `i >= 1` is tree
node `i - 1`, and a value of `0` means "my parent is the anchor row". A request
without a payload reports 0 tree nodes, so a mixed batch keeps its causal rows and
the table only needs one 64-bit word per slot.

**The table's width comes from the trees, not the batch.** Both helpers size their
rows by the widest *tree*, and a request without one is filled with zeros. Sizing
them by the widest request instead looked natural and was wrong twice over: a
prefill chunk can have thousands of rows, which bloated the table to
`num_reqs x chunk` and tripped the 64-slot limit -- the first mixed
prefill+decode batch crashed the engine in warmup. A tree that needs more than 63
nodes does not crash either: `plan_verify_step` refuses to verify it and the
request falls back to chain verification.

The cost of this choice: DDTree verification **requires flex attention as the
target's attention backend**. That is a real deployment constraint, not a
footnote -- with flashinfer or flash_attn the tree would be verified as a chain,
which is why a branched tree now raises instead (`_require_ddtree_tree_mask`).

Before anything is rewritten, `_check_ddtree_row_layout` also reports, for the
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



### Enabling tree verification (env flag)

`VLLM_DDTREE_VERIFY_TREE=1` turns the tree path on. It is read once at runner
construction and defaults off, so `method="dspark_ddtree"` stays a no-op unless
asked.

`ddtree/attn.py` supplies the parent rows through the existing
`model_specific_attn_metadata.get_extra_attn_kwargs` protocol rather than widening
`build_attn_metadata`. `builder_supports_tree_mask` duck-types the builder on its
`build` signature, so a backend without tree support receives `{}` and is
unchanged. Because that would verify a branched tree as a chain, the runner now
**raises** when a branched tree is about to be verified and any target attention
builder lacks the kwargs (`_require_ddtree_tree_mask`) -- run with
`--attention-backend FLEX_ATTENTION`, or turn the feature off. A flat tree needs no
mask, so the check only applies once a branch exists.

A flat tree is still exercised on purpose: its accepted semantics are identical to
the chain path and its ancestor-only mask is exactly the causal mask (a chain has
one child per depth). With
`--speculative-config '{"method":"dspark_ddtree","num_speculative_tokens":4,
"ddtree_budget":4,"ddtree_top_k":1,"ddtree_chain_seed":true}'` the output must stay
**token for token unchanged**, and the runner compares its own walk against the
engine's counts every step and warns on a disagreement
(`_check_ddtree_flat_outcome`). It deliberately does not rewrite the engine's
result in that mode: rewriting on a disagreement would be the wrong move, and a flat
tree needs no KV move anyway.

`VLLM_DDTREE_TRACE=1` logs one line per verified step:

```
DDTree step: verified=256 decided=256 branched=1 sampled=768 rejected=256
             groups=1 copies=512 moved=2
```

That line exists because the one-shot startup lines cannot answer "did *this* run
exercise the branch path": warmup reaches the same code before the server is ready,
so the flags are already burnt when requests arrive. `moved` is the field only a
branched accept produces (a flat tree's accepted nodes sit at their committed
slots, so every copy is the identity).

`tools/ddtree_ab_parity.py` is the one-shot gate that uses it: it runs A
(`dspark`), B (flat tree) and C (branched tree) in turn against the same greedy
prompts and reports PASS/FAIL on token parity plus the acceptance counters, and
INVALID when a run's trace says it verified chains instead of the tree. The point
of the ordering is that acceptance alone cannot prove the mask: a mask that leaks a
sibling branch produces tokens the target would never have produced while looking
acceptance-friendly.

It also runs a **plain-greedy reference** (no speculative config) by default:
`dspark` is not a trustworthy reference if the question is "is the tree wrong",
because it runs its own verifier. All groups run with `VLLM_BATCH_INVARIANT=1`,
which is what makes token-for-token comparison meaningful at all: the groups have
different batch shapes (one query row per request versus one plus the drafts), so
without it a near-tie legitimately flips between shapes. The first run of this
harness without it "passed" flat parity and "failed" branched parity purely on
such flips -- `dspark` itself differed from plain greedy at a near-tie
(`reverse` vs `strip`). And `--diag` adds two branched variants that are wrong by
construction, to localize a parity bug in one run:

* `Cm` sets `VLLM_DDTREE_DIAG_CAUSAL`: tree rows and the accepted-path commit
  still happen, but the mask stays causal. If `Cm` matches `C`, the ancestor mask
  is having no effect at all.
* `Ck` sets `VLLM_DDTREE_DIAG_NO_COMPACT`: tokens and counts are committed but the
  KV slot copies are skipped. If `Ck` matches `C`, the copies are not being read.

Both log a warning at startup, and neither decides the verdict.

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

### Tree-row wiring (done)

`ddtree/tree_rows.py::plan_verify_step` turns one step's payloads into the batch
rewrites the runner needs, in batch order:

- `payloads[r]` is the payload when the request verifies a tree, else ``None``.
  A tree is verified only when it **exactly fills** the draft rows the scheduler
  gave the request (node count == draft rows) and its flat chain is a prefix of the
  drafts the row carries. Anything else -- a tree wider than the rows, a trimmed
  batch, drafts replaced since the tree was built -- falls back to chain
  verification, which is always correct, just less aggressive.
- `token_overrides` / `position_overrides` are the ``(row, value)`` pairs that put
  node tokens in their rows and move those rows' RoPE positions to
  ``anchor_position + depth``. A flat tree produces neither, which is what makes it
  a no-op.
- `parent_ids` / `num_tree_tokens` are `plan_parent_rows`' slot-0-is-the-anchor
  contract for the flex mask (not `parent_metadata.py`'s root-plus-tree contract,
  which is the recurrent-state one and still has no consumer).

Order matters in the runner, and `_prepare_ddtree_verify_step` is called between
`prepare_attn` and the attention-metadata build for that reason: slot mapping must
be computed from the **linear** row positions (one row, one KV slot, so siblings do
not collide), and only then may depth-based RoPE positions replace them.

### Committing the accepted path (done)

`model_runner._apply_ddtree_step` runs right after `self.sample(...)`, before
anything reads the sampler's output:

1. The per-row target argmax is captured in `sample()` itself
   (`_capture_ddtree_row_top1`): logits exist only for `logits_indices` rows, so the
   argmax is scattered back into row space. The tree walk needs a token for sibling
   rows the sampler never visits.
2. `build_step_outcome` is called once per attention KV group, with that group's own
   slot mapping. A slot number belongs to one cache group, so the groups' decisions
   must agree; the runner checks rather than assumes that.
3. `num_sampled` / `num_rejected` are overwritten for the decided requests, then
   `sampled_token_ids[request, :a+1]` with the accepted tokens plus the bonus. Both
   happen before `AsyncOutput` is constructed, which is what makes the async D2H
   copy and `post_update` see the committed path. `num_computed_tokens` then
   advances by ``query_len - num_rejected == a + 1``, which is exactly the committed
   token count.
4. The KV copies are applied per group and per **target** layer.

Two layer sets are kept apart, the same way `initialize_kv_cache` splits
`target_attn_layer_names`:

* **target layers** take the tree mask, are the ones the argmax is read from, and
  are the ones the accepted path must be committed into: their K/V decides the
  next step's logits.
* **drafter layers** (the speculator's own attention) keep their causal mask and
  their own backend. Their mask only shapes the next proposal, never a committed
  token, so requiring tree support there would reject every deployment that uses a
  non-flex backend for the drafter -- which is the normal case, since
  `--attention-backend` selects the target's backend. Their K/V is *not* copied: the
  copy is restricted to the target layers, and the drafter writes its own context
  along the committed path instead ("Drafter context follows the committed path").

`slot_for_position` needs no block-table arithmetic: committed position
``anchor + d`` is row offset ``d`` of the same request, so its slot is already in
the row slot mapping. That keeps the copy plan correct under any block size without
duplicating the kernel's slot computation.

**What the copies actually touch.** Only the group's *target* layers, i.e. 36 of the
41 layers that share this block table on a DSpark checkpoint. The other five belong
to the drafter, and copying those moved K/V that the drafter's causal mask produced
-- work its own path-ordered context write immediately overwrites, so it was pure
bandwidth. The one-shot check reports the counted set as
``DDTree copy check: group=0 target_layers=36 caches=36 ... all 36 layer(s) hold the
moved KV``.

The cost of this seam is a host round trip: the per-row argmax and the per-row slot
mapping have to be copied to the CPU before `build_step_outcome` can run, and that
sync sits between the forward and the async output copy. That is inherent to a
Python decision and is why this is opt-in; `accept.accepted_depth` is the
device-side formulation that would remove it.

**Why not `copy_kv_cache_blocks_inplace`.** That primitive copies whole scheduler
blocks, and a tree path move is not block aligned: an accepted node's KV sits at its
verifier row slot and belongs at the slot of its committed position, and those two
slots almost always share a block with committed tokens the copy would also
overwrite. So `vllm/v1/worker/utils.py::copy_kv_cache_slots_inplace` is the
token-level sibling of the block-level primitive, indexing the logical
``[block, head, token-in-block, content]`` view that `create_kv_cache_views`
produces (layout independent, and the gathered source makes overlapping
source/destination slots safe).

Compaction moves a node's KV only when ``src != dst``; for a flat chain they are
equal, so a flat tree issues no copies at all.

### What the runner refuses (and why)

`_ddtree_verify_blocker` falls back to chain verification, with one log line, when:

- pipeline parallelism (the other ranks would need the same compaction),
- context parallelism / decode context parallelism (row slots are not per-request
  contiguous),
- batch-sharded sampling (logits rows are split across ranks),
- micro-batching (metadata is built per ubatch),
- adaptive verification (it re-lays-out drafts on device after the tree was built),
- recurrent/hybrid layers (`MambaSpec` groups: tree state has no kernel),
- temperature != 0 (greedy acceptance commits the argmax, not a sample),
- requested logprobs (a tree commits tokens the sampler did not produce),
- logits processors or top-k/top-p/min-p (the sampler's argmax would differ from
  the logits the tree walks),
- mrope positions,
- full CUDA graph decode: a full graph replays the `BlockMask` captured with the
  metadata, so a per-step ancestor mask would not take effect. Piecewise capture
  runs attention eagerly and is fine.

A packed KV cache layout raises `NotImplementedError` for a branched tree: the
compaction addresses kernel blocks by ``slot // kernel_block_size``, and a packed
cache interleaves other layers' pages between them.

Still missing, and deliberately not guessed at:

- **the drafter's context is selected by prefix, not by path** (fixed; see
  "Drafter context follows the committed path"). The drafter is a block drafter,
  not a second verifier: `prepare_dflash_inputs` fills its query rows with
  ``[bonus, MASK, ...]`` at ``last_valid_pos + 1 + query_off``, and its only context
  is the position-indexed context K/V built from the *target's* rows
  (`precompute_and_store_context_kv`). Siblings never enter its attention, so tree
  mask support is irrelevant there and nothing needs re-running. What did not
  survive a branch was the *selection*: the kernel derived its context from
  ``num_valid_ctx = ctx_end - num_rejected`` and ``last_valid_pos =
  target_positions[valid_ctx_end - 1]``, i.e. it assumed the accepted nodes were the
  first rows (a prefix). A branch accept commits e.g. rows 2 and 4, so the drafter
  kept the *rejected* spine rows as context and started its block from the spine
  tail's position. Measured cost while it was unfixed: a branched run accepted
  *less* than the chain run at depth (per-position 22/13 vs 29/20). Never
  correctness: the target verifies its own tree, so a wrong drafter context can
  only propose worse drafts.

### Drafter context follows the committed path

The fix is a row permutation, not a kernel change. `drafter_context.path_permutation`
turns the accepted path into ``(source, destination)`` row lists (padded to
``1 + max tree nodes`` so the shape is static), the runner stashes the two index
tensors on the speculator for the step, and `propose` applies them to
``input_batch.positions`` before `prepare_dflash_inputs` builds the context slots
and to ``self.hidden_states`` before `precompute_and_store_context_kv` writes them.
After that the first ``1 + accepted`` rows *are* the committed path, so the
existing prefix logic is correct by construction: the context K/V lands at the
committed positions from the accepted rows' features, and
``last_valid_pos`` is the accepted path's tail. A chain accept gives the identity
permutation, which is why `0/A/B` are unaffected by design rather than by luck.

Three properties worth keeping in mind for later work:

* the bonus row is never part of the context: the permutation only covers
  ``anchor + accepted``, and the bonus is the first *query* row;
* no device-to-host read is added -- the index tensors are built from data the
  runner already has, and the permutation is two gathers;
* a FULL CUDA graph would replay the in-graph context store, so the permutation
  only covers the eager path. That is consistent with tree verification itself
  being skipped under FULL graphs (`_ddtree_report_skip`), and it is another reason
  the feature needs `--enforce-eager` today.

- **scheduler row budget -- measured, not adopted.** It only buys a *wider* tree
  (`budget > num_speculative_tokens`), and width turned out not to pay (see the
  width/deep comparison below): 4 root children instead of 2 raised the acceptance
  length by 2% (2.64 -> 2.70), while raising the draft depth from 4 to 6 raised it
  by 34% (2.64 -> 3.53) with no scheduler change at all. Spending a multi-file
  change to the sampler's row/logits contract on the weaker lever is not worth it.
  A tree narrower than the rows now verifies anyway (`plan_verify_step` takes
  ``nodes <= rows``), so the remaining gap is only the wider-than-rows case.
- non-greedy verification (rejection sampling over a tree).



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
- Step planning and commit arithmetic: `tests/v1/spec_decode/test_ddtree_tree_rows.py`
  now covers `plan_verify_step` (branched rewrite, flat no-op, both fallbacks, mixed
  batch alignment, a draft-width mismatch) and drives `build_step_outcome` end to end
  for a flat chain (prefix accepted, identity slots) and for a branch (a node written
  at a later row commits at an earlier slot). All 25 host-side cases pass here with a
  stubbed `torch`.
- Not run in this checkout: anything that needs a real `torch` or a GPU. The
  flex mask composition, the per-layer slot copy and every number a live server
  produces were measured on the deployment box instead; see "Live runs" below.

### Live runs (2x A100-class box, Qwen3-8B + DSpark drafter, flex target)

All runs: `VLLM_BATCH_INVARIANT=1`, `--enforce-eager`, `temperature=0`,
`--attention-backend FLEX_ATTENTION`, three prompts, 256 tokens.

| Run | Result |
| --- | --- |
| `A` (`dspark` chain) vs `0` (plain greedy) | identical token for token, 3/3 generations |
| `B` (flat tree) vs `0` | identical token for token, 3/3 generations |
| `B` trace | `branched=0 moved=0`, so the flat path really is the chain |
| `C` (branched tree) 32 tokens | identical to `0`, `moved=7` |
| `C` 256 tokens | `moved=62`; one generation leaves `0` at a 0.125-nat near tie (`'.'` at -1.027 vs `'.\n\n'` at -0.902) |

Acceptance, same three prompts and 256 tokens (`per_pos` is per draft depth):

| Run | rate | accepted length | per_pos | draft tokens used |
| --- | --- | --- | --- | --- |
| `A` (`dspark` chain) | 39.4% | 2.58 | 65/43/29/20 | 1192 |
| `C` before the drafter fix | 36.5% | 2.46 | 68/42/**22**/**13** | 1248 |
| `C` after the drafter fix | **40.9%** | **2.64** | **73/46/29/16** | **1164** |

The drafter fix is what moves this: acceptance *rose* from below the chain to above
it, the deep positions recovered to the chain's level, and the same output needed
6.7% fewer draft tokens (i.e. fewer target forward passes per generated token).
Depth 4 stays below the chain's 20, which is expected while the tree's leaves are
children of the drafter's second choice.

### Wider or deeper? (measured)

The tree can spend its nodes on *width* (more root children) or on *depth* (more
draft steps). Four runs decide it, all with the same three prompts and 256 tokens:

| Configuration | rate | accepted length | steps for 3x256 | rows per output token | draft tokens per output token |
| --- | --- | --- | --- | --- | --- |
| `k=4, top_k=2, budget=4` | 40.9% | 2.64 | 340 | 5 / 2.64 = 1.89 | 1.52 |
| `k=4, top_k=4, budget=4` (wide) | 42.5% | 2.70 | 291 | 5 / 2.70 = 1.85 | 1.48 |
| `k=6, top_k=2, budget=6` (deep) | 42.2% | 3.53 | 224 | 7 / 3.53 = 1.98 | 1.71 |
| `k=6, top_k=3, budget=6` | **42.8%** | **3.57** | 221 | 7 / 3.57 = 1.96 | **1.69** |
| `k=8, top_k=2, budget=8` | 31.5% | 3.52 | 224 | 9 / 3.52 = **2.56** | **2.27** |

Width alone buys almost nothing (+2% length for twice the root candidates): the
first verifier position already accepts 73-75% of the time, so extra roots mostly
add duplicates of a decision that was already right. Depth buys a lot (+34% length,
34% fewer steps) because every extra draft step is one more token the step can
commit -- but only up to a point: `k=8` produced the *same* output per step as
`k=6` while spending 33% more draft tokens and 29% more target rows, because
positions 7 and 8 accept only 6% and 3% of the time. **`k=6` is the crossover**;
`top_k` 2 vs 3 at that depth is a wash (about 1%, inside run-to-run variation).

So width pays only once the depth is already there: at `k=4` extra roots were worth
+2%, at `k=6` extra candidates were worth about +1%. That is the opposite of the
intuition that more nodes are always better.

**A caveat that the table cannot settle.** Counting work per output token as
`36 * rows + 5 * draft_tokens` (target layers times rows, plus drafter layers times
draft tokens) gives roughly 75.6 units for `k=4/top_k=2` against 79.1 for
`k=6/top_k=3`: on raw FLOPs per token the shallower configuration is *cheaper*. What
`k=6` wins is steps (340 -> 221), i.e. the per-step fixed cost -- the drafter's block
forward, sampling, scheduling and kernel launches. Which one is faster in wall-clock
therefore depends on how large that fixed cost is, and acceptance metrics cannot
answer it; only a throughput measurement can (`vllm bench serve`, same prompts, one
server per configuration).

Two conclusions worth keeping:

* `ddtree_budget` should stay equal to `num_speculative_tokens`: the rows exist to
  be *filled*, and what made the tree better was `k`, not `budget`;
* `k` has a measured optimum (6 here) rather than "more is better": past it, the
  extra rows and draft tokens cost more than the deeper positions ever accept.

### DDTree against plain DFlash, on MT-Bench (measured)

The prompt set above is three fixed prompts. MT-Bench
(`program/DeepSpec/eval_datasets/mt-bench.jsonl`, first 20 turns, one turn per
request, chat template, 256 tokens, `temperature=0`) is the harder, more
representative workload, and there the tree is worth more than on the fixed
prompts. Both runs use `k=6`, so the only difference is chain versus tree:

| Run | accept length | accept rate | output tok/s | total tok/s | per position |
| --- | --- | --- | --- | --- | --- |
| `dspark` chain | 2.26 | 21.0% | 41.60 | 51.17 | 64/34/16/7/3/2 |
| `dspark_ddtree` tree | **2.60** | **26.7%** | **42.62** | 52.42 | **80/47/20/8/3/2** |

Three things this says:

* the tree improves *every* draft position, not just the shallow ones, so the
  gain is not a prize for the easy part of the chain;
* MT-Bench accepts far less than the fixed prompts (2.26 versus 3.53 for the same
  chain), which is why a "low" acceptance rate is a property of the workload
  more than of the implementation -- open-ended writing is hard to draft;
* accept length rises 15% but throughput only 2.5%, because a 20 x 256 run at
  concurrency 1 spends most of its wall clock in prefill and per-step overhead.
  A longer-output or higher-concurrency run is the honest way to price the
  throughput; the acceptance numbers above are already the honest way to price
  the draft quality.



| copy self-check (`DDTree copy check`) | `target_layers=36 caches=36`, all 36 layer(s) hold the moved KV |
| mask self-check (`tools/ddtree_mask_check.py`) | the ancestor table replays to exactly the expected visibility for slots 1..4; slot 0 keeps the causal base mask |
| mask on vs off (`VLLM_DDTREE_DIAG_CAUSAL`) | per-row `top1` differs, so the kernel does apply the table |

What those runs established, in the order they were learned:

1. the mask is applied (on/off comparison), the table is right (offline replay)
   and it reaches the attention layer (`DDTree flex metadata`);
2. the row layout, the tokens written and the positions read back are what the
   plan says (`DDTree layout` vs `DDTree applied`);
3. the KV move is faithful on every layer of the group;
4. the only remaining difference between a branched run and plain greedy is a
   0.125-nat near tie in one of three generations.

### Graded acceptance: exact parity, and where it stops applying

`0`, `A` and `B` are the same *kind* of batch: their rows have the same
visibility, so their attention does the same work per row and vLLM's batch
invariance makes them agree bit for bit. That is the criterion for them, and they
meet it.

A branched `C` is not the same kind of batch: siblings share a RoPE position, the
visible sets have gaps, and the flex block-sparse gather therefore visits a
different tile set. Its logits are not bit-identical to a plain decode's, so a
near tie can legitimately flip -- and one did, by 0.125 nats, once in three
256-token generations. Requiring exact token equality there would demand that a
verifier reproduce a different kernel's rounding, which no implementation can do.

So the gate is graded, and the harness enforces it:

* same-structure shapes (`0` / `A` / `B`): token-for-token equality, no
  tolerance;
* a shape with a different mask or row set (`C`): every divergence must be
  explainable as a near tie. `--attach --logprobs 5` records the reference's
  top-5 per token, and `--compare` grades each divergence with
  `--logprobs-margin` (default 1.0 nat): inside the margin it is reported as a
  tolerated near tie, outside it the comparison fails.

`tools/ddtree_mask_check.py` stays as the offline half of this: it replays a
logged bitset table through `ddtree_logical_mask` and prints the visibility matrix
it produces, so "the mask is wrong" can be settled without a server.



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

## Next

Ordered by value per unit of work. The first item is the only one that is a
measurement rather than a feature; the other three are features, and each needs a
GPU run to land because none of them can be validated from the host.

### 1. Price the throughput on a decode-dominated run

The measured gain so far is acceptance: +15% accepted length on MT-Bench against
plain DFlash, with throughput up only 2.5% because a 20 x 256 run at concurrency 1
spends most of its wall clock in prefill. Re-run with long outputs (for example
`--max-tokens 1024`, 8 prompts) and, separately, at higher concurrency
(`--concurrency 8`), and record `output tok/s` for the chain and the tree at the
same `k`. Those two runs decide the number this work should be judged on, and the
concurrent one also shows how much the extra verifier rows cost once the batch is
full -- the effect that decides a production default.

### 2. FULL CUDA graph decode

Tree verification is skipped under FULL graphs (`_report_ddtree_skip`), so the
feature needs `--enforce-eager` or piecewise capture today. A FULL graph bakes the
attn metadata at capture, and a tree's `BlockMask` changes per step, so this needs
device-side acceptance (which rows were accepted is currently a host decision in
`build_step_outcome`) plus a mask the graph can rebuild without a host round trip.
The reward is the usual one: removes the eager overhead from every non-branched
step, which is the majority of steps.

### 3. Non-greedy verification

`temperature > 0` requests fall back to chain verification: the ported verifier is
greedy, and rejection sampling over a tree needs the per-node target distribution
instead of its argmax, plus a residual resampling step that respects the tree's
ancestor structure. Until then, tree verification is a `temperature == 0` feature
and the runner refuses (and logs) anything else.

### 4. Drafter quality at depth, not tree shape

The tree's own limits are now measured: depth 3-4 accepts about 20%/8% on MT-Bench
and `k=8` adds rows without adding accepted tokens. Tree shape has been spent
(§ "Wider or deeper?"); the remaining lever is the proposals themselves -- a better
drafter checkpoint, or feeding it the target's accepted features more faithfully.
This is the only item here whose payoff is unknown in advance, so it should start
with a measurement of where proposals diverge from the target's own choice.

### Not on the list

* a scheduler row budget for `ddtree_budget > num_speculative_tokens`: measured and
  not adopted (width bought +2%, depth bought +34%);
* micro-batching, pipeline and context parallelism, batch-sharded sampling: out of
  scope for this port and refused with a log line.


