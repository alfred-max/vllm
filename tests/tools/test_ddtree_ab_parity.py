# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DDTree A/B/C harness's pure helpers.

The harness itself starts servers; these cover the parts that decide what its
verdict means, so a lookup bug cannot report PASS or hide a divergence.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tools.ddtree_ab_parity import (
    Group,
    GroupResult,
    SpecMetrics,
    TraceTotals,
    _compare,
    _compare_by_prompt,
    _divergence_margin,
    _env_prefix,
    _http,
    _load_prompts,
    _parse_args,
    _parse_gpu_used_mib,
    _parse_spec_metrics,
    _parse_trace,
    _payload_result,
    _result_payload,
    _spec_config,
    _trace_problems,
    build_groups,
)

_METRICS_TEXT = """\
# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="m"} 10.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 40.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 24.0
vllm:spec_decode_num_verified_tokens_total{engine="0",model_name="m"} 40.0
vllm:spec_decode_num_accepted_tokens_per_pos_total\
{engine="0",model_name="m",position="0"} 10.0
vllm:spec_decode_num_accepted_tokens_per_pos_total\
{engine="0",model_name="m",position="1"} 8.0
vllm:spec_decode_num_accepted_tokens_per_pos_total\
{engine="0",model_name="m",position="2"} 4.0
vllm:spec_decode_num_accepted_tokens_per_pos_total\
{engine="0",model_name="m",position="3"} 2.0
vllm:spec_decode_num_verified_tokens_per_pos_total\
{engine="0",model_name="m",position="0"} 10.0
vllm:num_requests_running 1.0
"""


def test_parse_spec_metrics_sums_counters_and_positions() -> None:
    metrics = _parse_spec_metrics(_METRICS_TEXT)

    assert metrics is not None
    assert metrics.drafts == 10
    assert metrics.draft_tokens == 40
    assert metrics.accepted == 24
    # The verified per-position counter must not be read as accepted ones.
    assert metrics.accepted_per_pos == {0: 10, 1: 8, 2: 4, 3: 2}
    assert metrics.acceptance_rate == 60.0
    assert metrics.acceptance_length == 3.4
    assert metrics.per_position_rates() == [100.0, 80.0, 40.0, 20.0]


def test_parse_spec_metrics_without_spec_decoding_is_none() -> None:
    assert _parse_spec_metrics("vllm:num_requests_running 1.0\n") is None


def test_delta_is_per_run() -> None:
    before = SpecMetrics(
        drafts=10,
        draft_tokens=40,
        accepted=24,
        accepted_per_pos={0: 10, 1: 8, 2: 4, 3: 2},
    )
    after = SpecMetrics(
        drafts=20,
        draft_tokens=80,
        accepted=40,
        accepted_per_pos={0: 20, 1: 12, 2: 6, 3: 2},
    )

    delta = after.delta(before)

    # Only this run's counters count, so the pre-run numbers cancel out.
    assert delta.drafts == 10
    assert delta.draft_tokens == 40
    assert delta.accepted == 16
    assert delta.acceptance_rate == 40.0
    assert delta.per_position_rates() == [100.0, 40.0, 20.0, 0.0]


def test_spec_config_carries_ddtree_knobs_only_for_ddtree() -> None:
    dspark_group, flat_group, branched_group = build_groups(include_baseline=False)
    dspark = json.loads(_spec_config(dspark_group, "/draft", 4, 4))
    flat = json.loads(_spec_config(flat_group, "/draft", 4, 6))
    branched = json.loads(_spec_config(branched_group, "/draft", 4, 6))

    assert dspark == {
        "model": "/draft",
        "method": "dspark",
        "num_speculative_tokens": 4,
    }
    assert flat["method"] == "dspark_ddtree"
    assert (flat["ddtree_top_k"], flat["ddtree_chain_seed"]) == (1, True)
    assert branched["ddtree_top_k"] == 2
    assert branched["ddtree_chain_seed"] is False
    assert branched["ddtree_budget"] == 6


def test_plain_greedy_reference_has_no_speculative_config() -> None:
    baseline, *_rest = build_groups(include_baseline=True)

    assert baseline.name == "0"
    assert baseline.method == ""
    assert baseline.expect_branched is None
    # No --speculative-config at all: plain greedy is the only reference that
    # does not depend on a verifier being right.
    assert _spec_config(baseline, "/draft", 4, 4) is None


def _result(name: str, texts: list[str], finish: list[str], problems=None):
    return GroupResult(
        group=Group(name, "dspark_ddtree", top_k=2, chain_seed=False),
        texts=texts,
        finish_reasons=finish,
        metrics=None,
        trace=TraceTotals(),
        log_path=Path(f"/tmp/server_{name}.log"),
        problems=list(problems or []),
        warnings=[],
    )


def test_compare_reports_divergence_with_context() -> None:
    baseline = _result("A", ["hello world"], ["stop"])
    other = _result("C", ["hello there"], ["stop"])

    problems = _compare(baseline, other, ["prompt"])

    assert len(problems) == 1
    assert "prompt 0 trial 0" in problems[0]
    assert "diverges at char 6" in problems[0]


def test_compare_flags_a_finish_reason_difference() -> None:
    baseline = _result("A", ["same"], ["stop"])
    other = _result("C", ["same"], ["length"])

    problems = _compare(baseline, other, ["prompt"])

    assert len(problems) == 1
    assert "finish_reason" in problems[0]


def test_compare_passes_identical_runs() -> None:
    baseline = _result("A", ["a", "b"], ["stop", "stop"])
    other = _result("C", ["a", "b"], ["stop", "stop"])

    assert _compare(baseline, other, ["p0", "p1"]) == []


def test_groups_gate_each_run_on_its_own_trace() -> None:
    baseline, flat, branched = build_groups(include_baseline=False)

    # The dspark baseline must not verify trees, a flat run must not branch, and a
    # branched run must both branch and move KV for an accepted path.
    assert baseline.expect_branched is None
    assert flat.expect_branched is False
    assert branched.expect_branched is True
    for group in (flat, branched):
        assert "DDTree tree verification inactive" in group.must_not_contain
        assert "DDTree flat tree disagreement" in group.must_not_contain


_LOG = """\
INFO DDTree step: verified=256 decided=256 branched=1 sampled=768 rejected=256 \
groups=1 copies=512 moved=2
INFO DDTree step: verified=256 decided=256 branched=1 sampled=1024 rejected=0 \
groups=1 copies=512 moved=0
INFO DDTree step: verified=0 decided=0 branched=0 sampled=0 rejected=0 \
groups=0 copies=0 moved=0
INFO DDTree: every tree this step is flat
"""


def test_parse_trace_counts_branched_steps_and_moves() -> None:
    trace = _parse_trace(_LOG)

    # The verified=0 line is not a verified step, and the one-shot line is not a
    # trace line at all.
    assert trace.steps == 2
    assert trace.branched_steps == 2
    assert trace.samples == 768 + 1024
    assert trace.copies == 1024
    assert trace.moved == 2


def test_parse_trace_without_verification_is_empty() -> None:
    trace = _parse_trace("INFO DDTree: every tree this step is flat\n")

    assert trace.steps == 0
    assert trace.branched_steps == 0
    assert trace.moved == 0


def test_load_prompts_reads_json_and_plain_text(tmp_path) -> None:
    json_path = tmp_path / "prompts.json"
    json_path.write_text(json.dumps(["one", "two"]))
    text_path = tmp_path / "prompts.txt"
    text_path.write_text("one\n\ntwo\n")

    assert _load_prompts(str(json_path)) == ["one", "two"]
    assert _load_prompts(str(text_path)) == ["one", "two"]


def test_acceptance_metrics_are_none_without_drafts() -> None:
    empty = SpecMetrics()

    assert empty.acceptance_rate is None
    assert empty.acceptance_length is None
    assert empty.per_position_rates() == []


def test_diag_variants_carry_their_switch() -> None:
    groups = build_groups(include_baseline=False, include_diag=True)
    by_name = {group.name: group for group in groups}

    assert [group.name for group in groups] == ["A", "B", "C", "Cm", "Ck"]
    # The normal branched run carries no diagnostic switch; each variant carries
    # exactly its own.
    assert set(_env_prefix(by_name["C"], None)) == {
        "VLLM_BATCH_INVARIANT",
        "VLLM_DDTREE_VERIFY_TREE",
        "VLLM_DDTREE_TRACE",
    }
    assert _env_prefix(by_name["Cm"], None)["VLLM_DDTREE_DIAG_CAUSAL"] == "1"
    assert _env_prefix(by_name["Ck"], None)["VLLM_DDTREE_DIAG_NO_COMPACT"] == "1"
    assert "VLLM_DDTREE_DIAG_NO_COMPACT" not in _env_prefix(by_name["Cm"], None)


def test_env_prefix_carries_the_gpu_and_the_ddtree_flags() -> None:
    baseline, flat, _branched = build_groups(include_baseline=False)

    assert _env_prefix(baseline, None, batch_invariant=False) == {}
    assert _env_prefix(baseline, "1", batch_invariant=False) == {
        "CUDA_VISIBLE_DEVICES": "1"
    }
    assert _env_prefix(flat, "2,3", batch_invariant=False) == {
        "CUDA_VISIBLE_DEVICES": "2,3",
        "VLLM_DDTREE_VERIFY_TREE": "1",
        "VLLM_DDTREE_TRACE": "1",
    }


def test_batch_invariance_is_on_by_default() -> None:
    """Cross-shape token parity is only meaningful with it.

    Plain greedy runs one query row per request and a speculative step runs one
    plus the drafts; without batch invariance a near-tie can flip between the two
    shapes and the harness reports a parity failure that is not a bug.
    """

    baseline, flat, _branched = build_groups(include_baseline=False)

    assert _env_prefix(baseline, None)["VLLM_BATCH_INVARIANT"] == "1"
    assert _env_prefix(flat, None)["VLLM_BATCH_INVARIANT"] == "1"
    assert "VLLM_BATCH_INVARIANT" not in _env_prefix(
        flat, None, batch_invariant=False
    )


def test_gpu_used_memory_sums_the_selected_devices() -> None:
    """The settle check is only as good as this number.

    `nvidia-smi -i 2,3 --query-gpu=memory.used --format=csv,noheader,nounits`
    prints one bare number per device.
    """

    assert _parse_gpu_used_mib("1024\n") == 1024
    assert _parse_gpu_used_mib("1024\n2048\n") == 3072
    # Unreadable output means "no measurement", not "zero bytes in use".
    assert _parse_gpu_used_mib("") is None
    assert _parse_gpu_used_mib("N/A\n") is None


def test_saved_run_round_trips_through_json() -> None:
    """A file written by one shell must say the same thing when compared later.

    The manual workflow saves each run and compares them in a separate command,
    so losing the trace or the per-position counts would silently weaken the
    verdict.
    """

    args = _parse_args(["--attach", "http://x", "--label", "C", "--out", "c.json"])
    result = GroupResult(
        group=Group("C", "attached"),
        texts=["abc"],
        finish_reasons=["length"],
        metrics=SpecMetrics(
            drafts=4, draft_tokens=16, accepted=5, accepted_per_pos={0: 4, 1: 1}
        ),
        trace=TraceTotals(steps=3, branched_steps=2, copies=6, moved=1),
        log_path=Path("<attached>"),
        problems=[],
        warnings=[],
    )

    payload = json.loads(json.dumps(_result_payload(args, ["p"], result)))
    back = _payload_result(payload)

    assert back.texts == ["abc"]
    assert back.finish_reasons == ["length"]
    assert back.trace.steps == 3 and back.trace.branched_steps == 2
    assert back.metrics is not None
    assert back.metrics.accepted_per_pos == {0: 4, 1: 1}
    assert payload["max_tokens"] == args.max_tokens


def test_trace_expectations_catch_a_run_that_did_not_do_its_job() -> None:
    flat = TraceTotals(steps=5, branched_steps=0, copies=10, moved=0)
    branched = TraceTotals(steps=5, branched_steps=2, copies=10, moved=2)
    plain = TraceTotals()

    assert _trace_problems(plain, "none") == []
    assert _trace_problems(flat, "flat") == []
    assert _trace_problems(branched, "branched") == []
    # A flat run that never verified a tree, and a branched run that never
    # branched, both prove nothing about the code under test.
    assert _trace_problems(plain, "flat")
    assert _trace_problems(flat, "branched")
    assert _trace_problems(branched, "flat")
    assert _trace_problems(branched, "none")


def test_no_trace_says_which_of_three_causes_it_was() -> None:
    """A missing trace means the run proves nothing, and why matters.

    B equals A trivially when the tree path is off, so "no DDTree step" must send
    the operator to the right fix instead of reading as a memory or port problem.
    """

    none = TraceTotals()
    skip = "INFO DDTree tree verification inactive: cudagraph mode FULL."
    assert "VLLM_DDTREE_VERIFY_TREE" in _trace_problems(none, "flat", skip)[0]
    assert "--server-log" in _trace_problems(none, "flat", "")[0]
    plain = "INFO Started server process [123]\nINFO Application startup complete."
    assert "VLLM_DDTREE" in _trace_problems(none, "flat", plain)[0]
    other = "INFO DDTree attn metadata built"
    assert "VLLM_DDTREE_TRACE" in _trace_problems(none, "flat", other)[0]


def test_comparing_runs_with_different_prompt_sets_aligns_by_prompt() -> None:
    """Saved runs are compared after the fact, and they need not cover the same
    prompts: comparing by position then pits one prompt against another.
    """

    three = _result("A", ["sky", "palindrome", "primes"], ["x", "y", "z"])
    one = _result("C2", ["primes"], ["z"])
    problems, notes, shared, _divergences = _compare_by_prompt(
        three, ["sky", "palindrome", "primes"], one, ["primes"]
    )

    assert problems == []
    assert shared == 1
    assert any("only in A" in note for note in notes)


def test_comparing_runs_with_disjoint_prompts_shares_nothing() -> None:
    left = _result("A", ["sky"], ["x"])
    right = _result("B", ["primes"], ["x"])

    problems, _notes, shared, _divergences = _compare_by_prompt(
        left, ["sky"], right, ["primes"]
    )

    assert problems == []
    assert shared == 0


def test_a_truncated_run_is_a_prefix_match_not_a_divergence() -> None:
    """A shorter max_tokens is not a difference: the texts agree as far as both ran.

    The earlier crash-and-misread pair: C2 ran 32 tokens against a 256-token
    reference and was reported as diverging exactly where it stopped.
    """

    long_run = _result("0", ["Finally, explain how to determine"], ["length"])
    short_run = _result("C2", ["Finally,"], ["length"])

    problems, notes, shared, _divergences = _compare_by_prompt(
        long_run, ["p"], short_run, ["p"]
    )

    assert problems == []
    assert shared == 1
    assert any("prefix" in note for note in notes)


def test_a_near_tie_divergence_is_graded_by_the_reference_logprobs() -> None:
    """A verifier's logits are not bit-identical to a plain decode's.

    Without this number "the tree committed a token greedy would never pick" and
    "it picked the second choice by 0.1 nats" read the same, and only the first
    means the tree read the wrong KV.
    """

    reference = "should return True.\n\nTo solve the problem"
    candidate = "should return True. The function should not"
    logprobs = {
        "tokens": ["should", " return", " True", ".\n\n", "To"],
        "top_logprobs": [
            {"should": -0.125},
            {" return": -0.576},
            {" True": -0.0},
            {".\n\n": -0.902, ".": -1.027, ".\n": -1.777},
            {"To": -1.204, "The": -2.829},
        ],
    }

    margin, detail = _divergence_margin(logprobs, reference, candidate)

    assert margin is not None
    assert 0.1 < margin < 0.2, margin
    assert "'.'" in detail and "'.\\n\\n'" in detail


def test_a_divergence_without_reference_logprobs_is_not_graded() -> None:
    reference = "abc"
    candidate = "abd"

    assert _divergence_margin(None, reference, candidate) == (None, "")
    assert _divergence_margin({"tokens": [], "top_logprobs": []}, "abc", "abd") == (
        None,
        "",
    )


class _Ok(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b'{"data": []}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def test_http_ignores_environment_proxies(monkeypatch) -> None:
    """A proxy in the environment must not swallow the loopback readiness probe.

    It did once: the server was up and answering, every probe went to the proxy,
    and the harness reported the server as never ready.
    """

    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", "http://10.255.255.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://10.255.255.1:9")
    monkeypatch.setenv("all_proxy", "http://10.255.255.1:9")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Ok)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, body = _http(
            f"http://127.0.0.1:{server.server_port}/health", timeout=5.0
        )
    finally:
        server.shutdown()
        server.server_close()

    assert status == 200
    assert b"data" in body
