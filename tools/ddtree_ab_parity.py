# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""One-shot A/B/C gate for DDTree tree verification.

Runs three servers in turn against the same prompts, all greedy:

* ``A`` -- ``method="dspark"``: the drafter's own chain verification, the control.
* ``B`` -- ``method="dspark_ddtree"`` with ``top_k=1, chain_seed=true``: a flat
  tree, which must reproduce ``A`` token for token.
* ``C`` -- ``method="dspark_ddtree"`` with ``top_k=2, chain_seed=false``: a
  branched tree, which is the configuration that runs the ancestor-only mask and
  the accepted-path KV move.

Why token parity first, and acceptance rates second: a mask that leaks a sibling
branch hands a query the wrong KV, after which the tree walk happily accepts
tokens the target would never have produced. Acceptance looks good and the output
is wrong. So parity is the gate; acceptance only says whether the tree pays.

Each run is also gated on its own server log: a run whose log shows the branched
path was skipped (full CUDA graphs, non-greedy sampling, ...) is reported as
INVALID rather than PASSED.

Run it on the machine that will serve the model (it starts real servers):

    python tools/ddtree_ab_parity.py \
        --model /path/to/target \
        --draft /path/to/dspark_draft \
        --max-tokens 256

On a shared box, pin the run to a free card with `--gpu 1` (or `--gpu 2,3`): it
becomes `CUDA_VISIBLE_DEVICES` for every server, and the free-memory preflight
then inspects only those devices.

Exit codes: 0 all gates passed, 1 parity mismatch, 2 a run did not exercise its
path, 3 infrastructure failure.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PROMPTS = (
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that checks whether a string is a palindrome.",
    "List the first ten prime numbers and say how you know they are prime.",
)
# Why a group's run is void rather than failed: tree verification did not happen.
SKIP_MARKER = "DDTree tree verification inactive"
MISMATCH_MARKER = "DDTree flat tree disagreement"
# A group starts only once the GPU's used memory has been this still for this
# long, so vLLM's memory profiling does not see memory appear or disappear.
_MEMORY_SETTLE_SECONDS = 5.0
_MEMORY_SETTLE_MIB = 256
_MEMORY_SETTLE_TIMEOUT = 120.0
# `VLLM_DDTREE_TRACE=1` makes the runner log one of these per verified step.
TRACE_RE = re.compile(
    r"DDTree step: verified=(\d+) decided=(\d+) branched=(\d+) sampled=(\d+) "
    r"rejected=(\d+) groups=(\d+) copies=(\d+) moved=(\d+)"
)


@dataclass(frozen=True)
class Group:
    """One server configuration to compare.

    `method` empty means no speculative config at all: plain greedy decoding,
    which is the only reference that does not depend on a verifier being right.

    `expect_branched` is what the per-step trace must show for the run to count:
    None for a run that must not verify trees at all, False for a flat tree (no
    branched step, no accepted-path KV move), True for a branched one (at least
    one branched step, and at least one KV move).
    """

    name: str
    method: str
    top_k: int | None = None
    chain_seed: bool = True
    expect_branched: bool | None = None
    must_not_contain: tuple[str, ...] = (MISMATCH_MARKER,)
    # Diagnostic switch for this run only: "causal" or "no-compact". Both make a
    # branched run wrong by construction; they exist to localize a bug.
    diag: str | None = None


# Diagnostic env var per `Group.diag` value.
_DIAG_ENV = {
    "causal": "VLLM_DDTREE_DIAG_CAUSAL",
    "no-compact": "VLLM_DDTREE_DIAG_NO_COMPACT",
}


def build_groups(
    include_baseline: bool, include_diag: bool = False
) -> tuple[Group, ...]:
    """The runs to compare, plain-greedy reference first when asked for.

    With `include_diag`, two extra branched runs bracket the normal one: one with
    the causal mask (so the ancestor mask cannot matter) and one that skips the
    KV slot copies. Comparing all three against the plain-greedy reference says
    which of the two the branched path gets wrong.
    """

    groups = [
        Group("A", "dspark"),
        Group(
            "B",
            "dspark_ddtree",
            top_k=1,
            chain_seed=True,
            expect_branched=False,
            must_not_contain=(MISMATCH_MARKER, SKIP_MARKER),
        ),
        Group(
            "C",
            "dspark_ddtree",
            top_k=2,
            chain_seed=False,
            expect_branched=True,
            must_not_contain=(MISMATCH_MARKER, SKIP_MARKER),
        ),
    ]
    if include_diag:
        groups.append(
            Group(
                "Cm",
                "dspark_ddtree",
                top_k=2,
                chain_seed=False,
                expect_branched=True,
                must_not_contain=(MISMATCH_MARKER,),
                diag="causal",
            )
        )
        groups.append(
            Group(
                "Ck",
                "dspark_ddtree",
                top_k=2,
                chain_seed=False,
                expect_branched=True,
                must_not_contain=(MISMATCH_MARKER,),
                diag="no-compact",
            )
        )
    if include_baseline:
        groups.insert(0, Group("0", ""))
    return tuple(groups)


@dataclass
class TraceTotals:
    """What the per-step trace says a run actually did."""

    steps: int = 0
    branched_steps: int = 0
    samples: int = 0
    rejected: int = 0
    copies: int = 0
    moved: int = 0

    def add(self, match: "re.Match[str]") -> None:
        verified, _decided, branched, sampled, rejected, _groups, copies, moved = (
            int(value) for value in match.groups()
        )
        if verified <= 0:
            return
        self.steps += 1
        self.branched_steps += int(branched > 0)
        self.samples += sampled
        self.rejected += rejected
        self.copies += copies
        self.moved += moved


def _parse_trace(text: str) -> TraceTotals:
    totals = TraceTotals()
    for line in text.splitlines():
        match = TRACE_RE.search(line)
        if match:
            totals.add(match)
    return totals


@dataclass
class SpecMetrics:
    """Speculative-decoding counters scraped from `/metrics`."""

    drafts: int = 0
    draft_tokens: int = 0
    accepted: int = 0
    accepted_per_pos: dict[int, int] = field(default_factory=dict)

    def delta(self, before: "SpecMetrics") -> "SpecMetrics":
        positions = set(self.accepted_per_pos) | set(before.accepted_per_pos)
        return SpecMetrics(
            drafts=self.drafts - before.drafts,
            draft_tokens=self.draft_tokens - before.draft_tokens,
            accepted=self.accepted - before.accepted,
            accepted_per_pos={
                pos: self.accepted_per_pos.get(pos, 0)
                - before.accepted_per_pos.get(pos, 0)
                for pos in positions
            },
        )

    @property
    def acceptance_rate(self) -> float | None:
        if self.draft_tokens <= 0:
            return None
        return 100.0 * self.accepted / self.draft_tokens

    @property
    def acceptance_length(self) -> float | None:
        if self.drafts <= 0:
            return None
        return 1.0 + self.accepted / self.drafts

    def per_position_rates(self) -> list[float]:
        if self.drafts <= 0:
            return []
        return [
            100.0 * self.accepted_per_pos.get(pos, 0) / self.drafts
            for pos in sorted(self.accepted_per_pos)
        ]


@dataclass
class GroupResult:
    """What one server run produced."""

    group: Group
    texts: list[str]
    finish_reasons: list[str]
    metrics: SpecMetrics | None
    trace: TraceTotals
    log_path: Path
    problems: list[str]
    warnings: list[str]
    # Per-generation `choices[0].logprobs` when the run asked for them; only a
    # run without a verifier may, and it is what tells a near-tie apart from a
    # wrong KV read.
    logprobs: list[dict | None] = field(default_factory=list)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# This harness only ever talks to a server it started on loopback. `urlopen`
# honours http_proxy-style variables by default, and a proxy in the environment
# then swallows those requests -- which looks exactly like a server that never
# becomes ready.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http(
    url: str, payload: dict | None = None, timeout: float = 600.0
) -> tuple[int, bytes]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with _OPENER.open(req, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _spec_config(
    group: Group, draft: str, num_speculative_tokens: int, budget: int
) -> str | None:
    """The `--speculative-config` for one group, or None for plain greedy."""

    if not group.method:
        return None
    config: dict[str, object] = {
        "model": draft,
        "method": group.method,
        "num_speculative_tokens": num_speculative_tokens,
    }
    if group.top_k is not None:
        config.update(
            {
                "ddtree_budget": budget,
                "ddtree_top_k": group.top_k,
                "ddtree_chain_seed": group.chain_seed,
            }
        )
    return json.dumps(config)


def _server_command(
    args: argparse.Namespace, spec_config: str | None, port: int
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        args.model,
        "--served-model-name",
        args.served_model_name,
        "--port",
        str(port),
        "--attention-backend",
        args.attention_backend,
    ]
    if spec_config is not None:
        command += ["--speculative-config", spec_config]
    command += args.server_arg
    if not args.no_enforce_eager:
        command.append("--enforce-eager")
    return command


def _shell(command: list[str], env_extra: dict[str, str]) -> str:
    """The command as a copy-pasteable shell line (POSIX quoting)."""

    prefix = "".join(f"{key}={value} " for key, value in env_extra.items())
    return prefix + " ".join(shlex.quote(part) for part in command)


# Startup failures that leave the launcher process alive, so waiting for it to
# exit (or for /health) would spin until the timeout with no explanation.
FATAL_MARKERS = (
    "Engine core initialization failed",
    "EngineCore failed to start",
    "CUDA out of memory",
    "Address already in use",
    "Traceback (most recent call last)",
)


def _wait_ready(
    base_url: str,
    timeout: float,
    process: subprocess.Popen,
    log_path: Path,
    served_model_name: str,
    stall_timeout: float,
    model_fallback_after: float = 120.0,
) -> None:
    """Block until the server can answer for the served model.

    Readiness is checked two ways because a server can be up in one sense and not
    the other: `/health` is 200 only when the engine client answers, while
    `/v1/models` becomes available earlier. Waiting on `/health` alone left an
    earlier run spinning for its whole timeout with an API server that was plainly
    serving and an engine core that never logged anything.

    Everything that makes this wait opaque is reported as it happens: the last
    HTTP status, the last log line, a stalled-log warning, and the failure markers
    that leave the launcher alive while the engine is dead.
    """

    started = time.time()
    deadline = started + timeout
    next_report = started + 15.0
    last_status: int | str = "no response"
    last_size = -1
    last_change = started
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"server exited with {process.returncode} before becoming ready"
                f"\n{_tail(log_path, 40)}"
            )
        log_text = _read_log(log_path)
        size = len(log_text)
        if size != last_size:
            last_size = size
            last_change = time.time()
        for marker in FATAL_MARKERS:
            if marker in log_text:
                raise RuntimeError(
                    f"server failed during startup ({marker})\n"
                    f"{_tail(log_path, 40)}"
                )

        try:
            status, _ = _http(f"{base_url}/health", timeout=5.0)
            last_status = status
            if status == 200:
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            # Distinguish "the HTTP server is not up yet" (normal while weights
            # load) from a real probe failure: the bare 'Connection refused' in
            # an error message reads like a failure and was mistaken for one.
            reason = getattr(exc, "reason", exc)
            # `ConnectionRefusedError` on Linux; some platforms report a
            # timeout for a port nothing listens on, so match the text too.
            if isinstance(reason, ConnectionRefusedError) or "refused" in str(
                reason
            ).lower():
                last_status = "not listening yet"
            else:
                last_status = f"failed ({type(exc).__name__}: {exc})"[:160]

        elapsed = time.time() - started
        if elapsed >= model_fallback_after:
            # The model list can answer before /health does; a 200 that names the
            # served model is enough to start sending requests.
            try:
                status, body = _http(f"{base_url}/v1/models", timeout=5.0)
                if status == 200 and served_model_name in body.decode(
                    errors="replace"
                ):
                    return
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass

        now = time.time()
        if stall_timeout > 0 and now - last_change > stall_timeout:
            raise RuntimeError(
                f"no new log output for {now - last_change:.0f}s while waiting "
                f"for {base_url} (health={last_status}, last line: "
                f"{_last_line(log_text) or '<none yet>'})\n{_tail(log_path, 40)}"
            )
        if now >= next_report:
            next_report = now + 15.0
            print(
                f"    waiting for {base_url} ({elapsed:.0f}s) "
                f"health={last_status} silent_for={now - last_change:.0f}s "
                f"last log: {_last_line(log_text) or '<none yet>'}"
            )
        time.sleep(2.0)
    raise RuntimeError(
        f"server did not become ready within {timeout:.0f}s "
        f"(health={last_status}); last log lines:"
        f"\n{_tail(log_path, 40)}"
    )


def _read_log(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _last_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped[-160:]
    return ""


def _tail(path: Path, lines: int) -> str:
    try:
        text = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(text[-lines:])


def _stop(process: subprocess.Popen, timeout: float) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            # vLLM runs the engine core in its own process; take the group down.
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        else:
            process.terminate()
        process.wait(timeout=timeout)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def _parse_spec_metrics(text: str) -> SpecMetrics | None:
    """Sum the Prometheus spec-decoding counters in `text`.

    Names follow `SpecDecodingProm`: one counter per draft, per draft token, per
    accepted token, plus a per-position accepted-token counter labelled
    `position`. Returns None when the exposition carries none of them, i.e. the
    server does not report spec decoding at all.
    """

    metrics = SpecMetrics()
    found = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or not line.startswith("vllm:spec"):
            continue
        parts = line.split(None, 1)
        name = parts[0].split("{")[0]
        if not name.endswith("_total"):
            continue
        try:
            value = int(float(parts[-1]))
        except (IndexError, ValueError):
            continue
        found = True
        if "num_drafts" in name:
            metrics.drafts += value
        elif "num_draft_tokens" in name:
            metrics.draft_tokens += value
        elif "num_accepted_tokens_per_pos" in name:
            match = re.search(r'position="(\d+)"', line)
            if match:
                pos = int(match.group(1))
                metrics.accepted_per_pos[pos] = (
                    metrics.accepted_per_pos.get(pos, 0) + value
                )
        elif "num_accepted_tokens" in name:
            metrics.accepted += value
    return metrics if found else None


def _fetch_spec_metrics(base_url: str) -> SpecMetrics | None:
    try:
        status, body = _http(f"{base_url}/metrics", timeout=60.0)
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return None
    if status != 200:
        return None
    return _parse_spec_metrics(body.decode(errors="replace"))


def _complete(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    ignore_eos: bool,
    timeout: float,
    logprobs: int = 0,
) -> tuple[str, str, dict | None]:
    payload: dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    if logprobs > 0:
        payload["logprobs"] = logprobs
    status, body = _http(f"{base_url}/v1/completions", payload, timeout=timeout)
    if status != 200:
        raise RuntimeError(
            f"completion failed with {status}: {body.decode(errors='replace')[:500]}"
        )
    choice = json.loads(body)["choices"][0]
    return (
        choice["text"],
        str(choice.get("finish_reason")),
        choice.get("logprobs"),
    )


def _parse_gpu_used_mib(text: str) -> int | None:
    """Sum `memory.used` (MiB) from `nvidia-smi --format=csv,noheader,nounits`."""

    total = 0
    found = False
    for line in text.splitlines():
        digits = re.sub(r"[^0-9]", "", line)
        if not digits:
            continue
        total += int(digits)
        found = True
    return total if found else None


def _query_gpu_used_mib(devices: str) -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                devices,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return _parse_gpu_used_mib(result.stdout)


def _wait_for_stable_gpu_memory(gpus: str | None) -> None:
    """Wait until the GPU's used memory stops moving, before vLLM profiles it.

    vLLM asserts that free memory does not *increase* while it profiles: it sizes
    the KV cache from `initial_free - after_free`, so a process releasing memory
    mid-profile makes that difference too small and the cache too big. A group
    that starts before the previous server has fully let go of its memory hits
    exactly that assert, which reads like a memory bug and is not one.
    """

    if shutil.which("nvidia-smi") is None:
        return
    devices = gpus or "0"
    started = time.time()
    last: int | None = None
    stable_since = started
    while time.time() - started < _MEMORY_SETTLE_TIMEOUT:
        used = _query_gpu_used_mib(devices)
        now = time.time()
        if used is None:
            return
        if last is None or abs(used - last) > _MEMORY_SETTLE_MIB:
            last = used
            stable_since = now
        elif now - stable_since >= _MEMORY_SETTLE_SECONDS:
            waited = now - started
            if waited > 2.0:
                print(f"  GPU {devices} memory settled after {waited:.0f}s")
            return
        time.sleep(1.0)
    print(
        f"  warning: GPU {devices} memory kept changing for "
        f"{_MEMORY_SETTLE_TIMEOUT:.0f}s; vLLM may fail its memory profiling"
    )


def _env_prefix(
    group: Group, gpus: str | None, batch_invariant: bool = True
) -> dict[str, str]:
    """Environment for one run, and what the printed command line shows.

    `VLLM_BATCH_INVARIANT` is on by default: the groups run different batch
    shapes (plain greedy has one query row per request, a speculative step has
    one plus the drafts), and without it a near-tie can legitimately flip between
    shapes. That makes token-for-token equality untestable -- an earlier run
    "passed" flat parity and "failed" branched parity purely on such flips.
    """

    prefix: dict[str, str] = {}
    if gpus:
        prefix["CUDA_VISIBLE_DEVICES"] = gpus
    if batch_invariant:
        prefix["VLLM_BATCH_INVARIANT"] = "1"
    if group.method == "dspark_ddtree":
        prefix["VLLM_DDTREE_VERIFY_TREE"] = "1"
        prefix["VLLM_DDTREE_TRACE"] = "1"
    if group.diag is not None:
        prefix[_DIAG_ENV[group.diag]] = "1"
    return prefix


def _run_group(
    args: argparse.Namespace,
    group: Group,
    prompts: list[str],
    log_dir: Path,
) -> GroupResult:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    spec_config = _spec_config(
        group, args.draft, args.num_speculative_tokens, args.budget
    )
    command = _server_command(args, spec_config, port)
    env = dict(os.environ)
    # The baseline verifies no trees, so tracing it would only add noise.
    if group.method == "dspark_ddtree":
        env["VLLM_DDTREE_VERIFY_TREE"] = "1"
        env["VLLM_DDTREE_TRACE"] = "1"
    else:
        env.pop("VLLM_DDTREE_VERIFY_TREE", None)
        env.pop("VLLM_DDTREE_TRACE", None)
    for name in _DIAG_ENV.values():
        env.pop(name, None)
    if args.gpu:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env_prefix = _env_prefix(group, args.gpu, batch_invariant=args.batch_invariant)
    env.update(env_prefix)

    log_path = log_dir / f"server_{group.name}.log"
    variant = group.method or "no speculative config"
    if group.top_k is not None:
        variant += f" top_k={group.top_k} chain_seed={group.chain_seed}"
    if group.diag is not None:
        variant += f" [diag {group.diag}]"
    print(f"\n=== {group.name}: {variant}")
    print(f"    {_shell(command, env_prefix)}")

    ready_offset = 0
    before: SpecMetrics | None = None
    after: SpecMetrics | None = None
    texts: list[str] = []
    finish_reasons: list[str] = []
    _wait_for_stable_gpu_memory(args.gpu)
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=(os.name == "posix"),
        )
        try:
            _wait_ready(
                base_url,
                args.startup_timeout,
                process,
                log_path,
                args.served_model_name,
                args.stall_timeout,
            )
            ready_offset = log_path.stat().st_size
            before = _fetch_spec_metrics(base_url)
            for _trial in range(args.trials):
                for index, prompt in enumerate(prompts):
                    text, finish, _logprobs = _complete(
                        base_url,
                        args.served_model_name,
                        prompt,
                        args.max_tokens,
                        args.ignore_eos,
                        args.request_timeout,
                    )
                    texts.append(text)
                    finish_reasons.append(finish)
                    print(
                        f"    [{len(texts):2d}/{len(prompts) * args.trials}] "
                        f"prompt {index} -> {len(text)} char(s), {finish}"
                    )
            after = _fetch_spec_metrics(base_url)
        finally:
            _stop(process, args.shutdown_timeout)

    metrics: SpecMetrics | None = None
    if before is not None and after is not None:
        metrics = after.delta(before)

    log_text = log_path.read_text(errors="replace")
    post_startup = log_text[ready_offset:] if ready_offset else log_text
    problems: list[str] = []
    warnings: list[str] = []
    for marker in group.must_not_contain:
        for line in post_startup.splitlines():
            if marker in line:
                problems.append(f"server log reported {line.strip()!r}")
                break

    trace = _parse_trace(post_startup)
    if group.expect_branched is None:
        if trace.steps:
            warnings.append(
                f"the baseline logged {trace.steps} DDTree step(s); it should "
                "not verify trees at all"
            )
    elif trace.steps == 0:
        problems.append(
            "no 'DDTree step:' line after startup, so nothing was verified as a "
            "tree even though VLLM_DDTREE_TRACE=1"
        )
    elif group.expect_branched and trace.branched_steps == 0:
        problems.append(
            f"{trace.steps} traced step(s) but none branched; this run verified "
            "chains, not the tree mask"
        )
    elif group.expect_branched and trace.moved == 0:
        problems.append(
            f"{trace.branched_steps} branched step(s) committed no KV move, so "
            "the accepted path never left the spine"
        )
    elif not group.expect_branched and trace.branched_steps:
        problems.append(
            f"{trace.branched_steps} step(s) branched in a flat-tree run"
        )
    elif not group.expect_branched and trace.moved:
        problems.append(f"a flat-tree run moved {trace.moved} KV slot(s)")

    return GroupResult(
        group=group,
        texts=texts,
        finish_reasons=finish_reasons,
        metrics=metrics,
        trace=trace,
        log_path=log_path,
        problems=problems,
        warnings=warnings,
    )


def _first_difference(left: str, right: str) -> tuple[int, int]:
    for index, (lchar, rchar) in enumerate(zip(left, right)):
        if lchar != rchar:
            return index, 1
    if len(left) != len(right):
        return min(len(left), len(right)), 2
    return -1, 0


@dataclass
class Divergence:
    """One generation where the candidate's text left the reference's."""

    where: str
    reference: str
    candidate: str
    logprobs: dict | None


def _diff_generation(
    where: str, left: str, right: str, left_label: str, right_label: str
) -> str:
    offset, _kind = _first_difference(left, right)
    start = max(offset - 40, 0)
    return (
        f"{where}: diverges at char {offset}/{len(left)} "
        f"({len(right)} chars)\n"
        f"      {left_label}: ...{left[start:offset + 40]!r}\n"
        f"      {right_label}: ...{right[start:offset + 40]!r}"
    )


def _compare(
    baseline: GroupResult, other: GroupResult, prompts: list[str]
) -> list[str]:
    problems: list[str] = []
    for index in range(len(baseline.texts)):
        left = baseline.texts[index]
        right = other.texts[index]
        same_text = left == right
        same_finish = (
            baseline.finish_reasons[index] == other.finish_reasons[index]
        )
        if same_text and same_finish:
            continue
        prompt_index = index % len(prompts)
        trial = index // len(prompts)
        where = f"prompt {prompt_index} trial {trial}"
        if same_text:
            problems.append(
                f"{where}: tokens match but finish_reason differs "
                f"({baseline.finish_reasons[index]!r} vs "
                f"{other.finish_reasons[index]!r})"
            )
            continue
        problems.append(
            _diff_generation(
                where, left, right, baseline.group.name, other.group.name
            )
        )
    return problems


def _divergence_margin(
    logprobs: dict | None, reference: str, candidate: str
) -> tuple[float | None, str]:
    """Nats between the reference's choice and the token the candidate put there.

    A verifier computes a tree row's logits in a batch whose attention mask and
    row set differ from a plain decode's, so its logits are not bit-identical and
    a near tie can legitimately flip. Without this number "the tree committed the
    wrong token" and "the tree picked the second-best token by 0.1 nats" look the
    same, and only the first is a bug.
    """

    tokens = (logprobs or {}).get("tokens") or []
    tops = (logprobs or {}).get("top_logprobs") or []
    offset, _kind = _first_difference(reference, candidate)
    if offset < 0 or not tokens:
        return None, ""
    start = 0
    for index, token in enumerate(tokens):
        end = start + len(token)
        if end > offset or index == len(tokens) - 1:
            table = tops[index] if index < len(tops) else {}
            if not table:
                return None, ""
            chosen = table.get(token)
            if chosen is None:
                chosen = max(table.values())
            rest = candidate[start:]
            alternative = None
            for alt, value in table.items():
                if alt and alt != token and rest.startswith(alt):
                    if alternative is None or len(alt) > len(alternative[0]):
                        alternative = (alt, value)
            if alternative is None:
                return None, ""
            return (
                chosen - alternative[1],
                f"{alternative[0]!r} ({alternative[1]:.3f}) vs {token!r} "
                f"({chosen:.3f})",
            )
        start = end
    return None, ""


def _keyed_generations(
    prompts: list[str], texts: list[str], finishes: list[str]
) -> dict[tuple[str, int], tuple[str, str]]:
    """(prompt, trial) -> (text, finish_reason), so runs can differ in prompt set."""

    width = len(prompts) or 1
    keyed: dict[tuple[str, int], tuple[str, str]] = {}
    for index, text in enumerate(texts):
        prompt = prompts[index % width] if prompts else ""
        finish = finishes[index] if index < len(finishes) else ""
        keyed[(prompt, index // width)] = (text, finish)
    return keyed


def _keyed_logprobs(
    prompts: list[str], logprobs: list[dict | None]
) -> dict[tuple[str, int], dict]:
    """Same keys as `_keyed_generations`, for the runs that requested logprobs."""

    width = len(prompts) or 1
    keyed: dict[tuple[str, int], dict] = {}
    for index, entry in enumerate(logprobs):
        if entry is None:
            continue
        prompt = prompts[index % width] if prompts else ""
        keyed[(prompt, index // width)] = entry
    return keyed


def _compare_by_prompt(
    baseline: GroupResult,
    baseline_prompts: list[str],
    other: GroupResult,
    other_prompts: list[str],
) -> tuple[list[str], list[str], int, list[Divergence]]:
    """Diff two runs over the prompts they share, whatever order they ran in.

    Comparing saved files by position is wrong as soon as one run covered fewer
    prompts than the other: the same index is a different prompt.

    Returns the problems, the notes, how many generations were compared, and the
    divergences themselves so a caller can grade them with logprobs.
    """

    left = _keyed_generations(
        baseline_prompts, baseline.texts, baseline.finish_reasons
    )
    right = _keyed_generations(other_prompts, other.texts, other.finish_reasons)
    left_logprobs = _keyed_logprobs(baseline_prompts, baseline.logprobs)
    problems: list[str] = []
    divergences: list[Divergence] = []
    prefix_matches = 0
    for (prompt, trial), (left_text, left_finish) in left.items():
        if (prompt, trial) not in right:
            continue
        right_text, right_finish = right[(prompt, trial)]
        where = f"trial {trial} prompt {prompt[:40]!r}"
        if left_text == right_text:
            if left_finish != right_finish:
                problems.append(
                    f"{where}: tokens match but finish_reason differs "
                    f"({left_finish!r} vs {right_finish!r})"
                )
            continue
        # One run hitting max_tokens first is not a divergence: the texts agree
        # as far as the shorter one went, which is all it could test.
        if left_text.startswith(right_text) or right_text.startswith(left_text):
            prefix_matches += 1
            continue
        problems.append(
            _diff_generation(
                where, left_text, right_text, baseline.group.name, other.group.name
            )
        )
        divergences.append(
            Divergence(
                where=where,
                reference=left_text,
                candidate=right_text,
                logprobs=left_logprobs.get((prompt, trial)),
            )
        )
    notes: list[str] = []
    if prefix_matches:
        notes.append(
            f"{prefix_matches} generation(s) matched as a prefix (one run hit "
            "max_tokens first)"
        )
    missing_left = sum(1 for key in left if key not in right)
    missing_right = sum(1 for key in right if key not in left)
    if missing_left:
        notes.append(f"{missing_left} generation(s) only in {baseline.group.name}")
    if missing_right:
        notes.append(f"{missing_right} generation(s) only in {other.group.name}")
    return problems, notes, len(left) - missing_left, divergences


def _format_metrics(metrics: SpecMetrics | None) -> str:
    if metrics is None:
        return "unavailable (no vllm:spec_decode counters in /metrics)"
    rate = metrics.acceptance_rate
    length = metrics.acceptance_length
    per_pos = "/".join(f"{value:.0f}" for value in metrics.per_position_rates())
    return (
        f"rate={'-' if rate is None else f'{rate:.1f}%'} "
        f"length={'-' if length is None else f'{length:.2f}'} "
        f"drafts={metrics.drafts} tokens={metrics.draft_tokens} "
        f"accepted={metrics.accepted} per_pos={per_pos or '-'}"
    )


def _format_trace(trace: TraceTotals) -> str:
    return (
        f"steps={trace.steps} branched={trace.branched_steps} "
        f"copies={trace.copies} moved={trace.moved}"
    )


def _trace_problems(
    trace: TraceTotals, expect: str, log_text: str = ""
) -> list[str]:
    """What an attached run's trace must show for the run to count as valid.

    `log_text` only sharpens the diagnosis when there is no trace: "no DDTree
    step" has three very different causes (trace off, verification off, wrong
    file) and the log says which.
    """

    if expect == "none":
        if trace.steps:
            return [f"{trace.steps} DDTree step(s) logged but no tree was expected"]
        return []
    if not trace.steps:
        if SKIP_MARKER in log_text:
            return [
                "the server ran without VLLM_DDTREE_VERIFY_TREE=1: tree "
                "verification was inactive, so this run proves nothing"
            ]
        if not log_text:
            return [
                "no DDTree step in the log: is --server-log the file this server "
                "wrote?"
            ]
        if "DDTree" not in log_text:
            return [
                "the log has no DDTree output at all: the server probably started "
                "without VLLM_DDTREE_VERIFY_TREE=1 and VLLM_DDTREE_TRACE=1"
            ]
        return [
            "no DDTree step in the log: the server needs VLLM_DDTREE_TRACE=1 "
            "(verification may still have run)"
        ]
    if expect == "flat":
        if trace.branched_steps:
            return [f"{trace.branched_steps} branched step(s) in a flat run"]
        return []
    problems = []
    if not trace.branched_steps:
        problems.append("no branched step: the tree never branched")
    if not trace.moved:
        problems.append("no accepted-path KV move: nothing was committed")
    return problems


def _run_attached(args: argparse.Namespace, prompts: list[str]) -> int:
    """Send the prompts to a server that is already running, and record them.

    This is the manual workflow: the operator keeps the GPU, starts one server at
    a time, and this saves each run so `--compare` can diff them afterwards.
    """

    base_url = args.attach.rstrip("/")
    print(f"\n=== {args.label}: attached to {base_url}")
    print(
        "  reminder: this server must have been started with "
        "VLLM_BATCH_INVARIANT=1. Without it a near-tie flips with the batch "
        "shape, and comparing against another run proves nothing.\n"
        "            check: pid=$(pgrep -f 'cli.main serve' | head -1); "
        "tr '\\0' '\\n' < /proc/$pid/environ | grep VLLM_BATCH_INVARIANT"
    )
    before = _fetch_spec_metrics(base_url)
    if before is None:
        print("  warning: no spec-decode counters in /metrics; acceptance is unknown")
    texts: list[str] = []
    finish_reasons: list[str] = []
    logprobs: list[dict | None] = []
    for _trial in range(args.trials):
        for index, prompt in enumerate(prompts):
            text, reason, choice_logprobs = _complete(
                base_url,
                args.served_model_name,
                prompt,
                max_tokens=args.max_tokens,
                ignore_eos=args.ignore_eos,
                timeout=args.request_timeout,
                logprobs=args.logprobs,
            )
            texts.append(text)
            finish_reasons.append(reason)
            logprobs.append(choice_logprobs)
            print(
                f"    [{len(texts):2d}/{len(prompts) * args.trials}] "
                f"prompt {index} -> {len(text)} char(s), {reason}"
            )
    after = _fetch_spec_metrics(base_url)
    metrics = after.delta(before) if before is not None and after is not None else None

    log_path = Path(args.server_log) if args.server_log else Path("<attached>")
    trace = TraceTotals()
    problems: list[str] = []
    log_text = ""
    if args.server_log:
        try:
            log_text = log_path.read_text(errors="replace")
        except OSError as exc:
            problems = [
                f"cannot read {log_path} ({exc.strerror}); is this the file the "
                "server wrote?"
            ]
        else:
            trace = _parse_trace(log_text)
            if args.trace_expect:
                problems = _trace_problems(trace, args.trace_expect, log_text)
    result = GroupResult(
        group=Group(args.label, "attached"),
        texts=texts,
        finish_reasons=finish_reasons,
        metrics=metrics,
        trace=trace,
        log_path=log_path,
        problems=problems,
        warnings=[],
        logprobs=logprobs,
    )

    print(f"\n  {_format_metrics(metrics)}")
    if trace.steps:
        print(f"  trace: {_format_trace(trace)}")
    for problem in problems:
        print(f"  INVALID: {problem}")
    if args.out:
        _write_result(args, prompts, result)
        print(f"  saved: {args.out} ({len(texts)} generation(s))")
    return 0 if not problems else 2


def _result_payload(
    args: argparse.Namespace, prompts: list[str], result: GroupResult
) -> dict:
    """The saved form of one run: what `--compare` needs and nothing else."""

    metrics = result.metrics
    return {
        "label": result.group.name,
        "served_model_name": args.served_model_name,
        "prompts": prompts,
        "max_tokens": args.max_tokens,
        "trials": args.trials,
        "trace_expect": args.trace_expect,
        "texts": result.texts,
        "finish_reasons": result.finish_reasons,
        "logprobs": result.logprobs or None,
        "trace": {
            "steps": result.trace.steps,
            "branched_steps": result.trace.branched_steps,
            "copies": result.trace.copies,
            "moved": result.trace.moved,
        },
        "metrics": None
        if metrics is None
        else {
            "drafts": metrics.drafts,
            "draft_tokens": metrics.draft_tokens,
            "accepted": metrics.accepted,
            "accepted_per_pos": {
                str(key): value for key, value in metrics.accepted_per_pos.items()
            },
        },
    }


def _payload_result(payload: dict, label: str = "run") -> GroupResult:
    raw_metrics = payload.get("metrics")
    metrics = None
    if raw_metrics is not None:
        metrics = SpecMetrics(
            drafts=int(raw_metrics.get("drafts", 0)),
            draft_tokens=int(raw_metrics.get("draft_tokens", 0)),
            accepted=int(raw_metrics.get("accepted", 0)),
            accepted_per_pos={
                int(key): int(value)
                for key, value in (raw_metrics.get("accepted_per_pos") or {}).items()
            },
        )
    trace_fields = ("steps", "branched_steps", "samples", "rejected", "copies", "moved")
    trace = TraceTotals(
        **{
            key: int(value)
            for key, value in (payload.get("trace") or {}).items()
            if key in trace_fields
        }
    )
    return GroupResult(
        group=Group(str(payload.get("label") or label), "attached"),
        texts=list(payload.get("texts") or []),
        finish_reasons=list(payload.get("finish_reasons") or []),
        metrics=metrics,
        trace=trace,
        log_path=Path("<saved>"),
        problems=[],
        warnings=[],
        logprobs=list(payload.get("logprobs") or []),
    )


def _write_result(
    args: argparse.Namespace, prompts: list[str], result: GroupResult
) -> None:
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_result_payload(args, prompts, result), indent=2) + "\n")


def _read_result(path: Path) -> tuple[GroupResult, dict]:
    payload = json.loads(path.read_text())
    return _payload_result(payload, label=path.stem), payload


def _compare_files(paths: list[str], tolerance: float = 1.0) -> int:
    """Diff saved runs; the first file is the reference.

    A divergence is tolerated when the reference's own logprobs say the two
    choices were within `tolerance` nats of each other; anything wider is a
    failure, and without reference logprobs every divergence is a failure.
    """

    loaded = [_read_result(Path(path)) for path in paths]
    baseline, baseline_payload = loaded[0]
    prompts = list(baseline_payload.get("prompts") or [""] * len(baseline.texts))

    print("\n=== summary")
    for path, (result, _payload) in zip(paths, loaded):
        print(f"  {result.group.name:8s} {_format_metrics(result.metrics)}")
        if result.trace.steps:
            print(f"           trace: {_format_trace(result.trace)}")

    invalid = False
    for path, (_result, payload) in zip(paths[1:], loaded[1:]):
        if payload.get("served_model_name") != baseline_payload.get(
            "served_model_name"
        ):
            print(
                f"  INVALID: {path} served "
                f"{payload.get('served_model_name')!r} but {paths[0]} served "
                f"{baseline_payload.get('served_model_name')!r}"
            )
            invalid = True
        for key in ("max_tokens", "trials"):
            if payload.get(key) != baseline_payload.get(key):
                # A shorter run is still a valid prefix comparison; a different
                # max_tokens is worth knowing about, not worth refusing.
                print(
                    f"  note: {path} has {key}={payload.get(key)!r} but "
                    f"{paths[0]} has {baseline_payload.get(key)!r}; comparing the "
                    "common prefix"
                )

    failures = 0
    compared = 0
    near_ties = 0
    for path, (result, payload) in zip(paths[1:], loaded[1:]):
        other_prompts = list(payload.get("prompts") or [""] * len(result.texts))
        problems, notes, shared, divergences = _compare_by_prompt(
            baseline, prompts, result, other_prompts
        )
        for note in notes:
            print(f"  note: {note}")
        if not shared:
            print(
                f"  INVALID: {path} shares no prompt with {paths[0]}, so there is "
                "nothing to compare"
            )
            invalid = True
            continue
        compared += shared
        # A verifier's logits are not bit-identical to a plain decode's, because
        # its attention mask and row set differ. Grade each divergence by how
        # much probability separated the two choices: a flip that costs a tenth
        # of a nat is the numerics floor, a flip that costs several is a bug.
        hard = list(problems)
        tolerated: list[str] = []
        for divergence in divergences:
            margin, detail = _divergence_margin(
                divergence.logprobs,
                divergence.reference,
                divergence.candidate,
            )
            if margin is None:
                continue
            message = (
                f"{divergence.where}: diverges at a near tie, margin "
                f"{margin:.2f} nats ({detail})"
            )
            if margin <= tolerance:
                near_ties += 1
                tolerated.append(message)
                hard = [item for item in hard if divergence.where not in item]
        for message in tolerated:
            print(f"  - {message}")
        if not hard:
            print(
                f"\n  {result.group.name} == {baseline.group.name}, token for token "
                f"({shared} generation(s))"
            )
            continue
        failures += 1
        print(
            f"\n=== {result.group.name} vs {baseline.group.name}: "
            f"{len(hard)} problem(s)"
        )
        for problem in hard:
            print(f"  - {problem}")
    if invalid:
        return 2
    if failures:
        return 1
    if near_ties:
        print(
            f"\n  parity: all comparable runs agree except {near_ties} near tie(s) "
            f"within {tolerance:.2f} nats (a verifier cannot be bit-identical to a "
            "plain decode)"
        )
        return 0
    names = " == ".join(result.group.name for result, _ in loaded)
    print(f"\n  parity: {names}, token for token ({compared} generation(s))")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="A/B/C parity and acceptance gate for DDTree.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", help="Target model path or id. Not needed with --attach/--compare."
    )
    parser.add_argument(
        "--draft", help="Draft model path or id. Not needed with --attach/--compare."
    )
    parser.add_argument(
        "--attach",
        metavar="URL",
        help="Do not start a server: send the prompts to this running one and "
        "record the result with --out. Use it when you keep the GPU yourself.",
    )
    parser.add_argument(
        "--label", default="run", help="Name for the attached run (its file label)."
    )
    parser.add_argument(
        "--server-log",
        help="The attached server's log, so the DDTree trace can be checked.",
    )
    parser.add_argument(
        "--trace-expect",
        choices=("none", "flat", "branched"),
        default=None,
        help="What the attached run's trace must show, as --diag groups do.",
    )
    parser.add_argument(
        "--out", help="Where to save the attached run (JSON) for --compare."
    )
    parser.add_argument(
        "--logprobs",
        type=int,
        default=0,
        help="Request this many logprobs per token when attaching. A run with a "
        "verifier cannot serve logprobs, so only the reference run can, and its "
        "top-N is what grades a divergence as a near tie.",
    )
    parser.add_argument(
        "--logprobs-margin",
        type=float,
        default=1.0,
        help="Nats of probability that make a divergence a near tie in --compare.",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        metavar="FILE",
        help="Compare saved runs token for token; the first is the reference.",
    )
    parser.add_argument(
        "--prompt-file",
        help="JSON list or one prompt per line. Defaults to three built-ins.",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=4,
        help="Draft width k scheduled per step.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="ddtree_budget; defaults to --num-speculative-tokens.",
    )
    parser.add_argument(
        "--trials", type=int, default=1, help="Passes over the prompt set."
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Force --max-tokens even past EOS (longer KV-compaction coverage).",
    )
    parser.add_argument(
        "--gpu",
        metavar="IDS",
        default=None,
        help="CUDA_VISIBLE_DEVICES for every server, e.g. 1 or 2,3. "
        "Defaults to whatever the shell exposes.",
    )
    parser.add_argument(
        "--attention-backend", default="FLEX_ATTENTION"
    )
    parser.add_argument(
        "--served-model-name",
        default="ddtree-ab",
        help="Name to request, so the client does not depend on the path.",
    )
    parser.add_argument(
        "--server-arg",
        action="append",
        default=[],
        help="Extra argument for every server; repeatable.",
    )
    parser.add_argument(
        "--no-enforce-eager",
        action="store_true",
        help="Let the server capture CUDA graphs (branched runs then skip).",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=900.0,
        help="Seconds to wait for /health or /v1/models before failing.",
    )
    parser.add_argument(
        "--stall-timeout",
        type=float,
        default=600.0,
        help="Fail when the server log has not grown for this long (0: never).",
    )
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--shutdown-timeout", type=float, default=90.0)
    parser.add_argument(
        "--cooldown",
        type=float,
        default=20.0,
        help="Seconds between servers, so the GPU is released first.",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip the plain-greedy reference group (no speculative config).",
    )
    parser.add_argument(
        "--no-batch-invariant",
        dest="batch_invariant",
        action="store_false",
        help="Do not set VLLM_BATCH_INVARIANT=1. Leaving it off makes near-ties "
        "flip between batch shapes, so token parity stops being meaningful.",
    )
    parser.add_argument(
        "--diag",
        action="store_true",
        help="Also run the two diagnostic branched variants (causal mask, and "
        "no KV compaction) to localize a parity bug.",
    )
    parser.add_argument("--log-dir", default="ddtree_ab_logs")
    parser.add_argument(
        "--report", default=None, help="JSON report path (default: log dir)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the three server commands and exit.",
    )
    args = parser.parse_args(argv)
    if args.budget is None:
        args.budget = args.num_speculative_tokens
    if args.gpu is not None and not re.fullmatch(r"\d+(,\d+)*", args.gpu):
        parser.error(
            f"--gpu must be comma-separated GPU indices, e.g. 1 or 0,1; got "
            f"{args.gpu!r}"
        )
    if args.compare is None and args.attach is None:
        missing = [
            flag
            for flag, value in (("--model", args.model), ("--draft", args.draft))
            if not value
        ]
        if missing:
            parser.error(f"{' and '.join(missing)} required unless --attach/--compare")
    return args


def _preflight(gpus: str | None) -> None:
    """Warn about the two ways a fresh server silently fails to start.

    This harness needs the GPU it runs on to itself, and it reports a startup
    failure as a timeout unless the cause is visible. A GPU already holding the
    target model, or a server already bound to vLLM's default port, are the usual
    reasons.

    With `--gpu` only the selected devices are inspected: on a shared box the
    other cards are somebody else's business.
    """

    if shutil.which("nvidia-smi"):
        try:
            command = ["nvidia-smi"]
            if gpus:
                command += ["-i", gpus]
            command += [
                "--query-gpu=index,name,memory.used,memory.total",
                "--format=csv,noheader",
            ]
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            for line in result.stdout.splitlines():
                fields = [field.strip() for field in line.split(",")]
                if len(fields) != 4:
                    continue
                used = int(re.sub(r"[^0-9]", "", fields[2]) or 0)
                total = int(re.sub(r"[^0-9]", "", fields[3]) or 0)
                if total and used / total > 0.2:
                    print(
                        f"  warning: GPU {fields[0]} ({fields[1]}) is already "
                        f"{100 * used / total:.0f}% used ({fields[2]} of "
                        f"{fields[3]}); the run needs it free"
                    )
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        print("  note: nvidia-smi not found, skipping the GPU free-memory check")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            print(
                "  warning: something is already serving on :8000, so a vLLM "
                "server may still be running (it will hold the GPU)"
            )


def _load_prompts(path: str | None) -> list[str]:
    if path is None:
        return list(DEFAULT_PROMPTS)
    text = Path(path).read_text()
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        return [line for line in text.splitlines() if line.strip()]
    if not isinstance(loaded, list) or not all(isinstance(p, str) for p in loaded):
        raise SystemExit("--prompt-file must be a JSON list of strings or text")
    return [prompt for prompt in loaded if prompt.strip()]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.compare:
        return _compare_files(args.compare, tolerance=args.logprobs_margin)

    prompts = _load_prompts(args.prompt_file)
    if args.attach:
        try:
            return _run_attached(args, prompts)
        except (RuntimeError, OSError, urllib.error.URLError) as exc:
            print(f"\nINFRASTRUCTURE FAILURE: {exc}", file=sys.stderr)
            print(f"  attached to: {args.attach}", file=sys.stderr)
            return 3

    groups = build_groups(
        include_baseline=not args.no_baseline, include_diag=args.diag
    )

    if args.dry_run:
        for group in groups:
            spec = _spec_config(
                group, args.draft, args.num_speculative_tokens, args.budget
            )
            print(
                _shell(
                    _server_command(args, spec, 8000),
                    _env_prefix(group, args.gpu, args.batch_invariant),
                )
            )
            print()
        return 0

    log_dir = Path(args.log_dir) / time.strftime("%Y%m%d-%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report) if args.report else log_dir / "report.json"

    device = f" on GPU {args.gpu}" if args.gpu else ""
    print(
        f"Each group starts its own server{device} on a free port, one at a "
        "time. That GPU must be free, or startup will fail for lack of memory."
    )
    _preflight(args.gpu)
    results: list[GroupResult] = []
    for index, group in enumerate(groups):
        try:
            results.append(_run_group(args, group, prompts, log_dir))
        except (RuntimeError, OSError) as exc:
            print(
                f"\nINFRASTRUCTURE FAILURE in group {group.name}: {exc}",
                file=sys.stderr,
            )
            print(
                f"  log: {log_dir / f'server_{group.name}.log'}",
                file=sys.stderr,
            )
            return 3
        if index + 1 < len(groups) and args.cooldown > 0:
            time.sleep(args.cooldown)

    baseline = results[0]
    # Diagnostic variants are wrong by construction: report them, but they must
    # not decide the verdict.
    parity = {
        result.group.name: _compare(baseline, result, prompts)
        for result in results[1:]
        if result.group.diag is None
    }
    by_name = {result.group.name: result for result in results}
    normal_branched = by_name.get("C")
    diag_parity: dict[str, tuple[str, list[str]]] = {}
    for result in results:
        if result.group.diag is None:
            continue
        # What matters for localizing is the variant against the *normal*
        # branched run, not against the no-spec baseline.
        reference = normal_branched if normal_branched is not None else baseline
        diag_parity[result.group.name] = (
            reference.group.name,
            _compare(reference, result, prompts),
        )

    print("\n=== summary")
    for result in results:
        label = result.group.method or "no speculative config"
        if result.group.top_k is not None:
            label += f" top_k={result.group.top_k}"
        if result.group.diag is not None:
            label += f" [diag {result.group.diag}]"
        print(f"  {result.group.name}  {label:28s} {_format_metrics(result.metrics)}")
        if result.trace.steps:
            print(f"      trace: {_format_trace(result.trace)}")
        for warning in result.warnings:
            print(f"      warning: {warning}")
    print(f"  logs: {log_dir}")

    invalid = [r.group.name for r in results if r.problems]
    failures = {name: problems for name, problems in parity.items() if problems}
    for name, problems in failures.items():
        print(f"\n=== {name} vs {baseline.group.name}: {len(problems)} problem(s)")
        for problem in problems:
            print(f"  - {problem}")
    for name, (reference_name, problems) in diag_parity.items():
        verdict = "differs from" if problems else "matches"
        print(
            f"\n=== {name} (diagnostic) {verdict} {reference_name}: "
            f"{len(problems)} problem(s)"
        )
        for problem in problems:
            print(f"  - {problem}")
    if any(r.group.top_k is not None and r.group.top_k > 1 for r in results):
        print(
            "\n  note: a branched tree that accepts shows up as a lower "
            "per-position rate at deeper positions only if the drafter keeps up; "
            "the drafter context is not compacted yet."
        )
    if not failures and not invalid:
        names = " == ".join(f"{result.group.name}" for result in results)
        print(
            f"\n  parity: {names}, token for token "
            f"({len(baseline.texts)} generation(s))"
        )

    report = {
        "prompts": prompts,
        "trials": args.trials,
        "max_tokens": args.max_tokens,
        "num_speculative_tokens": args.num_speculative_tokens,
        "budget": args.budget,
        "groups": {
            result.group.name: {
                "method": result.group.method,
                "ddtree_top_k": result.group.top_k,
                "ddtree_chain_seed": result.group.chain_seed,
                "diag": result.group.diag,
                "log": str(result.log_path),
                "problems": result.problems,
                "warnings": result.warnings,
                "trace": {
                    "steps": result.trace.steps,
                    "branched_steps": result.trace.branched_steps,
                    "copies": result.trace.copies,
                    "moved": result.trace.moved,
                },
                "metrics": None
                if result.metrics is None
                else {
                    "acceptance_rate": result.metrics.acceptance_rate,
                    "acceptance_length": result.metrics.acceptance_length,
                    "per_position_rates": result.metrics.per_position_rates(),
                    "drafts": result.metrics.drafts,
                    "draft_tokens": result.metrics.draft_tokens,
                    "accepted": result.metrics.accepted,
                },
            }
            for result in results
        },
        "parity": failures,
        "texts": {result.group.name: result.texts for result in results},
    }
    report_path.write_text(json.dumps(report, indent=2))

    if invalid:
        print(f"\nINVALID: {', '.join(invalid)} did not exercise its path")
        return 2
    if failures:
        print(f"\nFAIL: parity mismatch for {', '.join(failures)}")
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
