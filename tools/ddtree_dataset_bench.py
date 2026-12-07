# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark a running vLLM server on a JSONL dataset.

Unlike `ddtree_ab_parity.py` this measures a *dataset* instead of three fixed
prompts, and reports the numbers a deployment cares about: output throughput,
acceptance length, and acceptance rate, plus the per-position acceptance the
spec-decode counters expose.

    # parse the dataset first and look at what came out
    python tools/ddtree_dataset_bench.py \
        --prompt-file ~/program/DeepSpec/eval_datasets/mt-bench.jsonl \
        --num-prompts 5 --dry-run

    # one configuration
    python tools/ddtree_dataset_bench.py --base-url http://127.0.0.1:8000 \
        --prompt-file ~/program/DeepSpec/eval_datasets/mt-bench.jsonl \
        --num-prompts 20 --concurrency 1 --max-tokens 256 --chat-template \
        --label ddtree-k6 --out ~/dd/bench/ddtree_k6.json

    # compare two saved runs
    python tools/ddtree_dataset_bench.py --compare A.json B.json

JSONL lines may hold `turns`, `messages`, or any of `prompt`, `question`,
`problem`, `instruction`, `query`, `text`, `content`, which covers the MT-Bench,
GSM8K and HumanEval files this project already uses.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# Same directory layout as the parity tool: import its metric parser so both
# tools agree on what `/metrics` means.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.ddtree_ab_parity import SpecMetrics, _parse_spec_metrics  # noqa: E402

# Only ever talk to a server on loopback: a proxy from the environment would
# otherwise swallow every request.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPT_FIELDS = (
    "prompt",
    "question",
    "problem",
    "instruction",
    "query",
    "text",
    "content",
)


def _http(url: str, payload: dict | None = None, timeout: float = 600.0):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def messages_for(item: dict) -> list[dict]:
    """Turn one dataset line into chat messages."""
    turns = item.get("turns")
    if isinstance(turns, list) and turns:
        if all(isinstance(turn, dict) for turn in turns):
            return turns
        # MT-Bench `turns` are two *user* questions of one conversation, not a
        # user/assistant script, so alternating roles would feed the model an
        # assistant turn it never wrote. This bench is single-shot: ask the first
        # turn and let the model answer.
        return [{"role": "user", "content": str(turns[0])}]
    if isinstance(item.get("messages"), list):
        return item["messages"]
    for field in PROMPT_FIELDS:
        value = item.get(field)
        if isinstance(value, str) and value:
            return [{"role": "user", "content": value}]
    raise KeyError(f"no prompt field in {list(item)}")


def prompt_text(messages: list[dict]) -> str:
    """Flatten chat messages for the non-chat endpoint."""
    return "\n".join(str(message.get("content", "")) for message in messages)


def load_dataset(path: str, limit: int) -> list[dict]:
    lines = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            lines.append(json.loads(line))
            if limit and len(lines) >= limit:
                break
    return lines


def _unit(args, item: dict, index: int) -> dict:
    messages = messages_for(item)
    return {
        "index": index,
        "messages": messages if args.chat_template else None,
        "prompt": None if args.chat_template else prompt_text(messages),
        "question_id": item.get("question_id", index),
        "category": item.get("category"),
    }


def _request(args, unit: dict) -> dict:
    payload: dict = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.chat_template:
        payload["messages"] = unit["messages"]
        url = f"{args.base_url}/v1/chat/completions"
    else:
        payload["prompt"] = unit["prompt"]
        url = f"{args.base_url}/v1/completions"
    started = time.time()
    status, body = _http(url, payload, timeout=args.request_timeout)
    elapsed = time.time() - started
    if status != 200:
        raise RuntimeError(
            f"request {unit['index']} failed with {status}: "
            f"{body.decode(errors='replace')[:300]}"
        )
    choice = json.loads(body)["choices"][0]
    text = choice.get("text") or choice.get("message", {}).get("content") or ""
    usage = json.loads(body).get("usage") or {}
    return {
        "index": unit["index"],
        "question_id": unit["question_id"],
        "category": unit["category"],
        "elapsed_s": elapsed,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "output_tokens": int(usage.get("completion_tokens", 0)),
        "finish_reason": choice.get("finish_reason"),
        "text": text,
    }


def _run_units(args, units: list[dict]) -> tuple[list[dict], float]:
    results: list[dict | None] = [None] * len(units)
    errors: list[str] = []
    lock = threading.Lock()

    def work(position: int) -> None:
        try:
            result = _request(args, units[position])
        except RuntimeError as exc:
            with lock:
                errors.append(str(exc))
            return
        with lock:
            results[position] = result
            done = sum(1 for item in results if item is not None)
            print(f"  [{done}/{len(units)}] unit {position} done", flush=True)

    started = time.time()
    if args.concurrency <= 1:
        for position in range(len(units)):
            work(position)
    else:
        queue = list(range(len(units)))
        cursor = [0]
        cursor_lock = threading.Lock()

        def drain() -> None:
            while True:
                with cursor_lock:
                    if cursor[0] >= len(queue):
                        return
                    position = queue[cursor[0]]
                    cursor[0] += 1
                work(position)

        threads = [
            threading.Thread(target=drain, daemon=True)
            for _ in range(min(args.concurrency, len(units)))
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    elapsed = time.time() - started
    if errors:
        raise RuntimeError(errors[0])
    return [item for item in results if item is not None], elapsed


def _spec_delta(before: SpecMetrics | None, after: SpecMetrics | None):
    if before is None or after is None:
        return None
    window = after.delta(before)
    return {
        "drafts": window.drafts,
        "draft_tokens": window.draft_tokens,
        "accepted": window.accepted,
        # `acceptance_rate` and `per_position_rates` are already percentages.
        "accept_rate": window.acceptance_rate,
        "accept_len": window.acceptance_length,
        "per_position": window.per_position_rates(),
    }


def _fetch_metrics(base_url: str) -> SpecMetrics | None:
    try:
        status, body = _http(f"{base_url}/metrics", timeout=60.0)
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return None
    if status != 200:
        return None
    return _parse_spec_metrics(body.decode(errors="replace"))


def bench(args) -> int:
    items = load_dataset(args.prompt_file, args.num_prompts)
    if not items:
        print(f"no lines in {args.prompt_file}", file=sys.stderr)
        return 2
    units = [_unit(args, item, index) for index, item in enumerate(items)]
    print(f"\n=== {args.label}: {len(units)} prompt(s) from {args.prompt_file}")
    print(
        f"    endpoints={args.base_url} chat_template={args.chat_template} "
        f"concurrency={args.concurrency} max_tokens={args.max_tokens} "
        f"temperature={args.temperature}"
    )

    before = _fetch_metrics(args.base_url)
    results, elapsed = _run_units(args, units)
    after = _fetch_metrics(args.base_url)

    output_tokens = sum(result["output_tokens"] for result in results)
    prompt_tokens = sum(result["prompt_tokens"] for result in results)
    latencies = sorted(result["elapsed_s"] for result in results)
    summary = {
        "tag": args.label,
        "base_url": args.base_url,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "prompt_file": str(Path(args.prompt_file).expanduser()),
        "num_prompts": len(results),
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "chat_template": args.chat_template,
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "throughput_tok_s": round(output_tokens / elapsed, 2) if elapsed else 0.0,
        "total_tok_s": (
            round((output_tokens + prompt_tokens) / elapsed, 2) if elapsed else 0.0
        ),
        "latency_ms": {
            "p50": round(1000 * latencies[len(latencies) // 2], 1),
            "max": round(1000 * latencies[-1], 1),
        },
        "spec_stats": _spec_delta(before, after),
    }
    print(
        f"\n  output={output_tokens} tok in {elapsed:.2f}s "
        f"-> {summary['throughput_tok_s']} tok/s "
        f"(total {summary['total_tok_s']}), p50 {summary['latency_ms']['p50']} ms"
    )
    stats = summary["spec_stats"]
    if stats is None:
        print("  spec: no vllm:spec_decode counters (is speculation on?)")
    else:
        per_position = "/".join(f"{value:.0f}" for value in stats["per_position"])
        print(
            f"  spec: accept_len={stats['accept_len']:.2f} "
            f"accept_rate={stats['accept_rate']:.1f}% "
            f"per_pos={per_position or '-'}"
        )

    if args.out:
        path = Path(args.out).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(summary)
        payload["outputs"] = results
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"  saved: {path}")

    if args.print_outputs:
        for result in results:
            print(f"\n--- unit {result['index']} ({result['finish_reason']})")
            print(result["text"][: args.print_outputs])
    return 0


def compare(paths: list[str]) -> int:
    loaded = []
    for path in paths:
        data = json.loads(Path(path).expanduser().read_text())
        loaded.append((path, data))
    print("\n=== summary")
    header = (
        f"  {'tag':16s} {'tok/s':>8s} {'total':>8s} {'len':>6s} "
        f"{'rate':>7s}  per_pos"
    )
    print(header)
    for path, data in loaded:
        stats = data.get("spec_stats") or {}
        # Recompute from the raw counters when they are stored: runs saved before
        # `accept_rate` was fixed carry a value multiplied by 100.
        accepted = stats.get("accepted")
        drafts = stats.get("drafts")
        draft_tokens = stats.get("draft_tokens")
        if accepted is not None and drafts and draft_tokens:
            accept_len = 1.0 + accepted / drafts
            accept_rate = 100.0 * accepted / draft_tokens
        else:
            accept_len = stats.get("accept_len", 0) or 0
            accept_rate = stats.get("accept_rate", 0) or 0
        per_position = "/".join(
            f"{value:.0f}" for value in stats.get("per_position") or []
        )
        print(
            f"  {str(data.get('tag', Path(path).stem)):16s} "
            f"{data.get('throughput_tok_s', 0):8.2f} "
            f"{data.get('total_tok_s', 0):8.2f} "
            f"{accept_len:6.2f} "
            f"{accept_rate:6.1f}%  {per_position or '-'}"
        )
    return 0


def _parse_args(argv: list[str] | None):
    parser = argparse.ArgumentParser(
        description="Benchmark a running vLLM server on a JSONL dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--prompt-file",
        default="/home/shijiawei/program/DeepSpec/eval_datasets/mt-bench.jsonl",
        help="JSONL dataset; one prompt per line.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="ddtree-ab")
    parser.add_argument("--label", default="run")
    parser.add_argument("--num-prompts", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Keep 0: tree verification only runs for greedy requests.",
    )
    parser.add_argument(
        "--chat-template",
        action="store_true",
        help="Use /v1/chat/completions and the dataset's chat turns.",
    )
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--out", default=None, help="Where to save the run (JSON).")
    parser.add_argument(
        "--print-outputs",
        type=int,
        default=0,
        help="Print this many characters of each output.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only parse the dataset and show the first prompts.",
    )
    parser.add_argument("--compare", nargs="+", metavar="FILE", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.compare:
            return compare(args.compare)
        if args.dry_run:
            items = load_dataset(args.prompt_file, args.num_prompts)
            print(f"{len(items)} line(s) from {args.prompt_file}")
            for index, item in enumerate(items):
                messages = messages_for(item)
                preview = prompt_text(messages)[:100].replace("\n", " ")
                print(f"  [{index}] fields={list(item)[:6]} prompt={preview!r}")
            return 0
        return bench(args)
    except (RuntimeError, OSError, KeyError, urllib.error.URLError) as exc:
        print(f"\nINFRASTRUCTURE FAILURE: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
