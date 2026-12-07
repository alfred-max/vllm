# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run one decoding window in a single process, for Nsight Systems.

`vllm serve` runs the engine core in a child process, and this repo's V1 client
cannot run asynchronously in-process (`EngineCoreClient.make_client` raises for
`asyncio_mode and not multiprocess_mode`), so profiling the server means profiling
a process tree. The offline `LLM` path builds the same engine in *this* process, so
one `nsys profile` sees every kernel, and `--cuda-profiler` brackets the measured
window with `cudaProfilerStart/Stop` so the trace holds only the decode steps:

    nsys profile --trace=cuda,nvtx,osrt \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --sample=none --cpuctxsw=none --force-overwrite=true \
        -o ~/dd/prof/tree-k6-long \
        python tools/ddtree_prof_run.py --model $M --draft-model $D \
            --prompt-file ~/program/DeepSpec/eval_datasets/mt-bench.jsonl \
            --num-prompts 8 --max-tokens 1024 --chat-template \
            --spec-config '{"method":"dspark_ddtree","num_speculative_tokens":6,
                            "ddtree_budget":6,"ddtree_top_k":3}' \
            --attention-backend FLEX_ATTENTION --enforce-eager --cuda-profiler

Drop `--capture-range`/`--cuda-profiler` to profile everything, e.g. to include
model load and CUDA graph capture.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# The offline `LLM` path honours `VLLM_ENABLE_V1_MULTIPROCESSING` too, and when it
# is on (the default) the engine core runs in a child process: the CUDA work then
# belongs to a pid the profiler is not watching, which produces a report with no
# kernels in it. Building the engine in this process is only allowed without
# asyncio, which is exactly the offline path, so force it here. Must happen before
# vllm reads its env.
if "--engine-multiprocess" not in sys.argv:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.ddtree_dataset_bench import (  # noqa: E402
    load_dataset,
    messages_for,
    prompt_text,
)


def _profiler(enabled: bool):
    """`cudaProfilerStart/Stop`, or no-ops when the extension is unavailable."""
    if not enabled:
        return (lambda: None), (lambda: None)
    try:
        import torch

        cudart = torch.cuda.cudart()
    except (ImportError, RuntimeError, AttributeError) as exc:
        print(f"cudaProfilerStart unavailable ({exc}); profiling everything")

        return (lambda: None), (lambda: None)
    return cudart.cudaProfilerStart, cudart.cudaProfilerStop


def _spec_counters(llm) -> dict[str, float]:
    """Whatever spec counters this build exposes, best effort."""
    getter = getattr(llm, "get_metrics", None)
    if getter is None:
        return {}
    counters: dict[str, float] = {}
    try:
        for metric in getter():
            name = getattr(metric, "name", "")
            if "spec_decode" not in name:
                continue
            value = getattr(metric, "value", None)
            if value is not None:
                counters[name] = float(value)
    except Exception as exc:  # noqa: BLE001 - metrics are a nicety here
        print(f"(could not read metrics: {exc})")
    return counters


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument(
        "--prompt-file",
        default="/home/shijiawei/program/DeepSpec/eval_datasets/mt-bench.jsonl",
    )
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--spec-config",
        default=None,
        help='JSON, e.g. {"method":"dspark_ddtree","num_speculative_tokens":6,'
        '"ddtree_budget":6,"ddtree_top_k":3}',
    )
    parser.add_argument("--attention-backend", default="FLEX_ATTENTION")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--chat-template", action="store_true")
    parser.add_argument(
        "--cuda-profiler",
        action="store_true",
        help="Bracket the measured window with cudaProfilerStart/Stop.",
    )
    parser.add_argument(
        "--warmup-tokens",
        type=int,
        default=32,
        help="Warm up with this many tokens before the profiled window.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Send all prompts in one call instead of one call per prompt.",
    )
    parser.add_argument(
        "--engine-multiprocess",
        action="store_true",
        help="Keep the engine core in a child process (profile only with "
        "`nsys --trace-fork-before-exec=true`; otherwise the report is empty).",
    )
    args = parser.parse_args(argv)

    from vllm import LLM, SamplingParams, envs

    print(
        "engine core: "
        + ("child process" if envs.VLLM_ENABLE_V1_MULTIPROCESSING else "this process")
    )

    speculative_config = json.loads(args.spec_config) if args.spec_config else None
    if isinstance(speculative_config, dict) and args.draft_model:
        speculative_config.setdefault("model", args.draft_model)

    print(f"building engine: {args.model}")
    llm = LLM(
        model=args.model,
        speculative_config=speculative_config,
        attention_backend=args.attention_backend,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=1 if not args.batch else args.num_prompts,
    )

    items = load_dataset(args.prompt_file, args.num_prompts)
    if not items:
        print(f"no lines in {args.prompt_file}", file=sys.stderr)
        return 2

    def run(unit: dict, max_tokens: int):
        messages = messages_for(unit)
        if args.chat_template:
            return llm.chat(messages, SamplingParams(max_tokens=max_tokens,
                                                    temperature=0.0))
        return llm.generate([prompt_text(messages)],
                            SamplingParams(max_tokens=max_tokens, temperature=0.0))

    print(f"warming up ({args.warmup_tokens} tokens)")
    run(items[0], args.warmup_tokens)

    start, stop = _profiler(args.cuda_profiler)
    import torch

    torch.cuda.synchronize()
    outputs = []
    begin = time.time()
    start()
    if args.batch:
        messages = [messages_for(item) for item in items]
        if args.chat_template:
            outputs = llm.chat(
                messages, SamplingParams(max_tokens=args.max_tokens, temperature=0.0)
            )
        else:
            outputs = llm.generate(
                [prompt_text(m) for m in messages],
                SamplingParams(max_tokens=args.max_tokens, temperature=0.0),
            )
    else:
        for unit in items:
            outputs.extend(
                run(unit, args.max_tokens)
            )
    torch.cuda.synchronize()
    elapsed = time.time() - begin
    stop()

    tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    print(
        f"\n{len(outputs)} prompt(s), {tokens} output token(s) in {elapsed:.2f}s "
        f"-> {tokens / elapsed:.2f} tok/s"
    )
    counters = _spec_counters(llm)
    if counters:
        print("spec counters:", json.dumps(counters, indent=2, sort_keys=True))
    if args.engine_multiprocess:
        print(
            "note: the engine ran in a child process; a profiled report from this "
            "run only holds this process. Drop --engine-multiprocess to profile "
            "the kernels."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
