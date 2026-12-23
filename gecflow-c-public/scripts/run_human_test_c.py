#!/usr/bin/env python3
"""Run source-constrained n-gram inference on a line-aligned text dataset."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from gecflow_c.formal_bindings import build_runtime_bindings, validate_binding_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model and tokenizer directory")
    parser.add_argument("--source", type=Path, required=True, help="One source sentence per UTF-8 line")
    parser.add_argument("--template-file", type=Path, required=True,
                        help="UTF-8 prompt template containing exactly one {text} field")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New local directory for private predictions and binding files")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16"), default="auto")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--lookup-min", type=int, default=1)
    parser.add_argument("--lookup-max", type=int, default=4)
    parser.add_argument("--stop", action="append", default=[],
                        help="Optional stop string. May be supplied more than once.")
    args = parser.parse_args()

    template = args.template_file.read_text(encoding="utf-8")
    if template.count("{text}") != 1:
        raise ValueError("The prompt template must contain exactly one {text} field")
    sources = args.source.read_text(encoding="utf-8").splitlines()
    if not sources or any(not source.strip() for source in sources):
        raise ValueError("The source file must contain non-empty lines")
    if args.k < 1 or not (1 <= args.lookup_min <= args.lookup_max):
        raise ValueError("Invalid n-gram proposal or lookup range")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    prompts_start = time.perf_counter()
    prompts = [template.replace("{text}", source) for source in sources]
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, use_fast=True
    )
    binding_path = args.output_dir / "source_bindings.json"
    binding_seconds, binding_rows = build_runtime_bindings(
        tokenizer, prompts, sources, template, binding_path
    )
    validate_binding_rows(binding_rows, prompts, sources, tokenizer)
    os.environ["GECFLOW_SOURCE_BINDINGS"] = str(binding_path.resolve())
    preparation_seconds = time.perf_counter() - prompts_start

    engine = LLM(
        model=args.model,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        tensor_parallel_size=1,
        generation_config="vllm",
        speculative_config={
            "method": "ngram",
            "num_speculative_tokens": args.k,
            "prompt_lookup_min": args.lookup_min,
            "prompt_lookup_max": args.lookup_max,
        },
        worker_cls="gecflow_c.formal_workers.StrictSourceWorker",
    )

    warmup = SamplingParams(temperature=0, max_tokens=8, stop=args.stop or None)
    for _ in range(5):
        engine.generate([prompts[0]], warmup, use_tqdm=False)
    reset_cache = getattr(engine, "reset_prefix_cache", None)
    if reset_cache is not None:
        reset_cache()

    sampling = SamplingParams(
        temperature=0,
        max_tokens=args.max_tokens,
        stop=args.stop or None,
    )
    started = time.perf_counter()
    responses = engine.generate(prompts, sampling, use_tqdm=False)
    results = []
    for index, (source, response, binding) in enumerate(
        zip(sources, responses, binding_rows, strict=True)
    ):
        if list(response.prompt_token_ids) != binding["prompt_token_ids"]:
            raise RuntimeError(f"Runtime prompt token mismatch at request {index}")
        generation = response.outputs[0]
        results.append({
            "id": index + 1,
            "source": source,
            "prediction": generation.text,
            "output_tokens": len(generation.token_ids),
            "finish_reason": generation.finish_reason,
        })
    inference_seconds = time.perf_counter() - started

    (args.output_dir / "predictions.out").write_text(
        "\n".join(row["prediction"] for row in results) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "requests.jsonl").open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = {
        "requests": len(results),
        "errors": 0,
        "k": args.k,
        "prompt_lookup_min": args.lookup_min,
        "prompt_lookup_max": args.lookup_max,
        "binding_seconds": binding_seconds,
        "preparation_seconds": preparation_seconds,
        "inference_seconds": inference_seconds,
        "total_seconds_excluding_model_load_and_warmup": preparation_seconds + inference_seconds,
        "requests_per_second": len(results) / (preparation_seconds + inference_seconds),
        "output_tokens": sum(row["output_tokens"] for row in results),
        "length_finishes": sum(row["finish_reason"] == "length" for row in results),
        "finish_reasons": {
            reason: sum(row["finish_reason"] == reason for row in results)
            for reason in sorted({row["finish_reason"] for row in results})
        },
        "model": args.model,
        "source": str(args.source),
        "template_file": str(args.template_file),
    }
    (args.output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
