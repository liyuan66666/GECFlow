from __future__ import annotations

import json
import time
from pathlib import Path


def build_runtime_bindings(tokenizer, prompts, sources, template, output):
    prefix, _ = template.split("{text}", 1)
    started = time.perf_counter()
    rows = []
    for index, (prompt, source) in enumerate(zip(prompts, sources)):
        encoded = tokenizer(prompt, add_special_tokens=True,
                            return_offsets_mapping=True)
        ids = list(encoded["input_ids"])
        offsets = encoded["offset_mapping"]
        source_start, source_end = len(prefix), len(prefix) + len(source)
        covered = [i for i, (left, right) in enumerate(offsets)
                   if right > left and left >= source_start and right <= source_end]
        if not covered:
            raise ValueError(f"no source token for request {index}: {source[:40]!r}")
        start, end = covered[0], covered[-1] + 1
        rows.append({"request_index": index, "prompt_token_ids": ids,
                     "source_token_ids": ids[start:end],
                     "source_start": start, "source_end": end,
                     "prompt_token_count": len(ids)})
    output.write_text(json.dumps(rows, ensure_ascii=False) + "\n")
    return time.perf_counter() - started, rows


def validate_binding_rows(rows, prompts, sources, tokenizer):
    if len(rows) != len(prompts) or len(rows) != len(sources):
        raise AssertionError("binding row count mismatch")
    for index, (row, prompt, source) in enumerate(zip(rows, prompts, sources)):
        encoded = tokenizer(prompt, add_special_tokens=True,
                            return_offsets_mapping=True)
        ids = list(encoded["input_ids"])
        if ids != row["prompt_token_ids"]:
            raise AssertionError(f"prompt token mismatch at request {index}")
        start, end = row["source_start"], row["source_end"]
        if not (0 <= start < end <= len(ids)):
            raise AssertionError(f"invalid source range at request {index}")
        if ids[start:end] != row["source_token_ids"]:
            raise AssertionError(f"source token mismatch at request {index}")
    return True
