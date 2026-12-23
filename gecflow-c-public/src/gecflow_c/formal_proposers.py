from __future__ import annotations

import json
import os
from pathlib import Path

from vllm.v1.spec_decode.ngram_proposer import NgramProposer

def source_candidate(context: list[int], source: list[int], min_n: int, max_n: int, k: int) -> list[int]:
    for width in range(min(max_n, len(context), len(source)), min_n - 1, -1):
        suffix = context[-width:]
        for position in range(len(source) - width + 1):
            if source[position:position + width] == suffix and position + width < len(source):
                return source[position + width:position + width + k]
    return []


class StrictSourceProposer(NgramProposer):
    """Source proposer with explicit runtime binding validation."""
    def __init__(self, vllm_config):
        rows = json.loads(Path(os.environ["GECFLOW_SOURCE_BINDINGS"]).read_text())
        self.bindings = {tuple(r["prompt_token_ids"]): r["source_token_ids"] for r in rows}
        self.prompt_lengths = sorted({len(k) for k in self.bindings}, reverse=True)
        self.request_sources = {}
        self.binding_successes = 0
        self.binding_failures = 0
        self.no_suffix_matches = 0
        super().__init__(vllm_config)

    def propose(self, sampled_token_ids, req_ids, num_tokens_no_spec,
                token_ids_cpu, spec_decode_unsupported_reqs):
        proposals = []
        for index, (req_id, sampled) in enumerate(zip(req_ids, sampled_token_ids)):
            count = int(num_tokens_no_spec[index])
            context = token_ids_cpu[index, :count].tolist()
            source = self.request_sources.get(req_id)
            if source is None and count == 0:
                proposals.append([])
                continue
            if source is None:
                prompt = next((tuple(context[:n]) for n in self.prompt_lengths
                               if n <= len(context) and tuple(context[:n]) in self.bindings), None)
                if prompt is None:
                    self.binding_failures += 1
                    raise RuntimeError(f"source binding failed for request {req_id}; "
                                       f"runtime prompt prefix does not match any binding")
                source = self.bindings[prompt]
                self.request_sources[req_id] = source
                self.binding_successes += 1
            candidate = []
            if sampled and req_id not in spec_decode_unsupported_reqs and count < self.max_model_len:
                candidate = source_candidate(context, source, self.min_n, self.max_n, self.k)
                if not candidate:
                    self.no_suffix_matches += 1
            proposals.append(candidate)
        return proposals
