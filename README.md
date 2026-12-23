# GECFlow C

GECFlow C adds source-range-constrained n-gram proposals to vLLM speculative
decoding. Candidate tokens are proposed only from the tokenized source sentence.
The target model still verifies proposals. If the confirmed generation suffix has
no eligible match in the source range, C returns no proposal for that step.

This repository contains the C integration code and the Human-test source and
reference files. It does not contain model weights, private run logs, generated
binding files, or experiment outputs.

## Contents

- `src/gecflow_c/formal_proposers.py` implements source-only candidate lookup.
- `src/gecflow_c/formal_bindings.py` builds and checks source token ranges from
  complete rendered prompts.
- `src/gecflow_c/formal_workers.py` installs the source proposer in the vLLM
  worker.
- `scripts/run_human_test_c.py` runs a line-aligned input file and writes local
  predictions and timing metadata. Runtime outputs are ignored by Git.
- `data/Human-test/` contains the 2,683 source sentences, references, and the
  corresponding ChERRANT M2 reference.
- `tests/` contains unit tests for candidate lookup and binding-index behavior.

## Tested environment

The implementation was run with Python 3.10, vLLM 0.11.0, PyTorch 2.8.0,
Transformers 4.57.1, and tokenizers 0.22.1. The worker integration uses vLLM
internals and is version-sensitive. Do not assume compatibility with other vLLM
versions without running an integration test.

## Installation

Install the project in the same Python environment used to launch vLLM:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Model weights are not bundled. Use your own local model directory and tokenizer.
Replace every example value below with a path on your system, for example
`path/to/your/model` and `path/to/your/source_bindings.json`.

## Integration outline

1. Render every complete prompt using the same template and special-token
   behavior that will be passed to the engine.
2. Use the model's tokenizer to create source bindings and validate them before
   generation.
3. Set `GECFLOW_SOURCE_BINDINGS` to the generated binding file. This file
   contains tokenized prompt information and must be kept with the local run
   artifacts. Do not commit it.
4. Configure the tested worker class and n-gram settings in the engine.

The following example shows settings to adapt.

```python
import os
from pathlib import Path

from transformers import AutoTokenizer
from gecflow_c.formal_bindings import (
    build_runtime_bindings,
    validate_binding_rows,
)

model_path = "path/to/your/model"
template = "Correct the sentence and return only the result:\n{text}"
sources = ["Example source sentence."]
prompts = [template.replace("{text}", source) for source in sources]
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

binding_path = Path("path/to/your/source_bindings.json")
_, binding_rows = build_runtime_bindings(
    tokenizer, prompts, sources, template, binding_path
)
validate_binding_rows(binding_rows, prompts, sources, tokenizer)
os.environ["GECFLOW_SOURCE_BINDINGS"] = str(binding_path.resolve())

engine_config = {
    "model": model_path,
    "speculative_config": {
        "method": "ngram",
        "num_speculative_tokens": 4,
        "prompt_lookup_min": 1,
        "prompt_lookup_max": 4,
    },
    "worker_cls": "gecflow_c.formal_workers.StrictSourceWorker",
}
```

To run the packaged Human-test source file after creating a prompt template for
your model:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_human_test_c.py --model "path/to/your/model" --source "data/Human-test/human_test.src" --template-file "path/to/your/prompt_template.txt" --output-dir "runs/human-test-c-run-1"
```

This runner uses greedy decoding and performs five warm-up calls. Reported total
time includes prompt rendering, binding preparation, inference, and output
collection. Model/tokenizer loading and warm-up are excluded. Verify the default
engine and proposal settings against the model and vLLM version used in your own
study.

The binding check raises an error when the runtime prompt token sequence does
not match a prepared binding. A valid binding with no source suffix match is a
normal no-proposal case. Ensure the package is importable by the engine's worker
processes as well as by the launching process.

## Human-test files

See [`data/Human-test/DATASET_CARD.md`](data/Human-test/DATASET_CARD.md) for
file formats, checksums, privacy notes, and release status. Do not remove or
rewrite individual examples without creating a separately identified dataset
version, since that changes benchmark contents and scores.

## Licensing

No code or dataset license has been selected in this staging copy. Add the
appropriate license files before treating the GitHub repository as an open
source release. Code and Human-test data may require different licenses.
