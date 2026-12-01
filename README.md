# SpecStream

SpecStream serves long-context speculative decoding with separate Target and Draft KV pools. Target verification streams historical KV from pinned host memory. Draft attention combines CPU history with GPU-resident KV. A dynamic controller chooses verification widths of 2, 4, 6, or 8 tokens. CUDA MPS lets separate Draft processes advance the next round while Target verifies the current round.

## Installation

Use Linux, NVIDIA A800 GPUs, CUDA, Python 3.10 or newer, and a C++ compiler for the CPU attention extension. The dual-GPU launcher also uses NVIDIA MPS. Install from the repository root.

```sh
python -m pip install -e ./python
```

## Serve

Start a TP2 BF16 server with a local Target and Draft checkpoint. The example uses Qwen3-32B and Qwen3-0.6B.

```sh
python scripts/specstream/serve.py \
  --target-model /models/Qwen3-32B \
  --draft-model /models/Qwen3-0.6B
```

For InternLM2 checkpoints, add `--internlm2`. Use `--tokenizer-path` for a separate tokenizer and `--trust-remote-code` if the checkpoints require custom model code.

For single-GPU long-context serving, select one GPU and set `--tp-size 1`. This configuration uses CUDA streams.

```sh
CUDA_VISIBLE_DEVICES=0 python scripts/specstream/serve.py \
  --tp-size 1 --target-model /models/Qwen3-32B --draft-model /models/Qwen3-0.6B
```

The dual-GPU launcher starts and stops a private MPS service. The default KV budgets and admission profiles are set for the selected A800 configuration. Adjust the physical and logical KV slots, context length, and CPU affinity with the options in `serve.py --help`. Supply a measured timing profile with `--admission-profile` when changing hardware or model configurations. The profile maps batch and verification-width buckets to a Target window and Draft step costs.

## End-to-end test

With the server running, send a request to the native generation API.

```sh
python scripts/specstream/check_e2e.py \
  --prompt "Explain KV caching in one sentence." \
  --max-new-tokens 64
```

For a concurrent workload, provide a JSONL file with one `{"text": "..."}` or `{"input_ids": [...]}` request per line.

```sh
python scripts/specstream/check_e2e.py \
  --jsonl prompts.jsonl --concurrency 4 --max-new-tokens 64
```

The client reports completed requests, generated tokens, elapsed time, and end-to-end token throughput.

### LongBench v2

Start the server as shown above and prepare all 503 requests with its Target tokenizer.
This example trims long contexts in the middle to fit 16,384 input tokens while keeping each question and its choices. [LongBench v2 dataset](https://huggingface.co/datasets/zai-org/LongBench-v2)

```sh
TARGET_TOKENIZER=/models/Qwen3-32B python - <<'PY'
import json
import os

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(os.environ["TARGET_TOKENIZER"])
data = hf_hub_download("zai-org/LongBench-v2", "data.json", repo_type="dataset")
input_limit = 16384

def encode(text):
    return tokenizer.encode(text, add_special_tokens=False, verbose=False)

with open(data, encoding="utf-8") as source, open("longbench_v2.jsonl", "w", encoding="utf-8") as output:
    for row in json.load(source):
        choices = "\n".join(f"{letter}. {row['choice_' + letter]}" for letter in "ABCD")
        suffix = encode(f"\n\nQuestion: {row['question']}\n{choices}\nReply with the option letter.")
        budget = input_limit - len(suffix)
        if budget <= 0:
            raise ValueError("Question and choices exceed the input token limit")
        context = encode(row["context"])
        if len(context) > budget:
            half = budget // 2
            context = context[:half] + context[-(budget - half):]
        output.write(json.dumps({"input_ids": context + suffix}) + "\n")
PY

python scripts/specstream/check_e2e.py \
  --jsonl longbench_v2.jsonl --concurrency 4 --max-new-tokens 64 --timeout 1800
```

A successful run reports `completed: 503`, `errors: 0`, and `output_tokens_per_second`.

## Runtime source

- [`csrc/specstream_smctrl`](csrc/specstream_smctrl) contains the vendored `libsmctrl` library, its CUDA validator, and build files. SpecStream uses it for optional Texture Processing Cluster (TPC) partitioning, with masks scoped to a CUDA stream or a dedicated process. See the [build and validation guide](csrc/specstream_smctrl/README.md).
- [`cpu_history_attention.cpp`](python/sglang/srt/speculative/spectre/drafter/cpu_history_attention.cpp) implements the Draft CPU attention kernel for offloaded KV, including AVX-512/AVX2 paths and OpenMP parallelism. [`cpu_history_attention.py`](python/sglang/srt/speculative/spectre/drafter/cpu_history_attention.py) manages the CPU KV pool, thread affinity, and kernel calls. [`split_attention.py`](python/sglang/srt/speculative/spectre/drafter/split_attention.py) merges the CPU and GPU attention results.

SpecStream builds on [SGLang](https://github.com/sgl-project/sglang). See [LICENSE](LICENSE).
