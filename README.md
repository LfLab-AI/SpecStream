# SpecStream

SpecStream serves long-context speculative decoding with separate Target and Draft KV pools. Target verification streams historical KV from pinned host memory. Draft attention combines CPU history with GPU-resident KV. A dynamic controller chooses verification widths of 2, 4, 6, or 8 tokens. CUDA MPS lets separate Draft processes advance the next round while Target verifies the current round.

## Installation

Use Linux, two NVIDIA A800 GPUs, CUDA with MPS, Python 3.10 or newer, and a C++ compiler for the CPU attention extension. Install from the repository root.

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

For InternLM2 checkpoints, add `--internlm2` and use `--trust-remote-code` if your checkpoints require custom model code.

The launcher starts and stops a private MPS service. The default KV budgets and admission profile are for the dual-A800 configuration. Adjust the physical and logical KV slots, context length, and CPU affinity with the options in `serve.py --help`. Supply a measured timing profile with `--admission-profile` when changing hardware or model configurations. The profile maps batch and verification-width buckets to a Target window and Draft step costs.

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

SpecStream builds on [SGLang](https://github.com/sgl-project/sglang). See [LICENSE](LICENSE).
