"""Start SpecStream with single-GPU CUDA streams or dual-GPU MPS."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--tp-size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--target-gpu-slots", type=int)
    parser.add_argument("--draft-gpu-slots", type=int)
    parser.add_argument("--logical-slots", type=int)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--max-running-requests", type=int)
    parser.add_argument("--cpu-attention-threads", type=int, default=12)
    parser.add_argument("--cpu-attention-cpusets")
    parser.add_argument("--admission-profile", type=Path)
    parser.add_argument("--internlm2", action="store_true", help="Enable InternLM2 Target and Draft support")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    use_mps = args.tp_size == 2
    if use_mps:
        gpu_slots, logical_slots, context_length, requests = 251992, 540672, 16896, 32
    elif args.internlm2:
        gpu_slots, logical_slots, context_length, requests = 32483, 36896, 32800, 1
    else:
        gpu_slots, logical_slots, context_length, requests = 25421, 29696, 40960, 1
    defaults = {
        "target_gpu_slots": gpu_slots, "draft_gpu_slots": gpu_slots,
        "logical_slots": logical_slots, "context_length": context_length,
        "max_running_requests": requests,
    }
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.admission_profile is None:
        name = "a800_admission.json" if use_mps else "a800_tp1_admission.json"
        args.admission_profile = Path(__file__).with_name(name)

    if min(args.target_gpu_slots, args.draft_gpu_slots, args.context_length,
           args.max_running_requests, args.cpu_attention_threads) <= 0:
        parser.error("KV slots, context length, running requests and CPU threads must be positive")
    if args.logical_slots <= max(args.target_gpu_slots, args.draft_gpu_slots):
        parser.error("--logical-slots must exceed each GPU KV pool")
    try:
        profile = json.loads(args.admission_profile.read_text(encoding="utf-8"))
        if not isinstance(profile.get("buckets"), dict) or not profile["buckets"]:
            parser.error("the admission profile needs a nonempty buckets object")
    except (OSError, ValueError, AttributeError) as error:
        parser.error(str(error))

    env = dict(
        os.environ,
        SPECSTREAM_NATIVE_TARGET_GPU_SLOTS=str(args.target_gpu_slots),
        SPECSTREAM_NATIVE_DRAFT_GPU_SLOTS=str(args.draft_gpu_slots),
        SPECSTREAM_NATIVE_LOGICAL_SLOTS=str(args.logical_slots),
        SPECSTREAM_NATIVE_TARGET_STAGE_TOKENS="8192",
        SPECSTREAM_NATIVE_TARGET_MIN_GPU_TAIL="512",
        SPECSTREAM_NATIVE_TARGET_HOST_BLOCKS="1",
        SPECSTREAM_GROUPED_CPU_ATTN="1",
        SPECSTREAM_GROUPED_DECODE_ONLY="1",
        SPECSTREAM_CPU_ATTN_BALANCE="1",
        SPECSTREAM_KEEP_PREFILL_GPU="1",
        SPECSTREAM_CPU_ATTN_IMPLEMENTATION="native",
        SPECSTREAM_CPU_ATTN_THREADS=str(args.cpu_attention_threads),
        SPECSTREAM_CPU_ATTN_TIMING="1",
        SPECSTREAM_NATIVE_DYNAMIC_Q="1",
        SPECSTREAM_NATIVE_Q_CONTROLLER="paper",
        SPECSTREAM_NATIVE_RESIDENT_Q_CONTROL="measured",
        SPECSTREAM_NATIVE_MULTI_Q_GRAPH="0",
        SPECSTREAM_NATIVE_ROUND_PARALLEL="1",
        SPECSTREAM_NATIVE_TARGET_FIRST_LOOKAHEAD="1",
        SPECSTREAM_NATIVE_LOOKAHEAD_PROCESS="1" if use_mps else "0",
        SPECSTREAM_NATIVE_LOOKAHEAD_SM_LIMIT="0",
        SPECSTREAM_NATIVE_LOOKAHEAD_ADMISSION=str(args.admission_profile.resolve()),
        SPECSTREAM_NATIVE_SEGMENT_STRIDE="8",
    )
    package = str(Path(__file__).resolve().parents[2] / "python")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (package, env.get("PYTHONPATH"))))
    if args.internlm2:
        env["SPECSTREAM_NATIVE_INTERNLM"] = "1"
    if args.cpu_attention_cpusets:
        env["SPECSTREAM_CPU_ATTN_CPUSETS"] = args.cpu_attention_cpusets

    command = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", args.target_model, "--speculative-draft-model-path", args.draft_model,
        "--host", args.host, "--port", str(args.port), "--tp-size", str(args.tp_size),
        "--dtype", "bfloat16", "--attention-backend", "fa3", "--page-size", "1",
        "--speculative-algorithm", "STANDALONE", "--speculative-num-steps", "7",
        "--speculative-num-draft-tokens", "8", "--speculative-eagle-topk", "1",
        "--context-length", str(args.context_length),
        "--max-total-tokens", str(args.target_gpu_slots),
        "--max-running-requests", str(args.max_running_requests),
        "--chunked-prefill-size", "4096", "--prefill-max-requests", "1",
        "--mem-fraction-static", "0.95" if use_mps else "0.98",
        "--disable-radix-cache", "--disable-overlap-schedule", "--disable-cuda-graph",
        "--disable-piecewise-cuda-graph", "--skip-server-warmup",
    ]
    if args.tokenizer_path:
        command.extend(("--tokenizer-path", args.tokenizer_path))
    if args.trust_remote_code:
        command.append("--trust-remote-code")

    if not use_mps:
        return subprocess.run(command, env=env).returncode

    mps = shutil.which("nvidia-cuda-mps-control")
    if mps is None:
        parser.error("nvidia-cuda-mps-control must be on PATH")

    with TemporaryDirectory(prefix="specstream-mps-") as directory:
        log = Path(directory, "logs")
        log.mkdir()
        env.update(CUDA_MPS_PIPE_DIRECTORY=directory, CUDA_MPS_LOG_DIRECTORY=str(log))
        subprocess.run([mps, "-d"], env=env, check=True, timeout=20)
        try:
            return subprocess.run(command, env=env).returncode
        finally:
            subprocess.run([mps], input="quit\n", text=True, env=env, check=True, timeout=20)


if __name__ == "__main__":
    raise SystemExit(main())
