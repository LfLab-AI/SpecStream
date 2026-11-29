"""Check generation from a running SpecStream server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import json
import math
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def load_inputs(args):
    if args.prompt is not None:
        if any(not prompt.strip() for prompt in args.prompt):
            raise ValueError("--prompt must contain text")
        return [{"text": prompt} for prompt in args.prompt]

    inputs = []
    with args.jsonl.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL line {line_number}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"JSONL line {line_number}: expected an object")
            has_text = "text" in record
            has_ids = "input_ids" in record
            if has_text == has_ids:
                raise ValueError(
                    f"JSONL line {line_number}: provide one of text or input_ids"
                )
            if has_text:
                prompt = record["text"]
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"JSONL line {line_number}: expected nonempty text")
                inputs.append({"text": prompt})
            else:
                token_ids = record["input_ids"]
                if (
                    not isinstance(token_ids, list)
                    or not token_ids
                    or any(type(token) is not int or token < 0 for token in token_ids)
                ):
                    raise ValueError(
                        f"JSONL line {line_number}: expected a nonempty list of token IDs"
                    )
                inputs.append({"input_ids": token_ids})
    if not inputs:
        raise ValueError("JSONL contains no requests")
    return inputs


def generate(endpoint, entry, max_new_tokens, timeout):
    body = {
        **entry,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
        "stream": False,
    }
    request = Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}") from exc

    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        raise ValueError("Response is missing generated text")
    metadata = result.get("meta_info")
    if not isinstance(metadata, dict):
        raise ValueError("Response is missing generation metadata")
    finish_reason = metadata.get("finish_reason")
    if not isinstance(finish_reason, dict) or finish_reason.get("type") not in (
        "length",
        "stop",
    ):
        raise ValueError("Generation did not finish with stop or length")
    completion_tokens = metadata.get("completion_tokens")
    if type(completion_tokens) is not int or not 1 <= completion_tokens <= max_new_tokens:
        raise ValueError("Response has an invalid completion token count")
    if finish_reason["type"] == "length" and completion_tokens != max_new_tokens:
        raise ValueError("Generation reached its length limit before max_new_tokens")
    if "input_ids" in entry and metadata.get("prompt_tokens") != len(entry["input_ids"]):
        raise ValueError("Server prompt token count differs from input_ids")
    return completion_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--prompt", action="append", help="Repeat for multiple requests")
    sources.add_argument("--jsonl", type=Path, help="Use one text or input_ids object per line")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds")
    args = parser.parse_args()
    if args.concurrency < 1 or args.max_new_tokens < 1:
        parser.error("concurrency and max-new-tokens must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    try:
        url = urlsplit(args.base_url)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("base-url must be an HTTP(S) server URL")
        inputs = load_inputs(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    endpoint = args.base_url.rstrip("/") + "/generate"
    failures = []
    output_tokens = 0
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(args.concurrency, len(inputs))) as executor:
        requests = [
            executor.submit(generate, endpoint, entry, args.max_new_tokens, args.timeout)
            for entry in inputs
        ]
        for index, request in enumerate(requests, 1):
            try:
                output_tokens += request.result()
            except (HTTPException, OSError, ValueError) as exc:
                failures.append({"request": index, "error": str(exc)})
    wall_s = time.perf_counter() - start
    print(json.dumps(
        {
            "requests": len(inputs),
            "completed": len(inputs) - len(failures),
            "errors": len(failures),
            "output_tokens": output_tokens,
            "wall_s": wall_s,
            "output_tokens_per_second": output_tokens / wall_s,
            "failures": failures,
        },
        indent=2,
    ))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
