"""Run a bounded GGUF dose-response sweep through a managed llama-server."""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_model(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label or not raw_path:
        raise argparse.ArgumentTypeError("model must use LABEL=/path/to/model.gguf")
    path = Path(raw_path)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"model does not exist: {path}")
    return label, path


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def request_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_until_ready(port: int, process: subprocess.Popen[bytes], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "server did not answer"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited during startup with code {process.returncode}")
        try:
            health = request_json(f"http://127.0.0.1:{port}/health", timeout=2)
            if health.get("status") in {"ok", "no slot available"}:
                return
            last_error = repr(health)
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"llama-server was not ready after {timeout}s: {last_error}")


def start_server(executable: Path, model: Path, context_size: int) -> tuple[subprocess.Popen[bytes], int]:
    port = free_port()
    command = [
        str(executable.resolve()),
        "--model",
        str(model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(context_size),
        "--parallel",
        "1",
        "--reasoning",
        "off",
        "--log-disable",
    ]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_until_ready(port, process, timeout=180)
    except Exception:
        stop_server(process)
        raise
    return process, port


def stop_server(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def write_results(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate controlled outputs from a GGUF WSP sweep")
    parser.add_argument("--server", type=Path, required=True, help="llama-server executable")
    parser.add_argument("--model", action="append", type=parse_model, required=True, help="LABEL=GGUF_PATH")
    parser.add_argument("--prompts", type=Path, required=True, help="JSON list with id and prompt fields")
    parser.add_argument("--output", type=Path, required=True, help="Incrementally written result JSON")
    parser.add_argument("--seeds", default="1234", help="Comma-separated integer seeds")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--context-size", type=int, default=2048)
    parser.add_argument("--request-timeout", type=float, default=180)
    parser.add_argument("--skip-hashes", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.server.is_file():
        raise SystemExit(f"llama-server does not exist: {args.server}")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts:
        raise SystemExit("prompts must be a nonempty JSON list")
    for item in prompts:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(item.get("prompt"), str):
            raise SystemExit("each prompt must have string id and prompt fields")
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise SystemExit("at least one seed is required")

    document: dict[str, Any] = {
        "format": "gemma-wsp.generation-sweep",
        "format_version": 1,
        "created_unix": int(time.time()),
        "config": {
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "context_size": args.context_size,
            "seeds": seeds,
            "thinking": False,
        },
        "models": [],
        "prompts": prompts,
        "generations": [],
    }

    for label, model in args.model:
        document["models"].append(
            {
                "label": label,
                "path": str(model.resolve()),
                "bytes": model.stat().st_size,
                "sha256": None if args.skip_hashes else sha256_file(model),
            }
        )
        process, port = start_server(args.server, model, args.context_size)
        try:
            for prompt in prompts:
                for seed in seeds:
                    payload = {
                        "model": label,
                        "messages": [{"role": "user", "content": prompt["prompt"]}],
                        "temperature": args.temperature,
                        "seed": seed,
                        "max_tokens": args.max_tokens,
                        "stream": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    started = time.monotonic()
                    try:
                        response = request_json(
                            f"http://127.0.0.1:{port}/v1/chat/completions",
                            payload,
                            timeout=args.request_timeout,
                        )
                        message = response["choices"][0]["message"]
                        record = {
                            "model": label,
                            "prompt_id": prompt["id"],
                            "seed": seed,
                            "content": message.get("content", ""),
                            "reasoning_content": message.get("reasoning_content"),
                            "finish_reason": response["choices"][0].get("finish_reason"),
                            "usage": response.get("usage"),
                            "elapsed_seconds": time.monotonic() - started,
                        }
                    except (
                        OSError,
                        TimeoutError,
                        urllib.error.URLError,
                        json.JSONDecodeError,
                        KeyError,
                        IndexError,
                        TypeError,
                        ValueError,
                    ) as exc:  # Preserve partial sweeps and continue.
                        record = {
                            "model": label,
                            "prompt_id": prompt["id"],
                            "seed": seed,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "elapsed_seconds": time.monotonic() - started,
                        }
                    document["generations"].append(record)
                    write_results(args.output, document)
        finally:
            stop_server(process)

    write_results(args.output, document)
    print(f"wrote {len(document['generations'])} generations to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
