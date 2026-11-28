"""OpenGP Active Compute Mesh CLI (BOINC-style Central Server & Active Worker)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import sys
from pathlib import Path
from typing import List

src_dir = Path(__file__).resolve().parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from opengp_mesh.common.config import DEFAULT_SERVER_PORT, DEFAULT_WORKER_PORT
from opengp_mesh.common.models import PromptResult, SamplingParams
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer


def _load_prompts(cli_prompts: List[str] | None, prompts_file: str | None) -> List[str]:
    prompts: List[str] = []
    if cli_prompts:
        prompts.extend(cli_prompts)
    if prompts_file:
        path = Path(prompts_file).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Prompts file not found: {path}")
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("{"):
                obj = json.loads(line)
                if "prompt" not in obj:
                    raise ValueError(f"JSONL line missing 'prompt' field in {path}: {line}")
                prompts.append(str(obj["prompt"]))
            else:
                prompts.append(line)
    if not prompts:
        prompts.append("What is the capital of France? Answer concisely.")
    return prompts


def _write_results_jsonl(out_path: str, model_id: str, gateway_mode: str, results: List[PromptResult]) -> None:
    path = Path(out_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for idx, res in enumerate(results):
            record = {
                "index": idx,
                "model_id": model_id,
                "gateway_mode": gateway_mode,
                "prompt": res.prompt,
                "response_text": res.response_text,
                "generated_token_ids": res.generated_token_ids,
                "stop_reason": res.stop_reason,
                "prompt_tokens": res.prompt_tokens,
                "generated_tokens": res.generated_tokens,
                "prefill_ms": round(res.prefill_ms, 3),
                "decode_ms": round(res.decode_ms, 3),
                "prefill_telemetry": [
                    {
                        "worker_id": t.worker_id,
                        "layers": [t.layer_start, t.layer_end],
                        "compute_ms": round(t.compute_ms, 3),
                        "forward_rpc_ms": round(t.forward_rpc_ms, 3),
                        "payload_in_bytes": t.payload_in_bytes,
                        "payload_out_bytes": t.payload_out_bytes,
                    }
                    for t in res.prefill_telemetry
                ],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _run_worker(args: argparse.Namespace) -> int:
    models_dirs = list(args.models_dir or [])
    if not models_dirs and not args.model:
        default_dir = Path(__file__).resolve().parent.parent / "Inference-System" / "models"
        if default_dir.is_dir():
            models_dirs.append(str(default_dir))

    worker = ActiveWorkerServer(
        worker_id=args.worker_id,
        server_endpoint=args.server,
        host=args.host,
        port=args.port,
        advertise_host=args.advertise_host,
        models_dirs=models_dirs,
        model_paths=args.model or [],
        device=args.device,
        gpu_device_id=args.gpu_id,
        n_threads=args.threads,
        vram_utilization=args.vram_util,
    )
    worker.start(register=bool(args.server))
    print(
        f"Worker [{worker.worker_id}] listening at {worker.advertise_endpoint} "
        f"| hardware={worker.hardware.device_name} | models={worker.catalog.available_models()}"
    )

    def _handle_sig(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sig)
    try:
        worker.wait_for_termination()
    except KeyboardInterrupt:
        print(f"\nShutting down worker [{worker.worker_id}]...")
        worker.stop()
    return 0


def _run_server(args: argparse.Namespace) -> int:
    prompts = _load_prompts(args.prompts, args.prompts_file)
    sampling = SamplingParams(
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repeat_penalty=args.repeat_penalty,
        repeat_last_n=args.repeat_last_n,
        seed=args.seed,
    )

    server = CentralServer(
        host=args.host,
        port=args.port,
        gateway_mode=args.gateway_mode,
        model_path=args.model,
        model_id=args.model_id,
        lm_head_device=args.lm_head,
    )
    server.start()
    print(
        f"CentralServer listening at {server.host}:{server.port} "
        f"| gateway_mode={server.gateway_mode} | model_id={server.model_id}"
    )
    print(f"Waiting for at least {args.min_workers} active worker(s)...")

    try:
        assignments = server.assign_pipeline(
            min_workers=args.min_workers,
            wait_timeout_sec=args.wait_timeout,
            ctx_size=args.ctx_size,
            kv_precision=args.kv_precision,
            activation_dtype=args.dtype,
            vram_utilization=args.vram_util,
            gateway_worker_id=args.gateway_worker,
        )

        print(
            f"\nAssigned session={server.session_id} | model={server.model_id} "
            f"| effective_ctx={server.effective_ctx_size} | stages={len(assignments)}"
        )
        for st in assignments:
            print(
                f"  Stage {st.stage_index}: worker={st.worker_id} ({st.endpoint}) "
                f"layers=[{st.layer_start}..{st.layer_end}) backend={st.active_backend} "
                f"resident={st.n_resident_layers} streamed={st.n_streamed_layers} "
                f"gateway={st.enable_gateway} tail={st.is_tail}"
            )

        current_idx = [-1]

        def on_token(prompt_idx: int, _token_id: int, piece: str) -> None:
            if prompt_idx != current_idx[0]:
                current_idx[0] = prompt_idx
                print(f"\n=== Prompt {prompt_idx + 1}/{len(prompts)}: {prompts[prompt_idx]!r} ===")
            print(piece, end="", flush=True)

        results = server.run_batch(
            prompts=prompts,
            system_prompt=args.system,
            max_tokens=args.max_tokens,
            sampling=sampling,
            on_token=on_token,
        )
        print()
        for idx, res in enumerate(results):
            print(
                f"\n[Prompt {idx + 1} Stats] prompt_tok={res.prompt_tokens} "
                f"gen_tok={res.generated_tokens} stop={res.stop_reason} "
                f"prefill={res.prefill_ms:.1f}ms decode={res.decode_ms:.1f}ms"
            )
            for t in res.prefill_telemetry:
                print(
                    f"  Prefill [{t.worker_id} {t.layer_start}..{t.layer_end}]: "
                    f"compute={t.compute_ms:.2f}ms rpc={t.forward_rpc_ms:.2f}ms "
                    f"in={t.payload_in_bytes}B out={t.payload_out_bytes}B"
                )

        if args.out:
            _write_results_jsonl(args.out, server.model_id, server.gateway_mode, results)
            print(f"\nWrote batch results to {args.out}")
    finally:
        server.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OpenGP Active Compute Mesh & BOINC-Style Central Server"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # worker subcommand
    wp = sub.add_parser("worker", help="Start an Active Compute Worker daemon")
    wp.add_argument("--server", default=f"127.0.0.1:{DEFAULT_SERVER_PORT}", help="Central server host:port")
    wp.add_argument(
        "--worker-id",
        default=f"{socket.gethostname()}-{os.getpid()}",
        help="Unique worker identifier",
    )
    wp.add_argument("--host", default="0.0.0.0", help="Host address to bind worker gRPC server")
    wp.add_argument("--port", type=int, default=DEFAULT_WORKER_PORT, help="Port to bind worker gRPC server")
    wp.add_argument("--advertise-host", default=None, help="Reachable LAN IP/hostname advertised to server & peers")
    wp.add_argument("--models-dir", action="append", default=None, help="Directory of local .gguf files (repeatable)")
    wp.add_argument("--model", action="append", default=None, help="Explicit local .gguf file path (repeatable)")
    wp.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto", help="Compute device preference")
    wp.add_argument("--gpu-id", type=int, default=-1, help="GPU device index (-1 = auto)")
    wp.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto)")
    wp.add_argument("--vram-util", type=float, default=0.80, help="VRAM utilization fraction")

    # server subcommand
    sp = sub.add_parser("server", help="Start BOINC-style Central Server & run a batch inference job")
    sp.add_argument("--host", default="0.0.0.0", help="Host address to bind server gRPC endpoint")
    sp.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT, help="Port to bind server gRPC endpoint")
    sp.add_argument(
        "--gateway-mode",
        choices=["server", "worker"],
        default="server",
        help="Run Perception+Responder Gateway on Central Server ('server') or Active Node 0 ('worker')",
    )
    sp.add_argument("--model", default=None, help="GGUF path (server mode) or model ID/path (worker mode)")
    sp.add_argument("--model-id", default=None, help="Override canonical model ID matched against workers")
    sp.add_argument("--prompts", "--prompt", dest="prompts", action="append", default=None, help="Prompt text (repeatable)")
    sp.add_argument("--prompts-file", default=None, help="Path to newline-separated prompts or JSONL file")
    sp.add_argument("--system", default="", help="Optional system prompt")
    sp.add_argument("--out", default=None, help="Optional output JSONL file path")
    sp.add_argument("--min-workers", type=int, default=1, help="Minimum workers required before planning")
    sp.add_argument("--wait-timeout", type=float, default=60.0, help="Seconds to wait for workers")
    sp.add_argument("--ctx-size", type=int, default=512, help="Requested KV context size")
    sp.add_argument("--kv-precision", choices=["f16", "f32"], default="f16", help="KV cache precision")
    sp.add_argument("--dtype", choices=["f32", "f16"], default="f32", help="Inter-node wire activation dtype")
    sp.add_argument("--lm-head", choices=["cpu", "auto", "gpu"], default="cpu", help="LM Head placement")
    sp.add_argument("--vram-util", type=float, default=0.80, help="VRAM utilization fraction")
    sp.add_argument("--gateway-worker", default=None, help="Explicit worker_id for Gateway in worker mode")
    sp.add_argument("--temp", type=float, default=0.7, help="Sampling temperature (<= 0 = greedy)")
    sp.add_argument("--top-k", type=int, default=40, help="Top-K cutoff (0 = disabled)")
    sp.add_argument("--top-p", type=float, default=0.90, help="Top-P nucleus cutoff")
    sp.add_argument("--min-p", type=float, default=0.05, help="Min-P cutoff")
    sp.add_argument("--repeat-penalty", type=float, default=1.10, help="Repetition penalty")
    sp.add_argument("--repeat-last-n", type=int, default=64, help="Repetition lookback window")
    sp.add_argument("--seed", type=int, default=0, help="PRNG seed (0 = random)")
    sp.add_argument("--max-tokens", type=int, default=256, help="Max generated tokens per prompt")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if args.command == "worker":
        sys.exit(_run_worker(args))
    elif args.command == "server":
        sys.exit(_run_server(args))


if __name__ == "__main__":
    main()
