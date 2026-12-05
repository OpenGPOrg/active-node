"""OpenGP Active Compute Mesh CLI (BOINC-style Central Server, Submit/Status & Active Worker)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import sys
from pathlib import Path
from typing import Dict, List, Optional

src_dir = Path(__file__).resolve().parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from opengp_mesh.common.config import (
    DEFAULT_CHECKPOINT_DTYPE,
    DEFAULT_CHECKPOINT_INTERVAL,
    DEFAULT_FAILOVER_WAIT_SEC,
    DEFAULT_RS_K,
    DEFAULT_RS_M,
    DEFAULT_SERVER_P2P_PORT,
    DEFAULT_SERVER_PORT,
    DEFAULT_TRANSPORT,
    DEFAULT_WORKER_P2P_PORT,
    DEFAULT_WORKER_PORT,
    GRPC_CHANNEL_OPTIONS,
    INSPECT_TIMEOUT_SEC,
    VALID_TRANSPORTS,
)
from opengp_mesh.common.models import PromptResult, SamplingParams, StageTelemetry
from opengp_mesh.common.passive_store import PassiveStorageConfig
from opengp_mesh.common.transport import GrpcTlsConfig, P2PConfig, create_coordinator_channel
from opengp_mesh.proto import active_mesh_pb2 as pb2
from opengp_mesh.proto import active_mesh_pb2_grpc as pb2_grpc
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer


def _load_prompts(
    cli_prompts: List[str] | None,
    prompts_file: str | None,
    allow_empty: bool = False,
) -> List[str]:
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
    if not prompts and not allow_empty:
        prompts.append("What is the capital of France? Answer concisely.")
    return prompts


def _write_results_jsonl(
    out_path: str, model_id: str, gateway_mode: str, results: List[PromptResult]
) -> None:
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


def _print_assignments(server: CentralServer) -> None:
    print(
        f"\nAssigned session={server.session_id} | model={server.model_id} "
        f"| effective_ctx={server.effective_ctx_size} | stages={len(server.assignments)}"
    )
    for st in server.assignments:
        print(
            f"  Stage {st.stage_index}: worker={st.worker_id} ({st.endpoint}) "
            f"layers=[{st.layer_start}..{st.layer_end}) backend={st.active_backend} "
            f"resident={st.n_resident_layers} streamed={st.n_streamed_layers} "
            f"gateway={st.enable_gateway} tail={st.is_tail}"
        )


def _print_prompt_stats(idx: int, res: PromptResult) -> None:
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


def _print_cluster_status(status: pb2.ClusterStatusResponse) -> None:
    passive = status.passive_storage
    passive_str = (
        f"ON(k={passive.rs_k},m={passive.rs_m},interval={passive.checkpoint_interval},"
        f"dtype={passive.checkpoint_dtype},seeds={list(passive.seed_endpoints)})"
        if status.HasField("passive_storage") and passive.enabled
        else "OFF"
    )
    print(
        f"Cluster Status: gateway_mode={status.gateway_mode} | transport={status.transport_mode or 'grpc'} "
        f"| model_id={status.model_id} "
        f"| pipeline_ready={status.pipeline_ready} | session={status.session_id or '<none>'} "
        f"| effective_ctx={status.effective_ctx_size} | passive={passive_str} "
        f"| failover={status.failover_policy or 'off'} (wait={status.failover_wait_sec:.1f}s)"
    )
    if status.p2p_relay_addrs:
        print(f"Coordinator P2P Relays: {list(status.p2p_relay_addrs)}")
    active_ids = {st.worker_id for st in status.stages}
    standby_count = sum(1 for w in status.workers if w.worker_id not in active_ids) if status.stages else 0
    print(f"Live Workers ({len(status.workers)}, standby={standby_count}):")
    for w in status.workers:
        print(
            f"  - {w.worker_id} ({w.endpoint}) | {w.hardware.device_name} "
            f"| models={list(w.available_models)} | session={w.active_session_id or '<idle>'}"
        )
    if status.stages:
        print(f"Active Pipeline Stages ({len(status.stages)}):")
        for st in status.stages:
            print(
                f"  Stage {st.stage_index}: worker={st.worker_id} ({st.endpoint}) "
                f"layers=[{st.layer_start}..{st.layer_end}) backend={st.active_backend} "
                f"resident={st.n_resident_layers} streamed={st.n_streamed_layers} "
                f"gateway={st.enable_gateway} tail={st.is_tail}"
            )


def _sampling_from_args(args: argparse.Namespace) -> SamplingParams:
    return SamplingParams(
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repeat_penalty=args.repeat_penalty,
        repeat_last_n=args.repeat_last_n,
        seed=args.seed,
    )


def _add_sampling_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--temp", type=float, default=0.7, help="Sampling temperature (<= 0 = greedy)")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K cutoff (0 = disabled)")
    parser.add_argument("--top-p", type=float, default=0.90, help="Top-P nucleus cutoff")
    parser.add_argument("--min-p", type=float, default=0.05, help="Min-P cutoff")
    parser.add_argument("--repeat-penalty", type=float, default=1.10, help="Repetition penalty")
    parser.add_argument("--repeat-last-n", type=int, default=64, help="Repetition lookback window")
    parser.add_argument("--seed", type=int, default=0, help="PRNG seed (0 = random)")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max generated tokens per prompt")


def _add_client_tls_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tls",
        action="store_true",
        help="Enable gRPC TLS when connecting to CentralServer",
    )
    parser.add_argument("--tls-ca", default=None, help="CA certificate PEM path to verify CentralServer")
    parser.add_argument("--tls-cert", default=None, help="Client certificate PEM path (optional mTLS)")
    parser.add_argument("--tls-key", default=None, help="Client private key PEM path (optional mTLS)")
    parser.add_argument(
        "--tls-server-name",
        default=None,
        help="Override expected TLS certificate hostname/SAN for CentralServer",
    )


def _client_tls_from_args(args: argparse.Namespace) -> Optional[GrpcTlsConfig]:
    cfg = GrpcTlsConfig(
        enabled=bool(getattr(args, "tls", False)),
        ca_cert_path=getattr(args, "tls_ca", None),
        cert_path=getattr(args, "tls_cert", None),
        key_path=getattr(args, "tls_key", None),
        server_name_override=getattr(args, "tls_server_name", None),
    )
    return cfg if cfg.is_active() else None


def _server_tls_from_args(args: argparse.Namespace) -> Optional[GrpcTlsConfig]:
    ca = getattr(args, "tls_ca", None)
    cert = getattr(args, "tls_cert", None)
    key = getattr(args, "tls_key", None)
    if not any([ca, cert, key]):
        return None
    return GrpcTlsConfig(
        enabled=True,
        ca_cert_path=ca,
        cert_path=cert,
        key_path=key,
        require_client_cert=bool(ca),
    )


def _parse_csv_flags(values: Optional[List[str]]) -> List[str]:
    out: List[str] = []
    for raw in values or []:
        for part in str(raw).split(","):
            ep = part.strip()
            if ep:
                out.append(ep)
    return out


def _server_p2p_from_args(args: argparse.Namespace) -> Optional[P2PConfig]:
    if getattr(args, "transport", DEFAULT_TRANSPORT) != "p2p":
        return None
    listen_host = getattr(args, "p2p_host", None) or args.host
    adv_host = getattr(args, "p2p_advertise_host", None)
    if not adv_host and listen_host in ("0.0.0.0", "::", ""):
        adv_host = "127.0.0.1"
    return P2PConfig(
        listen_host=listen_host,
        listen_port=int(getattr(args, "p2p_port", DEFAULT_SERVER_P2P_PORT)),
        advertise_host=adv_host,
        key_path=getattr(args, "p2p_key", None),
        psk=getattr(args, "p2p_psk", None),
        enable_relay_hop=True,
    )


def _worker_p2p_from_args(args: argparse.Namespace) -> Optional[P2PConfig]:
    if getattr(args, "transport", DEFAULT_TRANSPORT) != "p2p":
        return None
    listen_host = getattr(args, "p2p_host", None) or args.host
    adv_host = getattr(args, "p2p_advertise_host", None) or args.advertise_host
    if not adv_host and listen_host in ("0.0.0.0", "::", ""):
        adv_host = "127.0.0.1"
    return P2PConfig(
        listen_host=listen_host,
        listen_port=int(getattr(args, "p2p_port", DEFAULT_WORKER_P2P_PORT)),
        advertise_host=adv_host,
        key_path=getattr(args, "p2p_key", None),
        relay_addrs=_parse_csv_flags(getattr(args, "p2p_relay", None)),
        psk=getattr(args, "p2p_psk", None),
        enable_relay_hop=False,
        disable_direct_listen=bool(getattr(args, "p2p_no_direct", False)),
    )


def _install_sigterm_handler() -> None:
    def _handle_sig(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sig)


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
        transport=args.transport,
        tls_config=_client_tls_from_args(args),
        p2p_config=_worker_p2p_from_args(args),
    )
    wait_for_reg = args.register_timeout > 0.0
    reg_timeout = args.register_timeout if wait_for_reg else 15.0
    worker.start(
        register=bool(args.server),
        register_timeout=reg_timeout,
        wait_for_registration=wait_for_reg,
    )
    print(
        f"Worker [{worker.worker_id}] listening ({worker.transport}) at {worker.advertise_endpoint} "
        f"| peer_id={worker.peer_id or '<none>'} | hardware={worker.hardware.device_name} "
        f"| models={worker.catalog.available_models()}"
    )

    _install_sigterm_handler()
    try:
        worker.wait_for_termination()
    except KeyboardInterrupt:
        print(f"\nShutting down worker [{worker.worker_id}]...")
        worker.stop()
    return 0


def _run_local_batch_and_print(
    server: CentralServer,
    prompts: List[str],
    system_prompt: str,
    max_tokens: int,
    sampling: SamplingParams,
    out_path: str | None = None,
) -> None:
    current_idx = [-1]

    def on_token(prompt_idx: int, _token_id: int, piece: str) -> None:
        if prompt_idx != current_idx[0]:
            current_idx[0] = prompt_idx
            print(f"\n=== Prompt {prompt_idx + 1}/{len(prompts)}: {prompts[prompt_idx]!r} ===")
        print(piece, end="", flush=True)

    results = server.run_batch(
        prompts=prompts,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        sampling=sampling,
        on_token=on_token,
    )
    print()
    for idx, res in enumerate(results):
        _print_prompt_stats(idx, res)

    if out_path:
        _write_results_jsonl(out_path, server.model_id, server.gateway_mode, results)
        print(f"\nWrote batch results to {out_path}")


def _run_server(args: argparse.Namespace) -> int:
    if args.serve and args.interactive:
        print("Error: --serve and --interactive cannot be combined", file=sys.stderr)
        return 2

    allow_empty = bool(args.serve or args.interactive)
    prompts = _load_prompts(args.prompts, args.prompts_file, allow_empty=allow_empty)
    sampling = _sampling_from_args(args)

    if args.wait_timeout is not None:
        wait_timeout = float(args.wait_timeout)
    elif args.serve:
        wait_timeout = None
    else:
        wait_timeout = 60.0

    seeds: List[str] = []
    for raw in args.passive_seeds or []:
        for part in str(raw).split(","):
            ep = part.strip()
            if ep:
                seeds.append(ep)

    passive_cfg = PassiveStorageConfig(
        enabled=bool(seeds),
        seed_endpoints=seeds,
        rs_k=int(args.rs_k),
        rs_m=int(args.rs_m),
        checkpoint_interval=int(args.checkpoint_interval),
        checkpoint_dtype=str(args.checkpoint_dtype),
    )

    server_tls = _server_tls_from_args(args)
    server = CentralServer(
        host=args.host,
        port=args.port,
        gateway_mode=args.gateway_mode,
        model_path=args.model,
        model_id=args.model_id,
        lm_head_device=args.lm_head,
        passive_config=passive_cfg,
        failover_policy=args.failover_policy,
        failover_wait_sec=float(args.failover_wait_sec),
        transport=args.transport,
        tls_config=server_tls,
        p2p_config=_server_p2p_from_args(args),
    )
    server.start()
    print(
        f"CentralServer listening at {server.host}:{server.port} "
        f"| gateway_mode={server.gateway_mode} | transport={server.transport} "
        f"| tls={'ON' if server_tls else 'OFF'} | model_id={server.model_id} "
        f"| passive={'ON' if passive_cfg.enabled else 'OFF'} | failover={server.failover_policy}"
    )
    if server.p2p_relay_addrs:
        print(f"Coordinator P2P Bootstrap/Relay: {server.p2p_relay_addrs}")
    print(f"Waiting for at least {args.min_workers} active worker(s)...")

    _install_sigterm_handler()
    try:
        server.assign_pipeline(
            min_workers=args.min_workers,
            wait_timeout_sec=wait_timeout,
            ctx_size=args.ctx_size,
            kv_precision=args.kv_precision,
            activation_dtype=args.dtype,
            vram_utilization=args.vram_util,
            gateway_worker_id=args.gateway_worker,
            max_active_workers=(args.max_active_workers or None),
        )
        _print_assignments(server)

        if prompts:
            _run_local_batch_and_print(
                server=server,
                prompts=prompts,
                system_prompt=args.system,
                max_tokens=args.max_tokens,
                sampling=sampling,
                out_path=args.out,
            )

        if args.interactive:
            print("\nInteractive mode ready. Type /status for cluster info, /quit to exit.\n")
            while True:
                try:
                    line = input("> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not line:
                    continue
                if line in ("/quit", "/exit"):
                    break
                if line == "/status":
                    _print_cluster_status(server.handle_get_cluster_status())
                    print()
                    continue

                def on_tok(_idx: int, _tid: int, piece: str) -> None:
                    print(piece, end="", flush=True)

                res = server.run_batch(
                    prompts=[line],
                    system_prompt=args.system,
                    max_tokens=args.max_tokens,
                    sampling=sampling,
                    on_token=on_tok,
                )[0]
                print()
                _print_prompt_stats(0, res)
                print()

        elif args.serve:
            connect_host = "127.0.0.1" if server.host in ("0.0.0.0", "::", "") else server.host
            print(
                f"\nBOINC daemon ready at {connect_host}:{server.port}. "
                f"Submit jobs with:\n"
                f"  .venv/bin/python main.py submit --server {connect_host}:{server.port} "
                f"--prompts \"Your prompt here\"\n"
                f"Inspect cluster with:\n"
                f"  .venv/bin/python main.py status --server {connect_host}:{server.port}\n"
                f"Press Ctrl+C to shut down."
            )
            try:
                server.wait_for_termination()
            except KeyboardInterrupt:
                print("\nShutting down CentralServer daemon...")

    except KeyboardInterrupt:
        print("\nInterrupted; shutting down CentralServer...")
    finally:
        server.stop()
    return 0


def _run_submit(args: argparse.Namespace) -> int:
    prompts = _load_prompts(args.prompts, args.prompts_file, allow_empty=False)
    sampling = _sampling_from_args(args)

    channel = create_coordinator_channel(
        args.server,
        tls_config=_client_tls_from_args(args),
        options=GRPC_CHANNEL_OPTIONS,
    )
    stub = pb2_grpc.CoordinatorServiceStub(channel)
    try:
        status = stub.GetClusterStatus(pb2.ClusterStatusRequest(), timeout=INSPECT_TIMEOUT_SEC)
        if not status.pipeline_ready:
            print(
                f"Error: CentralServer at {args.server} has no active pipeline ready yet "
                f"(live workers={len(status.workers)}).",
                file=sys.stderr,
            )
            return 1

        req = pb2.SubmitBatchRequest(
            prompts=prompts,
            system_prompt=args.system,
            max_tokens=int(args.max_tokens),
            sampler=sampling.to_proto(),
        )

        current_idx = -1
        pieces_by_idx: Dict[int, List[str]] = {}
        tokens_by_idx: Dict[int, List[int]] = {}
        results: List[PromptResult] = []

        for event in stub.SubmitBatch(req):
            if event.error:
                print(f"\nError from CentralServer: {event.error}", file=sys.stderr)
                return 1
            if event.batch_done:
                break
            if event.prompt_done:
                p_idx = int(event.prompt_index)
                res = PromptResult(
                    prompt=event.prompt,
                    response_text="".join(pieces_by_idx.get(p_idx, [])),
                    generated_token_ids=tokens_by_idx.get(p_idx, []),
                    stop_reason=event.stop_reason,
                    prompt_tokens=int(event.prompt_tokens),
                    generated_tokens=int(event.generated_tokens),
                    prefill_ms=float(event.prefill_ms),
                    decode_ms=float(event.decode_ms),
                    prefill_telemetry=[StageTelemetry.from_proto(t) for t in event.prefill_telemetry],
                    last_decode_telemetry=[
                        StageTelemetry.from_proto(t) for t in event.last_decode_telemetry
                    ],
                )
                results.append(res)
                print()
                _print_prompt_stats(p_idx, res)
            else:
                p_idx = int(event.prompt_index)
                if p_idx != current_idx:
                    current_idx = p_idx
                    print(
                        f"\n=== Prompt {p_idx + 1}/{len(prompts)}: {event.prompt!r} ==="
                    )
                if event.text_piece:
                    pieces_by_idx.setdefault(p_idx, []).append(event.text_piece)
                    print(event.text_piece, end="", flush=True)
                if event.token_id >= 0:
                    tokens_by_idx.setdefault(p_idx, []).append(int(event.token_id))

        if args.out:
            _write_results_jsonl(args.out, status.model_id, status.gateway_mode, results)
            print(f"\nWrote batch results to {args.out}")
        return 0
    finally:
        channel.close()


def _run_status(args: argparse.Namespace) -> int:
    channel = create_coordinator_channel(
        args.server,
        tls_config=_client_tls_from_args(args),
        options=GRPC_CHANNEL_OPTIONS,
    )
    stub = pb2_grpc.CoordinatorServiceStub(channel)
    try:
        status = stub.GetClusterStatus(pb2.ClusterStatusRequest(), timeout=INSPECT_TIMEOUT_SEC)
        _print_cluster_status(status)
        return 0
    finally:
        channel.close()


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
    wp.add_argument(
        "--register-timeout",
        type=float,
        default=0.0,
        help="Seconds to block waiting for server at startup (0 = retry in background & auto-re-register)",
    )
    wp.add_argument(
        "--transport",
        choices=list(VALID_TRANSPORTS),
        default=DEFAULT_TRANSPORT,
        help="ActiveWorkerService transport: 'grpc' (default) or 'p2p' (py-libp2p TLS 1.3 + NAT relay)",
    )
    wp.add_argument("--p2p-host", default=None, help="Bind IP/host for py-libp2p listener (defaults to --host)")
    wp.add_argument(
        "--p2p-port",
        type=int,
        default=DEFAULT_WORKER_P2P_PORT,
        help="TCP port for py-libp2p listener (0 = OS-assigned ephemeral)",
    )
    wp.add_argument(
        "--p2p-advertise-host",
        default=None,
        help="Reachable IP/hostname advertised in P2P listen multiaddrs",
    )
    wp.add_argument("--p2p-key", default=None, help="Path to persist 32-byte Ed25519 peer identity key")
    wp.add_argument(
        "--p2p-relay",
        action="append",
        default=None,
        help="Explicit Circuit Relay v2 multiaddr (repeatable or comma-separated; defaults to CentralServer relay)",
    )
    wp.add_argument("--p2p-psk", default=None, help="Optional libp2p private swarm PSK")
    wp.add_argument(
        "--p2p-no-direct",
        action="store_true",
        help="Disable direct P2P TCP listening and operate purely via Circuit Relay v2",
    )
    _add_client_tls_args(wp)

    # server subcommand
    sp = sub.add_parser("server", help="Start BOINC-style Central Server (one-shot, --interactive, or --serve)")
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
    sp.add_argument("--serve", action="store_true", help="Stay running as a persistent BOINC daemon accepting submit/status RPCs")
    sp.add_argument("-i", "--interactive", action="store_true", help="Run an interactive terminal prompt loop on the assigned pipeline")
    sp.add_argument("--min-workers", type=int, default=1, help="Minimum workers required before planning")
    sp.add_argument(
        "--wait-timeout",
        type=float,
        default=None,
        help="Seconds to wait for workers (default: 60s, or wait indefinitely with --serve)",
    )
    sp.add_argument("--ctx-size", type=int, default=512, help="Requested KV context size")
    sp.add_argument("--kv-precision", choices=["f16", "f32"], default="f16", help="KV cache precision")
    sp.add_argument("--dtype", choices=["f32", "f16"], default="f32", help="Inter-node wire activation dtype")
    sp.add_argument("--lm-head", choices=["cpu", "auto", "gpu"], default="cpu", help="LM Head placement")
    sp.add_argument("--vram-util", type=float, default=0.80, help="VRAM utilization fraction")
    sp.add_argument("--gateway-worker", default=None, help="Explicit worker_id for Gateway in worker mode")
    sp.add_argument(
        "--passive-seeds",
        action="append",
        default=None,
        help="Passive storage seed py-libp2p multiaddr(s) (e.g. /ip4/.../tcp/.../p2p/<peer_id>, repeatable or comma-separated); omit to run without passive storage (default: OFF)",
    )
    sp.add_argument("--rs-k", type=int, default=DEFAULT_RS_K, help="Reed-Solomon data shards k (default: 4)")
    sp.add_argument("--rs-m", type=int, default=DEFAULT_RS_M, help="Reed-Solomon parity shards m (default: 2)")
    sp.add_argument(
        "--checkpoint-interval",
        type=int,
        default=DEFAULT_CHECKPOINT_INTERVAL,
        help="Tokens batched per decode checkpoint upload (default: 16)",
    )
    sp.add_argument(
        "--checkpoint-dtype",
        choices=["f32", "f16"],
        default=DEFAULT_CHECKPOINT_DTYPE,
        help="Activation precision stored in passive checkpoints (default: f32)",
    )
    sp.add_argument(
        "--failover-policy",
        choices=["auto", "standby", "rejoin", "reslice", "off"],
        default=None,
        help="Mid-prompt failover policy (default: 'auto' when --passive-seeds is set, else 'off')",
    )
    sp.add_argument(
        "--failover-wait-sec",
        type=float,
        default=DEFAULT_FAILOVER_WAIT_SEC,
        help="Seconds to wait for a crashed worker to rejoin before re-slicing (default: 5.0)",
    )
    sp.add_argument(
        "--max-active-workers",
        type=int,
        default=0,
        help="Max workers placed in active pipeline (0 = use all; extra workers remain hot standbys)",
    )
    sp.add_argument("--tls-cert", default=None, help="Server TLS certificate PEM path for CoordinatorService")
    sp.add_argument("--tls-key", default=None, help="Server TLS private key PEM path for CoordinatorService")
    sp.add_argument(
        "--tls-ca",
        default=None,
        help="CA certificate PEM path for client certificate verification (enables mTLS)",
    )
    sp.add_argument(
        "--transport",
        choices=list(VALID_TRANSPORTS),
        default=DEFAULT_TRANSPORT,
        help="ActiveWorkerService transport: 'grpc' (default) or 'p2p' (py-libp2p TLS 1.3 + NAT relay)",
    )
    sp.add_argument("--p2p-host", default=None, help="Bind IP/host for Coordinator py-libp2p Bootstrap/Relay")
    sp.add_argument(
        "--p2p-port",
        type=int,
        default=DEFAULT_SERVER_P2P_PORT,
        help="TCP port for Coordinator py-libp2p Bootstrap/Relay (default: 4001)",
    )
    sp.add_argument(
        "--p2p-advertise-host",
        default=None,
        help="Reachable IP/hostname advertised in Coordinator P2P relay multiaddrs",
    )
    sp.add_argument("--p2p-key", default=None, help="Path to persist Coordinator 32-byte Ed25519 identity key")
    sp.add_argument("--p2p-psk", default=None, help="Optional libp2p private swarm PSK")
    _add_sampling_args(sp)

    # submit subcommand
    subp = sub.add_parser("submit", help="Submit a batch of prompts to a running Central Server (--serve)")
    subp.add_argument("--server", default=f"127.0.0.1:{DEFAULT_SERVER_PORT}", help="Central server host:port")
    subp.add_argument("--prompts", "--prompt", dest="prompts", action="append", default=None, help="Prompt text (repeatable)")
    subp.add_argument("--prompts-file", default=None, help="Path to newline-separated prompts or JSONL file")
    subp.add_argument("--system", default="", help="Optional system prompt")
    subp.add_argument("--out", default=None, help="Optional output JSONL file path")
    _add_client_tls_args(subp)
    _add_sampling_args(subp)

    # status subcommand
    stp = sub.add_parser("status", help="Inspect workers and assigned pipeline stages on a running Central Server")
    stp.add_argument("--server", default=f"127.0.0.1:{DEFAULT_SERVER_PORT}", help="Central server host:port")
    _add_client_tls_args(stp)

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
    elif args.command == "submit":
        sys.exit(_run_submit(args))
    elif args.command == "status":
        sys.exit(_run_status(args))


if __name__ == "__main__":
    main()
