"""End-to-end M2 active mesh parity tests against standalone C++ opengp_infer."""

from __future__ import annotations

from concurrent import futures
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import grpc
import pytest

from opengp_mesh.common.config import GRPC_CHANNEL_OPTIONS
from opengp_mesh.common.models import SamplingParams
from opengp_mesh.proto import active_mesh_pb2 as pb2
from opengp_mesh.proto import active_mesh_pb2_grpc as pb2_grpc
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer, ModelCatalog

from .gguf_fixture import write_tiny_llama_gguf

OPENGP_INFER_BIN = Path("/home/suriya/Projects/Inference-System/build/opengp_infer")


def _run_opengp_infer_greedy(
    model_path: Path,
    prompt: str,
    max_tokens: int = 12,
    ctx_size: int = 128,
) -> str:
    """Invoke standalone opengp_infer and extract generated continuation text."""
    assert OPENGP_INFER_BIN.is_file(), f"Missing {OPENGP_INFER_BIN}"
    cmd = [
        str(OPENGP_INFER_BIN),
        "--model",
        str(model_path),
        "--device",
        "cpu",
        "--lm-head",
        "cpu",
        "--ctx-size",
        str(ctx_size),
        "--temp",
        "0",
        "--repeat-penalty",
        "1.0",
        "--max-tokens",
        str(max_tokens),
        "--prompt",
        prompt,
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    stdout = proc.stdout

    marker = f'Prompt: "{prompt}"\n\n'
    assert marker in stdout, f"Unexpected opengp_infer output:\n{stdout}"
    body = stdout.split(marker, 1)[1]
    stats_sep = "\n-----------------------------------------------------------------"
    assert stats_sep in body, f"Missing stats separator in opengp_infer output:\n{stdout}"
    raw_output = body.split(stats_sep, 1)[0]

    # Raw completion models (no chat template) echo prompt before generated continuation
    assert raw_output.startswith(prompt), (
        f"Expected echoed prompt prefix {prompt!r} in {raw_output!r}"
    )
    return raw_output[len(prompt) :]


def _boot_workers(model_path: Path, server_port: int, count: int = 3) -> List[ActiveWorkerServer]:
    workers: List[ActiveWorkerServer] = []
    for idx in range(count):
        w = ActiveWorkerServer(
            worker_id=f"w{idx}",
            server_endpoint=f"127.0.0.1:{server_port}",
            host="127.0.0.1",
            port=0,
            advertise_host="127.0.0.1",
            model_paths=[model_path],
            device="cpu",
            n_threads=2,
        )
        w.start(register=True, register_timeout=10.0)
        workers.append(w)
    return workers


def test_e2e_server_and_worker_gateway_parity_against_opengp_infer(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_mesh.gguf", n_layers=6)
    prompts = ["Hello world", "Testing OpenGP"]
    max_tokens = 12
    ctx_size = 128

    baseline_outputs = [
        _run_opengp_infer_greedy(model_path, p, max_tokens=max_tokens, ctx_size=ctx_size)
        for p in prompts
    ]
    assert all(len(text) > 0 for text in baseline_outputs), baseline_outputs

    greedy = SamplingParams(
        temperature=0.0,
        top_k=40,
        top_p=0.90,
        min_p=0.05,
        repeat_penalty=1.0,
        repeat_last_n=64,
        seed=0,
    )

    # 1. --gateway-mode server: Central Server runs Gateway, 3 workers run pure ReasoningEngine slices
    srv_mode = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        heartbeat_interval_sec=1.0,
    )
    srv_mode.start()
    workers_a = _boot_workers(model_path, srv_mode.port, count=3)
    try:
        assignments = srv_mode.assign_pipeline(
            min_workers=3,
            wait_timeout_sec=10.0,
            ctx_size=ctx_size,
            kv_precision="f16",
            activation_dtype="f32",
        )
        assert [(a.layer_start, a.layer_end) for a in assignments] == [(0, 2), (2, 4), (4, 6)]
        assert all(not a.enable_gateway for a in assignments)
        assert srv_mode.effective_ctx_size == ctx_size

        streamed_a: List[Tuple[int, int, str]] = []
        results_a = srv_mode.run_batch(
            prompts=prompts,
            max_tokens=max_tokens,
            sampling=greedy,
            on_token=lambda p_idx, tid, piece: streamed_a.append((p_idx, tid, piece)),
        )
        assert len(results_a) == 2
        for idx, res in enumerate(results_a):
            assert res.response_text == baseline_outputs[idx], (
                f"Prompt {idx} server-gateway mismatch: {res.response_text!r} != {baseline_outputs[idx]!r}"
            )
            assert res.generated_tokens == max_tokens
            assert len(res.prefill_telemetry) == 3
            assert all(t.compute_ms > 0.0 for t in res.prefill_telemetry)
            assert len(res.last_decode_telemetry) == 3

        assert len(streamed_a) >= 2 * max_tokens
        srv_mode.unload_pipeline()
    finally:
        for w in workers_a:
            w.stop()
        srv_mode.stop()

    # 2. --gateway-mode worker: Zero-model Central Server delegates Gateway to Stage 0
    wrk_mode = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="worker",
        model_id="tiny_mesh.gguf",
        lm_head_device="cpu",
        heartbeat_interval_sec=1.0,
    )
    wrk_mode.start()
    workers_b = _boot_workers(model_path, wrk_mode.port, count=3)
    try:
        assignments_b = wrk_mode.assign_pipeline(
            min_workers=3,
            wait_timeout_sec=10.0,
            ctx_size=ctx_size,
            kv_precision="f16",
            activation_dtype="f32",
            gateway_worker_id="w0",
        )
        assert assignments_b[0].worker_id == "w0"
        assert assignments_b[0].enable_gateway is True
        assert all(not a.enable_gateway for a in assignments_b[1:])
        assert [(a.layer_start, a.layer_end) for a in assignments_b] == [(0, 2), (2, 4), (4, 6)]

        streamed_b: List[Tuple[int, int, str]] = []
        results_b = wrk_mode.run_batch(
            prompts=prompts,
            max_tokens=max_tokens,
            sampling=greedy,
            on_token=lambda p_idx, tid, piece: streamed_b.append((p_idx, tid, piece)),
        )
        assert len(results_b) == 2
        for idx, res in enumerate(results_b):
            assert res.response_text == baseline_outputs[idx], (
                f"Prompt {idx} worker-gateway mismatch: {res.response_text!r} != {baseline_outputs[idx]!r}"
            )
            assert res.generated_tokens == max_tokens
            assert len(res.prefill_telemetry) == 3
            assert all(t.compute_ms > 0.0 for t in res.prefill_telemetry)
            assert len(res.last_decode_telemetry) == 3

        # Verify tokens streamed incrementally before completion (separate chunks per token)
        prompt0_chunks = [c for c in streamed_b if c[0] == 0 and c[1] >= 0]
        assert len(prompt0_chunks) == max_tokens
        assert "".join(c[2] for c in streamed_b if c[0] == 0) == baseline_outputs[0]

        wrk_mode.unload_pipeline()
    finally:
        for w in workers_b:
            w.stop()
        wrk_mode.stop()


def test_effective_ctx_size_enforcement_and_clean_teardown(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_ctx.gguf", n_layers=6)
    baseline_threads = {t.ident for t in threading.enumerate()}

    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
    )
    srv.start()
    workers = _boot_workers(model_path, srv.port, count=2)

    # Simulate worker 1 auto-halving ctx_size under tight VRAM (reports actual_ctx_size=8 when 64 requested)
    orig_assign = workers[1].handle_assign_stage

    def clamped_assign(req):
        resp = orig_assign(req)
        if resp.ok:
            resp.actual_ctx_size = min(resp.actual_ctx_size, 8)
        return resp

    workers[1].handle_assign_stage = clamped_assign

    try:
        assignments = srv.assign_pipeline(
            min_workers=2,
            wait_timeout_sec=10.0,
            ctx_size=64,
            activation_dtype="f16",
        )
        assert [(a.layer_start, a.layer_end) for a in assignments] == [(0, 3), (3, 6)]
        assert srv.effective_ctx_size == 8

        results = srv.run_batch(
            prompts=["Hi"],
            max_tokens=20,
            sampling=SamplingParams(temperature=0.0, repeat_penalty=1.0),
        )
        assert len(results) == 1
        assert results[0].stop_reason == "ctx_limit"
        assert results[0].prompt_tokens + results[0].generated_tokens <= 8 + 1

        srv.unload_pipeline()
    finally:
        for w in workers:
            w.stop()
        srv.stop()

    leaked = [
        t.name
        for t in threading.enumerate()
        if t.ident not in baseline_threads
        and (t.name.startswith("worker-hb-") or t.name.startswith("run-prompt-"))
    ]
    assert leaked == []


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_worker_starts_before_server_and_auto_reregisters_on_restart(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_rejoin.gguf", n_layers=6)
    expected = _run_opengp_infer_greedy(model_path, "Hello world", max_tokens=6, ctx_size=128)
    server_port = _pick_free_port()

    # Start 2 workers BEFORE any CentralServer is running (wait_for_registration=False)
    workers: List[ActiveWorkerServer] = []
    for idx in range(2):
        w = ActiveWorkerServer(
            worker_id=f"pre-w{idx}",
            server_endpoint=f"127.0.0.1:{server_port}",
            host="127.0.0.1",
            port=0,
            advertise_host="127.0.0.1",
            model_paths=[model_path],
            device="cpu",
            n_threads=2,
        )
        w.start(register=True, wait_for_registration=False)
        workers.append(w)

    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    try:
        # Boot Server #1 -> workers auto-register in background without restarting workers
        srv1 = CentralServer(
            host="127.0.0.1",
            port=server_port,
            gateway_mode="server",
            model_path=model_path,
            heartbeat_interval_sec=0.3,
            lm_head_device="cpu",
        )
        srv1.start()
        try:
            assignments1 = srv1.assign_pipeline(min_workers=2, wait_timeout_sec=10.0, ctx_size=128)
            assert [(a.layer_start, a.layer_end) for a in assignments1] == [(0, 3), (3, 6)]
            res1 = srv1.run_batch(["Hello world"], max_tokens=6, sampling=greedy)[0]
            assert res1.response_text == expected
        finally:
            srv1.stop()

        # Boot Server #2 on the SAME port (in worker gateway mode) while same workers keep running
        srv2 = CentralServer(
            host="127.0.0.1",
            port=server_port,
            gateway_mode="worker",
            model_id="tiny_rejoin.gguf",
            heartbeat_interval_sec=0.3,
            lm_head_device="cpu",
        )
        srv2.start()
        try:
            assignments2 = srv2.assign_pipeline(min_workers=2, wait_timeout_sec=10.0, ctx_size=128)
            assert [(a.layer_start, a.layer_end) for a in assignments2] == [(0, 3), (3, 6)]
            res2 = srv2.run_batch(["Hello world"], max_tokens=6, sampling=greedy)[0]
            assert res2.response_text == expected
        finally:
            srv2.stop()
    finally:
        for w in workers:
            w.stop()


def test_daemon_status_and_concurrent_submit_batch_parity(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_daemon.gguf", n_layers=6)
    prompts = ["Hello world", "Testing OpenGP"]
    max_tokens = 8
    ctx_size = 128

    baseline = [
        _run_opengp_infer_greedy(model_path, p, max_tokens=max_tokens, ctx_size=ctx_size)
        for p in prompts
    ]

    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
    )
    srv.start()
    workers = _boot_workers(model_path, srv.port, count=2)
    try:
        srv.assign_pipeline(min_workers=2, wait_timeout_sec=10.0, ctx_size=ctx_size)

        channel = grpc.insecure_channel(f"127.0.0.1:{srv.port}", options=GRPC_CHANNEL_OPTIONS)
        try:
            stub = pb2_grpc.CoordinatorServiceStub(channel)
            status = stub.GetClusterStatus(pb2.ClusterStatusRequest(), timeout=10.0)
            assert status.ok is True
            assert status.pipeline_ready is True
            assert status.gateway_mode == "server"
            assert status.model_id == "tiny_daemon.gguf"
            assert status.effective_ctx_size == ctx_size
            assert len(status.workers) == 2
            assert [(s.layer_start, s.layer_end) for s in status.stages] == [(0, 3), (3, 6)]

            greedy_proto = SamplingParams(temperature=0.0, repeat_penalty=1.0).to_proto()

            def run_submit_job() -> Tuple[List[str], List[int], bool]:
                req = pb2.SubmitBatchRequest(
                    prompts=prompts,
                    max_tokens=max_tokens,
                    sampler=greedy_proto,
                )
                pieces: Dict[int, List[str]] = {0: [], 1: []}
                prompt_done_indices: List[int] = []
                saw_batch_done = False

                for ev in stub.SubmitBatch(req, timeout=30.0):
                    assert not ev.error, f"SubmitBatch error: {ev.error}"
                    if ev.batch_done:
                        saw_batch_done = True
                        break
                    if ev.prompt_done:
                        prompt_done_indices.append(int(ev.prompt_index))
                    else:
                        if ev.text_piece:
                            pieces[int(ev.prompt_index)].append(ev.text_piece)

                return ["".join(pieces[0]), "".join(pieces[1])], prompt_done_indices, saw_batch_done

            with futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_a = pool.submit(run_submit_job)
                fut_b = pool.submit(run_submit_job)
                out_a, done_a, batch_a = fut_a.result()
                out_b, done_b, batch_b = fut_b.result()

            assert batch_a is True and batch_b is True
            assert done_a == [0, 1] and done_b == [0, 1]
            assert out_a == baseline
            assert out_b == baseline
        finally:
            channel.close()
    finally:
        for w in workers:
            w.stop()
        srv.stop()


def test_model_catalog_accepts_gguf_file_in_models_dir(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "direct_file.gguf", n_layers=6)
    catalog = ModelCatalog(models_dirs=[model_path])
    assert catalog.available_models() == ["direct_file.gguf"]
    assert catalog.resolve("direct_file.gguf") == model_path.resolve()


def test_worker_crash_and_rejoin_auto_rehydrates_stage(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_crash.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 8
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        heartbeat_interval_sec=0.5,
        lm_head_device="cpu",
    )
    srv.start()
    workers = _boot_workers(model_path, srv.port, count=3)
    w2_rejoined: ActiveWorkerServer | None = None

    try:
        assignments = srv.assign_pipeline(min_workers=3, wait_timeout_sec=10.0, ctx_size=ctx_size)
        assert [(a.worker_id, a.layer_start, a.layer_end) for a in assignments] == [
            ("w0", 0, 2),
            ("w1", 2, 4),
            ("w2", 4, 6),
        ]
        orig_session = srv.session_id

        res_before = srv.run_batch([prompt], max_tokens=max_tokens, sampling=greedy)[0]
        assert res_before.response_text == expected

        # Simulate crash of Tail worker w2 while server + w0 + w1 stay running
        w2_port = workers[2].port
        workers[2].stop()

        with pytest.raises(RuntimeError):
            srv.run_batch([prompt], max_tokens=max_tokens, sampling=greedy)

        # Restart a fresh w2 process on the same worker_id and port
        w2_rejoined = ActiveWorkerServer(
            worker_id="w2",
            server_endpoint=f"127.0.0.1:{srv.port}",
            host="127.0.0.1",
            port=w2_port,
            advertise_host="127.0.0.1",
            model_paths=[model_path],
            device="cpu",
            n_threads=2,
        )
        w2_rejoined.start(register=True, wait_for_registration=True)

        # Wait until CentralServer automatically re-hydrates w2's stage in background
        channel = grpc.insecure_channel(f"127.0.0.1:{srv.port}", options=GRPC_CHANNEL_OPTIONS)
        try:
            stub = pb2_grpc.CoordinatorServiceStub(channel)
            deadline = time.monotonic() + 5.0
            rehydrated = False
            while time.monotonic() < deadline:
                st = stub.GetClusterStatus(pb2.ClusterStatusRequest(), timeout=5.0)
                by_id = {w.worker_id: w for w in st.workers}
                if "w2" in by_id and by_id["w2"].active_session_id == orig_session:
                    rehydrated = True
                    break
                time.sleep(0.05)
            assert rehydrated, "w2 was not automatically re-hydrated to active session"

            # Subsequent prompt runs seamlessly with w0 & w1 still hot in the same session
            req = pb2.SubmitBatchRequest(
                prompts=[prompt],
                max_tokens=max_tokens,
                sampler=greedy.to_proto(),
            )
            pieces: List[str] = []
            prefill_workers: List[str] = []
            for ev in stub.SubmitBatch(req, timeout=30.0):
                assert not ev.error, f"SubmitBatch failed after w2 rejoin: {ev.error}"
                if ev.batch_done:
                    break
                if ev.prompt_done:
                    prefill_workers = [t.worker_id for t in ev.prefill_telemetry]
                elif ev.text_piece:
                    pieces.append(ev.text_piece)

            assert "".join(pieces) == expected
            assert prefill_workers == ["w0", "w1", "w2"]
            assert srv.session_id == orig_session
        finally:
            channel.close()
    finally:
        if w2_rejoined is not None:
            w2_rejoined.stop()
        for w in workers:
            w.stop()
        srv.stop()
