"""Phase 4 tests for py-libp2p Active Mesh transport (/opengp/active/1.0.0, TLS 1.3, Relay v2)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import socket
import stat
import subprocess
import sys
import time
from typing import List, Tuple

from libp2p.crypto.ed25519 import create_new_key_pair
from libp2p.peer.id import ID
import pytest

from opengp_mesh.common.config import GRPC_CHANNEL_OPTIONS
from opengp_mesh.common.models import PeerTarget, SamplingParams
from opengp_mesh.common.p2p_transport import ActiveP2PNode
from opengp_mesh.common.transport import GrpcTlsConfig, P2PConfig, TransportError, create_coordinator_channel
from opengp_mesh.proto import active_mesh_pb2 as pb2
from opengp_mesh.proto import active_mesh_pb2_grpc as pb2_grpc
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer

from .gguf_fixture import write_tiny_llama_gguf
from .test_e2e_mesh import _run_opengp_infer_greedy
from .test_transport_and_tls import _issue_test_pki

REPO_ROOT = Path(__file__).resolve().parent.parent


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("opengp_cli_main_p2p", REPO_ROOT / "main.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _boot_p2p_workers(
    model_path: Path,
    server_port: int,
    count: int = 3,
    disable_direct_listen: bool = False,
    key_dir: Path | None = None,
) -> List[ActiveWorkerServer]:
    workers: List[ActiveWorkerServer] = []
    for idx in range(count):
        key_path = str(key_dir / f"w{idx}.key") if key_dir is not None else None
        p2p_cfg = P2PConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            advertise_host="127.0.0.1",
            key_path=key_path,
            disable_direct_listen=disable_direct_listen,
        )
        w = ActiveWorkerServer(
            worker_id=f"w{idx}",
            server_endpoint=f"127.0.0.1:{server_port}",
            host="127.0.0.1",
            port=0,
            advertise_host="127.0.0.1",
            model_paths=[model_path],
            device="cpu",
            n_threads=2,
            transport="p2p",
            p2p_config=p2p_cfg,
        )
        w.start(register=True, register_timeout=15.0)
        workers.append(w)
    return workers


def test_p2p_server_and_worker_gateway_parity_against_opengp_infer(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_p2p.gguf", n_layers=6)
    prompts = ["Hello world", "Testing OpenGP"]
    max_tokens = 10
    ctx_size = 128

    baseline_outputs = [
        _run_opengp_infer_greedy(model_path, p, max_tokens=max_tokens, ctx_size=ctx_size)
        for p in prompts
    ]
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    # 1. --transport p2p + --gateway-mode server
    srv_a = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        transport="p2p",
        p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"),
    )
    srv_a.start()
    workers_a = _boot_p2p_workers(model_path, srv_a.port, count=3)
    try:
        assert srv_a.p2p_relay_addrs
        assignments_a = srv_a.assign_pipeline(min_workers=3, wait_timeout_sec=15.0, ctx_size=ctx_size)
        assert [(a.layer_start, a.layer_end) for a in assignments_a] == [(0, 2), (2, 4), (4, 6)]
        assert all(a.peer_id and a.peer_addrs for a in assignments_a)

        status_a = srv_a.handle_get_cluster_status()
        assert status_a.transport_mode == "p2p"
        assert len(status_a.p2p_relay_addrs) >= 1
        assert all(w.peer_id and len(w.peer_addrs) >= 1 for w in status_a.workers)
        assert all(s.peer_id for s in status_a.stages)

        res_a = srv_a.run_batch(prompts=prompts, max_tokens=max_tokens, sampling=greedy)
        for idx, res in enumerate(res_a):
            assert res.response_text == baseline_outputs[idx]
            assert len(res.prefill_telemetry) == 3
            assert len(res.last_decode_telemetry) == 3
        srv_a.unload_pipeline()
    finally:
        for w in workers_a:
            w.stop()
        srv_a.stop()

    # 2. --transport p2p + --gateway-mode worker (streaming RunPrompt over /opengp/active/1.0.0)
    srv_b = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="worker",
        model_id="tiny_p2p.gguf",
        lm_head_device="cpu",
        transport="p2p",
        p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"),
    )
    srv_b.start()
    workers_b = _boot_p2p_workers(model_path, srv_b.port, count=3)
    try:
        assignments_b = srv_b.assign_pipeline(
            min_workers=3,
            wait_timeout_sec=15.0,
            ctx_size=ctx_size,
            gateway_worker_id="w0",
        )
        assert assignments_b[0].worker_id == "w0"
        assert assignments_b[0].enable_gateway is True

        streamed_b: List[Tuple[int, int, str]] = []
        res_b = srv_b.run_batch(
            prompts=prompts,
            max_tokens=max_tokens,
            sampling=greedy,
            on_token=lambda p_idx, tid, piece: streamed_b.append((p_idx, tid, piece)),
        )
        for idx, res in enumerate(res_b):
            assert res.response_text == baseline_outputs[idx]
        prompt0_chunks = [c for c in streamed_b if c[0] == 0 and c[1] >= 0]
        assert len(prompt0_chunks) == max_tokens
        assert "".join(c[2] for c in streamed_b if c[0] == 0) == baseline_outputs[0]
        srv_b.unload_pipeline()
    finally:
        for w in workers_b:
            w.stop()
        srv_b.stop()

    # 3. Verify lazy import isolation: --transport grpc imports no libp2p; --transport p2p (passive OFF) imports no rs_p2p/zfec
    grpc_check = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT / "src")!r})
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer
srv = CentralServer(host="127.0.0.1", port=0, gateway_mode="server", model_path={str(model_path)!r}, lm_head_device="cpu")
w = ActiveWorkerServer(worker_id="iso-g", host="127.0.0.1", port=0, advertise_host="127.0.0.1", model_paths=[{str(model_path)!r}], device="cpu", n_threads=2)
srv.start(); w.start(register=False)
w.stop(); srv.stop()
assert "libp2p" not in sys.modules
assert "rs_p2p" not in sys.modules
assert "zfec" not in sys.modules
print("GRPC_ISOLATION_OK")
"""
    proc_grpc = subprocess.run(
        [sys.executable, "-c", grpc_check],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "GRPC_ISOLATION_OK" in proc_grpc.stdout

    p2p_check = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT / "src")!r})
from opengp_mesh.common.models import SamplingParams
from opengp_mesh.common.transport import P2PConfig
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer
srv = CentralServer(host="127.0.0.1", port=0, gateway_mode="server", model_path={str(model_path)!r}, lm_head_device="cpu", transport="p2p", p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"))
srv.start()
w = ActiveWorkerServer(worker_id="iso-p2p", server_endpoint=f"127.0.0.1:{{srv.port}}", host="127.0.0.1", port=0, advertise_host="127.0.0.1", model_paths=[{str(model_path)!r}], device="cpu", n_threads=2, transport="p2p", p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"))
w.start(register=True, register_timeout=10.0)
srv.assign_pipeline(min_workers=1, wait_timeout_sec=10.0, ctx_size=128)
res = srv.run_batch(["Hello world"], max_tokens=4, sampling=SamplingParams(temperature=0.0, repeat_penalty=1.0))[0]
assert res.generated_tokens == 4
w.stop(); srv.stop()
assert "libp2p" in sys.modules
assert "rs_p2p" not in sys.modules
assert "zfec" not in sys.modules
print("P2P_PASSIVE_OFF_ISOLATION_OK")
"""
    proc_p2p = subprocess.run(
        [sys.executable, "-c", p2p_check],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "P2P_PASSIVE_OFF_ISOLATION_OK" in proc_p2p.stdout


def test_p2p_relayed_only_symmetric_nat_parity_and_tampered_peer_id_rejected(
    tmp_path: Path,
) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_nat.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 10
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    for mode in ("server", "worker"):
        srv = CentralServer(
            host="127.0.0.1",
            port=0,
            gateway_mode=mode,
            model_path=model_path if mode == "server" else None,
            model_id="tiny_nat.gguf",
            lm_head_device="cpu",
            transport="p2p",
            p2p_config=P2PConfig(
                listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"
            ),
        )
        srv.start()
        # All workers simulate strict symmetric NAT: disable_direct_listen=True -> 100% /p2p-circuit!
        workers = _boot_p2p_workers(
            model_path,
            srv.port,
            count=3,
            disable_direct_listen=True,
        )
        try:
            for w in workers:
                assert w.port == 0
                assert w.peer_addrs, f"Worker {w.worker_id} missing relayed peer_addrs"
                assert all("/p2p-circuit/p2p/" in addr for addr in w.peer_addrs)

            assignments = srv.assign_pipeline(
                min_workers=3,
                wait_timeout_sec=15.0,
                ctx_size=ctx_size,
                gateway_worker_id=("w0" if mode == "worker" else None),
            )
            assert [(a.layer_start, a.layer_end) for a in assignments] == [(0, 2), (2, 4), (4, 6)]
            res = srv.run_batch([prompt], max_tokens=max_tokens, sampling=greedy)[0]
            assert res.response_text == expected, f"NAT circuit parity mismatch in mode={mode}"
            srv.unload_pipeline()
        finally:
            for w in workers:
                w.stop()
            srv.stop()

    # Verify libp2p-tls rejects mismatched/tampered PeerID during handshake
    target_w = ActiveWorkerServer(
        worker_id="tls-victim",
        host="127.0.0.1",
        port=0,
        advertise_host="127.0.0.1",
        model_paths=[model_path],
        device="cpu",
        n_threads=2,
        transport="p2p",
        p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"),
    )
    dialer = ActiveP2PNode(
        P2PConfig(
            listen_host="127.0.0.1",
            listen_port=-1,
            enable_dcutr=False,
            enable_autonat=False,
        ),
        name="rogue-dialer",
    )
    target_w.start(register=False)
    dialer.start()
    try:
        wrong_kp = create_new_key_pair()
        wrong_pid = str(ID.from_pubkey(wrong_kp.public_key))
        assert wrong_pid != target_w.peer_id
        real_tcp_base = target_w.peer_addrs[0].split("/p2p/")[0]
        spoofed_target = PeerTarget(
            peer_id=wrong_pid,
            peer_addrs=(f"{real_tcp_base}/p2p/{wrong_pid}",),
        )
        with pytest.raises(TransportError) as exc_info:
            dialer.connect_target(spoofed_target, timeout=5.0)
        assert exc_info.value.is_unavailable
    finally:
        dialer.stop()
        target_w.stop()


def test_p2p_worker_crash_rejoin_persisted_key_and_worker_before_server(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_p2p_rejoin.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 8
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    # Part A: Persistent peer.key + crash/rejoin auto-rehydration on a new TCP port
    key_dir = tmp_path / "keys"
    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        heartbeat_interval_sec=0.5,
        lm_head_device="cpu",
        transport="p2p",
        p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"),
    )
    srv.start()
    workers = _boot_p2p_workers(model_path, srv.port, count=3, key_dir=key_dir)
    w2_rejoined: ActiveWorkerServer | None = None
    try:
        assert stat.S_IMODE((key_dir / "w2.key").stat().st_mode) == 0o600
        orig_w2_pid = workers[2].peer_id
        srv.assign_pipeline(min_workers=3, wait_timeout_sec=15.0, ctx_size=ctx_size)
        orig_session = srv.session_id

        res1 = srv.run_batch([prompt], max_tokens=max_tokens, sampling=greedy)[0]
        assert res1.response_text == expected

        workers[2].stop()
        with pytest.raises(RuntimeError):
            srv.run_batch([prompt], max_tokens=max_tokens, sampling=greedy)

        w2_rejoined = ActiveWorkerServer(
            worker_id="w2",
            server_endpoint=f"127.0.0.1:{srv.port}",
            host="127.0.0.1",
            port=0,
            advertise_host="127.0.0.1",
            model_paths=[model_path],
            device="cpu",
            n_threads=2,
            transport="p2p",
            p2p_config=P2PConfig(
                listen_host="127.0.0.1",
                listen_port=0,
                advertise_host="127.0.0.1",
                key_path=str(key_dir / "w2.key"),
            ),
        )
        w2_rejoined.start(register=True, wait_for_registration=True)
        assert w2_rejoined.peer_id == orig_w2_pid

        deadline = time.monotonic() + 8.0
        rehydrated = False
        while time.monotonic() < deadline:
            st = srv.handle_get_cluster_status()
            by_id = {w.worker_id: w for w in st.workers}
            if (
                st.session_id
                and st.session_id != orig_session
                and "w2" in by_id
                and by_id["w2"].active_session_id == st.session_id
            ):
                rehydrated = True
                break
            time.sleep(0.05)
        assert rehydrated, "P2P worker w2 did not refresh pipeline with persisted key on new port"

        res2 = srv.run_batch([prompt], max_tokens=max_tokens, sampling=greedy)[0]
        assert res2.response_text == expected
    finally:
        if w2_rejoined is not None:
            w2_rejoined.stop()
        for w in workers:
            w.stop()
        srv.stop()

    # Part B: Workers start BEFORE CentralServer(transport="p2p")
    srv_port = _pick_free_port()
    pre_workers: List[ActiveWorkerServer] = []
    for idx in range(2):
        pw = ActiveWorkerServer(
            worker_id=f"pre-p2p-{idx}",
            server_endpoint=f"127.0.0.1:{srv_port}",
            host="127.0.0.1",
            port=0,
            advertise_host="127.0.0.1",
            model_paths=[model_path],
            device="cpu",
            n_threads=2,
            transport="p2p",
            p2p_config=P2PConfig(
                listen_host="127.0.0.1",
                listen_port=0,
                advertise_host="127.0.0.1",
            ),
        )
        pw.start(register=True, wait_for_registration=False)
        pre_workers.append(pw)

    try:
        srv_pre = CentralServer(
            host="127.0.0.1",
            port=srv_port,
            gateway_mode="worker",
            model_id="tiny_p2p_rejoin.gguf",
            heartbeat_interval_sec=0.3,
            lm_head_device="cpu",
            transport="p2p",
            p2p_config=P2PConfig(
                listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"
            ),
        )
        srv_pre.start()
        try:
            srv_pre.assign_pipeline(min_workers=2, wait_timeout_sec=15.0, ctx_size=ctx_size)
            res_pre = srv_pre.run_batch([prompt], max_tokens=max_tokens, sampling=greedy)[0]
            assert res_pre.response_text == expected
        finally:
            srv_pre.stop()
    finally:
        for pw in pre_workers:
            pw.stop()


def test_p2p_combined_with_coordinator_grpc_tls_and_cli_parsing(tmp_path: Path) -> None:
    pki = _issue_test_pki(tmp_path)
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_p2p_tls.gguf", n_layers=6)
    expected = _run_opengp_infer_greedy(model_path, "Hello world", max_tokens=8, ctx_size=128)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    cli = _load_cli_module()
    parser = cli.build_parser()
    sp_args = parser.parse_args(
        [
            "server",
            "--gateway-mode",
            "worker",
            "--model-id",
            "tiny_p2p_tls.gguf",
            "--transport",
            "p2p",
            "--p2p-port",
            "4101",
            "--tls-cert",
            pki["server_cert"],
            "--tls-key",
            pki["server_key"],
        ]
    )
    sp_cfg = cli._server_p2p_from_args(sp_args)
    assert sp_cfg is not None and sp_cfg.listen_port == 4101 and sp_cfg.enable_relay_hop is True

    wp_args = parser.parse_args(
        [
            "worker",
            "--transport",
            "p2p",
            "--p2p-no-direct",
            "--p2p-port",
            "0",
            "--tls-ca",
            pki["ca_cert"],
        ]
    )
    wp_cfg = cli._worker_p2p_from_args(wp_args)
    assert wp_cfg is not None and wp_cfg.disable_direct_listen is True

    server_tls = GrpcTlsConfig(enabled=True, cert_path=pki["server_cert"], key_path=pki["server_key"])
    client_tls = GrpcTlsConfig(enabled=True, ca_cert_path=pki["ca_cert"])

    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="worker",
        model_id="tiny_p2p_tls.gguf",
        lm_head_device="cpu",
        transport="p2p",
        tls_config=server_tls,
        p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"),
    )
    srv.start()

    workers: List[ActiveWorkerServer] = []
    for idx in range(2):
        w = ActiveWorkerServer(
            worker_id=f"tls-p2p-w{idx}",
            server_endpoint=f"127.0.0.1:{srv.port}",
            host="127.0.0.1",
            port=0,
            advertise_host="127.0.0.1",
            model_paths=[model_path],
            device="cpu",
            n_threads=2,
            transport="p2p",
            tls_config=client_tls,
            p2p_config=P2PConfig(
                listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"
            ),
        )
        w.start(register=True, register_timeout=15.0)
        workers.append(w)

    cli_ch = create_coordinator_channel(
        f"127.0.0.1:{srv.port}", tls_config=client_tls, options=GRPC_CHANNEL_OPTIONS
    )
    try:
        srv.assign_pipeline(min_workers=2, wait_timeout_sec=15.0, ctx_size=128)
        stub = pb2_grpc.CoordinatorServiceStub(cli_ch)
        st = stub.GetClusterStatus(pb2.ClusterStatusRequest(), timeout=5.0)
        assert st.transport_mode == "p2p"

        pieces: List[str] = []
        for ev in stub.SubmitBatch(
            pb2.SubmitBatchRequest(prompts=["Hello world"], max_tokens=8, sampler=greedy.to_proto()),
            timeout=30.0,
        ):
            assert not ev.error
            if ev.batch_done:
                break
            if not ev.prompt_done and ev.text_piece:
                pieces.append(ev.text_piece)
        assert "".join(pieces) == expected
    finally:
        cli_ch.close()
        for w in workers:
            w.stop()
        srv.stop()
