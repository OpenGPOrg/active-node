"""Phase 3 tests covering RpcFrame proto fields, gRPC transport abstraction, backoff config, and Coordinator TLS/mTLS."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import ipaddress
import importlib.util
from pathlib import Path
from typing import Dict, Iterator, List
import warnings

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
import grpc
import pytest

from opengp_mesh.common.config import GRPC_CHANNEL_OPTIONS
from opengp_mesh.common.models import PeerTarget, SamplingParams
from opengp_mesh.common.transport import (
    GrpcTlsConfig,
    GrpcWorkerClientPool,
    GrpcWorkerServerTransport,
    TransportError,
    create_coordinator_channel,
)
from opengp_mesh.proto import active_mesh_pb2 as pb2
from opengp_mesh.proto import active_mesh_pb2_grpc as pb2_grpc
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer

from .gguf_fixture import write_tiny_llama_gguf
from .test_e2e_mesh import _run_opengp_infer_greedy

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("opengp_cli_main", REPO_ROOT / "main.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_key(key: rsa.RSAPrivateKey, path: Path) -> str:
    path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return str(path)


def _write_cert(cert: x509.Certificate, path: Path) -> str:
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(path)


def _make_ca(name: str, out_dir: Path, prefix: str):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(key, hashes.SHA256())
    )
    return key, cert, _write_cert(cert, out_dir / f"{prefix}.crt")


def _sign_leaf(
    cn: str,
    ca_key: rsa.RSAPrivateKey,
    ca_cert: x509.Certificate,
    out_dir: Path,
    prefix: str,
    is_server: bool,
) -> Dict[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    now = datetime.now(timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage(
                [ExtendedKeyUsageOID.SERVER_AUTH] if is_server else [ExtendedKeyUsageOID.CLIENT_AUTH]
            ),
            critical=False,
        )
    )
    if is_server:
        builder = builder.add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
    cert = builder.sign(ca_key, hashes.SHA256())
    return {
        "cert": _write_cert(cert, out_dir / f"{prefix}.crt"),
        "key": _write_key(key, out_dir / f"{prefix}.key"),
    }


def _issue_test_pki(out_dir: Path) -> Dict[str, str]:
    ca_key, ca_cert, ca_path = _make_ca("OpenGP Test CA", out_dir, "ca")
    rogue_key, rogue_cert, rogue_ca_path = _make_ca("Rogue Test CA", out_dir, "rogue_ca")
    srv = _sign_leaf("127.0.0.1", ca_key, ca_cert, out_dir, "server", is_server=True)
    cli = _sign_leaf("opengp-client", ca_key, ca_cert, out_dir, "client", is_server=False)
    rogue_cli = _sign_leaf(
        "rogue-client", rogue_key, rogue_cert, out_dir, "rogue_client", is_server=False
    )
    return {
        "ca_cert": ca_path,
        "rogue_ca": rogue_ca_path,
        "server_cert": srv["cert"],
        "server_key": srv["key"],
        "client_cert": cli["cert"],
        "client_key": cli["key"],
        "rogue_client_cert": rogue_cli["cert"],
        "rogue_client_key": rogue_cli["key"],
    }


def test_proto_rpc_frame_and_peer_fields_and_backoff_config() -> None:
    opts = dict(GRPC_CHANNEL_OPTIONS)
    assert opts["grpc.min_reconnect_backoff_ms"] == 5000
    assert opts["grpc.max_reconnect_backoff_ms"] >= 5000

    inner = pb2.AssignStageRequest(
        session_id="sess123",
        model_id="tiny.gguf",
        layer_start=0,
        layer_end=4,
        next_peer_endpoint="10.0.0.2:50051",
        next_peer_id="12D3KooWPeer2",
        next_peer_addrs=["/ip4/10.0.0.2/tcp/50051/p2p/12D3KooWPeer2"],
    )
    frame = pb2.RpcFrame(
        method="AssignStage",
        payload=inner.SerializeToString(),
        is_end=True,
    )
    roundtrip = pb2.RpcFrame.FromString(frame.SerializeToString())
    assert roundtrip.method == "AssignStage"
    assert roundtrip.is_end is True
    decoded = pb2.AssignStageRequest.FromString(roundtrip.payload)
    assert decoded.next_peer_id == "12D3KooWPeer2"
    assert list(decoded.next_peer_addrs) == ["/ip4/10.0.0.2/tcp/50051/p2p/12D3KooWPeer2"]

    reg_req = pb2.RegisterWorkerRequest(
        worker_id="w0",
        endpoint="127.0.0.1:50051",
        peer_id="12D3KooWPeer0",
        peer_addrs=["/ip4/127.0.0.1/tcp/50051/p2p/12D3KooWPeer0"],
    )
    assert reg_req.peer_id == "12D3KooWPeer0"

    status = pb2.ClusterStatusResponse(
        ok=True,
        transport_mode="p2p",
        p2p_relay_addrs=["/ip4/1.2.3.4/tcp/4001/p2p/12D3KooWRelay"],
    )
    assert status.transport_mode == "p2p"
    assert list(status.p2p_relay_addrs) == ["/ip4/1.2.3.4/tcp/4001/p2p/12D3KooWRelay"]

    with pytest.raises(ValueError):
        CentralServer(gateway_mode="worker", model_id="m.gguf", transport="bogus")
    with pytest.raises(ValueError):
        ActiveWorkerServer(worker_id="w0", transport="bogus")
    p2p_srv = CentralServer(gateway_mode="worker", model_id="m.gguf", transport="p2p")
    p2p_wrk = ActiveWorkerServer(worker_id="w0", port=0, transport="p2p")
    assert p2p_srv.transport == "p2p"
    assert p2p_wrk.transport == "p2p"


class _StubWorkerHandler:
    def handle_inspect_model(self, request: pb2.InspectModelRequest) -> pb2.InspectModelResponse:
        return pb2.InspectModelResponse(ok=True, model_id=request.model_id, n_layers=6)

    def handle_assign_stage(self, request: pb2.AssignStageRequest) -> pb2.AssignStageResponse:
        return pb2.AssignStageResponse(ok=True, actual_ctx_size=request.ctx_size)

    def handle_forward_activation(self, request: pb2.ActivationPacketMsg) -> pb2.ForwardResult:
        return pb2.ForwardResult(ok=True, d_model=request.d_model)

    def handle_reset_session(self, request: pb2.ResetSessionRequest) -> pb2.SimpleStatus:
        return pb2.SimpleStatus(ok=True)

    def handle_unload_stage(self, request: pb2.UnloadStageRequest) -> pb2.SimpleStatus:
        return pb2.SimpleStatus(ok=True)

    def handle_run_prompt(
        self, request: pb2.RunPromptRequest, is_active=None
    ) -> Iterator[pb2.PromptStreamChunk]:
        _ = is_active
        yield pb2.PromptStreamChunk(token_id=7, text_piece="hi", is_final=False)
        yield pb2.PromptStreamChunk(token_id=-1, is_final=True, stop_reason="EOT")

    def handle_get_stage_state(self, request: pb2.StageStateRequest) -> pb2.StageStateResponse:
        return pb2.StageStateResponse(ok=True, session_id=request.session_id)

    def handle_flush_checkpoint(
        self, request: pb2.FlushCheckpointRequest
    ) -> pb2.FlushCheckpointResponse:
        return pb2.FlushCheckpointResponse(ok=True)

    def handle_restore_stage(self, request: pb2.RestoreStageRequest) -> pb2.RestoreStageResponse:
        return pb2.RestoreStageResponse(ok=True, n_past=1)

    def handle_update_next_peer(self, request: pb2.UpdateNextPeerRequest) -> pb2.SimpleStatus:
        return pb2.SimpleStatus(ok=True)


def test_grpc_worker_transport_and_client_pool_roundtrip_and_unavailable() -> None:
    handler = _StubWorkerHandler()
    srv_tx = GrpcWorkerServerTransport(
        handler=handler,
        host="127.0.0.1",
        port=0,
        advertise_host="127.0.0.1",
    )
    pool = GrpcWorkerClientPool()
    srv_tx.start()
    pool.start()
    try:
        assert srv_tx.bound_port > 0
        assert srv_tx.advertise_endpoint == f"127.0.0.1:{srv_tx.bound_port}"
        target = PeerTarget(endpoint=srv_tx.advertise_endpoint)
        client = pool.get_client(target)

        insp = client.inspect_model(pb2.InspectModelRequest(model_id="demo.gguf"), timeout=5.0)
        assert insp.ok is True and insp.n_layers == 6

        chunks = list(client.run_prompt(pb2.RunPromptRequest(prompt="hi"), timeout=5.0))
        assert [c.text_piece for c in chunks if not c.is_final] == ["hi"]
        assert chunks[-1].is_final is True

        srv_tx.stop()
        with pytest.raises(TransportError) as exc_info:
            client.inspect_model(pb2.InspectModelRequest(model_id="demo.gguf"), timeout=2.0)
        assert exc_info.value.is_unavailable
    finally:
        pool.stop()
        srv_tx.stop()


def test_coordinator_one_way_tls_end_to_end_parity(tmp_path: Path) -> None:
    pki = _issue_test_pki(tmp_path)
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_tls.gguf", n_layers=6)
    expected = _run_opengp_infer_greedy(model_path, "Hello world", max_tokens=10, ctx_size=128)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    server_tls = GrpcTlsConfig(
        enabled=True,
        cert_path=pki["server_cert"],
        key_path=pki["server_key"],
    )
    client_tls = GrpcTlsConfig(
        enabled=True,
        ca_cert_path=pki["ca_cert"],
    )
    rogue_tls = GrpcTlsConfig(
        enabled=True,
        ca_cert_path=pki["rogue_ca"],
    )

    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="worker",
        model_id="tiny_tls.gguf",
        lm_head_device="cpu",
        tls_config=server_tls,
    )
    srv.start()

    # Plaintext and untrusted-CA channels must be rejected by TLS CoordinatorService
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain_ch = grpc.insecure_channel(f"127.0.0.1:{srv.port}", options=GRPC_CHANNEL_OPTIONS)
        rogue_ch = create_coordinator_channel(
            f"127.0.0.1:{srv.port}", tls_config=rogue_tls, options=GRPC_CHANNEL_OPTIONS
        )
        try:
            with pytest.raises(grpc.RpcError) as plain_err:
                pb2_grpc.CoordinatorServiceStub(plain_ch).GetClusterStatus(
                    pb2.ClusterStatusRequest(), timeout=2.0
                )
            assert plain_err.value.code() == grpc.StatusCode.UNAVAILABLE

            with pytest.raises(grpc.RpcError) as rogue_err:
                pb2_grpc.CoordinatorServiceStub(rogue_ch).GetClusterStatus(
                    pb2.ClusterStatusRequest(), timeout=2.0
                )
            assert rogue_err.value.code() == grpc.StatusCode.UNAVAILABLE
        finally:
            plain_ch.close()
            rogue_ch.close()

    workers: List[ActiveWorkerServer] = []
    for idx in range(2):
        w = ActiveWorkerServer(
            worker_id=f"tls-w{idx}",
            server_endpoint=f"127.0.0.1:{srv.port}",
            host="127.0.0.1",
            port=0,
            advertise_host="127.0.0.1",
            model_paths=[model_path],
            device="cpu",
            n_threads=2,
            tls_config=client_tls,
        )
        w.start(register=True, register_timeout=10.0)
        workers.append(w)

    cli_ch = create_coordinator_channel(
        f"127.0.0.1:{srv.port}", tls_config=client_tls, options=GRPC_CHANNEL_OPTIONS
    )
    try:
        assignments = srv.assign_pipeline(min_workers=2, wait_timeout_sec=10.0, ctx_size=128)
        assert [(a.layer_start, a.layer_end) for a in assignments] == [(0, 3), (3, 6)]

        stub = pb2_grpc.CoordinatorServiceStub(cli_ch)
        st = stub.GetClusterStatus(pb2.ClusterStatusRequest(), timeout=5.0)
        assert st.ok is True
        assert st.transport_mode == "grpc"
        assert len(st.workers) == 2

        pieces: List[str] = []
        for ev in stub.SubmitBatch(
            pb2.SubmitBatchRequest(prompts=["Hello world"], max_tokens=10, sampler=greedy.to_proto()),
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


def test_coordinator_mtls_rejects_unauthenticated_clients_and_runs_parity(tmp_path: Path) -> None:
    pki = _issue_test_pki(tmp_path)
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_mtls.gguf", n_layers=6)
    expected = _run_opengp_infer_greedy(model_path, "Hello world", max_tokens=8, ctx_size=128)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    server_mtls = GrpcTlsConfig(
        enabled=True,
        ca_cert_path=pki["ca_cert"],
        cert_path=pki["server_cert"],
        key_path=pki["server_key"],
        require_client_cert=True,
    )
    no_cert_client_tls = GrpcTlsConfig(enabled=True, ca_cert_path=pki["ca_cert"])
    rogue_cert_client_tls = GrpcTlsConfig(
        enabled=True,
        ca_cert_path=pki["ca_cert"],
        cert_path=pki["rogue_client_cert"],
        key_path=pki["rogue_client_key"],
    )
    valid_client_tls = GrpcTlsConfig(
        enabled=True,
        ca_cert_path=pki["ca_cert"],
        cert_path=pki["client_cert"],
        key_path=pki["client_key"],
    )

    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        tls_config=server_mtls,
    )
    srv.start()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ch_nocert = create_coordinator_channel(
            f"127.0.0.1:{srv.port}", tls_config=no_cert_client_tls, options=GRPC_CHANNEL_OPTIONS
        )
        ch_rogue = create_coordinator_channel(
            f"127.0.0.1:{srv.port}", tls_config=rogue_cert_client_tls, options=GRPC_CHANNEL_OPTIONS
        )
        try:
            with pytest.raises(grpc.RpcError):
                pb2_grpc.CoordinatorServiceStub(ch_nocert).GetClusterStatus(
                    pb2.ClusterStatusRequest(), timeout=2.0
                )
            with pytest.raises(grpc.RpcError):
                pb2_grpc.CoordinatorServiceStub(ch_rogue).GetClusterStatus(
                    pb2.ClusterStatusRequest(), timeout=2.0
                )
        finally:
            ch_nocert.close()
            ch_rogue.close()

    workers: List[ActiveWorkerServer] = []
    for idx in range(2):
        w = ActiveWorkerServer(
            worker_id=f"mtls-w{idx}",
            server_endpoint=f"127.0.0.1:{srv.port}",
            host="127.0.0.1",
            port=0,
            advertise_host="127.0.0.1",
            model_paths=[model_path],
            device="cpu",
            n_threads=2,
            tls_config=valid_client_tls,
        )
        w.start(register=True, register_timeout=10.0)
        workers.append(w)

    cli_ch = create_coordinator_channel(
        f"127.0.0.1:{srv.port}", tls_config=valid_client_tls, options=GRPC_CHANNEL_OPTIONS
    )
    try:
        srv.assign_pipeline(min_workers=2, wait_timeout_sec=10.0, ctx_size=128)
        stub = pb2_grpc.CoordinatorServiceStub(cli_ch)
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


def test_cli_tls_flags_and_run_status_over_tls(tmp_path: Path, capsys) -> None:
    cli = _load_cli_module()
    pki = _issue_test_pki(tmp_path)
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_cli_tls.gguf", n_layers=6)

    parser = cli.build_parser()
    srv_args = parser.parse_args(
        [
            "server",
            "--model",
            str(model_path),
            "--tls-cert",
            pki["server_cert"],
            "--tls-key",
            pki["server_key"],
            "--tls-ca",
            pki["ca_cert"],
        ]
    )
    srv_tls = cli._server_tls_from_args(srv_args)
    assert srv_tls is not None and srv_tls.require_client_cert is True

    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        tls_config=GrpcTlsConfig(cert_path=pki["server_cert"], key_path=pki["server_key"]),
    )
    srv.start()
    w = ActiveWorkerServer(
        worker_id="cli-tls-w0",
        server_endpoint=f"127.0.0.1:{srv.port}",
        host="127.0.0.1",
        port=0,
        advertise_host="127.0.0.1",
        model_paths=[model_path],
        device="cpu",
        n_threads=2,
        tls_config=GrpcTlsConfig(ca_cert_path=pki["ca_cert"]),
    )
    w.start(register=True, register_timeout=10.0)
    try:
        st_args = parser.parse_args(
            [
                "status",
                "--server",
                f"127.0.0.1:{srv.port}",
                "--tls-ca",
                pki["ca_cert"],
                "--tls-server-name",
                "localhost",
            ]
        )
        rc = cli._run_status(st_args)
        assert rc == 0
        out = capsys.readouterr().out
        assert "cli-tls-w0" in out
        assert "Cluster Status:" in out
    finally:
        w.stop()
        srv.stop()
