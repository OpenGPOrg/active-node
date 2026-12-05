"""Phase 5 cross-repo E2E tests: py-libp2p active+passive NAT relays, gRPC mTLS, M4 failover, and multi-MB circuits."""

from __future__ import annotations

import logging
from pathlib import Path
import struct
import time
from typing import Any, List, Optional, Sequence, Tuple

from opengp_mesh.common.models import PeerTarget, SamplingParams
from opengp_mesh.common.native import load_opengp_native
from opengp_mesh.common.p2p_transport import ActiveP2PNode, P2PWorkerClient
from opengp_mesh.common.passive_store import CheckpointManager, PassiveStorageConfig, load_rs_p2p
from opengp_mesh.common.transport import GrpcTlsConfig, P2PConfig
from opengp_mesh.proto import active_mesh_pb2 as pb2
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer

from .gguf_fixture import write_tiny_llama_gguf
from .test_e2e_mesh import _run_opengp_infer_greedy
from .test_m4_passive_failover import (
    _boot_passive_cluster,
    _stop_passive_cluster,
)
from .test_transport_and_tls import _issue_test_pki


def _boot_relayed_passive_cluster(
    tmp_path: Path,
    relay_addrs: Sequence[str],
    count: int = 6,
    prefix: str = "rel_passive",
) -> Tuple[List[Any], List[str]]:
    rs_p2p = load_rs_p2p()
    relays = [r for r in relay_addrs if r]
    assert relays, "Expected coordinator p2p_relay_addrs for relayed passive cluster"

    peers: List[Any] = []
    for idx in range(count):
        p = rs_p2p.PassivePeerServer(
            node_id_str=f"{prefix}_{idx}",
            host="127.0.0.1",
            port=-1,  # Strict symmetric NAT simulation: zero direct TCP listeners
            storage_dir=tmp_path / f"{prefix}_{idx}",
            refresh_interval=0.0,
            republish_interval=0.0,
            relay_addrs=relays,
            enable_dcutr=False,
        )
        p.start(
            seed_endpoints=[prev.primary_addr for prev in peers] if peers else None,
            relay_addrs=relays,
        )
        assert p.listen_addrs == [], f"Expected zero direct listen addrs on {prefix}_{idx}"
        assert len(p.relayed_addrs) >= 1, f"Expected Circuit Relay reservation on {prefix}_{idx}"
        assert "/p2p-circuit/p2p/" in p.primary_addr
        peers.append(p)
    time.sleep(0.4)
    return peers, [p.primary_addr for p in peers]


def _boot_relayed_active_workers(
    model_path: Path,
    server_port: int,
    count: int,
    tls_config: Optional[GrpcTlsConfig] = None,
) -> List[ActiveWorkerServer]:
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
            transport="p2p",
            tls_config=tls_config,
            p2p_config=P2PConfig(
                listen_host="127.0.0.1",
                listen_port=0,
                advertise_host="127.0.0.1",
                disable_direct_listen=True,
                enable_dcutr=False,
            ),
        )
        w.start(register=True, register_timeout=15.0)
        assert w.port == 0
        assert w.peer_addrs, f"Worker w{idx} missing relayed peer_addrs"
        assert all("/p2p-circuit/p2p/" in addr for addr in w.peer_addrs)
        workers.append(w)
    return workers


def _wait_until_passive_has_layer_chunks(
    peers: Sequence[Any],
    layer_end: int,
    seg_idx: int = 0,
    min_chunks: int = 6,
    timeout_sec: float = 15.0,
) -> bool:
    pattern = f"*_L{layer_end}_s{seg_idx}_chunk_*.chunk"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        total = sum(len(list(p.storage_dir.glob(pattern))) for p in peers)
        if total >= min_chunks:
            return True
        time.sleep(0.05)
    return False


def test_p2p_m4_chaos_standby_relayed_active_and_passive_with_grpc_tls(tmp_path: Path) -> None:
    pki = _issue_test_pki(tmp_path)
    server_tls = GrpcTlsConfig(
        enabled=True,
        ca_cert_path=pki["ca_cert"],
        cert_path=pki["server_cert"],
        key_path=pki["server_key"],
        require_client_cert=True,
    )
    client_tls = GrpcTlsConfig(
        enabled=True,
        ca_cert_path=pki["ca_cert"],
        cert_path=pki["client_cert"],
        key_path=pki["client_key"],
    )

    model_path = write_tiny_llama_gguf(tmp_path / "tiny_p2p_m4_chaos.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 12
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    for mode in ("server", "worker"):
        mode_dir = tmp_path / f"mode_{mode}"
        mode_dir.mkdir(parents=True, exist_ok=True)
        srv = CentralServer(
            host="127.0.0.1",
            port=0,
            gateway_mode=mode,
            model_path=(model_path if mode == "server" else None),
            model_id=model_path.name,
            lm_head_device="cpu",
            failover_policy="auto",
            failover_wait_sec=2.0,
            transport="p2p",
            tls_config=server_tls,
            p2p_config=P2PConfig(
                listen_host="127.0.0.1",
                listen_port=0,
                advertise_host="127.0.0.1",
            ),
        )
        srv.start()

        peers: List[Any] = []
        workers: List[ActiveWorkerServer] = []
        try:
            peers, seeds = _boot_relayed_passive_cluster(
                mode_dir,
                srv.p2p_relay_addrs,
                count=6,
                prefix=f"rel_p_{mode}",
            )
            srv.passive_config = PassiveStorageConfig(
                enabled=True,
                seed_endpoints=seeds,
                rs_k=4,
                rs_m=2,
                checkpoint_interval=2,
                checkpoint_dtype="f32",
            )
            srv.passive_config.validate()

            workers = _boot_relayed_active_workers(
                model_path,
                srv.port,
                count=4,
                tls_config=client_tls,
            )

            assignments = srv.assign_pipeline(
                min_workers=4,
                wait_timeout_sec=15.0,
                ctx_size=ctx_size,
                gateway_worker_id=("w0" if mode == "worker" else None),
                max_active_workers=3,
            )
            assert [(a.worker_id, a.layer_start, a.layer_end) for a in assignments] == [
                ("w0", 0, 2),
                ("w1", 2, 4),
                ("w2", 4, 6),
            ]
            if mode == "worker":
                assert assignments[0].enable_gateway is True

            tokens_seen = [0]
            chaos_fired = [False]
            streamed_pieces: List[str] = []

            if mode == "worker":
                orig_forward = workers[0]._forward_downstream_with_reconnect

                def deterministic_forward(client: Any, msg: Any) -> Tuple[Any, float]:
                    if int(msg.step_id) == 4 and not chaos_fired[0]:
                        chaos_fired[0] = True
                        assert _wait_until_passive_has_layer_chunks(
                            peers, layer_end=2, seg_idx=0, min_chunks=6, timeout_sec=15.0
                        )
                        peers[0].stop()
                        peers[1].stop()
                        workers[1].stop()
                    return orig_forward(client, msg)

                workers[0]._forward_downstream_with_reconnect = deterministic_forward  # type: ignore[method-assign]

            def on_token(_p_idx: int, tid: int, piece: str) -> None:
                if piece:
                    streamed_pieces.append(piece)
                if tid >= 0:
                    tokens_seen[0] += 1
                if mode == "server" and tokens_seen[0] == 4 and not chaos_fired[0]:
                    chaos_fired[0] = True
                    assert _wait_until_passive_has_layer_chunks(
                        peers, layer_end=2, seg_idx=0, min_chunks=6, timeout_sec=15.0
                    )
                    peers[0].stop()
                    peers[1].stop()
                    workers[1].stop()

            res = srv.run_batch(
                [prompt],
                max_tokens=max_tokens,
                sampling=greedy,
                on_token=on_token,
            )[0]

            assert chaos_fired[0] is True
            assert res.response_text == expected, f"P2P M4 parity mismatch in mode={mode}"
            assert "".join(streamed_pieces) == expected
            assert len(srv.failover_events) == 1
            ev = srv.failover_events[0]
            assert ev["strategy"] == "standby"
            assert ev["recovery_level"] == 1
            assert ev["dead_workers"] == ["w1"]
            assert [(s.worker_id, s.layer_start, s.layer_end) for s in srv.assignments] == [
                ("w0", 0, 2),
                ("w3", 2, 4),
                ("w2", 4, 6),
            ]
        finally:
            for w in workers:
                w.stop()
            _stop_passive_cluster(peers)
            srv.stop()


def test_p2p_m4_chaos_reslice_and_corrupt_level3_fallback(tmp_path: Path, caplog) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_p2p_m4_reslice.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 12
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    # Part A: Dynamic Re-slice over relayed --transport p2p (no hot standby)
    peers_a, seeds_a = _boot_passive_cluster(tmp_path / "part_a", count=6)
    srv_a = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        passive_config=PassiveStorageConfig(
            enabled=True,
            seed_endpoints=seeds_a,
            rs_k=4,
            rs_m=2,
            checkpoint_interval=2,
            checkpoint_dtype="f32",
        ),
        failover_policy="auto",
        failover_wait_sec=0.5,
        transport="p2p",
        p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"),
    )
    srv_a.start()
    workers_a: List[ActiveWorkerServer] = []
    try:
        workers_a = _boot_relayed_active_workers(model_path, srv_a.port, count=3)
        assignments_a = srv_a.assign_pipeline(min_workers=3, wait_timeout_sec=15.0, ctx_size=ctx_size)
        assert [(a.worker_id, a.layer_start, a.layer_end) for a in assignments_a] == [
            ("w0", 0, 2),
            ("w1", 2, 4),
            ("w2", 4, 6),
        ]

        tokens_seen_a = [0]
        chaos_fired_a = [False]

        def on_token_a(_p_idx: int, tid: int, _piece: str) -> None:
            if tid >= 0:
                tokens_seen_a[0] += 1
            if tokens_seen_a[0] == 4 and not chaos_fired_a[0]:
                chaos_fired_a[0] = True
                assert _wait_until_passive_has_layer_chunks(
                    peers_a, layer_end=2, seg_idx=0, min_chunks=6, timeout_sec=15.0
                )
                workers_a[2].stop()

        res_a = srv_a.run_batch(
            [prompt],
            max_tokens=max_tokens,
            sampling=greedy,
            on_token=on_token_a,
        )[0]
        assert chaos_fired_a[0] is True
        assert res_a.response_text == expected
        assert len(srv_a.failover_events) == 1
        ev_a = srv_a.failover_events[0]
        assert ev_a["strategy"] == "reslice"
        assert ev_a["recovery_level"] == 1
        assert [(s.worker_id, s.layer_start, s.layer_end) for s in srv_a.assignments] == [
            ("w0", 0, 2),
            ("w1", 2, 6),
        ]
    finally:
        for w in workers_a:
            w.stop()
        srv_a.stop()
        _stop_passive_cluster(peers_a)

    # Part B: Corrupted Passive Checkpoints -> Level-3 Fallback over relayed --transport p2p
    peers_b, seeds_b = _boot_passive_cluster(tmp_path / "part_b", count=6)
    srv_b = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        passive_config=PassiveStorageConfig(
            enabled=True,
            seed_endpoints=seeds_b,
            rs_k=4,
            rs_m=2,
            checkpoint_interval=2,
            checkpoint_dtype="f32",
        ),
        failover_policy="auto",
        failover_wait_sec=1.0,
        transport="p2p",
        p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"),
    )
    srv_b.start()
    workers_b: List[ActiveWorkerServer] = []
    try:
        workers_b = _boot_relayed_active_workers(model_path, srv_b.port, count=4)
        srv_b.assign_pipeline(
            min_workers=4,
            wait_timeout_sec=15.0,
            ctx_size=ctx_size,
            max_active_workers=3,
        )

        tokens_seen_b = [0]
        chaos_fired_b = [False]

        def on_token_b(_p_idx: int, tid: int, _piece: str) -> None:
            if tid >= 0:
                tokens_seen_b[0] += 1
            if tokens_seen_b[0] == 4 and not chaos_fired_b[0]:
                chaos_fired_b[0] = True
                assert _wait_until_passive_has_layer_chunks(
                    peers_b, layer_end=2, seg_idx=0, min_chunks=6, timeout_sec=15.0
                )
                for p in peers_b[:4]:
                    for chunk_file in p.storage_dir.glob("*.chunk"):
                        chunk_file.write_bytes(b"CORRUPT_P2P_SHARD")
                workers_b[1].stop()

        with caplog.at_level(logging.WARNING, logger="CentralServer"):
            res_b = srv_b.run_batch(
                [prompt],
                max_tokens=max_tokens,
                sampling=greedy,
                on_token=on_token_b,
            )[0]

        assert chaos_fired_b[0] is True
        assert res_b.response_text == expected
        assert len(srv_b.failover_events) == 1
        ev_b = srv_b.failover_events[0]
        assert ev_b["strategy"] == "standby"
        assert ev_b["recovery_level"] == 3
        assert [(s.worker_id, s.layer_start, s.layer_end) for s in srv_b.assignments] == [
            ("w0", 0, 2),
            ("w3", 2, 4),
            ("w2", 4, 6),
        ]
        assert any("[Level-1 FAILED]" in r.message for r in caplog.records)
        assert any("[Level-3]" in r.message for r in caplog.records)
    finally:
        for w in workers_b:
            w.stop()
        srv_b.stop()
        _stop_passive_cluster(peers_b)


class _EchoForwardHandler:
    """Minimal ActiveWorkerHandler verifying 2.5 MiB ForwardActivation RPC payloads."""

    def handle_inspect_model(self, request: pb2.InspectModelRequest) -> pb2.InspectModelResponse:
        return pb2.InspectModelResponse(ok=False, error="not used")

    def handle_assign_stage(self, request: pb2.AssignStageRequest) -> pb2.AssignStageResponse:
        return pb2.AssignStageResponse(ok=False, error="not used")

    def handle_forward_activation(self, request: pb2.ActivationPacketMsg) -> pb2.ForwardResult:
        expected_len = 640 * 1024 * 4
        if len(request.hidden_states) != expected_len:
            return pb2.ForwardResult(
                ok=False,
                error=f"Expected {expected_len} bytes, got {len(request.hidden_states)}",
            )
        return pb2.ForwardResult(
            ok=True,
            final_hidden_vec=bytes(request.hidden_states[:16]),
            d_model=int(request.d_model),
        )

    def handle_reset_session(self, request: pb2.ResetSessionRequest) -> pb2.SimpleStatus:
        return pb2.SimpleStatus(ok=True)

    def handle_unload_stage(self, request: pb2.UnloadStageRequest) -> pb2.SimpleStatus:
        return pb2.SimpleStatus(ok=True)

    def handle_run_prompt(self, request: pb2.RunPromptRequest, is_active=None):
        return iter(())

    def handle_get_stage_state(self, request: pb2.StageStateRequest) -> pb2.StageStateResponse:
        return pb2.StageStateResponse(ok=False, error="not used")

    def handle_flush_checkpoint(
        self, request: pb2.FlushCheckpointRequest
    ) -> pb2.FlushCheckpointResponse:
        return pb2.FlushCheckpointResponse(ok=False, error="not used")

    def handle_restore_stage(self, request: pb2.RestoreStageRequest) -> pb2.RestoreStageResponse:
        return pb2.RestoreStageResponse(ok=False, error="not used")

    def handle_update_next_peer(self, request: pb2.UpdateNextPeerRequest) -> pb2.SimpleStatus:
        return pb2.SimpleStatus(ok=True)


def test_p2p_relayed_multimb_prefill_and_passive_restore(tmp_path: Path) -> None:
    mid_model = write_tiny_llama_gguf(
        tmp_path / "mid_relayed.gguf",
        n_layers=4,
        d_model=128,
        d_ff=128,
        n_heads=4,
        n_kv_heads=2,
    )
    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=mid_model,
        lm_head_device="cpu",
        transport="p2p",
        p2p_config=P2PConfig(listen_host="127.0.0.1", listen_port=0, advertise_host="127.0.0.1"),
    )
    srv.start()

    try:
        assert srv.p2p_relay_addrs
        n_tokens = 640
        d_model = 1024
        row_bytes = struct.pack("<1024f", *[float(i % 17) * 0.125 for i in range(d_model)])
        payload_2_5m = row_bytes * n_tokens
        assert len(payload_2_5m) == 640 * 1024 * 4  # 2,621,440 bytes (2.5 MiB > 128 KiB default)

        # Check 1: 2.5 MiB ForwardActivation RPC strictly over /p2p-circuit
        target_node = ActiveP2PNode(
            P2PConfig(
                listen_host="127.0.0.1",
                listen_port=0,
                relay_addrs=list(srv.p2p_relay_addrs),
                disable_direct_listen=True,
                enable_dcutr=False,
                enable_autonat=False,
            ),
            handler=_EchoForwardHandler(),
            name="echo-rel-target",
        )
        sender_node = ActiveP2PNode(
            P2PConfig(
                listen_host="127.0.0.1",
                listen_port=0,
                relay_addrs=list(srv.p2p_relay_addrs),
                disable_direct_listen=True,
                enable_dcutr=False,
                enable_autonat=False,
            ),
            handler=None,
            name="echo-rel-sender",
        )
        target_node.start()
        sender_node.start()
        try:
            assert target_node.listen_addrs == [] and target_node.relayed_addrs
            client = P2PWorkerClient(
                sender_node,
                PeerTarget(
                    peer_id=target_node.peer_id,
                    peer_addrs=tuple(target_node.relayed_addrs),
                ),
            )
            msg = pb2.ActivationPacketMsg(
                session_id="rel_multimb",
                step_id=0,
                pos_ids=list(range(n_tokens)),
                n_tokens=n_tokens,
                d_model=d_model,
                next_layer=2,
                final_norm_applied=False,
                dtype="f32",
                hidden_states=payload_2_5m,
            )
            resp = client.forward_activation(msg, timeout=30.0)
            assert resp.ok is True, f"Relayed 2.5 MiB ForwardActivation failed: {resp.error}"
            assert resp.final_hidden_vec == payload_2_5m[:16]
        finally:
            sender_node.stop()
            target_node.stop()

        # Check 2: 2.5 MiB CheckpointManager RS Store + kill 2 relayed peers + restore over /p2p-circuit
        native = load_opengp_native()
        peers, seeds = _boot_relayed_passive_cluster(
            tmp_path / "relayed_ckpt",
            srv.p2p_relay_addrs,
            count=6,
            prefix="rel_mb",
        )
        cfg = PassiveStorageConfig(
            enabled=True,
            seed_endpoints=seeds,
            rs_k=4,
            rs_m=2,
            checkpoint_interval=2,
            checkpoint_dtype="f32",
        )
        mgr_write: Optional[CheckpointManager] = None
        mgr_read: Optional[CheckpointManager] = None
        try:
            mgr_write = CheckpointManager(
                config=cfg,
                worker_id="w_mb_write",
                session_id="sess_rel_mb",
                layer_end=2,
            )
            pkt = native.ActivationPacket.from_bytes(
                data=payload_2_5m,
                pos_ids=list(range(n_tokens)),
                n_tokens=n_tokens,
                d_model=d_model,
                next_layer=2,
                final_norm_applied=False,
                is_f16=False,
            )
            mgr_write.record_packet(pkt)
            flush_res = mgr_write.flush(timeout_sec=30.0)
            assert flush_res.ok and flush_res.complete_on_passive, (
                f"Relayed 2.5 MiB CheckpointManager flush failed: {flush_res.error}"
            )
            assert len(flush_res.checkpoint_ids) == 1

            # Kill m=2 relayed passive peers before restoring from remaining 4 over /p2p-circuit
            peers[0].stop()
            peers[1].stop()

            mgr_read = CheckpointManager(
                config=cfg,
                worker_id="w_mb_read",
                session_id="sess_rel_mb",
                layer_end=2,
            )
            restored_bytes, restored_dtype, restored_pos = mgr_read.restore_segments(
                checkpoint_ids=flush_res.checkpoint_ids,
                expected_session_id="sess_rel_mb",
                expected_layer_index=2,
                expected_d_model=d_model,
                expected_n_tokens=n_tokens,
                native=native,
            )
            assert len(restored_bytes) == 2_621_440
            assert restored_bytes == payload_2_5m
            assert restored_dtype == "f32"
            assert restored_pos == list(range(n_tokens))
        finally:
            if mgr_read is not None:
                mgr_read.close()
            if mgr_write is not None:
                mgr_write.close()
            _stop_passive_cluster(peers)

        # Check 3: Real E2E >128 KiB relayed prefill inference parity
        long_prompt = "Hello world " * 32
        expected = _run_opengp_infer_greedy(mid_model, long_prompt, max_tokens=6, ctx_size=448)
        greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)
        workers = _boot_relayed_active_workers(mid_model, srv.port, count=2)
        try:
            srv.assign_pipeline(min_workers=2, wait_timeout_sec=15.0, ctx_size=448)
            res = srv.run_batch([long_prompt], max_tokens=6, sampling=greedy)[0]
            assert res.response_text == expected
            assert res.prefill_telemetry[0].payload_in_bytes > 128 * 1024
        finally:
            for w in workers:
                w.stop()
    finally:
        srv.stop()
