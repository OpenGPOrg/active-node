"""Milestone 4 tests: optional rs_p2p checkpointing, corrupt/missing fallback, and mid-prompt chaos failover."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from typing import Any, List, Optional, Tuple

from opengp_mesh.common.models import SamplingParams
from opengp_mesh.common.native import load_opengp_native
from opengp_mesh.common.passive_store import (
    CheckpointCorruptError,
    CheckpointManager,
    CheckpointMissingError,
    PassiveStorageConfig,
    load_rs_p2p,
)
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer

from .gguf_fixture import write_tiny_llama_gguf
from .test_e2e_mesh import _boot_workers, _run_opengp_infer_greedy

REPO_ROOT = Path(__file__).resolve().parent.parent


def _boot_passive_cluster(tmp_path: Path, count: int = 6) -> Tuple[List[Any], List[str]]:
    rs_p2p = load_rs_p2p()
    peers: List[Any] = []
    seed_ep = ""
    for idx in range(count):
        p = rs_p2p.PassivePeerServer(
            node_id_str=f"passive_m4_{idx}",
            host="127.0.0.1",
            port=0,
            storage_dir=tmp_path / f"passive_{idx}",
            refresh_interval=0.0,
            republish_interval=0.0,
        )
        p.start(seed_endpoints=[seed_ep] if idx > 0 else None)
        if idx == 0:
            seed_ep = p.primary_addr
        peers.append(p)
    time.sleep(0.35)
    return peers, [p.primary_addr for p in peers]


def _stop_passive_cluster(peers: List[Any]) -> None:
    for p in peers:
        try:
            p.stop()
        except Exception:
            pass


def _wait_until_passive_has_chunks(
    peers: List[Any],
    min_chunks: int = 6,
    timeout_sec: float = 3.0,
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        total = sum(len(list(p.storage_dir.glob("*.chunk"))) for p in peers)
        if total >= min_chunks:
            return
        time.sleep(0.02)


def test_passive_off_default_lazy_loads_nothing(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_lazy.gguf", n_layers=6)
    expected = _run_opengp_infer_greedy(model_path, "Hello world", max_tokens=6, ctx_size=128)

    script = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT / "src")!r})
sys.path.insert(0, {str(REPO_ROOT)!r})

from opengp_mesh.common.models import SamplingParams
from opengp_mesh.server import CentralServer
from opengp_mesh.worker import ActiveWorkerServer

assert "rs_p2p" not in sys.modules
assert "zfec" not in sys.modules

srv = CentralServer(
    host="127.0.0.1",
    port=0,
    gateway_mode="server",
    model_path={str(model_path)!r},
    lm_head_device="cpu",
)
srv.start()
workers = []
try:
    assert srv.passive_config.enabled is False
    assert srv.failover_policy == "off"
    for i in range(2):
        w = ActiveWorkerServer(
            worker_id=f"lazy-w{{i}}",
            server_endpoint=f"127.0.0.1:{{srv.port}}",
            host="127.0.0.1",
            port=0,
            advertise_host="127.0.0.1",
            model_paths=[{str(model_path)!r}],
            device="cpu",
            n_threads=2,
        )
        w.start(register=True, register_timeout=10.0)
        workers.append(w)

    srv.assign_pipeline(min_workers=2, wait_timeout_sec=10.0, ctx_size=128)
    res = srv.run_batch(
        ["Hello world"],
        max_tokens=6,
        sampling=SamplingParams(temperature=0.0, repeat_penalty=1.0),
    )[0]
    assert res.response_text == {expected!r}, f"{{res.response_text!r}} != {expected!r}"
    assert "rs_p2p" not in sys.modules, "rs_p2p was imported when passive storage is OFF!"
    assert "zfec" not in sys.modules, "zfec was imported when passive storage is OFF!"
finally:
    for w in workers:
        w.stop()
    srv.stop()
print("LAZY_LOAD_CHECK_OK")
"""
    env = dict(os.environ)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "LAZY_LOAD_CHECK_OK" in proc.stdout


def test_checkpoint_manager_detects_missing_and_corrupt_checkpoints(tmp_path: Path) -> None:
    peers, seeds = _boot_passive_cluster(tmp_path, count=6)
    native = load_opengp_native()
    cfg = PassiveStorageConfig(
        enabled=True,
        seed_endpoints=seeds,
        rs_k=4,
        rs_m=2,
        checkpoint_interval=2,
        checkpoint_dtype="f32",
    )
    mgr = CheckpointManager(config=cfg, worker_id="w0", session_id="sess_unit", layer_end=2)
    rs_p2p = load_rs_p2p()
    raw_client = rs_p2p.ActiveNodeClient(seed_endpoints=seeds, client_node_id="unit_raw")

    try:
        d_model = 8
        n_tokens = 3

        # 1. Missing manifest -> CheckpointMissingError
        missing_caught = False
        try:
            mgr.restore_segments(
                checkpoint_ids=["opengp_does_not_exist"],
                expected_session_id="sess_unit",
                expected_layer_index=2,
                expected_d_model=d_model,
                expected_n_tokens=n_tokens,
                native=native,
            )
        except CheckpointMissingError:
            missing_caught = True
        assert missing_caught

        # 2. Valid roundtrip, then corrupt 3 of 6 (> m=2) shards on disk -> CheckpointMissingError
        floats = [float(i) * 0.25 for i in range(n_tokens * d_model)]
        raw_bytes = struct.pack(f"<{len(floats)}f", *floats)
        pkt = native.ActivationPacket.from_bytes(
            data=raw_bytes,
            pos_ids=[0, 1, 2],
            n_tokens=n_tokens,
            d_model=d_model,
            next_layer=2,
            final_norm_applied=False,
            is_f16=False,
        )
        mgr.record_packet(pkt)
        flush_res = mgr.flush(timeout_sec=10.0)
        assert flush_res.ok and flush_res.complete_on_passive and len(flush_res.checkpoint_ids) == 1

        restored_bytes, restored_dtype, restored_pos = mgr.restore_segments(
            checkpoint_ids=flush_res.checkpoint_ids,
            expected_session_id="sess_unit",
            expected_layer_index=2,
            expected_d_model=d_model,
            expected_n_tokens=n_tokens,
            native=native,
        )
        assert restored_bytes == raw_bytes
        assert restored_dtype == "f32"
        assert restored_pos == [0, 1, 2]

        for p in peers[:3]:
            for f in p.storage_dir.glob("*.chunk"):
                f.write_bytes(b"TAMPERED_SHARD")

        unrecoverable_caught = False
        try:
            mgr.restore_segments(
                checkpoint_ids=flush_res.checkpoint_ids,
                expected_session_id="sess_unit",
                expected_layer_index=2,
                expected_d_model=d_model,
                expected_n_tokens=n_tokens,
                native=native,
            )
        except CheckpointMissingError:
            unrecoverable_caught = True
        assert unrecoverable_caught

        # Reset peers storage cleanly for metadata/payload corruption checks
        for p in peers:
            for f in p.storage_dir.glob("*.chunk"):
                f.unlink()

        bad_cases = [
            (
                "opengp_bad_session",
                raw_bytes,
                {
                    "session_id": "WRONG_SESS",
                    "layer_index": 2,
                    "d_model": d_model,
                    "dtype": "f32",
                    "pos_start": 0,
                    "pos_end": 2,
                    "n_tokens": n_tokens,
                },
            ),
            (
                "opengp_bad_layer",
                raw_bytes,
                {
                    "session_id": "sess_unit",
                    "layer_index": 99,
                    "d_model": d_model,
                    "dtype": "f32",
                    "pos_start": 0,
                    "pos_end": 2,
                    "n_tokens": n_tokens,
                },
            ),
            (
                "opengp_bad_pos",
                raw_bytes,
                {
                    "session_id": "sess_unit",
                    "layer_index": 2,
                    "d_model": d_model,
                    "dtype": "f32",
                    "pos_start": 1,
                    "pos_end": 3,
                    "n_tokens": n_tokens,
                },
            ),
            (
                "opengp_bad_nan",
                struct.pack("<f", float("nan")) + raw_bytes[4:],
                {
                    "session_id": "sess_unit",
                    "layer_index": 2,
                    "d_model": d_model,
                    "dtype": "f32",
                    "pos_start": 0,
                    "pos_end": 2,
                    "n_tokens": n_tokens,
                },
            ),
        ]
        for chk_id, payload, meta in bad_cases:
            raw_client.send_checkpoint_activations(
                activation_payload=payload,
                checkpoint_id=chk_id,
                k=4,
                m=2,
                serializer_name="tensor",
                metadata=meta,
            )
            corrupt_caught = False
            try:
                mgr.restore_segments(
                    checkpoint_ids=[chk_id],
                    expected_session_id="sess_unit",
                    expected_layer_index=2,
                    expected_d_model=d_model,
                    expected_n_tokens=n_tokens,
                    native=native,
                )
            except CheckpointCorruptError:
                corrupt_caught = True
            assert corrupt_caught, f"Expected CheckpointCorruptError for {chk_id}"
    finally:
        raw_client.close()
        mgr.close()
        _stop_passive_cluster(peers)


def test_live_chaos_standby_replacement_with_2_dead_passive_peers(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_m4_standby.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 12
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    peers, seeds = _boot_passive_cluster(tmp_path, count=6)
    passive_cfg = PassiveStorageConfig(
        enabled=True,
        seed_endpoints=seeds,
        rs_k=4,
        rs_m=2,
        checkpoint_interval=2,
        checkpoint_dtype="f32",
    )
    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        passive_config=passive_cfg,
        failover_policy="auto",
        failover_wait_sec=2.0,
    )
    srv.start()
    workers = _boot_workers(model_path, srv.port, count=4)
    try:
        assignments = srv.assign_pipeline(
            min_workers=4,
            wait_timeout_sec=10.0,
            ctx_size=ctx_size,
            max_active_workers=3,
        )
        assert [(a.worker_id, a.layer_start, a.layer_end) for a in assignments] == [
            ("w0", 0, 2),
            ("w1", 2, 4),
            ("w2", 4, 6),
        ]

        tokens_seen = [0]
        chaos_fired = [False]
        streamed_pieces: List[str] = []

        def on_token(_p_idx: int, tid: int, piece: str) -> None:
            if piece:
                streamed_pieces.append(piece)
            if tid >= 0:
                tokens_seen[0] += 1
            if tokens_seen[0] == 4 and not chaos_fired[0]:
                chaos_fired[0] = True
                # Ensure Stage 0's prefill checkpoint shards landed on passive peers first
                _wait_until_passive_has_chunks(peers, min_chunks=6, timeout_sec=3.0)
                # Kill m=2 passive peers AND Active Stage 1 (w1) simultaneously!
                peers[0].stop()
                peers[1].stop()
                workers[1].stop()

        res = srv.run_batch([prompt], max_tokens=max_tokens, sampling=greedy, on_token=on_token)[0]
        assert chaos_fired[0] is True
        assert res.response_text == expected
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
        srv.stop()
        _stop_passive_cluster(peers)


def test_live_chaos_dynamic_reslice_when_no_standby_and_rejoin_times_out(
    tmp_path: Path, caplog
) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_m4_reslice.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 12
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    peers, seeds = _boot_passive_cluster(tmp_path, count=6)
    passive_cfg = PassiveStorageConfig(
        enabled=True,
        seed_endpoints=seeds,
        rs_k=4,
        rs_m=2,
        checkpoint_interval=2,
        checkpoint_dtype="f32",
    )
    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        passive_config=passive_cfg,
        failover_policy="auto",
        failover_wait_sec=0.5,
    )
    srv.start()
    workers = _boot_workers(model_path, srv.port, count=3)
    try:
        assignments = srv.assign_pipeline(min_workers=3, wait_timeout_sec=10.0, ctx_size=ctx_size)
        assert [(a.worker_id, a.layer_start, a.layer_end) for a in assignments] == [
            ("w0", 0, 2),
            ("w1", 2, 4),
            ("w2", 4, 6),
        ]

        tokens_seen = [0]
        chaos_fired = [False]

        def on_token(_p_idx: int, tid: int, _piece: str) -> None:
            if tid >= 0:
                tokens_seen[0] += 1
            if tokens_seen[0] == 4 and not chaos_fired[0]:
                chaos_fired[0] = True
                _wait_until_passive_has_chunks(peers, min_chunks=6, timeout_sec=3.0)
                workers[2].stop()

        with caplog.at_level(logging.INFO, logger="CentralServer"):
            res = srv.run_batch(
                [prompt], max_tokens=max_tokens, sampling=greedy, on_token=on_token
            )[0]

        assert chaos_fired[0] is True
        assert res.response_text == expected
        assert len(srv.failover_events) == 1
        ev = srv.failover_events[0]
        assert ev["strategy"] == "reslice"
        assert ev["recovery_level"] == 1
        assert ev["wait_elapsed_sec"] >= 0.4
        assert [(s.worker_id, s.layer_start, s.layer_end) for s in srv.assignments] == [
            ("w0", 0, 2),
            ("w1", 2, 6),
        ]
        assert any("Waiting up to" in r.message for r in caplog.records)
        assert any("Dynamically re-slicing" in r.message for r in caplog.records)
    finally:
        for w in workers:
            w.stop()
        srv.stop()
        _stop_passive_cluster(peers)


def test_live_chaos_corrupted_passive_checkpoints_triggers_fallback_and_exact_parity(
    tmp_path: Path, caplog
) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_m4_corrupt.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 12
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    peers, seeds = _boot_passive_cluster(tmp_path, count=6)
    passive_cfg = PassiveStorageConfig(
        enabled=True,
        seed_endpoints=seeds,
        rs_k=4,
        rs_m=2,
        checkpoint_interval=2,
        checkpoint_dtype="f32",
    )
    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        passive_config=passive_cfg,
        failover_policy="auto",
        failover_wait_sec=1.0,
    )
    srv.start()
    workers = _boot_workers(model_path, srv.port, count=4)
    try:
        srv.assign_pipeline(
            min_workers=4,
            wait_timeout_sec=10.0,
            ctx_size=ctx_size,
            max_active_workers=3,
        )

        tokens_seen = [0]
        chaos_fired = [False]

        def on_token(_p_idx: int, tid: int, _piece: str) -> None:
            if tid >= 0:
                tokens_seen[0] += 1
            if tokens_seen[0] == 4 and not chaos_fired[0]:
                chaos_fired[0] = True
                _wait_until_passive_has_chunks(peers, min_chunks=6, timeout_sec=3.0)
                # Corrupt ALL stored chunks on 4 of 6 passive peers (> m=2) so Level 1 cannot RS-decode
                for p in peers[:4]:
                    for chunk_file in p.storage_dir.glob("*.chunk"):
                        chunk_file.write_bytes(b"CORRUPT_PASSIVE_SHARD")
                workers[1].stop()

        with caplog.at_level(logging.WARNING, logger="CentralServer"):
            res = srv.run_batch(
                [prompt], max_tokens=max_tokens, sampling=greedy, on_token=on_token
            )[0]

        assert chaos_fired[0] is True
        assert res.response_text == expected
        assert len(srv.failover_events) == 1
        ev = srv.failover_events[0]
        assert ev["strategy"] == "standby"
        assert ev["recovery_level"] == 3
        assert [(s.worker_id, s.layer_start, s.layer_end) for s in srv.assignments] == [
            ("w0", 0, 2),
            ("w3", 2, 4),
            ("w2", 4, 6),
        ]
        assert any("[Level-1 FAILED]" in r.message for r in caplog.records)
        assert any("[Level-3]" in r.message for r in caplog.records)
    finally:
        for w in workers:
            w.stop()
        srv.stop()
        _stop_passive_cluster(peers)


def test_live_chaos_wait_for_rejoin_mid_prompt(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_m4_rejoin.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 12
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    peers, seeds = _boot_passive_cluster(tmp_path, count=6)
    passive_cfg = PassiveStorageConfig(
        enabled=True,
        seed_endpoints=seeds,
        rs_k=4,
        rs_m=2,
        checkpoint_interval=2,
        checkpoint_dtype="f32",
    )
    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="server",
        model_path=model_path,
        lm_head_device="cpu",
        passive_config=passive_cfg,
        failover_policy="auto",
        failover_wait_sec=5.0,
    )
    srv.start()
    workers = _boot_workers(model_path, srv.port, count=3)
    restarted_box: List[Optional[ActiveWorkerServer]] = [None]
    rejoin_thread_box: List[Optional[threading.Thread]] = [None]

    try:
        srv.assign_pipeline(min_workers=3, wait_timeout_sec=10.0, ctx_size=ctx_size)
        tokens_seen = [0]
        chaos_fired = [False]

        def on_token(_p_idx: int, tid: int, _piece: str) -> None:
            if tid >= 0:
                tokens_seen[0] += 1
            if tokens_seen[0] == 4 and not chaos_fired[0]:
                chaos_fired[0] = True
                _wait_until_passive_has_chunks(peers, min_chunks=12, timeout_sec=3.0)
                w2_port = workers[2].port
                workers[2].stop()

                def _delayed_rejoin() -> None:
                    time.sleep(0.5)
                    w2_new = ActiveWorkerServer(
                        worker_id="w2",
                        server_endpoint=f"127.0.0.1:{srv.port}",
                        host="127.0.0.1",
                        port=w2_port,
                        advertise_host="127.0.0.1",
                        model_paths=[model_path],
                        device="cpu",
                        n_threads=2,
                    )
                    w2_new.start(register=True, wait_for_registration=True)
                    restarted_box[0] = w2_new

                t = threading.Thread(target=_delayed_rejoin, name="m4-rejoin", daemon=True)
                rejoin_thread_box[0] = t
                t.start()

        res = srv.run_batch([prompt], max_tokens=max_tokens, sampling=greedy, on_token=on_token)[0]
        assert chaos_fired[0] is True
        assert res.response_text == expected
        assert len(srv.failover_events) == 1
        ev = srv.failover_events[0]
        assert ev["strategy"] == "rejoin"
        assert ev["recovery_level"] == 1
        assert [(s.worker_id, s.layer_start, s.layer_end) for s in srv.assignments] == [
            ("w0", 0, 2),
            ("w1", 2, 4),
            ("w2", 4, 6),
        ]
    finally:
        if rejoin_thread_box[0] is not None:
            rejoin_thread_box[0].join(timeout=5.0)
        if restarted_box[0] is not None:
            restarted_box[0].stop()
        for w in workers:
            w.stop()
        srv.stop()
        _stop_passive_cluster(peers)


def test_live_chaos_worker_gateway_mode_failover(tmp_path: Path) -> None:
    model_path = write_tiny_llama_gguf(tmp_path / "tiny_m4_wrk.gguf", n_layers=6)
    prompt = "Hello world"
    max_tokens = 12
    ctx_size = 128
    expected = _run_opengp_infer_greedy(model_path, prompt, max_tokens=max_tokens, ctx_size=ctx_size)
    greedy = SamplingParams(temperature=0.0, repeat_penalty=1.0)

    peers, seeds = _boot_passive_cluster(tmp_path, count=6)
    passive_cfg = PassiveStorageConfig(
        enabled=True,
        seed_endpoints=seeds,
        rs_k=4,
        rs_m=2,
        checkpoint_interval=2,
        checkpoint_dtype="f32",
    )
    srv = CentralServer(
        host="127.0.0.1",
        port=0,
        gateway_mode="worker",
        model_id="tiny_m4_wrk.gguf",
        lm_head_device="cpu",
        passive_config=passive_cfg,
        failover_policy="auto",
        failover_wait_sec=2.0,
    )
    srv.start()
    workers = _boot_workers(model_path, srv.port, count=4)
    try:
        assignments = srv.assign_pipeline(
            min_workers=4,
            wait_timeout_sec=10.0,
            ctx_size=ctx_size,
            gateway_worker_id="w0",
            max_active_workers=3,
        )
        assert assignments[0].worker_id == "w0"
        assert assignments[0].enable_gateway is True

        tokens_seen = [0]
        chaos_fired = [False]
        streamed_pieces: List[str] = []

        orig_forward = workers[0]._forward_downstream_with_reconnect

        def deterministic_forward(stub: Any, msg: Any) -> Tuple[Any, float]:
            if int(msg.step_id) == 4 and not chaos_fired[0]:
                chaos_fired[0] = True
                _wait_until_passive_has_chunks(peers, min_chunks=6, timeout_sec=5.0)
                workers[1].stop()
            return orig_forward(stub, msg)

        workers[0]._forward_downstream_with_reconnect = deterministic_forward  # type: ignore[method-assign]

        def on_token(_p_idx: int, tid: int, piece: str) -> None:
            if piece:
                streamed_pieces.append(piece)
            if tid >= 0:
                tokens_seen[0] += 1

        res = srv.run_batch([prompt], max_tokens=max_tokens, sampling=greedy, on_token=on_token)[0]
        assert chaos_fired[0] is True
        assert res.response_text == expected
        assert "".join(streamed_pieces) == expected
        assert len(srv.failover_events) == 1
        ev = srv.failover_events[0]
        assert ev["strategy"] == "standby"
        assert ev["recovery_level"] == 1
        assert [(s.worker_id, s.layer_start, s.layer_end) for s in srv.assignments] == [
            ("w0", 0, 2),
            ("w3", 2, 4),
            ("w2", 4, 6),
        ]
    finally:
        for w in workers:
            w.stop()
        srv.stop()
        _stop_passive_cluster(peers)
