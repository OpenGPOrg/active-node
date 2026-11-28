"""Unit tests for hardware-aware proportional LayerPlanner."""

from __future__ import annotations

import pytest

from opengp_mesh.common.layer_planner import LayerPlanner
from opengp_mesh.common.models import HardwareInfo, ModelInfo, WorkerRecord

GiB = 1024 * 1024 * 1024
MiB = 1024 * 1024


def _make_model(n_layers: int = 24, per_layer_mb: int = 150) -> ModelInfo:
    per_layer = per_layer_mb * MiB
    return ModelInfo(
        model_id="test-model.gguf",
        n_layers=n_layers,
        d_model=2048,
        total_layer_weight_bytes=n_layers * per_layer,
        kv_bytes_per_token_per_attn_layer_f16=65536,
        kv_bytes_per_token_per_attn_layer_f32=131072,
        layer_weight_bytes=[per_layer] * n_layers,
    )


def _cpu_worker(wid: str, threads: int = 8, free_ram_gb: int = 16) -> WorkerRecord:
    return WorkerRecord(
        worker_id=wid,
        endpoint=f"127.0.0.1:{50051}",
        hardware=HardwareInfo(
            backend_kind="CPU",
            device_name=f"CPU ({threads} threads)",
            is_gpu=False,
            is_igpu=False,
            free_ram_bytes=free_ram_gb * GiB,
            total_ram_bytes=free_ram_gb * GiB,
            cpu_threads=threads,
        ),
        available_models=["test-model.gguf"],
    )


def _gpu_worker(wid: str, vram_gb: float, backend: str = "CUDA", is_igpu: bool = False) -> WorkerRecord:
    return WorkerRecord(
        worker_id=wid,
        endpoint=f"127.0.0.1:{50051}",
        hardware=HardwareInfo(
            backend_kind=backend,
            device_name=f"{backend} GPU",
            is_gpu=True,
            is_igpu=is_igpu,
            free_vram_bytes=int(vram_gb * GiB),
            total_vram_bytes=int(vram_gb * GiB),
            free_ram_bytes=16 * GiB,
            total_ram_bytes=16 * GiB,
            cpu_threads=8,
        ),
        available_models=["test-model.gguf"],
    )


def test_homogeneous_cpu_slicing() -> None:
    model = _make_model(n_layers=6, per_layer_mb=10)
    workers = [_cpu_worker("w0"), _cpu_worker("w1"), _cpu_worker("w2")]
    for idx, w in enumerate(workers):
        w.endpoint = f"127.0.0.1:{50051 + idx}"

    plan = LayerPlanner.plan(model, workers, ctx_size=512, gateway_mode="server")
    assert [(a.worker_id, a.layer_start, a.layer_end, a.is_tail, a.enable_gateway) for a in plan] == [
        ("w0", 0, 2, False, False),
        ("w1", 2, 4, False, False),
        ("w2", 4, 6, True, False),
    ]
    assert plan[0].next_peer_endpoint == "127.0.0.1:50052"
    assert plan[1].next_peer_endpoint == "127.0.0.1:50053"
    assert plan[2].next_peer_endpoint == ""


def test_heterogeneous_gpu_vram_slicing() -> None:
    model = _make_model(n_layers=24, per_layer_mb=200)
    w_big = _gpu_worker("gpu-8g", vram_gb=8.0)
    w_small = _gpu_worker("gpu-4g", vram_gb=4.0)
    w_big.endpoint = "10.0.0.1:50051"
    w_small.endpoint = "10.0.0.2:50051"

    plan = LayerPlanner.plan(model, [w_small, w_big], ctx_size=512)
    assert len(plan) == 2
    by_id = {a.worker_id: a for a in plan}
    big_layers = by_id["gpu-8g"].layer_end - by_id["gpu-8g"].layer_start
    small_layers = by_id["gpu-4g"].layer_end - by_id["gpu-4g"].layer_start
    assert big_layers + small_layers == 24
    # 4 GB GPU has ~2.7 GiB usable budget (~12 layers max at ~232 MiB/layer); 8 GB GPU gets more
    assert big_layers > small_layers
    assert small_layers <= 12


def test_mixed_gpu_and_cpu_slicing() -> None:
    model = _make_model(n_layers=24, per_layer_mb=150)
    gpu = _gpu_worker("gpu-8g", vram_gb=8.0)
    cpu = _cpu_worker("cpu-16t", threads=16, free_ram_gb=32)
    gpu.endpoint = "10.0.0.1:50051"
    cpu.endpoint = "10.0.0.2:50051"

    plan = LayerPlanner.plan(model, [cpu, gpu], ctx_size=512)
    by_id = {a.worker_id: a for a in plan}
    gpu_layers = by_id["gpu-8g"].layer_end - by_id["gpu-8g"].layer_start
    cpu_layers = by_id["cpu-16t"].layer_end - by_id["cpu-16t"].layer_start
    assert gpu_layers + cpu_layers == 24
    assert gpu_layers >= 18
    assert 1 <= cpu_layers <= 6


def test_more_workers_than_layers_caps_selection() -> None:
    model = _make_model(n_layers=3, per_layer_mb=10)
    workers = [_cpu_worker(f"w{i}") for i in range(5)]
    for i, w in enumerate(workers):
        w.endpoint = f"127.0.0.1:{50060 + i}"

    plan = LayerPlanner.plan(model, workers, ctx_size=128)
    assert len(plan) == 3
    assert all(a.layer_end - a.layer_start == 1 for a in plan)
    assert plan[0].layer_start == 0 and plan[-1].layer_end == 3


def test_worker_gateway_mode_and_explicit_gateway_worker() -> None:
    model = _make_model(n_layers=6, per_layer_mb=10)
    workers = [_cpu_worker("w0"), _cpu_worker("w1"), _cpu_worker("w2")]
    for i, w in enumerate(workers):
        w.endpoint = f"127.0.0.1:{50070 + i}"

    plan = LayerPlanner.plan(
        model,
        workers,
        ctx_size=256,
        gateway_mode="worker",
        gateway_worker_id="w2",
    )
    assert plan[0].worker_id == "w2"
    assert plan[0].enable_gateway is True
    assert all(not a.enable_gateway for a in plan[1:])
    assert plan[-1].is_tail is True
    assert [(a.layer_start, a.layer_end) for a in plan] == [(0, 2), (2, 4), (4, 6)]


def test_zero_workers_raises() -> None:
    model = _make_model(n_layers=6)
    with pytest.raises(ValueError):
        LayerPlanner.plan(model, [], ctx_size=512)
