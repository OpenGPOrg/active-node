"""Hardware-aware proportional Transformer layer planner."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

from .models import ModelInfo, StageAssignment, WorkerRecord

_GPU_HEADROOM_BYTES = 512 * 1024 * 1024
_DEFAULT_CPU_FALLBACK_RAM = 4 * 1024 * 1024 * 1024


@dataclass
class _WorkerCapacity:
    worker: WorkerRecord
    is_gpu: bool
    is_discrete_gpu: bool
    weight_score: float
    resident_cap: int
    ram_cap: int
    estimated_layer_bytes: float


class LayerPlanner:
    """Computes contiguous [layer_start .. layer_end) pipeline stages across active workers."""

    @staticmethod
    def _score_worker(
        worker: WorkerRecord,
        layer_cost_bytes: float,
        vram_utilization: float,
        has_any_gpu: bool,
        max_gpu_score: float,
    ) -> _WorkerCapacity:
        hw = worker.hardware
        util = min(0.95, max(0.10, float(vram_utilization)))

        free_ram = hw.free_ram_bytes if hw.free_ram_bytes > 0 else _DEFAULT_CPU_FALLBACK_RAM
        ram_budget = int(free_ram * 0.65)
        ram_cap = max(1, int(ram_budget // layer_cost_bytes))

        if hw.is_gpu and hw.free_vram_bytes > 0:
            usable = int(hw.free_vram_bytes * util)
            if hw.backend_kind.upper() == "VULKAN" and hw.is_igpu:
                usable = min(usable, hw.free_vram_bytes // 2)
            budget = (usable - _GPU_HEADROOM_BYTES) if usable > _GPU_HEADROOM_BYTES else (usable // 2)
            budget = max(0, budget)
            gpu_cap = int(budget // layer_cost_bytes)
            score = max(1.0, float(budget) / layer_cost_bytes)
            return _WorkerCapacity(
                worker=worker,
                is_gpu=True,
                is_discrete_gpu=not hw.is_igpu,
                weight_score=score,
                resident_cap=gpu_cap,
                ram_cap=max(ram_cap, gpu_cap),
                estimated_layer_bytes=layer_cost_bytes,
            )

        threads = max(1, int(hw.cpu_threads))
        if has_any_gpu:
            # Conservative CPU weighting when paired with GPUs so CPU workers do not starve fast GPUs.
            raw_cpu = max(1.0, threads * 0.25)
            score = min(float(ram_cap), raw_cpu, max(1.0, max_gpu_score * 0.20))
            resident_cap = min(ram_cap, max(1, int(math.floor(score))))
        else:
            # All-CPU pool: weight proportionally by CPU threads when RAM can fit the model.
            score = min(float(ram_cap), float(threads))
            resident_cap = ram_cap

        return _WorkerCapacity(
            worker=worker,
            is_gpu=False,
            is_discrete_gpu=False,
            weight_score=max(1.0, score),
            resident_cap=resident_cap,
            ram_cap=ram_cap,
            estimated_layer_bytes=layer_cost_bytes,
        )

    @classmethod
    def plan_range(
        cls,
        model: ModelInfo,
        workers: List[WorkerRecord],
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        stage_index_offset: int = 0,
        ctx_size: int = 512,
        kv_precision: str = "f16",
        vram_utilization: float = 0.80,
        gateway_mode: str = "server",
        gateway_worker_id: Optional[str] = None,
    ) -> List[StageAssignment]:
        if not workers:
            raise ValueError("No eligible active workers available for layer assignment")
        if model.n_layers <= 0:
            raise ValueError(f"Model '{model.model_id}' has invalid n_layers={model.n_layers}")
        if ctx_size <= 0:
            raise ValueError(f"ctx_size must be positive, got {ctx_size}")
        if gateway_mode not in ("server", "worker"):
            raise ValueError(f"Unsupported gateway_mode '{gateway_mode}'")

        start = int(layer_start)
        target_end = model.n_layers if layer_end is None else int(layer_end)
        if start < 0 or start >= target_end or target_end > model.n_layers:
            raise ValueError(
                f"Invalid layer range [{start}, {target_end}) for model with n_layers={model.n_layers}"
            )
        span = target_end - start

        if len(model.layer_weight_bytes) >= target_end:
            slice_total = sum(model.layer_weight_bytes[start:target_end])
        else:
            slice_total = 0
        total_layer_bytes = model.total_layer_weight_bytes
        if total_layer_bytes <= 0 and model.layer_weight_bytes:
            total_layer_bytes = sum(model.layer_weight_bytes)

        if slice_total > 0:
            avg_layer_bytes = float(slice_total) / float(span)
        elif total_layer_bytes > 0:
            avg_layer_bytes = float(total_layer_bytes) / float(model.n_layers)
        else:
            avg_layer_bytes = 1.0

        kv_per_tok = (
            model.kv_bytes_per_token_per_attn_layer_f32
            if kv_precision.lower() == "f32"
            else model.kv_bytes_per_token_per_attn_layer_f16
        )
        layer_cost_bytes = max(1.0, avg_layer_bytes + float(ctx_size) * float(kv_per_tok))

        place_gateway_first = gateway_mode == "worker" and start == 0 and gateway_worker_id is not None
        if place_gateway_first and not any(w.worker_id == gateway_worker_id for w in workers):
            raise ValueError(
                f"Specified gateway_worker_id '{gateway_worker_id}' is not among eligible workers"
            )

        # Pass 1: find maximum GPU capacity score for mixed GPU + CPU calibration
        has_any_gpu = any(w.hardware.is_gpu and w.hardware.free_vram_bytes > 0 for w in workers)
        max_gpu_score = 1.0
        if has_any_gpu:
            gpu_caps = [
                cls._score_worker(w, layer_cost_bytes, vram_utilization, False, 1.0)
                for w in workers
                if w.hardware.is_gpu and w.hardware.free_vram_bytes > 0
            ]
            max_gpu_score = max((c.weight_score for c in gpu_caps), default=1.0)

        scored = [
            cls._score_worker(w, layer_cost_bytes, vram_utilization, has_any_gpu, max_gpu_score)
            for w in workers
        ]

        # Deterministic ordering: highest capability first, tie-breaking by ascending worker_id
        scored.sort(
            key=lambda c: (
                -int(c.is_discrete_gpu),
                -int(c.is_gpu),
                -round(c.weight_score, 6),
                c.worker.worker_id,
            )
        )

        # In worker-gateway mode, place gateway worker at Stage 0
        if place_gateway_first:
            gw_idx = next(i for i, c in enumerate(scored) if c.worker.worker_id == gateway_worker_id)
            gw_item = scored.pop(gw_idx)
            scored.insert(0, gw_item)

        # Never assign 0-layer empty slices when workers outnumber layers in the target span
        if len(scored) > span:
            scored = scored[:span]

        k = len(scored)
        counts = [1] * k
        remaining = span - k

        if remaining > 0:
            total_weight = sum(c.weight_score for c in scored)
            if total_weight <= 0.0:
                total_weight = float(k)
                raw_shares = [float(remaining) / float(k) for _ in scored]
            else:
                raw_shares = [float(remaining) * (c.weight_score / total_weight) for c in scored]

            extra = [int(math.floor(x)) for x in raw_shares]
            for i in range(k):
                counts[i] += extra[i]

            leftover = remaining - sum(extra)
            if leftover > 0:
                order = sorted(
                    range(k),
                    key=lambda i: (-(raw_shares[i] - extra[i]), -scored[i].weight_score, i),
                )
                for idx in order[:leftover]:
                    counts[idx] += 1

        # Overflow redistribution pass: respect GPU resident caps whenever peers have spare headroom
        changed = True
        while changed:
            changed = False
            for src in range(k):
                cap_src = max(1, scored[src].resident_cap) if scored[src].is_gpu else scored[src].ram_cap
                if counts[src] <= cap_src:
                    continue

                # Prefer other GPU peers with spare VRAM, then any peer under its resident/RAM cap
                candidates = [
                    dst
                    for dst in range(k)
                    if dst != src and counts[dst] < (scored[dst].resident_cap if scored[dst].is_gpu else scored[dst].ram_cap)
                ]
                if not candidates:
                    continue

                candidates.sort(
                    key=lambda dst: (
                        -int(scored[dst].is_gpu),
                        -((scored[dst].resident_cap if scored[dst].is_gpu else scored[dst].ram_cap) - counts[dst]),
                        dst,
                    )
                )
                dst = candidates[0]
                counts[src] -= 1
                counts[dst] += 1
                changed = True
                break

        assert sum(counts) == span, f"Layer count mismatch: {sum(counts)} != {span}"
        assert all(c >= 1 for c in counts), f"Empty stage assigned: {counts}"

        assignments: List[StageAssignment] = []
        cursor = start
        for idx, cap in enumerate(scored):
            s_start = cursor
            s_end = cursor + counts[idx]
            cursor = s_end
            is_tail = idx == (k - 1) and target_end == model.n_layers
            next_worker = None if idx == (k - 1) else scored[idx + 1].worker
            next_endpoint = "" if next_worker is None else next_worker.endpoint
            next_peer_id = "" if next_worker is None else next_worker.peer_id
            next_peer_addrs = [] if next_worker is None else list(next_worker.peer_addrs)
            assignments.append(
                StageAssignment(
                    worker_id=cap.worker.worker_id,
                    endpoint=cap.worker.endpoint,
                    stage_index=int(stage_index_offset) + idx,
                    layer_start=s_start,
                    layer_end=s_end,
                    next_peer_endpoint=next_endpoint,
                    is_tail=is_tail,
                    enable_gateway=(gateway_mode == "worker" and start == 0 and idx == 0),
                    estimated_resident_bytes=int(counts[idx] * cap.estimated_layer_bytes),
                    peer_id=cap.worker.peer_id,
                    peer_addrs=list(cap.worker.peer_addrs),
                    next_peer_id=next_peer_id,
                    next_peer_addrs=next_peer_addrs,
                )
            )
        return assignments

    @classmethod
    def plan(
        cls,
        model: ModelInfo,
        workers: List[WorkerRecord],
        ctx_size: int = 512,
        kv_precision: str = "f16",
        vram_utilization: float = 0.80,
        gateway_mode: str = "server",
        gateway_worker_id: Optional[str] = None,
    ) -> List[StageAssignment]:
        return cls.plan_range(
            model=model,
            workers=workers,
            layer_start=0,
            layer_end=model.n_layers,
            stage_index_offset=0,
            ctx_size=ctx_size,
            kv_precision=kv_precision,
            vram_utilization=vram_utilization,
            gateway_mode=gateway_mode,
            gateway_worker_id=gateway_worker_id,
        )
