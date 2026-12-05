"""BOINC-style Central Server hosting CoordinatorService and batch runner."""

from __future__ import annotations

from concurrent import futures
from dataclasses import dataclass, field, replace
import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid

import grpc

from ..common.activation_wire import packet_to_proto
from ..common.config import (
    ASSIGN_TIMEOUT_SEC,
    DEFAULT_FAILOVER_WAIT_SEC,
    DEFAULT_HEARTBEAT_INTERVAL_SEC,
    DEFAULT_SERVER_P2P_PORT,
    DEFAULT_SERVER_PORT,
    DEFAULT_TRANSPORT,
    DEFAULT_WORKER_STALE_TIMEOUT_SEC,
    FLUSH_TIMEOUT_SEC,
    FORWARD_TIMEOUT_SEC,
    GRPC_SERVER_OPTIONS,
    INSPECT_TIMEOUT_SEC,
    RESET_TIMEOUT_SEC,
    RESTORE_TIMEOUT_SEC,
    RUN_PROMPT_TIMEOUT_SEC,
    STATE_TIMEOUT_SEC,
    VALID_TRANSPORTS,
)
from ..common.gateway import Gateway
from ..common.layer_planner import LayerPlanner
from ..common.models import (
    HardwareInfo,
    ModelInfo,
    PeerTarget,
    PromptResult,
    SamplingParams,
    StageAssignment,
    StageTelemetry,
    WorkerRecord,
)
from ..common.native import load_opengp_native
from ..common.passive_store import PassiveStorageConfig
from ..common.transport import (
    GrpcTlsConfig,
    GrpcWorkerClientPool,
    P2PConfig,
    TransportError,
    WorkerClient,
    WorkerClientPool,
    bind_coordinator_server_port,
)
from ..proto import active_mesh_pb2 as pb2
from ..proto import active_mesh_pb2_grpc as pb2_grpc
from .registry import WorkerRegistry

logger = logging.getLogger("CentralServer")

BatchTokenCallback = Callable[[int, int, str], None]

_VALID_FAILOVER_POLICIES = ("auto", "standby", "rejoin", "reslice", "off")


@dataclass
class _StageProbe:
    stage_index: int
    worker_id: str
    endpoint: str
    status: str  # "alive_in_session", "restarted_fresh", "dead"
    n_past: int = 0
    last_step_id: int = -1
    cached_tail_vec: bytes = b""
    d_model: int = 0
    error: str = ""
    peer_id: str = ""
    peer_addrs: List[str] = field(default_factory=list)

    @property
    def target(self) -> PeerTarget:
        return PeerTarget(
            endpoint=self.endpoint,
            peer_id=self.peer_id,
            peer_addrs=tuple(self.peer_addrs),
        )


@dataclass
class _TopologyRepairResult:
    strategy: str  # "standby", "rejoin", "reslice"
    rebuild_start_index: int
    replaced_indices: set[int]
    wait_elapsed_sec: float = 0.0
    dead_workers: List[str] = field(default_factory=list)


def _worker_sort_key(w: WorkerRecord) -> Tuple[int, int, int, str]:
    hw = w.hardware
    is_gpu = bool(hw.is_gpu and hw.free_vram_bytes > 0)
    is_discrete = bool(is_gpu and not hw.is_igpu)
    cap_score = int(hw.free_vram_bytes) if is_gpu else int(max(1, hw.cpu_threads))
    return (-int(is_discrete), -int(is_gpu), -cap_score, w.worker_id)


def _select_active_workers(
    workers: List[WorkerRecord],
    max_active_workers: Optional[int],
    gateway_mode: str,
    gateway_worker_id: Optional[str],
) -> List[WorkerRecord]:
    if max_active_workers is None or max_active_workers <= 0 or len(workers) <= max_active_workers:
        return list(workers)

    ordered = sorted(workers, key=_worker_sort_key)
    if gateway_mode == "worker" and gateway_worker_id:
        idx = next((i for i, w in enumerate(ordered) if w.worker_id == gateway_worker_id), None)
        if idx is not None:
            gw = ordered.pop(idx)
            ordered.insert(0, gw)
    return ordered[:max_active_workers]


class _CoordinatorServicer(pb2_grpc.CoordinatorServiceServicer):
    """gRPC service accepting active worker registrations, heartbeats, status, and batch jobs."""

    def __init__(self, owner: "CentralServer") -> None:
        self._owner = owner

    def RegisterWorker(
        self, request: pb2.RegisterWorkerRequest, context: grpc.ServicerContext
    ) -> pb2.RegisterWorkerResponse:
        if not request.worker_id or (not request.endpoint and not request.peer_id):
            return pb2.RegisterWorkerResponse(
                ok=False,
                error="worker_id and endpoint (or peer_id) are required",
                transport_mode=self._owner.transport,
            )
        if self._owner.transport == "p2p" and not request.peer_id:
            return pb2.RegisterWorkerResponse(
                ok=False,
                error="CentralServer requires worker peer_id when transport='p2p'",
                transport_mode="p2p",
            )
        if self._owner.transport == "grpc" and not request.endpoint:
            return pb2.RegisterWorkerResponse(
                ok=False,
                error="CentralServer requires worker endpoint when transport='grpc'",
                transport_mode="grpc",
            )
        hw = HardwareInfo.from_proto(request.hardware)
        peer_addrs = list(request.peer_addrs)
        self._owner.registry.register(
            worker_id=request.worker_id,
            endpoint=request.endpoint,
            hardware=hw,
            available_models=list(request.available_models),
            peer_id=request.peer_id,
            peer_addrs=peer_addrs,
        )
        logger.info(
            "Registered worker [%s] at %s (%s, models=%s)",
            request.worker_id,
            request.endpoint or request.peer_id,
            hw.device_name,
            list(request.available_models),
        )
        self._owner.on_worker_registered(
            request.worker_id,
            request.endpoint,
            peer_id=request.peer_id,
        )
        return pb2.RegisterWorkerResponse(
            ok=True,
            heartbeat_interval_sec=self._owner.heartbeat_interval_sec,
            transport_mode=self._owner.transport,
            p2p_relay_addrs=self._owner.p2p_relay_addrs,
        )

    def Heartbeat(
        self, request: pb2.HeartbeatRequest, context: grpc.ServicerContext
    ) -> pb2.HeartbeatResponse:
        ok = self._owner.registry.heartbeat(
            worker_id=request.worker_id,
            active_session_id=request.active_session_id,
            vram_used_bytes=int(request.vram_used_bytes),
            peer_addrs=list(request.peer_addrs),
        )
        return pb2.HeartbeatResponse(
            ok=ok,
            error="" if ok else f"Unknown worker '{request.worker_id}'",
        )

    def GetClusterStatus(
        self, request: pb2.ClusterStatusRequest, context: grpc.ServicerContext
    ) -> pb2.ClusterStatusResponse:
        return self._owner.handle_get_cluster_status()

    def SubmitBatch(self, request: pb2.SubmitBatchRequest, context: grpc.ServicerContext):
        yield from self._owner.handle_submit_batch(request, context)


class CentralServer:
    """BOINC-style Central Coordinator supporting --gateway-mode server|worker."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_SERVER_PORT,
        gateway_mode: str = "server",
        model_path: Optional[str | Path] = None,
        model_id: Optional[str] = None,
        heartbeat_interval_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC,
        stale_timeout_sec: float = DEFAULT_WORKER_STALE_TIMEOUT_SEC,
        lm_head_device: str = "cpu",
        gpu_device_id: int = -1,
        n_threads: int = 0,
        max_workers: int = 16,
        passive_config: Optional[PassiveStorageConfig] = None,
        failover_policy: Optional[str] = None,
        failover_wait_sec: float = DEFAULT_FAILOVER_WAIT_SEC,
        transport: str = DEFAULT_TRANSPORT,
        tls_config: Optional[GrpcTlsConfig] = None,
        p2p_config: Optional[P2PConfig] = None,
        worker_transport: Optional[WorkerClientPool] = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.gateway_mode = gateway_mode.strip().lower()
        if self.gateway_mode not in ("server", "worker"):
            raise ValueError(f"Unsupported gateway_mode '{gateway_mode}'; expected 'server' or 'worker'")

        self.transport = (transport or DEFAULT_TRANSPORT).strip().lower()
        if self.transport not in VALID_TRANSPORTS:
            raise ValueError(
                f"Unsupported transport '{transport}'; expected one of {VALID_TRANSPORTS}"
            )
        self.p2p_config = p2p_config

        self.tls_config = tls_config
        if self.tls_config is not None and self.tls_config.is_active():
            self.tls_config.build_server_credentials()

        self.heartbeat_interval_sec = float(heartbeat_interval_sec)
        self.lm_head_device = lm_head_device
        self.gpu_device_id = int(gpu_device_id)
        self.n_threads = int(n_threads)
        self.max_workers = int(max_workers)

        self.passive_config = passive_config or PassiveStorageConfig(enabled=False)
        self.passive_config.validate()

        if failover_policy is None:
            resolved_policy = "auto" if self.passive_config.enabled else "off"
        else:
            resolved_policy = failover_policy.strip().lower()
        if resolved_policy not in _VALID_FAILOVER_POLICIES:
            raise ValueError(
                f"Invalid failover_policy '{failover_policy}'; expected one of {_VALID_FAILOVER_POLICIES}"
            )
        self.failover_policy = resolved_policy
        self.failover_wait_sec = float(failover_wait_sec)
        if self.failover_wait_sec < 0.0:
            raise ValueError(f"failover_wait_sec must be >= 0.0, got {failover_wait_sec}")
        self.failover_events: List[Dict[str, Any]] = []

        self._model_path: Optional[Path] = None
        if model_path is not None and str(model_path).strip():
            resolved = Path(model_path).expanduser().resolve()
            if self.gateway_mode == "server" and not resolved.is_file():
                raise FileNotFoundError(f"Server model file not found: {resolved}")
            if resolved.is_file():
                self._model_path = resolved
            self.model_id = (model_id or resolved.name).strip()
        else:
            if self.gateway_mode == "server":
                raise ValueError("--model is required when --gateway-mode server")
            if not model_id or not model_id.strip():
                raise ValueError("--model or --model-id is required when --gateway-mode worker")
            self.model_id = model_id.strip()

        self.registry = WorkerRegistry(stale_timeout_sec=stale_timeout_sec)
        self._server: Optional[grpc.Server] = None
        self._is_running = False

        self._batch_lock = threading.Lock()
        if worker_transport is not None:
            self._worker_transport: WorkerClientPool = worker_transport
        elif self.transport == "p2p":
            from ..common.p2p_transport import P2PWorkerClientPool

            if p2p_config is not None:
                cfg = replace(p2p_config, enable_relay_hop=True)
            else:
                adv_host = (
                    "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
                )
                cfg = P2PConfig(
                    listen_host=self.host,
                    listen_port=0 if self.port == 0 else DEFAULT_SERVER_P2P_PORT,
                    advertise_host=adv_host,
                    enable_relay_hop=True,
                )
            self._worker_transport = P2PWorkerClientPool(cfg)
        else:
            self._worker_transport = GrpcWorkerClientPool()

        self.session_id: str = ""
        self.model_info: Optional[ModelInfo] = None
        self.assignments: List[StageAssignment] = []
        self.effective_ctx_size: int = 0
        self._activation_dtype: str = "f32"
        self._last_ctx_size: int = 512
        self._last_kv_precision: str = "f16"
        self._last_vram_utilization: float = 0.80
        self._last_gateway_worker_id: Optional[str] = None
        self._last_min_workers: int = 1
        self._last_max_active_workers: Optional[int] = None
        self._gateway: Optional[Gateway] = None

    @property
    def p2p_relay_addrs(self) -> List[str]:
        return self._worker_transport.p2p_relay_addrs

    def start(self) -> None:
        if self._is_running:
            return
        self._worker_transport.start()
        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=self.max_workers),
            options=GRPC_SERVER_OPTIONS,
        )
        pb2_grpc.add_CoordinatorServiceServicer_to_server(
            _CoordinatorServicer(self),
            self._server,
        )
        bound_port = bind_coordinator_server_port(
            self._server,
            f"{self.host}:{self.port}",
            tls_config=self.tls_config,
        )
        if bound_port == 0:
            self._server = None
            self._worker_transport.stop(grace=0.0)
            raise RuntimeError(f"Failed to bind CentralServer gRPC port on {self.host}:{self.port}")

        self.port = bound_port
        self._server.start()
        self._is_running = True
        passive_desc = (
            f"ON(k={self.passive_config.rs_k},m={self.passive_config.rs_m},"
            f"interval={self.passive_config.checkpoint_interval},"
            f"dtype={self.passive_config.checkpoint_dtype},"
            f"seeds={self.passive_config.seed_endpoints})"
            if self.passive_config.enabled
            else "OFF"
        )
        tls_active = bool(self.tls_config is not None and self.tls_config.is_active())
        logger.info(
            "CentralServer listening on %s:%d (gateway_mode=%s, transport=%s, tls=%s, model_id=%s, "
            "passive=%s, failover=%s, failover_wait=%.1fs)",
            self.host,
            self.port,
            self.gateway_mode,
            self.transport,
            "ON" if tls_active else "OFF",
            self.model_id,
            passive_desc,
            self.failover_policy,
            self.failover_wait_sec,
        )

    def _get_worker_client(self, target: PeerTarget) -> WorkerClient:
        return self._worker_transport.get_client(target)

    def _reset_worker_client(self, target: PeerTarget) -> None:
        self._worker_transport.reset_client(target)

    def _inspect_target_model(self, workers: List[WorkerRecord]) -> ModelInfo:
        if self.gateway_mode == "server":
            assert self._model_path is not None
            native = load_opengp_native()
            insp = native.inspect_model(str(self._model_path))
            return ModelInfo.from_native(self.model_id, insp)

        # Zero-model server mode: ask an eligible worker to inspect its local GGUF
        errors: List[str] = []
        for w in workers:
            try:
                client = self._get_worker_client(w.target)
                resp = client.inspect_model(
                    pb2.InspectModelRequest(model_id=self.model_id),
                    timeout=INSPECT_TIMEOUT_SEC,
                )
                if resp.ok:
                    return ModelInfo.from_inspect_proto(resp)
                errors.append(f"{w.worker_id}: {resp.error}")
            except Exception as exc:
                errors.append(f"{w.worker_id}: {exc}")
        raise RuntimeError(
            f"Failed to inspect model '{self.model_id}' via any active worker: {'; '.join(errors)}"
        )

    def _send_assign_stage(
        self,
        session_id: str,
        stage: StageAssignment,
        ctx_size: int,
        kv_precision: str,
        activation_dtype: str,
        vram_utilization: float,
    ) -> pb2.AssignStageResponse:
        self._reset_worker_client(stage.target)
        client = self._get_worker_client(stage.target)
        req = pb2.AssignStageRequest(
            session_id=session_id,
            model_id=self.model_id,
            layer_start=stage.layer_start,
            layer_end=stage.layer_end,
            ctx_size=int(ctx_size),
            next_peer_endpoint=stage.next_peer_endpoint,
            is_tail=stage.is_tail,
            kv_precision=kv_precision,
            enable_gateway=stage.enable_gateway,
            lm_head_device=self.lm_head_device,
            activation_dtype=activation_dtype,
            vram_utilization=float(vram_utilization),
            passive_storage=self.passive_config.to_proto(),
            next_peer_id=stage.next_peer_id,
            next_peer_addrs=stage.next_peer_addrs,
        )
        return client.assign_stage(req, timeout=ASSIGN_TIMEOUT_SEC)

    def _assign_workers_locked(
        self,
        workers: List[WorkerRecord],
        ctx_size: int,
        kv_precision: str,
        activation_dtype: str,
        vram_utilization: float,
        gateway_worker_id: Optional[str],
    ) -> List[StageAssignment]:
        model_info = self._inspect_target_model(workers)

        assignments = LayerPlanner.plan(
            model=model_info,
            workers=workers,
            ctx_size=ctx_size,
            kv_precision=kv_precision,
            vram_utilization=vram_utilization,
            gateway_mode=self.gateway_mode,
            gateway_worker_id=gateway_worker_id,
        )

        session_id = uuid.uuid4().hex[:12]
        responses: Dict[int, pb2.AssignStageResponse] = {}
        failures: List[str] = []
        with futures.ThreadPoolExecutor(max_workers=len(assignments)) as pool:
            future_map = {
                pool.submit(
                    self._send_assign_stage,
                    session_id,
                    stage,
                    ctx_size,
                    kv_precision,
                    activation_dtype,
                    vram_utilization,
                ): stage
                for stage in assignments
            }
            for fut in futures.as_completed(future_map):
                stage = future_map[fut]
                try:
                    resp = fut.result()
                    if resp.ok:
                        responses[stage.stage_index] = resp
                    else:
                        failures.append(f"{stage.worker_id}: {resp.error}")
                except Exception as exc:
                    failures.append(f"{stage.worker_id}: {exc}")

        if failures:
            for idx in responses:
                stage = assignments[idx]
                try:
                    self._get_worker_client(stage.target).unload_stage(
                        pb2.UnloadStageRequest(session_id=session_id),
                        timeout=RESET_TIMEOUT_SEC,
                    )
                except Exception:
                    pass
            raise RuntimeError(f"AssignStage failed: {'; '.join(failures)}")

        for stage in assignments:
            resp = responses[stage.stage_index]
            stage.actual_ctx_size = int(resp.actual_ctx_size)
            stage.n_resident_layers = int(resp.n_resident_layers)
            stage.n_streamed_layers = int(resp.n_streamed_layers)
            stage.active_backend = resp.active_backend
            self.registry.heartbeat(
                worker_id=stage.worker_id,
                active_session_id=session_id,
                vram_used_bytes=int(resp.vram_used_bytes),
            )

        effective_ctx = min(s.actual_ctx_size for s in assignments)
        if effective_ctx < ctx_size:
            logger.warning(
                "Effective ctx_size clamped from %d to %d due to tight worker memory",
                ctx_size,
                effective_ctx,
            )

        if self.gateway_mode == "server" and self._gateway is None:
            assert self._model_path is not None
            gw = Gateway()
            gw.initialize(
                model_path=str(self._model_path),
                lm_head_device=self.lm_head_device,
                gpu_device_id=self.gpu_device_id,
                n_threads=self.n_threads,
            )
            self._gateway = gw

        self.session_id = session_id
        self.model_info = model_info
        self.assignments = assignments
        self.effective_ctx_size = effective_ctx
        self._activation_dtype = activation_dtype
        self._last_ctx_size = int(ctx_size)
        self._last_kv_precision = kv_precision
        self._last_vram_utilization = float(vram_utilization)
        self._last_gateway_worker_id = gateway_worker_id
        return assignments

    def _rehydrate_stage_locked(self, stage: StageAssignment) -> None:
        resp = self._send_assign_stage(
            session_id=self.session_id,
            stage=stage,
            ctx_size=self._last_ctx_size,
            kv_precision=self._last_kv_precision,
            activation_dtype=self._activation_dtype,
            vram_utilization=self._last_vram_utilization,
        )
        if not resp.ok:
            raise RuntimeError(
                f"Failed to re-hydrate worker '{stage.worker_id}' for session={self.session_id}: {resp.error}"
            )
        stage.actual_ctx_size = int(resp.actual_ctx_size)
        stage.n_resident_layers = int(resp.n_resident_layers)
        stage.n_streamed_layers = int(resp.n_streamed_layers)
        stage.active_backend = resp.active_backend
        self.effective_ctx_size = min(s.actual_ctx_size for s in self.assignments)
        self.registry.heartbeat(
            worker_id=stage.worker_id,
            active_session_id=self.session_id,
            vram_used_bytes=int(resp.vram_used_bytes),
        )
        logger.info(
            "Re-hydrated stage %d worker [%s] (%s) layers=[%d..%d) for session=%s",
            stage.stage_index,
            stage.worker_id,
            stage.endpoint,
            stage.layer_start,
            stage.layer_end,
            self.session_id,
        )

    def on_worker_registered(
        self, worker_id: str, endpoint: str, peer_id: str = ""
    ) -> None:
        if not self._is_running:
            return
        if not any(stage.worker_id == worker_id for stage in list(self.assignments)):
            return

        def _bg_rehydrate() -> None:
            with self._batch_lock:
                if not self._is_running or not self.assignments or not self.session_id:
                    return
                stage = next((s for s in self.assignments if s.worker_id == worker_id), None)
                if stage is None:
                    return
                rec = self.registry.get_worker(worker_id)
                if rec is None:
                    return
                try:
                    same_target = rec.endpoint == stage.endpoint and rec.peer_id == stage.peer_id
                    if same_target and self.transport == "p2p" and stage.peer_addrs:
                        same_target = set(rec.peer_addrs) == set(stage.peer_addrs)
                    if same_target:
                        if rec.active_session_id != self.session_id:
                            self._rehydrate_stage_locked(stage)
                    else:
                        self._reset_worker_client(stage.target)
                        self._reset_worker_client(rec.target)
                        workers = self.registry.list_live_workers(model_id=self.model_id)
                        selected = _select_active_workers(
                            workers,
                            self._last_max_active_workers,
                            self.gateway_mode,
                            self._last_gateway_worker_id,
                        )
                        if len(selected) >= max(1, len(self.assignments)):
                            logger.info(
                                "Worker [%s] rejoined on new endpoint %s — refreshing pipeline",
                                worker_id,
                                rec.endpoint or rec.peer_id,
                            )
                            self._assign_workers_locked(
                                workers=selected,
                                ctx_size=self._last_ctx_size,
                                kv_precision=self._last_kv_precision,
                                activation_dtype=self._activation_dtype,
                                vram_utilization=self._last_vram_utilization,
                                gateway_worker_id=self._last_gateway_worker_id,
                            )
                except Exception as exc:
                    logger.warning(
                        "Background stage re-hydration failed for worker [%s]: %s",
                        worker_id,
                        exc,
                    )

        threading.Thread(
            target=_bg_rehydrate,
            name=f"rehydrate-{worker_id}",
            daemon=True,
        ).start()

    def _ensure_pipeline_hydrated_locked(self) -> None:
        stages = list(self.assignments)
        if not stages:
            return

        records = {s.worker_id: self.registry.get_worker(s.worker_id) for s in stages}
        if any(
            (rec := records.get(s.worker_id)) is not None
            and (
                rec.endpoint != s.endpoint
                or rec.peer_id != s.peer_id
                or (
                    self.transport == "p2p"
                    and s.peer_addrs
                    and not (set(s.peer_addrs) & set(rec.peer_addrs))
                )
            )
            for s in stages
        ):
            workers = self.registry.list_live_workers(model_id=self.model_id)
            selected = _select_active_workers(
                workers,
                self._last_max_active_workers,
                self.gateway_mode,
                self._last_gateway_worker_id,
            )
            if len(selected) >= len(stages):
                self._assign_workers_locked(
                    workers=selected,
                    ctx_size=self._last_ctx_size,
                    kv_precision=self._last_kv_precision,
                    activation_dtype=self._activation_dtype,
                    vram_utilization=self._last_vram_utilization,
                    gateway_worker_id=self._last_gateway_worker_id,
                )
                return

        for stage in stages:
            rec = records.get(stage.worker_id)
            if rec is not None and rec.active_session_id != self.session_id:
                self._rehydrate_stage_locked(stage)

    def assign_pipeline(
        self,
        min_workers: int = 1,
        wait_timeout_sec: Optional[float] = 30.0,
        ctx_size: int = 512,
        kv_precision: str = "f16",
        activation_dtype: str = "f32",
        vram_utilization: float = 0.80,
        gateway_worker_id: Optional[str] = None,
        max_active_workers: Optional[int] = None,
    ) -> List[StageAssignment]:
        wire_dtype = activation_dtype.strip().lower()
        if wire_dtype not in ("f32", "f16"):
            raise ValueError(f"Unsupported activation_dtype '{activation_dtype}'; expected 'f32' or 'f16'")

        workers = self.registry.wait_for_workers(
            model_id=self.model_id,
            min_workers=min_workers,
            timeout_sec=wait_timeout_sec,
        )
        max_active = int(max_active_workers) if max_active_workers and max_active_workers > 0 else None
        selected = _select_active_workers(
            workers=workers,
            max_active_workers=max_active,
            gateway_mode=self.gateway_mode,
            gateway_worker_id=gateway_worker_id,
        )
        standby_count = len(workers) - len(selected)
        if standby_count > 0:
            logger.info(
                "Assigned %d active worker(s); keeping %d registered worker(s) as hot standbys",
                len(selected),
                standby_count,
            )

        with self._batch_lock:
            self._last_min_workers = int(min_workers)
            self._last_max_active_workers = max_active
            return self._assign_workers_locked(
                workers=selected,
                ctx_size=ctx_size,
                kv_precision=kv_precision,
                activation_dtype=wire_dtype,
                vram_utilization=vram_utilization,
                gateway_worker_id=gateway_worker_id,
            )

    def reset_session(self) -> None:
        if not self.assignments:
            return
        if self._gateway is not None:
            self._gateway.reset()

        req = pb2.ResetSessionRequest(session_id=self.session_id, propagate_downstream=False)
        errors: List[str] = []
        with futures.ThreadPoolExecutor(max_workers=len(self.assignments)) as pool:
            future_map = {
                pool.submit(
                    self._get_worker_client(stage.target).reset_session,
                    req,
                    timeout=RESET_TIMEOUT_SEC,
                ): stage
                for stage in self.assignments
            }
            for fut in futures.as_completed(future_map):
                stage = future_map[fut]
                try:
                    resp = fut.result()
                    if not resp.ok:
                        errors.append(f"{stage.worker_id}: {resp.error}")
                except TransportError as exc:
                    if exc.is_unavailable:
                        self._reset_worker_client(stage.target)
                    errors.append(f"{stage.worker_id}: {exc}")
                except Exception as exc:
                    errors.append(f"{stage.worker_id}: {exc}")
        if errors:
            raise RuntimeError(f"ResetSession failed: {'; '.join(errors)}")

    def _probe_worker_fresh(self, target: PeerTarget, old_session_id: str) -> bool:
        try:
            self._reset_worker_client(target)
            client = self._get_worker_client(target)
            resp = client.get_stage_state(
                pb2.StageStateRequest(session_id=old_session_id),
                timeout=min(STATE_TIMEOUT_SEC, 3.0),
            )
            return bool(resp.ok)
        except Exception:
            self._reset_worker_client(target)
            return False

    def _probe_one_stage(self, stage: StageAssignment) -> _StageProbe:
        try:
            client = self._get_worker_client(stage.target)
            resp = client.get_stage_state(
                pb2.StageStateRequest(session_id=self.session_id),
                timeout=STATE_TIMEOUT_SEC,
            )
            if resp.ok and resp.session_id == self.session_id:
                return _StageProbe(
                    stage_index=stage.stage_index,
                    worker_id=stage.worker_id,
                    endpoint=stage.endpoint,
                    status="alive_in_session",
                    n_past=int(resp.n_past),
                    last_step_id=int(resp.last_step_id),
                    cached_tail_vec=bytes(resp.cached_tail_vec),
                    d_model=int(resp.d_model),
                    peer_id=stage.peer_id,
                    peer_addrs=list(stage.peer_addrs),
                )
            return _StageProbe(
                stage_index=stage.stage_index,
                worker_id=stage.worker_id,
                endpoint=stage.endpoint,
                status="restarted_fresh",
                n_past=int(resp.n_past),
                last_step_id=int(resp.last_step_id),
                error=resp.error or f"session={resp.session_id!r}",
                peer_id=stage.peer_id,
                peer_addrs=list(stage.peer_addrs),
            )
        except Exception as exc:
            self._reset_worker_client(stage.target)
            return _StageProbe(
                stage_index=stage.stage_index,
                worker_id=stage.worker_id,
                endpoint=stage.endpoint,
                status="dead",
                error=str(exc),
                peer_id=stage.peer_id,
                peer_addrs=list(stage.peer_addrs),
            )

    def _probe_stages_locked(self) -> List[_StageProbe]:
        stages = list(self.assignments)
        if not stages:
            return []
        results: List[Optional[_StageProbe]] = [None] * len(stages)
        with futures.ThreadPoolExecutor(max_workers=len(stages)) as pool:
            fmap = {pool.submit(self._probe_one_stage, st): idx for idx, st in enumerate(stages)}
            for fut in futures.as_completed(fmap):
                results[fmap[fut]] = fut.result()
        return [r for r in results if r is not None]

    def _update_stage_next_peer_locked(self, stage: StageAssignment) -> None:
        client = self._get_worker_client(stage.target)
        req = pb2.UpdateNextPeerRequest(
            session_id=self.session_id,
            next_peer_endpoint=stage.next_peer_endpoint,
            is_tail=stage.is_tail,
            next_peer_id=stage.next_peer_id,
            next_peer_addrs=stage.next_peer_addrs,
        )
        try:
            resp = client.update_next_peer(req, timeout=RESET_TIMEOUT_SEC)
        except TransportError as exc:
            if not exc.is_unavailable:
                raise
            self._reset_worker_client(stage.target)
            client = self._get_worker_client(stage.target)
            resp = client.update_next_peer(req, timeout=RESET_TIMEOUT_SEC)
        if not resp.ok:
            raise RuntimeError(f"UpdateNextPeer failed on '{stage.worker_id}': {resp.error}")

    def _assign_stage_batch_locked(self, stages: Sequence[StageAssignment]) -> None:
        if not stages:
            return
        responses: Dict[int, pb2.AssignStageResponse] = {}
        failures: List[str] = []
        with futures.ThreadPoolExecutor(max_workers=len(stages)) as pool:
            fmap = {
                pool.submit(
                    self._send_assign_stage,
                    self.session_id,
                    stage,
                    self._last_ctx_size,
                    self._last_kv_precision,
                    self._activation_dtype,
                    self._last_vram_utilization,
                ): stage
                for stage in stages
            }
            for fut in futures.as_completed(fmap):
                stage = fmap[fut]
                try:
                    resp = fut.result()
                    if resp.ok:
                        responses[stage.stage_index] = resp
                    else:
                        failures.append(f"{stage.worker_id}: {resp.error}")
                except Exception as exc:
                    failures.append(f"{stage.worker_id}: {exc}")

        if failures:
            for st in stages:
                if st.stage_index in responses:
                    try:
                        self._get_worker_client(st.target).unload_stage(
                            pb2.UnloadStageRequest(session_id=self.session_id),
                            timeout=RESET_TIMEOUT_SEC,
                        )
                    except Exception:
                        pass
            raise RuntimeError(f"AssignStage failed during failover: {'; '.join(failures)}")

        for st in stages:
            resp = responses[st.stage_index]
            st.actual_ctx_size = int(resp.actual_ctx_size)
            st.n_resident_layers = int(resp.n_resident_layers)
            st.n_streamed_layers = int(resp.n_streamed_layers)
            st.active_backend = resp.active_backend
            self.registry.heartbeat(
                worker_id=st.worker_id,
                active_session_id=self.session_id,
                vram_used_bytes=int(resp.vram_used_bytes),
            )

    def _repair_topology_locked(
        self,
        probes: Sequence[_StageProbe],
        probe_started_at: float,
        target_n_past: int,
    ) -> _TopologyRepairResult:
        assert self.model_info is not None
        old_stages = list(self.assignments)
        failed_indices = sorted(i for i, p in enumerate(probes) if p.status != "alive_in_session")

        # Fallback: also treat endpoint/peer_id changes or stale prefix n_past as failed
        if not failed_indices:
            for idx, st in enumerate(old_stages):
                rec = self.registry.get_worker(st.worker_id)
                if rec is not None and (rec.endpoint != st.endpoint or rec.peer_id != st.peer_id):
                    failed_indices.append(idx)
            if not failed_indices and target_n_past > 0:
                for idx, p in enumerate(probes):
                    if p.n_past < max(0, target_n_past - 1):
                        failed_indices.append(idx)
            if not failed_indices:
                raise RuntimeError(
                    "Failover invoked but all pipeline stages appear healthy and synchronized"
                )

        policy = self.failover_policy
        dead_worker_names = [old_stages[i].worker_id for i in failed_indices]
        logger.warning(
            "[Failover] Detected failed stage(s) %s (%s) at target_n_past=%d (policy=%s)",
            failed_indices,
            dead_worker_names,
            target_n_past,
            policy,
        )

        # Step A: Check workers that have ALREADY restarted and are reachable right now
        covered: Dict[int, WorkerRecord] = {}
        rejoined_indices: set[int] = set()
        for idx in failed_indices:
            st = old_stages[idx]
            rec = self.registry.get_worker(st.worker_id)
            if probes[idx].status == "restarted_fresh" and rec is not None:
                covered[idx] = rec
                rejoined_indices.add(idx)
            elif (
                rec is not None
                and (
                    rec.endpoint != st.endpoint
                    or rec.peer_id != st.peer_id
                    or rec.registered_at >= probe_started_at
                )
                and self._probe_worker_fresh(rec.target, self.session_id)
            ):
                covered[idx] = rec
                rejoined_indices.add(idx)

        remaining = [idx for idx in failed_indices if idx not in covered]
        dead_worker_ids = {old_stages[i].worker_id for i in remaining}
        surviving_active_ids = {
            old_stages[j].worker_id
            for j in range(len(old_stages))
            if j not in failed_indices
        }

        used_standby = False
        wait_elapsed = 0.0

        # Step B: Standby replacement
        if remaining and policy in ("auto", "standby"):
            already_used_ids = {rec.worker_id for rec in covered.values()}
            live = self.registry.list_live_workers(model_id=self.model_id)
            standbys = sorted(
                [
                    w
                    for w in live
                    if w.worker_id not in surviving_active_ids
                    and w.worker_id not in dead_worker_ids
                    and w.worker_id not in already_used_ids
                    and self._probe_worker_fresh(w.target, self.session_id)
                ],
                key=_worker_sort_key,
            )
            if standbys:
                take = min(len(standbys), len(remaining))
                for k in range(take):
                    stage_idx = remaining[k]
                    covered[stage_idx] = standbys[k]
                used_standby = True
                logger.info(
                    "[Failover] Assigning hot standby worker(s) %s to stage(s) %s",
                    [standbys[k].worker_id for k in range(take)],
                    remaining[:take],
                )
                remaining = remaining[take:]

        # Step C: Wait for crashed worker(s) to rejoin before re-slicing
        if remaining and policy in ("auto", "rejoin") and self.failover_wait_sec > 0.0:
            rem_names = [old_stages[i].worker_id for i in remaining]
            logger.info(
                "[Failover] No standby available for stage(s) %s (%s). "
                "Waiting up to %.1fs for crashed worker(s) to rejoin...",
                remaining,
                rem_names,
                self.failover_wait_sec,
            )
            wait_start = time.monotonic()
            deadline = wait_start + self.failover_wait_sec
            last_seq = self.registry.current_reg_seq()
            last_log_at = wait_start

            while remaining:
                now = time.monotonic()
                already_used_ids = {rec.worker_id for rec in covered.values()}

                for idx in list(remaining):
                    st = old_stages[idx]
                    rec = self.registry.get_worker(st.worker_id)
                    if (
                        rec is not None
                        and (
                            rec.registered_at >= probe_started_at
                            or rec.endpoint != st.endpoint
                            or rec.peer_id != st.peer_id
                        )
                        and self._probe_worker_fresh(rec.target, self.session_id)
                    ):
                        covered[idx] = rec
                        rejoined_indices.add(idx)
                        dead_worker_ids.discard(st.worker_id)
                        remaining.remove(idx)

                if remaining and policy == "auto":
                    live = self.registry.list_live_workers(model_id=self.model_id)
                    fresh_standbys = sorted(
                        [
                            w
                            for w in live
                            if w.worker_id not in surviving_active_ids
                            and w.worker_id not in dead_worker_ids
                            and w.worker_id not in already_used_ids
                            and w.registered_at >= probe_started_at
                            and self._probe_worker_fresh(w.target, self.session_id)
                        ],
                        key=_worker_sort_key,
                    )
                    while remaining and fresh_standbys:
                        idx = remaining.pop(0)
                        sb = fresh_standbys.pop(0)
                        covered[idx] = sb
                        used_standby = True

                if not remaining:
                    break

                rem_sec = deadline - time.monotonic()
                if rem_sec <= 0.0:
                    break

                if (now - last_log_at) >= 1.0:
                    logger.info(
                        "[Failover] Waiting for crashed worker(s) %s to rejoin (%.1fs remaining)...",
                        [old_stages[i].worker_id for i in remaining],
                        max(0.0, rem_sec),
                    )
                    last_log_at = now

                last_seq = self.registry.wait_for_change(last_seq, timeout_sec=min(0.5, rem_sec))

            wait_elapsed = time.monotonic() - wait_start
            if not remaining:
                logger.info(
                    "[Failover] Worker recovery completed after %.2fs waiting",
                    wait_elapsed,
                )
            else:
                logger.info(
                    "[Failover] Timed out after %.2fs waiting for worker(s) %s to rejoin",
                    wait_elapsed,
                    [old_stages[i].worker_id for i in remaining],
                )

        # If all failed stages were covered in-place (standby or rejoin), assign replacements directly
        if not remaining:
            new_stages = [
                StageAssignment(
                    worker_id=st.worker_id,
                    endpoint=st.endpoint,
                    stage_index=st.stage_index,
                    layer_start=st.layer_start,
                    layer_end=st.layer_end,
                    next_peer_endpoint=st.next_peer_endpoint,
                    is_tail=st.is_tail,
                    enable_gateway=st.enable_gateway,
                    estimated_resident_bytes=st.estimated_resident_bytes,
                    actual_ctx_size=st.actual_ctx_size,
                    n_resident_layers=st.n_resident_layers,
                    n_streamed_layers=st.n_streamed_layers,
                    active_backend=st.active_backend,
                    peer_id=st.peer_id,
                    peer_addrs=list(st.peer_addrs),
                    next_peer_id=st.next_peer_id,
                    next_peer_addrs=list(st.next_peer_addrs),
                )
                for st in old_stages
            ]
            for idx, rec in covered.items():
                new_stages[idx].worker_id = rec.worker_id
                new_stages[idx].endpoint = rec.endpoint
                new_stages[idx].peer_id = rec.peer_id
                new_stages[idx].peer_addrs = list(rec.peer_addrs)

            for idx in range(len(new_stages)):
                is_tail = idx == (len(new_stages) - 1)
                new_stages[idx].is_tail = is_tail
                if is_tail:
                    new_stages[idx].next_peer_endpoint = ""
                    new_stages[idx].next_peer_id = ""
                    new_stages[idx].next_peer_addrs = []
                else:
                    nxt = new_stages[idx + 1]
                    new_stages[idx].next_peer_endpoint = nxt.endpoint
                    new_stages[idx].next_peer_id = nxt.peer_id
                    new_stages[idx].next_peer_addrs = list(nxt.peer_addrs)

            replaced_indices = set(covered.keys())
            try:
                self._assign_stage_batch_locked([new_stages[i] for i in sorted(replaced_indices)])
                for idx in range(len(new_stages) - 1):
                    if idx not in replaced_indices and (idx + 1) in replaced_indices:
                        self._update_stage_next_peer_locked(new_stages[idx])

                self.assignments = new_stages
                self.effective_ctx_size = min(s.actual_ctx_size for s in self.assignments)
                if self.gateway_mode == "worker":
                    self._last_gateway_worker_id = self.assignments[0].worker_id

                strategy = "standby" if used_standby else "rejoin"
                return _TopologyRepairResult(
                    strategy=strategy,
                    rebuild_start_index=min(replaced_indices),
                    replaced_indices=replaced_indices,
                    wait_elapsed_sec=wait_elapsed,
                    dead_workers=dead_worker_names,
                )
            except Exception as exc:
                if policy != "auto":
                    raise
                logger.warning(
                    "[Failover] In-place replacement AssignStage/UpdateNextPeer failed (%s); "
                    "falling back to dynamic re-slicing",
                    exc,
                )

        if policy not in ("auto", "reslice"):
            raise RuntimeError(
                f"Failover failed under policy '{policy}': stage(s) {remaining} "
                f"({[old_stages[i].worker_id for i in remaining]}) unrecovered"
            )

        # Step D: Dynamic suffix re-slicing across surviving workers
        # Keep maximal hot prefix [0..anchor) intact whenever suffix still has >=1 surviving worker
        live_all = self.registry.list_live_workers(model_id=self.model_id)
        dead_unrecovered_ids = {old_stages[i].worker_id for i in remaining} | {
            old_stages[i].worker_id
            for i in failed_indices
            if i not in covered and probes[i].status == "dead"
        }
        surviving_pool = [
            w for w in live_all if w.worker_id not in dead_unrecovered_ids
        ]
        # Verify surviving workers not already proven alive_in_session actually respond
        alive_ids_in_session = {
            old_stages[i].worker_id
            for i in range(len(old_stages))
            if probes[i].status == "alive_in_session"
        }
        surviving_pool = [
            w
            for w in surviving_pool
            if w.worker_id in alive_ids_in_session or self._probe_worker_fresh(w.target, self.session_id)
        ]
        if not surviving_pool:
            raise RuntimeError("Failover failed: 0 surviving workers remain to serve the pipeline")

        anchor = min(failed_indices)
        while anchor > 0:
            prefix_ids = {old_stages[j].worker_id for j in range(anchor)}
            suffix_candidates = [w for w in surviving_pool if w.worker_id not in prefix_ids]
            prefix_ok = target_n_past == 0 or probes[anchor - 1].n_past == target_n_past
            if suffix_candidates and prefix_ok:
                break
            anchor -= 1

        prefix_ids = {old_stages[j].worker_id for j in range(anchor)}
        suffix_workers = (
            list(surviving_pool)
            if anchor == 0
            else [w for w in surviving_pool if w.worker_id not in prefix_ids]
        )
        layer_anchor = 0 if anchor == 0 else old_stages[anchor].layer_start

        logger.info(
            "[Failover] Dynamically re-slicing layers [%d..%d) across %d surviving worker(s): %s "
            "(keeping prefix stages [0..%d) hot)",
            layer_anchor,
            self.model_info.n_layers,
            len(suffix_workers),
            [w.worker_id for w in suffix_workers],
            anchor,
        )

        new_suffix = LayerPlanner.plan_range(
            model=self.model_info,
            workers=suffix_workers,
            layer_start=layer_anchor,
            layer_end=self.model_info.n_layers,
            stage_index_offset=anchor,
            ctx_size=self._last_ctx_size,
            kv_precision=self._last_kv_precision,
            vram_utilization=self._last_vram_utilization,
            gateway_mode=self.gateway_mode,
            gateway_worker_id=(
                self._last_gateway_worker_id
                if anchor == 0
                and self._last_gateway_worker_id
                and any(w.worker_id == self._last_gateway_worker_id for w in suffix_workers)
                else (suffix_workers[0].worker_id if anchor == 0 and self.gateway_mode == "worker" else None)
            ),
        )
        self._assign_stage_batch_locked(new_suffix)

        prefix_stages = [
            StageAssignment(
                worker_id=st.worker_id,
                endpoint=st.endpoint,
                stage_index=st.stage_index,
                layer_start=st.layer_start,
                layer_end=st.layer_end,
                next_peer_endpoint=st.next_peer_endpoint,
                is_tail=False,
                enable_gateway=st.enable_gateway,
                estimated_resident_bytes=st.estimated_resident_bytes,
                actual_ctx_size=st.actual_ctx_size,
                n_resident_layers=st.n_resident_layers,
                n_streamed_layers=st.n_streamed_layers,
                active_backend=st.active_backend,
                peer_id=st.peer_id,
                peer_addrs=list(st.peer_addrs),
                next_peer_id=st.next_peer_id,
                next_peer_addrs=list(st.next_peer_addrs),
            )
            for st in old_stages[:anchor]
        ]
        if prefix_stages:
            prefix_stages[-1].is_tail = False
            prefix_stages[-1].next_peer_endpoint = new_suffix[0].endpoint
            prefix_stages[-1].next_peer_id = new_suffix[0].peer_id
            prefix_stages[-1].next_peer_addrs = list(new_suffix[0].peer_addrs)
            self._update_stage_next_peer_locked(prefix_stages[-1])

        self.assignments = prefix_stages + new_suffix
        self.effective_ctx_size = min(s.actual_ctx_size for s in self.assignments)
        if self.gateway_mode == "worker":
            self._last_gateway_worker_id = self.assignments[0].worker_id

        replaced_indices = set(range(anchor, len(self.assignments)))
        return _TopologyRepairResult(
            strategy="reslice",
            rebuild_start_index=anchor,
            replaced_indices=replaced_indices,
            wait_elapsed_sec=wait_elapsed,
            dead_workers=dead_worker_names,
        )

    def _reset_stages_subset_locked(self, indices: Sequence[int]) -> None:
        if not indices:
            return
        req = pb2.ResetSessionRequest(session_id=self.session_id, propagate_downstream=False)
        for idx in indices:
            st = self.assignments[idx]
            resp = self._get_worker_client(st.target).reset_session(req, timeout=RESET_TIMEOUT_SEC)
            if not resp.ok:
                raise RuntimeError(f"ResetSession failed on '{st.worker_id}': {resp.error}")

    def _restore_activations_locked(
        self,
        repair: _TopologyRepairResult,
        probes_before: Sequence[_StageProbe],
        step_id: int,
        target_tokens: Sequence[int],
        build_h0_fn: Optional[Callable[[Sequence[int]], Any]],
    ) -> Tuple[bytes, List[StageTelemetry], int]:
        assert self.model_info is not None
        T = len(target_tokens)
        if T == 0:
            self.reset_session()
            return b"", [], 0

        f = repair.rebuild_start_index

        def _try_boundary_restore(boundary_stage_idx: int, level_num: int) -> Optional[Tuple[bytes, List[StageTelemetry]]]:
            if boundary_stage_idx <= 0 or boundary_stage_idx >= len(self.assignments):
                return None
            if boundary_stage_idx - 1 >= len(probes_before) or probes_before[boundary_stage_idx - 1].n_past != T:
                return None

            upstream_stage = self.assignments[boundary_stage_idx - 1]
            target_stage = self.assignments[boundary_stage_idx]
            logger.info(
                "[Failover][Level-%d] Attempting boundary H_%d restore (flushing [%s] -> restoring [%s])",
                level_num,
                target_stage.layer_start,
                upstream_stage.worker_id,
                target_stage.worker_id,
            )
            try:
                flush_resp = self._get_worker_client(upstream_stage.target).flush_checkpoint(
                    pb2.FlushCheckpointRequest(session_id=self.session_id),
                    timeout=FLUSH_TIMEOUT_SEC,
                )
            except Exception as exc:
                logger.warning(
                    "[Failover][Level-%d FAILED] FlushCheckpoint RPC failed on [%s]: %s",
                    level_num,
                    upstream_stage.worker_id,
                    exc,
                )
                return None

            if (
                not flush_resp.ok
                or int(flush_resp.n_past) != T
                or (not flush_resp.checkpoint_ids and not flush_resp.tail_hidden_states)
            ):
                logger.warning(
                    "[Failover][Level-%d FAILED] FlushCheckpoint on [%s] unusable "
                    "(ok=%s, n_past=%d/%d, segments=%d, tail_bytes=%d, err=%s)",
                    level_num,
                    upstream_stage.worker_id,
                    flush_resp.ok,
                    int(flush_resp.n_past),
                    T,
                    len(flush_resp.checkpoint_ids),
                    len(flush_resp.tail_hidden_states),
                    flush_resp.error,
                )
                return None

            downstream_tail_cached: Optional[bytes] = None
            need_propagate = False
            untouched_downstream: List[int] = []

            if not target_stage.is_tail:
                downstream_indices = list(range(boundary_stage_idx + 1, len(self.assignments)))
                if level_num == 1 and repair.strategy in ("standby", "rejoin"):
                    all_untouched = all(j not in repair.replaced_indices for j in downstream_indices)
                    if all_untouched:
                        untouched_downstream = downstream_indices
                        tail_probe = probes_before[-1]
                        if (
                            all(probes_before[j].n_past == T for j in downstream_indices)
                            and len(tail_probe.cached_tail_vec) == self.model_info.d_model * 4
                        ):
                            downstream_tail_cached = bytes(tail_probe.cached_tail_vec)
                        elif all(probes_before[j].n_past == T - 1 for j in downstream_indices):
                            downstream_tail_cached = None
                        else:
                            need_propagate = True
                    else:
                        need_propagate = True
                        untouched_downstream = [
                            j for j in downstream_indices if j not in repair.replaced_indices
                        ]
                else:
                    need_propagate = True
                    untouched_downstream = [
                        j for j in downstream_indices if j not in repair.replaced_indices
                    ]

            if need_propagate and untouched_downstream:
                try:
                    self._reset_stages_subset_locked(untouched_downstream)
                except Exception as exc:
                    logger.warning(
                        "[Failover][Level-%d FAILED] Failed resetting downstream stages %s: %s",
                        level_num,
                        untouched_downstream,
                        exc,
                    )
                    return None

            restore_req = pb2.RestoreStageRequest(
                session_id=self.session_id,
                checkpoint_ids=list(flush_resp.checkpoint_ids),
                raw_hidden_states=bytes(flush_resp.tail_hidden_states),
                raw_dtype=flush_resp.tail_dtype or self.passive_config.checkpoint_dtype,
                raw_pos_ids=list(flush_resp.tail_pos_ids),
                expected_n_tokens=T,
                expected_d_model=self.model_info.d_model,
                expected_layer_start=target_stage.layer_start,
                step_id=int(step_id),
                propagate_downstream=need_propagate,
            )
            try:
                restore_resp = self._get_worker_client(target_stage.target).restore_stage(
                    restore_req, timeout=RESTORE_TIMEOUT_SEC
                )
            except Exception as exc:
                logger.warning(
                    "[Failover][Level-%d FAILED] RestoreStage RPC failed on [%s]: %s",
                    level_num,
                    target_stage.worker_id,
                    exc,
                )
                return None

            if not restore_resp.ok:
                logger.warning(
                    "[Failover][Level-%d FAILED] RestoreStage on [%s] at boundary H_%d returned %s: %s",
                    level_num,
                    target_stage.worker_id,
                    target_stage.layer_start,
                    restore_resp.error_code or "ERROR",
                    restore_resp.error,
                )
                return None

            tels = [StageTelemetry.from_proto(t) for t in restore_resp.stage_telemetry]

            if target_stage.is_tail or need_propagate:
                logger.info(
                    "[Failover][Level-%d OK] Restored stage %d [%s] from H_%d (n_past=%d, segments=%d, inline_tail=%d tok)",
                    level_num,
                    boundary_stage_idx,
                    target_stage.worker_id,
                    target_stage.layer_start,
                    int(restore_resp.n_past),
                    len(flush_resp.checkpoint_ids),
                    len(flush_resp.tail_pos_ids),
                )
                return bytes(restore_resp.final_hidden_vec), tels

            if downstream_tail_cached is not None:
                logger.info(
                    "[Failover][Level-%d OK] Restored stage %d [%s] from H_%d (n_past=%d) and reused cached Tail vector",
                    level_num,
                    boundary_stage_idx,
                    target_stage.worker_id,
                    target_stage.layer_start,
                    int(restore_resp.n_past),
                )
                return downstream_tail_cached, tels

            next_stage = self.assignments[boundary_stage_idx + 1]
            step_pkt = pb2.ActivationPacketMsg(
                session_id=self.session_id,
                step_id=int(step_id),
                n_tokens=1,
                d_model=self.model_info.d_model,
                dtype="f32",
                hidden_states=bytes(restore_resp.last_output_row),
                pos_ids=[T - 1],
                next_layer=next_stage.layer_start,
                final_norm_applied=False,
            )
            try:
                fwd_resp = self._get_worker_client(next_stage.target).forward_activation(
                    step_pkt, timeout=FORWARD_TIMEOUT_SEC
                )
            except Exception as exc:
                logger.warning(
                    "[Failover][Level-%d FAILED] Single-token downstream advance to [%s] failed: %s",
                    level_num,
                    next_stage.worker_id,
                    exc,
                )
                return None

            if not fwd_resp.ok:
                logger.warning(
                    "[Failover][Level-%d FAILED] Downstream ForwardActivation on [%s] failed: %s",
                    level_num,
                    next_stage.worker_id,
                    fwd_resp.error,
                )
                return None

            tels.extend(StageTelemetry.from_proto(t) for t in fwd_resp.stage_telemetry)
            logger.info(
                "[Failover][Level-%d OK] Restored stage %d [%s] from H_%d (n_past=%d) "
                "and stepped downstream stage(s) %d..%d from pos=%d -> %d",
                level_num,
                boundary_stage_idx,
                target_stage.worker_id,
                target_stage.layer_start,
                int(restore_resp.n_past),
                boundary_stage_idx + 1,
                len(self.assignments) - 1,
                T - 1,
                T,
            )
            return bytes(fwd_resp.final_hidden_vec), tels

        # Level 1: Direct boundary H_{L_f} from passive storage
        if self.passive_config.enabled and f > 0:
            lvl1 = _try_boundary_restore(f, level_num=1)
            if lvl1 is not None:
                return lvl1[0], lvl1[1], 1

        # Level 2: Walk upstream to earlier checkpointed boundaries H_{L_k}
        if self.passive_config.enabled and f >= 2:
            for k in range(f - 1, 0, -1):
                lvl2 = _try_boundary_restore(k, level_num=2)
                if lvl2 is not None:
                    return lvl2[0], lvl2[1], 2

        # Level 3: Guaranteed fallback — reset all stages & replay H_0 from Gateway in one batched prefill
        reason = (
            "passive checkpoints missing/corrupt or unavailable"
            if (self.passive_config.enabled and f > 0)
            else ("Stage 0 replaced" if f == 0 else "passive storage OFF")
        )
        if self.passive_config.enabled and f > 0:
            logger.warning(
                "[Failover][Level-3] Falling back to guaranteed H_0 Gateway prefill replay "
                "for %d token(s) (reason: %s)",
                T,
                reason,
            )
        else:
            logger.info(
                "[Failover][Level-3] Running H_0 Gateway prefill replay for %d token(s) (%s)",
                T,
                reason,
            )

        self.reset_session()
        if build_h0_fn is not None:
            h0_pkt = build_h0_fn(target_tokens)
            msg = packet_to_proto(
                h0_pkt,
                session_id=self.session_id,
                step_id=int(step_id),
                dtype=self._activation_dtype,
            )
            resp = self._get_worker_client(self.assignments[0].target).forward_activation(
                msg, timeout=FORWARD_TIMEOUT_SEC
            )
            if not resp.ok:
                raise RuntimeError(f"Level-3 H_0 Gateway prefill replay failed: {resp.error}")
            tels = [StageTelemetry.from_proto(t) for t in resp.stage_telemetry]
            return bytes(resp.final_hidden_vec), tels, 3

        return b"", [], 3

    def _recover_and_restore_locked(
        self,
        prompt_idx: int,
        step_id: int,
        target_tokens: Sequence[int],
        build_h0_fn: Optional[Callable[[Sequence[int]], Any]],
    ) -> Tuple[bytes, List[StageTelemetry], int]:
        probe_started_at = time.monotonic()
        probes = self._probe_stages_locked()
        repair = self._repair_topology_locked(
            probes=probes,
            probe_started_at=probe_started_at,
            target_n_past=len(target_tokens),
        )
        h_last, tels, level = self._restore_activations_locked(
            repair=repair,
            probes_before=probes,
            step_id=step_id,
            target_tokens=target_tokens,
            build_h0_fn=build_h0_fn,
        )
        event = {
            "session_id": self.session_id,
            "prompt_index": int(prompt_idx),
            "step_id": int(step_id),
            "target_n_past": len(target_tokens),
            "strategy": repair.strategy,
            "recovery_level": int(level),
            "dead_workers": list(repair.dead_workers),
            "wait_elapsed_sec": round(repair.wait_elapsed_sec, 4),
            "new_stages": [
                (s.worker_id, s.layer_start, s.layer_end) for s in self.assignments
            ],
        }
        self.failover_events.append(event)
        logger.info(
            "[Failover] Recovery complete: strategy=%s level=%d dead=%s new_stages=%s",
            repair.strategy,
            level,
            repair.dead_workers,
            event["new_stages"],
        )
        return h_last, tels, level

    def _run_single_prompt_locked(
        self,
        prompt_idx: int,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        params: SamplingParams,
        on_token: Optional[BatchTokenCallback] = None,
    ) -> PromptResult:
        if not self.assignments:
            raise RuntimeError("No active pipeline assigned; call assign_pipeline() first")

        self._ensure_pipeline_hydrated_locked()
        try:
            self.reset_session()
        except RuntimeError as exc:
            recovered = False
            if "ResetSession mismatch" in str(exc):
                rehydrated_any = False
                for stage in self.assignments:
                    if f"{stage.worker_id}:" in str(exc) and self.registry.get_worker(stage.worker_id) is not None:
                        self._rehydrate_stage_locked(stage)
                        rehydrated_any = True
                if rehydrated_any:
                    try:
                        self.reset_session()
                        recovered = True
                    except RuntimeError:
                        recovered = False
            if not recovered:
                if self.failover_policy == "off":
                    raise
                self._recover_and_restore_locked(
                    prompt_idx=prompt_idx,
                    step_id=0,
                    target_tokens=[],
                    build_h0_fn=None,
                )

        if self.gateway_mode == "server":
            assert self._gateway is not None
            gw = self._gateway
            failover_count = [0]

            def forward_fn(pkt: object, step_id: int) -> Tuple[bytes, List[StageTelemetry]]:
                target = self.assignments[0].target
                client = self._get_worker_client(target)
                msg = packet_to_proto(
                    pkt,
                    session_id=self.session_id,
                    step_id=step_id,
                    dtype=self._activation_dtype,
                )
                try:
                    resp = client.forward_activation(msg, timeout=FORWARD_TIMEOUT_SEC)
                except TransportError as exc:
                    if not exc.is_unavailable:
                        raise
                    self._reset_worker_client(target)
                    client = self._get_worker_client(target)
                    resp = client.forward_activation(msg, timeout=FORWARD_TIMEOUT_SEC)

                if not resp.ok:
                    raise RuntimeError(f"ForwardActivation failed: {resp.error}")
                tels = [StageTelemetry.from_proto(t) for t in resp.stage_telemetry]
                return bytes(resp.final_hidden_vec), tels

            def recover_fn(
                step_id: int, _pkt: object, target_tokens: List[int], orig_exc: Exception
            ) -> Tuple[bytes, List[StageTelemetry]]:
                if self.failover_policy == "off":
                    raise orig_exc
                failover_count[0] += 1
                if failover_count[0] > 3:
                    raise RuntimeError(
                        f"Exceeded max failover attempts (3) in prompt {prompt_idx}: {orig_exc}"
                    ) from orig_exc
                h_last, tels, _level = self._recover_and_restore_locked(
                    prompt_idx=prompt_idx,
                    step_id=step_id,
                    target_tokens=target_tokens,
                    build_h0_fn=gw.build_h0_packet,
                )
                return h_last, tels

            def gw_on_token(tok_id: int, piece: str) -> None:
                if on_token is not None:
                    on_token(prompt_idx, tok_id, piece)

            return gw.run_prompt(
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                effective_ctx_size=self.effective_ctx_size,
                sampling=params,
                forward_fn=forward_fn,
                on_token=gw_on_token if on_token is not None else None,
                recover_fn=recover_fn if self.failover_policy != "off" else None,
            )

        pieces: List[str] = []
        gen_ids: List[int] = []
        prompt_tokens_seen = 0
        resume_h_last = b""
        first_prefill_ms = 0.0
        first_prefill_telemetry: List[StageTelemetry] = []
        final_chunk: Optional[pb2.PromptStreamChunk] = None

        max_attempts = 4 if self.failover_policy != "off" else 2
        for attempt in range(max_attempts):
            stage0_target = self.assignments[0].target
            stage0_client = self._get_worker_client(stage0_target)
            req = pb2.RunPromptRequest(
                session_id=self.session_id,
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=int(max_tokens),
                effective_ctx_size=int(self.effective_ctx_size),
                sampler=params.to_proto(),
                resume_generated_token_ids=list(gen_ids),
                resume_h_last=resume_h_last,
            )
            try:
                for chunk in stage0_client.run_prompt(req, timeout=RUN_PROMPT_TIMEOUT_SEC):
                    if chunk.error:
                        raise RuntimeError(f"Worker RunPrompt failed: {chunk.error}")
                    if not chunk.is_final:
                        if chunk.prompt_tokens > 0 and prompt_tokens_seen == 0:
                            prompt_tokens_seen = int(chunk.prompt_tokens)
                        if chunk.text_piece:
                            pieces.append(chunk.text_piece)
                        if chunk.token_id >= 0:
                            gen_ids.append(int(chunk.token_id))
                        if on_token is not None:
                            on_token(prompt_idx, int(chunk.token_id), chunk.text_piece)
                    else:
                        final_chunk = chunk
                break
            except Exception as exc:
                is_unavail = isinstance(exc, TransportError) and exc.is_unavailable
                if self.failover_policy == "off":
                    if (
                        attempt == 0
                        and is_unavail
                        and not pieces
                        and not gen_ids
                    ):
                        self._reset_worker_client(stage0_target)
                        continue
                    raise

                if attempt >= max_attempts - 1:
                    raise

                if prompt_tokens_seen == 0:
                    self._recover_and_restore_locked(
                        prompt_idx=prompt_idx,
                        step_id=0,
                        target_tokens=[],
                        build_h0_fn=None,
                    )
                    resume_h_last = b""
                else:
                    total_t = prompt_tokens_seen + len(gen_ids)
                    h_last, rec_tels, level = self._recover_and_restore_locked(
                        prompt_idx=prompt_idx,
                        step_id=len(gen_ids),
                        target_tokens=list(range(total_t)),
                        build_h0_fn=None,
                    )
                    resume_h_last = h_last if level in (1, 2) else b""
                    if rec_tels and not first_prefill_telemetry:
                        first_prefill_telemetry = rec_tels

        if final_chunk is None:
            raise RuntimeError("Worker RunPrompt stream ended without final summary chunk")

        prefill_tel = (
            [StageTelemetry.from_proto(t) for t in final_chunk.prefill_telemetry]
            if final_chunk.prefill_telemetry
            else first_prefill_telemetry
        )
        return PromptResult(
            prompt=prompt,
            response_text="".join(pieces),
            generated_token_ids=gen_ids,
            stop_reason=final_chunk.stop_reason,
            prompt_tokens=int(final_chunk.prompt_tokens) or prompt_tokens_seen,
            generated_tokens=len(gen_ids),
            prefill_ms=float(final_chunk.prefill_ms) or first_prefill_ms,
            decode_ms=float(final_chunk.decode_ms),
            prefill_telemetry=prefill_tel,
            last_decode_telemetry=[
                StageTelemetry.from_proto(t)
                for t in final_chunk.last_decode_telemetry
            ],
        )

    def run_batch(
        self,
        prompts: Sequence[str],
        system_prompt: str = "",
        max_tokens: int = 256,
        sampling: Optional[SamplingParams] = None,
        on_token: Optional[BatchTokenCallback] = None,
    ) -> List[PromptResult]:
        params = sampling or SamplingParams()
        with self._batch_lock:
            if not self.assignments:
                raise RuntimeError("No active pipeline assigned; call assign_pipeline() first")
            results: List[PromptResult] = []
            for idx, prompt in enumerate(prompts):
                results.append(
                    self._run_single_prompt_locked(
                        prompt_idx=idx,
                        prompt=prompt,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        params=params,
                        on_token=on_token,
                    )
                )
            return results

    def handle_get_cluster_status(self) -> pb2.ClusterStatusResponse:
        workers = self.registry.list_live_workers()
        stages = list(self.assignments)
        session_id = self.session_id
        effective_ctx = self.effective_ctx_size

        worker_msgs = [
            pb2.RegisteredWorkerInfo(
                worker_id=w.worker_id,
                endpoint=w.endpoint,
                hardware=w.hardware.to_proto(),
                available_models=w.available_models,
                active_session_id=w.active_session_id,
                vram_used_bytes=w.vram_used_bytes,
                peer_id=w.peer_id,
                peer_addrs=w.peer_addrs,
            )
            for w in sorted(workers, key=lambda rec: rec.worker_id)
        ]
        stage_msgs = [
            pb2.StageAssignmentMsg(
                worker_id=st.worker_id,
                endpoint=st.endpoint,
                stage_index=st.stage_index,
                layer_start=st.layer_start,
                layer_end=st.layer_end,
                next_peer_endpoint=st.next_peer_endpoint,
                is_tail=st.is_tail,
                enable_gateway=st.enable_gateway,
                actual_ctx_size=st.actual_ctx_size,
                n_resident_layers=st.n_resident_layers,
                n_streamed_layers=st.n_streamed_layers,
                active_backend=st.active_backend,
                peer_id=st.peer_id,
                peer_addrs=st.peer_addrs,
                next_peer_id=st.next_peer_id,
                next_peer_addrs=st.next_peer_addrs,
            )
            for st in stages
        ]
        return pb2.ClusterStatusResponse(
            ok=True,
            gateway_mode=self.gateway_mode,
            model_id=self.model_id,
            session_id=session_id,
            pipeline_ready=bool(stages),
            effective_ctx_size=effective_ctx,
            workers=worker_msgs,
            stages=stage_msgs,
            passive_storage=self.passive_config.to_proto(),
            failover_policy=self.failover_policy,
            failover_wait_sec=self.failover_wait_sec,
            transport_mode=self.transport,
            p2p_relay_addrs=self.p2p_relay_addrs,
        )

    def handle_submit_batch(
        self, request: pb2.SubmitBatchRequest, context: grpc.ServicerContext
    ):
        prompts = list(request.prompts)
        if not prompts:
            yield pb2.BatchStreamEvent(
                prompt_index=-1,
                token_id=-1,
                batch_done=True,
                error="At least one prompt is required",
            )
            return

        params = SamplingParams.from_proto(request.sampler if request.HasField("sampler") else None)
        max_tokens = int(request.max_tokens)

        with self._batch_lock:
            if not self.assignments:
                yield pb2.BatchStreamEvent(
                    prompt_index=-1,
                    token_id=-1,
                    batch_done=True,
                    error="Pipeline is not assigned yet",
                )
                return

            event_queue: queue.SimpleQueue[Tuple[str, Any]] = queue.SimpleQueue()

            def run_job() -> None:
                try:
                    for idx, prompt in enumerate(prompts):

                        def on_tok(p_idx: int, tid: int, piece: str) -> None:
                            event_queue.put(("token", (p_idx, prompt, tid, piece)))

                        res = self._run_single_prompt_locked(
                            prompt_idx=idx,
                            prompt=prompt,
                            system_prompt=request.system_prompt,
                            max_tokens=max_tokens,
                            params=params,
                            on_token=on_tok,
                        )
                        event_queue.put(("prompt_done", (idx, res)))
                    event_queue.put(("batch_done", None))
                except Exception as exc:
                    event_queue.put(("error", str(exc)))

            job_thread = threading.Thread(
                target=run_job,
                name=f"submit-batch-{self.session_id}",
                daemon=True,
            )
            job_thread.start()

            try:
                while True:
                    if not context.is_active():
                        break
                    try:
                        kind, payload = event_queue.get(timeout=0.5)
                    except queue.Empty:
                        if not job_thread.is_alive():
                            break
                        continue

                    if kind == "token":
                        p_idx, p_text, tid, piece = payload
                        yield pb2.BatchStreamEvent(
                            prompt_index=int(p_idx),
                            prompt=p_text,
                            token_id=int(tid),
                            text_piece=piece,
                        )
                    elif kind == "prompt_done":
                        p_idx, res = payload
                        yield pb2.BatchStreamEvent(
                            prompt_index=int(p_idx),
                            prompt=res.prompt,
                            token_id=-1,
                            prompt_done=True,
                            stop_reason=res.stop_reason,
                            prompt_tokens=res.prompt_tokens,
                            generated_tokens=res.generated_tokens,
                            prefill_ms=res.prefill_ms,
                            decode_ms=res.decode_ms,
                            prefill_telemetry=[t.to_proto() for t in res.prefill_telemetry],
                            last_decode_telemetry=[
                                t.to_proto() for t in res.last_decode_telemetry
                            ],
                        )
                    elif kind == "batch_done":
                        yield pb2.BatchStreamEvent(
                            prompt_index=-1,
                            token_id=-1,
                            batch_done=True,
                        )
                        break
                    elif kind == "error":
                        yield pb2.BatchStreamEvent(
                            prompt_index=-1,
                            token_id=-1,
                            batch_done=True,
                            error=str(payload),
                        )
                        break
            finally:
                job_thread.join()

    def unload_pipeline(self) -> None:
        with self._batch_lock:
            if self.assignments:
                req = pb2.UnloadStageRequest(session_id=self.session_id)
                for stage in self.assignments:
                    try:
                        self._get_worker_client(stage.target).unload_stage(
                            req, timeout=RESET_TIMEOUT_SEC
                        )
                    except Exception:
                        pass
            if self._gateway is not None:
                self._gateway.close()
                self._gateway = None
            self.assignments = []
            self.session_id = ""
            self.effective_ctx_size = 0

    def wait_for_termination(self) -> None:
        if self._server is not None:
            self._server.wait_for_termination()

    def stop(self, grace: float = 2.0) -> None:
        self._is_running = False
        try:
            self.unload_pipeline()
        except Exception:
            pass

        self._worker_transport.stop(grace=grace)

        if self._server is not None:
            stop_ev = self._server.stop(grace)
            stop_ev.wait(timeout=max(grace, 0.0) + 1.0)
            self._server = None
        logger.info("CentralServer stopped.")
