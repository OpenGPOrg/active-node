"""Active Compute Worker gRPC daemon hosting ActiveWorkerService."""

from __future__ import annotations

import gc
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Tuple

import grpc

from ..common.activation_wire import packet_to_proto, proto_to_packet
from ..common.config import (
    DEFAULT_HEARTBEAT_INTERVAL_SEC,
    DEFAULT_TRANSPORT,
    DEFAULT_WORKER_PORT,
    FLUSH_TIMEOUT_SEC,
    FORWARD_TIMEOUT_SEC,
    GRPC_CHANNEL_OPTIONS,
    HEARTBEAT_TIMEOUT_SEC,
    REGISTER_TIMEOUT_SEC,
    RESET_TIMEOUT_SEC,
    VALID_TRANSPORTS,
)
from ..common.gateway import Gateway
from ..common.models import HardwareInfo, ModelInfo, PeerTarget, SamplingParams, StageTelemetry
from ..common.native import load_opengp_native
from ..common.passive_store import (
    CheckpointCorruptError,
    CheckpointManager,
    CheckpointMissingError,
    PassiveStorageConfig,
    f16_bytes_to_f32_bytes,
    validate_raw_hidden_bytes,
)
from ..common.transport import (
    GrpcTlsConfig,
    GrpcWorkerServerTransport,
    P2PConfig,
    TransportError,
    WorkerClient,
    WorkerServerTransport,
    create_coordinator_channel,
)
from ..proto import active_mesh_pb2 as pb2
from ..proto import active_mesh_pb2_grpc as pb2_grpc
from .model_catalog import ModelCatalog

logger = logging.getLogger("ActiveWorkerServer")


def _resolve_device_preference(native: Any, device: str) -> Any:
    key = device.strip().lower()
    if key == "auto":
        return native.DevicePreference.AUTO
    if key == "gpu":
        return native.DevicePreference.GPU
    if key == "cpu":
        return native.DevicePreference.CPU
    raise ValueError(f"Invalid device '{device}'; expected 'auto', 'gpu', or 'cpu'")


def _resolve_kv_precision(native: Any, precision: str) -> Any:
    key = (precision or "f16").strip().lower()
    if key == "f16":
        return native.KVPrecision.F16
    if key == "f32":
        return native.KVPrecision.F32
    raise ValueError(f"Invalid kv_precision '{precision}'; expected 'f16' or 'f32'")


class ActiveWorkerServer:
    """Hosts ReasoningEngine (+ optional Gateway) and connects to the BOINC Central Server."""

    def __init__(
        self,
        worker_id: str,
        server_endpoint: str = "",
        host: str = "0.0.0.0",
        port: int = DEFAULT_WORKER_PORT,
        advertise_host: Optional[str] = None,
        models_dirs: Optional[Iterable[str | Path]] = None,
        model_paths: Optional[Iterable[str | Path]] = None,
        device: str = "auto",
        gpu_device_id: int = -1,
        n_threads: int = 0,
        vram_utilization: float = 0.80,
        max_workers: int = 16,
        transport: str = DEFAULT_TRANSPORT,
        tls_config: Optional[GrpcTlsConfig] = None,
        p2p_config: Optional[P2PConfig] = None,
        server_transport: Optional[WorkerServerTransport] = None,
    ) -> None:
        self.worker_id = worker_id
        self.server_endpoint = server_endpoint.strip()
        self.host = host
        self.port = int(port)
        self.device = device.strip().lower()
        self.gpu_device_id = int(gpu_device_id)
        self.n_threads = int(n_threads)
        self.vram_utilization = float(vram_utilization)
        self.max_workers = int(max_workers)
        self.transport = (transport or DEFAULT_TRANSPORT).strip().lower()
        if self.transport not in VALID_TRANSPORTS:
            raise ValueError(
                f"Unsupported transport '{transport}'; expected one of {VALID_TRANSPORTS}"
            )
        self.p2p_config = p2p_config
        self.tls_config = tls_config
        if self.tls_config is not None and self.tls_config.is_active():
            self.tls_config.build_channel_credentials()

        if advertise_host:
            self.advertise_host = advertise_host.strip()
        elif self.host in ("0.0.0.0", "::", ""):
            logger.warning(
                "Worker [%s] bound to '%s' without --advertise-host; advertising 127.0.0.1",
                self.worker_id,
                self.host,
            )
            self.advertise_host = "127.0.0.1"
        else:
            self.advertise_host = self.host

        self._native = load_opengp_native()
        self.catalog = ModelCatalog(models_dirs=models_dirs, model_paths=model_paths)
        if not self.catalog.available_models():
            logger.warning(
                "Worker [%s] found 0 GGUF models; pass --model <file.gguf> or --models-dir <dir>",
                self.worker_id,
            )
        self.hardware = self._probe_worker_hardware()

        self._state_lock = threading.RLock()
        self._prompt_lock = threading.Lock()
        self._session_id: str = ""
        self._model_id: str = ""
        self._layer_start: int = 0
        self._layer_end: int = 0
        self._is_tail: bool = False
        self._activation_dtype: str = "f32"
        self._vram_used_bytes: int = 0
        self._engine: Any = None
        self._gateway: Optional[Gateway] = None
        self._next_peer_endpoint: str = ""
        self._next_peer_id: str = ""
        self._next_peer_addrs: List[str] = []
        self._next_peer_target: PeerTarget = PeerTarget()
        self._next_client: Optional[WorkerClient] = None
        self._last_step_id: int = -1
        self._cached_tail_vec: bytes = b""
        self._cached_d_model: int = 0
        self._checkpoint_mgr: Optional[CheckpointManager] = None
        self._passive_config: PassiveStorageConfig = PassiveStorageConfig(enabled=False)

        if server_transport is not None:
            self._server_transport: WorkerServerTransport = server_transport
        elif self.transport == "p2p":
            from ..common.p2p_transport import P2PWorkerServerTransport

            cfg = p2p_config or P2PConfig(
                listen_host=self.host,
                listen_port=self.port,
                advertise_host=self.advertise_host,
                enable_relay_hop=False,
            )
            self._server_transport = P2PWorkerServerTransport(
                handler=self,
                config=cfg,
                worker_id=self.worker_id,
            )
        else:
            self._server_transport = GrpcWorkerServerTransport(
                handler=self,
                host=self.host,
                port=self.port,
                advertise_host=self.advertise_host,
                max_workers=self.max_workers,
            )
        self.advertise_endpoint: str = f"{self.advertise_host}:{self.port}"
        self._coord_channel: Optional[grpc.Channel] = None
        self._coord_stub: Optional[pb2_grpc.CoordinatorServiceStub] = None
        self._hb_interval: float = DEFAULT_HEARTBEAT_INTERVAL_SEC
        self._hb_thread: Optional[threading.Thread] = None
        self._registered: bool = False
        self._disconnected_logged: bool = False
        self._stop_event = threading.Event()
        self._is_running = False

    @property
    def peer_id(self) -> str:
        return self._server_transport.peer_id

    @property
    def peer_addrs(self) -> List[str]:
        return self._server_transport.peer_addrs

    def _create_peer_client(self, target: PeerTarget) -> WorkerClient:
        return self._server_transport.create_peer_client(target)

    def _probe_worker_hardware(self) -> HardwareInfo:
        if self.device == "cpu":
            raw = self._native.probe_hardware(-1, self.n_threads, False)
            threads = int(raw.cpu_threads)
            return HardwareInfo(
                backend_kind="CPU",
                device_name=f"CPU ({threads} threads)",
                is_gpu=False,
                is_igpu=False,
                free_vram_bytes=0,
                total_vram_bytes=0,
                free_ram_bytes=int(raw.free_ram_bytes),
                total_ram_bytes=int(raw.total_ram_bytes),
                cpu_threads=threads,
            )
        allow_slow_igpu = self.device == "gpu"
        raw = self._native.probe_hardware(self.gpu_device_id, self.n_threads, allow_slow_igpu)
        return HardwareInfo.from_native(raw)

    def _unload_locked(self) -> None:
        old_client = self._next_client
        self._next_client = None
        self._next_peer_endpoint = ""
        self._next_peer_id = ""
        self._next_peer_addrs = []
        self._next_peer_target = PeerTarget()
        if old_client is not None:
            old_client.close()

        if self._gateway is not None:
            self._gateway.close()
        self._gateway = None
        self._engine = None

        ckpt_mgr = self._checkpoint_mgr
        self._checkpoint_mgr = None
        if ckpt_mgr is not None:
            ckpt_mgr.close()
        self._passive_config = PassiveStorageConfig(enabled=False)

        self._session_id = ""
        self._model_id = ""
        self._layer_start = 0
        self._layer_end = 0
        self._is_tail = False
        self._activation_dtype = "f32"
        self._vram_used_bytes = 0
        self._last_step_id = -1
        self._cached_tail_vec = b""
        self._cached_d_model = 0
        gc.collect()

    def handle_inspect_model(self, request: pb2.InspectModelRequest) -> pb2.InspectModelResponse:
        path = self.catalog.resolve(request.model_id)
        if path is None:
            return pb2.InspectModelResponse(
                ok=False,
                error=f"Model '{request.model_id}' not found on worker '{self.worker_id}'",
                model_id=request.model_id,
            )
        try:
            insp = self._native.inspect_model(str(path))
            info = ModelInfo.from_native(request.model_id, insp)
            return info.to_inspect_proto(ok=True)
        except Exception as exc:
            return pb2.InspectModelResponse(
                ok=False,
                error=str(exc),
                model_id=request.model_id,
            )

    def handle_assign_stage(self, request: pb2.AssignStageRequest) -> pb2.AssignStageResponse:
        path = self.catalog.resolve(request.model_id)
        if path is None:
            return pb2.AssignStageResponse(
                ok=False,
                error=f"Model '{request.model_id}' not available on worker '{self.worker_id}'",
            )
        if request.next_peer_endpoint and request.next_peer_endpoint == self.advertise_endpoint:
            return pb2.AssignStageResponse(
                ok=False,
                error="next_peer_endpoint cannot match worker's own endpoint",
            )
        if request.next_peer_id and self.peer_id and request.next_peer_id == self.peer_id:
            return pb2.AssignStageResponse(
                ok=False,
                error="next_peer_id cannot match worker's own peer_id",
            )
        if request.layer_end < request.layer_start:
            return pb2.AssignStageResponse(
                ok=False,
                error=f"Invalid layer slice [{request.layer_start}, {request.layer_end})",
            )
        if request.layer_end == request.layer_start and not request.enable_gateway:
            return pb2.AssignStageResponse(
                ok=False,
                error="Empty layer slice without Gateway enabled",
            )

        wire_dtype = (request.activation_dtype or "f32").strip().lower()
        if wire_dtype not in ("f32", "f16"):
            return pb2.AssignStageResponse(
                ok=False,
                error=f"Unsupported activation_dtype '{request.activation_dtype}'",
            )

        try:
            passive_cfg = PassiveStorageConfig.from_proto(
                request.passive_storage if request.HasField("passive_storage") else None
            )
        except Exception as exc:
            return pb2.AssignStageResponse(
                ok=False,
                error=f"Invalid passive_storage config: {exc}",
            )

        next_client: Optional[WorkerClient] = None
        resp_msg: Optional[pb2.AssignStageResponse] = None
        with self._state_lock:
            self._unload_locked()
            try:
                engine = None
                actual_ctx = int(request.ctx_size) if request.ctx_size > 0 else 512
                n_resident = 0
                n_streamed = 0
                active_backend = self.hardware.device_name
                vram_used = 0
                kv_total = 0

                if request.layer_end > request.layer_start:
                    opts = self._native.ReasoningOptions()
                    opts.device = _resolve_device_preference(self._native, self.device)
                    opts.gpu_device_id = self.gpu_device_id
                    opts.n_threads = self.n_threads
                    opts.ctx_size = actual_ctx
                    opts.kv_precision = _resolve_kv_precision(self._native, request.kv_precision)
                    opts.vram_utilization = (
                        float(request.vram_utilization)
                        if request.vram_utilization > 0.0
                        else self.vram_utilization
                    )
                    opts.layers.start = int(request.layer_start)
                    opts.layers.end = int(request.layer_end)
                    opts.layers.apply_final_norm = 1 if request.is_tail else 0
                    opts.verbose = False

                    engine = self._native.ReasoningEngine()
                    if not engine.initialize(str(path), opts):
                        raise RuntimeError(
                            f"ReasoningEngine::initialize failed on '{self.worker_id}' "
                            f"for [{request.layer_start}..{request.layer_end})"
                        )

                    actual_ctx = int(engine.get_ctx_size())
                    n_resident = int(engine.get_n_resident_layers())
                    n_streamed = int(engine.get_n_streamed_layers())
                    active_backend = str(engine.get_backend_name())
                    vram_used = int(engine.get_vram_used_bytes())
                    kv_total = int(engine.get_kv_total_bytes())

                gateway = None
                if request.enable_gateway:
                    gateway = Gateway()
                    gateway.initialize(
                        model_path=str(path),
                        lm_head_device=(request.lm_head_device or "cpu"),
                        gpu_device_id=self.gpu_device_id,
                        n_threads=self.n_threads,
                    )

                ckpt_mgr = None
                if passive_cfg.enabled:
                    ckpt_mgr = CheckpointManager(
                        config=passive_cfg,
                        worker_id=self.worker_id,
                        session_id=request.session_id,
                        layer_end=int(request.layer_end),
                    )

                next_target = PeerTarget(
                    endpoint=request.next_peer_endpoint,
                    peer_id=request.next_peer_id,
                    peer_addrs=tuple(request.next_peer_addrs),
                )
                if not next_target.is_empty:
                    next_client = self._create_peer_client(next_target)

                self._session_id = request.session_id
                self._model_id = request.model_id
                self._layer_start = int(request.layer_start)
                self._layer_end = int(request.layer_end)
                self._is_tail = bool(request.is_tail)
                self._activation_dtype = wire_dtype
                self._vram_used_bytes = vram_used
                self._engine = engine
                self._gateway = gateway
                self._checkpoint_mgr = ckpt_mgr
                self._passive_config = passive_cfg
                self._next_peer_endpoint = next_target.endpoint
                self._next_peer_id = next_target.peer_id
                self._next_peer_addrs = list(next_target.peer_addrs)
                self._next_peer_target = next_target
                self._next_client = next_client
                self._last_step_id = -1
                self._cached_tail_vec = b""
                self._cached_d_model = 0

                logger.info(
                    "Worker [%s] assigned session=%s model=%s layers=[%d..%d) tail=%s "
                    "gateway=%s passive=%s ctx=%d backend=%s next=%s",
                    self.worker_id,
                    self._session_id,
                    self._model_id,
                    self._layer_start,
                    self._layer_end,
                    self._is_tail,
                    self._gateway is not None,
                    "ON" if self._passive_config.enabled else "OFF",
                    actual_ctx,
                    active_backend,
                    self._next_peer_endpoint or self._next_peer_id or "<none>",
                )

                resp_msg = pb2.AssignStageResponse(
                    ok=True,
                    actual_ctx_size=actual_ctx,
                    n_resident_layers=n_resident,
                    n_streamed_layers=n_streamed,
                    active_backend=active_backend,
                    vram_used_bytes=vram_used,
                    kv_total_bytes=kv_total,
                )
            except Exception as exc:
                logger.exception("Worker [%s] AssignStage failed", self.worker_id)
                self._unload_locked()
                return pb2.AssignStageResponse(ok=False, error=str(exc))

        if next_client is not None:
            next_client.prewarm()
        assert resp_msg is not None
        return resp_msg

    def _run_local_stage(
        self,
        in_pkt: Any,
        payload_in_bytes: int,
    ) -> Tuple[Any, float, bool, Optional[WorkerClient], str, int, int]:
        with self._state_lock:
            if self._engine is None:
                raise RuntimeError(f"Worker '{self.worker_id}' has no active ReasoningEngine")
            out_pkt, compute_ms = self._engine.forward_packet(in_pkt)
            return (
                out_pkt,
                float(compute_ms),
                self._is_tail,
                self._next_client,
                self._activation_dtype,
                self._layer_start,
                self._layer_end,
            )

    def _forward_downstream_with_reconnect(
        self,
        next_client: WorkerClient,
        next_msg: pb2.ActivationPacketMsg,
    ) -> Tuple[pb2.ForwardResult, float]:
        t0 = time.perf_counter()
        try:
            downstream = next_client.forward_activation(next_msg, timeout=FORWARD_TIMEOUT_SEC)
            return downstream, (time.perf_counter() - t0) * 1000.0
        except TransportError as exc:
            if not exc.is_unavailable:
                raise
            old_client: Optional[WorkerClient] = None
            with self._state_lock:
                if next_msg.session_id != self._session_id or self._next_peer_target.is_empty:
                    raise
                logger.info(
                    "Worker [%s] refreshing downstream client to %s after UNAVAILABLE",
                    self.worker_id,
                    self._next_peer_target.key,
                )
                old_client = self._next_client
                fresh_client = self._create_peer_client(self._next_peer_target)
                self._next_client = fresh_client

            if old_client is not None:
                old_client.close()
            t_retry = time.perf_counter()
            downstream = fresh_client.forward_activation(next_msg, timeout=FORWARD_TIMEOUT_SEC)
            return downstream, (time.perf_counter() - t_retry) * 1000.0

    def _record_stage_output_locked(
        self,
        out_pkt: Any,
        step_id: int,
        is_tail: bool,
        record_checkpoint: bool = True,
    ) -> bytes:
        self._last_step_id = int(step_id)
        self._cached_d_model = int(out_pkt.d_model)
        if is_tail:
            final_vec = out_pkt.last_token_bytes()
            self._cached_tail_vec = final_vec
            return final_vec
        if record_checkpoint and self._checkpoint_mgr is not None:
            try:
                self._checkpoint_mgr.record_packet(out_pkt)
            except Exception as exc:
                logger.warning(
                    "Worker [%s] passive checkpoint record failed: %s",
                    self.worker_id,
                    exc,
                )
        return b""

    def handle_forward_activation(self, request: pb2.ActivationPacketMsg) -> pb2.ForwardResult:
        try:
            in_pkt = proto_to_packet(self._native, request)
            payload_in_bytes = len(request.hidden_states)

            with self._state_lock:
                if request.session_id != self._session_id:
                    return pb2.ForwardResult(
                        ok=False,
                        error=(
                            f"Session mismatch on worker '{self.worker_id}': "
                            f"expected '{self._session_id}', got '{request.session_id}'"
                        ),
                    )
                if self._engine is None:
                    return pb2.ForwardResult(
                        ok=False,
                        error=f"Worker '{self.worker_id}' has no ReasoningEngine loaded",
                    )
                out_pkt, compute_ms = self._engine.forward_packet(in_pkt)
                is_tail = self._is_tail
                next_client = self._next_client
                wire_dtype = self._activation_dtype
                layer_start = self._layer_start
                layer_end = self._layer_end
                final_vec = self._record_stage_output_locked(
                    out_pkt=out_pkt,
                    step_id=int(request.step_id),
                    is_tail=is_tail,
                    record_checkpoint=(not is_tail),
                )

            if is_tail:
                tel = StageTelemetry(
                    worker_id=self.worker_id,
                    layer_start=layer_start,
                    layer_end=layer_end,
                    compute_ms=float(compute_ms),
                    forward_rpc_ms=0.0,
                    payload_in_bytes=payload_in_bytes,
                    payload_out_bytes=len(final_vec),
                )
                return pb2.ForwardResult(
                    ok=True,
                    final_hidden_vec=final_vec,
                    d_model=int(out_pkt.d_model),
                    stage_telemetry=[tel.to_proto()],
                )

            if next_client is None:
                return pb2.ForwardResult(
                    ok=False,
                    error=f"Worker '{self.worker_id}' is non-tail without next_peer_endpoint",
                )

            next_msg = packet_to_proto(
                out_pkt,
                session_id=request.session_id,
                step_id=int(request.step_id),
                dtype=wire_dtype,
            )
            downstream, rpc_ms = self._forward_downstream_with_reconnect(next_client, next_msg)
            if not downstream.ok:
                return pb2.ForwardResult(ok=False, error=downstream.error)

            tel = StageTelemetry(
                worker_id=self.worker_id,
                layer_start=layer_start,
                layer_end=layer_end,
                compute_ms=float(compute_ms),
                forward_rpc_ms=rpc_ms,
                payload_in_bytes=payload_in_bytes,
                payload_out_bytes=len(next_msg.hidden_states),
            )
            return pb2.ForwardResult(
                ok=True,
                final_hidden_vec=downstream.final_hidden_vec,
                d_model=int(downstream.d_model),
                stage_telemetry=[tel.to_proto(), *downstream.stage_telemetry],
            )
        except Exception as exc:
            logger.exception("Worker [%s] ForwardActivation failed", self.worker_id)
            return pb2.ForwardResult(ok=False, error=str(exc))

    def handle_reset_session(self, request: pb2.ResetSessionRequest) -> pb2.SimpleStatus:
        try:
            with self._state_lock:
                if request.session_id and request.session_id != self._session_id:
                    return pb2.SimpleStatus(
                        ok=False,
                        error=(
                            f"ResetSession mismatch on '{self.worker_id}': "
                            f"expected '{self._session_id}', got '{request.session_id}'"
                        ),
                    )
                if self._engine is not None:
                    self._engine.reset_kv_cache()
                if self._gateway is not None:
                    self._gateway.reset()
                if self._checkpoint_mgr is not None:
                    self._checkpoint_mgr.reset()
                self._last_step_id = -1
                self._cached_tail_vec = b""
                self._cached_d_model = 0
                next_client = self._next_client

            if request.propagate_downstream and next_client is not None:
                downstream = next_client.reset_session(request, timeout=RESET_TIMEOUT_SEC)
                if not downstream.ok:
                    return downstream
            return pb2.SimpleStatus(ok=True)
        except Exception as exc:
            return pb2.SimpleStatus(ok=False, error=str(exc))

    def handle_unload_stage(self, request: pb2.UnloadStageRequest) -> pb2.SimpleStatus:
        with self._state_lock:
            if not request.session_id or not self._session_id or request.session_id == self._session_id:
                self._unload_locked()
        return pb2.SimpleStatus(ok=True)

    def handle_get_stage_state(self, request: pb2.StageStateRequest) -> pb2.StageStateResponse:
        with self._state_lock:
            n_past = int(self._engine.get_kv_n_past()) if self._engine is not None else 0
            ckpt_mgr = self._checkpoint_mgr
            committed, unflushed = ckpt_mgr.get_status() if ckpt_mgr is not None else ([], 0)
            return pb2.StageStateResponse(
                ok=True,
                session_id=self._session_id,
                layer_start=self._layer_start,
                layer_end=self._layer_end,
                is_tail=self._is_tail,
                n_past=n_past,
                last_step_id=self._last_step_id,
                cached_tail_vec=self._cached_tail_vec,
                d_model=self._cached_d_model,
                passive_enabled=bool(self._passive_config.enabled),
                committed_checkpoints=committed,
                unflushed_tokens=unflushed,
            )

    def handle_flush_checkpoint(
        self, request: pb2.FlushCheckpointRequest
    ) -> pb2.FlushCheckpointResponse:
        with self._state_lock:
            if request.session_id != self._session_id:
                return pb2.FlushCheckpointResponse(
                    ok=False,
                    error=(
                        f"FlushCheckpoint session mismatch on '{self.worker_id}': "
                        f"expected '{self._session_id}', got '{request.session_id}'"
                    ),
                )
            ckpt_mgr = self._checkpoint_mgr
            n_past = int(self._engine.get_kv_n_past()) if self._engine is not None else 0
            layer_end = self._layer_end
            d_model = self._cached_d_model

        if ckpt_mgr is None:
            return pb2.FlushCheckpointResponse(
                ok=False,
                error=f"Passive checkpointing not enabled on worker '{self.worker_id}'",
                n_past=n_past,
                layer_end=layer_end,
                d_model=d_model,
            )

        res = ckpt_mgr.flush(timeout_sec=FLUSH_TIMEOUT_SEC)
        return pb2.FlushCheckpointResponse(
            ok=res.ok,
            error=res.error,
            checkpoint_ids=res.checkpoint_ids,
            passive_covered_tokens=res.passive_covered_tokens,
            n_past=n_past,
            layer_end=layer_end,
            d_model=d_model,
            complete_on_passive=res.complete_on_passive,
            tail_hidden_states=res.tail_bytes,
            tail_dtype=res.tail_dtype,
            tail_pos_ids=res.tail_pos_ids,
        )

    def handle_restore_stage(self, request: pb2.RestoreStageRequest) -> pb2.RestoreStageResponse:
        with self._state_lock:
            if request.session_id != self._session_id:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="ENGINE_ERROR",
                    error=(
                        f"RestoreStage session mismatch on '{self.worker_id}': "
                        f"expected '{self._session_id}', got '{request.session_id}'"
                    ),
                )
            if self._engine is None:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="ENGINE_ERROR",
                    error=f"Worker '{self.worker_id}' has no ReasoningEngine loaded",
                )
            if int(request.expected_layer_start) != self._layer_start:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="ENGINE_ERROR",
                    error=(
                        f"RestoreStage expected_layer_start mismatch on '{self.worker_id}': "
                        f"expected {request.expected_layer_start}, got {self._layer_start}"
                    ),
                )
            ckpt_mgr = self._checkpoint_mgr
            session_id = self._session_id
            layer_start = self._layer_start

        expected_n = int(request.expected_n_tokens)
        expected_d = int(request.expected_d_model)
        if expected_n <= 0 or expected_d <= 0:
            return pb2.RestoreStageResponse(
                ok=False,
                error_code="CHECKPOINT_CORRUPT",
                error=f"Invalid restore shape expected_n_tokens={expected_n}, expected_d_model={expected_d}",
            )

        tail_pos_ids = [int(p) for p in request.raw_pos_ids]
        has_raw = len(request.raw_hidden_states) > 0 or len(tail_pos_ids) > 0
        raw_toks = len(tail_pos_ids)
        if has_raw and raw_toks == 0:
            return pb2.RestoreStageResponse(
                ok=False,
                error_code="CHECKPOINT_CORRUPT",
                error="raw_hidden_states provided without raw_pos_ids",
            )
        expected_passive_tokens = expected_n - raw_toks
        if expected_passive_tokens < 0:
            return pb2.RestoreStageResponse(
                ok=False,
                error_code="CHECKPOINT_CORRUPT",
                error=f"raw_pos_ids length ({raw_toks}) exceeds expected_n_tokens ({expected_n})",
            )

        part_a_bytes = b""
        part_a_dtype = "f32"
        if expected_passive_tokens > 0:
            if not request.checkpoint_ids:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="CHECKPOINT_MISSING",
                    error="No checkpoint_ids provided for prefix tokens",
                )
            if ckpt_mgr is None:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="CHECKPOINT_MISSING",
                    error=f"Passive checkpointing not enabled on worker '{self.worker_id}'",
                )
            try:
                part_a_bytes, part_a_dtype, _ = ckpt_mgr.restore_segments(
                    checkpoint_ids=list(request.checkpoint_ids),
                    expected_session_id=session_id,
                    expected_layer_index=layer_start,
                    expected_d_model=expected_d,
                    expected_n_tokens=expected_passive_tokens,
                    native=self._native,
                )
            except CheckpointMissingError as exc:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="CHECKPOINT_MISSING",
                    error=str(exc),
                )
            except CheckpointCorruptError as exc:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="CHECKPOINT_CORRUPT",
                    error=str(exc),
                )
            except Exception as exc:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="CHECKPOINT_MISSING",
                    error=str(exc),
                )

        part_b_bytes = b""
        raw_dtype = (request.raw_dtype or "f32").strip().lower()
        if has_raw:
            expected_tail_pos = list(range(expected_passive_tokens, expected_n))
            if tail_pos_ids != expected_tail_pos:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="CHECKPOINT_CORRUPT",
                    error=(
                        f"raw_pos_ids mismatch: expected {expected_tail_pos}, got {tail_pos_ids}"
                    ),
                )
            try:
                validate_raw_hidden_bytes(
                    raw_bytes=bytes(request.raw_hidden_states),
                    dtype=raw_dtype,
                    n_tokens=raw_toks,
                    d_model=expected_d,
                    native=self._native,
                    label="RestoreStage.raw_hidden_states",
                )
            except CheckpointCorruptError as exc:
                return pb2.RestoreStageResponse(
                    ok=False,
                    error_code="CHECKPOINT_CORRUPT",
                    error=str(exc),
                )
            part_b_bytes = bytes(request.raw_hidden_states)

        if expected_passive_tokens > 0 and has_raw:
            if part_a_dtype == raw_dtype:
                combined_bytes = part_a_bytes + part_b_bytes
                combined_dtype = part_a_dtype
            else:
                part_a_f32 = (
                    part_a_bytes
                    if part_a_dtype == "f32"
                    else f16_bytes_to_f32_bytes(
                        self._native, part_a_bytes, expected_passive_tokens, expected_d
                    )
                )
                part_b_f32 = (
                    part_b_bytes
                    if raw_dtype == "f32"
                    else f16_bytes_to_f32_bytes(
                        self._native, part_b_bytes, raw_toks, expected_d
                    )
                )
                combined_bytes = part_a_f32 + part_b_f32
                combined_dtype = "f32"
        elif expected_passive_tokens > 0:
            combined_bytes = part_a_bytes
            combined_dtype = part_a_dtype
        else:
            combined_bytes = part_b_bytes
            combined_dtype = raw_dtype

        try:
            in_pkt = self._native.ActivationPacket.from_bytes(
                data=combined_bytes,
                pos_ids=list(range(expected_n)),
                n_tokens=expected_n,
                d_model=expected_d,
                next_layer=layer_start,
                final_norm_applied=False,
                is_f16=(combined_dtype == "f16"),
            )
            payload_in_bytes = len(combined_bytes)

            with self._state_lock:
                if request.session_id != self._session_id:
                    return pb2.RestoreStageResponse(
                        ok=False,
                        error_code="ENGINE_ERROR",
                        error="Session changed during RestoreStage",
                    )
                if self._engine is None:
                    return pb2.RestoreStageResponse(
                        ok=False,
                        error_code="ENGINE_ERROR",
                        error=f"Worker '{self.worker_id}' lost ReasoningEngine during RestoreStage",
                    )
                self._engine.reset_kv_cache()
                out_pkt, compute_ms = self._engine.forward_packet(in_pkt)
                n_past = int(self._engine.get_kv_n_past())
                is_tail = self._is_tail
                next_client = self._next_client
                wire_dtype = self._activation_dtype
                l_start = self._layer_start
                l_end = self._layer_end

                last_row = out_pkt.last_token_bytes()
                if is_tail:
                    self._record_stage_output_locked(
                        out_pkt=out_pkt,
                        step_id=int(request.step_id),
                        is_tail=True,
                        record_checkpoint=False,
                    )
                else:
                    if self._checkpoint_mgr is not None:
                        self._checkpoint_mgr.reset()
                    self._record_stage_output_locked(
                        out_pkt=out_pkt,
                        step_id=int(request.step_id),
                        is_tail=False,
                        record_checkpoint=True,
                    )

            if is_tail:
                tel = StageTelemetry(
                    worker_id=self.worker_id,
                    layer_start=l_start,
                    layer_end=l_end,
                    compute_ms=float(compute_ms),
                    forward_rpc_ms=0.0,
                    payload_in_bytes=payload_in_bytes,
                    payload_out_bytes=len(last_row),
                )
                return pb2.RestoreStageResponse(
                    ok=True,
                    n_past=n_past,
                    last_output_row=last_row,
                    d_model=int(out_pkt.d_model),
                    final_hidden_vec=last_row,
                    stage_telemetry=[tel.to_proto()],
                )

            if request.propagate_downstream:
                if next_client is None:
                    return pb2.RestoreStageResponse(
                        ok=False,
                        error_code="ENGINE_ERROR",
                        error=f"Worker '{self.worker_id}' missing next_peer_endpoint for propagate_downstream",
                    )
                next_msg = packet_to_proto(
                    out_pkt,
                    session_id=request.session_id,
                    step_id=int(request.step_id),
                    dtype=wire_dtype,
                )
                downstream, rpc_ms = self._forward_downstream_with_reconnect(next_client, next_msg)
                if not downstream.ok:
                    return pb2.RestoreStageResponse(
                        ok=False,
                        error_code="ENGINE_ERROR",
                        error=downstream.error,
                    )
                tel = StageTelemetry(
                    worker_id=self.worker_id,
                    layer_start=l_start,
                    layer_end=l_end,
                    compute_ms=float(compute_ms),
                    forward_rpc_ms=rpc_ms,
                    payload_in_bytes=payload_in_bytes,
                    payload_out_bytes=len(next_msg.hidden_states),
                )
                return pb2.RestoreStageResponse(
                    ok=True,
                    n_past=n_past,
                    last_output_row=last_row,
                    d_model=int(downstream.d_model),
                    final_hidden_vec=downstream.final_hidden_vec,
                    stage_telemetry=[tel.to_proto(), *downstream.stage_telemetry],
                )

            tel = StageTelemetry(
                worker_id=self.worker_id,
                layer_start=l_start,
                layer_end=l_end,
                compute_ms=float(compute_ms),
                forward_rpc_ms=0.0,
                payload_in_bytes=payload_in_bytes,
                payload_out_bytes=len(last_row),
            )
            return pb2.RestoreStageResponse(
                ok=True,
                n_past=n_past,
                last_output_row=last_row,
                d_model=int(out_pkt.d_model),
                stage_telemetry=[tel.to_proto()],
            )
        except Exception as exc:
            logger.exception("Worker [%s] RestoreStage failed", self.worker_id)
            return pb2.RestoreStageResponse(
                ok=False,
                error_code="ENGINE_ERROR",
                error=str(exc),
            )

    def handle_update_next_peer(self, request: pb2.UpdateNextPeerRequest) -> pb2.SimpleStatus:
        next_target = PeerTarget(
            endpoint=request.next_peer_endpoint,
            peer_id=request.next_peer_id,
            peer_addrs=tuple(request.next_peer_addrs),
        )
        old_client: Optional[WorkerClient] = None
        new_client: Optional[WorkerClient] = None
        with self._state_lock:
            if request.session_id != self._session_id:
                return pb2.SimpleStatus(
                    ok=False,
                    error=(
                        f"UpdateNextPeer session mismatch on '{self.worker_id}': "
                        f"expected '{self._session_id}', got '{request.session_id}'"
                    ),
                )
            if bool(request.is_tail) != self._is_tail:
                return pb2.SimpleStatus(
                    ok=False,
                    error="Cannot toggle is_tail via UpdateNextPeer; use AssignStage",
                )
            if request.next_peer_endpoint and request.next_peer_endpoint == self.advertise_endpoint:
                return pb2.SimpleStatus(
                    ok=False,
                    error="next_peer_endpoint cannot match worker's own endpoint",
                )
            if request.next_peer_id and self.peer_id and request.next_peer_id == self.peer_id:
                return pb2.SimpleStatus(
                    ok=False,
                    error="next_peer_id cannot match worker's own peer_id",
                )

            old_client = self._next_client
            if not next_target.is_empty:
                new_client = self._create_peer_client(next_target)
            self._next_client = new_client
            self._next_peer_endpoint = next_target.endpoint
            self._next_peer_id = next_target.peer_id
            self._next_peer_addrs = list(next_target.peer_addrs)
            self._next_peer_target = next_target

            logger.info(
                "Worker [%s] updated next_peer=%s for session=%s",
                self.worker_id,
                next_target.key or "<none>",
                self._session_id,
            )

        if old_client is not None:
            old_client.close()
        if new_client is not None:
            new_client.prewarm()
        return pb2.SimpleStatus(ok=True)

    def handle_run_prompt(
        self,
        request: pb2.RunPromptRequest,
        is_active: Optional[Callable[[], bool]] = None,
    ):
        with self._prompt_lock:
            with self._state_lock:
                if request.session_id != self._session_id:
                    yield pb2.PromptStreamChunk(
                        token_id=-1,
                        is_final=True,
                        error=(
                            f"RunPrompt session mismatch on '{self.worker_id}': "
                            f"expected '{self._session_id}', got '{request.session_id}'"
                        ),
                    )
                    return
                if self._gateway is None:
                    yield pb2.PromptStreamChunk(
                        token_id=-1,
                        is_final=True,
                        error=f"Gateway is not active on worker '{self.worker_id}'",
                    )
                    return
                gateway = self._gateway

            def forward_fn(pkt: Any, step_id: int) -> Tuple[bytes, List[StageTelemetry]]:
                payload_in = len(pkt.hidden_states_bytes)
                with self._state_lock:
                    if request.session_id != self._session_id:
                        raise RuntimeError("Session changed during RunPrompt")
                    has_engine = self._engine is not None
                    is_tail = self._is_tail
                    next_client = self._next_client
                    wire_dtype = self._activation_dtype
                    layer_start = self._layer_start
                    layer_end = self._layer_end
                    if has_engine:
                        out_pkt, compute_ms = self._engine.forward_packet(pkt)
                        rec_final = self._record_stage_output_locked(
                            out_pkt=out_pkt,
                            step_id=step_id,
                            is_tail=is_tail,
                            record_checkpoint=(not is_tail),
                        )
                    else:
                        out_pkt, compute_ms = pkt, 0.0
                        rec_final = out_pkt.last_token_bytes() if is_tail else b""

                if is_tail:
                    final_vec = rec_final
                    tels: List[StageTelemetry] = []
                    if has_engine:
                        tels.append(
                            StageTelemetry(
                                worker_id=self.worker_id,
                                layer_start=layer_start,
                                layer_end=layer_end,
                                compute_ms=float(compute_ms),
                                forward_rpc_ms=0.0,
                                payload_in_bytes=payload_in,
                                payload_out_bytes=len(final_vec),
                            )
                        )
                    return final_vec, tels

                if next_client is None:
                    raise RuntimeError(
                        f"Gateway worker '{self.worker_id}' missing downstream peer endpoint"
                    )

                next_msg = packet_to_proto(
                    out_pkt,
                    session_id=request.session_id,
                    step_id=step_id,
                    dtype=wire_dtype,
                )
                downstream, rpc_ms = self._forward_downstream_with_reconnect(next_client, next_msg)
                if not downstream.ok:
                    raise RuntimeError(downstream.error)

                tels = []
                if has_engine:
                    tels.append(
                        StageTelemetry(
                            worker_id=self.worker_id,
                            layer_start=layer_start,
                            layer_end=layer_end,
                            compute_ms=float(compute_ms),
                            forward_rpc_ms=rpc_ms,
                            payload_in_bytes=payload_in,
                            payload_out_bytes=len(next_msg.hidden_states),
                        )
                    )
                tels.extend(StageTelemetry.from_proto(m) for m in downstream.stage_telemetry)
                return bytes(downstream.final_hidden_vec), tels

            stream_queue: queue.SimpleQueue[Tuple[str, Any]] = queue.SimpleQueue()
            sampling = SamplingParams.from_proto(request.sampler if request.HasField("sampler") else None)
            prompt_tok_count = [0]

            def on_prompt_tokens(n_toks: int) -> None:
                prompt_tok_count[0] = int(n_toks)

            def on_token(token_id: int, piece: str) -> None:
                stream_queue.put(("token", (token_id, piece, prompt_tok_count[0])))

            resumed_ids = [int(t) for t in request.resume_generated_token_ids]
            resume_h_last = bytes(request.resume_h_last) if request.resume_h_last else None

            def run_job() -> None:
                try:
                    res = gateway.run_prompt(
                        prompt=request.prompt,
                        system_prompt=request.system_prompt,
                        max_tokens=int(request.max_tokens),
                        effective_ctx_size=int(request.effective_ctx_size),
                        sampling=sampling,
                        forward_fn=forward_fn,
                        on_token=on_token,
                        resume_generated_token_ids=resumed_ids or None,
                        resume_h_last=resume_h_last,
                        on_prompt_tokens=on_prompt_tokens,
                    )
                    stream_queue.put(("done", res))
                except Exception as exc:
                    stream_queue.put(("error", str(exc)))

            worker_thread = threading.Thread(
                target=run_job,
                name=f"run-prompt-{self.worker_id}",
                daemon=True,
            )
            worker_thread.start()

            while True:
                if is_active is not None and not is_active():
                    break
                try:
                    kind, payload = stream_queue.get(timeout=0.5)
                except queue.Empty:
                    if not worker_thread.is_alive():
                        break
                    continue

                if kind == "token":
                    tid, piece, p_toks = payload
                    yield pb2.PromptStreamChunk(
                        token_id=int(tid),
                        text_piece=piece,
                        is_final=False,
                        prompt_tokens=int(p_toks),
                    )
                elif kind == "done":
                    res = payload
                    yield pb2.PromptStreamChunk(
                        token_id=-1,
                        text_piece="",
                        is_final=True,
                        stop_reason=res.stop_reason,
                        prompt_tokens=res.prompt_tokens,
                        generated_tokens=res.generated_tokens,
                        prefill_ms=res.prefill_ms,
                        decode_ms=res.decode_ms,
                        prefill_telemetry=[t.to_proto() for t in res.prefill_telemetry],
                        last_decode_telemetry=[t.to_proto() for t in res.last_decode_telemetry],
                    )
                    break
                elif kind == "error":
                    yield pb2.PromptStreamChunk(
                        token_id=-1,
                        is_final=True,
                        error=str(payload),
                    )
                    break

            worker_thread.join(timeout=2.0)

    def _ensure_coord_stub(self) -> None:
        if self._coord_stub is None and self.server_endpoint:
            self._coord_channel = create_coordinator_channel(
                self.server_endpoint,
                tls_config=self.tls_config,
                options=GRPC_CHANNEL_OPTIONS,
            )
            self._coord_stub = pb2_grpc.CoordinatorServiceStub(self._coord_channel)

    def _reset_coord_stub(self) -> None:
        if self._coord_channel is not None:
            try:
                self._coord_channel.close()
            except Exception:
                pass
        self._coord_channel = None
        self._coord_stub = None

    def _try_register_once(self) -> Tuple[bool, str]:
        self._ensure_coord_stub()
        if self._coord_stub is None:
            return False, "no server_endpoint configured"

        try:
            if self.transport == "p2p":
                status = self._coord_stub.GetClusterStatus(
                    pb2.ClusterStatusRequest(), timeout=REGISTER_TIMEOUT_SEC
                )
                if status.transport_mode and status.transport_mode != self.transport:
                    return (
                        False,
                        f"Transport mismatch: worker='{self.transport}' vs server='{status.transport_mode}'",
                    )
                if status.p2p_relay_addrs:
                    self._server_transport.ensure_relays(
                        list(status.p2p_relay_addrs),
                        timeout=REGISTER_TIMEOUT_SEC,
                    )
                    self.advertise_endpoint = self._server_transport.advertise_endpoint

            req = pb2.RegisterWorkerRequest(
                worker_id=self.worker_id,
                endpoint=self.advertise_endpoint,
                hardware=self.hardware.to_proto(),
                available_models=self.catalog.available_models(),
                peer_id=self.peer_id,
                peer_addrs=self.peer_addrs,
            )
            resp = self._coord_stub.RegisterWorker(req, timeout=REGISTER_TIMEOUT_SEC)
            if resp.ok:
                if resp.transport_mode and resp.transport_mode != self.transport:
                    return (
                        False,
                        f"Transport mismatch: worker='{self.transport}' vs server='{resp.transport_mode}'",
                    )
                if resp.heartbeat_interval_sec > 0.0:
                    self._hb_interval = float(resp.heartbeat_interval_sec)
                self._registered = True
                self._disconnected_logged = False
                logger.info(
                    "Worker [%s] registered with server %s (endpoint=%s, transport=%s, models=%s)",
                    self.worker_id,
                    self.server_endpoint,
                    self.advertise_endpoint,
                    self.transport,
                    self.catalog.available_models(),
                )
                return True, ""
            return False, resp.error or "registration rejected"
        except Exception as exc:
            self._reset_coord_stub()
            return False, str(exc)

    def _register_with_coordinator(self, timeout_sec: float = 15.0) -> None:
        if not self.server_endpoint:
            return
        self._ensure_coord_stub()

        deadline = time.monotonic() + timeout_sec
        last_err = ""
        while not self._stop_event.is_set():
            ok, err = self._try_register_once()
            if ok:
                return
            last_err = err

            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Worker [{self.worker_id}] failed to register with server "
                    f"{self.server_endpoint}: {last_err}"
                )
            self._stop_event.wait(0.25)

    def _heartbeat_loop(self) -> None:
        while True:
            wait_sec = min(self._hb_interval, 1.0) if not self._registered else self._hb_interval
            if self._stop_event.wait(wait_sec):
                break
            if not self.server_endpoint:
                continue
            if not self._registered:
                self._try_register_once()
                continue
            self._ensure_coord_stub()
            if self._coord_stub is None:
                continue
            try:
                req = pb2.HeartbeatRequest(
                    worker_id=self.worker_id,
                    active_session_id=self._session_id,
                    vram_used_bytes=self._vram_used_bytes,
                    peer_addrs=self.peer_addrs,
                )
                resp = self._coord_stub.Heartbeat(req, timeout=HEARTBEAT_TIMEOUT_SEC)
                if not resp.ok:
                    logger.info(
                        "Central server does not recognize worker [%s] (%s) — re-registering...",
                        self.worker_id,
                        resp.error,
                    )
                    self._registered = False
                    self._try_register_once()
            except Exception as exc:
                self._registered = False
                self._reset_coord_stub()
                if not self._disconnected_logged:
                    logger.warning(
                        "Lost connection to central server %s (%s) — will auto-re-register when available",
                        self.server_endpoint,
                        exc,
                    )
                    self._disconnected_logged = True

    def start(
        self,
        register: bool = True,
        register_timeout: float = 15.0,
        wait_for_registration: bool = True,
    ) -> None:
        if self._is_running:
            return

        self._stop_event.clear()
        self._registered = False
        self._disconnected_logged = False
        self._server_transport.start()
        self.port = self._server_transport.bound_port
        self.advertise_endpoint = self._server_transport.advertise_endpoint
        self._is_running = True

        logger.info(
            "ActiveWorkerServer [%s] listening (%s, advertise=%s, peer_id=%s, backend=%s)",
            self.worker_id,
            self._server_transport.transport_name,
            self.advertise_endpoint,
            self.peer_id or "<none>",
            self.hardware.device_name,
        )

        if register and self.server_endpoint:
            self._ensure_coord_stub()
            if wait_for_registration:
                self._register_with_coordinator(timeout_sec=register_timeout)
            else:
                ok, err = self._try_register_once()
                if not ok:
                    logger.info(
                        "Central server %s not reachable yet (%s) — will auto-register in background",
                        self.server_endpoint,
                        err,
                    )
            self._hb_thread = threading.Thread(
                target=self._heartbeat_loop,
                name=f"worker-hb-{self.worker_id}",
                daemon=True,
            )
            self._hb_thread.start()

    def stop(self, grace: float = 2.0) -> None:
        if not self._is_running:
            return
        self._is_running = False
        self._registered = False
        self._disconnected_logged = False
        self._stop_event.set()

        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=2.0)
        self._hb_thread = None

        with self._state_lock:
            self._unload_locked()

        self._reset_coord_stub()
        self._server_transport.stop(grace=grace)
        logger.info("ActiveWorkerServer [%s] stopped.", self.worker_id)

    def wait_for_termination(self) -> None:
        if self._is_running:
            self._server_transport.wait_for_termination()
