"""Active Compute Worker gRPC daemon hosting ActiveWorkerService."""

from __future__ import annotations

import gc
import logging
import queue
import threading
import time
from concurrent import futures
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

import grpc

from ..common.activation_wire import packet_to_proto, proto_to_packet
from ..common.config import (
    ASSIGN_TIMEOUT_SEC,
    DEFAULT_HEARTBEAT_INTERVAL_SEC,
    DEFAULT_WORKER_PORT,
    FORWARD_TIMEOUT_SEC,
    GRPC_CHANNEL_OPTIONS,
    GRPC_SERVER_OPTIONS,
    HEARTBEAT_TIMEOUT_SEC,
    REGISTER_TIMEOUT_SEC,
    RESET_TIMEOUT_SEC,
)
from ..common.gateway import Gateway
from ..common.models import HardwareInfo, ModelInfo, SamplingParams, StageTelemetry
from ..common.native import load_opengp_native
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


class _ActiveWorkerServicer(pb2_grpc.ActiveWorkerServiceServicer):
    """gRPC service implementation delegating to ActiveWorkerServer."""

    def __init__(self, owner: "ActiveWorkerServer") -> None:
        self._owner = owner

    def InspectModel(
        self, request: pb2.InspectModelRequest, context: grpc.ServicerContext
    ) -> pb2.InspectModelResponse:
        return self._owner.handle_inspect_model(request)

    def AssignStage(
        self, request: pb2.AssignStageRequest, context: grpc.ServicerContext
    ) -> pb2.AssignStageResponse:
        return self._owner.handle_assign_stage(request)

    def ForwardActivation(
        self, request: pb2.ActivationPacketMsg, context: grpc.ServicerContext
    ) -> pb2.ForwardResult:
        return self._owner.handle_forward_activation(request)

    def ResetSession(
        self, request: pb2.ResetSessionRequest, context: grpc.ServicerContext
    ) -> pb2.SimpleStatus:
        return self._owner.handle_reset_session(request)

    def UnloadStage(
        self, request: pb2.UnloadStageRequest, context: grpc.ServicerContext
    ) -> pb2.SimpleStatus:
        return self._owner.handle_unload_stage(request)

    def RunPrompt(self, request: pb2.RunPromptRequest, context: grpc.ServicerContext):
        yield from self._owner.handle_run_prompt(request, context)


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
        self._next_channel: Optional[grpc.Channel] = None
        self._next_stub: Optional[pb2_grpc.ActiveWorkerServiceStub] = None

        self._server: Optional[grpc.Server] = None
        self.advertise_endpoint: str = f"{self.advertise_host}:{self.port}"
        self._coord_channel: Optional[grpc.Channel] = None
        self._coord_stub: Optional[pb2_grpc.CoordinatorServiceStub] = None
        self._hb_interval: float = DEFAULT_HEARTBEAT_INTERVAL_SEC
        self._hb_thread: Optional[threading.Thread] = None
        self._registered: bool = False
        self._disconnected_logged: bool = False
        self._stop_event = threading.Event()
        self._is_running = False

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
        if self._next_channel is not None:
            try:
                self._next_channel.close()
            except Exception:
                pass
        self._next_channel = None
        self._next_stub = None
        self._next_peer_endpoint = ""

        if self._gateway is not None:
            self._gateway.close()
        self._gateway = None
        self._engine = None

        self._session_id = ""
        self._model_id = ""
        self._layer_start = 0
        self._layer_end = 0
        self._is_tail = False
        self._activation_dtype = "f32"
        self._vram_used_bytes = 0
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

                next_channel = None
                next_stub = None
                if request.next_peer_endpoint:
                    next_channel = grpc.insecure_channel(
                        request.next_peer_endpoint,
                        options=GRPC_CHANNEL_OPTIONS,
                    )
                    next_stub = pb2_grpc.ActiveWorkerServiceStub(next_channel)

                self._session_id = request.session_id
                self._model_id = request.model_id
                self._layer_start = int(request.layer_start)
                self._layer_end = int(request.layer_end)
                self._is_tail = bool(request.is_tail)
                self._activation_dtype = wire_dtype
                self._vram_used_bytes = vram_used
                self._engine = engine
                self._gateway = gateway
                self._next_peer_endpoint = request.next_peer_endpoint
                self._next_channel = next_channel
                self._next_stub = next_stub

                logger.info(
                    "Worker [%s] assigned session=%s model=%s layers=[%d..%d) tail=%s "
                    "gateway=%s ctx=%d backend=%s next=%s",
                    self.worker_id,
                    self._session_id,
                    self._model_id,
                    self._layer_start,
                    self._layer_end,
                    self._is_tail,
                    self._gateway is not None,
                    actual_ctx,
                    active_backend,
                    self._next_peer_endpoint or "<none>",
                )

                return pb2.AssignStageResponse(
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

    def _run_local_stage(
        self,
        in_pkt: Any,
        payload_in_bytes: int,
    ) -> Tuple[Any, float, bool, Optional[pb2_grpc.ActiveWorkerServiceStub], str, int, int]:
        with self._state_lock:
            if self._engine is None:
                raise RuntimeError(f"Worker '{self.worker_id}' has no active ReasoningEngine")
            out_pkt, compute_ms = self._engine.forward_packet(in_pkt)
            return (
                out_pkt,
                float(compute_ms),
                self._is_tail,
                self._next_stub,
                self._activation_dtype,
                self._layer_start,
                self._layer_end,
            )

    def _forward_downstream_with_reconnect(
        self,
        next_stub: pb2_grpc.ActiveWorkerServiceStub,
        next_msg: pb2.ActivationPacketMsg,
    ) -> Tuple[pb2.ForwardResult, float]:
        t0 = time.perf_counter()
        try:
            downstream = next_stub.ForwardActivation(next_msg, timeout=FORWARD_TIMEOUT_SEC)
            return downstream, (time.perf_counter() - t0) * 1000.0
        except grpc.RpcError as exc:
            if exc.code() != grpc.StatusCode.UNAVAILABLE:
                raise
            with self._state_lock:
                if next_msg.session_id != self._session_id or not self._next_peer_endpoint:
                    raise
                logger.info(
                    "Worker [%s] refreshing downstream channel to %s after UNAVAILABLE",
                    self.worker_id,
                    self._next_peer_endpoint,
                )
                if self._next_channel is not None:
                    try:
                        self._next_channel.close()
                    except Exception:
                        pass
                self._next_channel = grpc.insecure_channel(
                    self._next_peer_endpoint,
                    options=GRPC_CHANNEL_OPTIONS,
                )
                self._next_stub = pb2_grpc.ActiveWorkerServiceStub(self._next_channel)
                fresh_stub = self._next_stub

            t_retry = time.perf_counter()
            downstream = fresh_stub.ForwardActivation(next_msg, timeout=FORWARD_TIMEOUT_SEC)
            return downstream, (time.perf_counter() - t_retry) * 1000.0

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
                next_stub = self._next_stub
                wire_dtype = self._activation_dtype
                layer_start = self._layer_start
                layer_end = self._layer_end

            if is_tail:
                final_vec = out_pkt.last_token_bytes()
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

            if next_stub is None:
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
            downstream, rpc_ms = self._forward_downstream_with_reconnect(next_stub, next_msg)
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
                next_stub = self._next_stub

            if request.propagate_downstream and next_stub is not None:
                downstream = next_stub.ResetSession(request, timeout=RESET_TIMEOUT_SEC)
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

    def handle_run_prompt(self, request: pb2.RunPromptRequest, context: grpc.ServicerContext):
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
                    next_stub = self._next_stub
                    wire_dtype = self._activation_dtype
                    layer_start = self._layer_start
                    layer_end = self._layer_end
                    if has_engine:
                        out_pkt, compute_ms = self._engine.forward_packet(pkt)
                    else:
                        out_pkt, compute_ms = pkt, 0.0

                if is_tail:
                    final_vec = out_pkt.last_token_bytes()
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

                if next_stub is None:
                    raise RuntimeError(
                        f"Gateway worker '{self.worker_id}' missing downstream peer endpoint"
                    )

                next_msg = packet_to_proto(
                    out_pkt,
                    session_id=request.session_id,
                    step_id=step_id,
                    dtype=wire_dtype,
                )
                downstream, rpc_ms = self._forward_downstream_with_reconnect(next_stub, next_msg)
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

            def on_token(token_id: int, piece: str) -> None:
                stream_queue.put(("token", (token_id, piece)))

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
                if not context.is_active():
                    break
                try:
                    kind, payload = stream_queue.get(timeout=0.5)
                except queue.Empty:
                    if not worker_thread.is_alive():
                        break
                    continue

                if kind == "token":
                    tid, piece = payload
                    yield pb2.PromptStreamChunk(
                        token_id=int(tid),
                        text_piece=piece,
                        is_final=False,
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
            self._coord_channel = grpc.insecure_channel(
                self.server_endpoint,
                options=GRPC_CHANNEL_OPTIONS,
            )
            self._coord_stub = pb2_grpc.CoordinatorServiceStub(self._coord_channel)

    def _try_register_once(self) -> Tuple[bool, str]:
        self._ensure_coord_stub()
        if self._coord_stub is None:
            return False, "no server_endpoint configured"

        req = pb2.RegisterWorkerRequest(
            worker_id=self.worker_id,
            endpoint=self.advertise_endpoint,
            hardware=self.hardware.to_proto(),
            available_models=self.catalog.available_models(),
        )
        try:
            resp = self._coord_stub.RegisterWorker(req, timeout=REGISTER_TIMEOUT_SEC)
            if resp.ok:
                if resp.heartbeat_interval_sec > 0.0:
                    self._hb_interval = float(resp.heartbeat_interval_sec)
                self._registered = True
                self._disconnected_logged = False
                logger.info(
                    "Worker [%s] registered with server %s (endpoint=%s, models=%s)",
                    self.worker_id,
                    self.server_endpoint,
                    self.advertise_endpoint,
                    self.catalog.available_models(),
                )
                return True, ""
            return False, resp.error or "registration rejected"
        except Exception as exc:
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
            if self._coord_stub is None:
                continue
            if not self._registered:
                self._try_register_once()
                continue
            try:
                req = pb2.HeartbeatRequest(
                    worker_id=self.worker_id,
                    active_session_id=self._session_id,
                    vram_used_bytes=self._vram_used_bytes,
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
        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=self.max_workers),
            options=GRPC_SERVER_OPTIONS,
        )
        pb2_grpc.add_ActiveWorkerServiceServicer_to_server(_ActiveWorkerServicer(self), self._server)

        bound_port = self._server.add_insecure_port(f"{self.host}:{self.port}")
        if bound_port == 0:
            self._server = None
            raise RuntimeError(f"Failed to bind worker gRPC port on {self.host}:{self.port}")

        self.port = bound_port
        self.advertise_endpoint = f"{self.advertise_host}:{self.port}"
        self._server.start()
        self._is_running = True

        logger.info(
            "ActiveWorkerServer [%s] listening on %s:%d (advertise=%s, backend=%s)",
            self.worker_id,
            self.host,
            self.port,
            self.advertise_endpoint,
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

        if self._coord_channel is not None:
            try:
                self._coord_channel.close()
            except Exception:
                pass
        self._coord_channel = None
        self._coord_stub = None

        if self._server is not None:
            stop_ev = self._server.stop(grace)
            stop_ev.wait(timeout=max(grace, 0.0) + 1.0)
            self._server = None
        logger.info("ActiveWorkerServer [%s] stopped.", self.worker_id)

    def wait_for_termination(self) -> None:
        if self._server is not None:
            self._server.wait_for_termination()
