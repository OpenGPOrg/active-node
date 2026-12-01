"""BOINC-style Central Server hosting CoordinatorService and batch runner."""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from concurrent import futures
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import grpc

from ..common.activation_wire import packet_to_proto
from ..common.config import (
    ASSIGN_TIMEOUT_SEC,
    DEFAULT_HEARTBEAT_INTERVAL_SEC,
    DEFAULT_SERVER_PORT,
    DEFAULT_WORKER_STALE_TIMEOUT_SEC,
    FORWARD_TIMEOUT_SEC,
    GRPC_CHANNEL_OPTIONS,
    GRPC_SERVER_OPTIONS,
    INSPECT_TIMEOUT_SEC,
    RESET_TIMEOUT_SEC,
    RUN_PROMPT_TIMEOUT_SEC,
)
from ..common.gateway import Gateway
from ..common.layer_planner import LayerPlanner
from ..common.models import (
    HardwareInfo,
    ModelInfo,
    PromptResult,
    SamplingParams,
    StageAssignment,
    StageTelemetry,
    WorkerRecord,
)
from ..common.native import load_opengp_native
from ..proto import active_mesh_pb2 as pb2
from ..proto import active_mesh_pb2_grpc as pb2_grpc
from .registry import WorkerRegistry

logger = logging.getLogger("CentralServer")

BatchTokenCallback = Callable[[int, int, str], None]


class _CoordinatorServicer(pb2_grpc.CoordinatorServiceServicer):
    """gRPC service accepting active worker registrations, heartbeats, status, and batch jobs."""

    def __init__(self, owner: "CentralServer") -> None:
        self._owner = owner

    def RegisterWorker(
        self, request: pb2.RegisterWorkerRequest, context: grpc.ServicerContext
    ) -> pb2.RegisterWorkerResponse:
        if not request.worker_id or not request.endpoint:
            return pb2.RegisterWorkerResponse(
                ok=False,
                error="worker_id and endpoint are required",
            )
        hw = HardwareInfo.from_proto(request.hardware)
        self._owner.registry.register(
            worker_id=request.worker_id,
            endpoint=request.endpoint,
            hardware=hw,
            available_models=list(request.available_models),
        )
        logger.info(
            "Registered worker [%s] at %s (%s, models=%s)",
            request.worker_id,
            request.endpoint,
            hw.device_name,
            list(request.available_models),
        )
        self._owner.on_worker_registered(request.worker_id, request.endpoint)
        return pb2.RegisterWorkerResponse(
            ok=True,
            heartbeat_interval_sec=self._owner.heartbeat_interval_sec,
        )

    def Heartbeat(
        self, request: pb2.HeartbeatRequest, context: grpc.ServicerContext
    ) -> pb2.HeartbeatResponse:
        ok = self._owner.registry.heartbeat(
            worker_id=request.worker_id,
            active_session_id=request.active_session_id,
            vram_used_bytes=int(request.vram_used_bytes),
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
    ) -> None:
        self.host = host
        self.port = int(port)
        self.gateway_mode = gateway_mode.strip().lower()
        if self.gateway_mode not in ("server", "worker"):
            raise ValueError(f"Unsupported gateway_mode '{gateway_mode}'; expected 'server' or 'worker'")

        self.heartbeat_interval_sec = float(heartbeat_interval_sec)
        self.lm_head_device = lm_head_device
        self.gpu_device_id = int(gpu_device_id)
        self.n_threads = int(n_threads)
        self.max_workers = int(max_workers)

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

        self._stub_lock = threading.Lock()
        self._batch_lock = threading.Lock()
        self._channels: Dict[str, grpc.Channel] = {}
        self._stubs: Dict[str, pb2_grpc.ActiveWorkerServiceStub] = {}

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
        self._gateway: Optional[Gateway] = None

    def start(self) -> None:
        if self._is_running:
            return
        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=self.max_workers),
            options=GRPC_SERVER_OPTIONS,
        )
        pb2_grpc.add_CoordinatorServiceServicer_to_server(
            _CoordinatorServicer(self),
            self._server,
        )
        bound_port = self._server.add_insecure_port(f"{self.host}:{self.port}")
        if bound_port == 0:
            self._server = None
            raise RuntimeError(f"Failed to bind CentralServer gRPC port on {self.host}:{self.port}")

        self.port = bound_port
        self._server.start()
        self._is_running = True
        logger.info(
            "CentralServer listening on %s:%d (gateway_mode=%s, model_id=%s)",
            self.host,
            self.port,
            self.gateway_mode,
            self.model_id,
        )

    def _get_worker_stub(self, endpoint: str) -> pb2_grpc.ActiveWorkerServiceStub:
        with self._stub_lock:
            stub = self._stubs.get(endpoint)
            if stub is None:
                ch = grpc.insecure_channel(endpoint, options=GRPC_CHANNEL_OPTIONS)
                stub = pb2_grpc.ActiveWorkerServiceStub(ch)
                self._channels[endpoint] = ch
                self._stubs[endpoint] = stub
            return stub

    def _reset_worker_stub(self, endpoint: str) -> None:
        with self._stub_lock:
            self._stubs.pop(endpoint, None)
            ch = self._channels.pop(endpoint, None)
            if ch is not None:
                try:
                    ch.close()
                except Exception:
                    pass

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
                stub = self._get_worker_stub(w.endpoint)
                resp = stub.InspectModel(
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
        self._reset_worker_stub(stage.endpoint)
        stub = self._get_worker_stub(stage.endpoint)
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
        )
        return stub.AssignStage(req, timeout=ASSIGN_TIMEOUT_SEC)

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
                    self._get_worker_stub(stage.endpoint).UnloadStage(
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

    def on_worker_registered(self, worker_id: str, endpoint: str) -> None:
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
                    if rec.endpoint == stage.endpoint:
                        if rec.active_session_id != self.session_id:
                            self._rehydrate_stage_locked(stage)
                    else:
                        self._reset_worker_stub(stage.endpoint)
                        self._reset_worker_stub(rec.endpoint)
                        workers = self.registry.list_live_workers(model_id=self.model_id)
                        if len(workers) >= max(1, len(self.assignments)):
                            logger.info(
                                "Worker [%s] rejoined on new endpoint %s — refreshing pipeline",
                                worker_id,
                                rec.endpoint,
                            )
                            self._assign_workers_locked(
                                workers=workers,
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
            (rec := records.get(s.worker_id)) is not None and rec.endpoint != s.endpoint
            for s in stages
        ):
            workers = self.registry.list_live_workers(model_id=self.model_id)
            if len(workers) >= len(stages):
                self._assign_workers_locked(
                    workers=workers,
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
    ) -> List[StageAssignment]:
        wire_dtype = activation_dtype.strip().lower()
        if wire_dtype not in ("f32", "f16"):
            raise ValueError(f"Unsupported activation_dtype '{activation_dtype}'; expected 'f32' or 'f16'")

        workers = self.registry.wait_for_workers(
            model_id=self.model_id,
            min_workers=min_workers,
            timeout_sec=wait_timeout_sec,
        )

        with self._batch_lock:
            self._last_min_workers = int(min_workers)
            return self._assign_workers_locked(
                workers=workers,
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
                    self._get_worker_stub(stage.endpoint).ResetSession,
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
                except grpc.RpcError as exc:
                    if exc.code() == grpc.StatusCode.UNAVAILABLE:
                        self._reset_worker_stub(stage.endpoint)
                    errors.append(f"{stage.worker_id}: {exc}")
                except Exception as exc:
                    errors.append(f"{stage.worker_id}: {exc}")
        if errors:
            raise RuntimeError(f"ResetSession failed: {'; '.join(errors)}")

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
            if "ResetSession mismatch" in str(exc):
                rehydrated_any = False
                for stage in self.assignments:
                    if f"{stage.worker_id}:" in str(exc) and self.registry.get_worker(stage.worker_id) is not None:
                        self._rehydrate_stage_locked(stage)
                        rehydrated_any = True
                if not rehydrated_any:
                    raise
                self.reset_session()
            else:
                raise

        stage0_endpoint = self.assignments[0].endpoint
        stage0_stub = self._get_worker_stub(stage0_endpoint)

        if self.gateway_mode == "server":
            assert self._gateway is not None

            def forward_fn(pkt: object, step_id: int) -> Tuple[bytes, List[StageTelemetry]]:
                nonlocal stage0_stub
                msg = packet_to_proto(
                    pkt,
                    session_id=self.session_id,
                    step_id=step_id,
                    dtype=self._activation_dtype,
                )
                try:
                    resp = stage0_stub.ForwardActivation(msg, timeout=FORWARD_TIMEOUT_SEC)
                except grpc.RpcError as exc:
                    if exc.code() != grpc.StatusCode.UNAVAILABLE:
                        raise
                    self._reset_worker_stub(stage0_endpoint)
                    stage0_stub = self._get_worker_stub(stage0_endpoint)
                    resp = stage0_stub.ForwardActivation(msg, timeout=FORWARD_TIMEOUT_SEC)

                if not resp.ok:
                    raise RuntimeError(f"ForwardActivation failed: {resp.error}")
                tels = [StageTelemetry.from_proto(t) for t in resp.stage_telemetry]
                return bytes(resp.final_hidden_vec), tels

            def gw_on_token(tok_id: int, piece: str) -> None:
                if on_token is not None:
                    on_token(prompt_idx, tok_id, piece)

            return self._gateway.run_prompt(
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                effective_ctx_size=self.effective_ctx_size,
                sampling=params,
                forward_fn=forward_fn,
                on_token=gw_on_token if on_token is not None else None,
            )

        req = pb2.RunPromptRequest(
            session_id=self.session_id,
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=int(max_tokens),
            effective_ctx_size=int(self.effective_ctx_size),
            sampler=params.to_proto(),
        )
        pieces: List[str] = []
        gen_ids: List[int] = []
        final_chunk: Optional[pb2.PromptStreamChunk] = None

        for attempt in range(2):
            try:
                for chunk in stage0_stub.RunPrompt(req, timeout=RUN_PROMPT_TIMEOUT_SEC):
                    if chunk.error:
                        raise RuntimeError(f"Worker RunPrompt failed: {chunk.error}")
                    if not chunk.is_final:
                        if chunk.text_piece:
                            pieces.append(chunk.text_piece)
                        if chunk.token_id >= 0:
                            gen_ids.append(int(chunk.token_id))
                        if on_token is not None:
                            on_token(prompt_idx, int(chunk.token_id), chunk.text_piece)
                    else:
                        final_chunk = chunk
                break
            except grpc.RpcError as exc:
                if (
                    attempt == 0
                    and exc.code() == grpc.StatusCode.UNAVAILABLE
                    and not pieces
                    and not gen_ids
                ):
                    self._reset_worker_stub(stage0_endpoint)
                    stage0_stub = self._get_worker_stub(stage0_endpoint)
                    continue
                raise

        if final_chunk is None:
            raise RuntimeError("Worker RunPrompt stream ended without final summary chunk")

        return PromptResult(
            prompt=prompt,
            response_text="".join(pieces),
            generated_token_ids=gen_ids,
            stop_reason=final_chunk.stop_reason,
            prompt_tokens=int(final_chunk.prompt_tokens),
            generated_tokens=int(final_chunk.generated_tokens),
            prefill_ms=float(final_chunk.prefill_ms),
            decode_ms=float(final_chunk.decode_ms),
            prefill_telemetry=[
                StageTelemetry.from_proto(t) for t in final_chunk.prefill_telemetry
            ],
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
                        self._get_worker_stub(stage.endpoint).UnloadStage(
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

        with self._stub_lock:
            for ch in self._channels.values():
                try:
                    ch.close()
                except Exception:
                    pass
            self._channels.clear()
            self._stubs.clear()

        if self._server is not None:
            stop_ev = self._server.stop(grace)
            stop_ev.wait(timeout=max(grace, 0.0) + 1.0)
            self._server = None
        logger.info("CentralServer stopped.")
