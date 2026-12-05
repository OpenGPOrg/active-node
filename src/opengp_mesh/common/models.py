"""Domain dataclasses and Protobuf conversion helpers for active_mesh."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from ..proto import active_mesh_pb2 as pb2


@dataclass
class HardwareInfo:
    backend_kind: str = "CPU"  # "CUDA", "METAL", "VULKAN", "CPU"
    device_name: str = ""
    is_gpu: bool = False
    is_igpu: bool = False
    free_vram_bytes: int = 0
    total_vram_bytes: int = 0
    free_ram_bytes: int = 0
    total_ram_bytes: int = 0
    cpu_threads: int = 1

    @classmethod
    def from_native(cls, hw: Any) -> "HardwareInfo":
        return cls(
            backend_kind=str(hw.backend_name),
            device_name=str(hw.device_name),
            is_gpu=bool(hw.is_gpu),
            is_igpu=bool(hw.is_igpu),
            free_vram_bytes=int(hw.free_vram_bytes),
            total_vram_bytes=int(hw.total_vram_bytes),
            free_ram_bytes=int(hw.free_ram_bytes),
            total_ram_bytes=int(hw.total_ram_bytes),
            cpu_threads=int(hw.cpu_threads),
        )

    def to_proto(self) -> pb2.HardwareProfileMsg:
        return pb2.HardwareProfileMsg(
            backend_kind=self.backend_kind,
            device_name=self.device_name,
            is_gpu=self.is_gpu,
            is_igpu=self.is_igpu,
            free_vram_bytes=self.free_vram_bytes,
            total_vram_bytes=self.total_vram_bytes,
            free_ram_bytes=self.free_ram_bytes,
            total_ram_bytes=self.total_ram_bytes,
            cpu_threads=self.cpu_threads,
        )

    @classmethod
    def from_proto(cls, msg: pb2.HardwareProfileMsg) -> "HardwareInfo":
        return cls(
            backend_kind=msg.backend_kind or "CPU",
            device_name=msg.device_name,
            is_gpu=msg.is_gpu,
            is_igpu=msg.is_igpu,
            free_vram_bytes=int(msg.free_vram_bytes),
            total_vram_bytes=int(msg.total_vram_bytes),
            free_ram_bytes=int(msg.free_ram_bytes),
            total_ram_bytes=int(msg.total_ram_bytes),
            cpu_threads=int(msg.cpu_threads) if msg.cpu_threads > 0 else 1,
        )


@dataclass
class ModelInfo:
    model_id: str
    model_name: str = ""
    arch: str = ""
    n_layers: int = 0
    d_model: int = 0
    d_ff: int = 0
    n_heads: int = 0
    n_kv_heads: int = 0
    d_head_k: int = 0
    d_head_v: int = 0
    vocab_size: int = 0
    context_length: int = 0
    is_hybrid_ssm: bool = False
    has_chat_template: bool = False
    tied_embeddings: bool = False
    file_size_bytes: int = 0
    embed_bytes: int = 0
    lm_head_bytes: int = 0
    output_norm_bytes: int = 0
    total_layer_weight_bytes: int = 0
    kv_bytes_per_token_per_attn_layer_f16: int = 0
    kv_bytes_per_token_per_attn_layer_f32: int = 0
    layer_weight_bytes: List[int] = field(default_factory=list)
    layer_is_ssm: List[bool] = field(default_factory=list)

    @classmethod
    def from_native(cls, model_id: str, insp: Any) -> "ModelInfo":
        if not insp.ok:
            raise RuntimeError(f"Model inspection failed for '{model_id}': {insp.error}")
        return cls(
            model_id=model_id,
            model_name=str(insp.model_name),
            arch=str(insp.arch),
            n_layers=int(insp.n_layers),
            d_model=int(insp.d_model),
            d_ff=int(insp.d_ff),
            n_heads=int(insp.n_heads),
            n_kv_heads=int(insp.n_kv_heads),
            d_head_k=int(insp.d_head_k),
            d_head_v=int(insp.d_head_v),
            vocab_size=int(insp.vocab_size),
            context_length=int(insp.context_length),
            is_hybrid_ssm=bool(insp.is_hybrid_ssm),
            has_chat_template=bool(insp.has_chat_template),
            tied_embeddings=bool(insp.tied_embeddings),
            file_size_bytes=int(insp.file_size_bytes),
            embed_bytes=int(insp.embed_bytes),
            lm_head_bytes=int(insp.lm_head_bytes),
            output_norm_bytes=int(insp.output_norm_bytes),
            total_layer_weight_bytes=int(insp.total_layer_weight_bytes),
            kv_bytes_per_token_per_attn_layer_f16=int(insp.kv_bytes_per_token_per_attn_layer_f16),
            kv_bytes_per_token_per_attn_layer_f32=int(insp.kv_bytes_per_token_per_attn_layer_f32),
            layer_weight_bytes=[int(x) for x in insp.layer_weight_bytes],
            layer_is_ssm=[bool(x) for x in insp.layer_is_ssm],
        )

    def to_inspect_proto(self, ok: bool = True, error: str = "") -> pb2.InspectModelResponse:
        return pb2.InspectModelResponse(
            ok=ok,
            error=error,
            model_id=self.model_id,
            model_name=self.model_name,
            arch=self.arch,
            n_layers=self.n_layers,
            d_model=self.d_model,
            d_ff=self.d_ff,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            d_head_k=self.d_head_k,
            d_head_v=self.d_head_v,
            vocab_size=self.vocab_size,
            context_length=self.context_length,
            is_hybrid_ssm=self.is_hybrid_ssm,
            has_chat_template=self.has_chat_template,
            tied_embeddings=self.tied_embeddings,
            file_size_bytes=self.file_size_bytes,
            embed_bytes=self.embed_bytes,
            lm_head_bytes=self.lm_head_bytes,
            output_norm_bytes=self.output_norm_bytes,
            total_layer_weight_bytes=self.total_layer_weight_bytes,
            kv_bytes_per_token_per_attn_layer_f16=self.kv_bytes_per_token_per_attn_layer_f16,
            kv_bytes_per_token_per_attn_layer_f32=self.kv_bytes_per_token_per_attn_layer_f32,
            layer_weight_bytes=self.layer_weight_bytes,
            layer_is_ssm=self.layer_is_ssm,
        )

    @classmethod
    def from_inspect_proto(cls, msg: pb2.InspectModelResponse) -> "ModelInfo":
        if not msg.ok:
            raise RuntimeError(f"Worker InspectModel failed for '{msg.model_id}': {msg.error}")
        return cls(
            model_id=msg.model_id,
            model_name=msg.model_name,
            arch=msg.arch,
            n_layers=int(msg.n_layers),
            d_model=int(msg.d_model),
            d_ff=int(msg.d_ff),
            n_heads=int(msg.n_heads),
            n_kv_heads=int(msg.n_kv_heads),
            d_head_k=int(msg.d_head_k),
            d_head_v=int(msg.d_head_v),
            vocab_size=int(msg.vocab_size),
            context_length=int(msg.context_length),
            is_hybrid_ssm=bool(msg.is_hybrid_ssm),
            has_chat_template=bool(msg.has_chat_template),
            tied_embeddings=bool(msg.tied_embeddings),
            file_size_bytes=int(msg.file_size_bytes),
            embed_bytes=int(msg.embed_bytes),
            lm_head_bytes=int(msg.lm_head_bytes),
            output_norm_bytes=int(msg.output_norm_bytes),
            total_layer_weight_bytes=int(msg.total_layer_weight_bytes),
            kv_bytes_per_token_per_attn_layer_f16=int(msg.kv_bytes_per_token_per_attn_layer_f16),
            kv_bytes_per_token_per_attn_layer_f32=int(msg.kv_bytes_per_token_per_attn_layer_f32),
            layer_weight_bytes=[int(x) for x in msg.layer_weight_bytes],
            layer_is_ssm=[bool(x) for x in msg.layer_is_ssm],
        )


@dataclass(frozen=True)
class PeerTarget:
    endpoint: str = ""
    peer_id: str = ""
    peer_addrs: Tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return self.peer_id or self.endpoint

    @property
    def is_empty(self) -> bool:
        return not self.endpoint and not self.peer_id


@dataclass
class WorkerRecord:
    worker_id: str
    endpoint: str
    hardware: HardwareInfo
    available_models: List[str] = field(default_factory=list)
    registered_at: float = 0.0
    last_heartbeat: float = 0.0
    active_session_id: str = ""
    vram_used_bytes: int = 0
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
class StageAssignment:
    worker_id: str
    endpoint: str
    stage_index: int
    layer_start: int
    layer_end: int
    next_peer_endpoint: str
    is_tail: bool
    enable_gateway: bool
    estimated_resident_bytes: int = 0
    actual_ctx_size: int = 0
    n_resident_layers: int = 0
    n_streamed_layers: int = 0
    active_backend: str = ""
    peer_id: str = ""
    peer_addrs: List[str] = field(default_factory=list)
    next_peer_id: str = ""
    next_peer_addrs: List[str] = field(default_factory=list)

    @property
    def target(self) -> PeerTarget:
        return PeerTarget(
            endpoint=self.endpoint,
            peer_id=self.peer_id,
            peer_addrs=tuple(self.peer_addrs),
        )

    @property
    def next_peer_target(self) -> PeerTarget:
        return PeerTarget(
            endpoint=self.next_peer_endpoint,
            peer_id=self.next_peer_id,
            peer_addrs=tuple(self.next_peer_addrs),
        )


@dataclass
class SamplingParams:
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.90
    min_p: float = 0.05
    repeat_penalty: float = 1.10
    repeat_last_n: int = 64
    seed: int = 0

    def to_native(self, native: Any) -> Any:
        cfg = native.SamplerConfig()
        cfg.temperature = float(self.temperature)
        cfg.top_k = int(self.top_k)
        cfg.top_p = float(self.top_p)
        cfg.min_p = float(self.min_p)
        cfg.repeat_penalty = float(self.repeat_penalty)
        cfg.repeat_last_n = int(self.repeat_last_n)
        cfg.seed = int(self.seed)
        return cfg

    def to_proto(self) -> pb2.SamplerConfigMsg:
        return pb2.SamplerConfigMsg(
            temperature=float(self.temperature),
            top_k=int(self.top_k),
            top_p=float(self.top_p),
            min_p=float(self.min_p),
            repeat_penalty=float(self.repeat_penalty),
            repeat_last_n=int(self.repeat_last_n),
            seed=int(self.seed),
        )

    @classmethod
    def from_proto(cls, msg: Optional[pb2.SamplerConfigMsg]) -> "SamplingParams":
        if msg is None:
            return cls()
        return cls(
            temperature=float(msg.temperature),
            top_k=int(msg.top_k),
            top_p=float(msg.top_p),
            min_p=float(msg.min_p),
            repeat_penalty=float(msg.repeat_penalty) if msg.repeat_penalty > 0.0 else 1.0,
            repeat_last_n=int(msg.repeat_last_n),
            seed=int(msg.seed),
        )


@dataclass
class StageTelemetry:
    worker_id: str
    layer_start: int
    layer_end: int
    compute_ms: float
    forward_rpc_ms: float
    payload_in_bytes: int
    payload_out_bytes: int

    def to_proto(self) -> pb2.StageTelemetryMsg:
        return pb2.StageTelemetryMsg(
            worker_id=self.worker_id,
            layer_start=self.layer_start,
            layer_end=self.layer_end,
            compute_ms=self.compute_ms,
            forward_rpc_ms=self.forward_rpc_ms,
            payload_in_bytes=self.payload_in_bytes,
            payload_out_bytes=self.payload_out_bytes,
        )

    @classmethod
    def from_proto(cls, msg: pb2.StageTelemetryMsg) -> "StageTelemetry":
        return cls(
            worker_id=msg.worker_id,
            layer_start=int(msg.layer_start),
            layer_end=int(msg.layer_end),
            compute_ms=float(msg.compute_ms),
            forward_rpc_ms=float(msg.forward_rpc_ms),
            payload_in_bytes=int(msg.payload_in_bytes),
            payload_out_bytes=int(msg.payload_out_bytes),
        )


@dataclass
class PromptResult:
    prompt: str
    response_text: str
    generated_token_ids: List[int] = field(default_factory=list)
    stop_reason: str = ""
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    prefill_telemetry: List[StageTelemetry] = field(default_factory=list)
    last_decode_telemetry: List[StageTelemetry] = field(default_factory=list)
