"""Transport abstractions, gRPC worker transport, and gRPC TLS configuration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Sequence, Tuple, TypeVar

import grpc

from ..proto import active_mesh_pb2 as pb2
from ..proto import active_mesh_pb2_grpc as pb2_grpc
from .config import (
    ASSIGN_TIMEOUT_SEC,
    DEFAULT_WORKER_PORT,
    FLUSH_TIMEOUT_SEC,
    FORWARD_TIMEOUT_SEC,
    GRPC_CHANNEL_OPTIONS,
    GRPC_SERVER_OPTIONS,
    INSPECT_TIMEOUT_SEC,
    RESET_TIMEOUT_SEC,
    RESTORE_TIMEOUT_SEC,
    RUN_PROMPT_TIMEOUT_SEC,
    STATE_TIMEOUT_SEC,
)
from .models import PeerTarget

_TResp = TypeVar("_TResp")


class TransportError(RuntimeError):
    """Transport-agnostic RPC error preserving canonical status code semantics."""

    def __init__(
        self,
        code: str,
        message: str = "",
        cause: Optional[BaseException] = None,
    ) -> None:
        self.code = (code or "UNKNOWN").strip().upper()
        self.message = message
        self.cause = cause
        super().__init__(f"{self.code}: {message}" if message else self.code)

    @property
    def is_unavailable(self) -> bool:
        return self.code == "UNAVAILABLE"


def _transport_error_from_grpc(exc: grpc.RpcError) -> TransportError:
    status_code = exc.code() if hasattr(exc, "code") else None
    code_name = status_code.name if status_code is not None and hasattr(status_code, "name") else "UNKNOWN"
    details = exc.details() if hasattr(exc, "details") else None
    return TransportError(code=code_name, message=details or str(exc), cause=exc)


def _read_pem_bytes(path_str: str, label: str) -> bytes:
    path = Path(path_str).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    return path.read_bytes()


@dataclass
class P2PConfig:
    """Configuration for py-libp2p active worker and coordinator relay nodes."""

    listen_host: str = "0.0.0.0"
    listen_port: int = 0
    advertise_host: Optional[str] = None
    key_path: Optional[str] = None
    relay_addrs: List[str] = field(default_factory=list)
    psk: Optional[str] = None
    enable_dcutr: bool = True
    enable_autonat: bool = True
    enable_relay_hop: bool = False
    disable_direct_listen: bool = False


@dataclass
class GrpcTlsConfig:
    """TLS / mTLS credential configuration for CoordinatorService gRPC channels and servers."""

    enabled: bool = False
    ca_cert_path: Optional[str] = None
    cert_path: Optional[str] = None
    key_path: Optional[str] = None
    require_client_cert: bool = False
    server_name_override: Optional[str] = None

    def is_active(self) -> bool:
        return bool(
            self.enabled
            or self.ca_cert_path
            or self.cert_path
            or self.key_path
            or self.require_client_cert
            or self.server_name_override
        )

    def build_server_credentials(self) -> grpc.ServerCredentials:
        """Build gRPC server TLS/mTLS credentials from cert/key and optional client CA."""
        if not self.cert_path or not self.key_path:
            raise ValueError("Server gRPC TLS requires both cert_path and key_path")
        cert_bytes = _read_pem_bytes(self.cert_path, "Server TLS certificate")
        key_bytes = _read_pem_bytes(self.key_path, "Server TLS private key")

        ca_bytes: Optional[bytes] = None
        if self.ca_cert_path:
            ca_bytes = _read_pem_bytes(self.ca_cert_path, "Client CA certificate")
        require_auth = bool(self.require_client_cert or ca_bytes is not None)
        if require_auth and ca_bytes is None:
            raise ValueError("require_client_cert=True requires ca_cert_path")

        return grpc.ssl_server_credentials(
            [(key_bytes, cert_bytes)],
            root_certificates=ca_bytes,
            require_client_auth=require_auth,
        )

    def build_channel_credentials(self) -> Tuple[grpc.ChannelCredentials, List[Tuple[str, Any]]]:
        """Build gRPC client TLS/mTLS credentials and extra SSL channel options."""
        if bool(self.cert_path) != bool(self.key_path):
            raise ValueError("Client gRPC mTLS requires both cert_path and key_path")

        ca_bytes = (
            _read_pem_bytes(self.ca_cert_path, "TLS CA certificate")
            if self.ca_cert_path
            else None
        )
        cert_bytes = (
            _read_pem_bytes(self.cert_path, "Client TLS certificate")
            if self.cert_path
            else None
        )
        key_bytes = (
            _read_pem_bytes(self.key_path, "Client TLS private key")
            if self.key_path
            else None
        )

        extra_options: List[Tuple[str, Any]] = []
        if self.server_name_override and self.server_name_override.strip():
            extra_options.append(
                ("grpc.ssl_target_name_override", self.server_name_override.strip())
            )

        creds = grpc.ssl_channel_credentials(
            root_certificates=ca_bytes,
            private_key=key_bytes,
            certificate_chain=cert_bytes,
        )
        return creds, extra_options


def create_coordinator_channel(
    target: str,
    tls_config: Optional[GrpcTlsConfig] = None,
    options: Optional[Sequence[Tuple[str, Any]]] = None,
) -> grpc.Channel:
    """Create an insecure or TLS/mTLS CoordinatorService gRPC channel."""
    base_options = list(GRPC_CHANNEL_OPTIONS if options is None else options)
    if tls_config is not None and tls_config.is_active():
        creds, extra_opts = tls_config.build_channel_credentials()
        return grpc.secure_channel(target, creds, options=base_options + extra_opts)
    return grpc.insecure_channel(target, options=base_options)


def bind_coordinator_server_port(
    server: grpc.Server,
    bind_addr: str,
    tls_config: Optional[GrpcTlsConfig] = None,
) -> int:
    """Bind CoordinatorService gRPC server port with optional TLS/mTLS."""
    if tls_config is not None and tls_config.is_active():
        creds = tls_config.build_server_credentials()
        return int(server.add_secure_port(bind_addr, creds))
    return int(server.add_insecure_port(bind_addr))


class ActiveWorkerHandler(Protocol):
    """Protocol implemented by ActiveWorkerServer for transport-agnostic dispatch."""

    def handle_inspect_model(self, request: pb2.InspectModelRequest) -> pb2.InspectModelResponse:
        ...

    def handle_assign_stage(self, request: pb2.AssignStageRequest) -> pb2.AssignStageResponse:
        ...

    def handle_forward_activation(self, request: pb2.ActivationPacketMsg) -> pb2.ForwardResult:
        ...

    def handle_reset_session(self, request: pb2.ResetSessionRequest) -> pb2.SimpleStatus:
        ...

    def handle_unload_stage(self, request: pb2.UnloadStageRequest) -> pb2.SimpleStatus:
        ...

    def handle_run_prompt(
        self,
        request: pb2.RunPromptRequest,
        is_active: Optional[Callable[[], bool]] = None,
    ) -> Iterator[pb2.PromptStreamChunk]:
        ...

    def handle_get_stage_state(self, request: pb2.StageStateRequest) -> pb2.StageStateResponse:
        ...

    def handle_flush_checkpoint(
        self, request: pb2.FlushCheckpointRequest
    ) -> pb2.FlushCheckpointResponse:
        ...

    def handle_restore_stage(self, request: pb2.RestoreStageRequest) -> pb2.RestoreStageResponse:
        ...

    def handle_update_next_peer(self, request: pb2.UpdateNextPeerRequest) -> pb2.SimpleStatus:
        ...


class WorkerClient(ABC):
    """Abstract client interface covering all 10 ActiveWorkerService RPCs."""

    @abstractmethod
    def inspect_model(
        self, request: pb2.InspectModelRequest, timeout: float = INSPECT_TIMEOUT_SEC
    ) -> pb2.InspectModelResponse:
        ...

    @abstractmethod
    def assign_stage(
        self, request: pb2.AssignStageRequest, timeout: float = ASSIGN_TIMEOUT_SEC
    ) -> pb2.AssignStageResponse:
        ...

    @abstractmethod
    def forward_activation(
        self, request: pb2.ActivationPacketMsg, timeout: float = FORWARD_TIMEOUT_SEC
    ) -> pb2.ForwardResult:
        ...

    @abstractmethod
    def reset_session(
        self, request: pb2.ResetSessionRequest, timeout: float = RESET_TIMEOUT_SEC
    ) -> pb2.SimpleStatus:
        ...

    @abstractmethod
    def unload_stage(
        self, request: pb2.UnloadStageRequest, timeout: float = RESET_TIMEOUT_SEC
    ) -> pb2.SimpleStatus:
        ...

    @abstractmethod
    def run_prompt(
        self, request: pb2.RunPromptRequest, timeout: float = RUN_PROMPT_TIMEOUT_SEC
    ) -> Iterator[pb2.PromptStreamChunk]:
        ...

    @abstractmethod
    def get_stage_state(
        self, request: pb2.StageStateRequest, timeout: float = STATE_TIMEOUT_SEC
    ) -> pb2.StageStateResponse:
        ...

    @abstractmethod
    def flush_checkpoint(
        self, request: pb2.FlushCheckpointRequest, timeout: float = FLUSH_TIMEOUT_SEC
    ) -> pb2.FlushCheckpointResponse:
        ...

    @abstractmethod
    def restore_stage(
        self, request: pb2.RestoreStageRequest, timeout: float = RESTORE_TIMEOUT_SEC
    ) -> pb2.RestoreStageResponse:
        ...

    @abstractmethod
    def update_next_peer(
        self, request: pb2.UpdateNextPeerRequest, timeout: float = RESET_TIMEOUT_SEC
    ) -> pb2.SimpleStatus:
        ...

    def prewarm(self, timeout: float = 10.0) -> None:
        """Optional hook to warm underlying peer connections before inference."""
        _ = timeout

    @abstractmethod
    def close(self) -> None:
        ...


class WorkerClientPool(ABC):
    """Abstract pool of WorkerClient connections used by CentralServer."""

    transport_name: str = "grpc"

    @property
    def p2p_relay_addrs(self) -> List[str]:
        return []

    def start(self) -> None:
        pass

    def stop(self, grace: float = 2.0) -> None:
        _ = grace
        self.close_all()

    @abstractmethod
    def get_client(self, target: PeerTarget) -> WorkerClient:
        ...

    @abstractmethod
    def reset_client(self, target: PeerTarget) -> None:
        ...

    @abstractmethod
    def close_all(self) -> None:
        ...


class WorkerServerTransport(ABC):
    """Abstract worker server transport hosting ActiveWorkerService & downstream peer dials."""

    transport_name: str = "grpc"

    @property
    @abstractmethod
    def bound_port(self) -> int:
        ...

    @property
    @abstractmethod
    def advertise_endpoint(self) -> str:
        ...

    @property
    def peer_id(self) -> str:
        return ""

    @property
    def peer_addrs(self) -> List[str]:
        return []

    def ensure_relays(self, relay_addrs: Sequence[str], timeout: float = 15.0) -> List[str]:
        """Optional hook to reserve Circuit Relay v2 slots after transport startup."""
        _ = (relay_addrs, timeout)
        return []

    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def stop(self, grace: float = 2.0) -> None:
        ...

    @abstractmethod
    def wait_for_termination(self) -> None:
        ...

    @abstractmethod
    def create_peer_client(self, target: PeerTarget) -> WorkerClient:
        ...


class GrpcWorkerClient(WorkerClient):
    """gRPC implementation of WorkerClient."""

    def __init__(
        self,
        target: PeerTarget,
        options: Sequence[Tuple[str, Any]] = GRPC_CHANNEL_OPTIONS,
    ) -> None:
        if not target.endpoint:
            raise ValueError("GrpcWorkerClient requires target.endpoint")
        self.target = target
        self._channel = grpc.insecure_channel(target.endpoint, options=list(options))
        self._stub = pb2_grpc.ActiveWorkerServiceStub(self._channel)

    @staticmethod
    def _call_unary(rpc_fn: Callable[..., _TResp], request: Any, timeout: float) -> _TResp:
        try:
            return rpc_fn(request, timeout=timeout)
        except grpc.RpcError as exc:
            raise _transport_error_from_grpc(exc) from exc

    def inspect_model(
        self, request: pb2.InspectModelRequest, timeout: float = INSPECT_TIMEOUT_SEC
    ) -> pb2.InspectModelResponse:
        return self._call_unary(self._stub.InspectModel, request, timeout)

    def assign_stage(
        self, request: pb2.AssignStageRequest, timeout: float = ASSIGN_TIMEOUT_SEC
    ) -> pb2.AssignStageResponse:
        return self._call_unary(self._stub.AssignStage, request, timeout)

    def forward_activation(
        self, request: pb2.ActivationPacketMsg, timeout: float = FORWARD_TIMEOUT_SEC
    ) -> pb2.ForwardResult:
        return self._call_unary(self._stub.ForwardActivation, request, timeout)

    def reset_session(
        self, request: pb2.ResetSessionRequest, timeout: float = RESET_TIMEOUT_SEC
    ) -> pb2.SimpleStatus:
        return self._call_unary(self._stub.ResetSession, request, timeout)

    def unload_stage(
        self, request: pb2.UnloadStageRequest, timeout: float = RESET_TIMEOUT_SEC
    ) -> pb2.SimpleStatus:
        return self._call_unary(self._stub.UnloadStage, request, timeout)

    def run_prompt(
        self, request: pb2.RunPromptRequest, timeout: float = RUN_PROMPT_TIMEOUT_SEC
    ) -> Iterator[pb2.PromptStreamChunk]:
        try:
            stream = self._stub.RunPrompt(request, timeout=timeout)
            for chunk in stream:
                yield chunk
        except grpc.RpcError as exc:
            raise _transport_error_from_grpc(exc) from exc

    def get_stage_state(
        self, request: pb2.StageStateRequest, timeout: float = STATE_TIMEOUT_SEC
    ) -> pb2.StageStateResponse:
        return self._call_unary(self._stub.GetStageState, request, timeout)

    def flush_checkpoint(
        self, request: pb2.FlushCheckpointRequest, timeout: float = FLUSH_TIMEOUT_SEC
    ) -> pb2.FlushCheckpointResponse:
        return self._call_unary(self._stub.FlushCheckpoint, request, timeout)

    def restore_stage(
        self, request: pb2.RestoreStageRequest, timeout: float = RESTORE_TIMEOUT_SEC
    ) -> pb2.RestoreStageResponse:
        return self._call_unary(self._stub.RestoreStage, request, timeout)

    def update_next_peer(
        self, request: pb2.UpdateNextPeerRequest, timeout: float = RESET_TIMEOUT_SEC
    ) -> pb2.SimpleStatus:
        return self._call_unary(self._stub.UpdateNextPeer, request, timeout)

    def close(self) -> None:
        try:
            self._channel.close()
        except Exception:
            pass


class GrpcWorkerClientPool(WorkerClientPool):
    """Thread-safe cache of GrpcWorkerClient instances keyed by target."""

    transport_name = "grpc"

    def __init__(self, options: Sequence[Tuple[str, Any]] = GRPC_CHANNEL_OPTIONS) -> None:
        self._options = list(options)
        self._lock = threading.Lock()
        self._clients: Dict[str, GrpcWorkerClient] = {}

    def get_client(self, target: PeerTarget) -> WorkerClient:
        key = target.key
        if not key:
            raise ValueError("Worker PeerTarget is empty")
        with self._lock:
            client = self._clients.get(key)
            if client is None:
                client = GrpcWorkerClient(target, options=self._options)
                self._clients[key] = client
            return client

    def reset_client(self, target: PeerTarget) -> None:
        key = target.key
        if not key:
            return
        with self._lock:
            client = self._clients.pop(key, None)
        if client is not None:
            client.close()

    def close_all(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            client.close()


class _ActiveWorkerGrpcServicer(pb2_grpc.ActiveWorkerServiceServicer):
    """gRPC servicer delegating all 10 ActiveWorkerService RPCs to ActiveWorkerHandler."""

    def __init__(self, handler: ActiveWorkerHandler) -> None:
        self._handler = handler

    def InspectModel(
        self, request: pb2.InspectModelRequest, context: grpc.ServicerContext
    ) -> pb2.InspectModelResponse:
        return self._handler.handle_inspect_model(request)

    def AssignStage(
        self, request: pb2.AssignStageRequest, context: grpc.ServicerContext
    ) -> pb2.AssignStageResponse:
        return self._handler.handle_assign_stage(request)

    def ForwardActivation(
        self, request: pb2.ActivationPacketMsg, context: grpc.ServicerContext
    ) -> pb2.ForwardResult:
        return self._handler.handle_forward_activation(request)

    def ResetSession(
        self, request: pb2.ResetSessionRequest, context: grpc.ServicerContext
    ) -> pb2.SimpleStatus:
        return self._handler.handle_reset_session(request)

    def UnloadStage(
        self, request: pb2.UnloadStageRequest, context: grpc.ServicerContext
    ) -> pb2.SimpleStatus:
        return self._handler.handle_unload_stage(request)

    def RunPrompt(self, request: pb2.RunPromptRequest, context: grpc.ServicerContext):
        yield from self._handler.handle_run_prompt(request, is_active=context.is_active)

    def GetStageState(
        self, request: pb2.StageStateRequest, context: grpc.ServicerContext
    ) -> pb2.StageStateResponse:
        return self._handler.handle_get_stage_state(request)

    def FlushCheckpoint(
        self, request: pb2.FlushCheckpointRequest, context: grpc.ServicerContext
    ) -> pb2.FlushCheckpointResponse:
        return self._handler.handle_flush_checkpoint(request)

    def RestoreStage(
        self, request: pb2.RestoreStageRequest, context: grpc.ServicerContext
    ) -> pb2.RestoreStageResponse:
        return self._handler.handle_restore_stage(request)

    def UpdateNextPeer(
        self, request: pb2.UpdateNextPeerRequest, context: grpc.ServicerContext
    ) -> pb2.SimpleStatus:
        return self._handler.handle_update_next_peer(request)


class GrpcWorkerServerTransport(WorkerServerTransport):
    """gRPC implementation of WorkerServerTransport."""

    transport_name = "grpc"

    def __init__(
        self,
        handler: ActiveWorkerHandler,
        host: str = "0.0.0.0",
        port: int = DEFAULT_WORKER_PORT,
        advertise_host: str = "127.0.0.1",
        max_workers: int = 16,
    ) -> None:
        self._handler = handler
        self._host = host
        self._configured_port = int(port)
        self._bound_port = int(port)
        self._advertise_host = advertise_host
        self._max_workers = int(max_workers)
        self._server: Optional[grpc.Server] = None

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def advertise_endpoint(self) -> str:
        return f"{self._advertise_host}:{self._bound_port}"

    def start(self) -> None:
        if self._server is not None:
            return
        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=self._max_workers),
            options=GRPC_SERVER_OPTIONS,
        )
        pb2_grpc.add_ActiveWorkerServiceServicer_to_server(
            _ActiveWorkerGrpcServicer(self._handler),
            server,
        )
        bound = server.add_insecure_port(f"{self._host}:{self._configured_port}")
        if bound == 0:
            raise RuntimeError(
                f"Failed to bind worker gRPC port on {self._host}:{self._configured_port}"
            )
        self._bound_port = int(bound)
        server.start()
        self._server = server

    def stop(self, grace: float = 2.0) -> None:
        if self._server is None:
            return
        stop_ev = self._server.stop(grace)
        stop_ev.wait(timeout=max(grace, 0.0) + 1.0)
        self._server = None

    def wait_for_termination(self) -> None:
        if self._server is not None:
            self._server.wait_for_termination()

    def create_peer_client(self, target: PeerTarget) -> WorkerClient:
        return GrpcWorkerClient(target)


GrpcWorkerTransport = GrpcWorkerServerTransport

__all__ = [
    "ActiveWorkerHandler",
    "GrpcTlsConfig",
    "GrpcWorkerClient",
    "GrpcWorkerClientPool",
    "GrpcWorkerServerTransport",
    "GrpcWorkerTransport",
    "P2PConfig",
    "PeerTarget",
    "TransportError",
    "WorkerClient",
    "WorkerClientPool",
    "WorkerServerTransport",
    "bind_coordinator_server_port",
    "create_coordinator_channel",
]
