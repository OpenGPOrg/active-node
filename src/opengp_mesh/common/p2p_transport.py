"""py-libp2p transport for OpenGP Active Mesh (/opengp/active/1.0.0, TLS 1.3, Relay v2, DCUtR)."""

from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import queue
import struct
import tempfile
import threading
import time
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, TypeVar

import libp2p
from libp2p.crypto.ed25519 import Ed25519PrivateKey, create_new_key_pair
from libp2p.crypto.keys import KeyPair
from libp2p.host.autonat.autonat import AutoNATService
from libp2p.peer.id import ID
from libp2p.peer.peerinfo import info_from_p2p_addr
from libp2p.relay.circuit_v2.config import RelayConfig, RelayRole
from libp2p.relay.circuit_v2.dcutr import DCUtRProtocol
from libp2p.relay.circuit_v2.protocol import CircuitV2Protocol, PROTOCOL_ID as HOP_PROTOCOL_ID
from libp2p.relay.circuit_v2.resources import RelayLimits
from libp2p.relay.circuit_v2.transport import CircuitV2Transport
from libp2p.security.tls.transport import PROTOCOL_ID as TLS_PROTOCOL_ID, TLSTransport
from libp2p.tools.anyio_service import background_trio_service
import multiaddr
import trio

from ..proto import active_mesh_pb2 as pb2
from .config import (
    ASSIGN_TIMEOUT_SEC,
    DEFAULT_RELAY_MAX_CIRCUIT_BYTES,
    DEFAULT_RELAY_MAX_CIRCUIT_CONNS,
    DEFAULT_RELAY_MAX_DURATION_SEC,
    DEFAULT_RELAY_MAX_RESERVATIONS,
    DEFAULT_RELAY_RESERVATION_TTL_SEC,
    FLUSH_TIMEOUT_SEC,
    FORWARD_TIMEOUT_SEC,
    INSPECT_TIMEOUT_SEC,
    P2P_ACTIVE_PROTOCOL,
    P2P_MAX_FRAME_BYTES,
    RESET_TIMEOUT_SEC,
    RESTORE_TIMEOUT_SEC,
    RUN_PROMPT_TIMEOUT_SEC,
    STATE_TIMEOUT_SEC,
)
from .models import PeerTarget
from .transport import (
    ActiveWorkerHandler,
    P2PConfig,
    TransportError,
    WorkerClient,
    WorkerClientPool,
    WorkerServerTransport,
)

logger = logging.getLogger("ActiveP2P")

_ED25519_SEED_LEN = 32
_HEADER_STRUCT = struct.Struct("!I")
_WRITE_CHUNK_SIZE = 256 * 1024  # 256 KiB slices avoid muxer write stalls on large payloads

R = TypeVar("R")
_TResp = TypeVar("_TResp")


def _load_or_create_keypair(key_path: Optional[Path | str] = None) -> KeyPair:
    """Load a persisted 32-byte Ed25519 keypair or create and atomically save one."""
    if not key_path:
        return create_new_key_pair()

    path = Path(key_path).expanduser().resolve()
    if path.is_file():
        raw = path.read_bytes()
        if len(raw) != _ED25519_SEED_LEN:
            raise ValueError(
                f"Invalid Ed25519 key file '{path}': expected {_ED25519_SEED_LEN} bytes, got {len(raw)}"
            )
        priv = Ed25519PrivateKey.from_bytes(raw)
        return KeyPair(private_key=priv, public_key=priv.get_public_key())

    kp = create_new_key_pair()
    raw_seed = kp.private_key.to_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(raw_seed)
            tmp.flush()
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return kp


def _default_relay_limits() -> RelayLimits:
    """High Circuit Relay v2 limits sized for multi-MB activations and 128+ cluster peers."""
    return RelayLimits(
        duration=DEFAULT_RELAY_MAX_DURATION_SEC,
        data=DEFAULT_RELAY_MAX_CIRCUIT_BYTES,
        max_circuit_conns=DEFAULT_RELAY_MAX_CIRCUIT_CONNS,
        max_reservations=DEFAULT_RELAY_MAX_RESERVATIONS,
        reservation_ttl=DEFAULT_RELAY_RESERVATION_TTL_SEC,
    )


async def _read_exact(stream: Any, n: int) -> bytes:
    if n < 0:
        raise ValueError(f"Cannot read negative byte count: {n}")
    if n == 0:
        return b""

    chunks: List[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = await stream.read(remaining)
        if not chunk:
            raise EOFError(f"Unexpected stream EOF with {remaining} of {n} bytes remaining")
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


async def _write_frame(
    stream: Any,
    frame: pb2.RpcFrame,
    max_bytes: int = P2P_MAX_FRAME_BYTES,
) -> None:
    raw = frame.SerializeToString()
    if len(raw) > max_bytes:
        raise TransportError(
            "INVALID_ARGUMENT",
            f"Outbound RpcFrame size {len(raw)} exceeds limit {max_bytes}",
        )
    await stream.write(_HEADER_STRUCT.pack(len(raw)))
    view = memoryview(raw)
    for offset in range(0, len(raw), _WRITE_CHUNK_SIZE):
        await stream.write(bytes(view[offset : offset + _WRITE_CHUNK_SIZE]))


async def _read_frame(
    stream: Any,
    max_bytes: int = P2P_MAX_FRAME_BYTES,
) -> pb2.RpcFrame:
    header = await _read_exact(stream, _HEADER_STRUCT.size)
    (length,) = _HEADER_STRUCT.unpack(header)
    if length == 0:
        raise TransportError("INVALID_ARGUMENT", "Received zero-length RpcFrame")
    if length > max_bytes:
        raise TransportError(
            "INVALID_ARGUMENT",
            f"Inbound RpcFrame size {length} exceeds limit {max_bytes}",
        )
    body = await _read_exact(stream, length)
    return pb2.RpcFrame.FromString(body)


def _split_addrs_direct_first(addrs: Sequence[str]) -> List[str]:
    direct: List[str] = []
    circuit: List[str] = []
    seen: set[str] = set()
    for raw in addrs:
        cleaned = (raw or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        if "/p2p-circuit" in cleaned:
            circuit.append(cleaned)
        else:
            direct.append(cleaned)
    return direct + circuit


class _TrioLoopRunner:
    """Dedicated daemon thread owning trio.run() for py-libp2p hosts."""

    def __init__(self, name: str = "opengp-p2p") -> None:
        self._name = name
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._token: Optional[trio.lowlevel.TrioToken] = None
        self._stop_event: Optional[trio.Event] = None
        self._running = False

    @property
    def token(self) -> Optional[trio.lowlevel.TrioToken]:
        with self._lock:
            return self._token

    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                self._running
                and self._token is not None
                and self._thread is not None
                and self._thread.is_alive()
            )

    def start(self, lifecycle_cm_factory: Any, startup_timeout: float = 20.0) -> Any:
        with self._lock:
            if self._running:
                raise RuntimeError(f"TrioLoopRunner '{self._name}' is already running")
            ready_q: queue.Queue[Tuple[str, Any]] = queue.Queue(maxsize=1)

            def _entry() -> None:
                async def _main() -> None:
                    self._token = trio.lowlevel.current_trio_token()
                    self._stop_event = trio.Event()
                    try:
                        async with trio.open_nursery() as nursery:
                            async with lifecycle_cm_factory(nursery) as state:
                                ready_q.put(("ok", state))
                                await self._stop_event.wait()
                            nursery.cancel_scope.cancel()
                    except BaseException as exc:
                        if ready_q.empty():
                            ready_q.put(("err", exc))
                        else:
                            raise

                try:
                    trio.run(_main)
                except BaseException as exc:
                    if ready_q.empty():
                        ready_q.put(("err", exc))

            thread = threading.Thread(target=_entry, name=self._name, daemon=True)
            self._thread = thread
            self._running = True
            thread.start()

        try:
            kind, payload = ready_q.get(timeout=startup_timeout)
        except queue.Empty as exc:
            self.stop(timeout=2.0)
            raise TimeoutError(
                f"Timed out after {startup_timeout}s waiting for '{self._name}' startup"
            ) from exc

        if kind == "err":
            self.stop(timeout=2.0)
            raise payload
        return payload

    def run(
        self,
        coro_fn: Callable[..., Awaitable[R]],
        *args: Any,
        timeout: Optional[float] = None,
    ) -> R:
        with self._lock:
            token = self._token
            thread = self._thread
            running = self._running

        if not running or token is None or thread is None or not thread.is_alive():
            raise TransportError("UNAVAILABLE", f"TrioLoopRunner '{self._name}' is not running")

        if timeout is None:
            return trio.from_thread.run(coro_fn, *args, trio_token=token)

        async def _bounded() -> R:
            try:
                with trio.fail_after(float(timeout)):
                    return await coro_fn(*args)
            except trio.TooSlowError as exc:
                raise TransportError(
                    "DEADLINE_EXCEEDED", f"P2P operation timed out after {timeout}s", exc
                ) from exc

        return trio.from_thread.run(_bounded, trio_token=token)

    def run_sync(self, fn: Callable[..., R], *args: Any) -> R:
        with self._lock:
            token = self._token
            thread = self._thread
            running = self._running

        if not running or token is None or thread is None or not thread.is_alive():
            raise TransportError("UNAVAILABLE", f"TrioLoopRunner '{self._name}' is not running")

        return trio.from_thread.run_sync(fn, *args, trio_token=token)

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            token = self._token
            stop_event = self._stop_event
            thread = self._thread
            self._running = False

        if token is not None and stop_event is not None:
            try:
                trio.from_thread.run_sync(stop_event.set, trio_token=token)
            except (trio.RunFinishedError, RuntimeError):
                pass

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

        with self._lock:
            self._token = None
            self._stop_event = None
            self._thread = None


@dataclass(frozen=True)
class _UnarySpec:
    req_cls: Any
    fn_name: str


_UNARY_RPC_SPECS: Dict[str, _UnarySpec] = {
    "InspectModel": _UnarySpec(pb2.InspectModelRequest, "handle_inspect_model"),
    "AssignStage": _UnarySpec(pb2.AssignStageRequest, "handle_assign_stage"),
    "ForwardActivation": _UnarySpec(pb2.ActivationPacketMsg, "handle_forward_activation"),
    "ResetSession": _UnarySpec(pb2.ResetSessionRequest, "handle_reset_session"),
    "UnloadStage": _UnarySpec(pb2.UnloadStageRequest, "handle_unload_stage"),
    "GetStageState": _UnarySpec(pb2.StageStateRequest, "handle_get_stage_state"),
    "FlushCheckpoint": _UnarySpec(pb2.FlushCheckpointRequest, "handle_flush_checkpoint"),
    "RestoreStage": _UnarySpec(pb2.RestoreStageRequest, "handle_restore_stage"),
    "UpdateNextPeer": _UnarySpec(pb2.UpdateNextPeerRequest, "handle_update_next_peer"),
}


class _CircuitRegistryShim:
    """Dict-like shim preventing py-libp2p 0.8.3 _active_relays peer-ID collisions."""

    def __init__(self, live_circuits: Dict[Tuple[int, int], Tuple[Any, Any]]) -> None:
        self._live_circuits = live_circuits

    def __setitem__(self, _key: Any, _value: Any) -> None:
        return None

    def __contains__(self, _key: Any) -> bool:
        return False

    def values(self) -> List[Tuple[Any, Any]]:
        return list(self._live_circuits.values())

    def clear(self) -> None:
        self._live_circuits.clear()


class _SafeCircuitV2Protocol(CircuitV2Protocol):
    """CircuitV2Protocol subclass isolating teardown to each circuit's own stream pair."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._live_circuits: Dict[Tuple[int, int], Tuple[Any, Any]] = {}
        self._active_relays = _CircuitRegistryShim(self._live_circuits)  # type: ignore[assignment]

    async def _relay_data(
        self,
        src_stream: Any,
        dst_stream: Any,
        peer_id: Any,
        deadline: Optional[float] = None,
        circuit_data_limit: Optional[List[int]] = None,
    ) -> None:
        a, b = id(src_stream), id(dst_stream)
        pair_key = (a, b) if a <= b else (b, a)
        self._live_circuits[pair_key] = (src_stream, dst_stream)
        try:
            await super()._relay_data(
                src_stream,
                dst_stream,
                peer_id,
                deadline=deadline,
                circuit_data_limit=circuit_data_limit,
            )
        finally:
            self._live_circuits.pop(pair_key, None)
            with trio.CancelScope(shield=True):
                await self._close_stream(src_stream)
                await self._close_stream(dst_stream)


class ActiveP2PNode:
    """Manages one py-libp2p Host with TLS 1.3, Circuit Relay v2, DCUtR, AutoNAT, and /opengp/active/1.0.0."""

    def __init__(
        self,
        config: P2PConfig,
        handler: Optional[ActiveWorkerHandler] = None,
        name: str = "opengp-p2p",
        protocol_id: str = P2P_ACTIVE_PROTOCOL,
        max_frame_bytes: int = P2P_MAX_FRAME_BYTES,
    ) -> None:
        self.config = config
        self._handler = handler
        self.protocol_id = protocol_id
        self.max_frame_bytes = int(max_frame_bytes)
        self._runner = _TrioLoopRunner(name=name)

        self._host: Optional[Any] = None
        self._relay_protocol: Optional[CircuitV2Protocol] = None
        self._circuit_transport: Optional[CircuitV2Transport] = None
        self._dcutr: Optional[DCUtRProtocol] = None
        self._autonat: Optional[AutoNATService] = None
        self._nursery: Optional[trio.Nursery] = None

        self._peer_id: str = ""
        self._listen_addrs: List[str] = []
        self._relayed_addrs: List[str] = []
        self._bound_tcp_port: int = 0

    @property
    def is_running(self) -> bool:
        return self._runner.is_running and self._host is not None

    @property
    def peer_id(self) -> str:
        return self._peer_id

    @property
    def bound_tcp_port(self) -> int:
        return self._bound_tcp_port

    @property
    def listen_addrs(self) -> List[str]:
        return list(self._listen_addrs)

    @property
    def relayed_addrs(self) -> List[str]:
        return list(self._relayed_addrs)

    @property
    def all_addrs(self) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()
        for addr in self._listen_addrs + self._relayed_addrs:
            if addr not in seen:
                seen.add(addr)
                out.append(addr)
        return out

    @property
    def primary_addr(self) -> str:
        addrs = self.all_addrs
        return addrs[0] if addrs else ""

    def _build_listen_maddrs(self) -> List[multiaddr.Multiaddr]:
        if self.config.disable_direct_listen or int(self.config.listen_port) < 0:
            return []
        return [
            multiaddr.Multiaddr(
                f"/ip4/{self.config.listen_host}/tcp/{int(self.config.listen_port)}"
            )
        ]

    def _compute_advertised_listen_addrs(self, host: Any) -> Tuple[List[str], int]:
        raw_addrs = [str(a) for a in host.get_addrs()]
        bound_port = 0
        for raw in raw_addrs:
            try:
                val = multiaddr.Multiaddr(raw).value_for_protocol("tcp")
                if val is not None:
                    bound_port = int(val)
                    break
            except Exception:
                continue

        adv = (self.config.advertise_host or "").strip()
        if not adv and self.config.listen_host in ("0.0.0.0", "::", ""):
            adv = "127.0.0.1"
        if not adv or adv == self.config.listen_host:
            return raw_addrs, bound_port

        src_prefix = f"/ip4/{self.config.listen_host}/"
        dst_prefix = f"/ip4/{adv}/"
        return [a.replace(src_prefix, dst_prefix, 1) for a in raw_addrs], bound_port

    @staticmethod
    def _has_live_connection(host: Any, pid: ID) -> bool:
        try:
            conns = host.get_network().get_connections(pid)
            return any(not getattr(c, "is_closed", False) for c in conns)
        except Exception:
            try:
                conns = host.get_network().connections.get(pid) or []
                return any(not getattr(c, "is_closed", False) for c in conns)
            except Exception:
                return False

    async def _handle_active_stream(self, stream: Any) -> None:
        if self._handler is None:
            with trio.CancelScope(shield=True):
                try:
                    await stream.close()
                except Exception:
                    pass
            return

        try:
            req_frame = await _read_frame(stream, max_bytes=self.max_frame_bytes)
            method = req_frame.method

            if method == "RunPrompt":
                await self._handle_run_prompt_stream(stream, req_frame.payload)
                return

            spec = _UNARY_RPC_SPECS.get(method)
            if spec is None:
                resp_frame = pb2.RpcFrame(
                    method=method,
                    is_end=True,
                    error_code="INVALID_ARGUMENT",
                    error=f"Unknown ActiveWorkerService method '{method}'",
                )
            else:
                try:
                    req_msg = spec.req_cls.FromString(req_frame.payload)
                    fn = getattr(self._handler, spec.fn_name)
                    resp_msg = await trio.to_thread.run_sync(fn, req_msg)
                    resp_frame = pb2.RpcFrame(
                        method=method,
                        payload=resp_msg.SerializeToString(),
                        is_end=True,
                    )
                except TransportError as exc:
                    resp_frame = pb2.RpcFrame(
                        method=method,
                        is_end=True,
                        error_code=exc.code,
                        error=exc.message,
                    )
                except Exception as exc:
                    logger.exception("Active P2P handler '%s' raised error", method)
                    resp_frame = pb2.RpcFrame(
                        method=method,
                        is_end=True,
                        error_code="INTERNAL",
                        error=str(exc),
                    )
            await _write_frame(stream, resp_frame, max_bytes=self.max_frame_bytes)
        except TransportError as exc:
            try:
                await _write_frame(
                    stream,
                    pb2.RpcFrame(is_end=True, error_code=exc.code, error=exc.message),
                    max_bytes=self.max_frame_bytes,
                )
            except Exception:
                pass
        except EOFError:
            pass
        except Exception as exc:
            logger.debug("Inbound P2P stream closed with error: %s", exc)
        finally:
            with trio.CancelScope(shield=True):
                try:
                    await stream.close()
                except Exception:
                    pass

    async def _handle_run_prompt_stream(self, stream: Any, raw_payload: bytes) -> None:
        assert self._handler is not None
        req_msg = pb2.RunPromptRequest.FromString(raw_payload)
        token = trio.lowlevel.current_trio_token()
        send_ch, recv_ch = trio.open_memory_channel(64)
        cancel_ev = threading.Event()
        handler = self._handler

        def _producer() -> None:
            try:
                for chunk in handler.handle_run_prompt(
                    req_msg, is_active=lambda: not cancel_ev.is_set()
                ):
                    if cancel_ev.is_set():
                        break
                    trio.from_thread.run(
                        send_ch.send,
                        ("chunk", chunk),
                        trio_token=token,
                    )
            except BaseException as exc:
                if not cancel_ev.is_set():
                    try:
                        trio.from_thread.run(
                            send_ch.send,
                            ("error", exc),
                            trio_token=token,
                        )
                    except Exception:
                        pass
            finally:
                try:
                    trio.from_thread.run_sync(send_ch.close, trio_token=token)
                except Exception:
                    pass

        async def _sender() -> None:
            try:
                async for kind, item in recv_ch:
                    if kind == "chunk":
                        chunk = item
                        await _write_frame(
                            stream,
                            pb2.RpcFrame(
                                method="RunPrompt",
                                payload=chunk.SerializeToString(),
                                is_end=bool(chunk.is_final),
                            ),
                            max_bytes=self.max_frame_bytes,
                        )
                        if chunk.is_final:
                            break
                    elif kind == "error":
                        await _write_frame(
                            stream,
                            pb2.RpcFrame(
                                method="RunPrompt",
                                is_end=True,
                                error_code="INTERNAL",
                                error=str(item),
                            ),
                            max_bytes=self.max_frame_bytes,
                        )
                        break
            except Exception as exc:
                logger.debug("RunPrompt P2P stream sender stopped: %s", exc)
            finally:
                cancel_ev.set()
                try:
                    recv_ch.close()
                except Exception:
                    pass

        async with trio.open_nursery() as nursery:
            nursery.start_soon(_sender)
            await trio.to_thread.run_sync(_producer)

    async def _purge_closed_connections_async(self, pid: ID) -> None:
        """Purge stale closed Swarm connections so BasicHost.connect() won't short-circuit."""
        if self._host is None or self._has_live_connection(self._host, pid):
            return
        try:
            conns = self._host.get_network().get_connections(pid)
        except Exception:
            conns = []
        if conns:
            await self._disconnect_quietly(pid)

    async def _connect_multiaddr_async(self, addr_str: str) -> ID:
        assert self._host is not None
        ma = multiaddr.Multiaddr(addr_str)
        if self._circuit_transport is not None and self._circuit_transport.can_dial(ma):
            relay_ma, target_id = self._circuit_transport.parse_circuit_ma(ma)
            if str(target_id) == self._peer_id:
                raise TransportError("INVALID_ARGUMENT", "Cannot dial own peer_id")
            relay_pinfo = info_from_p2p_addr(relay_ma)
            if str(relay_pinfo.peer_id) == self._peer_id:
                raise TransportError(
                    "UNAVAILABLE",
                    f"Peer {target_id} is not connected to coordinator relay {self._peer_id}",
                )
            if not self._has_live_connection(self._host, relay_pinfo.peer_id):
                await self._purge_closed_connections_async(relay_pinfo.peer_id)
                await self._host.connect(relay_pinfo)
            peerstore = self._host.get_peerstore()
            peerstore.add_addrs(target_id, [ma], ttl=3600)
            if not self._has_live_connection(self._host, target_id):
                await self._purge_closed_connections_async(target_id)
                await self._circuit_transport.dial(ma)
            return target_id

        pinfo = info_from_p2p_addr(ma)
        target_id = pinfo.peer_id
        if str(target_id) == self._peer_id:
            raise TransportError("INVALID_ARGUMENT", "Cannot dial own peer_id")
        if not self._has_live_connection(self._host, target_id):
            await self._purge_closed_connections_async(target_id)
            peerstore = self._host.get_peerstore()
            try:
                peerstore.clear_addrs(target_id)
            except Exception:
                pass
            await self._host.connect(pinfo)
        return target_id

    async def _ensure_connected_async(
        self,
        pid: ID,
        target_addrs: Optional[Sequence[str]] = None,
    ) -> None:
        assert self._host is not None
        if self._has_live_connection(self._host, pid):
            return

        explicit_ordered = _split_addrs_direct_first(target_addrs or ())
        stored_raw: List[str] = []
        try:
            pid_str = str(pid)
            for ma in self._host.get_peerstore().addrs(pid):
                s = str(ma)
                if f"/p2p/{pid_str}" not in s:
                    s = f"{s}/p2p/{pid_str}"
                stored_raw.append(s)
        except Exception:
            pass
        stored_ordered = _split_addrs_direct_first(stored_raw)

        candidates: List[str] = []
        seen: set[str] = set()
        for addr in explicit_ordered + stored_ordered:
            if addr not in seen:
                seen.add(addr)
                candidates.append(addr)

        if not candidates:
            raise TransportError("UNAVAILABLE", f"No reachable multiaddrs for peer {pid}")

        last_exc: Optional[Exception] = None
        for addr_str in candidates:
            try:
                await self._connect_multiaddr_async(addr_str)
                if self._has_live_connection(self._host, pid):
                    return
            except TransportError as exc:
                last_exc = exc
            except Exception as exc:
                last_exc = exc

        if isinstance(last_exc, TransportError):
            raise TransportError("UNAVAILABLE", last_exc.message, last_exc) from last_exc
        raise TransportError(
            "UNAVAILABLE", f"Failed dialing peer {pid}: {last_exc}"
        ) from last_exc

    async def _reserve_relay_async(self, relay_addr_str: str) -> str:
        assert self._host is not None
        assert self._circuit_transport is not None
        assert self._nursery is not None

        relay_ma = multiaddr.Multiaddr(relay_addr_str)
        relay_pinfo = info_from_p2p_addr(relay_ma)
        if not self._has_live_connection(self._host, relay_pinfo.peer_id):
            await self._purge_closed_connections_async(relay_pinfo.peer_id)
            await self._host.connect(relay_pinfo)

        circuit_addr = f"{relay_addr_str}/p2p-circuit/p2p/{self._peer_id}"
        stream = await self._host.new_stream(relay_pinfo.peer_id, [HOP_PROTOCOL_ID])
        try:
            ok = await self._circuit_transport.reserve(
                stream, relay_pinfo.peer_id, self._nursery
            )
        finally:
            try:
                await stream.close()
            except Exception:
                pass

        if not ok:
            raise RuntimeError(f"Relay reservation rejected by {relay_addr_str}")

        if circuit_addr not in self._relayed_addrs:
            self._relayed_addrs.append(circuit_addr)
        return circuit_addr

    async def _disconnect_quietly(self, pid: ID, clear_addrs: bool = False) -> None:
        if self._host is None:
            return
        with trio.CancelScope(shield=True):
            try:
                await self._host.disconnect(pid)
            except Exception:
                pass
            if clear_addrs:
                try:
                    self._host.get_peerstore().clear_addrs(pid)
                except Exception:
                    pass

    def start(self, startup_timeout: float = 20.0) -> None:
        if self.is_running:
            return

        @asynccontextmanager
        async def _lifecycle(nursery: trio.Nursery):
            kp = _load_or_create_keypair(self.config.key_path)
            sec_opt = {TLS_PROTOCOL_ID: TLSTransport(libp2p_keypair=kp)}
            host = libp2p.new_host(
                key_pair=kp,
                sec_opt=sec_opt,
                psk=self.config.psk,
            )

            limits = _default_relay_limits()
            allow_hop = bool(self.config.enable_relay_hop)
            roles = RelayRole.STOP | RelayRole.CLIENT
            if allow_hop:
                roles |= RelayRole.HOP
            relay_config = RelayConfig(
                roles=roles,
                limits=limits,
                reservation_ttl=limits.reservation_ttl,
                max_circuit_duration=limits.duration,
                max_circuit_bytes=limits.data,
            )
            relay_protocol = _SafeCircuitV2Protocol(host, limits=limits, allow_hop=allow_hop)
            circuit_transport = CircuitV2Transport(host, relay_protocol, relay_config)

            dcutr = DCUtRProtocol(host) if self.config.enable_dcutr else None
            autonat = (
                AutoNATService(host, serve=allow_hop) if self.config.enable_autonat else None
            )

            if self._handler is not None:
                host.set_stream_handler(self.protocol_id, self._handle_active_stream)

            listen_maddrs = self._build_listen_maddrs()
            async with AsyncExitStack() as stack:
                await stack.enter_async_context(host.run(listen_addrs=listen_maddrs))
                await stack.enter_async_context(background_trio_service(relay_protocol))
                if dcutr is not None:
                    await stack.enter_async_context(background_trio_service(dcutr))

                self._host = host
                self._relay_protocol = relay_protocol
                self._circuit_transport = circuit_transport
                self._dcutr = dcutr
                self._autonat = autonat
                self._nursery = nursery
                self._peer_id = str(host.get_id())
                self._listen_addrs, self._bound_tcp_port = self._compute_advertised_listen_addrs(
                    host
                )
                self._relayed_addrs = []

                for r_addr in self.config.relay_addrs:
                    ep = (r_addr or "").strip()
                    if not ep:
                        continue
                    try:
                        await self._reserve_relay_async(ep)
                    except Exception as exc:
                        logger.warning(
                            "P2P host [%s] relay reservation at %s failed: %s",
                            self._peer_id,
                            ep,
                            exc,
                        )

                logger.info(
                    "ActiveP2PNode started peer_id=%s hop=%s addrs=%s relayed=%s",
                    self._peer_id,
                    allow_hop,
                    self._listen_addrs,
                    self._relayed_addrs,
                )
                try:
                    yield self
                finally:
                    self._host = None
                    self._relay_protocol = None
                    self._circuit_transport = None
                    self._dcutr = None
                    self._autonat = None
                    self._nursery = None

        self._runner.start(_lifecycle, startup_timeout=startup_timeout)

    def stop(self, timeout: float = 5.0) -> None:
        self._runner.stop(timeout=timeout)
        self._listen_addrs = []
        self._relayed_addrs = []
        self._bound_tcp_port = 0

    def ensure_relays(
        self, relay_addrs: Sequence[str], timeout: float = 15.0
    ) -> List[str]:
        if not self.is_running:
            return []

        async def _reserve_all() -> List[str]:
            for raw in relay_addrs:
                ep = (raw or "").strip()
                if not ep:
                    continue
                expected = f"{ep}/p2p-circuit/p2p/{self._peer_id}"
                if expected in self._relayed_addrs:
                    continue
                try:
                    await self._reserve_relay_async(ep)
                except Exception as exc:
                    logger.warning(
                        "P2P host [%s] relay reservation at %s failed: %s",
                        self._peer_id,
                        ep,
                        exc,
                    )
            return list(self._relayed_addrs)

        return self._runner.run(_reserve_all, timeout=timeout)

    def connect_target(self, target: PeerTarget, timeout: float = 15.0) -> None:
        if not target.peer_id:
            raise ValueError("P2P connect_target requires target.peer_id")

        async def _connect() -> None:
            await self._ensure_connected_async(
                ID.from_string(target.peer_id),
                target_addrs=target.peer_addrs,
            )

        self._runner.run(_connect, timeout=timeout)

    def clear_peer_addrs(self, peer_id: str) -> None:
        if not self.is_running or not peer_id:
            return

        def _clear() -> None:
            if self._host is not None:
                try:
                    self._host.get_peerstore().clear_addrs(ID.from_string(peer_id))
                except Exception:
                    pass

        try:
            self._runner.run_sync(_clear)
        except Exception:
            pass

    def disconnect_peer(
        self, peer_id: str, clear_addrs: bool = True, timeout: float = 5.0
    ) -> None:
        if not self.is_running or not peer_id:
            return

        async def _disc() -> None:
            await self._disconnect_quietly(ID.from_string(peer_id), clear_addrs=clear_addrs)

        try:
            self._runner.run(_disc, timeout=timeout)
        except Exception:
            pass

    async def _rpc_call_async(
        self,
        target: PeerTarget,
        method: str,
        payload: bytes,
    ) -> bytes:
        assert self._host is not None
        if not target.peer_id:
            raise TransportError("INVALID_ARGUMENT", "P2P RPC requires target.peer_id")
        pid = ID.from_string(target.peer_id)

        last_exc: Optional[Exception] = None
        for attempt in range(2):
            was_connected = self._has_live_connection(self._host, pid)
            await self._ensure_connected_async(pid, target_addrs=target.peer_addrs)

            try:
                stream = await self._host.new_stream(pid, [self.protocol_id])
            except Exception as exc:
                last_exc = exc
                await self._disconnect_quietly(pid)
                if was_connected and attempt == 0:
                    continue
                raise TransportError(
                    "UNAVAILABLE", f"new_stream failed to {target.peer_id}: {exc}", exc
                ) from exc

            try:
                await _write_frame(
                    stream,
                    pb2.RpcFrame(method=method, payload=payload, is_end=True),
                    max_bytes=self.max_frame_bytes,
                )
                resp_frame = await _read_frame(stream, max_bytes=self.max_frame_bytes)
                if resp_frame.error_code:
                    raise TransportError(resp_frame.error_code, resp_frame.error)
                return resp_frame.payload
            except TransportError:
                raise
            except Exception as exc:
                last_exc = exc
                await self._disconnect_quietly(pid)
                if was_connected and attempt == 0:
                    continue
                raise TransportError(
                    "UNAVAILABLE",
                    f"P2P RPC '{method}' to {target.peer_id} failed: {exc}",
                    exc,
                ) from exc
            finally:
                with trio.CancelScope(shield=True):
                    try:
                        await stream.close()
                    except Exception:
                        pass

        raise TransportError(
            "UNAVAILABLE", f"P2P RPC '{method}' to {target.peer_id} failed: {last_exc}"
        )

    def rpc_call(
        self,
        target: PeerTarget,
        method: str,
        payload: bytes,
        timeout: float = 30.0,
    ) -> bytes:
        return self._runner.run(self._rpc_call_async, target, method, payload, timeout=timeout)

    def rpc_stream(
        self,
        target: PeerTarget,
        method: str,
        payload: bytes,
        timeout: float = RUN_PROMPT_TIMEOUT_SEC,
    ) -> Iterator[bytes]:
        if not target.peer_id:
            raise TransportError("INVALID_ARGUMENT", "P2P RPC stream requires target.peer_id")
        if not self.is_running or self._nursery is None:
            raise TransportError("UNAVAILABLE", "P2P node is not running")

        out_q: queue.Queue[Tuple[str, Any]] = queue.Queue()
        cancel_scope_box: List[Optional[trio.CancelScope]] = [None]
        pid = ID.from_string(target.peer_id)

        async def _stream_task() -> None:
            scope = trio.CancelScope()
            cancel_scope_box[0] = scope
            with scope:
                try:
                    with trio.fail_after(float(timeout)):
                        for attempt in range(2):
                            assert self._host is not None
                            was_connected = self._has_live_connection(self._host, pid)
                            await self._ensure_connected_async(
                                pid, target_addrs=target.peer_addrs
                            )
                            stream: Optional[Any] = None
                            received_any = False
                            try:
                                stream = await self._host.new_stream(pid, [self.protocol_id])
                                await _write_frame(
                                    stream,
                                    pb2.RpcFrame(method=method, payload=payload, is_end=True),
                                    max_bytes=self.max_frame_bytes,
                                )
                                while True:
                                    frame = await _read_frame(
                                        stream, max_bytes=self.max_frame_bytes
                                    )
                                    received_any = True
                                    if frame.error_code:
                                        raise TransportError(frame.error_code, frame.error)
                                    if frame.payload:
                                        out_q.put(("payload", bytes(frame.payload)))
                                    if frame.is_end:
                                        out_q.put(("eof", None))
                                        return
                            except TransportError as exc:
                                out_q.put(("error", exc))
                                return
                            except Exception as exc:
                                await self._disconnect_quietly(pid)
                                if not received_any and was_connected and attempt == 0:
                                    continue
                                out_q.put(
                                    (
                                        "error",
                                        TransportError(
                                            "UNAVAILABLE",
                                            f"P2P RPC stream '{method}' to {target.peer_id} failed: {exc}",
                                            exc,
                                        ),
                                    )
                                )
                                return
                            finally:
                                if stream is not None:
                                    with trio.CancelScope(shield=True):
                                        try:
                                            await stream.close()
                                        except Exception:
                                            pass
                except trio.TooSlowError as exc:
                    out_q.put(
                        (
                            "error",
                            TransportError(
                                "DEADLINE_EXCEEDED",
                                f"P2P RPC stream '{method}' timed out after {timeout}s",
                                exc,
                            ),
                        )
                    )
                except TransportError as exc:
                    out_q.put(("error", exc))
                except Exception as exc:
                    out_q.put(
                        (
                            "error",
                            TransportError(
                                "UNAVAILABLE",
                                f"P2P RPC stream '{method}' failed: {exc}",
                                exc,
                            ),
                        )
                    )

        self._runner.run_sync(self._nursery.start_soon, _stream_task)

        deadline = time.monotonic() + float(timeout)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TransportError(
                        "DEADLINE_EXCEEDED", f"P2P RPC stream '{method}' timed out after {timeout}s"
                    )
                try:
                    kind, item = out_q.get(timeout=min(0.5, remaining))
                except queue.Empty:
                    if not self.is_running:
                        raise TransportError(
                            "UNAVAILABLE", f"P2P host stopped during stream '{method}'"
                        )
                    continue

                if kind == "payload":
                    yield item
                elif kind == "error":
                    raise item
                elif kind == "eof":
                    return
        finally:
            scope = cancel_scope_box[0]
            if scope is not None and self.is_running:
                try:
                    self._runner.run_sync(scope.cancel)
                except Exception:
                    pass


class P2PWorkerClient(WorkerClient):
    """py-libp2p implementation of WorkerClient over /opengp/active/1.0.0."""

    def __init__(self, node: ActiveP2PNode, target: PeerTarget) -> None:
        if not target.peer_id:
            raise ValueError("P2PWorkerClient requires target.peer_id")
        self._node = node
        self.target = target

    def _call_unary(
        self, method: str, request: Any, resp_cls: Any, timeout: float
    ) -> _TResp:
        raw_resp = self._node.rpc_call(
            self.target,
            method,
            request.SerializeToString(),
            timeout=timeout,
        )
        return resp_cls.FromString(raw_resp)

    def inspect_model(
        self, request: pb2.InspectModelRequest, timeout: float = INSPECT_TIMEOUT_SEC
    ) -> pb2.InspectModelResponse:
        return self._call_unary("InspectModel", request, pb2.InspectModelResponse, timeout)

    def assign_stage(
        self, request: pb2.AssignStageRequest, timeout: float = ASSIGN_TIMEOUT_SEC
    ) -> pb2.AssignStageResponse:
        return self._call_unary("AssignStage", request, pb2.AssignStageResponse, timeout)

    def forward_activation(
        self, request: pb2.ActivationPacketMsg, timeout: float = FORWARD_TIMEOUT_SEC
    ) -> pb2.ForwardResult:
        return self._call_unary("ForwardActivation", request, pb2.ForwardResult, timeout)

    def reset_session(
        self, request: pb2.ResetSessionRequest, timeout: float = RESET_TIMEOUT_SEC
    ) -> pb2.SimpleStatus:
        return self._call_unary("ResetSession", request, pb2.SimpleStatus, timeout)

    def unload_stage(
        self, request: pb2.UnloadStageRequest, timeout: float = RESET_TIMEOUT_SEC
    ) -> pb2.SimpleStatus:
        return self._call_unary("UnloadStage", request, pb2.SimpleStatus, timeout)

    def run_prompt(
        self, request: pb2.RunPromptRequest, timeout: float = RUN_PROMPT_TIMEOUT_SEC
    ) -> Iterator[pb2.PromptStreamChunk]:
        for payload in self._node.rpc_stream(
            self.target,
            "RunPrompt",
            request.SerializeToString(),
            timeout=timeout,
        ):
            yield pb2.PromptStreamChunk.FromString(payload)

    def get_stage_state(
        self, request: pb2.StageStateRequest, timeout: float = STATE_TIMEOUT_SEC
    ) -> pb2.StageStateResponse:
        return self._call_unary("GetStageState", request, pb2.StageStateResponse, timeout)

    def flush_checkpoint(
        self, request: pb2.FlushCheckpointRequest, timeout: float = FLUSH_TIMEOUT_SEC
    ) -> pb2.FlushCheckpointResponse:
        return self._call_unary("FlushCheckpoint", request, pb2.FlushCheckpointResponse, timeout)

    def restore_stage(
        self, request: pb2.RestoreStageRequest, timeout: float = RESTORE_TIMEOUT_SEC
    ) -> pb2.RestoreStageResponse:
        return self._call_unary("RestoreStage", request, pb2.RestoreStageResponse, timeout)

    def update_next_peer(
        self, request: pb2.UpdateNextPeerRequest, timeout: float = RESET_TIMEOUT_SEC
    ) -> pb2.SimpleStatus:
        return self._call_unary("UpdateNextPeer", request, pb2.SimpleStatus, timeout)

    def prewarm(self, timeout: float = 10.0) -> None:
        try:
            self._node.connect_target(self.target, timeout=timeout)
        except Exception as exc:
            logger.debug("P2P prewarm to %s did not complete immediately: %s", self.target.peer_id, exc)

    def close(self) -> None:
        # Shared ActiveP2PNode host owns underlying Swarm connections; do not close host per client.
        pass


class P2PWorkerClientPool(WorkerClientPool):
    """Coordinator WorkerClientPool hosting a py-libp2p Bootstrap + high-limit Relay v2 node."""

    transport_name = "p2p"

    def __init__(self, config: Optional[P2PConfig] = None) -> None:
        cfg = config or P2PConfig(
            listen_host="0.0.0.0",
            listen_port=0,
            enable_relay_hop=True,
        )
        cfg.enable_relay_hop = True
        self._config = cfg
        self._node = ActiveP2PNode(
            config=cfg,
            handler=None,
            name="coord-p2p",
        )
        self._lock = threading.Lock()
        self._clients: Dict[str, P2PWorkerClient] = {}

    @property
    def peer_id(self) -> str:
        return self._node.peer_id

    @property
    def p2p_relay_addrs(self) -> List[str]:
        return self._node.listen_addrs

    def start(self) -> None:
        self._node.start()

    def stop(self, grace: float = 2.0) -> None:
        _ = grace
        self.close_all()
        self._node.stop(timeout=5.0)

    def get_client(self, target: PeerTarget) -> WorkerClient:
        key = target.key
        if not key:
            raise ValueError("Worker PeerTarget is empty")
        with self._lock:
            client = self._clients.get(key)
            if client is None or client.target != target:
                client = P2PWorkerClient(self._node, target)
                self._clients[key] = client
            return client

    def reset_client(self, target: PeerTarget) -> None:
        key = target.key
        if key:
            with self._lock:
                self._clients.pop(key, None)
        if target.peer_id:
            # Refresh peerstore multiaddrs without dropping inbound relay-only Swarm links
            self._node.clear_peer_addrs(target.peer_id)

    def close_all(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            client.close()


class P2PWorkerServerTransport(WorkerServerTransport):
    """WorkerServerTransport backed by ActiveP2PNode (/opengp/active/1.0.0, TLS 1.3, Relay v2, DCUtR)."""

    transport_name = "p2p"

    def __init__(
        self,
        handler: ActiveWorkerHandler,
        config: P2PConfig,
        worker_id: str = "worker",
    ) -> None:
        self._config = config
        self._node = ActiveP2PNode(
            config=config,
            handler=handler,
            name=f"worker-p2p-{worker_id}",
        )
        self._stop_ev = threading.Event()

    @property
    def bound_port(self) -> int:
        return self._node.bound_tcp_port

    @property
    def advertise_endpoint(self) -> str:
        return self._node.primary_addr or (f"p2p://{self._node.peer_id}" if self._node.peer_id else "")

    @property
    def peer_id(self) -> str:
        return self._node.peer_id

    @property
    def peer_addrs(self) -> List[str]:
        return self._node.all_addrs

    def ensure_relays(
        self, relay_addrs: Sequence[str], timeout: float = 15.0
    ) -> List[str]:
        return self._node.ensure_relays(relay_addrs, timeout=timeout)

    def start(self) -> None:
        self._stop_ev.clear()
        self._node.start()

    def stop(self, grace: float = 2.0) -> None:
        self._stop_ev.set()
        self._node.stop(timeout=max(3.0, float(grace)))

    def wait_for_termination(self) -> None:
        while self._node.is_running and not self._stop_ev.wait(timeout=0.5):
            pass

    def create_peer_client(self, target: PeerTarget) -> WorkerClient:
        return P2PWorkerClient(self._node, target)


P2PWorkerTransport = P2PWorkerServerTransport

__all__ = [
    "ActiveP2PNode",
    "P2PWorkerClient",
    "P2PWorkerClientPool",
    "P2PWorkerServerTransport",
    "P2PWorkerTransport",
]
