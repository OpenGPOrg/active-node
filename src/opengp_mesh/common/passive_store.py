"""Optional Reed-Solomon passive checkpoint manager with lazy rs_p2p/zfec loading."""

from __future__ import annotations

from array import array
from concurrent import futures
from dataclasses import dataclass, field
import hashlib
import logging
import math
import os
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

from ..proto import active_mesh_pb2 as pb2
from .config import (
    DEFAULT_CHECKPOINT_DTYPE,
    DEFAULT_CHECKPOINT_INTERVAL,
    DEFAULT_RS_K,
    DEFAULT_RS_M,
    FLUSH_TIMEOUT_SEC,
)

logger = logging.getLogger("PassiveCheckpoint")

_MAX_FAILED_TAIL_RAM_BYTES = 64 * 1024 * 1024  # 64 MiB cap on failed segments kept in RAM
_MAX_FLUSH_TAIL_RPC_BYTES = 32 * 1024 * 1024   # 32 MiB cap for inline gRPC tail payload

_cached_rs_p2p: Optional[Any] = None


def load_rs_p2p() -> Any:
    """Lazily import rs_p2p (and zfec), locating sibling reed-solomon/src if needed."""
    global _cached_rs_p2p
    if _cached_rs_p2p is not None:
        return _cached_rs_p2p

    try:
        import rs_p2p  # type: ignore

        _cached_rs_p2p = rs_p2p
        return rs_p2p
    except ModuleNotFoundError as exc:
        if exc.name == "zfec":
            raise ImportError(
                "Passive checkpoint storage requires 'zfec'. Install it with:\n"
                "  uv pip install zfec"
            ) from exc

    env_dir = os.environ.get("RS_P2P_DIR")
    candidates: List[Path] = []
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        candidates.extend([p, p / "src"])
    candidates.append(Path(__file__).resolve().parents[4] / "reed-solomon" / "src")

    for cand in candidates:
        if (cand / "rs_p2p" / "__init__.py").is_file():
            cand_str = str(cand)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            try:
                import rs_p2p  # type: ignore

                _cached_rs_p2p = rs_p2p
                return rs_p2p
            except ModuleNotFoundError as exc:
                if exc.name == "zfec":
                    raise ImportError(
                        "Passive checkpoint storage requires 'zfec'. Install it with:\n"
                        "  uv pip install zfec"
                    ) from exc
                raise

    tried = ", ".join(str(c) for c in candidates)
    raise ImportError(
        f"Unable to locate 'rs_p2p' package (searched sys.path and [{tried}]). "
        "Set RS_P2P_DIR or install reed-solomon in PYTHONPATH."
    )


class CheckpointError(RuntimeError):
    """Base error for checkpoint restoration failures."""

    error_code = "CHECKPOINT_ERROR"


class CheckpointMissingError(CheckpointError):
    """Raised when a checkpoint manifest or >=k shards cannot be retrieved."""

    error_code = "CHECKPOINT_MISSING"


class CheckpointCorruptError(CheckpointError):
    """Raised when retrieved checkpoint data fails integrity or schema checks."""

    error_code = "CHECKPOINT_CORRUPT"


@dataclass
class PassiveStorageConfig:
    """Configuration for optional Reed-Solomon passive checkpointing."""

    enabled: bool = False
    seed_endpoints: List[str] = field(default_factory=list)
    rs_k: int = DEFAULT_RS_K
    rs_m: int = DEFAULT_RS_M
    checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL
    checkpoint_dtype: str = DEFAULT_CHECKPOINT_DTYPE

    def validate(self) -> None:
        self.seed_endpoints = [ep.strip() for ep in self.seed_endpoints if ep and ep.strip()]
        self.checkpoint_dtype = (self.checkpoint_dtype or DEFAULT_CHECKPOINT_DTYPE).strip().lower()
        if self.checkpoint_dtype not in ("f32", "f16"):
            raise ValueError(
                f"Invalid checkpoint_dtype '{self.checkpoint_dtype}'; expected 'f32' or 'f16'"
            )
        if not self.enabled:
            return
        if not self.seed_endpoints:
            raise ValueError("Passive storage is enabled but seed_endpoints is empty")
        if self.rs_k < 1 or self.rs_m < 1 or (self.rs_k + self.rs_m) > 256:
            raise ValueError(
                f"Invalid Reed-Solomon parameters rs_k={self.rs_k}, rs_m={self.rs_m}"
            )
        if self.checkpoint_interval < 1:
            raise ValueError(
                f"checkpoint_interval must be >= 1, got {self.checkpoint_interval}"
            )

    def to_proto(self) -> pb2.PassiveStorageConfigMsg:
        return pb2.PassiveStorageConfigMsg(
            enabled=bool(self.enabled),
            seed_endpoints=list(self.seed_endpoints),
            rs_k=int(self.rs_k),
            rs_m=int(self.rs_m),
            checkpoint_interval=int(self.checkpoint_interval),
            checkpoint_dtype=str(self.checkpoint_dtype),
        )

    @classmethod
    def from_proto(cls, msg: Optional[pb2.PassiveStorageConfigMsg]) -> "PassiveStorageConfig":
        if msg is None or not msg.enabled:
            return cls(enabled=False)
        cfg = cls(
            enabled=True,
            seed_endpoints=list(msg.seed_endpoints),
            rs_k=int(msg.rs_k) if msg.rs_k > 0 else DEFAULT_RS_K,
            rs_m=int(msg.rs_m) if msg.rs_m > 0 else DEFAULT_RS_M,
            checkpoint_interval=(
                int(msg.checkpoint_interval)
                if msg.checkpoint_interval > 0
                else DEFAULT_CHECKPOINT_INTERVAL
            ),
            checkpoint_dtype=(msg.checkpoint_dtype or DEFAULT_CHECKPOINT_DTYPE).strip().lower(),
        )
        cfg.validate()
        return cfg


@dataclass
class FlushResult:
    """Result returned by CheckpointManager.flush()."""

    ok: bool
    error: str = ""
    checkpoint_ids: List[str] = field(default_factory=list)
    passive_covered_tokens: int = 0
    complete_on_passive: bool = True
    tail_bytes: bytes = b""
    tail_dtype: str = "f32"
    tail_pos_ids: List[int] = field(default_factory=list)


def validate_finite_f32(raw_bytes: bytes, label: str = "activation") -> None:
    """Validate that an FP32 little-endian buffer has valid alignment and finite floats."""
    if len(raw_bytes) % 4 != 0:
        raise CheckpointCorruptError(
            f"Corrupt {label}: FP32 byte length {len(raw_bytes)} is not divisible by 4"
        )
    if not raw_bytes:
        return
    arr = array("f")
    arr.frombytes(raw_bytes)
    if sys.byteorder != "little":
        arr.byteswap()
    for idx, val in enumerate(arr):
        if not math.isfinite(val):
            raise CheckpointCorruptError(
                f"Corrupt {label}: non-finite float value {val!r} at element {idx}"
            )


def f16_bytes_to_f32_bytes(native: Any, raw_bytes: bytes, n_tokens: int, d_model: int) -> bytes:
    """Convert raw FP16 activation bytes [n_tokens, d_model] into FP32 bytes using native helper."""
    pkt = native.ActivationPacket.from_bytes(
        data=raw_bytes,
        pos_ids=list(range(n_tokens)),
        n_tokens=n_tokens,
        d_model=d_model,
        next_layer=0,
        final_norm_applied=False,
        is_f16=True,
    )
    return bytes(pkt.hidden_states_bytes)


def validate_raw_hidden_bytes(
    raw_bytes: bytes,
    dtype: str,
    n_tokens: int,
    d_model: int,
    native: Any,
    label: str = "raw_hidden_states",
) -> None:
    """Validate exact byte size and finiteness for FP32 or FP16 activation payload."""
    dtype_norm = (dtype or "f32").strip().lower()
    if dtype_norm not in ("f32", "f16"):
        raise CheckpointCorruptError(f"Unsupported dtype '{dtype}' for {label}")
    elem_size = 2 if dtype_norm == "f16" else 4
    expected_len = int(n_tokens) * int(d_model) * elem_size
    if len(raw_bytes) != expected_len:
        raise CheckpointCorruptError(
            f"Corrupt {label}: expected {expected_len} bytes ({n_tokens}x{d_model} {dtype_norm}), "
            f"got {len(raw_bytes)}"
        )
    if dtype_norm == "f32":
        validate_finite_f32(raw_bytes, label=label)
    else:
        f32_bytes = f16_bytes_to_f32_bytes(native, raw_bytes, n_tokens, d_model)
        validate_finite_f32(f32_bytes, label=label)


class CheckpointManager:
    """Manages async rs_p2p checkpointing and validated restoration for one stage."""

    def __init__(
        self,
        config: PassiveStorageConfig,
        worker_id: str,
        session_id: str,
        layer_end: int,
    ) -> None:
        config.validate()
        if not config.enabled:
            raise ValueError("CheckpointManager requires PassiveStorageConfig(enabled=True)")

        self.config = config
        self.worker_id = worker_id
        self.session_id = session_id
        self.layer_end = int(layer_end)

        self._rs_p2p = load_rs_p2p()
        self._client: Optional[Any] = None
        self._client_lock = threading.Lock()
        self._ensure_client()

        self._lock = threading.RLock()
        self._run_tag: str = uuid.uuid4().hex[:8]
        self._seg_idx: int = 0
        self._expected_next_pos: int = 0
        self._d_model: int = 0
        self._pending_buf = bytearray()
        self._pending_pos_ids: List[int] = []
        self._segments: Dict[int, Dict[str, Any]] = {}
        self._pool = futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"ckpt-{worker_id}",
        )
        self._closed = False

    def _ensure_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                client_id = f"active_{self.worker_id}_{uuid.uuid4().hex[:6]}"
                self._client = self._rs_p2p.ActiveNodeClient(
                    seed_endpoints=list(self.config.seed_endpoints),
                    client_node_id=client_id,
                )
            return self._client

    def record_packet(self, pkt: Any) -> None:
        """Buffer an outgoing ActivationPacket and asynchronously offload segments."""
        dtype = self.config.checkpoint_dtype
        raw_bytes = pkt.hidden_states_f16_bytes() if dtype == "f16" else pkt.hidden_states_bytes
        pos_ids = [int(p) for p in pkt.pos_ids]
        d_model = int(pkt.d_model)
        n_tokens = int(pkt.n_tokens)

        if n_tokens <= 0 or len(pos_ids) != n_tokens or d_model <= 0:
            raise ValueError(
                f"Invalid packet dimensions for checkpointing: n_tokens={n_tokens}, "
                f"len(pos_ids)={len(pos_ids)}, d_model={d_model}"
            )
        elem_size = 2 if dtype == "f16" else 4
        if len(raw_bytes) != n_tokens * d_model * elem_size:
            raise ValueError(
                f"Packet byte length {len(raw_bytes)} does not match "
                f"{n_tokens}*{d_model}*{elem_size}"
            )

        with self._lock:
            if self._closed:
                return
            expected_positions = list(
                range(self._expected_next_pos, self._expected_next_pos + n_tokens)
            )
            if pos_ids != expected_positions:
                raise ValueError(
                    f"Non-contiguous pos_ids in checkpoint buffer on '{self.worker_id}': "
                    f"expected {expected_positions}, got {pos_ids}"
                )
            if self._d_model == 0:
                self._d_model = d_model
            elif self._d_model != d_model:
                raise ValueError(
                    f"d_model mismatch in checkpoint buffer: {self._d_model} != {d_model}"
                )

            self._pending_buf.extend(raw_bytes)
            self._pending_pos_ids.extend(pos_ids)
            self._expected_next_pos += n_tokens

            # Segment 0 (prefill) uploads immediately; subsequent decode tokens batch by interval
            if self._seg_idx == 0 or len(self._pending_pos_ids) >= self.config.checkpoint_interval:
                self._enqueue_pending_locked()

    def _enqueue_pending_locked(self) -> None:
        if not self._pending_pos_ids or self._closed:
            return
        run_tag = self._run_tag
        seg_idx = self._seg_idx
        self._seg_idx += 1

        payload_bytes = bytes(self._pending_buf)
        pos_ids = list(self._pending_pos_ids)
        d_model = self._d_model
        self._pending_buf.clear()
        self._pending_pos_ids.clear()

        # Restrict checkpoint IDs to [a-zA-Z0-9._-] for DiskStorage path safety
        chk_id = f"opengp_{self.session_id}_{run_tag}_L{self.layer_end}_s{seg_idx}"
        seg_rec: Dict[str, Any] = {
            "chk_id": chk_id,
            "pos_start": pos_ids[0],
            "pos_end": pos_ids[-1],
            "n_tokens": len(pos_ids),
            "pos_ids": pos_ids,
            "status": "inflight",
            "error": "",
            "raw_bytes": payload_bytes,
            "future": None,
        }
        self._segments[seg_idx] = seg_rec
        seg_rec["future"] = self._pool.submit(
            self._upload_segment,
            run_tag,
            seg_idx,
            chk_id,
            payload_bytes,
            pos_ids,
            d_model,
        )

    def _prune_failed_bytes_locked(self) -> None:
        total = sum(
            len(seg["raw_bytes"])
            for seg in self._segments.values()
            if seg.get("raw_bytes") is not None
        )
        if total <= _MAX_FAILED_TAIL_RAM_BYTES:
            return
        for idx in sorted(self._segments):
            if total <= _MAX_FAILED_TAIL_RAM_BYTES:
                break
            seg = self._segments[idx]
            raw = seg.get("raw_bytes")
            if raw is not None and seg.get("status") == "failed":
                total -= len(raw)
                seg["raw_bytes"] = None

    def _upload_segment(
        self,
        run_tag: str,
        seg_idx: int,
        chk_id: str,
        payload_bytes: bytes,
        pos_ids: List[int],
        d_model: int,
    ) -> None:
        payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
        meta = {
            "session_id": self.session_id,
            "run_tag": run_tag,
            "worker_id": self.worker_id,
            "layer_index": self.layer_end,
            "seg_index": seg_idx,
            "d_model": d_model,
            "dtype": self.config.checkpoint_dtype,
            "shape": [len(pos_ids), d_model],
            "pos_start": pos_ids[0],
            "pos_end": pos_ids[-1],
            "n_tokens": len(pos_ids),
            "payload_sha256": payload_sha256,
        }
        try:
            client = self._ensure_client()
            client.send_checkpoint_activations(
                activation_payload=payload_bytes,
                checkpoint_id=chk_id,
                k=self.config.rs_k,
                m=self.config.rs_m,
                serializer_name="tensor",
                metadata=meta,
            )
        except Exception as exc:
            logger.warning(
                "Worker [%s] async passive checkpoint [%s] failed (%s); active inference unaffected",
                self.worker_id,
                chk_id,
                exc,
            )
            with self._lock:
                if self._run_tag != run_tag or seg_idx not in self._segments:
                    return
                self._segments[seg_idx]["status"] = "failed"
                self._segments[seg_idx]["error"] = str(exc)
                self._prune_failed_bytes_locked()
            return

        with self._lock:
            if self._run_tag != run_tag or seg_idx not in self._segments:
                return
            self._segments[seg_idx]["status"] = "committed"
            self._segments[seg_idx]["error"] = ""
            self._segments[seg_idx]["raw_bytes"] = None

    def flush(self, timeout_sec: float = FLUSH_TIMEOUT_SEC) -> FlushResult:
        """Wait for inflight segments, upload any remaining pending tokens, and return coverage."""
        with self._lock:
            if self._closed:
                return FlushResult(ok=False, error="CheckpointManager is closed")
            if self._pending_buf:
                self._enqueue_pending_locked()
            run_tag = self._run_tag
            total_segs = self._seg_idx
            expected_tokens = self._expected_next_pos
            inflight_futs = [
                self._segments[idx]["future"]
                for idx in range(total_segs)
                if self._segments.get(idx, {}).get("future") is not None
            ]

        if inflight_futs:
            _done, not_done = futures.wait(inflight_futs, timeout=max(0.1, float(timeout_sec)))
            if not_done:
                logger.warning(
                    "Worker [%s] FlushCheckpoint timed out waiting for %d inflight segment(s)",
                    self.worker_id,
                    len(not_done),
                )

        with self._lock:
            if self._run_tag != run_tag:
                return FlushResult(ok=False, error="Checkpoint state reset during flush")

            committed_ids: List[str] = []
            passive_covered = 0
            c = 0
            while c < total_segs:
                seg = self._segments[c]
                if seg["status"] != "committed":
                    break
                committed_ids.append(seg["chk_id"])
                passive_covered += int(seg["n_tokens"])
                c += 1

            if c == total_segs:
                return FlushResult(
                    ok=True,
                    checkpoint_ids=committed_ids,
                    passive_covered_tokens=expected_tokens,
                    complete_on_passive=True,
                    tail_bytes=b"",
                    tail_dtype=self.config.checkpoint_dtype,
                    tail_pos_ids=[],
                )

            # Passive storage failed or timed out on suffix [c .. total_segs-1]; serve in-RAM tail if complete
            tail_chunks: List[bytes] = []
            tail_pos_ids: List[int] = []
            errors: List[str] = []
            for idx in range(c, total_segs):
                seg = self._segments[idx]
                raw = seg.get("raw_bytes")
                if raw is None:
                    return FlushResult(
                        ok=False,
                        error=(
                            f"Segment {seg['chk_id']} missing both from passive storage and RAM "
                            f"({seg.get('error') or seg['status']})"
                        ),
                        checkpoint_ids=committed_ids,
                        passive_covered_tokens=passive_covered,
                        complete_on_passive=False,
                    )
                tail_chunks.append(raw)
                tail_pos_ids.extend(seg["pos_ids"])
                if seg.get("error"):
                    errors.append(seg["error"])

            tail_bytes = b"".join(tail_chunks)
            if len(tail_bytes) > _MAX_FLUSH_TAIL_RPC_BYTES:
                return FlushResult(
                    ok=False,
                    error=(
                        f"Unflushed tail size ({len(tail_bytes)} bytes) exceeds inline gRPC limit "
                        f"({_MAX_FLUSH_TAIL_RPC_BYTES} bytes)"
                    ),
                    checkpoint_ids=committed_ids,
                    passive_covered_tokens=passive_covered,
                    complete_on_passive=False,
                )

            return FlushResult(
                ok=True,
                error="; ".join(errors) if errors else "inflight tail served from RAM",
                checkpoint_ids=committed_ids,
                passive_covered_tokens=passive_covered,
                complete_on_passive=False,
                tail_bytes=tail_bytes,
                tail_dtype=self.config.checkpoint_dtype,
                tail_pos_ids=tail_pos_ids,
            )

    def restore_segments(
        self,
        checkpoint_ids: Sequence[str],
        expected_session_id: str,
        expected_layer_index: int,
        expected_d_model: int,
        expected_n_tokens: int,
        native: Any,
    ) -> Tuple[bytes, str, List[int]]:
        """Download and strictly validate RS-reconstructed segments [0 .. expected_n_tokens)."""
        if expected_n_tokens < 0 or expected_d_model <= 0:
            raise CheckpointCorruptError(
                f"Invalid expected dimensions: expected_n_tokens={expected_n_tokens}, "
                f"expected_d_model={expected_d_model}"
            )
        if expected_n_tokens == 0:
            return b"", "f32", []
        if not checkpoint_ids:
            raise CheckpointMissingError(
                f"No checkpoint_ids provided to cover {expected_n_tokens} tokens at layer {expected_layer_index}"
            )

        client = self._ensure_client()
        cursor = 0
        payload_parts: List[bytes] = []
        dtypes_seen: List[str] = []

        for idx, chk_id in enumerate(checkpoint_ids):
            try:
                raw_payload, meta = client.receive_backup(
                    checkpoint_id=chk_id,
                    serializer_name="tensor",
                )
            except FileNotFoundError as exc:
                raise CheckpointMissingError(
                    f"Checkpoint [{chk_id}] manifest missing from passive DHT: {exc}"
                ) from exc
            except ValueError as exc:
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] failed payload deserialization: {exc}"
                ) from exc
            except RuntimeError as exc:
                msg = str(exc)
                if "only retrieved" in msg or "chunks required" in msg:
                    raise CheckpointMissingError(
                        f"Checkpoint [{chk_id}] unrecoverable (<k valid chunks): {msg}"
                    ) from exc
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] RS decode failed: {msg}"
                ) from exc
            except Exception as exc:
                raise CheckpointMissingError(
                    f"Checkpoint [{chk_id}] fetch failed: {exc}"
                ) from exc

            if not isinstance(raw_payload, (bytes, bytearray)) or not isinstance(meta, dict):
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] returned invalid payload/metadata types"
                )
            payload = bytes(raw_payload)

            if meta.get("session_id") != expected_session_id:
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] session_id mismatch: "
                    f"expected '{expected_session_id}', got '{meta.get('session_id')}'"
                )
            if int(meta.get("layer_index", -1)) != int(expected_layer_index):
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] layer_index mismatch: "
                    f"expected {expected_layer_index}, got {meta.get('layer_index')}"
                )
            if int(meta.get("d_model", -1)) != int(expected_d_model):
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] d_model mismatch: "
                    f"expected {expected_d_model}, got {meta.get('d_model')}"
                )

            seg_dtype = str(meta.get("dtype", "")).strip().lower()
            if seg_dtype not in ("f32", "f16"):
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] has unsupported dtype '{seg_dtype}'"
                )

            expected_sha = meta.get("payload_sha256")
            if expected_sha:
                actual_sha = hashlib.sha256(payload).hexdigest()
                if actual_sha != expected_sha:
                    raise CheckpointCorruptError(
                        f"Checkpoint [{chk_id}] SHA-256 mismatch: {actual_sha} != {expected_sha}"
                    )

            try:
                pos_start = int(meta["pos_start"])
                pos_end = int(meta["pos_end"])
                n_seg = int(meta["n_tokens"])
            except (KeyError, TypeError, ValueError) as exc:
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] missing position metadata: {exc}"
                ) from exc

            if n_seg <= 0 or pos_end != (pos_start + n_seg - 1):
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] invalid token span pos_start={pos_start}, "
                    f"pos_end={pos_end}, n_tokens={n_seg}"
                )
            if pos_start != cursor:
                raise CheckpointCorruptError(
                    f"Checkpoint [{chk_id}] (segment {idx}) position gap/overlap: "
                    f"expected pos_start={cursor}, got {pos_start}"
                )

            validate_raw_hidden_bytes(
                raw_bytes=payload,
                dtype=seg_dtype,
                n_tokens=n_seg,
                d_model=expected_d_model,
                native=native,
                label=f"checkpoint [{chk_id}]",
            )

            payload_parts.append(payload)
            dtypes_seen.append(seg_dtype)
            cursor += n_seg

        if cursor != expected_n_tokens:
            raise CheckpointMissingError(
                f"Restored checkpoints cover {cursor} tokens, expected {expected_n_tokens}"
            )

        if len(set(dtypes_seen)) == 1:
            return b"".join(payload_parts), dtypes_seen[0], list(range(expected_n_tokens))

        # Mixed dtype segments (e.g. configuration edge): normalize to FP32 cleanly
        f32_parts: List[bytes] = []
        tok_cursor = 0
        for part, dt in zip(payload_parts, dtypes_seen):
            if dt == "f32":
                n_seg = len(part) // (4 * expected_d_model)
                f32_parts.append(part)
            else:
                n_seg = len(part) // (2 * expected_d_model)
                f32_parts.append(f16_bytes_to_f32_bytes(native, part, n_seg, expected_d_model))
            tok_cursor += n_seg
        return b"".join(f32_parts), "f32", list(range(expected_n_tokens))

    def get_status(self) -> Tuple[List[str], int]:
        """Return (committed_checkpoint_ids, unflushed_token_count) for diagnostics."""
        with self._lock:
            committed = [
                self._segments[idx]["chk_id"]
                for idx in sorted(self._segments)
                if self._segments[idx]["status"] == "committed"
            ]
            unflushed = len(self._pending_pos_ids) + sum(
                int(self._segments[idx]["n_tokens"])
                for idx in sorted(self._segments)
                if self._segments[idx]["status"] != "committed"
            )
            return committed, unflushed

    def reset(self) -> None:
        """Reset prompt-scoped buffers while keeping worker ActiveNodeClient alive."""
        with self._lock:
            self._run_tag = uuid.uuid4().hex[:8]
            self._seg_idx = 0
            self._expected_next_pos = 0
            self._d_model = 0
            self._pending_buf.clear()
            self._pending_pos_ids.clear()
            self._segments.clear()

    def close(self) -> None:
        """Shutdown background upload thread pool and close rs_p2p ActiveNodeClient."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._run_tag = uuid.uuid4().hex[:8]
            self._pending_buf.clear()
            self._pending_pos_ids.clear()
            self._segments.clear()

        self._pool.shutdown(wait=True, cancel_futures=False)
        with self._client_lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
