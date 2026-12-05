"""Thread-safe active worker registry for CentralServer."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from ..common.config import DEFAULT_WORKER_STALE_TIMEOUT_SEC
from ..common.models import HardwareInfo, WorkerRecord


class WorkerRegistry:
    """Tracks registered active compute workers, hardware profiles, and liveness."""

    def __init__(self, stale_timeout_sec: float = DEFAULT_WORKER_STALE_TIMEOUT_SEC) -> None:
        self._stale_timeout_sec = float(stale_timeout_sec)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._workers: Dict[str, WorkerRecord] = {}
        self._reg_seq: int = 0

    def register(
        self,
        worker_id: str,
        endpoint: str,
        hardware: HardwareInfo,
        available_models: List[str],
        peer_id: str = "",
        peer_addrs: Optional[List[str]] = None,
    ) -> WorkerRecord:
        now = time.monotonic()
        with self._cond:
            rec = WorkerRecord(
                worker_id=worker_id,
                endpoint=endpoint,
                hardware=hardware,
                available_models=list(available_models),
                registered_at=now,
                last_heartbeat=now,
                peer_id=peer_id,
                peer_addrs=list(peer_addrs or []),
            )
            self._workers[worker_id] = rec
            self._reg_seq += 1
            self._cond.notify_all()
            return rec

    def current_reg_seq(self) -> int:
        with self._lock:
            return self._reg_seq

    def wait_for_change(self, last_seq: int, timeout_sec: float) -> int:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        with self._cond:
            while self._reg_seq == last_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)
            return self._reg_seq

    def heartbeat(
        self,
        worker_id: str,
        active_session_id: str = "",
        vram_used_bytes: int = 0,
        peer_addrs: Optional[List[str]] = None,
    ) -> bool:
        now = time.monotonic()
        with self._lock:
            rec = self._workers.get(worker_id)
            if rec is None:
                return False
            rec.last_heartbeat = now
            rec.active_session_id = active_session_id
            rec.vram_used_bytes = int(vram_used_bytes)
            if peer_addrs:
                rec.peer_addrs = list(peer_addrs)
            return True

    @staticmethod
    def _worker_has_model(rec: WorkerRecord, model_id: str) -> bool:
        if model_id in rec.available_models:
            return True
        target_name = Path(model_id).name
        if target_name in rec.available_models:
            return True
        return any(Path(m).stem == model_id for m in rec.available_models)

    def get_worker(self, worker_id: str) -> Optional[WorkerRecord]:
        now = time.monotonic()
        with self._lock:
            rec = self._workers.get(worker_id)
            if rec is None:
                return None
            if self._stale_timeout_sec > 0.0 and (now - rec.last_heartbeat) > self._stale_timeout_sec:
                return None
            return rec

    def list_live_workers(self, model_id: Optional[str] = None) -> List[WorkerRecord]:
        now = time.monotonic()
        with self._lock:
            live: List[WorkerRecord] = []
            for rec in self._workers.values():
                if self._stale_timeout_sec > 0.0 and (now - rec.last_heartbeat) > self._stale_timeout_sec:
                    continue
                if model_id is not None and not self._worker_has_model(rec, model_id):
                    continue
                live.append(rec)
            return live

    def wait_for_workers(
        self,
        model_id: Optional[str],
        min_workers: int,
        timeout_sec: Optional[float] = 30.0,
    ) -> List[WorkerRecord]:
        deadline = (
            None
            if timeout_sec is None or float(timeout_sec) < 0.0
            else (time.monotonic() + float(timeout_sec))
        )
        with self._cond:
            while True:
                workers = self.list_live_workers(model_id=model_id)
                if len(workers) >= min_workers:
                    return workers
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(
                            f"Timed out waiting for {min_workers} worker(s) with model '{model_id}'; "
                            f"currently registered={len(workers)}"
                        )
                    wait_chunk = min(remaining, 0.5)
                else:
                    wait_chunk = 0.5
                self._cond.wait(timeout=wait_chunk)
