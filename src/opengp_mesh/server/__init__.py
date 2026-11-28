"""BOINC-style Central Server coordinator and worker registry."""

from .coordinator import CentralServer
from .registry import WorkerRegistry

__all__ = ["CentralServer", "WorkerRegistry"]
