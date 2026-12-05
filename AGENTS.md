# AGENTS.md — Contributor & AI Agent Guide for `opengp-active-node`

This file is the authoritative engineering manual for coding agents and contributors working in `opengp-active-node` (`opengp_mesh`).

---

## 1. Repository Purpose & Three-Repo Ecosystem

`opengp-active-node` implements the **active compute mesh and BOINC-style coordinator** for distributed pipeline-parallel LLM inference. It coordinates across two sibling repositories by default:

| Repository / Package | Role in Ecosystem | How `opengp-active-node` Integrates |
| :--- | :--- | :--- |
| **`opengp-active-node`** (`opengp_mesh`) | Distributed control plane (`CentralServer`), active worker daemon (`ActiveWorkerServer`), hardware-aware `LayerPlanner`, shared `Gateway`, dual transport (`grpc` default + optional `py-libp2p` `--transport p2p` with TLS 1.3, Circuit Relay v2, DCUtR, AutoNAT), gRPC TLS/mTLS for `CoordinatorService`, and optional M4 failover. | Self-contained Python `>=3.12` package with gRPC (`grpcio`, `protobuf<7.0.0`) and `libp2p>=0.8.0`. |
| **`../Inference-System`** (`opengp_native`) | C++17 GGML/GGUF inference engine providing Phase 1 (`PerceptionPipeline`), Phase 2 (`ReasoningEngine`), Phase 3 (`RespondingEngine`), `probe_hardware()`, and `inspect_model()`. | Loaded dynamically at runtime by [native.py](src/opengp_mesh/common/native.py) via `OPENGP_NATIVE_DIR` or sibling build directories (`../Inference-System/build`). |
| **`../reed-solomon`** (`rs_p2p`) | Optional decentralized passive storage overlay using `py-libp2p` (`/opengp/storage/1.0.0`, TLS 1.3, Circuit Relay v2, DCUtR), native `KadDHT` Server Mode (`PassivePeerServer`), and Reed-Solomon `(k, m)` erasure coding (`zfec`). | **Lazy-loaded only when `--passive-seeds` is provided** by [passive_store.py](src/opengp_mesh/common/passive_store.py) via `RS_P2P_DIR` or `../reed-solomon/src`. |

---

## 2. Directory & File Ownership Map

| Path | Ownership & Responsibilities |
| :--- | :--- |
| [main.py](main.py) | CLI entry point with 4 subcommands (`worker`, `server`, `submit`, `status`), `--prompts` / `--prompts-file` (plain lines or JSONL `{"prompt": ...}`), JSONL result export (`--out`), sampling options, and `SIGTERM` -> `KeyboardInterrupt` shutdown handling. |
| [proto/active_mesh.proto](proto/active_mesh.proto) | **Source of truth** for `CoordinatorService` (4 RPCs) and `ActiveWorkerService` (10 RPCs) messages and contracts. |
| [scripts/compile_proto.sh](scripts/compile_proto.sh) | Regenerates Python protobuf/gRPC stubs and rewrites `import active_mesh_pb2` in `active_mesh_pb2_grpc.py` to `from . import active_mesh_pb2`. |
| [pyproject.toml](pyproject.toml) | Project dependencies (`grpcio`, `grpcio-tools`, `libp2p>=0.8.0`, `protobuf>=5.26.1,<7.0.0`, `zfec`), `pytest` config (`pythonpath = ["src"]`, `testpaths = ["tests"]`), and dev tools (`pybind11`, `pytest`). |
| [src/opengp_mesh/proto/](src/opengp_mesh/proto/__init__.py) | **Generated files** (`active_mesh_pb2.py`, `active_mesh_pb2_grpc.py`). Never edit by hand. |
| [src/opengp_mesh/common/config.py](src/opengp_mesh/common/config.py) | `64 MiB` message/frame caps, gRPC keepalive & backoff (`initial=500ms`, `min=5000ms`, `max=10000ms`), default gRPC & P2P ports (`50050`/`50051`, `4001`), `/opengp/active/1.0.0`, Relay v2 limits (`4 GiB`, `3600s`, `128` reservations, `256` circuits), heartbeat/stale intervals (`5.0s` / `20.0s`), per-RPC timeouts, and M4 defaults (`rs_k=4`, `rs_m=2`, `checkpoint_interval=16`, `checkpoint_dtype="f32"`, `failover_wait_sec=5.0`). |
| [src/opengp_mesh/common/models.py](src/opengp_mesh/common/models.py) | Domain dataclasses (`PeerTarget`, `HardwareInfo`, `ModelInfo`, `WorkerRecord`, `StageAssignment`, `SamplingParams`, `StageTelemetry`, `PromptResult`) and native/proto conversions. |
| [src/opengp_mesh/common/transport.py](src/opengp_mesh/common/transport.py) | Pluggable `WorkerClient` / `WorkerClientPool` / `WorkerServerTransport` abstractions, `GrpcTlsConfig` (1-way TLS & mTLS `CoordinatorService` helpers), `P2PConfig`, and `GrpcWorkerTransport`. |
| [src/opengp_mesh/common/p2p_transport.py](src/opengp_mesh/common/p2p_transport.py) | Self-contained `py-libp2p` transport (lazy-imported when `--transport p2p` is selected): `_TrioLoopRunner`, Ed25519 `peer.key`, `libp2p-tls` (`/tls/1.0.0`), 4-byte `!I` `RpcFrame` streams on `/opengp/active/1.0.0`, `ActiveP2PNode`, `P2PWorkerClientPool` (with co-hosted Bootstrap + Relay v2), and `P2PWorkerServerTransport`. Zero `rs_p2p`/`zfec` imports. |
| [src/opengp_mesh/common/native.py](src/opengp_mesh/common/native.py) | `load_opengp_native()` searching `sys.path`, `OPENGP_NATIVE_DIR`, `./build`, `../Inference-System/build`, and `../Inference-System/build-python`. |
| [src/opengp_mesh/common/activation_wire.py](src/opengp_mesh/common/activation_wire.py) | `packet_to_proto()` and `proto_to_packet()` converting native `ActivationPacket` to/from `ActivationPacketMsg` in `f32` or `f16`. |
| [src/opengp_mesh/common/gateway.py](src/opengp_mesh/common/gateway.py) | Shared `Gateway` class (Phase 1 `PerceptionPipeline` + Phase 3 `RespondingEngine` + prefill/decode loop + `build_h0_packet()` + mid-prompt resume). Runs identically on Central Server (`server` mode) or Stage 0 (`worker` mode). |
| [src/opengp_mesh/common/layer_planner.py](src/opengp_mesh/common/layer_planner.py) | Hardware-aware proportional `LayerPlanner.plan()` and `LayerPlanner.plan_range()` producing contiguous `[layer_start .. layer_end)` stage slices. |
| [src/opengp_mesh/common/passive_store.py](src/opengp_mesh/common/passive_store.py) | Lazy `load_rs_p2p()`, `PassiveStorageConfig`, `CheckpointManager` (async upload worker, `64 MiB` failed-tail RAM retention, `32 MiB` inline flush cap, strict `restore_segments()` integrity checks), and `CheckpointMissingError` / `CheckpointCorruptError`. |
| [src/opengp_mesh/server/registry.py](src/opengp_mesh/server/registry.py) | Thread-safe `WorkerRegistry` (`RLock` + `Condition`, `_reg_seq` change counter, monotonic stale eviction at `stale_timeout_sec`). |
| [src/opengp_mesh/server/coordinator.py](src/opengp_mesh/server/coordinator.py) | `CentralServer` & `_CoordinatorServicer`: model inspection, pipeline assignment, sequential batch execution (`run_batch`, `SubmitBatch` streaming), automatic stage re-hydration on rejoin, and M4 topology repair + 3-level activation recovery. |
| [src/opengp_mesh/worker/model_catalog.py](src/opengp_mesh/worker/model_catalog.py) | `ModelCatalog` indexing local `.gguf` files by filename and unambiguous stem. |
| [src/opengp_mesh/worker/worker_node.py](src/opengp_mesh/worker/worker_node.py) | `ActiveWorkerServer` & `_ActiveWorkerServicer`: hardware probe, registration & heartbeat loop, `ReasoningEngine` slice lifecycle, optional `Gateway`, chained `ForwardActivation` with `UNAVAILABLE` reconnect, and M4 `GetStageState`/`FlushCheckpoint`/`RestoreStage`/`UpdateNextPeer` RPCs. |
| [tests/gguf_fixture.py](tests/gguf_fixture.py) | Pure-Python deterministic tiny LLaMA GGUF v3 generator (`write_tiny_llama_gguf()`) used across tests. |
| [tests/test_native_binding.py](tests/test_native_binding.py) | M1 tests for `opengp_native` hardware probe, GGUF inspection, 3-stage bit-exact parity, FP16 round-trip, and `py::keep_alive` lifetime. |
| [tests/test_layer_planner.py](tests/test_layer_planner.py) | Unit tests for homogeneous CPU, heterogeneous GPU, mixed GPU+CPU, layer-cap truncation, and worker-gateway placement. |
| [tests/test_e2e_mesh.py](tests/test_e2e_mesh.py) | M2/daemon E2E parity tests against C++ `opengp_infer`, `effective_ctx_size` clamping, order-independent worker start/server restart, concurrent `SubmitBatch`, and crash/rejoin auto-rehydration. |
| [tests/test_m4_passive_failover.py](tests/test_m4_passive_failover.py) | M4 tests for passive-OFF zero-import isolation, missing/corrupt shard detection, and live mid-prompt chaos failover (standby, dynamic re-slice, corrupt-shard Level-3 fallback, rejoin wait, and worker-gateway mode). |
| [tests/test_transport_and_tls.py](tests/test_transport_and_tls.py) | Unit and E2E tests for proto/backoff defaults (`5000ms`), gRPC worker transport parity, 1-way TLS parity, mTLS client rejection + parity, and CLI TLS flags. |
| [tests/test_p2p_active_mesh.py](tests/test_p2p_active_mesh.py) | `--transport p2p` E2E parity tests (`server` & `worker` gateway modes), lazy-import isolation, relay-only symmetric NAT (`--p2p-no-direct`), tampered-PeerID TLS rejection, persisted `peer.key` crash/rejoin + worker-before-server, and combined gRPC TLS + P2P + CLI parsing. |
| [tests/test_p2p_m4_e2e.py](tests/test_p2p_m4_e2e.py) | Cross-repo E2E chaos & stress tests: `--transport p2p` + gRPC mTLS + relayed active/passive M4 chaos failover (`server` & `worker` gateway), dynamic re-slice, corrupt-shard Level-3 fallback, and `2.5 MiB` relayed prefill + passive checkpoint restore. |

---

## 3. Key Terminology Quick-Reference

- **Central Server / Coordinator (`CentralServer`)**: Control-plane gRPC server (`CoordinatorService`) that tracks workers, inspects model dimensions, slices layers, enforces `effective_ctx_size`, serializes prompt batches, and orchestrates failover.
- **Active Worker (`ActiveWorkerServer`)**: Compute gRPC daemon (`ActiveWorkerService`) that advertises local `.gguf` models and hardware capabilities, runs a `ReasoningEngine` layer slice, and chains hidden activations downstream.
- **Stage (`StageAssignment`)**: One active worker assigned a contiguous half-open layer range `[layer_start .. layer_end)`. Stage 0 is the Head (`layer_start == 0`).
- **Tail (`is_tail=True`)**: The final stage (`layer_end == n_layers`). Only Tail applies `output_norm.weight` (`apply_final_norm=1`) and returns just the last token's FP32 row `H_L[-1]` (`d_model * 4` bytes) upstream.
- **Hot Standby Worker**: A registered live worker with the target model excluded from the initial active pipeline (e.g., via `--max-active-workers`). Holds no loaded weights until promoted during failover.
- **Gateway (`Gateway`)**: Shared Python wrapper combining C++ Phase 1 (`PerceptionPipeline`) and Phase 3 (`RespondingEngine`) plus the autoregressive prefill/decode loop. Hosted on `CentralServer` (`--gateway-mode server`) or Stage 0 (`--gateway-mode worker`).
- **Passive Peer (`rs_p2p.PassivePeerServer`)**: External storage node in `../reed-solomon` running Kademlia DHT Server Mode to store Reed-Solomon `(k, m)` shards and checkpoint manifests.
- **Session (`session_id`)**: 12-hex-character ID scoping an assigned pipeline across all stages; guards RPCs against stale state from prior assignments or restarts.

---

## 4. Common Commands

### Environment Setup & Native Extension Build

```bash
uv venv --python /usr/bin/python3.12
uv sync

cmake -S ../Inference-System \
      -B ../Inference-System/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DOPENGP_PYTHON=ON \
      -DPython_EXECUTABLE="$(pwd)/.venv/bin/python"
cmake --build ../Inference-System/build -j"$(nproc)"
```

### Regenerate gRPC / Protobuf Stubs

Run whenever [proto/active_mesh.proto](proto/active_mesh.proto) changes:

```bash
./scripts/compile_proto.sh
```

### Run Test Suite

```bash
.venv/bin/python -m pytest -v
```

### Quick Local Run Examples

```bash
# Workers (start order relative to server does not matter)
.venv/bin/python main.py worker --worker-id w0 --port 50051 --server 127.0.0.1:50050 --device cpu --threads 2 --models-dir ../Inference-System/models
.venv/bin/python main.py worker --worker-id w1 --port 50052 --server 127.0.0.1:50050 --device cpu --threads 2 --models-dir ../Inference-System/models

# Persistent BOINC daemon + status + submit
.venv/bin/python main.py server --host 127.0.0.1 --port 50050 --gateway-mode server --model ../Inference-System/models/qwen2-0_5b-instruct-q4_k_m.gguf --min-workers 2 --ctx-size 256 --serve
.venv/bin/python main.py status --server 127.0.0.1:50050
.venv/bin/python main.py submit --server 127.0.0.1:50050 --temp 0 --repeat-penalty 1.0 --max-tokens 40 --prompts "What is the capital of France?"
# Workers + Server over py-libp2p NAT/TLS + Coordinator gRPC TLS (use --p2p-no-direct behind strict NAT)
.venv/bin/python main.py server --host 0.0.0.0 --port 50050 --transport p2p --p2p-advertise-host <PUB_IP> --tls-cert server.pem --tls-key server-key.pem --gateway-mode worker --model-id qwen2-0_5b-instruct-q4_k_m.gguf --min-workers 2 --serve
.venv/bin/python main.py worker --worker-id w0 --server <PUB_IP>:50050 --transport p2p --p2p-no-direct --tls-ca ca.pem --device cpu --threads 2 --models-dir ../Inference-System/models
```

---

## 5. Non-Negotiable Architectural Invariants

Agents modifying code in `opengp-active-node` **must preserve** all 10 invariants below:

1. **Zero-Import Passive Storage Default (`passive=OFF`) & Lazy P2P Loading:**
   - Never import `rs_p2p` or `zfec` at module top-level anywhere in `opengp_mesh` (including inside `p2p_transport.py`).
   - Passive dependencies may only be imported dynamically inside `load_rs_p2p()` ([passive_store.py](src/opengp_mesh/common/passive_store.py)) when `PassiveStorageConfig.enabled` is `True`.
   - `libp2p` is likewise lazy-imported only when `transport="p2p"` is selected, keeping default `--transport grpc` isolated.
   - `test_passive_off_default_lazy_loads_nothing` and `test_p2p_server_and_worker_gateway_parity_against_opengp_infer` verify in subprocesses that `"rs_p2p"` and `"zfec"` are absent from `sys.modules` without `--passive-seeds` (and `"libp2p"` is absent under `--transport grpc`).

2. **Never Hand-Edit Generated Protobuf/gRPC Stubs:**
   - Modify [proto/active_mesh.proto](proto/active_mesh.proto) and regenerate via `./scripts/compile_proto.sh`. The script also patches `active_mesh_pb2_grpc.py` to use a package-relative import (`from . import active_mesh_pb2`).

3. **Zero-Model `CentralServer` in `--gateway-mode worker`:**
   - When `gateway_mode == "worker"`, `CentralServer` must never require local `.gguf` files or instantiate `Gateway` / `PerceptionPipeline` / `RespondingEngine`.
   - Model metadata discovery must go through `ActiveWorkerService.InspectModel`, and prompt execution must stream through `ActiveWorkerService.RunPrompt` on Stage 0.

4. **Checkpoint Activations (`H_L`) Only — Never KV Caches, Never Tail Output:**
   - Only boundary hidden activations `H_L` (output of non-tail stages) are recorded by `CheckpointManager`. KV/SSM states are **never** serialized.
   - Tail stages cache only `cached_tail_vec` (`out_pkt.last_token_bytes()`, FP32 `d_model * 4` bytes) and call `_record_stage_output_locked(..., record_checkpoint=False)`.
   - Note: Tail still instantiates `CheckpointManager` when `passive_config.enabled` is `True` solely so `handle_restore_stage()` can download and verify shards via `restore_segments()` if Tail is replaced or dynamically re-sliced.

5. **Lock Ordering & Non-Blocking RPC Boundaries:**
   - `CentralServer._batch_lock` serializes `assign_pipeline()`, `run_batch()`, `handle_submit_batch()`, `unload_pipeline()`, and background `_bg_rehydrate()`.
   - `ActiveWorkerServer._state_lock` (`RLock`) protects in-memory stage state and engine execution, and **must NOT be held across outbound gRPC or `py-libp2p` / `trio.from_thread.run()` calls** (`ForwardActivation`, `ResetSession`, `RestoreStage`, `FlushCheckpoint`, `RunPrompt` downstream forwarding). Inside `_forward_downstream_with_reconnect()`, `_state_lock` is acquired only briefly to rebuild the `WorkerClient` on `UNAVAILABLE` and released before retrying.
   - `ActiveWorkerServer._prompt_lock` serializes `handle_run_prompt()` on Stage 0.

6. **Effective Context Clamping (`min(actual_ctx_size)`):**
   - Workers may auto-halve `ctx_size` inside `ReasoningEngine::initialize()` when VRAM is tight.
   - `CentralServer.effective_ctx_size` must always equal `min(s.actual_ctx_size for s in self.assignments)` and must be recomputed after initial assignment, single-stage re-hydration (`_rehydrate_stage_locked`), and failover topology repair (`_repair_topology_locked`).

7. **Cannot Toggle `is_tail` via `UpdateNextPeer`:**
   - Whether a stage applies `output_norm.weight` (`apply_final_norm`) is fixed when `ReasoningEngine` is initialized during `AssignStage`. `handle_update_next_peer()` explicitly rejects `request.is_tail != self._is_tail`; changing Tail status requires `AssignStage`.

8. **Checkpoint ID Character Safety:**
   - `CheckpointManager` formats IDs as `opengp_{session_id}_{run_tag}_L{layer_end}_s{seg_idx}` (`[a-zA-Z0-9._-]+`), compatible with `rs_p2p` `DiskStorage` safe filename validation. Do not introduce `/` or spaces into checkpoint IDs.

9. **Bit-Exact Greedy Parity Against `opengp_infer`:**
   - With `temperature=0.0`, `repeat_penalty=1.0`, and `activation_dtype="f32"`, mesh output across both gateway modes, multi-prompt batches, crash/rejoin re-hydration, and M4 mid-prompt chaos failover must match standalone C++ `opengp_infer` character-for-character.

10. **Native `pybind11` Object Lifetimes & GIL Release:**
    - `RespondingEngine.initialize()` in `Inference-System` uses `py::keep_alive<1, 3>()` on `perception` so `BpeEngine` outlives Python deletion of `PerceptionPipeline`; preserve this contract if modifying `Gateway` or bindings. Heavy C++ calls (`initialize`, `process`, `forward_packet`, `sample_next_bytes`) release the Python GIL.

---

## 6. Coding Conventions & Known Pitfalls

- **Python Style:** Python `>=3.12`, `from __future__ import annotations`, typed `@dataclass` definitions in [models.py](src/opengp_mesh/common/models.py), named loggers (`"CentralServer"`, `"ActiveWorkerServer"`, `"PassiveCheckpoint"`, `"ActiveP2P"`).
- **Hardcoded Test Binary Path:** [tests/test_e2e_mesh.py](tests/test_e2e_mesh.py#L25) defines `OPENGP_INFER_BIN = Path("/home/suriya/Projects/Inference-System/build/opengp_infer")`. Be aware of this machine-specific path when running tests in a different checkout location or CI container.
- **`zfec` Packaging vs. Runtime Isolation:** `pyproject.toml` lists `zfec>=1.6.0.0` so `uv sync` installs it by default, while runtime code strictly lazy-imports `zfec` (via `rs_p2p`) only when `--passive-seeds` is passed.
- **Trio Event-Loop Offloading & High Relay Limits:** `P2PWorkerServerTransport` and `P2PWorkerClientPool` offload all blocking `ActiveWorkerHandler` / C++ inference work via `trio.to_thread.run_sync(...)` so the Trio thread never stalls, and configure Circuit Relay v2 `RelayLimits` (`4 GiB`, `3600s`, `128` reservations, `256` circuits) so multi-MB activations and checkpoints do not truncate under symmetric NAT. (`P2PWorkerClientPool.reset_client()` clears peerstore multiaddrs without disconnecting live Swarm links so `--p2p-no-direct` workers keep their inbound relay circuit intact.)
- **Known Observability Polish Items (Currently Unfixed):**
  - When passive storage has `< k + m` reachable peers, async checkpoint retries log full warnings on every checkpoint interval (no backoff/cooldown yet, though active inference continues unaffected).
  - When a downstream worker dies mid-prompt, its upstream peer logs an initial `UNAVAILABLE` traceback before failover repairs the pipeline and updates `next_peer_endpoint` / `next_peer_id`.

---

## 7. Detailed Documentation Index

- [docs/README.md](docs/README.md) — Documentation hub & 3-repo ecosystem map
- [docs/ARCHITECTURE_AND_CONCEPTS.md](docs/ARCHITECTURE_AND_CONCEPTS.md) — Terminology glossary, component roles, and all gateway/server/worker/failover/transport modes
- [docs/EXECUTION_FLOWS.md](docs/EXECUTION_FLOWS.md) — Step-by-step lifecycle flows, `LayerPlanner` math, data plane, and auto-rehydration
- [docs/FAILOVER_AND_CHECKPOINTING.md](docs/FAILOVER_AND_CHECKPOINTING.md) — Optional M4 Reed-Solomon checkpointing, hybrid in-RAM tail fallback, 4-step repair cascade, and 3-level activation recovery
- [docs/PROTOCOL_AND_REFERENCE.md](docs/PROTOCOL_AND_REFERENCE.md) — Protocol RPC & `RpcFrame` reference, codebase module map, CLI flags, config constants, and LAN/NAT troubleshooting
- [docs/P2P_MIGRATION_PLAN.md](docs/P2P_MIGRATION_PLAN.md) — `py-libp2p` NAT traversal & mutual TLS 1.3 migration plan and phase status tracker
