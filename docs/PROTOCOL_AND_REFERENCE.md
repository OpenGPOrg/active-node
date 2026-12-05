# gRPC Protocol, Code Map & CLI Reference

Complete technical reference for [proto/active_mesh.proto](../proto/active_mesh.proto), [src/opengp_mesh/](../src/opengp_mesh/__init__.py), [main.py](../main.py), configuration constants, and multi-laptop LAN deployment.

---

## 1. gRPC Protocol (`proto/active_mesh.proto`)

Package: `opengp.mesh`. Always regenerate stubs via [scripts/compile_proto.sh](../scripts/compile_proto.sh) rather than editing generated files under `src/opengp_mesh/proto/`.

### `CoordinatorService` (Hosted by `CentralServer`)

| RPC | Request -> Response | Purpose |
| :--- | :--- | :--- |
| **`RegisterWorker`** | `RegisterWorkerRequest` -> `RegisterWorkerResponse` | Registers `worker_id`, reachable `endpoint`, `HardwareProfileMsg`, and `available_models`; triggers background stage re-hydration if `worker_id` belongs to an active session. Returns `heartbeat_interval_sec`. |
| **`Heartbeat`** | `HeartbeatRequest` -> `HeartbeatResponse` | Refreshes `last_heartbeat`, `active_session_id`, and `vram_used_bytes`. Returns `ok=false` if `CentralServer` restarted or does not recognize `worker_id`, prompting immediate worker re-registration. |
| **`GetClusterStatus`** | `ClusterStatusRequest` -> `ClusterStatusResponse` | Returns `gateway_mode`, `model_id`, `session_id`, `pipeline_ready`, `effective_ctx_size`, live `workers`, active `stages`, `passive_storage`, `failover_policy`, and `failover_wait_sec`. |
| **`SubmitBatch`** | `SubmitBatchRequest` -> `stream BatchStreamEvent` | Acquires `_batch_lock`, runs each prompt sequentially with `ResetSession` between prompts, and streams per-token events, `prompt_done` telemetry summaries, and final `batch_done` / `error`. |

### `ActiveWorkerService` (Hosted by Every `ActiveWorkerServer`)

| RPC | Request -> Response | Purpose |
| :--- | :--- | :--- |
| **`InspectModel`** | `InspectModelRequest` -> `InspectModelResponse` | Probes local `.gguf` dimensions, layer weight sizes, SSM layer flags, and KV bytes/token; enables zero-model `CentralServer` in `--gateway-mode worker`. |
| **`AssignStage`** | `AssignStageRequest` -> `AssignStageResponse` | Unloads prior state, loads `ReasoningEngine` for `[layer_start .. layer_end)` (`apply_final_norm = is_tail`), initializes `Gateway` if `enable_gateway`, creates `CheckpointManager` if `passive_storage.enabled`, and connects to `next_peer_endpoint`. Returns actual clamped `actual_ctx_size`, resident/streamed counts, and VRAM usage. |
| **`ForwardActivation`** | `ActivationPacketMsg` -> `ForwardResult` | Runs `ReasoningEngine.forward_packet()`, records non-tail checkpoints asynchronously, and either returns `H_L[-1]` (`final_hidden_vec`, FP32) if `is_tail` or forwards down the chain (auto-refreshing stale `UNAVAILABLE` channels). |
| **`ResetSession`** | `ResetSessionRequest` -> `SimpleStatus` | Resets KV/SSM caches, optional `Gateway`, `CheckpointManager`, and cached tail vector while keeping weights pinned. Supports optional `propagate_downstream`. |
| **`UnloadStage`** | `UnloadStageRequest` -> `SimpleStatus` | Unloads `ReasoningEngine`, closes `Gateway`, `CheckpointManager`, and downstream channel, and clears session state. |
| **`RunPrompt`** | `RunPromptRequest` -> `stream PromptStreamChunk` | Used only in `--gateway-mode worker` on Stage 0 (`enable_gateway=True`). Runs `Gateway.run_prompt()` (with optional `resume_generated_token_ids` and `resume_h_last`) and streams tokens + final stats/telemetry. |
| **`GetStageState`** | `StageStateRequest` -> `StageStateResponse` | M4 probe returning current `session_id`, layer slice, `n_past`, `last_step_id`, Tail's `cached_tail_vec`, and committed/unflushed checkpoint counts. |
| **`FlushCheckpoint`** | `FlushCheckpointRequest` -> `FlushCheckpointResponse` | M4 flush awaiting inflight `CheckpointManager` uploads up to `FLUSH_TIMEOUT_SEC` and returning committed `checkpoint_ids` plus any contiguous in-RAM `tail_hidden_states`. |
| **`RestoreStage`** | `RestoreStageRequest` -> `RestoreStageResponse` | M4 recovery downloading/validating `checkpoint_ids` from `rs_p2p` + validating/stitching `raw_hidden_states`, resetting KV cache, running batched `forward_packet()`, and optionally propagating downstream. Maps failures to `CHECKPOINT_MISSING`, `CHECKPOINT_CORRUPT`, or `ENGINE_ERROR`. |
| **`UpdateNextPeer`** | `UpdateNextPeerRequest` -> `SimpleStatus` | Updates `next_peer_endpoint` and recreates the downstream channel without reloading `ReasoningEngine`. Rejects toggling `is_tail`. |

---

## 2. Transport Limits & Timing Constants ([config.py](../src/opengp_mesh/common/config.py))

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `GRPC_MAX_MESSAGE_LENGTH` | `64 MiB` | Max send/receive protobuf payload size on both server and client channels. |
| `GRPC_SERVER_OPTIONS` / `GRPC_CHANNEL_OPTIONS` | Keepalive `30s` / `10s`, `use_local_subchannel_pool=1`, backoff `200ms..2000ms` | Prevents stale pooled connections across restarts; note `grpc.min_reconnect_backoff_ms=200` caps per-attempt `connect()` timeouts. |
| `DEFAULT_SERVER_PORT` / `DEFAULT_WORKER_PORT` | `50050` / `50051` | Default gRPC listening ports. |
| `DEFAULT_HEARTBEAT_INTERVAL_SEC` | `5.0s` | Steady-state worker heartbeat period (unregistered workers retry every `min(interval, 1.0)` = `1.0s`). |
| `DEFAULT_WORKER_STALE_TIMEOUT_SEC` | `20.0s` | Duration without a heartbeat before `WorkerRegistry` treats a worker as offline. |
| `REGISTER_TIMEOUT_SEC` / `HEARTBEAT_TIMEOUT_SEC` | `10.0s` / `5.0s` | Per-RPC timeouts for registration and heartbeats. |
| `INSPECT_TIMEOUT_SEC` / `ASSIGN_TIMEOUT_SEC` | `30.0s` / `180.0s` | Per-RPC timeouts for `InspectModel`/`GetClusterStatus` and `AssignStage`. |
| `FORWARD_TIMEOUT_SEC` / `RESET_TIMEOUT_SEC` | `120.0s` / `30.0s` | Per-RPC timeouts for `ForwardActivation` and `ResetSession`/`UnloadStage`/`UpdateNextPeer`. |
| `RUN_PROMPT_TIMEOUT_SEC` | `600.0s` | Streaming timeout for `RunPrompt` in `worker` gateway mode. |
| `STATE_TIMEOUT_SEC` / `FLUSH_TIMEOUT_SEC` / `RESTORE_TIMEOUT_SEC` | `10.0s` / `30.0s` / `180.0s` | M4 failover timeouts for `GetStageState`, `FlushCheckpoint`, and `RestoreStage`. |
| `DEFAULT_FAILOVER_WAIT_SEC` | `5.0s` | Default rejoin wait window in `--failover-policy auto\|rejoin`. |
| `DEFAULT_RS_K` / `DEFAULT_RS_M` | `4` / `2` | Default Reed-Solomon data/parity shard counts (`k + m = 6` peers required). |
| `DEFAULT_CHECKPOINT_INTERVAL` / `DEFAULT_CHECKPOINT_DTYPE` | `16` / `"f32"` | Default decode token batch size per checkpoint upload and activation precision. |

---

## 3. Codebase Module Map

| Module / Script | Primary Symbols | Responsibility |
| :--- | :--- | :--- |
| [main.py](../main.py) | `build_parser`, `_run_worker`, `_run_server`, `_run_submit`, `_run_status` | CLI entry point, prompt parsing, JSONL results output, REPL loop, SIGTERM handling. |
| [common/config.py](../src/opengp_mesh/common/config.py) | `GRPC_*_OPTIONS`, `*_TIMEOUT_SEC`, M4 defaults | Shared network, timeout, and checkpointing constants. |
| [common/models.py](../src/opengp_mesh/common/models.py) | `HardwareInfo`, `ModelInfo`, `WorkerRecord`, `StageAssignment`, `SamplingParams`, `StageTelemetry`, `PromptResult` | Core dataclasses and Protobuf/native conversions. |
| [common/native.py](../src/opengp_mesh/common/native.py) | `load_opengp_native()` | Dynamic importer locating `opengp_native` in `sys.path`, `OPENGP_NATIVE_DIR`, `./build`, or `../Inference-System/build*`. |
| [common/activation_wire.py](../src/opengp_mesh/common/activation_wire.py) | `packet_to_proto()`, `proto_to_packet()` | Serializes/deserializes `ActivationPacket` in `f32` or `f16`. |
| [common/gateway.py](../src/opengp_mesh/common/gateway.py) | `Gateway` | Shared Phase 1 + Phase 3 wrapper, `run_prompt()`, `build_h0_packet()`, mid-prompt resume & `recover_fn`. |
| [common/layer_planner.py](../src/opengp_mesh/common/layer_planner.py) | `LayerPlanner.plan()`, `LayerPlanner.plan_range()` | Hardware-aware proportional slicing across discrete GPUs, iGPUs, and CPUs. |
| [common/passive_store.py](../src/opengp_mesh/common/passive_store.py) | `load_rs_p2p()`, `PassiveStorageConfig`, `CheckpointManager`, `validate_raw_hidden_bytes()` | Lazy `rs_p2p` loader, async uploads, `64 MiB`/`32 MiB` RAM fallback, strict restore verification. |
| [server/registry.py](../src/opengp_mesh/server/registry.py) | `WorkerRegistry` | Thread-safe liveness table (`RLock` + `Condition`), `_reg_seq` change signaling, model matching. |
| [server/coordinator.py](../src/opengp_mesh/server/coordinator.py) | `CentralServer`, `_CoordinatorServicer` | Coordinator lifecycle, pipeline assignment, batch execution, auto-rehydration, M4 repair + 3-level restore. |
| [worker/model_catalog.py](../src/opengp_mesh/worker/model_catalog.py) | `ModelCatalog` | Indexes local `.gguf` files by filename and unambiguous stem. |
| [worker/worker_node.py](../src/opengp_mesh/worker/worker_node.py) | `ActiveWorkerServer`, `_ActiveWorkerServicer` | Worker daemon, registration/heartbeat thread, stage/gateway hosting, chained forwarding, M4 RPC handlers. |
| [tests/gguf_fixture.py](../tests/gguf_fixture.py) | `write_tiny_llama_gguf()` | Deterministic F32 GGUF v3 test model generator (`n_layers=6, d_model=64, vocab=260`). |

---

## 4. CLI Command & Flag Reference (`main.py`)

Global option before subcommand: `--log-level DEBUG|INFO|WARNING|ERROR` (default `INFO`).

### `worker` Subcommand
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--server` | `127.0.0.1:50050` | Central Server `host:port`. |
| `--worker-id` | `<hostname>-<pid>` | Unique worker ID (keep stable across restarts for auto-rehydration/rejoin). |
| `--host` / `--port` | `0.0.0.0` / `50051` | Bind address and port for `ActiveWorkerService`. |
| `--advertise-host` | `None` (falls back to `127.0.0.1` if bound to `0.0.0.0`) | Reachable LAN IP/hostname advertised to server and upstream peers. |
| `--models-dir` | Auto-checks `../Inference-System/models` if neither `--models-dir` nor `--model` is given | Repeatable directory (or `.gguf` file) scanned for models. |
| `--model` | `None` | Repeatable explicit `.gguf` file path. |
| `--device` | `auto` (`auto\|gpu\|cpu`) | Compute device preference (`gpu` bypasses Vulkan iGPU speed gate). |
| `--gpu-id` / `--threads` | `-1` / `0` | Explicit GPU index (`-1` auto) and CPU thread count (`0` auto). |
| `--vram-util` | `0.80` | Worker default VRAM utilization fraction (`0.10..0.95` when applied). |
| `--register-timeout` | `0.0` | `0` = non-blocking background registration & auto-re-register; `> 0` = block at startup up to N seconds. |

### `server` Subcommand
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` / `--port` | `0.0.0.0` / `50050` | Bind address and port for `CoordinatorService`. |
| `--gateway-mode` | `server` (`server\|worker`) | Host `Gateway` on Central Server (`server`) or Stage 0 (`worker`). |
| `--model` / `--model-id` | `None` / `None` | Local GGUF path (required in `server` mode) or canonical model ID matched on workers (`worker` mode). |
| `--prompts` (`--prompt`) / `--prompts-file` | `None` / `None` | Repeatable prompt text or path to newline-delimited / JSONL (`{"prompt": "..."}`) file. |
| `--system` / `--out` | `""` / `None` | Optional system prompt and optional JSONL output file path. |
| `--serve` / `-i` (`--interactive`) | `False` / `False` | Persistent daemon (`--serve`) or interactive REPL (`-i`); mutually exclusive. |
| `--min-workers` / `--wait-timeout` | `1` / `None` (`--serve` waits forever; else `60.0s`) | Minimum workers required before planning and wait timeout. |
| `--ctx-size` / `--kv-precision` / `--dtype` | `512` / `f16` / `f32` | Requested KV context size, KV precision (`f16\|f32`), and wire activation dtype (`f32\|f16`). |
| `--lm-head` / `--vram-util` | `cpu` (`cpu\|auto\|gpu`) / `0.80` | LM Head device placement and cluster-wide VRAM utilization override. |
| `--gateway-worker` / `--max-active-workers` | `None` / `0` (`0` = use all) | Explicit Stage 0 `worker_id` in `worker` mode; cap active stages to keep extra workers as hot standbys. |
| `--passive-seeds` | `None` (`OFF`) | Repeatable or comma-separated `rs_p2p` passive seed `host:port` endpoints. |
| `--rs-k` / `--rs-m` | `4` / `2` | Reed-Solomon data and parity shard counts. |
| `--checkpoint-interval` / `--checkpoint-dtype` | `16` / `f32` (`f32\|f16`) | Decode tokens batched per checkpoint upload and stored activation precision. |
| `--failover-policy` / `--failover-wait-sec` | `auto` if `--passive-seeds` else `off` / `5.0` | Mid-prompt failover policy (`auto\|standby\|rejoin\|reslice\|off`) and rejoin wait seconds. |
| Sampling flags (shared with `submit`) | `--temp 0.7`, `--top-k 40`, `--top-p 0.90`, `--min-p 0.05`, `--repeat-penalty 1.10`, `--repeat-last-n 64`, `--seed 0`, `--max-tokens 256` | Passed to `SamplingParams` (`--temp <= 0` = greedy, `--max-tokens 0` = unbounded until EOT/`ctx_limit`). |

### `submit` & `status` Subcommands
- **`submit`:** `--server` (default `127.0.0.1:50050`), `--prompts`, `--prompts-file`, `--system`, `--out`, plus all sampling flags. Checks `GetClusterStatus.pipeline_ready` first, then streams `SubmitBatch`.
- **`status`:** `--server` (default `127.0.0.1:50050`). Prints `gateway_mode`, `model_id`, `pipeline_ready`, `session_id`, `effective_ctx_size`, passive/failover settings, live/standby workers, and active pipeline stage slices.

### Prompt Input & JSONL Output Formats
- **`--prompts-file`:** Blank lines are skipped. Lines starting with `{` are parsed as JSON requiring a `"prompt"` field; all other lines are treated as literal prompt strings.
- **`--out results.jsonl`:** Writes one JSON object per prompt with keys: `index`, `model_id`, `gateway_mode`, `prompt`, `response_text`, `generated_token_ids`, `stop_reason`, `prompt_tokens`, `generated_tokens`, `prefill_ms`, `decode_ms`, and `prefill_telemetry` (`worker_id`, `layers: [start, end]`, `compute_ms`, `forward_rpc_ms`, `payload_in_bytes`, `payload_out_bytes`).

### Environment Variables
- `OPENGP_NATIVE_DIR`: Overrides search path for compiled `opengp_native` extension binary.
- `RS_P2P_DIR`: Overrides search path for `rs_p2p` (`reed-solomon`) when passive checkpointing is enabled.
- `OPENGP_DISABLE_VULKAN=1`: Disables Vulkan GPU probing inside `Inference-System` at runtime without rebuilding.

---

## 5. Multi-Laptop LAN Deployment & Troubleshooting

1. **Always Advertise Reachable LAN IPs (`--advertise-host`):**
   - Workers bind `--host 0.0.0.0` so peers can connect over the LAN, and must pass `--advertise-host <LAN_IP>` (otherwise `ActiveWorkerServer` advertises `127.0.0.1`).
2. **Avoid Split-Brain Passive DHT Overlays:**
   - All `k + m` passive storage nodes in `reed-solomon` must belong to **one** connected Kademlia DHT overlay: start only one genesis node with `main.py seed` and join every other passive node with `main.py peer --seeds <genesis_host:port>`. Active nodes run in Kademlia Client Mode and never bridge disconnected passive islands.
3. **Cross-Laptop `connect() timed out` Diagnostics:**
   - Verify LAN IPs (`hostname -I` on Linux, `ipconfig getifaddr en0` on macOS), listening sockets (`lsof -nP -iTCP:50050 -sTCP:LISTEN`), and reachability (`ping`, `nc -vz -w 3 <ip> <port>`).
   - On macOS, permit `.venv/bin/python` under **System Settings -> Network -> Firewall** and **Privacy & Security -> Local Network**.
   - Note that `GRPC_CHANNEL_OPTIONS` sets `("grpc.min_reconnect_backoff_ms", 200)`, which caps gRPC C-core's single-attempt `connect()` timeout at ~200 ms on slow Wi-Fi handshakes.
4. **Known Observability Polish Items (Current Behavior):**
   - If passive storage has `< k + m` reachable peers, async checkpoint retries log full warnings on every checkpoint interval (no retry cooldown yet; active inference continues unaffected).
   - When a downstream worker crashes mid-prompt, its upstream peer logs the initial `UNAVAILABLE` traceback before failover rewires `next_peer_endpoint`.
