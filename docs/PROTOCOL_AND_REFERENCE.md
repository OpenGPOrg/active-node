# Protocol, Code Map & CLI Reference

Complete technical reference for [proto/active_mesh.proto](../proto/active_mesh.proto), [src/opengp_mesh/](../src/opengp_mesh/__init__.py), [main.py](../main.py), configuration constants, and multi-laptop LAN / NAT deployment.

---

## 1. Wire Protocol & Framing (`proto/active_mesh.proto`)

Package: `opengp.mesh`. Always regenerate stubs via [scripts/compile_proto.sh](../scripts/compile_proto.sh) rather than editing generated files under `src/opengp_mesh/proto/`.

### Transport Mapping & `RpcFrame`
- **`CoordinatorService`:** Always runs over HTTP/2 gRPC (`0.0.0.0:50050`), with optional 1-way TLS or mTLS via `--tls-cert`, `--tls-key`, `--tls-ca`, `--tls`, and `--tls-server-name` ([`GrpcTlsConfig`](../src/opengp_mesh/common/transport.py)).
- **`ActiveWorkerService` (`--transport grpc | p2p`):**
  - **`grpc` (default):** Standard HTTP/2 gRPC server/client stubs (`GrpcWorkerServerTransport` / `GrpcWorkerClientPool`).
  - **`p2p` (`py-libp2p`):** Multiplexed streams on protocol `/opengp/active/1.0.0` secured by `libp2p-tls` (`/tls/1.0.0`), using `[4-byte big-endian uint32 length][RpcFrame]` framing (`64 MiB` max frame size) over direct TCP or `/p2p-circuit` Relay v2 + DCUtR (`P2PWorkerServerTransport` / `P2PWorkerClientPool`). Unary RPCs exchange one request frame and one `is_end=true` response frame; `RunPrompt` streams `PromptStreamChunk` frames (`is_end=false`) ending with `is_end=true`.

### `CoordinatorService` (Hosted by `CentralServer`)

| RPC | Request -> Response | Purpose |
| :--- | :--- | :--- |
| **`RegisterWorker`** | `RegisterWorkerRequest` -> `RegisterWorkerResponse` | Registers `worker_id`, `endpoint`, `HardwareProfileMsg`, `available_models`, `peer_id`, and `peer_addrs`; triggers background stage re-hydration if `worker_id` belongs to an active session. Returns `heartbeat_interval_sec`, `transport_mode`, and `p2p_relay_addrs`. |
| **`Heartbeat`** | `HeartbeatRequest` -> `HeartbeatResponse` | Refreshes `last_heartbeat`, `active_session_id`, `vram_used_bytes`, and updated `peer_addrs`. Returns `ok=false` if `CentralServer` restarted or does not recognize `worker_id`, prompting immediate worker re-registration. |
| **`GetClusterStatus`** | `ClusterStatusRequest` -> `ClusterStatusResponse` | Returns `gateway_mode`, `transport_mode`, `p2p_relay_addrs`, `model_id`, `session_id`, `pipeline_ready`, `effective_ctx_size`, live `workers` (`peer_id`, `peer_addrs`), active `stages`, `passive_storage`, `failover_policy`, and `failover_wait_sec`. |
| **`SubmitBatch`** | `SubmitBatchRequest` -> `stream BatchStreamEvent` | Acquires `_batch_lock`, runs each prompt sequentially with `ResetSession` between prompts, and streams per-token events, `prompt_done` telemetry summaries, and final `batch_done` / `error`. |

### `ActiveWorkerService` (Hosted by Every `ActiveWorkerServer`)

| RPC | Request -> Response | Purpose |
| :--- | :--- | :--- |
| **`InspectModel`** | `InspectModelRequest` -> `InspectModelResponse` | Probes local `.gguf` dimensions, layer weight sizes, SSM layer flags, and KV bytes/token; enables zero-model `CentralServer` in `--gateway-mode worker`. |
| **`AssignStage`** | `AssignStageRequest` -> `AssignStageResponse` | Unloads prior state, loads `ReasoningEngine` for `[layer_start .. layer_end)` (`apply_final_norm = is_tail`), initializes `Gateway` if `enable_gateway`, creates `CheckpointManager` if `passive_storage.enabled`, and connects/pre-warms downstream `WorkerClient` (`next_peer_endpoint`, `next_peer_id`, `next_peer_addrs`). Returns clamped `actual_ctx_size`, resident/streamed counts, and VRAM usage. |
| **`ForwardActivation`** | `ActivationPacketMsg` -> `ForwardResult` | Runs `ReasoningEngine.forward_packet()`, records non-tail checkpoints asynchronously, and either returns `H_L[-1]` (`final_hidden_vec`, FP32) if `is_tail` or forwards down the chain (auto-refreshing stale `WorkerClient` once on `UNAVAILABLE`). |
| **`ResetSession`** | `ResetSessionRequest` -> `SimpleStatus` | Resets KV/SSM caches, optional `Gateway`, `CheckpointManager`, and cached tail vector while keeping weights pinned. Supports optional `propagate_downstream`. |
| **`UnloadStage`** | `UnloadStageRequest` -> `SimpleStatus` | Unloads `ReasoningEngine`, closes `Gateway`, `CheckpointManager`, and downstream `WorkerClient`, and clears session state. |
| **`RunPrompt`** | `RunPromptRequest` -> `stream PromptStreamChunk` | Used only in `--gateway-mode worker` on Stage 0 (`enable_gateway=True`). Runs `Gateway.run_prompt()` (with optional `resume_generated_token_ids` and `resume_h_last`) and streams tokens + final stats/telemetry. |
| **`GetStageState`** | `StageStateRequest` -> `StageStateResponse` | M4 probe returning current `session_id`, layer slice, `n_past`, `last_step_id`, Tail's `cached_tail_vec`, and committed/unflushed checkpoint counts. |
| **`FlushCheckpoint`** | `FlushCheckpointRequest` -> `FlushCheckpointResponse` | M4 flush awaiting inflight `CheckpointManager` uploads up to `FLUSH_TIMEOUT_SEC` and returning committed `checkpoint_ids` plus any contiguous in-RAM `tail_hidden_states`. |
| **`RestoreStage`** | `RestoreStageRequest` -> `RestoreStageResponse` | M4 recovery downloading/validating `checkpoint_ids` from `rs_p2p` + validating/stitching `raw_hidden_states`, resetting KV cache, running batched `forward_packet()`, and optionally propagating downstream. Maps failures to `CHECKPOINT_MISSING`, `CHECKPOINT_CORRUPT`, or `ENGINE_ERROR`. |
| **`UpdateNextPeer`** | `UpdateNextPeerRequest` -> `SimpleStatus` | Updates `PeerTarget` (`next_peer_endpoint`, `next_peer_id`, `next_peer_addrs`) and recreates/pre-warms the downstream `WorkerClient` without reloading `ReasoningEngine`. Rejects toggling `is_tail`. |

---

## 2. Transport Limits & Timing Constants ([config.py](../src/opengp_mesh/common/config.py))

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `GRPC_MAX_MESSAGE_LENGTH` / `P2P_MAX_FRAME_BYTES` | `64 MiB` | Max protobuf/frame payload size on gRPC channels and `py-libp2p` `RpcFrame` streams. |
| `GRPC_SERVER_OPTIONS` / `GRPC_CHANNEL_OPTIONS` | Keepalive `30s` / `10s`, `use_local_subchannel_pool=1`, backoff `initial=500ms`, `min=5000ms`, `max=10000ms` | Prevents stale pooled connections across restarts while avoiding premature TCP connect timeouts over Wi-Fi/WAN. |
| `VALID_TRANSPORTS` / `DEFAULT_TRANSPORT` | `("grpc", "p2p")` / `"grpc"` | Selectable `ActiveWorkerService` transport modes (`--transport`). |
| `P2P_ACTIVE_PROTOCOL` | `"/opengp/active/1.0.0"` | libp2p stream protocol ID for `ActiveWorkerService` `RpcFrame` traffic. |
| `DEFAULT_SERVER_PORT` / `DEFAULT_WORKER_PORT` | `50050` / `50051` | Default gRPC listening ports. |
| `DEFAULT_SERVER_P2P_PORT` / `DEFAULT_WORKER_P2P_PORT` | `4001` / `0` | Default libp2p TCP ports (`CentralServer` Bootstrap+Relay on `4001`; workers ephemeral `0` unless `--p2p-no-direct`). |
| `DEFAULT_RELAY_MAX_*` | `duration=3600s`, `data=4 GiB`, `conns=256`, `reservations=128`, `ttl=3600s` | High Circuit Relay v2 limits on `CentralServer` sized for multi-MB activations and 100+ peers. |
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
| [main.py](../main.py) | `build_parser`, `_run_worker`, `_run_server`, `_run_submit`, `_run_status` | CLI entry point, TLS/P2P flag parsing, prompt parsing, JSONL results output, REPL loop, SIGTERM handling. |
| [common/config.py](../src/opengp_mesh/common/config.py) | `GRPC_*_OPTIONS`, `P2P_*`, `DEFAULT_RELAY_*`, `*_TIMEOUT_SEC`, M4 defaults | Shared network, P2P relay, timeout, and checkpointing constants. |
| [common/models.py](../src/opengp_mesh/common/models.py) | `PeerTarget`, `HardwareInfo`, `ModelInfo`, `WorkerRecord`, `StageAssignment`, `SamplingParams`, `StageTelemetry`, `PromptResult` | Core dataclasses and Protobuf/native conversions. |
| [common/transport.py](../src/opengp_mesh/common/transport.py) | `TransportError`, `GrpcTlsConfig`, `P2PConfig`, `WorkerClient`, `WorkerClientPool`, `WorkerServerTransport`, `GrpcWorkerTransport` | Pluggable worker transport interfaces, gRPC implementation, and `CoordinatorService` TLS/mTLS helpers. |
| [common/p2p_transport.py](../src/opengp_mesh/common/p2p_transport.py) | `ActiveP2PNode`, `P2PWorkerClient`, `P2PWorkerClientPool`, `P2PWorkerServerTransport`, `P2PWorkerTransport` | Self-contained `py-libp2p` transport (`/opengp/active/1.0.0`, `libp2p-tls`, Relay v2, DCUtR, AutoNAT, Trio runner). |
| [common/native.py](../src/opengp_mesh/common/native.py) | `load_opengp_native()` | Dynamic importer locating `opengp_native` in `sys.path`, `OPENGP_NATIVE_DIR`, `./build`, or `../Inference-System/build*`. |
| [common/activation_wire.py](../src/opengp_mesh/common/activation_wire.py) | `packet_to_proto()`, `proto_to_packet()` | Serializes/deserializes `ActivationPacket` in `f32` or `f16`. |
| [common/gateway.py](../src/opengp_mesh/common/gateway.py) | `Gateway` | Shared Phase 1 + Phase 3 wrapper, `run_prompt()`, `build_h0_packet()`, mid-prompt resume & `recover_fn`. |
| [common/layer_planner.py](../src/opengp_mesh/common/layer_planner.py) | `LayerPlanner.plan()`, `LayerPlanner.plan_range()` | Hardware-aware proportional slicing across discrete GPUs, iGPUs, and CPUs. |
| [common/passive_store.py](../src/opengp_mesh/common/passive_store.py) | `load_rs_p2p()`, `PassiveStorageConfig`, `CheckpointManager`, `validate_raw_hidden_bytes()` | Lazy `rs_p2p` loader, async uploads, `64 MiB`/`32 MiB` RAM fallback, strict restore verification. |
| [server/registry.py](../src/opengp_mesh/server/registry.py) | `WorkerRegistry` | Thread-safe liveness table (`RLock` + `Condition`, `_reg_seq` change signaling, model matching, `PeerTarget` updates). |
| [server/coordinator.py](../src/opengp_mesh/server/coordinator.py) | `CentralServer`, `_CoordinatorServicer` | Coordinator lifecycle, TLS gRPC + P2P Bootstrap/Relay hosting, pipeline assignment, batch execution, auto-rehydration, M4 repair + 3-level restore. |
| [worker/model_catalog.py](../src/opengp_mesh/worker/model_catalog.py) | `ModelCatalog` | Indexes local `.gguf` files by filename and unambiguous stem. |
| [worker/worker_node.py](../src/opengp_mesh/worker/worker_node.py) | `ActiveWorkerServer`, `_ActiveWorkerServicer` | Worker daemon, registration/heartbeat thread, relay reservation, stage/gateway hosting, chained forwarding, M4 RPC handlers. |
| [tests/gguf_fixture.py](../tests/gguf_fixture.py) | `write_tiny_llama_gguf()` | Deterministic F32 GGUF v3 test model generator (`n_layers=6, d_model=64, vocab=260`). |

---

## 4. CLI Command & Flag Reference (`main.py`)

Global option before subcommand: `--log-level DEBUG|INFO|WARNING|ERROR` (default `INFO`).

### `worker` Subcommand
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--server` | `127.0.0.1:50050` | Central Server `host:port`. |
| `--worker-id` | `<hostname>-<pid>` | Unique worker ID (keep stable across restarts for auto-rehydration/rejoin). |
| `--host` / `--port` | `0.0.0.0` / `50051` | Bind address and port for gRPC `ActiveWorkerService` (`--transport grpc`). |
| `--advertise-host` | `None` (falls back to `127.0.0.1` if bound to `0.0.0.0`) | Reachable LAN IP/hostname advertised to server and upstream peers. |
| `--models-dir` | Auto-checks `../Inference-System/models` if neither `--models-dir` nor `--model` is given | Repeatable directory (or `.gguf` file) scanned for models. |
| `--model` | `None` | Repeatable explicit `.gguf` file path. |
| `--device` | `auto` (`auto\|gpu\|cpu`) | Compute device preference (`gpu` bypasses Vulkan iGPU speed gate). |
| `--gpu-id` / `--threads` | `-1` / `0` | Explicit GPU index (`-1` auto) and CPU thread count (`0` auto). |
| `--vram-util` | `0.80` | Worker default VRAM utilization fraction (`0.10..0.95` when applied). |
| `--register-timeout` | `0.0` | `0` = non-blocking background registration & auto-re-register; `> 0` = block at startup up to N seconds. |
| `--transport` | `grpc` (`grpc\|p2p`) | `ActiveWorkerService` transport: HTTP/2 gRPC or `py-libp2p` TLS 1.3 + NAT relay. |
| `--p2p-host` / `--p2p-port` / `--p2p-advertise-host` | `--host` / `0` / `--advertise-host` | Bind host, TCP port (`0` ephemeral), and advertised host for `py-libp2p` listener. |
| `--p2p-key` / `--p2p-relay` / `--p2p-psk` | `None` / auto from `CentralServer` / `None` | Persistent 32-byte Ed25519 key file, explicit Circuit Relay v2 multiaddr(s), and optional private swarm PSK. |
| `--p2p-no-direct` | `False` | Disable direct P2P TCP listening and operate purely via Circuit Relay v2 (`/p2p-circuit`). |
| `--tls` / `--tls-ca` / `--tls-cert` / `--tls-key` / `--tls-server-name` | `False` / `None` | Enable gRPC TLS/mTLS (and optional SAN override) when dialing `CentralServer` `CoordinatorService`. |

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
| `--passive-seeds` | `None` (`OFF`) | Repeatable or comma-separated `rs_p2p` passive seed `py-libp2p` multiaddrs (`/ip4/.../tcp/.../p2p/<peer_id>`). |
| `--rs-k` / `--rs-m` | `4` / `2` | Reed-Solomon data and parity shard counts. |
| `--checkpoint-interval` / `--checkpoint-dtype` | `16` / `f32` (`f32\|f16`) | Decode tokens batched per checkpoint upload and stored activation precision. |
| `--failover-policy` / `--failover-wait-sec` | `auto` if `--passive-seeds` else `off` / `5.0` | Mid-prompt failover policy (`auto\|standby\|rejoin\|reslice\|off`) and rejoin wait seconds. |
| `--tls-cert` / `--tls-key` / `--tls-ca` | `None` | Server TLS cert/key PEM paths for `CoordinatorService`, plus CA PEM path to require client mTLS certs. |
| `--transport` | `grpc` (`grpc\|p2p`) | `ActiveWorkerService` transport mode. |
| `--p2p-host` / `--p2p-port` / `--p2p-advertise-host` / `--p2p-key` / `--p2p-psk` | `--host` / `4001` / `None` / `None` / `None` | Coordinator Bootstrap + Circuit Relay v2 bind host, port, advertised host, Ed25519 key path, and optional swarm PSK. |
| Sampling flags (shared with `submit`) | `--temp 0.7`, `--top-k 40`, `--top-p 0.90`, `--min-p 0.05`, `--repeat-penalty 1.10`, `--repeat-last-n 64`, `--seed 0`, `--max-tokens 256` | Passed to `SamplingParams` (`--temp <= 0` = greedy, `--max-tokens 0` = unbounded until EOT/`ctx_limit`). |

### `submit` & `status` Subcommands
- **`submit`:** `--server` (default `127.0.0.1:50050`), `--prompts`, `--prompts-file`, `--system`, `--out`, client TLS flags (`--tls`, `--tls-ca`, `--tls-cert`, `--tls-key`, `--tls-server-name`), plus all sampling flags. Checks `GetClusterStatus.pipeline_ready` first, then streams `SubmitBatch`.
- **`status`:** `--server` (default `127.0.0.1:50050`) and client TLS flags. Prints `gateway_mode`, `transport_mode`, `p2p_relay_addrs`, `model_id`, `pipeline_ready`, `session_id`, `effective_ctx_size`, passive/failover settings, live/standby workers, and active pipeline stage slices.

### Prompt Input & JSONL Output Formats
- **`--prompts-file`:** Blank lines are skipped. Lines starting with `{` are parsed as JSON requiring a `"prompt"` field; all other lines are treated as literal prompt strings.
- **`--out results.jsonl`:** Writes one JSON object per prompt with keys: `index`, `model_id`, `gateway_mode`, `prompt`, `response_text`, `generated_token_ids`, `stop_reason`, `prompt_tokens`, `generated_tokens`, `prefill_ms`, `decode_ms`, and `prefill_telemetry` (`worker_id`, `layers: [start, end]`, `compute_ms`, `forward_rpc_ms`, `payload_in_bytes`, `payload_out_bytes`).

### Environment Variables
- `OPENGP_NATIVE_DIR`: Overrides search path for compiled `opengp_native` extension binary.
- `RS_P2P_DIR`: Overrides search path for `rs_p2p` (`reed-solomon`) when passive checkpointing is enabled.
- `OPENGP_DISABLE_VULKAN=1`: Disables Vulkan GPU probing inside `Inference-System` at runtime without rebuilding.

---

## 5. Multi-Laptop LAN & Cross-NAT Deployment Troubleshooting

1. **Always Advertise Reachable IPs (`--advertise-host` / `--p2p-advertise-host`):**
   - In `--transport grpc`, workers bind `--host 0.0.0.0` and must pass `--advertise-host <LAN_IP>` (otherwise `ActiveWorkerServer` advertises `127.0.0.1`).
   - In `--transport p2p`, pass `--p2p-advertise-host <PUBLIC_OR_LAN_IP>` on `CentralServer` so its co-hosted `p2p_relay_addrs` are dialable across hosts. Behind strict symmetric NAT, pass `--p2p-no-direct` on workers.
2. **Avoid Split-Brain Passive DHT Overlays:**
   - All `k + m` passive storage nodes in `reed-solomon` must belong to **one** connected `KadDHT` overlay: pass each node's printed multiaddrs to `--seeds` (even across multiple `main.py seed` instances, and `--relays <relay_multiaddr>` when behind NAT). Active nodes run in `DHTMode.CLIENT` and never enter passive routing tables.
3. **Cross-Laptop Connectivity & TLS Diagnostics:**
   - Verify LAN IPs (`hostname -I` on Linux, `ipconfig getifaddr en0` on macOS), listening sockets (`lsof -nP -iTCP:50050 -sTCP:LISTEN` and `4001`), and reachability (`ping`, `nc -vz -w 3 <ip> <port>`).
   - On macOS, permit `.venv/bin/python` under **System Settings -> Network -> Firewall** and **Privacy & Security -> Local Network**.
   - `GRPC_CHANNEL_OPTIONS` uses `("grpc.min_reconnect_backoff_ms", 5000)` (`initial=500ms`, `max=10000ms`), avoiding premature connect timeouts on slow Wi-Fi handshakes.
   - For gRPC TLS errors, ensure `--tls-server-name` matches a certificate SAN (or include the server IP/hostname in SANs) and pass matching `--tls-ca` / `--tls-cert` / `--tls-key`. For P2P connections, keep persistent `--p2p-key` files (`0600`) and matching `--p2p-psk` values if configured.
4. **Known Observability Polish Items (Current Behavior):**
   - If passive storage has `< k + m` reachable peers, async checkpoint retries log full warnings on every checkpoint interval (no retry cooldown yet; active inference continues unaffected).
   - When a downstream worker crashes mid-prompt, its upstream peer logs the initial `UNAVAILABLE` message before failover rewires `next_peer_endpoint` / `next_peer_id`.
