# Architecture, Terminology & Modes

This document defines every core term in `opengp-active-node` (`opengp_mesh`), maps each role to its exact implementation, and explains every supported operating mode.

---

## 1. Core Terminology & Component Roles

### BOINC-Style Central Server (`CentralServer`)
- **Code:** [coordinator.py](../src/opengp_mesh/server/coordinator.py), [registry.py](../src/opengp_mesh/server/registry.py)
- **gRPC Service:** `CoordinatorService` (`RegisterWorker`, `Heartbeat`, `GetClusterStatus`, `SubmitBatch`)
- **Role:** The **control-plane coordinator** (not necessarily a GPU compute node). It maintains live worker registrations and hardware profiles in `WorkerRegistry`, inspects target GGUF dimensions, partitions Transformer layers across workers via `LayerPlanner`, computes the cluster-wide `effective_ctx_size`, serializes prompt batches via `self._batch_lock`, resets KV/SSM state between prompts (`ResetSession`), automatically re-hydrates crashed/rejoined workers between prompts, and orchestrates M4 mid-prompt failover.
- In `--gateway-mode server`, `CentralServer` also hosts the `Gateway` (`PerceptionPipeline` + `RespondingEngine`). In `--gateway-mode worker`, it is a **zero-model coordinator** that holds no GGUF files at all.

### Active Compute Worker (`ActiveWorkerServer`)
- **Code:** [worker_node.py](../src/opengp_mesh/worker/worker_node.py), [model_catalog.py](../src/opengp_mesh/worker/model_catalog.py), [transport.py](../src/opengp_mesh/common/transport.py), [p2p_transport.py](../src/opengp_mesh/common/p2p_transport.py)
- **Service (`--transport grpc|p2p`):** `ActiveWorkerService` (`InspectModel`, `AssignStage`, `ForwardActivation`, `ResetSession`, `UnloadStage`, `RunPrompt`, `GetStageState`, `FlushCheckpoint`, `RestoreStage`, `UpdateNextPeer`) transported either over gRPC HTTP/2 (`GrpcWorkerServerTransport`, default) or framed `RpcFrame` streams over `py-libp2p` `/opengp/active/1.0.0` (`P2PWorkerServerTransport` with mutual TLS 1.3 `libp2p-tls`, Circuit Relay v2, DCUtR, and AutoNAT).
- **Role:** A **compute daemon** running on each machine contributing CPU or GPU resources. At startup it scans local `.gguf` files via `ModelCatalog`, probes its hardware via `opengp_native.probe_hardware()`, binds `ActiveWorkerService` (direct gRPC or direct/relayed `py-libp2p`), auto-discovers coordinator relay multiaddrs if needed in `p2p` mode, and connects to `CentralServer` (`CoordinatorService`, with optional gRPC TLS/mTLS) for background registration and periodic heartbeats. Once assigned a `StageAssignment`, it pins/streams `[layer_start .. layer_end)` inside `opengp_native.ReasoningEngine` and chains `ActivationPacketMsg` payloads directly to downstream peers (`PeerTarget(endpoint, peer_id, peer_addrs)`).

### Gateway (`Gateway`)
- **Code:** [gateway.py](../src/opengp_mesh/common/gateway.py)
- **Native Modules:** `opengp_native.PerceptionPipeline` (Phase 1) + `opengp_native.RespondingEngine` (Phase 3)
- **Role:** The **front-end and back-end driver** that turns user text into initial embeddings (`H_0`) and turns the Tail's final hidden vector (`H_L[-1]`) back into sampled, streamed UTF-8 text. Specifically, `Gateway` owns:
  1. **Phase 1 (`PerceptionPipeline`):** Chat prompt templating, dynamic regex splitting, $O(M \log M)$ BPE tokenization, and zero-VRAM Host `mmap` `token_embd.weight` lookup (`0 MB VRAM`) to produce `H_0` (`[n_tokens, d_model]` FP32) and `pos_ids`. Also provides single-token decode embedding (`embed_token_packet()`) and batched replay (`build_h0_packet()`).
  2. **Phase 3 (`RespondingEngine`):** `LmHead` unembedding (`output.weight` or tied `token_embd.weight`, placed on CPU by default via `--lm-head cpu`), `Sampler` (repetition penalty, temperature, Top-K, Min-P, Top-P, greedy fast-path), dynamic `eot_token_ids` stop checking, and streaming UTF-8 `Detokenizer`.
  3. **Autoregressive Loop (`Gateway.run_prompt()`):** Executes prefill (`step=0`) followed by per-token decode (`step=1, 2, ...`).
- **Key Implementation Detail:** The exact same `Gateway` class runs in both `--gateway-mode server` and `--gateway-mode worker`. Transport is decoupled by dependency-injecting `forward_fn` (how `H_0`/`H_t` enters Stage 0 and returns `H_L[-1]`) and optional `recover_fn`.

### Pipeline Stage (`StageAssignment`), Head, Intermediate, and Tail
- **Code:** [models.py](../src/opengp_mesh/common/models.py), [layer_planner.py](../src/opengp_mesh/common/layer_planner.py)
- **Stage (`StageAssignment`):** One active worker owning a contiguous half-open Transformer block range `[layer_start .. layer_end)` (`0 <= layer_start < layer_end <= n_layers`), a `stage_index`, and a downstream `next_peer_endpoint`.
- **Head (Stage 0):** The stage with `stage_index == 0` (`layer_start == 0`). Receives `H_0` from the Gateway (or runs Gateway locally when `enable_gateway=True` in `worker` mode).
- **Intermediate Stage:** Any stage with `0 < stage_index < len(stages) - 1`. Runs `ReasoningEngine.forward_packet()`, updates `next_layer = layer_end`, and forwards `[n_tokens, d_model]` activations to `next_peer_endpoint`. Sets `apply_final_norm = 0`.
- **Tail (`is_tail=True`):** The final stage (`layer_end == n_layers`, `next_peer_endpoint == ""`). Sets `apply_final_norm = 1` so `ReasoningEngine` applies `output_norm.weight`, then extracts **only the last token's FP32 row** (`out_pkt.last_token_bytes()`, `d_model * 4` bytes) and returns `ForwardResult.final_hidden_vec` back up the call chain.

### Hot Standby Worker
- **Code:** `_select_active_workers()` in [coordinator.py](../src/opengp_mesh/server/coordinator.py#L88-L103)
- **Role:** A live registered worker that has the target model in `available_models` but was not placed into the active pipeline — either because `--max-active-workers` capped the pipeline size (e.g., 4 workers running with `--max-active-workers 3`) or because there were more workers than model layers (`len(workers) > n_layers`). A standby holds **no loaded weights** (`active_session_id == ""`) until promoted during M4 failover.

### Passive Storage Peer & Overlay (`reed-solomon` / `rs_p2p`)
- **Code:** [passive_store.py](../src/opengp_mesh/common/passive_store.py), sibling repo `../reed-solomon`
- **Role:** External storage volunteer nodes running `rs_p2p.PassivePeerServer` over `py-libp2p` (`/opengp/storage/1.0.0`, mutual TLS 1.3 `libp2p-tls`, Circuit Relay v2, DCUtR, AutoNAT) and native `KadDHT` **Server Mode** (`DHTMode.SERVER`). When enabled via `--passive-seeds` (`py-libp2p` multiaddrs), non-tail active workers lazily instantiate `CheckpointManager` and connect via `rs_p2p.ActiveNodeClient` in **DHT Client Mode** (`DHTMode.CLIENT`, `listen_port=-1`) — keeping compute node churn completely out of passive routing tables. Passive relays Reed-Solomon `(k, m)` encode boundary activations `H_L` (`zfec`), disperse shards across `k + m` distinct XOR-ordered peers, and store checkpoint manifests in `KadDHT` namespace `/storage_index/`.

### Runtime Identifiers & Metrics
- **`session_id`:** 12-hex-character UUID minted by `CentralServer._assign_workers_locked()` for each pipeline assignment. Every stage validates `request.session_id == self._session_id` on `ForwardActivation`, `ResetSession`, `RunPrompt`, `FlushCheckpoint`, `RestoreStage`, and `UpdateNextPeer`.
- **`run_tag`:** 8-hex-character UUID inside `CheckpointManager` rotated on every `ResetSession` (`CheckpointManager.reset()`), isolating checkpoint IDs between sequential prompts within the same `session_id`.
- **`effective_ctx_size`:** `min(actual_ctx_size)` across all assigned stages. Because C++ `ReasoningEngine::initialize()` auto-halves `ctx_size` if a node's VRAM cannot hold the requested KV cache, `CentralServer` clamps the cluster context window to the tightest worker so decode stops cleanly (`stop_reason="ctx_limit"`) before any stage overflows its KV buffer.
- **`n_resident_layers` / `n_streamed_layers`:** Reported per stage by `ReasoningEngine`. Resident layers stay pinned permanently in GPU VRAM; streamed layers are loaded on demand from zero-copy Host `mmap` into a reusable single-layer GPU staging buffer.
- **`ActivationPacket` (`H_0` / `H_L`):** Wire/in-memory tensor container carrying `hidden_states` (`[n_tokens, d_model]`), `pos_ids`, `next_layer`, `final_norm_applied`, and wire `dtype` (`"f32"` or `"f16"`).
- **`n_past` & `step_id`:** `n_past` (`engine.get_kv_n_past()`) is the number of token positions currently populated in a stage's KV cache (`0 .. ctx_size`). `step_id` is the Gateway's step counter (`0` for prefill, `1, 2, ...` for decode steps).
- **`StageTelemetry`:** Per-stage execution record collected on every `ForwardActivation` return path (`worker_id`, `layer_start`, `layer_end`, `compute_ms`, `forward_rpc_ms`, `payload_in_bytes`, `payload_out_bytes`).

---

## 2. Gateway Modes (`--gateway-mode server | worker`)

Both gateway modes execute the **exact same `Gateway` code** and produce **bit-identical greedy outputs**. They differ only in **where `Gateway` lives** and **who holds a local copy of the GGUF for Phase 1 / Phase 3**.

```mermaid
flowchart TB
    subgraph ServerMode["--gateway-mode server (Central Server Hosts Gateway)"]
        direction LR
        CS1["CentralServer + Gateway\n(Needs GGUF, 0 MB VRAM Host mmap)"] -->|"ForwardActivation H_0 / H_t"| S0A["Stage 0\n[0..L1)"]
        S0A -->|"ForwardActivation H_L1"| S1A["Stage 1\n[L1..L2)"]
        S1A -->|"ForwardActivation H_L2"| STA["Tail Stage\n[L2..L)"]
        STA -->|"Final H_L[-1] (d_model*4 B)"| CS1
    end

    subgraph WorkerMode["--gateway-mode worker (Zero-Model Server, Stage 0 Hosts Gateway)"]
        direction LR
        CS2["CentralServer\n(Zero GGUF Files)"] -->|"RunPrompt (stream PromptStreamChunk)"| S0B["Stage 0 + Gateway\n[0..L1)"]
        S0B -->|"ForwardActivation H_L1"| S1B["Stage 1\n[L1..L2)"]
        S1B -->|"ForwardActivation H_L2"| STB["Tail Stage\n[L2..L)"]
        STB -->|"Final H_L[-1] (d_model*4 B)"| S0B
    end
```

### Mode Comparison

| Aspect | `--gateway-mode server` (Default) | `--gateway-mode worker` |
| :--- | :--- | :--- |
| **GGUF Required on Central Server?** | **Yes** (`--model /path/to/model.gguf`). | **No** (pass `--model-id <name>` or `--model <id>`). |
| **Model Inspection Path** | `CentralServer._inspect_target_model()` calls `opengp_native.inspect_model()` locally. | `CentralServer._inspect_target_model()` calls `ActiveWorkerService.InspectModel` on an eligible live worker. |
| **Where `Gateway` Runs** | Inside `CentralServer._gateway` (initialized in `_assign_workers_locked()`). | Inside Stage 0 `ActiveWorkerServer._gateway` (when `AssignStageRequest.enable_gateway=True`). |
| **Stage 0 Selection** | Sorted purely by hardware capability via `LayerPlanner`. | `LayerPlanner` places `--gateway-worker` (if specified) at Stage 0 (`enable_gateway=True`); otherwise highest-capability worker becomes Stage 0. |
| **Prompt Execution Path** | `CentralServer` calls `self._gateway.run_prompt()` directly; each step sends `ForwardActivation` RPC to Stage 0. | `CentralServer` calls `ActiveWorkerService.RunPrompt` streaming RPC on Stage 0; Stage 0 executes `self._engine.forward_packet()` in-process and sends `ForwardActivation` to Stage 1 (or returns directly if 1-worker Tail). |
| **Wire Hops per Decode Token** | `Gateway -> Stage 0 -> ... -> Tail` (N network hops for N workers). | `Stage 0 (Gateway + Stage 0) -> Stage 1 -> ... -> Tail` (N-1 network hops, plus streamed token chunks back to `CentralServer`). |
| **Mid-Prompt Failover Hook** | `Gateway.run_prompt(..., recover_fn=...)` intercepts failed `forward_fn` and returns recovered `(h_last, tels)` in-place. | `RunPrompt` stream errors/breaks are caught by `CentralServer`, which runs `_recover_and_restore_locked()` and restarts `RunPrompt` with `resume_generated_token_ids` and `resume_h_last`. |
| **Best Used When** | The coordinator host has local storage/RAM for the GGUF or you want centralized tokenization/sampling. | The coordinator is a lightweight control-only machine or you want Stage 0 compute + Gateway co-located to save one RPC hop. |

### Implementation Details

- **`--gateway-mode server`** ([coordinator.py](../src/opengp_mesh/server/coordinator.py#L440-L450), [coordinator.py](../src/opengp_mesh/server/coordinator.py#L1508-L1567)):
  - `CentralServer.__init__` verifies `model_path` exists on disk and derives `model_id` from `resolved.name` unless `--model-id` overrides it.
  - `_assign_workers_locked()` initializes `Gateway()` once with `lm_head_device`, `gpu_device_id`, and `n_threads`.
  - `_run_single_prompt_locked()` defines `forward_fn(pkt, step_id)` calling `Stage 0` `ForwardActivation` (auto-resetting a stale gRPC stub once on `UNAVAILABLE`) and `recover_fn(...)` calling `_recover_and_restore_locked(..., build_h0_fn=gw.build_h0_packet)`.

- **`--gateway-mode worker`** ([coordinator.py](../src/opengp_mesh/server/coordinator.py#L314-L330), [coordinator.py](../src/opengp_mesh/server/coordinator.py#L1569-L1665), [worker_node.py](../src/opengp_mesh/worker/worker_node.py#L355-L364), [worker_node.py](../src/opengp_mesh/worker/worker_node.py#L1025-L1198)):
  - `CentralServer.__init__` accepts `--model-id` (or `--model` as canonical ID) without requiring a local file.
  - `_inspect_target_model()` iterates eligible workers calling `InspectModel`.
  - `LayerPlanner.plan_range()` sets `enable_gateway = (gateway_mode == "worker" and start == 0 and idx == 0)`.
  - `ActiveWorkerServer.handle_assign_stage()` initializes `self._gateway` when `request.enable_gateway` is `True`.
  - `ActiveWorkerServer.handle_run_prompt()` acquires `self._prompt_lock`, runs `gateway.run_prompt()` in a daemon thread `run-prompt-<worker_id>`, pushes `("token" | "done" | "error")` into a `queue.SimpleQueue`, and yields `PromptStreamChunk` messages back to `CentralServer`.

---

## 3. Central Server Operating Modes (`main.py server`)

`main.py server` supports three mutually compatible/distinct execution lifetimes:

| Server Mode | Trigger Flag | Worker Wait Timeout (`--wait-timeout` unset) | Pipeline Lifetime | Primary Input / Client Interface |
| :--- | :--- | :--- | :--- | :--- |
| **Persistent BOINC Daemon** | `--serve` | `None` (waits indefinitely for `--min-workers`) | Stays alive with weights pinned until `SIGINT`/`SIGTERM`; serves unlimited jobs. | External `main.py submit` / `main.py status` RPC clients (plus optional initial `--prompts` / `--prompts-file` at boot). |
| **Interactive REPL** | `-i` / `--interactive` | `60.0` seconds | Runs optional initial `--prompts`, then keeps weights pinned across terminal turns until `/quit`, `/exit`, or EOF. | Terminal `input("> ")` loop with built-in `/status` and `/quit` (`/exit`) commands. |
| **One-Shot Batch Runner** | *(default: neither `--serve` nor `-i`)* | `60.0` seconds | Runs one batch (or default prompt `"What is the capital of France? Answer concisely."`), optionally writes `--out`, then calls `server.stop()` (`UnloadStage`). | `--prompts` / `--prompts-file` on the CLI; exits `0` cleanly when finished. |

**Implementation Notes ([main.py](../main.py#L266-L393)):**
- `--serve` and `--interactive` (`-i`) cannot be combined (`main.py` exits with code `2`).
- In Interactive REPL mode, each entered line executes `server.run_batch([line], ...)`, which calls `reset_session()` before the turn — each line is an independent prompt rather than a multi-turn KV-retained conversation.
- In `--serve` mode, `CoordinatorService` continues serving `GetClusterStatus`, `SubmitBatch` (serialized via `CentralServer._batch_lock`), `RegisterWorker`, and `Heartbeat` concurrently on gRPC server threads.

---

## 4. Worker Registration & Hardware Device Modes (`main.py worker`)

### Registration Modes (`--register-timeout`)
- **Order-Independent Background Registration (`--register-timeout 0`, default):**
  - `ActiveWorkerServer.start(..., wait_for_registration=False)` makes one non-blocking attempt `_try_register_once()`. If `CentralServer` is not up yet, the worker logs and proceeds to serve `ActiveWorkerService`, while `_heartbeat_loop()` retries registration every `min(_hb_interval, 1.0)` seconds (`1.0s` by default).
  - If `CentralServer` restarts later, the worker's next `Heartbeat` receives either `ok=False` (`"Unknown worker ..."`) or an RPC transport failure; `_heartbeat_loop()` clears `self._registered` and automatically re-registers within ~1 second.
- **Blocking Registration (`--register-timeout > 0`):**
  - `ActiveWorkerServer.start(..., wait_for_registration=True)` polls `_try_register_once()` every `0.25s` up to `--register-timeout` seconds and raises `RuntimeError` if the server cannot be reached in time. Once registered, `_heartbeat_loop()` still auto-re-registers on later disconnects/restarts.

### Hardware & Device Placement Modes (`--device`, `--lm-head`)
- **Compute Device (`--device auto | gpu | cpu` in [worker_node.py](../src/opengp_mesh/worker/worker_node.py#L202-L219)):**
  - `cpu`: Calls `probe_hardware(-1, n_threads, False)` and overrides the reported `HardwareInfo` to pure CPU (`backend_kind="CPU"`, `is_gpu=False`, `free_vram_bytes=0`) so `LayerPlanner` scores the worker by `cpu_threads` and host RAM, and `ReasoningEngine` initializes with `DevicePreference.CPU`.
  - `auto` (default): Calls `probe_hardware(gpu_device_id, n_threads, allow_slow_igpu=False)`. In `Inference-System`, priority is **CUDA -> Metal -> Vulkan -> CPU**; if only a Vulkan iGPU is present, `BackendSelector` runs a ~9 MB `Q4_K` matvec micro-benchmark and keeps slower iGPUs on CPU unless they beat CPU by >= 10%.
  - `gpu`: Calls `probe_hardware(gpu_device_id, n_threads, allow_slow_igpu=True)`, bypassing the Vulkan iGPU speed gate so the iGPU is forced active.
- **LM Head Placement (`--lm-head cpu | auto | gpu` on `server`, default `cpu`):**
  - Passed into `RespondingOptions.lm_head_device` inside `Gateway.initialize()`.
  - Default `"cpu"` keeps `output.weight` / tied `token_embd.weight` in zero-VRAM Host `mmap` so the Gateway consumes **0 MB VRAM** (critical when `CentralServer` runs on a GPU-less coordinator or shares Stage 0's GPU).

---

## 5. Precision, Passive Checkpointing & Failover Modes

### Precision Settings
- **Wire Activation Dtype (`--dtype f32 | f16`, default `f32`):** Controls `packet_to_proto()` serialization between Gateway and workers ([activation_wire.py](../src/opengp_mesh/common/activation_wire.py)). `f16` halves inter-node bandwidth at slight rounding cost; `f32` guarantees bit-exact parity with C++ `opengp_infer`. Note that Tail's `ForwardResult.final_hidden_vec` is **always** FP32 (`d_model * 4` bytes).
- **KV Cache Precision (`--kv-precision f16 | f32`, default `f16`):** Controls `ReasoningOptions.kv_precision` and the per-token KV cost (`kv_bytes_per_token_per_attn_layer_f16` vs `f32`) used by `LayerPlanner`.
- **Checkpoint Dtype (`--checkpoint-dtype f32 | f16`, default `f32`):** Controls precision of `H_L` buffers offloaded to `rs_p2p` (or held in failed RAM tails) by `CheckpointManager`.

### Passive Storage & Failover Policies (`--passive-seeds`, `--failover-policy`)
- **Default (`--passive-seeds` omitted):** `PassiveStorageConfig(enabled=False)` (`passive=OFF`), zero imports of `rs_p2p` or `zfec`, and `--failover-policy` defaults to `"off"`.
- **When `--passive-seeds` is provided:** `PassiveStorageConfig(enabled=True)` (`passive=ON`) and `--failover-policy` defaults to `"auto"`.
- **Explicit `--failover-policy` values:**

| Policy | Step A: Already-Restarted Rejoin | Step B: Hot Standby Replacement | Step C: Wait `--failover-wait-sec` for Rejoin | Step D: Dynamic Suffix Re-Slicing | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`off`** | — | — | — | — | Raises immediately on mid-prompt stage failure (except single `UNAVAILABLE` pre-output retry in `worker` gateway mode). |
| **`auto`** | Yes | Yes | Yes (also accepts newly joined standbys) | Yes (also fallback if Step B/C `AssignStage` fails) | Default when `--passive-seeds` is set; full cascade. |
| **`standby`** | Yes | Yes | No | No | Fails if no standby covers the dead stage(s). |
| **`rejoin`** | Yes | No | Yes | No | Waits only for the crashed `worker_id` to restart/re-register. |
| **`reslice`** | Yes | No | No | Yes | Immediately re-slices suffix `[layer_anchor .. n_layers)` across surviving workers. |

> **Note:** Even with `passive=OFF`, explicitly passing `--failover-policy auto` (or `standby`/`rejoin`/`reslice`) enables mid-prompt topology repair using **Level-3 `H_0` Gateway prefill replay** (see [FAILOVER_AND_CHECKPOINTING.md](FAILOVER_AND_CHECKPOINTING.md)).
