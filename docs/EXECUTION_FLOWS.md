# Execution Flows & Lifecycles

This document traces the five main runtime execution flows in `opengp-active-node`, referencing exact classes, methods, RPCs, and memory/wire contracts.

---

## Flow 1: Cluster Bootstrap, Order-Independent Registration & Heartbeats

Workers and `CentralServer` can start in **any order**. By default (`--register-timeout 0`), a worker never fails if the server is not reachable yet, and automatically re-registers whenever the server restarts.

```mermaid
sequenceDiagram
    participant W as "ActiveWorkerServer (w0)"
    participant CS as "CentralServer (CoordinatorService)"
    participant REG as "WorkerRegistry"

    Note over W: Scan GGUF files, probe hardware, bind gRPC or ActiveP2PNode (/opengp/active/1.0.0)
    opt transport == "p2p"
        W->>CS: GetClusterStatus (discover p2p_relay_addrs, optional gRPC TLS)
        W->>CS: Circuit Relay v2 Reserve (/p2p-circuit slot on CentralServer relay)
    end
    W->>CS: RegisterWorker (initial non-blocking try, with peer_id + peer_addrs)
    Note over W,CS: If CS is not up yet, W starts heartbeat thread anyway

    loop Heartbeat Loop (1s while unregistered, else heartbeat_interval_sec=5s)
        W->>CS: RegisterWorker (worker_id, endpoint, peer_id, peer_addrs, HardwareProfileMsg, available_models)
        CS->>REG: register() -> store WorkerRecord (PeerTarget), bump _reg_seq, notify_all()
        CS-->>W: RegisterWorkerResponse(ok=true, heartbeat_interval_sec=5.0, transport_mode, p2p_relay_addrs)
    end

    loop Steady-State Heartbeat (every 5.0s)
        W->>CS: Heartbeat(worker_id, active_session_id, vram_used_bytes, peer_addrs)
        CS->>REG: heartbeat() -> refresh monotonic last_heartbeat & peer_addrs
        alt Server knows worker
            CS-->>W: HeartbeatResponse(ok=true)
        else Server restarted or entry missing
            CS-->>W: HeartbeatResponse(ok=false, error="Unknown worker ...")
            Note over W: Marks _registered=false, refreshes relays if needed & re-runs RegisterWorker
        end
    end
```

### Implementation Details
- **Model Discovery ([model_catalog.py](../src/opengp_mesh/worker/model_catalog.py), [main.py](../main.py)):** If neither `--models-dir` nor `--model` is passed to `main.py worker`, `main.py` checks whether `../Inference-System/models` exists and adds it automatically. `ModelCatalog` indexes each `.gguf` by filename (`qwen2-0_5b-instruct-q4_k_m.gguf`) and unambiguous stem.
- **Liveness Tracking ([registry.py](../src/opengp_mesh/server/registry.py)):** `WorkerRegistry` stores monotonic `registered_at` and `last_heartbeat` timestamps under an `RLock` + `Condition`, including each worker's `PeerTarget` (`endpoint`, `peer_id`, `peer_addrs`). `list_live_workers()` and `get_worker()` exclude any worker whose `(now - last_heartbeat) > stale_timeout_sec` (`20.0s` default) and optionally filter by `model_id` (matching exact name, basename, or stem).
- **Endpoint Advertising & NAT Relays ([worker_node.py](../src/opengp_mesh/worker/worker_node.py), [p2p_transport.py](../src/opengp_mesh/common/p2p_transport.py)):**
  - In `grpc` mode: binding `--host 0.0.0.0` without `--advertise-host` advertises `127.0.0.1:<port>`. Multi-machine LAN clusters **must** pass `--advertise-host <LAN_IP>`.
  - In `p2p` mode: `CentralServer` co-hosts a Bootstrap + Circuit Relay v2 node (`P2PWorkerClientPool`) and returns its `p2p_relay_addrs` in `ClusterStatusResponse` / `RegisterWorkerResponse`. If `--p2p-relay` is omitted, workers automatically reserve slots on `CentralServer`'s relay before registering, and pass `--p2p-no-direct` when behind strict symmetric NAT to operate exclusively over `/p2p-circuit`.

---

## Flow 2: Model Inspection, Hardware-Aware `LayerPlanner`, and `AssignStage`

Once `CentralServer` has waited for `min_workers` matching `model_id`, `assign_pipeline()` slices the model proportionally across active workers and loads weights/KV caches once per session.

### Step-by-Step Assignment Sequence
1. **Wait & Standby Selection (`assign_pipeline()` in [coordinator.py](../src/opengp_mesh/server/coordinator.py#L585-L630)):**
   - Calls `registry.wait_for_workers(model_id, min_workers, wait_timeout_sec)`.
   - If `--max-active-workers` is set (`> 0`), `_select_active_workers()` sorts candidates by `_worker_sort_key` (discrete GPU -> iGPU -> CPU -> free VRAM/threads -> `worker_id`), ensures `--gateway-worker` stays at index `0` in `worker` gateway mode, and truncates to `max_active_workers`. Remaining live workers stay idle as **hot standbys**.
2. **Model Metadata Inspection (`_inspect_target_model()`):**
   - `--gateway-mode server`: Calls `opengp_native.inspect_model(str(self._model_path))` locally.
   - `--gateway-mode worker`: Calls `ActiveWorkerService.InspectModel` on eligible workers until one returns `ModelInfo` (`n_layers`, `d_model`, `layer_weight_bytes`, KV bytes/token, `tied_embeddings`, etc.).
3. **Proportional Layer Slicing (`LayerPlanner.plan()` / `plan_range()` in [layer_planner.py](../src/opengp_mesh/common/layer_planner.py)):**
   - **Per-layer memory cost:**
     ```text
     layer_cost_bytes = max(1.0, avg_layer_bytes + ctx_size * kv_bytes_per_token_per_attn_layer)
     ```
     (`avg_layer_bytes` uses the exact sum of `layer_weight_bytes[start:end]` when present.)
   - **GPU capacity scoring (`hw.is_gpu and hw.free_vram_bytes > 0`):**
     - `usable = free_vram_bytes * clamp(vram_utilization, 0.10, 0.95)`
     - If Vulkan iGPU (`backend_kind == "VULKAN"` and `is_igpu`): `usable = min(usable, free_vram_bytes // 2)` (shared UMA safety cap).
     - Headroom reserve (`_GPU_HEADROOM_BYTES = 512 MiB`): `budget = (usable - 512 MiB)` if `usable > 512 MiB` else `usable // 2`.
     - `resident_cap = int(budget // layer_cost_bytes)` and `weight_score = max(1.0, budget / layer_cost_bytes)`.
   - **CPU capacity scoring:**
     - `ram_cap = max(1, int(free_ram * 0.65) // layer_cost_bytes)` (defaulting `free_ram` to `4 GiB` if `0`).
     - **Mixed GPU + CPU pool:** Conservative CPU weight `min(ram_cap, max(1.0, cpu_threads * 0.25), max(1.0, max_gpu_score * 0.20))` so CPU nodes do not bottleneck fast GPUs.
     - **All-CPU pool:** Proportional to threads: `min(ram_cap, cpu_threads)`.
   - **Deterministic worker ordering & truncation:**
     - Sorted by `(-is_discrete_gpu, -is_gpu, -round(weight_score, 6), worker_id)`.
     - In `worker` mode with explicit `--gateway-worker`, that worker is moved to Stage `0`.
     - If `len(scored) > span` (`span = layer_end - layer_start`), excess workers are dropped so every stage owns at least 1 layer.
   - **Distribution + overflow pass:**
     - Starts with `1` layer per stage, distributes remaining `span - k` layers proportionally using largest-remainder rounding, then runs an iterative overflow loop transferring layers from any stage exceeding its `resident_cap` (GPU) / `ram_cap` (CPU) to peers with spare headroom (preferring GPUs first).
   - **Topology flags:** Stage `i` gets `next_peer_endpoint = scored[i+1].endpoint`, `next_peer_id = scored[i+1].peer_id`, and `next_peer_addrs = scored[i+1].peer_addrs` (all empty on the last stage), `is_tail = (idx == k - 1 and target_end == model.n_layers)`, and `enable_gateway = (gateway_mode == "worker" and start == 0 and idx == 0)`.
4. **Parallel `AssignStage` + Pre-Warm + Rollback ([coordinator.py](../src/opengp_mesh/server/coordinator.py)):**
   - Mints a 12-hex `session_id` and dispatches `AssignStage` concurrently across all stages via the configured `WorkerClientPool` (`grpc` or `p2p`).
   - Each worker resets previous state (`_unload_locked()`), initializes `ReasoningEngine` for `[layer_start .. layer_end)` (`apply_final_norm = 1` only if `is_tail`), initializes `Gateway` if `enable_gateway`, instantiates `CheckpointManager` if `passive_storage.enabled`, and creates + **pre-warms** its downstream `WorkerClient` (`_create_peer_client()` / `prewarm()`, establishing direct TCP or Circuit Relay + DCUtR connections before token 0).
   - If any stage fails, `CentralServer` sends `UnloadStage` to all succeeded stages and raises `RuntimeError`.
5. **Context Clamping & Server Gateway Init:**
   - `self.effective_ctx_size = min(s.actual_ctx_size for s in assignments)` (logs a warning if a worker auto-halved `ctx_size` under tight VRAM).
   - In `--gateway-mode server`, `CentralServer` initializes `self._gateway` once (Phase 1 `mmap` + Phase 3 `LmHead`).

---

## Flow 3: Inference Data Plane (Prefill & Autoregressive Decode)

### Variant A: `--gateway-mode server`

```mermaid
sequenceDiagram
    participant GW as "CentralServer.Gateway"
    participant S0 as "Stage 0 [0..L1)"
    participant S1 as "Stage 1 [L1..L2)"
    participant ST as "Tail [L2..L)"

    Note over GW: Phase 1 Perception produces H_0 [P x d_model] FP32 and pos_ids=[0..P-1]
    GW->>S0: ForwardActivation(step_id=0, n_tokens=P, next_layer=0, H_0)
    S0->>S0: ReasoningEngine.forward_packet() -> writes KV[0..P-1]
    S0-->>S0: Optional async CheckpointManager.record_packet(H_L1)
    S0->>S1: ForwardActivation(step_id=0, n_tokens=P, next_layer=L1, H_L1)
    S1->>S1: ReasoningEngine.forward_packet() -> writes KV[0..P-1]
    S1-->>S1: Optional async CheckpointManager.record_packet(H_L2)
    S1->>ST: ForwardActivation(step_id=0, n_tokens=P, next_layer=L2, H_L2)
    ST->>ST: ReasoningEngine.forward_packet() + final RMSNorm + cache H_L[-1]
    ST-->>S1: ForwardResult(final_hidden_vec=H_L[-1] [d_model*4 B], telemetry)
    S1-->>S0: ForwardResult(final_hidden_vec, telemetry)
    S0-->>GW: ForwardResult(final_hidden_vec, telemetry)

    loop Autoregressive Decode (step = 0 .. max_tokens - 1)
        GW->>GW: RespondingEngine.sample_next_bytes(h_last, recent_tokens)
        alt Stop token or max_tokens or n_past >= effective_ctx_size
            GW->>GW: RespondingEngine.flush() -> break
        else Continue generation
            GW->>GW: Detokenizer emits piece; embed_token_packet() builds H_t [1 x d_model]
            GW->>S0: ForwardActivation(step_id=step+1, n_tokens=1, pos_ids=[n_past], H_t)
            S0->>S1: ForwardActivation(n_tokens=1, H_L1)
            S1->>ST: ForwardActivation(n_tokens=1, H_L2)
            ST-->>S1: ForwardResult(final_hidden_vec=H_L[-1], telemetry)
            S1-->>S0: ForwardResult(final_hidden_vec, telemetry)
            S0-->>GW: ForwardResult(final_hidden_vec, telemetry)
        end
    end
```

### Variant B: `--gateway-mode worker`

```mermaid
sequenceDiagram
    participant CS as "CentralServer (Zero GGUF)"
    participant S0 as "Stage 0 + Gateway [0..L1)"
    participant S1 as "Stage 1 [L1..L2)"
    participant ST as "Tail [L2..L)"

    CS->>S0: RunPrompt(session_id, prompt, max_tokens, effective_ctx_size, sampler)
    Note over S0: S0 runs Gateway.run_prompt() inside run-prompt thread
    S0->>S0: Perception.process() -> H_0 -> local forward_packet() -> H_L1
    S0->>S1: ForwardActivation(step_id=0, n_tokens=P, H_L1)
    S1->>ST: ForwardActivation(step_id=0, n_tokens=P, H_L2)
    ST-->>S1: ForwardResult(H_L[-1], telemetry)
    S1-->>S0: ForwardResult(H_L[-1], telemetry)

    loop Decode Loop Inside Stage 0
        S0->>S0: sample_next_bytes() + decode_token()
        S0-->>CS: PromptStreamChunk(token_id, text_piece, is_final=false)
        S0->>S0: embed_token_packet() -> local forward_packet() -> H_L1
        S0->>S1: ForwardActivation(n_tokens=1, H_L1)
        S1->>ST: ForwardActivation(n_tokens=1, H_L2)
        ST-->>S1: ForwardResult(H_L[-1], telemetry)
        S1-->>S0: ForwardResult(H_L[-1], telemetry)
    end
    S0-->>CS: PromptStreamChunk(is_final=true, stop_reason, timings, telemetry)
```

### Wire & Loop Contracts ([gateway.py](../src/opengp_mesh/common/gateway.py), [activation_wire.py](../src/opengp_mesh/common/activation_wire.py))
- **Prefill (`step_id = 0`):** `PerceptionPipeline.process()` produces `[P x d_model]` FP32 embeddings (`pos_ids = [0 .. P-1]`). `Gateway` validates `0 < P <= effective_ctx_size`.
- **Wire Dtype (`--dtype f32 | f16`):** `packet_to_proto()` encodes intermediate payloads as FP32 (`4 B/elem`) or FP16 (`2 B/elem`); `proto_to_packet()` converts back into `opengp_native.ActivationPacket`.
- **Tail Return Optimization:** Only the Tail applies `output_norm.weight` and returns `final_hidden_vec = out_pkt.last_token_bytes()` (`d_model * 4` FP32 bytes), regardless of `n_tokens` during prefill.
- **Stop Conditions in `Gateway.run_prompt()`:**
  1. `RespondingEngine.is_stop_token(next_id)` -> `stop_reason = "EOT"` (checked **before** decoding/emitting the stop token).
  2. `max_tokens > 0 and len(generated_token_ids) >= max_tokens` -> `stop_reason = "max_tokens"`.
  3. `n_past >= effective_ctx_size` -> `stop_reason = "ctx_limit"` (prevents KV overflow).
  4. `max_tokens == 0` runs unbounded until EOT or `ctx_limit`.
  5. After loop exit, `RespondingEngine.flush()` drains any buffered partial UTF-8 bytes (`on_token(-1, tail)`).

---

## Flow 4: Sequential Batching & Remote `SubmitBatch` Streaming

Both local batches (`CentralServer.run_batch()`) and remote RPC submissions (`main.py submit` -> `CoordinatorService.SubmitBatch`) share the same serialized prompt loop:

1. **Client Preflight ([main.py](../main.py#L402-L410)):** `main.py submit` first calls `GetClusterStatus` and verifies `status.pipeline_ready` is `True` before calling `SubmitBatch`.
2. **FIFO Serialization (`_batch_lock`):** `CentralServer.handle_submit_batch()` acquires `self._batch_lock` so concurrent `submit` clients execute cleanly back-to-back without corrupting shared stage KV caches.
3. **Producer-Consumer Streaming ([coordinator.py](../src/opengp_mesh/server/coordinator.py#L1767-L1848)):** A daemon thread `submit-batch-<session_id>` runs `_run_single_prompt_locked()` for each prompt in sequence and puts `("token" | "prompt_done" | "batch_done" | "error")` events onto a `queue.SimpleQueue`, which the gRPC handler yields as `BatchStreamEvent`s while polling `context.is_active()`.
4. **Session Reset Between Prompts (`reset_session()`):** Before **each** prompt in `_run_single_prompt_locked()`, `CentralServer` resets `self._gateway` (if in `server` mode) and sends `ResetSession(session_id, propagate_downstream=False)` in parallel to every assigned worker. Each worker clears:
   - `ReasoningEngine.reset_kv_cache()`
   - `Gateway.reset()` (if Stage 0 in `worker` mode)
   - `CheckpointManager.reset()` (rotates `run_tag`, drops previous prompt's segment metadata)
   - `_last_step_id`, `_cached_tail_vec`, `_cached_d_model`
   Model weights stay pinned in VRAM/RAM, giving zero-reload turnaround between prompts.

---

## Flow 5: Between-Prompt Worker Crash & Automatic Stage Re-Hydration

When a worker crashes or restarts between prompts while `CentralServer` and healthy peers keep running (for example, in `--serve` or `-i` mode), restarting that worker with the **same `--worker-id`** triggers zero-reload recovery:

```mermaid
sequenceDiagram
    participant W2 as "Worker w2 (Crashed & Restarted)"
    participant CS as "CentralServer"
    participant W1 as "Upstream Worker w1"

    Note over W2: w2 process restarts with same --worker-id w2
    W2->>CS: RegisterWorker(worker_id="w2", endpoint=E2)
    CS->>CS: registry.register() + on_worker_registered("w2", E2)
    Note over CS: Spawns daemon thread rehydrate-w2 and acquires _batch_lock

    alt E2 == stage.endpoint and active_session_id != session_id
        CS->>W2: AssignStage(session_id, layers=[L2..L), is_tail=...)
        W2-->>CS: AssignStageResponse(ok=true, actual_ctx_size=...)
        Note over CS: Recomputes effective_ctx_size; healthy peers w0, w1 stay hot
    else E2 != stage.endpoint (worker restarted on new port/IP)
        CS->>CS: Re-run _assign_workers_locked() across selected workers
    end

    Note over CS,W1: Next SubmitBatch / run_batch prompt runs
    CS->>W1: ResetSession / ForwardActivation (gRPC or /opengp/active/1.0.0 RpcFrame)
    W1->>W2: ForwardActivation(next_msg)
    Note over W1,W2: On UNAVAILABLE, _forward_downstream_with_reconnect() rebuilds WorkerClient and retries once
```

### Pre-Prompt Safety Nets ([coordinator.py](../src/opengp_mesh/server/coordinator.py#L552-L583), [coordinator.py](../src/opengp_mesh/server/coordinator.py#L1481-L1506))
Even if a prompt arrives before the background `rehydrate-<worker_id>` thread finishes:
1. `_run_single_prompt_locked()` first acquires `_batch_lock` (waiting for any in-progress `_bg_rehydrate` to finish).
2. `_ensure_pipeline_hydrated_locked()` checks every stage's live `WorkerRecord`; if any worker has `rec.active_session_id != self.session_id`, it immediately calls `_rehydrate_stage_locked(stage)` (or refreshes the pipeline if an endpoint changed).
3. If `reset_session()` still encounters `"ResetSession mismatch"` (e.g., a worker restarted just before its stale heartbeat expired), `CentralServer` re-hydrates the mismatched stage(s) and retries `reset_session()`. If `reset_session()` still fails and `failover_policy != "off"`, it delegates to `_recover_and_restore_locked()`.
