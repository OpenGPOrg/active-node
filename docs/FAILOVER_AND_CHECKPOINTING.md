# Passive Checkpointing & Mid-Prompt Failover (M4)

Milestone 4 adds optional, lazy-loaded **Reed-Solomon passive checkpointing** (backed by `../reed-solomon` / `rs_p2p`) and **mid-prompt crash recovery** with zero-reload prefix preservation.

---

## 1. Design Philosophy: Boundary Activations Only & Strict Lazy Loading

1. **Why Checkpoint `H_L` Instead of KV Caches:**
   - Transformer KV/SSM caches are tied to a specific layer slice, quantization layout, and backend tensor memory, and grow large across layers.
   - Boundary hidden states `H_L` (`[T x d_model]`, where `L = layer_end`) are compact, backend-agnostic, and topology-independent: restoring `H_L` lets a replacement worker **either** keep the exact same `[layer_start .. layer_end)` slice (Standby/Rejoin) **or** dynamically re-slice the remaining layers `[L .. n_layers)` across fewer surviving workers.
2. **Never Checkpoint Tail & Never Import Passive Libraries by Default:**
   - When `--passive-seeds` is omitted, `PassiveStorageConfig.enabled` is `False` (`passive=OFF`). Neither `rs_p2p` nor `zfec` is imported ([passive_store.py](../src/opengp_mesh/common/passive_store.py#L35-L82)).
   - Tail stages never upload checkpoints (`_record_stage_output_locked(..., record_checkpoint=False)` in [worker_node.py](../src/opengp_mesh/worker/worker_node.py#L486-L508)); they cache only `cached_tail_vec` (`H_L[-1]`, FP32 `d_model * 4` bytes). When `passive=ON`, Tail still instantiates `CheckpointManager` solely so `RestoreStage` can fetch/verify upstream shards if Tail is replaced.

---

## 2. Asynchronous Passive Checkpointing (`CheckpointManager` & `rs_p2p`)

```mermaid
flowchart LR
    AW["Active Worker Stage (Non-Tail)"] -->|"record_packet(out_pkt)"| BUF["CheckpointManager\nPending Buffer + Single-Thread Pool"]
    BUF -->|"Flush on Prefill (seg 0) or\nevery checkpoint_interval decode tokens"| CLI["rs_p2p.ActiveNodeClient\n(DHTMode.CLIENT, port=-1)"]
    CLI -->|"StoreCheckpoint RPC\n(/opengp/storage/1.0.0, libp2p-TLS)"| RELAY["Random PassivePeerServer\n(DHTMode.SERVER)"]
    RELAY -->|"Store Chunk #0 Locally\nRS Encode (k, m) via zfec"| DISK0["Local DiskStorage"]
    RELAY -->|"Parallel StoreChunk RPCs\n(XOR-Ordered Peers + Failover)"| PEERS["k+m-1 Remote Passive Peers\n(Direct or Circuit Relay v2)"]
    RELAY -->|"Publish Validated Manifest"| DHT["KadDHT /storage_index/"]
```

### Buffering, Batching & Metadata ([passive_store.py](../src/opengp_mesh/common/passive_store.py#L237-L440))
- **Contiguous Position Enforcement:** `CheckpointManager.record_packet()` verifies `n_tokens > 0`, matching `d_model`, exact byte count, and strictly contiguous `pos_ids == [expected_next_pos .. expected_next_pos + n_tokens - 1]`.
- **Upload Cadence:**
  - Segment `0` (**prefill**) enqueues immediately so the prompt's full prefix activation is offloaded right away.
  - Subsequent **decode** tokens accumulate in `_pending_buf` and enqueue once `len(_pending_pos_ids) >= checkpoint_interval` (default `16`).
- **Checkpoint ID Format:** `opengp_{session_id}_{run_tag}_L{layer_end}_s{seg_idx}` (restricted to `[a-zA-Z0-9._-]` for `DiskStorage` path safety; `run_tag` rotates on every `ResetSession`).
- **Stored Metadata (`serializer_name="tensor"`):** `session_id`, `run_tag`, `worker_id`, `layer_index` (`layer_end`), `seg_index`, `d_model`, `dtype` (`f32` or `f16`), `shape` (`[n_tokens, d_model]`), `pos_start`, `pos_end`, `n_tokens`, and `payload_sha256`.

### Failure Isolation & Hybrid In-RAM Tail Fallback
- Active inference **never blocks or fails** on passive storage errors. `_upload_segment()` runs in a dedicated `ckpt-<worker_id>` thread (`max_workers=1`).
- If `send_checkpoint_activations()` fails (for example, `< k + m` passive peers reachable), the segment stays in RAM with `status="failed"` up to `_MAX_FAILED_TAIL_RAM_BYTES = 64 MiB` (oldest failed segments are pruned first if exceeded).
- When `CentralServer` calls `FlushCheckpoint` ([worker_node.py](../src/opengp_mesh/worker/worker_node.py#L650-L689), [passive_store.py](../src/opengp_mesh/common/passive_store.py#L441-L538)):
  1. Pending buffered tokens are enqueued and inflight uploads are awaited up to `FLUSH_TIMEOUT_SEC` (`30.0s`).
  2. The contiguous committed prefix `0 .. c - 1` becomes `checkpoint_ids` covering `[0 .. passive_covered_tokens)`.
  3. Any remaining suffix `c .. total_segs - 1` (inflight timed out or failed upload) is returned inline in `FlushCheckpointResponse.tail_hidden_states` (up to `_MAX_FLUSH_TAIL_RPC_BYTES = 32 MiB`) with `complete_on_passive=False`.
  - **Result:** Even if `0` segments reached `rs_p2p`, a surviving upstream peer serves its contiguous in-RAM tail to `RestoreStage`, keeping healthy prefix KV caches hot.

### Strict Integrity Checks on `RestoreStage`
When `RestoreStage` executes on a target worker ([passive_store.py](../src/opengp_mesh/common/passive_store.py#L539-L683), [worker_node.py](../src/opengp_mesh/worker/worker_node.py#L691-L978)):
- **Missing / Unrecoverable (`CHECKPOINT_MISSING`):** Missing DHT manifest, fetch error, or fewer than `k` valid RS shards.
- **Corrupted (`CHECKPOINT_CORRUPT`):** Deserialization error, mismatched `session_id`, `layer_index != layer_start`, `d_model` mismatch, unsupported `dtype`, `payload_sha256` mismatch, non-contiguous `pos_start..pos_end`, payload size mismatch, or non-finite floats (`NaN`/`Inf` in `validate_finite_f32` or after FP16->FP32 conversion).
- **Tail Stitching:** If passive segments and `raw_hidden_states` differ in dtype (`f32` vs `f16`), `handle_restore_stage()` promotes both to `f32`, validates `raw_pos_ids == [expected_passive_tokens .. expected_n - 1]`, resets local KV cache, and runs one batched `engine.forward_packet(in_pkt)`.

---

## 3. Mid-Prompt Failure Detection & 4-Step Topology Repair Cascade

When an active worker dies or becomes unreachable mid-prompt (with `failover_policy != "off"`), `CentralServer._recover_and_restore_locked()` probes all stages and repairs the pipeline topology in `_repair_topology_locked()` ([coordinator.py](../src/opengp_mesh/server/coordinator.py#L714-L1142)).

```mermaid
flowchart TD
    ERR["Mid-Prompt Failure Caught"] --> PROBE["_probe_stages_locked()\nGetStageState on every stage"]
    PROBE --> STEPA["Step A: Check Already-Restarted Workers\n(restarted_fresh or re-registered)"]
    STEPA --> REM1{"All failed stages\ncovered?"}
    REM1 -- "Yes" --> INPLACE["In-Place Commit:\nAssignStage on replaced indices +\nUpdateNextPeer on upstream"]
    REM1 -- "No" --> STEPB["Step B (auto, standby):\nPromote Idle Hot Standbys"]
    STEPB --> REM2{"All failed stages\ncovered?"}
    REM2 -- "Yes" --> INPLACE
    REM2 -- "No" --> STEPC["Step C (auto, rejoin):\nWait up to --failover-wait-sec\nfor crashed worker (or new standby in auto)"]
    STEPC --> REM3{"All failed stages\ncovered?"}
    REM3 -- "Yes" --> INPLACE
    INPLACE -- "Succeeds" --> DONE["Repair Complete (standby / rejoin)"]
    INPLACE -- "Fails (auto only)" --> STEPD
    REM3 -- "No (auto, reslice)" --> STEPD["Step D: Dynamic Suffix Re-Slicing\nFind max hot prefix [0..anchor)\nLayerPlanner.plan_range([layer_anchor..n_layers))"]
    STEPD --> DONE2["AssignStage suffix + UpdateNextPeer prefix[-1]\nRepair Complete (reslice)"]
```

### Detailed Behavior of Each Phase
- **Probing (`_probe_stages_locked()`):** Calls `GetStageState(session_id)` concurrently on all assigned stages, classifying each as `alive_in_session`, `restarted_fresh` (process up, session blank/different), or `dead` (RPC failed). Also checks for endpoint changes or lagged prefix stages (`p.n_past < target_n_past - 1`).
- **Step A (Already Restarted):** Claims workers already `restarted_fresh` or re-registered since `probe_started_at` and confirmed reachable via `_probe_worker_fresh()`.
- **Step B (Hot Standby Replacement — `auto`, `standby`):** Filters live workers with `model_id` that are neither surviving active stages nor dead stages, sorts by `_worker_sort_key`, verifies reachability, and maps standbys onto remaining failed stage indices.
- **Step C (Wait for Rejoin — `auto`, `rejoin`):** Waits up to `--failover-wait-sec` (`5.0s` default) using `WorkerRegistry.wait_for_change()`, logging countdowns every `1.0s`. In `auto` mode, it accepts **either** the original crashed `worker_id` rejoining **or** a newly registered standby worker.
- **In-Place Commit:** Sends `AssignStage` **only** to `replaced_indices` and `UpdateNextPeer` to untouched upstream stage `idx` when `(idx + 1) in replaced_indices`. Recomputes `effective_ctx_size`. Healthy stages keep all weights and KV caches hot in memory.
- **Step D (Dynamic Suffix Re-Slicing — `auto`, `reslice`):**
  - Collects all reachable surviving workers (live `alive_in_session` stages + any verified standbys).
  - Walks `anchor` down from `min(failed_indices)` until `anchor == 0` or `probes[anchor - 1].n_past == target_n_past` with at least 1 surviving worker available for the suffix `[anchor ..)`.
  - Calls `LayerPlanner.plan_range(..., layer_start=layer_anchor, layer_end=n_layers, stage_index_offset=anchor)`, assigns the new suffix via `AssignStage`, and rewires `prefix_stages[-1]` via `UpdateNextPeer` (keeping prefix stages `[0 .. anchor)` hot in RAM/VRAM!).

---

## 4. 3-Level Activation Recovery Ladder

Once `_repair_topology_locked()` produces a healthy topology with `f = repair.rebuild_start_index`, `_restore_activations_locked()` ([coordinator.py](../src/opengp_mesh/server/coordinator.py#L1154-L1423)) restores KV states across replaced/re-sliced stages so token generation resumes at token count `T = len(target_tokens)` with exact numerical equivalence.

```mermaid
flowchart TD
    START["Topology Repaired (f = rebuild_start_index, T = target_n_past)"] --> CHK1{"passive=ON and f > 0\nand stage[f-1].n_past == T?"}
    CHK1 -- "Yes" --> L1["Level 1: Boundary H_{L_f}\nFlushCheckpoint(stages[f-1]) -> RestoreStage(stages[f])"]
    L1 -- "OK" --> SYNC["Return H_L[-1] (or 1-tok downstream step)"]
    L1 -- "Missing / Corrupt / Failed" --> CHK2{"f >= 2?"}
    CHK2 -- "Yes" --> L2["Level 2: Walk Upstream k = f-1 .. 1\nFlushCheckpoint(stages[k-1]) -> RestoreStage(stages[k], propagate=True)"]
    L2 -- "OK" --> SYNC
    L2 -- "All Failed" --> L3
    CHK2 -- "No" --> L3
    CHK1 -- "No (f == 0 or passive=OFF)" --> L3["Level 3: Guaranteed Fallback\nReset all stages + Batched H_0 Gateway Prefill Replay"]
```

### Level 1 — Direct Boundary `H_{L_f}` (`f > 0`, `passive=ON`)
1. Calls `FlushCheckpoint` on `stages[f - 1]` (confirming `n_past == T` and non-empty `checkpoint_ids` or `tail_hidden_states`).
2. Calls `RestoreStage` on `stages[f]` with `expected_layer_start = stages[f].layer_start` and `expected_n_tokens = T`.
3. Synchronizes any downstream stages `f + 1 .. len - 1` via one of three paths:
   - **Tail or Full Propagation (`target_stage.is_tail` or `need_propagate=True`):** Used on `reslice`, multi-stage failures, or out-of-sync downstream stages. Untouched downstream stages are reset (`ResetSession`), and `RestoreStage(propagate_downstream=True)` replays `[0 .. T - 1]` straight through to Tail.
   - **Cached Tail Shortcut (`strategy in ("standby", "rejoin")`, untouched downstream all at `n_past == T`, valid `cached_tail_vec`):** `RestoreStage(propagate_downstream=False)` rebuilds **only** `stages[f]` and immediately returns Tail's cached `cached_tail_vec` without touching downstream stages!
   - **Single-Token Downstream Step (`strategy in ("standby", "rejoin")`, untouched downstream all at `n_past == T - 1`):** `RestoreStage(propagate_downstream=False)` rebuilds `stages[f]`, and `CentralServer` sends a single-token `ForwardActivation(last_output_row, pos_ids=[T - 1])` to `stages[f + 1]` to advance downstream KV caches from `T - 1` to `T`.

### Level 2 — Upstream Boundary Walk (`H_{L_k}` for `k = f - 1` down to `1`)
- If `stages[f - 1]` failed to flush or its boundary shards were missing/corrupted in `rs_p2p`, `CentralServer` walks backward across earlier boundaries `k = f - 1 .. 1`.
- Because `level_num == 2`, `need_propagate` is always `True`: untouched downstream stages are reset and `RestoreStage(propagate_downstream=True)` restores from `H_{L_k}` through Tail.

### Level 3 — Guaranteed `H_0` Gateway Prefill Replay
- Triggered whenever passive checkpoints are unrecoverable at all boundaries, when `Stage 0` (`f == 0`) was replaced, or when `passive=OFF` with `--failover-policy != off`.
- Resets all active stages (`reset_session()`), builds a single batched `H_0` packet covering all `T` prompt + already-generated tokens (`Gateway.build_h0_packet()`), and executes one batched prefill pass across the repaired pipeline.

---

## 5. Resume Behavior in `server` vs. `worker` Gateway Modes & Audit Log

- **`--gateway-mode server` ([coordinator.py](../src/opengp_mesh/server/coordinator.py#L1536-L1567)):**
  - `Gateway.run_prompt()` invokes `recover_fn` directly inside the failed `forward_fn` call (up to `3` failovers per prompt). Once `recover_fn` returns `(h_last, tels)`, `Gateway` immediately samples the next token without interrupting or re-emitting prior tokens.
- **`--gateway-mode worker` ([coordinator.py](../src/opengp_mesh/server/coordinator.py#L1577-L1645), [gateway.py](../src/opengp_mesh/common/gateway.py#L151-L170)):**
  - `CentralServer` tracks `prompt_tokens_seen` and already-streamed `gen_ids` across `RunPrompt` attempts (up to `max_attempts = 4` when `failover_policy != "off"`).
  - After `_recover_and_restore_locked(target_tokens=list(range(total_t)), build_h0_fn=None)`:
    - On **Level 1 or 2**, `resume_h_last` contains the recovered FP32 `H_L[-1]` vector (`resume_generated_token_ids=gen_ids`), so Stage 0 skips prefill and immediately samples the next token.
    - On **Level 3** (including when Stage 0 itself failed and moved to another worker), `_restore_activations_locked()` resets all stages and returns empty `resume_h_last = b""`. `CentralServer` starts `RunPrompt` on the new Stage 0 with `resume_generated_token_ids=gen_ids` and `resume_h_last=b""`, causing Stage 0's `Gateway` to call `build_h0_packet(prompt_tokens + gen_ids)` and run a single batched prefill!
  - In both cases, Stage 0 silently replays `RespondingEngine.decode_token(tid)` across `resume_generated_token_ids` so partial multi-byte UTF-8 state in `Detokenizer` stays aligned without re-streaming old tokens.
- **Audit Events (`CentralServer.failover_events`):** Each recovery appends a structured dictionary recording `session_id`, `prompt_index`, `step_id`, `target_n_past`, `strategy` (`"standby"` / `"rejoin"` / `"reslice"`), `recovery_level` (`1`, `2`, or `3`), `dead_workers`, `wait_elapsed_sec`, and `new_stages`.
- **Transport Independence (`--transport grpc|p2p`):** Both `--gateway-mode server` and `--gateway-mode worker` failover cascades, hybrid in-RAM tail recovery, and Level-1/Level-2/Level-3 `rs_p2p` restoration operate identically over `--transport grpc` and `--transport p2p` (including when both active workers and passive storage peers connect strictly through Circuit Relay v2 `/p2p-circuit` multiaddrs).
