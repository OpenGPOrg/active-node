# OpenGP Active Compute Mesh (`opengp-active-node`)

Distributed active compute mesh and BOINC-style batch inference coordinator built on top of the C++17 GGML/OpenGP engine (`Inference-System`).

## Architecture Overview

- **BOINC Central Server (`opengp_mesh.server`)**: Exposes `CoordinatorService` (`RegisterWorker`, `Heartbeat`, `GetClusterStatus`, `SubmitBatch`), collects worker hardware profiles (`probe_hardware()`), runs hardware-aware proportional `LayerPlanner` slicing (`[layer_start .. layer_end)`), enforces `min(active_ctx_size)` across all stages, and executes batch jobs sequentially with `ResetSession` between prompts (keeping model weights pinned in memory).
- **Configurable Gateway (`--gateway-mode server|worker`)**:
  - `server`: The Central Server hosts `Gateway` (`PerceptionPipeline` + `RespondingEngine`, 0 MB VRAM via Host `mmap`), while every worker runs a pure `ReasoningEngine` layer slice.
  - `worker`: Zero-model Central Server holds no GGUF files and delegates `Gateway` execution to Stage 0 (`ActiveWorkerService.RunPrompt` streaming RPC).
- **Chained Data Plane (`proto/active_mesh.proto`)**: `Gateway -> Stage 0 -> Stage 1 -> ... -> Tail`, with Tail returning only the final hidden vector `H_L[-1]` (`d_model * 4` bytes) back up the call chain.
- **Configurable Transport (`--transport grpc|p2p`) & Dual-Layer Security**:
  - `grpc` (default): HTTP/2 gRPC transport across `CentralServer <-> ActiveWorkerService` and `Worker[i] -> Worker[i+1]`.
  - `p2p` (`py-libp2p`): Framed `RpcFrame` (`/opengp/active/1.0.0`, `64 MiB` max) with mutual TLS 1.3 (`libp2p-tls` `/tls/1.0.0` bound to Ed25519 `peer.key`), co-hosted Bootstrap + Circuit Relay v2 (`4 GiB` / `1h` / `128` reservations / `256` circuits on `CentralServer`), AutoNAT, and DCUtR hole punching (`--p2p-no-direct` for strict symmetric NAT).
  - **Coordinator gRPC TLS / mTLS**: `--tls-cert`, `--tls-key`, `--tls-ca`, and `--tls` secure external `submit`/`status` and outbound worker `RegisterWorker`/`Heartbeat` links.
- **Order-Independent Workers & Auto-Re-Registration**: Workers can start before or after the Central Server (`--register-timeout 0`, the default) and automatically re-register via their heartbeat loop whenever the Central Server restarts.
- **Automatic Stage Re-Hydration on Worker Rejoin**: If an active worker drops/crashes after a pipeline has been assigned and later rejoins (with the same `worker_id`), the Central Server automatically re-assigns its `[layer_start .. layer_end)` slice without reloading healthy peers, and upstream peers transparently refresh stale channels on reconnect.
- **Optional Reed-Solomon Passive Checkpointing & Mid-Prompt Failover (M4)**: Disabled by default (`passive=OFF`, zero `rs_p2p`/`zfec` imports). When enabled via `--passive-seeds` (`py-libp2p` multiaddrs), stages asynchronously offload boundary hidden activations (`H_L`) — never KV caches — to `reed-solomon` (`rs_p2p` over `/opengp/storage/1.0.0` TLS 1.3 + `KadDHT`), allowing mid-prompt crash recovery via `Standby -> Wait (--failover-wait-sec) -> Dynamic Re-Slicing` and a 3-level activation fallback ladder if passive shards are missing or corrupted.

## Documentation

- [Documentation Overview](docs/README.md) — 3-repository ecosystem map and reading guide
- [Architecture, Terminology & Modes](docs/ARCHITECTURE_AND_CONCEPTS.md) — Definitions of Central Server, Active Worker, Gateway, Stage, Tail, Standby, Passive Peer, and all operating modes
- [Execution Flows & Lifecycles](docs/EXECUTION_FLOWS.md) — Bootstrap, `LayerPlanner` slicing, prefill/decode data plane, `SubmitBatch` streaming, and auto-rehydration
- [Passive Checkpointing & Mid-Prompt Failover (M4)](docs/FAILOVER_AND_CHECKPOINTING.md) — Optional `rs_p2p` checkpointing, hybrid in-RAM tail fallback, 4-step repair cascade, and 3-level recovery ladder
- [Protocol, Code Map & CLI Reference](docs/PROTOCOL_AND_REFERENCE.md) — `CoordinatorService` & `ActiveWorkerService` RPC tables (`gRPC` & `py-libp2p` `RpcFrame`), module index, CLI flags (`--transport`, `--p2p-*`, `--tls*`), config constants, and LAN/NAT troubleshooting
- [`py-libp2p` NAT & TLS Migration Plan](docs/P2P_MIGRATION_PLAN.md) — 6-phase cross-repo architecture roadmap and phase status tracker
- [Agent & Contributor Guide](AGENTS.md) — Ownership map, commands, and non-negotiable architectural invariants

---

## Setup

### 1. Build `opengp_native` in `Inference-System`
```bash
cd /home/suriya/Projects/opengp-active-node
uv venv --python /usr/bin/python3.12
uv sync

cmake -S /home/suriya/Projects/Inference-System \
      -B /home/suriya/Projects/Inference-System/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DOPENGP_PYTHON=ON \
      -DPython_EXECUTABLE=/home/suriya/Projects/opengp-active-node/.venv/bin/python
cmake --build /home/suriya/Projects/Inference-System/build -j"$(nproc)"
```

*(Note: `opengp_mesh.common.native.load_opengp_native()` automatically searches `OPENGP_NATIVE_DIR` and `../Inference-System/build`.)*

### 2. Re-compile gRPC / Protobuf Stubs (when modifying `proto/active_mesh.proto`)
```bash
./scripts/compile_proto.sh
```

---

## Running the Cluster (3 Ways)

First start 3 active workers in separate terminals (start order relative to the server does not matter):
```bash
.venv/bin/python main.py worker --worker-id w0 --port 50051 --server 127.0.0.1:50050 --device cpu --threads 2 --models-dir /home/suriya/Projects/Inference-System/models
.venv/bin/python main.py worker --worker-id w1 --port 50052 --server 127.0.0.1:50050 --device cpu --threads 2 --models-dir /home/suriya/Projects/Inference-System/models
.venv/bin/python main.py worker --worker-id w2 --port 50053 --server 127.0.0.1:50050 --device cpu --threads 2 --models-dir /home/suriya/Projects/Inference-System/models
```

### Workflow 1: Persistent BOINC Daemon (`--serve`) + `submit` / `status` (Recommended)
Keep the Central Server running continuously with weights pinned on all workers and submit as many batch jobs as you want from another terminal:

```bash
# Terminal 1: Start persistent BOINC daemon (waits indefinitely for min-workers)
.venv/bin/python main.py server \
  --host 127.0.0.1 --port 50050 \
  --gateway-mode server \
  --model /home/suriya/Projects/Inference-System/models/qwen2-0_5b-instruct-q4_k_m.gguf \
  --min-workers 3 \
  --ctx-size 256 \
  --serve
```

In a new terminal, check cluster status or submit batch jobs (supports both `--prompts` and `--prompts-file` + `--out results.jsonl`):
```bash
# Check registered workers and assigned layer slices
.venv/bin/python main.py status --server 127.0.0.1:50050

# Submit a batch job (streams tokens live; serialized cleanly via FIFO lock)
.venv/bin/python main.py submit \
  --server 127.0.0.1:50050 \
  --temp 0 --repeat-penalty 1.0 --max-tokens 40 \
  --prompts "What is the capital of France? Answer concisely." \
  --prompts "Explain pipeline parallelism in one sentence." \
  --out batch_results.jsonl
```

If you restart `main.py server --serve` (for example to switch `--gateway-mode worker` or swap models), the 3 running worker processes automatically re-register within ~1 second without needing to be restarted. Conversely, if a worker crashes and you restart that worker with the same `--worker-id`, the running Central Server automatically re-hydrates its layer slice so subsequent `submit` jobs continue working cleanly.

### Workflow 2: Interactive REPL (`-i` / `--interactive`)
Run an interactive prompt loop directly on the server terminal while keeping weights pinned across turns (`/status` prints cluster state, `/quit` exits cleanly):
```bash
.venv/bin/python main.py server \
  --host 127.0.0.1 --port 50050 \
  --gateway-mode server \
  --model /home/suriya/Projects/Inference-System/models/qwen2-0_5b-instruct-q4_k_m.gguf \
  --min-workers 3 \
  --ctx-size 256 \
  --temp 0 --repeat-penalty 1.0 --max-tokens 64 \
  -i
```

### Workflow 3: One-Shot Batch Runner
Omit `--serve` and `-i` to execute one batch and exit cleanly (ideal for scripts/CI):
```bash
.venv/bin/python main.py server \
  --host 127.0.0.1 --port 50050 \
  --gateway-mode worker \
  --model-id qwen2-0_5b-instruct-q4_k_m.gguf \
  --min-workers 3 \
  --ctx-size 256 \
  --temp 0 --repeat-penalty 1.0 --max-tokens 40 \
  --prompts "Explain distributed LLM inference in two sentences."
```

*(Note: in `--gateway-mode worker`, the Central Server needs zero local GGUF files and delegates `Gateway` to Stage 0.)*

---

## Optional Passive Checkpointing & Mid-Prompt Failover (M4)

Active compute pipelines run **without passive storage by default** (`passive=OFF`, lazy-loading `rs_p2p` and `zfec` only when `--passive-seeds` is provided).

### 1. Prerequisite (`zfec` + `rs_p2p`)
`rs_p2p` is discovered automatically via `RS_P2P_DIR` or the sibling `../reed-solomon/src` directory. Install `zfec` in the virtual environment when using passive checkpointing:
```bash
uv pip install --python /home/suriya/Projects/opengp-active-node/.venv/bin/python zfec
```

### 2. Enabling Passive Checkpointing on Central Server
Boot your passive storage cluster (`reed-solomon`), then pass its `py-libp2p` multiaddr(s) to `--passive-seeds` on `main.py server`:
```bash
.venv/bin/python main.py server \
  --host 127.0.0.1 --port 50050 \
  --gateway-mode server \
  --model /home/suriya/Projects/Inference-System/models/qwen2-0_5b-instruct-q4_k_m.gguf \
  --min-workers 3 \
  --max-active-workers 3 \
  --passive-seeds /ip4/127.0.0.1/tcp/4001/p2p/<PASSIVE_PEER_ID_0> \
  --passive-seeds /ip4/127.0.0.1/tcp/4002/p2p/<PASSIVE_PEER_ID_1> \
  --rs-k 4 --rs-m 2 \
  --checkpoint-interval 16 \
  --checkpoint-dtype f32 \
  --failover-policy auto \
  --failover-wait-sec 5.0 \
  --serve
```
*(Pass `--max-active-workers 3` with 4 workers running to keep the 4th worker as an idle hot standby.)*

### 3. Failover Cascade & Missing/Corrupt Checkpoint Fallback
When an active worker dies mid-prompt, the Central Server logs each recovery phase clearly:
1. **Topology repair (`--failover-policy auto`)**:
   - **Standby replacement**: assigns an idle hot standby to the exact dead `[layer_start .. layer_end)` slice.
   - **Wait for rejoin**: waits up to `--failover-wait-sec` seconds (default `5.0s`) for the crashed worker to restart and re-register.
   - **Dynamic re-slicing**: keeps healthy prefix stages hot in memory and re-slices remaining layers across surviving workers via `LayerPlanner.plan_range()`.
2. **3-Level Activation Recovery Ladder** (handles missing or corrupted passive checkpoints):
   - **Level 1**: Flushes upstream `stages[f - 1]` and restores `stages[f]` directly from boundary `H_{L_f}` in `rs_p2p` (validating SHA-256 shards, `session_id`, `layer_index`, contiguous token spans, byte lengths, and finite floats).
   - **Level 2**: If `H_{L_f}` is missing/corrupted, walks upstream to earlier passive boundaries `H_{L_k}` (`0 < k < f`).
   - **Level 3 (Guaranteed Fallback)**: If passive checkpoints are unrecoverable (or `Stage 0` failed / passive is `OFF`), resets active stages and rebuilds KV caches in one batched `H_0` prefill pass from `Gateway`.

---

## Cross-NAT & Mutual TLS Quickstart (`--transport p2p` + Coordinator TLS)

When active workers sit behind NAT/firewalls (or when end-to-end TLS encryption is required across LAN/WAN):
- `CentralServer` co-hosts a public `py-libp2p` Bootstrap + Circuit Relay v2 node (default `--p2p-port 4001`), while workers reserve relay slots automatically after calling `GetClusterStatus` / `RegisterWorker`.
- All `ActiveWorkerService` calls (`InspectModel`, `AssignStage`, `ForwardActivation`, `ResetSession`, `RunPrompt`, M4 recovery) run over **`/opengp/active/1.0.0`** with mutual TLS 1.3 (`libp2p-tls` `/tls/1.0.0`), even inside relayed circuits.
- `CoordinatorService` gRPC (`RegisterWorker`, `Heartbeat`, `SubmitBatch`, `status`) is protected with standard TLS or mTLS (`--tls-cert`, `--tls-key`, `--tls-ca`).

```bash
# Public CentralServer (Bootstrap + Relay v2 on :4001, gRPC + TLS on :50050)
.venv/bin/python main.py server \
  --host 0.0.0.0 --port 50050 \
  --transport p2p --p2p-port 4001 --p2p-advertise-host <SERVER_PUBLIC_IP> \
  --tls-cert server.pem --tls-key server-key.pem \
  --gateway-mode worker --model-id qwen2-0_5b-instruct-q4_k_m.gguf \
  --min-workers 2 --serve

# Active Worker behind NAT (pass --p2p-no-direct for strict symmetric-NAT / relay-only mode)
.venv/bin/python main.py worker \
  --worker-id nat-w0 \
  --server <SERVER_PUBLIC_IP>:50050 \
  --transport p2p --p2p-no-direct --p2p-key ~/.opengp/nat-w0.key \
  --tls-ca ca.pem \
  --device auto --models-dir /path/to/models
```

---

## Multi-Laptop LAN Usage

Bind workers to `0.0.0.0` and advertise each machine's reachable LAN IP so peers can open direct `ForwardActivation` channels:
```bash
# Laptop A (Central Server daemon)
.venv/bin/python main.py server --host 0.0.0.0 --port 50050 --gateway-mode worker --model-id model.gguf --min-workers 2 --serve

# Laptop B (Active Compute Worker)
.venv/bin/python main.py worker \
  --worker-id laptop-b \
  --server 192.168.1.10:50050 \
  --host 0.0.0.0 \
  --port 50051 \
  --advertise-host 192.168.1.25 \
  --models-dir /path/to/models
```

---

## Multi-Laptop Operational & Troubleshooting Notes

1. **Single Connected Passive DHT Overlay Required (`k + m` Peers):**
   - All passive storage peers (`k + m`) must belong to one connected `KadDHT` overlay: start a genesis `reed-solomon` node with `main.py seed` and join remaining peers with `main.py peer --seeds <seed_multiaddr>` (use `--seeds` on additional `seed` nodes if interconnecting multiple seeds, and `--relays <relay_multiaddr>` if passive peers sit behind NAT). Pass any peer's printed multiaddr(s) to `--passive-seeds`.
2. **Level-1 Hybrid In-RAM Tail Fallback When Passive Storage Is Degraded:**
   - Even if passive uploads fail throughout a prompt (so `0` segments reach `rs_p2p`), non-tail upstream workers keep unflushed/failed boundary activations in RAM (bounded at `64 MiB`, inline `FlushCheckpoint` cap `32 MiB`). If a downstream stage crashes mid-prompt while its upstream stage survives, `CentralServer` swaps in a standby (or re-slices), pulls the contiguous in-RAM tail via `FlushCheckpoint`, rebuilds the replacement stage (`segments=0, inline_tail=<N> tok`) without resetting healthy upstream KV caches, and resumes generation seamlessly. If the upstream stage itself failed or the inline limit is exceeded, Level-3 `H_0` Gateway prefill replay handles recovery.
3. **Cross-Laptop Connectivity, NAT & TLS Diagnostics:**
   - Confirm current LAN IP (`ipconfig getifaddr en0` on macOS, `hostname -I` on Linux), verify listener (`lsof -nP -iTCP:50050 -sTCP:LISTEN`), and test connectivity from the worker machine (`ping <server_ip>` and `nc -vz -w 3 <server_ip> 50050`).
   - On macOS, ensure Python (`.venv/bin/python`) is allowed under **System Settings → Network → Firewall** and **Privacy & Security → Local Network**.
   - `GRPC_CHANNEL_OPTIONS` uses `("grpc.min_reconnect_backoff_ms", 5000)` (`initial=500ms`, `max=10000ms`), avoiding premature connect timeouts over slow Wi-Fi handshakes.
   - If direct worker-to-worker dialing fails behind NAT/firewalls, run server and workers with `--transport p2p` (add `--p2p-no-direct` on strict-NAT workers so `CentralServer`'s Circuit Relay v2 routes `/p2p-circuit` traffic). Ensure `PeerID`s and optional `--p2p-psk` values match across nodes.
4. **Known Observability Polish Items (Pending):**
   - When passive storage has `< k + m` reachable peers, async checkpoint retries log full warnings across all candidate relays every `--checkpoint-interval` tokens (no failure cooldown yet; active inference continues unaffected).
   - When a downstream worker dies mid-prompt, its upstream peer logs the initial `UNAVAILABLE` message before failover updates `next_peer_endpoint` / `next_peer_id`.

---

## Tests
```bash
.venv/bin/python -m pytest -v
```
