# OpenGP Active Compute Mesh (`opengp-active-node`)

Distributed active compute mesh and BOINC-style batch inference coordinator built on top of the C++17 GGML/OpenGP engine (`Inference-System`).

## Architecture Overview

- **BOINC Central Server (`opengp_mesh.server`)**: Exposes `CoordinatorService` (`RegisterWorker`, `Heartbeat`, `GetClusterStatus`, `SubmitBatch`), collects worker hardware profiles (`probe_hardware()`), runs hardware-aware proportional `LayerPlanner` slicing (`[layer_start .. layer_end)`), enforces `min(active_ctx_size)` across all stages, and executes batch jobs sequentially with `ResetSession` between prompts (keeping model weights pinned in memory).
- **Configurable Gateway (`--gateway-mode server|worker`)**:
  - `server`: The Central Server hosts `Gateway` (`PerceptionPipeline` + `RespondingEngine`, 0 MB VRAM via Host `mmap`), while every worker runs a pure `ReasoningEngine` layer slice.
  - `worker`: Zero-model Central Server holds no GGUF files and delegates `Gateway` execution to Stage 0 (`ActiveWorkerService.RunPrompt` streaming RPC).
- **Chained Data Plane (`proto/active_mesh.proto`)**: `Gateway -> Stage 0 -> Stage 1 -> ... -> Tail`, with Tail returning only the final hidden vector `H_L[-1]` (`d_model * 4` bytes) back up the call chain.
- **Order-Independent Workers & Auto-Re-Registration**: Workers can start before or after the Central Server (`--register-timeout 0`, the default) and automatically re-register via their heartbeat loop whenever the Central Server restarts.
- **Automatic Stage Re-Hydration on Worker Rejoin**: If an active worker drops/crashes after a pipeline has been assigned and later rejoins (with the same `worker_id`), the Central Server automatically re-assigns its `[layer_start .. layer_end)` slice without reloading healthy peers, and upstream peers transparently refresh stale gRPC channels on reconnect.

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

## Multi-Laptop LAN Usage

Bind workers to `0.0.0.0` and advertise each machine's reachable LAN IP so peers can open direct `ForwardActivation` gRPC channels:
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

## Tests
```bash
.venv/bin/python -m pytest -v
```
