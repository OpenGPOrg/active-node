# OpenGP Active Compute Mesh (`opengp-active-node`)

Distributed active compute mesh and BOINC-style batch inference coordinator built on top of the C++17 GGML/OpenGP engine (`Inference-System`).

## Architecture Overview

- **BOINC Central Server (`opengp_mesh.server`)**: Registers active volunteer workers, collects hardware profiles (`probe_hardware()`), runs hardware-aware proportional `LayerPlanner` slicing (`[layer_start .. layer_end)`), enforces `min(active_ctx_size)` across all stages, and executes batch prompts sequentially with `ResetSession` between prompts.
- **Configurable Gateway (`--gateway-mode server|worker`)**:
  - `server`: The Central Server hosts `Gateway` (`PerceptionPipeline` + `RespondingEngine`, 0 MB VRAM via Host `mmap`), while every worker runs a pure `ReasoningEngine` layer slice.
  - `worker`: Zero-model Central Server holds no GGUF files and delegates `Gateway` execution to Stage 0 (`ActiveWorkerService.RunPrompt` streaming RPC).
- **Chained Data Plane (`proto/active_mesh.proto`)**: `Gateway -> Stage 0 -> Stage 1 -> ... -> Tail`, with Tail returning only the final hidden vector `H_L[-1]` (`d_model * 4` bytes) back up the call chain.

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

## Local 3-Worker Demo

### Option A: Central Server Hosts `Gateway` (`--gateway-mode server`)
Start 3 active workers in separate terminals:
```bash
uv run python main.py worker --worker-id w0 --port 50051 --server 127.0.0.1:50050 --model /path/to/model.gguf
uv run python main.py worker --worker-id w1 --port 50052 --server 127.0.0.1:50050 --model /path/to/model.gguf
uv run python main.py worker --worker-id w2 --port 50053 --server 127.0.0.1:50050 --model /path/to/model.gguf
```

Start the BOINC Central Server and run a batch:
```bash
uv run python main.py server \
  --gateway-mode server \
  --model /path/to/model.gguf \
  --min-workers 3 \
  --prompts "Explain distributed LLM inference in two sentences." \
  --prompts "What is the capital of France?" \
  --temp 0 \
  --repeat-penalty 1.0 \
  --max-tokens 64
```

### Option B: Zero-Model Central Server (`--gateway-mode worker`)
With the same 3 workers running, start the Central Server without passing a local GGUF file:
```bash
uv run python main.py server \
  --gateway-mode worker \
  --model-id model.gguf \
  --min-workers 3 \
  --prompts "Explain distributed LLM inference in two sentences." \
  --temp 0 \
  --repeat-penalty 1.0 \
  --max-tokens 64
```

---

## Multi-Laptop LAN Usage

Bind workers to `0.0.0.0` and advertise each machine's reachable LAN IP so peers can open direct `ForwardActivation` gRPC channels:
```bash
# Laptop A (Central Server + optional worker)
uv run python main.py server --host 0.0.0.0 --port 50050 --gateway-mode worker --model-id model.gguf --min-workers 2

# Laptop B (Active Compute Worker)
uv run python main.py worker \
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
