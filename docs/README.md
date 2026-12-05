# OpenGP Active Compute Mesh Documentation

`opengp-active-node` (`opengp_mesh`) orchestrates distributed, pipeline-parallel LLM inference over either HTTP/2 gRPC (`--transport grpc`) or `py-libp2p` (`--transport p2p`, mutual TLS 1.3 + Circuit Relay v2 + DCUtR NAT traversal) across heterogeneous volunteer GPUs and CPUs. It exposes a BOINC-style control plane (`CoordinatorService` over gRPC with optional TLS/mTLS), hardware-aware Transformer layer slicing (`LayerPlanner`), a shared prompt/sampling front-end (`Gateway`), order-independent worker registration and re-hydration, and optional Reed-Solomon passive checkpointing with mid-prompt failover (M4).

---

## Three-Repository Ecosystem

```mermaid
flowchart LR
    CLI["Submit / Status CLI or Local Batch"] -->|"CoordinatorService (gRPC + optional TLS/mTLS)"| CS["CentralServer + Optional Relay v2"]
    W0["Active Worker Stage 0"] -->|"RegisterWorker / Heartbeat (gRPC + TLS)"| CS
    CS <-->|"ActiveWorkerService (gRPC or /opengp/active/1.0.0 libp2p-TLS)"| W0
    CS <-->|"ActiveWorkerService"| W1["Active Worker Stage 1"]
    CS <-->|"ActiveWorkerService"| WT["Active Worker Tail"]

    CS -.->|"Gateway (--gateway-mode server)"| NAT["opengp_native (Inference-System C++17)"]
    W0 -->|"ReasoningEngine + optional Gateway"| NAT
    W1 -->|"ReasoningEngine"| NAT
    WT -->|"ReasoningEngine"| NAT

    W0 -->|"ForwardActivation H_L (gRPC or py-libp2p)"| W1
    W1 -->|"ForwardActivation H_L (gRPC or py-libp2p)"| WT

    W0 -.->|"Optional Async H_L Offload (DHTMode.CLIENT)"| DHT["rs_p2p Passive Overlay (/opengp/storage/1.0.0, KadDHT)"]
    W1 -.->|"Optional Async H_L Offload (DHTMode.CLIENT)"| DHT
    DHT -->|"RS (k, m) Shards + DHT Manifests"| P0["PassivePeerServer Pool (DHTMode.SERVER, libp2p-TLS)"]
```

| Layer | Repository | Responsibility |
| :--- | :--- | :--- |
| **Active Mesh & Coordinator** | `opengp-active-node` (`opengp_mesh`) | Worker registry, `LayerPlanner`, gRPC (`CoordinatorService` with optional TLS/mTLS) & pluggable `ActiveWorkerService` transport (`grpc` or `py-libp2p` TLS 1.3 + Relay v2/DCUtR), shared `Gateway`, batch serialization, auto-rehydration, and M4 failover. |
| **Native Inference Engine** | `../Inference-System` (`opengp_native`) | C++17 GGML/GGUF engine providing Phase 1 (`PerceptionPipeline`), Phase 2 (`ReasoningEngine` across CUDA/Metal/Vulkan/CPU), Phase 3 (`RespondingEngine`), `probe_hardware()`, and `inspect_model()`. |
| **Optional Passive Storage** | `../reed-solomon` (`rs_p2p`) | Decoupled `py-libp2p` (`libp2p-tls`, Relay v2, DCUtR, `KadDHT` Server Mode) storage overlay (`PassivePeerServer`) + `zfec` Reed-Solomon `(k, m)` erasure coding accessed lazily via `ActiveNodeClient` (`DHTMode.CLIENT`). |

---

## Reading Guide

| Document | Audience & Topics Covered |
| :--- | :--- |
| [Architecture, Terminology & Modes](ARCHITECTURE_AND_CONCEPTS.md) | Clear glossary of every system term (`CentralServer`, `ActiveWorkerServer`, `Gateway`, `Stage`, `Tail`, `Standby`, `Passive Peer`, `Session`) plus all Gateway, Server, Worker, Transport/TLS, Precision, and Failover modes. |
| [Execution Flows & Lifecycles](EXECUTION_FLOWS.md) | End-to-end runtime flows: worker bootstrap, P2P relay discovery & heartbeats, `LayerPlanner` math & `AssignStage`, prefill/decode data planes in both gateway modes, `SubmitBatch` streaming, and between-prompt crash/rejoin auto-rehydration. |
| [Passive Checkpointing & Mid-Prompt Failover (M4)](FAILOVER_AND_CHECKPOINTING.md) | Optional `rs_p2p` (`/opengp/storage/1.0.0` TLS 1.3 + `KadDHT`) activation checkpointing, lazy loading, hybrid in-RAM tail fallback (`64 MiB`/`32 MiB`), 4-step topology repair cascade, and the 3-level activation recovery ladder. |
| [Protocol, Code Map & CLI Reference](PROTOCOL_AND_REFERENCE.md) | Complete reference for `CoordinatorService` & `ActiveWorkerService` RPCs, `RpcFrame` wire framing, module/file map, CLI flags (`--transport`, `--p2p-*`, `--tls*`), `config.py` constants, JSONL schemas, and LAN/NAT troubleshooting. |
| [`py-libp2p` NAT & TLS Migration Plan](P2P_MIGRATION_PLAN.md) | Finalized 6-phase roadmap (`Phases 0–5`), TLS 1.3 (`libp2p-tls`) & gRPC TLS security design, unified `CoordinatorService` + P2P data/control architecture, and phase tracker. |
| [AI Agent & Contributor Guide](../AGENTS.md) | Repository ownership map, build/test commands, non-negotiable architectural invariants, and coding conventions for contributors and coding agents. |
