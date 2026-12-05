# OpenGP Active Compute Mesh Documentation

`opengp-active-node` (`opengp_mesh`) orchestrates distributed, pipeline-parallel LLM inference over gRPC across heterogeneous volunteer GPUs and CPUs. It exposes a BOINC-style control plane (`CentralServer`), hardware-aware Transformer layer slicing (`LayerPlanner`), a shared prompt/sampling front-end (`Gateway`), order-independent worker registration and re-hydration, and optional Reed-Solomon passive checkpointing with mid-prompt failover (M4).

---

## Three-Repository Ecosystem

```mermaid
flowchart LR
    CLI["Submit / Status CLI or Local Batch"] -->|"CoordinatorService (gRPC)"| CS["CentralServer (opengp-active-node)"]
    CS <-->|"RegisterWorker / Heartbeat / Control RPCs"| W0["Active Worker Stage 0"]
    CS <-->|"Control RPCs"| W1["Active Worker Stage 1"]
    CS <-->|"Control RPCs"| WT["Active Worker Tail"]

    CS -.->|"Gateway (--gateway-mode server)"| NAT["opengp_native (Inference-System C++17)"]
    W0 -->|"ReasoningEngine + optional Gateway"| NAT
    W1 -->|"ReasoningEngine"| NAT
    WT -->|"ReasoningEngine"| NAT

    W0 -->|"ForwardActivation (H_L)"| W1
    W1 -->|"ForwardActivation (H_L)"| WT

    W0 -.->|"Optional Async H_L Offload (Client Mode)"| DHT["rs_p2p Passive Overlay (reed-solomon)"]
    W1 -.->|"Optional Async H_L Offload (Client Mode)"| DHT
    DHT -->|"RS (k, m) Shards + DHT Manifests"| P0["PassivePeerServer Pool (Kademlia Server Mode)"]
```

| Layer | Repository | Responsibility |
| :--- | :--- | :--- |
| **Active Mesh & Coordinator** | `opengp-active-node` (`opengp_mesh`) | Worker registry, `LayerPlanner`, gRPC control/data planes, shared `Gateway`, batch serialization, auto-rehydration, and M4 failover. |
| **Native Inference Engine** | `../Inference-System` (`opengp_native`) | C++17 GGML/GGUF engine providing Phase 1 (`PerceptionPipeline`), Phase 2 (`ReasoningEngine` across CUDA/Metal/Vulkan/CPU), Phase 3 (`RespondingEngine`), `probe_hardware()`, and `inspect_model()`. |
| **Optional Passive Storage** | `../reed-solomon` (`rs_p2p`) | Decoupled Kademlia DHT Server Mode storage overlay (`PassivePeerServer`) + `zfec` Reed-Solomon `(k, m)` erasure coding accessed lazily via `ActiveNodeClient` (Client Mode). |

---

## Reading Guide

| Document | Audience & Topics Covered |
| :--- | :--- |
| [Architecture, Terminology & Modes](ARCHITECTURE_AND_CONCEPTS.md) | Clear glossary of every system term (`CentralServer`, `ActiveWorkerServer`, `Gateway`, `Stage`, `Tail`, `Standby`, `Passive Peer`, `Session`) plus all Gateway, Server, Worker, Precision, and Failover modes and how each is implemented. |
| [Execution Flows & Lifecycles](EXECUTION_FLOWS.md) | End-to-end runtime flows: worker bootstrap & heartbeats, `LayerPlanner` math & `AssignStage`, prefill/decode data planes in both gateway modes, `SubmitBatch` streaming, and between-prompt crash/rejoin auto-rehydration. |
| [Passive Checkpointing & Mid-Prompt Failover (M4)](FAILOVER_AND_CHECKPOINTING.md) | Optional `rs_p2p` activation checkpointing, lazy loading, hybrid in-RAM tail fallback (`64 MiB`/`32 MiB`), 4-step topology repair cascade (`Standby -> Rejoin -> Reslice`), and the 3-level activation recovery ladder. |
| [gRPC Protocol, Code Map & CLI Reference](PROTOCOL_AND_REFERENCE.md) | Complete reference for all 14 RPCs in `active_mesh.proto`, module/file map, CLI subcommands and flags, `config.py` constants, JSONL I/O schemas, and multi-laptop LAN troubleshooting. |
| [`py-libp2p` NAT & TLS Migration Plan](P2P_MIGRATION_PLAN.md) | Finalized 6-phase roadmap (`Phases 0–5`), TLS 1.3 (`libp2p-tls`) & gRPC TLS security design, unified `CoordinatorService` + P2P data/control architecture, and phase tracker. |
| [AI Agent & Contributor Guide](../AGENTS.md) | Repository ownership map, build/test commands, non-negotiable architectural invariants, and known pitfalls for contributors and coding agents. |
