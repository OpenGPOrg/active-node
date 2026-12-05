# `py-libp2p` NAT Traversal & TLS 1.3 Migration Plan

This document is the finalized architectural and implementation roadmap for migrating both **`opengp-active-node`** (`opengp_mesh`) and **`../reed-solomon`** (`rs_p2p`) to **`py-libp2p`** (`libp2p>=0.8.0`), enabling cross-NAT peer connectivity, mutual TLS 1.3 peer authentication, and standard gRPC TLS for the external coordinator CLI.

---

## 1. Objectives & Architectural Evaluation

### Why `py-libp2p` (vs. Plain gRPC or Hivemind)
- **NAT Traversal:** Plain gRPC fails whenever active workers or passive volunteer peers sit behind residential/enterprise NATs or firewalls, because `CentralServer`, upstream active stages, and passive peers must dial inbound `host:port` endpoints. `py-libp2p` provides **AutoNAT**, **Circuit Relay v2**, and **DCUtR** (Direct Connection Upgrade through Relay) hole punching.
- **Zero-CA Mutual Authentication:** Volunteer peers on dynamic home IPs lack domain names and CA-issued certificates. `py-libp2p` provides `libp2p-tls` (`/tls/1.0.0`) and Noise fallback tied to persistent cryptographic `PeerID`s without managing a central PKI.
- **No PyTorch / `go-libp2p-daemon` Baggage:** Unlike `hivemind`, `py-libp2p` runs in-process on Python 3.12+ without requiring PyTorch or spawning an external Go `p2pd` subprocess.

### Central Server ↔ Volunteer Node Evaluation
1. **Passive Nodes (`reed-solomon`) ↔ `CentralServer`:** Already decoupled (`CentralServer` only passes passive seed addresses to workers via `AssignStageRequest`). With `py-libp2p`, `CentralServer` can co-host a public **Bootstrap + Circuit Relay v2** node, and passive peers connect to its multiaddr without touching `CoordinatorService`.
2. **Active Workers (`opengp-active-node`) ↔ `CentralServer`:** Although `RegisterWorker` and `Heartbeat` are outbound from worker to server, `CentralServer` dials **10 inbound RPCs** on workers (`InspectModel`, `AssignStage`, `ForwardActivation`, `ResetSession`, `UnloadStage`, `RunPrompt`, `GetStageState`, `FlushCheckpoint`, `RestoreStage`, `UpdateNextPeer`). Rather than maintaining two separate NAT transports (reverse gRPC stream for server→worker + P2P for worker→worker), we adopt a **unified `py-libp2p` transport** for all `ActiveWorkerService` calls:
   - **External CLI (`submit`, `status`) → `CentralServer` (`CoordinatorService`)**: Remains **gRPC + standard TLS** (`ssl_server_credentials` / `ssl_channel_credentials`) since `CentralServer` runs on a reachable host/VPS. Workers also continue calling `RegisterWorker` and `Heartbeat` over gRPC + TLS (outbound through NAT).
   - **`CentralServer → ActiveWorker` and `ActiveWorker[i] → ActiveWorker[i+1]`**: Both run over **`py-libp2p` streams (`/opengp/active/1.0.0`)**, reusing the worker's outbound connection/relay reservation to reach workers behind NAT.

---

## 2. Target Unified Architecture

```mermaid
flowchart LR
    CLI["CLI (submit / status)"] -->|"CoordinatorService (gRPC + TLS)"| CS["CentralServer + Public Bootstrap / Relay v2"]
    W0["Active Worker 0 (behind NAT A)"] -->|"RegisterWorker / Heartbeat (gRPC + TLS)"| CS
    W1["Active Worker 1 (behind NAT B)"] -->|"RegisterWorker / Heartbeat (gRPC + TLS)"| CS

    CS <-->|"ActiveWorkerService (/opengp/active/1.0.0, libp2p-TLS)"| W0
    CS <-->|"ActiveWorkerService (/opengp/active/1.0.0, libp2p-TLS)"| W1

    W0 -->|"ForwardActivation (DCUtR Direct or Circuit Relay v2, libp2p-TLS)"| W1

    W0 -.->|"Lazy ActiveNodeClient (KadDHT Client Mode)"| PS["Passive Swarm (/opengp/storage/1.0.0, KadDHT Server Mode)"]
    W1 -.->|"Lazy ActiveNodeClient (KadDHT Client Mode)"| PS
    PS <-->|"Bootstrap / Circuit Relay v2"| CS
```

---

## 3. TLS & Security Architecture

### A. P2P Links (`libp2p-tls` `/tls/1.0.0` + Noise Fallback)
Every active and passive P2P node persists an Ed25519 identity keypair on disk (e.g., `peer.key`). Its `PeerID` is cryptographically derived from the host public key:
1. **Ephemeral Self-Signed X.509 Certificate:** At startup/handshake, each peer uses a single self-signed X.509 certificate (certificate chains with `len > 1` are rejected).
2. **PeerID Extension Binding (OID `1.3.6.1.4.1.53594.1.1`):** The certificate embeds a `SignedKey` extension containing:
   - The peer's permanent `host_public_key`.
   - `signature = Sign(host_private_key, "libp2p-tls-handshake:" || DER(tls_cert_pubkey))`.
3. **Mutual TLS 1.3 Handshake & Verification:** Both sides validate chain length (`== 1`), certificate validity timestamps, self-signature, OID extension signature against `DER(tls_cert_pubkey)`, and `PeerID(host_public_key) == expected_peer_id`.
4. **End-to-End Relay Confidentiality:** When strict symmetric NAT forces traffic through **Circuit Relay v2**, the relay only forwards opaque multiplexed bytes; the two endpoints run a **second end-to-end `libp2p-tls` / Noise handshake inside the relayed circuit**, preventing the relay from inspecting activations (`H_L`) or checkpoint shards.
5. **Noise Fallback:** Register `/noise` alongside `/tls/1.0.0` if needed for mixed transport compatibility, prioritizing `/tls/1.0.0`.

### B. `CoordinatorService` gRPC TLS
- `CentralServer` accepts `--tls-cert`, `--tls-key`, and optional `--tls-ca` (for mTLS or custom private CA).
- CLI (`submit`, `status`) and workers (`RegisterWorker`, `Heartbeat`) support `--tls-ca`, `--tls-cert`, `--tls-key` (or system trust store).

### C. Cluster Authorization & Passive Storage Privacy (Post-Handshake Layer)
`libp2p-tls` proves **peer identity** (`PeerID`), not **cluster authorization**:
- **Active Cluster Admission:** `RegisterWorker` can issue a short-lived session token / HMAC ticket verified on `ActiveWorkerService` calls, or deployments can gate mesh entry with a shared secret / allowlisted `PeerID`s.
- **Passive Storage Confidentiality (optional follow-up):** `libp2p-tls` protects shards *in transit*, while volunteer storage nodes still hold raw shard bytes on disk unless active workers encrypt `payload_bytes` with a per-session AEAD key before calling `send_checkpoint_activations()`.

---

## 4. Wire Framing & Async Runtime Design

### Keep Existing Protobuf Schemas
All domain messages in [proto/active_mesh.proto](../proto/active_mesh.proto) and `../reed-solomon/proto/storage.proto` remain the payload contract. Only the wire transport swaps from gRPC HTTP/2 to framed Protobuf over `py-libp2p` streams:

```protobuf
message RpcFrame {
  string method     = 1; // e.g. "ForwardActivation", "RunPrompt", "StoreChunk"
  bytes  payload    = 2; // serialized existing pb2 request or response
  bool   is_end     = 3; // true on unary response or final stream chunk
  string error_code = 4; // "", "UNAVAILABLE", "INVALID_ARGUMENT", "INTERNAL"
  string error      = 5;
}
```
- **Stream Framing:** `[4-byte big-endian uint32 length][RpcFrame bytes]` on protocol IDs `/opengp/active/1.0.0` and `/opengp/storage/1.0.0`, enforcing `GRPC_MAX_MESSAGE_LENGTH` (`64 MiB`) max frame size.
- **Unary vs. Streaming:** Unary RPCs exchange one request frame and one `is_end=true` response frame; `RunPrompt` exchanges one request frame and `N` `PromptStreamChunk` frames (`is_end=false`), terminating with a final `is_end=true` frame (or `error_code` on failure/cancellation).

### Thread-to-Trio Bridge
`py-libp2p` v0.8+ runs exclusively on **`trio`**, whereas both `opengp-active-node` and `reed-solomon` are synchronous, multi-threaded (`RLock` + `ThreadPoolExecutor`) codebases:
- Run a single dedicated daemon thread executing `trio.run(...)` owning the libp2p `Host`, `KadDHT`, Relay/AutoNAT/DCUtR services, and stream handlers.
- Synchronous callers invoke outbound RPCs via `trio.from_thread.run(...)` with explicit timeouts.
- Inbound libp2p stream handlers dispatch heavy/blocking work (`ReasoningEngine.forward_packet`, `Gateway.run_prompt`, `DiskStorage`, `RSCodec`) onto a worker threadpool via `trio.to_thread.run_sync(...)` so the Trio event loop never stalls.

---

## 5. Non-Negotiable Invariants Preserved

All 10 invariants from [AGENTS.md](../AGENTS.md) remain strictly enforced across every phase:
1. **Zero-Import Passive Storage Default (`passive=OFF`):** `opengp_mesh` imports only its own P2P transport when `--transport p2p` is selected; `rs_p2p` and `zfec` are still imported lazily only inside `load_rs_p2p()` when `--passive-seeds` is passed.
2. **Never Hand-Edit Generated Stubs:** All `.proto` changes are compiled via `./scripts/compile_proto.sh`.
3. **Zero-Model `CentralServer` in `--gateway-mode worker`:** Model metadata discovery remains delegated to `InspectModel` and prompt execution to `RunPrompt`.
4. **Checkpoint Activations (`H_L`) Only:** Never KV caches, never Tail outputs.
5. **Lock Ordering & Non-Blocking RPC Boundaries:** `ActiveWorkerServer._state_lock` (`RLock`) is **never held** across outbound `py-libp2p` calls or `trio.from_thread.run()` bridges; `CentralServer._batch_lock` continues serializing assignment/batches/rehydration.
6. **Effective Context Clamping (`min(actual_ctx_size)`):** Preserved after assignment, rehydration, and failover repair.
7. **`UpdateNextPeer` Cannot Toggle `is_tail`:** Preserved identically over `UpdateNextPeerRequest` (`next_peer_endpoint` / `next_peer_id` / `next_peer_addrs`).
8. **Checkpoint ID Character Safety:** `opengp_{session_id}_{run_tag}_L{layer_end}_s{seg_idx}` remains `[a-zA-Z0-9._-]+`.
9. **Bit-Exact Greedy Parity Against `opengp_infer`:** Verified under `--transport p2p` for both gateway modes, batching, crash/rejoin, and M4 chaos failover.
10. **Native `pybind11` Object Lifetimes & GIL Release:** Preserved unchanged in `Gateway` and `ActiveWorkerServer`.

---

## 6. Six-Phase Implementation Roadmap

| Phase | Target Repo | Summary & Exit Criteria |
| :--- | :--- | :--- |
| **Phase 0** | Both | Document finalized plan (`P2P_MIGRATION_PLAN.md`), align `libp2p>=0.8.0` + `protobuf<7.0.0`, regenerate stubs, verify baseline tests stay green, and run empirical `py-libp2p` TLS/Trio/Relay/KadDHT API probe. |
| **Phase 1** | `reed-solomon` | Build `src/rs_p2p/p2p/` core: background Trio runner, persistent Ed25519 identity (`peer.key`), `TLSTransport` (`/tls/1.0.0`), 4-byte length-prefixed `RpcFrame` transport (`64 MiB` cap) on `/opengp/storage/1.0.0`, high-limit Circuit Relay v2 daemon (`main.py relay`), AutoNAT + DCUtR, and `KadDHT` Server/Client wrapper. |
| **Phase 2** | `reed-solomon` | Migrate `StorageServicer`, `PassivePeerServer`, and `ActiveNodeClient` onto `py-libp2p` (`peer_id` + multiaddr manifests; preserve `ActiveNodeClient` Python SDK signatures; resolve multi-seed split-brain and `200ms` connect cap; update all `reed-solomon` tests). |
| **Phase 3** | `opengp-active-node` | Add `RpcFrame` + `peer_id` / `peer_addrs` fields to `active_mesh.proto` (recompile via `./scripts/compile_proto.sh`); add `WorkerClient` / `WorkerServerTransport` abstraction (`common/transport.py`); wrap existing gRPC in `GrpcWorkerTransport`; add gRPC TLS support to `CoordinatorService` & CLI; raise `grpc.min_reconnect_backoff_ms` from `200` to `5000` in `common/config.py`. |
| **Phase 4** | `opengp-active-node` | Implement `P2PWorkerTransport` (`common/p2p_transport.py`) over `/opengp/active/1.0.0` with `CentralServer` hosting Bootstrap + high-limit Relay v2, connection pre-warming on `AssignStage`/`UpdateNextPeer`, streaming `RunPrompt`, and `--transport grpc|p2p`. |
| **Phase 5** | Both | Full cross-repo M4 failover verification over `py-libp2p`, relay-only symmetric-NAT multi-MB prefill + restore tests, tampered-PeerID TLS rejection tests, and final updates to `AGENTS.md`, `README.md`, `docs/*.md`, `DECISIONS.md`, and `TODO.md`. |

---

## 7. Known Pitfalls & Mitigations

1. **`protobuf<7.0.0` Constraint:** `py-libp2p` v0.8.x requires `protobuf>=4.25.0,<7.0.0`. Both repos align `grpcio`, `grpcio-tools`, and `protobuf<7.0.0` and regenerate all `*_pb2*.py` stubs.
2. **Circuit Relay v2 Resource Limits:** Default Circuit Relay v2 limits (~128 KiB / ~2 min per circuit) truncate multi-MB prefill `ActivationPacketMsg` and RS checkpoints. Our relay explicitly configures high byte and duration limits (e.g., `1 GiB+`, `1h+`) and allows unlimited/extended reservations for cluster peers.
3. **`KadDHT` IP Subnet Diversity Limits:** Recent `py-libp2p` `KadDHT` enforces `/24` IPv4 per-bucket diversity caps by default. Localhost (`127.0.0.1`) 6-peer tests and 2-laptop LAN clusters (`3+3` nodes on two IPs) must verify/configure routing table diversity or test topology accordingly.
4. **DCUtR Hole-Punch Warmup:** Dialing `next_peer_id` lazily on the first token would stall token 0 while AutoNAT + DCUtR negotiates. `AssignStage` and `UpdateNextPeer` pre-warm the connection to `next_peer_id` (direct + `/p2p-circuit` multiaddrs) before inference begins.
5. **Trio Event-Loop Starvation:** Never call blocking C++/disk/gRPC code directly on the Trio thread; always offload inbound RPC execution via `trio.to_thread.run_sync(...)`.

---

## 8. Phase Status Tracker

| Phase | Status | Notes |
| :--- | :--- | :--- |
| **Phase 0** — Plan, Dependencies, Stubs & API Probe | `DONE` | Plan docs created, `libp2p==0.8.3` + `protobuf==6.33.6` installed, stubs regenerated, 22/22 `pytest` & 3/3 `rs_p2p` suites pass, TLS 1.3 Trio-thread probe passed |
| **Phase 1** — `reed-solomon` Core `py-libp2p` Transport | `DONE` | Built `src/rs_p2p/p2p/` (`TrioLoopRunner`, Ed25519 `peer.key`, `TLSTransport`, `RpcFrame`, `P2PRelayServer`, `KadDHT` wrapper) + `main.py relay`; 4/4 `test_p2p_transport.py`, 3/3 `rs_p2p` suites, and 22/22 `pytest` pass |
| **Phase 2** — `reed-solomon` Services, Server & Client Migration | `DONE` | Migrated `rs_p2p` `StorageServicer`, `PassivePeerServer`, `ActiveNodeClient`, and CLI to `py-libp2p` TLS 1.3 + `KadDHT`; removed legacy gRPC/DHT code; updated M4 passive fixture to P2P multiaddrs; 4/4 `rs_p2p` suites and 22/22 `opengp-active-node` `pytest` pass |
| **Phase 3** — `opengp-active-node` Transport Abstraction & gRPC TLS | `DONE` | Added `RpcFrame` + `peer_id`/`peer_addrs`/`transport_mode`/`p2p_relay_addrs` fields to `active_mesh.proto` (compiled via `compile_proto.sh`), created `common/transport.py` (`WorkerClient`, `WorkerClientPool`, `WorkerServerTransport`, `GrpcWorkerTransport`, `GrpcTlsConfig`), refactored `CentralServer`/`ActiveWorkerServer`/`main.py`, raised `grpc.min_reconnect_backoff_ms` to `5000`, and passed `27/27` `pytest` (including 1-way TLS and mTLS parity tests) |
| **Phase 4** — `opengp-active-node` `P2PWorkerTransport` | `DONE` | Implemented self-contained `common/p2p_transport.py` (`ActiveP2PNode`, `P2PWorkerClient`, `P2PWorkerClientPool` with co-hosted Bootstrap + high-limit Relay v2, `P2PWorkerServerTransport` / `P2PWorkerTransport`), wired `--transport grpc|p2p` & `--p2p-*` flags into `CentralServer`/`ActiveWorkerServer`/`main.py`, added `tests/test_p2p_active_mesh.py` (parity, relay-only NAT circuit, tampered-PeerID rejection, persisted key rejoin, worker-before-server, gRPC TLS + P2P combined), and passed `31/31` `pytest` |
| **Phase 5** — Integrated NAT/TLS/M4 Chaos Testing & Docs Sync | `DONE` | Added `tests/test_p2p_m4_e2e.py` (3 cross-repo relayed NAT + gRPC mTLS + multi-MB `/p2p-circuit` + M4 failover tests) & `test_tls_rejects_tampered_peer_id` (`rs_p2p`); added `_SafeCircuitV2Protocol` (`_active_relays` isolation), `_purge_closed_connections_async()`, `has_live_storage_connection()`, and non-cancelling `rpc_call_first_k()`; removed legacy gRPC/DHT constants (`rs_p2p`); synced all repo docs; verified `34/34` `pytest` (278.43s), 2x back-to-back chaos passes, `4/4` `rs_p2p` suites, and all CLI `--help` checks |

---

## 9. Phase 0 Verified Environment & `py-libp2p` API Notes

- **Verified Dependency Versions (both `.venv`s):**
  - `libp2p==0.8.3`, `trio==0.35.0`, `protobuf==6.33.6`, `grpcio-tools==1.81.2`, `aioquic==1.9.2`, `multiaddr==0.3.1`, `zfec==1.6.0.0`
  - `grpcio==1.85.4` (`opengp-active-node`), `grpcio==1.84.0` (`reed-solomon`)
- **Verified Baseline Suites (post dependency alignment & stub regeneration):**
  - `opengp-active-node`: `22 passed in 13.10s` (`.venv/bin/python -m pytest -v`)
  - `reed-solomon`: `test_codec_and_serializer.py`, `test_dht_and_bugfixes.py`, `test_p2p_pipeline.py` all passed (exit code `0`)
- **Verified `py-libp2p==0.8.3` APIs & Signatures:**
  - Host & Security: `libp2p.new_host(key_pair=..., sec_opt={PROTOCOL_ID: TLSTransport(libp2p_keypair=...)}, psk=..., enable_quic=..., enable_tcp=...)` using `libp2p.security.tls.transport.TLSTransport` (`/tls/1.0.0`) and optional `libp2p.security.noise.transport.Transport` (`/noise`).
  - Ed25519 Key Persistence: `libp2p.crypto.ed25519.create_new_key_pair()` + 32-byte round-trip via `private_key.to_bytes()` and `Ed25519PrivateKey.from_bytes(...)` -> `KeyPair(private_key=..., public_key=priv.get_public_key())`.
  - Kademlia DHT: `libp2p.kad_dht.kad_dht.KadDHT(host, mode: DHTMode, ...)` with `DHTMode.CLIENT` / `DHTMode.SERVER`, `put_value(key: str, value: bytes)`, `get_value(key: str, quorum: int = 0)`, `find_peer(peer_id)`.
  - Relay / NAT / DCUtR: `CircuitV2Protocol`, `CircuitV2Transport`, `RelayConfig`, `RelayRole` (`HOP`, `STOP`, `CLIENT`), `RelayLimits`, `DCUtRProtocol`, `AutoNATService`.
- **Empirical Findings & Quirks for Phases 1–5:**
  1. **`KadDHT` Subnet Cap (`MAX_PEERS_PER_SUBNET = 2`):** Leaving `max_peers_per_subnet=None` caps k-buckets at 2 peers per `/24` IPv4 subnet. Pass `max_peers_per_subnet=0` in `KadDHT(...)` for localhost tests and multi-node LAN clusters so all peers fit in routing tables.
  2. **`CircuitV2Protocol` Default Reservation Cap:** `DEFAULT_RELAY_LIMITS` in `0.8.3` sets `duration=3600`, `data=1073741824` (1 GiB), **`max_circuit_conns=8`**, **`max_reservations=4`**. Our relay server must pass higher `RelayLimits` (`max_reservations`, `max_circuit_conns`) so 6+ passive peers and active nodes can reserve simultaneously.
  3. **Trio-Thread Bridge Lifecycle:** `libp2p.tools.async_service` is absent in `0.8.3`; drive hosts directly with `async with host.run(listen_addrs=...):` inside a daemon `trio.run` thread and invoke calls via `trio.from_thread.run(..., trio_token=...)`. Verified with a 2-host TLS 1.3 1 MiB round-trip (312.4 ms) and clean thread join.
  4. **`CircuitV2Protocol._active_relays` Peer-ID Collision:** Upstream `0.8.3` keys `_active_relays` by single `peer_id`, causing teardown of an ended circuit to close newer circuits sharing a source or destination peer and raise `KeyError`. Both repos subclass `CircuitV2Protocol` (`_SafeCircuitV2Protocol` + `_CircuitRegistryShim`) so each circuit cleans up only its own `(src_stream, dst_stream)` pair.
  5. **`BasicHost.connect()` Zombie-Connection Short-Circuit:** When `swarm.connections[pid]` retains a closed (`is_closed=True`) connection, `BasicHost.connect()` returns early without redialing, leaving `new_stream()` failing with `No valid connections available`. Both `ActiveP2PNode` and `P2PNode` call `_purge_closed_connections_async()` before `host.connect()` / `circuit_transport.dial()`.
  6. **Cancellation-Safe `rpc_call_first_k()` over Shared Relays:** Cancelling a Trio nursery mid-dial while dialing dead peers through `CircuitV2Transport` -> `TLSTransport.write()` poisons the shared `Client <-> Relay` TLS/Yamux link. `P2PNode.rpc_call_first_k()` prioritizes live-connected targets first (`len(connected_batch) >= k`) and waits on `trio.Event` inside `self._nursery` instead of cancelling in-flight relay dials.
