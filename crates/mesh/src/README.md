# Mesh Module

The mesh lets several gateways run as one: they find each other, keep a
shared view of who is in the mesh, and replicate the state that routing
needs across the members. It is a library crate (`smg-mesh`) embedded in the
gateway; it serves one gRPC listener of its own and nothing over HTTP.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Configuration](#configuration)
- [What is synchronized](#what-is-synchronized)
- [Observability](#observability)
- [Example: two gateways on one host](#example-two-gateways-on-one-host)
- [Stopping a member](#stopping-a-member)
- [See Also](#see-also)

## Overview

Two protocols run over one listener (`--mesh-port`, default `39527`), both
RPCs of the `Gossip` service in `proto/gossip.proto`:

- **Membership** (`PingServer`, unary): SWIM-style probing. Every second a
  node probes one random member with a `Ping` that carries its whole
  membership table. The answer is merged into the local table. A live member
  that answers neither a direct probe nor an indirect one (a `PingReq`
  relayed through up to three other live members) is marked `Suspected`, on
  the next failure `Down`, and the new status is broadcast.
- **State** (`SyncStream`, bidirectional streaming): one long-lived stream per
  pair of members. Every second each end sends the round's new entries of the
  stream namespaces and the CRDT operations the peer has not acknowledged
  yet; CRDT batches are acknowledged per key, so a lost batch is resent on a
  later round.

Nodes are `Init`, `Alive`, `Suspected`, `Down` or `Leaving` (`NodeStatus`
in `proto/gossip.proto`). There is no leader and no consensus: the stores are
conflict-free replicated data types (`crdt_kv`), so every member converges to
the same values without coordination.

## Architecture

```
model_gateway (model_gateway/src/mesh): adapters that bridge MeshKV
namespaces to the worker registry and the prefix tree
        │
        ▼
service.rs        MeshServerBuilder / MeshServer / MeshServerHandler:
                  the cluster state, the listener, start and shutdown
        │
        ├── gossip_controller.rs   the 1 Hz event loop: probes, the init-peer
        │                          dial, outbound sync streams, retry backoff,
        │                          the round's RoundBatch for every sender
        ├── gossip_service.rs      the inbound side: PingServer and the
        │                          accepted sync streams
        ├── transport/             what both ends of a stream share
        │   ├── peer_stream.rs     one sender round, one inbound frame handler
        │   ├── sync_stream.rs     stream batches, heartbeats
        │   ├── crdt_batch.rs      CRDT batches and their acks
        │   ├── chunking.rs        values larger than one frame
        │   └── limits.rs          10 MiB frames, 60 s stream idle timeout
        ├── kv.rs                  MeshKV: CRDT and stream namespaces
        ├── crdt_kv/               merge strategies (last writer wins,
        │                          epoch-max-wins), the operation log
        ├── mtls.rs                the peers' TLS material
        └── metrics.rs             the router_mesh_* series
```

Which end dials the sync stream is decided by name: after a successful probe
of an `Alive` member, the node whose name sorts lower opens the stream
(`GossipController::should_initiate_connection`). The accepting end learns
the dialer's name from the first frame it receives. A stream that carries no
frame for 60 s (`STREAM_IDLE_TIMEOUT`) is closed and dialed again on a later
round. A peer that cannot be reached is retried with exponential backoff:
1 s doubling to at most 60 s (`RetryManager`).

## Configuration

The gateway configures the mesh from its flags
(`model_gateway/src/cli/mod.rs`, "Mesh Server"); the mesh has no configuration
file of its own.

| Flag | Meaning |
|---|---|
| `--enable-mesh` | Start the mesh. Off by default. |
| `--mesh-server-name <name>` | This node's name in the mesh, the `peer` of its metrics and log lines. Default: `Mesh_` and four random characters. |
| `--mesh-host <ip>` | Bind address of the mesh listener; an IP literal, IPv6 with or without brackets. Default `0.0.0.0`. |
| `--mesh-port <port>` | The listener's port, default `39527`; must differ from `--port`, `--prometheus-port`, `--health-check-port` and `--admin-port`, and cannot be `0`. |
| `--mesh-advertise-host <ip>` | The address peers dial for this node; required when `--mesh-host` is unspecified (`0.0.0.0`, `::`). Advertised with `--mesh-port`. |
| `--mesh-peer-urls <ip:port or host:port> ...` | Give separate or comma-separated addresses. Each entry is dialed under its own retry backoff (1 s to 60 s) until it answers live or a live member is held at that address, even while other live members exist. With no live peer, the node tries every entry in turn. A host name is looked up for as long as the node runs, under the same backoff, and each address found that no live member advertises is dialed. This runs beside the gossip rounds, so neither a silent DNS server nor a dead address holds one up. Where the name has IPv4 and IPv6 addresses and the members listen on one family, the others are refused once a lookup; on Linux `--mesh-host ::` listens on both by default. TLS checks the address dialed, not the name. |
| `--mesh-tls-ca-cert`, `--mesh-tls-cert`, `--mesh-tls-key` | Mutual TLS between members: all three or none. The listener then serves TLS with the node certificate and requires a peer certificate from the CA; every dial presents this node's certificate. The node certificate carries the node's IP as a SAN. |

A member whose mesh port is held by another process, or whose TLS material
cannot be used, does not start: the gateway refuses the start with
`Failed to bind the mesh listener on <addr> (--mesh-port): ...` or
`Failed to start the mesh server (<flags>): ...` instead of serving outside
the mesh (`model_gateway/src/server.rs`).

On Kubernetes the members can also find each other without
`--mesh-peer-urls`: `--router-selector key=value` (with Kubernetes worker
discovery on) watches the gateway Pods matching the selector and writes
them into the membership table; a Pod's mesh port is read from its
`sglang.ai/mesh-port` annotation (`router_mesh_port_annotation` in the
configuration file) and falls back to this gateway's own `--mesh-port` when
the annotation is missing or invalid (`model_gateway/src/mesh/discovery`).
The Helm chart's `deploy/helm/smg/examples/with-mesh-ha.yaml` is a two-replica
example.

## What is synchronized

`MeshKV` (`kv.rs`) offers two kinds of namespace, each selected by a key
prefix. CRDT namespaces hold durable, mergeable state; stream namespaces
carry ephemeral traffic that the application regenerates if a round is lost.
The gateway wires these (`model_gateway/src/mesh/wiring.rs`):

| Prefix | Kind, merge | Content | Gateway adapter |
|---|---|---|---|
| `worker:` | CRDT, last writer wins | A gateway publishes `WorkerState` for eligible local workers (id, model, URL, health, version, spec, owner). Load stays local. A tombstone marks removal. | `adapters/worker_sync.rs` |
| `cache_gen:` | CRDT, last writer wins | Per-worker cache invalidation generation (`(epoch, writer_hash)`) bumped on `/flush_cache` and worker removal to purge peer prefix caches. | `adapters/cache_gen.rs` |
| `rl:` | CRDT, epoch-max-wins | One rate-limit shard per member and counter (`rl:<counter>:<node>`): a window epoch and a count; totals are the sum of the shards at the newest epoch. The engine is available to the embedding application; the gateway registers no `rl:` namespace today (its rate limits are per gateway). | — |
| `config:` | CRDT, last writer wins | Built into every `MeshKV` for the embedding application; the gateway writes nothing there today. | — |
| `td:` | stream, broadcast | Per-model deltas of the cache-aware prefix tree, one entry per model and round. | `adapters/tree_sync.rs` |
| `tree:req:`, `tree:page:` | stream, targeted | Repair requests for a prefix a member does not know, and the pages answering them, each sent to one peer. | `adapters/tree_sync.rs` |

## Observability

There is no HTTP API for the mesh: the gateway serves no route under
`/mesh`, and the former `/ha/*` management routes were removed
(`model_gateway/src/server.rs`). What an operator can read is the gateway's
log and the `router_mesh_*` series on the metrics listener
(`--prometheus-port`, default `29000`).

### Log lines

The mesh reports, by level (source file in parentheses):

| Level | Line | Meaning |
|---|---|---|
| info | `Member <name> is <Status> at version <n> (<how>)` | A member's status changed in this node's table, and `<how>` says what changed it: it joined the table; `a peer's table` (the table a probe carried) held a higher version, or a `Leaving` entry at the version of a held `Suspected` one; or `its own word`, the member's answer to this node's probe, differed from what was held; or a pod event the gateway's discovery watcher applied, `a ready pod at <addr>` (a join, a member back to ready, or a member's address moved: `; was <Status> at <addr>` names the address held before), `a pod not ready`, `a deleted pod`, or `answered as <name>` for a retired pod alias or the previous member at a reused socket (`gossip_service.rs`, `gossip_controller.rs`, the gateway's `mesh/discovery/kubernetes.rs`). Nothing is written while nothing changes. |
| warn | `Failed to connect to peer <name> at <addr>: <error>, now try ping-req` | A direct member probe failed; up to three `Alive` members are asked to probe the peer in turn (`gossip_controller.rs`). A pair that cannot talk while a third member reaches both shows up here and nowhere else. |
| info | `Broadcasting node status to <n> alive nodes, new_state: ...` | This node's verdict on a member that answered neither a probe nor a relayed one (`gossip_controller.rs`). |
| warn | `Error connecting to peer <name> (attempt <n>): <error>. Next retry in <delay>` | A failed probe or join dial and the backoff (`debug` for a join peer's later retries while live members exist). |
| warn | `Failed to look up join peer <name>: <error>` / `Failed to dial <name> at <addr>: <error>` | A join peer given by host name, sought beside the rounds (`debug` while live members exist). |
| info | `Cluster state updated. Current nodes: <n>` | A received probe changed the membership table (`gossip_service.rs`). |
| info | `Starting sync_stream connection to peer <name> at address <addr>` / `Sync stream connection to <name> established` | This node dialed a sync stream. |
| info | `Sync stream connection to <name> has finished, removing` | That stream ended; it is dialed again on a later round. |
| warn | `sync_stream idle timeout (60s) — closing` | No frame for 60 s on a stream (`transport/peer_stream.rs`). |
| info | `Mesh listener <addr> is prepared to serve TLS with the node certificate` | At start, with the TLS flags. |
| error | `Mesh server failed: <error>` | The mesh server's task ended while the gateway runs (`model_gateway/src/server.rs`). |
| info | `Mesh router discovery started` | Kubernetes discovery of the members is running. |

At `--log-level debug` and `trace` the mesh adds, among the per-round lines:

| Level | Line | Meaning |
|---|---|---|
| debug | `Connecting to peer <name> at <addr>` / `Successfully connected to peer <name>` | A probe and its success, once a round. The configured join peers are called `init_peer`, `init_peer_1`, `init_peer_2` (their position among the addresses of `--mesh-peer-urls`) until their names are learned from their answers. |
| trace | `Round <n> Status:{...}` | Once a second, the whole membership table as this node sees it: every member's name, address, status and version (`gossip_controller.rs`, the event loop). |

### Metrics

`metrics.rs` records these series (the gateway calls `init_mesh_metrics` for
their descriptions):

| Series | Type, labels | Recorded by |
|---|---|---|
| `router_mesh_peer_connections` | gauge, `peer` | The end that accepted the sync stream from `peer`: `1` while the stream is open, `0` after it closed. For a pair of members the series appears on the accepting member only (the dialing end records none). |
| `router_mesh_peer_reconnects_total` | counter, `peer` | The accepting end, once per closed stream from `peer`. |
| `router_mesh_peer_ack_total` | counter, `peer`, `status` (`success`, `failure`) | The accepting end, per ACK frame from `peer`. |
| `router_mesh_peer_nack_total` | counter, `peer` | The accepting end, per NACK frame from `peer`. |
| `router_mesh_sync_round_duration_seconds` | histogram, `peer` | The dialing end, the time of each sender round towards `peer`. |

## Example: two gateways on one host

```bash
smg --host 127.0.0.1 --port 29740 --prometheus-host 127.0.0.1 --prometheus-port 29741 \
    --enable-mesh --mesh-server-name A --mesh-host 127.0.0.1 --mesh-port 29742
smg --host 127.0.0.1 --port 29744 --prometheus-host 127.0.0.1 --prometheus-port 29745 \
    --enable-mesh --mesh-server-name B --mesh-host 127.0.0.1 --mesh-port 29746 \
    --mesh-peer-urls 127.0.0.1:29742
```

Start them in either order: B dials A under its backoff until A answers.
Within a few rounds B's log shows `Member A is Alive at version 1 (its own
word; was not in the table)` and A's `Member B is Alive at version 1 (joined
this node's table)` with `Cluster state updated. Current nodes: 2`; at
`--log-level trace` each `Round <n> Status` line lists both members with
`status: Alive`. `A` sorts before `B`, so A dials the sync stream and B
accepts it:

```bash
curl -s http://127.0.0.1:29745/metrics | grep '^router_mesh_peer_connections'
# router_mesh_peer_connections{peer="A"} 1
```

The same pair with the three `--mesh-tls-*` flags on both sides forms the
mesh over mutual TLS; a dialer without a certificate from the CA is refused by
the listener.

## Stopping a member

A gateway told to stop (SIGTERM) leaves the mesh first: during its settle
window it broadcasts `Leaving` to the live members
(`MeshServerHandler::graceful_shutdown` in `service.rs`, bounded by the
window), so they see the member leave within seconds; the broadcast dials
the members with the node's TLS identity when the mesh has one, so it
reaches them under mTLS too. A gateway that stops because a listener failed
leaves the same way, from the failure. A member that dies without that is
noticed through the probes, `Suspected` after the first failed probe round
and `Down` after the next.

A failed probe applies only to the socket it tried.
If a different member answers a direct probe with `Alive`, the previous
member goes `Down` only if its live entry still matches the one probed.

A restarted member starts at version 1. If a peer holds a newer `Down` or
`Leaving`, that report gives the peer a socket to probe. An `Alive` reply
to a probe started after the departure restores the member one version
above it. A newer departure, a move or a withdrawal invalidates a pending
reply, even through a relay or a pod alias.

The mesh remembers a Ready pod's socket separately from the address the
member advertises. An ordinary reply keeps the pod socket available for a
restart, and a relist of the same pod leaves the advertised address intact.
The mesh tries the pod first. If the direct probe and its relays fail, it
drops only the report it used. A new report survives even at the same address.

With no other live member, probes of possible restarts alternate with attempts
to reach the configured join peers. Each join peer has its own retry state
by position in `--mesh-peer-urls`. A member named `init_peer` can rejoin at
a configured address even without a pod or gossip report.

Only the owner of a `worker:` key tombstones it. Without `--mesh-server-name`
a restarted gateway comes back under a fresh random name, so the old name
stays `Down` or `Leaving` and its keys are never tombstoned. The
Helm chart avoids this: with `router.mesh.enabled` it runs the gateways as a
StatefulSet and passes the Pod's name, which survives restarts, as
`--mesh-server-name`. Once a key's owner has been `Down` or `Leaving` for
20 s (`DEAD_OWNER_GRACE` in `adapters/worker_sync.rs`), the other members
ignore the key and remove the worker they had imported from it. A member that
should reclaim its keys when it returns needs a stable `--mesh-server-name`.

## See Also

- The High Availability page of the documentation site, linked from the
  repository README.
- `proto/gossip.proto`: the wire format.
- `crdt_kv/`: the merge strategies and the operation log.
