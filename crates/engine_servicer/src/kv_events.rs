//! `SubscribeKvEvents`: an engine's ZMQ KV-cache event publishers relayed into
//! gRPC streams through one [`KvEventRelay`] per engine.
//!
//! An engine runs one publisher per data-parallel rank (rank `r` on the base
//! port plus `r`, its replay socket laid out the same way, its own sequence
//! counter), and the relay follows every rank ([`RankSource`], derived from
//! the engine's data-parallel width as the Python relay's `rank_sources`
//! derives them): one SUB socket, one window and one cursor per rank, and
//! every batch stamped with its socket's rank (the socket's rank wins over
//! what the payload names, as in the Python relay). Each rank's own sequence
//! numbers are kept, which is what the gateway's per-rank admission cursors
//! expect. A subscription's `start_sequence_number` names one rank's
//! sequence (the request carries one cursor): a relay over one rank resumes
//! after it from its window; a relay over several ranks refuses it with
//! `OUT_OF_RANGE`, since the other ranks' cursors are unknown to it and
//! nothing below a cursor the gateway holds may be resent on a fresh stream
//! (the gateway reads that as a publisher restart), so the gateway clears
//! the worker and resubscribes from zero, which is served from every rank's
//! window or from a state snapshot whose chunks are stamped at each rank's
//! own cursor: a resync per reconnect, lossless, until the request carries
//! a cursor per rank.
//!
//! The relay subscribes to the publishers once, for the servicer's lifetime,
//! when the servicer starts serving (so it sees the engine from its first
//! batch, and a servicer that outlives a gateway outage or restarts beside a
//! warm engine is not blind until eviction; `SMG_KV_EVENT_RELAY_START=lazy`
//! defers the subscription to the first `SubscribeKvEvents` for a
//! memory-constrained host). The servicer starts minutes before the engine
//! binds its publisher, so the relay knocks on the endpoint's port every
//! second (`DIAL_INTERVAL`, a plain connect) until it is bound, then joins
//! over ZMQ, and the subscription lands within a second of the bind, before
//! the engine's handshake; the lifecycle owner
//! reads [`KvEventRelay::subscribed`] and holds its planned warm-up until
//! then, so the warm-up's batches are the first the history records. The
//! relay keeps what it relays in a bounded [`History`]
//! (the last
//! `SMG_KV_EVENT_HISTORY_BATCHES` batches, 10,000 by default like the
//! engines' own `buffer_steps`, within `SMG_KV_EVENT_HISTORY_BYTES`, 256 MiB
//! by default) and folds every batch into a record of the engine's live
//! blocks per rank ([`LiveState`]). A `SubscribeKvEvents` call is served
//! from them:
//!
//! - `start_sequence_number` is the last sequence the gateway applied. Inside
//!   the window, the batches after it come first, then live events; below
//!   the window (or beyond the newest sequence, which means another publisher
//!   incarnation) the call fails with `OUT_OF_RANGE`, and the gateway clears
//!   and resubscribes from zero. A relay that started after the publisher
//!   holds no history from before its start, so a cursor from before it is
//!   `OUT_OF_RANGE` too.
//! - zero means no cursor. When the window holds every batch the publisher
//!   ever numbered (it starts at 0, nothing lost or evicted) the subscriber
//!   gets all of it, which is the publisher's whole state. Once the window no
//!   longer starts there (it rolled past its caps, has a hole, or the relay
//!   started after the publisher) the subscriber gets a state snapshot
//!   instead: the live blocks as the relay recorded them, cut at the last
//!   relayed sequence under the same lock that admits batches, sent as
//!   chunks marked `KvSnapshotChunk` with consecutive sequence numbers
//!   ending at that cut (chunk 0 begins with `AllBlocksCleared`, the stores
//!   follow parents first), then live events from the next sequence: no
//!   gap, no duplicate. The gateway applies the chunks as a `snapshot`
//!   resync. Only the cut is taken in the subscribe call: the copy runs on
//!   the blocking pool in short holds of that lock. Subscribers from zero
//!   that come while a snapshot is built or served share it, and get each
//!   rank's window since its cut after its chunks, so the same holds for
//!   them; a restart since the cut, a window that no longer reaches back
//!   to it, a rank whose unknown count changed since it (the chunks'
//!   `unknown_before` would be stale) or a failed build starts a snapshot
//!   of their own. A stale cursor below the window stays `OUT_OF_RANGE`:
//!   the gateway clears, resubscribes from zero and receives the snapshot.
//!   Before anything was relayed, zero is live only.
//!
//! The publisher's own sequence numbers are kept, per rank. A sequence the
//! relay did not receive is asked of that rank's replay socket (vLLM's and
//! SGLang's ROUTER, the mock engine's too); what the replay cannot give leaves a hole
//! in the window, counted, which a subscriber skips the way the live stream
//! did. A payload that does not decode relays as an empty batch under its
//! sequence, so nobody sees a gap for it. The batches before the first one
//! the relay sees are treated the same way: ZMQ delivers nothing from before
//! a subscription, so the relay asks the replay for everything from 0 when
//! it starts (retrying every second until the engine's replay answers, since
//! the engine may still be coming up), and again before relaying a first
//! live batch (of an incarnation) past sequence 1 (the publishers count from
//! 0, the mock engine from 1) unless that batch carries the engine's startup
//! clear, after which nothing earlier matters. The start replay is what
//! covers an engine that published a few batches at registration and nothing
//! since: without it the relay would never hear of them; and because those
//! batches may follow the first (empty) answer, a subscription from zero
//! that finds the relay still holding nothing asks the replay once more.
//! What the replay no longer reaches back to is counted as unknown before
//! the record's start (`unknown_before_start`): the window is then not
//! complete from the publisher's first batch, a subscriber from zero gets
//! the snapshot, and the snapshot's chunks carry `unknown_before` so the
//! gateway marks the worker degraded instead of trusting a silently partial
//! state. An `AllBlocksCleared` among the batches the relay records, live
//! or from the replay, ends the unknown stretch: nothing from before it is
//! live, so the snapshots that follow are whole and say so.
//!
//! A publisher restart is read the same way on every wire, from three signs
//! (vLLM and SGLang count from 0 per process; SGLang's first batch after a
//! start carries `AllBlocksCleared`, vLLM's does not): the sequence goes
//! backwards on the same socket; the engine's startup clear arrives under a
//! sequence the relay already passed; the counter is back at 0 or 1 after a
//! cursor above them. Each starts a new incarnation of that rank: its window
//! and its live blocks are cleared, live subscribers end with `DATA_LOSS`, and
//! the gateway clears and resubscribes from zero, where the new incarnation's
//! complete history is waiting for it (the other ranks' windows stay). A
//! repeated sequence without a clear is a duplicate.
//!
//! Every batch a subscriber receives carries the servicer's load record
//! (`LoadSource`, the figures `GetLoads` answers with, as `KvEventBatch.
//! load`), and a subscriber hears from the relay even when the publisher is
//! quiet: a batch with no events and the rank's last sequence repeated,
//! marked `load_only`, goes out when the rank's record changed (checked
//! every `load_tick`, 100 ms) and as a heartbeat after `heartbeat_interval`
//! (1 s) of the rank's silence, backing off to `heartbeat_backoff` (5 s)
//! once the rank has been idle for two heartbeats. Each rank is on its own
//! clock (`RankClock`), so a quiet rank keeps reporting while another
//! publishes. The record's routing core rides every
//! batch; the engine's telemetry (cache hit rate, token counts, SGLang's
//! sections) rides the heartbeats and the stream's first record. The
//! gateway feeds the record where its `GetLoads` poll goes, admits nothing
//! from a `load_only` batch, and does not poll a worker while its records
//! arrive: `GetLoads` is the fallback. Before a rank's first batch there is
//! no sequence its `load_only` batch could repeat: one goes out numbered 0,
//! from the subscription on, only to a subscriber that asked for
//! records before the first batch (`SubscribeKvEventsRequest.
//! load_records_before_first_batch`, set by every gateway that knows
//! `load_only`), so the engine's silence on the first request it ever
//! receives reaches the gateway like any later one; an older subscriber,
//! which would take the publisher's first batch for a duplicate of such a
//! heartbeat, gets its first record with that batch.
//!
//! A batch read live off a publisher socket, in the publisher's sequence, is
//! a sign of the engine's progress (it stored or freed KV blocks in that
//! step), which the relay tells the load source's engine link
//! (`LoadSource::note_engine_progress`): the connected engine's silence
//! count ends on it as on an output, so a chunked prefill that publishes its
//! blocks chunk by chunk is not a dead engine on a wire that says nothing
//! before a prompt's first token. A replayed batch, a snapshot chunk and a
//! `load_only` batch are not progress and tell it nothing.
//!
//! `SMG_KV_EVENT_HASH_CHECK=sglang|vllm-sha256-cbor` turns on the relay's
//! engine-hash verification ([`crate::engine_hash`]); mismatches are counted,
//! never dropped. The relay's counters ([`RelayCounts`]) are logged on every
//! gap, restart and refusal, and together with the normalizer's
//! ([`crate::kv_wire::Counts`]: forwarded, dropped by reason, the hash
//! check's tally) in a summary line every 500 relayed batches and when the
//! relay closes.
//!
//! Framing (`ZmqEventPublisher` in both engines): one PUB multipart message
//! per scheduler step, `[topic, sequence as u64 big-endian, msgpack batch]`.
//! The wire format and the normalization each event goes through live in
//! [`crate::kv_wire`].

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    ops::RangeInclusive,
    sync::{Arc, Mutex, OnceLock, PoisonError, Weak},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use engine_zmq_adapter::ZmqEngineClient;
use engine_zmq_client::codec::TrailingTolerant;
use futures::stream;
use parking_lot::MutexGuard;
use smg_grpc_client::common_proto::{self as common};
use tokio::sync::{broadcast, watch, Notify};
use tonic::Status;
use tracing::{debug, error, info, warn};
use zeromq::{
    prelude::{Socket, SocketRecv, SocketSend},
    DealerSocket, Endpoint, SocketOptions, SubSocket, ZmqError, ZmqMessage,
};

use crate::{
    engine_link::EngineLink,
    kv_history::{EncodedBatch, History, Window},
    kv_state::{LiveState, RankCut, SnapshotChunks, SnapshotCopy},
    kv_wire::{
        is_owned_clear, is_residency_agent_event, is_unowned_clear, low64_big_endian,
        Counts as WireCounts, Normalizer, WireBatch,
    },
    servicer::{KvRelayState, Shared as ServicerShared},
    BoxStream,
};

/// The Python vLLM servicer's refusal when vLLM runs without a ZMQ publisher.
pub(crate) const VLLM_DISABLED_MESSAGE: &str = "KV cache events not enabled. Start vLLM with \
     --kv-events-config '{\"enable_kv_cache_events\": true, \"publisher\": \"zmq\"}'";

/// The Python SGLang servicer's refusal when SGLang runs without a ZMQ publisher.
pub(crate) const SGLANG_DISABLED_MESSAGE: &str = "KV cache events not enabled. Start SGLang \
     with --kv-events-config '{\"publisher\": \"zmq\"}'";

/// The Python TokenSpeed servicer's refusal without a publisher.
pub(crate) const TOKENSPEED_DISABLED_MESSAGE: &str = "KV cache events not enabled. Start \
     TokenSpeed with --kv-events-config '{\"enable_kv_cache_events\": true, \"publisher\": \
     \"zmq\"}'";

/// The server relays KV events only when handed a publisher endpoint, and this engine's launcher
/// hands none; `loads_only` subscriptions are still served.
pub(crate) const TRTLLM_DISABLED_MESSAGE: &str = "KV cache events are not relayed for this \
     engine: its launcher hands the servicer no publisher endpoint. The load records are \
     served to a loads_only subscription";

/// When the relay subscribes to the publisher: at the servicer's start
/// (default, any other value) or `lazy`, at the first `SubscribeKvEvents`.
pub(crate) const RELAY_START_ENV: &str = "SMG_KV_EVENT_RELAY_START";
/// How many relayed batches the history keeps (the engines' `buffer_steps`).
pub(crate) const HISTORY_BATCHES_ENV: &str = "SMG_KV_EVENT_HISTORY_BATCHES";
pub(crate) const HISTORY_BYTES_ENV: &str = "SMG_KV_EVENT_HISTORY_BYTES";
pub const DEFAULT_HISTORY_BATCHES: usize = 10_000;
pub const DEFAULT_HISTORY_BYTES: usize = 256 << 20;
const DEFAULT_REPLAY_TIMEOUT: Duration = Duration::from_secs(5);
/// Silence after a replay page's first batch that ends the page: the engine
/// sends its buffer in one burst, so a pause this long means the rest was
/// dropped at its send high-water mark (see [`Replay`]).
const DEFAULT_REPLAY_IDLE: Duration = Duration::from_millis(250);
/// Pages one replay asks for at most: a 10,000-batch buffer is about ten
/// (vLLM walks its whole buffer for each, from its oldest batch), and the
/// bound only stops a publisher that outpaces the paging.
const MAX_REPLAY_PAGES: usize = 64;
/// One replay's time budget over all its pages, in replay timeouts: the
/// publisher task reads no live batch meanwhile.
const REPLAY_BUDGET_TIMEOUTS: u32 = 4;
/// ZMQ's default send high-water mark, which vLLM's replay ROUTER keeps before v0.33: a page that
/// brought fewer messages cannot have lost any.
const ENGINE_REPLAY_SEND_MARK: usize = 1_000;
const PRIME_RETRY: Duration = Duration::from_secs(1);
/// The ZMQ crate retries a refused port with a back-off growing to 30 s, so the relay knocks every
/// second (a plain connect) to join within a second of the engine's bind.
const DIAL_INTERVAL: Duration = Duration::from_secs(1);
/// A slower handshake is logged and dialled again, so a starved or distant publisher is visible.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
const KNOCKS_PER_LOG: u64 = 60;
const LIVE_CHANNEL: usize = 4_096;
/// About a millisecond per hold in a release build.
const SNAPSHOT_COPY_STEP: usize = 16_384;

#[cfg(test)]
thread_local! {
    static LIVE_CHANNEL_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(LIVE_CHANNEL) };
    static SNAPSHOT_BUILD_PANIC_FOR_TEST: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
    static SNAPSHOT_COPIED_FOR_TEST: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

fn live_channel_capacity() -> usize {
    #[cfg(test)]
    {
        LIVE_CHANNEL_FOR_TEST.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        LIVE_CHANNEL
    }
}
const SUMMARY_EVERY_BATCHES: u64 = 500;

pub(crate) const DEFAULT_LOAD_TICK: Duration = Duration::from_millis(100);
pub(crate) const DEFAULT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(1);
pub(crate) const DEFAULT_HEARTBEAT_BACKOFF: Duration = Duration::from_secs(5);
/// The replay socket's end marker, eight 0xff bytes on both wires.
const END_SEQUENCE: [u8; 8] = [0xff; 8];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankSource {
    pub rank: i32,
    pub endpoint: String,
    pub replay_endpoint: Option<String>,
    pub topic: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RelayConfig {
    pub sources: Vec<RankSource>,
    pub topic: String,
    pub history_batches: usize,
    pub history_bytes: usize,
    pub replay_timeout: Duration,
    pub replay_idle: Duration,
    pub load_tick: Duration,
    pub heartbeat_interval: Duration,
    pub heartbeat_backoff: Duration,
}

impl RelayConfig {
    pub(crate) fn for_publisher(
        kv_events_endpoint: &str,
        replay_endpoint: Option<&str>,
        topic: &str,
        ranks: u32,
    ) -> Self {
        Self::from_sources(
            rank_sources(kv_events_endpoint, replay_endpoint, ranks),
            topic,
        )
    }

    pub(crate) fn from_sources(sources: Vec<RankSource>, topic: &str) -> Self {
        Self {
            sources,
            topic: topic.to_string(),
            history_batches: env_usize(HISTORY_BATCHES_ENV, DEFAULT_HISTORY_BATCHES),
            history_bytes: env_usize(HISTORY_BYTES_ENV, DEFAULT_HISTORY_BYTES),
            replay_timeout: DEFAULT_REPLAY_TIMEOUT,
            replay_idle: DEFAULT_REPLAY_IDLE,
            load_tick: DEFAULT_LOAD_TICK,
            heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
            heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
        }
    }

    fn label(&self) -> &str {
        self.sources
            .first()
            .map_or("", |source| source.endpoint.as_str())
    }
}

/// Rank `r` publishes on the base port plus `r`, as the engines lay their ranks out and the Python
/// relay's `rank_sources` derives them; fewer than one rank counts as one.
pub(crate) fn rank_sources(
    kv_events_endpoint: &str,
    replay_endpoint: Option<&str>,
    ranks: u32,
) -> Vec<RankSource> {
    let replay = replay_endpoint.filter(|endpoint| !endpoint.is_empty());
    (0..ranks.max(1))
        .map(|rank| RankSource {
            rank: i32::try_from(rank).unwrap_or(i32::MAX),
            endpoint: endpoint_for_rank(kv_events_endpoint, rank),
            replay_endpoint: replay.map(|endpoint| endpoint_for_rank(endpoint, rank)),
            topic: None,
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EndpointLocality {
    SameHost,
    /// Multi-rank bind wildcards cannot be disambiguated across ranks and are refused.
    LoopbackTcp,
    /// Remote ranks live on other nodes, so wildcard, loopback, and node-local endpoints would dial
    /// the leader host and are refused.
    CrossHostTcp,
}

impl EndpointLocality {
    pub(crate) fn from_base_url(base_url: &str) -> Self {
        let Some(host) = tcp_host(base_url) else {
            return Self::SameHost;
        };
        if is_loopback_host(host) {
            Self::LoopbackTcp
        } else {
            Self::CrossHostTcp
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum HandshakeKvSources {
    NoneReported,
    Ready { sources: Vec<RankSource> },
    Unroutable,
}

fn split_tcp_host_port(authority: &str) -> Option<(&str, &str)> {
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, after) = rest.split_once(']')?;
        let port = after.strip_prefix(':')?;
        (!host.is_empty() && !port.is_empty()).then_some((host, port))
    } else {
        let (host, port) = authority.rsplit_once(':')?;
        (!host.is_empty() && !port.is_empty()).then_some((host, port))
    }
}

fn tcp_host(endpoint: &str) -> Option<&str> {
    let authority = endpoint.strip_prefix("tcp://")?;
    if let Some((host, _)) = split_tcp_host_port(authority) {
        return Some(host);
    }
    let host = authority
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(authority);
    (!host.is_empty()).then_some(host)
}

fn is_wildcard_host(host: &str) -> bool {
    host == "*"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_unspecified())
}

fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Port `0` is an ephemeral bind specifier that cannot be dialed without the concrete bound port
/// reported at handshake.
fn is_ephemeral_tcp_port(endpoint: &str) -> bool {
    endpoint
        .strip_prefix("tcp://")
        .and_then(split_tcp_host_port)
        .is_some_and(|(_, port)| port == "0")
}

pub(crate) fn fallback_refusal_reason(
    endpoint: &str,
    replay_endpoint: &str,
    locality: EndpointLocality,
    engine_count: usize,
) -> Option<&'static str> {
    if locality == EndpointLocality::CrossHostTcp && engine_count > 1 {
        return Some("single-host port offsetting cannot reach remote ranks");
    }
    let replay = (!replay_endpoint.is_empty()).then_some(replay_endpoint);
    for ep in [Some(endpoint), replay].into_iter().flatten() {
        if is_ephemeral_tcp_port(ep) {
            return Some("port 0 requires handshake-reported bound endpoints");
        }
        if unroutable_endpoint_kind(ep, locality, engine_count).is_some() {
            return Some("wildcard, loopback, or node-local endpoint is unroutable on tcp://");
        }
    }
    None
}

fn unroutable_endpoint_kind(
    endpoint: &str,
    locality: EndpointLocality,
    engine_count: usize,
) -> Option<&'static str> {
    if matches!(locality, EndpointLocality::CrossHostTcp)
        && (endpoint.starts_with("ipc://") || endpoint.starts_with("inproc://"))
    {
        return Some("node-local");
    }
    let host = tcp_host(endpoint)?;
    match locality {
        EndpointLocality::SameHost => None,
        EndpointLocality::LoopbackTcp => {
            (engine_count > 1 && is_wildcard_host(host)).then_some("wildcard")
        }
        EndpointLocality::CrossHostTcp => {
            if is_wildcard_host(host) {
                Some("wildcard")
            } else if is_loopback_host(host) {
                Some("loopback")
            } else {
                None
            }
        }
    }
}

/// Routing rank ID of a connected engine from its handshake identity.
pub(crate) fn engine_rank(engine: &engine_zmq_client::transport::ConnectedEngine) -> i32 {
    let rank = engine
        .engine_id
        .engine_index()
        .unwrap_or(engine.ready_response.data_parallel_rank);
    i32::try_from(rank).unwrap_or(i32::MAX)
}

/// Bitmask of managed global DP ranks reported by connected engines at handshake.
pub(crate) fn engine_rank_mask(
    engines: &[engine_zmq_client::transport::ConnectedEngine],
) -> Option<u64> {
    smg_grpc_client::engine_load::dp_rank_mask_of(engines.iter().map(engine_rank))
}

/// Each engine reports its own already-offset endpoint and topic, so port offsetting is skipped and
/// each [`RankSource`] keeps its own `topic` filter.
pub(crate) fn sources_from_engines(
    engines: &[engine_zmq_client::transport::ConnectedEngine],
    locality: EndpointLocality,
) -> HandshakeKvSources {
    let mut by_rank: BTreeMap<i32, RankSource> = BTreeMap::new();
    for engine in engines {
        let Some(cfg) = engine.ready_response.kv_events_config.as_ref() else {
            continue;
        };
        if !cfg.enable_kv_cache_events || cfg.publisher != "zmq" || cfg.endpoint.is_empty() {
            continue;
        }
        let rank = engine_rank(engine);
        let replay = cfg
            .replay_endpoint
            .as_deref()
            .filter(|endpoint| !endpoint.is_empty());
        for (field, ep) in [
            ("endpoint", Some(cfg.endpoint.as_str())),
            ("replay_endpoint", replay),
        ] {
            if let Some(ep) = ep {
                if is_ephemeral_tcp_port(ep) {
                    warn!(
                        rank,
                        field,
                        endpoint = %ep,
                        "engine reported an unresolved port 0 KV-event {field} at handshake; \
                         refusing to install a broken KV-event relay"
                    );
                    return HandshakeKvSources::Unroutable;
                }
                if let Some(kind) = unroutable_endpoint_kind(ep, locality, engines.len()) {
                    warn!(
                        rank,
                        field,
                        endpoint = %ep,
                        kind,
                        "engine reported a {kind} KV-event {field} on tcp:// transport; refusing \
                         to install a partial or loopback-rewritten KV-event relay (configure \
                         --kv-events-config so each node binds and reports its reachable IP)"
                    );
                    return HandshakeKvSources::Unroutable;
                }
            }
        }
        by_rank.entry(rank).or_insert_with(|| RankSource {
            rank,
            endpoint: endpoint_for_rank(&cfg.endpoint, 0),
            replay_endpoint: replay.map(|endpoint| endpoint_for_rank(endpoint, 0)),
            topic: Some(cfg.topic.clone()),
        });
    }
    if by_rank.is_empty() {
        return HandshakeKvSources::NoneReported;
    }
    if engines.len() > 1 && by_rank.len() < engines.len() {
        warn!(
            reporting_ranks = by_rank.len(),
            total_ranks = engines.len(),
            "only a subset of connected ranks reported an enabled ZMQ kv_events_config; refusing \
             to install a partial KV-event relay that would skew cache-aware routing"
        );
        return HandshakeKvSources::Unroutable;
    }
    let mut seen_endpoints: BTreeSet<&str> = BTreeSet::new();
    let mut seen_replays: BTreeSet<&str> = BTreeSet::new();
    for source in by_rank.values() {
        if !seen_endpoints.insert(source.endpoint.as_str()) {
            warn!(
                rank = source.rank,
                endpoint = %source.endpoint,
                "multiple DP ranks reported the same resolved KV-event endpoint; refusing to \
                 install a relay that would subscribe twice to one publisher"
            );
            return HandshakeKvSources::Unroutable;
        }
        if let Some(replay) = source.replay_endpoint.as_deref() {
            if !seen_replays.insert(replay) {
                warn!(
                    rank = source.rank,
                    replay_endpoint = %replay,
                    "multiple DP ranks reported the same resolved KV-event replay endpoint; \
                     refusing to install an ambiguous KV-event relay"
                );
                return HandshakeKvSources::Unroutable;
            }
        }
    }
    HandshakeKvSources::Ready {
        sources: by_rank.into_values().collect(),
    }
}

/// Over `tcp://`, remote ranks' publisher addresses are not known until handshake, so the relay
/// starts in [`KvRelayState::Pending`].
pub(crate) fn boot_relay_state(
    ipc_base_url: &str,
    endpoint: &str,
    replay_endpoint: Option<&str>,
    topic: &str,
    ranks: u32,
) -> KvRelayState {
    if ipc_base_url.starts_with("tcp://") {
        KvRelayState::Pending
    } else {
        KvRelayState::from(KvEventRelay::for_publisher(
            endpoint,
            replay_endpoint,
            topic,
            ranks,
        ))
    }
}

pub(crate) fn install_handshake_relay(
    shared: &ServicerShared,
    client: &ZmqEngineClient,
    locality: EndpointLocality,
    boot_endpoint: &str,
    boot_replay_endpoint: &str,
    boot_topic: &str,
) {
    if locality == EndpointLocality::SameHost {
        return;
    }
    match sources_from_engines(client.engines(), locality) {
        HandshakeKvSources::Ready { sources } => {
            let relay = KvEventRelay::new(RelayConfig::from_sources(sources, ""));
            shared.install_kv_relay(relay);
        }
        HandshakeKvSources::Unroutable => {
            shared.disable_kv_relay();
        }
        HandshakeKvSources::NoneReported => {
            if shared.kv_relay().is_none() && !boot_endpoint.is_empty() {
                if let Some(reason) = fallback_refusal_reason(
                    boot_endpoint,
                    boot_replay_endpoint,
                    locality,
                    client.engine_count(),
                ) {
                    warn!(
                        endpoint = %boot_endpoint,
                        replay_endpoint = %boot_replay_endpoint,
                        ranks = client.engine_count(),
                        reason,
                        "connected engines reported no kv_events_config at handshake; \
                         leaving KV-event relay disabled"
                    );
                    shared.disable_kv_relay();
                } else {
                    warn!(
                        endpoint = %boot_endpoint,
                        ranks = client.engine_count(),
                        "connected engines reported no kv_events_config at handshake; \
                         falling back to port-offsetting kv_events_endpoint on a \
                         single host"
                    );
                    if let Some(relay) = KvEventRelay::for_publisher(
                        boot_endpoint,
                        Some(boot_replay_endpoint),
                        boot_topic,
                        u32::try_from(client.engine_count()).unwrap_or(1),
                    ) {
                        shared.install_kv_relay(relay);
                    } else {
                        shared.disable_kv_relay();
                    }
                }
            } else if shared.kv_relay().is_none() {
                shared.disable_kv_relay();
            }
        }
    }
}

pub(crate) trait LoadSource: Send + Sync {
    /// `None` while nothing is known (the engine is not up yet); `sample` and `load_only` are the
    /// relay's to set.
    fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad>;

    /// Called only for a batch read live off a publisher socket, never for a replayed batch, a
    /// snapshot chunk or a `load_only` batch.
    fn note_engine_progress(&self) {}
}

pub(crate) trait RankLoads: Send + Sync {
    /// Status and record come from a single lookup so a snapshot arriving between two reads cannot
    /// certify an earlier placeholder; `None` while the engine is not connected or past the
    /// connected ranks.
    fn rank_load_with_status(&self, dp_rank: Option<i32>) -> Option<(common::EngineLoad, bool)>;

    #[cfg(test)]
    fn rank_load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        self.rank_load_with_status(dp_rank)
            .map(|(record, _)| record)
    }

    fn engine_link(&self) -> &EngineLink;

    fn rank_count(&self) -> usize;

    /// Bitmask of managed global DP ranks (`0 <= r < 64`), or `None` when none
    /// or any rank exceeds 63.
    fn rank_mask(&self) -> Option<u64> {
        match self
            .engine_link()
            .client
            .get()
            .map(ZmqEngineClient::engines)
        {
            Some(engines) if !engines.is_empty() => engine_rank_mask(engines),
            _ => smg_grpc_client::engine_load::dp_rank_mask(self.rank_count()),
        }
    }
}

/// Leaves `waiting_uncached_tokens` to `queued`, the queued token-work each wire puts on its
/// entry's `num_waiting_uncached_tokens`.
pub(crate) fn record_with_queue<L>(load: &L, queued: i32) -> common::EngineLoad
where
    common::EngineLoad: for<'a> From<&'a L>,
{
    let mut record = common::EngineLoad::from(load);
    record.waiting_uncached_tokens = Some(u32::try_from(queued).unwrap_or(0));
    record
}

/// The relay's load source over a servicer state, held weakly (the relay
/// outlives the state's last strong holder by nothing it should keep): the
/// state's [`RankLoads::rank_load`] with the engine link's output silence,
/// step reporting and prefill backlog on the record, the same way on every
/// wire.
pub(crate) struct LoadFromState<S>(pub(crate) Weak<S>);

impl<S: RankLoads> LoadSource for LoadFromState<S> {
    fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        let state = self.0.upgrade()?;
        let (mut record, reported) = state.rank_load_with_status(dp_rank)?;
        let engine = state.engine_link();
        record.engine_silence_ms = engine.output_silence_ms();
        record.engine_reports_steps = engine.reports_steps();
        record.prefill_pending_tokens = engine.prefill_pending_tokens();
        let count = state.rank_count();
        record.dp_rank_count = if reported {
            u32::try_from(count).ok()
        } else {
            // 0 marks a zero-filled placeholder for an unreported rank so the
            // gateway never certifies it as verified active KV.
            Some(0)
        };
        record.dp_rank_mask = state.rank_mask();
        Some(record)
    }

    fn note_engine_progress(&self) {
        if let Some(state) = self.0.upgrade() {
            state.engine_link().note_engine_progress();
        }
    }
}

pub(crate) struct RankClock {
    last_record: Option<common::EngineLoad>,
    last_sent_at: Option<tokio::time::Instant>,
    idle_heartbeats: u32,
}

impl RankClock {
    pub(crate) const fn new() -> Self {
        Self {
            last_record: None,
            last_sent_at: None,
            idle_heartbeats: 0,
        }
    }

    pub(crate) fn due(
        &mut self,
        record: &common::EngineLoad,
        now: tokio::time::Instant,
        heartbeat_interval: Duration,
        heartbeat_backoff: Duration,
    ) -> bool {
        let changed = self
            .last_record
            .as_ref()
            .is_none_or(|last| load_changed(last, record));
        let due_after = self.heartbeat_after(heartbeat_interval, heartbeat_backoff);
        let silent_for = self
            .last_sent_at
            .map_or(Duration::MAX, |at| now.saturating_duration_since(at));
        if !changed && silent_for < due_after {
            return false;
        }
        self.idle_heartbeats = if changed {
            0
        } else {
            self.idle_heartbeats.saturating_add(1)
        };
        true
    }

    fn heartbeat_after(
        &self,
        heartbeat_interval: Duration,
        heartbeat_backoff: Duration,
    ) -> Duration {
        if self.idle_heartbeats >= 2 {
            heartbeat_backoff
        } else {
            heartbeat_interval
        }
    }

    pub(crate) fn heartbeat_at(
        &self,
        heartbeat_interval: Duration,
        heartbeat_backoff: Duration,
    ) -> Option<tokio::time::Instant> {
        let after = self.heartbeat_after(heartbeat_interval, heartbeat_backoff);
        self.last_sent_at.map(|at| at + after)
    }

    pub(crate) fn sent(&mut self, record: &common::EngineLoad, now: tokio::time::Instant) {
        self.last_record = Some(record.clone());
        self.last_sent_at = Some(now);
    }

    pub(crate) fn published(&mut self, now: tokio::time::Instant) {
        self.last_sent_at = Some(now);
        self.idle_heartbeats = 0;
    }
}

pub(crate) fn load_changed(last: &common::EngineLoad, current: &common::EngineLoad) -> bool {
    let prefill_changed = match (last.prefill_throughput, current.prefill_throughput) {
        (Some(last), Some(current)) => throughput_changed(last, current),
        (None, None) => false,
        _ => true,
    };
    prefill_changed
        || last.estimated_running_prefill_tokens != current.estimated_running_prefill_tokens
        || last.estimated_prefill_token_rate != current.estimated_prefill_token_rate
        || last.running_requests != current.running_requests
        || last.waiting_requests != current.waiting_requests
        || last.waiting_uncached_tokens != current.waiting_uncached_tokens
        || last.num_resident_tokens != current.num_resident_tokens
        || last.max_running_requests != current.max_running_requests
        || (last.token_usage - current.token_usage).abs() > 0.005
        || (last.active_token_usage.unwrap_or(last.token_usage)
            - current.active_token_usage.unwrap_or(current.token_usage))
        .abs()
            > 0.005
        || throughput_changed(last.gen_throughput, current.gen_throughput)
        // A growing engine silence goes out once a second, so a subscriber's
        // wedge bound is met within a second of the engine crossing it.
        || last.engine_silence_ms.map(|ms| ms / 1000) != current.engine_silence_ms.map(|ms| ms / 1000)
        || last.engine_reports_steps != current.engine_reports_steps
        || last.prefill_pending_tokens != current.prefill_pending_tokens
        || last.dp_rank_count != current.dp_rank_count
        || last.dp_rank_mask != current.dp_rank_mask
}

/// Ignore rate noise while publishing meaningful absolute or relative movement.
fn throughput_changed(last: f64, current: f64) -> bool {
    let delta = (last - current).abs();
    delta > 50.0 || delta > 0.05 * last.max(current)
}

fn starts_at_boot(value: Option<&str>) -> bool {
    !value.is_some_and(|value| value.trim().eq_ignore_ascii_case("lazy"))
}

pub(crate) fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) if !value.trim().is_empty() => match value.trim().parse::<usize>() {
            Ok(parsed) => parsed,
            Err(_) => {
                warn!(%value, "{name} is not a number; using {default}");
                default
            }
        },
        _ => default,
    }
}

/// Under data parallelism rank `dp_rank` publishes on `base_port + dp_rank` (tcp only; ipc/inproc
/// get no port arithmetic).
pub(crate) fn endpoint_for_rank(endpoint: &str, dp_rank: u32) -> String {
    let resolved = match endpoint.strip_prefix("tcp://") {
        Some(authority) => match split_tcp_host_port(authority) {
            Some(("*", port)) => format!("tcp://127.0.0.1:{port}"),
            Some((host, port)) => match host.parse::<std::net::IpAddr>() {
                Ok(std::net::IpAddr::V4(ip)) if ip.is_unspecified() => {
                    format!("tcp://127.0.0.1:{port}")
                }
                Ok(std::net::IpAddr::V6(ip)) if ip.is_unspecified() => {
                    format!("tcp://[::1]:{port}")
                }
                _ => endpoint.to_string(),
            },
            None => endpoint.to_string(),
        },
        None => endpoint
            .replace('*', "127.0.0.1")
            .replace("0.0.0.0", "127.0.0.1")
            .replace("[::]", "[::1]"),
    };
    if dp_rank == 0 || !resolved.starts_with("tcp://") {
        return resolved;
    }
    let Some((host, port)) = resolved.rsplit_once(':') else {
        return resolved;
    };
    if port.is_empty() || !port.bytes().all(|byte| byte.is_ascii_digit()) {
        return resolved;
    }
    match port.parse::<u64>() {
        Ok(port) => format!("{host}:{}", port.saturating_add(u64::from(dp_rank))),
        Err(_) => resolved,
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RelayCounts {
    pub relayed: u64,
    pub undecodable_batches: u64,
    pub served_from_history: u64,
    pub served_snapshots: u64,
    pub snapshots_built: u64,
    pub snapshots_abandoned: u64,
    pub snapshots_failed: u64,
    pub out_of_range: u64,
    pub publisher_gaps: u64,
    pub gap_batches_recovered: u64,
    pub gap_batches_lost: u64,
    pub unknown_before_start: u64,
    pub primed_batches: u64,
    pub publisher_restarts: u64,
    pub subscribers_lagged: u64,
    pub live_duplicates: u64,
}

struct RankRecord {
    history: History,
    cursor: Option<u64>,
    /// The first sequence relayed in this incarnation: the relay holds
    /// nothing from before it, which is how a relay that started (or
    /// restarted) after the publisher tells a resume from before its time.
    started_at: Option<u64>,
    /// Sequences of this incarnation before the record that even the
    /// engine's replay no longer had: what a snapshot cannot cover, as
    /// counted; [`Self::unknown_before`] is what a snapshot reports.
    unknown_before: u64,
    /// Whether a relayed batch of this incarnation carried the engine's
    /// `AllBlocksCleared`: nothing from before it is live, so the sequences
    /// before the record no longer matter to a snapshot.
    cleared: bool,
    /// What a replay relayed past the last live batch: the publisher's live
    /// copies of those sequences may still be queued on the socket (the
    /// start replay pages on to the engine's newest batch while the socket
    /// is not read), and are duplicates, not a restart.
    replayed_ahead: Option<ReplayedAhead>,
}

/// The sequences a replay relayed past the last live batch of a rank, each
/// with the digest of its payload, in sequence order: a live batch is the
/// copy of one only when its payload is that sequence's, byte for byte (by
/// length and hash), so a publisher that restarted (even between two
/// replay pages) is not taken for its own echo. The payload carries the
/// publisher's timestamp, so a new incarnation's batch under an old
/// sequence differs even when its events match; a payload that does not
/// decode is told apart by its bytes as well.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ReplayedAhead {
    digests: Vec<(u64, PayloadDigest)>,
    /// The last of those sequences whose live copy was read: the engine's
    /// progress once, for each copy that moves it on.
    copied_through: Option<u64>,
}

impl ReplayedAhead {
    /// Whether `seq` was replayed with `payload`: `None` when it was not
    /// replayed at all.
    fn matches(&self, seq: u64, payload: &[u8]) -> Option<bool> {
        self.digests
            .binary_search_by_key(&seq, |(sequence, _)| *sequence)
            .ok()
            .map(|at| self.digests[at].1 == PayloadDigest::of(payload))
    }

    /// The live copy of the replayed `seq` was read: whether it is the first
    /// copy past the ones read before (a repeat of a copy is not).
    fn copy_read(&mut self, seq: u64) -> bool {
        let replayed = self
            .digests
            .binary_search_by_key(&seq, |(sequence, _)| *sequence)
            .is_ok();
        if !replayed || self.copied_through.is_some_and(|through| seq <= through) {
            return false;
        }
        self.copied_through = Some(seq);
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PayloadDigest {
    len: usize,
    hash: u64,
}

impl PayloadDigest {
    fn of(payload: &[u8]) -> Self {
        let mut hasher = std::hash::DefaultHasher::new();
        std::hash::Hasher::write(&mut hasher, payload);
        Self {
            len: payload.len(),
            hash: std::hash::Hasher::finish(&hasher),
        }
    }
}

struct Shared {
    /// Per source, in [`RelayConfig::sources`] order.
    ranks: Vec<RankRecord>,
    state: LiveState,
    /// Counts the publishers' restarts; a rank's sequences compare within one.
    generation: u64,
    counts: RelayCounts,
    wire: Vec<WireCounts>,
    /// A publisher task reserves its batch's run here and numbers the events off the lock.
    event_id: u64,
    failed: Option<String>,
    subscribed: usize,
    snapshot_build: Weak<SnapshotBuild>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Admission {
    Accept,
    Duplicate,
    Gap { from: u64, to: u64 },
    Restart { reason: RestartReason, last: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestartReason {
    SequenceRegression,
    /// SGLang's first batch after a start.
    StartupClear,
    /// The counter is back at 0 or 1 after a cursor above them (the mock
    /// engine's publisher restart, a vLLM process restart).
    CounterRestarted,
    /// The sequence the cursor stands on, which a replay relayed, came live
    /// with another payload than the replay's: a publisher that restarted
    /// and counted up to it again.
    ReplayedPayloadChanged,
}

impl RestartReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SequenceRegression => "sequence_regression",
            Self::StartupClear => "startup_clear",
            Self::CounterRestarted => "counter_restarted",
            Self::ReplayedPayloadChanged => "replayed_payload_changed",
        }
    }
}

impl RankRecord {
    fn new(history_batches: usize, history_bytes: usize) -> Self {
        Self {
            history: History::new(history_batches, history_bytes),
            cursor: None,
            started_at: None,
            unknown_before: 0,
            cleared: false,
            replayed_ahead: None,
        }
    }

    /// Publisher sequences before the record that a snapshot cannot cover:
    /// what even the engine's replay did not give, until the engine clears
    /// its cache.
    fn unknown_before(&self) -> u64 {
        if self.cleared {
            0
        } else {
            self.unknown_before
        }
    }

    fn admit(&self, seq: u64, startup_clear: bool) -> Admission {
        let Some(last) = self.cursor else {
            return Admission::Accept;
        };
        if seq == last + 1 {
            return Admission::Accept;
        }
        if seq > last + 1 {
            return Admission::Gap {
                from: last + 1,
                to: seq - 1,
            };
        }
        let restart = |reason| Admission::Restart { reason, last };
        if seq <= 1 && last >= 2 {
            return restart(RestartReason::CounterRestarted);
        }
        if seq < last {
            return restart(RestartReason::SequenceRegression);
        }
        if startup_clear {
            return restart(RestartReason::StartupClear);
        }
        Admission::Duplicate
    }

    /// [`Self::admit`] for a batch read live off the socket with `payload`:
    /// a sequence a replay already relayed past the last live batch, with
    /// the payload that sequence was replayed with, is the live copy of it,
    /// a duplicate, even where the sequence alone reads as a restart (a
    /// regression, a startup clear, the counter back at 0 or 1). Any other
    /// payload is a publisher that restarted since, the cursor's own sequence
    /// included, which the sequence alone reads as a duplicate.
    fn admit_live(&self, seq: u64, startup_clear: bool, payload: &[u8]) -> Admission {
        let admission = self.admit(seq, startup_clear);
        let Some(ahead) = self.replayed_ahead.as_ref() else {
            return admission;
        };
        match admission {
            Admission::Restart { .. } if ahead.matches(seq, payload) == Some(true) => {
                Admission::Duplicate
            }
            // A duplicate is the cursor's own sequence.
            Admission::Duplicate if ahead.matches(seq, payload) == Some(false) => {
                Admission::Restart {
                    reason: RestartReason::ReplayedPayloadChanged,
                    last: seq,
                }
            }
            _ => admission,
        }
    }

    /// A live batch under `seq` was a duplicate: whether it is the live copy
    /// of a batch a replay relayed, read for the first time, which is the
    /// engine's progress as a live batch is.
    fn live_copy_read(&mut self, seq: u64) -> bool {
        self.replayed_ahead
            .as_mut()
            .is_some_and(|ahead| ahead.copy_read(seq))
    }
}

impl Shared {
    fn restart_rank(&mut self, index: usize, dp_rank: Option<i32>) -> u64 {
        self.generation += 1;
        let record = &mut self.ranks[index];
        record.history.clear();
        record.cursor = None;
        record.started_at = None;
        record.unknown_before = 0;
        record.cleared = false;
        record.replayed_ahead = None;
        self.state.clear_rank(dp_rank);
        self.counts.publisher_restarts += 1;
        self.generation
    }

    /// Every source's normalizer counters summed.
    fn wire_counts(&self) -> WireCounts {
        self.wire
            .iter()
            .fold(WireCounts::default(), |mut total, counts| {
                total.add(counts);
                total
            })
    }

    fn relayed_anything(&self) -> bool {
        self.ranks.iter().any(|record| record.cursor.is_some())
    }

    fn complete_from_start(&self) -> bool {
        self.relayed_anything()
            && self
                .ranks
                .iter()
                .all(|record| record.history.is_empty() || record.history.complete_from_start())
    }

    fn window(&self) -> usize {
        self.ranks.iter().map(|record| record.history.len()).sum()
    }

    fn holes(&self) -> usize {
        self.ranks.iter().map(|record| record.history.holes()).sum()
    }

    fn bytes(&self) -> usize {
        self.ranks.iter().map(|record| record.history.bytes()).sum()
    }

    fn unknown_before(&self) -> u64 {
        self.ranks.iter().map(RankRecord::unknown_before).sum()
    }

    fn oldest(&self) -> Option<u64> {
        self.ranks
            .iter()
            .filter_map(|record| record.history.oldest())
            .min()
    }
}

/// The relay's lock. A `parking_lot` mutex, so a snapshot copy can hand it
/// over fairly between its steps ([`MutexGuard::unlock_fair`]).
fn lock(shared: &parking_lot::Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared.lock()
}

#[derive(Clone)]
enum Live {
    Batch(Arc<LiveBatch>),
    Restart { generation: u64 },
    Failed(String),
}

fn relay_down(endpoint: &str, error: &str) -> Status {
    Status::failed_precondition(format!(
        "SubscribeKvEvents: the relay for {endpoint} is down: {error}"
    ))
}

/// The receiver count is exact because the send reads it under the lock in which subscribe adds a
/// receiver; a receiver that lags or drops leaves its claim unmade.
struct LiveBatch {
    rank: Option<i32>,
    sequence: u64,
    slot: Mutex<Slot>,
}

struct Slot {
    unclaimed: usize,
    batch: Option<common::KvEventBatch>,
}

impl LiveBatch {
    fn new(batch: common::KvEventBatch, receivers: usize) -> Self {
        Self {
            rank: batch.dp_rank,
            sequence: batch.sequence_number,
            slot: Mutex::new(Slot {
                unclaimed: receivers,
                batch: Some(batch),
            }),
        }
    }

    fn claim(&self) -> Option<common::KvEventBatch> {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        slot.unclaimed = slot.unclaimed.saturating_sub(1);
        if slot.unclaimed == 0 {
            slot.batch.take()
        } else {
            slot.batch.clone()
        }
    }

    /// A receiver that does not want the batch still claims, so the last receiver that wants it
    /// finds the slot its own.
    fn pass(&self) {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        slot.unclaimed = slot.unclaimed.saturating_sub(1);
    }
}

pub struct KvEventRelay {
    config: Arc<RelayConfig>,
    shared: Arc<parking_lot::Mutex<Shared>>,
    live: broadcast::Sender<Live>,
    tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    prime_requests: Vec<Arc<Notify>>,
    load_source: Arc<OnceLock<Arc<dyn LoadSource>>>,
}

impl Drop for KvEventRelay {
    fn drop(&mut self) {
        for task in self
            .tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
        {
            task.abort();
        }
        let counts = self.counts();
        let shared = lock(&self.shared);
        info!(
            endpoint = %self.config.label(),
            ranks = self.config.sources.len(),
            ?counts,
            wire = ?shared.wire_counts(),
            window = shared.window(),
            holes = shared.holes(),
            bytes = shared.bytes(),
            live_blocks = shared.state.blocks(),
            live_entries = shared.state.entries(),
            state = ?shared.state.counts(),
            "KV event relay closed"
        );
    }
}

impl KvEventRelay {
    /// A config without any source is a caller bug.
    pub fn new(config: RelayConfig) -> Arc<Self> {
        assert!(
            !config.sources.is_empty(),
            "a KV event relay needs at least one rank source"
        );
        let (live, _) = broadcast::channel(live_channel_capacity());
        let ranks = config
            .sources
            .iter()
            .map(|_| RankRecord::new(config.history_batches, config.history_bytes))
            .collect();
        let prime_requests = config
            .sources
            .iter()
            .map(|_| Arc::new(Notify::new()))
            .collect();
        Arc::new(Self {
            shared: Arc::new(parking_lot::Mutex::new(Shared {
                ranks,
                state: LiveState::new(),
                generation: 0,
                counts: RelayCounts::default(),
                wire: vec![WireCounts::default(); config.sources.len()],
                event_id: 0,
                failed: None,
                subscribed: 0,
                snapshot_build: Weak::new(),
            })),
            config: Arc::new(config),
            live,
            tasks: Mutex::new(Vec::new()),
            prime_requests,
            load_source: Arc::new(OnceLock::new()),
        })
    }

    pub(crate) fn set_load_source(&self, source: Arc<dyn LoadSource>) {
        let _ = self.load_source.set(source);
    }

    pub(crate) fn for_publisher(
        kv_events_endpoint: &str,
        replay_endpoint: Option<&str>,
        topic: &str,
        ranks: u32,
    ) -> Option<Arc<Self>> {
        (!kv_events_endpoint.is_empty()).then(|| {
            Self::new(RelayConfig::for_publisher(
                kv_events_endpoint,
                replay_endpoint,
                topic,
                ranks,
            ))
        })
    }

    #[cfg(test)]
    pub(crate) fn sources(&self) -> &[RankSource] {
        &self.config.sources
    }

    pub fn counts(&self) -> RelayCounts {
        lock(&self.shared).counts.clone()
    }

    #[cfg(test)]
    pub(crate) fn wire_counts(&self) -> WireCounts {
        lock(&self.shared).wire_counts()
    }

    #[cfg(test)]
    pub(crate) fn live_ranks(&self) -> usize {
        lock(&self.shared).state.ranks()
    }

    #[cfg(test)]
    fn preload(&self, batches: impl IntoIterator<Item = common::KvEventBatch>) {
        let mut shared = lock(&self.shared);
        for batch in batches {
            let sequence = batch.sequence_number;
            let index = self
                .config
                .sources
                .iter()
                .position(|source| Some(source.rank) == batch.dp_rank)
                .unwrap_or(0);
            let record = &mut shared.ranks[index];
            record.history.push(sequence, EncodedBatch::new(&batch));
            if record.started_at.is_none() {
                record.started_at = Some(sequence);
            }
            record.cursor = Some(sequence);
            if clears_rank(&batch) {
                record.cleared = true;
            }
            shared.state.apply(&batch);
            shared.counts.relayed += 1;
        }
    }

    pub(crate) fn start_at_boot(&self) {
        if starts_at_boot(std::env::var(RELAY_START_ENV).ok().as_deref()) {
            self.start();
        } else {
            info!(
                endpoint = %self.config.label(),
                "{RELAY_START_ENV}=lazy: the KV event relay subscribes at the first SubscribeKvEvents"
            );
        }
    }

    /// The lifecycle owner holds its planned warm-up until this is true, so the warm-up's batches
    /// start the history instead of being published to nobody.
    pub fn subscribed(&self) -> bool {
        let started = self
            .tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .any(|task| !task.is_finished());
        if !started {
            return true;
        }
        let shared = lock(&self.shared);
        shared.failed.is_some() || shared.subscribed == self.config.sources.len()
    }

    pub fn start(&self) {
        let mut tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
        if tasks.iter().any(|task| !task.is_finished()) || lock(&self.shared).failed.is_some() {
            return;
        }
        tasks.clear();
        for (index, prime_request) in self.prime_requests.iter().enumerate() {
            let config = Arc::clone(&self.config);
            let shared = Arc::clone(&self.shared);
            let live = self.live.clone();
            let prime_request = Arc::clone(prime_request);
            let load_source = Arc::clone(&self.load_source);
            #[expect(
                clippy::disallowed_methods,
                reason = "the publisher subscription outlives any one RPC; aborted when the relay drops"
            )]
            let handle = tokio::spawn(run(config, index, shared, live, prime_request, load_source));
            tasks.push(handle);
        }
    }

    pub fn subscribe(
        &self,
        request: common::SubscribeKvEventsRequest,
    ) -> Result<BoxStream<common::KvEventBatch>, Status> {
        self.start();
        let cursor = request.start_sequence_number;
        let records_before_first_batch = request.load_records_before_first_batch;
        let label = self.config.label();
        // Declared before the lock's guard, so dropped after it.
        let mut rejected_build = None;
        let (rx, generation, serve) = {
            let mut shared = lock(&self.shared);
            if let Some(error) = &shared.failed {
                return Err(relay_down(label, error));
            }
            // Subscribed under the lock that relays: no batch lands between the history read below
            // and the live stream, and every later batch counts this receiver.
            let rx = self.live.subscribe();
            let generation = shared.generation;
            let serve = if cursor == 0 {
                if shared.complete_from_start() {
                    shared.counts.served_from_history += 1;
                    Serve::History {
                        batches: shared
                            .ranks
                            .iter()
                            .flat_map(|record| record.history.all())
                            .collect(),
                        last_sent: BTreeMap::new(),
                    }
                } else if shared.relayed_anything() {
                    shared.counts.served_snapshots += 1;
                    match self.join_snapshot(&shared, &mut rejected_build) {
                        Some((build, replay)) => Serve::Snapshot {
                            build,
                            replay,
                            copy: None,
                        },
                        None => {
                            let cuts: BTreeMap<Option<i32>, RankCut> = self
                                .config
                                .sources
                                .iter()
                                .zip(&shared.ranks)
                                .filter_map(|(source, record)| {
                                    let through = record.cursor?;
                                    Some((
                                        Some(source.rank),
                                        RankCut {
                                            through,
                                            unknown_before: record.unknown_before(),
                                        },
                                    ))
                                })
                                .collect();
                            // Only the cut here: the copy runs in steps on the blocking pool.
                            let copy = shared.state.begin_snapshot();
                            shared.counts.snapshots_built += 1;
                            let (done, built) = watch::channel(None);
                            let build = Arc::new(SnapshotBuild {
                                cuts,
                                generation: shared.generation,
                                timestamp: unix_seconds(),
                                built,
                            });
                            shared.snapshot_build = Arc::downgrade(&build);
                            let pending = PendingCopy {
                                shared: Arc::clone(&self.shared),
                                copy: Some(copy),
                                build: Arc::downgrade(&build),
                                done,
                                endpoint: label.to_string(),
                                oldest: shared.oldest(),
                                holes: shared.holes(),
                                unknown_before: shared.unknown_before(),
                            };
                            Serve::Snapshot {
                                build,
                                replay: Vec::new(),
                                copy: Some(pending),
                            }
                        }
                    }
                } else {
                    // Nothing relayed yet: a publisher may have spoken before the subscription
                    // reached it and after the start replay answered; ask its replay once more.
                    for (source, prime_request) in
                        self.config.sources.iter().zip(&self.prime_requests)
                    {
                        if source.replay_endpoint.is_some() {
                            prime_request.notify_one();
                        }
                    }
                    Serve::Live
                }
            } else if self.config.sources.len() > 1 {
                // One cursor names one rank's sequence; the other ranks' are the gateway's alone,
                // and nothing below them may be resent on a fresh stream.
                shared.counts.out_of_range += 1;
                let message = format!(
                    "SubscribeKvEvents: the relay for {label} follows {} ranks and a cursor \
                     names one rank's sequence; resubscribe from zero for every rank's window \
                     or a state snapshot",
                    self.config.sources.len()
                );
                info!(counts = ?shared.counts, "{message}");
                return Err(Status::out_of_range(message));
            } else {
                let Some((source, record)) = self.config.sources.first().zip(shared.ranks.first())
                else {
                    return Err(Status::internal(
                        "SubscribeKvEvents: the relay has no publisher to resume from",
                    ));
                };
                match record.history.after(cursor) {
                    Ok(batches) => {
                        let last_sent = BTreeMap::from([(Some(source.rank), cursor)]);
                        shared.counts.served_from_history += 1;
                        Serve::History { batches, last_sent }
                    }
                    Err(window) => {
                        let started_at = record.started_at;
                        shared.counts.out_of_range += 1;
                        let endpoint = label;
                        let message = match window {
                            Window::Empty => format!(
                                "SubscribeKvEvents: the relay for {endpoint} holds no history \
                                 yet (it started after the publisher); resubscribe from zero"
                            ),
                            Window::Behind { oldest } => match started_at {
                                Some(started) if cursor + 1 < started => format!(
                                    "SubscribeKvEvents: the relay for {endpoint} started at \
                                     sequence {started} and holds nothing before it; resubscribe \
                                     from zero"
                                ),
                                _ => format!(
                                    "SubscribeKvEvents: the relay for {endpoint} keeps history \
                                     from sequence {oldest}, after cursor {cursor}; resubscribe \
                                     from zero for a state snapshot"
                                ),
                            },
                            Window::Ahead { newest } => format!(
                                "SubscribeKvEvents: cursor {cursor} is beyond the publisher's \
                                 last sequence {newest} at {endpoint}: the publisher restarted; \
                                 resubscribe from zero"
                            ),
                        };
                        info!(
                            counts = ?shared.counts,
                            window = shared.window(),
                            holes = shared.holes(),
                            "{message}"
                        );
                        return Err(Status::out_of_range(message));
                    }
                }
            };
            (rx, generation, serve)
        };
        let (replay, sent, snapshot) = match serve {
            Serve::History { batches, last_sent } => {
                if !batches.is_empty() {
                    debug!(
                        endpoint = %label,
                        cursor,
                        batches = batches.len(),
                        "SubscribeKvEvents: serving from history"
                    );
                }
                (batches, last_sent, SnapshotPhase::None)
            }
            Serve::Snapshot {
                build,
                replay,
                copy,
            } => {
                info!(
                    endpoint = %label,
                    through = ?build.cuts.values().map(|cut| cut.through).collect::<Vec<_>>(),
                    joined = copy.is_none(),
                    replayed = replay.len(),
                    "SubscribeKvEvents: a window no longer starts at its publisher's first \
                     batch; serving a state snapshot"
                );
                if let Some(copy) = copy {
                    // Off the runtime's workers, in short holds of the lock.
                    drop(tokio::task::spawn_blocking(move || copy.run()));
                }
                (replay, BTreeMap::new(), SnapshotPhase::Building(build))
            }
            Serve::Live => (Vec::new(), BTreeMap::new(), SnapshotPhase::None),
        };
        let subscriber = Subscriber {
            snapshot,
            replay: replay.into(),
            rx,
            generation,
            sent,
            ranks: self
                .config
                .sources
                .iter()
                .map(|source| source.rank)
                .collect(),
            shared: Arc::clone(&self.shared),
            endpoint: label.to_string(),
            done: false,
            source: self.load_source.get().cloned(),
            records_before_first_batch,
            load_tick: self.config.load_tick,
            heartbeat_interval: self.config.heartbeat_interval,
            heartbeat_backoff: self.config.heartbeat_backoff,
            clocks: self
                .config
                .sources
                .iter()
                .map(|_| RankClock::new())
                .collect(),
            next_tick: tokio::time::Instant::now() + self.config.load_tick,
            due: VecDeque::new(),
            sample: 0,
            last_telemetry_at: BTreeMap::new(),
        };
        Ok(Box::pin(stream::unfold(
            subscriber,
            |mut subscriber| async move { subscriber.next().await.map(|item| (item, subscriber)) },
        )))
    }

    /// The build in flight or served, and what each rank relayed since its
    /// cut; `None` when it cannot be joined: none, failed, cut before a
    /// restart, a window that no longer reaches back to its cut, or a rank
    /// whose unknown count settled otherwise since (a start replay that was
    /// still relaying at the cut).
    /// A build it refuses goes to `rejected`, to be dropped after the lock:
    /// it may be the last reference to a whole snapshot.
    fn join_snapshot(
        &self,
        shared: &Shared,
        rejected: &mut Option<Arc<SnapshotBuild>>,
    ) -> Option<(Arc<SnapshotBuild>, Vec<EncodedBatch>)> {
        let build = shared.snapshot_build.upgrade()?;
        match self.since_cut(shared, &build) {
            Some(replay) => Some((build, replay)),
            None => {
                *rejected = Some(build);
                None
            }
        }
    }

    fn since_cut(&self, shared: &Shared, build: &SnapshotBuild) -> Option<Vec<EncodedBatch>> {
        let failed = match &*build.built.borrow() {
            Some(built) => built.is_err(),
            // A build whose sender is gone without an outcome stopped.
            None => build.built.has_changed().is_err(),
        };
        if failed || build.generation != shared.generation {
            return None;
        }
        let mut replay = Vec::new();
        for (source, record) in self.config.sources.iter().zip(&shared.ranks) {
            let since = match build.cuts.get(&Some(source.rank)) {
                Some(cut) if cut.unknown_before != record.unknown_before() => return None,
                Some(cut) => record.history.after(cut.through).ok()?,
                None if record.history.is_empty() => Vec::new(),
                None if record.history.complete_from_start() => record.history.all(),
                None => return None,
            };
            replay.extend(since);
        }
        Some(replay)
    }
}

struct SnapshotBuild {
    cuts: BTreeMap<Option<i32>, RankCut>,
    generation: u64,
    timestamp: f64,
    /// The sender dropped without an outcome is a build that stopped.
    built: watch::Receiver<Option<Built>>,
}

type Built = Result<Arc<SnapshotChunks>, String>;

struct PendingCopy {
    shared: Arc<parking_lot::Mutex<Shared>>,
    copy: Option<SnapshotCopy>,
    build: Weak<SnapshotBuild>,
    done: watch::Sender<Option<Built>>,
    endpoint: String,
    oldest: Option<u64>,
    holes: usize,
    unknown_before: u64,
}

impl Drop for PendingCopy {
    fn drop(&mut self) {
        if let Some(copy) = self.copy.take() {
            // Dropped after the lock is released.
            let retired = lock(&self.shared).state.abandon_snapshot(&copy);
            drop(retired);
        }
    }
}

impl PendingCopy {
    fn run(mut self) {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.build())) {
            Ok(Some(chunks)) => {
                let _ = self.done.send(Some(Ok(Arc::new(chunks))));
            }
            Ok(None) => {}
            Err(panic) => {
                let reason = panic
                    .downcast_ref::<&str>()
                    .map(|reason| (*reason).to_string())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "a panic without a message".to_string());
                {
                    let mut shared = lock(&self.shared);
                    shared.counts.snapshots_failed += 1;
                    // Under the lock joins are decided under: no subscriber
                    // joins the failed build after this.
                    let _ = self.done.send(Some(Err(reason.clone())));
                }
                warn!(
                    endpoint = %self.endpoint,
                    reason,
                    "SubscribeKvEvents: the state snapshot build panicked; its subscribers end \
                     with INTERNAL"
                );
            }
        }
    }

    fn build(&mut self) -> Option<SnapshotChunks> {
        #[cfg(test)]
        if let Some(reason) = SNAPSHOT_BUILD_PANIC_FOR_TEST.with(std::cell::Cell::get) {
            panic!("{reason}");
        }
        let started = Instant::now();
        let (mut steps, mut longest_hold) = (0u64, Duration::ZERO);
        loop {
            let copy = self.copy.as_mut()?;
            let mut shared = lock(&self.shared);
            if self.build.strong_count() == 0 {
                let retired = shared.state.abandon_snapshot(copy);
                shared.counts.snapshots_abandoned += 1;
                drop(shared);
                drop(retired);
                self.copy = None;
                info!(
                    endpoint = %self.endpoint,
                    steps,
                    "SubscribeKvEvents: every subscriber waiting for the state snapshot left; \
                     its copy is dropped"
                );
                return None;
            }
            let hold = Instant::now();
            let (complete, retired) = shared.state.copy_snapshot(copy, SNAPSHOT_COPY_STEP);
            longest_hold = longest_hold.max(hold.elapsed());
            // A waiting publisher task or subscribe call takes the lock
            // before the next step; what the step retired is dropped after.
            MutexGuard::unlock_fair(shared);
            drop(retired);
            steps += 1;
            if complete {
                break;
            }
        }
        let snapshot = self.copy.take()?.finish();
        let collected = started.elapsed();
        #[cfg(test)]
        if let Some(copied) = SNAPSHOT_COPIED_FOR_TEST.with(std::cell::RefCell::take) {
            copied();
        }
        let Some(build) = self.build.upgrade() else {
            lock(&self.shared).counts.snapshots_abandoned += 1;
            info!(
                endpoint = %self.endpoint,
                steps,
                "SubscribeKvEvents: every subscriber waiting for the state snapshot left as its \
                 copy completed; it is dropped"
            );
            return None;
        };
        let (blocks, entries, ranks) = (snapshot.blocks, snapshot.entries(), snapshot.ranks.len());
        let chunks = SnapshotChunks::new(snapshot, &build.cuts, build.timestamp);
        info!(
            endpoint = %self.endpoint,
            through = ?build.cuts.values().map(|cut| cut.through).collect::<Vec<_>>(),
            blocks,
            entries,
            ranks,
            chunks = chunks.chunk_count(),
            collected_us = u64::try_from(collected.as_micros()).unwrap_or(u64::MAX),
            longest_hold_us = u64::try_from(longest_hold.as_micros()).unwrap_or(u64::MAX),
            steps,
            built_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            oldest = self.oldest,
            holes = self.holes,
            unknown_before = self.unknown_before,
            "SubscribeKvEvents: state snapshot built"
        );
        Some(chunks)
    }
}

enum Serve {
    History {
        batches: Vec<EncodedBatch>,
        last_sent: BTreeMap<Option<i32>, u64>,
    },
    Snapshot {
        build: Arc<SnapshotBuild>,
        replay: Vec<EncodedBatch>,
        copy: Option<PendingCopy>,
    },
    Live,
}

enum SnapshotPhase {
    None,
    Building(Arc<SnapshotBuild>),
    Serving {
        _build: Arc<SnapshotBuild>,
        chunks: Arc<SnapshotChunks>,
        next: u32,
    },
}

pub(crate) fn unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

type Item = Result<common::KvEventBatch, Status>;

struct Subscriber {
    snapshot: SnapshotPhase,
    replay: VecDeque<EncodedBatch>,
    rx: broadcast::Receiver<Live>,
    /// A lag refill refuses to bridge across a restart even if a new incarnation filled `history`
    /// past `sent`.
    generation: u64,
    sent: BTreeMap<Option<i32>, u64>,
    ranks: Vec<i32>,
    shared: Arc<parking_lot::Mutex<Shared>>,
    endpoint: String,
    done: bool,
    source: Option<Arc<dyn LoadSource>>,
    records_before_first_batch: bool,
    load_tick: Duration,
    heartbeat_interval: Duration,
    heartbeat_backoff: Duration,
    /// A rank's `load_only` batch repeats the rank's last sequence in `sent`.
    clocks: Vec<RankClock>,
    /// A deadline that stands across batches, so a rank that publishes faster than the tick cannot
    /// keep the other ranks' records waiting.
    next_tick: tokio::time::Instant,
    due: VecDeque<common::KvEventBatch>,
    sample: u64,
    last_telemetry_at: BTreeMap<Option<i32>, tokio::time::Instant>,
}

enum Waited {
    Live(Result<Live, broadcast::error::RecvError>),
    Tick,
}

enum RefillRefused {
    Failed(String),
    Restarted(u64),
    Behind,
}

impl Subscriber {
    fn restarted(&mut self, generation: u64) -> Result<common::KvEventBatch, Status> {
        self.done = true;
        Err(Status::data_loss(format!(
            "SubscribeKvEvents: a publisher in relay {} restarted (incarnation \
             {generation}); resubscribe from zero",
            self.endpoint
        )))
    }

    fn stamped(&mut self, mut batch: common::KvEventBatch) -> common::KvEventBatch {
        let now = tokio::time::Instant::now();
        let rank = batch.dp_rank;
        batch.load = self
            .current(rank)
            .map(|record| self.record(rank, record, false, now));
        let index = self.ranks.iter().position(|&known| Some(known) == rank);
        if let Some(clock) = index.and_then(|index| self.clocks.get_mut(index)) {
            clock.published(now);
            if let Some(record) = &batch.load {
                clock.sent(record, now);
            }
        }
        batch
    }

    fn current(&self, rank: Option<i32>) -> Option<common::EngineLoad> {
        self.source.as_ref()?.load(rank)
    }

    fn record(
        &mut self,
        rank: Option<i32>,
        mut record: common::EngineLoad,
        load_only: bool,
        now: tokio::time::Instant,
    ) -> common::EngineLoad {
        self.sample += 1;
        record.sample = self.sample;
        record.load_only = load_only;
        // Full telemetry also goes once per heartbeat interval during continuous event streams so
        // capacity and fixed counts never starve under sustained load.
        let send_telemetry = load_only
            || self
                .last_telemetry_at
                .get(&rank)
                .is_none_or(|&at| now.saturating_duration_since(at) >= self.heartbeat_interval);
        if send_telemetry {
            self.last_telemetry_at.insert(rank, now);
        } else {
            smg_grpc_client::engine_load::core_only(&mut record);
        }
        record
    }

    fn queue_due_records(&mut self) {
        let now = tokio::time::Instant::now();
        for index in 0..self.clocks.len() {
            let Some(&rank) = self.ranks.get(index) else {
                continue;
            };
            // A gateway that predates `load_records_before_first_batch` would take the rank's first
            // batch for a duplicate of a heartbeat numbered 0, so without it the rank waits.
            let sequence_number = match self.sent.get(&Some(rank)).copied() {
                Some(sequence) => sequence,
                None if self.records_before_first_batch => 0,
                None => continue,
            };
            let Some(current) = self.current(Some(rank)) else {
                continue;
            };
            let (interval, backoff) = (self.heartbeat_interval, self.heartbeat_backoff);
            let due = self
                .clocks
                .get_mut(index)
                .is_some_and(|clock| clock.due(&current, now, interval, backoff));
            if !due {
                continue;
            }
            // The record read for the change check is the one sent: one build per rank and tick.
            let record = self.record(Some(rank), current, true, now);
            if let Some(clock) = self.clocks.get_mut(index) {
                clock.sent(&record, now);
            }
            self.due.push_back(common::KvEventBatch {
                sequence_number,
                timestamp: unix_seconds(),
                events: Vec::new(),
                dp_rank: Some(rank),
                snapshot: None,
                load: Some(record),
            });
        }
    }

    async fn next(&mut self) -> Option<Item> {
        if self.done {
            return None;
        }
        loop {
            if let Some(batch) = self.due.pop_front() {
                return Some(Ok(batch));
            }
            match &mut self.snapshot {
                SnapshotPhase::Building(build) => {
                    let build = Arc::clone(build);
                    let mut built = build.built.clone();
                    let outcome = match built.wait_for(Option::is_some).await {
                        Ok(outcome) => outcome.clone(),
                        Err(_) => None,
                    };
                    let chunks = match outcome {
                        Some(Ok(chunks)) => chunks,
                        failed => {
                            let reason = failed
                                .and_then(Result::err)
                                .unwrap_or_else(|| "its build stopped".to_string());
                            self.done = true;
                            return Some(Err(Status::internal(format!(
                                "SubscribeKvEvents: the snapshot of {} could not be built: \
                                 {reason}",
                                self.endpoint
                            ))));
                        }
                    };
                    debug!(
                        endpoint = %self.endpoint,
                        chunks = chunks.chunk_count(),
                        blocks = chunks.blocks(),
                        "SubscribeKvEvents: snapshot ordered"
                    );
                    self.sent
                        .extend(build.cuts.iter().map(|(rank, cut)| (*rank, cut.through)));
                    self.snapshot = SnapshotPhase::Serving {
                        _build: build,
                        chunks,
                        next: 0,
                    };
                    continue;
                }
                SnapshotPhase::Serving { chunks, next, .. } => {
                    if let Some(chunk) = chunks.chunk(*next) {
                        *next += 1;
                        return Some(Ok(self.stamped(chunk)));
                    }
                    self.snapshot = SnapshotPhase::None;
                }
                SnapshotPhase::None => {}
            }
            if let Some(encoded) = self.replay.pop_front() {
                let Some(batch) = encoded.decode() else {
                    continue;
                };
                self.sent.insert(batch.dp_rank, batch.sequence_number);
                return Some(Ok(self.stamped(batch)));
            }
            let waited = if self.source.is_some() {
                let next_tick = self.next_tick;
                tokio::select! {
                    received = self.rx.recv() => Waited::Live(received),
                    () = tokio::time::sleep_until(next_tick) => Waited::Tick,
                }
            } else {
                Waited::Live(self.rx.recv().await)
            };
            let received = match waited {
                Waited::Tick => {
                    // The next tick a whole period from this one, whatever
                    // batches arrive meanwhile.
                    self.next_tick = tokio::time::Instant::now() + self.load_tick;
                    self.queue_due_records();
                    continue;
                }
                Waited::Live(received) => received,
            };
            match received {
                Ok(Live::Batch(live)) => {
                    if self
                        .sent
                        .get(&live.rank)
                        .is_some_and(|&last| live.sequence <= last)
                    {
                        live.pass();
                        continue;
                    }
                    let Some(batch) = live.claim() else {
                        error!(
                            rank = ?live.rank,
                            sequence = live.sequence,
                            "a relayed KV event batch was claimed by more streams than it was sent to; this stream goes on without it"
                        );
                        continue;
                    };
                    self.sent.insert(live.rank, live.sequence);
                    return Some(Ok(self.stamped(batch)));
                }
                Ok(Live::Restart { generation }) if generation <= self.generation => continue,
                Ok(Live::Restart { generation }) => return Some(self.restarted(generation)),
                Ok(Live::Failed(error)) => {
                    self.done = true;
                    return Some(Err(relay_down(&self.endpoint, &error)));
                }
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    // A rank this stream sent nothing of yet is owed its whole window, which only a
                    // window from the publisher's start can be.
                    let refill: Result<Vec<EncodedBatch>, RefillRefused> = (|| {
                        let mut shared = lock(&self.shared);
                        if let Some(error) = &shared.failed {
                            return Err(RefillRefused::Failed(error.clone()));
                        }
                        shared.counts.subscribers_lagged += 1;
                        if shared.generation != self.generation {
                            return Err(RefillRefused::Restarted(shared.generation));
                        }
                        let mut batches = Vec::new();
                        for (rank, record) in self.ranks.iter().zip(&shared.ranks) {
                            let owed = match self.sent.get(&Some(*rank)) {
                                Some(&last) => record.history.after(last),
                                None if record.history.is_empty() => Ok(Vec::new()),
                                None if record.history.complete_from_start() => {
                                    Ok(record.history.all())
                                }
                                None => Err(Window::Empty),
                            };
                            match owed {
                                Ok(owed) => batches.extend(owed),
                                Err(_) => return Err(RefillRefused::Behind),
                            }
                        }
                        Ok(batches)
                    })();
                    match refill {
                        Ok(batches) => {
                            debug!(
                                endpoint = %self.endpoint,
                                skipped,
                                refilled = batches.len(),
                                "SubscribeKvEvents: subscriber fell behind; refilled from history"
                            );
                            self.replay = batches.into();
                        }
                        Err(RefillRefused::Failed(error)) => {
                            self.done = true;
                            return Some(Err(relay_down(&self.endpoint, &error)));
                        }
                        Err(RefillRefused::Restarted(generation)) => {
                            return Some(self.restarted(generation));
                        }
                        Err(RefillRefused::Behind) => {
                            self.done = true;
                            return Some(Err(Status::data_loss(format!(
                                "SubscribeKvEvents: subscriber of {} fell {skipped} batches \
                                 behind and the history no longer reaches back; resubscribe \
                                 from zero",
                                self.endpoint
                            ))));
                        }
                    }
                }
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    }
}

enum Decoded {
    Batch(WireBatch),
    Undecodable,
}

fn decode(payload: &[u8], sequence: u64) -> Decoded {
    match rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(payload) {
        Ok(batch) => Decoded::Batch(batch.0),
        Err(error) => {
            warn!(%error, sequence, "Failed to decode KV event batch; relaying it empty");
            Decoded::Undecodable
        }
    }
}

async fn run(
    config: Arc<RelayConfig>,
    index: usize,
    shared: Arc<parking_lot::Mutex<Shared>>,
    live: broadcast::Sender<Live>,
    prime_request: Arc<Notify>,
    load_source: Arc<OnceLock<Arc<dyn LoadSource>>>,
) {
    let source = &config.sources[index];
    let topic = source.topic.as_deref().unwrap_or(&config.topic);
    let mut socket = match connect(&source.endpoint, topic).await {
        Ok(socket) => {
            lock(&shared).subscribed += 1;
            socket
        }
        Err(status) => {
            let error = status.message().to_string();
            let mut shared = lock(&shared);
            shared.failed = Some(error.clone());
            let _ = live.send(Live::Failed(error));
            return;
        }
    };
    let mut relay = Relaying {
        config: &config,
        source,
        index,
        shared: &shared,
        live: &live,
        normalizer: Normalizer::from_env(),
        progress: &load_source,
    };
    if index == 0 {
        if let Some(check) = relay.normalizer.hash_check() {
            info!(
                endpoint = %source.endpoint,
                check = check.as_str(),
                "KV event engine-hash check on; its tally is in the relay's summary and closing lines"
            );
        }
    }
    // The publisher may have been counting before the subscription reached it: take what its replay
    // holds before the first live batch, and keep asking until the engine answers.
    let mut primed = source.replay_endpoint.is_none();
    let mut next_prime = tokio::time::Instant::now();
    loop {
        let received = tokio::select! {
            received = socket.recv() => received,
            () = tokio::time::sleep_until(next_prime), if !primed => {
                primed = relay.prime_from_replay().await;
                next_prime = tokio::time::Instant::now() + PRIME_RETRY;
                continue;
            }
            () = prime_request.notified(), if source.replay_endpoint.is_some() => {
                if lock(&shared).ranks[index].cursor.is_none() {
                    primed = false;
                    next_prime = tokio::time::Instant::now();
                }
                continue;
            }
        };
        let message = match received {
            Ok(message) => message,
            Err(error) => {
                warn!(
                    endpoint = %source.endpoint,
                    rank = source.rank,
                    %error,
                    "KV event receive failed; retrying"
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let Some((sequence, payload)) = split_frames(&message) else {
            continue;
        };
        let decoded = decode(payload, sequence);
        let startup_clear = matches!(
            &decoded,
            Decoded::Batch(batch)
                if batch
                    .events
                    .iter()
                    .find(|event| !is_residency_agent_event(event) && !is_owned_clear(event))
                    .is_some_and(is_unowned_clear)
        );
        let (first, mut admission) = {
            let shared = lock(&shared);
            let record = &shared.ranks[index];
            (
                record.cursor.is_none(),
                record.admit_live(sequence, startup_clear, payload),
            )
        };
        if first && admission == Admission::Accept && joined_late(sequence, startup_clear) {
            relay.recover_start(sequence).await;
            // The replay may have given this sequence too.
            admission = lock(&shared).ranks[index].admit_live(sequence, startup_clear, payload);
        }
        // A batch that moves the cursor (or restarts the rank) settles the
        // start; a duplicate, an error or a malformed message does not.
        if matches!(
            admission,
            Admission::Accept | Admission::Gap { .. } | Admission::Restart { .. }
        ) {
            primed = true;
        }
        if let Admission::Gap { from, to } = admission {
            relay.recover_gap(from..=to).await;
            // The replay may have run past the live sequence.
            admission = lock(&shared).ranks[index].admit_live(sequence, startup_clear, payload);
        }
        match admission {
            Admission::Accept => relay.relay_live(sequence, decoded),
            Admission::Duplicate => {
                let copy = {
                    let mut shared = lock(&shared);
                    shared.counts.live_duplicates += 1;
                    shared.ranks[index].live_copy_read(sequence)
                };
                if copy {
                    relay.note_progress();
                }
            }
            Admission::Gap { .. } => {}
            Admission::Restart { reason, last } => {
                let (generation, counts) = {
                    let mut shared = lock(&shared);
                    let generation = shared.restart_rank(index, Some(source.rank));
                    (generation, shared.counts.clone())
                };
                warn!(
                    endpoint = %source.endpoint,
                    rank = source.rank,
                    sequence,
                    last,
                    generation,
                    reason = reason.as_str(),
                    ?counts,
                    "KV event publisher restarted; live subscribers end with DATA_LOSS"
                );
                let _ = live.send(Live::Restart { generation });
                relay.normalizer = Normalizer::from_env();
                // The SUB re-joins a restarted publisher a moment late too.
                if joined_late(sequence, startup_clear) {
                    relay.recover_start(sequence).await;
                    if lock(&shared).ranks[index].admit_live(sequence, startup_clear, payload)
                        != Admission::Accept
                    {
                        continue;
                    }
                }
                relay.relay_live(sequence, decoded);
            }
        }
    }
}

fn clears_rank(batch: &common::KvEventBatch) -> bool {
    batch
        .events
        .iter()
        .any(|event| matches!(event.data, Some(common::kv_cache_event::Data::Cleared(_))))
}

/// The publishers count from 0 (vLLM, SGLang) or 1 (the mock engine), and a batch carrying the
/// engine's startup clear needs nothing before it.
fn joined_late(sequence: u64, startup_clear: bool) -> bool {
    sequence > 1 && !startup_clear
}

struct Filled {
    recovered: u64,
    lost: u64,
    unknown_before: u64,
}

struct Relaying<'a> {
    config: &'a RelayConfig,
    source: &'a RankSource,
    index: usize,
    shared: &'a parking_lot::Mutex<Shared>,
    live: &'a broadcast::Sender<Live>,
    normalizer: Normalizer,
    progress: &'a OnceLock<Arc<dyn LoadSource>>,
}

impl Relaying<'_> {
    /// The load source is told of progress first, so the load record the batch carries already
    /// counts from it; replayed batches are history, not progress.
    fn relay_live(&mut self, sequence: u64, decoded: Decoded) {
        self.note_progress();
        self.relay_from(sequence, decoded, None);
    }

    fn note_progress(&self) {
        if let Some(source) = self.progress.get() {
            source.note_engine_progress();
        }
    }

    fn relay(&mut self, sequence: u64, payload: &[u8]) {
        let decoded = decode(payload, sequence);
        self.relay_from(sequence, decoded, Some(PayloadDigest::of(payload)));
    }

    /// The socket's rank wins over the payload's, as in the Python relay: it is what the gateway
    /// keys its cursors by.
    fn relay_from(&mut self, sequence: u64, decoded: Decoded, replayed: Option<PayloadDigest>) {
        let (batch, undecodable) = match decoded {
            Decoded::Batch(mut batch) => {
                batch.dp_rank = Some(self.source.rank);
                // The batch's run of event ids, reserved under the lock;
                // the normalization runs off it.
                let mut event_id = {
                    let mut shared = lock(self.shared);
                    let first = shared.event_id;
                    shared.event_id += batch.events.len() as u64;
                    first
                };
                (
                    self.normalizer
                        .normalize_batch(batch, sequence, &mut event_id),
                    false,
                )
            }
            Decoded::Undecodable => (
                common::KvEventBatch {
                    sequence_number: sequence,
                    dp_rank: Some(self.source.rank),
                    ..common::KvEventBatch::default()
                },
                true,
            ),
        };
        // Encoded off the lock, so the hold is only the push, the state's apply and the send.
        let encoded = EncodedBatch::new(&batch);
        {
            let mut shared = lock(self.shared);
            let record = &mut shared.ranks[self.index];
            record.history.push(sequence, encoded);
            if record.started_at.is_none() {
                record.started_at = Some(sequence);
            }
            record.cursor = Some(sequence);
            match replayed {
                None => record.replayed_ahead = None,
                Some(digest) => record
                    .replayed_ahead
                    .get_or_insert_with(ReplayedAhead::default)
                    .digests
                    .push((sequence, digest)),
            }
            if clears_rank(&batch) {
                // The engine's cache is empty: nothing the batches before
                // the record stored is live, so the snapshots cover the
                // rank whole from here on (a flag, not a reset of the count:
                // the replay paths settle the count after relaying what the
                // replay gave, a clear among those batches included).
                record.cleared = true;
            }
            shared.state.apply(&batch);
            shared.counts.relayed += 1;
            if undecodable {
                shared.counts.undecodable_batches += 1;
            }
            shared.wire[self.index] = self.normalizer.counts().clone();
            if shared.counts.relayed.is_multiple_of(SUMMARY_EVERY_BATCHES) {
                info!(
                    endpoint = %self.config.label(),
                    counts = ?shared.counts,
                    wire = ?shared.wire_counts(),
                    live_blocks = shared.state.blocks(),
                    live_entries = shared.state.entries(),
                    "KV event relay summary"
                );
            }
            // Sent under the lock in which subscribers join, so the receivers counted here are the
            // ones this batch reaches and the last to claim takes it uncopied.
            let receivers = self.live.receiver_count();
            if receivers > 0 {
                let _ = self
                    .live
                    .send(Live::Batch(Arc::new(LiveBatch::new(batch, receivers))));
            }
        }
    }

    async fn recover_gap(&mut self, gap: RangeInclusive<u64>) {
        let (from, to) = (*gap.start(), *gap.end());
        lock(self.shared).counts.publisher_gaps += 1;
        let filled = self.fill(gap, false).await;
        let counts = lock(self.shared).counts.clone();
        warn!(
            endpoint = %self.source.endpoint,
            rank = self.source.rank,
            from,
            to,
            recovered = filled.recovered,
            lost = filled.lost,
            ?counts,
            "KV event publisher skipped sequences"
        );
    }

    /// The publisher was already past `first_seen` when the relay's
    /// subscription reached it (ZMQ delivers nothing from before a join):
    /// ask its replay for everything before, and record what even the replay
    /// no longer had as unknown before the record's start.
    async fn recover_start(&mut self, first_seen: u64) {
        let filled = self.fill(0..=first_seen - 1, true).await;
        let counts = {
            let mut shared = lock(self.shared);
            shared.ranks[self.index].unknown_before = filled.unknown_before;
            shared.counts.unknown_before_start += filled.unknown_before;
            shared.counts.clone()
        };
        if filled.unknown_before == 0 {
            info!(
                endpoint = %self.source.endpoint,
                rank = self.source.rank,
                first_seen,
                recovered = filled.recovered,
                ?counts,
                "KV event relay joined a publisher already counting; its replay covered the \
                 batches before"
            );
        } else {
            warn!(
                endpoint = %self.source.endpoint,
                rank = self.source.rank,
                first_seen,
                recovered = filled.recovered,
                unknown_before = filled.unknown_before,
                ?counts,
                "KV event relay joined a publisher already counting and its replay does not \
                 reach back to the start; the history and the snapshots start late"
            );
        }
    }

    /// Before any live batch of an incarnation: everything the engine's
    /// replay still holds, so a publisher that counted before the
    /// subscription reached it is known even if it never publishes again.
    /// `true` once the replay answered (batches, or an empty buffer: the
    /// engine is up and has nothing yet), `false` when it could not be
    /// reached or did not finish, to be asked again. Pages cut short after
    /// the first (a page that failed or went silent, the page or time
    /// budget spent, or a page that starts past where the one before
    /// stopped, the engine's buffer having rolled between them) still settle
    /// the start: a later page may come from a restarted engine, so the rest
    /// is not asked from where the pages stopped but filled as the gap before
    /// the next live batch. A roll is not marked lost at once: the live
    /// socket may still hold what it skipped, queued while the pages ran.
    /// The page that showed the roll is dropped too and asked again by that
    /// gap's fill, so what the buffer evicts in between becomes holes, as
    /// after a single cut-short replay.
    ///
    /// The trade-off: until that live batch comes, the record ends where
    /// the pages stopped. An engine that goes idle right after a start
    /// replay cut short publishes nothing that would expose the tail, so
    /// nothing marks it missing: a replay that reached back to the
    /// publisher's first batch leaves a window that reads as whole from it,
    /// and a subscriber from zero is served that prefix from the history
    /// without the tail; one that did not leaves holes before its start, and
    /// the subscriber's snapshot marks those as unknown, but not the tail.
    /// The engine's next batch fills the
    /// tail as a gap (live subscribers get it in order). A restart in that
    /// time is read as usual.
    async fn prime_from_replay(&mut self) -> bool {
        let Some(endpoint) = self.source.replay_endpoint.clone() else {
            return true;
        };
        let mut replay = Replay::new_overlapping(
            &endpoint,
            0,
            None,
            self.config.replay_timeout,
            self.config.replay_idle,
        );
        let mut first = None;
        let mut unknown_before = 0;
        let (mut expected, mut taken, mut last) = (0u64, 0u64, 0u64);
        let mut prev_tail: Option<(u64, PayloadDigest)> = None;
        let mut rolled = false;
        let mut anchor_confirmed = true;
        'pages: loop {
            let page = match replay.next_page().await {
                Ok(Some(page)) => page,
                Ok(None) => break,
                Err(error) => {
                    debug!(endpoint = %self.source.endpoint, %error, "KV event replay not answering yet");
                    return false;
                }
            };
            if let Some((prev_seq, prev_digest)) = prev_tail {
                if page.is_empty() {
                    anchor_confirmed = false;
                    continue;
                }
                match page.iter().find(|(seq, _)| *seq == prev_seq) {
                    Some((_, anchor_payload))
                        if PayloadDigest::of(anchor_payload) == prev_digest => {}
                    Some(_) => {
                        let (generation, counts) = {
                            let mut shared = lock(self.shared);
                            let generation =
                                shared.restart_rank(self.index, Some(self.source.rank));
                            (generation, shared.counts.clone())
                        };
                        warn!(
                            endpoint = %self.source.endpoint,
                            rank = self.source.rank,
                            sequence = prev_seq,
                            generation,
                            ?counts,
                            "KV event publisher restarted between start replay pages; dropping \
                             stale prefix"
                        );
                        let _ = self.live.send(Live::Restart { generation });
                        self.normalizer = Normalizer::from_env();
                        return false;
                    }
                    None => {
                        if let Some(&(sequence, _)) = page.iter().find(|(seq, _)| *seq > prev_seq) {
                            warn!(
                                endpoint = %self.source.endpoint,
                                rank = self.source.rank,
                                expected,
                                sequence,
                                "KV event replay buffer rolled between start replay pages; the \
                                 start replay ends before the roll, and the next live batch fills \
                                 the rest"
                            );
                            rolled = true;
                        } else {
                            anchor_confirmed = false;
                        }
                        break 'pages;
                    }
                }
            }
            if first.is_none() {
                let Some(&(head, _)) = page.first() else {
                    continue;
                };
                // The publishers count from 0 (vLLM, SGLang) or 1 (the mock engine).
                unknown_before = if head <= 1 { 0 } else { head };
                {
                    let mut shared = lock(self.shared);
                    if shared.ranks[self.index].cursor.is_some() {
                        // A live batch got in first and settled the start.
                        return true;
                    }
                    // Before the first batch is visible: a snapshot taken
                    // between pages must not read the history as whole.
                    shared.ranks[self.index].unknown_before = unknown_before;
                }
                if unknown_before > 0 {
                    self.lose(0, head - 1);
                }
                first = Some(head);
                expected = head;
            }
            for (sequence, payload) in page {
                if sequence < expected {
                    continue;
                }
                if expected < sequence {
                    // The engine's buffer rolled between pages; the live socket may still hold the
                    // skipped sequences, which under a cursor moved past them would read as a
                    // restart, so the start replay ends here.
                    warn!(
                        endpoint = %self.source.endpoint,
                        rank = self.source.rank,
                        expected,
                        sequence,
                        "KV event replay buffer rolled between start replay pages; the start \
                         replay ends before the roll, and the next live batch fills the rest"
                    );
                    rolled = true;
                    break 'pages;
                }
                self.relay(sequence, &payload);
                taken += 1;
                last = sequence;
                prev_tail = Some((sequence, PayloadDigest::of(&payload)));
                expected = sequence + 1;
            }
        }
        let Some(first) = first else {
            if lock(self.shared).ranks[self.index].cursor.is_some() {
                return true;
            }
            if replay.complete() {
                info!(
                    endpoint = %self.source.endpoint,
                    rank = self.source.rank,
                    "KV event relay asked the publisher's replay at start; it holds nothing yet"
                );
            }
            return replay.complete();
        };
        // A replay ended at a roll may still have closed on the end marker:
        // what it skipped is not taken, so the start is not complete.
        let complete = replay.complete() && !rolled && anchor_confirmed;
        let counts = {
            let mut shared = lock(self.shared);
            shared.ranks[self.index].unknown_before = unknown_before;
            shared.counts.unknown_before_start += unknown_before;
            shared.counts.primed_batches += taken;
            shared.counts.clone()
        };
        if unknown_before == 0 {
            info!(
                endpoint = %self.source.endpoint,
                rank = self.source.rank,
                first,
                last,
                batches = taken,
                complete,
                ?counts,
                "KV event relay primed from the publisher's replay at start"
            );
        } else {
            warn!(
                endpoint = %self.source.endpoint,
                rank = self.source.rank,
                first,
                last,
                batches = taken,
                complete,
                unknown_before,
                ?counts,
                "KV event relay primed from the publisher's replay at start; the replay no \
                 longer reaches back to the publisher's first batch"
            );
        }
        true
    }

    /// Fill `gap` from the engine's replay socket: what it gives back up to
    /// the gap's end is relayed under its sequence (what lies past it is the
    /// live socket's), what it does not becomes holes. At the
    /// incarnation's start (`at_start`, the gap from 0), what the replay no
    /// longer reaches is recorded as the rank's `unknown_before` before any
    /// batch or hole of the gap is visible, so a snapshot taken between pages
    /// never reads the history as whole.
    async fn fill(&mut self, gap: RangeInclusive<u64>, at_start: bool) -> Filled {
        let (from, to) = (*gap.start(), *gap.end());
        let mut expected = from;
        let mut filled = Filled {
            recovered: 0,
            lost: 0,
            unknown_before: 0,
        };
        let mut first_known = None;
        if let Some(endpoint) = self.source.replay_endpoint.clone() {
            let mut replay = Replay::new(
                &endpoint,
                from,
                Some(to),
                self.config.replay_timeout,
                self.config.replay_idle,
            );
            loop {
                let page = match replay.next_page().await {
                    Ok(Some(page)) => page,
                    Ok(None) => break,
                    Err(error) => {
                        warn!(
                            endpoint = %self.source.endpoint,
                            rank = self.source.rank,
                            %error,
                            "KV event replay failed; the gap stays"
                        );
                        break;
                    }
                };
                for (sequence, payload) in page {
                    if sequence < expected {
                        continue;
                    }
                    if first_known.is_none() {
                        first_known = Some(sequence);
                        if at_start {
                            lock(self.shared).ranks[self.index].unknown_before = sequence - from;
                        }
                    }
                    if expected < sequence {
                        filled.lost += sequence - expected;
                        self.lose(expected, sequence - 1);
                    }
                    self.relay(sequence, &payload);
                    filled.recovered += 1;
                    expected = sequence + 1;
                }
            }
        }
        filled.unknown_before = first_known.map_or(to + 1 - from, |first| first - from);
        if at_start && first_known.is_none() {
            lock(self.shared).ranks[self.index].unknown_before = filled.unknown_before;
        }
        if expected <= to {
            filled.lost += to + 1 - expected;
            self.lose(expected, to);
        }
        lock(self.shared).counts.gap_batches_recovered += filled.recovered;
        filled
    }

    /// `from..=to` passed without batches: holes in the rank's window.
    fn lose(&mut self, from: u64, to: u64) {
        let mut shared = lock(self.shared);
        let record = &mut shared.ranks[self.index];
        record.history.push_lost_range(from, to);
        record.cursor = Some(to);
        shared.counts.gap_batches_lost += to + 1 - from;
    }
}

/// vLLM before v0.33 sends its whole replay buffer in one burst under ZMQ's default send high-water
/// mark of 1,000, and a ROUTER silently drops the rest, so the replay is asked a page at a time.
struct Replay<'a> {
    endpoint: &'a str,
    from: u64,
    until: Option<u64>,
    timeout: Duration,
    idle: Duration,
    deadline: Instant,
    next: u64,
    overlap: bool,
    pages: usize,
    received: usize,
    done: bool,
    complete: bool,
}

impl<'a> Replay<'a> {
    fn new(
        endpoint: &'a str,
        from: u64,
        until: Option<u64>,
        timeout: Duration,
        idle: Duration,
    ) -> Self {
        Self::with_overlap(endpoint, from, until, timeout, idle, false)
    }

    /// Each later page starts at the previous page's last sequence so the overlapping anchor digest
    /// can be checked against the same publisher incarnation.
    fn new_overlapping(
        endpoint: &'a str,
        from: u64,
        until: Option<u64>,
        timeout: Duration,
        idle: Duration,
    ) -> Self {
        Self::with_overlap(endpoint, from, until, timeout, idle, true)
    }

    fn with_overlap(
        endpoint: &'a str,
        from: u64,
        until: Option<u64>,
        timeout: Duration,
        idle: Duration,
        overlap: bool,
    ) -> Self {
        Self {
            endpoint,
            from,
            until,
            timeout,
            idle,
            deadline: Instant::now() + timeout * REPLAY_BUDGET_TIMEOUTS,
            next: from,
            overlap,
            pages: 0,
            received: 0,
            done: false,
            complete: false,
        }
    }

    async fn next_page(&mut self) -> Result<Option<Vec<(u64, Vec<u8>)>>, String> {
        if self.done {
            return Ok(None);
        }
        if self.pages == MAX_REPLAY_PAGES {
            self.stop("page bound");
            return Ok(None);
        }
        if Instant::now() >= self.deadline {
            self.stop("time budget");
            return Ok(None);
        }
        self.pages += 1;
        let requested = self.next;
        let (batches, end) = match replay_page(
            self.endpoint,
            requested,
            self.until,
            self.deadline,
            self.timeout,
            self.idle,
        )
        .await
        {
            Ok(answer) => answer,
            Err(error) if self.pages > 1 => {
                self.stop_on_error("page failure", &error);
                return Ok(None);
            }
            Err(error) => {
                self.done = true;
                return Err(error);
            }
        };
        let brought = batches.len();
        let advanced = batches.last().is_some_and(|&(last, _)| {
            if self.overlap && self.pages > 1 {
                last > requested
            } else {
                true
            }
        });
        if let Some(&(last, _)) = batches.last() {
            self.next = if self.overlap { last } else { last + 1 };
        }
        self.received += brought;
        if end == PageEnd::Marker && brought < ENGINE_REPLAY_SEND_MARK {
            self.done = true;
            self.complete = true;
            if self.pages > 1 {
                debug!(
                    endpoint = self.endpoint,
                    from = self.from,
                    pages = self.pages,
                    received = self.received,
                    "KV event replay paged"
                );
            }
        } else if end == PageEnd::Until {
            // The range is the replay's to the end, or the buffer already
            // rolled past it: either way the engine answered.
            self.done = true;
        } else if brought == 0 {
            self.stop("silence");
        } else if !advanced {
            self.stop("no progress");
        }
        Ok(Some(batches))
    }

    fn complete(&self) -> bool {
        self.complete
    }

    fn stop(&mut self, reason: &'static str) {
        self.done = true;
        warn!(
            endpoint = self.endpoint,
            from = self.from,
            pages = self.pages,
            received = self.received,
            stop = reason,
            "KV event replay ended early"
        );
    }

    fn stop_on_error(&mut self, reason: &'static str, error: &str) {
        self.done = true;
        warn!(
            endpoint = self.endpoint,
            from = self.from,
            next = self.next,
            pages = self.pages,
            received = self.received,
            stop = reason,
            %error,
            "KV event replay ended early"
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageEnd {
    Marker,
    /// A later batch past the range's end is a mid-burst skip (`Open`).
    Until,
    Open,
}

/// A fresh DEALER per page so a page's stragglers never mix into the next; a later batch that skips
/// ahead is the high-water mark dropping mid-burst and ends the page.
async fn replay_page(
    endpoint: &str,
    from: u64,
    until: Option<u64>,
    deadline: Instant,
    timeout: Duration,
    idle: Duration,
) -> Result<(Vec<(u64, Vec<u8>)>, PageEnd), String> {
    let left = || deadline.saturating_duration_since(Instant::now());
    let mut dealer = DealerSocket::new();
    match tokio::time::timeout(timeout.min(left()), dealer.connect(endpoint)).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => return Err(format!("could not connect to replay {endpoint}: {error}")),
        Err(_) => return Err(format!("could not connect to replay {endpoint} in time")),
    }
    let mut request = ZmqMessage::from(Vec::new());
    request.push_back(from.to_be_bytes().to_vec().into());
    match tokio::time::timeout(left(), dealer.send(request)).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            return Err(format!(
                "could not send the replay request to {endpoint}: {error}"
            ))
        }
        Err(_) => {
            return Err(format!(
                "could not send the replay request to {endpoint} in time"
            ))
        }
    }
    let mut batches: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut expected = from;
    loop {
        let wait = if batches.is_empty() { timeout } else { idle }.min(left());
        if wait.is_zero() {
            return Ok((batches, PageEnd::Open));
        }
        let reply = match tokio::time::timeout(wait, dealer.recv()).await {
            Ok(Ok(reply)) => reply,
            Ok(Err(error)) => return Err(format!("replay from {endpoint} failed: {error}")),
            Err(_) => return Ok((batches, PageEnd::Open)),
        };
        let (sequence, payload) = match reply.len() {
            3 => (reply.get(1), reply.get(2)),
            4 => (reply.get(2), reply.get(3)),
            frames => {
                return Err(format!(
                    "malformed replay reply from {endpoint}: {frames} frames"
                ))
            }
        };
        let (Some(sequence), Some(payload)) = (sequence, payload) else {
            return Err(format!("malformed replay reply from {endpoint}"));
        };
        if sequence.as_ref() == &END_SEQUENCE[..] {
            return Ok((batches, PageEnd::Marker));
        }
        if sequence.len() != 8 {
            return Err(format!("malformed replay sequence from {endpoint}"));
        }
        let sequence = low64_big_endian(sequence.as_ref());
        if sequence < expected {
            continue;
        }
        if sequence > expected && !batches.is_empty() {
            // Dropped mid-burst (past the range's end too): the next page asks from `expected`.
            return Ok((batches, PageEnd::Open));
        }
        if until.is_some_and(|until| sequence > until) {
            // The buffer rolled past the rest of the range, and what lies past it is the live
            // socket's.
            return Ok((batches, PageEnd::Until));
        }
        batches.push((sequence, payload.to_vec()));
        expected = sequence + 1;
        if until.is_some_and(|until| sequence >= until) {
            return Ok((batches, PageEnd::Until));
        }
    }
}

async fn port_answers(endpoint: &Endpoint) -> bool {
    match endpoint {
        Endpoint::Tcp(host, port) => {
            let connect = tokio::net::TcpStream::connect((host.to_string(), *port));
            tokio::time::timeout(DIAL_INTERVAL, connect)
                .await
                .is_ok_and(|connected| connected.is_ok())
        }
        #[cfg(unix)]
        Endpoint::Ipc(Some(path)) => engine_zmq_adapter::knock_ipc_socket(path).await.is_ok(),
        // Nothing to knock on (the enum is non-exhaustive): the ZMQ connect
        // below says what is wrong.
        _ => true,
    }
}

/// The subscription is recorded first and sent on connect (and on the crate's reconnects), as
/// libzmq does.
async fn connect(endpoint: &str, topic: &str) -> Result<SubSocket, Status> {
    let started = Instant::now();
    let failed = |step: &str, error: ZmqError| {
        Status::failed_precondition(format!("SubscribeKvEvents: {step} {endpoint}: {error}"))
    };
    let parsed: Endpoint = endpoint
        .parse()
        .map_err(|error| failed("could not dial", ZmqError::Endpoint(error)))?;
    let mut knocks: u64 = 0;
    let mut handshakes_timed_out: u64 = 0;
    loop {
        while !port_answers(&parsed).await {
            knocks += 1;
            if knocks.is_multiple_of(KNOCKS_PER_LOG) {
                debug!(
                    %endpoint,
                    knocks,
                    waited_secs = started.elapsed().as_secs(),
                    "SubscribeKvEvents: the publisher's port is not bound yet; still dialling"
                );
            }
            tokio::time::sleep(DIAL_INTERVAL).await;
        }
        let mut options = SocketOptions::default();
        options.connect_timeout(HANDSHAKE_TIMEOUT);
        let mut socket = SubSocket::with_options(options);
        socket
            .subscribe(topic)
            .await
            .map_err(|error| failed("could not subscribe to", error))?;
        match socket.connect(endpoint).await {
            Ok(()) => {
                info!(
                    %endpoint,
                    knocks,
                    handshakes_timed_out,
                    dialled_secs = started.elapsed().as_secs_f64(),
                    "SubscribeKvEvents: connected to ZMQ endpoint"
                );
                return Ok(socket);
            }
            Err(ZmqError::ConnectTimeout(budget)) => {
                handshakes_timed_out += 1;
                warn!(
                    %endpoint,
                    ?budget,
                    handshakes_timed_out,
                    "SubscribeKvEvents: the publisher's port answered but the ZMQ handshake did \
                     not complete in time; dialling again"
                );
            }
            Err(error) => return Err(failed("could not connect to", error)),
        }
    }
}

fn split_frames(message: &ZmqMessage) -> Option<(u64, &[u8])> {
    if message.len() < 3 {
        return None;
    }
    let sequence = message.get(1)?;
    let payload = message.get(2)?;
    Some((low64_big_endian(sequence), payload.as_ref()))
}

#[cfg(test)]
#[path = "../tests/unit/kv_events/golden.rs"]
pub(crate) mod golden;

#[cfg(test)]
#[path = "../tests/unit/kv_events/tests.rs"]
mod tests;
