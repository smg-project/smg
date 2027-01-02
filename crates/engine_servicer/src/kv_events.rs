//! `SubscribeKvEvents`: an engine's ZMQ KV-cache event publishers, one per data-parallel rank,
//! relayed into gRPC streams through one [`KvEventRelay`] per engine. Each rank keeps its own
//! publisher sequence numbers, which the gateway's per-rank cursors expect. A subscriber from zero
//! gets the window when it holds every batch since the publisher's start, else, once anything was
//! relayed, a state snapshot cut under the lock that admits batches; live batches follow with no
//! gap and no duplicate. A sequence missed live is asked of the rank's replay socket, and what it
//! cannot give is a hole. Framing: one PUB message per scheduler step, `[topic, sequence as u64
//! big-endian, msgpack batch]`.

use std::{
    collections::{hash_map::RandomState, BTreeMap, BTreeSet, VecDeque},
    future::{poll_fn, Future},
    ops::{Deref, DerefMut, RangeInclusive},
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock, PoisonError, Weak,
    },
    task::Poll,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use engine_zmq_adapter::ZmqEngineClient;
use engine_zmq_client::{codec::TrailingTolerant, LoadSignal};
use futures::{stream, StreamExt};
use parking_lot::MutexGuard;
use smg_grpc_client::common_proto::{self as common};
use tokio::{
    sync::{broadcast, watch, Notify},
    task::coop::consume_budget,
};
use tonic::Status;
use tracing::{debug, error, info, warn};
use zeromq::{
    prelude::{Socket, SocketRecv, SocketSend},
    DealerSocket, Endpoint, SocketOptions, SubSocket, ZmqError, ZmqMessage,
};

pub(crate) use crate::load_report::Sample;
use crate::{
    engine_link::EngineLink,
    kv_history::{EncodedBatch, History, Window},
    kv_state::{LiveState, RankCut, SnapshotChunks, SnapshotCopy, StateCounts},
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
/// Unrecovered losses above this clear pre-gap live state, matching the gateway's cursor.
const GAP_CLEAR_THRESHOLD: u64 = 1_024;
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
/// live batches read meanwhile are relayed only after it.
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
/// A replay's rank stops reading its live socket once it holds this or [`LIVE_CHANNEL`] messages.
const HELD_LIVE_BYTES: usize = 64 << 20;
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
const STAMP_CHANGE_FLOOR: Duration = Duration::from_millis(10);
const STAMP_MAX_GAP: Duration = Duration::from_millis(20);
/// The replay socket's end marker, eight 0xff bytes on both wires.
const END_SEQUENCE: [u8; 8] = [0xff; 8];

/// One rank's publisher: where to subscribe and where to ask for replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankSource {
    pub rank: i32,
    pub endpoint: String,
    pub replay_endpoint: Option<String>,
    pub topic: Option<String>,
}

/// One engine's relay settings.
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
    #[cfg(not(feature = "test-util"))]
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

    /// Build a relay config from a base publisher endpoint and contiguous rank count.
    /// `history_batches` and `history_bytes` default from `SMG_KV_EVENT_HISTORY_BATCHES` and
    /// `SMG_KV_EVENT_HISTORY_BYTES`.
    #[cfg(feature = "test-util")]
    pub fn for_publisher(endpoint: &str, replay: Option<&str>, topic: &str, ranks: u32) -> Self {
        Self::from_sources(rank_sources(endpoint, replay, ranks), topic)
    }

    fn build_from_sources(sources: Vec<RankSource>, topic: &str) -> Self {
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

    #[cfg(not(feature = "test-util"))]
    pub(crate) fn from_sources(sources: Vec<RankSource>, topic: &str) -> Self {
        Self::build_from_sources(sources, topic)
    }

    /// Build a relay config from explicit per-rank publisher and replay sources.
    /// `history_batches` and `history_bytes` default from `SMG_KV_EVENT_HISTORY_BATCHES` and
    /// `SMG_KV_EVENT_HISTORY_BYTES`.
    #[cfg(feature = "test-util")]
    pub fn from_sources(sources: Vec<RankSource>, topic: &str) -> Self {
        Self::build_from_sources(sources, topic)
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
        let rank_u32 = engine
            .engine_id
            .engine_index()
            .unwrap_or(engine.ready_response.data_parallel_rank);
        let rank = i32::try_from(rank_u32).unwrap_or(i32::MAX);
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
    let (managed, _) = crate::engine_link::client_managed_ranks(client);
    let expected = client.engine_count();
    let same_host = locality == EndpointLocality::SameHost;
    let covers = |r: Arc<KvEventRelay>| {
        managed.len() == expected
            && managed
                .iter()
                .all(|&rank| r.sources().iter().any(|s| s.rank == rank))
    };
    if same_host && shared.kv_relay().is_none_or(covers) {
        return;
    }
    if same_host {
        let boot_ranks: Vec<i32> = shared
            .kv_relay()
            .map(|r| r.sources().iter().map(|s| s.rank).collect())
            .unwrap_or_default();
        warn!(?boot_ranks, managed_ranks = ?managed, "reconciling same-host boot KV-event relay");
    }
    let install_offset = || {
        let replay = (!boot_replay_endpoint.is_empty()).then_some(boot_replay_endpoint);
        let mut sources = Vec::with_capacity(managed.len());
        let (mut endpoints, mut replays) = (BTreeSet::new(), BTreeSet::new());
        let mut duplicate = false;
        for &rank in &managed {
            if let Ok(off) = u32::try_from(rank) {
                let endpoint = endpoint_for_rank(boot_endpoint, off);
                let replay_endpoint = replay.map(|ep| endpoint_for_rank(ep, off));
                duplicate |= !endpoints.insert(endpoint.clone())
                    || replay_endpoint
                        .as_ref()
                        .is_some_and(|ep| !replays.insert(ep.clone()));
                sources.push(RankSource {
                    rank,
                    endpoint,
                    replay_endpoint,
                    topic: None,
                });
            }
        }
        if !boot_endpoint.is_empty()
            && !sources.is_empty()
            && sources.len() == expected
            && !duplicate
        {
            if !same_host {
                warn!(
                    endpoint = %boot_endpoint,
                    ranks = expected,
                    "connected engines reported no kv_events_config at handshake; \
                     falling back to port-offsetting kv_events_endpoint on a \
                     single host"
                );
            }
            shared.install_kv_relay(KvEventRelay::new(RelayConfig::from_sources(
                sources, boot_topic,
            )));
        } else {
            warn!(
                endpoint = %boot_endpoint,
                replay_endpoint = %boot_replay_endpoint,
                managed_ranks = ?managed,
                engines = expected,
                duplicate,
                "fallback KV-event sources are not one distinct publisher per connected engine; \
                 disabling relay"
            );
            shared.disable_kv_relay();
        }
    };
    match sources_from_engines(client.engines(), locality) {
        HandshakeKvSources::Ready { sources } => {
            let relay = KvEventRelay::new(RelayConfig::from_sources(sources, ""));
            shared.install_kv_relay(relay);
        }
        HandshakeKvSources::Unroutable => {
            shared.disable_kv_relay();
        }
        HandshakeKvSources::NoneReported if same_host => install_offset(),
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
                    install_offset();
                }
            } else if shared.kv_relay().is_none() {
                shared.disable_kv_relay();
            }
        }
    }
}

mod load_source {
    use super::*;

    /// One load measurement for a data-parallel rank together with its sampling timestamps.
    pub struct LoadSample {
        pub(crate) record: common::EngineLoad,
        pub(crate) sampled_at: Option<Instant>,
        pub(crate) measured_at: Option<tokio::time::Instant>,
    }

    /// Supplies per-rank engine load snapshots and receives live-batch progress notifications.
    pub trait LoadSource: Send + Sync {
        /// `None` while nothing is known (the engine is not up yet); `sample` and `load_only` are the
        /// relay's to set.
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad>;

        /// `sampled_at` and `measured_at` are `None` for unreported placeholders.
        fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
            self.load(dp_rank).map(|record| match record.dp_rank_count {
                Some(0) => LoadSample::unmeasured(record),
                _ => LoadSample::measured_now(record),
            })
        }

        /// Turns `true` once the engine is gone for good: `subscribe` then refuses and open streams
        /// end with `UNAVAILABLE`. Each stream asks once, so a `None` leaves it no death signal.
        fn engine_closed(&self) -> Option<watch::Receiver<bool>> {
            None
        }

        /// Bumped at every write that may move a record.
        fn load_signal(&self) -> Option<LoadSignal> {
            None
        }

        /// Called only for a batch read live off a publisher socket, never for a replayed batch, a
        /// snapshot chunk or a `load_only` batch.
        fn note_engine_progress(&self) {}
    }
}

#[cfg(not(feature = "test-util"))]
pub(crate) use load_source::{LoadSample, LoadSource};
#[cfg(feature = "test-util")]
pub use load_source::{LoadSample, LoadSource};

#[cfg(any(test, feature = "test-util"))]
mod frame_transport {
    use bytes::Bytes;
    use futures::future::BoxFuture;
    use tonic::Status;

    /// Raw multipart ZMQ message frames for live PUB/SUB or DEALER replay hops.
    pub type FrameMessage = Vec<Bytes>;

    /// Live PUB/SUB frame stream backed by an in-process [`ZmqFrameTransport`].
    pub trait SubFrameStream: Send {
        /// Receive `[topic, sequence (8 bytes, big-endian), payload]`; must be cancel-safe
        /// (dropped when a replay starts or ends) and pend, never err, once exhausted
        /// (the relay treats `Err` as transient and retries every 100 ms).
        fn recv(&mut self) -> BoxFuture<'_, Result<FrameMessage, String>>;
    }

    /// Per-page DEALER replay frame stream backed by an in-process [`ZmqFrameTransport`].
    pub trait ReplayFrameStream: Send {
        /// Receive 3 frames (SGLang) or 4 (vLLM), whose last two frames are 8-byte big-endian
        /// sequence and payload; sequence `[0xff; 8]` ends the page.
        fn recv(&mut self) -> BoxFuture<'_, Result<FrameMessage, String>>;
    }

    /// In-process seam replacing `KvEventRelay`'s ZMQ SUB and DEALER replay sockets.
    pub trait ZmqFrameTransport: Send + Sync + 'static {
        /// Subscribe applying the `topic` prefix filter (`split_frames` never reads frame 0);
        /// `Err` is permanent.
        fn subscribe(
            &self,
            endpoint: &str,
            topic: &str,
        ) -> BoxFuture<'_, Result<Box<dyn SubFrameStream>, Status>>;

        /// Open one replay page asked from `from`; pending past the page timeout fails the page.
        fn open_replay(
            &self,
            endpoint: &str,
            from: u64,
        ) -> BoxFuture<'_, Result<Box<dyn ReplayFrameStream>, String>>;
    }
}

#[cfg(any(test, feature = "test-util"))]
pub use frame_transport::{FrameMessage, ReplayFrameStream, SubFrameStream, ZmqFrameTransport};

#[cfg(any(test, feature = "test-util"))]
tokio::task_local! {
    static TASK_TRANSPORT: Arc<dyn ZmqFrameTransport>;
}

#[cfg(test)]
tokio::task_local! {
    static LAZY_BOOT_FOR_TEST: ();
}

#[cfg(test)]
pub(crate) async fn with_lazy_boot_for_test<F: Future>(fut: F) -> F::Output {
    LAZY_BOOT_FOR_TEST.scope((), fut).await
}

impl LoadSample {
    /// Build a load sample stamped as measured now on Tokio's clock.
    pub fn measured_now(record: common::EngineLoad) -> Self {
        Self {
            record,
            sampled_at: None,
            measured_at: Some(tokio::time::Instant::now()),
        }
    }

    /// Build an unmeasured placeholder load sample (`dp_rank_count = Some(0)`) that accrues no queue
    /// age.
    pub fn unmeasured(mut record: common::EngineLoad) -> Self {
        record.dp_rank_count = Some(0);
        Self::new(record, None, None)
    }

    /// Build a load sample with explicit sampling and measurement timestamps.
    pub fn new(
        record: common::EngineLoad,
        sampled_at: Option<Instant>,
        measured_at: Option<tokio::time::Instant>,
    ) -> Self {
        Self {
            record,
            sampled_at,
            measured_at,
        }
    }
}

pub(crate) trait RankLoads: Send + Sync {
    /// Status and record come from a single lookup so a snapshot arriving between two reads cannot
    /// certify an earlier placeholder; `None` while the engine is not connected or for an
    /// unmanaged rank.
    fn rank_load_with_status(&self, dp_rank: Option<i32>) -> Option<(common::EngineLoad, Sample)>;

    #[cfg(test)]
    fn rank_load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        self.rank_load_with_status(dp_rank)
            .map(|(record, _)| record)
    }

    fn engine_link(&self) -> &EngineLink;

    fn rank_count(&self) -> usize;

    fn managed_ranks(&self) -> std::borrow::Cow<'_, [i32]> {
        self.engine_link().managed_ranks(self.rank_count())
    }

    fn rank_mask(&self) -> Option<u64> {
        match self.engine_link().connected_ranks() {
            Some((_, mask)) => mask,
            None => {
                smg_grpc_client::engine_load::dp_rank_mask_of(self.managed_ranks().iter().copied())
            }
        }
    }

    /// Worker-wide realtime session accounting, when a realtime backend is mounted; `None` on
    /// unary-only servicers so no realtime entries are appended to `EngineLoad.values`.
    fn realtime_load(&self) -> Option<crate::realtime::RealtimeAccountingSnapshot> {
        None
    }
}

/// Sets `waiting_uncached_tokens` from `queued`, the queued token-work each wire puts on its
/// entry's `num_waiting_uncached_tokens`, and `age_ms` from `sample` (0 for placeholders).
pub(crate) fn record_with_queue<L>(load: &L, queued: i32, sample: Sample) -> common::EngineLoad
where
    common::EngineLoad: for<'a> From<&'a L>,
{
    let mut record = common::EngineLoad::from(load);
    record.waiting_uncached_tokens = Some(u32::try_from(queued).unwrap_or(0));
    if let Some(sample) = sample {
        record.age_ms = ceil_millis(sample.age);
    }
    record
}

/// Adds rounded-up time elapsed since `at` to `batch.load.age_ms`.
pub(crate) fn add_queue_age(batch: &mut common::KvEventBatch, at: Option<tokio::time::Instant>) {
    if let (Some(load), Some(at)) = (batch.load.as_mut(), at) {
        load.age_ms = load.age_ms.saturating_add(ceil_millis(at.elapsed()));
    }
}

/// Returns `Poll::Pending` once so tonic flushes buffered bytes before polling or sampling the
/// next load under HTTP/2 backpressure. Load-bearing batches flush after themselves and flush
/// any buffered unstamped bytes before sampling, while consecutive unstamped batches coalesce
/// up to tonic's 32 KiB threshold.
pub(crate) async fn yield_for_flush() {
    let mut yielded = false;
    poll_fn(|cx| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await;
}

pub(crate) fn ceil_millis(duration: Duration) -> u32 {
    u32::try_from(duration.as_nanos().div_ceil(1_000_000)).unwrap_or(u32::MAX)
}

/// The relay's load source over a servicer state, held weakly (the relay
/// outlives the state's last strong holder by nothing it should keep): the
/// state's [`RankLoads::rank_load_with_status`] with the engine link's output
/// silence, step reporting and prefill backlog on the record, the same way on
/// every wire.
pub(crate) struct LoadFromState<S>(pub(crate) Weak<S>);

impl<S: RankLoads> LoadSource for LoadFromState<S> {
    fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        self.load_sample(dp_rank).map(|sample| sample.record)
    }

    fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
        let state = self.0.upgrade()?;
        let (mut record, reported) = state.rank_load_with_status(dp_rank)?;
        let engine = state.engine_link();
        record.engine_silence_ms = engine.output_silence_ms();
        record.engine_reports_steps = engine.reports_steps();
        record.prefill_pending_tokens = engine.prefill_pending_tokens();
        record.dp_rank_count = if reported.is_some() {
            u32::try_from(state.rank_count()).ok()
        } else {
            // 0 marks a zero-filled placeholder for an unreported rank so the
            // gateway never certifies it as verified active KV.
            Some(0)
        };
        record.dp_rank_mask = state.rank_mask();
        if let Some(realtime) = state.realtime_load() {
            crate::realtime::append_load_values(&mut record.values, &realtime);
        }
        Some(LoadSample {
            record,
            sampled_at: reported.map(|sample| sample.received_at),
            measured_at: reported.map(|sample| sample.measured_at),
        })
    }

    fn engine_closed(&self) -> Option<watch::Receiver<bool>> {
        self.0.upgrade()?.engine_link().closed()
    }

    fn load_signal(&self) -> Option<LoadSignal> {
        Some(self.0.upgrade()?.engine_link().load_signal.clone())
    }

    fn note_engine_progress(&self) {
        if let Some(state) = self.0.upgrade() {
            state.engine_link().note_engine_progress();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StampGate {
    Skip,
    IfChanged,
    Always,
}

pub(crate) struct RankClock {
    last_record: Option<common::EngineLoad>,
    last_sampled_at: Option<Instant>,
    last_sent_at: Option<tokio::time::Instant>,
    idle_heartbeats: u32,
    trailing_refresh_at: Option<tokio::time::Instant>,
    /// When the rank was last sampled, and the [`LoadSignal`] version before that sample.
    read: Option<(tokio::time::Instant, u64)>,
}

impl RankClock {
    pub(crate) const fn new() -> Self {
        Self {
            last_record: None,
            last_sampled_at: None,
            last_sent_at: None,
            idle_heartbeats: 0,
            trailing_refresh_at: None,
            read: None,
        }
    }

    /// Whether a rank with a record has a write that no sample was taken behind, and its last
    /// sample is [`STAMP_MAX_GAP`] old.
    fn unread(&self, version: Option<u64>, now: tokio::time::Instant) -> bool {
        self.last_record.is_some()
            && self.read.is_some_and(|(at, seen)| {
                version.is_some_and(|version| version != seen) && now >= at + STAMP_MAX_GAP
            })
    }

    pub(crate) fn due(
        &mut self,
        record: &common::EngineLoad,
        sampled_at: Option<Instant>,
        now: tokio::time::Instant,
        heartbeat_interval: Duration,
        heartbeat_backoff: Duration,
    ) -> bool {
        let changed = self.changed_since_sent(record, sampled_at);
        let stepped = record.engine_reports_steps == Some(true)
            && record.running_requests > 0
            && sampled_at.is_some_and(|at| Some(at) != self.last_sampled_at);
        if stepped {
            self.idle_heartbeats = 0;
        }
        let due_after = self.heartbeat_after(heartbeat_interval, heartbeat_backoff);
        let silent_for = self
            .last_sent_at
            .map_or(Duration::MAX, |at| now.saturating_duration_since(at));
        if !changed && silent_for < due_after {
            return false;
        }
        self.idle_heartbeats = if changed || stepped {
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

    pub(crate) fn sent(
        &mut self,
        record: &common::EngineLoad,
        sampled_at: Option<Instant>,
        now: tokio::time::Instant,
    ) {
        self.last_record = Some(record.clone());
        self.last_sampled_at = sampled_at;
        self.last_sent_at = Some(now);
        self.trailing_refresh_at = None;
    }

    pub(crate) fn published(&mut self) {
        self.idle_heartbeats = 0;
    }

    pub(crate) fn schedule_trailing_refresh(&mut self, now: tokio::time::Instant) {
        self.trailing_refresh_at.get_or_insert(now + STAMP_MAX_GAP);
    }

    pub(crate) fn trailing_refresh_at(&self) -> Option<tokio::time::Instant> {
        self.trailing_refresh_at
    }

    pub(crate) fn take_trailing_refresh_if_due(&mut self, now: tokio::time::Instant) -> bool {
        if self.trailing_refresh_at.is_some_and(|at| now >= at) {
            self.trailing_refresh_at = None;
            true
        } else {
            false
        }
    }

    /// Whether fewer requests run than the last record says, which restarts the heartbeats.
    fn freed(&mut self, current: &common::EngineLoad) -> bool {
        let last = self.last_record.as_ref();
        let freed = last.is_some_and(|last| last.running_requests > current.running_requests);
        if freed {
            self.published();
        }
        freed
    }

    pub(crate) fn stamp_gate(&self, now: tokio::time::Instant) -> StampGate {
        let Some(at) = self.last_sent_at else {
            return StampGate::Always;
        };
        let elapsed = now.saturating_duration_since(at);
        if elapsed >= STAMP_MAX_GAP {
            StampGate::Always
        } else if elapsed >= STAMP_CHANGE_FLOOR {
            StampGate::IfChanged
        } else {
            StampGate::Skip
        }
    }

    pub(crate) fn changed_since_sent(
        &self,
        current: &common::EngineLoad,
        sampled_at: Option<Instant>,
    ) -> bool {
        let prefill = current
            .estimated_running_prefill_tokens
            .zip(current.estimated_prefill_token_rate);
        self.last_record
            .as_ref()
            .is_none_or(|last| load_changed(last, current))
            || (sampled_at.is_some()
                && sampled_at != self.last_sampled_at
                && prefill
                    .is_some_and(|(w, r)| w.is_finite() && w > 0.0 && r.is_finite() && r > 0.0))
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
        || values_changed(&last.values, &current.values)
}

/// Compare named values by `(name, unit, value)` ignoring `age_ms`; applies a dead-band to
/// `realtime_buffered_bytes` and `realtime_backlog_ms` while comparing count gauges exactly.
pub(crate) fn values_changed(last: &[common::NamedValue], current: &[common::NamedValue]) -> bool {
    last.len() != current.len()
        || last.iter().zip(current).any(|(prev, next)| {
            if prev.name != next.name || prev.unit != next.unit {
                return true;
            }
            match prev.name.as_str() {
                crate::realtime::LOAD_VALUE_BUFFERED_BYTES => {
                    crate::realtime::metric_crossed_deadband(
                        prev.value,
                        next.value,
                        crate::realtime::LOAD_BUFFERED_BYTES_ABS_STEP as f64,
                        crate::realtime::LOAD_BUFFERED_BYTES_FLOOR as f64,
                    )
                }
                crate::realtime::LOAD_VALUE_BACKLOG_MS => crate::realtime::metric_crossed_deadband(
                    prev.value,
                    next.value,
                    crate::realtime::LOAD_BACKLOG_MS_ABS_STEP as f64,
                    crate::realtime::LOAD_BACKLOG_MS_FLOOR as f64,
                ),
                _ => prev.value.to_bits() != next.value.to_bits(),
            }
        })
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

/// What one relay has done since it started.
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

impl RelayCounts {
    fn add_rank(&mut self, other: &Self) {
        self.relayed += other.relayed;
        self.undecodable_batches += other.undecodable_batches;
        self.publisher_gaps += other.publisher_gaps;
        self.gap_batches_recovered += other.gap_batches_recovered;
        self.gap_batches_lost = self.gap_batches_lost.saturating_add(other.gap_batches_lost);
        self.unknown_before_start = self
            .unknown_before_start
            .saturating_add(other.unknown_before_start);
        self.primed_batches += other.primed_batches;
        self.publisher_restarts += other.publisher_restarts;
        self.live_duplicates += other.live_duplicates;
    }
}

const EVENT_ID_CHUNK: u64 = 1_024;

/// 128-byte alignment keeps each rank's mutex off adjacent ranks' cache lines.
#[repr(align(128))]
struct CachePadded<T>(T);

struct RankRecord {
    history: History,
    state: LiveState,
    cursor: Option<u64>,
    /// The first sequence relayed in this incarnation: the relay holds
    /// nothing from before it, which is how a relay that started (or
    /// restarted) after the publisher tells a resume from before its time.
    started_at: Option<u64>,
    /// Unrecovered sequences since incarnation start or last clear.
    unknown_before: u64,
    /// What a replay relayed past the last live batch: the publisher's live
    /// copies of those sequences may still be unread or held (the start
    /// replay pages on to the engine's newest batch before they are
    /// admitted), and are duplicates, not a restart.
    replayed_ahead: Option<ReplayedAhead>,
    counts: RelayCounts,
    wire: WireCounts,
}

/// The sequences a replay relayed past the last live batch of a rank, each with its payload's
/// digest: a live batch is the copy of one only when its payload matches byte for byte (length and
/// hash), so a restarted publisher is not taken for its own echo. The payload carries the
/// publisher's timestamp, so a new incarnation's batch under an old sequence differs.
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

fn next_incarnation(previous: u64) -> u64 {
    use std::hash::BuildHasher;
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    loop {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let id = RandomState::new().hash_one((seq, previous));
        if id != 0 && id != previous {
            return id;
        }
    }
}

#[derive(Default)]
struct GlobalState {
    /// Counts the publishers' restarts; a rank's sequences compare within one.
    generation: u64,
    /// Non-zero publisher incarnation stamped on batches; changes on relay start or restart.
    incarnation: u64,
    counts: RelayCounts,
    failed: Option<String>,
    subscribed: usize,
    snapshot_build: Weak<SnapshotBuild>,
}

/// Lock order is strictly `global` before `ranks[0] -> ranks[1] -> ... -> ranks[N - 1]`.
struct RelayCore {
    global: CachePadded<parking_lot::Mutex<GlobalState>>,
    ranks: Box<[CachePadded<parking_lot::Mutex<RankRecord>>]>,
    event_id: CachePadded<AtomicU64>,
    active_subscribers: CachePadded<AtomicUsize>,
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
            state: LiveState::new(),
            cursor: None,
            started_at: None,
            unknown_before: 0,
            replayed_ahead: None,
            counts: RelayCounts::default(),
            wire: WireCounts::default(),
        }
    }

    fn unknown_before(&self) -> u64 {
        self.unknown_before
    }

    fn admit(&self, seq: u64, startup_clear: bool) -> Admission {
        let Some(last) = self.cursor else {
            return Admission::Accept;
        };
        if seq > last {
            let next = last + 1;
            return if seq == next {
                Admission::Accept
            } else {
                Admission::Gap {
                    from: next,
                    to: seq - 1,
                }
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

    /// A sequence a replay already relayed past the last live batch, with the same payload, is its
    /// live copy, a duplicate, even where the sequence alone reads as a restart. Any other payload
    /// is a publisher that restarted since, the cursor's own sequence included.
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

impl RelayCore {
    fn new(ranks: usize, history_batches: usize, history_bytes: usize) -> Self {
        let make = |_| {
            CachePadded(parking_lot::Mutex::new(RankRecord::new(
                history_batches,
                history_bytes,
            )))
        };
        Self {
            global: CachePadded(parking_lot::Mutex::new(GlobalState {
                incarnation: next_incarnation(0),
                ..Default::default()
            })),
            ranks: (0..ranks).map(make).collect(),
            event_id: CachePadded(AtomicU64::new(0)),
            active_subscribers: CachePadded(AtomicUsize::new(0)),
        }
    }

    fn has_subscribers(&self) -> bool {
        self.active_subscribers.0.load(Ordering::Acquire) > 0
    }

    fn add_subscriber(&self) {
        self.active_subscribers.0.fetch_add(1, Ordering::AcqRel);
    }

    fn remove_subscriber(&self) {
        self.active_subscribers.0.fetch_sub(1, Ordering::AcqRel);
    }

    #[cfg(test)]
    fn copies_in_flight(&self) -> usize {
        self.ranks
            .iter()
            .map(|rank| rank.0.lock().state.copies_in_flight())
            .sum()
    }

    fn global(&self) -> MutexGuard<'_, GlobalState> {
        self.global.0.lock()
    }

    fn rank(&self, index: usize) -> MutexGuard<'_, RankRecord> {
        self.ranks[index].0.lock()
    }

    fn lock_all(&self) -> AllRanks<'_> {
        let global = self.global();
        let ranks = self.ranks.iter().map(|rank| rank.0.lock()).collect();
        AllRanks { global, ranks }
    }

    fn reserve_event_ids(&self, range: &mut (u64, u64), count: u64) -> u64 {
        if range.1.saturating_sub(range.0) < count {
            let take = count.max(EVENT_ID_CHUNK);
            range.0 = self.event_id.0.fetch_add(take, Ordering::Relaxed);
            range.1 = range.0 + take;
        }
        let first = range.0;
        range.0 += count;
        first
    }

    /// Broadcasts under the global lock alongside the generation bump so a subscriber that
    /// observes the new generation never drains a later batch ahead of `Live::Restart`.
    fn restart_rank(
        &self,
        live: &broadcast::Sender<Live>,
        index: usize,
        dp_rank: Option<i32>,
    ) -> u64 {
        let mut global = self.global();
        let mut record = self.rank(index);
        global.generation += 1;
        global.incarnation = next_incarnation(global.incarnation);
        let generation = global.generation;
        record.history.clear();
        record.cursor = None;
        record.started_at = None;
        record.unknown_before = 0;
        record.replayed_ahead = None;
        record.state.clear_rank(dp_rank);
        record.counts.publisher_restarts += 1;
        let _ = live.send(Live::Restart { generation });
        generation
    }

    /// Sent under the lock subscribers join under, so each is refused or reads the failure. Only
    /// the first failure is kept: a later one may be its consequence.
    fn fail(&self, live: &broadcast::Sender<Live>, error: String) {
        let mut global = self.global();
        if global.failed.is_some() {
            return;
        }
        global.failed = Some(error.clone());
        let _ = live.send(Live::Failed(error));
    }

    fn counts(&self) -> RelayCounts {
        let mut total = self.global().counts.clone();
        for rank in &self.ranks {
            total.add_rank(&rank.0.lock().counts);
        }
        total
    }

    fn wire_counts(&self) -> WireCounts {
        let mut total = WireCounts::default();
        for rank in &self.ranks {
            total.add(&rank.0.lock().wire);
        }
        total
    }

    fn log_summary(&self, label: &str) {
        if !tracing::enabled!(tracing::Level::INFO) {
            return;
        }
        let (mut live_blocks, mut live_entries) = (0u64, 0usize);
        for rank in &self.ranks {
            let record = rank.0.lock();
            live_blocks += record.state.blocks();
            live_entries += record.state.entries();
        }
        info!(
            endpoint = %label,
            counts = ?self.counts(),
            wire = ?self.wire_counts(),
            live_blocks,
            live_entries,
            "KV event relay summary"
        );
    }
}

/// Counts live subscribers so publishers can skip live fan-out while nobody subscribes. Acquired
/// under [`RelayCore::lock_all`] alongside `live.subscribe()`, so the rank mutex handoff orders
/// the increment ahead of every later publish on that rank.
struct SubscriberGuard(Arc<RelayCore>);

impl SubscriberGuard {
    fn acquire(shared: Arc<RelayCore>) -> Self {
        shared.add_subscriber();
        Self(shared)
    }
}

impl Drop for SubscriberGuard {
    fn drop(&mut self) {
        self.0.remove_subscriber();
    }
}

impl GlobalState {
    fn lose_range(
        &mut self,
        record: &mut RankRecord,
        dp_rank: Option<i32>,
        from: u64,
        to: u64,
    ) -> bool {
        if to < from {
            return false;
        }
        let lost = (to - from).saturating_add(1);
        record.history.push_lost_range(from, to);
        record.cursor = Some(to);
        record.unknown_before = record.unknown_before.saturating_add(lost);
        record.counts.gap_batches_lost = record.counts.gap_batches_lost.saturating_add(lost);
        let cleared = lost > GAP_CLEAR_THRESHOLD;
        if cleared {
            record.state.clear_rank(dp_rank);
        }
        self.snapshot_build = Weak::new();
        cleared
    }
}

struct AllRanks<'a> {
    global: MutexGuard<'a, GlobalState>,
    ranks: Vec<MutexGuard<'a, RankRecord>>,
}

impl Deref for AllRanks<'_> {
    type Target = GlobalState;

    fn deref(&self) -> &GlobalState {
        &self.global
    }
}

impl DerefMut for AllRanks<'_> {
    fn deref_mut(&mut self) -> &mut GlobalState {
        &mut self.global
    }
}

impl AllRanks<'_> {
    fn begin_snapshots(&mut self) -> Vec<(usize, SnapshotCopy)> {
        self.ranks
            .iter_mut()
            .enumerate()
            .filter_map(|(index, record)| {
                (record.state.entries() > 0).then(|| (index, record.state.begin_snapshot()))
            })
            .collect()
    }

    fn live_blocks(&self) -> u64 {
        self.ranks.iter().map(|record| record.state.blocks()).sum()
    }

    fn live_entries(&self) -> usize {
        self.ranks.iter().map(|record| record.state.entries()).sum()
    }

    fn state_counts(&self) -> StateCounts {
        let mut total = StateCounts::default();
        for record in &self.ranks {
            record.state.add_counts(&mut total);
        }
        total
    }

    fn total_counts(&self) -> RelayCounts {
        let mut total = self.global.counts.clone();
        for record in &self.ranks {
            total.add_rank(&record.counts);
        }
        total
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
        self.ranks
            .iter()
            .fold(0, |total, rank| total.saturating_add(rank.unknown_before()))
    }

    fn oldest(&self) -> Option<u64> {
        self.ranks
            .iter()
            .filter_map(|record| record.history.oldest())
            .min()
    }
}

/// One `SubscribeKvEvents` wire item: shared pre-encoded fields 1..=7 paired with per-stream tail
/// fields (`load`, `publisher_incarnation`, `replayed`), or a full batch for snapshots/heartbeats.
#[derive(Clone)]
pub(crate) enum WireKvEventBatch {
    PreEncoded {
        prefix: bytes::Bytes,
        load: Option<common::EngineLoad>,
        publisher_incarnation: u64,
        replayed: bool,
    },
    Batch(common::KvEventBatch),
}

#[derive(Clone)]
enum Live {
    Batch(EncodedBatch),
    Restart { generation: u64 },
    Failed(String),
}

fn relay_down(endpoint: &str, error: &str) -> Status {
    Status::failed_precondition(format!(
        "SubscribeKvEvents: the relay for {endpoint} is down: {error}"
    ))
}

pub(crate) fn engine_not_alive() -> Status {
    Status::unavailable("engine is not alive")
}

pub(crate) fn is_engine_dead(closed: Option<&watch::Receiver<bool>>) -> bool {
    closed.is_some_and(|rx| *rx.borrow())
}

pub(crate) async fn engine_dead(closed: &mut Option<watch::Receiver<bool>>) {
    if let Some(rx) = closed.as_mut() {
        if rx.wait_for(|&dead| dead).await.is_ok() {
            return;
        }
        *closed = None;
    }
    std::future::pending::<()>().await;
}

/// Waits until [`RankClock::unread`] holds for the rank with the `oldest` read.
async fn loads_moved(signal: Option<&LoadSignal>, oldest: Option<(tokio::time::Instant, u64)>) {
    let Some((signal, (at, seen))) = signal.zip(oldest) else {
        return std::future::pending().await;
    };
    signal.changed(seen).await;
    tokio::time::sleep_until(at + STAMP_MAX_GAP).await;
}

/// Subscribers must take a `watch::Receiver` via `subscribe` before their first `installed_at`
/// check so a concurrent `set` wakes them; `set` ignores a send error (no open subscriber).
struct LoadSourceSlot {
    source: OnceLock<(Arc<dyn LoadSource>, tokio::time::Instant)>,
    installed: watch::Sender<()>,
}

impl LoadSourceSlot {
    fn new() -> Self {
        Self {
            source: OnceLock::new(),
            installed: watch::channel(()).0,
        }
    }

    fn get(&self) -> Option<&Arc<dyn LoadSource>> {
        self.source.get().map(|(source, _)| source)
    }

    fn note_engine_progress(&self) {
        if let Some(source) = self.get() {
            source.note_engine_progress();
        }
    }

    fn installed_at(&self) -> Option<tokio::time::Instant> {
        self.source
            .get()
            .map(|(_, at)| (*at).min(tokio::time::Instant::now()))
    }

    fn subscribe(&self) -> watch::Receiver<()> {
        self.installed.subscribe()
    }

    fn set(&self, source: Arc<dyn LoadSource>) -> bool {
        let at = tokio::time::Instant::now();
        let ok = self.source.set((source, at)).is_ok();
        if ok {
            self.installed.send_replace(());
        }
        ok
    }
}

struct RevocableLoadSource(
    Arc<dyn LoadSource>,
    Arc<AtomicBool>,
    #[cfg(any(test, feature = "test-util"))] Arc<Mutex<RelayTasks>>,
);

impl RevocableLoadSource {
    fn sample<T>(&self, f: impl FnOnce(&dyn LoadSource) -> Option<T>) -> Option<T> {
        #[cfg(any(test, feature = "test-util"))]
        let serving_runtime = self
            .2
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .serving_runtime
            .clone();
        if self.1.load(Ordering::Acquire) {
            return None;
        }
        #[cfg(any(test, feature = "test-util"))]
        let _guard = serving_runtime.as_ref().map(tokio::runtime::Handle::enter);
        f(self.0.as_ref())
    }
}

impl LoadSource for RevocableLoadSource {
    fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        self.sample(|source| source.load(dp_rank))
    }

    fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
        #[cfg(any(test, feature = "test-util"))]
        {
            let (mut sample, age) = self.sample(|source| {
                let sample = source.load_sample(dp_rank)?;
                let age = sample
                    .measured_at
                    .as_ref()
                    .map(tokio::time::Instant::elapsed);
                Some((sample, age))
            })?;
            if let Some(age) = age {
                let now = tokio::time::Instant::now();
                sample.measured_at = Some(now.checked_sub(age).unwrap_or(now));
            }
            Some(sample)
        }
        #[cfg(not(any(test, feature = "test-util")))]
        {
            self.sample(|source| source.load_sample(dp_rank))
        }
    }

    fn engine_closed(&self) -> Option<watch::Receiver<bool>> {
        (!self.1.load(Ordering::Acquire)).then(|| self.0.engine_closed())?
    }

    fn load_signal(&self) -> Option<LoadSignal> {
        (!self.1.load(Ordering::Acquire)).then(|| self.0.load_signal())?
    }

    fn note_engine_progress(&self) {
        let _ = (!self.1.load(Ordering::Acquire)).then(|| self.0.note_engine_progress());
    }
}

#[derive(Default)]
struct RelayTasks {
    handles: Vec<tokio::task::JoinHandle<()>>,
    #[cfg(any(test, feature = "test-util"))]
    serving_runtime: Option<tokio::runtime::Handle>,
    #[cfg(any(test, feature = "test-util"))]
    ever_claimed: bool,
}

#[cfg(test)]
impl RelayTasks {
    pub(super) fn push(&mut self, handle: tokio::task::JoinHandle<()>) {
        self.handles.push(handle);
    }
}

#[cfg(any(test, feature = "test-util"))]
fn spawn_reader<F>(rt: Option<&tokio::runtime::Handle>, fut: F) -> tokio::task::JoinHandle<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    if let Some(rt) = rt {
        rt.spawn(fut)
    } else {
        #[expect(
            clippy::disallowed_methods,
            reason = "the publisher subscription outlives any one RPC; aborted when the relay drops"
        )]
        tokio::spawn(fut)
    }
}

/// One engine's KV-event relay: the publisher subscriptions (one per rank), their histories and the
/// live channel its subscribers read.
pub struct KvEventRelay {
    config: Arc<RelayConfig>,
    shared: Arc<RelayCore>,
    live: broadcast::Sender<Live>,
    tasks: Arc<Mutex<RelayTasks>>,
    prime_requests: Vec<Arc<Notify>>,
    load_source: Arc<LoadSourceSlot>,
    load_revoked: Arc<AtomicBool>,
    #[cfg(any(test, feature = "test-util"))]
    transport: Option<Arc<dyn ZmqFrameTransport>>,
}

impl Drop for KvEventRelay {
    fn drop(&mut self) {
        for task in self
            .tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .handles
            .drain(..)
        {
            task.abort();
        }
        let wire = self.shared.wire_counts();
        let shared = self.shared.lock_all();
        let counts = shared.total_counts();
        info!(
            endpoint = %self.config.label(),
            ranks = self.config.sources.len(),
            ?counts,
            ?wire,
            window = shared.window(),
            holes = shared.holes(),
            bytes = shared.bytes(),
            live_blocks = shared.live_blocks(),
            live_entries = shared.live_entries(),
            state = ?shared.state_counts(),
            "KV event relay closed"
        );
    }
}

impl KvEventRelay {
    /// A config without any source is a caller bug.
    pub fn new(config: RelayConfig) -> Arc<Self> {
        Self::new_with_capacity(config, live_channel_capacity())
    }

    /// Create a relay with a custom live broadcast channel capacity; panics if `capacity` is `0`.
    #[cfg(feature = "test-util")]
    pub fn with_live_channel_capacity(config: RelayConfig, capacity: usize) -> Arc<Self> {
        Self::new_with_capacity(config, capacity)
    }

    /// Create a relay backed by an in-process [`ZmqFrameTransport`] instead of ZMQ sockets.
    /// `None` keeps the default live channel capacity; `Some(0)` panics.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_transport(
        config: RelayConfig,
        live_capacity: Option<usize>,
        transport: Arc<dyn ZmqFrameTransport>,
    ) -> Arc<Self> {
        Self::build(
            config,
            live_capacity.unwrap_or_else(live_channel_capacity),
            Some(transport),
        )
    }

    fn new_with_capacity(config: RelayConfig, live_capacity: usize) -> Arc<Self> {
        Self::build(
            config,
            live_capacity,
            #[cfg(any(test, feature = "test-util"))]
            None,
        )
    }

    fn build(
        config: RelayConfig,
        live_capacity: usize,
        #[cfg(any(test, feature = "test-util"))] transport: Option<Arc<dyn ZmqFrameTransport>>,
    ) -> Arc<Self> {
        assert!(
            !config.sources.is_empty(),
            "a KV event relay needs at least one rank source"
        );
        let (live, _) = broadcast::channel(live_capacity);
        let shared = Arc::new(RelayCore::new(
            config.sources.len(),
            config.history_batches,
            config.history_bytes,
        ));
        let prime_requests = config
            .sources
            .iter()
            .map(|_| Arc::new(Notify::new()))
            .collect();
        Arc::new(Self {
            shared,
            config: Arc::new(config),
            live,
            tasks: Arc::new(Mutex::new(RelayTasks::default())),
            prime_requests,
            load_source: Arc::new(LoadSourceSlot::new()),
            load_revoked: Arc::new(AtomicBool::new(false)),
            #[cfg(any(test, feature = "test-util"))]
            transport,
        })
    }

    #[cfg(all(test, not(feature = "test-util")))]
    pub(crate) fn set_load_source(&self, source: Arc<dyn LoadSource>) {
        let _ = self.load_source.set(source);
    }

    /// Install the relay's load source once; returns `true` if installed or `false` if already set.
    #[cfg(feature = "test-util")]
    pub fn set_load_source(&self, source: Arc<dyn LoadSource>) -> bool {
        self.load_source.set(source)
    }

    pub(crate) fn bind_load_source(&self, source: Arc<dyn LoadSource>) -> bool {
        let src = Arc::new(RevocableLoadSource(
            source,
            Arc::clone(&self.load_revoked),
            #[cfg(any(test, feature = "test-util"))]
            Arc::clone(&self.tasks),
        ));
        !self.load_revoked.load(Ordering::Acquire) && self.load_source.set(src)
    }

    pub(crate) fn revoke_load_source(&self) {
        self.load_revoked.store(true, Ordering::Release);
        #[cfg(any(test, feature = "test-util"))]
        {
            let _prev = self
                .tasks
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .serving_runtime
                .take();
        }
    }

    #[cfg(test)]
    pub(crate) fn load_for_test(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        self.load_source.get()?.load(dp_rank)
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

    pub(crate) fn sources(&self) -> &[RankSource] {
        &self.config.sources
    }

    pub fn counts(&self) -> RelayCounts {
        self.shared.counts()
    }

    pub fn incarnation(&self) -> u64 {
        self.shared.global().incarnation
    }

    #[cfg(test)]
    pub(crate) fn wire_counts(&self) -> WireCounts {
        self.shared.wire_counts()
    }

    #[cfg(test)]
    pub(crate) fn live_ranks(&self) -> usize {
        self.shared
            .ranks
            .iter()
            .map(|rank| rank.0.lock().state.ranks())
            .sum()
    }

    #[cfg(test)]
    fn preload(&self, batches: impl IntoIterator<Item = common::KvEventBatch>) {
        for batch in batches {
            let sequence = batch.sequence_number;
            let index = self
                .config
                .sources
                .iter()
                .position(|source| Some(source.rank) == batch.dp_rank)
                .unwrap_or(0);
            let mut record = self.shared.rank(index);
            record.history.push(sequence, EncodedBatch::new(&batch));
            if record.started_at.is_none() {
                record.started_at = Some(sequence);
            }
            record.cursor = Some(sequence);
            if clears_rank(&batch) {
                record.unknown_before = 0;
            }
            record.state.apply(&batch);
            record.counts.relayed += 1;
        }
    }

    pub(crate) fn start_at_boot(&self) {
        #[cfg(test)]
        let forced_lazy = LAZY_BOOT_FOR_TEST.try_with(|()| ()).is_ok();
        #[cfg(not(test))]
        let forced_lazy = false;
        if !forced_lazy && starts_at_boot(std::env::var(RELAY_START_ENV).ok().as_deref()) {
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
        let tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
        if !tasks.handles.iter().any(|task| !task.is_finished()) {
            return true;
        }
        let global = self.shared.global();
        global.failed.is_some() || global.subscribed == self.config.sources.len()
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn is_started(&self) -> bool {
        let tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
        !tasks.handles.is_empty() || tasks.ever_claimed || self.shared.global().failed.is_some()
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn claim_serving_runtime(
        &self,
        handle: tokio::runtime::Handle,
        source: Arc<dyn LoadSource>,
    ) -> Result<(), &'static str> {
        let mut tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
        if !tasks.handles.is_empty() || tasks.ever_claimed || self.shared.global().failed.is_some()
        {
            return Err("KV event relay is already started");
        }
        if !self.bind_load_source(source) {
            return Err("KV event relay already has a load source");
        }
        tasks.serving_runtime = Some(handle);
        tasks.ever_claimed = true;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn task_counts_for_test(&self) -> (usize, usize) {
        let tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
        let live = tasks
            .handles
            .iter()
            .filter(|task| !task.is_finished())
            .count();
        (tasks.handles.len(), live)
    }

    /// Starts one subscription task per rank's publisher, unless they are still running or the
    /// relay has failed.
    pub fn start(&self) {
        let mut tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
        if tasks.handles.iter().any(|task| !task.is_finished()) {
            return;
        }
        {
            let mut global = self.shared.global();
            if global.failed.is_some() {
                return;
            }
            // Before the spawns below: a reader on another worker can count itself mid-loop.
            global.subscribed = 0;
        }
        tasks.handles.clear();
        #[cfg(any(test, feature = "test-util"))]
        let serving_runtime = tasks.serving_runtime.clone();
        for (index, prime_request) in self.prime_requests.iter().enumerate() {
            let config = Arc::clone(&self.config);
            let shared = Arc::clone(&self.shared);
            let live = self.live.clone();
            let prime_request = Arc::clone(prime_request);
            let load_source = Arc::clone(&self.load_source);
            let task = run_or_fail(config, index, shared, live, prime_request, load_source);
            let handle = {
                #[cfg(any(test, feature = "test-util"))]
                if let Some(transport) = self.transport.clone() {
                    spawn_reader(
                        serving_runtime.as_ref(),
                        TASK_TRANSPORT.scope(transport, task),
                    )
                } else {
                    spawn_reader(serving_runtime.as_ref(), task)
                }
                #[cfg(not(any(test, feature = "test-util")))]
                {
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "the publisher subscription outlives any one RPC; aborted when the relay drops"
                    )]
                    tokio::spawn(task)
                }
            };
            tasks.handles.push(handle);
        }
    }

    /// Handle one `SubscribeKvEvents` call: the windows after the cursor, or a state snapshot, then
    /// live events; see the module docs for the cursor rules.
    pub fn subscribe(
        &self,
        request: common::SubscribeKvEventsRequest,
    ) -> Result<BoxStream<common::KvEventBatch>, Status> {
        Ok(Box::pin(self.subscribe_wire(request)?.filter_map(|item| {
            std::future::ready(match item {
                Ok(WireKvEventBatch::Batch(batch)) => Some(Ok(batch)),
                Ok(WireKvEventBatch::PreEncoded {
                    prefix,
                    load,
                    publisher_incarnation: inc,
                    replayed,
                }) => EncodedBatch::decode_bytes(&prefix).map(|mut b| {
                    (b.load, b.publisher_incarnation, b.replayed) = (load, inc, replayed);
                    Ok(b)
                }),
                Err(status) => Some(Err(status)),
            })
        })))
    }

    /// Handle one `SubscribeKvEvents` stream with shared pre-encoded batches and per-stream tail
    /// fields (`load`, `publisher_incarnation`, `replayed`).
    pub(crate) fn subscribe_wire(
        &self,
        request: common::SubscribeKvEventsRequest,
    ) -> Result<BoxStream<WireKvEventBatch>, Status> {
        let source_installed = self.load_source.subscribe();
        let initial_source = self.load_source.get();
        let engine_closed = initial_source.and_then(|source| source.engine_closed());
        if is_engine_dead(engine_closed.as_ref()) {
            return Err(engine_not_alive());
        }
        self.start();
        let cursor = request.start_sequence_number;
        let requested_incarnation = request.publisher_incarnation;
        let records_before_first_batch = request.load_records_before_first_batch;
        let label = self.config.label();
        // Declared before the lock's guard, so dropped after it.
        let mut rejected_build = None;
        let (rx, subscriber_guard, generation, incarnation, serve) = {
            let mut shared = self.shared.lock_all();
            if let Some(error) = &shared.failed {
                return Err(relay_down(label, error));
            }
            if requested_incarnation != 0 && requested_incarnation != shared.incarnation {
                shared.counts.out_of_range += 1;
                let message = format!(
                    "SubscribeKvEvents: publisher incarnation {requested_incarnation} does not \
                     match current incarnation {} at {label}: the publisher restarted; \
                     resubscribe from zero",
                    shared.incarnation
                );
                info!(
                    counts = ?shared.total_counts(),
                    window = shared.window(),
                    holes = shared.holes(),
                    "{message}"
                );
                return Err(Status::out_of_range(message));
            }
            // Subscribed under the lock that relays: no batch lands between the history read below
            // and the live stream.
            let rx = self.live.subscribe();
            let generation = shared.generation;
            let incarnation = shared.incarnation;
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
                            let copies = shared.begin_snapshots();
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
                                copies,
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
                info!(counts = ?shared.total_counts(), "{message}");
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
                            counts = ?shared.total_counts(),
                            window = shared.window(),
                            holes = shared.holes(),
                            "{message}"
                        );
                        return Err(Status::out_of_range(message));
                    }
                }
            };
            let subscriber_guard = SubscriberGuard::acquire(Arc::clone(&self.shared));
            (rx, subscriber_guard, generation, incarnation, serve)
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
        let subscribed_at = tokio::time::Instant::now();
        let subscriber = Subscriber {
            snapshot,
            replay: replay.into(),
            refilled: false,
            pending_live: None,
            rx,
            generation,
            incarnation,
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
            source: Arc::clone(&self.load_source),
            source_installed,
            engine_closed,
            engine_closed_checked: initial_source.is_some(),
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
            subscribed_at,
            next_tick: initial_source.map(|_| subscribed_at + self.config.load_tick),
            tick_sleep: None,
            due: VecDeque::new(),
            prefer_live: false,
            sample: 0,
            last_telemetry_at: BTreeMap::new(),
            yield_before_next: false,
            has_unstamped_buffered: false,
        };
        // Tuple order drops `subscriber` (and its `rx`) before `subscriber_guard` decrements
        // `active_subscribers`.
        Ok(Box::pin(stream::unfold(
            (subscriber, subscriber_guard),
            |(mut subscriber, guard)| async move {
                subscriber
                    .next()
                    .await
                    .map(|item| (item, (subscriber, guard)))
            },
        )))
    }

    /// `None` when the build cannot be joined: none, failed, cut before a restart, a window that no
    /// longer reaches back to its cut or has a hole, or a rank whose unknown count changed since.
    /// A refused build goes to `rejected`, dropped after the lock as it may be the last reference.
    fn join_snapshot(
        &self,
        shared: &AllRanks<'_>,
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

    fn since_cut(&self, shared: &AllRanks<'_>, build: &SnapshotBuild) -> Option<Vec<EncodedBatch>> {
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
                Some(cut) => record.history.unbroken_after(cut.through)?,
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
    shared: Arc<RelayCore>,
    copies: Vec<(usize, SnapshotCopy)>,
    build: Weak<SnapshotBuild>,
    done: watch::Sender<Option<Built>>,
    endpoint: String,
    oldest: Option<u64>,
    holes: usize,
    unknown_before: u64,
}

impl Drop for PendingCopy {
    fn drop(&mut self) {
        for (index, copy) in self.copies.drain(..) {
            // Dropped after the lock is released.
            let retired = self.shared.rank(index).state.abandon_snapshot(&copy);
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
                let reason = panic_reason(panic.as_ref());
                {
                    let mut shared = self.shared.global();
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
        let mut snapshot = LiveState::new().snapshot();
        while let Some(&(rank_index, _)) = self.copies.first() {
            if self.build.strong_count() == 0 {
                self.shared.global().counts.snapshots_abandoned += 1;
                info!(
                    endpoint = %self.endpoint,
                    steps,
                    "SubscribeKvEvents: every subscriber waiting for the state snapshot left; \
                     its copy is dropped"
                );
                return None;
            }
            let copy = &mut self.copies[0].1;
            let mut record = self.shared.rank(rank_index);
            let hold = Instant::now();
            let (complete, retired) = record.state.copy_snapshot(copy, SNAPSHOT_COPY_STEP);
            longest_hold = longest_hold.max(hold.elapsed());
            // A waiting publisher task or subscribe call takes the lock
            // before the next step; what the step retired is dropped after.
            MutexGuard::unlock_fair(record);
            drop(retired);
            steps += 1;
            if complete {
                let partial = self.copies.remove(0).1.finish();
                snapshot.blocks += partial.blocks;
                snapshot.ranks.extend(partial.ranks);
                snapshot.hybrid_non_main.extend(partial.hybrid_non_main);
                snapshot.window_signals.extend(partial.window_signals);
            }
        }
        snapshot.ranks.sort_by_key(|(rank, _)| *rank);
        snapshot.hybrid_non_main.sort_by_key(|(rank, _)| *rank);
        snapshot.window_signals.sort_by_key(|(rank, _)| *rank);
        let collected = started.elapsed();
        #[cfg(test)]
        if let Some(copied) = SNAPSHOT_COPIED_FOR_TEST.with(std::cell::RefCell::take) {
            copied();
        }
        let Some(build) = self.build.upgrade() else {
            self.shared.global().counts.snapshots_abandoned += 1;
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

enum SnapshotDrain {
    Through(BTreeMap<Option<i32>, u64>),
    /// Never clears; ends when the queued `Live::Restart` or a refill's generation check yields `DATA_LOSS`.
    Restarted,
}

enum SnapshotPhase {
    None,
    Building(Arc<SnapshotBuild>),
    Serving {
        build: Arc<SnapshotBuild>,
        chunks: Arc<SnapshotChunks>,
        next: u32,
    },
    /// Last chunk served; keeps `build` alive until the next poll while holding the drain cursor.
    Served {
        build: Arc<SnapshotBuild>,
        drain: Option<SnapshotDrain>,
    },
    Draining(SnapshotDrain),
}

pub(crate) fn unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

type Item = Result<WireKvEventBatch, Status>;

struct Subscriber {
    snapshot: SnapshotPhase,
    replay: VecDeque<EncodedBatch>,
    /// `replay` holds a lag refill: its batches are old by this subscriber's own delay, so the
    /// refill adds no mark of its own (a batch taken from the engine's replay keeps its mark).
    refilled: bool,
    pending_live: Option<EncodedBatch>,
    rx: broadcast::Receiver<Live>,
    /// A lag refill refuses to bridge across a restart even if a new incarnation filled `history`
    /// past `sent`.
    generation: u64,
    incarnation: u64,
    sent: BTreeMap<Option<i32>, u64>,
    ranks: Vec<i32>,
    shared: Arc<RelayCore>,
    endpoint: String,
    done: bool,
    source: Arc<LoadSourceSlot>,
    source_installed: watch::Receiver<()>,
    engine_closed: Option<watch::Receiver<bool>>,
    engine_closed_checked: bool,
    records_before_first_batch: bool,
    load_tick: Duration,
    heartbeat_interval: Duration,
    heartbeat_backoff: Duration,
    /// A rank's `load_only` batch repeats the rank's last sequence in `sent`.
    clocks: Vec<RankClock>,
    subscribed_at: tokio::time::Instant,
    /// Standing `load_tick` deadline across batches so a busy rank cannot starve other ranks.
    next_tick: Option<tokio::time::Instant>,
    /// Reused timer set to the earlier of `next_tick` and any rank's trailing refresh.
    tick_sleep: Option<Pin<Box<tokio::time::Sleep>>>,
    due: VecDeque<(common::KvEventBatch, Option<tokio::time::Instant>)>,
    /// Alternates biased `select!` order after each due-heartbeat round so slow subscribers still
    /// observe queued live KV events/failures while overdue heartbeats cannot be starved.
    prefer_live: bool,
    sample: u64,
    last_telemetry_at: BTreeMap<Option<i32>, tokio::time::Instant>,
    yield_before_next: bool,
    has_unstamped_buffered: bool,
}

enum Waited {
    Live(Result<Live, broadcast::error::RecvError>),
    Tick(tokio::time::Instant),
    EngineDead,
}

enum RefillRefused {
    Failed(String),
    Restarted(u64),
    Behind,
}

#[expect(clippy::large_enum_variant, reason = "stack return")]
enum Stamped {
    Ready(Option<common::EngineLoad>),
    Deferred,
}

impl Subscriber {
    fn restarted(&mut self, generation: u64) -> Item {
        self.done = true;
        Err(Status::data_loss(format!(
            "SubscribeKvEvents: a publisher in relay {} restarted (incarnation \
             {generation}); resubscribe from zero",
            self.endpoint
        )))
    }

    async fn stamp_rank(&mut self, rank: Option<i32>) -> Stamped {
        if self.source.get().is_none() {
            return Stamped::Ready(None);
        }
        let now = tokio::time::Instant::now();
        let index = self.ranks.iter().position(|&known| Some(known) == rank);
        if let Some(clock) = index.and_then(|i| self.clocks.get_mut(i)) {
            if clock.stamp_gate(now) == StampGate::Skip {
                clock.published();
                clock.schedule_trailing_refresh(now);
                return Stamped::Ready(None);
            }
        }
        if self.has_unstamped_buffered {
            self.has_unstamped_buffered = false;
            yield_for_flush().await;
            return Stamped::Deferred;
        }
        let sample = self.current(index, rank);
        let stamped_at = tokio::time::Instant::now();
        if self.queue_overdue_refreshes(rank).await {
            return Stamped::Deferred;
        }
        if let Some(clock) = index.and_then(|i| self.clocks.get_mut(i)) {
            clock.published();
        }
        let Some(sample) = sample else {
            return Stamped::Ready(None);
        };
        if let Some(clock) = index.and_then(|i| self.clocks.get_mut(i)) {
            if clock.stamp_gate(stamped_at) == StampGate::IfChanged
                && !clock.changed_since_sent(&sample.record, sample.sampled_at)
            {
                clock.schedule_trailing_refresh(now);
                return Stamped::Ready(None);
            }
        }
        let mut record = self.record(rank, sample.record, false, false, stamped_at);
        if let Some(clock) = index.and_then(|i| self.clocks.get_mut(i)) {
            clock.sent(&record, sample.sampled_at, stamped_at);
        }
        if let Some(at) = sample.measured_at {
            record.age_ms = record.age_ms.saturating_add(ceil_millis(at.elapsed()));
        }
        self.yield_before_next = true;
        Stamped::Ready(Some(record))
    }

    fn next_wake(&self, next_tick: tokio::time::Instant) -> tokio::time::Instant {
        self.clocks
            .iter()
            .filter_map(RankClock::trailing_refresh_at)
            .fold(next_tick, tokio::time::Instant::min)
    }

    fn signal_version(&self) -> Option<u64> {
        Some(self.source.get()?.load_signal()?.version())
    }

    fn current(&mut self, index: Option<usize>, rank: Option<i32>) -> Option<LoadSample> {
        // Ahead of the sample: a write that the sample may miss stays unread.
        let version = self.signal_version();
        if let Some(clock) = index.and_then(|i| self.clocks.get_mut(i)) {
            clock.read = version.map(|version| (tokio::time::Instant::now(), version));
        }
        self.source.get()?.load_sample(rank)
    }

    fn record(
        &mut self,
        rank: Option<i32>,
        mut record: common::EngineLoad,
        load_only: bool,
        force_telemetry: bool,
        now: tokio::time::Instant,
    ) -> common::EngineLoad {
        self.sample += 1;
        record.sample = self.sample;
        record.load_only = load_only;
        // Full telemetry also goes once per heartbeat interval during continuous event streams so
        // capacity and fixed counts never starve under sustained load.
        let send_telemetry = force_telemetry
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

    async fn queue_overdue_refreshes(&mut self, exclude_rank: Option<i32>) -> bool {
        let now = tokio::time::Instant::now();
        // Behind a round of records the batch goes next, however often the counts fall.
        let version = self.signal_version().filter(|_| !self.prefer_live);
        if self.source.get().is_none()
            || !self.clocks.iter().zip(&self.ranks).any(|(clock, &rank)| {
                Some(rank) != exclude_rank
                    && (clock.unread(version, now)
                        || clock.trailing_refresh_at().is_some_and(|at| now >= at))
            })
        {
            return false;
        }
        if self.has_unstamped_buffered {
            self.has_unstamped_buffered = false;
            yield_for_flush().await;
        }
        self.queue_due_records(
            tokio::time::Instant::now(),
            false,
            version,
            exclude_rank.as_slice(),
            None,
        );
        self.prefer_live |= !self.due.is_empty();
        !self.due.is_empty()
    }

    fn queue_due_records(
        &mut self,
        now: tokio::time::Instant,
        on_tick: bool,
        version: Option<u64>,
        exclude: &[i32],
        mut refreshed: Option<&mut Vec<i32>>,
    ) {
        for index in 0..self.clocks.len() {
            let Some(&rank) = self.ranks.get(index) else {
                continue;
            };
            if exclude.contains(&rank) {
                continue;
            }
            let trailing_due = self
                .clocks
                .get_mut(index)
                .is_some_and(|clock| clock.take_trailing_refresh_if_due(now));
            let clock = self.clocks.get(index);
            let unread = clock.is_some_and(|clock| clock.unread(version, now));
            if !on_tick && !trailing_due && !unread {
                continue;
            }
            // A gateway that predates `load_records_before_first_batch` would take the rank's first
            // batch for a duplicate of a heartbeat numbered 0, so without it the rank waits.
            let sequence_number = match self.sent.get(&Some(rank)).copied() {
                Some(sequence) => sequence,
                None if self.records_before_first_batch => 0,
                None => continue,
            };
            if let Some(refreshed) = refreshed.as_deref_mut() {
                refreshed.push(rank);
            }
            let Some(sample) = self.current(Some(index), Some(rank)) else {
                if trailing_due {
                    if let Some(clock) = self.clocks.get_mut(index) {
                        clock.schedule_trailing_refresh(tokio::time::Instant::now());
                    }
                }
                continue;
            };
            let (current, sampled_at) = (sample.record, sample.sampled_at);
            let (interval, backoff) = (self.heartbeat_interval, self.heartbeat_backoff);
            let tick_due = on_tick
                && !trailing_due
                && self
                    .clocks
                    .get_mut(index)
                    .is_some_and(|clock| clock.due(&current, sampled_at, now, interval, backoff));
            // A request's end stores no block, so no KV event carries it.
            let clock = self.clocks.get_mut(index);
            let freed = clock.is_some_and(|clock| unread && clock.freed(&current));
            if !tick_due && !trailing_due && !freed {
                continue;
            }
            // The record read for the change check is the one sent: one build per rank and tick.
            let rank_now = tokio::time::Instant::now();
            let record = self.record(Some(rank), current, true, tick_due, rank_now);
            if let Some(clock) = self.clocks.get_mut(index) {
                clock.sent(&record, sampled_at, rank_now);
            }
            let batch = common::KvEventBatch {
                sequence_number,
                timestamp: unix_seconds(),
                events: Vec::new(),
                dp_rank: Some(rank),
                snapshot: None,
                load: Some(record),
                publisher_incarnation: self.incarnation,
                replayed: false,
            };
            self.due.push_back((batch, sample.measured_at));
        }
    }

    fn refresh_engine_closed(&mut self) {
        if !self.engine_closed_checked {
            if let Some(source) = self.source.get() {
                self.engine_closed = source.engine_closed();
                self.engine_closed_checked = true;
            }
        }
    }

    fn fail_engine_dead(&mut self) -> Item {
        self.due.clear();
        self.done = true;
        Err(engine_not_alive())
    }

    fn emit(&mut self, item: WireKvEventBatch) -> Item {
        self.refresh_engine_closed();
        if is_engine_dead(self.engine_closed.as_ref()) {
            return self.fail_engine_dead();
        }
        if matches!(
            &item,
            WireKvEventBatch::PreEncoded { load: None, .. }
                | WireKvEventBatch::Batch(common::KvEventBatch { load: None, .. })
        ) {
            self.has_unstamped_buffered = true;
        }
        Ok(item)
    }

    /// Captures each rank's cursor under the relay locks when the last snapshot chunk is served so
    /// batches queued during the build and chunk drain leave marked `replayed`.
    fn record_snapshot_drain(
        &self,
        cuts: &BTreeMap<Option<i32>, RankCut>,
    ) -> Option<SnapshotDrain> {
        let shared = self.shared.lock_all();
        if shared.generation != self.generation {
            return Some(SnapshotDrain::Restarted);
        }
        let mut through = BTreeMap::new();
        for (&rank, record) in self.ranks.iter().zip(&shared.ranks) {
            let Some(cursor) = record.cursor else {
                continue;
            };
            let key = Some(rank);
            if cuts.get(&key).is_none_or(|cut| cursor > cut.through) {
                through.insert(key, cursor);
            }
        }
        (!through.is_empty()).then_some(SnapshotDrain::Through(through))
    }

    fn finish_serving_snapshot(&mut self) {
        if let SnapshotPhase::Serving { build, .. } =
            std::mem::replace(&mut self.snapshot, SnapshotPhase::None)
        {
            let drain = self.record_snapshot_drain(&build.cuts);
            self.snapshot = SnapshotPhase::Served { build, drain };
        }
    }

    /// Consumes the drain mark for this batch, clearing the rank once its cursor is reached.
    fn take_snapshot_drain_mark(&mut self, dp_rank: Option<i32>, sequence: u64) -> bool {
        match &mut self.snapshot {
            SnapshotPhase::Draining(SnapshotDrain::Restarted) => true,
            SnapshotPhase::Draining(SnapshotDrain::Through(through)) => {
                let Some(&limit) = through.get(&dp_rank) else {
                    return false;
                };
                if sequence < limit {
                    return true;
                }
                through.remove(&dp_rank);
                if through.is_empty() {
                    self.snapshot = SnapshotPhase::None;
                }
                sequence == limit
            }
            SnapshotPhase::None
            | SnapshotPhase::Building(_)
            | SnapshotPhase::Serving { .. }
            | SnapshotPhase::Served { .. } => false,
        }
    }

    fn emit_wire(
        &mut self,
        enc: EncodedBatch,
        load: Option<common::EngineLoad>,
        rep: bool,
    ) -> Item {
        let drained = self.take_snapshot_drain_mark(enc.dp_rank, enc.sequence);
        self.sent.insert(enc.dp_rank, enc.sequence);
        self.prefer_live = false;
        self.emit(WireKvEventBatch::PreEncoded {
            replayed: enc.replayed || rep || drained,
            prefix: enc.wire_bytes(),
            load,
            publisher_incarnation: self.incarnation,
        })
    }

    async fn next(&mut self) -> Option<Item> {
        if self.done {
            return None;
        }
        if self.yield_before_next {
            self.yield_before_next = false;
            yield_for_flush().await;
        }
        loop {
            self.refresh_engine_closed();
            if is_engine_dead(self.engine_closed.as_ref()) {
                return Some(self.fail_engine_dead());
            }
            if let Some((mut batch, measured_at)) = self.due.pop_front() {
                add_queue_age(&mut batch, measured_at);
                self.yield_before_next = true;
                return Some(Ok(WireKvEventBatch::Batch(batch)));
            }
            match &self.snapshot {
                SnapshotPhase::Building(build) => {
                    let build = Arc::clone(build);
                    let mut built = build.built.clone();
                    let outcome = tokio::select! {
                        biased;
                        () = engine_dead(&mut self.engine_closed) => {
                            return Some(self.fail_engine_dead());
                        }
                        Ok(()) = self.source_installed.changed(), if !self.engine_closed_checked => {
                            continue;
                        }
                        waited = built.wait_for(Option::is_some) => match waited {
                            Ok(outcome) => outcome.clone(),
                            Err(_) => None,
                        }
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
                    self.snapshot = SnapshotPhase::Serving {
                        build,
                        chunks,
                        next: 0,
                    };
                    continue;
                }
                SnapshotPhase::Serving { chunks, next, .. } => {
                    let Some(mut chunk) = chunks.chunk(*next) else {
                        debug_assert!(
                            chunks.chunk_count() > 0,
                            "SnapshotChunks always produces at least one chunk"
                        );
                        self.finish_serving_snapshot();
                        continue;
                    };
                    let last = *next + 1 >= chunks.chunk_count();
                    if self.queue_overdue_refreshes(chunk.dp_rank).await {
                        continue;
                    }
                    let Stamped::Ready(load) = self.stamp_rank(chunk.dp_rank).await else {
                        continue;
                    };
                    chunk.publisher_incarnation = self.incarnation;
                    chunk.load = load;
                    self.prefer_live = false;
                    self.sent.insert(chunk.dp_rank, chunk.sequence_number);
                    if last {
                        self.finish_serving_snapshot();
                    } else if let SnapshotPhase::Serving { next, .. } = &mut self.snapshot {
                        *next += 1;
                    }
                    return Some(self.emit(WireKvEventBatch::Batch(chunk)));
                }
                SnapshotPhase::Served { .. } => {
                    if let SnapshotPhase::Served { build, drain } =
                        std::mem::replace(&mut self.snapshot, SnapshotPhase::None)
                    {
                        self.sent
                            .extend(build.cuts.iter().map(|(rank, cut)| (*rank, cut.through)));
                        if let Some(drain) = drain {
                            self.snapshot = SnapshotPhase::Draining(drain);
                        }
                    }
                }
                SnapshotPhase::None | SnapshotPhase::Draining(_) => {}
            }
            if let Some(encoded) = self.replay.pop_front() {
                if self.queue_overdue_refreshes(encoded.dp_rank).await {
                    self.replay.push_front(encoded);
                    continue;
                }
                let Stamped::Ready(load) = self.stamp_rank(encoded.dp_rank).await else {
                    self.replay.push_front(encoded);
                    continue;
                };
                if self.replay.is_empty() {
                    self.replay = VecDeque::new();
                }
                return Some(self.emit_wire(encoded, load, !self.refilled));
            }
            if let Some(batch) = self.pending_live.take() {
                if self.queue_overdue_refreshes(batch.dp_rank).await {
                    self.pending_live = Some(batch);
                    continue;
                }
                match self.stamp_rank(batch.dp_rank).await {
                    Stamped::Ready(load) => return Some(self.emit_wire(batch, load, false)),
                    Stamped::Deferred => {
                        self.pending_live = Some(batch);
                        continue;
                    }
                }
            }
            let waited = if let Some(installed_at) = self.source.installed_at() {
                self.refresh_engine_closed();
                if is_engine_dead(self.engine_closed.as_ref()) {
                    return Some(self.fail_engine_dead());
                }
                let first = self.subscribed_at.max(installed_at) + self.load_tick;
                let next_tick = *self.next_tick.get_or_insert(first);
                let wake = self.next_wake(next_tick);
                let sleep = self
                    .tick_sleep
                    .get_or_insert_with(|| Box::pin(tokio::time::sleep_until(wake)));
                if sleep.deadline() != wake {
                    sleep.as_mut().reset(wake);
                }
                let signal = self.source.get().and_then(|source| source.load_signal());
                let recorded = self.clocks.iter().filter(|c| c.last_record.is_some());
                let moved = loads_moved(signal.as_ref(), recorded.filter_map(|c| c.read).min());
                if self.prefer_live {
                    tokio::select! {
                        biased;
                        () = engine_dead(&mut self.engine_closed) => Waited::EngineDead,
                        received = self.rx.recv() => Waited::Live(received),
                        () = sleep.as_mut() => Waited::Tick(next_tick),
                        () = moved => Waited::Tick(next_tick),
                    }
                } else {
                    tokio::select! {
                        biased;
                        () = engine_dead(&mut self.engine_closed) => Waited::EngineDead,
                        () = sleep.as_mut() => Waited::Tick(next_tick),
                        () = moved => Waited::Tick(next_tick),
                        received = self.rx.recv() => Waited::Live(received),
                    }
                }
            } else {
                tokio::select! {
                    received = self.rx.recv() => Waited::Live(received),
                    Ok(()) = self.source_installed.changed() => continue,
                }
            };
            let received = match waited {
                Waited::EngineDead => return Some(self.fail_engine_dead()),
                Waited::Tick(mut next_tick) => {
                    if self.has_unstamped_buffered {
                        self.has_unstamped_buffered = false;
                        yield_for_flush().await;
                    }
                    let now = tokio::time::Instant::now();
                    let mut refreshed = Vec::new();
                    // A tick reads each rank by itself.
                    let version = self.signal_version().filter(|_| now < next_tick);
                    self.queue_due_records(now, false, version, &[], Some(&mut refreshed));
                    if now >= next_tick {
                        next_tick = now + self.load_tick;
                        self.next_tick = Some(next_tick);
                        self.queue_due_records(now, true, None, &refreshed, None);
                    }
                    let next_wake = self.next_wake(next_tick);
                    if let Some(sleep) = self.tick_sleep.as_mut() {
                        sleep.as_mut().reset(next_wake);
                    }
                    self.prefer_live = !self.due.is_empty() || self.load_tick.is_zero();
                    continue;
                }
                Waited::Live(received) => received,
            };
            match received {
                Ok(Live::Batch(batch)) => {
                    if self
                        .sent
                        .get(&batch.dp_rank)
                        .is_some_and(|&last| batch.sequence <= last)
                    {
                        continue;
                    }
                    self.pending_live = Some(batch);
                    continue;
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
                        let mut shared = self.shared.lock_all();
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
                            self.refilled = true;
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

fn panic_reason(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|reason| (*reason).to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without a message".to_string())
}

/// Runs one rank's task. Nothing else reads that rank's publisher, so a panic fails the whole
/// relay: its streams would otherwise stay open without the rank's batches.
async fn run_or_fail(
    config: Arc<RelayConfig>,
    index: usize,
    shared: Arc<RelayCore>,
    live: broadcast::Sender<Live>,
    prime_request: Arc<Notify>,
    load_source: Arc<LoadSourceSlot>,
) {
    let task = run(
        Arc::clone(&config),
        index,
        Arc::clone(&shared),
        live.clone(),
        prime_request,
        load_source,
    );
    let ended = futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(task)).await;
    if let Err(panic) = ended {
        let rank = config.sources[index].rank;
        let reason = panic_reason(panic.as_ref());
        shared.fail(&live, format!("rank {rank}'s task panicked: {reason}"));
        error!(
            endpoint = %config.sources[index].endpoint,
            rank,
            reason,
            "a rank's KV event task panicked; the relay's subscribers end with FAILED_PRECONDITION"
        );
    }
}

async fn run(
    config: Arc<RelayConfig>,
    index: usize,
    shared: Arc<RelayCore>,
    live: broadcast::Sender<Live>,
    prime_request: Arc<Notify>,
    load_source: Arc<LoadSourceSlot>,
) {
    let source = &config.sources[index];
    let topic = source.topic.as_deref().unwrap_or(&config.topic);
    let socket = match LiveSub::connect(&source.endpoint, topic).await {
        Ok(socket) => {
            shared.global().subscribed += 1;
            socket
        }
        Err(status) => {
            shared.fail(&live, status.message().to_string());
            return;
        }
    };
    let mut reader = LiveReader {
        socket,
        held: VecDeque::new(),
        held_bytes: 0,
        progress: &load_source,
    };
    let mut relay = Relaying {
        config: &config,
        source,
        index,
        shared: &shared,
        live: &live,
        normalizer: Normalizer::from_env(),
        progress: &load_source,
        event_ids: (0, 0),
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
        let (received, told) = tokio::select! {
            received = reader.next() => received,
            () = tokio::time::sleep_until(next_prime), if !primed => {
                primed = reader.read_during(None, relay.prime_from_replay()).await;
                next_prime = tokio::time::Instant::now() + PRIME_RETRY;
                continue;
            }
            () = prime_request.notified(), if source.replay_endpoint.is_some() => {
                if shared.rank(index).cursor.is_none() {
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
            let record = relay.rank();
            (
                record.cursor.is_none(),
                record.admit_live(sequence, startup_clear, payload),
            )
        };
        // Told before a replay below, whose length is not the engine's silence.
        if !told && admission != Admission::Duplicate {
            relay.note_progress();
        }
        if first && admission == Admission::Accept && joined_late(sequence, startup_clear) {
            reader
                .read_during(Some(sequence), relay.recover_start(sequence))
                .await;
            // The replay may have given this sequence too.
            admission = relay.rank().admit_live(sequence, startup_clear, payload);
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
            reader
                .read_during(Some(sequence), relay.recover_gap(from..=to))
                .await;
            // The replay may have run past the live sequence.
            admission = relay.rank().admit_live(sequence, startup_clear, payload);
        }
        match admission {
            Admission::Accept => relay.relay_live(sequence, decoded),
            Admission::Duplicate => {
                let copy = {
                    let mut record = relay.rank();
                    record.counts.live_duplicates += 1;
                    record.live_copy_read(sequence)
                };
                // The live copy of a batch the replay gave back is progress, once per copy.
                if copy && !told {
                    relay.note_progress();
                }
            }
            Admission::Gap { .. } => {}
            Admission::Restart { reason, last } => {
                let generation = shared.restart_rank(&live, index, Some(source.rank));
                let counts = shared.counts();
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
                relay.normalizer = Normalizer::from_env();
                // The SUB re-joins a restarted publisher a moment late too.
                if joined_late(sequence, startup_clear) {
                    reader
                        .read_during(Some(sequence), relay.recover_start(sequence))
                        .await;
                    if relay.rank().admit_live(sequence, startup_clear, payload)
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
    shared: &'a RelayCore,
    live: &'a broadcast::Sender<Live>,
    normalizer: Normalizer,
    progress: &'a LoadSourceSlot,
    event_ids: (u64, u64),
}

impl Relaying<'_> {
    fn rank(&self) -> MutexGuard<'_, RankRecord> {
        self.shared.rank(self.index)
    }

    fn record_start(&self, unknown_before: u64, primed: u64) -> RelayCounts {
        {
            let mut record = self.rank();
            record.counts.unknown_before_start = record
                .counts
                .unknown_before_start
                .saturating_add(unknown_before);
            record.counts.primed_batches += primed;
        }
        self.shared.counts()
    }

    fn relay_live(&mut self, sequence: u64, decoded: Decoded) {
        self.relay_from(sequence, decoded, None);
    }

    /// The load source is told of a live batch before it is relayed, so the load record the batch
    /// carries already counts from it; replayed batches are history, not progress.
    fn note_progress(&self) {
        self.progress.note_engine_progress();
    }

    fn relay(&mut self, sequence: u64, payload: &[u8]) {
        let decoded = decode(payload, sequence);
        self.relay_from(sequence, decoded, Some(PayloadDigest::of(payload)));
    }

    /// The socket's rank wins over the payload's, as in the Python relay: it is what the gateway
    /// keys its cursors by.
    fn relay_from(&mut self, sequence: u64, decoded: Decoded, replayed: Option<PayloadDigest>) {
        let (mut batch, undecodable) = match decoded {
            Decoded::Batch(mut batch) => {
                batch.dp_rank = Some(self.source.rank);
                let mut event_id = self
                    .shared
                    .reserve_event_ids(&mut self.event_ids, batch.events.len() as u64);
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
        batch.replayed = replayed.is_some();
        // Encoded off the lock, so the hold is only the push, the state's apply and the send.
        let encoded = EncodedBatch::new(&batch);
        let log_summary = {
            let mut record = self.rank();
            let live = self.shared.has_subscribers().then(|| encoded.clone());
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
                record.unknown_before = 0;
            }
            record.state.apply(&batch);
            record.counts.relayed += 1;
            if undecodable {
                record.counts.undecodable_batches += 1;
            }
            record.wire = self.normalizer.counts().clone();
            // Sent under this rank's lock, which `subscribe_wire` acquires via `lock_all()` when
            // subscribing and incrementing `active_subscribers`, so streams added before this batch
            // see it in sequence after their history or snapshot cut.
            if let Some(live) = live {
                let _ = self.live.send(Live::Batch(live));
            }
            record.counts.relayed.is_multiple_of(SUMMARY_EVERY_BATCHES)
        };
        if log_summary {
            self.shared.log_summary(self.config.label());
        }
    }

    async fn recover_gap(&mut self, gap: RangeInclusive<u64>) {
        let (from, to) = (*gap.start(), *gap.end());
        self.rank().counts.publisher_gaps += 1;
        let filled = self.fill(gap).await;
        let counts = self.shared.counts();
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
        let filled = self.fill(0..=first_seen - 1).await;
        let counts = self.record_start(filled.unknown_before, 0);
        if filled.lost == 0 {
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
                lost = filled.lost,
                unknown_before = filled.unknown_before,
                ?counts,
                "KV event relay joined a publisher already counting and its replay did not \
                 cover every batch before"
            );
        }
    }

    /// `true` once the replay answered (an empty buffer included), `false` to be asked again. Pages
    /// cut short after the first still settle the start: a later page may come from a restarted
    /// engine, so the rest is filled as the gap before the next live batch. A roll between pages is
    /// not marked lost at once, since the live socket may still hold what it skipped; until that
    /// batch comes, the record ends where the pages stopped.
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
                        let generation =
                            self.shared
                                .restart_rank(self.live, self.index, Some(self.source.rank));
                        let counts = self.shared.counts();
                        warn!(
                            endpoint = %self.source.endpoint,
                            rank = self.source.rank,
                            sequence = prev_seq,
                            generation,
                            ?counts,
                            "KV event publisher restarted between start replay pages; dropping \
                             stale prefix"
                        );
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
                let cleared = {
                    let mut global = self.shared.global();
                    let mut record = self.rank();
                    if record.cursor.is_some() {
                        // A live batch got in first and settled the start.
                        return true;
                    }
                    unknown_before > 0
                        && global.lose_range(&mut record, Some(self.source.rank), 0, head - 1)
                };
                if cleared {
                    self.normalizer.clear_gap_blocks(Some(self.source.rank));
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
            if self.rank().cursor.is_some() {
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
        let counts = self.record_start(unknown_before, taken);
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

    /// Relays what the replay returns up to the gap's end; anything missing becomes holes.
    async fn fill(&mut self, gap: RangeInclusive<u64>) -> Filled {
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
                    }
                    if expected < sequence {
                        filled.lost = filled.lost.saturating_add(sequence - expected);
                        self.lose(expected, sequence - 1);
                    }
                    self.relay(sequence, &payload);
                    filled.recovered += 1;
                    expected = sequence + 1;
                }
            }
        }
        filled.unknown_before =
            first_known.map_or_else(|| (to - from).saturating_add(1), |first| first - from);
        if expected <= to {
            filled.lost = filled
                .lost
                .saturating_add((to - expected).saturating_add(1));
            self.lose(expected, to);
        }
        self.rank().counts.gap_batches_recovered += filled.recovered;
        filled
    }

    /// `from..=to` passed without batches: holes in the rank's window.
    fn lose(&mut self, from: u64, to: u64) {
        let dp_rank = Some(self.source.rank);
        let cleared = {
            let mut global = self.shared.global();
            let mut record = self.rank();
            global.lose_range(&mut record, dp_rank, from, to)
        };
        if cleared {
            self.normalizer.clear_gap_blocks(dp_rank);
        }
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
    deadline: tokio::time::Instant,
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
            deadline: tokio::time::Instant::now() + timeout * REPLAY_BUDGET_TIMEOUTS,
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
        if tokio::time::Instant::now() >= self.deadline {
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
    deadline: tokio::time::Instant,
    timeout: Duration,
    idle: Duration,
) -> Result<(Vec<(u64, Vec<u8>)>, PageEnd), String> {
    let left = || deadline.saturating_duration_since(tokio::time::Instant::now());
    let mut session = ReplaySession::open(endpoint, from, timeout, deadline).await?;
    let mut batches: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut expected = from;
    loop {
        let wait = if batches.is_empty() { timeout } else { idle }.min(left());
        if wait.is_zero() {
            return Ok((batches, PageEnd::Open));
        }
        let reply = match tokio::time::timeout(wait, session.recv()).await {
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
        if sequence == &END_SEQUENCE[..] {
            return Ok((batches, PageEnd::Marker));
        }
        if sequence.len() != 8 {
            return Err(format!("malformed replay sequence from {endpoint}"));
        }
        let sequence = low64_big_endian(sequence);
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

enum RawFrames {
    Zmq(ZmqMessage),
    #[cfg(any(test, feature = "test-util"))]
    Custom(FrameMessage),
}

impl RawFrames {
    fn len(&self) -> usize {
        match self {
            Self::Zmq(message) => message.len(),
            #[cfg(any(test, feature = "test-util"))]
            Self::Custom(frames) => frames.len(),
        }
    }

    fn get(&self, index: usize) -> Option<&[u8]> {
        match self {
            Self::Zmq(message) => message.get(index).map(AsRef::as_ref),
            #[cfg(any(test, feature = "test-util"))]
            Self::Custom(frames) => frames.get(index).map(AsRef::as_ref),
        }
    }

    fn bytes(&self) -> usize {
        (0..self.len())
            .filter_map(|index| self.get(index))
            .map(<[u8]>::len)
            .sum()
    }

    fn sequence(&self) -> Option<u64> {
        split_frames(self).map(|(sequence, _)| sequence)
    }
}

type Received = Result<RawFrames, String>;

/// A rank's live socket and what was read off it during a replay, handed out in order after it.
struct LiveReader<'a> {
    socket: LiveSub,
    held: VecDeque<(Received, bool)>,
    held_bytes: usize,
    progress: &'a LoadSourceSlot,
}

impl LiveReader<'_> {
    /// The next message, and whether its progress was told when it was read.
    async fn next(&mut self) -> (Received, bool) {
        if !self.held.is_empty() {
            // Before the pop: a caller that drops this future while it waits loses no message.
            consume_budget().await;
        }
        if let Some((received, told)) = self.held.pop_front() {
            self.held_bytes -= received.as_ref().map_or(0, RawFrames::bytes);
            return (received, told);
        }
        (self.socket.recv().await, false)
    }

    /// Runs `replay` to its end and reads the live socket meanwhile; `after` is the live sequence
    /// that asked for it. Past the bounds or an error, messages stay on the socket.
    async fn read_during<T>(&mut self, after: Option<u64>, replay: impl Future<Output = T>) -> T {
        let mut replay = pin!(replay);
        // At or below it a sequence is a repeat or a restart, told when its admission says which.
        let mut highest = self
            .held
            .iter()
            .filter_map(|(held, _)| held.as_ref().ok()?.sequence())
            .chain(after)
            .max();
        loop {
            let room = !matches!(self.held.back(), Some((Err(_), _)))
                && self.held.len() < LIVE_CHANNEL
                && self.held_bytes < HELD_LIVE_BYTES;
            tokio::select! {
                biased;
                done = &mut replay => return done,
                received = self.socket.recv(), if room => {
                    let mut told = false;
                    if let Ok(message) = &received {
                        self.held_bytes += message.bytes();
                        let sequence = message.sequence();
                        told = sequence > highest;
                        if told {
                            highest = sequence;
                            self.progress.note_engine_progress();
                        }
                    }
                    self.held.push_back((received, told));
                }
            }
        }
    }
}

enum LiveSub {
    Zmq(SubSocket),
    #[cfg(any(test, feature = "test-util"))]
    Custom(Box<dyn SubFrameStream>),
}

impl LiveSub {
    async fn connect(endpoint: &str, topic: &str) -> Result<Self, Status> {
        #[cfg(any(test, feature = "test-util"))]
        if let Ok(transport) = TASK_TRANSPORT.try_with(Arc::clone) {
            return transport
                .subscribe(endpoint, topic)
                .await
                .map(Self::Custom)
                .map_err(|status| {
                    Status::failed_precondition(format!(
                        "SubscribeKvEvents: could not subscribe to {endpoint}: {}",
                        status.message()
                    ))
                });
        }
        connect(endpoint, topic).await.map(Self::Zmq)
    }

    async fn recv(&mut self) -> Received {
        match self {
            Self::Zmq(socket) => socket
                .recv()
                .await
                .map(RawFrames::Zmq)
                .map_err(|error| error.to_string()),
            #[cfg(any(test, feature = "test-util"))]
            Self::Custom(stream) => stream.recv().await.map(RawFrames::Custom),
        }
    }
}

enum ReplaySession {
    Zmq(DealerSocket),
    #[cfg(any(test, feature = "test-util"))]
    Custom(Box<dyn ReplayFrameStream>),
}

impl ReplaySession {
    async fn open(
        endpoint: &str,
        from: u64,
        timeout: Duration,
        deadline: tokio::time::Instant,
    ) -> Result<Self, String> {
        let left = || deadline.saturating_duration_since(tokio::time::Instant::now());
        #[cfg(any(test, feature = "test-util"))]
        if let Ok(transport) = TASK_TRANSPORT.try_with(Arc::clone) {
            return match tokio::time::timeout(
                timeout.min(left()),
                transport.open_replay(endpoint, from),
            )
            .await
            {
                Ok(Ok(stream)) => Ok(Self::Custom(stream)),
                Ok(Err(error)) => Err(format!("could not open replay {endpoint}: {error}")),
                Err(_) => Err(format!("could not open replay {endpoint} in time")),
            };
        }
        let mut dealer = DealerSocket::new();
        match tokio::time::timeout(timeout.min(left()), dealer.connect(endpoint)).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                return Err(format!("could not connect to replay {endpoint}: {error}"))
            }
            Err(_) => return Err(format!("could not connect to replay {endpoint} in time")),
        }
        let mut request = ZmqMessage::from(Vec::new());
        request.push_back(from.to_be_bytes().to_vec().into());
        match tokio::time::timeout(left(), dealer.send(request)).await {
            Ok(Ok(())) => Ok(Self::Zmq(dealer)),
            Ok(Err(error)) => Err(format!(
                "could not send the replay request to {endpoint}: {error}"
            )),
            Err(_) => Err(format!(
                "could not send the replay request to {endpoint} in time"
            )),
        }
    }

    async fn recv(&mut self) -> Result<RawFrames, String> {
        match self {
            Self::Zmq(dealer) => dealer
                .recv()
                .await
                .map(RawFrames::Zmq)
                .map_err(|error| error.to_string()),
            #[cfg(any(test, feature = "test-util"))]
            Self::Custom(stream) => stream.recv().await.map(RawFrames::Custom),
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

fn split_frames(message: &RawFrames) -> Option<(u64, &[u8])> {
    let sequence = message.get(1)?;
    let payload = message.get(2)?;
    Some((low64_big_endian(sequence), payload))
}

#[cfg(test)]
#[path = "../tests/unit/kv_events/golden.rs"]
pub(crate) mod golden;

#[cfg(test)]
#[path = "../tests/unit/kv_events/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../tests/unit/kv_events/sequence_overflow_tests.rs"]
mod sequence_overflow_tests;

#[cfg(test)]
#[path = "../tests/unit/kv_events/rank_panic_tests.rs"]
mod rank_panic_tests;

#[cfg(test)]
#[path = "../tests/unit/kv_events/per_rank_live_state.rs"]
mod per_rank_live_state;
