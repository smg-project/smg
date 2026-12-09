//! The membership store: the worker row the handshake produces, the writes
//! that change it and the watch the gateways' pools derive from (design 10.1,
//! the worker records row and `WatchWorkers`).

#![expect(
    clippy::exhaustive_enums,
    clippy::exhaustive_structs,
    reason = "the store's table of worker records leaves the crate, and its types with it"
)]

use std::{collections::BTreeMap, sync::Arc, time::Instant};

use crate::{
    engine::{
        demands::DemandFacts,
        view::{fingerprint, Role, WireModes, WorkerId},
    },
    store::{encoding::EncodeOffer, pairing::PairingDescriptor, GatewayId},
    tracking::lease::Membership,
};

/// The stable identity of a registration: the key (the URL today) and the
/// incarnation the store numbered, so a same-key replacement is a new id and
/// every replica derives the same id from the same facts. Never `0`, which
/// reads as absent wherever an id travels.
pub fn identity(key: &str, incarnation: u64) -> WorkerId {
    identity_of(fingerprint(key.as_bytes()), incarnation)
}

/// [`identity`] from the key's fingerprint, for a caller that holds it
/// already: a host building a candidate row takes one pass over the URL for
/// the id and the row's placement key both.
pub fn identity_of(fingerprint: u64, incarnation: u64) -> WorkerId {
    let id = fingerprint ^ incarnation.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    WorkerId(if id == 0 { 1 } else { id })
}

/// The lifecycle state of a row, as the prober drives it: the registry's
/// status machine. Only `Ready` is routable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WorkerStatus {
    /// Registered, not yet proven healthy; probed until the first pass.
    #[default]
    Pending,
    Ready,
    /// Was ready and fails its probes; kept and probed, it may return.
    NotReady,
    /// A sustained liveness failure; removed when the deployment removes
    /// unhealthy workers, else probed in place.
    Failed,
    /// Leaving: in-flight requests settle, nothing new is placed.
    Draining,
}

/// The prober's settings for one worker, from its registration (the row's
/// own, else the deployment's defaults).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HealthPolicy {
    /// Consecutive failed probes before a ready worker leaves rotation;
    /// three times as many fail it.
    pub failure_threshold: u32,
    /// Consecutive passed probes before a worker returns.
    pub success_threshold: u32,
    pub check_interval_ms: u32,
    pub timeout_ms: u32,
    /// Whether the prober runs at all: a worker with its checks off is
    /// promoted by its connect signal alone.
    pub probes: bool,
}

impl Default for HealthPolicy {
    fn default() -> Self {
        Self {
            failure_threshold: 3,
            success_threshold: 2,
            check_interval_ms: 60_000,
            timeout_ms: 5_000,
            probes: true,
        }
    }
}

/// The overload thresholds a worker's registration names for itself. A
/// field it names stands over the value of the binding that matches the
/// worker's pool, whether that binding's block is switched on or off; a
/// field left `None` takes the binding's. The store holds no default of
/// its own: the spec's is the only one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overload {
    /// KV usage in permille, the mean over the engine's ranks, at or above
    /// which the worker's rows are vetoed.
    pub kv_usage_permille: Option<u16>,
    /// Queued requests, summed over the engine's ranks, at or above which
    /// the worker's rows are vetoed.
    pub waiting_requests: Option<u32>,
}

/// How a worker's signals reach its host (the row's `signals`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Signals {
    /// KV events into the index (an events subscription).
    pub events: bool,
    /// Load records (a records-only subscription when no events are wanted).
    pub loads: bool,
    /// The scrape interval for an engine without a servicer; `0` for none.
    pub scrape_interval_ms: u32,
}

/// From where a worker is reachable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reachability {
    /// Every gateway dials it.
    #[default]
    Any,
    /// A host-local wire: one gateway holds the socket and relays its loads.
    Gateway(GatewayId),
}

/// The HTTP version a worker answered on a clear-text URL, as the
/// registration that probed it found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum HttpVersion {
    /// No registration found one: the worker is dialed over HTTP/1.1.
    #[default]
    Unknown,
    /// HTTP/1.1. The worker answered no HTTP/2 by prior knowledge, or its
    /// registration probed for none.
    Http11,
    /// HTTP/2 by prior knowledge.
    Http2,
}

/// What the registration handshake learned about a worker before its row
/// exists: the workers row of the design, in the host's own words.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkerFacts {
    /// The registration key: the URL a gateway dials, unique per row.
    pub key: String,
    /// The engine the row belongs to, equal for the ranks of one
    /// data-parallel engine and equal to `key` for a single-rank worker: the
    /// subscription is per engine, the rows per rank.
    pub engine: String,
    /// The store's number for this life of the key; a same-key upsert with
    /// another incarnation is a replacement.
    pub incarnation: u64,
    pub role: Role,
    pub wire_modes: WireModes,
    /// The engine family as the handshake named it; empty when unknown.
    pub engine_kind: String,
    /// The model ids the worker serves, aliases resolved.
    pub models: Vec<String>,
    pub dp_rank: u16,
    pub dp_size: u16,
    /// The labels of record: the registration's, over those discovered from
    /// the engine (`policy`, zone, the discovery provenance, the pairing
    /// descriptor's fields). One label stands beside them: the engine's KV
    /// transfer id, `kv_engine_id`, which a registration's door keeps where a
    /// registration in place is silent of it: a worker host's door, and a
    /// served controller's registration call.
    pub labels: BTreeMap<String, String>,
    pub zone: Option<String>,
    /// What the worker offers a prefill-decode partner, when the handshake
    /// learned any of it. A worker host derives its pair classes from it,
    /// with the engine kind as the runtime ([`pairing`](super::pairing)): a
    /// registration hands no class in, and the store derives none. A host
    /// that keeps worker objects reads one fact of the worker object in
    /// its place: the prepared-input contract. The
    /// door drops a blank value and reads a name past its blanks. Behind a
    /// shared pointer: a worker that reports none holds one word for it,
    /// and every copy of a row shares the one its worker reported.
    pub pairing: Option<Arc<PairingDescriptor>>,
    /// The worker's end of the encode handoff, as its registration states
    /// it; the default states none. A worker host derives its encode classes
    /// from it by the engine's rule, with the engine kind as the runtime
    /// ([`EncodeClasses`](crate::engine::EncodeClasses)). The door drops a
    /// blank connector and reads its name past its blanks.
    pub encode: EncodeOffer,
    /// The worker takes images, as its registration states: an encoder
    /// encodes them and a decode attends to them. A request that needs
    /// vision ([`Demands::vision`](crate::engine::demands::Demands::vision)) takes
    /// no other worker, but for a decode that its host holds to no such
    /// bit: a worker host lends a decode of a named runtime other than the
    /// one held to it as a worker that takes images, as a gateway's own
    /// selection reads it. A registration that changes the bit changes the
    /// row in place ([`Self::compare_to_standing`]): the worker keeps its id.
    pub vision: bool,
    /// The engine's admission window (maximum running requests); `None`
    /// when it reports none.
    pub max_running: Option<u32>,
    pub kv_block_size: Option<u32>,
    pub bootstrap_port: Option<u16>,
    pub priority: i32,
    pub reachable_from: Reachability,
    pub signals: Signals,
    pub health: HealthPolicy,
    pub overload: Overload,
    /// The seconds a removal waits behind a drain, where the row states a
    /// window: a control call's registration states any, and a found
    /// worker's is a fact of its row where it is not the default. At the
    /// default a found worker's row keeps the number where the standing
    /// row states it, and states none at a replacement by id. A host that
    /// builds the worker's object from the row gives the object this
    /// window.
    pub drain_settle_secs: Option<u32>,
    /// What the worker states for a request's hard demands beside its
    /// vision ([`DemandFacts`]), in its registering host's own numbers. A
    /// host that states none registers a worker that meets no demand that
    /// reads them, but a demand for a runtime at a controller, which reads
    /// such a row by a number of its own ([`DemandFacts::runtime`]).
    pub demand_facts: DemandFacts,
    /// The HTTP version the worker answered on a clear-text URL, where the
    /// registration that wrote the row probed for one: a controller's own
    /// registration does. A host that builds the worker's object from the
    /// row dials it over HTTP/2 where the row states so and the host's own
    /// clients are built for HTTP/2 upstreams. A row on another wire and a
    /// row under `https://` state none.
    pub http_version: HttpVersion,
    /// The number the controller that told this row gives its runtime over
    /// its transport, on a row a gateway follows: the gateway's watcher
    /// keeps what its controller told. `0` on every other row. No
    /// registration states it, and a controller's own row holds none: a
    /// controller derives the number where it tells a row and where it
    /// decides a request. A host under a controller asks for a request
    /// held to one runtime and transport by the number its followed rows
    /// state.
    pub wire_number: u32,
}

/// The bytes of a URL: the bound of a worker's URL and of a provider's key.
const URL_BYTES: usize = 2_048;
/// The bytes of a label's key: its bound, and the bound of a provider's name.
const LABEL_KEY_BYTES: usize = 128;

impl WorkerFacts {
    /// A URL's bytes.
    pub const URL_BYTES: usize = URL_BYTES;
    /// The bytes of a name: a runtime, a zone, a model id.
    pub const NAME_BYTES: usize = 256;
    /// A label's key, in bytes.
    pub const LABEL_KEY_BYTES: usize = LABEL_KEY_BYTES;
    /// A label's value, in bytes.
    pub const LABEL_VALUE_BYTES: usize = 4_096;
    /// The labels of one row.
    pub const LABELS: usize = 128;

    /// Whether these facts name the models `other` names, in any order and
    /// however often. The order is a fact of its own (a row's events are
    /// indexed under its first model), and a reorder alone is no other
    /// worker.
    pub(crate) fn same_models(&self, other: &Self) -> bool {
        fn named(models: &[String]) -> Vec<&str> {
            let mut ids: Vec<&str> = models.iter().map(String::as_str).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        }
        self.models == other.models || named(&self.models) == named(&other.models)
    }

    /// Whether these facts and `other` state one worker but for its
    /// models and its incarnation: every other fact of the two is equal,
    /// and their labels are alike by `labels`. Each fact is named here, so
    /// a fact that a row gains is decided here before the crate builds.
    #[cfg(feature = "controller")]
    pub(crate) fn alike_but_models(
        &self,
        other: &Self,
        labels: impl FnOnce(&BTreeMap<String, String>, &BTreeMap<String, String>) -> bool,
    ) -> bool {
        let Self {
            key,
            engine,
            incarnation: _,
            role,
            wire_modes,
            engine_kind,
            models: _,
            dp_rank,
            dp_size,
            labels: own,
            zone,
            pairing,
            encode,
            vision,
            max_running,
            kv_block_size,
            bootstrap_port,
            priority,
            reachable_from,
            signals,
            health,
            overload,
            drain_settle_secs,
            demand_facts,
            http_version,
            wire_number,
        } = self;
        *key == other.key
            && *engine == other.engine
            && *role == other.role
            && *wire_modes == other.wire_modes
            && *engine_kind == other.engine_kind
            && *dp_rank == other.dp_rank
            && *dp_size == other.dp_size
            && *zone == other.zone
            && *pairing == other.pairing
            && *encode == other.encode
            && *vision == other.vision
            && *max_running == other.max_running
            && *kv_block_size == other.kv_block_size
            && *bootstrap_port == other.bootstrap_port
            && *priority == other.priority
            && *reachable_from == other.reachable_from
            && *signals == other.signals
            && *health == other.health
            && *overload == other.overload
            && *drain_settle_secs == other.drain_settle_secs
            && *demand_facts == other.demand_facts
            && *http_version == other.http_version
            && *wire_number == other.wire_number
            && labels(own, &other.labels)
    }
}

/// What a registration's facts make of the row that stands under their key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerFactsChange {
    /// The facts are equal.
    Unmoved,
    /// The facts change within the same life.
    InPlace,
    /// The facts start another life.
    Another,
}

impl WorkerFacts {
    /// How these facts change a standing registration under the same key.
    ///
    /// The facts carry the standing row's incarnation, as a registration
    /// laid over the row does: the one write that asks this copies it first.
    /// The facts are compared whole, so facts that state another number are
    /// never `Unmoved`.
    ///
    /// Another life starts where the facts register another worker
    /// (`same_worker`): its role, its wires or its models moved.
    /// The store pays a publication at the write of another life, so a
    /// decision that starts once the write is answered reads none of the old
    /// life's facts. A decision that loaded its publication before the write
    /// still decides over the old life.
    ///
    /// Every other fact changes in place, and so do the two that say which
    /// requests the same worker takes: whether it takes images, and what it
    /// states beside that for a request's hard demands. It is the same
    /// reachable worker. It keeps its id, and with the id what is kept by
    /// it: the work that runs on the worker, its health and a gateway's veto.
    pub fn compare_to_standing(&self, standing: &Self) -> WorkerFactsChange {
        if self == standing {
            WorkerFactsChange::Unmoved
        } else if same_worker(standing, self) {
            WorkerFactsChange::InPlace
        } else {
            WorkerFactsChange::Another
        }
    }
}

/// Whether `new` registers the worker `old` was: its role, its models and
/// its wires. A registration that differs in one is another worker.
pub(super) fn same_worker(old: &WorkerFacts, new: &WorkerFacts) -> bool {
    old.role == new.role && old.same_models(new) && old.wire_modes == new.wire_modes
}

/// Who made a row: the caller whose registration put it there. A row has
/// one maker while its registration stands, through every refresh and every
/// new incarnation of its key. It is what the membership door knows of a
/// row and no fact a registrant states: it moves no revision and is no part
/// of the facts. The door writes it, and a caller that is not a row's maker
/// changes nothing of the row there. Two makers are one where they agree
/// whole.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Registrant {
    /// A control call. Any caller of the control scope changes the row.
    #[default]
    Control,
    /// A provider that finds workers by itself. Its key stands apart from
    /// the row, held once for every copy of it: a copy of the row copies no
    /// string of its maker.
    Provider(Arc<ProviderKey>),
}

impl Registrant {
    /// The bytes of a provider's name: a label key's bound.
    pub const NAME_BYTES: usize = LABEL_KEY_BYTES;
    /// The bytes of a provider's key for one worker: a URL's bound.
    pub const KEY_BYTES: usize = URL_BYTES;

    /// The maker `provider` is for the worker it knows by `key`, or the part
    /// that breaks its rule. The rules are checked here and nowhere else, so
    /// a leader makes no maker its follower refuses.
    ///
    /// The name is one [`token`] of at most [`Self::NAME_BYTES`] bytes, the
    /// form of a principal's stated name: the step that registers for a
    /// provider acts as a principal of that name. A refusal says it as it
    /// stands.
    /// The key is not empty and is at most [`Self::KEY_BYTES`] bytes. It is
    /// the provider's own text and may hold an address with a credential:
    /// no refusal, log line or metric label carries it. A key past its bound
    /// is refused and never shortened, since two shortened keys can meet.
    pub fn provider(
        provider: impl Into<String>,
        key: impl Into<String>,
    ) -> Result<Self, ProviderKeyError> {
        let (provider, key) = (provider.into(), key.into());
        if provider.is_empty() {
            return Err(ProviderKeyError::Provider(
                "a provider's row names its provider",
            ));
        }
        if provider.len() > Self::NAME_BYTES {
            return Err(ProviderKeyError::Provider(
                "a provider's name is at most 128 bytes",
            ));
        }
        if !token(&provider) {
            return Err(ProviderKeyError::Provider(
                "a provider's name is one token of visible ASCII with no comma",
            ));
        }
        if key.is_empty() {
            return Err(ProviderKeyError::Key(
                "a provider's row names its key for the worker",
            ));
        }
        if key.len() > Self::KEY_BYTES {
            return Err(ProviderKeyError::Key(
                "a provider's key is at most 2048 bytes",
            ));
        }
        Ok(Self::Provider(Arc::new(ProviderKey { provider, key })))
    }
}

/// Whether `name` is one token: not empty, every byte visible ASCII (0x21 to
/// 0x7E) and none a comma. A principal's stated name and a provider's name
/// take this form, so one name reads the same in both; each holds its own
/// bound. The wire lets a hop join a key's entries into one value with a
/// comma between them, so a comma is two names.
#[inline]
pub fn token(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_graphic() && byte != b',')
}

/// Why a provider's name and key make no maker: the part that breaks its
/// rule, with the rule as a refusal says it. The words hold neither text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ProviderKeyError {
    /// The provider's name.
    #[error("{0}")]
    Provider(&'static str),
    /// The provider's key for the worker.
    #[error("{0}")]
    Key(&'static str),
}

/// A provider's name with its own key for one worker, each inside its rule:
/// [`Registrant::provider`] alone makes one.
#[derive(Debug, PartialEq, Eq)]
pub struct ProviderKey {
    provider: String,
    key: String,
}

impl ProviderKey {
    /// The provider's name.
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// The provider's own key for the worker.
    pub fn key(&self) -> &str {
        &self.key
    }
}

/// One worker as the store holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkerRow {
    pub id: WorkerId,
    pub facts: WorkerFacts,
    pub status: WorkerStatus,
    /// Counts the row's stated facts: it moves on every write of them (a
    /// registration's refresh, a patch) and on no status change. The guard
    /// a racing write names. The world's writer carries what a member reads
    /// under the view's lists while it stands, so a write of the facts must
    /// move it.
    pub revision: u64,
    /// When the row was created on the host's clock.
    pub admitted_at: Instant,
    /// Who made the row.
    pub maker: Registrant,
}

/// The mutable facts of a row a patch may change (`PatchWorker`; today the
/// replace of a worker's properties); a field left `None` is kept.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkerPatch {
    pub labels: Option<BTreeMap<String, String>>,
    pub priority: Option<i32>,
    pub overload: Option<Overload>,
}

/// What a membership write produced: the event `WatchWorkers` carries to the
/// gateways and the replication stream to the standbys. The engine's
/// lifecycle takes it through [`MembershipChange::as_lifecycle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MembershipChange {
    Registered {
        id: WorkerId,
    },
    /// The same key with a new incarnation: the old id leaves, the new one
    /// enters, runtime state carried over where the registration matches.
    Replaced {
        old: WorkerId,
        new: WorkerId,
    },
    Removed {
        id: WorkerId,
    },
    StatusChanged {
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
    },
    /// The facts of a row changed without a new incarnation.
    Relabelled {
        id: WorkerId,
    },
    /// The worker's data-parallel width changed.
    Resized {
        id: WorkerId,
    },
}

impl MembershipChange {
    /// The engine's membership event for this change; a status change is a
    /// health signal, not a membership event, so it maps to none.
    pub fn as_lifecycle(&self) -> Option<Membership<'static>> {
        Some(match *self {
            Self::Registered { id } => Membership::Added(id),
            Self::Replaced { old, new } => Membership::Replaced { old, new },
            Self::Removed { id } => Membership::Removed(id),
            Self::Relabelled { id } => Membership::Relabelled(id),
            Self::Resized { id } => Membership::Resized(id),
            Self::StatusChanged { .. } => return None,
        })
    }

    /// The row the change is about (the new one of a replacement).
    pub fn id(&self) -> WorkerId {
        match *self {
            Self::Registered { id }
            | Self::Removed { id }
            | Self::StatusChanged { id, .. }
            | Self::Relabelled { id }
            | Self::Resized { id } => id,
            Self::Replaced { new, .. } => new,
        }
    }
}
