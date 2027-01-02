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

/// A same-key replacement is a new id, and every replica derives the same id from the same facts;
/// never `0`, which reads as absent wherever an id travels.
pub fn identity(key: &str, incarnation: u64) -> WorkerId {
    identity_of(fingerprint(key.as_bytes()), incarnation)
}

/// [`identity`] from the key's fingerprint, for a caller that holds it already (one pass over the
/// URL gives the id and the row's placement key).
pub fn identity_of(fingerprint: u64, incarnation: u64) -> WorkerId {
    let id = fingerprint ^ incarnation.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    WorkerId(if id == 0 { 1 } else { id })
}

/// The lifecycle state of a row, as the prober drives it. Only `Ready` is routable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WorkerStatus {
    #[default]
    Pending,
    Ready,
    NotReady,
    Failed,
    Draining,
}

/// The prober's settings for one worker, from its registration (the row's own, else the
/// deployment's defaults).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HealthPolicy {
    /// Consecutive failed probes before a ready worker leaves rotation;
    /// three times as many fail it.
    pub failure_threshold: u32,
    pub success_threshold: u32,
    pub check_interval_ms: u32,
    pub timeout_ms: u32,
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

/// A named field overrides the matching binding's value whether its block is on or off; `None`
/// takes the binding's, and the store holds no default of its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overload {
    pub kv_usage_permille: Option<u16>,
    pub waiting_requests: Option<u32>,
}

/// How a worker's signals reach its host (the row's `signals`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Signals {
    pub events: bool,
    pub loads: bool,
    pub scrape_interval_ms: u32,
}

/// From where a worker is reachable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reachability {
    #[default]
    Any,
    Gateway(GatewayId),
}

/// The HTTP version a worker answered on a clear-text URL, as the registration that probed it
/// found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum HttpVersion {
    #[default]
    Unknown,
    Http11,
    Http2,
}

/// What a worker's registration states about it; its row keeps these facts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkerFacts {
    pub key: String,
    /// One value for every rank of a data-parallel engine (its one subscription), else `key`.
    pub engine: String,
    pub incarnation: u64,
    pub role: Role,
    pub wire_modes: WireModes,
    pub engine_kind: String,
    pub models: Vec<String>,
    pub dp_rank: u16,
    pub dp_size: u16,
    pub labels: BTreeMap<String, String>,
    pub zone: Option<String>,
    pub pairing: Option<Arc<PairingDescriptor>>,
    pub encode: EncodeOffer,
    pub vision: bool,
    pub max_running: Option<u32>,
    pub kv_block_size: Option<u32>,
    pub bootstrap_port: Option<u16>,
    pub priority: i32,
    pub reachable_from: Reachability,
    pub signals: Signals,
    pub health: HealthPolicy,
    pub overload: Overload,
    pub drain_settle_secs: Option<u32>,
    pub demand_facts: DemandFacts<()>,
    pub http_version: HttpVersion,
    /// On a row a gateway follows, the number its controller gives the row's
    /// runtime over its transport (`told_rows::followed_row`); `0` elsewhere.
    pub wire_number: u32,
}

const URL_BYTES: usize = 2_048;
const LABEL_KEY_BYTES: usize = 128;
pub(crate) const DISCOVERED_WINDOW_LABEL: &str = "smg.internal/discovered_window";
#[cfg(any(feature = "worker-host", feature = "controller"))]
pub(crate) const WINDOW_LABEL_KEYS: [&str; 2] = ["max_num_seqs", "max_running_requests"];

#[cfg(feature = "controller")]
pub(crate) fn discovered_window_code(l: &BTreeMap<String, String>) -> u32 {
    let p = l
        .get(DISCOVERED_WINDOW_LABEL)
        .and_then(|s| s.split_once('='));
    match p.filter(|(k, v)| l.get(*k).map(String::as_str) == Some(*v)) {
        Some(("max_num_seqs", _)) => 1,
        Some(("max_running_requests", _)) => 2,
        _ => 0,
    }
}

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) fn restore_discovered(l: &mut BTreeMap<String, String>, code: u32) {
    let k = match code {
        1 => "max_num_seqs",
        2 => "max_running_requests",
        _ => return,
    };
    if let Some(v) = l.get(k).filter(|v| !v.is_empty()) {
        l.insert(DISCOVERED_WINDOW_LABEL.to_owned(), format!("{k}={v}"));
    }
}

#[cfg(feature = "controller")]
pub(crate) fn clear_stale_discovered(
    before: &BTreeMap<String, String>,
    after: &mut BTreeMap<String, String>,
    set: &std::collections::HashMap<String, String>,
    removed: &[String],
) {
    let Some((k, _)) = before
        .get(DISCOVERED_WINDOW_LABEL)
        .and_then(|s| s.split_once('='))
    else {
        return;
    };
    fn win(m: &BTreeMap<String, String>) -> Option<(&'static str, &str)> {
        WINDOW_LABEL_KEYS.into_iter().find_map(|key| {
            let v = m.get(key)?;
            v.parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .map(|_| (key, v.as_str()))
        })
    }
    if set.contains_key(k) || removed.iter().any(|r| r == k) || win(before) != win(after) {
        after.remove(DISCOVERED_WINDOW_LABEL);
    }
}

impl WorkerFacts {
    pub const URL_BYTES: usize = URL_BYTES;
    /// The most bytes a name may hold: a runtime, a zone or a model id.
    pub const NAME_BYTES: usize = 256;
    pub const LABEL_KEY_BYTES: usize = LABEL_KEY_BYTES;
    pub const LABEL_VALUE_BYTES: usize = 4_096;
    pub const LABELS: usize = 128;

    /// The order is a fact of its own (a row's events are indexed under its first model), and a
    /// reorder alone is no other worker.
    pub(crate) fn same_models(&self, other: &Self) -> bool {
        fn named(models: &[String]) -> Vec<&str> {
            let mut ids: Vec<&str> = models.iter().map(String::as_str).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        }
        self.models == other.models || named(&self.models) == named(&other.models)
    }

    /// Each fact is named here, so a fact that a row gains is decided here before the crate builds.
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
    Unmoved,
    InPlace,
    Another,
}

impl WorkerFacts {
    /// The facts carry the standing row's incarnation (the asking write copies it first): another
    /// number is never `Unmoved`.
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

pub(super) fn same_worker(old: &WorkerFacts, new: &WorkerFacts) -> bool {
    old.role == new.role && old.same_models(new) && old.wire_modes == new.wire_modes
}

/// A row's maker moves no revision and is no part of the facts; a caller that is not a row's maker
/// changes nothing of the row at the membership door.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Registrant {
    #[default]
    Control,
    Provider(Arc<ProviderKey>),
}

impl Registrant {
    /// The most bytes a provider's name may hold: a label key's bound.
    pub const NAME_BYTES: usize = LABEL_KEY_BYTES;
    /// The most bytes a provider's key for one worker may hold: a URL's bound.
    pub const KEY_BYTES: usize = URL_BYTES;

    /// The key may hold an address with a credential: no refusal, log line or metric label carries
    /// it, and a key past its bound is refused, never shortened, since two shortened keys can meet.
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

/// The wire lets a hop join a key's entries into one value with a comma between them, so a comma is
/// two names.
#[inline]
pub fn token(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_graphic() && byte != b',')
}

/// Why a provider's name and key make no maker: the part that breaks its rule, with the rule as a
/// refusal says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ProviderKeyError {
    #[error("{0}")]
    Provider(&'static str),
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
    pub fn provider(&self) -> &str {
        &self.provider
    }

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
    pub overloaded: bool,
    pub revision: u64,
    pub admitted_at: Instant,
    pub maker: Registrant,
}

/// The facts of a row a patch (`PatchWorker`) may change; a field left `None` is kept.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkerPatch {
    pub labels: Option<BTreeMap<String, String>>,
    pub priority: Option<i32>,
    pub overload: Option<Overload>,
}

/// What a membership write produced: the event `WatchWorkers` carries to the gateways and the
/// replication stream to the standbys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MembershipChange {
    Registered {
        id: WorkerId,
    },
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
        overloaded: bool,
    },
    Relabelled {
        id: WorkerId,
    },
    Resized {
        id: WorkerId,
    },
}

impl MembershipChange {
    pub(super) fn status_change(self) -> Option<(WorkerId, WorkerStatus, WorkerStatus, bool)> {
        match self {
            Self::StatusChanged {
                id,
                from,
                to,
                overloaded,
            } => Some((id, from, to, overloaded)),
            _ => None,
        }
    }

    /// The engine's membership event for this change; a status change is a health signal, not a
    /// membership event, so it maps to none.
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
