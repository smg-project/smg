#![expect(
    clippy::exhaustive_enums,
    clippy::exhaustive_structs,
    reason = "the store's table of worker records leaves the crate, and its types with it"
)]

#[cfg(any(test, feature = "controller"))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::{collections::hash_map::RandomState, fmt, hash::BuildHasher};
#[cfg(any(test, feature = "worker-host"))]
use std::{sync::Arc, time::Instant};

pub use super::workers::WorkerFactsChange;
#[cfg(any(test, feature = "worker-host"))]
use super::workers::{identity, same_worker, MembershipChange, WorkerPatch};
use super::workers::{Registrant, WorkerFacts, WorkerRow, WorkerStatus};
use crate::tracking::LeaseId;

/// The refusal of a write to a row by a caller that did not register the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotRegistrant<'a> {
    Control,
    AnotherKey { provider: &'a str },
    Provider { provider: &'a str },
}

impl fmt::Display for NotRegistrant<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Control => {
                f.write_str("the row was made by a control call: its maker alone changes it")
            }
            Self::AnotherKey { provider } => write!(
                f,
                "the row is provider {provider}'s under another key: that key's caller changes it"
            ),
            Self::Provider { provider } => write!(
                f,
                "the row is provider {provider}'s: its worker is changed at the provider's source"
            ),
        }
    }
}

impl WorkerRow {
    /// Registering over a draining row always starts a new life, so a removal targeting the drained
    /// row misses its successor.
    pub fn compare_new_facts(&self, facts: &WorkerFacts) -> WorkerFactsChange {
        #[cfg(feature = "worker-host")]
        if self.maker == Registrant::Control
            && self.facts.changes_push_endpoint(&facts.labels, true)
        {
            return WorkerFactsChange::Another;
        }
        if self.status == WorkerStatus::Draining {
            WorkerFactsChange::Another
        } else {
            facts.compare_to_standing(&self.facts)
        }
    }

    /// Whether `caller` made the row. Check before writing a standing row.
    pub fn made_by(&self, caller: &Registrant) -> Result<(), NotRegistrant<'_>> {
        if self.maker == *caller {
            return Ok(());
        }
        Err(match (&self.maker, caller) {
            (Registrant::Control, _) => NotRegistrant::Control,
            (Registrant::Provider(found), Registrant::Provider(own))
                if found.provider() == own.provider() =>
            {
                NotRegistrant::AnotherKey {
                    provider: found.provider(),
                }
            }
            (Registrant::Provider(found), _) => NotRegistrant::Provider {
                provider: found.provider(),
            },
        })
    }
}

#[cfg(any(test, feature = "worker-host"))]
impl WorkerRow {
    /// The caller sets the incarnation in `facts`; blank pairing values mean no report.
    pub(crate) fn laid_over(
        mut facts: WorkerFacts,
        standing: Option<&Self>,
        maker: Registrant,
        now: Instant,
    ) -> (MembershipChange, Self) {
        if let Some(descriptor) = facts
            .pairing
            .as_mut()
            .filter(|descriptor| !descriptor.is_normalized())
        {
            Arc::make_mut(descriptor).normalize();
        }
        facts.encode = facts.encode.normalized();
        let Some(standing) = standing else {
            let id = identity(&facts.key, facts.incarnation);
            let row = Self {
                id,
                facts,
                status: WorkerStatus::Pending,
                overloaded: false,
                revision: 1,
                admitted_at: now,
                maker,
            };
            return (MembershipChange::Registered { id }, row);
        };
        if standing.facts.incarnation == facts.incarnation {
            let id = standing.id;
            let change = if standing.facts.dp_size == facts.dp_size {
                MembershipChange::Relabelled { id }
            } else {
                MembershipChange::Resized { id }
            };
            let row = Self {
                id,
                facts,
                status: standing.status,
                overloaded: standing.overloaded,
                revision: standing.revision + 1,
                admitted_at: standing.admitted_at,
                maker: standing.maker.clone(),
            };
            return (change, row);
        }
        let new = identity(&facts.key, facts.incarnation);
        let row = Self {
            id: new,
            status: standing.hands_on(&facts),
            overloaded: false,
            facts,
            revision: 1,
            admitted_at: now,
            maker: standing.maker.clone(),
        };
        let old = standing.id;
        (MembershipChange::Replaced { old, new }, row)
    }

    /// Match the registry's runtime state inheritance.
    pub(super) fn hands_on(&self, facts: &WorkerFacts) -> WorkerStatus {
        #[cfg(feature = "worker-host")]
        if self.maker == Registrant::Control
            && self.facts.changes_push_endpoint(&facts.labels, false)
        {
            return WorkerStatus::Pending;
        }
        if self.status != WorkerStatus::Draining && same_worker(&self.facts, facts) {
            self.status
        } else {
            WorkerStatus::Pending
        }
    }
}

#[cfg(any(test, feature = "worker-host"))]
impl WorkerPatch {
    /// Destructure every field so adding one requires choosing what it changes.
    pub(crate) fn laid_on(self, facts: &mut WorkerFacts) {
        let Self {
            labels,
            priority,
            overload,
        } = self;
        if let Some(labels) = labels {
            facts.labels = labels;
        }
        if let Some(priority) = priority {
            facts.priority = priority;
        }
        if let Some(overload) = overload {
            facts.overload = overload;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactPastBound {
    pub fact: &'static str,
    pub why: &'static str,
}

impl WorkerFacts {
    /// A live gRPC row cannot lend its engine confirmation to a new Push endpoint.
    /// Only an upsert can omit a probe-learned ID without clearing it.
    #[cfg(feature = "worker-host")]
    pub(crate) fn changes_push_endpoint(
        &self,
        labels: &std::collections::BTreeMap<String, String>,
        keep_omitted_id: bool,
    ) -> bool {
        use smg_worker::identity::basic::NIXL_PUSH_CONNECTOR;

        use crate::engine::view::WireModes;

        let pushes = |row: &std::collections::BTreeMap<String, String>| {
            row.get("kv_connector")
                .is_some_and(|value| value == NIXL_PUSH_CONNECTOR)
        };
        self.wire_modes.contains(WireModes::GRPC)
            && (pushes(&self.labels) || pushes(labels))
            && [
                "kv_connector",
                "kv_role",
                "kv_engine_id",
                "nixl_side_channel_host",
                "nixl_side_channel_port",
                "nixl_tp_size",
                "nixl_pp_size",
                "dp_size",
                "data_parallel_size",
            ]
            .into_iter()
            .any(|key| {
                let value = labels.get(key);
                !(keep_omitted_id && key == "kv_engine_id" && value.is_none())
                    && value != self.labels.get(key)
            })
    }

    /// What a row's numbers are charged in [`Self::weight`].
    pub const NUMBERS: usize = 166;
    /// Wire bytes for nondefault hard demand facts at their widest.
    pub const DEMAND_FACTS: usize = 22;
    /// Wire bytes for the image support bit when set.
    pub const VISION: usize = 3;
    /// Wire bytes for a nondefault encode offer with all roles, beside its texts.
    pub const ENCODE: usize = 11;
    /// Maximum wire bytes for a nonzero priority.
    pub const PRIORITY: usize = 7;
    /// Maximum wire bytes for a stated drain window.
    pub const DRAIN_WINDOW: usize = 7;
    /// Wire bytes for a known HTTP version.
    pub const HTTP_VERSION: usize = 3;
    /// What a text is charged beside its own bytes.
    pub const FRAME: usize = 5;
    /// Maximum row weight in bytes, including the maker.
    pub const ROW_BYTES: usize = 16 * 1024;

    /// An upper bound on the row's wire size. A row within [`Self::ROW_BYTES`]
    /// fits a controller's frame, including when a host writes it in process.
    pub fn weight(&self, maker: &Registrant) -> usize {
        let text = |value: &str| value.len() + Self::FRAME;
        let mut bytes =
            Self::NUMBERS + 2 * text(&self.key) + text(&self.engine) + text(&self.engine_kind);
        if self.signals.scrape_interval_ms > 0 {
            bytes += text(&self.engine_kind);
        }
        if self.demand_facts != crate::engine::DemandFacts::default() {
            bytes += Self::DEMAND_FACTS;
        }
        if self.vision {
            bytes += Self::VISION;
        }
        if self.encode != super::EncodeOffer::default() {
            bytes += Self::ENCODE;
            if let Some(connector) = &self.encode.connector {
                bytes += text(connector);
            }
            if let Some(contract) = &self.encode.contract {
                bytes += text(contract);
            }
        }
        if self.priority != 0 {
            bytes += Self::PRIORITY;
        }
        if self.drain_settle_secs.is_some() {
            bytes += Self::DRAIN_WINDOW;
        }
        if self.http_version != super::HttpVersion::Unknown {
            bytes += Self::HTTP_VERSION;
        }
        if let Some(zone) = &self.zone {
            bytes += text(zone);
        }
        for model in &self.models {
            bytes += text(model);
        }
        for (name, value) in &self.labels {
            bytes += text(name) + text(value);
            if name == "policy" {
                bytes += text(value);
            }
        }
        if let Registrant::Provider(found) = maker {
            bytes += text(found.provider()) + text(found.key());
        }
        bytes
    }

    /// Check each fact's own bound, then the size of the row with its maker.
    pub fn bounded(&self, maker: &Registrant) -> Result<(), FactPastBound> {
        let past = |fact, why| Err(FactPastBound { fact, why });
        if self.key.is_empty() {
            return past("key", "a registration names its worker's URL");
        }
        if self.key.len() > Self::URL_BYTES {
            return past("key", "a URL is at most 2048 bytes");
        }
        if blank(&self.key) {
            return past("key", "a URL holds no blank and no control character");
        }
        if self.engine.len() > Self::URL_BYTES {
            return past("engine", "a URL is at most 2048 bytes");
        }
        if blank(&self.engine) {
            return past("engine", "a URL holds no blank and no control character");
        }
        if self.engine_kind.len() > Self::NAME_BYTES {
            return past("engine_kind", "a runtime is at most 256 bytes");
        }
        if blank(&self.engine_kind) {
            return past(
                "engine_kind",
                "a runtime holds no blank and no control character",
            );
        }
        if self
            .models
            .iter()
            .any(|model| model.len() > Self::NAME_BYTES)
        {
            return past("models", "a model id is at most 256 bytes");
        }
        if self
            .models
            .iter()
            .any(|model| model.is_empty() || blank(model))
        {
            return past(
                "models",
                "a model id is not empty and holds no blank and no control character",
            );
        }
        if self
            .zone
            .as_ref()
            .is_some_and(|zone| zone.len() > Self::NAME_BYTES)
        {
            return past("zone", "a zone is at most 256 bytes");
        }
        if self.labels.len() > Self::LABELS {
            return past("labels", "a row holds at most 128 labels");
        }
        for (name, value) in &self.labels {
            if name.len() > Self::LABEL_KEY_BYTES {
                return past("labels", "a label's key is at most 128 bytes");
            }
            if value.len() > Self::LABEL_VALUE_BYTES {
                return past("labels", "a label's value is at most 4096 bytes");
            }
        }
        if self.weight(maker) > Self::ROW_BYTES {
            return past("row", "a row is at most 16384 bytes on the wire");
        }
        Ok(())
    }
}

pub(crate) fn blank(name: &str) -> bool {
    name.chars().any(|c| c.is_whitespace() || c.is_control())
}

const COUNT_BITS: u32 = u64::BITS - LeaseId::TERM_BITS;

/// The bound a base stays below, so that it leaves at least half the counts for writes.
pub const HALF: u64 = 1 << (COUNT_BITS - 1);
const LAST_COUNT: u64 = (1 << COUNT_BITS) - 1;

/// Zero means a part did not fit and must not be registered.
pub fn life(term: u64, base: u64, used: u64) -> u64 {
    if term >= 1 << LeaseId::TERM_BITS || base >= HALF || used >= LAST_COUNT - base {
        return 0;
    }
    (term << COUNT_BITS) | (base + used + 1)
}

/// Only new lives spend counts. The registration lock covers the capacity
/// check and every rank, so status writes and restores cannot spend a reservation.
#[cfg(any(test, feature = "controller"))]
pub(crate) struct Incarnations {
    last: AtomicU64,
}

#[cfg(any(test, feature = "controller"))]
impl Incarnations {
    pub(crate) fn after(last: u64) -> Self {
        Self {
            last: AtomicU64::new(last),
        }
    }

    fn first(&self, term: u64, base: u64) -> Option<u64> {
        let start = life(term, base, 0);
        let next = self.last.load(Ordering::Relaxed).checked_add(1)?.max(start);
        (start != 0 && next >> COUNT_BITS == term).then_some(next)
    }

    pub(crate) fn fits(&self, term: u64, base: u64, count: u64) -> bool {
        count == 0
            || self
                .first(term, base)
                .is_some_and(|first| count <= LAST_COUNT - (first & LAST_COUNT) + 1)
    }

    pub(crate) fn next(&self, term: u64, base: u64) -> Option<u64> {
        let next = self.first(term, base)?;
        self.last.store(next, Ordering::Relaxed);
        Some(next)
    }
}

/// Share one draw across all registration doors in a run.
pub fn base() -> u64 {
    RandomState::new().hash_one(0u8) % HALF
}

#[cfg(test)]
#[path = "../../tests/unit/store/membership/tests.rs"]
mod tests;
