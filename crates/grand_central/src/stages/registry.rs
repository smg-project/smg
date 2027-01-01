//! The stages a build knows by name, built-in, host-added and plugin, in one namespace; the
//! validator resolves every name here, and no decision reads the registry.

use std::{
    convert::Infallible,
    fmt,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

#[cfg(feature = "controller")]
use crate::plugins::shared::Shown;
#[cfg(any(feature = "wasm", feature = "controller"))]
use crate::plugins::shared::{BuildHold, Loaded};
use crate::{
    document::{
        spec::{Needs, PluginFailure, PolicySpec, SpecError, SCORERS},
        MapStructs,
    },
    engine::{
        decision::KEPT,
        framework::{Filter, Picker, Scorer},
    },
    load::signals::{column_named, SignalColumn},
    policies::{
        manual::Manual,
        passthrough::Passthrough,
        power_of_two::{PowerOfTwo, PowerOfTwoCountFirst},
        random::Random,
        round_robin::RoundRobin,
    },
    stages::{
        filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
        pickers::{Best, CountFirst},
    },
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

type Factory<T> = Box<dyn Fn() -> Box<T> + Send + Sync>;

type ScorerFactory =
    dyn Fn(&mut StageBuild<'_>) -> Result<Box<dyn Scorer>, StageError> + Send + Sync;
type ScorerBuild = Build<dyn Scorer, Box<ScorerFactory>>;
pub(crate) type FilterFactory =
    dyn Fn(&mut StageBuild<'_>) -> Result<Box<dyn Filter>, StageError> + Send + Sync;
type FilterBuild = Build<dyn Filter, Box<FilterFactory>>;
pub(crate) type PickerFactory =
    dyn Fn(&mut StageBuild<'_>) -> Result<Box<dyn Picker>, StageError> + Send + Sync;
type PickerBuild = Build<dyn Picker, Box<PickerFactory>>;

#[cfg(feature = "in-process")]
mod claims {
    #[cfg(any(feature = "wasm", feature = "controller"))]
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    use parking_lot::{Mutex, MutexGuard};
    use rustc_hash::FxHashMap;

    type Map = FxHashMap<usize, (Vec<u64>, Vec<u64>)>;

    #[cfg(any(feature = "wasm", feature = "controller"))]
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);

    /// Shared membership claim lineage across live generations and copy engines.
    #[derive(Debug, Default)]
    pub(crate) struct ClaimHub {
        build: Mutex<()>,
        state: Mutex<(Map, Option<Arc<ClaimHub>>)>,
    }

    fn lock_pair<'a, T>(
        a: &'a Mutex<T>,
        b: &'a Mutex<T>,
    ) -> (MutexGuard<'a, T>, MutexGuard<'a, T>) {
        if (std::ptr::from_ref(a) as usize) < (std::ptr::from_ref(b) as usize) {
            (a.lock(), b.lock())
        } else {
            let gb = b.lock();
            (a.lock(), gb)
        }
    }

    impl ClaimHub {
        fn root(mut h: Arc<Self>) -> Arc<Self> {
            loop {
                let next = h.state.lock().1.as_ref().map(Arc::clone);
                let Some(next) = next else { return h };
                h = next;
            }
        }

        #[cfg(any(feature = "wasm", feature = "controller"))]
        fn with_root<R>(hub: &Arc<Self>, f: impl FnOnce(&mut Map) -> R) -> R {
            let mut cur = Arc::clone(hub);
            loop {
                let mut g = cur.state.lock();
                let Some(next) = g.1.as_ref().map(Arc::clone) else {
                    return f(&mut g.0);
                };
                drop(g);
                cur = next;
            }
        }

        pub(crate) fn with_build_lock<R>(hub: &Arc<Self>, f: impl FnOnce(&Arc<Self>) -> R) -> R {
            let mut cur = Arc::clone(hub);
            loop {
                let guard = cur.build.lock();
                let next = cur.state.lock().1.as_ref().map(Arc::clone);
                let Some(next) = next else {
                    return f(&cur);
                };
                drop(guard);
                cur = next;
            }
        }

        pub(crate) fn merge(from: &Arc<Self>, into: &Arc<Self>) {
            loop {
                let (r_from, r_into) = (Self::root(Arc::clone(from)), Self::root(Arc::clone(into)));
                if Arc::ptr_eq(&r_from, &r_into) {
                    return;
                }
                let _b = lock_pair(&r_from.build, &r_into.build);
                let (mut g_from, mut g_into) = lock_pair(&r_from.state, &r_into.state);
                if g_from.1.is_some() || g_into.1.is_some() {
                    continue;
                }
                for (id, (mut live, mut copies)) in std::mem::take(&mut g_from.0) {
                    let dst = g_into.0.entry(id).or_default();
                    dst.0.append(&mut live);
                    dst.1.append(&mut copies);
                }
                g_from.1 = Some(Arc::clone(&r_into));
                return;
            }
        }
    }

    #[cfg(any(feature = "wasm", feature = "controller"))]
    #[derive(Debug)]
    pub(crate) struct MembershipClaim {
        hub: Arc<ClaimHub>,
        plugin_id: usize,
        id: u64,
        live: bool,
    }

    #[cfg(any(feature = "wasm", feature = "controller"))]
    impl MembershipClaim {
        pub(crate) fn is_owner(&self) -> bool {
            self.live
                || ClaimHub::with_root(&self.hub, |m| {
                    m.get(&self.plugin_id)
                        .is_some_and(|e| e.0.is_empty() && e.1.first() == Some(&self.id))
                })
        }
    }

    #[cfg(any(feature = "wasm", feature = "controller"))]
    impl Drop for MembershipClaim {
        fn drop(&mut self) {
            ClaimHub::with_root(&self.hub, |m| {
                if let Some(e) = m.get_mut(&self.plugin_id) {
                    if self.live { &mut e.0 } else { &mut e.1 }.retain(|&h| h != self.id);
                    if e.0.is_empty() && e.1.is_empty() {
                        m.remove(&self.plugin_id);
                    }
                }
            });
        }
    }

    /// Routes plugin membership claims during one spec build into its lineage [`ClaimHub`].
    #[cfg_attr(not(any(feature = "wasm", feature = "controller")), expect(dead_code))]
    pub(crate) enum ClaimTrack {
        Live(Arc<ClaimHub>),
        Copy(Arc<ClaimHub>),
        #[cfg(feature = "controller")]
        ControllerCopy(Arc<ClaimHub>),
    }

    impl ClaimTrack {
        #[cold]
        #[inline(never)]
        pub(crate) fn live() -> (Arc<Self>, Arc<ClaimHub>) {
            let hub = Arc::new(ClaimHub::default());
            (Arc::new(Self::Live(Arc::clone(&hub))), hub)
        }

        #[cfg(any(feature = "wasm", feature = "controller"))]
        pub(crate) fn claim(&self, plugin_id: usize) -> Result<Option<MembershipClaim>, ()> {
            let (hub, live) = match self {
                Self::Live(h) => (h, true),
                Self::Copy(h) => (h, false),
                #[cfg(feature = "controller")]
                Self::ControllerCopy(h) => {
                    return if ClaimHub::with_root(h, |m| {
                        m.get(&plugin_id).is_some_and(|e| !e.0.is_empty())
                    }) {
                        Err(())
                    } else {
                        Ok(None)
                    };
                }
            };
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            ClaimHub::with_root(hub, |m| {
                let e = m.entry(plugin_id).or_default();
                if live { &mut e.0 } else { &mut e.1 }.push(id);
            });
            Ok(Some(MembershipClaim {
                hub: Arc::clone(hub),
                plugin_id,
                id,
                live,
            }))
        }
    }
}

#[cfg(feature = "in-process")]
pub(crate) use claims::*;
#[cfg(feature = "in-process")]
pub(crate) type MembershipClaims = Arc<ClaimHub>;
#[cfg(not(feature = "in-process"))]
pub(crate) struct ClaimTrack;

pub(crate) trait PluginHold {
    fn listens(&self) -> bool;
    fn serves(&self, kind: StageKind) -> bool;
    fn filter(&self, failure: PluginFailure) -> Box<dyn Filter>;
    fn scorer(&self) -> Box<dyn Scorer>;
    fn picker(&self, failure: PluginFailure) -> Box<dyn Picker>;
}

type PluginHolder = Box<dyn Fn(Option<Arc<ClaimTrack>>) -> Box<dyn PluginHold> + Send + Sync>;

enum Build<T: ?Sized, F = Infallible> {
    Typed,
    Factory(Factory<T>),
    With(F),
}

pub(crate) enum Found<T: ?Sized, F = Infallible> {
    Typed,
    Built(Box<T>),
    With(F),
    Kept,
    Misnamed(&'static str),
}

/// The parameters and profile state available to a stage's factory.
pub struct StageBuild<'a> {
    // No field holds the view's header list, so no factory reads it; the keep of a profile's
    // stages across a new header list rests on that (`AppliedSpec::keep_from`).
    written: &'a Map<String, Value>,
    sent_settings: SentSettings,
    sent: &'a mut SentSlot,
    signals: &'a [SignalColumn],
    resolved_signal: bool,
}

impl<'a> StageBuild<'a> {
    pub(crate) fn built<S: ?Sized>(
        written: &'a Map<String, Value>,
        sent_settings: SentSettings,
        sent: &'a mut SentSlot,
        signals: &'a [SignalColumn],
        build: impl FnOnce(&mut Self) -> Result<Box<S>, StageError>,
        needs: impl FnOnce(&S) -> Needs,
    ) -> Result<Box<S>, StageError> {
        let mut context = Self {
            written,
            sent_settings,
            sent,
            signals,
            resolved_signal: false,
        };
        let stage = build(&mut context)?;
        Self::held_to_cells(
            context.resolved_signal,
            needs(&stage),
            "resolve one or leave the need unset",
        )?;
        Ok(stage)
    }

    pub(crate) fn held_to_cells(
        resolved: bool,
        needs: Needs,
        remedy: &'static str,
    ) -> Result<(), StageError> {
        match (resolved, needs.signal_cells) {
            (true, false) => Err(StageError::other(
                "the stage keeps a signal's column: its needs must set signal_cells",
            )),
            (false, true) => Err(StageError::other(format!(
                "the stage's needs set signal_cells and its build resolved no signal: {remedy}"
            ))),
            _ => Ok(()),
        }
    }
}

impl StageBuild<'_> {
    /// The validator removes a scorer's `weight` from the map. Put `#[serde(deny_unknown_fields)]`
    /// on `T`, or a misspelled parameter is ignored. A struct in `T` reads from a map alone (lists
    /// are refused; tuples still read lists). Types buffered through serde's `Content`
    /// (`#[serde(untagged)]`, `flatten`, internally tagged enums) bypass this rule unless they
    /// implement a map-only `Deserialize` visitor.
    pub fn params<T: DeserializeOwned>(&self) -> Result<T, StageError> {
        T::deserialize(MapStructs(Value::Object(self.written.clone()))).map_err(StageError::from)
    }

    /// The document's parameter map, with a scorer's `weight` removed and every map's keys in
    /// canonical order, whatever order the document wrote them in.
    pub fn written(&self) -> &Map<String, Value> {
        self.written
    }

    /// The profile's count of sends, under its `sent_ttl_ms` and its `sent_report_delay_ms`.
    pub fn dispatch_credit(&mut self) -> Arc<DispatchCredit> {
        profile_sent(self.sent, self.sent_settings)
    }

    /// A stage that keeps a column must set `signal_cells` in its needs, and one that keeps none
    /// must not; the validator refuses either mismatch.
    pub fn signal_column(&mut self, name: &str) -> Result<SignalColumn, StageError> {
        let column = column_named(self.signals, name).ok_or_else(|| {
            StageError::other(format!("{name} is not a signal the document declares"))
        })?;
        self.resolved_signal = true;
        Ok(column.clone())
    }
}

#[derive(Default)]
pub(crate) struct SentSlot {
    pub(crate) asked: Option<Arc<DispatchCredit>>,
    pub(crate) shared: Option<Arc<DispatchCredit>>,
    pub(crate) touched: bool,
}

/// Profiles under one pair of settings share one count: the engine tells every count each send it
/// counts, so two would be told the same sends.
pub(crate) fn profile_sent(slot: &mut SentSlot, settings: SentSettings) -> Arc<DispatchCredit> {
    slot.touched = true;
    let SentSlot { asked, shared, .. } = slot;
    Arc::clone(asked.get_or_insert_with(|| {
        shared
            .clone()
            .unwrap_or_else(|| Arc::new(DispatchCredit::new(settings)))
    }))
}

/// Why a factory refuses what the document wrote.
#[derive(Debug)]
pub struct StageError(StageRefusal);

#[derive(Debug)]
enum StageRefusal {
    Field {
        field: String,
        value: String,
        reason: &'static str,
    },
    Other(String),
}

impl StageError {
    /// Refuses `value` in `field`, with `reason` describing what it must be.
    pub fn bad(field: &str, value: impl fmt::Display, reason: &'static str) -> Self {
        Self(StageRefusal::Field {
            field: field.to_owned(),
            value: value.to_string(),
            reason,
        })
    }

    /// Refuses the stage's parameters in the factory's own words.
    pub fn other(reason: impl Into<String>) -> Self {
        Self(StageRefusal::Other(reason.into()))
    }

    pub(crate) fn at(self, path: &str) -> SpecError {
        match self.0 {
            StageRefusal::Field {
                field,
                value,
                reason,
            } => SpecError::BadField {
                path: format!("{path}.{field}"),
                value,
                reason,
            },
            StageRefusal::Other(reason) => SpecError::BadStage {
                path: path.to_owned(),
                reason,
            },
        }
    }
}

impl From<serde_json::Error> for StageError {
    fn from(error: serde_json::Error) -> Self {
        Self::other(error.to_string())
    }
}

impl fmt::Display for StageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            StageRefusal::Field {
                field,
                value,
                reason,
            } => write!(f, "{field} = {value} is not {reason}"),
            StageRefusal::Other(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for StageError {}

/// What a stage is in a profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StageKind {
    Filter,
    Scorer,
    Picker,
}

impl fmt::Display for StageKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Filter => "filter",
            Self::Scorer => "scorer",
            Self::Picker => "picker",
        })
    }
}

/// A registration the registry refuses.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum StageRegistryError {
    #[error("stage name {name:?} is already a {held}'s")]
    Held { name: &'static str, held: StageKind },
    #[error("the {kind} registered as {name:?} answers the name {answers:?}")]
    Misnamed {
        kind: StageKind,
        name: &'static str,
        answers: &'static str,
    },
    #[error("stage name {name:?} is already a plugin's")]
    HeldByPlugin { name: &'static str },
}

/// The stages a build knows by name: [`Self::builtin`] is the stock set; a host adds its own and
/// hands the registry to [`PolicySpec::validate_in`].
pub struct StageRegistry {
    filters: Vec<(&'static str, FilterBuild)>,
    scorers: Vec<(&'static str, ScorerBuild)>,
    pickers: Vec<(&'static str, PickerBuild)>,
    plugins: Vec<(&'static str, PluginHolder)>,
    #[cfg(feature = "controller")]
    loaded: Vec<(&'static str, Arc<dyn std::any::Any + Send + Sync>)>,
    states_tenants: bool,
    states_hosts: bool,
    finds_share: bool,
    lends_rings: bool,
    keys_by_binding: bool,
    names_profiles: bool,
    names_peers: bool,
    issues_session_ids: bool,
    holds_labels: bool,
    sends_copies: bool,
    holds_requests: bool,
    answers_refusal_blocks: bool,
    counts_worker_load: bool,
    asks_controller: bool,
    follows_first_decisions: bool,
    reads_holders_by_profile: bool,
    states_deciding_places: bool,
    estimates_uncached_tokens: bool,
    states_places_by_frames: bool,
    reads_share: bool,
    judge: Option<Judge>,
    callers: Option<Box<dyn Callers>>,
    /// 0 for the stock stages alone, else a number unique in the process,
    /// renewed at each added stage (`Engine::keep_from`).
    pub(crate) own: u64,
}

type Judge = Box<dyn Fn(&PolicySpec) -> Result<(), SpecError> + Send + Sync>;

/// A question the host does not write answers `None`, so one added later asks nothing of a host
/// written before it.
pub trait Callers: Send + Sync {
    /// Why no request of this host can be of the tenant `id`, or `None` where the host does not
    /// rule it out.
    fn tenant(&self, _id: &str) -> Option<&'static str> {
        None
    }
}

static OWN_TABLES: AtomicU64 = AtomicU64::new(1);

fn of<T: ?Sized + 'static, F>(build: fn() -> Box<T>) -> Build<T, F> {
    Build::Factory(Box::new(build))
}

impl StageRegistry {
    /// The stock build's stages, in the order the spec lists them ([`crate::document::FILTERS`],
    /// [`crate::document::SCORERS`], [`crate::document::PICKERS`]).
    pub fn builtin() -> Self {
        Self {
            filters: vec![
                ("healthy", of(|| Box::new(Healthy))),
                ("not-overloaded", of(|| Box::new(NotOverloaded))),
                ("has-capacity", of(|| Box::new(HasCapacity))),
                ("has-room", of(|| Box::new(HasRoom))),
                ("not-tried", of(|| Box::new(NotTried))),
            ],
            scorers: SCORERS.iter().map(|&name| (name, Build::Typed)).collect(),
            pickers: vec![
                ("best", of(|| Box::new(Best))),
                ("round-robin", of(|| Box::new(RoundRobin::new()))),
                ("random", of(|| Box::new(Random))),
                ("power-of-two", of(|| Box::new(PowerOfTwo))),
                ("count-first", of(|| Box::new(CountFirst))),
                (
                    "power-of-two-count-first",
                    of(|| Box::new(PowerOfTwoCountFirst)),
                ),
                ("passthrough", of(|| Box::new(Passthrough))),
                ("manual", of(|| Box::new(Manual))),
                ("best-with-temperature", Build::Typed),
            ],
            plugins: Vec::new(),
            #[cfg(feature = "controller")]
            loaded: Vec::new(),
            states_tenants: false,
            states_hosts: false,
            finds_share: false,
            lends_rings: false,
            keys_by_binding: false,
            names_profiles: false,
            names_peers: false,
            issues_session_ids: false,
            holds_labels: false,
            sends_copies: false,
            holds_requests: false,
            answers_refusal_blocks: false,
            counts_worker_load: false,
            asks_controller: false,
            follows_first_decisions: false,
            reads_holders_by_profile: false,
            states_deciding_places: false,
            estimates_uncached_tokens: false,
            states_places_by_frames: false,
            reads_share: true,
            judge: None,
            callers: None,
            own: 0,
        }
    }

    /// The host owes each request's tenant, for every plan: `PlaceRequest::tenant` or
    /// `tenant_hash`, or `RequestFacts::tenant` where it makes the facts itself.
    #[must_use]
    pub fn stating_tenants(mut self) -> Self {
        self.states_tenants = true;
        self
    }

    pub(crate) fn states_tenants(&self) -> bool {
        self.states_tenants
    }

    /// The host tells its engine the count of hosts deciding alone (`InProcess::set_hosts`) before
    /// its first request and at each change; until the first count, `share: auto` takes nothing.
    #[must_use]
    pub fn stating_hosts(mut self) -> Self {
        self.states_hosts = true;
        self
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn states_hosts(&self) -> bool {
        self.states_hosts
    }

    /// Standalone host estimates its share from own in-flight over reported running and waiting,
    /// warning once after 30 s below 60% beside shared workers.
    #[must_use]
    pub fn finding_share(mut self) -> Self {
        self.finds_share = true;
        self
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn finds_share(&self) -> bool {
        self.finds_share
    }

    /// Each request a ring places carries the host's ring and its place on it
    /// (`PlaceRequest::ring`, or `RequestFacts::ring` where the host makes the facts itself).
    #[must_use]
    pub fn lending_rings(mut self) -> Self {
        self.lends_rings = true;
        self
    }

    #[cfg(feature = "controller")]
    pub(crate) fn lending_no_rings(mut self) -> Self {
        self.lends_rings = false;
        self
    }

    pub(crate) fn lends_rings(&self) -> bool {
        self.lends_rings
    }

    /// The judge is asked on any thread and more than once a spec; it waits for nothing, takes no
    /// lock a request holds, and a panic is held as the spec's fault.
    #[must_use]
    pub fn judged_by(
        mut self,
        judge: impl Fn(&PolicySpec) -> Result<(), SpecError> + Send + Sync + 'static,
    ) -> Self {
        self.judge = Some(Box::new(judge));
        self
    }

    /// [`Self::judged_by`] for a host handed a catalog another may have judged: the catalog's judge
    /// stays and is asked first, and `judge` only of a document that judge took.
    #[must_use]
    pub fn judged_also_by(
        mut self,
        judge: impl Fn(&PolicySpec) -> Result<(), SpecError> + Send + Sync + 'static,
    ) -> Self {
        let earlier = self.judge.take().unwrap_or_else(|| Box::new(|_| Ok(())));
        self.judged_by(move |document| earlier(document).and_then(|()| judge(document)))
    }

    pub(crate) fn judged(&self, document: &PolicySpec) -> Result<(), SpecError> {
        self.judge.as_ref().map_or(Ok(()), |judge| judge(document))
    }

    /// The registry of a host that says what a caller of its requests can be ([`Callers`]).
    #[must_use]
    pub fn resolving_callers(mut self, callers: impl Callers + 'static) -> Self {
        self.callers = Some(Box::new(callers));
        self
    }

    pub(crate) fn callers(&self) -> Option<&dyn Callers> {
        self.callers.as_deref()
    }

    fn added(&mut self) -> &mut Self {
        self.own = OWN_TABLES.fetch_add(1, Ordering::Relaxed);
        self
    }

    /// The registry of a host whose request key is read by the sources of the binding the request's
    /// facts resolve to, as the placing calls read it.
    #[must_use]
    pub fn keying_by_binding(mut self) -> Self {
        self.keys_by_binding = true;
        self
    }

    pub(crate) fn keys_by_binding(&self) -> bool {
        self.keys_by_binding
    }

    /// The host owes one thing for the word: it hands the profile name to the call that places the
    /// request (`InProcess::place_overriding` or `place_asked_overriding`).
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn naming_profiles(mut self) -> Self {
        self.names_profiles = true;
        self
    }

    pub(crate) fn names_profiles(&self) -> bool {
        self.names_profiles
    }

    /// The host sends each request with the peer that `InProcess::peer_source` answers for it, and
    /// indexes the cache events of the workers that `AppliedSpec::peer_groups` answers groups for.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn naming_peers(mut self) -> Self {
        self.names_peers = true;
        self
    }

    /// The registry without [`Self::naming_peers`], whatever it was handed.
    #[cfg(any(feature = "in-process", feature = "controller"))]
    #[must_use]
    pub fn naming_no_peers(mut self) -> Self {
        self.names_peers = false;
        self
    }

    pub(crate) fn names_peers(&self) -> bool {
        self.names_peers
    }

    /// The registry of a host that issues session ids.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn issuing_session_ids(mut self) -> Self {
        self.issues_session_ids = true;
        self
    }

    pub(crate) fn issues_session_ids(&self) -> bool {
        self.issues_session_ids
    }

    /// The registry of a host that holds a labelled binding's requests to the workers carrying its
    /// labels, deciding every request through the engine over worker lists (`InProcess`).
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn holding_labels(mut self) -> Self {
        self.holds_labels = true;
        self
    }

    pub(crate) fn holds_labels(&self) -> bool {
        self.holds_labels
    }

    /// The registry of a host that sends or places the copies of a `shadow`: a gateway asks
    /// `InProcess::copied_under` at a request's first send and runs a second engine under
    /// [`PolicySpec::for_copies`], and a controller answers `DecideRequest.mirror` from its own.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn sending_copies(mut self) -> Self {
        self.sends_copies = true;
        self
    }

    /// The registry without [`Self::sending_copies`], whatever it was handed.
    #[cfg(any(feature = "in-process", feature = "controller"))]
    #[must_use]
    pub fn sending_no_copies(mut self) -> Self {
        self.sends_copies = false;
        self
    }

    pub(crate) fn sends_copies(&self) -> bool {
        self.sends_copies
    }

    /// The catalog of a host that holds requests: it keeps a request an admission holds, with its
    /// connection, until the request's turn, and asks the engine again with its ticket.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn holding_requests(mut self) -> Self {
        self.holds_requests = true;
        self
    }

    pub(crate) fn holds_requests(&self) -> bool {
        self.holds_requests
    }

    /// The host lends each placing call an empty `PlaceRequest::refusal_block_kept`, answers a
    /// refusal with its block's status and headers, and keeps the cell across a `Turn::Waited`.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn answering_refusal_blocks(mut self) -> Self {
        self.answers_refusal_blocks = true;
        self
    }

    pub(crate) fn answers_refusal_blocks(&self) -> bool {
        self.answers_refusal_blocks
    }

    /// The host tracks each in-flight request on its worker object (`Worker::load`, via
    /// `WorkerLoadGuard`), from dispatch until completion, for every route sharing the worker pool.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn counting_worker_load(mut self) -> Self {
        self.counts_worker_load = true;
        self
    }

    /// The registry without [`Self::counting_worker_load`], whatever it was handed, as for the
    /// standalone controller and a controller-backed gateway.
    #[cfg(any(feature = "in-process", feature = "controller"))]
    #[must_use]
    pub fn counting_no_worker_load(mut self) -> Self {
        self.counts_worker_load = false;
        self
    }

    pub(crate) fn counts_worker_load(&self) -> bool {
        self.counts_worker_load
    }

    /// The catalog of a host that forwards decisions to a standalone controller.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn asking_controller(mut self) -> Self {
        self.asks_controller = true;
        self
    }

    /// The registry without [`Self::asking_controller`], whatever it was handed, as for a local
    /// gateway and the standalone controller.
    #[cfg(any(feature = "in-process", feature = "controller"))]
    #[must_use]
    pub fn asking_no_controller(mut self) -> Self {
        self.asks_controller = false;
        self
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn asks_controller(&self) -> bool {
        self.asks_controller
    }

    /// The registry of a host that asks the engine only through `InProcess`'s placing calls and
    /// what their answers hand on, never through a `RequestMaker` of its own.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn asking_by_placing_calls(self) -> Self {
        self.keying_by_binding()
            .following_first_decisions()
            .reading_holders_by_profile()
            .stating_deciding_places()
            .estimating_uncached_tokens()
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn estimating_uncached_tokens(mut self) -> Self {
        self.estimates_uncached_tokens = true;
        self
    }

    pub(crate) fn estimates_uncached_tokens(&self) -> bool {
        self.estimates_uncached_tokens
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn reading_holders_by_profile(mut self) -> Self {
        self.reads_holders_by_profile = true;
        self
    }

    #[cfg(feature = "controller")]
    pub(crate) fn reading_no_holders_by_profile(mut self) -> Self {
        self.reads_holders_by_profile = false;
        self
    }

    pub(crate) fn reads_holders_by_profile(&self) -> bool {
        self.reads_holders_by_profile
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn stating_deciding_places(mut self) -> Self {
        self.states_deciding_places = true;
        self
    }

    pub(crate) fn states_deciding_places(&self) -> bool {
        self.states_deciding_places
    }

    #[cfg(feature = "controller")]
    pub(crate) fn stating_places_by_frames(mut self) -> Self {
        self.states_places_by_frames = true;
        self.states_deciding_places = false;
        self.estimates_uncached_tokens = true;
        self.counts_worker_load = false;
        self
    }

    pub(crate) fn states_places_by_frames(&self) -> bool {
        self.states_places_by_frames
    }

    /// The registry of a host that asks a pair's decode, decided again, with what the pair's first
    /// decision held.
    #[must_use]
    pub fn following_first_decisions(mut self) -> Self {
        self.follows_first_decisions = true;
        self
    }

    pub(crate) fn follows_first_decisions(&self) -> bool {
        self.follows_first_decisions
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn reading_no_share(mut self) -> Self {
        self.reads_share = false;
        self
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn reads_share(&self) -> bool {
        self.reads_share
    }

    /// Adds a filter under `name`, named by a document as a built-in is.
    pub fn filter<F>(
        &mut self,
        name: &'static str,
        factory: F,
    ) -> Result<&mut Self, StageRegistryError>
    where
        F: Fn() -> Box<dyn Filter> + Send + Sync + 'static,
    {
        self.admit(StageKind::Filter, name, || factory().name())?;
        self.filters.push((name, Build::Factory(Box::new(factory))));
        Ok(self.added())
    }

    /// The factory runs for each place the document names the filter at every validation, dry runs
    /// included; it must have no effect outside the filter it returns.
    pub fn filter_with<F>(
        &mut self,
        name: &'static str,
        build: F,
    ) -> Result<&mut Self, StageRegistryError>
    where
        F: Fn(&mut StageBuild<'_>) -> Result<Box<dyn Filter>, StageError> + Send + Sync + 'static,
    {
        self.free(name)?;
        self.filters.push((name, Build::With(Box::new(build))));
        Ok(self.added())
    }

    /// Adds a scorer under `name`; a document gives it a weight, `{ name: { weight } }`, or names
    /// it bare at weight one.
    pub fn scorer<F>(
        &mut self,
        name: &'static str,
        factory: F,
    ) -> Result<&mut Self, StageRegistryError>
    where
        F: Fn() -> Box<dyn Scorer> + Send + Sync + 'static,
    {
        self.admit(StageKind::Scorer, name, || factory().name())?;
        self.scorers.push((name, Build::Factory(Box::new(factory))));
        Ok(self.added())
    }

    /// The factory runs for each place the document names the scorer at every validation, dry runs
    /// included; it must have no effect outside the scorer it returns.
    pub fn scorer_with<F>(
        &mut self,
        name: &'static str,
        build: F,
    ) -> Result<&mut Self, StageRegistryError>
    where
        F: Fn(&mut StageBuild<'_>) -> Result<Box<dyn Scorer>, StageError> + Send + Sync + 'static,
    {
        self.free(name)?;
        self.scorers.push((name, Build::With(Box::new(build))));
        Ok(self.added())
    }

    /// Adds a picker under `name`; refused when a stage or a plugin holds the name.
    pub fn picker<F>(
        &mut self,
        name: &'static str,
        factory: F,
    ) -> Result<&mut Self, StageRegistryError>
    where
        F: Fn() -> Box<dyn Picker> + Send + Sync + 'static,
    {
        self.admit(StageKind::Picker, name, || factory().name())?;
        self.pickers.push((name, Build::Factory(Box::new(factory))));
        Ok(self.added())
    }

    /// The factory runs for each profile naming the picker at every validation, dry runs included;
    /// it must have no effect outside the picker it returns.
    pub fn picker_with<F>(
        &mut self,
        name: &'static str,
        build: F,
    ) -> Result<&mut Self, StageRegistryError>
    where
        F: Fn(&mut StageBuild<'_>) -> Result<Box<dyn Picker>, StageError> + Send + Sync + 'static,
    {
        self.free(name)?;
        self.pickers.push((name, Build::With(Box::new(build))));
        Ok(self.added())
    }

    /// Adds a loaded plugin under the name it was loaded under; refused when a stage or a plugin
    /// holds the name.
    #[cfg(any(feature = "wasm", feature = "controller"))]
    pub fn plugin<P: Loaded>(&mut self, plugin: &Arc<P>) -> Result<&mut Self, StageRegistryError> {
        let name = plugin.name();
        self.free(name)?;
        #[cfg(feature = "controller")]
        self.loaded.push((name, Arc::<P>::clone(plugin)));
        let plugin = Arc::clone(plugin);
        let hold = move |claims| -> Box<dyn PluginHold> {
            let asked = Arc::clone(&plugin);
            let serves = Box::new(move |kind| asked.serves(kind));
            Box::new(BuildHold(
                plugin.hold(),
                !plugin.observes().is_empty(),
                serves,
                claims,
            ))
        };
        self.plugins.push((name, Box::new(hold)));
        Ok(self.added())
    }

    /// The filters' names: the built-ins in the spec's order, then the added ones in theirs.
    pub fn filters(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.filters.iter().map(|(name, _)| *name)
    }

    /// The scorers' names, ordered as [`Self::filters`] is.
    pub fn scorers(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.scorers.iter().map(|(name, _)| *name)
    }

    /// The pickers' names, ordered as [`Self::filters`] is.
    pub fn pickers(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.pickers.iter().map(|(name, _)| *name)
    }

    /// The plugins' names, in the order the host handed them over.
    pub fn plugins(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.plugins.iter().map(|(name, _)| *name)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn plugins_shown(&self) -> impl Iterator<Item = (&'static str, Option<Shown>)> + '_ {
        self.loaded
            .iter()
            .map(|(name, plugin)| (*name, crate::plugins::shown(&**plugin)))
    }

    pub(crate) fn plugin_hold(
        &self,
        name: &str,
        claims: Option<&Arc<ClaimTrack>>,
    ) -> Option<Box<dyn PluginHold>> {
        let (_, hold) = self.plugins.iter().find(|(held, _)| *held == name)?;
        Some(hold(claims.cloned()))
    }

    fn free(&self, name: &'static str) -> Result<(), StageRegistryError> {
        if self.plugins().any(|held| held == name) {
            return Err(StageRegistryError::HeldByPlugin { name });
        }
        match self.held(name) {
            Some(held) => Err(StageRegistryError::Held { name, held }),
            None => Ok(()),
        }
    }

    fn held(&self, name: &str) -> Option<StageKind> {
        if self.filters().any(|held| held == name) {
            Some(StageKind::Filter)
        } else if self.scorers().any(|held| held == name) {
            Some(StageKind::Scorer)
        } else if self.pickers().any(|held| held == name) {
            Some(StageKind::Picker)
        } else {
            None
        }
    }

    /// The name is checked free before the stage is asked its name, so a held name builds no stage.
    fn admit(
        &self,
        kind: StageKind,
        name: &'static str,
        answers: impl FnOnce() -> &'static str,
    ) -> Result<(), StageRegistryError> {
        self.free(name)?;
        let answers = answers();
        if answers != name {
            return Err(StageRegistryError::Misnamed {
                kind,
                name,
                answers,
            });
        }
        Ok(())
    }

    pub(crate) fn find_filter(&self, name: &str) -> Option<Found<dyn Filter, &FilterFactory>> {
        find(&self.filters, name, Filter::name, Box::as_ref)
    }

    pub(crate) fn find_scorer(&self, name: &str) -> Option<Found<dyn Scorer, &ScorerFactory>> {
        find(&self.scorers, name, Scorer::name, Box::as_ref)
    }

    pub(crate) fn find_picker(&self, name: &str) -> Option<Found<dyn Picker, &PickerFactory>> {
        find(&self.pickers, name, Picker::name, Box::as_ref)
    }
}

/// A held name in [`KEPT`] answers [`Found::Kept`] before any build.
fn find<'a, T: ?Sized, B, F>(
    held: &'a [(&'static str, Build<T, B>)],
    name: &str,
    answers: impl FnOnce(&T) -> &'static str,
    factory_ref: impl FnOnce(&'a B) -> F,
) -> Option<Found<T, F>> {
    let (under, build) = held.iter().find(|(held, _)| *held == name)?;
    if KEPT.contains(&name) {
        return Some(Found::Kept);
    }
    Some(match build {
        Build::Typed => Found::Typed,
        Build::Factory(factory) => {
            let stage = factory();
            match answers(&stage) {
                said if said == *under => Found::Built(stage),
                said => Found::Misnamed(said),
            }
        }
        Build::With(factory) => Found::With(factory_ref(factory)),
    })
}

impl fmt::Debug for StageRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageRegistry")
            .field("filters", &self.filters().collect::<Vec<_>>())
            .field("scorers", &self.scorers().collect::<Vec<_>>())
            .field("pickers", &self.pickers().collect::<Vec<_>>())
            .field("plugins", &self.plugins().collect::<Vec<_>>())
            .field("states_tenants", &self.states_tenants)
            .field("states_hosts", &self.states_hosts)
            .field("finds_share", &self.finds_share)
            .field("lends_rings", &self.lends_rings)
            .field("keys_by_binding", &self.keys_by_binding)
            .field("names_profiles", &self.names_profiles)
            .field("names_peers", &self.names_peers)
            .field("issues_session_ids", &self.issues_session_ids)
            .field("holds_labels", &self.holds_labels)
            .field("sends_copies", &self.sends_copies)
            .field("holds_requests", &self.holds_requests)
            .field("answers_refusal_blocks", &self.answers_refusal_blocks)
            .field("counts_worker_load", &self.counts_worker_load)
            .field("asks_controller", &self.asks_controller)
            .field("follows_first_decisions", &self.follows_first_decisions)
            .field("reads_holders_by_profile", &self.reads_holders_by_profile)
            .field("states_deciding_places", &self.states_deciding_places)
            .field("estimates_uncached_tokens", &self.estimates_uncached_tokens)
            .field("states_places_by_frames", &self.states_places_by_frames)
            .field("reads_share", &self.reads_share)
            .field("judged", &self.judge.is_some())
            .field("resolves_callers", &self.callers.is_some())
            .field("own", &self.own)
            .finish()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/registry/tests.rs"]
mod tests;
