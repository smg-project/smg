//! The stages a build knows by name: the stock filters, scorers and
//! pickers, the ones a host adds in code, and the plugins it loaded
//! (`StageRegistry::plugin`), in one namespace. A spec names a stage; the
//! validator resolves every name here, once, when the spec becomes an
//! engine. No decision reads the registry.
//!
//! - A built-in whose parameters are a struct of the spec (every scorer,
//!   the `best-with-temperature` picker) is built by the validator from
//!   what the spec wrote.
//! - A factory with no parameters builds at registration, to check its
//!   name, and again for each use during validation; one with parameters
//!   builds during validation from each entry that names it. A build that
//!   answers another name than the registered one refuses the registration
//!   or the spec.
//! - A host's stage under a name the engine refuses requests under is
//!   taken, but the validator refuses a spec that names it
//!   ([`SpecError::BadStage`]), and no factory builds during validation.
//! - Each validated policy owns its stages.
//! - A stage in code is trusted as a built-in is: no sandbox, no budget. A
//!   policy that must change without a rebuild is a plugin.
//! - A spec states no plugin source: it can name only what the registry
//!   holds.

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
    document::spec::{Needs, PluginFailure, PolicySpec, SpecError, SCORERS},
    engine::{
        decision::KEPT,
        framework::{Filter, Picker, Scorer},
    },
    load::{
        load_report_reader::LoadReportReader,
        signals::{column_named, SignalColumn},
    },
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

/// Builds one stage: once at its registration, then once for each place a
/// document names it in each engine. Under a name the engine refuses under
/// ([`KEPT`]) no place of a document builds it.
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

/// One engine build's hold on a plugin the catalog holds, whatever the
/// plugin's kind: the stage of each place the build's document names the
/// plugin at. A filter and a picker fail as the document's word says. A
/// scorer has no such word: it scores flat under either.
pub(crate) trait PluginHold {
    /// Whether the plugin's row lists a lifecycle event. A scorer's stage
    /// or a picker's is told the events, and a filter's is told none.
    fn listens(&self) -> bool;
    /// Whether the plugin said, when it was loaded, that it serves a stage
    /// of `kind`.
    fn serves(&self, kind: StageKind) -> bool;
    fn filter(&self, failure: PluginFailure) -> Box<dyn Filter>;
    fn scorer(&self) -> Box<dyn Scorer>;
    fn picker(&self, failure: PluginFailure) -> Box<dyn Picker>;
}

/// Takes one build's hold on a plugin: once for each validation of a
/// document that names the plugin.
type PluginHolder = Box<dyn Fn() -> Box<dyn PluginHold> + Send + Sync>;

/// How a held name becomes a stage.
enum Build<T: ?Sized, F = Infallible> {
    /// By the validator, from the parameters the document writes under the
    /// name.
    Typed,
    /// By its factory.
    Factory(Factory<T>),
    /// By its factory, once the validator has read the parameters.
    With(F),
}

/// What the validator gets for a name the catalog holds.
pub(crate) enum Found<T: ?Sized, F = Infallible> {
    /// A built-in with typed parameters: the validator builds it.
    Typed,
    /// The stage, built for the engine under validation.
    Built(Box<T>),
    /// The factory the validator calls with the parameters.
    With(F),
    /// A host's stage under a name the engine refuses under ([`KEPT`]): the
    /// lookup runs no factory, and the validator refuses a spec naming it.
    Kept,
    /// A plain factory's stage that answered the carried name, not its held
    /// one: the lookup drops it; the validator refuses a spec naming it.
    Misnamed(&'static str),
}

/// The parameters and profile state available to a stage's factory.
/// The factory borrows the parameters for the call. A stage owns any
/// parameters it keeps.
pub struct StageBuild<'a> {
    // No field holds the view's header list, so no factory reads it. The
    // keep of a profile's stages across a new header list rests on that
    // (`AppliedSpec::keep_from`).
    written: &'a Map<String, Value>,
    sent_settings: SentSettings,
    sent: &'a mut SentSlot,
    reports: LoadReportReader,
    /// The document's signals, resolved, in name order.
    signals: &'a [SignalColumn],
    resolved_signal: bool,
}

impl<'a> StageBuild<'a> {
    /// The stage `build` makes under a context of its own, held to its own
    /// word on the signal cells: its needs (`needs`) set them exactly where
    /// its factory resolved a signal ([`Self::signal_column`]). A stage
    /// that kept a column and does not say so would be handed no cells and
    /// read no value, in silence. One that says so and kept none would
    /// have a host hand cells nothing reads. The one maker of a context: a
    /// stage of any kind a factory builds comes through here.
    pub(crate) fn built<S: ?Sized>(
        written: &'a Map<String, Value>,
        sent_settings: SentSettings,
        sent: &'a mut SentSlot,
        reports: LoadReportReader,
        signals: &'a [SignalColumn],
        build: impl FnOnce(&mut Self) -> Result<Box<S>, StageError>,
        needs: impl FnOnce(&S) -> Needs,
    ) -> Result<Box<S>, StageError> {
        let mut context = Self {
            written,
            sent_settings,
            sent,
            reports,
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

    /// A stage's own word on the signal cells, held to what its build
    /// resolved. `resolved` says whether a factory resolved a signal under
    /// its context. It is false for a stage the catalog built with no
    /// context: that stage resolved no column of this document, so it
    /// declares no cells. `remedy` ends the refusal of such a need with
    /// what the stage's author can do, which differs by how the stage is
    /// registered.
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
    /// Reads the parameters into `T`. A bare name supplies an empty map.
    /// The validator removes a scorer's `weight`, so it appears in
    /// neither `T`'s input nor [`Self::written`]; a filter's map and a
    /// picker's are handed whole. Put
    /// `#[serde(deny_unknown_fields)]` on `T`: otherwise a misspelled
    /// parameter is ignored, a field with a default takes it, and a
    /// required field is reported missing.
    pub fn params<T: DeserializeOwned>(&self) -> Result<T, StageError> {
        serde_json::from_value(Value::Object(self.written.clone())).map_err(StageError::from)
    }

    /// The document's parameter map, a scorer's with `weight` removed,
    /// the keys of every map in order: the order of the canonical bytes,
    /// whatever order the document wrote them in.
    pub fn written(&self) -> &Map<String, Value> {
        self.written
    }

    /// The profile's count of sends, under its `sent_ttl_ms` and its
    /// `sent_report_delay_ms`. The profiles of a document that set the same
    /// two read one count: the first call hands an earlier profile's count
    /// where one stands under them, and makes one otherwise. A read by any
    /// of those profiles' decisions lets go the sends the row's report
    /// covers, for all of them.
    pub fn dispatch_credit(&mut self) -> Arc<DispatchCredit> {
        profile_sent(self.sent, self.sent_settings)
    }

    /// The view's reading of a row's load report, for a stage that reads
    /// one: a report older than the document's `view.max_report_age_ms`
    /// reads as none, as it does for the built-in stages. A stage that
    /// reads `row.load` itself sees the report at any age. The value is
    /// `Copy`, and asking for it makes nothing.
    pub fn load_report_reader(&self) -> LoadReportReader {
        self.reports
    }

    /// The column of a signal the document declares, by its name. A name
    /// the document does not declare is refused at the stage's entry. A
    /// stage that keeps a column says so in its needs
    /// ([`Needs::signal_cells`](crate::document::Needs::signal_cells)), and a stage
    /// that keeps none does not: the validator refuses either mismatch, so
    /// a host hands the cells to the profiles that read them and to no
    /// other.
    pub fn signal_column(&mut self, name: &str) -> Result<SignalColumn, StageError> {
        let column = column_named(self.signals, name).ok_or_else(|| {
            StageError::other(format!("{name} is not a signal the document declares"))
        })?;
        self.resolved_signal = true;
        Ok(column.clone())
    }
}

/// A profile's slot for its count of sends while its stages are built.
#[derive(Default)]
pub(crate) struct SentSlot {
    /// The count the profile's stages read, from the first ask on.
    pub(crate) asked: Option<Arc<DispatchCredit>>,
    /// An earlier profile's count under the same `sent_ttl_ms` and
    /// `sent_report_delay_ms`, which this profile shares ([`profile_sent`]).
    pub(crate) shared: Option<Arc<DispatchCredit>>,
}

/// The count of sends in a profile's slot: the slot's shared one, or one
/// made at the first ask under the profile's `sent_ttl_ms` and its
/// `sent_report_delay_ms`. A factory's context and a typed stage both ask
/// here, so a profile holds one count.
///
/// Profiles under one pair of settings share a count: the engine tells
/// every count each send it counts, so two such counts would be told the
/// same sends. A report or a time limit ends a send only at a read, and a
/// profile that decides no request would give a count of its own no read
/// from its decisions.
pub(crate) fn profile_sent(slot: &mut SentSlot, settings: SentSettings) -> Arc<DispatchCredit> {
    let SentSlot { asked, shared } = slot;
    Arc::clone(asked.get_or_insert_with(|| {
        shared
            .clone()
            .unwrap_or_else(|| Arc::new(DispatchCredit::new(settings)))
    }))
}

/// Why a factory refuses what the document wrote. It displays as the
/// refusal reads in a document's error, without the stage's path.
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
    /// The name is held already, by a built-in or by an earlier
    /// registration of any kind.
    #[error("stage name {name:?} is already a {held}'s")]
    Held { name: &'static str, held: StageKind },
    /// The stage answers another name than the one it is registered under:
    /// a document, a shed's reason and the stage itself are to say one name.
    #[error("the {kind} registered as {name:?} answers the name {answers:?}")]
    Misnamed {
        kind: StageKind,
        name: &'static str,
        answers: &'static str,
    },
    /// The name is held already, by a plugin the catalog was handed.
    #[error("stage name {name:?} is already a plugin's")]
    HeldByPlugin { name: &'static str },
}

/// The stages a build knows by name: [`Self::builtin`] is the stock set; a
/// host adds its own and hands the registry to [`PolicySpec::validate_in`],
/// which refuses a spec naming a stage under a name the engine refuses
/// requests under (ask [`refuses_under`](crate::engine::refuses_under)).
/// An engine keeps a profile's stages from one spec to the next only where
/// both were validated over tables of one `own` number, which build the
/// same stage under each name: the stock table, or one host table as it
/// stood at both. A table built anew for each spec keeps nothing.
pub struct StageRegistry {
    filters: Vec<(&'static str, FilterBuild)>,
    scorers: Vec<(&'static str, ScorerBuild)>,
    pickers: Vec<(&'static str, PickerBuild)>,
    /// The plugins the host loaded and handed over, by the name each was
    /// loaded under (`Self::plugin`).
    plugins: Vec<(&'static str, PluginHolder)>,
    /// The same plugins behind [`Any`](std::any::Any), in the order handed
    /// over, for what each shows an operator ([`Self::plugins_shown`]).
    #[cfg(feature = "controller")]
    loaded: Vec<(&'static str, Arc<dyn std::any::Any + Send + Sync>)>,
    /// Whether the host states each request's tenant
    /// ([`Self::stating_tenants`]).
    states_tenants: bool,
    /// Whether the host states the count of hosts that decide alone under
    /// one spec ([`Self::stating_hosts`]).
    states_hosts: bool,
    /// Whether the host lends its hash ring to every request a ring
    /// places ([`Self::lending_rings`]).
    lends_rings: bool,
    /// Whether the host keys a request by the request's own binding
    /// ([`Self::keying_by_binding`]).
    keys_by_binding: bool,
    /// Whether the host hands the engine the profile a request names
    /// (`Self::naming_profiles`, in a build with the `in-process` feature).
    names_profiles: bool,
    /// Whether the host issues session ids (`Self::issuing_session_ids`,
    /// in a build with the `in-process` feature).
    issues_session_ids: bool,
    /// Whether the host holds a labelled binding's requests to the workers
    /// carrying its labels (`Self::holding_labels`, under `in-process`).
    holds_labels: bool,
    /// Whether the host holds a request on a ticket until its turn
    /// (`Self::holding_requests`, under `in-process`).
    holds_requests: bool,
    /// Whether the host answers a refused request by the `refusal` block
    /// of the place that refused it (`Self::answering_refusal_blocks`).
    answers_refusal_blocks: bool,
    /// Whether the host tracks every in-flight request on the worker object
    /// (`Worker::load`), via `WorkerLoadGuard` (`Self::counting_worker_load`,
    /// under `in-process`).
    counts_worker_load: bool,
    /// Whether the host forwards decisions to a standalone controller
    /// (`Self::asking_controller`, under `in-process`).
    asks_controller: bool,
    /// Whether the host hands a pair's decode decided again the pair's
    /// first decision ([`Self::following_first_decisions`]).
    follows_first_decisions: bool,
    /// Whether the host reads who holds a prompt by each profile's own rows
    /// (`Self::reading_holders_by_profile`, under `in-process`).
    reads_holders_by_profile: bool,
    /// Whether requests state the deciding profile's places on a lent ring
    /// (`Self::stating_deciding_places`, under `in-process`).
    states_deciding_places: bool,
    /// Whether the engine estimates each request's uncached tokens itself
    /// (`Self::estimating_uncached_tokens`, under `in-process`).
    estimates_uncached_tokens: bool,
    /// Whether requests are made of frames, each stating one list of ring
    /// places (`Self::stating_places_by_frames`, under `controller`).
    states_places_by_frames: bool,
    /// Whether the host reads an admission's `share`; the standalone
    /// controller does not (`Self::reading_no_share`).
    reads_share: bool,
    /// The host's own judge of a document, where it handed one
    /// ([`Self::judged_by`]).
    judge: Option<Judge>,
    /// What the host says of the callers its requests have, where it said
    /// so ([`Self::resolving_callers`]).
    callers: Option<Box<dyn Callers>>,
    /// 0 for the stock stages alone, else a number unique in the process,
    /// renewed at each added stage (`Engine::keep_from`).
    pub(crate) own: u64,
}

/// A host's own judge of a document ([`StageRegistry::judged_by`]).
type Judge = Box<dyn Fn(&PolicySpec) -> Result<(), SpecError> + Send + Sync>;

/// What a host says of its requests' callers
/// ([`StageRegistry::resolving_callers`]): which tenant a request can be
/// of. The question answers the reason no request of the host has what is
/// asked, printed after "is not" in the refusal, or `None` where one can.
/// It is asked of a binding of any plan, a pair's too: a host states a
/// caller's facts of every request it places. A question the host does not
/// write answers `None`, so one added later asks nothing of a host written
/// before it.
pub trait Callers: Send + Sync {
    /// Why no request of this host is of the tenant `id`. The validator
    /// asks it of a binding's `match.tenant`, of each entry of a canary's
    /// `tenants`, and of each id of the document's own `tenants`. The key
    /// `"*"` of that section names no tenant, and is not asked.
    fn tenant(&self, _id: &str) -> Option<&'static str> {
        None
    }
}

/// The number the next table that takes a stage of a host's own goes under.
static OWN_TABLES: AtomicU64 = AtomicU64::new(1);

/// A built-in that takes no parameter: its factory builds it.
fn of<T: ?Sized + 'static, F>(build: fn() -> Box<T>) -> Build<T, F> {
    Build::Factory(Box::new(build))
}

impl StageRegistry {
    /// The stock build's stages, in the order the spec lists them
    /// ([`crate::document::FILTERS`], [`crate::document::SCORERS`],
    /// [`crate::document::PICKERS`]).
    pub fn builtin() -> Self {
        Self {
            filters: vec![
                ("healthy", of(|| Box::new(Healthy))),
                ("not-overloaded", of(|| Box::new(NotOverloaded))),
                ("has-capacity", of(|| Box::new(HasCapacity))),
                ("has-room", of(|| Box::new(HasRoom))),
                ("not-tried", of(|| Box::new(NotTried))),
            ],
            // Every scorer takes its weight, and most take more: each is
            // built from its typed parameters.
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
            lends_rings: false,
            keys_by_binding: false,
            names_profiles: false,
            issues_session_ids: false,
            holds_labels: false,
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

    /// The registry of a host that states each request's tenant, for every
    /// plan: the tenant its own caller check resolved is in the request it
    /// hands the engine (`PlaceRequest::tenant`, or its fingerprint in
    /// `tenant_hash`), or in [`RequestFacts::tenant`](crate::engine::RequestFacts::tenant)
    /// where it makes the facts itself.
    ///
    /// Elsewhere no request has a tenant, so the validator refuses as not in
    /// this build a binding's `match.tenant`, a canary's `tenants`, and, in
    /// an admission that is on, a tenant limit (`by`) and a `tenant-fair`
    /// queue `order`; so too a `tenants` entry that states a priority or a
    /// cap under a tenant's id. The entry `"*"`, and one that states
    /// neither, are taken everywhere. The standalone controller says this of
    /// itself over any registry: a decision takes its frame's tenant, or none.
    #[must_use]
    pub fn stating_tenants(mut self) -> Self {
        self.states_tenants = true;
        self
    }

    /// Whether the host states each request's tenant.
    pub(crate) fn states_tenants(&self) -> bool {
        self.states_tenants
    }

    /// The registry of a host that states how many hosts decide alone under
    /// one spec, itself among them: it tells its engine the count before its
    /// first request and at each change (`InProcess::set_hosts`, under
    /// `in-process`).
    ///
    /// Over it an admission that is on with `share: auto` (written or left
    /// out) takes 1 over that count of a load limit's room and of a rate
    /// limit's budget, and nothing until the first count. Over any other
    /// registry that reads a share the host is alone: such an admission
    /// takes the whole, and the engine says so in one line at the spec's
    /// start. A `share` that is a number does not depend on this. The
    /// standalone controller reads no `share` (`Self::reading_no_share`).
    #[must_use]
    pub fn stating_hosts(mut self) -> Self {
        self.states_hosts = true;
        self
    }

    /// Whether the host states the count of hosts that decide alone.
    #[cfg(feature = "in-process")]
    pub(crate) fn states_hosts(&self) -> bool {
        self.states_hosts
    }

    /// The registry of a host that lends its hash ring to every request a ring
    /// places: the request carries the ring and its place on it (`PlaceRequest::ring`,
    /// or [`RequestFacts::ring`](crate::engine::RequestFacts::ring) with its places
    /// where the host makes the facts itself). The ring's prefix form then keys a
    /// prompt by its heads, cut in tokens, and reads no block.
    /// Over it the validator takes a prefix depth or boundary of no whole block, or
    /// past a request's blocks, in a profile the lent ring places
    /// (`Engine::placed_by_a_lent_ring`); the routing settings let a prefix ring stand
    /// beside any block size another policy names
    /// ([`policy_document_in`](crate::document::RoutingSettings::policy_document_in)).
    /// A request sent with no ring falls to the stage's own, which counts in blocks:
    /// at such a depth it has no key, and the profile's next stage places it.
    #[must_use]
    pub fn lending_rings(mut self) -> Self {
        self.lends_rings = true;
        self
    }

    /// The registry less [`Self::lending_rings`], whatever it was handed: the
    /// standalone controller's. It lends its layout of its gateways' ring only
    /// to a request whose frame states its places (a routing value's or its
    /// heads'); one whose frame states none is placed by the stage's own ring.
    #[cfg(feature = "controller")]
    pub(crate) fn lending_no_rings(mut self) -> Self {
        self.lends_rings = false;
        self
    }

    /// Whether the host lends its hash ring to every request a ring
    /// places.
    pub(crate) fn lends_rings(&self) -> bool {
        self.lends_rings
    }

    /// The registry of a host that judges a spec for a reason of its own (a field no
    /// request of the host can hold, or one its settings leave out), ahead of the
    /// validator's own checks wherever a spec is validated over this registry
    /// ([`PolicySpec::validate_in`]; the operator's apply, enforce, dry run and roll
    /// back; a record's entry; a storeless host's dry run; a controller's push). A
    /// refusal reads in the judge's words, and the spec in force stays.
    /// Under a binding's `override: allowed` it is also asked of the spec as
    /// checked for each profile a request may name (that profile as the
    /// binding's, its canary left out); a refusal leaves that profile out of
    /// those a request may name, and the spec stands. A later call replaces
    /// the judge; [`Self::judged_also_by`] keeps it.
    ///
    /// # Invariants
    /// - The spec is as read, nothing checked; at the operator's entry, a record's
    ///   entry, a roll back and a push, `generation` is the entry's, not the spec's.
    /// - The judge is asked on any thread and more than once a spec.
    /// - It waits for nothing and takes no lock a request holds.
    /// - A panic is held as the spec's fault, as a stage check's panic is.
    /// - A judge builds no stage, so `own` stays and the keep is as without one.
    #[must_use]
    pub fn judged_by(
        mut self,
        judge: impl Fn(&PolicySpec) -> Result<(), SpecError> + Send + Sync + 'static,
    ) -> Self {
        self.judge = Some(Box::new(judge));
        self
    }

    /// [`Self::judged_by`] for a host that is handed a catalog another hand
    /// may have judged: the judge the catalog holds stays and is asked
    /// first, and `judge` is asked of a document that one took. A document
    /// either refuses is refused, in the words of the one that refused it.
    /// Over a catalog that holds no judge, `judge` alone is asked.
    #[must_use]
    pub fn judged_also_by(
        mut self,
        judge: impl Fn(&PolicySpec) -> Result<(), SpecError> + Send + Sync + 'static,
    ) -> Self {
        let earlier = self.judge.take().unwrap_or_else(|| Box::new(|_| Ok(())));
        self.judged_by(move |document| earlier(document).and_then(|()| judge(document)))
    }

    /// The host's own word on `document`, where the catalog holds a judge:
    /// the validator's first question. A table that was handed no judge
    /// takes every document here.
    pub(crate) fn judged(&self, document: &PolicySpec) -> Result<(), SpecError> {
        self.judge.as_ref().map_or(Ok(()), |judge| judge(document))
    }

    /// The registry of a host that says what a caller of its requests can be
    /// ([`Callers`]). The validator asks `callers` at every place a spec names
    /// a caller, behind the host's judge ([`Self::judged_by`]) and ahead of
    /// every check of the spec's content, so a spec with such a caller and a
    /// fault of its content is refused by the caller. A reason refuses the
    /// spec by the field's path, its value and that reason
    /// ([`SpecError::BadField`]).
    ///
    /// This opens no field: [`Self::stating_tenants`] does. Under it, a
    /// binding that names a caller no request of the host has would take no
    /// request, and this refuses it. A later call replaces the answers.
    #[must_use]
    pub fn resolving_callers(mut self, callers: impl Callers + 'static) -> Self {
        self.callers = Some(Box::new(callers));
        self
    }

    /// What the host says of its requests' callers, where it said so.
    pub(crate) fn callers(&self) -> Option<&dyn Callers> {
        self.callers.as_deref()
    }

    /// The table with one more stage of a host's own: under a number of
    /// its own from here on.
    fn added(&mut self) -> &mut Self {
        self.own = OWN_TABLES.fetch_add(1, Ordering::Relaxed);
        self
    }

    /// The registry of a host whose request key is read by the sources of the
    /// binding the request's facts resolve to: the placing calls read it so
    /// (`Self::asking_by_placing_calls`), and a host that makes its facts
    /// itself asks [`key_sources_of`](crate::document::AppliedSpec::key_sources_of)
    /// with them, not [`key_sources_for`](crate::document::AppliedSpec::key_sources_for)
    /// with the model. Over it, in a spec that matches by a fact of the
    /// request, the bindings one request can be taken by may name different
    /// keys by their sessions rules; elsewhere the validator refuses two that
    /// do, as not in this build. The standalone controller says this of
    /// itself and takes each frame's key, deriving none: a client reading the
    /// sources by model states none where a model's bindings name two keys
    /// and its first asks such a fact, and that model's requests are not pinned.
    #[must_use]
    pub fn keying_by_binding(mut self) -> Self {
        self.keys_by_binding = true;
        self
    }

    /// Whether the host keys a request by the request's own binding.
    pub(crate) fn keys_by_binding(&self) -> bool {
        self.keys_by_binding
    }

    /// The catalog of a host that hands the engine the profile a request
    /// names. The host owes one thing for the word: it hands the name to
    /// the call that places the request. In its own process that call is
    /// `InProcess::place_overriding`. Where it asks a controller, it is
    /// `InProcess::place_asked_overriding`. A controller that serves keeps
    /// the word by the name each frame states.
    ///
    /// The validator takes a binding that says `override: allowed` over
    /// this catalog. Over any other it refuses the word as not in this
    /// build, so no host takes a word it does not keep. A build without
    /// the `in-process` feature has no call that takes a name, and no
    /// catalog that says so.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn naming_profiles(mut self) -> Self {
        self.names_profiles = true;
        self
    }

    /// Whether the host hands the engine the profile a request names.
    pub(crate) fn names_profiles(&self) -> bool {
        self.names_profiles
    }

    /// The registry of a host that issues session ids. It lends each request
    /// an `engine::IssuedSession` (`PlaceRequest::issued_session`) naming the
    /// header that holds its own id of the request, from which the session id
    /// is derived, and hands the session id to its client, which sends it back
    /// under the return header of its binding's sources (`KeySources::issues`).
    ///
    /// Elsewhere the validator refuses a sessions rule's `issue_session_id` as
    /// not in this build; a build without `in-process` has no such registry.
    /// The standalone controller says this of itself and issues no id: its
    /// clients owe both duties, and a frame states the issued id as its key.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn issuing_session_ids(mut self) -> Self {
        self.issues_session_ids = true;
        self
    }

    /// Whether the host issues session ids.
    pub(crate) fn issues_session_ids(&self) -> bool {
        self.issues_session_ids
    }

    /// The registry of a host that holds a labelled binding's requests to the
    /// workers carrying its labels: it decides every request through the
    /// engine over worker lists (`InProcess`), which does the holding. A host
    /// that hands the engine rows of its own cannot in this build, and does
    /// not say this.
    ///
    /// Elsewhere the validator refuses a binding's `labels` as not in this
    /// build: its requests could be placed on workers it leaves out. A build
    /// without `in-process` has no such registry. The standalone controller
    /// says this of itself: it decides each frame through that engine.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn holding_labels(mut self) -> Self {
        self.holds_labels = true;
        self
    }

    /// Whether the host holds a labelled binding's requests to the workers
    /// that carry its labels.
    pub(crate) fn holds_labels(&self) -> bool {
        self.holds_labels
    }

    /// The catalog of a host that holds requests: it keeps a request an
    /// admission holds, with its connection, until the request's turn, and
    /// asks the engine again with its ticket.
    ///
    /// An admission in `enforce` is for such a host: under one that cannot
    /// hold, a held request would be refused where the document says that
    /// it waits. So the validator refuses an admission that is on in
    /// `enforce` by its scheduler's `mode` under a catalog that does not say this.
    /// Under this catalog the engine over worker lists holds such an
    /// admission's requests: it answers a held request a ticket
    /// (`Unplaced::Held`).
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn holding_requests(mut self) -> Self {
        self.holds_requests = true;
        self
    }

    /// Whether the host holds a request on a ticket until its turn.
    pub(crate) fn holds_requests(&self) -> bool {
        self.holds_requests
    }

    /// The registry of a host that answers a refused request by the `refusal`
    /// block of the place that refused it: it lends each placing call an empty
    /// cell (`PlaceRequest::refusal_block_kept`), reads the block beside the
    /// refusal (`PlaceRequest::refusal_block`), answers with the block's
    /// status and headers, and keeps the cell of a call that held a request
    /// for the wait that runs out (`Turn::Waited`).
    ///
    /// Elsewhere the answer would keep the host's status and drop the block's
    /// headers, so the validator refuses a block written by an admission that
    /// is on. This covers requests the host's own engine decides: a call that
    /// asks a controller hands no block, and the standalone controller refuses
    /// a written block whatever registry it is handed.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn answering_refusal_blocks(mut self) -> Self {
        self.answers_refusal_blocks = true;
        self
    }

    /// The catalog less that word, whatever it was handed: the standalone
    /// controller's ([`Self::answering_refusal_blocks`]).
    #[cfg(feature = "controller")]
    pub(crate) fn answering_no_refusal_blocks(mut self) -> Self {
        self.answers_refusal_blocks = false;
        self
    }

    /// Whether the host answers a refused request by the `refusal` block
    /// of the place that refused it.
    pub(crate) fn answers_refusal_blocks(&self) -> bool {
        self.answers_refusal_blocks
    }

    /// The registry of a host that tracks each in-flight request on its
    /// worker object (`Worker::load`, via `WorkerLoadGuard`), from dispatch
    /// until completion, for every route sharing the worker pool.
    ///
    /// Over it the validator takes `sent.in_flight` in an admission load
    /// limit of the `single` role. Elsewhere the worker object's load would
    /// stay zero across requests that hold no load guard, so the validator
    /// refuses `sent.in_flight` on an admission that a binding names. This
    /// covers requests the host's own engine decides: the standalone
    /// controller has no in-process worker load guards and refuses
    /// `sent.in_flight` whatever registry it is handed.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn counting_worker_load(mut self) -> Self {
        self.counts_worker_load = true;
        self
    }

    /// The catalog less that word, whatever it was handed: the standalone
    /// controller's and a controller-backed gateway's
    /// ([`Self::counting_worker_load`]).
    #[cfg(any(feature = "in-process", feature = "controller"))]
    #[must_use]
    pub fn counting_no_worker_load(mut self) -> Self {
        self.counts_worker_load = false;
        self
    }

    /// Whether the host counts every in-flight request on its worker object.
    pub(crate) fn counts_worker_load(&self) -> bool {
        self.counts_worker_load
    }

    /// The catalog of a host that forwards decisions to a standalone
    /// controller. A load-limited spec on such a host keeps its priority table
    /// so wire frames carry the resolved band even without a local queue.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn asking_controller(mut self) -> Self {
        self.asks_controller = true;
        self
    }

    /// The catalog less [`Self::asking_controller`], whatever it was handed:
    /// a local gateway's and the standalone controller's.
    #[cfg(any(feature = "in-process", feature = "controller"))]
    #[must_use]
    pub fn asking_no_controller(mut self) -> Self {
        self.asks_controller = false;
        self
    }

    /// Whether the host forwards decisions to a standalone controller.
    #[cfg(feature = "in-process")]
    pub(crate) fn asks_controller(&self) -> bool {
        self.asks_controller
    }

    /// The registry of a host that asks the engine only by the placing calls (`InProcess::place`,
    /// `place_by`, `place_overriding`, `place_asked`, `place_asked_overriding`, and what their
    /// answers hand on, such as `Placement::decode_again`) and makes no request by a maker of its
    /// own (`RequestMaker`). It says each flag those calls keep with nothing more asked of the
    /// host: [`Self::keying_by_binding`], [`Self::following_first_decisions`],
    /// `Self::reading_holders_by_profile`, `Self::stating_deciding_places` and
    /// `Self::estimating_uncached_tokens`. A flag joins only once the calls keep it by
    /// themselves, shown by a case through `InProcess::place`. The host's own flags
    /// ([`Self::stating_tenants`], [`Self::lending_rings`], [`Self::naming_profiles`],
    /// [`Self::holding_labels`]) are its to say, as is every flag of a host with a maker or rows
    /// of its own. It says nothing of a request placed by no engine.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn asking_by_placing_calls(self) -> Self {
        self.keying_by_binding()
            .following_first_decisions()
            .reading_holders_by_profile()
            .stating_deciding_places()
            .estimating_uncached_tokens()
    }

    /// The registry of a host whose engine estimates each request's uncached
    /// tokens itself: the request's size less the deepest prefix of its prompt
    /// that a worker of its list holds by the model's index of cache events.
    /// The placing calls take the estimate ahead of the binding, once a call,
    /// from the list the request is lent ([`Self::asking_by_placing_calls`]);
    /// the standalone controller takes it where it decides a single request's frame.
    /// Any other host with a maker of its own states no estimate.
    ///
    /// Over it the validator takes `match.uncached_tokens` on a binding of any
    /// plan (a pair, and an encode request's three, estimated over the prefill
    /// list), and over a frames registry on a `single` binding only
    /// (`Self::stating_places_by_frames`); elsewhere it refuses the field.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn estimating_uncached_tokens(mut self) -> Self {
        self.estimates_uncached_tokens = true;
        self
    }

    /// Whether the engine takes each of the host's requests its estimated
    /// uncached tokens itself.
    pub(crate) fn estimates_uncached_tokens(&self) -> bool {
        self.estimates_uncached_tokens
    }

    /// The placing calls can keep separate holder tables for `single` profiles.
    /// A pair still shares one table per model and side.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn reading_holders_by_profile(mut self) -> Self {
        self.reads_holders_by_profile = true;
        self
    }

    /// The catalog less that word, whatever it was handed: the standalone
    /// controller's ([`Self::reading_holders_by_profile`]).
    #[cfg(feature = "controller")]
    pub(crate) fn reading_no_holders_by_profile(mut self) -> Self {
        self.reads_holders_by_profile = false;
        self
    }

    pub(crate) fn reads_holders_by_profile(&self) -> bool {
        self.reads_holders_by_profile
    }

    /// The registry of a host whose requests state, on a lent ring, the places of the
    /// profile that decides them. The placing calls do: a request its binding's canary
    /// takes gets the canary profile's places where that profile reads the ring by a
    /// place of its own, and where a fact of the request chooses among a model's bindings
    /// of two ring rules, it gets its own binding's profile's
    /// ([`Self::asking_by_placing_calls`]). A host with a maker of its own states one
    /// list: its binding's profile's or, where a fact chooses, its model's first
    /// ring-reading profile's. Over a lender without this the validator refuses, as not
    /// in this build, such a canary on a one-profile binding and a second ring rule for
    /// one model's requests where a fact chooses (on two bindings, a shadow or a named
    /// profile); a registry that lends no ring takes both, but the frames one refuses the
    /// canary (`Self::stating_places_by_frames`).
    #[cfg(feature = "in-process")]
    pub(crate) fn stating_deciding_places(mut self) -> Self {
        self.states_deciding_places = true;
        self
    }

    /// Whether the host's requests state the places of the profile that
    /// decides them on a lent ring.
    pub(crate) fn states_deciding_places(&self) -> bool {
        self.states_deciding_places
    }

    /// The registry of the standalone controller, whose requests are frames. A frame
    /// states one list of ring places, the deciding profile's (its binding's, found by
    /// the frame's own facts, or one the request names; under a binding whose profile
    /// places a routing value by its own text, a frame naming a profile states that
    /// place alone). The controller lends its ring to a frame that states one; the
    /// stage's own ring places the rest. So two ring rules for one model's requests
    /// stand where a fact chooses, but a canary whose profile reads the ring by a place
    /// of its own, on a one-profile binding, is refused as not in this build: no frame
    /// states the canary profile's places, which a client's placing calls would. The
    /// estimate is taken where a single request's frame is decided, not where it is
    /// made: `match.uncached_tokens` is refused on other plans, and two bindings it tells
    /// apart must share a key and a ring reading and let no request name their profile.
    #[cfg(feature = "controller")]
    pub(crate) fn stating_places_by_frames(mut self) -> Self {
        self.states_places_by_frames = true;
        self.states_deciding_places = false;
        self.estimates_uncached_tokens = true;
        self.counts_worker_load = false;
        self
    }

    /// Whether the host's requests are made of frames, which state one
    /// list of ring places.
    pub(crate) fn states_places_by_frames(&self) -> bool {
        self.states_places_by_frames
    }

    /// The registry of a host that asks a pair's decode, decided again, with what
    /// the pair's first decision held. The placing calls keep this (the call's guard
    /// holds the pair's target, which says whether its canary took the pair), as do
    /// `PairLists::decide` handed the first target and `Engine::decide_decode_held`
    /// handed the first decision's seed; `Engine::decide_decode` alone does not.
    ///
    /// Elsewhere the validator refuses a `canary` on a `pd-pair` or `epd`
    /// binding, as not in this build: a pair's canary is asked once, at the
    /// first decision, and decides both (an `epd` canary naming an encode
    /// profile is also asked by the encode pass, by the same facts). The
    /// standalone controller says this of itself: its lease file keeps whether
    /// the canary decided a pair, and a decode decided again follows that.
    #[must_use]
    pub fn following_first_decisions(mut self) -> Self {
        self.follows_first_decisions = true;
        self
    }

    /// Whether the host hands a pair's decode decided again the pair's
    /// first decision.
    pub(crate) fn follows_first_decisions(&self) -> bool {
        self.follows_first_decisions
    }

    /// The catalog of a host that reads no admission's `share`, as the
    /// standalone controller reads none: it keeps one room for every
    /// gateway, and counts a limit in one counter for every gateway, charged
    /// at each ask it decides. The validator builds each hold through it at
    /// the whole share, and each limit's budget with the limit's whole
    /// amount, whatever the document states (`auto` or a number).
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn reading_no_share(mut self) -> Self {
        self.reads_share = false;
        self
    }

    /// Whether the host reads an admission's `share`.
    #[cfg(feature = "in-process")]
    pub(crate) fn reads_share(&self) -> bool {
        self.reads_share
    }

    /// Adds a filter under `name`: a document names it as it names a
    /// built-in. It takes no parameter: a map written under its name is
    /// refused. Refused when the name is held or is not the filter's own.
    /// Validation refuses a document that names it where a later build
    /// answers another name.
    /// Built with no context, the filter resolves no signal: validation
    /// refuses one whose needs set `signal_cells`
    /// ([`Self::filter_with`] resolves one).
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

    /// Adds a filter that reads parameters under `name`: a document writes
    /// `{ name: { .. } }`, and a bare name supplies an empty map. Returns
    /// [`StageRegistryError::Held`] when any stage already holds the name.
    ///
    /// The factory runs once for each place the document names the filter
    /// at every validation, including a start, an apply, and a dry run.
    /// It must have no effect outside the filter it returns.
    ///
    /// Under a name the engine refuses requests under the factory runs at
    /// no place: validation refuses a document that names the filter.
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

    /// Adds a scorer under `name`; a document gives it a weight, `{ name:
    /// { weight } }`, or names it bare at weight one. Refused when the name
    /// is held or is not the scorer's own. Validation refuses a document
    /// that names it where a later build answers another name. Built with
    /// no context, the scorer resolves no signal: validation refuses one
    /// whose needs set `signal_cells` ([`Self::scorer_with`] resolves one).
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

    /// Adds a scorer that reads parameters beside `weight` under `name`.
    /// A bare name supplies an empty map. Returns [`StageRegistryError::Held`]
    /// when any stage already holds the name.
    ///
    /// The factory runs once for each place the document names the scorer
    /// at every validation, including a start, an apply, and a dry run.
    /// It must have no effect outside the scorer it returns.
    ///
    /// Under a name the engine refuses requests under the factory runs at
    /// no place: validation refuses a document that names the scorer.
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

    /// Adds a picker under `name`. It takes no parameter: a map written
    /// under its name is refused. Refused when the name is held or is not
    /// the picker's own. Validation refuses a document that names it where
    /// a later build answers another name. Built with no context, the
    /// picker resolves no signal: validation refuses one whose needs set
    /// `signal_cells` ([`Self::picker_with`] resolves one).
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

    /// Adds a picker that reads parameters under `name`: a document writes
    /// `pick: { name: { .. } }`, and a bare name supplies an empty map.
    /// Returns [`StageRegistryError::Held`] when any stage already holds the
    /// name.
    ///
    /// The factory runs once for each profile that names the picker at
    /// every validation, including a start, an apply, and a dry run. It
    /// must have no effect outside the picker it returns.
    ///
    /// Under a name the engine refuses requests under the factory runs for
    /// no profile: validation refuses a document that names the picker.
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

    /// Adds a loaded plugin under the name it was loaded under; refused when a
    /// stage or a plugin holds the name. A spec names it in its `plugins` block
    /// and at one place of a profile (`filter`, `score` or `pick`), whose stage
    /// is the adapter ([`PluginFilter`](crate::plugins::shared::PluginFilter),
    /// [`PluginScorer`](crate::plugins::shared::PluginScorer),
    /// [`PluginPicker`](crate::plugins::shared::PluginPicker)) with no fallback:
    /// where the plugin does not answer, the spec's `failure` decides. Each
    /// validation takes one hold, so one engine's profiles share one lifecycle
    /// observer. Validation refuses a spec that names the plugin under a name
    /// the engine refuses requests under, at a kind it said at loading it does
    /// not serve, or, where its row lists lifecycle events, under `filter`
    /// alone (a filter's stage is told none).
    #[cfg(any(feature = "wasm", feature = "controller"))]
    pub fn plugin<P: Loaded>(&mut self, plugin: &Arc<P>) -> Result<&mut Self, StageRegistryError> {
        let name = plugin.name();
        self.free(name)?;
        #[cfg(feature = "controller")]
        self.loaded.push((name, Arc::<P>::clone(plugin)));
        let plugin = Arc::clone(plugin);
        let hold = move || -> Box<dyn PluginHold> {
            let asked = Arc::clone(&plugin);
            let serves = Box::new(move |kind| asked.serves(kind));
            Box::new(BuildHold(
                plugin.hold(),
                !plugin.observes().is_empty(),
                serves,
            ))
        };
        self.plugins.push((name, Box::new(hold)));
        Ok(self.added())
    }

    /// The filters' names: the built-ins in the spec's order, then the
    /// added ones in theirs.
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

    /// The plugins in the order the host handed them over, each by its
    /// name with what it shows an operator
    /// ([`plugins::shown`](crate::plugins::shown)): nothing of a plugin
    /// whose kind that read does not try.
    #[cfg(feature = "controller")]
    pub(crate) fn plugins_shown(&self) -> impl Iterator<Item = (&'static str, Option<Shown>)> + '_ {
        self.loaded
            .iter()
            .map(|(name, plugin)| (*name, crate::plugins::shown(&**plugin)))
    }

    /// One build's hold on the plugin held under `name`, if one is.
    pub(crate) fn plugin_hold(&self, name: &str) -> Option<Box<dyn PluginHold>> {
        let (_, hold) = self.plugins.iter().find(|(held, _)| *held == name)?;
        Some(hold())
    }

    /// Whether `name` is free: no stage of any kind holds it, and no
    /// plugin. The refusal names its holder.
    fn free(&self, name: &'static str) -> Result<(), StageRegistryError> {
        if self.plugins().any(|held| held == name) {
            return Err(StageRegistryError::HeldByPlugin { name });
        }
        match self.held(name) {
            Some(held) => Err(StageRegistryError::Held { name, held }),
            None => Ok(()),
        }
    }

    /// The kind that holds `name`, if any does.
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

    /// A registration's two checks, in this order: the name is free in every
    /// kind, and it is the name the stage answers. A held name builds no
    /// stage.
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

    /// The filter a document names, or how the validator builds it.
    pub(crate) fn find_filter(&self, name: &str) -> Option<Found<dyn Filter, &FilterFactory>> {
        find(&self.filters, name, Filter::name, Box::as_ref)
    }

    /// The scorer a document names, or how the validator builds it.
    pub(crate) fn find_scorer(&self, name: &str) -> Option<Found<dyn Scorer, &ScorerFactory>> {
        find(&self.scorers, name, Scorer::name, Box::as_ref)
    }

    /// The picker a document names, or how the validator builds it.
    pub(crate) fn find_picker(&self, name: &str) -> Option<Found<dyn Picker, &PickerFactory>> {
        find(&self.pickers, name, Picker::name, Box::as_ref)
    }
}

/// What `held`, one kind's stages, holds under `name`: `None` where nothing
/// does, and [`Found::Kept`] for a held name of [`KEPT`], before any build.
/// A plain factory's stage is asked its name (`answers`) at every build, and
/// one that answers another name than the one it is held under is dropped
/// ([`Found::Misnamed`]).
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

/// The names by kind, the plugins' names, each capability flag, whether a
/// judge and callers are set, and the table's number. A factory has nothing
/// to print.
impl fmt::Debug for StageRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageRegistry")
            .field("filters", &self.filters().collect::<Vec<_>>())
            .field("scorers", &self.scorers().collect::<Vec<_>>())
            .field("pickers", &self.pickers().collect::<Vec<_>>())
            .field("plugins", &self.plugins().collect::<Vec<_>>())
            .field("states_tenants", &self.states_tenants)
            .field("states_hosts", &self.states_hosts)
            .field("lends_rings", &self.lends_rings)
            .field("keys_by_binding", &self.keys_by_binding)
            .field("names_profiles", &self.names_profiles)
            .field("issues_session_ids", &self.issues_session_ids)
            .field("holds_labels", &self.holds_labels)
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
