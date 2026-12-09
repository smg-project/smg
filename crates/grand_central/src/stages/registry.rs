//! The stages a build knows by name (design 3.5): the stock build's
//! filters, scorers and pickers, and the ones a host adds in code. A
//! document names a stage; the validator resolves every name here, once,
//! when the document becomes an engine. No decision reads the catalog.
//!
//! One namespace covers the three kinds. The engine keeps the names it
//! refuses under: a host's stage is taken under one of them, and the
//! validator refuses a document that names it. At the name it answers
//! [`SpecError::BadStage`]. A built-in whose parameters are a
//! struct of the spec (every scorer, the `best-with-temperature` picker) is
//! held by name and built by the validator from what the document wrote.
//! A factory that takes no parameters builds a stage at registration to
//! check its name and again for each use during validation. A factory that
//! takes parameters builds during validation from each entry that names it.
//! Where one of those builds answers another name than the stage is
//! registered under, the validator refuses the document. Under a name the
//! engine refuses under neither builds during validation. Each validated
//! policy owns its stages.
//!
//! A stage in code is the host's own binary, trusted as a built-in is: no
//! sandbox and no budget. A policy that must change without a rebuild is a
//! plugin.
//!
//! The catalog also holds the plugins its host loaded
//! ([`StageRegistry::plugin`]), in the stages' namespace. A document names
//! one in its `plugins` block and at a place of a profile, and the
//! validator asks here for the stage of that place. A document states no
//! source of a plugin: what the catalog holds is all a document can name.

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
    /// A host's stage under a name the engine refuses under ([`KEPT`]):
    /// the validator refuses the document that names it, and the lookup
    /// runs no factory for it.
    Kept,
    /// A plain factory's stage that answers another name than the one it
    /// is held under, with the name it answered: the lookup drops the
    /// stage, and the validator refuses the document that names it.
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
    /// The count of an earlier profile of the document under the same
    /// `sent_ttl_ms` and `sent_report_delay_ms`. The engine tells every
    /// count each send it counts, so two counts under one pair of settings
    /// would be told the same sends. A report or a time limit ends a send
    /// only at a read, and a profile that decides no request would give a
    /// count of its own no read from its decisions.
    pub(crate) shared: Option<Arc<DispatchCredit>>,
}

/// The count of sends in a profile's slot: the slot's shared one, or one
/// made at the first ask under the profile's `sent_ttl_ms` and its
/// `sent_report_delay_ms`. A factory's context and a typed stage both ask
/// here, so a profile holds one count.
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

/// The stages a build knows by name. [`StageRegistry::builtin`] is the stock
/// build's; a host adds its own under new names and hands the catalog to
/// the validator ([`crate::document::PolicySpec::validate_in`]).
///
/// A host's stage is taken under a name the engine refuses requests under
/// by itself, such as [`BINDING`](crate::engine::BINDING) or
/// [`TARGET_WORKER`](crate::engine::TARGET_WORKER), and validation refuses
/// a document that names it: at the name it answers
/// [`SpecError::BadStage`]. A host asks
/// [`refuses_under`](crate::engine::refuses_under) of a name before it
/// ships a stage under it.
///
/// A stage answers the name it is registered under at every build. A
/// registration asks a factory that takes no parameter once. Validation
/// refuses a document that names a stage whose build answers another
/// name.
///
/// A running engine keeps a profile's stages from one document to the next
/// (`InProcess::apply`) only where both were validated over the stock
/// table, or over one table of the host's own as it stood at both
/// validations. A host that builds its table anew for each document keeps
/// nothing.
///
/// A host can hand the catalog a judge of its own ([`Self::judged_by`]):
/// the validator asks it of every document, ahead of its own checks. A
/// judge builds no stage and moves nothing of the keep.
pub struct StageRegistry {
    filters: Vec<(&'static str, FilterBuild)>,
    scorers: Vec<(&'static str, ScorerBuild)>,
    pickers: Vec<(&'static str, PickerBuild)>,
    /// The plugins the host loaded and handed over, by the name each was
    /// loaded under ([`Self::plugin`]).
    plugins: Vec<(&'static str, PluginHolder)>,
    /// The same plugins behind [`Any`](std::any::Any), in the order the
    /// host handed them over: what each shows an operator is read off them
    /// ([`Self::plugins_shown`]).
    #[cfg(feature = "controller")]
    loaded: Vec<(&'static str, Arc<dyn std::any::Any + Send + Sync>)>,
    /// Whether the host states each request's tenant
    /// ([`Self::stating_tenants`]).
    states_tenants: bool,
    /// Whether the host states each request's priority band
    /// ([`Self::stating_priorities`]).
    states_priorities: bool,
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
    /// that carry its labels (`Self::holding_labels`, in a build with the
    /// `in-process` feature).
    holds_labels: bool,
    /// Whether the host holds a request on a ticket until its turn
    /// (`Self::holding_requests`, in a build with the `in-process`
    /// feature).
    holds_requests: bool,
    /// Whether the host answers a refused request by the `refusal` block
    /// of the place that refused it ([`Self::answering_refusal_blocks`]).
    answers_refusal_blocks: bool,
    /// Whether the host hands a pair's decode decided again the pair's
    /// first decision ([`Self::following_first_decisions`]).
    follows_first_decisions: bool,
    /// Whether the host reads who holds a prompt by each profile's own
    /// rows (`Self::reading_holders_by_profile`, in a build with the
    /// `in-process` feature).
    reads_holders_by_profile: bool,
    /// Whether the host's requests state the places of the profile that
    /// decides them on a lent ring (`Self::stating_deciding_places`, in a
    /// build with the `in-process` feature).
    states_deciding_places: bool,
    /// Whether the engine takes each of the host's requests its estimated
    /// uncached tokens itself (`Self::estimating_uncached_tokens`, in a
    /// build with the `in-process` feature).
    estimates_uncached_tokens: bool,
    /// Whether the host's requests are made of frames, which state one
    /// list of ring places (`Self::stating_places_by_frames`, in a build
    /// with the `controller` feature).
    states_places_by_frames: bool,
    /// Whether the host reads an admission's `share`. The standalone
    /// controller reads none: it keeps one room for every gateway, so
    /// each hold of its engine is built at the whole share. Its count of
    /// a limit is one counter for every gateway, charged at the ask it
    /// decides, so each budget there is the limit's whole amount.
    reads_share: bool,
    /// The host's own judge of a document, where it handed one
    /// ([`Self::judged_by`]).
    judge: Option<Judge>,
    /// What the host says of the callers its requests have, where it said
    /// so ([`Self::resolving_callers`]).
    callers: Option<Box<dyn Callers>>,
    /// Zero while the table holds the stock stages alone. Else a number
    /// no other table of the process has, taken anew at each stage a host
    /// adds. Two tables under one number build the same stage under each
    /// name, so an engine may keep stages built over the other
    /// ([`Engine::keep_from`](crate::engine::Engine::keep_from)).
    pub(crate) own: u64,
}

/// A host's own judge of a document ([`StageRegistry::judged_by`]).
type Judge = Box<dyn Fn(&PolicySpec) -> Result<(), SpecError> + Send + Sync>;

/// What a host says of the callers its requests have
/// ([`StageRegistry::resolving_callers`]): which tenant a request can be
/// of, and which priority band it can be in. Each question is answered
/// with the reason no request of the host has what is asked, as a refusal
/// prints it behind "is not", or with `None` where one can have it.
///
/// Both are asked of a binding of any plan: a host that states a fact of
/// a caller states it of every request it places, a pair's too.
///
/// A question the host does not write answers `None`. So a question added
/// here later asks nothing of a host that was written before it.
pub trait Callers: Send + Sync {
    /// Why no request of this host is of the tenant `id`. The validator
    /// asks it of a binding's `match.tenant`, of each entry of a canary's
    /// `tenants`, and of each id of the document's own `tenants`. The key
    /// `"*"` of that section names no tenant, and is not asked.
    fn tenant(&self, _id: &str) -> Option<&'static str> {
        None
    }

    /// Why no request of this host is in a priority band from `min` to
    /// `max`, both ends counted. The validator asks it of a binding's
    /// `match.priority`, with a bound the document leaves out at the end
    /// of its numbers. A range whose `min` is above its `max` holds no
    /// band, and it is still asked here: a host that answers `None` for it
    /// leaves it to the document's own check, which refuses it by its bound.
    fn band(&self, _min: i32, _max: i32) -> Option<&'static str> {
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
            states_priorities: false,
            states_hosts: false,
            lends_rings: false,
            keys_by_binding: false,
            names_profiles: false,
            issues_session_ids: false,
            holds_labels: false,
            holds_requests: false,
            answers_refusal_blocks: false,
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

    /// The catalog of a host that states each request's tenant. The host
    /// owes one thing for the word: the tenant its own check of the caller
    /// resolved for a request stands in the request it hands the engine
    /// (`PlaceRequest::tenant`, or its fingerprint in
    /// `PlaceRequest::tenant_hash`, or [`RequestFacts::tenant`] where the
    /// host makes the facts itself).
    ///
    /// The validator takes a binding that states `match.tenant` over this
    /// catalog, and a binding's canary by `tenants`. Over any other it
    /// refuses each field as not in this build: under a host that states
    /// no tenant such a binding, or such a canary, would take no request.
    /// Over any other it also refuses the amounts that a rate limit of an
    /// admission that is on states for a tenant, at the limit's `tenants`:
    /// they would be nobody's. Every request of such a host counts under
    /// the limit's one budget of the requests of no tenant.
    /// So it refuses a queue's order by tenant of such an admission
    /// (`order: tenant-fair`), at the queue's `order`: every ticket would
    /// stand in one line.
    /// A document's `tenants` that states a tenant's highest priority
    /// band is taken over a catalog that says this word and the band's
    /// ([`Self::stating_priorities`]). Over any other such a section is
    /// refused as not in this build: no band would be cut. A section that
    /// states no band lists its tenants alone, and every catalog takes it.
    /// The word is said of every plan the host places: a pair's request
    /// and an encode request state their tenant as a single request does,
    /// and a `pd-pair` or an `epd` binding matches by it.
    ///
    /// The standalone controller says the word of itself, over every
    /// catalog it is bound over: a decision there takes the tenant its
    /// client's frame states, and a frame that states none is of no tenant.
    ///
    /// [`RequestFacts::tenant`]: crate::engine::RequestFacts::tenant
    #[must_use]
    pub fn stating_tenants(mut self) -> Self {
        self.states_tenants = true;
        self
    }

    /// Whether the host states each request's tenant.
    pub(crate) fn states_tenants(&self) -> bool {
        self.states_tenants
    }

    /// The catalog of a host that states each request's priority band. The
    /// host owes one thing for the word: a request's band stands in the
    /// request it hands the engine (`PlaceRequest::priority`, or
    /// [`RequestFacts::priority`] where the host makes the facts itself).
    /// A request of no class is in band zero.
    ///
    /// The validator takes a binding that states `match.priority` over
    /// this catalog. Over any other it refuses the field as not in this
    /// build: under a host that states no band every request is in band
    /// zero. A document's `tenants` that states a highest band needs this
    /// word beside the tenant's ([`Self::stating_tenants`]). The word is
    /// said of every plan the
    /// host places, a pair's request and an encode request too: a
    /// `pd-pair` or an `epd` binding matches by the band.
    ///
    /// The standalone controller says the word of itself, over every
    /// catalog it is bound over: a decision there takes the band its
    /// client's frame states, and a frame that states none is in band zero.
    ///
    /// [`RequestFacts::priority`]: crate::engine::RequestFacts::priority
    #[must_use]
    pub fn stating_priorities(mut self) -> Self {
        self.states_priorities = true;
        self
    }

    /// Whether the host states each request's priority band.
    pub(crate) fn states_priorities(&self) -> bool {
        self.states_priorities
    }

    /// The catalog of a host that states the count of hosts that decide
    /// alone under one spec, itself among them. The host owes one thing
    /// for the word: it tells its engine that count ahead of its first
    /// request, and again at each change of it (`InProcess::set_hosts`,
    /// in a build with the `in-process` feature).
    ///
    /// The word tells a host that waits for its first count from one
    /// that is alone. Over this catalog an admission that is on and has
    /// a `share` of `auto`, written or left out, follows the count: its
    /// part of a load limit's room and of a rate limit's budget is 1
    /// over the count that the host states, and nothing until it states
    /// one. Over any other catalog that reads a share the host is one
    /// host alone: such an admission takes the whole, and the engine
    /// says so in one line at the document's start. A `share` that is a
    /// number asks nothing of the word.
    ///
    /// The standalone controller reads no admission's `share`: it takes
    /// `auto` as it takes a number, over whatever catalog it is handed,
    /// and judges at the whole.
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

    /// The catalog of a host that lends its hash ring to every request a
    /// ring places. The host owes one thing for the word: a request whose
    /// profile places by a ring carries the host's ring and its place on
    /// it (`PlaceRequest::ring`, or [`RequestFacts::ring`] with its places
    /// where the host makes the facts itself). The prefix form of the ring
    /// then keys a prompt by its heads, cut in tokens, and reads no block.
    ///
    /// Over this catalog the validator holds no prefix depth to the view's
    /// blocks in a profile the lent ring places: each scorer of the
    /// profile that reads a ring is of the prefix form at one depth, and
    /// no binding names the profile as a shadow. There it takes a depth
    /// or a boundary that holds no whole block of the view's size, and one
    /// past the blocks a request carries. Any other profile keys by its
    /// own blocks: one whose rings are cut at two depths is stated no
    /// place, and a shadow is lent none beside a live profile of another
    /// depth. The validator holds such a profile's depths to the blocks,
    /// as it holds every profile's over any other catalog: a ring that
    /// counts in blocks has no key at such a depth. It holds a shadow by
    /// its name alone and compares no two profiles: a shadow at its live
    /// profile's own depth is held too, though the engine would lend it
    /// the ring. The routing settings read the same word
    /// ([`RoutingSettings::policy_document_in`]): under it a prefix ring
    /// stands beside any block size another policy names.
    ///
    /// The price of a word not kept: a request that comes with no ring is
    /// placed on the stage's own, which counts in blocks. Under a depth
    /// that holds no whole block it has no key, and the profile's next
    /// stage places it. A controller lends its lay of its gateways' ring
    /// to a request whose frame states its places, a routing value's or
    /// its heads'. A frame that states none is placed by the stage's own
    /// ring, so a controller's catalog does not say the word.
    ///
    /// [`RequestFacts::ring`]: crate::engine::RequestFacts::ring
    /// [`RoutingSettings::policy_document_in`]: crate::document::RoutingSettings::policy_document_in
    #[must_use]
    pub fn lending_rings(mut self) -> Self {
        self.lends_rings = true;
        self
    }

    /// The catalog less that word, whatever it was handed: the standalone
    /// controller's ([`Self::lending_rings`]).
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

    /// The catalog of a host that judges a document itself, ahead of the
    /// validator's own checks. `judge` refuses a document for a reason of
    /// the host's own: a field no request of that host can hold, or one
    /// its settings leave out. A later call replaces the judge, and
    /// [`Self::judged_also_by`] keeps it.
    ///
    /// The validator asks the judge first, at every door that validates
    /// over this catalog, and answers a refusal as it answers its own. The
    /// doors are a start and a later document ([`PolicySpec::validate_in`]),
    /// the operator door's apply, enforce, dry run and roll back, a
    /// record's entry, the dry run of a host with no store, and a document
    /// a controller pushes. At each one the refusal is in the judge's words
    /// and the document in force stays.
    ///
    /// Where a binding says `override: allowed`, the validator checks the
    /// document once more for each profile a request may name, with that
    /// binding's profile written as the named one and its canary left out.
    /// The judge is asked of each such document too. A refusal there
    /// leaves that profile out of those a request may name, and the
    /// document stands.
    ///
    /// What a judge may assume: the document is as it was read, and nothing
    /// of it is checked yet. At the operator door, a record's entry, a
    /// rollback and a push, its `generation` is the number the door wrote
    /// and not the document's own line. The judge is asked on any thread
    /// and more than once a document: of the standing document again, of a
    /// record and of a rollback too. It reads the document against its
    /// host's settings. It waits for nothing and takes no lock a request
    /// holds. A judge that panics is held where a door holds a document's
    /// fault, as a stage's check that panics is.
    ///
    /// A judge builds no stage, so the table keeps its number: an engine
    /// keeps a profile's stages from one document to the next over a
    /// judged table as over that table with no judge. No request reads the
    /// catalog, and a table with no judge pays one test at each pass of the
    /// validator's entry: one a validation, and one more for each document
    /// a named profile is checked as.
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

    /// The catalog of a host that says what a caller of its requests can
    /// be. The validator asks `callers` at every place a document names a
    /// caller ([`Callers`]): a binding's `match.tenant`, each entry of a
    /// canary's `tenants`, and a binding's `match.priority`. Where the host
    /// answers a reason it refuses the document, by the field's path, its
    /// value and that reason ([`SpecError::BadField`]).
    ///
    /// The questions are asked behind the host's judge
    /// ([`Self::judged_by`]) and ahead of every check of the document's
    /// content, binding by binding in the document's order. A binding's
    /// tenants come first, its match's and then its canary's, and then
    /// its priority band. So a document that holds such a caller and a
    /// fault of its content is refused by the caller.
    ///
    /// The word opens no field: [`Self::stating_tenants`] and
    /// [`Self::stating_priorities`] do. Under those two a binding that
    /// names a caller no request of the host has would be taken and take
    /// no request, and this word refuses it. Over a catalog that does not
    /// say it the validator asks nothing here. A later call replaces the
    /// answers.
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

    /// The catalog of a host that keys a request by the request's own
    /// binding. The host owes one thing for the word: the key a request
    /// carries is read by the sources of the binding the request's facts
    /// resolve to. A host that places through `InProcess::place` or
    /// `InProcess::place_overriding` keeps the word there: the call reads
    /// the key. One that asks the engine by the placing calls alone says
    /// the word in their sum (`Self::asking_by_placing_calls`, in a build
    /// with the `in-process` feature). A host that makes its facts itself
    /// asks [`AppliedSpec::key_sources_of`] with the request's facts, and
    /// not [`AppliedSpec::key_sources_for`] with its model.
    ///
    /// Over this catalog the bindings one request can be taken by may name
    /// different keys, in a document that matches by a fact of the
    /// request: each request's key is read off its own binding. Over any
    /// other the validator holds such bindings to one key. It refuses two
    /// of them that name two keys as not in this build, by the path of
    /// the later binding's rule and with the place of the earlier
    /// binding. A host that reads the sources by
    /// the model is then answered the key those bindings name alike
    /// ([`AppliedSpec::key_sources_for`]).
    ///
    /// The spec's routing key (`view.routing_key`) is every binding's: the
    /// validator takes it in such a document over every catalog. Two
    /// bindings name different keys by their sessions rules alone.
    ///
    /// The standalone controller says the word of itself, over every
    /// catalog it is bound over: a decision there takes the key its
    /// client's frame states, and the controller derives none. So the word
    /// is each client's to keep. `InProcess::place_asked` keeps it: the
    /// call reads a frame's key off the binding that takes the request. A
    /// client that reads the sources by the model states the key that the
    /// bindings a model's requests can take name alike. Where they name
    /// two keys it states none for a model whose first binding asks such
    /// a fact, and the controller pins no request of that model.
    ///
    /// [`AppliedSpec::key_sources_of`]: crate::document::AppliedSpec::key_sources_of
    /// [`AppliedSpec::key_sources_for`]: crate::document::AppliedSpec::key_sources_for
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

    /// The catalog of a host that issues session ids. The host owes two
    /// things for the word. It lends each request an
    /// `engine::IssuedSession` (`PlaceRequest::issued_session`), with the
    /// name of the header that holds its own id of the request: the id is
    /// derived of that id. And it hands the id to its client, which sends
    /// it back under the return header of the sources its binding reads
    /// (`KeySources::issues`).
    ///
    /// The validator takes a sessions rule that says `issue_session_id`
    /// over this catalog. Over any other it refuses the word as not in
    /// this build, so no host takes a word it does not keep. A build
    /// without the `in-process` feature has no `IssuedSession`, and no
    /// catalog that says so.
    ///
    /// The standalone controller says the word of itself, over every
    /// catalog it is bound over. It issues no id: its clients owe both
    /// things where they ask it, and a frame states the issued id as its
    /// request's key.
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

    /// The catalog of a host that holds a labelled binding's requests to
    /// the workers that carry its labels. The host owes one thing for the
    /// word: it decides every request through the engine over worker
    /// lists (`InProcess`), which holds each such request to those workers
    /// itself. A host that hands the engine rows of its own has no door
    /// to a binding's labels in this build, and does not say the word.
    ///
    /// The validator takes a binding that states `labels` over this
    /// catalog. Over any other it refuses the field as not in this build:
    /// under a host that does not hold it, such a binding's requests would
    /// be placed on workers the binding leaves out. A build without the
    /// `in-process` feature has no engine over worker lists, and no
    /// catalog that says so.
    ///
    /// The standalone controller says the word of itself, over every
    /// catalog it is bound over: it decides each frame through that
    /// engine.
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

    /// The catalog of a host that answers a refused request by the
    /// `refusal` block of the place that refused it. The host lends each
    /// placing call a cell that holds none
    /// (`PlaceRequest::refusal_block_kept`), reads the block beside the
    /// refusal (`PlaceRequest::refusal_block`), and answers with the
    /// block's status and its headers. It keeps the cell of the call that
    /// held a request, for the wait that runs out (`Turn::Waited`).
    ///
    /// A written block is for such a host: under any other, the answer
    /// would keep the host's own status and drop the block's headers. So
    /// the validator refuses a block that an admission which is on writes,
    /// at the block's path, under a catalog that does not say this. A
    /// place that writes no block asks no word.
    ///
    /// The word is of the requests that the host's own engine decides. A
    /// call that asks a controller hands no block of its controller's
    /// answer. The standalone controller answers no request and says no
    /// such word, whatever catalog it is handed: it refuses a written
    /// block, as any such catalog does.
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

    /// The catalog of a host that asks the engine by its placing calls
    /// alone: `InProcess::place`, `InProcess::place_by`,
    /// `InProcess::place_overriding`, `InProcess::place_asked` and
    /// `InProcess::place_asked_overriding`, with what their answers hand
    /// on. The host owes one thing for the word: it asks the engine by no
    /// other road, and no maker of its own makes a request
    /// (`RequestMaker`).
    ///
    /// The word is a sum. It says each word those calls keep with nothing
    /// more asked of their host, and today that is five:
    ///
    /// - [`Self::keying_by_binding`]. Each call makes the request itself,
    ///   and reads its key off the binding that takes it.
    /// - [`Self::following_first_decisions`]. A pair's decode decided again
    ///   is asked of the placement its first call answered
    ///   (`Placement::decode_again`), under the guard that holds the pair's
    ///   first decision.
    /// - `Self::reading_holders_by_profile`. Each call names a request who
    ///   holds its prompt from the rows of the profile that decides it.
    /// - `Self::stating_deciding_places`. Each call makes the request
    ///   itself, and states it the places of the profile that decides it
    ///   on a ring the host lends: a canary profile's own for a request
    ///   its binding's canary takes, and its own binding's profile's where
    ///   a fact of the request chooses among bindings of two rules.
    /// - `Self::estimating_uncached_tokens`. Each call makes the request
    ///   itself, and takes its estimated uncached tokens ahead of its
    ///   binding, once a call.
    ///
    /// A word joins the sum only where the placing calls keep it by
    /// themselves, and a case through `InProcess::place` shows that they
    /// do. From that landing every host that says the sum takes what the
    /// word opens. A word of what a host states, lends, hands or holds is
    /// that host's own to say, and the sum says none
    /// ([`Self::stating_tenants`], [`Self::stating_priorities`],
    /// [`Self::lending_rings`], [`Self::naming_profiles`],
    /// [`Self::holding_labels`]). It says nothing of a request its host
    /// places by no engine.
    ///
    /// A host with a maker or rows of its own does not say the sum. It
    /// says each word it keeps, by that word's own call.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn asking_by_placing_calls(self) -> Self {
        self.keying_by_binding()
            .following_first_decisions()
            .reading_holders_by_profile()
            .stating_deciding_places()
            .estimating_uncached_tokens()
    }

    /// The catalog of a host whose requests the engine takes their
    /// estimated uncached tokens of itself: a request's size less the
    /// deepest prefix of its prompt that a worker of its list holds by
    /// the model's index of cache events. The placing calls make each
    /// request themselves
    /// and take the estimate ahead of the request's binding, once a call,
    /// from the list the request is lent. So their sum says the word
    /// ([`Self::asking_by_placing_calls`]). One host says it by itself:
    /// the standalone controller, which takes the estimate where it
    /// decides a single request's frame. Any other host with a maker of
    /// its own states no estimate.
    ///
    /// The validator takes over this catalog a binding that matches by the
    /// estimate (`match.uncached_tokens`), of any plan: a pair is estimated
    /// over its prefill list, and so is an encode request, over the
    /// prefill list of its three. Over any other it refuses the field as
    /// not in this build, by its path: under a host that states no
    /// estimate such a binding would take no request, or every one. Over
    /// the catalog of a host whose requests are made of frames it takes
    /// the field on a binding of the plan `single` alone
    /// (`Self::stating_places_by_frames`, in a build with the `controller`
    /// feature).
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

    /// The catalog of a host that reads who holds a prompt by the rows of
    /// the profile that decides the request. The engine over worker lists
    /// keeps a table of holders for each set of such rows beside a list,
    /// and the placing calls read a request's own. So their sum says the
    /// word ([`Self::asking_by_placing_calls`]), and no host says it by
    /// itself: a host with rows of its own names a model's rows by one
    /// profile's words (`Engine::affinity_rows_cap`).
    ///
    /// The validator takes over this catalog two profiles that read who
    /// holds a prompt by rows of their own for one model's requests, in a
    /// document that matches by a fact of the request. Over any other it
    /// refuses the later one as not in this build, by its path.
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

    /// Whether the host reads who holds a prompt by each profile's own
    /// rows.
    pub(crate) fn reads_holders_by_profile(&self) -> bool {
        self.reads_holders_by_profile
    }

    /// The catalog of a host whose requests state, on a lent ring, the
    /// places of the profile that decides them. The placing calls make
    /// each request themselves, in two ways. They ask its binding's canary
    /// of the made request: one the canary takes is stated the canary
    /// profile's places in the place of the binding's own, where that
    /// profile reads a hash ring by a place of its own. And where a fact of
    /// the request chooses among a model's bindings, they find the
    /// request's own binding ahead of its making: it is stated that
    /// binding's profile's places, where two of those bindings read the
    /// ring by two rules. So their sum says the word
    /// ([`Self::asking_by_placing_calls`]), and no host says it by itself:
    /// a host with a maker of its own states a request one list of places,
    /// by the word of its binding's own profile, or of its model's first
    /// profile that reads a ring where a fact of the request chooses.
    ///
    /// The validator takes two things over this catalog. One is a canary
    /// whose profile reads a hash ring by a place of its own, on a binding
    /// of one profile. The other is a second profile that reads a hash
    /// ring by a rule of its own for one model's requests, in a document
    /// that matches by a fact of the request: on two bindings, as a shadow
    /// or as a profile a request names. It takes both too over a catalog
    /// that lends no ring ([`Self::lending_rings`]), where each ring stage
    /// places by its own ring. Over a lender that does not say this word it
    /// refuses each as not in this build, by its path. Over the standalone
    /// controller's catalog, which lends its ring to some requests alone,
    /// it refuses the canary so and takes the second profile
    /// (`Self::stating_places_by_frames`, in a build with the `controller`
    /// feature).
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

    /// The catalog of a host whose requests are made of frames: the
    /// standalone controller's, whatever catalog it was handed. A frame
    /// states one list of ring places, by the word of the profile that
    /// decides its request (its binding's own, or the one the request
    /// names), and the controller lends its ring to a request whose frame
    /// states one. A request that the binding's canary takes is decided
    /// over that list, and by the stage's own ring where the frame states
    /// none. The placing calls state such a request the canary profile's
    /// own places ([`Self::stating_deciding_places`]), so a host's own
    /// process may pick another worker for it.
    ///
    /// So the validator refuses over this catalog a canary whose profile
    /// reads a hash ring by a place of its own, on a binding of one
    /// profile, as not in this build and by its path. The call takes the
    /// word of the deciding profile's places off with it: no frame states
    /// a canary profile's.
    ///
    /// It says the word of a request's estimated uncached tokens with it
    /// (`Self::estimating_uncached_tokens`, in a build with the
    /// `in-process` feature), whatever the catalog it was handed says. No
    /// frame carries an estimate. Such a host takes it where it decides a
    /// single request's frame: of the frame's block hashes, over its own
    /// list and its own index of cache events. So the validator takes over
    /// this catalog a match by the estimate on a binding of the plan
    /// `single`. It refuses the field on a binding of any other plan, by
    /// the field's path: no pair's frame and no encode request's is
    /// estimated.
    ///
    /// Two bindings of one model that read the ring by two rules stand
    /// over this catalog, in a document that matches by a fact of the
    /// request. A frame's binding is found by the frame's own facts, where
    /// the frame is made and where it is decided, and its one list is the
    /// deciding profile's, that binding's or the one the request names: no
    /// frame is decided over another profile's list, as a canary's would
    /// be. Under a binding whose own profile places a routing value by its
    /// own text, a frame that names a profile states that place alone. The
    /// validator takes them as over a catalog that lends no ring, which
    /// the controller's says.
    ///
    /// The estimate is the one fact that the two ends do not share: a
    /// frame is made where none is taken, or another one. Its key, its
    /// ring places and the profile it names were read there, off the
    /// binding that its whole prompt finds. So the validator holds over
    /// this catalog each two bindings that the estimate tells apart to one
    /// key and to one reading of the ring, and lets no request name its
    /// profile on either.
    #[cfg(feature = "controller")]
    pub(crate) fn stating_places_by_frames(mut self) -> Self {
        self.states_places_by_frames = true;
        self.states_deciding_places = false;
        self.estimates_uncached_tokens = true;
        self
    }

    /// Whether the host's requests are made of frames, which state one
    /// list of ring places.
    pub(crate) fn states_places_by_frames(&self) -> bool {
        self.states_places_by_frames
    }

    /// The catalog of a host that hands a pair's decode decided again the
    /// pair's first decision. The host owes one thing for the word: that
    /// decode is asked with what its first decision held. A host that
    /// places through `InProcess::place` keeps the word there: the pair's
    /// target says whether its canary took the pair, and the call's guard
    /// holds that target. So does each placing call, and their sum says
    /// the word (`StageRegistry::asking_by_placing_calls`): a named
    /// request is decided under a document that holds no canary, both
    /// times, and a controller's answer is decided no decode again by this
    /// engine. So does a host that hands the pair's first target to
    /// `PairLists::decide`. A host that decides over raw ids
    /// hands the first decision's seed to `Engine::decide_decode_held`.
    /// `Engine::decide_decode` alone is handed no first decision: a host
    /// that decides a later decode by it does not say the word.
    ///
    /// The validator takes a `canary` on a `pd-pair` binding and on an
    /// `epd` binding over this catalog: a pair's canary is asked once, at
    /// the pair's first decision, and decides both of the pair's
    /// decisions, an encode request's pair among them, so a decode
    /// decided again follows its first decision. An `epd` canary that
    /// names a profile for the encode side is asked by the encode pass
    /// too, ahead of that first decision and by the same facts: the
    /// request's items and its pair fall on one side. Over any other
    /// catalog the validator
    /// refuses the canary as not in this build, by its path, so no host
    /// takes a word it does not keep. The standalone controller says the
    /// word of itself, over whatever catalog it is handed: it decides a
    /// decode again off a file of leases, which keeps beside a pair's
    /// decode side whether the binding's canary decided the pair, and the
    /// decode call's decision follows that word.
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
    /// gateway, and counts a limit for every gateway at once. The
    /// validator builds each hold through it at the whole share, and each
    /// limit's budget with the limit's whole amount, whatever the document
    /// states.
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

    /// Adds a loaded plugin under the name it was loaded under. A document
    /// names it in its `plugins` block and at one place of a profile, under
    /// `filter`, `score` or `pick`: the place says which stage the plugin
    /// serves. Refused when a stage or a plugin holds the name.
    ///
    /// The stages are the adapters a host builds in code
    /// ([`PluginFilter`](crate::plugins::shared::PluginFilter),
    /// [`PluginScorer`](crate::plugins::shared::PluginScorer) and
    /// [`PluginPicker`](crate::plugins::shared::PluginPicker)), with no
    /// fallback stage: where the plugin does not answer, the document's
    /// `failure` word decides. Each validation takes one hold on the
    /// plugin, so the profiles of one engine share one observer of the
    /// lifecycle. A scorer's stage or a picker's is told the events the
    /// plugin's row lists, and a filter's is told none: validation refuses
    /// a document that names such a plugin under `filter` alone.
    ///
    /// Validation refuses a document that names a plugin under a name the
    /// engine refuses requests under. It also refuses one that names a
    /// plugin at a place of a kind the plugin said it does not serve when
    /// it was loaded.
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

/// What `held`, the stages of one kind, holds under `name`: the one lookup
/// behind the three kinds. A name the engine refuses under ([`KEPT`]) that
/// a stage of the kind holds answers [`Found::Kept`], ahead of any build:
/// no factory runs for it. One that no stage of the kind holds answers
/// `None`, as any other name does. A plain factory's stage is asked its
/// name (`answers`) at every build, as a registration asks it once: one
/// that answers another name than the one it is held under is dropped
/// here ([`Found::Misnamed`]).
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

/// The names by kind, the plugins' names, what the host says of itself, and
/// the table's number. The host says whether it states a request's tenant
/// and its priority band, whether it lends its ring, whether it keys a
/// request by its own binding, whether it hands the engine a profile's
/// name, whether it issues session ids, whether it holds a binding's
/// labels, whether it finds a pair's binding by its request, whether it
/// hands a later decode its pair's first decision and whether its load
/// reports restate an admission's load limits. A factory has nothing to print.
impl fmt::Debug for StageRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageRegistry")
            .field("filters", &self.filters().collect::<Vec<_>>())
            .field("scorers", &self.scorers().collect::<Vec<_>>())
            .field("pickers", &self.pickers().collect::<Vec<_>>())
            .field("plugins", &self.plugins().collect::<Vec<_>>())
            .field("states_tenants", &self.states_tenants)
            .field("states_priorities", &self.states_priorities)
            .field("states_hosts", &self.states_hosts)
            .field("lends_rings", &self.lends_rings)
            .field("keys_by_binding", &self.keys_by_binding)
            .field("names_profiles", &self.names_profiles)
            .field("issues_session_ids", &self.issues_session_ids)
            .field("holds_labels", &self.holds_labels)
            .field("holds_requests", &self.holds_requests)
            .field("answers_refusal_blocks", &self.answers_refusal_blocks)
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
