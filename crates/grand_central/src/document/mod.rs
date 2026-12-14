//! The policy document: its schema and validator, where a request's routing key
//! comes from, the calls an operator makes on a document in force, and the
//! document a gateway's routing settings mean.
//!
//! A Rust caller outside this crate writes no literal of a record a policy
//! document states: the records gain fields, and a pattern of one ends with
//! `..`. No record a document states says so in its own doc, because that doc
//! is the record's description in the published schema. How such a caller
//! comes to twenty of them:
//!
//! - Ten have no start: [`ResidentWorkParams`], [`LeastCostParams`],
//!   [`BestParams`], [`BestWithTemperatureParams`], [`HasRoomParams`],
//!   [`Bounds`], [`HeaderMatch`], [`SessionsSpec`], [`CanarySpec`] and
//!   [`SignalSpec`]. Code outside this crate builds none: it deserializes
//!   one, or takes one in a spec the crate made. A [`Bounds`] of a caller's
//!   own type needs that type's read. A start comes the day a caller needs
//!   one.
//! - Eight start from their `Default`, and the caller assigns what it states
//!   otherwise: [`IndexSpec`], [`BucketParams`], [`CostMargin`], [`Match`],
//!   [`OverloadSpec`], [`KeySourceSpec`], [`HasCapacityParams`] and
//!   [`BindingSpec`].
//! - Two start from a call that takes the one field a document must write:
//!   [`ProfileSpec::of`] and [`RoutingKeySpec::of`].

#[cfg(feature = "in-process")]
use std::{collections::BTreeMap, sync::Arc};

#[cfg(feature = "in-process")]
use self::spec::HashDepths;
#[cfg(feature = "in-process")]
use crate::load::signals::SignalColumn;

pub(crate) mod applied;
#[cfg(feature = "operator")]
pub mod operator;
pub(crate) mod routing_settings;
pub(crate) mod spec;

pub use applied::AppliedSpec;
pub use routing_settings::{
    ConnectionModeSetting, LeftOut, LoadMetricSetting, ModeSettings, PolicySettings,
    RoutingKeyOverrideSettings, RoutingSettings, RoutingSettingsError,
};
pub use spec::{
    routing_key::{strip_lineage, DerivedKey, DerivedKeys, KeySource, KeySources, ISSUED_SESSION},
    AcrossRanks, Admission, AdmissionLoadLimit, AdmissionMode, AdmissionQueue, AdmissionRateLimit,
    AdmissionScheduler, AffinitySource, Assignment, BestParams, BestWithTemperatureParams,
    BindingSpec, BoundedLoadParams, Bounds, BucketParams, CanarySpec, Capacity,
    ConsistentHashParams, CostMargin, DecodePick, Digest, ExplainSpec, FilterSpec, FilterStage,
    HasCapacityParams, HasRoomParams, HeaderMatch, IndexKind, IndexSpec, KeySourceSpec,
    KvPressureParams, LeastCostParams, LeastLoadParams, LoadLimitMetric, Match, NamedPlugin, Needs,
    OverloadSpec, OverloadSwitch, OverloadWord, OverloadWordDiffers, Override, Pairing,
    PdPairPlanSpec, PickSpec, PickStage, PlanName, PlansSpec, PluginFailure, PolicySpec,
    PrefixAffinityParams, PrioritySpec, ProfileNames, ProfileSpec, QueueOrder, QueuePreemptible,
    RateLimitBy, Recovery, RefusalSpec, ResidentWorkParams, RoutingKeySpec, RulePlaced, ScoreSpec,
    ScoreStage, SessionsSpec, ShadowSpec, ShedWordDiffers, SignalSpec, SpecError, SpillParams,
    TenantSpec, Unreported, ViewListPositions, ViewLists, ViewSpec, WarmupSliceParams, Weight,
    API_VERSION, DENIED_HEADERS, FILTERS, KEY_BYTES, MANUAL_SESSION_HEADER, MAX_ADMISSIONS,
    MAX_BLOCK_HASHES, MAX_ENGINES, MAX_HEADERS, MAX_LABELS, MAX_SIGNALS, MAX_ZONES,
    OVERLOAD_WAITING_REQUESTS, PICKERS, PRESETS, SCORERS,
};

#[cfg(feature = "in-process")]
type Build<T> = (T, HashDepths, Arc<[SignalColumn]>);

/// An override that affects validation must be installed from that same
/// build. A declined name stays declined even if the host changes its mind.
#[cfg(feature = "in-process")]
#[derive(Debug)]
pub(crate) struct NamedBuilds<T> {
    checked: BTreeMap<(usize, String), Option<Box<Build<T>>>>,
}

#[cfg(feature = "in-process")]
impl<T> NamedBuilds<T> {
    fn new() -> Self {
        Self {
            checked: BTreeMap::new(),
        }
    }

    fn check(&mut self, at: usize, name: &str, result: Option<Build<T>>) -> bool {
        let accepted = result.is_some();
        self.checked.insert((at, name.into()), result.map(Box::new));
        accepted
    }

    fn take(
        &mut self,
        at: usize,
        name: &str,
        build: impl FnOnce() -> Option<Build<T>>,
    ) -> Option<Build<T>> {
        match self.checked.remove(&(at, name.into())) {
            Some(checked) => Some(*checked?),
            None => build(),
        }
    }
}
