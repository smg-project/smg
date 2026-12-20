//! The policy document: its schema and validator, routing key sources, operator calls on a document
//! in force, and what a gateway's routing settings mean.

use std::{collections::BTreeMap, sync::Arc};

use self::spec::HashDepths;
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
    TenantRateLimit, TenantSpec, Unreported, ViewListPositions, ViewLists, ViewSpec,
    WarmupSliceParams, Weight, API_VERSION, DENIED_HEADERS, FILTERS, KEY_BYTES,
    MANUAL_SESSION_HEADER, MAX_ADMISSIONS, MAX_BLOCK_HASHES, MAX_ENGINES, MAX_HEADERS, MAX_LABELS,
    MAX_SIGNALS, MAX_ZONES, OVERLOAD_WAITING_REQUESTS, PICKERS, PRESETS, SCORERS,
};

type Build<T> = (T, HashDepths, Arc<[SignalColumn]>);

enum BuildFor<'a, T> {
    Validation,
    Application(&'a mut NamedBuilds<T>),
    Override,
}

/// An override that affects validation must be installed from that same
/// build. A declined name stays declined even if the host changes its mind.
struct NamedBuilds<T> {
    checked: BTreeMap<(usize, String), Option<Box<Build<T>>>>,
}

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

    #[cfg(feature = "in-process")]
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
