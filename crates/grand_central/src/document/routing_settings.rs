mod translation;

use std::collections::BTreeMap;

use serde_json::Value;

use self::translation::{
    both_families, override_lands, presets, three_sided, written, written_from, written_with,
    Planned,
};
// The metric is named only by a doc link of this module and by its cases.
#[cfg(any(test, doc))]
use crate::policies::power_of_two::PowerOfTwoMetric;
use crate::{
    document::spec::{
        Assignment, IndexKind, Pairing, PlanName, PolicySpec, SpecError, MANUAL_SESSION_HEADER,
        OVERLOAD_TOKEN_USAGE, OVERLOAD_WAITING_REQUESTS, STOCK,
    },
    policies::cache_aware::{
        DEFAULT_WARMUP_BLOCKS, DEFAULT_WARMUP_DIVERT_EVERY, DEFAULT_WARMUP_SECS,
        DEFAULT_WARMUP_SHARE, DEFAULT_WARMUP_THIN_RATIO,
    },
    stages::StageRegistry,
};

/// Closed: a literal with no rest stops its build at a new setting.
#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a literal with no rest stops its build at a new setting"
)]
pub struct RoutingSettings {
    pub mode: ModeSettings,
    pub policy: PolicySettings,
    pub enable_igw: bool,
    pub connection_mode: ConnectionModeSetting,
    pub policy_spec: Option<PolicySpec>,
    /// Its spelling in the configuration where the pin is on, and none where it is off.
    pub grouped_dp_sticky: Option<&'static str>,
    pub dp_minimum_tokens_scheduler: bool,
    pub pd_pairing_mode: Pairing,
    pub worker_warmup_secs: u64,
    pub worker_warmup_share: f32,
    pub worker_warmup_blocks: usize,
    pub worker_warmup_thin_ratio: f32,
    pub worker_warmup_divert_every: u64,
    pub routing_key_override: RoutingKeyOverrideSettings,
    /// Writes each threshold as a load limit (plain `single` and SGLang/TokenSpeed PD need stated
    /// or off-default; non-IGW HTTP PD follows its pair). With no limits, disables defaults.
    pub worker_overload_protection: bool,
    /// None writes no limit of waiting requests.
    pub worker_overload_waiting_requests: Option<usize>,
    /// None writes no limit of token usage.
    pub worker_overload_token_usage: Option<f64>,
    /// Whether `(waiting_requests, token_usage)` were stated; see `worker_overload_protection`.
    pub worker_overload_stated: (bool, bool),
    pub worker_overload_shed: bool,
    /// Homogeneous PD pool runtime (`"sglang"`, `"tokenspeed"`, `"vllm"`, etc.) for PD defaults.
    pub pd_runtime: Option<&'static str>,
}

const SINGLE_WAITING_ON: bool = false;
const SINGLE_TOKEN_USAGE_ON: bool = false;

impl Default for RoutingSettings {
    /// The overload thresholds are the worker crate's two defaults, 8 queued requests and a usage
    /// of 0.8.
    fn default() -> Self {
        Self {
            mode: ModeSettings::Regular,
            policy: PolicySettings::Random,
            enable_igw: false,
            connection_mode: ConnectionModeSetting::Http,
            policy_spec: None,
            grouped_dp_sticky: None,
            dp_minimum_tokens_scheduler: false,
            pd_pairing_mode: Pairing::Lenient,
            worker_warmup_secs: DEFAULT_WARMUP_SECS,
            worker_warmup_share: DEFAULT_WARMUP_SHARE,
            worker_warmup_blocks: DEFAULT_WARMUP_BLOCKS as usize,
            worker_warmup_thin_ratio: DEFAULT_WARMUP_THIN_RATIO,
            worker_warmup_divert_every: DEFAULT_WARMUP_DIVERT_EVERY,
            routing_key_override: RoutingKeyOverrideSettings::default(),
            worker_overload_protection: true,
            worker_overload_waiting_requests: Some(OVERLOAD_WAITING_REQUESTS as usize),
            // This is the worker crate's `DEFAULT_TOKEN_USAGE_CEILING`, written out because this
            // module builds without that crate; keep the two equal.
            worker_overload_token_usage: Some(OVERLOAD_TOKEN_USAGE),
            worker_overload_stated: (false, false),
            worker_overload_shed: false,
            pd_runtime: None,
        }
    }
}

impl RoutingSettings {
    /// A provider mode places by no routing policy: a host asks here ahead of the document.
    pub fn provider_alone(&self) -> Option<&'static str> {
        match self.mode {
            ModeSettings::Provider(provider) => (!self.enable_igw).then_some(provider),
            ModeSettings::Regular
            | ModeSettings::PrefillDecode { .. }
            | ModeSettings::EncodePrefillDecode { .. } => None,
        }
    }
}

/// How a gateway reaches its workers, as the configuration names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConnectionModeSetting {
    Http,
    Grpc,
    Zmq,
}

/// Closed: a literal with no rest stops its build at a new setting.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a literal with no rest stops its build at a new setting"
)]
pub struct RoutingKeyOverrideSettings {
    pub enabled: bool,
    pub headers: Vec<String>,
    /// Zero here or in `max_idle_secs` keeps every key pinned for ever: a table full of such keys
    /// records no new key.
    pub eviction_interval_secs: u64,
    /// Zero here or in `eviction_interval_secs` keeps every key pinned for ever: a table full of
    /// such keys records no new key.
    pub max_idle_secs: u64,
    pub assignment_mode: Assignment,
}

impl Default for RoutingKeyOverrideSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            headers: vec![MANUAL_SESSION_HEADER.to_owned()],
            eviction_interval_secs: 60,
            max_idle_secs: 4 * 3600,
            assignment_mode: Assignment::Delegate,
        }
    }
}

/// The kinds of worker a gateway routes to.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ModeSettings {
    Regular,
    PrefillDecode {
        prefill_policy: Option<PolicySettings>,
        decode_policy: Option<PolicySettings>,
    },
    EncodePrefillDecode {
        encode_policy: Option<PolicySettings>,
        prefill_policy: Option<PolicySettings>,
        decode_policy: Option<PolicySettings>,
    },
    Provider(&'static str),
}

/// What the `power_of_two` policy compares its candidates by, as the configuration says it:
/// [`PowerOfTwoMetric`], with the price of a request in the configuration's width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LoadMetricSetting {
    ExpectedWait,
    Requests,
    LeastRequests,
    ResidentTokens {
        /// The price of one request, in context tokens.
        request_tokens: u64,
    },
}

/// A routing policy under its name in the configuration, with its settings.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PolicySettings {
    Random,
    RoundRobin,
    Passthrough,
    CacheAware {
        cache_threshold: f32,
        balance_abs_threshold: usize,
        balance_rel_threshold: f32,
        balance_prefix_margin_tokens: u32,
        balance_uncached_credit: bool,
        /// The seconds between two sweeps of the index. Zero sweeps nothing.
        eviction_interval_secs: u64,
        max_tree_size: usize,
        block_size: usize,
        balance_token_usage_threshold: f32,
        overload_token_usage_threshold: f32,
        /// The document carries it under the tree index alone: the classic hash index reads no
        /// decay.
        overlap_decay: f32,
        /// The temperature of the pick. Zero takes the best candidate.
        selection_temperature: f32,
        cache_index: IndexKind,
        /// `None` takes the index kind's default.
        cache_ttl_secs: Option<u64>,
        cache_boundaries: Vec<usize>,
        selection_policy: Option<String>,
        /// The milliseconds an optimistic booking lives. Zero books none.
        selection_accounting_ttl_ms: u64,
    },
    PowerOfTwo {
        load_metric: LoadMetricSetting,
    },
    LeastLoad {
        kv_pressure_weight: f64,
        mean_prefill_tokens: u32,
        default_throughput: f64,
    },
    Bucket {
        balance_abs_threshold: usize,
        balance_rel_threshold: f32,
        bucket_adjust_interval_secs: usize,
    },
    Manual {
        eviction_interval_secs: u64,
        max_idle_secs: u64,
        assignment_mode: Assignment,
    },
    ConsistentHashing,
    PrefixHash {
        prefix_token_count: usize,
        load_factor: f64,
        balance_abs_threshold: usize,
        cache_boundaries: Vec<usize>,
    },
}

impl PolicySettings {
    /// The policy's name in the configuration, which is its preset's.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::RoundRobin => "round_robin",
            Self::Passthrough => "passthrough",
            Self::CacheAware { .. } => "cache_aware",
            Self::PowerOfTwo { .. } => "power_of_two",
            Self::LeastLoad { .. } => "least_load",
            Self::Bucket { .. } => "bucket",
            Self::Manual { .. } => "manual",
            Self::ConsistentHashing => "consistent_hashing",
            Self::PrefixHash { .. } => "prefix_hash",
        }
    }

    /// The settings a gateway's own registry builds from the name alone
    /// (`PolicyFactory::create_by_name`). `None` for a name with no preset.
    pub fn of_label(name: &str) -> Option<Self> {
        Some(match name {
            "random" => Self::Random,
            "round_robin" => Self::RoundRobin,
            "passthrough" => Self::Passthrough,
            "consistent_hashing" => Self::ConsistentHashing,
            "power_of_two" => Self::PowerOfTwo {
                load_metric: LoadMetricSetting::ExpectedWait,
            },
            "least_load" => Self::LeastLoad {
                kv_pressure_weight: 0.15,
                mean_prefill_tokens: 1024,
                default_throughput: 2000.0,
            },
            "bucket" => Self::Bucket {
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.0001,
                bucket_adjust_interval_secs: 5,
            },
            "manual" => Self::Manual {
                eviction_interval_secs: 60,
                max_idle_secs: 14_400,
                assignment_mode: Assignment::Random,
            },
            "prefix_hash" => Self::PrefixHash {
                prefix_token_count: 256,
                load_factor: 1.25,
                balance_abs_threshold: 10,
                cache_boundaries: Vec::new(),
            },
            "cache_aware" => Self::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                balance_prefix_margin_tokens: 0,
                balance_uncached_credit: false,
                eviction_interval_secs: 30,
                max_tree_size: 10_000,
                block_size: 16,
                balance_token_usage_threshold: 1.0,
                overload_token_usage_threshold: 1.0,
                overlap_decay: 0.0,
                selection_temperature: 0.0,
                cache_index: IndexKind::Tree,
                cache_ttl_secs: None,
                cache_boundaries: Vec::new(),
                selection_policy: None,
                selection_accounting_ttl_ms: 0,
            },
            _ => return None,
        })
    }
}

/// Why a set of routing settings has no policy document to run.
#[derive(Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum RoutingSettingsError {
    #[error("{setting} = {value}: {reason}")]
    UnsupportedSetting {
        setting: &'static str,
        value: String,
        reason: &'static str,
    },
    #[error("the {policy} preset has no {stage} stage")]
    NoStage {
        policy: &'static str,
        stage: &'static str,
    },
    #[error("the {policy} preset has no {part}")]
    NoPart {
        policy: &'static str,
        part: &'static str,
    },
    #[error(transparent)]
    Document(#[from] SpecError),
    #[error("the routing flags and the policy document disagree at {at}: the flags mean {flags}, the document says {document}")]
    Disagreement {
        at: String,
        flags: String,
        document: String,
    },
    /// The call answers no document; a host leaves that label out and calls again
    /// ([`RoutingSettings::policy_document_with_labels`]).
    #[error("the policy label of model {model:?} names {policy:?}: {reason}")]
    Label {
        model: String,
        policy: String,
        reason: String,
    },
}

/// Request families a gateway serves that its policy document binds no plan for, grouped by one
/// cause ([`RoutingSettings::left_out`]); each such request is declined.
#[derive(Debug, PartialEq)]
#[non_exhaustive]
pub struct LeftOut {
    pub plans: Vec<PlanName>,
    pub refusal: Option<RoutingSettingsError>,
}

impl std::fmt::Display for LeftOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let plans: Vec<&str> = self.plans.iter().map(|plan| plan.name()).collect();
        let plans = plans.join(", ");
        match &self.refusal {
            Some(refusal) => write!(f, "{plans} ({refusal})"),
            None => f.write_str(&plans),
        }
    }
}

const FAMILIES: [PlanName; 3] = [PlanName::Single, PlanName::PdPair, PlanName::Epd];

#[derive(Default)]
struct Tried {
    served: Option<[bool; 3]>,
    passed: Vec<([bool; 3], RoutingSettingsError)>,
}

impl Tried {
    fn plan(&mut self, (document, _): &Planned<'_>) -> [bool; 3] {
        let binds = FAMILIES.map(|family| document.binds(family));
        self.served.get_or_insert(binds);
        binds
    }

    fn passed_over(&mut self, binds: [bool; 3], refusal: RoutingSettingsError) {
        self.passed.push((binds, refusal));
    }

    fn none_passed(&mut self) {
        self.passed.clear();
    }

    fn left_out(self, document: &PolicySpec) -> Vec<LeftOut> {
        let mut left = self.served.unwrap_or_default();
        for (out, family) in left.iter_mut().zip(FAMILIES) {
            *out = *out && !document.binds(family);
        }
        let mut claimed = |binds: [bool; 3]| -> Vec<PlanName> {
            let mut plans = Vec::new();
            for ((out, bound), family) in left.iter_mut().zip(binds).zip(FAMILIES) {
                if *out && bound {
                    *out = false;
                    plans.push(family);
                }
            }
            plans
        };
        // From the last plan passed over: a family is that plan's, and no earlier plan's.
        let mut passed = Vec::with_capacity(self.passed.len());
        for (binds, refusal) in self.passed.into_iter().rev() {
            passed.push((claimed(binds), Some(refusal)));
        }
        let mut records: Vec<LeftOut> = Vec::new();
        for (plans, refusal) in passed.into_iter().rev() {
            if plans.is_empty() {
                continue;
            }
            match records.iter_mut().find(|record| record.refusal == refusal) {
                Some(record) => record.plans.extend(plans),
                None => records.push(LeftOut { plans, refusal }),
            }
        }
        let plans = claimed([true; 3]);
        if !plans.is_empty() {
            let refusal = None;
            records.push(LeftOut { plans, refusal });
        }
        records
    }
}

fn taken(
    said: Result<PolicySpec, RoutingSettingsError>,
    checked: bool,
    stages: &StageRegistry,
) -> Result<Result<PolicySpec, RoutingSettingsError>, RoutingSettingsError> {
    match said {
        Err(refusal @ RoutingSettingsError::UnsupportedSetting { .. }) => Err(refusal),
        Ok(document) if checked => match document.validate_in(stages, &[]) {
            Ok(_) => Ok(Ok(document)),
            Err(refused) => Err(RoutingSettingsError::Document(refused)),
        },
        said => Ok(said),
    }
}

fn unsupported(
    setting: &'static str,
    value: impl ToString,
    reason: &'static str,
) -> RoutingSettingsError {
    RoutingSettingsError::UnsupportedSetting {
        setting,
        value: value.to_string(),
        reason,
    }
}

impl RoutingSettings {
    /// The document is not validated here, except a plan with an encode side and the two-family
    /// plan the sticky override places; the controller validates it where applied.
    pub fn policy_document(&self) -> Result<PolicySpec, RoutingSettingsError> {
        self.policy_document_in(&STOCK)
    }

    /// A host asks every call of the planner over one catalog, the one its document is validated
    /// over.
    pub fn policy_document_in(
        &self,
        stages: &StageRegistry,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        self.decided(stages, &mut None)
    }

    fn decided(
        &self,
        stages: &StageRegistry,
        tried: &mut Option<&mut Tried>,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        refuse_unsupported(self)?;
        if let Some(three) = three_sided(&self.mode, &self.policy, self.enable_igw)? {
            if let Some(said) = self.plan_tried(three, true, stages, tried) {
                return said;
            }
        }
        if let Some(both) = both_families(self)? {
            // Checked where it binds more than the gateway's document bound before it: in the
            // encode mode, and where the sticky override places a policy under many routers.
            let encode_mode = matches!(self.mode, ModeSettings::EncodePrefillDecode { .. });
            let overridden = self.routing_key_override.enabled;
            let ruled = override_lands(&self.mode, &self.policy, overridden, self.enable_igw);
            if let Some(said) = self.plan_tried(both, encode_mode || ruled, stages, tried) {
                return said;
            }
        }
        let own = presets(self)?;
        if let Some(tried) = tried {
            tried.plan(&own);
        }
        written(self, own, stages.lends_rings())
    }

    fn plan_tried(
        &self,
        planned: Planned<'_>,
        checked: bool,
        stages: &StageRegistry,
        tried: &mut Option<&mut Tried>,
    ) -> Option<Result<PolicySpec, RoutingSettingsError>> {
        let binds = tried.as_deref_mut().map(|tried| tried.plan(&planned));
        let said = written(self, planned, stages.lends_rings());
        match taken(said, checked, stages) {
            Ok(said) => Some(said),
            Err(refusal) => {
                if let (Some(tried), Some(binds)) = (tried, binds) {
                    tried.passed_over(binds, refusal);
                }
                None
            }
        }
    }

    /// The families of requests that a gateway of these settings serves and that `document`, its
    /// document in force, binds no plan for.
    pub fn left_out(&self, document: &PolicySpec) -> Result<Vec<LeftOut>, RoutingSettingsError> {
        self.left_out_in(document, &STOCK)
    }

    /// [`Self::left_out`] planned over the stages `stages` holds instead of the stock ones.
    pub fn left_out_in(
        &self,
        document: &PolicySpec,
        stages: &StageRegistry,
    ) -> Result<Vec<LeftOut>, RoutingSettingsError> {
        let mut tried = Tried::default();
        self.decided(stages, &mut Some(&mut tried))?;
        if self.policy_spec.is_some() {
            tried.none_passed();
        }
        Ok(tried.left_out(document))
    }

    /// [`Self::policy_document`] with each labelled model's single requests placed by the policy
    /// its workers' `policy` label names.
    pub fn policy_document_with_labels(
        &self,
        labels: &BTreeMap<String, String>,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        self.policy_document_with_labels_in(labels, &STOCK)
    }

    /// [`Self::policy_document_with_labels`] planned over the stages `stages` holds instead of the
    /// stock ones.
    pub fn policy_document_with_labels_in(
        &self,
        labels: &BTreeMap<String, String>,
        stages: &StageRegistry,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        let document = self.policy_document_in(stages)?;
        let labels = labelled(self, labels)?;
        if labels.is_empty() {
            return Ok(document);
        }
        let plan = match three_sided(&self.mode, &self.policy, self.enable_igw)? {
            Some(three) if written_from(&three, &document) => three,
            _ => match both_families(self)? {
                Some(both) if written_from(&both, &document) => both,
                _ => presets(self)?,
            },
        };
        written_with(self, plan, &labels, stages.lends_rings())
    }

    /// No policy's name holds a colon, so the first colon parts policy from model id, whatever the
    /// id holds.
    #[must_use]
    pub fn label_profile(policy: &str, model: &str) -> String {
        format!("{policy}:{model}")
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn label_policy(profile: &str) -> Option<(&str, &str)> {
        let named = profile.split_once(':');
        named.filter(|(_, model)| !model.is_empty())
    }

    /// An unnumbered document takes number 1 because a store applies only a number above the one it
    /// holds.
    pub fn policy_document_in_force(
        &self,
        defaults: &Self,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        self.policy_document_in_force_in(defaults, &STOCK)
    }

    /// [`Self::policy_document_in_force`] planned over the stages `stages` holds instead of the
    /// stock ones.
    pub fn policy_document_in_force_in(
        &self,
        defaults: &Self,
        stages: &StageRegistry,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        let Some(given) = &self.policy_spec else {
            return self.policy_document_in(stages);
        };
        if let Some(pin) = self.grouped_dp_sticky {
            return Err(unsupported(
                "grouped_dp_sticky",
                pin,
                "beside a supplied document the pin would read the gateway's own key, which that document's key sources need not be",
            ));
        }
        let mut given = given.clone();
        if given.generation == 0 {
            given.generation = 1;
        }
        let plain = Self {
            mode: self.mode.with_defaults(),
            enable_igw: self.enable_igw,
            connection_mode: self.connection_mode,
            pd_runtime: self.pd_runtime,
            ..defaults.clone()
        };
        let overload = |settings: &Self| {
            let thresholds = (
                settings.worker_overload_waiting_requests,
                settings.worker_overload_token_usage,
                settings.worker_overload_stated,
            );
            (settings.worker_overload_protection, thresholds)
        };
        if overload(self) != overload(&plain) {
            return Err(self.overload_off_default(&plain));
        }
        let mut said = self.policy_document_in(stages)?;
        if said == plain.policy_document_in(stages)? {
            return Ok(given);
        }
        said.generation = given.generation;
        said.match_saved_ring_defaults(&given);
        said.match_overload_defaults(&given);
        said.match_index_ttl_defaults(&given);
        if said == given {
            return Ok(given);
        }
        if let Some(difference) = Self::differences(&said, &given)? {
            return Err(difference);
        }
        let (flags, document) = (written_form(&said)?, written_form(&given)?);

        // A field the reader accepts to report a validation error can be
        // absent from the written form. Let the document name that error.
        given.validate_in(stages, &[])?;
        Err(RoutingSettingsError::Disagreement {
            at: "document".to_owned(),
            flags: flags.to_string(),
            document: document.to_string(),
        })
    }

    fn overload_thresholds(&self) -> (Option<usize>, Option<f64>) {
        if self.worker_overload_protection {
            (
                self.worker_overload_waiting_requests,
                self.worker_overload_token_usage,
            )
        } else {
            (None, None)
        }
    }

    pub(super) fn overload_thresholds_for(&self, plan: PlanName) -> (Option<usize>, Option<f64>) {
        let (w, u) = self.overload_thresholds();
        if !matches!(self.pd_runtime, Some("sglang" | "tokenspeed"))
            && (plan != PlanName::Single
                || (!self.enable_igw && matches!(self.mode, ModeSettings::PrefillDecode { .. })))
        {
            return (w, u);
        }
        let (ws, us) = self.worker_overload_stated;
        let def_u = OVERLOAD_TOKEN_USAGE.to_bits();
        (
            w.filter(|&v| SINGLE_WAITING_ON || ws || v != OVERLOAD_WAITING_REQUESTS as usize),
            u.filter(|&v| SINGLE_TOKEN_USAGE_ON || us || v.to_bits() != def_u),
        )
    }

    fn overload_off_default(&self, plain: &Self) -> RoutingSettingsError {
        const STATES_ITS_OWN: &str = "a supplied document states its own load limits";
        fn shown(value: Option<impl ToString>) -> String {
            value.map_or_else(|| "none".to_owned(), |value| value.to_string())
        }
        if self.worker_overload_protection != plain.worker_overload_protection {
            unsupported(
                "worker_overload_protection",
                self.worker_overload_protection,
                STATES_ITS_OWN,
            )
        } else if self.worker_overload_waiting_requests != plain.worker_overload_waiting_requests
            || self.worker_overload_stated.0 != plain.worker_overload_stated.0
        {
            let waiting = shown(self.worker_overload_waiting_requests);
            unsupported("worker_overload_waiting_requests", waiting, STATES_ITS_OWN)
        } else {
            let usage = shown(self.worker_overload_token_usage);
            unsupported("worker_overload_token_usage", usage, STATES_ITS_OWN)
        }
    }

    fn differences(
        flags: &PolicySpec,
        document: &PolicySpec,
    ) -> Result<Option<RoutingSettingsError>, RoutingSettingsError> {
        let (flags, document) = (written_form(flags)?, written_form(document)?);
        Ok(first_difference(
            Some(&flags),
            Some(&document),
            String::new(),
        ))
    }
}

impl ModeSettings {
    fn with_defaults(&self) -> Self {
        match self {
            Self::Regular => Self::Regular,
            Self::PrefillDecode {
                prefill_policy: _,
                decode_policy: _,
            } => Self::PrefillDecode {
                prefill_policy: None,
                decode_policy: None,
            },
            Self::EncodePrefillDecode {
                encode_policy: _,
                prefill_policy: _,
                decode_policy: _,
            } => Self::EncodePrefillDecode {
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            Self::Provider(provider) => Self::Provider(provider),
        }
    }
}

fn first_difference(
    flags: Option<&Value>,
    document: Option<&Value>,
    at: String,
) -> Option<RoutingSettingsError> {
    match (flags, document) {
        (Some(Value::Object(flags)), Some(Value::Object(document))) => flags
            .keys()
            .chain(document.keys().filter(|key| !flags.contains_key(*key)))
            .find_map(|key| {
                let path = if at.is_empty() {
                    key.clone()
                } else {
                    format!("{at}.{key}")
                };
                first_difference(flags.get(key), document.get(key), path)
            }),
        (Some(Value::Array(flags)), Some(Value::Array(document))) => {
            (0..flags.len().max(document.len())).find_map(|index| {
                first_difference(
                    flags.get(index),
                    document.get(index),
                    format!("{at}[{index}]"),
                )
            })
        }
        _ if flags == document => None,
        _ => {
            let written = |value: Option<&Value>| {
                value.map_or_else(|| "nothing".to_owned(), Value::to_string)
            };
            Some(RoutingSettingsError::Disagreement {
                at,
                flags: written(flags),
                document: written(document),
            })
        }
    }
}

fn written_form(spec: &PolicySpec) -> Result<Value, RoutingSettingsError> {
    serde_json::to_value(spec).map_err(|error| SpecError::NoCanonicalForm(error.to_string()).into())
}

fn refuse_unsupported(config: &RoutingSettings) -> Result<(), RoutingSettingsError> {
    if config.dp_minimum_tokens_scheduler {
        return Err(unsupported(
            "dp_minimum_tokens_scheduler",
            true,
            "the document has no rank policy: under the controller a rank is a candidate of the profile",
        ));
    }
    translation::refuse_non_finite(config)
}

type Labelled<'a> = (&'a str, PolicySettings);

fn labelled<'a>(
    config: &RoutingSettings,
    labels: &'a BTreeMap<String, String>,
) -> Result<Vec<Labelled<'a>>, RoutingSettingsError> {
    let mut bound = Vec::with_capacity(labels.len());
    for (model, name) in labels {
        let refused = |reason: &str| RoutingSettingsError::Label {
            model: model.clone(),
            policy: name.clone(),
            reason: reason.to_owned(),
        };
        let main = name == config.policy.name();
        let unnamed = if model.is_empty() {
            Some("a binding names its model by the model's id, and this id is empty")
        } else if model.contains('*') {
            Some("a binding reads a `*` at the start or the end of a model's name as a pattern and the document refuses one anywhere else, so no binding names this model alone")
        } else {
            None
        };
        if let Some(reason) = unnamed {
            if main {
                continue;
            }
            return Err(refused(reason));
        }
        let policy = if main {
            config.policy.clone()
        } else {
            PolicySettings::of_label(name)
                .ok_or_else(|| refused(&SpecError::UnknownPreset(name.clone()).to_string()))?
        };
        bound.push((model.as_str(), policy));
    }
    Ok(bound)
}

#[cfg(test)]
#[path = "../../tests/unit/document/routing_settings/tests.rs"]
mod tests;
