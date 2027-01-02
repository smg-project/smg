//! Maps the gateway's configuration onto Grand Central's [`RoutingSettings`]; each policy, mode and
//! the sticky override is taken apart field by field with no `..`, so a new setting does not build
//! until the map carries it.

use std::collections::BTreeMap;

use axum::http::HeaderMap;
use smg_grand_central::{
    document::{
        AppliedSpec, Assignment, ConnectionModeSetting, IndexKind, LeftOut, LoadMetricSetting,
        ModeSettings, OverloadWord, Pairing, PolicySettings, PolicySpec, RefusalSpec,
        RoutingKeyOverrideSettings, RoutingSettings, RoutingSettingsError, SpecError, TenantSpec,
    },
    engine::RefusalBlock,
    stages::{Callers, StageRegistry},
};
use smg_worker::identity::basic::ConnectionMode;
use tracing::warn;

use super::{
    CacheIndexKind, GroupedDpSticky, ManualAssignmentMode, PdPairingMode, PolicyConfig,
    PowerOfTwoLoadMetric, RouterConfig, RoutingKeyOverrideConfig, RoutingMode,
};
use crate::{
    app_context::effective_max_concurrent_requests,
    mesh::discovery::MeshDiscoveryConfig,
    middleware::scheduler::{
        settings_from_config,
        state::{settings_for_runtime, settings_skipping_unreachable_keys},
        Class, SchedulerConfigError, SchedulerSettings,
    },
    policies::cost::DEFAULT_POLICY as DEFAULT_SELECTION_POLICY,
    tenant::{is_canonical_serving_tenant_key, is_header_tenant_key},
};

const NO_TENANT_KEY: &str = "a tenant key of this gateway: `auth:` and an authenticated caller's id, `header:` and the trusted tenant header's value, `ip:` and an address, or `anonymous`";
const HEADER_KEY_UNTRUSTED: &str = "a key any request resolves to while tenant_resolution.trust_tenant_header is off: trust the header, or name an `auth:` key, an `ip:` key or `anonymous`";
const BESIDE_SCHEDULER: &str = "a scheduler this gateway takes while priority_scheduler_enabled is on: the scheduler holds a request for its class already, and a request waits in one hold alone; switch priority_scheduler_enabled off, or leave `scheduler` out";
const HOLDS_REACH_IN_FLIGHT: &str = "a cap that max_concurrent_requests leaves room for: a held request keeps its place in flight, and with this one the caps of the holding admissions reach that bound; lower a cap, or raise the bound";
const ISSUED_UNDER_REQUEST_ID: &str = "issuing a session id under `x-request-id` (this gateway states its own id of each request there, over the issued one: name another header ahead of it)";

struct GatewayCallers {
    trusted: bool,
}

impl Callers for GatewayCallers {
    fn tenant(&self, id: &str) -> Option<&'static str> {
        if !is_canonical_serving_tenant_key(id) {
            return Some(NO_TENANT_KEY);
        }
        (is_header_tenant_key(id) && !self.trusted).then_some(HEADER_KEY_UNTRUSTED)
    }
}

impl RouterConfig {
    /// Not validated here: the controller validates a document where it is applied.
    pub fn policy_document(&self) -> Result<PolicySpec, RoutingSettingsError> {
        let document = self.routing_settings();
        let document = document.policy_document_in(&self.stage_table(None))?;
        Ok(self.capped(document))
    }

    fn capped(&self, document: PolicySpec) -> PolicySpec {
        Self::capped_with(document, self.scheduler_caps().as_ref())
    }

    fn capped_with(document: PolicySpec, caps: Option<&SchedulerSettings>) -> PolicySpec {
        match caps {
            Some(settings) => Self::capped_by(document, settings),
            None => document,
        }
    }

    /// Read once at start, so an edit of the scheduler's file takes a restart; `None` where they
    /// cannot be read: the spec built from the routing settings then takes no cap, and a supplied
    /// spec keeps its own `tenants`.
    pub(crate) fn scheduler_caps(&self) -> Option<SchedulerSettings> {
        if self.policy_spec.is_some() {
            // Only the comparison with a printed spec uses these settings: read as the spec built
            // from the routing settings reads them.
            return settings_skipping_unreachable_keys(self).ok();
        }
        match settings_for_runtime(self) {
            Ok(settings) => Some(settings),
            Err(unread) => {
                warn!(
                    "Grand Central: the spec built from the routing settings takes no priority cap: the priority scheduler's settings were not read: {unread}"
                );
                None
            }
        }
    }

    pub(crate) fn policy_document_or_unread(
        &self,
    ) -> Result<Result<PolicySpec, RoutingSettingsError>, SchedulerConfigError> {
        let settings = settings_from_config(self)?;
        let document = self.routing_settings();
        let document = document.policy_document_in(&self.stage_table(None));
        Ok(document.map(|document| Self::capped_by(document, &settings)))
    }

    fn capped_by(mut document: PolicySpec, settings: &SchedulerSettings) -> PolicySpec {
        let cap = |class: Class| {
            let mut entry = TenantSpec::default();
            entry.max_priority = Some(class.band());
            entry
        };
        if settings.default_max_class != Class::Default || !settings.tenant_policies.is_empty() {
            let every_other = cap(settings.default_max_class);
            document.tenants.insert("*".to_owned(), every_other);
        }
        for (tenant, policy) in &settings.tenant_policies {
            let entry = cap(policy.max_class);
            document.tenants.insert(tenant.as_str().to_owned(), entry);
        }
        document
    }

    /// The policy document of this configuration plus a policy for each model in `labels`, which
    /// maps a model's exact id to the preset its workers' `policy` label names.
    pub fn policy_document_with_labels(
        &self,
        labels: &BTreeMap<String, String>,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        let document = self.routing_settings();
        let document = document.policy_document_with_labels_in(labels, &self.stage_table(None))?;
        Ok(self.capped(document))
    }

    /// The policy document this gateway runs.
    pub fn policy_document_in_force(&self) -> Result<PolicySpec, RoutingSettingsError> {
        let caps = self.scheduler_caps();
        self.policy_document_in_force_over(&self.stage_table(None), caps.as_ref())
    }

    pub(crate) fn policy_document_in_force_over(
        &self,
        stages: &StageRegistry,
        caps: Option<&SchedulerSettings>,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        let defaults = Self::default().routing_settings();
        let mut settings = self.routing_settings();
        let Some(given) = &self.policy_spec else {
            let document = settings.policy_document_in_force_in(&defaults, stages)?;
            return Ok(Self::capped_with(document, caps));
        };
        // A supplied document may be the settings' own as printed, with the scheduler's caps under
        // `tenants`; compare it without them and put them back in the document in force.
        let mut plain = given.clone();
        let tenants = std::mem::take(&mut plain.tenants);
        let printed =
            !tenants.is_empty() && Self::capped_with(plain.clone(), caps).tenants == tenants;
        if printed {
            settings.policy_spec = Some(plain);
        }
        let mut document = settings.policy_document_in_force_in(&defaults, stages)?;
        if printed {
            document.tenants = tenants;
        }
        Ok(document)
    }

    pub(crate) fn left_out(
        &self,
        document: &PolicySpec,
        stages: &StageRegistry,
    ) -> Result<Vec<LeftOut>, RoutingSettingsError> {
        self.routing_settings().left_out_in(document, stages)
    }

    /// Whether `--grand-central off` can start this gateway: a supplied spec and a controller
    /// each need Grand Central on.
    pub(crate) fn classic_can_start(&self) -> bool {
        self.policy_spec.is_none() && self.grand_central_address.is_none()
    }

    /// `refusal` as a start under `--grand-central on` says it: where `--grand-central off` can
    /// start, it names that way back, which this release keeps.
    pub(crate) fn with_classic_way_back(&self, refusal: impl std::fmt::Display) -> String {
        if self.classic_can_start() {
            format!("{refusal}; pass --grand-central off to keep the classic routing policies for this release")
        } else {
            refusal.to_string()
        }
    }

    /// A setting with no Grand Central form names the way back; other refusals are said as they are.
    pub(crate) fn settings_refusal(&self, refusal: &RoutingSettingsError) -> String {
        match refusal {
            RoutingSettingsError::UnsupportedSetting { .. } => self.with_classic_way_back(refusal),
            _ => refusal.to_string(),
        }
    }

    /// Beside a supplied document the answer is yes under a provider's mode too, and the start then
    /// refuses the document by the mode's name, so a yes may still end in a refused start.
    pub(crate) fn engine_decides(&self) -> bool {
        self.grand_central
            && (self.policy_spec.is_some()
                || self.policy_spec_path.is_some()
                || self.routing_settings().provider_alone().is_none())
    }

    /// The engine pairs within the classes the gateway derives and derives none itself, so a
    /// supplied document's word is the mode they are derived under.
    pub(crate) fn pd_pairing_in_force(&self) -> PdPairingMode {
        match &self.policy_spec {
            Some(document) if self.engine_decides() => {
                Self::pd_pairing_of(document.plans.pd_pair.pairing)
            }
            _ => self.pd_pairing_mode,
        }
    }

    pub(crate) fn pd_pairing_of(pairing: Pairing) -> PdPairingMode {
        match pairing {
            Pairing::Off => PdPairingMode::Off,
            Pairing::Lenient => PdPairingMode::Lenient,
            Pairing::Strict => PdPairingMode::Strict,
        }
    }

    pub(crate) fn shed_word_of(document: &PolicySpec) -> Result<bool, String> {
        document.shed_word().map_err(|differs| {
            overload_word_differs(
                differs.at,
                OverloadWord::ShedWhenAllVetoed.name(),
                differs.word,
                ONE_SHED_WORD,
            )
        })
    }

    pub(crate) fn shed_word_in_force(&self) -> bool {
        let own = self.worker_overload_shed;
        self.supplied_shed_word().ok().flatten().unwrap_or(own)
    }

    pub(crate) fn supplied_shed_word(&self) -> Result<Option<bool>, String> {
        match &self.policy_spec {
            Some(document) if self.grand_central => Self::shed_word_of(document).map(Some),
            _ => Ok(None),
        }
    }

    /// `own` (or the stock table) with the gateway's ring lending, call placement, label holding
    /// and session ids; [`Self::stage_table`] also adds the gateway's callers and judge.
    pub fn hosted_stages(own: Option<StageRegistry>) -> StageRegistry {
        own.unwrap_or_else(StageRegistry::builtin)
            .lending_rings()
            .asking_by_placing_calls()
            .holding_labels()
            .issuing_session_ids()
            .sending_no_copies()
    }

    /// Check a document over this table, the one the start plans over: [`Self::hosted_stages`]
    /// lacks the gateway's callers and judge.
    pub fn stage_table(&self, own: Option<StageRegistry>) -> StageRegistry {
        let trusted = self.tenant_resolution.trust_tenant_header;
        let scheduler = self.priority_scheduler_enabled.then_some(BESIDE_SCHEDULER);
        // A controller's cap (`scheduler.size`) is its whole fleet's: this
        // gateway judges caps only under an explicit positive bound.
        let in_flight = if self.grand_central_address.is_some() || self.max_concurrent_requests <= 0
        {
            None
        } else {
            effective_max_concurrent_requests(self.max_concurrent_requests)
        };
        let stages = Self::hosted_stages(own).stating_tenants().naming_profiles();
        // The HTTP router for single workers, alone or beside others, sends the copies of a `shadow`.
        let alone = matches!(self.mode, RoutingMode::Regular { .. });
        let http = self.enable_igw || alone && self.connection_mode == ConnectionMode::Http;
        let stages = if http && self.grand_central_address.is_none() {
            stages.sending_copies()
        } else {
            stages
        };
        // Own process: every route holds a worker load guard for the life of each request, so the
        // table counts worker load and asks no controller.
        let stages = if self.grand_central_address.is_none() {
            stages
                .counting_worker_load()
                .asking_no_controller()
                .naming_peers()
        } else {
            stages
                .counting_no_worker_load()
                .asking_controller()
                .naming_no_peers()
        };
        let stages = if scheduler.is_none() {
            stages.holding_requests()
        } else {
            stages
        };
        let stages = stages.answering_refusal_blocks();
        // `GatewayCallers` replaces the caller resolver of `own`.
        let stages = stages.resolving_callers(GatewayCallers { trusted });
        // The judge of holds, issued ids and refusal headers runs after the host's.
        stages.judged_also_by(move |document| {
            Self::holds_fit(document, scheduler, in_flight)?;
            Self::issued_ids_return(document)?;
            Self::check_refusal_headers(document)
        })
    }

    pub(crate) fn router_watch(&self) -> Option<MeshDiscoveryConfig> {
        let named = self.discovery.as_ref();
        named.and_then(MeshDiscoveryConfig::from_discovery)
    }

    /// Validates `document` over `stages` into the form an engine is built from, with the tenant
    /// header kept out of the policy's view of a request.
    pub fn hosted_policy(
        &self,
        document: &PolicySpec,
        stages: &StageRegistry,
    ) -> Result<AppliedSpec, SpecError> {
        self.hosted_policy_with(document, stages, AppliedSpec::validate_in)
    }

    pub(crate) fn hosted_policy_with(
        &self,
        document: &PolicySpec,
        stages: &StageRegistry,
        validate: impl FnOnce(&PolicySpec, &StageRegistry, &[&str]) -> Result<AppliedSpec, SpecError>,
    ) -> Result<AppliedSpec, SpecError> {
        document.writes_no_audit_profile()?;
        validate(document, stages, &self.denied_view_headers())
    }

    pub(crate) fn overload_warnings(
        &self,
        document: &PolicySpec,
        spec: &AppliedSpec,
    ) -> Vec<String> {
        if self.policy_spec.is_none() {
            if !self.worker_overload_shed || self.grand_central_address.is_some() {
                return Vec::new();
            }
            if let Some((_, role)) = spec.overload_without_load_limits(document).first() {
                let remedy = if self.worker_overload_protection {
                    "pass --worker-overload-protection, --worker-overload-waiting-requests, or --worker-overload-token-usage"
                } else {
                    "remove --disable-worker-overload-protection before enabling --worker-overload-protection, --worker-overload-waiting-requests, or --worker-overload-token-usage"
                };
                return vec![format!(
                    "--worker-overload-shed has no overload limit for {role} workers; {remedy}"
                )];
            }
            return Vec::new();
        }
        let mut warnings = Vec::new();
        let switches: Vec<_> = document
            .bindings
            .iter()
            .enumerate()
            .filter(|(_, binding)| binding.overload.is_some())
            .map(|(at, _)| format!("bindings[{at}].overload.enabled"))
            .collect();
        if self.grand_central_address.is_none() && !switches.is_empty() {
            warnings.push(format!("The gateway ignores {}", switches.join(", ")));
        }
        for (path, role) in spec.overload_without_load_limits(document) {
            warnings.push(format!(
                "{path} requests overload handling for {role} workers but states no load limit. Set load_limits.{role} in an admission attached to the binding"
            ));
        }
        warnings
    }

    /// The request-id layer overwrites `x-request-id` on every response.
    /// A sessions rule may read it as a fallback but cannot return an issued id there.
    fn issued_ids_return(document: &PolicySpec) -> Result<(), SpecError> {
        let mut issued = document.issued_session_headers();
        match issued.find(|(_, header)| header == "x-request-id") {
            Some((rule, _)) => Err(SpecError::NotInBuild {
                path: format!("sessions.{rule}.issue_session_id"),
                what: ISSUED_UNDER_REQUEST_ID,
            }),
            None => Ok(()),
        }
    }

    fn check_refusal_headers(document: &PolicySpec) -> Result<(), SpecError> {
        use smg_grand_central::document::{FilterSpec, FilterStage, RefusalSpec};

        const RESERVED: &str = "a header a refusal may set (the gateway reserves this name)";

        fn reserved(block: &RefusalSpec) -> Option<&str> {
            block
                .headers
                .keys()
                .map(String::as_str)
                .find(|n| RefusalSpec::is_gateway_reserved(n))
        }
        for (name, admission) in &document.admissions {
            if !document.names_admission(name) {
                continue;
            }
            let conflict = |field: &str, header: &str| SpecError::BadField {
                path: format!("admissions.{name}.{field}.refusal.headers"),
                value: header.to_owned(),
                reason: RESERVED,
            };
            for (index, limit) in admission.rate_limits.iter().enumerate() {
                if let Some(header) = reserved(&limit.refusal) {
                    return Err(conflict(&format!("rate_limits[{index}]"), header));
                }
            }
            let scheduler = admission.scheduler.as_ref();
            if let Some(header) = scheduler.and_then(|scheduler| reserved(&scheduler.refusal)) {
                return Err(conflict("scheduler", header));
            }
        }
        let mut reached = None;
        for (name, profile) in &document.profiles {
            for (index, filter) in profile.filter.iter().enumerate() {
                if let FilterSpec::Params(FilterStage::HasCapacity(p)) = filter {
                    if let Some(header) = reserved(&p.refusal) {
                        if reached.get_or_insert_with(|| document.reached_profiles())(name) {
                            return Err(SpecError::BadField {
                                path: format!(
                                    "profiles.{name}.filter[{index}].has-capacity.refusal.headers"
                                ),
                                value: header.to_owned(),
                                reason: RESERVED,
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn holds_fit(
        document: &PolicySpec,
        no_hold: Option<&'static str>,
        in_flight: Option<usize>,
    ) -> Result<(), SpecError> {
        let refused = |name: &str, field: &str, value: String, reason| SpecError::BadField {
            path: format!("admissions.{name}.scheduler.{field}"),
            value,
            reason,
        };
        let mut held = 0_usize;
        for (name, admission) in &document.admissions {
            let on = admission.holds() && document.names_admission(name);
            let Some(scheduler) = admission.scheduler.as_ref().filter(|_| on) else {
                continue;
            };
            if let Some(reason) = no_hold {
                return Err(SpecError::BadField {
                    path: format!("admissions.{name}.scheduler"),
                    value: "written".to_owned(),
                    reason,
                });
            }
            let cap = scheduler.cap();
            held = held.saturating_add(usize::try_from(cap).unwrap_or(usize::MAX));
            if in_flight.is_some_and(|bound| held >= bound) {
                let cap = match scheduler.size {
                    Some(size) => size.to_string(),
                    None => format!("unset (its queues' sizes sum to {cap})"),
                };
                return Err(refused(name, "size", cap, HOLDS_REACH_IN_FLIGHT));
            }
        }
        Ok(())
    }

    /// Under a controller the judge holds no cap against this gateway's bound, so routes keep it:
    /// one fewer than the bound, 0 beside priority scheduler, bypassed when outer limiter is bypassed.
    pub(crate) fn hold_room(&self) -> Option<usize> {
        self.grand_central_address.as_ref()?;
        if self.priority_scheduler_enabled {
            return Some(0);
        }
        let bound = effective_max_concurrent_requests(self.max_concurrent_requests)?;
        Some(bound.saturating_sub(1))
    }

    /// An engine keeps a profile's stages from one spec to the next only where both were validated
    /// over the stock table or over one table of the host's own.
    pub(crate) fn hosted_policy_with_caps(
        &self,
        labels: &BTreeMap<String, String>,
        generation: u64,
        stages: &StageRegistry,
        caps: Option<&SchedulerSettings>,
    ) -> Result<(PolicySpec, AppliedSpec), String> {
        let settings = self.routing_settings();
        let document = match settings.policy_document_with_labels_in(labels, stages) {
            Ok(document) => document,
            Err(RoutingSettingsError::Label { reason, .. }) => return Err(reason),
            Err(refused) => return Err(refused.to_string()),
        };
        let mut document = Self::capped_with(document, caps);
        document.generation = generation;
        let spec = self
            .hosted_policy(&document, stages)
            .map_err(|refused| refused.to_string())?;
        Ok((document, spec))
    }

    pub(crate) fn denied_view_headers(&self) -> [&str; 1] {
        [self.tenant_resolution.tenant_header_name.as_str()]
    }

    fn routing_settings(&self) -> RoutingSettings {
        let side = |policy: Option<&PolicyConfig>| policy.map(policy_settings);
        let mode = match &self.mode {
            RoutingMode::Regular { worker_urls: _ } => ModeSettings::Regular,
            RoutingMode::PrefillDecode {
                prefill_urls: _,
                decode_urls: _,
                prefill_policy,
                decode_policy,
            } => ModeSettings::PrefillDecode {
                prefill_policy: side(prefill_policy.as_ref()),
                decode_policy: side(decode_policy.as_ref()),
            },
            RoutingMode::EncodePrefillDecode {
                encode_urls: _,
                prefill_urls: _,
                decode_urls: _,
                encode_policy,
                prefill_policy,
                decode_policy,
            } => ModeSettings::EncodePrefillDecode {
                encode_policy: side(encode_policy.as_ref()),
                prefill_policy: side(prefill_policy.as_ref()),
                decode_policy: side(decode_policy.as_ref()),
            },
            RoutingMode::OpenAI { worker_urls: _ }
            | RoutingMode::Anthropic { worker_urls: _ }
            | RoutingMode::Gemini { worker_urls: _ } => ModeSettings::Provider(self.mode_type()),
        };
        let RoutingKeyOverrideConfig {
            enabled,
            eviction_interval_secs,
            max_idle_secs,
            assignment_mode,
            headers,
        } = &self.routing_key_override;
        RoutingSettings {
            mode,
            policy: policy_settings(&self.policy),
            enable_igw: self.enable_igw,
            connection_mode: match self.connection_mode {
                ConnectionMode::Http => ConnectionModeSetting::Http,
                ConnectionMode::Grpc => ConnectionModeSetting::Grpc,
                ConnectionMode::Zmq => ConnectionModeSetting::Zmq,
            },
            policy_spec: self.policy_spec.clone(),
            grouped_dp_sticky: match self.grouped_dp_sticky {
                GroupedDpSticky::Off => None,
                pin @ GroupedDpSticky::Hash => Some(pin.as_str()),
            },
            dp_minimum_tokens_scheduler: self.dp_minimum_tokens_scheduler
                && (!self.prefill_dp_aware || !self.decode_dp_aware || !self.encode_dp_aware),
            pd_pairing_mode: match self.pd_pairing_mode {
                PdPairingMode::Off => Pairing::Off,
                PdPairingMode::Lenient => Pairing::Lenient,
                PdPairingMode::Strict => Pairing::Strict,
            },
            worker_warmup_secs: self.worker_warmup_secs,
            worker_warmup_share: self.worker_warmup_share,
            worker_warmup_blocks: self.worker_warmup_blocks,
            worker_warmup_thin_ratio: self.worker_warmup_thin_ratio,
            worker_warmup_divert_every: self.worker_warmup_divert_every,
            routing_key_override: RoutingKeyOverrideSettings {
                enabled: *enabled,
                headers: headers.clone(),
                eviction_interval_secs: *eviction_interval_secs,
                max_idle_secs: *max_idle_secs,
                assignment_mode: assignment(*assignment_mode),
            },
            worker_overload_protection: self.worker_overload_protection,
            worker_overload_waiting_requests: self.worker_overload_waiting_requests,
            worker_overload_token_usage: self.worker_overload_token_usage,
            worker_overload_stated: self.worker_overload_stated,
            worker_overload_shed: self.worker_overload_shed,
        }
    }
}

const ONE_SHED_WORD: &str = "a gateway's routes read one shed word for the process";

fn overload_word_differs(at: usize, field: &str, said: bool, one: &str) -> String {
    format!(
        "bindings[{at}].overload.{field} = {said} is not the {} bindings[0] says, by its block or the block's default: {one}, so the bindings of its document say one word",
        !said
    )
}

fn assignment(mode: ManualAssignmentMode) -> Assignment {
    match mode {
        ManualAssignmentMode::Random => Assignment::Random,
        ManualAssignmentMode::MinLoad => Assignment::MinLoad,
        ManualAssignmentMode::MinGroup => Assignment::MinGroup,
        ManualAssignmentMode::Delegate => Assignment::Delegate,
    }
}

fn policy_settings(policy: &PolicyConfig) -> PolicySettings {
    match policy.clone() {
        PolicyConfig::Random => PolicySettings::Random,
        PolicyConfig::RoundRobin => PolicySettings::RoundRobin,
        PolicyConfig::Passthrough => PolicySettings::Passthrough,
        PolicyConfig::ConsistentHashing => PolicySettings::ConsistentHashing,
        PolicyConfig::CacheAware {
            cache_threshold,
            balance_abs_threshold,
            balance_rel_threshold,
            balance_prefix_margin_tokens,
            balance_uncached_credit,
            eviction_interval_secs,
            max_tree_size,
            block_size,
            balance_token_usage_threshold,
            overload_token_usage_threshold,
            overlap_decay,
            selection_temperature,
            cache_index,
            cache_ttl_secs,
            cache_boundaries,
            selection_policy,
            selection_accounting_ttl_ms,
        } => PolicySettings::CacheAware {
            cache_threshold,
            balance_abs_threshold,
            balance_rel_threshold,
            balance_prefix_margin_tokens,
            balance_uncached_credit,
            eviction_interval_secs,
            max_tree_size,
            block_size,
            balance_token_usage_threshold,
            overload_token_usage_threshold,
            overlap_decay,
            selection_temperature,
            cache_index: match cache_index {
                CacheIndexKind::Tree => IndexKind::Tree,
                CacheIndexKind::Hash => IndexKind::Hash,
            },
            cache_ttl_secs,
            cache_boundaries,
            // A selection policy other than the default, which no document says: the default's own
            // name is the default.
            selection_policy: selection_policy.filter(|named| named != DEFAULT_SELECTION_POLICY),
            selection_accounting_ttl_ms,
        },
        PolicyConfig::PowerOfTwo { load_metric } => PolicySettings::PowerOfTwo {
            load_metric: match load_metric {
                PowerOfTwoLoadMetric::ExpectedWait => LoadMetricSetting::ExpectedWait,
                PowerOfTwoLoadMetric::Requests => LoadMetricSetting::Requests,
                PowerOfTwoLoadMetric::LeastRequests => LoadMetricSetting::LeastRequests,
                PowerOfTwoLoadMetric::ResidentTokens { request_tokens } => {
                    LoadMetricSetting::ResidentTokens { request_tokens }
                }
            },
        },
        PolicyConfig::LeastLoad {
            kv_pressure_weight,
            mean_prefill_tokens,
            default_throughput,
        } => PolicySettings::LeastLoad {
            kv_pressure_weight,
            mean_prefill_tokens,
            default_throughput,
        },
        PolicyConfig::Bucket {
            balance_abs_threshold,
            balance_rel_threshold,
            bucket_adjust_interval_secs,
        } => PolicySettings::Bucket {
            balance_abs_threshold,
            balance_rel_threshold,
            bucket_adjust_interval_secs,
        },
        PolicyConfig::Manual {
            eviction_interval_secs,
            max_idle_secs,
            assignment_mode,
        } => PolicySettings::Manual {
            eviction_interval_secs,
            max_idle_secs,
            assignment_mode: assignment(assignment_mode),
        },
        PolicyConfig::PrefixHash {
            prefix_token_count,
            load_factor,
            balance_abs_threshold,
            cache_boundaries,
        } => PolicySettings::PrefixHash {
            prefix_token_count,
            load_factor,
            balance_abs_threshold,
            cache_boundaries,
        },
    }
}

pub(crate) fn extend_refusal_headers(headers: &mut HeaderMap, block: &RefusalBlock) {
    for (name, value) in block.headers() {
        if !RefusalSpec::is_gateway_reserved(name.as_str()) {
            headers.append(name.clone(), value.clone());
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/config/policy_document/callers.rs"]
mod callers;

#[cfg(test)]
#[path = "../../tests/unit/config/policy_document/holds.rs"]
mod holds;

#[cfg(test)]
#[path = "../../tests/unit/config/policy_document/audit_names.rs"]
mod audit_names;

#[cfg(test)]
#[path = "../../tests/unit/config/policy_document/overload_warnings.rs"]
mod overload_warnings;

#[cfg(test)]
#[path = "../../tests/unit/config/policy_document/e2e_cells.rs"]
mod e2e_cells;

#[cfg(test)]
#[path = "../../tests/unit/config/policy_document/tests.rs"]
mod tests;
