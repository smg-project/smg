//! The policy document a gateway runs: made from its configuration, or supplied and checked here.
//!
//! - Maps the gateway's configuration onto Grand Central's [`RoutingSettings`], which says where a
//!   setting lands, what is refused and what is left out.
//! - Hands the gateway's own defaults to the comparison with a supplied document.
//! - Validates a document over [`RouterConfig::stage_table`], with the gateway's tenant header
//!   denied.
//! - One request path calls it: under a controller, `PolicyRegistry::pd_pairing_mode` reads the
//!   pairing word of the spec in force through `RouterConfig::pd_pairing_of`.
//!
//! The routing settings are described twice: by this crate's configuration types (filled by the
//! flags, the configuration file and the bindings) and by the Grand Central crate's input type. The
//! map below ties the two. It takes each policy, each mode and the sticky override apart field by
//! field, with no `..`, so a setting added to one does not build until the map carries it.

use std::collections::BTreeMap;

use smg_grand_central::{
    document::{
        AppliedSpec, Assignment, ConnectionModeSetting, IndexKind, LeftOut, LoadMetricSetting,
        ModeSettings, OverloadWord, Pairing, PolicySettings, PolicySpec,
        RoutingKeyOverrideSettings, RoutingSettings, RoutingSettingsError, SpecError, TenantSpec,
    },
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

/// Why a `match.tenant` that is no tenant key is refused: the four forms
/// the gateway's own check resolves a request to.
const NO_TENANT_KEY: &str = "a tenant key of this gateway: `auth:` and an authenticated caller's id, `header:` and the trusted tenant header's value, `ip:` and an address, or `anonymous`";
/// Why a `header:` key is refused while the tenant header is not trusted.
const HEADER_KEY_UNTRUSTED: &str = "a key any request resolves to while tenant_resolution.trust_tenant_header is off: trust the header, or name an `auth:` key, an `ip:` key or `anonymous`";
/// Why an admission under `enforce` is refused while the priority scheduler
/// is on.
const BESIDE_SCHEDULER: &str = "a mode this gateway takes while priority_scheduler_enabled is on: the scheduler holds a request for its class already, and a request waits in one hold alone; switch the scheduler off, or write `count-only`";
/// Why an admission's cap is refused where the caps of the admissions under
/// `enforce` reach the bound on requests in flight.
const HOLDS_REACH_IN_FLIGHT: &str = "a cap that max_concurrent_requests leaves room for: a held request keeps its place in flight, and with this one the caps of the admissions under `enforce` reach that bound; lower a cap, or raise the bound";
/// What this gateway does not do under a sessions rule's
/// `issue_session_id`: hand an id out under `x-request-id`.
const ISSUED_UNDER_REQUEST_ID: &str = "issuing a session id under `x-request-id` (this gateway states its own id of each request there, over the issued one: name another header ahead of it)";

/// What this gateway says of its requests' callers ([`RouterConfig::stage_table`]). The crate's
/// validator asks it wherever a spec names a caller (a pair binding's tenants too), and refuses a
/// binding that would be taken and take no request, by the field's path, value and reason:
/// - a tenant that is none of the four forms of a tenant key ([`is_canonical_serving_tenant_key`]);
/// - a `header:` key while the tenant header is not trusted, as the rate limit does for a key of
///   its file ([`is_header_tenant_key`]).
///
/// The gateway refuses no range of priorities: it is the spec's own.
struct GatewayCallers {
    /// Whether the tenant header is trusted.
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
    /// The policy document this configuration says, or the first of its settings that no document
    /// says.
    ///
    /// A function of the configuration and of the priority scheduler's file, where the
    /// configuration names one (`capped`). Not validated here: the controller validates a document
    /// where it is applied. What the settings check ahead of that is said at
    /// [`RoutingSettings::policy_document`].
    ///
    /// The settings are asked over the stock stage table ([`Self::stage_table`]), which says the
    /// gateway lends its ring: a prefix ring then stands beside any block size. A standalone
    /// controller counts its ring in blocks: its check refuses a ring whose depth holds no whole
    /// block of the size, and it keys short a ring whose depth ends on none.
    pub fn policy_document(&self) -> Result<PolicySpec, RoutingSettingsError> {
        let document = self.routing_settings();
        let document = document.policy_document_in(&self.stage_table(None))?;
        Ok(self.capped(document))
    }

    /// `document` with the priority scheduler's caps in its `tenants`, so the spec cuts a request's
    /// priority where the scheduler cuts its class. `"*"` takes
    /// `priority_scheduler_default_max_class` (by [`Class::band`]) unless it is `default` (0, the
    /// number of a spec with no cap). Each tenant of the scheduler's file takes its own class,
    /// unless no request of this gateway resolves to it. A supplied spec takes none.
    fn capped(&self, document: PolicySpec) -> PolicySpec {
        Self::capped_with(document, self.scheduler_caps().as_ref())
    }

    /// `document` with the caps of `caps` ([`Self::scheduler_caps`]); unchanged where none were
    /// read.
    fn capped_with(document: PolicySpec, caps: Option<&SchedulerSettings>) -> PolicySpec {
        match caps {
            Some(settings) => Self::capped_by(document, settings),
            None => document,
        }
    }

    /// The priority scheduler's settings, read once at start for its spec, the maker of later specs
    /// and the watch of the spec's file ([`Self::hosted_policy_with_caps`]), so an edit of the
    /// scheduler's file takes a restart. `None` where they cannot be read, with one warning where
    /// the spec in force is the routing settings' own: it then takes no cap.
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
                    "Grand Central: the spec built from the routing settings takes no priority cap, so no request is raised above priority 0: the priority scheduler's settings were not read: {unread}"
                );
                None
            }
        }
    }

    /// [`Self::policy_document`] for the print of a command line (`--print-policy-spec`), which
    /// shows no document without its caps. Where the scheduler's settings cannot be read, their
    /// refusal is answered in the document's place. They are read once, so the caps are those that
    /// were checked.
    pub(crate) fn policy_document_or_unread(
        &self,
    ) -> Result<Result<PolicySpec, RoutingSettingsError>, SchedulerConfigError> {
        let settings = settings_from_config(self)?;
        let document = self.routing_settings();
        let document = document.policy_document_in(&self.stage_table(None));
        Ok(document.map(|document| Self::capped_by(document, &settings)))
    }

    /// `document` with the caps that `settings` state, as they were read ([`Self::capped`]).
    fn capped_by(mut document: PolicySpec, settings: &SchedulerSettings) -> PolicySpec {
        let cap = |class: Class| {
            let mut entry = TenantSpec::default();
            entry.max_priority = Some(class.band());
            entry
        };
        if settings.default_max_class != Class::Default {
            let every_other = cap(settings.default_max_class);
            document.tenants.insert("*".to_owned(), every_other);
        }
        for (tenant, policy) in &settings.tenant_policies {
            let entry = cap(policy.max_class);
            document.tenants.insert(tenant.as_str().to_owned(), entry);
        }
        document
    }

    /// The policy document this configuration says, with a policy of its own for each model a
    /// worker's `policy` label named one for ([`RoutingSettings::policy_document_with_labels`]):
    /// `labels` maps a model's exact id to a policy preset's name. With no label it is
    /// [`Self::policy_document`]. A label the document has no binding for is refused by its model
    /// and policy, and no document is answered: the caller leaves that label out and asks again.
    ///
    /// A function of the configuration, the labels and the scheduler's file (`capped`); not
    /// validated here. It reads no supplied document: beside one no label is read.
    pub fn policy_document_with_labels(
        &self,
        labels: &BTreeMap<String, String>,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        let document = self.routing_settings();
        let document = document.policy_document_with_labels_in(labels, &self.stage_table(None))?;
        Ok(self.capped(document))
    }

    /// The document this gateway runs. Without a supplied document, the one the routing settings
    /// mean, with the priority scheduler's caps (`capped`). A supplied document takes effect if the
    /// settings describe the same document, or the default configuration's document for this mode,
    /// with those caps or without: a document this configuration printed is taken beside the
    /// settings that printed it. A conflict names the first difference and the two values.
    pub fn policy_document_in_force(&self) -> Result<PolicySpec, RoutingSettingsError> {
        let caps = self.scheduler_caps();
        self.policy_document_in_force_over(&self.stage_table(None), caps.as_ref())
    }

    /// [`Self::policy_document_in_force`] over `stages`, a table of [`Self::stage_table`], and the
    /// scheduler's caps as the start read them (`caps`). The start asks over the table it validates
    /// the document over, so the planner and the check read one table; the watch of the spec's file
    /// asks with the start's caps.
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
        // A supplied document may be the settings' own as this gateway prints it, with the
        // scheduler's caps under `tenants`; the settings' document is compared without them. So
        // where the supplied `tenants` is what this configuration writes, compare the supplied
        // document without it, and put it back in the document in force.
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

    /// The families of requests this gateway serves that `document`, the document in force, binds
    /// no plan for, each with the settings' own refusal where they have one
    /// ([`RoutingSettings::left_out_in`]), asked over `stages`, the table the document was
    /// validated over. The start says the families in one line.
    pub(crate) fn left_out(
        &self,
        document: &PolicySpec,
        stages: &StageRegistry,
    ) -> Result<Vec<LeftOut>, RoutingSettingsError> {
        self.routing_settings().left_out_in(document, stages)
    }

    /// Whether Grand Central places this process's requests: where it is on, except for a gateway
    /// whose every router is one provider's ([`RoutingSettings::provider_alone`]), which places by
    /// no routing policy. There the option moves nothing: no engine runs, the classic policies
    /// stay, and the start says so in one log line.
    ///
    /// Every reader of the option asks here: the start, the policy registry, the pairing mode in
    /// force and the validator's refusal of a document.
    ///
    /// A supplied document is never dropped in silence: beside one the answer is yes under a
    /// provider's mode too, and the start then refuses the document by the mode's name
    /// ([`Self::policy_document_in_force`]). So a yes may still end in a refused start.
    pub(crate) fn engine_decides(&self) -> bool {
        self.grand_central
            && (self.policy_spec.is_some()
                || self.policy_spec_path.is_some()
                || self.routing_settings().provider_alone().is_none())
    }

    /// How strictly this gateway pairs a prefill with a decode. Where Grand Central runs a supplied
    /// document, that document's `plans.pd-pair.pairing`: the engine pairs within the classes the
    /// gateway derives and derives none itself, so the document's word is the mode they are derived
    /// under. Elsewhere, the configuration's own mode. The document the routing settings mean
    /// states that mode too where its bindings plan a pair; a regular gateway of one router plans
    /// none, and its document says the plan's default.
    pub(crate) fn pd_pairing_in_force(&self) -> PdPairingMode {
        match &self.policy_spec {
            Some(document) if self.engine_decides() => {
                Self::pd_pairing_of(document.plans.pd_pair.pairing)
            }
            _ => self.pd_pairing_mode,
        }
    }

    /// A document's pairing word in this gateway's form: `pairing` is its `plans.pd-pair.pairing`,
    /// which a document with no pair plan says by the plan's default. No setting of a configuration
    /// is read. A start reads its supplied document's word here ([`Self::pd_pairing_in_force`]); a
    /// gateway under a controller reads the word its engine answers of the spec in force
    /// (`InProcess::pairing`), which each pushed document turns.
    pub(crate) fn pd_pairing_of(pairing: Pairing) -> PdPairingMode {
        match pairing {
            Pairing::Off => PdPairingMode::Off,
            Pairing::Lenient => PdPairingMode::Lenient,
            Pairing::Strict => PdPairingMode::Strict,
        }
    }

    /// The shed word `document`'s `overload` blocks say to this gateway's routes, which read one
    /// word for the process: the document's own answer (`PolicySpec::shed_word`). A binding with no
    /// block says the block's default, and so does a document with no binding. No setting of a
    /// configuration is read.
    ///
    /// A document whose bindings differ on the word says no one word. It is answered in the words a
    /// start refuses it with ([`Self::supplied_shed_word`]): the path of the first binding that
    /// differs from the first, with both values.
    ///
    /// A gateway under a controller reads here the word of each document that controller pushes,
    /// where the document takes force.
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

    /// Whether a request is shed where every worker it could use is overloaded. Where Grand Central
    /// runs a supplied document, that document's word ([`Self::supplied_shed_word`]): the routes
    /// read one shed word for the process. Elsewhere, the configuration's own setting, also for a
    /// document whose word this gateway refuses, which no start runs.
    pub(crate) fn shed_word_in_force(&self) -> bool {
        let own = self.worker_overload_shed;
        self.supplied_shed_word().ok().flatten().unwrap_or(own)
    }

    /// The shed word of the supplied document Grand Central runs ([`Self::shed_word_of`]); `None`
    /// where it runs none. A document whose bindings differ on the word is refused, in words a
    /// start ends on.
    pub(crate) fn supplied_shed_word(&self) -> Result<Option<bool>, String> {
        match &self.policy_spec {
            Some(document) if self.grand_central => Self::shed_word_of(document).map(Some),
            _ => Ok(None),
        }
    }

    /// `own`, a host's own table or the stock one, with four words of the gateway
    /// ([`Self::stage_table`] says them first; this form is kept for callers outside this package):
    /// - it lends its ring ([`StageRegistry::lending_rings`]): every request whose decision places
    ///   by a ring gets the model's hash ring, so a prefix ring keys a prompt by its head in tokens
    ///   and reads no block; the check holds such a ring's depth to no block size in a profile the
    ///   lent ring places;
    /// - it asks the engine by its placing calls alone
    ///   ([`StageRegistry::asking_by_placing_calls`]): no maker of the gateway's makes a request,
    ///   so the table gains no call for a word those calls keep by themselves. That opens a routing
    ///   key, a sessions rule in a document matching on a request fact, and a canary on a `pd-pair`
    ///   or `epd` binding (a pair's decode decided again is asked of the placement its first call
    ///   answered);
    /// - it holds a binding's requests to its labels ([`StageRegistry::holding_labels`]): asked
    ///   over worker lists, the engine itself holds a labelled binding's request to the workers
    ///   that carry its labels (typed requests, retries, requests under a controller, a realtime
    ///   session's set-up);
    /// - it issues session ids ([`StageRegistry::issuing_session_ids`]): under `issue_session_id`
    ///   it lends each request the crate's issued-id value over its own request id and writes the
    ///   issued id on the response under the header the binding reads it from.
    pub fn hosted_stages(own: Option<StageRegistry>) -> StageRegistry {
        own.unwrap_or_else(StageRegistry::builtin)
            .lending_rings()
            .asking_by_placing_calls()
            .holding_labels()
            .issuing_session_ids()
    }

    /// The table of stages this gateway checks a policy document over: `own`, a host's own table or
    /// the stock one, with the gateway's words: the four of [`Self::hosted_stages`]; every
    /// request's tenant, the key its own caller check resolves
    /// ([`StageRegistry::stating_tenants`]), but no priority (the engine reads the priority header
    /// through the document's table, `view.priority`); and the profile a request names
    /// ([`StageRegistry::naming_profiles`]): the value of the header `x-smg-policy-profile`, read
    /// only under a document that lets a request name its profile (`override: allowed` is checked
    /// over it).
    ///
    /// Every table this process checks a document over is made here, and the settings are asked
    /// over the same one, so the planner and the check read the same words.
    pub fn stage_table(&self, own: Option<StageRegistry>) -> StageRegistry {
        let trusted = self.tenant_resolution.trust_tenant_header;
        let scheduler = self.priority_scheduler_enabled.then_some(BESIDE_SCHEDULER);
        // A controller's cap (`scheduler.size`) is its whole fleet's: this
        // gateway's own bound judges no cap under an address.
        let in_flight = if self.grand_central_address.is_some() {
            None
        } else {
            effective_max_concurrent_requests(self.max_concurrent_requests)
        };
        let stages = Self::hosted_stages(own).stating_tenants().naming_profiles();
        // Own process: every route holds a worker load guard for the life of each request, so the
        // table counts worker load and asks no controller. Under a controller's address, the
        // reverse.
        let stages = if self.grand_central_address.is_none() {
            stages.counting_worker_load().asking_no_controller()
        } else {
            stages.counting_no_worker_load().asking_controller()
        };
        // Beside the priority scheduler a request is already held for its class: it rules out
        // policy holds. Otherwise a request is held on an admission's ticket.
        let stages = if scheduler.is_none() {
            stages.holding_requests()
        } else {
            stages
        };
        let stages = stages.answering_refusal_blocks();
        // `GatewayCallers` replaces the caller resolver of `own`. A document's `match.tenant`, a
        // canary's `tenants` and its `tenants` keys are checked over the tenant word.
        let stages = stages.resolving_callers(GatewayCallers { trusted });
        // The judge of holds, issued ids and refusal headers runs after the host's.
        stages.judged_also_by(move |document| {
            Self::holds_fit(document, scheduler, in_flight)?;
            Self::issued_ids_return(document)?;
            Self::check_refusal_headers(document)
        })
    }

    /// The watch of router pods that the router settings name: Kubernetes discovery with a router
    /// selector. `None` under a controller's address, which runs no discovery.
    pub(crate) fn router_watch(&self) -> Option<MeshDiscoveryConfig> {
        let named = self.discovery.as_ref();
        named.and_then(MeshDiscoveryConfig::from_discovery)
    }

    /// Validates `document` over `stages`, with the gateway's own headers denied to the view: the
    /// form an engine is built from.
    ///
    /// The gateway and the controller first reject `audit/` profiles by name
    /// ([`PolicySpec::writes_no_audit_profile`]); a controller's pushes bypass this method. The
    /// validator names missing stock or host stages. Over [`Self::stage_table`], a caller or canary
    /// tenant mismatch names the field path, value and reason before the spec's own checks.
    pub fn hosted_policy(
        &self,
        document: &PolicySpec,
        stages: &StageRegistry,
    ) -> Result<AppliedSpec, SpecError> {
        document.writes_no_audit_profile()?;
        AppliedSpec::validate_in(document, stages, &self.denied_view_headers())
    }

    /// Only supplied documents have paths the operator can edit.
    pub(crate) fn overload_warnings(
        &self,
        document: &PolicySpec,
        spec: &AppliedSpec,
    ) -> Vec<String> {
        if self.policy_spec.is_none() {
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
        if !switches.is_empty() {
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
        use smg_grand_central::document::RefusalSpec;

        use crate::middleware::request_id::REQUEST_ID;

        // Every `x-smg-` name is the gateway's own: the error code, the preemption mark, the routed
        // worker, the parser, the cache trace, and any it adds later. A refused request reached no
        // worker, so a block may not claim one of them.
        fn reserved(block: &RefusalSpec) -> Option<&str> {
            block.headers.keys().map(String::as_str).find(|&name| {
                matches!(name, "x-request-id" | "traceparent" | "tracestate")
                    || name == REQUEST_ID.as_str()
                    || name
                        .get(..6)
                        .is_some_and(|head| head.eq_ignore_ascii_case("x-smg-"))
                    || name.starts_with("access-control-")
            })
        }
        for (name, admission) in &document.admissions {
            if !document.names_admission(name) {
                continue;
            }
            let conflict = |field: &str, header: &str| SpecError::BadField {
                path: format!("admissions.{name}.{field}.refusal.headers"),
                value: header.to_owned(),
                reason: "a header a refusal may set (the gateway reserves this name)",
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
        Ok(())
    }

    /// Refuses an `enforce` admission whose hold this gateway cannot keep ([`Self::stage_table`]'s
    /// judge); one that only logs, or that no binding names, holds nothing and is not counted.
    /// `no_hold` is why the gateway keeps no hold, where it keeps none; `in_flight` is the bound on
    /// requests in flight where one is on and no controller is followed: caps reaching it are
    /// refused at `size`, as a held request keeps its place in flight.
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
                return Err(refused(name, "mode", "enforce".to_owned(), reason));
            }
            let cap = scheduler.cap();
            held = held.saturating_add(usize::try_from(cap).unwrap_or(usize::MAX));
            if in_flight.is_some_and(|bound| held >= bound) {
                // A cap the document leaves out is no word of its file: the value says so, with the
                // sum it uses.
                let cap = match scheduler.size {
                    Some(size) => size.to_string(),
                    None => format!("unset (its queues' sizes sum to {cap})"),
                };
                return Err(refused(name, "size", cap, HOLDS_REACH_IN_FLIGHT));
            }
        }
        Ok(())
    }

    /// The most requests this gateway holds on a ticket at one time under a controller's address:
    /// what its routes count a held request against at its first wait. There the spec's cap is the
    /// fleet's and the judge holds no cap against this gateway's bound ([`Self::stage_table`]), so
    /// the gateway keeps the bound by its own count: one fewer than the bound on requests in
    /// flight, and none beside the priority scheduler. `None` with no controller (the judge holds
    /// the caps under the bound) and with the bound off.
    pub(crate) fn hold_room(&self) -> Option<usize> {
        self.grand_central_address.as_ref()?;
        if self.priority_scheduler_enabled {
            return Some(0);
        }
        let bound = effective_max_concurrent_requests(self.max_concurrent_requests)?;
        Some(bound.saturating_sub(1))
    }

    /// The checked spec this gateway hosts with a set of labels, numbered `generation`, beside its
    /// document ([`Self::policy_document_with_labels`] under that number), asked over `stages` and
    /// validated over it as the start validates its own ([`Self::hosted_policy`]). `stages` is the
    /// start's table or the stock one: an engine keeps a profile's stages from one spec to the next
    /// only where both were validated over the stock table or over one table of the host's own.
    /// Both are answered so a caller that reads both builds the document once. A refusal is
    /// answered in its own words and no spec; a label's by its reason alone (the caller names the
    /// model and the policy).
    ///
    /// `caps` are the scheduler's settings as the start read them ([`Self::scheduler_caps`]).
    /// Nothing here reads a file: a file edited or lost since turns no rebuilt spec, as it turns no
    /// running scheduler.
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
        // The caps the maker read once, as the start's own document takes them: a label rebuilds
        // the spec and lifts no tenant's cap. Where the settings could not be read the start's
        // document took no cap and said so, and so does this one.
        let mut document = Self::capped_with(document, caps);
        document.generation = generation;
        let spec = self
            .hosted_policy(&document, stages)
            .map_err(|refused| refused.to_string())?;
        Ok((document, spec))
    }

    /// The header names this gateway denies the view of a document it
    /// hosts: its tenant header, which it keeps to itself.
    pub(crate) fn denied_view_headers(&self) -> [&str; 1] {
        [self.tenant_resolution.tenant_header_name.as_str()]
    }

    /// This configuration's routing settings in the Grand Central crate's form,
    /// each under its own name. A mode's pools are the gateway's own and
    /// are left behind.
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
            dp_minimum_tokens_scheduler: self.dp_minimum_tokens_scheduler,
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
            worker_overload_shed: self.worker_overload_shed,
        }
    }
}

/// Why the bindings of a gateway's document say the shed word once.
const ONE_SHED_WORD: &str = "a gateway's routes read one shed word for the process";

/// What is said of a document whose binding `at` says `said` under
/// `field` of its `overload` block where the first binding says the other
/// word: a start's refusal of a supplied one, and the warning beside a
/// pushed one. `one` is why a gateway reads the word once.
fn overload_word_differs(at: usize, field: &str, said: bool, one: &str) -> String {
    format!(
        "bindings[{at}].overload.{field} = {said} is not the {} bindings[0] says, by its block or the block's default: {one}, so the bindings of its document say one word",
        !said
    )
}

/// How a key seen for the first time picks its worker, in the Grand
/// Central crate's form: the manual policy's setting and the sticky override's.
fn assignment(mode: ManualAssignmentMode) -> Assignment {
    match mode {
        ManualAssignmentMode::Random => Assignment::Random,
        ManualAssignmentMode::MinLoad => Assignment::MinLoad,
        ManualAssignmentMode::MinGroup => Assignment::MinGroup,
        ManualAssignmentMode::Delegate => Assignment::Delegate,
    }
}

/// A policy in the Grand Central crate's form, each setting under its own name.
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
