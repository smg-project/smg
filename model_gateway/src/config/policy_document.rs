//! The policy document a gateway runs: made from its configuration, or
//! supplied and checked here.
//!
//! The Grand Central crate converts routing settings into a policy
//! document: [`RoutingSettings`] says where a setting lands, what is refused
//! and what is left out. This module maps the gateway's configuration onto
//! that type, hands the gateway's own defaults to the comparison with a
//! supplied document, and validates a document against a table of stages
//! with the gateway's tenant header denied to it. One request path calls
//! it: under a controller, `PolicyRegistry::pd_pairing_mode` reads the
//! pairing word of the spec in force through `RouterConfig::pd_pairing_of`.
//!
//! The table of stages is made here too (`RouterConfig::stage_table`),
//! with the gateway's words: it lends its ring to the engine, it asks the
//! engine by its placing calls alone, it holds a binding's requests to its
//! labels, and it states a request's caller and says what a caller can be.
//! The settings are asked over that table, and the document is validated
//! over it.
//!
//! The routing settings are described twice: by this crate's configuration
//! types, which the flags, the configuration file and the bindings fill, and
//! by the Grand Central crate's input type. The map below ties the two. It takes
//! each policy, each mode and the sticky override apart field by field, with
//! no `..`, so a setting added to one of them does not build until the map
//! carries it.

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

/// What this gateway says of its requests' callers, under its one
/// setting ([`RouterConfig::stage_table`]). The crate's validator asks it
/// at each place a spec names a caller, and refuses a binding that would be
/// taken and take no request, by the field's path, its value and the
/// reason.
///
/// - A tenant that is none of the four forms of a tenant key
///   ([`is_canonical_serving_tenant_key`]).
/// - A `header:` key while the tenant header is not trusted: the rate
///   limit's own rule for a key of its file ([`is_header_tenant_key`]).
///
/// A range of priorities is the spec's own: the engine makes a request's
/// priority by the spec's table, so the gateway refuses no range.
///
/// A pair binding's tenants are held to the two as a single's are:
/// the pair routes state their request's caller too.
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

/// The overload veto's two words a gateway reads once for its process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OverloadWords {
    /// Whether the gateway's default thresholds veto at all.
    pub(crate) protection: bool,
    /// Whether a request is shed where every worker it could use is vetoed.
    pub(crate) shed: bool,
}

impl RouterConfig {
    /// The policy document this configuration says, or the first of its
    /// settings that no document says.
    ///
    /// A function of the configuration and of the priority scheduler's
    /// file, where the configuration names one (`capped`). The
    /// controller validates a
    /// document where it is applied, and names there a stage its build
    /// does not run yet. What the settings check ahead of that is said at
    /// [`RoutingSettings::policy_document`].
    ///
    /// The settings are asked as a gateway's own process says them: over
    /// its stock table of stages ([`Self::stage_table`]), which says that
    /// the gateway lends its ring. A prefix ring then stands beside any
    /// block size. A standalone controller keeps its own ring and counts
    /// it in blocks: its check refuses a ring whose depth holds no whole
    /// block of the size, and it keys short a ring whose depth ends on
    /// none.
    pub fn policy_document(&self) -> Result<PolicySpec, RoutingSettingsError> {
        let document = self.routing_settings();
        let document = document.policy_document_in(&self.stage_table(None))?;
        Ok(self.capped(document))
    }

    /// `document`, a spec that the routing settings mean, with the caps of
    /// the gateway's priority scheduler written into its `tenants`: the
    /// spec then cuts a request's priority where the scheduler's settings
    /// cut its class, with the scheduler on or off.
    ///
    /// The entry `"*"` takes the class of `priority_scheduler_default_max_class`
    /// as its `max_priority`, by the class's number ([`Class::band`]), where
    /// that class is not `default`: a spec that writes no cap holds a
    /// request at 0, the number of `default`. Each tenant of the scheduler's
    /// file takes an entry with its own class. A tenant that no request of
    /// this gateway resolves to is left out, as the spec's check would
    /// refuse it. A supplied spec states its own caps and takes none of
    /// these.
    ///
    /// The scheduler's settings are read here, once for the spec.
    fn capped(&self, document: PolicySpec) -> PolicySpec {
        Self::capped_with(document, self.scheduler_caps().as_ref())
    }

    /// `document` with the caps of `caps`, the scheduler's settings as a
    /// caller read them ([`Self::scheduler_caps`]); with none where they
    /// were not read.
    fn capped_with(document: PolicySpec, caps: Option<&SchedulerSettings>) -> PolicySpec {
        match caps {
            Some(settings) => Self::capped_by(document, settings),
            None => document,
        }
    }

    /// The priority scheduler's settings, read once: a start reads them
    /// for its own spec, the maker of later specs and the watch of the
    /// spec's file ([`Self::hosted_policy_with_caps`]), so an edit of the
    /// scheduler's file takes a restart. `None` where they cannot be read,
    /// said in one warning where the spec in force is the routing
    /// settings' own: it then takes no cap.
    pub(crate) fn scheduler_caps(&self) -> Option<SchedulerSettings> {
        if self.policy_spec.is_some() {
            // Only the comparison with a printed spec uses these settings:
            // they are read as the spec built from the routing settings reads them.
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

    /// [`Self::policy_document`] for the print of a command line
    /// (`--print-policy-spec`), which shows no document without its caps.
    /// Where the priority scheduler's settings cannot be read, their
    /// refusal is answered in the document's place. The settings are read
    /// once, so the caps are those of the settings that were checked.
    pub(crate) fn policy_document_or_unread(
        &self,
    ) -> Result<Result<PolicySpec, RoutingSettingsError>, SchedulerConfigError> {
        let settings = settings_from_config(self)?;
        let document = self.routing_settings();
        let document = document.policy_document_in(&self.stage_table(None));
        Ok(document.map(|document| Self::capped_by(document, &settings)))
    }

    /// `document` with the caps that `settings` state, the priority
    /// scheduler's as they were read ([`Self::capped`]).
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

    /// The policy document this configuration says, with a policy of its
    /// own for each model a worker's `policy` label named one for
    /// ([`RoutingSettings::policy_document_with_labels`]): `labels` maps a
    /// model's exact id to the name of a policy's preset. With no label it
    /// is [`Self::policy_document`]. A label the document has no binding
    /// for is refused by its model and its policy, and no document is
    /// answered: the caller leaves that label out and asks again.
    ///
    /// A function of the configuration, the labels and the priority
    /// scheduler's file (`capped`), and not
    /// validated here. It reads no supplied document: beside one no label
    /// is read.
    pub fn policy_document_with_labels(
        &self,
        labels: &BTreeMap<String, String>,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        let document = self.routing_settings();
        let document = document.policy_document_with_labels_in(labels, &self.stage_table(None))?;
        Ok(self.capped(document))
    }

    /// The document this gateway runs. Without a supplied document, it is
    /// the one the routing settings mean, with the priority scheduler's
    /// caps (`capped`). A supplied document takes effect
    /// if the settings describe the same document or the default
    /// configuration's document for this mode. The same document is the
    /// settings' own with those caps or without them: a document that
    /// this configuration printed is taken beside the settings that
    /// printed it. A conflict names the first difference and the two
    /// values.
    pub fn policy_document_in_force(&self) -> Result<PolicySpec, RoutingSettingsError> {
        let caps = self.scheduler_caps();
        self.policy_document_in_force_over(&self.stage_table(None), caps.as_ref())
    }

    /// [`Self::policy_document_in_force`] with the settings asked over
    /// `stages`, a table of [`Self::stage_table`], and the priority
    /// scheduler's caps as the start read them (`caps`). The start asks
    /// over the table it validates the document over, so the settings'
    /// planner and the check read one table, and the watch of the spec's
    /// file asks with the start's caps.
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
        // A supplied document may be the settings' own as this gateway
        // prints it: with the priority scheduler's caps under `tenants`.
        // The settings' document is compared without them. So where the
        // supplied `tenants` is what this configuration writes, the
        // comparison reads the supplied document without it, and the
        // document in force holds it again.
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

    /// The families of requests this gateway serves that `document`, its
    /// document in force, binds no plan for, each with the settings' own
    /// refusal where they have one ([`RoutingSettings::left_out_in`]). The
    /// settings are asked over `stages`, the table the document was
    /// validated over. The start says the families in one line.
    pub(crate) fn left_out(
        &self,
        document: &PolicySpec,
        stages: &StageRegistry,
    ) -> Result<Vec<LeftOut>, RoutingSettingsError> {
        self.routing_settings().left_out_in(document, stages)
    }

    /// Whether Grand Central places this process's requests. It does
    /// where Grand Central is on, with one exception: a gateway
    /// whose every router is one provider's
    /// ([`RoutingSettings::provider_alone`]) places its requests by no
    /// routing policy. There the option moves nothing: no engine runs, the
    /// classic policies stay, and the start says so in one log line.
    ///
    /// Every reader of the option asks here: the start, the policy
    /// registry, the pairing mode in force and the validator's refusal of
    /// a document.
    ///
    /// A supplied document is never dropped in silence. Beside one the
    /// answer is yes under a provider's mode alone too, and the start then
    /// refuses the document by the mode's name
    /// ([`Self::policy_document_in_force`]). So a yes may still end in a
    /// refused start.
    pub(crate) fn engine_decides(&self) -> bool {
        self.grand_central
            && (self.policy_spec.is_some()
                || self.policy_spec_path.is_some()
                || self.routing_settings().provider_alone().is_none())
    }

    /// How strictly this gateway pairs a prefill with a decode. Where
    /// Grand Central runs a supplied document, it is that document's
    /// `plans.pd-pair.pairing`: the engine pairs within the classes the
    /// gateway derives and derives none itself, so the document's word is
    /// the mode they are derived under. Everywhere else it is the
    /// configuration's own mode. The document the routing settings mean
    /// states that mode too where its bindings plan a pair. A regular
    /// gateway of one router plans none, and its document says the plan's
    /// default.
    pub(crate) fn pd_pairing_in_force(&self) -> PdPairingMode {
        match &self.policy_spec {
            Some(document) if self.engine_decides() => {
                Self::pd_pairing_of(document.plans.pd_pair.pairing)
            }
            _ => self.pd_pairing_mode,
        }
    }

    /// A document's pairing word in this gateway's form: `pairing` is its
    /// `plans.pd-pair.pairing`, which a document with no pair plan says by
    /// the plan's default. No setting of a configuration is read. A start
    /// reads its supplied document's word here
    /// ([`Self::pd_pairing_in_force`]). A gateway under a controller reads
    /// here the word its engine answers of the spec in force
    /// (`InProcess::pairing`), which each pushed document turns.
    pub(crate) fn pd_pairing_of(pairing: Pairing) -> PdPairingMode {
        match pairing {
            Pairing::Off => PdPairingMode::Off,
            Pairing::Lenient => PdPairingMode::Lenient,
            Pairing::Strict => PdPairingMode::Strict,
        }
    }

    /// The shed word `document`'s `overload` blocks say to this gateway's
    /// routes, which read one word for the process: the document's own
    /// answer (`PolicySpec::shed_word`). A binding with no block says the
    /// block's default, and so does a document with no binding. No setting
    /// of a configuration is read.
    ///
    /// A document whose bindings differ on the word says no one word. It
    /// is answered in the words a start refuses it with
    /// ([`Self::supplied_overload_words`]): the path of the first binding
    /// that differs from the first, with both values.
    ///
    /// A gateway under a controller reads here the word of each document
    /// that controller pushes, where the document takes force. A start
    /// reads its supplied document's word beside the switch, in one pass.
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

    /// The overload veto's two words in force: whether this gateway's
    /// default thresholds veto at all, and whether a request is shed where
    /// every worker it could use is vetoed. Where Grand Central
    /// runs a supplied document they are the words of that document's
    /// `overload` blocks ([`Self::supplied_overload_words`]): the worker
    /// objects are built with one default and the routes read one shed
    /// word, and the document's words are the ones they are built and read
    /// under. Everywhere else they are the configuration's own two
    /// settings. They are those two as well for a document whose two words
    /// this gateway refuses, which no start runs.
    pub(crate) fn overload_words_in_force(&self) -> OverloadWords {
        let own = OverloadWords {
            protection: self.worker_overload_protection,
            shed: self.worker_overload_shed,
        };
        self.supplied_overload_words().ok().flatten().unwrap_or(own)
    }

    /// The two words of the `overload` blocks of the supplied document
    /// Grand Central runs, and `None` where it runs none. A worker
    /// object has one default set of thresholds and the routes read one
    /// shed word for the process, so the bindings say each word once. A
    /// binding with no block says the block's defaults, and so does a
    /// document with no binding.
    ///
    /// Two documents are refused, each in words a start ends on. One whose
    /// bindings differ on a word, by the path of the first binding that
    /// differs from the first, with both values. And one whose block is on
    /// while both of this gateway's thresholds are none: the switch would
    /// switch nothing on. The Grand Central crate's comparison lets the two
    /// thresholds stand beside a document whatever they are, so the rule
    /// is this host's.
    ///
    /// The Grand Central crate walks the bindings once for both words
    /// ([`PolicySpec::overload_words`]), and names a binding that differs
    /// on both by its switch. A pushed document's shed word alone is asked
    /// of the document (`Self::shed_word_of`).
    pub(crate) fn supplied_overload_words(&self) -> Result<Option<OverloadWords>, String> {
        let document = match &self.policy_spec {
            Some(document) if self.grand_central => document,
            _ => return Ok(None),
        };
        let (protection, shed) = document.overload_words().map_err(|differs| {
            let one = match differs.field {
                OverloadWord::Enabled => ONE_DEFAULT_SET,
                _ => ONE_SHED_WORD,
            };
            overload_word_differs(differs.at, differs.field.name(), differs.word, one)
        })?;
        if protection
            && self.worker_overload_waiting_requests.is_none()
            && self.worker_overload_token_usage.is_none()
        {
            return Err("worker_overload_waiting_requests and worker_overload_token_usage are both none beside a policy document whose overload block is on: the block has no default threshold to switch on, and a worker's own thresholds veto either way; state a threshold, or switch the block off in the document".to_owned());
        }
        Ok(Some(OverloadWords { protection, shed }))
    }

    /// `own`, the table a build of the host's own handed in, or the stock
    /// one, with the gateway's four words: that it lends its ring
    /// ([`StageRegistry::lending_rings`]), that it asks the engine by its
    /// placing calls alone ([`StageRegistry::asking_by_placing_calls`]),
    /// that it holds a binding's requests to its labels
    /// ([`StageRegistry::holding_labels`]), and that it issues session ids
    /// ([`StageRegistry::issuing_session_ids`]).
    ///
    /// The first word is the gateway's to say. It hands the engine the model's
    /// hash ring with every request whose decision places by a ring (the
    /// placement's `ModelRing`): a single request's, a pair's and three
    /// sides', a later attempt's too. A prefix ring of its document then
    /// keys a prompt by its head in tokens, as the classic policy does,
    /// and reads no block. So the check holds such a ring's depth to no
    /// block size, in a profile the lent ring places
    /// ([`StageRegistry::lending_rings`]).
    ///
    /// The second word is the gateway's to say too. A request it asks the
    /// engine for goes through the engine's own placing calls, in its own
    /// process and where it asks a controller, and no maker of the
    /// gateway's makes one. The crate sums the words those calls keep by
    /// themselves, so this table gains no call for such a word. The sum
    /// opens a routing key and a sessions rule in a document that matches
    /// on a fact of the request: the call reads a request's key off its
    /// own binding. It opens a canary on a `pd-pair` or an `epd` binding
    /// too: the decode of a pair decided again, an encode request's pair
    /// among them, is asked of the placement its first call answered,
    /// which holds the pair's first decision.
    ///
    /// The third word is a host's own to say, and no sum says it. The
    /// gateway asks the engine over worker lists, which holds a labelled
    /// binding's request to the workers that carry its labels itself: a
    /// typed request, a retry, a streamed body under its fleet's one
    /// model, a request under a controller, a realtime session's set-up.
    ///
    /// The fourth word is a host's own to say too. Under a spec whose
    /// sessions rule says `issue_session_id` the gateway lends each
    /// request the crate's value for an issued id, over its own id of the
    /// request, and writes the issued id on its response under the header
    /// the binding reads it from (the placement's `with_single_request`,
    /// `with_pair_request` and `insert_issued_session`).
    ///
    /// The table this gateway checks a document over is
    /// [`Self::stage_table`]'s, which says these four words first. This
    /// form is kept, with its answer, for a caller outside this package.
    pub fn hosted_stages(own: Option<StageRegistry>) -> StageRegistry {
        own.unwrap_or_else(StageRegistry::builtin)
            .lending_rings()
            .asking_by_placing_calls()
            .holding_labels()
            .issuing_session_ids()
    }

    /// The table of stages this gateway checks a policy document over:
    /// `own`, the table a build of the host's own handed in, or the stock
    /// one, with the gateway's words. It lends its ring, asks the engine by
    /// its placing calls alone, holds a binding's requests to its labels and
    /// issues session ids ([`Self::hosted_stages`]). It states a request's
    /// caller and says what a caller can be, and it hands the engine the
    /// profile a request names. It holds a request on an admission's ticket
    /// where its priority scheduler is off, and it judges a hold's fit.
    ///
    /// The gateway hands the engine the profile a request names
    /// ([`StageRegistry::naming_profiles`]): the value of the request
    /// header `x-smg-policy-profile`, in its own process and where it asks
    /// a controller. It reads the header under a document that lets a
    /// request name its profile, and under no other. A document's
    /// `override: allowed` is checked over the word.
    ///
    /// A route of the gateway keeps a request that an admission holds, with
    /// its connection, until the ticket's turn, and asks the engine again
    /// with the ticket ([`StageRegistry::holding_requests`]; the
    /// placement's `Hold`). So a document may write an admission under
    /// `enforce`. A gateway under a controller (`grand_central_address`)
    /// says the word too: its route asks the controller again with the
    /// ticket.
    ///
    /// A gateway whose priority scheduler is on does not say that word,
    /// with or without a controller: the scheduler holds a request for its
    /// class already. Its judge refuses `enforce` there at its `mode`, at
    /// the start and in a spec a controller pushes: over the stock table
    /// and over a host's own, which may say the word itself.
    ///
    /// The gateway states every request's tenant, the key its own check of
    /// the caller resolves ([`StageRegistry::stating_tenants`]). A
    /// document's `match.tenant`, a canary's `tenants` and the tenants its
    /// own `tenants` names are checked over that word. The gateway states
    /// no priority: the engine reads a request's priority header through
    /// the document's own table (`view.priority`).
    ///
    /// One more word makes the crate's validator refuse, ahead of the
    /// document's own check, a binding that names a caller no request of
    /// this gateway has, by this gateway's own answers
    /// ([`StageRegistry::resolving_callers`], `GatewayCallers`). The word
    /// rides the table, so it is asked at every check over it: a spec a
    /// controller pushes is refused as a start's is.
    ///
    /// The table's judge refuses two things more, and the validator asks it
    /// ahead of that word: an admission under `enforce` that this gateway
    /// cannot keep the hold of (`holds_fit`), and a sessions rule whose
    /// issued id would come back under `x-request-id`
    /// (`issued_ids_return`). Under a controller's address the first holds
    /// no cap against this gateway's bound on requests in flight: a pushed
    /// spec's cap (`scheduler.size`) is the whole fleet's. A judge
    /// that `own` brought stays and is asked first, and the gateway's
    /// behind it ([`StageRegistry::judged_also_by`]). Answers of a caller
    /// that `own` brought do not stay: the gateway's replace them, and a
    /// host that refuses more says so by its judge.
    ///
    /// Every table this process checks a document over is made here: the
    /// start's, the one the maker of later specs keeps, the one a
    /// controller's pushed spec is checked over and the one the launcher's
    /// print reads. The routing settings are asked over the same table, so
    /// the planner and the check read the same words. The test harness
    /// makes the table a test lends here too, under the default settings.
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
        let stages = if scheduler.is_none() {
            stages.holding_requests()
        } else {
            stages
        };
        let stages = stages.resolving_callers(GatewayCallers { trusted });
        stages.judged_also_by(move |document| {
            // The scheduler's reason stands with or without a controller,
            // and whatever word a host's table says.
            Self::holds_fit(document, scheduler, in_flight)?;
            Self::issued_ids_return(document)
        })
    }

    /// The watch of router pods that the router settings name: Kubernetes
    /// discovery with a router selector. None under a controller's address,
    /// which runs no discovery.
    pub(crate) fn router_watch(&self) -> Option<MeshDiscoveryConfig> {
        let named = self.discovery.as_ref();
        named.and_then(MeshDiscoveryConfig::from_discovery)
    }

    /// Validates the document over `stages`, with the gateway's own
    /// headers denied to the view: the form an engine is built from.
    ///
    /// The gateway and controller first reject `audit/` profiles by name
    /// ([`PolicySpec::writes_no_audit_profile`]). Controller pushes bypass this method.
    /// The validator names missing stock or host stages. With [`Self::stage_table`], a caller or
    /// canary tenant mismatch names the field path, value and reason before the spec's own checks.
    pub fn hosted_policy(
        &self,
        document: &PolicySpec,
        stages: &StageRegistry,
    ) -> Result<AppliedSpec, SpecError> {
        document.writes_no_audit_profile()?;
        AppliedSpec::validate_in(document, stages, &self.denied_view_headers())
    }

    /// A controller polls its workers on its own schedule.
    pub(crate) fn report_age_warnings(&self, document: &PolicySpec) -> Vec<String> {
        if self.grand_central_address.is_some() {
            return Vec::new();
        }
        document.load_limit_age_warnings(self.load_monitor_interval())
    }

    /// Refuses a sessions rule whose issued id would come back under
    /// `x-request-id`, by the word's path: the table's judge
    /// ([`Self::stage_table`]), so a spec a controller pushes is refused as
    /// a start's is. It is refused as not in this build, the kind a host
    /// that issues no id refuses the word by. The request-id layer states
    /// this gateway's own id of a request under that header on every
    /// response (`middleware::request_id`), over the issued one. The client
    /// would be shown the request's id, and no request would follow the pin
    /// under the issued one. A rule that reads that header behind the one
    /// its id comes back under is taken. The validator asks the judge ahead
    /// of the table's words and of the document's own check, so a document
    /// that holds a fault of those too is refused for this rule first. Two
    /// refusals stand ahead of it: one by a judge that the host's own
    /// table brought, and an admission whose hold this gateway cannot keep
    /// (`holds_fit`).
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

    /// Refuses an admission under `enforce` whose hold this gateway cannot
    /// keep: the table's judge ([`Self::stage_table`]).
    /// An admission that only logs holds no request and is never counted.
    /// `no_hold` is why this gateway keeps no hold at all, where it keeps
    /// none, and `in_flight` is the bound on requests in flight where one
    /// is on (`max_concurrent_requests`) and the gateway follows no
    /// controller.
    ///
    /// - Any such admission where the gateway keeps no hold, at its
    ///   scheduler's `mode`. Beside the priority scheduler a request is
    ///   held for its class already, and it waits for its class in one
    ///   hold alone.
    /// - The admission at which the caps of such admissions reach the
    ///   bound on requests in flight, at its scheduler's `size`. A held
    ///   request keeps its place in flight, so full holds would leave no
    ///   place to the requests that end a wait. A cap the document leaves
    ///   out is the sum of its queues' sizes: the refusal then says
    ///   `unset`, and that sum.
    ///
    /// An admission that no binding names is off, and is never counted.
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
                // A cap the document leaves out is no word of its file: the
                // value says so, and where the number comes from.
                let cap = match scheduler.size {
                    Some(size) => size.to_string(),
                    None => format!("unset (its queues' sizes sum to {cap})"),
                };
                return Err(refused(name, "size", cap, HOLDS_REACH_IN_FLIGHT));
            }
        }
        Ok(())
    }

    /// The most requests this gateway holds on a ticket at one time under
    /// a controller's address: what its routes count a held request
    /// against at its first wait. There the spec's cap is the fleet's and
    /// the judge holds no cap against this gateway's bound
    /// ([`Self::stage_table`]), so the gateway keeps the bound by its own
    /// count: one fewer than the bound on requests in flight, and none
    /// beside the priority scheduler, which holds a request for its class
    /// already. `None` where nothing is counted against: with no
    /// controller, where the judge holds the caps under the bound, and
    /// with the bound off.
    pub(crate) fn hold_room(&self) -> Option<usize> {
        self.grand_central_address.as_ref()?;
        if self.priority_scheduler_enabled {
            return Some(0);
        }
        let bound = effective_max_concurrent_requests(self.max_concurrent_requests)?;
        Some(bound.saturating_sub(1))
    }

    /// The checked spec this gateway hosts with a set of labels, numbered
    /// `generation`: the document of [`Self::policy_document_with_labels`]
    /// under that number, asked over `stages` and validated over it as the
    /// start validates its own ([`Self::hosted_policy`]). `stages` is the
    /// table the start was handed, or the stock one: an engine keeps a
    /// profile's stages from one spec to the next only where both were
    /// validated over the stock table or over one table of the host's own.
    ///
    /// The document is answered beside its checked spec, so a caller that
    /// reads both builds it once. The trees the engine is lent are sized by
    /// that document.
    ///
    /// A refusal is answered in its own words and no spec. A label's
    /// refusal is answered by its reason alone: the caller names the model
    /// and the policy.
    ///
    /// `caps` are the priority scheduler's settings as the start read them,
    /// once ([`Self::scheduler_caps`]). The spec holds
    /// those caps, and nothing here reads a file: a file that was edited
    /// or lost since turns no rebuilt spec, as it turns no scheduler that
    /// runs. An edit of the file takes a restart.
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
        // The caps that the maker read once, as the start's own document
        // takes them: a label rebuilds the spec and lifts no tenant's cap.
        // Where the settings could not be read the start's document took
        // no cap and said so, and neither does this one.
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

/// Why the bindings of a gateway's document say the switch once.
const ONE_DEFAULT_SET: &str =
    "a gateway builds its workers with one default set of overload thresholds";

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
            // The Grand Central crate takes a selection policy other than the
            // default one, which no document says. The default's own name
            // is the default.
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
#[path = "../../tests/unit/config/policy_document/report_age.rs"]
mod report_age;

#[cfg(test)]
mod tests {
    use smg_grand_central::{
        document::{OverloadSpec, PlanName, ShadowSpec, PRESETS},
        engine::{Candidate, Constraints, Filter, Phase, RequestFacts},
    };

    use super::*;

    fn config(policy: PolicyConfig) -> RouterConfig {
        RouterConfig {
            policy,
            ..RouterConfig::default()
        }
    }

    /// The policy of a preset's name with every setting at its flag's
    /// default.
    fn at_flag_defaults(name: &str) -> PolicyConfig {
        match name {
            "random" => PolicyConfig::Random,
            "round_robin" => PolicyConfig::RoundRobin,
            "passthrough" => PolicyConfig::Passthrough,
            "consistent_hashing" => PolicyConfig::ConsistentHashing,
            "cache_aware" => PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864),
            "power_of_two" => PolicyConfig::PowerOfTwo {
                load_metric: PowerOfTwoLoadMetric::ExpectedWait,
            },
            "least_load" => PolicyConfig::LeastLoad {
                kv_pressure_weight: 0.15,
                mean_prefill_tokens: 1024,
                default_throughput: 2000.0,
            },
            "bucket" => PolicyConfig::Bucket {
                balance_abs_threshold: 64,
                balance_rel_threshold: 1.5,
                bucket_adjust_interval_secs: 5,
            },
            "manual" => PolicyConfig::Manual {
                eviction_interval_secs: 60,
                max_idle_secs: 14_400,
                assignment_mode: ManualAssignmentMode::Random,
            },
            "prefix_hash" => PolicyConfig::PrefixHash {
                prefix_token_count: 256,
                load_factor: 1.25,
                balance_abs_threshold: 10,
                cache_boundaries: Vec::new(),
            },
            other => {
                panic!("the controller has a preset this module converts no policy to: {other}")
            }
        }
    }

    fn preset(name: &str) -> PolicySpec {
        PolicySpec::preset(name).expect("a preset of this build")
    }

    /// The gateway's own defaults are the controller's presets: the default
    /// configuration, each policy at its flags' defaults, and the map
    /// between them.
    #[test]
    fn each_policy_name_at_its_flags_defaults_is_its_preset() {
        for name in PRESETS {
            let policy = at_flag_defaults(name);
            assert_eq!(
                policy.name(),
                name,
                "the policy and the preset share one name"
            );
            assert_eq!(
                config(policy).policy_document(),
                Ok(preset(name)),
                "{name} at its flags' defaults is the preset, with nothing written over it"
            );
        }
    }

    /// The policy a classic registry builds from a name alone, as a
    /// configuration: each policy's type at the settings it builds itself
    /// with (`PolicyFactory::create_by_name`). A worker's `policy` label
    /// carries a name and no setting, so a labelled model runs these.
    /// Each record is taken apart with no `..`: a setting added to a type
    /// does not build until this case carries it.
    fn built_by_name(name: &str) -> PolicyConfig {
        use crate::policies::{
            expected_wait::{
                DEFAULT_KV_PRESSURE_WEIGHT, DEFAULT_MEAN_PREFILL_TOKENS, DEFAULT_THROUGHPUT,
            },
            BucketConfig, CacheAwareConfig, ManualConfig, PrefixHashConfig,
        };

        match name {
            "random" => PolicyConfig::Random,
            "round_robin" => PolicyConfig::RoundRobin,
            "passthrough" => PolicyConfig::Passthrough,
            "consistent_hashing" => PolicyConfig::ConsistentHashing,
            "power_of_two" => PolicyConfig::PowerOfTwo {
                load_metric: PowerOfTwoLoadMetric::default(),
            },
            "least_load" => PolicyConfig::LeastLoad {
                kv_pressure_weight: DEFAULT_KV_PRESSURE_WEIGHT,
                mean_prefill_tokens: DEFAULT_MEAN_PREFILL_TOKENS,
                default_throughput: DEFAULT_THROUGHPUT,
            },
            "cache_aware" => {
                let CacheAwareConfig {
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
                } = CacheAwareConfig::default();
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
                }
            }
            "bucket" => {
                let BucketConfig {
                    balance_abs_threshold,
                    balance_rel_threshold,
                    bucket_adjust_interval_secs,
                } = BucketConfig::default();
                PolicyConfig::Bucket {
                    balance_abs_threshold,
                    balance_rel_threshold,
                    bucket_adjust_interval_secs,
                }
            }
            "manual" => {
                let ManualConfig {
                    eviction_interval_secs,
                    max_idle_secs,
                    assignment_mode,
                } = ManualConfig::default();
                PolicyConfig::Manual {
                    eviction_interval_secs,
                    max_idle_secs,
                    assignment_mode,
                }
            }
            "prefix_hash" => {
                let PrefixHashConfig {
                    prefix_token_count,
                    load_factor,
                    balance_abs_threshold,
                    cache_boundaries,
                } = PrefixHashConfig::default();
                PolicyConfig::PrefixHash {
                    prefix_token_count,
                    load_factor,
                    balance_abs_threshold,
                    cache_boundaries,
                }
            }
            other => panic!("no policy is built by the name {other}"),
        }
    }

    /// A worker's `policy` label names a policy and carries no setting. A
    /// classic registry builds that policy from the name alone, at its
    /// type's own settings. The Grand Central crate's table of labels
    /// (`PolicySettings::of_label`) says each of the ten names at those
    /// settings, number for number: this case is red where the two part.
    /// For eight names they are the name's preset, and for `cache_aware`
    /// and `bucket` they are not, since those flags' defaults are other
    /// numbers than their types'.
    #[tokio::test]
    async fn a_label_of_each_name_says_the_policy_a_classic_registry_builds_by_that_name() {
        use crate::policies::PolicyFactory;

        let mut parted = Vec::new();
        for name in PRESETS {
            let built = PolicyFactory::create_by_name(name);
            assert!(built.is_some_and(|policy| policy.name() == name), "{name}");
            let by_name = policy_settings(&built_by_name(name));
            assert_eq!(
                PolicySettings::of_label(name),
                Some(by_name.clone()),
                "{name}"
            );
            if by_name != policy_settings(&at_flag_defaults(name)) {
                parted.push(name);
            }
        }
        assert_eq!(parted, ["cache_aware", "bucket"]);
    }

    /// The settings' document with labels: each label's model is placed by
    /// a profile of its own, named for the policy its label names, right
    /// ahead of every model's binding. Every other model is placed by the
    /// settings' own. With no label it is the settings' document. A refused
    /// label answers its reason, the caller having named its model and
    /// policy, and no spec.
    #[test]
    fn a_label_places_its_model_by_the_profile_of_its_policy() {
        let labels = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
            pairs
                .iter()
                .map(|(model, policy)| ((*model).to_owned(), (*policy).to_owned()))
                .collect()
        };
        let settings = config(PolicyConfig::RoundRobin);
        let stock = StageRegistry::builtin();
        assert_eq!(
            settings.policy_document_with_labels(&labels(&[])),
            settings.policy_document()
        );
        let (_, checked) = settings
            .hosted_policy_with_labels(&labels(&[("llama", "cache_aware")]), 7, &stock)
            .expect("a label that builds");
        assert_eq!(checked.generation(), 7);
        let placing = |model| {
            let (_, profile) = checked.engine().profile_for(model, Phase::Single)?;
            Some(profile.name.as_str())
        };
        let own = RoutingSettings::label_profile("cache_aware", "llama");
        assert_eq!(placing("llama"), Some(own.as_str()));
        assert_eq!(placing("qwen"), Some("round_robin"));

        let refused = settings
            .hosted_policy_with_labels(&labels(&[("llama*", "cache_aware")]), 8, &stock)
            .expect_err("a model's id that holds a `*` names no binding");
        assert!(refused.starts_with("a binding reads a `*`"), "{refused}");
        assert!(!refused.contains("llama"), "{refused}");
    }

    /// The document answered beside a checked spec is the one the spec was
    /// checked from: the builder's own with the same labels, under the
    /// spec's number. A caller that reads both builds it once.
    #[test]
    fn a_checked_spec_is_answered_with_the_document_it_was_checked_from() {
        let labels = BTreeMap::from([("llama".to_owned(), "cache_aware".to_owned())]);
        let settings = config(PolicyConfig::RoundRobin);
        let (document, checked) = settings
            .hosted_policy_with_labels(&labels, 7, &StageRegistry::builtin())
            .expect("a label that builds");
        let mut built = settings
            .policy_document_with_labels(&labels)
            .expect("the same label builds");
        built.generation = 7;
        assert_eq!(document, built);
        assert_eq!(checked.generation(), document.generation);
    }

    /// The comparison with a supplied document reads the gateway's own
    /// default configuration.
    #[test]
    fn a_given_document_wins_where_no_routing_setting_is_set() {
        for (mode, document) in [
            (RouterConfig::default().mode, preset("round_robin")),
            (
                RoutingMode::PrefillDecode {
                    prefill_urls: vec![],
                    decode_urls: vec![],
                    prefill_policy: None,
                    decode_policy: None,
                },
                PolicySpec::pair_presets("round_robin", "random").expect("paired presets"),
            ),
        ] {
            let config = RouterConfig {
                mode,
                policy_spec: Some(document.clone()),
                ..RouterConfig::default()
            };
            assert_eq!(config.policy_document_in_force(), Ok(document));
        }
    }

    /// A binding's `overload` block that says `enabled` and `shed`.
    fn block(enabled: bool, shed: bool) -> OverloadSpec {
        let mut overload = OverloadSpec::default();
        overload.enabled = enabled;
        overload.shed_when_all_vetoed = shed;
        overload
    }

    /// The stock document with one binding for each of `blocks`, under that
    /// `overload` block or under none: the last binding is the stock one,
    /// and each binding ahead of it matches a model of its own.
    fn bound(blocks: &[Option<OverloadSpec>]) -> PolicySpec {
        let mut document = preset("round_robin");
        let stock = document.bindings.remove(0);
        let ahead = blocks.len().saturating_sub(1);
        document.bindings = blocks
            .iter()
            .enumerate()
            .map(|(at, block)| {
                let mut binding = stock.clone();
                if at < ahead {
                    binding.matcher.model = format!("model-{at}");
                }
                binding.overload = block.clone();
                binding
            })
            .collect();
        document
    }

    /// A gateway that runs `document` under Grand Central, with
    /// every routing setting at its default.
    fn supplied(document: PolicySpec) -> RouterConfig {
        RouterConfig {
            grand_central: true,
            policy_spec: Some(document),
            ..RouterConfig::default()
        }
    }

    /// Where Grand Central runs a supplied document, the overload
    /// veto's two words are the ones its bindings say: the switch and the
    /// shed word, a binding with no block saying the block's defaults. With
    /// the option off, and with no document supplied, they are the
    /// configuration's own two settings.
    #[test]
    fn a_supplied_documents_overload_words_are_the_ones_in_force() {
        let words = |protection, shed| OverloadWords { protection, shed };
        let own = RouterConfig {
            worker_overload_protection: false,
            worker_overload_shed: true,
            ..RouterConfig::default()
        };
        assert_eq!(
            RouterConfig::default().overload_words_in_force(),
            words(true, false)
        );
        assert_eq!(own.overload_words_in_force(), words(false, true));
        assert_eq!(own.supplied_overload_words(), Ok(None));

        for (blocks, said) in [
            (vec![None], words(true, false)),
            (vec![Some(block(false, false))], words(false, false)),
            (vec![Some(block(true, true))], words(true, true)),
            (
                vec![Some(block(false, true)), Some(block(false, true))],
                words(false, true),
            ),
            // A binding with no block says the block's defaults.
            (
                vec![None, Some(block(true, false)), None],
                words(true, false),
            ),
        ] {
            let config = supplied(bound(&blocks));
            assert_eq!(
                config.supplied_overload_words(),
                Ok(Some(said)),
                "{blocks:?}"
            );
            assert_eq!(config.overload_words_in_force(), said, "{blocks:?}");
            // With the option off the document is not read.
            let off = RouterConfig {
                grand_central: false,
                ..config
            };
            assert_eq!(off.overload_words_in_force(), words(true, false));
            assert_eq!(off.supplied_overload_words(), Ok(None));
        }
        // A document with no binding says the block's defaults.
        let mut bare = preset("round_robin");
        bare.bindings.clear();
        assert_eq!(
            supplied(bare).supplied_overload_words(),
            Ok(Some(words(true, false)))
        );
    }

    /// A worker object has one default set of thresholds and the routes
    /// read one shed word. Bindings that differ on either word are refused
    /// by the path of the first binding that differs from the first, with
    /// both values. For such a document, which no start runs, the words
    /// read are the configuration's own.
    #[test]
    fn bindings_that_differ_on_an_overload_word_are_refused_by_name() {
        let refused = |blocks: &[Option<OverloadSpec>]| {
            supplied(bound(blocks))
                .supplied_overload_words()
                .expect_err("the bindings differ")
        };
        assert_eq!(
            refused(&[None, Some(block(true, true)), Some(block(false, true))]),
            "bindings[1].overload.shed_when_all_vetoed = true is not the false bindings[0] says, by its block or the block's default: a gateway's routes read one shed word for the process, so the bindings of its document say one word"
        );
        assert_eq!(
            refused(&[Some(block(false, false)), Some(block(false, false)), None]),
            "bindings[2].overload.enabled = true is not the false bindings[0] says, by its block or the block's default: a gateway builds its workers with one default set of overload thresholds, so the bindings of its document say one word"
        );
        // The shed word differs either way round: set first, dropped later.
        assert_eq!(
            refused(&[Some(block(true, true)), None]),
            "bindings[1].overload.shed_when_all_vetoed = false is not the true bindings[0] says, by its block or the block's default: a gateway's routes read one shed word for the process, so the bindings of its document say one word"
        );
        // A binding that differs on both words is named by its switch.
        assert_eq!(
            refused(&[None, Some(block(false, true))]),
            "bindings[1].overload.enabled = false is not the true bindings[0] says, by its block or the block's default: a gateway builds its workers with one default set of overload thresholds, so the bindings of its document say one word"
        );
        let differs = RouterConfig {
            worker_overload_shed: true,
            ..supplied(bound(&[Some(block(false, false)), None]))
        };
        assert_eq!(
            differs.overload_words_in_force(),
            OverloadWords {
                protection: true,
                shed: true
            }
        );
    }

    /// The walk this gateway made of a pushed document's shed word before
    /// the document answered the question itself: the reference of the
    /// case below.
    fn walked(document: &PolicySpec) -> Result<bool, String> {
        let stock = OverloadSpec::default().shed_when_all_vetoed;
        let mut words = document.bindings.iter().map(|binding| {
            binding
                .overload
                .as_ref()
                .map_or(stock, |block| block.shed_when_all_vetoed)
        });
        let first = words.next().unwrap_or(stock);
        match (1..).zip(words).find(|(_, word)| *word != first) {
            Some((at, word)) => Err(overload_word_differs(
                at,
                "shed_when_all_vetoed",
                word,
                ONE_SHED_WORD,
            )),
            None => Ok(first),
        }
    }

    /// A pushed document's shed word is the document's own answer
    /// (`PolicySpec::shed_word`), said in this gateway's words where the
    /// bindings differ. It is the answer this gateway's own walk gave: over
    /// the documents of the two cases above, bindings that differ on the
    /// shed word alone, and a document with no binding.
    #[test]
    fn a_pushed_documents_shed_word_is_the_one_the_gateways_walk_gave() {
        let mut bare = preset("round_robin");
        bare.bindings.clear();
        let documents = [
            bound(&[None]),
            bound(&[Some(block(false, false))]),
            bound(&[Some(block(true, true))]),
            bound(&[Some(block(false, true)), Some(block(false, true))]),
            bound(&[None, Some(block(true, false)), None]),
            bound(&[None, Some(block(true, true)), Some(block(false, true))]),
            bound(&[Some(block(false, false)), Some(block(false, false)), None]),
            bound(&[Some(block(true, true)), None]),
            bound(&[None, Some(block(false, true))]),
            bound(&[Some(block(false, false)), None]),
            bound(&[Some(block(true, true)), Some(block(true, true)), None]),
            bare,
        ];
        let answers: Vec<_> = documents.iter().map(walked).collect();
        for (document, answer) in documents.iter().zip(&answers) {
            let blocks: Vec<_> = document
                .bindings
                .iter()
                .map(|binding| &binding.overload)
                .collect();
            assert_eq!(&RouterConfig::shed_word_of(document), answer, "{blocks:?}");
        }
        // Every answer is among them: each word, and a refusal by its path.
        assert!(answers.contains(&Ok(false)) && answers.contains(&Ok(true)));
        let refused: Vec<_> = answers
            .iter()
            .filter_map(|answer| answer.clone().err())
            .collect();
        assert_eq!(refused.len(), 4, "{refused:?}");
        assert_eq!(
            refused.last().map(String::as_str),
            Some("bindings[2].overload.shed_when_all_vetoed = false is not the true bindings[0] says, by its block or the block's default: a gateway's routes read one shed word for the process, so the bindings of its document say one word")
        );
    }

    /// Both thresholds at none leave a gateway no default threshold to veto
    /// by, and a worker's own thresholds veto either way. They stand
    /// beside a supplied document as every threshold does, so the comparison
    /// takes the document, whatever it is. This gateway then refuses one
    /// whose block is on, by the two settings' names and with the two ways
    /// out, and takes one whose bindings switch the block off. One threshold
    /// at none leaves the other to veto by.
    #[test]
    fn both_thresholds_at_none_are_refused_beside_a_document_whose_block_is_on() {
        let none = |document: PolicySpec| RouterConfig {
            worker_overload_waiting_requests: None,
            worker_overload_token_usage: None,
            ..supplied(document)
        };
        // A document of another policy than the default's: the comparison
        // names no difference, and the refusal names the two settings.
        let on = none(preset("round_robin"));
        assert_eq!(on.policy_document_in_force(), Ok(preset("round_robin")));
        assert_eq!(
            on.supplied_overload_words(),
            Err("worker_overload_waiting_requests and worker_overload_token_usage are both none beside a policy document whose overload block is on: the block has no default threshold to switch on, and a worker's own thresholds veto either way; state a threshold, or switch the block off in the document".to_owned())
        );

        let off = bound(&[Some(block(false, false)), Some(block(false, false))]);
        let agreed = none(off.clone());
        assert_eq!(agreed.policy_document_in_force(), Ok(off));
        assert_eq!(
            agreed.supplied_overload_words(),
            Ok(Some(OverloadWords {
                protection: false,
                shed: false
            }))
        );

        let one = RouterConfig {
            worker_overload_token_usage: None,
            ..supplied(preset("round_robin"))
        };
        assert_eq!(one.policy_document_in_force(), Ok(preset("round_robin")));
        assert_eq!(
            one.supplied_overload_words(),
            Ok(Some(OverloadWords {
                protection: true,
                shed: false
            }))
        );

        // The count alone at none leaves the usage to veto by.
        let other = RouterConfig {
            worker_overload_waiting_requests: None,
            ..supplied(preset("round_robin"))
        };
        assert_eq!(other.policy_document_in_force(), Ok(preset("round_robin")));
        assert_eq!(
            other.supplied_overload_words(),
            Ok(Some(OverloadWords {
                protection: true,
                shed: false
            }))
        );
    }

    #[test]
    fn the_pin_to_an_engine_of_a_grouped_worker_moves_no_document() {
        // The dispatch pins a sticky key behind the decision, on the worker
        // the decision names: the document is the same with the pin on.
        let pinned = RouterConfig {
            grouped_dp_sticky: GroupedDpSticky::Hash,
            ..config(PolicyConfig::RoundRobin)
        };
        assert_eq!(pinned.policy_document(), Ok(preset("round_robin")));
        assert_eq!(pinned.policy_document_in_force(), Ok(preset("round_robin")));
        // The pin reads the gateway's own key, and a supplied document names
        // its own key sources: beside one the pin is refused by its name.
        let given = RouterConfig {
            grouped_dp_sticky: GroupedDpSticky::Hash,
            policy_spec: Some(preset("least_load")),
            ..RouterConfig::default()
        };
        assert_eq!(
            given.policy_document_in_force(),
            Err(RoutingSettingsError::UnsupportedSetting {
                setting: "grouped_dp_sticky",
                value: "hash".to_owned(),
                reason: "beside a supplied document the pin would read the gateway's own key, which that document's key sources need not be",
            })
        );
    }

    /// Each setting holds a value of its own, so a setting the map drops or
    /// writes under another name shows.
    #[test]
    fn every_routing_setting_reaches_the_grand_central_crate_under_its_name() {
        let document = preset("round_robin");
        let mut config = RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: vec!["http://worker:8000".to_owned()],
            },
            policy: PolicyConfig::RoundRobin,
            enable_igw: true,
            connection_mode: ConnectionMode::Grpc,
            policy_spec: Some(document.clone()),
            grouped_dp_sticky: GroupedDpSticky::Hash,
            dp_minimum_tokens_scheduler: true,
            pd_pairing_mode: PdPairingMode::Strict,
            worker_warmup_secs: 7,
            worker_warmup_share: 0.75,
            worker_warmup_blocks: 9,
            worker_warmup_thin_ratio: 0.125,
            worker_warmup_divert_every: 11,
            worker_overload_protection: false,
            worker_overload_waiting_requests: Some(13),
            worker_overload_token_usage: Some(0.625),
            worker_overload_shed: true,
            ..RouterConfig::default()
        };
        config.routing_key_override = RoutingKeyOverrideConfig {
            enabled: true,
            eviction_interval_secs: 17,
            max_idle_secs: 19,
            assignment_mode: ManualAssignmentMode::MinGroup,
            headers: vec!["x-session".to_owned()],
        };
        assert_eq!(
            config.routing_settings(),
            RoutingSettings {
                mode: ModeSettings::Regular,
                policy: PolicySettings::RoundRobin,
                enable_igw: true,
                connection_mode: ConnectionModeSetting::Grpc,
                policy_spec: Some(document),
                grouped_dp_sticky: Some("hash"),
                dp_minimum_tokens_scheduler: true,
                pd_pairing_mode: Pairing::Strict,
                worker_warmup_secs: 7,
                worker_warmup_share: 0.75,
                worker_warmup_blocks: 9,
                worker_warmup_thin_ratio: 0.125,
                worker_warmup_divert_every: 11,
                routing_key_override: RoutingKeyOverrideSettings {
                    enabled: true,
                    headers: vec!["x-session".to_owned()],
                    eviction_interval_secs: 17,
                    max_idle_secs: 19,
                    assignment_mode: Assignment::MinGroup,
                },
                worker_overload_protection: false,
                worker_overload_waiting_requests: Some(13),
                worker_overload_token_usage: Some(0.625),
                worker_overload_shed: true,
            }
        );

        // The pin off is no pin, and each pairing mode is its namesake.
        let plain = RouterConfig::default().routing_settings();
        assert_eq!(plain.grouped_dp_sticky, None);
        for (mode, pairing) in [
            (PdPairingMode::Off, Pairing::Off),
            (PdPairingMode::Lenient, Pairing::Lenient),
            (PdPairingMode::Strict, Pairing::Strict),
        ] {
            let config = RouterConfig {
                pd_pairing_mode: mode,
                ..RouterConfig::default()
            };
            assert_eq!(config.routing_settings().pd_pairing_mode, pairing);
        }
    }

    /// The Grand Central crate says the settings of a gateway whose configuration
    /// sets none ([`RoutingSettings::default`]). Its tests of the
    /// translation run over them, and over a literal of the cache-aware
    /// policy at its flags' defaults: `cache_aware()` in its
    /// `document/routing_settings.rs`. This gateway's default configuration
    /// means the first, and the literal below is the second. A default that
    /// moves on either side fails this case. The usage threshold is
    /// compared in 64 bits here: the crate's own cases compare it in 32.
    #[test]
    fn the_gateways_defaults_are_the_grand_central_crates_fixtures_of_them() {
        assert_eq!(
            RouterConfig::default().routing_settings(),
            RoutingSettings::default()
        );
        assert_eq!(
            policy_settings(&PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864)),
            PolicySettings::CacheAware {
                cache_threshold: 0.3,
                balance_abs_threshold: 64,
                balance_rel_threshold: 1.5,
                balance_prefix_margin_tokens: 0,
                balance_uncached_credit: false,
                eviction_interval_secs: 120,
                max_tree_size: 67_108_864,
                block_size: 16,
                balance_token_usage_threshold: 1.0,
                overload_token_usage_threshold: 1.0,
                overlap_decay: 0.0,
                selection_temperature: 0.0,
                cache_index: IndexKind::Tree,
                cache_ttl_secs: 180,
                cache_boundaries: Vec::new(),
                selection_policy: None,
                selection_accounting_ttl_ms: 0,
            }
        );
    }

    #[test]
    fn every_policy_reaches_the_grand_central_crate_with_its_settings() {
        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 2,
            balance_rel_threshold: 3.5,
            balance_prefix_margin_tokens: 4,
            balance_uncached_credit: true,
            eviction_interval_secs: 5,
            max_tree_size: 6,
            block_size: 7,
            balance_token_usage_threshold: 0.25,
            overload_token_usage_threshold: 0.75,
            overlap_decay: 0.125,
            selection_temperature: 0.0625,
            cache_index: CacheIndexKind::Hash,
            cache_ttl_secs: 8,
            cache_boundaries: vec![9, 10],
            selection_policy: Some("another".to_owned()),
            selection_accounting_ttl_ms: 11,
        };
        assert_eq!(
            policy_settings(&cache_aware),
            PolicySettings::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 2,
                balance_rel_threshold: 3.5,
                balance_prefix_margin_tokens: 4,
                balance_uncached_credit: true,
                eviction_interval_secs: 5,
                max_tree_size: 6,
                block_size: 7,
                balance_token_usage_threshold: 0.25,
                overload_token_usage_threshold: 0.75,
                overlap_decay: 0.125,
                selection_temperature: 0.0625,
                cache_index: IndexKind::Hash,
                cache_ttl_secs: 8,
                cache_boundaries: vec![9, 10],
                selection_policy: Some("another".to_owned()),
                selection_accounting_ttl_ms: 11,
            }
        );
        for (policy, expected) in [
            (PolicyConfig::Random, PolicySettings::Random),
            (PolicyConfig::RoundRobin, PolicySettings::RoundRobin),
            (PolicyConfig::Passthrough, PolicySettings::Passthrough),
            (
                PolicyConfig::ConsistentHashing,
                PolicySettings::ConsistentHashing,
            ),
            (
                PolicyConfig::LeastLoad {
                    kv_pressure_weight: 0.5,
                    mean_prefill_tokens: 2,
                    default_throughput: 3.5,
                },
                PolicySettings::LeastLoad {
                    kv_pressure_weight: 0.5,
                    mean_prefill_tokens: 2,
                    default_throughput: 3.5,
                },
            ),
            (
                PolicyConfig::Bucket {
                    balance_abs_threshold: 1,
                    balance_rel_threshold: 2.5,
                    bucket_adjust_interval_secs: 3,
                },
                PolicySettings::Bucket {
                    balance_abs_threshold: 1,
                    balance_rel_threshold: 2.5,
                    bucket_adjust_interval_secs: 3,
                },
            ),
            (
                PolicyConfig::PrefixHash {
                    prefix_token_count: 1,
                    load_factor: 2.5,
                    balance_abs_threshold: 3,
                    cache_boundaries: vec![4, 5],
                },
                PolicySettings::PrefixHash {
                    prefix_token_count: 1,
                    load_factor: 2.5,
                    balance_abs_threshold: 3,
                    cache_boundaries: vec![4, 5],
                },
            ),
        ] {
            assert_eq!(policy_settings(&policy), expected);
        }

        // Each value of the three enums the policies hold is its namesake.
        for (assignment_mode, assignment) in [
            (ManualAssignmentMode::Random, Assignment::Random),
            (ManualAssignmentMode::MinLoad, Assignment::MinLoad),
            (ManualAssignmentMode::MinGroup, Assignment::MinGroup),
            (ManualAssignmentMode::Delegate, Assignment::Delegate),
        ] {
            let manual = PolicyConfig::Manual {
                eviction_interval_secs: 1,
                max_idle_secs: 2,
                assignment_mode,
            };
            assert_eq!(
                policy_settings(&manual),
                PolicySettings::Manual {
                    eviction_interval_secs: 1,
                    max_idle_secs: 2,
                    assignment_mode: assignment,
                }
            );
        }
        for (load_metric, expected) in [
            (
                PowerOfTwoLoadMetric::ExpectedWait,
                LoadMetricSetting::ExpectedWait,
            ),
            (PowerOfTwoLoadMetric::Requests, LoadMetricSetting::Requests),
            (
                PowerOfTwoLoadMetric::LeastRequests,
                LoadMetricSetting::LeastRequests,
            ),
            (
                PowerOfTwoLoadMetric::ResidentTokens { request_tokens: 6 },
                LoadMetricSetting::ResidentTokens { request_tokens: 6 },
            ),
        ] {
            assert_eq!(
                policy_settings(&PolicyConfig::PowerOfTwo { load_metric }),
                PolicySettings::PowerOfTwo {
                    load_metric: expected
                }
            );
        }
        let tree = policy_settings(&at_flag_defaults("cache_aware"));
        assert!(matches!(
            tree,
            PolicySettings::CacheAware {
                cache_index: IndexKind::Tree,
                ..
            }
        ));
    }

    #[test]
    fn a_mode_reaches_the_grand_central_crate_with_its_side_policies_and_no_pool() {
        let mode = |mode: RoutingMode| config_of(mode).routing_settings().mode;
        assert_eq!(
            mode(RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_owned(), Some(9000))],
                decode_urls: vec!["http://decode:8000".to_owned()],
                prefill_policy: Some(PolicyConfig::RoundRobin),
                decode_policy: None,
            }),
            ModeSettings::PrefillDecode {
                prefill_policy: Some(PolicySettings::RoundRobin),
                decode_policy: None,
            }
        );
        assert_eq!(
            mode(RoutingMode::EncodePrefillDecode {
                encode_urls: vec![("http://encode:8000".to_owned(), None)],
                prefill_urls: vec![("http://prefill:8000".to_owned(), None)],
                decode_urls: vec!["http://decode:8000".to_owned()],
                encode_policy: Some(PolicyConfig::Random),
                prefill_policy: None,
                decode_policy: Some(PolicyConfig::ConsistentHashing),
            }),
            ModeSettings::EncodePrefillDecode {
                encode_policy: Some(PolicySettings::Random),
                prefill_policy: None,
                decode_policy: Some(PolicySettings::ConsistentHashing),
            }
        );

        // A provider mode goes by its name in the configuration. Alone it
        // places by no policy and is refused by that name. Beside the
        // routers of self-hosted workers it reads as the regular mode.
        let regular = RouterConfig {
            enable_igw: true,
            ..RouterConfig::default()
        }
        .policy_document();
        assert!(regular.is_ok(), "{regular:?}");
        for (provider, name) in [
            (
                RoutingMode::OpenAI {
                    worker_urls: Vec::new(),
                },
                "openai",
            ),
            (
                RoutingMode::Anthropic {
                    worker_urls: Vec::new(),
                },
                "anthropic",
            ),
            (
                RoutingMode::Gemini {
                    worker_urls: Vec::new(),
                },
                "gemini",
            ),
        ] {
            let alone = config_of(provider);
            assert_eq!(alone.routing_settings().mode, ModeSettings::Provider(name));
            assert!(matches!(
                alone.policy_document(),
                Err(RoutingSettingsError::UnsupportedSetting { setting: "mode", value, .. }) if value == name
            ));
            let beside = RouterConfig {
                enable_igw: true,
                ..alone
            };
            assert_eq!(beside.policy_document(), regular, "{name}");
        }
    }

    fn config_of(mode: RoutingMode) -> RouterConfig {
        RouterConfig {
            mode,
            ..RouterConfig::default()
        }
    }

    /// The one test every reader of the option asks. Grand Central
    /// places the requests of every configuration that turns Grand
    /// Central on, a provider's mode alone apart: under the multi-router
    /// setting that mode has the regular document. With the option off the
    /// engine decides nowhere.
    #[test]
    fn the_engine_decides_under_the_option_save_in_a_providers_mode_alone() {
        let modes = [
            RoutingMode::Regular {
                worker_urls: Vec::new(),
            },
            RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            },
            RoutingMode::EncodePrefillDecode {
                encode_urls: Vec::new(),
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            RoutingMode::OpenAI {
                worker_urls: Vec::new(),
            },
            RoutingMode::Anthropic {
                worker_urls: Vec::new(),
            },
            RoutingMode::Gemini {
                worker_urls: Vec::new(),
            },
        ];
        for mode in modes {
            let provider = matches!(
                mode,
                RoutingMode::OpenAI { .. }
                    | RoutingMode::Anthropic { .. }
                    | RoutingMode::Gemini { .. }
            );
            for enable_igw in [false, true] {
                let on = RouterConfig {
                    grand_central: true,
                    enable_igw,
                    ..config_of(mode.clone())
                };
                let row = format!("{} with enable_igw = {enable_igw}", on.mode_type());
                assert_eq!(on.engine_decides(), !provider || enable_igw, "{row}");
                let off = RouterConfig {
                    grand_central: false,
                    ..on
                };
                assert!(!off.engine_decides(), "{row}, the option off");
            }
        }
    }

    /// A supplied document is never dropped in silence. Beside one the
    /// answer is yes under a provider's mode alone too, and the document in
    /// force is refused there by the mode's name. The path of a document
    /// that was never loaded stands for a document.
    #[test]
    fn a_supplied_document_keeps_the_option_in_force_in_a_providers_mode_alone() {
        let alone = RouterConfig {
            grand_central: true,
            ..config_of(RoutingMode::OpenAI {
                worker_urls: Vec::new(),
            })
        };
        assert!(!alone.engine_decides());

        let supplied = RouterConfig {
            policy_spec: Some(preset("round_robin")),
            ..alone.clone()
        };
        assert!(supplied.engine_decides());
        assert!(matches!(
            supplied.policy_document_in_force(),
            Err(RoutingSettingsError::UnsupportedSetting { setting: "mode", value, .. }) if value == "openai"
        ));

        let named = RouterConfig {
            policy_spec_path: Some("routing.yaml".to_owned()),
            ..alone
        };
        assert!(named.engine_decides());
    }

    /// A pair gateway counts tokens on a prefill worker over HTTP alone: its
    /// document binds that single request there, behind the pair, and plans
    /// the pair alone over gRPC and over ZMQ, where no request would reach
    /// the binding.
    #[test]
    fn a_pair_gateways_document_binds_a_single_request_over_http_alone() {
        for (connection_mode, bindings) in [
            (ConnectionMode::Http, 2),
            (ConnectionMode::Grpc, 1),
            (ConnectionMode::Zmq, 1),
        ] {
            let config = RouterConfig {
                connection_mode,
                ..config_of(RoutingMode::PrefillDecode {
                    prefill_urls: Vec::new(),
                    decode_urls: Vec::new(),
                    prefill_policy: None,
                    decode_policy: None,
                })
            };
            let document = config.policy_document().expect("the mode's document");
            assert_eq!(document.bindings.len(), bindings, "{connection_mode:?}");
        }
    }

    /// A gateway starts with the manual policy on one side of its pair,
    /// as it starts with Grand Central off: its own routing builds a
    /// policy for each side (`PolicyRegistry::set_side_policy`). The
    /// validator takes the configuration, the settings say a document
    /// whose manual rule names that side, and the gateway hosts it. It
    /// does in the pair mode and in the mode with an encode side, as one
    /// router and as one of many.
    #[test]
    fn a_gateway_starts_with_the_manual_policy_on_one_side_of_its_pair() {
        use crate::config::validation::ConfigValidator;
        let manual = || Some(at_flag_defaults("manual"));
        let other = || Some(PolicyConfig::RoundRobin);
        for (side, prefill_policy, decode_policy) in [
            ("prefill", manual(), other()),
            ("decode", other(), manual()),
        ] {
            let modes = [
                RoutingMode::PrefillDecode {
                    prefill_urls: Vec::new(),
                    decode_urls: Vec::new(),
                    prefill_policy: prefill_policy.clone(),
                    decode_policy: decode_policy.clone(),
                },
                RoutingMode::EncodePrefillDecode {
                    encode_urls: Vec::new(),
                    prefill_urls: Vec::new(),
                    decode_urls: Vec::new(),
                    encode_policy: None,
                    prefill_policy,
                    decode_policy,
                },
            ];
            for mode in modes {
                for enable_igw in [false, true] {
                    let config = RouterConfig {
                        enable_igw,
                        grand_central: true,
                        policy: PolicyConfig::RoundRobin,
                        ..config_of(mode.clone())
                    };
                    let row = format!(
                        "manual on the {side} side, {}, enable_igw = {enable_igw}",
                        config.mode_type()
                    );
                    let checked = ConfigValidator::validate(&config);
                    assert!(checked.is_ok(), "{row}: {:?}", checked.err());
                    let document = config.policy_document_in_force();
                    assert!(document.is_ok(), "{row}: {:?}", document.as_ref().err());
                    let document = document.expect("the settings' document");
                    let hosted = config.hosted_policy(&document, &StageRegistry::builtin());
                    assert!(hosted.is_ok(), "{row}: {:?}", hosted.err());
                    let rule = document.bindings[0].sessions.as_ref();
                    let rule = rule.and_then(|name| document.sessions.get(name));
                    let sides = rule.and_then(|rule| rule.sides.clone());
                    assert_eq!(sides, Some(vec![side.to_owned()]), "{row}");
                }
            }
        }
    }

    /// A gateway of many routers in the encode mode binds a single request
    /// under every main policy its check takes, behind the mode's three
    /// sides. Each cache-aware setting is such a policy: the uncached
    /// credit too, under the tree index and beside a hash index. So is a
    /// main prefix ring of any depth and over any boundary, which the stock
    /// check holds to the view's blocks: the gateway lends its ring, and
    /// its own table of stages says so (`RouterConfig::stage_table`).
    /// The validator takes each configuration, and the document is checked
    /// as the start checks it, over that table. Under a main policy the
    /// check refused, the document would be the mode's three sides alone.
    #[test]
    fn an_encode_gateway_of_many_routers_binds_a_single_request_under_its_main_policy() {
        use crate::config::validation::ConfigValidator;
        let ring = |prefix_token_count, cache_boundaries| PolicyConfig::PrefixHash {
            prefix_token_count,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries,
        };
        let cached = |setting: &str| {
            let mut policy = PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864);
            if let PolicyConfig::CacheAware {
                overlap_decay,
                selection_temperature,
                selection_accounting_ttl_ms,
                balance_uncached_credit,
                cache_index,
                cache_boundaries,
                ..
            } = &mut policy
            {
                match setting {
                    "overlap_decay" => *overlap_decay = 0.5,
                    "selection_temperature" => *selection_temperature = 0.05,
                    "selection_accounting_ttl_ms" => *selection_accounting_ttl_ms = 200,
                    "balance_uncached_credit" => *balance_uncached_credit = true,
                    "the credit beside a hash index" => {
                        *balance_uncached_credit = true;
                        *cache_index = CacheIndexKind::Hash;
                        *cache_boundaries = vec![512, 2048];
                    }
                    _ => {}
                }
            }
            policy
        };
        for (row, policy, bindings) in [
            ("a main ring of 15 tokens", ring(15, vec![]), 2),
            ("a main ring of 8 tokens", ring(8, vec![]), 2),
            (
                "a main ring of 8 tokens over a boundary of 4096",
                ring(8, vec![4096]),
                2,
            ),
            ("a main ring of 4112 tokens", ring(4112, vec![]), 2),
            ("a main ring over a boundary of 8", ring(256, vec![8]), 2),
            (
                "a main ring over a boundary of 8192",
                ring(256, vec![8192]),
                2,
            ),
            ("a main ring of 256 tokens", ring(256, vec![]), 2),
            ("an overlap decay", cached("overlap_decay"), 2),
            (
                "a selection temperature",
                cached("selection_temperature"),
                2,
            ),
            (
                "an accounting time",
                cached("selection_accounting_ttl_ms"),
                2,
            ),
            ("the uncached credit", cached("balance_uncached_credit"), 2),
            (
                "the uncached credit beside a hash index",
                cached("the credit beside a hash index"),
                2,
            ),
            ("a cache-aware main policy that sets none", cached(""), 2),
        ] {
            let round_robin = Some(PolicyConfig::RoundRobin);
            let config = RouterConfig {
                enable_igw: true,
                grand_central: true,
                policy,
                ..config_of(RoutingMode::EncodePrefillDecode {
                    encode_urls: Vec::new(),
                    prefill_urls: Vec::new(),
                    decode_urls: Vec::new(),
                    encode_policy: round_robin.clone(),
                    prefill_policy: round_robin.clone(),
                    decode_policy: round_robin,
                })
            };
            let checked = ConfigValidator::validate(&config);
            assert!(checked.is_ok(), "{row}: {:?}", checked.err());
            let document = config
                .policy_document_in_force()
                .expect("the settings' document");
            let hosted = config.hosted_policy(&document, &config.stage_table(None));
            assert!(hosted.is_ok(), "{row}: {:?}", hosted.err());
            assert_eq!(document.bindings.len(), bindings, "{row}");
        }
    }

    /// A gateway of many routers starts under the sticky routing-key
    /// override. Its routers share one sticky map (`create_igw_routers` in
    /// `routers/factory.rs`), which pins a key a role at a time. So under
    /// every policy the override places, the validator takes the
    /// configuration, the settings say the binding of three sides ahead
    /// of the binding of every other request, each with the override's
    /// rule, and the gateway hosts that document. A regular configuration
    /// says it as a pair configuration does. A pair under `bucket` stays
    /// the validator's own refusal. The mode with an encode side says its
    /// own three sides with the rule, and the gateway hosts that document
    /// too: the rule places the pair's two sides and no item.
    #[test]
    fn a_gateway_of_many_routers_starts_under_the_sticky_override() {
        use crate::config::validation::ConfigValidator;
        let overridden = |policy: PolicyConfig, mode: RoutingMode| RouterConfig {
            enable_igw: true,
            grand_central: true,
            policy,
            routing_key_override: RoutingKeyOverrideConfig {
                enabled: true,
                ..RoutingKeyOverrideConfig::default()
            },
            ..config_of(mode)
        };
        let regular = || RoutingMode::Regular {
            worker_urls: Vec::new(),
        };
        let pair = || RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        };
        for name in [
            "random",
            "round_robin",
            "power_of_two",
            "least_load",
            "passthrough",
            "bucket",
            "cache_aware",
            "prefix_hash",
        ] {
            for (kind, mode) in [("regular", regular()), ("pair", pair())] {
                let row = format!("{name}, {kind}");
                let config = overridden(at_flag_defaults(name), mode);
                let checked = ConfigValidator::validate(&config);
                // The validator takes no bucket on a decode side, with
                // the override or without it.
                if (name, kind) == ("bucket", "pair") {
                    assert!(checked.is_err(), "{row}");
                    continue;
                }
                assert!(checked.is_ok(), "{row}: {:?}", checked.err());
                let document = config
                    .policy_document_in_force()
                    .expect("the settings' document");
                let hosted = config.hosted_policy(&document, &StageRegistry::builtin());
                assert!(hosted.is_ok(), "{row}: {:?}", hosted.err());
                // The first binding is the one of three sides: a document
                // of the pair's plan and a single request's holds two
                // rules too.
                assert_eq!(document.bindings[0].plan, Some(PlanName::Epd), "{row}");
                let rules: Vec<bool> = document
                    .bindings
                    .iter()
                    .map(|binding| binding.sessions.is_some())
                    .collect();
                assert_eq!(rules, [true, true], "{row}");
            }
        }
        let encode = overridden(
            PolicyConfig::RoundRobin,
            RoutingMode::EncodePrefillDecode {
                encode_urls: Vec::new(),
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
        );
        let document = encode
            .policy_document_in_force()
            .expect("the encode mode's document");
        let hosted = encode.hosted_policy(&document, &StageRegistry::builtin());
        assert!(hosted.is_ok(), "the encode mode: {:?}", hosted.err());
        let rules: Vec<bool> = document
            .bindings
            .iter()
            .map(|binding| binding.sessions.is_some())
            .collect();
        assert_eq!(rules, [true, true], "the encode mode");
    }

    /// The gateway keeps its tenant header to itself: a document that reads
    /// it is refused by the header's name, and the same document under
    /// another tenant header validates.
    #[test]
    fn a_document_that_reads_the_tenant_header_is_refused_by_its_name() {
        let mut keyed = config(at_flag_defaults("manual"));
        keyed.routing_key_override.headers = vec!["x-tenant-id".to_owned()];
        let document = keyed
            .policy_document()
            .expect("the manual policy's document");
        let stock = StageRegistry::builtin();
        assert!(keyed.hosted_policy(&document, &stock).is_ok());
        keyed.tenant_resolution.tenant_header_name = "x-tenant-id".to_owned();
        assert!(matches!(
            keyed.hosted_policy(&document, &stock).err(),
            Some(SpecError::DeniedHeader { name, .. }) if name == "x-tenant-id"
        ));
    }

    /// A filter of a host's own build: it keeps every worker.
    #[derive(Debug)]
    struct KeepsAll;

    impl Filter for KeepsAll {
        fn name(&self) -> &'static str {
            "keeps-all"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }

    /// A document is validated against the table handed in: one that names
    /// a stage a host's own build added is taken over that build's table,
    /// and refused by the stage's name over the stock one.
    #[test]
    fn a_document_is_validated_against_the_table_of_stages_handed_in() {
        let mut stages = StageRegistry::builtin();
        let added = stages.filter("keeps-all", || Box::new(KeepsAll));
        assert!(added.is_ok(), "the name is free");
        let mut document = preset("random");
        let profile = document.profiles.get_mut("random");
        let profile = profile.expect("the preset's profile");
        profile.filter.push("keeps-all".into());

        let config = RouterConfig::default();
        assert!(config.hosted_policy(&document, &stages).is_ok());
        assert!(matches!(
            config.hosted_policy(&document, &StageRegistry::builtin()).err(),
            Some(SpecError::UnknownFilter { name, .. }) if name == "keeps-all"
        ));
    }

    /// The gateway's table says that it holds a binding's labels
    /// (`RouterConfig::hosted_stages`): a document that lists labels is
    /// taken over the stock table and over one a host's own build handed
    /// in. The crate's stock table says no such word, and the field is not
    /// in that build. The gateway's table takes the labels beside a
    /// sessions rule beside a match on a fact of the request too.
    #[test]
    fn a_document_that_lists_labels_is_taken_over_the_gateways_table() {
        let mut document = preset("round_robin");
        document.view.labels.push("tier=gold".to_owned());
        let binding = document.bindings.first_mut();
        let binding = binding.expect("the preset's binding");
        binding.labels.push("tier=gold".to_owned());

        let config = RouterConfig::default();
        let stock = &config.stage_table(None);
        assert!(config.hosted_policy(&document, stock).is_ok());
        let own = RouterConfig::hosted_stages(Some(StageRegistry::builtin()));
        assert!(config.hosted_policy(&document, &own).is_ok());
        assert!(matches!(
            config.hosted_policy(&document, &StageRegistry::builtin()).err(),
            Some(SpecError::NotInBuild { what, .. })
                if what == "holding a binding's workers to labels"
        ));

        // Labels beside a sessions rule beside a match on a fact of the
        // request: the table says the word for that rule too, in the sum
        // of the placing calls.
        let beside = r#"{"apiVersion":"smg.policy/v1","generation":1,
            "view":{"headers":["x-talk"],"labels":["tier=gold"]},
            "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
            "sessions":{"sticky":{"sticky_header":"x-talk"}},
            "bindings":[{"match":{"model":"*","prompt_tokens":{"min":8}},"labels":["tier=gold"],
                         "profile":"turns","sessions":"sticky"},
                        {"match":{"model":"*"},"profile":"turns","sessions":"sticky"}]}"#;
        let beside: PolicySpec = serde_json::from_str(beside).expect("a policy document");
        let taken = config.hosted_policy(&beside, stock);
        assert!(taken.is_ok(), "{:?}", taken.err());
    }

    /// A sessions rule that issues ids hands each out under the first of
    /// its headers. Under `x-request-id` the gateway refuses the word by
    /// its path: the request-id layer states the gateway's own id of the
    /// request under that header on every response, over the issued one.
    /// The start's check says so, and so does the table alone, which a
    /// controller's push is checked over: the table's judge refuses it. The
    /// refusal is of the kind a host that issues no id refuses the word by.
    /// The rule without the word is taken, and so is the word where that
    /// header stands behind the one the id comes back under. A document
    /// that holds a fault of the validator's own check too, a wrong
    /// `apiVersion` here, is refused for the rule first.
    #[test]
    fn a_rule_whose_issued_id_comes_back_under_x_request_id_is_refused_by_the_words_path() {
        let spec = |rule: &str| {
            let text = format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "view":{{"headers":["x-request-id","x-talk"]}},
                "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "sessions":{{"sticky":{{{rule}}}}},
                "bindings":[{{"match":{{"model":"llama"}},"profile":"turns"}},
                            {{"match":{{"model":"*"}},"profile":"turns","sessions":"sticky"}}]}}"#
            );
            serde_json::from_str::<PolicySpec>(&text).expect("a policy document")
        };
        let config = RouterConfig::default();
        let table = &config.stage_table(None);
        let hosted = |rule: &str| config.hosted_policy(&spec(rule), table).err();

        let under = r#""sticky_header":"x-request-id""#;
        assert_eq!(hosted(under), None, "the rule without the word");
        let word = format!(r#"{under},"issue_session_id":true"#);
        let at = || "sessions.sticky.issue_session_id".to_owned();
        let what = ISSUED_UNDER_REQUEST_ID;
        let refused = Some(SpecError::NotInBuild { path: at(), what });
        assert_eq!(hosted(&word), refused, "the start's check");
        assert_eq!(spec(&word).validate_in(table, &[]).err(), refused);
        let stock = spec(&word).validate_in(&StageRegistry::builtin(), &[]);
        let what = "issuing a session id";
        let unbuilt = Some(SpecError::NotInBuild { path: at(), what });
        assert_eq!(stock.err(), unbuilt, "a host that issues no id");
        let behind = r#""sticky_header":"x-talk","headers":["x-talk","x-request-id"],
            "issue_session_id":true"#;
        assert_eq!(hosted(behind), None, "that header behind the id's own");

        // A document that holds a fault of the crate's own check too reads
        // this refusal first: the validator asks the judge ahead of every
        // check. A host that issues no id reads the document's fault.
        let mut both = spec(&word);
        both.api_version = "smg.policy/v0".to_owned();
        assert_eq!(config.hosted_policy(&both, table).err(), refused);
        assert_eq!(both.validate_in(table, &[]).err(), refused);
        let stock = both.validate_in(&StageRegistry::builtin(), &[]).err();
        assert!(matches!(stock, Some(SpecError::ApiVersion(_))), "{stock:?}");
    }

    /// One model's single binding with a shadow stands ahead of a pair's
    /// binding. The single binding's shadow loads, and so do the shadows
    /// by side of the pair's binding.
    ///
    /// The classic router reads no policy document and runs no second
    /// policy beside a request: the load is the engine's own.
    #[test]
    fn a_pair_bindings_shadows_load_beside_a_single_bindings() {
        let pairs = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = pairs.expect("the presets of a pair");
        document.profiles.extend(preset("random").profiles);
        let mut single = preset("round_robin");
        document.profiles.append(&mut single.profiles);
        let mut ahead = single.bindings.pop().expect("the single binding");
        ahead.matcher.model = "one-model".to_owned();
        ahead.shadow = Some(ShadowSpec::Profile("random".to_owned()));
        document.bindings.insert(0, ahead);

        let config = RouterConfig::default();
        let refused = |document: &PolicySpec| {
            config
                .hosted_policy(document, &StageRegistry::builtin())
                .err()
        };
        assert_eq!(refused(&document), None);

        let by_side = ["prefill", "decode"].map(|side| (side.to_owned(), "random".to_owned()));
        let pair = document.bindings.last_mut().expect("the pair's binding");
        pair.shadow = Some(ShadowSpec::Sides(by_side.into()));
        assert_eq!(refused(&document), None);
    }

    #[test]
    fn the_default_selection_policy_is_left_out_and_another_is_refused_by_name() {
        let selecting = |named: &str| {
            let mut policy = at_flag_defaults("cache_aware");
            if let PolicyConfig::CacheAware {
                selection_policy, ..
            } = &mut policy
            {
                *selection_policy = Some(named.to_owned());
            }
            config(policy)
        };
        assert_eq!(
            selecting(DEFAULT_SELECTION_POLICY).policy_document(),
            Ok(preset("cache_aware"))
        );
        assert!(matches!(
            selecting("another").policy_document(),
            Err(RoutingSettingsError::UnsupportedSetting {
                setting: "selection_policy",
                ..
            })
        ));
    }
}
