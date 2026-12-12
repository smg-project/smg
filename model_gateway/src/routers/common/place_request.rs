//! What a placement function states of its request to Grand Central.
//!
//! The placement functions take one [`PlacementInputs`] from their route:
//! what a classic policy reads of a request. Where the engine decides, they
//! ask it with a [`PlaceRequest`] instead. This file fills that request from
//! the same inputs, each under the name the engine reads it by, and from
//! what the route states for the engine alone ([`Stated`]), which a classic
//! placement is handed nothing of.
//!
//! A request pinned to a wire stays on it by its demand: a retry pinned to
//! its retained plan's wire, and a first attempt its route pins. One
//! function gives each runtime and transport this gateway dials a number
//! ([`wire_number`]): Grand Central's table of a host's numbers. The
//! gateway states that number of every worker of a list it lends
//! ([`stated_facts`]) and as the demand of a pinned request
//! ([`place_request`]), and the engine compares the two and reads no more
//! of them. Two workers have one number exactly where a retained plan's
//! wire holds them alike ([`WireConstraint::admits`]). The number crosses
//! in no frame: a controller numbers its rows itself, and a request asked
//! of one goes out under the controller's number of the pinned workers.
//!
//! Beside its wire a worker is stated what an encode request's decision
//! reads of it: whether it takes images, and whether it processes media by
//! reference and by whose pipeline ([`stated_facts`]).
//!
//! A request names the profile that decides it by a header
//! ([`named_profile`]). The placement hands the engine that name beside the
//! request, under a spec in force that lets a request name one.

use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc, OnceLock,
};

use axum::http::{HeaderMap, HeaderName};
pub(crate) use smg_grand_central::engine::wire_number;
use smg_grand_central::{
    document::AppliedSpec,
    engine::{
        fingerprint, worker_id, FixedFacts, HashSeeds, HeaderRead, InProcess, PlaceRequest,
        PromptEntry, TextKey, TokenKey, WorkerId, WorkerLists, WorkerRule,
    },
};
use smg_worker::identity::basic::{Worker, WorkerType};
use tracing::warn;

use super::placement::{was_tried, PipelinePin, PlacementInputs, Stated, WireConstraint};
use crate::{
    config::RouterConfig,
    middleware::{
        auth::AuthConfig,
        request_id,
        scheduler::{
            policy::ServingTenants, state::settings_for_runtime, Class, StaticTenantPolicyResolver,
            TenantPolicyResolver, PRIORITY_HEADER,
        },
    },
    policies::{CacheNamespace, PolicyRegistry},
    routers::grpc::multimodal,
    tenant::RouteRequestMeta,
};

/// What this gateway states of a request's caller where Grand Central
/// decides: the caller's tenant, as the gateway's own check resolved it,
/// and the priority band of the class the request is admitted under. The
/// gateway's catalog says it states both
/// ([`RouterConfig::stage_table`](crate::config::RouterConfig::stage_table)).
///
/// It reads each of a request only where a binding of the spec in force
/// matches by it, for the tenant where a canary names its requests by
/// their tenants, or for the band where an admission of the spec is on
/// ([`Engine::asks_of_callers`](smg_grand_central::engine::Engine::asks_of_callers)).
/// A tenant is stated by the
/// fingerprint of its key, hashed at that read. A band is the class of the
/// request's priority header under its tenant's highest class, the two
/// steps admission resolves it by ([`Class::admitted`]), by its number
/// ([`Class::band`]). Under a spec that reads neither, a request pays
/// one test of one word, in the engine's arm, and nothing of its caller is
/// looked up: a classic placement never makes the call that asks
/// ([`Stated`]).
///
/// The same word says whether an admission of the spec in force states a
/// limit of tokens ([`AppliedSpec::limits_tokens`]). A route that holds its
/// request's body and charges it to a tenant then states the body's own
/// size beside its caller ([`Self::states_sized`]), and under every other
/// spec the body is not walked for it. A route that would send a body on
/// unread hands the request back to be read ([`Self::states_unread`]).
#[derive(Default)]
pub(crate) struct Callers {
    /// What the spec in force asks: [`Self::TENANTS`], [`Self::BANDS`],
    /// [`Self::SIZES`], any of them together, or zero for none.
    asked: AtomicU8,
    /// Each tenant's highest class, by the priority scheduler's settings:
    /// set once, at the start of a gateway whose engine decides, with the
    /// scheduler on or off.
    classes: OnceLock<StaticTenantPolicyResolver>,
    tenants: ServingTenants,
    /// The serving keys in force, which a reload swaps; until set, the
    /// keys of the configuration.
    serving_keys: OnceLock<AuthConfig>,
}

impl Callers {
    /// A binding of the spec in force matches by a tenant, or a canary
    /// names its requests by their tenants.
    const TENANTS: u8 = 1;
    /// A binding of the spec in force matches by a priority band, or an
    /// admission of it is on.
    const BANDS: u8 = 2;
    /// An admission of the spec in force states a limit of tokens.
    const SIZES: u8 = 4;

    pub(crate) fn from_config(config: &RouterConfig) -> Self {
        let callers = Self {
            tenants: ServingTenants::from_config(config),
            ..Self::default()
        };
        match settings_for_runtime(config) {
            Ok(settings) => {
                callers.set_classes(StaticTenantPolicyResolver::from_settings(&settings));
            }
            Err(error) => warn!(
                "Grand Central: the priority scheduler's settings were not read: {error}. \
                 Until restart, the gateway states band 0 before the spec applies tenant caps."
            ),
        }
        callers
    }

    /// Reads again what `spec`, the spec in force, asks of a caller and
    /// whether it limits tokens: at the start, behind each spec a worker's
    /// label puts in force, and behind each spec this gateway's controller
    /// pushes. The three answers are stored as one word.
    pub(crate) fn read_spec(&self, spec: &AppliedSpec) {
        let (tenants, bands) = spec.engine().asks_of_callers();
        let tenants = if tenants { Self::TENANTS } else { 0 };
        let bands = if bands { Self::BANDS } else { 0 };
        let sizes = if spec.limits_tokens() { Self::SIZES } else { 0 };
        self.asked.store(tenants | bands | sizes, Ordering::Release);
        if bands != 0 {
            self.warn_of_queue_out_of_reach(spec);
        }
    }

    /// [`Self::read`] leaves requests without a caller at 0. A reload can refile
    /// waiting tickets by their original band, so the warning covers new requests.
    fn warn_of_queue_out_of_reach(&self, spec: &AppliedSpec) {
        let classes = self.classes.get();
        let in_force = self
            .serving_keys
            .get()
            .map(|keys| self.tenants.served_by(keys));
        let tenants = in_force.as_ref().unwrap_or(&self.tenants);
        let (unlisted, keys) = tenants.candidates(classes);
        let (band, cut) = spec
            .engine()
            .queues_out_of_reach(unlisted, keys, |key| tenants.band_for(classes, key));
        let cut: Vec<&str> = cut.collect();
        if cut.is_empty() {
            return;
        }
        let cut = cut.join("`, `");
        let advice = if classes.is_some() {
            format!(
                "Check --priority-scheduler-default-max-class and the tenant's max_class under \
                 tenant_policies in --priority-scheduler-config. Raise the limiting class or the \
                 tenant's max_priority in the spec, or lower the priority of the queue that takes band {band}."
            )
        } else {
            format!(
                "The priority scheduler's settings were not read. Fix the setting the warning at \
                 start names and restart the gateway, or raise the tenant's max_priority in the \
                 spec, or lower the priority of the queue that takes band {band}."
            )
        };
        warn!(
            "Grand Central: with the serving identities in force, the admissions `{cut}` \
             each have a priority queue that no new request reaches under this spec. \
             The priority caps rule out bands above {band}. {advice}"
        );
    }

    /// Checks each later spec against the tenants of `keys`, the serving
    /// keys a reload swaps. Taken once: a second one is not taken.
    pub(crate) fn follow_serving_keys(&self, keys: AuthConfig) {
        let _ = self.serving_keys.set(keys);
    }

    /// Takes the priority scheduler's word of each tenant's highest class,
    /// once: a second one is not taken.
    pub(crate) fn set_classes(&self, classes: StaticTenantPolicyResolver) {
        let _ = self.classes.set(classes);
    }

    /// `stated` with the facts of the request's caller the spec in force
    /// reads, read off the request's `headers` and off `caller`, its
    /// route's meta: what a route's [`Stated`] call answers.
    #[inline]
    pub(crate) fn states(
        &self,
        stated: Stated,
        headers: Option<&HeaderMap>,
        caller: Option<&RouteRequestMeta>,
    ) -> Stated {
        self.states_by(stated, headers, || caller)
    }

    /// [`Self::states`] for a route that looks its request's meta up:
    /// `caller` is called only under a spec that reads a caller or
    /// limits tokens, the specs whose word is not zero.
    #[inline]
    pub(crate) fn states_by<'m>(
        &self,
        stated: Stated,
        headers: Option<&HeaderMap>,
        caller: impl FnOnce() -> Option<&'m RouteRequestMeta>,
    ) -> Stated {
        match self.asked.load(Ordering::Relaxed) {
            0 => stated,
            asked => self.read(stated, asked, headers, caller()),
        }
    }

    /// [`Self::states`] for a route that holds its request's body. Under a
    /// spec with a limit of tokens the record states the body's own size
    /// too: `tokens`, the route's count of the body, is called under such
    /// a spec and under no other. The test is the one [`Self::states`]
    /// makes: a spec that asks nothing pays that one word for the caller
    /// and the size together.
    #[inline]
    pub(crate) fn states_sized(
        &self,
        stated: Stated,
        headers: Option<&HeaderMap>,
        caller: Option<&RouteRequestMeta>,
        tokens: impl FnOnce() -> u32,
    ) -> Stated {
        match self.asked.load(Ordering::Relaxed) {
            0 => stated,
            asked if asked & Self::SIZES == 0 => self.read(stated, asked, headers, caller),
            asked => self.read(stated.sized(tokens()), asked, headers, caller),
        }
    }

    /// [`Self::states_by`] for a route that would send its request's body
    /// on unread. `None` under a spec with a limit of tokens: the limit
    /// charges the body's own size, which a header must not set, so the
    /// route hands the request back to be read. The test is the one
    /// [`Self::states`] makes.
    #[inline]
    pub(crate) fn states_unread<'m>(
        &self,
        stated: Stated,
        headers: Option<&HeaderMap>,
        caller: impl FnOnce() -> Option<&'m RouteRequestMeta>,
    ) -> Option<Stated> {
        match self.asked.load(Ordering::Relaxed) {
            0 => Some(stated),
            asked if asked & Self::SIZES != 0 => None,
            asked => Some(self.read(stated, asked, headers, caller())),
        }
    }

    /// Whether an admission of the spec in force states a limit of tokens:
    /// the bit [`Self::read_spec`] stores. A route reads an HTTP answer's
    /// usage for its request's end under such a spec and under no other.
    #[inline]
    pub(crate) fn limits_tokens(&self) -> bool {
        self.asked.load(Ordering::Relaxed) & Self::SIZES != 0
    }

    /// [`Self::states`] under a spec that reads a tenant or a
    /// band, `asked` saying which. A request whose route hands no meta
    /// states no caller: it is of no tenant and in band zero. A class is
    /// never read unclamped: where the scheduler's settings were not
    /// handed, every request states band zero. Under a spec that asks a
    /// body's size alone the caller's two facts stay zero. Out of line: a
    /// spec that asks nothing never comes here.
    #[cold]
    #[inline(never)]
    fn read(
        &self,
        stated: Stated,
        asked: u8,
        headers: Option<&HeaderMap>,
        caller: Option<&RouteRequestMeta>,
    ) -> Stated {
        let (tenants, bands) = (asked & Self::TENANTS != 0, asked & Self::BANDS != 0);
        let Some(key) = caller.map(RouteRequestMeta::tenant_key) else {
            return stated;
        };
        let tenant = if tenants {
            fingerprint(key.as_str().as_bytes())
        } else {
            0
        };
        let band = match self.classes.get() {
            Some(classes) if bands => {
                let header = headers.and_then(|headers| headers.get(PRIORITY_HEADER));
                let header = header.and_then(|value| value.to_str().ok());
                Class::admitted(header, classes.policy(key).max_class).band()
            }
            _ => 0,
        };
        stated.of_caller(tenant, band)
    }
}

/// The call a route hands its placement ([`Stated`]) for a request whose
/// caller it holds: `stated`, the route's own call, with the caller's facts
/// the spec in force reads ([`Callers::states`]). They are read off
/// the request's `headers` and off `caller`, the route's meta of the
/// request, where the placement makes the call: in the engine's arm. A
/// classic placement never makes it, and pays the references that ride
/// with the call: `policies`, `headers` and `caller`.
pub(crate) fn stating<'a>(
    policies: &'a PolicyRegistry,
    headers: Option<&'a HeaderMap>,
    caller: Option<&'a RouteRequestMeta>,
    stated: impl FnOnce() -> Stated + 'a,
) -> impl FnOnce() -> Stated + 'a {
    move || policies.callers().states(stated(), headers, caller)
}

/// The header by which a request names the profile that decides it
/// ([`named_profile`]). No worker is sent it: the routers' list of the
/// request headers a worker is sent does not name it
/// ([`should_forward_request_header`](super::header_utils::should_forward_request_header)).
pub(crate) static PROFILE_HEADER: HeaderName = HeaderName::from_static("x-smg-policy-profile");

/// The profile a request names: the bytes of its [`PROFILE_HEADER`], whole,
/// as its client wrote them, and no bytes where it states none. The engine
/// places the request under that profile where its binding says
/// `override: allowed`: in this process ([`InProcess::place_overriding`]),
/// and where the gateway asks its controller
/// ([`InProcess::place_asked_overriding`]).
///
/// The engine reads the header, by the name this gateway gives it
/// ([`InProcess::named_profile`]): under a spec in force that lets a
/// request name its profile, and under no other. A value longer than the
/// engine's contract takes is the name of no profile there, so this
/// gateway's own engine and its controller answer such a request alike. A
/// classic placement never makes the call.
#[inline]
#[must_use]
pub(crate) fn named_profile<'a>(engine: &InProcess, headers: Option<&'a HeaderMap>) -> &'a [u8] {
    let read = headers.map(|headers| engine.named_profile(headers, &PROFILE_HEADER));
    read.unwrap_or_default()
}

/// The workers at the engines a request's failed attempts were sent to,
/// each by the id the engine knows it by ([`tried_ids`]): every rank of a
/// tried engine is among them. A first attempt leaves it empty and
/// allocates nothing.
pub(crate) type TriedIds = Vec<WorkerId>;

/// Writes into `ids` the workers of `workers` at the engines `tried` names
/// ([`PlacementInputs::tried`]), each by the id the engine knows it by: the
/// fingerprint of the worker's address.
///
/// A route names a tried engine by its base URL, which the ranks of a
/// DP-aware worker share: such an engine names every worker at it, as
/// classic placement steps aside from all of them. An engine that left the
/// list names nobody. A first attempt reads no worker.
pub(crate) fn tried_ids(workers: &[Arc<dyn Worker>], tried: &[String], ids: &mut TriedIds) {
    ids.clear();
    if tried.is_empty() {
        return;
    }
    ids.extend(
        workers
            .iter()
            .filter(|worker| was_tried(worker.as_ref(), tried))
            .map(|worker| worker_id(worker.as_ref())),
    );
}

/// A request's entry in the trees the gateway lends the engine: the key
/// the classic policy matches and writes its own trees by, under the
/// request's cache partition. A request with token ids names its entry in
/// the token tree, at the tree's page ([`CacheNamespace::keyed_tokens`]).
/// One that holds its prompt as text alone names its entry in the string
/// tree ([`CacheNamespace::keyed_text`]): token ids win, as in the classic
/// policy's selection. A request that holds neither names none.
impl PromptEntry for PlacementInputs<'_> {
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let (tokens, marker) =
            CacheNamespace::keyed_tokens(self.cache_namespace, self.tokens?, page);
        Some(TokenKey::of(tokens, marker))
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        if self.tokens.is_some() {
            return None;
        }
        let (text, marker) = CacheNamespace::keyed_text(self.cache_namespace, self.text?);
        Some(TextKey::of(text, marker))
    }
}

/// What this gateway states of each worker of `workers` beside its object,
/// one a worker in the list's order. A list is lent with them, made once a
/// list at its first lending: the engine reads them where it makes its
/// value of the list, under each document.
///
/// - The number of the runtime and transport the worker is dialed on
///   ([`wire_number`]).
/// - Whether it takes images: yes, unless its registration says that it
///   runs with no vision encoder
///   ([`multimodal::worker_language_model_only`]). A decode is held to that
///   word on the one runtime whose decode the classic encode stage holds to
///   it, and takes images on every other runtime it states: the engine
///   applies no rule of a runtime's own. A decode that states no runtime
///   is stated to take none. The encode route sends it no request that
///   carries an item, and the classic lines count it in no pair an encoder
///   serves: stated to take images, it would stand among the decodes the
///   engine's encode pass prefers for a request that forwards an image.
/// - Whether it processes media by reference, and by this gateway's own
///   pipeline ([`multimodal::worker_accepts_media_refs`],
///   [`multimodal::pipeline_admits`] for [`PipelinePin::Only`]).
///
/// The engine's stock stages read the wire's number for every request
/// pinned to a wire. They read the three facts of the last two points for
/// an encode request alone: a single request and a pair state no media
/// and no demand for it ([`place_request`]). A plugin's view of a
/// candidate carries the word on images for every request: a stage of a
/// host's own that reads it reads that word where it read none before. The
/// word is this gateway's, by its encode route's rule. It is not the
/// registration's for a decode of a runtime the rule holds to no label,
/// nor for one that states no runtime.
#[must_use]
pub(crate) fn stated_facts(workers: &[Arc<dyn Worker>]) -> Box<[FixedFacts]> {
    let stated = |worker: &Arc<dyn Worker>| {
        let worker = worker.as_ref();
        let runtime = worker.metadata().spec.runtime_type;
        let mut facts = FixedFacts::default();
        facts.demands.runtime = wire_number(runtime, *worker.connection_mode());
        let decode = *worker.worker_type() == WorkerType::Decode;
        let held_to_no_word = decode && !runtime.decode_held_to_vision();
        // A decode that states no runtime takes no request that carries an
        // item: no images are stated of it.
        let unstated = decode && !runtime.is_specified();
        facts.vision =
            !unstated && (held_to_no_word || !multimodal::worker_language_model_only(worker));
        facts.demands.references = multimodal::worker_accepts_media_refs(worker);
        facts.demands.host_pipeline = multimodal::pipeline_admits(PipelinePin::Only, worker);
        facts
    };
    workers.iter().map(stated).collect()
}

/// The request `inputs` and `stated` state for `model_id` over `lists`, as
/// the engine reads it. `tried` are the workers at the engines the
/// request's failed attempts were sent to ([`tried_ids`]), and `wire` the
/// wire the request is pinned to, where it is pinned to one.
///
/// - The prompt's text and token ids, and the two seeds of its cache
///   partition. The engine hashes the prompt under them, where a classic
///   policy keys its trees under the partition's marker.
/// - The prompt's entry in the tree or the placement map the gateway lends
///   the engine for it ([`PromptEntry`]): the inputs themselves, which name
///   the classic policy's key, by the prompt's token ids or by its text.
///   The engine asks for it where a decision reads that tree or that map,
///   and of no other request.
/// - The headers, and the body's `rid` as the request states it
///   ([`PlacementInputs::rid`]). The engine derives the request's routing
///   value from the sources its document names, and takes the id's retry
///   and turn suffixes off by its document's own rule. The key classic
///   placement derives of the id ([`PlacementInputs::rid_key`]) is not
///   handed: it lost its suffixes once, and stands only under the sticky
///   override.
/// - The name of the header that holds the gateway's own id of the request
///   ([`request_id::OWN_REQUEST_ID`]): the id the response's `x-request-id`
///   header shows. The gateway restates it on the request under a policy
///   spec that keeps a sample or issues session ids
///   ([`request_id::restate`]), and under no other. The engine reads the
///   id there, off the same headers, where the request states no id of its
///   own: it finds a kept decision by the id. Under a spec that issues
///   session ids the value a call lends its request derives the request's
///   session id of it, under the name stated here (`with_single_request`
///   and `with_pair_request` in the placement). This function reads the
///   header for no request. No route hands the id on by a word of its own,
///   and a request whose route hands no headers holds none.
/// - The route's own rule for a worker (the candidate filter). The engine
///   asks it of the worker it picked, where classic placement narrows the
///   list by it. Under a picker that takes turns it asks a single
///   request's rule of the whole list first, and turns the request among
///   the workers the rule takes.
/// - The retry number, as the count of engines the request tried: the
///   inputs hold no other. It is the retry number where each attempt took
///   an engine of its own, and less where an engine was tried twice. A
///   pair's failed attempt can name two engines, so a pair's caller states
///   the number over this request's.
/// - The most tokens the answer may hold, as the route states the body's
///   limit for the engine alone ([`Stated::max_output_tokens`]). Zero
///   states none: a body with no limit, a route that parsed no body.
/// - The wire the request is pinned to, as the one hard demand it states:
///   the number of the wire's runtime and transport ([`wire_number`]). The
///   engine holds the request to the workers that state the same number
///   ([`stated_facts`]), a pair's request a side at a time, and decides
///   among them. A request pinned to no wire states no demand here.
/// - The caller's tenant, by its key's fingerprint, and its priority band,
///   as the route states them for the engine alone ([`Stated::tenant`],
///   [`Stated::priority`]): each where the spec in force reads it
///   ([`Callers`]), and zero under every other spec, which states none.
/// - The size of the request's body, as the route states it for the engine
///   alone ([`Stated::body_tokens`]): under a spec with a limit of tokens,
///   where the gateway's own limiter charges the route, and zero everywhere
///   else. It rides beside the prompt, which stays what the stages place
///   the request by.
///
/// Neither the inputs nor what a route states hold a media count or a
/// budget, so this function states none. The maker of an encode request
/// adds three things to what it returns: its items, the request's media by
/// count, and the pipeline its references are pinned to, as one more
/// demand (`with_pair_request` in the placement).
#[must_use]
pub(crate) fn place_request<'a>(
    model_id: &'a str,
    lists: WorkerLists<'a>,
    inputs: &'a PlacementInputs<'a>,
    tried: &'a [WorkerId],
    wire: Option<WireConstraint>,
    stated: Stated,
) -> PlaceRequest<'a> {
    let headers: &'a dyn HeaderRead = match inputs.headers {
        Some(headers) => headers,
        None => &(),
    };
    let mut request = PlaceRequest::of(model_id, lists);
    request.prompt.tokens = inputs.tokens;
    request.prompt.text = inputs.text;
    request.prompt.seeds = seeds(inputs.cache_namespace);
    request.prompt.entry = Some(inputs);
    request.headers = headers;
    request.request_id = inputs.rid;
    request.attempt = u8::try_from(inputs.tried.len()).unwrap_or(u8::MAX);
    request.tried = tried;
    request.admits = inputs
        .candidate_filter
        .map(|rule| -> WorkerRule<'a> { rule });
    request.max_output_tokens = stated.max_output_tokens;
    request.body_tokens = stated.body_tokens;
    request.tenant_hash = stated.tenant;
    request.priority = stated.priority;
    request.explain_id_header = Some(request_id::OWN_REQUEST_ID.as_str());
    request.demands.runtime = wire.map_or(0, |wire| wire_number(wire.runtime, wire.connection));
    request
}

/// The two seeds of a request's cache partition, and the plain ones for a
/// request with none: the seed its workers hash the partition's blocks
/// under, and the partition's whole identity.
fn seeds(namespace: Option<CacheNamespace>) -> HashSeeds {
    namespace.map_or(HashSeeds::PLAIN, |namespace| {
        let mut seeds = HashSeeds::PLAIN;
        seeds.event = namespace.event_seed();
        seeds.partition = namespace.partition_seed();
        seeds
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/place_request/callers.rs"]
pub(crate) mod callers;

#[cfg(test)]
mod tests {
    use axum::http::{HeaderMap, HeaderValue};
    use openai_protocol::common::CachePartition;
    use smg_grand_central::engine::{Demands, LentList, ListCell};
    use smg_worker::identity::basic::{ConnectionMode, RuntimeType};

    use super::*;
    use crate::{
        policies::{CacheAwarePolicy, SelectWorkerInfo, TEXT_MARKER_LEN},
        routers::grpc::backend_client::BasicWorkerBuilder,
    };

    const MODEL: &str = "m";

    fn worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new(url).build())
    }

    fn ranked(url: &str, rank: usize) -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new(url).dp_config(rank, 2).build())
    }

    /// Each input a placement function takes reaches the engine under the
    /// field that names it, over the list its caller hands, with the output
    /// limit and the body's size its route states for the engine alone and
    /// the name of the header that holds the gateway's own id of the
    /// request, and the request states nothing else.
    #[test]
    fn a_request_states_what_its_placement_inputs_hold() {
        let tokens = [7_u32, 8, 9];
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", HeaderValue::from_static("conv"));
        let own = HeaderValue::from_static("gnt-own");
        headers.insert(&request_id::OWN_REQUEST_ID, own);
        let partition = CachePartition {
            cache_salt: Some("tenant"),
            extra_key: Some("k"),
            lora_path: None,
        };
        let namespace = CacheNamespace::derive(&partition).expect("a partition");
        let fleet: Arc<[Arc<dyn Worker>]> = Arc::from([worker("http://a:1"), worker("http://b:1")]);
        let cell = ListCell::default();
        let lent = LentList::of(&fleet, &cell);
        let filter = |candidate: &dyn Worker| candidate.url() == "http://b:1";
        let engines = ["http://a:1".to_owned()];
        let mut ids = TriedIds::new();
        tried_ids(&fleet, &engines, &mut ids);
        let inputs = PlacementInputs {
            text: Some("a prompt"),
            tokens: Some(&tokens),
            headers: Some(&headers),
            rid_key: Some("session-7"),
            rid: Some("session-7_t2"),
            cache_namespace: Some(namespace),
            candidate_filter: Some(&filter),
            tried: &engines,
            hold: None,
            asked_again: false,
            missed: None,
        };
        let stated = Stated::of_limit(Some(256)).sized(48);
        let request = place_request(
            MODEL,
            WorkerLists::Single(lent),
            &inputs,
            &ids,
            None,
            stated,
        );

        assert_eq!(request.model, MODEL);
        assert!(
            matches!(
                request.lists,
                WorkerLists::Single(list)
                    if std::ptr::eq(list.workers, &fleet) && std::ptr::eq(list.cell, &cell)
            ),
            "the list its caller handed, with its cell"
        );
        assert_eq!(request.prompt.tokens, Some(&tokens[..]));
        assert_eq!(request.prompt.text, Some("a prompt"));
        let mut seeds = HashSeeds::PLAIN;
        seeds.event = namespace.event_seed();
        seeds.partition = namespace.partition_seed();
        assert_eq!(request.prompt.seeds, seeds);
        assert_eq!(
            request.headers.header("x-smg-routing-key"),
            Some(&b"conv"[..])
        );
        assert_eq!(request.headers.header("x-absent"), None);
        // The id as the request states it, and not the key classic derives.
        assert_eq!(request.request_id, Some("session-7_t2"));
        assert_eq!(request.attempt, 1);
        assert_eq!(request.tried, [worker_id(fleet[0].as_ref())]);
        // The candidate filter is the route's rule: the same function.
        let admits = request.admits.expect("a rule");
        assert!(!admits(fleet[0].as_ref()) && admits(fleet[1].as_ref()));

        // The body's output limit, as the route stated it for the engine,
        // and the body's own size, apart from the prompt of three ids.
        assert_eq!(request.max_output_tokens, 256);
        assert_eq!(request.body_tokens, 48);
        // The gateway's own id of the request, by the name of the header
        // that holds it and by no word: the engine reads the value off the
        // request's headers, and finds none where the route hands no
        // headers or they hold none.
        let own = request_id::OWN_REQUEST_ID.as_str();
        assert_eq!(request.explain_id, None);
        assert_eq!(request.explain_id_header, Some(own));
        assert_eq!(request.headers.header(own), Some(&b"gnt-own"[..]));
        let bare = PlacementInputs {
            headers: None,
            ..inputs
        };
        let request_of_none = place_request(MODEL, WorkerLists::None, &bare, &ids, None, stated);
        assert_eq!(request_of_none.explain_id_header, Some(own));
        assert_eq!(request_of_none.headers.header(own), None);
        let unnamed = HeaderMap::new();
        let unstated = PlacementInputs {
            headers: Some(&unnamed),
            ..inputs
        };
        let request_of_none =
            place_request(MODEL, WorkerLists::None, &unstated, &ids, None, stated);
        assert_eq!(request_of_none.explain_id, None);
        assert_eq!(request_of_none.headers.header(own), None);

        // What neither the inputs nor the route's statement hold is not
        // stated.
        assert!(request.tenant.is_none() && request.priority == 0 && !request.streaming);
        assert_eq!(request.budget_micros, 0);
        assert!(request.demands.is_none() && request.encode.is_none() && !request.decode_again);

        // A prompt of text alone is hashed under its partition's seeds too.
        let worded = PlacementInputs {
            tokens: None,
            ..inputs
        };
        let nothing = Stated::nothing();
        let request = place_request(MODEL, WorkerLists::None, &worded, &ids, None, nothing);
        assert!(request.prompt.tokens.is_none());
        assert_eq!(request.prompt.seeds, seeds);
        assert_eq!(request.max_output_tokens, 0, "a route that states no limit");
        assert_eq!(request.body_tokens, 0, "a route that states no size");

        // A request pinned to a wire states the number of that wire's
        // runtime and transport as its one demand. What else the wire holds
        // of a retained plan is the route's own rule to keep.
        let pinned = WireConstraint {
            runtime: RuntimeType::Vllm,
            connection: ConnectionMode::Grpc,
            requires_media_refs: true,
            pipeline: PipelinePin::Only,
            hints: false,
            detail: false,
        };
        let request = place_request(
            MODEL,
            WorkerLists::None,
            &inputs,
            &ids,
            Some(pinned),
            nothing,
        );
        let mut demanded = Demands::default();
        demanded.runtime = wire_number(RuntimeType::Vllm, ConnectionMode::Grpc);
        assert_eq!(request.demands, demanded);
        assert!(request.admits.is_some() && request.attempt == 1);
    }

    /// One number names one wire. Two workers have one number exactly where
    /// a pinned wire holds them alike ([`WireConstraint::admits`]), over
    /// every runtime and transport, and no number is zero, which states
    /// none. Each pair states the number written here. The gateway states
    /// that number of each worker of a list, in the list's order. A worker
    /// whose registration says nothing else is stated to process no media
    /// by reference, and to take images unless it is a decode that states
    /// no runtime.
    #[test]
    fn one_number_names_one_wire() {
        const RUNTIMES: [RuntimeType; 8] = [
            RuntimeType::Unspecified,
            RuntimeType::Sglang,
            RuntimeType::Vllm,
            RuntimeType::Trtllm,
            RuntimeType::Mlx,
            RuntimeType::TokenSpeed,
            RuntimeType::Generic,
            RuntimeType::External,
        ];
        const CONNECTIONS: [(ConnectionMode, &str); 3] = [
            (ConnectionMode::Http, "http"),
            (ConnectionMode::Grpc, "grpc"),
            (ConnectionMode::Zmq, "zmq"),
        ];
        // Each pair's number: a runtime after a runtime of the list above,
        // over its three transports in theirs.
        const NUMBERS: [u32; 24] = [
            0x001, 0x002, 0x003, 0x101, 0x102, 0x103, 0x201, 0x202, 0x203, 0x301, 0x302, 0x303,
            0x401, 0x402, 0x403, 0x501, 0x502, 0x503, 0x601, 0x602, 0x603, 0x701, 0x702, 0x703,
        ];
        // Every runtime and transport by its name and no rest: one added
        // later does not build until the two lists above name it.
        let listed = |runtime: RuntimeType, connection: ConnectionMode| {
            match runtime {
                RuntimeType::Unspecified
                | RuntimeType::Sglang
                | RuntimeType::Vllm
                | RuntimeType::Trtllm
                | RuntimeType::Mlx
                | RuntimeType::TokenSpeed
                | RuntimeType::Generic
                | RuntimeType::External => {}
            }
            match connection {
                ConnectionMode::Http | ConnectionMode::Grpc | ConnectionMode::Zmq => {}
            }
        };
        let mut wires = Vec::new();
        let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
        for runtime in RUNTIMES {
            for (connection, scheme) in CONNECTIONS {
                listed(runtime, connection);
                let url = format!("{scheme}://w:{}", wires.len());
                let built = BasicWorkerBuilder::new(url)
                    .connection_mode(connection)
                    .runtime_type(runtime)
                    .build();
                wires.push((runtime, connection));
                workers.push(Arc::new(built));
            }
        }
        let facts = stated_facts(&workers);
        assert_eq!(facts.len(), workers.len());
        for (at, (runtime, connection)) in wires.iter().copied().enumerate() {
            let number = wire_number(runtime, connection);
            assert_ne!(number, 0, "{runtime:?} over {connection:?}");
            assert_eq!(number, NUMBERS[at], "{runtime:?} over {connection:?}");
            let mut stated = FixedFacts::default();
            stated.demands.runtime = number;
            stated.vision = true;
            assert_eq!(facts[at], stated, "{runtime:?} over {connection:?}");
            let pinned = Some(WireConstraint {
                runtime,
                connection,
                requires_media_refs: false,
                pipeline: PipelinePin::Any,
                hints: false,
                detail: false,
            });
            for (other, worker) in workers.iter().enumerate() {
                let (theirs, their_connection) = wires[other];
                assert_eq!(
                    WireConstraint::admits(pinned, worker.as_ref()),
                    number == wire_number(theirs, their_connection),
                    "{runtime:?} over {connection:?} beside {theirs:?} over {their_connection:?}"
                );
            }
        }
    }

    /// Beside its wire a worker is stated what an encode request's decision
    /// reads of it, each as the classic encode stage reads it of the
    /// worker's registration. It takes images unless its registration says
    /// that it runs with no vision encoder, and a decode is held to that
    /// word on one runtime alone. A decode that states no runtime is stated
    /// to take none. It processes media by reference where its
    /// registration names a processor, and by the gateway's own pipeline
    /// where it names that one.
    #[test]
    fn a_worker_is_stated_its_vision_and_its_references() {
        use smg_worker::identity::basic::WorkerType;

        use crate::routers::grpc::multimodal::{GATEWAY_PIPELINE_PROCESSOR, MM_PROCESSOR_LABEL};

        let built = |role: WorkerType, runtime: RuntimeType, labels: &[(&str, &str)]| {
            let mut builder = BasicWorkerBuilder::new(format!("grpc://w:{}", labels.len()))
                .worker_type(role)
                .runtime_type(runtime)
                .connection_mode(ConnectionMode::Grpc);
            for (label, value) in labels {
                builder = builder.label(*label, *value);
            }
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            let facts = stated_facts(&[worker])[0];
            (
                facts.vision,
                facts.demands.references,
                facts.demands.host_pipeline,
            )
        };
        let (vllm, other) = (RuntimeType::Vllm, RuntimeType::TokenSpeed);
        let blind = [("supports_vision", "false")];
        for role in [WorkerType::Regular, WorkerType::Encode, WorkerType::Prefill] {
            for runtime in [vllm, other] {
                assert_eq!(built(role, runtime, &[]), (true, false, false));
                assert_eq!(built(role, runtime, &blind), (false, false, false));
            }
        }
        // A decode is held to the word on the one runtime.
        assert_eq!(
            built(WorkerType::Decode, vllm, &blind),
            (false, false, false)
        );
        assert_eq!(
            built(WorkerType::Decode, other, &blind),
            (true, false, false)
        );
        assert_eq!(built(WorkerType::Decode, vllm, &[]), (true, false, false));
        // A decode that states no runtime is stated to take none, whatever
        // its registration says. A prefill that states none keeps its word.
        let unstated = RuntimeType::Unspecified;
        assert_eq!(
            built(WorkerType::Decode, unstated, &[]),
            (false, false, false)
        );
        assert_eq!(
            built(WorkerType::Prefill, unstated, &[]),
            (true, false, false)
        );

        let own = [(MM_PROCESSOR_LABEL, "inprocess")];
        let hosted = [(MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR)];
        assert_eq!(built(WorkerType::Encode, vllm, &own), (true, true, false));
        assert_eq!(built(WorkerType::Encode, vllm, &hosted), (true, true, true));
        // The other runtime processes no reference by a processor of its
        // own.
        assert_eq!(built(WorkerType::Encode, other, &own), (true, false, false));
    }

    /// A request's entry in a lent token tree is the key the classic policy
    /// keys its own tree by ([`CacheNamespace::keyed_tokens`]): the token
    /// ids behind the partition's marker, which fills whole pages of the
    /// tree asked for, and the ids alone for a request in no partition. A
    /// request that holds no token ids names no token entry.
    ///
    /// The classic policy keys its tree by the same function at its own
    /// page (`model_gateway/src/policies/cache_aware.rs`, `keyed_tokens`,
    /// read by `select_worker_with_tokens`).
    ///
    /// A request that holds its prompt as text alone names its entry in a
    /// lent string tree, and it is the key the classic policy's own
    /// function gives the same text (`keyed_text`, read by
    /// `select_worker_with_text`): the text behind the partition's marker,
    /// and the text alone for a request in no partition. Token ids win, and
    /// a request that holds neither names no entry.
    #[test]
    fn a_requests_entry_is_the_classic_policys_key() {
        let tokens: Vec<u32> = (0..40).collect();
        let partition = CachePartition {
            cache_salt: Some("tenant"),
            extra_key: None,
            lora_path: None,
        };
        let namespace = CacheNamespace::derive(&partition).expect("a partition");
        let key_of = |inputs: &PlacementInputs<'_>, page: usize| {
            let nothing = Stated::nothing();
            let request = place_request(MODEL, WorkerLists::None, inputs, &[], None, nothing);
            let entry = request.prompt.entry.expect("a request states its entry");
            let key = entry.token_key(page)?;
            Some((key.tokens.into_owned(), key.marker))
        };

        let partitioned = PlacementInputs {
            tokens: Some(&tokens),
            cache_namespace: Some(namespace),
            ..PlacementInputs::default()
        };
        for page in [1, 16, 64] {
            let marker = CacheNamespace::token_marker_len(page);
            assert_eq!(marker % page, 0, "the marker fills whole pages");
            let keyed = namespace.prefixed_tokens(&tokens, page);
            assert_eq!(key_of(&partitioned, page), Some((keyed, marker)));
        }

        let plain = PlacementInputs {
            tokens: Some(&tokens),
            ..PlacementInputs::default()
        };
        assert_eq!(key_of(&plain, 16), Some((tokens.clone(), 0)));

        let worded = PlacementInputs {
            text: Some("a prompt"),
            cache_namespace: Some(namespace),
            ..PlacementInputs::default()
        };
        assert_eq!(key_of(&worded, 16), None);

        let text_of = |inputs: &PlacementInputs<'_>| {
            let nothing = Stated::nothing();
            let request = place_request(MODEL, WorkerLists::None, inputs, &[], None, nothing);
            let entry = request.prompt.entry.expect("a request states its entry");
            let key = entry.text_key()?;
            Some((key.text.into_owned(), key.marker))
        };
        // The classic policy's own key for the same text and partition.
        let classic = |cache_namespace: Option<CacheNamespace>, text: &str| {
            let info = SelectWorkerInfo {
                request_text: Some(text),
                cache_namespace,
                ..SelectWorkerInfo::default()
            };
            let (key, marker) = CacheAwarePolicy::keyed_text(&info, text);
            Some((key.into_owned(), marker))
        };
        let keyed = namespace.prefixed_text("a prompt");
        assert_eq!(text_of(&worded), Some((keyed, TEXT_MARKER_LEN)));
        assert_eq!(text_of(&worded), classic(Some(namespace), "a prompt"));
        // A text of several bytes a char, and one that forges a marker.
        for text in ["a prompt", "un prompt d'été", "\u{1}0123\u{1}forged"] {
            let plain = PlacementInputs {
                text: Some(text),
                ..PlacementInputs::default()
            };
            assert_eq!(text_of(&plain), classic(None, text), "{text:?}");
            let partitioned = PlacementInputs {
                cache_namespace: Some(namespace),
                ..plain
            };
            let same = classic(Some(namespace), text);
            assert_eq!(text_of(&partitioned), same, "{text:?}");
        }
        assert_eq!(text_of(&plain), None, "token ids win");
        assert_eq!(text_of(&partitioned), None, "token ids win");
        let both = PlacementInputs {
            text: Some("a prompt"),
            ..plain
        };
        assert_eq!(
            text_of(&both),
            None,
            "token ids win over a text beside them"
        );
        assert_eq!(text_of(&PlacementInputs::default()), None, "no prompt");
    }

    /// A first attempt that hands nothing states its model alone, as the
    /// engine's own first attempt does: no key classic derived stands in
    /// for an id the request does not state.
    #[test]
    fn a_request_with_no_input_states_its_model_alone() {
        let (first, nothing) = (PlacementInputs::default(), Stated::nothing());
        let request = place_request(MODEL, WorkerLists::None, &first, &[], None, nothing);
        assert_eq!(request.model, MODEL);
        assert!(matches!(request.lists, WorkerLists::None));
        assert!(request.prompt.tokens.is_none() && request.prompt.text.is_none());
        assert_eq!(request.prompt.seeds, HashSeeds::PLAIN);
        assert_eq!(request.headers.header("x-smg-routing-key"), None);
        assert!(request.request_id.is_none() && request.admits.is_none());
        assert!(request.attempt == 0 && request.tried.is_empty());
        assert!(request.demands.is_none(), "pinned to no wire, no demand");

        let keyed = PlacementInputs {
            rid_key: Some("session-7"),
            ..PlacementInputs::default()
        };
        let request = place_request(MODEL, WorkerLists::None, &keyed, &[], None, nothing);
        assert!(request.request_id.is_none());
    }

    /// The retry number is the count of engines tried, and the most the
    /// engine's counter holds behind it.
    #[test]
    fn the_retry_number_counts_the_engines_tried() {
        let engines: Vec<String> = (0..256).map(|at| format!("http://e{at}:1")).collect();
        let attempt = |tried: &[String]| {
            let inputs = PlacementInputs {
                tried,
                ..PlacementInputs::default()
            };
            place_request(
                MODEL,
                WorkerLists::None,
                &inputs,
                &[],
                None,
                Stated::nothing(),
            )
            .attempt
        };
        assert_eq!(attempt(&engines[..3]), 3);
        assert_eq!(attempt(&engines[..255]), 255);
        assert_eq!(attempt(&engines), 255, "no engine past the counter's last");
    }

    /// A tried engine names every worker at its base URL, by the id the
    /// engine knows each by. An engine outside the list names nobody,
    /// wherever it stands among the tried, and the buffer is written anew
    /// at each call.
    #[test]
    fn a_tried_engine_names_the_workers_at_its_base_url() {
        let fleet = [
            worker("http://a:1"),
            ranked("http://b:1", 0),
            ranked("http://b:1", 1),
            worker("http://c:1"),
        ];
        let id = |at: usize| worker_id(fleet[at].as_ref());
        let mut ids = TriedIds::new();

        tried_ids(&fleet, &["http://b:1".to_owned()], &mut ids);
        assert_eq!(ids, [id(1), id(2)], "both ranks of the tried engine");
        assert_ne!(id(1), id(2));

        let two = ["http://c:1".to_owned(), "http://gone:1".to_owned()];
        tried_ids(&fleet, &two, &mut ids);
        assert_eq!(ids, [id(3)]);

        let behind = ["http://gone:1".to_owned(), "http://a:1".to_owned()];
        tried_ids(&fleet, &behind, &mut ids);
        assert_eq!(ids, [id(0)], "an engine named behind one that left");

        tried_ids(&fleet, &[], &mut ids);
        assert!(ids.is_empty());
    }

    /// The profile a request names is the bytes of its header, whole, under
    /// a spec that lets a request name its profile: no letter is turned,
    /// nothing is cut off it, and a byte that is no text stays. The longest
    /// name the engine's contract takes is handed as it is, and a longer
    /// one as the one byte no name holds. A request that states no such
    /// header, or hands no headers, names nothing. Under a spec that says
    /// no such word the header is not read. No worker is sent the header.
    #[test]
    fn a_requests_profile_is_its_headers_bytes_under_a_spec_that_takes_names() {
        use smg_grand_central::document::PolicySpec;

        use crate::{config::RouterConfig, routers::common::header_utils};

        let engine = |word: &str| {
            let text = format!(
                r#"{{"apiVersion":"smg.policy/v1",
                    "profiles":{{"first":{{"filter":["healthy"],"pick":"passthrough"}}}},
                    "bindings":[{{"match":{{"model":"*"}},"profile":"first"{word}}}]}}"#
            );
            let document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
            let settings = RouterConfig::default();
            let spec = settings.hosted_policy(&document, &settings.stage_table(None));
            InProcess::new(spec.expect("the gateway's check takes the spec"))
        };
        let (naming, locked) = (engine(r#","override":"allowed""#), engine(""));
        assert!(naming.takes_profile_names() && !locked.takes_profile_names());
        let stating = |value: &[u8]| {
            let mut headers = HeaderMap::new();
            let value = HeaderValue::from_bytes(value).expect("a header's value");
            headers.insert(&PROFILE_HEADER, value);
            headers
        };
        let read =
            |engine: &InProcess, headers: &HeaderMap| named_profile(engine, Some(headers)).to_vec();
        assert_eq!(read(&naming, &stating(b"turns")), b"turns");
        assert_eq!(read(&naming, &stating(b"Turns \xfe.")), b"Turns \xfe.");
        assert_eq!(read(&naming, &stating(&[b'n'; 256])), [b'n'; 256]);
        assert_eq!(read(&naming, &stating(&[b'n'; 257])), [0xff]);
        assert!(read(&naming, &HeaderMap::new()).is_empty());
        assert!(named_profile(&naming, None).is_empty());
        assert!(read(&locked, &stating(b"turns")).is_empty(), "not read");
        let name = PROFILE_HEADER.as_str();
        assert_eq!(name, "x-smg-policy-profile");
        assert!(!header_utils::should_forward_request_header(name));
    }
}
