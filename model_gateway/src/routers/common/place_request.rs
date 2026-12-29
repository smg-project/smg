//! `stated_facts` and `place_request` must use the same nonzero `wire_number` for each runtime and
//! transport; zero means no pin.

use std::{
    borrow::Cow,
    collections::HashSet,
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc,
    },
};

use axum::http::{HeaderMap, HeaderName};
use parking_lot::RwLock;
pub(crate) use smg_grand_central::engine::wire_number;
use smg_grand_central::{
    document::AppliedSpec,
    engine::{
        fingerprint, worker_id, FixedFacts, HashSeeds, HeaderRead, InProcess, PlaceRequest,
        PromptEntry, TextKey, TokenKey, WorkerId, WorkerLists, WorkerRule,
    },
};
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    registry::{url_fingerprint, RoutingPool, RoutingSnapshot},
};
use tracing::warn;

use super::placement::{PipelinePin, PlacementInputs, Stated, WireConstraint};
use crate::{
    config::RouterConfig,
    middleware::{auth::AuthConfig, request_id, scheduler::policy::ServingTenants},
    policies::{keyed_prefill_tokens, CacheNamespace, PolicyRegistry},
    routers::grpc::multimodal,
    tenant::RouteRequestMeta,
};

#[derive(Default)]
pub(crate) struct Callers {
    asked: AtomicU8,
    tenants: ServingTenants,
    serving_keys: RwLock<Option<AuthConfig>>,
}

impl Callers {
    const TENANTS: u8 = 1;
    const SIZES: u8 = 4;
    const OUTPUT_LIMIT: u8 = 8;

    pub(crate) fn from_config(config: &RouterConfig) -> Self {
        Self {
            tenants: ServingTenants::from_config(config),
            ..Self::default()
        }
    }

    pub(crate) fn read_spec(&self, spec: &AppliedSpec) {
        if self.set_flags(spec) {
            self.warn_of_queue_out_of_reach(spec);
        }
    }

    /// Store both flags together and report whether the spec reads priority.
    pub(crate) fn set_flags(&self, spec: &AppliedSpec) -> bool {
        let (word, bands) = Self::word_of(spec);
        self.asked.store(word, Ordering::Release);
        bands
    }

    /// Call before applying a spec; after success, call `read_spec` with the new spec alone.
    pub(crate) fn read_spec_too(&self, spec: &AppliedSpec) {
        let (word, _) = Self::word_of(spec);
        self.asked.fetch_or(word, Ordering::AcqRel);
    }

    fn word_of(spec: &AppliedSpec) -> (u8, bool) {
        let (tenants, bands) = spec.engine().asks_of_callers();
        let tenants = if tenants { Self::TENANTS } else { 0 };
        let sizes = if spec.limits_tokens() { Self::SIZES } else { 0 };
        let output = u8::from(spec.reads_output_limit()) * Self::OUTPUT_LIMIT;
        (tenants | sizes | output, bands)
    }

    fn warn_of_queue_out_of_reach(&self, spec: &AppliedSpec) {
        let in_force = self
            .serving_keys
            .read()
            .as_ref()
            .map(|keys| self.tenants.served_by(keys));
        let tenants = in_force.as_ref().unwrap_or(&self.tenants);
        let (unlisted, keys) = tenants.candidates(None);
        let (band, cut) = spec
            .engine()
            .queues_out_of_reach(unlisted, keys, |key| tenants.band_for(None, key));
        let cut: Vec<&str> = cut.collect();
        if cut.is_empty() {
            return;
        }
        let cut = cut.join("`, `");
        warn!(
            "Grand Central: with the serving identities in force, the admissions `{cut}` \
             each have a priority queue that no new request reaches under this spec. \
             No caller can reach a band above {band}. Check `view.priority` and the tenant's \
             `priority` and `max_priority`, or lower the priority of the queue that takes band {band}."
        );
    }

    pub(crate) fn follow_serving_keys(&self, keys: AuthConfig) {
        *self.serving_keys.write() = Some(keys);
    }

    #[inline]
    pub(crate) fn states(&self, stated: Stated, caller: Option<&RouteRequestMeta>) -> Stated {
        self.states_by(stated, || caller)
    }

    #[inline]
    pub(crate) fn states_by<'m>(
        &self,
        stated: Stated,
        caller: impl FnOnce() -> Option<&'m RouteRequestMeta>,
    ) -> Stated {
        match self.asked.load(Ordering::Relaxed) {
            0 => stated,
            asked => Self::read(stated, asked, caller()),
        }
    }

    #[inline]
    pub(crate) fn states_sized(
        &self,
        stated: Stated,
        caller: Option<&RouteRequestMeta>,
        tokens: impl FnOnce() -> u32,
    ) -> Stated {
        match self.asked.load(Ordering::Relaxed) {
            0 => stated,
            asked if asked & Self::SIZES == 0 => Self::read(stated, asked, caller),
            asked => Self::read(stated.sized(tokens()), asked, caller),
        }
    }

    /// Under a token limit, return `None`. The route must hand the request back to read
    /// the body because a header must never set the size charged to the tenant.
    #[inline]
    pub(crate) fn states_unread<'m>(
        &self,
        stated: Stated,
        caller: impl FnOnce() -> Option<&'m RouteRequestMeta>,
    ) -> Option<Stated> {
        match self.asked.load(Ordering::Relaxed) {
            0 => Some(stated),
            asked if asked & (Self::SIZES | Self::OUTPUT_LIMIT) != 0 => None,
            asked => Some(Self::read(stated, asked, caller())),
        }
    }

    #[inline]
    pub(crate) fn limits_tokens(&self) -> bool {
        self.asked.load(Ordering::Relaxed) & Self::SIZES != 0
    }

    #[cold]
    #[inline(never)]
    fn read(stated: Stated, asked: u8, caller: Option<&RouteRequestMeta>) -> Stated {
        let Some(key) = caller.map(RouteRequestMeta::tenant_key) else {
            return stated;
        };
        let tenant = if asked & Self::TENANTS != 0 {
            fingerprint(key.as_str().as_bytes())
        } else {
            0
        };
        stated.of_caller(tenant, 0)
    }
}

pub(crate) fn stating<'a>(
    policies: &'a PolicyRegistry,
    caller: Option<&'a RouteRequestMeta>,
    stated: impl FnOnce() -> Stated + 'a,
) -> impl FnOnce() -> Stated + 'a {
    move || policies.callers().states(stated(), caller)
}

/// `should_forward_request_header` excludes this header from requests to workers.
pub(crate) static PROFILE_HEADER: HeaderName = HeaderName::from_static("x-smg-policy-profile");

/// Longer values than 256 bytes become `0xff`, which names no profile.
#[inline]
#[must_use]
pub(crate) fn named_profile<'a>(engine: &InProcess, headers: Option<&'a HeaderMap>) -> &'a [u8] {
    let read = headers.map(|headers| engine.named_profile(headers, &PROFILE_HEADER));
    read.unwrap_or_default()
}

pub(crate) type TriedIds = Vec<WorkerId>;

/// `snapshot` is the generation the placement's lists are of: an engine those lists still hold is
/// found though it left since.
pub(crate) fn tried_ids(
    snapshot: &RoutingSnapshot,
    pool: RoutingPool,
    tried: &[String],
    ids: &mut TriedIds,
) {
    ids.clear();
    if tried.len() <= 8 {
        for (at, engine) in tried.iter().enumerate() {
            if tried[..at].contains(engine) {
                continue;
            }
            let ranks = snapshot.ranks_at(pool, engine).iter();
            ids.extend(ranks.map(|worker| worker_id(worker.as_ref())));
        }
        return;
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(tried.len());
    for engine in tried {
        if seen.insert(engine.as_str()) {
            let ranks = snapshot.ranks_at(pool, engine).iter();
            ids.extend(ranks.map(|worker| worker_id(worker.as_ref())));
        }
    }
}

/// Append exact worker `url` IDs from `pool` via the prebuilt fingerprint index (O(1) per URL).
pub(crate) fn extend_tried_urls(
    snapshot: &RoutingSnapshot,
    pool: RoutingPool,
    tried_urls: &[String],
    ids: &mut TriedIds,
) {
    if tried_urls.is_empty() {
        return;
    }
    let Some(index) = snapshot.pool_member_index(pool) else {
        return;
    };
    let workers = snapshot.pool(pool);
    let mut seen_urls: Option<HashSet<&str>> =
        (tried_urls.len() > 8).then(|| HashSet::with_capacity(tried_urls.len()));
    let mut seen_ids: Option<HashSet<WorkerId>> =
        (tried_urls.len() > 8 || ids.len() > 8).then(|| ids.iter().copied().collect());
    for (at, url) in tried_urls.iter().enumerate() {
        let duplicate = match seen_urls.as_mut() {
            Some(seen) => !seen.insert(url.as_str()),
            None => tried_urls[..at].contains(url),
        };
        if duplicate {
            continue;
        }
        if let Some(worker) = index.worker_by_url_fingerprint(workers, url_fingerprint(url)) {
            if worker.url() == url {
                let id = worker_id(worker.as_ref());
                let fresh = match seen_ids.as_mut() {
                    Some(seen) => seen.insert(id),
                    None => !ids.contains(&id),
                };
                if fresh {
                    ids.push(id);
                }
            }
        }
    }
}

/// Keys must match classic selection under the same `CacheNamespace`; token IDs take precedence
/// over text.
impl PromptEntry for PlacementInputs<'_> {
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let (tokens, marker) =
            CacheNamespace::keyed_tokens(self.cache_namespace, self.tokens?, page);
        Some(TokenKey::of(tokens, marker))
    }

    fn prefill_token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let prefix = self.prefill_image_prefix?;
        let (tokens, marker) =
            keyed_prefill_tokens(self.cache_namespace, self.tokens?, prefix, page)?;
        Some(TokenKey::of(Cow::Owned(tokens), marker))
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        if self.tokens.is_some() {
            return None;
        }
        let (text, marker) = CacheNamespace::keyed_text(self.cache_namespace, self.text?);
        Some(TextKey::of(text, marker))
    }
}

/// Classic encode excludes decodes with no runtime from pairs serving items, so mark them as
/// lacking vision.
#[must_use]
pub(crate) fn stated_facts(workers: &[Arc<dyn Worker>]) -> Box<[FixedFacts]> {
    let stated = |worker: &Arc<dyn Worker>| {
        let worker = worker.as_ref();
        let runtime = worker.metadata().spec.runtime_type;
        let mut facts = FixedFacts::default();
        facts.demands.runtime = wire_number(runtime, *worker.connection_mode());
        let decode = *worker.worker_type() == WorkerType::Decode;
        let held_to_no_word = decode && !runtime.decode_held_to_vision();
        let unstated = decode && !runtime.is_specified();
        facts.vision =
            !unstated && (held_to_no_word || !multimodal::worker_language_model_only(worker));
        facts.demands.references = multimodal::worker_accepts_media_refs(worker);
        facts.demands.host_pipeline = multimodal::pipeline_admits(PipelinePin::Only, worker);
        facts
    };
    workers.iter().map(stated).collect()
}

/// The classic sticky `rid_key` lacks retry and turn suffixes and must never substitute for a
/// missing `rid`.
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
    request.attempt = u8::try_from(
        inputs
            .tried
            .len()
            .saturating_add(inputs.tried_urls.len())
            .saturating_add(inputs.tried_ids.len())
            .saturating_add(inputs.tried_engines.len()),
    )
    .unwrap_or(u8::MAX);
    request.asked_again = inputs.asked_again;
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

/// The event seed must match worker block hashing.
pub(crate) fn seeds(namespace: Option<CacheNamespace>) -> HashSeeds {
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
#[path = "../../../tests/unit/routers/common/place_request/refusal_statuses.rs"]
mod refusal_statuses;

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use axum::http::{HeaderMap, HeaderValue};
    use openai_protocol::common::CachePartition;
    use smg_grand_central::engine::{Demands, LentList, ListCell};
    use smg_worker::{
        identity::basic::{ConnectionMode, RuntimeType},
        registry::Generation,
    };

    use super::*;
    use crate::{
        policies::{CacheAwarePolicy, SelectWorkerInfo, TEXT_MARKER_LEN},
        routers::{
            common::snapshot::test_support::counted, grpc::backend_client::BasicWorkerBuilder,
        },
    };

    const MODEL: &str = "m";

    fn worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new(url).build())
    }

    fn ranked(url: &str, rank: usize) -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new(url).dp_config(rank, 2).build())
    }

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
        let snapshot = RoutingSnapshot::of(Arc::clone(&fleet));
        tried_ids(&snapshot, RoutingPool::HttpRegular, &engines, &mut ids);
        let inputs = PlacementInputs {
            text: Some("a prompt"),
            tokens: Some(&tokens),
            headers: Some(&headers),
            rid_key: Some("session-7"),
            rid: Some("session-7_t2"),
            cache_namespace: Some(namespace),
            prefill_image_prefix: None,
            candidate_filter: Some(&filter),
            tried: &engines,
            tried_urls: &[],
            tried_ids: &[],
            tried_engines: &[],
            hold: None,
            asked_again: false,
            missed: None,
            paid_admission: None,
            paid_admission_kept: None,
            one_decode_room: false,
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
        assert_eq!(request.request_id, Some("session-7_t2"));
        assert_eq!(request.attempt, 1);
        assert!(!request.asked_again);
        assert_eq!(request.tried, [worker_id(fleet[0].as_ref())]);

        let again_inputs = PlacementInputs {
            asked_again: true,
            tried: &[],
            ..inputs
        };
        let again_req = place_request(
            MODEL,
            WorkerLists::Single(lent),
            &again_inputs,
            &[],
            None,
            stated,
        );
        assert_eq!(again_req.attempt, 0);
        assert!(again_req.asked_again);
        let admits = request.admits.expect("a rule");
        assert!(!admits(fleet[0].as_ref()) && admits(fleet[1].as_ref()));

        assert_eq!(request.max_output_tokens, 256);
        assert_eq!(request.body_tokens, 48);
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

        assert!(request.tenant.is_none() && request.priority == 0 && !request.streaming);
        assert_eq!(request.budget_micros, 0);
        assert!(request.demands.is_none() && request.encode.is_none() && !request.decode_again);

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
        // In `RUNTIMES` order, with `CONNECTIONS` varying fastest.
        const NUMBERS: [u32; 24] = [
            0x001, 0x002, 0x003, 0x101, 0x102, 0x103, 0x201, 0x202, 0x203, 0x301, 0x302, 0x303,
            0x401, 0x402, 0x403, 0x501, 0x502, 0x503, 0x601, 0x602, 0x603, 0x701, 0x702, 0x703,
        ];
        // Keep these matches exhaustive so new variants prompt updates to the tables.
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
        assert_eq!(
            built(WorkerType::Decode, vllm, &blind),
            (false, false, false)
        );
        assert_eq!(
            built(WorkerType::Decode, other, &blind),
            (true, false, false)
        );
        assert_eq!(built(WorkerType::Decode, vllm, &[]), (true, false, false));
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
        assert_eq!(built(WorkerType::Encode, other, &own), (true, false, false));
    }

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
        let plain_request = place_request(
            MODEL,
            WorkerLists::None,
            &plain,
            &[],
            None,
            Stated::nothing(),
        );
        let plain_entry = plain_request.prompt.entry.expect("entry");
        let borrowed = plain_entry.token_key(16).expect("token key");
        assert!(
            matches!(borrowed.tokens, Cow::Borrowed(_)),
            "text-only token key must borrow with zero allocation"
        );
        assert!(std::ptr::eq(borrowed.tokens.as_ptr(), tokens.as_ptr()));
        assert!(
            plain_entry.prefill_token_key(16).is_none(),
            "text-only prompt must produce no prefill image override"
        );

        let marker = [1 << 30, (1 << 30) + 1, (1 << 30) + 2, (1 << 30) + 3];
        let image_prefix: crate::policies::PrefillImagePrefix = vec![(4, marker)].into();
        let with_image = PlacementInputs {
            tokens: Some(&tokens),
            prefill_image_prefix: Some(&image_prefix),
            ..PlacementInputs::default()
        };
        let image_req = place_request(
            MODEL,
            WorkerLists::None,
            &with_image,
            &[],
            None,
            Stated::nothing(),
        );
        let image_entry = image_req.prompt.entry.expect("entry");
        let decode_key = image_entry.token_key(16).expect("decode key");
        assert!(matches!(decode_key.tokens, Cow::Borrowed(_)));
        assert_eq!(decode_key.tokens.as_ref(), tokens.as_slice());
        for page in [1, 16, 64] {
            let prefill_key = image_entry.prefill_token_key(page).expect("prefill key");
            assert_eq!(prefill_key.marker, 0);
            let mut expected = tokens.clone();
            expected[4..8].copy_from_slice(&marker);
            assert_eq!(prefill_key.tokens.as_ref(), expected.as_slice());

            let namespaced = PlacementInputs {
                cache_namespace: Some(namespace),
                ..with_image
            };
            let ns_req = place_request(
                MODEL,
                WorkerLists::None,
                &namespaced,
                &[],
                None,
                Stated::nothing(),
            );
            let ns_key = ns_req
                .prompt
                .entry
                .expect("entry")
                .prefill_token_key(page)
                .expect("namespaced prefill key");
            let ns_marker = CacheNamespace::token_marker_len(page);
            assert_eq!(ns_key.marker, ns_marker);
            assert_eq!(
                ns_key.tokens.as_ref(),
                namespace.prefixed_tokens(&expected, page).as_slice()
            );
        }

        let oob: crate::policies::PrefillImagePrefix = vec![(tokens.len() - 2, marker)].into();
        let oob_inputs = PlacementInputs {
            tokens: Some(&tokens),
            prefill_image_prefix: Some(&oob),
            ..PlacementInputs::default()
        };
        assert!(place_request(
            MODEL,
            WorkerLists::None,
            &oob_inputs,
            &[],
            None,
            Stated::nothing()
        )
        .prompt
        .entry
        .expect("entry")
        .prefill_token_key(16)
        .is_none());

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

    #[test]
    fn a_tried_engine_names_the_workers_at_its_base_url() {
        let fleet = [
            worker("http://a:1"),
            ranked("http://b:1", 0),
            ranked("http://b:1", 1),
            worker("http://c:1"),
        ];
        let id = |at: usize| worker_id(fleet[at].as_ref());
        let snapshot = RoutingSnapshot::of(Arc::from(fleet.clone()));
        let tried_ids = |tried: &[String], ids: &mut TriedIds| {
            tried_ids(&snapshot, RoutingPool::HttpRegular, tried, ids);
        };
        let mut ids = TriedIds::new();

        tried_ids(&["http://b:1".to_owned()], &mut ids);
        assert_eq!(ids, [id(1), id(2)], "both ranks of the tried engine");
        assert_ne!(id(1), id(2));

        let two = ["http://c:1".to_owned(), "http://gone:1".to_owned()];
        tried_ids(&two, &mut ids);
        assert_eq!(ids, [id(3)]);

        let behind = ["http://gone:1".to_owned(), "http://a:1".to_owned()];
        tried_ids(&behind, &mut ids);
        assert_eq!(ids, [id(0)], "an engine named behind one that left");

        tried_ids(&[], &mut ids);
        assert!(ids.is_empty());
    }

    #[test]
    fn a_retry_finds_its_tried_workers_without_walking_the_list() {
        let reads = Arc::new(AtomicUsize::new(0));
        let mut members: Vec<_> = (0..64)
            .map(|at| {
                let unrelated = BasicWorkerBuilder::new(format!("http://w{at}:1")).build();
                counted(unrelated, Arc::clone(&reads))
            })
            .collect();
        members.push(ranked("http://b:1", 0));
        members.push(ranked("http://b:1", 1));
        let snapshot = RoutingSnapshot::of(Arc::from(members));
        reads.store(0, Ordering::Relaxed);
        let ranks = snapshot.ranks_at(RoutingPool::HttpRegular, "http://b:1");
        let id = |at: usize| worker_id(ranks[at].as_ref());
        let mut ids = TriedIds::new();

        let tried = ["http://b:1".to_owned()];
        tried_ids(&snapshot, RoutingPool::HttpRegular, &tried, &mut ids);
        assert_eq!(ids, [id(0), id(1)], "both ranks of the tried engine");
        let twice = ["http://b:1".to_owned(), "http://b:1".to_owned()];
        tried_ids(&snapshot, RoutingPool::HttpRegular, &twice, &mut ids);
        assert_eq!(ids, [id(0), id(1)], "an engine tried twice, once");
        tried_ids(&snapshot, RoutingPool::HttpDecode, &tried, &mut ids);
        assert!(ids.is_empty(), "an engine outside the pool names nobody");
        let gone = ["http://gone:1".to_owned()];
        tried_ids(&snapshot, RoutingPool::HttpRegular, &gone, &mut ids);
        assert!(ids.is_empty());
        let mut many: Vec<String> = (0..10).map(|i| format!("http://gone-{i}:1")).collect();
        many.push("http://b:1".to_owned());
        many.push("http://b:1".to_owned());
        tried_ids(&snapshot, RoutingPool::HttpRegular, &many, &mut ids);
        assert_eq!(ids, [id(0), id(1)], "hash path deduplicates > 8 entries");
        let many_urls: Vec<String> = (0..10)
            .map(|i| format!("http://gone-{i}:1"))
            .chain(std::iter::repeat_n(ranks[0].url().to_owned(), 2))
            .collect();
        ids.clear();
        extend_tried_urls(&snapshot, RoutingPool::HttpRegular, &many_urls, &mut ids);
        assert_eq!(ids, [id(0)], "url hash path deduplicates > 8 entries");
        assert_eq!(reads.load(Ordering::Relaxed), 0, "unrelated workers read");
    }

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
