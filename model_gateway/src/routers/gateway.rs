//! The gateway: one router-shaped front that owns the family routers and
//! hands each request to the one whose workers serve the model.
//!
//! In single-router mode every request goes to the one router the config
//! built. In IGW mode the choice is made per request from the model's
//! routing snapshot: an external worker sends the request to the provider
//! router that takes it; otherwise the family routers are weighted by the
//! size of the pools they would select from, so traffic can migrate between
//! HTTP and gRPC and between regular and disaggregated fleets gradually.

use std::{
    collections::HashMap,
    future::Future,
    sync::{Arc, Mutex, PoisonError},
};

use arc_swap::{ArcSwap, ArcSwapOption};
use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, HeaderValue},
    response::Response,
};
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    completion::CompletionRequest,
    decisions::DecisionsRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    interactions::InteractionsRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest},
    realtime_session::{
        RealtimeClientSecretCreateRequest, RealtimeSessionCreateRequest,
        RealtimeTranscriptionSessionCreateRequest,
    },
    rerank::RerankRequest,
    responses::ResponsesRequest,
    systemone::SystemOneRequest,
    transcription::{AudioFile, TranscriptionRequest},
    worker::ProviderType,
    UNKNOWN_MODEL_ID,
};
use smg_data_connector::MemoryConfig;
use smg_external_router::spec_for_provider;
use smg_grand_central::engine::{LentList, Phase};
use smg_worker::identity::basic::ConnectionMode;
use tracing::{debug, info, warn};

use crate::{
    app_context::AppContext,
    config::RoutingMode,
    middleware::TenantRequestMeta,
    policies::PolicyRegistry,
    routers::{
        common::{
            body_policy::REASON_MODEL_SELECTION,
            header_utils::ROUTING_KEY_HINT_MAX_BYTES,
            lora,
            pair_index::PdWire,
            placement,
            snapshot::{ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        error as route_error,
        factory::{router_ids, RouterId},
        grpc::regular::stages::decisions::supports_worker as supports_decisions_worker,
        inference_pool::{
            backend_tls_unsupported, pool_route_unsupported, pool_unavailable, scope_of_extensions,
            scope_of_meta, InferencePoolScope,
        },
        message_threads::{MessageThreads, ThreadTurn},
        BodyPolicy, RouterFactory, RouterTrait,
    },
    server::ServerConfig,
    tenant::storage_tenant,
};

/// A router family the weighted selection chooses among: its router and the
/// pools whose workers give it weight. A disaggregated family needs every
/// one of its pools before it takes any weight; the weight is then the pools'
/// worker counts summed, so operators migrate traffic between HTTP and gRPC
/// and between regular and disaggregated workers by moving workers. The
/// gRPC PD family stands aside while the EPD family has weight: a fleet with
/// encode workers is served as EPD.
struct RouterFamily {
    router: RouterId,
    pools: &'static [RoutingPool],
    /// A family whose weight takes this one's place.
    shadowed_by: Option<RouterId>,
}

/// The families in the order the weighted pick walks them. A family's shadow
/// is judged on the shadowing family's own pools and router, not on the order
/// of this table.
const ROUTER_FAMILIES: [RouterFamily; 5] = [
    RouterFamily {
        router: router_ids::GRPC_EPD,
        pools: &[
            RoutingPool::GrpcEncode,
            RoutingPool::GrpcPrefill,
            RoutingPool::GrpcDecode,
        ],
        shadowed_by: None,
    },
    RouterFamily {
        router: router_ids::GRPC_PD,
        pools: &[RoutingPool::GrpcPrefill, RoutingPool::GrpcDecode],
        shadowed_by: Some(router_ids::GRPC_EPD),
    },
    RouterFamily {
        router: router_ids::HTTP_PD,
        pools: &[RoutingPool::HttpPrefill, RoutingPool::HttpDecode],
        shadowed_by: None,
    },
    RouterFamily {
        router: router_ids::GRPC_REGULAR,
        pools: &[RoutingPool::GrpcPipelineRegular],
        shadowed_by: None,
    },
    RouterFamily {
        router: router_ids::HTTP_REGULAR,
        pools: &[RoutingPool::HttpRegular],
        shadowed_by: None,
    },
];

const HTTP_REGULAR_FAMILY: usize = 4;

/// The default router, resolved when it is set or mounted and read per
/// request as it is: a single-router gateway reached its one router through
/// a hash of the id and a probe of the map on every request (about 0.5 % of
/// a chat request's user instructions on the mock bed). `router` is `None`
/// while the id names a router that is not mounted, which the lookup read as
/// no router before.
struct DefaultRouter {
    id: RouterId,
    router: Option<Arc<dyn RouterTrait>>,
}

pub struct Gateway {
    worker_registry: Arc<WorkerRegistry>,
    /// Copy-on-write: routers are registered at startup and only read per
    /// request, so a wait-free `load()` replaces a `DashMap` shard lock (and a
    /// `RwLock` for the default) that every request would contend on.
    routers: ArcSwap<HashMap<RouterId, Arc<dyn RouterTrait>>>,
    /// The mounted router of every family in [`ROUTER_FAMILIES`] order, read
    /// by the weighted pick per request: the pick and the weights hashed every
    /// family's id against the map, twice, on every request (a dozen SipHash
    /// runs for five families); the array is resolved once, at the mount.
    family_routers: ArcSwap<[Option<Arc<dyn RouterTrait>>; ROUTER_FAMILIES.len()]>,
    default_router: ArcSwapOption<DefaultRouter>,
    /// The mount path's lock: `register_router` and `set_default_router`
    /// each read one swapped value and store another (the map, then the
    /// default), and two of them interleaving could leave the default
    /// without a router that is mounted; serialized, a mount and a default
    /// named for it converge in either order. Requests never take it.
    mounts: Mutex<()>,
    enable_igw: bool,
    /// The message threads of the Messages route: resolved before the
    /// family routers see a request, stored after one answers.
    threads: MessageThreads,
    /// The policies' reading of the routing key, for a thread turn's lineage
    /// key; `None` where a gateway is built without them (tests).
    policies: Option<Arc<PolicyRegistry>>,
}

/// The answer when no router serves a request: the JSON error object, a 404
/// under `no_router`, as the endpoint-specific misses answer.
fn no_router() -> Response {
    route_error::not_found("no_router", "No router available for this request")
}

impl Gateway {
    pub fn new(worker_registry: Arc<WorkerRegistry>) -> Self {
        Self {
            worker_registry,
            routers: ArcSwap::from_pointee(HashMap::new()),
            family_routers: ArcSwap::from_pointee(std::array::from_fn(|_| None)),
            default_router: ArcSwapOption::empty(),
            mounts: Mutex::new(()),
            enable_igw: false,
            threads: MessageThreads::new(),
            policies: None,
        }
    }

    /// The gateway with the policies a thread turn's routing key is read
    /// through: the registry the routers select workers with.
    pub fn with_policies(mut self, policies: Arc<PolicyRegistry>) -> Self {
        self.policies = Some(policies);
        self
    }

    /// The gateway with its message threads in a store bounded as the
    /// operator's `memory` section says.
    fn with_thread_bounds(mut self, memory: &MemoryConfig) -> Self {
        self.threads = MessageThreads::from_config(memory);
        self
    }

    fn try_register(
        &self,
        id: RouterId,
        label: &str,
        result: Result<Box<dyn RouterTrait>, String>,
    ) {
        match result {
            Ok(router) => {
                info!("Created {label} router");
                self.register_router(id, Arc::from(router));
            }
            Err(e) => {
                warn!("Failed to create {label} router: {e}");
            }
        }
    }

    pub async fn from_config(
        config: &ServerConfig,
        app_context: &Arc<AppContext>,
    ) -> Result<Arc<Self>, String> {
        let memory = config.router_config.memory.unwrap_or_default();
        memory.validate()?;
        info!(
            "Message threads: at most {} turns, retention {}",
            memory.max_responses,
            memory
                .retention()
                .map_or_else(|| "none".to_string(), |r| format!("{} s", r.as_secs()))
        );
        let mut gateway = Self::new(app_context.worker_registry.clone())
            .with_policies(app_context.policy_registry.clone())
            .with_thread_bounds(&memory);
        gateway.enable_igw = config.router_config.enable_igw;
        let gateway = Arc::new(gateway);

        if config.router_config.enable_igw {
            info!("Initializing the gateway in multi-router mode (IGW)");
            let routers =
                RouterFactory::create_igw_routers(&config.router_config.policy, app_context).await;
            for (id, label, result) in routers {
                gateway.try_register(id, label, result);
            }
            info!(
                "Gateway initialized with {} routers for multi-router mode",
                gateway.router_count(),
            );
        } else {
            info!("Initializing the gateway in single-router mode");
            let single_router = Arc::from(RouterFactory::create_router(app_context).await?);
            let router_id = Self::determine_router_id(
                &config.router_config.mode,
                config.router_config.connection_mode,
            );
            info!("Created single router with ID: {}", router_id.as_str());
            gateway.register_router(router_id.clone(), single_router);
            gateway.set_default_router(router_id);
        }

        if gateway.router_count() == 0 {
            return Err("No routers could be initialized".to_string());
        }
        Ok(gateway)
    }

    pub fn determine_router_id(
        routing_mode: &RoutingMode,
        connection_mode: ConnectionMode,
    ) -> RouterId {
        match (connection_mode, routing_mode) {
            (ConnectionMode::Http, RoutingMode::Regular { .. }) => router_ids::HTTP_REGULAR,
            (ConnectionMode::Http, RoutingMode::PrefillDecode { .. }) => router_ids::HTTP_PD,
            (ConnectionMode::Http, RoutingMode::OpenAI { .. }) => router_ids::HTTP_OPENAI,
            (ConnectionMode::Http, RoutingMode::Anthropic { .. }) => router_ids::HTTP_ANTHROPIC,
            (ConnectionMode::Grpc | ConnectionMode::Zmq, RoutingMode::Regular { .. }) => {
                router_ids::GRPC_REGULAR
            }
            (ConnectionMode::Grpc | ConnectionMode::Zmq, RoutingMode::PrefillDecode { .. }) => {
                router_ids::GRPC_PD
            }
            // EPD only runs on gRPC; the HTTP arm never reaches a real router
            // (the factory errors), but the match must stay exhaustive.
            (_, RoutingMode::EncodePrefillDecode { .. }) => router_ids::GRPC_EPD,
            (ConnectionMode::Http, RoutingMode::Gemini { .. }) => router_ids::HTTP_GEMINI,
            (ConnectionMode::Grpc | ConnectionMode::Zmq, RoutingMode::OpenAI { .. }) => {
                router_ids::GRPC_REGULAR
            }
            (ConnectionMode::Grpc | ConnectionMode::Zmq, RoutingMode::Anthropic { .. }) => {
                router_ids::GRPC_REGULAR
            }
            (ConnectionMode::Grpc | ConnectionMode::Zmq, RoutingMode::Gemini { .. }) => {
                router_ids::GRPC_REGULAR
            }
        }
    }

    pub fn register_router(&self, id: RouterId, router: Arc<dyn RouterTrait>) {
        let _mount = self.mounts.lock().unwrap_or_else(PoisonError::into_inner);
        self.routers.rcu(|routers| {
            let mut next: HashMap<_, _> = (**routers).clone();
            next.insert(id.clone(), Arc::clone(&router));
            next
        });
        if let Some(index) = ROUTER_FAMILIES
            .iter()
            .position(|family| family.router == id)
        {
            self.family_routers.rcu(|families| {
                let mut next = (**families).clone();
                next[index] = Some(Arc::clone(&router));
                next
            });
        }

        match &*self.default_router.load() {
            None => {
                info!("Set default router to {}", id.as_str());
                self.store_default_router(id, Some(router));
            }
            // The default named before its router was mounted, or mounted
            // again under its id: the default reads the router just mounted.
            Some(default) if default.id == id => self.store_default_router(id, Some(router)),
            Some(_) => {}
        }
    }

    pub fn set_default_router(&self, id: RouterId) {
        let _mount = self.mounts.lock().unwrap_or_else(PoisonError::into_inner);
        let router = self.routers.load().get(&id).cloned();
        self.store_default_router(id, router);
    }

    fn store_default_router(&self, id: RouterId, router: Option<Arc<dyn RouterTrait>>) {
        self.default_router
            .store(Some(Arc::new(DefaultRouter { id, router })));
    }

    pub fn router_count(&self) -> usize {
        self.routers.load().len()
    }

    /// The families' weights for a model, in [`ROUTER_FAMILIES`] order: a
    /// family's pools' worker counts summed when every pool has workers and
    /// its router is mounted, else 0; 0 as well for a family shadowed by a
    /// family that has weight.
    fn family_weights(
        &self,
        size: impl Fn(RoutingPool) -> usize,
    ) -> [usize; ROUTER_FAMILIES.len()] {
        let mounted = self.family_routers.load();
        // A family has weight when its router is mounted and every pool has workers.
        let has_weight = |i: usize, family: &RouterFamily| {
            mounted[i].is_some() && family.pools.iter().all(|pool| size(*pool) > 0)
        };
        let mut weights = [0usize; ROUTER_FAMILIES.len()];
        for (i, family) in ROUTER_FAMILIES.iter().enumerate() {
            let shadowed = family.shadowed_by.as_ref().is_some_and(|shadow| {
                ROUTER_FAMILIES
                    .iter()
                    .enumerate()
                    .any(|(j, other)| other.router == *shadow && has_weight(j, other))
            });
            if !shadowed && has_weight(i, family) {
                weights[i] = family.pools.iter().map(|pool| size(*pool)).sum();
            }
        }
        weights
    }

    /// `weights`, the families' weights by their pools' sizes
    /// ([`Self::family_weights`]), with each family that the labels of the
    /// model's binding reach weighed by the workers they leave it, where
    /// Grand Central places the request
    /// ([`InProcess::labelled_count`](smg_grand_central::engine::InProcess::labelled_count)).
    /// A regular family's pool is asked at the single phase. A pair
    /// family's two sides are asked at the prefill's, over the lists its
    /// route lends: a pair's decode is held to the labels of the binding
    /// its prefill's lookup finds. The EPD family's encoders are asked at
    /// the encode's, and are left out where the plan places no encode
    /// request: under a pair plan the family is weighed by its pair alone.
    /// A family weighs the sum of its sides' counts where each side of its
    /// pair holds a worker, else nothing: its router would shed each
    /// request under the labels' name while another family has weight.
    /// Encoders add to the sum and take nothing from it: a family whose
    /// encoders carry no label still serves a request with no item, which
    /// its route holds to its pair alone.
    ///
    /// The plan is asked ahead of the labels
    /// ([`InProcess::plan_places`](smg_grand_central::engine::InProcess::plan_places)):
    /// a kind of family, regular or pair, none of whose requests a binding
    /// places weighs nothing, since its route would decline each one. A
    /// regular family's request is a single one, a pair family's a pair. It
    /// is asked where both kinds have weight: in a fleet of one kind every
    /// family is placed, or none is. Where no binding places the model the
    /// sizes stand. Where a request's facts choose among the model's
    /// bindings, a kind weighs nothing where none of them places its
    /// request: the draw is handed the model alone.
    ///
    /// The draw states what a router's placement states: the model's own
    /// name behind an alias. The count is the engine's: the gateway keeps
    /// no rule of what carries a label. A family's shadow stands as the
    /// pools' sizes judged it ([`Self::family_weights`]): a family that
    /// stands aside is asked nothing.
    ///
    /// The weights stand as they were:
    ///
    /// - With no engine, and for a request that names no model.
    /// - Where fewer than two families have weight: the draw has one
    ///   answer, and nothing is asked.
    /// - For a kind of family, regular or pair, that hears no count at its
    ///   first phase: the labelled binding places no request of that kind,
    ///   the model's binding lists no label, or no one binding takes the
    ///   model's every request (the call's own page lists each case). The
    ///   kind is asked no more: under a document that binds no label that
    ///   is one read of a flag a kind.
    /// - Where the labels leave no family a weight: the weights the plan
    ///   left stand, and the drawn family's router sheds the request under
    ///   the labels' name. With every weight at zero the default router
    ///   would answer in its place.
    ///
    /// A kind that a second binding places with no label keeps its pools'
    /// sizes beside the labelled one, and takes the model's every request
    /// where the labelled families hold no labelled worker.
    fn by_labelled_workers(
        &self,
        model: Option<&str>,
        snapshot: &ModelWorkerSnapshot,
        weights: [usize; ROUTER_FAMILIES.len()],
    ) -> [usize; ROUTER_FAMILIES.len()] {
        let engine = self
            .policies
            .as_ref()
            .and_then(|policies| policies.engine());
        let (Some(engine), Some(model)) = (engine, model) else {
            return weights;
        };
        if weights.iter().filter(|weight| **weight > 0).count() < 2 {
            return weights;
        }
        let canonical = self.worker_registry.resolve_model_alias(model);
        let model = canonical.as_deref().unwrap_or(model);
        // The plan ahead of the labels. A kind of family, regular or pair,
        // none of whose requests a binding places weighs nothing. Asked
        // where both kinds have weight.
        let kind_of = |family: &RouterFamily| usize::from(family.pools.len() > 1);
        let weighs = |kind: usize| {
            let mut families = ROUTER_FAMILIES.iter().zip(&weights);
            families.any(|(family, weight)| *weight > 0 && kind_of(family) == kind)
        };
        let mut placed = weights;
        if weighs(0) && weighs(1) {
            let asked = [Phase::Single, Phase::Prefill];
            let unplaced = asked.map(|phase| !engine.plan_places(model, phase));
            for (weight, family) in placed.iter_mut().zip(&ROUTER_FAMILIES) {
                if unplaced[kind_of(family)] {
                    *weight = 0;
                }
            }
            // No binding places the model: the sizes stand.
            if placed.iter().all(|weight| *weight == 0) {
                placed = weights;
            }
        }
        let count = |phase: Phase, list: LentList<'_>| engine.labelled_count(model, phase, list);
        // A family's weight by its sides. `None` where its kind's first
        // phase hears nothing: the single phase, or a pair's prefill.
        let of_sides = |pools: &[RoutingPool]| {
            if let [pool] = *pools {
                return count(Phase::Single, snapshot.lent(pool));
            }
            let http = pools.contains(&RoutingPool::HttpPrefill);
            let wire = if http { PdWire::Http } else { PdWire::Grpc };
            // The engine is the policies' own: they are there.
            let pairing = self.policies.as_ref()?.pd_pairing_mode();
            let pairs = snapshot.pd_pairs(wire, pairing);
            let ([prefills, decodes], _) = pairs.lent();
            // A pair's two sides are held to the labels of the binding its
            // prefill's lookup finds.
            let prefill = count(Phase::Prefill, prefills)?;
            let decode = count(Phase::Prefill, decodes)?;
            // Encoders are a side where the plan places the encode phase.
            // They add to the weight and never empty it: a request with no
            // item is held to its pair alone.
            let encode = if pools.contains(&RoutingPool::GrpcEncode) {
                count(Phase::Encode, snapshot.lent(RoutingPool::GrpcEncode))
            } else {
                None
            };
            let held = prefill > 0 && decode > 0;
            Some(if held {
                prefill + decode + encode.unwrap_or(0)
            } else {
                0
            })
        };
        let mut labelled = placed;
        // A kind of family that hears no count keeps its weight, and is
        // asked no more.
        let mut unheard = [false; 2];
        for (weight, family) in labelled.iter_mut().zip(&ROUTER_FAMILIES) {
            let kind = kind_of(family);
            if *weight == 0 || unheard[kind] {
                continue;
            }
            let asked = of_sides(family.pools);
            unheard[kind] = asked.is_none();
            *weight = asked.unwrap_or(*weight);
        }
        if labelled.iter().all(|weight| *weight == 0) {
            placed
        } else {
            labelled
        }
    }

    /// One router drawn with probability proportional to its family's
    /// weight, `weights` in [`ROUTER_FAMILIES`] order ([`Self::family_weights`]
    /// for the model-serving draw; other routes weigh the families their own
    /// way). A family whose router is not mounted takes no part; `None` when
    /// none has weight.
    fn pick_router_by_weights(
        &self,
        weights: &[usize; ROUTER_FAMILIES.len()],
    ) -> Option<Arc<dyn RouterTrait>> {
        let mounted = self.family_routers.load();
        let total: usize = mounted
            .iter()
            .zip(weights)
            .filter(|(router, weight)| **weight > 0 && router.is_some())
            .map(|(_, weight)| *weight)
            .sum();
        if total == 0 {
            return None;
        }
        let pick = ((rand::random::<f64>() * total as f64) as usize).min(total - 1);
        let mut cum = 0usize;
        for (router, weight) in mounted.iter().zip(weights) {
            let Some(router) = router else { continue };
            if *weight == 0 {
                continue;
            }
            cum += weight;
            if pick < cum {
                return Some(Arc::clone(router));
            }
        }
        None
    }

    /// The mounted external router that takes workers of `provider`, resolved
    /// through the crate's identity table so dispatch and admission agree.
    fn external_router_for(&self, provider: Option<&ProviderType>) -> Option<Arc<dyn RouterTrait>> {
        let spec = spec_for_provider(provider)?;
        self.routers
            .load()
            .get(&RouterId::new(spec.router_id))
            .cloned()
    }

    /// Read one model's published pools, or the fleet when `model_id` is absent.
    /// A named model's first external worker requires its provider's router.
    /// A missing provider must never fall through to the default.
    /// Otherwise [`Self::by_labelled_workers`] adjusts the weights of complete
    /// families. Only a draw with no weight tries an incomplete family.
    fn select_router_for_model(&self, model_id: Option<&str>) -> Option<Arc<dyn RouterTrait>> {
        let snapshot = self
            .worker_registry
            .get_routing_snapshot(model_id.unwrap_or(UNKNOWN_MODEL_ID));
        if let Some(model) = model_id {
            if let Some(external) = snapshot.pool(RoutingPool::External).first() {
                let router = self.external_router_for(external.provider_for_model(model));
                if router.is_none() {
                    warn!(model = %model, "No provider router compiled in for this model's external worker");
                }
                return router;
            }
        }
        let size = |pool: RoutingPool| snapshot.pool(pool).len();
        let weights = self.family_weights(size);
        let weights = self.by_labelled_workers(model_id, &snapshot, weights);
        self.pick_router_by_weights(&weights)
            .or_else(|| {
                self.incomplete_disaggregated_router(
                    size(RoutingPool::GrpcEncode),
                    size(RoutingPool::GrpcPrefill) + size(RoutingPool::GrpcDecode),
                    size(RoutingPool::HttpPrefill) + size(RoutingPool::HttpDecode),
                )
            })
            .or_else(|| {
                self.default_router
                    .load()
                    .as_ref()
                    .and_then(|default| default.router.clone())
            })
    }

    /// The router for a model whose only workers are the pools of a
    /// disaggregated family with a pool missing (one pool restarting or not yet
    /// discovered, the other still registered). Such a family takes no weight
    /// in [`Self::select_router_for_model`], so a fleet with another family
    /// that can serve the request sends it there; when none can, the request
    /// still belongs to this family, whose selection refuses it with the pool
    /// that is missing: a retryable 503 with a `Retry-After`, counted under
    /// the family's labels. Falling to the default router instead answered
    /// that the model does not exist (404 `model_not_found`) and counted the
    /// refusal under that router's labels, for a model that is served and
    /// merely has no complete pair at the moment. An encode pool is the EPD
    /// family's alone: registered beside a missing prefill or decode pool it
    /// makes that family the first choice, and registered alone it takes the
    /// EPD router when one is mounted (whose selection answers the incomplete
    /// set itself) and the default router otherwise, never the PD router,
    /// whose refusal would count and log it as prefill/decode traffic.
    /// `None` when no pool of the model is registered on either wire, or no
    /// family's router is mounted: the default router's answer stands.
    fn incomplete_disaggregated_router(
        &self,
        grpc_encode: usize,
        grpc_pair_pools: usize,
        http_pair_pools: usize,
    ) -> Option<Arc<dyn RouterTrait>> {
        let routers = self.routers.load();
        let family = |ids: &[&RouterId]| ids.iter().find_map(|id| routers.get(*id).cloned());
        if grpc_pair_pools > 0 || grpc_encode > 0 {
            let ids: &[&RouterId] = match (grpc_encode > 0, grpc_pair_pools > 0) {
                (true, true) => &[&router_ids::GRPC_EPD, &router_ids::GRPC_PD],
                (true, false) => &[&router_ids::GRPC_EPD],
                _ => &[&router_ids::GRPC_PD, &router_ids::GRPC_EPD],
            };
            if let Some(router) = family(ids) {
                return Some(router);
            }
        }
        if http_pair_pools > 0 {
            return family(&[&router_ids::HTTP_PD]);
        }
        None
    }

    /// The router for a Messages request with `max_tokens: 0`. Its answer,
    /// the public API's empty message carrying the prompt's token count, is
    /// given by a router that renders the prompt itself (the gRPC families);
    /// the HTTP relay refuses the shape. A model served over both wires goes
    /// to a gRPC router whenever one serves it, so the answer does not depend
    /// on the weighted draw; a disaggregated pool qualifies by its prefill
    /// pool alone, as for count_tokens, since no worker takes part. A model no
    /// gRPC pool serves takes the normal draw: the relay's refusal, an
    /// external provider's router, or the default router's model_not_found.
    fn select_router_for_empty_message(&self, model_id: &str) -> Option<Arc<dyn RouterTrait>> {
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
        if !snapshot.pool(RoutingPool::External).is_empty() {
            return self.select_router_for_request(Some(model_id));
        }
        let size = |pool| snapshot.pool(pool).len();
        let grpc_prefill = size(RoutingPool::GrpcPrefill);
        self.pick_router_by_weights(&[
            grpc_prefill,
            grpc_prefill,
            0,
            size(RoutingPool::GrpcPipelineRegular),
            0,
        ])
        .or_else(|| self.select_router_for_request(Some(model_id)))
    }

    /// The router for a fleet-wide info GET (`/get_server_info`,
    /// `/get_model_info`). The info is rendered by a router that proxies the
    /// GET to a healthy worker of its pool (the HTTP families; a
    /// disaggregated family qualifies by its prefill pool alone, the pool its
    /// proxy reads), so each HTTP family weighs its pool's healthy workers: a
    /// fleet served over both wires answers from an HTTP router every time
    /// rather than by the weighted draw, which gave such a fleet a gRPC
    /// router's not-implemented answer on a share of the calls, and an HTTP
    /// family whose workers are all unhealthy takes no part, where its share
    /// of a membership draw was a `503` beside a router that could answer. A
    /// fleet with no healthy HTTP worker takes the normal draw: a gRPC
    /// router's not-implemented answer (the honest one on a fleet that is
    /// up), an HTTP router's `503`, or the default router's answer.
    fn select_router_for_fleet_info(&self) -> Option<Arc<dyn RouterTrait>> {
        if !self.enable_igw {
            return self.select_router_for_request(None);
        }
        let snapshot = self.worker_registry.get_routing_snapshot(UNKNOWN_MODEL_ID);
        let healthy = |pool| {
            snapshot
                .pool(pool)
                .iter()
                .filter(|worker| worker.is_healthy())
                .count()
        };
        self.pick_router_by_weights(&[
            0,
            0,
            healthy(RoutingPool::HttpPrefill),
            0,
            healthy(RoutingPool::HttpRegular),
        ])
        .or_else(|| self.select_router_for_request(None))
    }

    fn requires_explicit_generate_model(&self, model_id: &str) -> bool {
        self.enable_igw && (model_id.trim().is_empty() || model_id == UNKNOWN_MODEL_ID)
    }

    /// The model a model-less `/generate` goes to: the one named model of
    /// the workers in reach, those of `scope` where the request has one,
    /// else every worker. An untagged worker serves no model. Several named
    /// models, or untagged workers alone outside a pool, are
    /// `400 missing_model`. A pool with no named model, or an empty model
    /// index, is a 503: naming a model would not help.
    fn model_for_model_less_generate(
        &self,
        scope: Option<&InferencePoolScope>,
    ) -> Result<String, Response> {
        let registry = &self.worker_registry;
        let mut sole: Option<String> = None;
        // False at a second distinct model.
        let mut take = |model: &str| {
            model == UNKNOWN_MODEL_ID || sole.get_or_insert_with(|| model.to_string()) == model
        };
        // One read of the index decides, so a worker it does not list yet
        // reads as none rather than as an untagged fleet.
        let mut indexed_none = false;
        let at_most_one = match scope {
            // Of the index's keys only the wildcard is no model.
            None => {
                registry.indexed_model_count() <= 2 && {
                    let models = registry.get_models();
                    indexed_none = models.is_empty();
                    models.iter().all(|model| take(model))
                }
            }
            Some(scope) => {
                let fleet = registry.global_generation();
                let counts = fleet.routing().inference_pool(scope.key());
                sole = counts.and_then(|pool| pool.sole_model()).map(str::to_owned);
                counts.is_none_or(|pool| !pool.multiple_models())
            }
        };
        match (at_most_one, sole, scope) {
            (true, Some(model), _) => Ok(model),
            (true, None, Some(scope)) => Err(pool_unavailable(format!(
                "InferencePool {scope} has no worker that names a model"
            ))),
            (true, None, None) if indexed_none => Err(placement::report_refusal(
                registry,
                placement::RefusalSite {
                    function: "Gateway::route_generate",
                    mode: "Regular",
                    pools: &[
                        ("http", RoutingPool::HttpRegular),
                        ("grpc", RoutingPool::GrpcPipelineRegular),
                    ],
                    canonical: false,
                },
                None,
                UNKNOWN_MODEL_ID,
                placement::no_available_workers("No workers are available"),
            )),
            _ => Err(route_error::bad_request(
                "missing_model",
                "/generate requests must include a model unless IGW serves exactly one",
            )),
        }
    }

    /// Selects the router serving `model_id` strictly within `scope`.
    ///
    /// In single-router mode (`!enable_igw`), returns the default router so it
    /// enforces the scope itself. In IGW mode, weights only the regular HTTP
    /// and regular gRPC families by their in-pool worker counts, never falling
    /// back to disaggregated, external, or default routers. When the scope
    /// carries a backend TLS policy, gRPC workers are excluded and a gRPC-only
    /// pool fails closed with `502 backend_tls_unsupported`.
    fn select_router_in_pool(
        &self,
        scope: &InferencePoolScope,
        model_id: Option<&str>,
    ) -> Result<Arc<dyn RouterTrait>, Response> {
        self.select_scoped_router(scope, model_id, false)
    }

    fn select_scoped_router(
        &self,
        scope: &InferencePoolScope,
        model_id: Option<&str>,
        lora: bool,
    ) -> Result<Arc<dyn RouterTrait>, Response> {
        if !self.enable_igw {
            return self.single_router(lora).ok_or_else(|| {
                pool_unavailable(format!("No router available for InferencePool {scope}"))
            });
        }
        let snapshot = self
            .worker_registry
            .get_routing_snapshot(model_id.unwrap_or(UNKNOWN_MODEL_ID));
        let counts = snapshot.routing().inference_pool(scope.key());
        let (grpc_count, http_count) = counts.map_or((0, 0), |pool| {
            if lora {
                (pool.sglang_grpc_regular(), 0)
            } else {
                (pool.grpc(), pool.http())
            }
        });
        let effective_grpc = if scope.has_tls() {
            if http_count == 0 && grpc_count > 0 {
                return Err(backend_tls_unsupported(format!(
                    "BackendTLSPolicy on InferencePool {scope} is not supported for gRPC workers"
                )));
            }
            0
        } else {
            grpc_count
        };
        self.pick_router_by_weights(&[0, 0, 0, effective_grpc, http_count])
            .ok_or_else(|| {
                let message = match model_id {
                    Some(model) => {
                        format!("No eligible workers in InferencePool {scope} for model '{model}'")
                    }
                    None => format!("No eligible workers in InferencePool {scope}"),
                };
                pool_unavailable(message)
            })
    }

    /// Preserve HTTP-only native contracts. When the model has a SGLang
    /// gRPC pool, an explicit adapter must not fall through to a family
    /// that may ignore it, even if that family's router is the default.
    fn select_router_for_adapter(
        &self,
        scope: Option<&InferencePoolScope>,
        model: &str,
        adapter: Option<&str>,
        normalized: bool,
    ) -> Result<Arc<dyn RouterTrait>, Response> {
        let pool = scope.map(InferencePoolScope::key);
        let lora = normalized
            || (adapter.is_some()
                && lora::has_sglang_grpc(&self.worker_registry, self.enable_igw, pool, model));
        if let Some(scope) = scope {
            return self.select_scoped_router(scope, Some(model), lora);
        }
        if lora {
            self.select_lora_router(model)
        } else {
            self.select_router_for_request(Some(model))
        }
        .ok_or_else(no_router)
    }

    /// A normalized adapter must stay on a gRPC router, including under a scope.
    fn single_router(&self, lora: bool) -> Option<Arc<dyn RouterTrait>> {
        let default = self.default_router.load();
        let default = default.as_ref()?;
        if lora
            && !matches!(
                default.id,
                router_ids::GRPC_REGULAR | router_ids::GRPC_PD | router_ids::GRPC_EPD
            )
        {
            return None;
        }
        default.router.clone()
    }

    fn select_lora_router(&self, model: &str) -> Option<Arc<dyn RouterTrait>> {
        if !self.enable_igw {
            return self.single_router(true);
        }
        let snapshot = self.worker_registry.generation(model);
        let size = |pool| snapshot.routing().sglang_grpc_count(pool);
        let weights = self.family_weights(size);
        self.pick_router_by_weights(&weights).or_else(|| {
            self.incomplete_disaggregated_router(
                size(RoutingPool::GrpcEncode),
                size(RoutingPool::GrpcPrefill) + size(RoutingPool::GrpcDecode),
                0,
            )
        })
    }

    /// The router that serves `model_id`, or the default router when the
    /// fleet gives no answer.
    pub fn select_router_for_request(
        &self,
        model_id: Option<&str>,
    ) -> Option<Arc<dyn RouterTrait>> {
        // In single-router mode (enable_igw=false), always use the default router
        if !self.enable_igw {
            if let Some(default) = &*self.default_router.load() {
                debug!(
                    "Single-router mode: using default router {} for model {:?}",
                    default.id.as_str(),
                    model_id
                );
                return default.router.clone();
            }
        }

        self.select_router_for_model(model_id)
    }

    /// Hand a request to the router that serves `model`, or answer with the
    /// refusal `miss` builds (built on a miss alone: a request a router takes
    /// pays nothing for it).
    async fn dispatch<F, Fut>(
        &self,
        model: Option<&str>,
        miss: impl FnOnce() -> Response,
        run: F,
    ) -> Response
    where
        F: FnOnce(Arc<dyn RouterTrait>) -> Fut,
        Fut: Future<Output = Response>,
    {
        Self::dispatch_to(self.select_router_for_request(model), miss, run).await
    }

    /// [`Self::dispatch`] to a router already selected (`None`: the miss).
    async fn dispatch_to<F, Fut>(
        router: Option<Arc<dyn RouterTrait>>,
        miss: impl FnOnce() -> Response,
        run: F,
    ) -> Response
    where
        F: FnOnce(Arc<dyn RouterTrait>) -> Fut,
        Fut: Future<Output = Response>,
    {
        match router {
            Some(router) => run(router).await,
            None => miss(),
        }
    }

    /// The router of a Messages request: in IGW mode an empty message (a
    /// `max_tokens` of 0) may go to a router that answers it without an
    /// engine. Takes the request's `max_tokens`, the one field it reads.
    fn select_messages_router(
        &self,
        max_tokens: u32,
        model_id: &str,
    ) -> Option<Arc<dyn RouterTrait>> {
        if self.enable_igw && max_tokens == 0 {
            self.select_router_for_empty_message(model_id)
        } else {
            self.select_router_for_request(Some(model_id))
        }
    }

    /// Under the routing-key override a plain request routes on its `rid`
    /// lineage; a thread turn's `rid` is the minted message id by the time a
    /// router reads it, so its client's key rides the configured routing-key
    /// header instead, when the request set none. The headers with that key,
    /// or `None` when nothing changes: no policies, the override off, no
    /// client `rid`, a routing-key header already set (it wins), or a key
    /// that is no header value.
    fn thread_lineage_headers(
        &self,
        headers: Option<&HeaderMap>,
        turn: Option<&ThreadTurn>,
    ) -> Option<HeaderMap> {
        let policies = self.policies.as_ref()?;
        let rid = turn?.trace()?;
        let key = policies.derive_rid_key(Some(rid))?;
        if policies.resolve_routing_key(headers).is_some() {
            return None;
        }
        let name = policies.routing_key_header()?.clone();
        // The header carries the client's rid itself: placement strips its
        // lineage suffixes once, as `derive_rid_key` does for a plain
        // request, so both paths key a nested rid alike. A rid over the
        // header's byte cap goes as the derived key, and placement's strip
        // then takes a further suffix off a nested one: a key one level
        // coarser than the plain request's, by choice, since no header would
        // scatter the turns. A nested rid that crosses the cap mid-thread (a
        // turn number gaining a digit, a `_r<n>` retry) moves to that coarser
        // key at the crossing.
        let carried = if rid.len() <= ROUTING_KEY_HINT_MAX_BYTES {
            rid
        } else {
            key
        };
        let value = HeaderValue::from_str(carried).ok()?;
        let mut with_key = headers.cloned().unwrap_or_default();
        with_key.insert(name, value);
        Some(with_key)
    }

    /// A thread turn: resolved before the router sees it (a create as it
    /// came, a continue as the rebuilt conversation), routed under its
    /// client's lineage key where the override asks one, stored after the
    /// router answers.
    async fn route_messages_thread(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<CreateMessageRequest>,
        model_id: &str,
    ) -> Response {
        // The resolver rebuilds a continued turn, so it takes the request
        // out of the pointer; the resolved request goes on behind a new one.
        let (body, turn) = match self
            .threads
            .resolve(Arc::unwrap_or_clone(body), storage_tenant(tenant_meta))
            .await
        {
            Ok(resolved) => resolved,
            Err(refused) => return refused,
        };
        let lineage = self.thread_lineage_headers(headers, turn.as_ref());
        let headers = lineage.as_ref().or(headers);
        let response = if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_messages(headers, tenant_meta, Arc::new(body), model_id)
                        .await
                }
                Err(resp) => resp,
            }
        } else {
            match self.select_messages_router(body.max_tokens, model_id) {
                Some(router) => {
                    router
                        .route_messages(headers, tenant_meta, Arc::new(body), model_id)
                        .await
                }
                None => no_router(),
            }
        };
        match turn {
            Some(turn) => self.threads.stored(turn, response).await,
            None => response,
        }
    }

    /// The one router every request to the current fleet reaches without
    /// reading its body. In IGW mode (including `--grand-central-address`
    /// and service discovery), this holds when every registered worker belongs
    /// to the non-external regular HTTP pool. `route` names the request path
    /// (`None` means any route, so `request_body_policy` skips the `/generate`
    /// untagged-fleet exception).
    fn sole_body_router(&self, route: Option<&str>) -> Option<Arc<dyn RouterTrait>> {
        if !self.enable_igw {
            if self.router_count() != 1 {
                return None;
            }
            return self
                .default_router
                .load()
                .as_ref()
                .and_then(|default| default.router.clone());
        }
        let fleet = self.worker_registry.global_generation();
        if fleet.is_empty() {
            return None;
        }
        let routing = fleet.routing();
        let http_regular = routing.pool(RoutingPool::HttpRegular);
        if http_regular.len() != fleet.len() || !routing.pool(RoutingPool::External).is_empty() {
            return None;
        }
        // `route_generate` reads a model-less body to answer `missing_model` on
        // an untagged fleet. The first worker speaks for the fleet: one mixing
        // untagged and named workers counts two models and buffers in
        // `Router::request_body_path` (`model_ambiguous`).
        if route == Some("/generate")
            && http_regular
                .first()
                .is_none_or(|worker| worker.model_id() == UNKNOWN_MODEL_ID)
        {
            return None;
        }
        self.family_routers.load()[HTTP_REGULAR_FAMILY].clone()
    }

    /// The forward-capable router that may stream a request on `route`, or
    /// the reason the body must be buffered instead.
    pub(crate) fn forward_capable_router(
        &self,
        route: &str,
    ) -> Result<Arc<dyn RouterTrait>, &'static str> {
        let router = self
            .sole_body_router(Some(route))
            .ok_or(REASON_MODEL_SELECTION)?;
        match router.request_body_policy() {
            BodyPolicy::ForwardCapable => Ok(router),
            BodyPolicy::MustBuffer(reason) => Err(reason),
        }
    }
}

#[async_trait]
impl RouterTrait for Gateway {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn request_body_policy(&self) -> BodyPolicy {
        match self.sole_body_router(None) {
            Some(router) => router.request_body_policy(),
            None => BodyPolicy::MustBuffer(REASON_MODEL_SELECTION),
        }
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return match self.select_router_in_pool(scope, None) {
                Ok(router) => router.health_generate(req).await,
                Err(resp) => resp,
            };
        }
        let miss = || {
            route_error::service_unavailable(
                "no_routers",
                "No routers with healthy workers available",
            )
        };
        self.dispatch(None, miss, |router| async move {
            router.health_generate(req).await
        })
        .await
    }

    async fn get_server_info(&self, req: Request<Body>) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return match self.select_router_in_pool(scope, None) {
                Ok(router) => router.get_server_info(req).await,
                Err(resp) => resp,
            };
        }
        let miss = || route_error::service_unavailable("no_routers", "No routers available");
        Self::dispatch_to(
            self.select_router_for_fleet_info(),
            miss,
            |router| async move { router.get_server_info(req).await },
        )
        .await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return match self.select_router_in_pool(scope, None) {
                Ok(router) => router.get_model_info(req).await,
                Err(resp) => resp,
            };
        }
        // Fleet-wide, as the server info is: an HTTP router when one has a
        // healthy worker, else the request draw (see
        // `select_router_for_fleet_info`), not the router mounted first,
        // whose answer for a wire it has no worker on read as an outage on a
        // fleet that was up.
        let miss = || route_error::service_unavailable("no_routers", "No routers available");
        Self::dispatch_to(
            self.select_router_for_fleet_info(),
            miss,
            |router| async move { router.get_model_info(req).await },
        )
        .await
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        mut body: GenerateRequest,
        model_id: &str,
    ) -> Response {
        let scope = scope_of_meta(Some(tenant_meta));
        let sole_model;
        let model_id = if self.requires_explicit_generate_model(model_id) {
            sole_model = match self.model_for_model_less_generate(scope) {
                Ok(model) => model,
                Err(refusal) => return refusal,
            };
            // The model travels as the routing id; the body names none, as sent.
            body.model = UNKNOWN_MODEL_ID.to_string();
            sole_model.as_str()
        } else {
            model_id
        };
        let router = self.select_router_for_adapter(
            scope,
            model_id,
            body.lora_path.as_deref().or(body.lora_id.as_deref()),
            false,
        );
        match router {
            Ok(router) => {
                router
                    .route_generate(headers, tenant_meta, body, model_id)
                    .await
            }
            Err(response) => response,
        }
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        mut body: Arc<ChatCompletionRequest>,
        model_id: &str,
    ) -> Response {
        // The handler's `Arc` is the only handle at this point, so this
        // borrows the request in place.
        let request = Arc::make_mut(&mut body);
        let scope = scope_of_meta(Some(tenant_meta));
        let lora_model = match lora::normalize_model(
            &self.worker_registry,
            self.enable_igw,
            scope.map(InferencePoolScope::key),
            &mut request.model,
            &mut request.lora_path,
        ) {
            Ok(model) => model,
            Err(response) => return response,
        };
        let model_id = lora_model.as_deref().unwrap_or(model_id);
        match self.select_router_for_adapter(
            scope,
            model_id,
            body.lora_path.as_deref(),
            lora_model.is_some(),
        ) {
            Ok(router) => {
                router
                    .route_chat(headers, tenant_meta, body, model_id)
                    .await
            }
            Err(response) => response,
        }
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        mut body: CompletionRequest,
        model_id: &str,
    ) -> Response {
        let scope = scope_of_meta(Some(tenant_meta));
        let lora_model = match lora::normalize_model(
            &self.worker_registry,
            self.enable_igw,
            scope.map(InferencePoolScope::key),
            &mut body.model,
            &mut body.lora_path,
        ) {
            Ok(model) => model,
            Err(response) => return response,
        };
        let model_id = lora_model.as_deref().unwrap_or(model_id);
        match self.select_router_for_adapter(
            scope,
            model_id,
            body.lora_path.as_deref(),
            lora_model.is_some(),
        ) {
            Ok(router) => {
                router
                    .route_completion(headers, tenant_meta, body, model_id)
                    .await
            }
            Err(response) => response,
        }
    }

    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<CreateMessageRequest>,
        model_id: &str,
    ) -> Response {
        // A thread turn runs as its own boxed future: its locals (the chain
        // walk, the rebuild, the answer read back) would otherwise size every
        // plain request's task, which holds the request's pointer alone.
        if body.thread.is_some() {
            return Box::pin(self.route_messages_thread(headers, tenant_meta, body, model_id))
                .await;
        }
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_messages(headers, tenant_meta, body, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        match self.select_messages_router(body.max_tokens, model_id) {
            Some(router) => {
                router
                    .route_messages(headers, tenant_meta, body, model_id)
                    .await
            }
            None => no_router(),
        }
    }

    async fn route_messages_count_tokens(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: CountMessageTokensRequest,
        model_id: &str,
    ) -> Response {
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_messages_count_tokens(headers, tenant_meta, body, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        let router = if self.enable_igw {
            let snapshot = self.worker_registry.get_routing_snapshot(model_id);
            if snapshot.pool(RoutingPool::External).is_empty() {
                // Counting needs only the model's tokenizer, which every
                // self-hosted router holds: a disaggregated pool qualifies by
                // its prefill pool alone, whichever gRPC family is mounted.
                let size = |pool| snapshot.pool(pool).len();
                let grpc_prefill = size(RoutingPool::GrpcPrefill);
                self.pick_router_by_weights(&[
                    grpc_prefill,
                    grpc_prefill,
                    size(RoutingPool::HttpPrefill),
                    size(RoutingPool::GrpcPipelineRegular),
                    size(RoutingPool::HttpRegular),
                ])
                // A model no pool serves goes to the default router, like
                // every other route, so the answer is its model_not_found.
                .or_else(|| self.select_router_for_request(Some(model_id)))
            } else {
                self.select_router_for_request(Some(model_id))
            }
        } else {
            self.select_router_for_request(Some(model_id))
        };
        match router {
            Some(router) => {
                router
                    .route_messages_count_tokens(headers, tenant_meta, body, model_id)
                    .await
            }
            None => no_router(),
        }
    }

    async fn route_responses(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: ResponsesRequest,
        model_id: &str,
    ) -> Response {
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_responses(headers, tenant_meta, body, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available to handle responses request",
            )
        };
        self.dispatch(Some(model_id), miss, |router| async move {
            router
                .route_responses(headers, tenant_meta, body, model_id)
                .await
        })
        .await
    }

    async fn route_interactions(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: InteractionsRequest,
        model_id: Option<&str>,
    ) -> Response {
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, model_id) {
                Ok(router) => {
                    router
                        .route_interactions(headers, tenant_meta, body, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available to handle interactions request",
            )
        };
        self.dispatch(model_id, miss, |router| async move {
            router
                .route_interactions(headers, tenant_meta, body, model_id)
                .await
        })
        .await
    }

    async fn cancel_response(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        response_id: &str,
    ) -> Response {
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, None) {
                Ok(router) => {
                    router
                        .cancel_response(headers, tenant_meta, response_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        let miss = || {
            route_error::not_found(
                "no_router",
                format!("No router available to cancel response '{response_id}'"),
            )
        };
        self.dispatch(None, miss, |router| async move {
            router
                .cancel_response(headers, tenant_meta, response_id)
                .await
        })
        .await
    }

    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: EmbeddingRequest,
        model_id: &str,
    ) -> Response {
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_embeddings(headers, tenant_meta, body, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        self.dispatch(Some(model_id), no_router, |router| async move {
            router
                .route_embeddings(headers, tenant_meta, body, model_id)
                .await
        })
        .await
    }

    async fn route_classify(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: ClassifyRequest,
        model_id: &str,
    ) -> Response {
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_classify(headers, tenant_meta, body, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        self.dispatch(Some(model_id), no_router, |router| async move {
            router
                .route_classify(headers, tenant_meta, body, model_id)
                .await
        })
        .await
    }

    async fn route_decisions(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: DecisionsRequest,
        model_id: &str,
    ) -> Response {
        if model_id == UNKNOWN_MODEL_ID
            || self
                .worker_registry
                .resolve_model_alias(model_id)
                .as_deref()
                == Some(UNKNOWN_MODEL_ID)
        {
            return route_error::model_not_found(model_id);
        }
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_decisions(headers, tenant_meta, body, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        let router = if self.enable_igw {
            let snapshot = self.worker_registry.get_routing_snapshot(model_id);
            if snapshot.is_empty() {
                return route_error::model_not_found(model_id);
            }
            // Weight only transports that can serve this endpoint. The gRPC
            // pipeline also filters its initial and retry worker selections.
            let http = snapshot.pool(RoutingPool::HttpRegular).len();
            let grpc = snapshot
                .pool(RoutingPool::GrpcPipelineRegular)
                .iter()
                .filter(|worker| supports_decisions_worker(worker.as_ref()))
                .count();
            if http == 0 && grpc == 0 {
                return route_error::not_implemented(
                    "decisions_not_supported",
                    "Decisions requires a regular HTTP or SGLang gRPC worker for this model",
                );
            }
            self.pick_router_by_weights(&[0, 0, 0, grpc, http])
        } else {
            self.select_router_for_request(Some(model_id))
        };
        match router {
            Some(router) => {
                router
                    .route_decisions(headers, tenant_meta, body, model_id)
                    .await
            }
            None => route_error::not_implemented(
                "decisions_not_supported",
                "Decisions requires a regular HTTP or SGLang gRPC router",
            ),
        }
    }

    async fn route_systemone(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: SystemOneRequest,
        model_id: &str,
    ) -> Response {
        // SystemOne requires an explicit model; the internal wildcard must
        // never select an unrelated model, including after alias resolution.
        if model_id == UNKNOWN_MODEL_ID
            || self
                .worker_registry
                .resolve_model_alias(model_id)
                .as_deref()
                == Some(UNKNOWN_MODEL_ID)
        {
            return route_error::model_not_found(model_id);
        }
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_systemone(headers, tenant_meta, body, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        let router = if self.enable_igw {
            let snapshot = self.worker_registry.get_routing_snapshot(model_id);
            if snapshot.is_empty() {
                return route_error::model_not_found(model_id);
            }
            // Native SystemOne is supported only by regular HTTP workers.
            // Weighted family dispatch could select an unsupported transport.
            if snapshot.pool(RoutingPool::HttpRegular).is_empty() {
                return route_error::not_implemented(
                    "systemone_not_supported",
                    "SystemOne requires a regular HTTP worker for this model",
                );
            }
            self.routers.load().get(&router_ids::HTTP_REGULAR).cloned()
        } else {
            self.select_router_for_request(Some(model_id))
        };
        match router {
            Some(router) => {
                router
                    .route_systemone(headers, tenant_meta, body, model_id)
                    .await
            }
            None => route_error::not_implemented(
                "systemone_not_supported",
                "SystemOne requires a regular HTTP router",
            ),
        }
    }

    async fn route_audio_transcriptions(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: &TranscriptionRequest,
        audio: AudioFile,
        model_id: &str,
    ) -> Response {
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_audio_transcriptions(headers, tenant_meta, body, audio, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        self.dispatch(Some(model_id), no_router, |router| async move {
            router
                .route_audio_transcriptions(headers, tenant_meta, body, audio, model_id)
                .await
        })
        .await
    }

    async fn route_rerank(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: RerankRequest,
        model_id: &str,
    ) -> Response {
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return match self.select_router_in_pool(scope, Some(model_id)) {
                Ok(router) => {
                    router
                        .route_rerank(headers, tenant_meta, body, model_id)
                        .await
                }
                Err(resp) => resp,
            };
        }
        let miss = || route_error::not_found("no_router", "No router available for rerank request");
        self.dispatch(Some(model_id), miss, |router| async move {
            router
                .route_rerank(headers, tenant_meta, body, model_id)
                .await
        })
        .await
    }

    async fn route_realtime_session(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &RealtimeSessionCreateRequest,
    ) -> Response {
        if let Some(scope) = scope_of_meta(caller) {
            return pool_route_unsupported(format!(
                "Realtime sessions are not supported for InferencePool {scope}"
            ));
        }
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available for realtime session request",
            )
        };
        let model = body.model.as_deref();
        self.dispatch(model, miss, |router| async move {
            router.route_realtime_session(headers, caller, body).await
        })
        .await
    }

    async fn route_realtime_client_secret(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &RealtimeClientSecretCreateRequest,
    ) -> Response {
        if let Some(scope) = scope_of_meta(caller) {
            return pool_route_unsupported(format!(
                "Realtime client secrets are not supported for InferencePool {scope}"
            ));
        }
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available for realtime client secret request",
            )
        };
        let model = body.session.model.as_deref();
        self.dispatch(model, miss, |router| async move {
            router
                .route_realtime_client_secret(headers, caller, body)
                .await
        })
        .await
    }

    async fn route_realtime_transcription_session(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &RealtimeTranscriptionSessionCreateRequest,
    ) -> Response {
        if let Some(scope) = scope_of_meta(caller) {
            return pool_route_unsupported(format!(
                "Realtime transcription sessions are not supported for InferencePool {scope}"
            ));
        }
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available for realtime transcription request",
            )
        };
        let model = body.model.as_deref();
        self.dispatch(model, miss, |router| async move {
            router
                .route_realtime_transcription_session(headers, caller, body)
                .await
        })
        .await
    }

    async fn route_realtime_ws(&self, req: Request<Body>, model: &str) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_route_unsupported(format!(
                "Realtime WebSocket is not supported for InferencePool {scope}"
            ));
        }
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available for realtime WebSocket request",
            )
        };
        self.dispatch(Some(model), miss, |router| async move {
            router.route_realtime_ws(req, model).await
        })
        .await
    }

    async fn route_realtime_webrtc(&self, req: Request<Body>, model: &str) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_route_unsupported(format!(
                "Realtime WebRTC is not supported for InferencePool {scope}"
            ));
        }
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available for realtime WebRTC request",
            )
        };
        self.dispatch(Some(model), miss, |router| async move {
            router.route_realtime_webrtc(req, model).await
        })
        .await
    }

    fn router_type(&self) -> &'static str {
        "manager"
    }
}

impl std::fmt::Debug for Gateway {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gateway")
            .field("routers", &self.routers.load().len())
            .field("enable_igw", &self.enable_igw)
            .field("workers_count", &self.worker_registry.get_all().len())
            .finish()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/routers/gateway/labelled_draw.rs"]
mod labelled_draw;

#[cfg(all(test, feature = "gateway-api"))]
#[path = "../../tests/unit/routers/gateway/inference_pool.rs"]
mod inference_pool;

#[cfg(test)]
#[path = "../../tests/unit/routers/gateway/lora_routing.rs"]
mod lora_routing;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use async_trait::async_trait;
    use axum::{http::StatusCode, response::IntoResponse};
    use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig,
        identity::basic::{RuntimeType, WorkerType},
    };

    use super::*;
    use crate::{
        config::types::{PolicyConfig, RoutingKeyOverrideConfig},
        middleware::{RouteRequestMeta, TenantKey},
        routers::{
            common::snapshot::WorkerRegistry, factory::router_ids,
            grpc::backend_client::BasicWorkerBuilder, tests::error_shape,
        },
    };

    #[derive(Debug)]
    struct StubRouter;

    #[async_trait]
    impl RouterTrait for StubRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn route_messages_count_tokens(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: CountMessageTokensRequest,
            _model_id: &str,
        ) -> Response {
            StatusCode::OK.into_response()
        }

        async fn route_generate(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: GenerateRequest,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, "routed").into_response()
        }

        fn router_type(&self) -> &'static str {
            "stub"
        }
    }

    #[derive(Debug)]
    struct PdStubRouter;

    #[async_trait]
    impl RouterTrait for PdStubRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn route_generate(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: GenerateRequest,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, "pd-routed").into_response()
        }

        fn router_type(&self) -> &'static str {
            "pd"
        }
    }

    #[derive(Debug)]
    struct EpdStubRouter;

    #[async_trait]
    impl RouterTrait for EpdStubRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn route_generate(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: GenerateRequest,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, "epd-routed").into_response()
        }

        fn router_type(&self) -> &'static str {
            "epd"
        }
    }

    fn test_gateway(enable_igw: bool) -> Arc<Gateway> {
        let mut manager = Gateway::new(Arc::new(WorkerRegistry::new()));
        manager.enable_igw = enable_igw;
        let manager = Arc::new(manager);
        manager.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
        manager
    }

    /// The default router is whatever is mounted under its id, whenever it
    /// is mounted: named before its router, it is no router until the mount;
    /// mounted again under its id, it reads the new router; another router
    /// mounted beside it does not move it.
    #[test]
    fn the_default_router_follows_the_router_mounted_under_its_id() {
        let gateway = test_gateway(false);
        gateway.set_default_router(router_ids::HTTP_PD);
        assert!(gateway.select_router_for_request(None).is_none());

        gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        let mounted = gateway
            .select_router_for_request(None)
            .expect("the default, once mounted");

        gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        let remounted = gateway
            .select_router_for_request(None)
            .expect("the default, mounted again");
        assert!(!Arc::ptr_eq(&mounted, &remounted));

        gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(PdStubRouter));
        let still = gateway
            .select_router_for_request(Some("any-model"))
            .expect("the default, with another router beside it");
        assert!(Arc::ptr_eq(&remounted, &still));
    }

    /// A lone router speaks for itself — a forward-capable one keeps
    /// streaming enabled, a buffering one shows its derived reason — and
    /// more than one router makes dispatch model-addressed.
    #[test]
    fn body_policy_delegates_to_a_lone_router_and_buffers_multi_router() {
        #[derive(Debug)]
        struct ForwardStubRouter;

        #[async_trait]
        impl RouterTrait for ForwardStubRouter {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn request_body_policy(&self) -> BodyPolicy {
                BodyPolicy::ForwardCapable
            }

            fn router_type(&self) -> &'static str {
                "stub_forward"
            }
        }

        let forward_manager = {
            let mut m = Gateway::new(Arc::new(WorkerRegistry::new()));
            m.enable_igw = false;
            let m = Arc::new(m);
            m.register_router(router_ids::HTTP_REGULAR, Arc::new(ForwardStubRouter));
            m
        };
        assert_eq!(
            forward_manager.request_body_policy(),
            BodyPolicy::ForwardCapable
        );

        let manager = test_gateway(false);
        assert_eq!(
            manager.request_body_policy(),
            BodyPolicy::MustBuffer("stub")
        );

        let pd_manager = {
            let mut m = Gateway::new(Arc::new(WorkerRegistry::new()));
            m.enable_igw = false;
            let m = Arc::new(m);
            m.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
            m
        };
        assert_eq!(
            pd_manager.request_body_policy(),
            BodyPolicy::MustBuffer("pd")
        );

        let manager = test_gateway(false);
        manager.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        assert_eq!(
            manager.request_body_policy(),
            BodyPolicy::MustBuffer(REASON_MODEL_SELECTION)
        );
    }

    #[test]
    fn igw_body_policy_resolves_http_regular_only_when_every_worker_is_non_external_http_regular() {
        use smg_worker::identity::basic::BasicWorker;

        #[derive(Debug)]
        struct ForwardStubRouter;

        #[async_trait]
        impl RouterTrait for ForwardStubRouter {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn request_body_policy(&self) -> BodyPolicy {
                BodyPolicy::ForwardCapable
            }

            fn router_type(&self) -> &'static str {
                "stub_forward"
            }
        }

        assert_eq!(
            ROUTER_FAMILIES[HTTP_REGULAR_FAMILY].router,
            router_ids::HTTP_REGULAR
        );

        let igw_with = |workers: Vec<BasicWorker>| {
            let registry = Arc::new(WorkerRegistry::new());
            for worker in workers {
                registry.register(Arc::new(worker)).expect("register");
            }
            let mut m = Gateway::new(registry);
            m.enable_igw = true;
            let m = Arc::new(m);
            m.register_router(router_ids::HTTP_REGULAR, Arc::new(ForwardStubRouter));
            m.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
            m
        };

        let http_named = || {
            BasicWorkerBuilder::new("http://10.0.0.1:8000")
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new("m"))
                .build()
        };
        let http_untagged = || {
            BasicWorkerBuilder::new("http://10.0.0.2:8000")
                .connection_mode(ConnectionMode::Http)
                .build()
        };
        let grpc_regular = || {
            BasicWorkerBuilder::new("grpc://10.0.0.3:8000")
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .build()
        };
        let http_prefill = || {
            BasicWorkerBuilder::new("http://10.0.0.4:8000")
                .connection_mode(ConnectionMode::Http)
                .worker_type(WorkerType::Prefill)
                .model(ModelCard::new("m"))
                .build()
        };
        let external = || {
            BasicWorkerBuilder::new("https://api.example.com")
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("m"))
                .build()
        };

        let empty = igw_with(vec![]);
        assert_eq!(
            empty.request_body_policy(),
            BodyPolicy::MustBuffer(REASON_MODEL_SELECTION)
        );
        assert!(empty
            .forward_capable_router("/v1/chat/completions")
            .is_err());

        let named_only = igw_with(vec![http_named()]);
        assert_eq!(named_only.request_body_policy(), BodyPolicy::ForwardCapable);
        assert!(named_only
            .forward_capable_router("/v1/chat/completions")
            .is_ok());
        assert!(named_only.forward_capable_router("/generate").is_ok());

        // Untagged-only IGW fleet: chat streams, but `/generate` buffers so
        // `route_generate` can still reject model-less requests with `missing_model`.
        let untagged_only = igw_with(vec![http_untagged()]);
        assert_eq!(
            untagged_only.request_body_policy(),
            BodyPolicy::ForwardCapable
        );
        assert!(untagged_only
            .forward_capable_router("/v1/chat/completions")
            .is_ok());
        assert_eq!(
            untagged_only.forward_capable_router("/generate").err(),
            Some(REASON_MODEL_SELECTION)
        );

        for mixed in [
            vec![http_named(), grpc_regular()],
            vec![http_named(), http_prefill()],
            vec![http_named(), external()],
            vec![external()],
            vec![grpc_regular()],
        ] {
            let gw = igw_with(mixed);
            assert_eq!(
                gw.request_body_policy(),
                BodyPolicy::MustBuffer(REASON_MODEL_SELECTION)
            );
            assert_eq!(
                gw.forward_capable_router("/v1/chat/completions").err(),
                Some(REASON_MODEL_SELECTION)
            );
        }
    }

    fn test_tenant_meta() -> TenantRequestMeta {
        RouteRequestMeta::new(TenantKey::from("test-tenant"))
    }

    fn body<T: serde::de::DeserializeOwned>(json: serde_json::Value) -> T {
        serde_json::from_value(json).expect("a request body")
    }

    /// With no router registered, each answer the gateway gives on its own is
    /// the JSON error object: a 503 `no_routers` where it has no router to
    /// ask, a 404 `no_router` where no router serves the request's model,
    /// with the endpoint's own message or the shared one.
    #[tokio::test]
    async fn a_gateway_without_routers_answers_the_json_error_object() {
        use serde_json::json;

        let gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
        let meta = test_tenant_meta();
        let empty = || Request::new(Body::empty());
        let unavailable = [
            (
                gateway.health_generate(empty()).await,
                "No routers with healthy workers available",
            ),
            (
                gateway.get_server_info(empty()).await,
                "No routers available",
            ),
            (
                gateway.get_model_info(empty()).await,
                "No routers available",
            ),
        ];
        for (answer, message) in unavailable {
            assert_eq!(
                error_shape(answer).await,
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "no_routers".to_owned(),
                    message.to_owned()
                )
            );
        }
        let not_found = [
            (
                gateway
                    .route_responses(None, &meta, body(json!({"model": "m", "input": "hi"})), "m")
                    .await,
                "No router available to handle responses request",
            ),
            (
                gateway
                    .route_interactions(None, &meta, body(json!({"input": "hi"})), Some("m"))
                    .await,
                "No router available to handle interactions request",
            ),
            (
                gateway.cancel_response(None, &meta, "resp_1").await,
                "No router available to cancel response 'resp_1'",
            ),
            (
                gateway
                    .route_rerank(
                        None,
                        &meta,
                        body(json!({"query": "q", "documents": ["d"], "model": "m"})),
                        "m",
                    )
                    .await,
                "No router available for rerank request",
            ),
            (
                gateway
                    .route_realtime_session(None, None, &body(json!({"type": "realtime"})))
                    .await,
                "No router available for realtime session request",
            ),
            (
                gateway
                    .route_realtime_client_secret(
                        None,
                        None,
                        &body(json!({"session": {"type": "realtime"}})),
                    )
                    .await,
                "No router available for realtime client secret request",
            ),
            (
                gateway
                    .route_realtime_transcription_session(
                        None,
                        None,
                        &body(json!({"type": "transcription"})),
                    )
                    .await,
                "No router available for realtime transcription request",
            ),
            (
                gateway.route_realtime_ws(empty(), "m").await,
                "No router available for realtime WebSocket request",
            ),
            (
                gateway.route_realtime_webrtc(empty(), "m").await,
                "No router available for realtime WebRTC request",
            ),
            (
                gateway
                    .route_chat(
                        None,
                        &meta,
                        Arc::new(body(
                            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
                        )),
                        "m",
                    )
                    .await,
                "No router available for this request",
            ),
            (
                gateway
                    .route_completion(
                        None,
                        &meta,
                        body(json!({"model": "m", "prompt": "hi"})),
                        "m",
                    )
                    .await,
                "No router available for this request",
            ),
            (
                gateway
                    .route_generate(None, &meta, body(json!({"model": "m", "text": "hi"})), "m")
                    .await,
                "No router available for this request",
            ),
            (
                gateway
                    .route_embeddings(None, &meta, body(json!({"model": "m", "input": "hi"})), "m")
                    .await,
                "No router available for this request",
            ),
            (
                gateway
                    .route_classify(None, &meta, body(json!({"model": "m", "input": "hi"})), "m")
                    .await,
                "No router available for this request",
            ),
            (
                gateway
                    .route_messages(
                        None,
                        &meta,
                        Arc::new(body(json!({
                            "model": "m", "max_tokens": 16,
                            "messages": [{"role": "user", "content": "hi"}]
                        }))),
                        "m",
                    )
                    .await,
                "No router available for this request",
            ),
            (
                gateway
                    .route_messages_count_tokens(
                        None,
                        &meta,
                        body(
                            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
                        ),
                        "m",
                    )
                    .await,
                "No router available for this request",
            ),
        ];
        for (answer, message) in not_found {
            assert_eq!(
                error_shape(answer).await,
                (
                    StatusCode::NOT_FOUND,
                    "no_router".to_owned(),
                    message.to_owned()
                )
            );
        }
    }

    #[derive(Debug)]
    struct DecisionsStubRouter;

    #[async_trait]
    impl RouterTrait for DecisionsStubRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn route_decisions(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: DecisionsRequest,
            _model_id: &str,
        ) -> Response {
            StatusCode::OK.into_response()
        }

        fn router_type(&self) -> &'static str {
            "decisions"
        }
    }

    async fn decision_status(gateway: &Gateway, model: &str) -> StatusCode {
        let body = serde_json::from_value(serde_json::json!({
            "model": model, "input": "evidence",
            "questions": [{"type": "predicate", "instructions": "Is it evidence?"}]
        }))
        .unwrap();
        gateway
            .route_decisions(None, &test_tenant_meta(), body, model)
            .await
            .status()
    }

    /// A gateway over a mixed fleet: `http_regular` as the HTTP regular router,
    /// stubs as the PD and gRPC routers (the gRPC one the default), and five
    /// workers serving `m` with the alias `alias` (an HTTP regular one unless
    /// `has_http_regular` is false, HTTP prefill and decode ones, a gRPC and a
    /// ZMQ regular one).
    fn mixed_fleet_gateway(
        http_regular: Arc<dyn RouterTrait>,
        has_http_regular: bool,
    ) -> Arc<Gateway> {
        let gateway = test_gateway(true);
        gateway.register_router(router_ids::HTTP_REGULAR, http_regular);
        gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(PdStubRouter));
        gateway.set_default_router(router_ids::GRPC_REGULAR);
        let workers = [
            (ConnectionMode::Http, WorkerType::Regular),
            (ConnectionMode::Http, WorkerType::Prefill),
            (ConnectionMode::Http, WorkerType::Decode),
            (ConnectionMode::Grpc, WorkerType::Regular),
            (ConnectionMode::Zmq, WorkerType::Regular),
        ];
        for (index, (mode, role)) in workers.into_iter().enumerate() {
            if index == 0 && !has_http_regular {
                continue;
            }
            gateway
                .worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(format!("http://worker-{index}:8080"))
                        .connection_mode(mode)
                        .worker_type(role)
                        .model(ModelCard::new("m").with_alias("alias"))
                        .build(),
                ))
                .unwrap();
        }
        gateway
    }

    #[tokio::test]
    async fn decisions_use_only_regular_http_workers_in_mixed_fleets() {
        for has_http_regular in [true, false] {
            let gateway = mixed_fleet_gateway(Arc::new(DecisionsStubRouter), has_http_regular);
            let expected = if has_http_regular {
                StatusCode::OK
            } else {
                StatusCode::NOT_IMPLEMENTED
            };
            for _ in 0..32 {
                assert_eq!(decision_status(&gateway, "m").await, expected);
                assert_eq!(decision_status(&gateway, "alias").await, expected);
            }
            assert_eq!(
                decision_status(&gateway, "missing").await,
                StatusCode::NOT_FOUND
            );
        }
    }

    #[tokio::test]
    async fn decisions_use_regular_sglang_grpc_workers() {
        let gateway = test_gateway(true);
        gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(DecisionsStubRouter));
        gateway
            .worker_registry
            .register(Arc::new(
                BasicWorkerBuilder::new("grpc://worker:8080")
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .model(ModelCard::new("m").with_alias("alias"))
                    .build(),
            ))
            .unwrap();
        assert_eq!(decision_status(&gateway, "m").await, StatusCode::OK);
        assert_eq!(decision_status(&gateway, "alias").await, StatusCode::OK);
    }

    #[tokio::test]
    async fn decisions_respect_single_router_configuration() {
        let gateway = test_gateway(false);
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(DecisionsStubRouter));
        assert_eq!(decision_status(&gateway, "m").await, StatusCode::OK);
        gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        gateway.set_default_router(router_ids::HTTP_PD);
        assert_eq!(
            decision_status(&gateway, "m").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[derive(Debug)]
    struct SystemOneStubRouter;

    #[async_trait]
    impl RouterTrait for SystemOneStubRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn route_systemone(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            body: SystemOneRequest,
            model_id: &str,
        ) -> Response {
            assert_eq!(body.model, model_id);
            StatusCode::OK.into_response()
        }

        fn router_type(&self) -> &'static str {
            "systemone"
        }
    }

    async fn systemone_status(gateway: &Gateway, model: &str) -> StatusCode {
        let body = serde_json::from_value(serde_json::json!({
            "model": model,
            "state": {"ticket": "evidence"},
            "questions": {"evidence": {
                "type": "noul", "criteria": {"true": "Has evidence", "false": "No evidence"}
            }}
        }))
        .unwrap();
        gateway
            .route_systemone(None, &test_tenant_meta(), body, model)
            .await
            .status()
    }

    #[tokio::test]
    async fn systemone_uses_only_regular_http_workers_in_mixed_fleets() {
        for has_http_regular in [true, false] {
            let gateway = mixed_fleet_gateway(Arc::new(SystemOneStubRouter), has_http_regular);
            let expected = if has_http_regular {
                StatusCode::OK
            } else {
                StatusCode::NOT_IMPLEMENTED
            };
            for _ in 0..32 {
                assert_eq!(systemone_status(&gateway, "m").await, expected);
                assert_eq!(systemone_status(&gateway, "alias").await, expected);
            }
            for unregistered_model in ["missing", "jev-latest", UNKNOWN_MODEL_ID] {
                assert_eq!(
                    systemone_status(&gateway, unregistered_model).await,
                    StatusCode::NOT_FOUND
                );
            }
        }
    }

    #[tokio::test]
    async fn systemone_respects_single_router_configuration() {
        let gateway = test_gateway(false);
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(SystemOneStubRouter));
        assert_eq!(systemone_status(&gateway, "m").await, StatusCode::OK);
        assert_eq!(
            systemone_status(&gateway, UNKNOWN_MODEL_ID).await,
            StatusCode::NOT_FOUND
        );
        for unsupported_router in [router_ids::HTTP_PD, router_ids::GRPC_REGULAR] {
            gateway.register_router(unsupported_router.clone(), Arc::new(PdStubRouter));
            gateway.set_default_router(unsupported_router);
            assert_eq!(
                systemone_status(&gateway, "m").await,
                StatusCode::NOT_IMPLEMENTED
            );
        }
    }

    #[tokio::test]
    async fn systemone_requires_a_registered_regular_http_router() {
        let mut gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
        gateway.enable_igw = true;
        gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        gateway
            .worker_registry
            .register(Arc::new(
                BasicWorkerBuilder::new("http://worker:8080")
                    .model(ModelCard::new("m"))
                    .build(),
            ))
            .unwrap();
        assert_eq!(
            systemone_status(&gateway, "m").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    /// Counting needs a tokenizer, not a decode pool or a wire: a pool of any
    /// transport answers it, a disaggregated pool by its prefill workers
    /// alone, and a deployment of gRPC workers only (the common one) answers
    /// it from the gateway instead of reporting that no router exists. A
    /// model no pool serves goes to the default router, whose own answer is
    /// the 404 model_not_found (the gRPC router's tests cover it); only a
    /// gateway with no router at all answers the 404 itself.
    #[tokio::test]
    async fn count_tokens_is_served_by_every_pool() {
        let tenant = test_tenant_meta();
        let body = |model: &str| -> CountMessageTokensRequest {
            serde_json::from_value(serde_json::json!({
                "model": model, "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap()
        };
        for (mode, role, router_id) in [
            (
                ConnectionMode::Http,
                WorkerType::Regular,
                router_ids::HTTP_REGULAR,
            ),
            (
                ConnectionMode::Http,
                WorkerType::Prefill,
                router_ids::HTTP_PD,
            ),
            (
                ConnectionMode::Grpc,
                WorkerType::Regular,
                router_ids::GRPC_REGULAR,
            ),
            (
                ConnectionMode::Grpc,
                WorkerType::Prefill,
                router_ids::GRPC_PD,
            ),
        ] {
            let gateway = test_gateway(true);
            gateway.register_router(router_id.clone(), Arc::new(StubRouter));
            gateway
                .worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new("http://worker:8080")
                        .connection_mode(mode)
                        .worker_type(role)
                        .model(ModelCard::new("m"))
                        .build(),
                ))
                .unwrap();
            // The served model and an unknown one both reach the router
            // (the stub answers 200 to both); the unknown model's 404 is the
            // router's to give, never a 501 an Anthropic SDK would read as
            // "endpoint unsupported".
            for model in ["m", "missing"] {
                let response = gateway
                    .route_messages_count_tokens(None, &tenant, body(model), model)
                    .await;
                assert_eq!(response.status(), StatusCode::OK, "{router_id:?} {model}");
            }
        }

        let mut no_router = Gateway::new(Arc::new(WorkerRegistry::new()));
        no_router.enable_igw = true;
        let response = no_router
            .route_messages_count_tokens(None, &tenant, body("m"), "m")
            .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    /// A Messages router that answers with its own name, so a test can read
    /// which router the gateway chose.
    #[derive(Debug)]
    struct NamedMessagesRouter(&'static str);

    #[async_trait]
    impl RouterTrait for NamedMessagesRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn route_messages(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: Arc<CreateMessageRequest>,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, self.0).into_response()
        }

        fn router_type(&self) -> &'static str {
            self.0
        }
    }

    /// An HTTP router on the fleet-wide GET routes: it answers them itself
    /// (the real one proxies them to a worker), naming itself in the body so
    /// a test sees which router the gateway chose.
    #[derive(Debug)]
    struct HttpInfoRouter;

    #[async_trait]
    impl RouterTrait for HttpInfoRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn get_server_info(&self, _req: Request<Body>) -> Response {
            (StatusCode::OK, "http").into_response()
        }

        async fn get_model_info(&self, _req: Request<Body>) -> Response {
            (StatusCode::OK, "http").into_response()
        }

        fn router_type(&self) -> &'static str {
            "http"
        }
    }

    /// A gRPC router on the fleet-wide GET routes: like the real ones it
    /// overrides neither, so both answer the trait's `501` not implemented.
    #[derive(Debug)]
    struct GrpcInfoRouter;

    #[async_trait]
    impl RouterTrait for GrpcInfoRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn router_type(&self) -> &'static str {
            "grpc"
        }
    }

    /// A disaggregated HTTP router on the fleet-wide GET routes, naming
    /// itself as [`HttpInfoRouter`] does (the real one proxies them to a
    /// healthy prefill worker).
    #[derive(Debug)]
    struct PdInfoRouter;

    #[async_trait]
    impl RouterTrait for PdInfoRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn get_server_info(&self, _req: Request<Body>) -> Response {
            (StatusCode::OK, "pd").into_response()
        }

        async fn get_model_info(&self, _req: Request<Body>) -> Response {
            (StatusCode::OK, "pd").into_response()
        }

        fn router_type(&self) -> &'static str {
            "pd"
        }
    }

    async fn answered_by(answer: Response) -> (StatusCode, String) {
        let status = answer.status();
        let body = axum::body::to_bytes(answer.into_body(), usize::MAX)
            .await
            .expect("drain body");
        (
            status,
            String::from_utf8(body.to_vec()).expect("a router's answer"),
        )
    }

    /// The HTTP router's answer on an info route.
    fn http_answer() -> (StatusCode, String) {
        (StatusCode::OK, "http".to_string())
    }

    /// A gRPC router's answer on an info route: the trait's `501` under `code`.
    fn assert_not_implemented(answer: (StatusCode, String), code: &str) {
        assert_eq!(answer.0, StatusCode::NOT_IMPLEMENTED, "{}", answer.1);
        assert!(answer.1.contains(code), "{}", answer.1);
    }

    /// A multi-router gateway with the HTTP regular router mounted first (the
    /// default) and the gRPC regular router beside it.
    fn info_gateway() -> Arc<Gateway> {
        let gateway = test_gateway(true);
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(HttpInfoRouter));
        gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(GrpcInfoRouter));
        gateway
    }

    /// The fleet-wide GET routes go to a router of the fleet's workers: an
    /// HTTP router when one has workers, else the request draw. On a
    /// multi-router gateway whose workers are all on the gRPC wire the draw
    /// gives the gRPC router, so `/get_model_info` answers its `501` not
    /// implemented (the real gRPC routers' answer), as `/get_server_info`
    /// already did, not the default router's answer (the HTTP router, mounted
    /// first), which for a fleet with no HTTP worker reads as an outage
    /// (`no_workers`) on a fleet that is up. With no worker of any family the
    /// default router answers both.
    #[tokio::test]
    async fn the_model_info_route_goes_to_the_router_whose_family_has_the_workers() {
        let gateway = info_gateway();
        let empty = || Request::new(Body::empty());
        assert_eq!(
            answered_by(gateway.get_server_info(empty()).await).await,
            http_answer()
        );
        assert_eq!(
            answered_by(gateway.get_model_info(empty()).await).await,
            http_answer(),
            "no family has workers: the default router answers"
        );
        for url in ["grpc://w1:30000", "grpc://w2:30000"] {
            register_worker(&gateway, url, ConnectionMode::Grpc, WorkerType::Regular);
        }
        assert_not_implemented(
            answered_by(gateway.get_server_info(empty()).await).await,
            "server_info_not_implemented",
        );
        assert_not_implemented(
            answered_by(gateway.get_model_info(empty()).await).await,
            "model_info_not_implemented",
        );
    }

    /// A fleet on the HTTP wire keeps the HTTP router's answer on both routes:
    /// the proxied model info of an HTTP engine is unchanged by the pick.
    #[tokio::test]
    async fn the_model_info_route_stays_with_the_http_router_on_an_http_fleet() {
        let gateway = info_gateway();
        register_worker(
            &gateway,
            "http://w1:8000",
            ConnectionMode::Http,
            WorkerType::Regular,
        );
        let empty = || Request::new(Body::empty());
        assert_eq!(
            answered_by(gateway.get_server_info(empty()).await).await,
            http_answer()
        );
        assert_eq!(
            answered_by(gateway.get_model_info(empty()).await).await,
            http_answer()
        );
    }

    /// A fleet served over both wires answers both info routes from the HTTP
    /// router every time: the router that renders the info for a worker. The
    /// weighted draw of a request would give the gRPC router, which answers
    /// neither route, three calls in four on this fleet.
    #[tokio::test]
    async fn the_info_routes_answer_from_the_http_router_on_a_mixed_fleet() {
        let gateway = info_gateway();
        register_worker(
            &gateway,
            "http://w1:8000",
            ConnectionMode::Http,
            WorkerType::Regular,
        );
        for url in ["grpc://w2:30000", "grpc://w3:30000", "grpc://w4:30000"] {
            register_worker(&gateway, url, ConnectionMode::Grpc, WorkerType::Regular);
        }
        let empty = || Request::new(Body::empty());
        for call in 0..20 {
            assert_eq!(
                answered_by(gateway.get_server_info(empty()).await).await,
                http_answer(),
                "server info, call {call}"
            );
            assert_eq!(
                answered_by(gateway.get_model_info(empty()).await).await,
                http_answer(),
                "model info, call {call}"
            );
        }
    }

    /// An HTTP family whose pool has no healthy worker takes no part in the
    /// info draw: the routers' proxies read a healthy worker of their pool
    /// and answer `503` without one, an answer the other HTTP router would
    /// not have given. A ready regular worker beside a not-ready prefill
    /// worker (no decode) answers both routes from the regular router on
    /// every call, and the mirror from the disaggregated router; a draw by
    /// the pools' membership gave each router half the calls in both cases.
    #[tokio::test]
    async fn the_info_routes_skip_an_http_family_with_no_healthy_worker() {
        for (regular, prefill, expected) in [
            (WorkerStatus::Ready, WorkerStatus::NotReady, "http"),
            (WorkerStatus::NotReady, WorkerStatus::Ready, "pd"),
        ] {
            let gateway = info_gateway();
            gateway.register_router(router_ids::HTTP_PD, Arc::new(PdInfoRouter));
            register_worker_in(
                &gateway,
                "http://w1:8000",
                ConnectionMode::Http,
                WorkerType::Regular,
                regular,
            );
            register_worker_in(
                &gateway,
                "http://w2:8000",
                ConnectionMode::Http,
                WorkerType::Prefill,
                prefill,
            );
            let empty = || Request::new(Body::empty());
            let expected = (StatusCode::OK, expected.to_string());
            for call in 0..20 {
                assert_eq!(
                    answered_by(gateway.get_server_info(empty()).await).await,
                    expected,
                    "server info, call {call}, regular {regular:?}, prefill {prefill:?}"
                );
                assert_eq!(
                    answered_by(gateway.get_model_info(empty()).await).await,
                    expected,
                    "model info, call {call}, regular {regular:?}, prefill {prefill:?}"
                );
            }
        }
    }

    fn message_request(max_tokens: u32) -> CreateMessageRequest {
        serde_json::from_value(serde_json::json!({
            "model": "m", "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
    }

    /// A plain Messages request's task holds the request's pointer, never
    /// the request: the task is smaller than one request (it read 584
    /// bytes around a 488-byte request while the request came by value).
    #[test]
    fn a_plain_messages_task_holds_the_request_behind_its_pointer() {
        let gateway = test_gateway(true);
        let meta = test_tenant_meta();
        let task = gateway.route_messages(None, &meta, Arc::new(message_request(1)), "m");
        let task = size_of_val(&*task);
        let request = size_of::<CreateMessageRequest>();
        assert!(
            task < request,
            "the task is {task} bytes beside a request of {request}"
        );
    }

    /// The name of the router that answered a Messages request for `m`.
    async fn messages_router(gateway: &Gateway, max_tokens: u32) -> String {
        let response = gateway
            .route_messages(
                None,
                &test_tenant_meta(),
                Arc::new(message_request(max_tokens)),
                "m",
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    /// A worker of `role` on `mode`, registered ready: the state a worker
    /// past its health checks is in, the one the routers' proxies read.
    fn register_worker(gateway: &Gateway, url: &str, mode: ConnectionMode, role: WorkerType) {
        register_worker_in(gateway, url, mode, role, WorkerStatus::Ready);
    }

    fn register_worker_in(
        gateway: &Gateway,
        url: &str,
        mode: ConnectionMode,
        role: WorkerType,
        status: WorkerStatus,
    ) {
        gateway
            .worker_registry
            .register(Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(mode)
                    .worker_type(role)
                    .model(ModelCard::new("m"))
                    .status(status)
                    .build(),
            ))
            .unwrap();
    }

    /// `max_tokens: 0` goes to a router that renders the prompt itself (the
    /// gRPC families; the HTTP relay refuses the shape), so a model served
    /// over both wires gets the same answer however its workers are split,
    /// instead of one that follows the weighted draw; a disaggregated pool
    /// qualifies by its prefill pool. A model no gRPC pool serves takes the
    /// normal draw, and so does a positive `max_tokens`.
    #[tokio::test]
    async fn max_tokens_zero_goes_to_a_grpc_router_in_mixed_deployments() {
        let gateway = test_gateway(true);
        gateway.register_router(
            router_ids::HTTP_REGULAR,
            Arc::new(NamedMessagesRouter("http")),
        );
        gateway.register_router(
            router_ids::GRPC_REGULAR,
            Arc::new(NamedMessagesRouter("grpc")),
        );
        register_worker(
            &gateway,
            "grpc://worker-0:30000",
            ConnectionMode::Grpc,
            WorkerType::Regular,
        );
        for index in 1..=3 {
            register_worker(
                &gateway,
                &format!("http://worker-{index}:8080"),
                ConnectionMode::Http,
                WorkerType::Regular,
            );
        }
        let mut answered_by_grpc = 0;
        for _ in 0..16 {
            if messages_router(&gateway, 0).await == "grpc" {
                answered_by_grpc += 1;
            }
        }
        assert_eq!(
            answered_by_grpc, 16,
            "max_tokens: 0 followed the weighted draw between the routers"
        );
        assert!(["grpc", "http"].contains(&messages_router(&gateway, 1).await.as_str()));

        let gateway = test_gateway(true);
        gateway.register_router(
            router_ids::HTTP_REGULAR,
            Arc::new(NamedMessagesRouter("http")),
        );
        gateway.register_router(
            router_ids::GRPC_PD,
            Arc::new(NamedMessagesRouter("grpc-pd")),
        );
        register_worker(
            &gateway,
            "grpc://prefill:30000",
            ConnectionMode::Grpc,
            WorkerType::Prefill,
        );
        register_worker(
            &gateway,
            "grpc://decode:30000",
            ConnectionMode::Grpc,
            WorkerType::Decode,
        );
        for index in 1..=3 {
            register_worker(
                &gateway,
                &format!("http://worker-{index}:8080"),
                ConnectionMode::Http,
                WorkerType::Regular,
            );
        }
        for _ in 0..16 {
            assert_eq!(messages_router(&gateway, 0).await, "grpc-pd");
        }

        let gateway = test_gateway(true);
        gateway.register_router(
            router_ids::HTTP_REGULAR,
            Arc::new(NamedMessagesRouter("http")),
        );
        gateway.register_router(
            router_ids::GRPC_REGULAR,
            Arc::new(NamedMessagesRouter("grpc")),
        );
        register_worker(
            &gateway,
            "http://worker-1:8080",
            ConnectionMode::Http,
            WorkerType::Regular,
        );
        assert_eq!(messages_router(&gateway, 0).await, "http");

        let mut no_router = Gateway::new(Arc::new(WorkerRegistry::new()));
        no_router.enable_igw = true;
        let response = no_router
            .route_messages(None, &test_tenant_meta(), Arc::new(message_request(0)), "m")
            .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    fn generate_request_without_model() -> GenerateRequest {
        serde_json::from_value(serde_json::json!({ "text": "hello" })).unwrap()
    }

    /// Answers a generate request with the model it was handed and the model its
    /// forwarded body names, `-` for none.
    #[derive(Debug)]
    struct GenerateModelEchoRouter;

    #[async_trait]
    impl RouterTrait for GenerateModelEchoRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn route_generate(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            body: GenerateRequest,
            model_id: &str,
        ) -> Response {
            let forwarded = serde_json::to_value(&body).unwrap();
            let named = forwarded
                .get("model")
                .map_or_else(|| "-".to_string(), serde_json::Value::to_string);
            (StatusCode::OK, format!("{model_id}/{named}")).into_response()
        }

        fn router_type(&self) -> &'static str {
            "echo"
        }
    }

    /// Under IGW a model-less `/generate` takes the sole model; with no worker it
    /// is `no_available_workers`, else `missing_model`. `None` is an untagged worker.
    #[tokio::test]
    async fn igw_generate_without_a_model_takes_the_one_model_served() {
        let cases: [(&[Option<&str>], &str, StatusCode, &str); 7] = [
            (
                &[],
                UNKNOWN_MODEL_ID,
                StatusCode::SERVICE_UNAVAILABLE,
                "no_available_workers",
            ),
            (&[Some("m")], UNKNOWN_MODEL_ID, StatusCode::OK, "m/-"),
            (&[Some("m")], " ", StatusCode::OK, "m/-"),
            (
                &[Some("m"), Some("n")],
                UNKNOWN_MODEL_ID,
                StatusCode::BAD_REQUEST,
                "missing_model",
            ),
            (
                &[None],
                UNKNOWN_MODEL_ID,
                StatusCode::BAD_REQUEST,
                "missing_model",
            ),
            (&[Some("m"), None], UNKNOWN_MODEL_ID, StatusCode::OK, "m/-"),
            (
                &[Some("m"), Some("n"), None],
                UNKNOWN_MODEL_ID,
                StatusCode::BAD_REQUEST,
                "missing_model",
            ),
        ];
        for (models, asked, status, answer) in cases {
            let mut gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
            gateway.enable_igw = true;
            gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(GenerateModelEchoRouter));
            for (index, model) in models.iter().enumerate() {
                let mut worker = BasicWorkerBuilder::new(format!("http://worker-{index}:8080"))
                    .connection_mode(ConnectionMode::Http)
                    .status(WorkerStatus::Ready);
                if let Some(model) = model {
                    worker = worker.model(ModelCard::new(*model));
                }
                gateway
                    .worker_registry
                    .register(Arc::new(worker.build()))
                    .unwrap();
            }
            let mut request = generate_request_without_model();
            request.model = asked.to_string();

            let response = gateway
                .route_generate(None, &test_tenant_meta(), request.clone(), &request.model)
                .await;

            // A refusal answers with its code, a routed request with its models.
            let code = route_error::extract_error_code_from_response(&response).to_string();
            let (got_status, body) = answered_by(response).await;
            let got = if got_status.is_success() { body } else { code };
            assert_eq!(
                (got_status, got.as_str()),
                (status, answer),
                "served: {models:?}, asked: {asked:?}"
            );
        }
    }

    #[tokio::test]
    async fn single_router_generate_keeps_default_unknown_model_behavior() {
        let manager = test_gateway(false);
        let request = generate_request_without_model();

        assert_eq!(request.model, UNKNOWN_MODEL_ID);

        let response = manager
            .route_generate(None, &test_tenant_meta(), request.clone(), &request.model)
            .await;

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[test]
    fn weighted_routing_splits_40_pd_60_regular() {
        let registry = Arc::new(WorkerRegistry::new());

        let mut url_idx = 0;
        let mut add_workers = |wtype: WorkerType, count: usize| {
            for _ in 0..count {
                let mut labels = HashMap::new();
                labels.insert("model_id".to_string(), "model-x".to_string());
                let worker = BasicWorkerBuilder::new(format!("http://w{url_idx}:8080"))
                    .worker_type(wtype)
                    .connection_mode(ConnectionMode::Http)
                    .labels(labels)
                    .circuit_breaker_config(CircuitBreakerConfig::default())
                    .build();
                registry.register(Arc::new(worker)).unwrap();
                url_idx += 1;
            }
        };

        // Try adding 2 prefill, 2 decode workers, and 6 regular workers.
        // We should send 40% of traffic to PD and 60% to regular.
        add_workers(WorkerType::Prefill, 2);
        add_workers(WorkerType::Decode, 2);
        add_workers(WorkerType::Regular, 6);

        let mut manager = Gateway::new(registry);
        manager.enable_igw = true;
        let manager = Arc::new(manager);
        manager.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        manager.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));

        let n = 10_000;
        let pd_count = (0..n)
            .filter(|_| {
                manager
                    .select_router_for_request(Some("model-x"))
                    .map(|r| r.router_type() == "pd")
                    .unwrap_or(false)
            })
            .count();

        let pd_ratio = pd_count as f64 / n as f64;
        let expected = 0.4; // 4 PD workers / 10 total
        let tolerance = 0.05;
        assert!(
            (pd_ratio - expected).abs() < tolerance,
            "PD ratio {pd_ratio:.3} was outside expected {expected} ± {tolerance}",
        );
    }

    /// A disaggregated pair with one pool missing (the other restarting) is
    /// still that family's: the request goes to its router (the one of its
    /// wire), whose selection refuses it with the missing pool (a retryable
    /// 503), not to the default router, which answers that the model does
    /// not exist. With no pool of the model registered at all the default
    /// router's answer stands, and with a regular worker beside the
    /// incomplete pair the weights decide, as before.
    #[test]
    fn an_incomplete_disaggregated_pair_keeps_its_family_instead_of_the_default_router() {
        fn gateway_with(
            workers: &[(WorkerType, ConnectionMode)],
            families: &[(&RouterId, &'static str)],
        ) -> Arc<Gateway> {
            let registry = Arc::new(WorkerRegistry::new());
            for (idx, (worker_type, mode)) in workers.iter().enumerate() {
                let mut labels = HashMap::new();
                labels.insert("model_id".to_string(), "model-x".to_string());
                let worker = BasicWorkerBuilder::new(format!("http://worker{idx}:8080"))
                    .worker_type(*worker_type)
                    .connection_mode(*mode)
                    .labels(labels)
                    .circuit_breaker_config(CircuitBreakerConfig::default())
                    .build();
                registry.register(Arc::new(worker)).unwrap();
            }
            let mut manager = Gateway::new(registry);
            manager.enable_igw = true;
            let manager = Arc::new(manager);
            // The first router registered is the default one; the families
            // answer with their own names.
            manager.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
            for (id, name) in families {
                manager.register_router((*id).clone(), Arc::new(NamedMessagesRouter(name)));
            }
            manager
        }
        let both_pd = [
            (&router_ids::GRPC_PD, "grpc_pd"),
            (&router_ids::HTTP_PD, "http_pd"),
        ];
        let picked = |workers: &[(WorkerType, ConnectionMode)],
                      families: &[(&RouterId, &'static str)]| {
            gateway_with(workers, families)
                .select_router_for_request(Some("model-x"))
                .expect("a router")
                .router_type()
        };

        // Only the decode worker of a gRPC pair is registered (the prefill is
        // restarting): the gRPC PD router, not the default one.
        assert_eq!(
            picked(&[(WorkerType::Decode, ConnectionMode::Grpc)], &both_pd),
            "grpc_pd"
        );
        // Only the prefill worker: the same.
        assert_eq!(
            picked(&[(WorkerType::Prefill, ConnectionMode::Grpc)], &both_pd),
            "grpc_pd"
        );
        // An HTTP pair missing its prefill worker: the HTTP PD router, the one
        // that selects from the HTTP pools.
        assert_eq!(
            picked(&[(WorkerType::Decode, ConnectionMode::Http)], &both_pd),
            "http_pd"
        );
        // gRPC workers with only the EPD router mounted: the family's second id.
        assert_eq!(
            picked(
                &[(WorkerType::Decode, ConnectionMode::Grpc)],
                &[(&router_ids::GRPC_EPD, "grpc_epd")]
            ),
            "grpc_epd"
        );
        // An encode worker alone is the EPD family's: with no EPD router mounted
        // the default router answers (as for a model nobody serves, its
        // refusal counted and logged as regular traffic), never the PD
        // router; with one mounted (every router is, under IGW) the EPD
        // router, whose selection answers the incomplete set itself.
        assert_eq!(
            picked(&[(WorkerType::Encode, ConnectionMode::Grpc)], &both_pd),
            "stub"
        );
        let with_epd = [
            (&router_ids::GRPC_PD, "grpc_pd"),
            (&router_ids::HTTP_PD, "http_pd"),
            (&router_ids::GRPC_EPD, "grpc_epd"),
        ];
        assert_eq!(
            picked(&[(WorkerType::Encode, ConnectionMode::Grpc)], &with_epd),
            "grpc_epd"
        );
        // An encode worker beside a decode worker (the prefill missing): the EPD
        // family first when it is mounted, the PD family otherwise.
        assert_eq!(
            picked(
                &[
                    (WorkerType::Encode, ConnectionMode::Grpc),
                    (WorkerType::Decode, ConnectionMode::Grpc),
                ],
                &with_epd
            ),
            "grpc_epd"
        );
        assert_eq!(
            picked(
                &[
                    (WorkerType::Encode, ConnectionMode::Grpc),
                    (WorkerType::Decode, ConnectionMode::Grpc),
                ],
                &both_pd
            ),
            "grpc_pd"
        );
        // No worker of the model at all: the default router answers for a model
        // nobody serves.
        assert_eq!(picked(&[], &both_pd), "stub");
        // A regular worker beside the incomplete pair: the weights decide,
        // and the incomplete family has none.
        assert_eq!(
            picked(
                &[
                    (WorkerType::Decode, ConnectionMode::Grpc),
                    (WorkerType::Regular, ConnectionMode::Http),
                ],
                &both_pd
            ),
            "stub"
        );
    }

    #[test]
    fn weighted_routing_selects_epd_for_grpc_epd_workers() {
        let registry = Arc::new(WorkerRegistry::new());

        for (idx, wtype) in [WorkerType::Encode, WorkerType::Prefill, WorkerType::Decode]
            .into_iter()
            .enumerate()
        {
            let mut labels = HashMap::new();
            labels.insert("model_id".to_string(), "model-x".to_string());
            let worker = BasicWorkerBuilder::new(format!("http://epd-w{idx}:8080"))
                .worker_type(wtype)
                .connection_mode(ConnectionMode::Grpc)
                .labels(labels)
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }

        let mut manager = Gateway::new(registry);
        manager.enable_igw = true;
        let manager = Arc::new(manager);
        manager.register_router(router_ids::GRPC_PD, Arc::new(PdStubRouter));
        manager.register_router(router_ids::GRPC_EPD, Arc::new(EpdStubRouter));

        for _ in 0..100 {
            let router = manager
                .select_router_for_request(Some("model-x"))
                .expect("expected EPD router");

            assert_eq!(router.router_type(), "epd");
        }
    }

    #[test]
    fn a_worker_on_a_transport_the_family_cannot_use_does_not_count() {
        // A gRPC prefill worker and a ZMQ decode worker of a runtime whose
        // ZMQ wire carries no rendezvous: the gRPC PD family's pools leave it
        // out, so the fleet is not PD-ready and the
        // request must not be steered to a family that cannot select a pair.
        let registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, connection) in [
            (
                "grpc://prefill:8080",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
            ),
            ("zmq://decode:8080", WorkerType::Decode, ConnectionMode::Zmq),
            (
                "grpc://regular:8080",
                WorkerType::Regular,
                ConnectionMode::Grpc,
            ),
        ] {
            let worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .connection_mode(connection)
                .model(ModelCard::new("model-x"))
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }
        let mut gateway = Gateway::new(registry);
        gateway.enable_igw = true;
        let gateway = Arc::new(gateway);
        gateway.register_router(router_ids::GRPC_PD, Arc::new(PdStubRouter));
        gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(StubRouter));

        for _ in 0..50 {
            let router = gateway
                .select_router_for_request(Some("model-x"))
                .expect("the regular family serves the model");
            assert_eq!(router.router_type(), "stub");
        }
    }

    #[test]
    fn an_external_worker_sends_the_request_to_its_provider_router() {
        let registry = Arc::new(WorkerRegistry::new());
        let spec: openai_protocol::worker::WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": "https://api.anthropic.com",
            "runtime_type": "external",
            "provider": "anthropic",
            "models": [{"id": "claude-3-5-sonnet"}],
        }))
        .unwrap();
        let worker = BasicWorkerBuilder::from_spec(spec)
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .build();
        registry.register(Arc::new(worker)).unwrap();
        let mut gateway = Gateway::new(registry);
        gateway.enable_igw = true;
        let gateway = Arc::new(gateway);
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));

        // Without the provider router the request fails instead of falling
        // through to the self-hosted default.
        assert!(gateway
            .select_router_for_request(Some("claude-3-5-sonnet"))
            .is_none());

        gateway.register_router(router_ids::HTTP_ANTHROPIC, Arc::new(PdStubRouter));
        let router = gateway
            .select_router_for_request(Some("claude-3-5-sonnet"))
            .expect("the Anthropic router is mounted");
        assert_eq!(router.router_type(), "pd");
    }

    #[test]
    fn weighted_routing_accepts_model_alias() {
        let registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type) in [
            ("http://prefill:8080", WorkerType::Prefill),
            ("http://decode:8080", WorkerType::Decode),
        ] {
            let worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new("canonical-model").with_alias("model-alias"))
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }

        let mut manager = Gateway::new(registry);
        manager.enable_igw = true;
        let manager = Arc::new(manager);
        manager.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
        manager.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));

        let router = manager
            .select_router_for_request(Some("model-alias"))
            .expect("alias should select the PD router");
        assert_eq!(router.router_type(), "pd");
    }

    /// A router double that records the headers of each Messages request it
    /// is handed and answers 200 with an empty body.
    #[derive(Debug, Default)]
    struct HeaderRecordingRouter {
        seen: Mutex<Vec<Option<HeaderMap>>>,
    }

    #[async_trait]
    impl RouterTrait for HeaderRecordingRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn route_messages(
            &self,
            headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: Arc<CreateMessageRequest>,
            _model_id: &str,
        ) -> Response {
            self.seen.lock().unwrap().push(headers.cloned());
            StatusCode::OK.into_response()
        }

        fn router_type(&self) -> &'static str {
            "recording"
        }
    }

    impl HeaderRecordingRouter {
        /// The headers of the last request this router was handed.
        fn last_headers(&self) -> Option<HeaderMap> {
            self.seen
                .lock()
                .unwrap()
                .last()
                .expect("a request was routed")
                .clone()
        }

        /// The value under `name` on the last request this router was handed.
        fn last_header(&self, name: &str) -> Option<String> {
            let seen = self.seen.lock().unwrap();
            let headers = seen.last().expect("a request was routed").as_ref()?;
            let value = headers.get(name)?;
            Some(value.to_str().expect("a text key").to_string())
        }

        /// The routing key of the last request this router was handed.
        fn last_routing_key(&self) -> Option<String> {
            self.last_header("x-smg-routing-key")
        }
    }

    /// A gateway over one recording router, its policies built with the
    /// routing-key override on or off.
    fn recording_gateway(override_on: bool) -> (Gateway, Arc<HeaderRecordingRouter>) {
        recording_gateway_with(RoutingKeyOverrideConfig {
            enabled: override_on,
            ..Default::default()
        })
    }

    /// A gateway over one recording router, its policies built with the
    /// given routing-key override.
    fn recording_gateway_with(
        config: RoutingKeyOverrideConfig,
    ) -> (Gateway, Arc<HeaderRecordingRouter>) {
        let policies = PolicyRegistry::with_override(PolicyConfig::RoundRobin, config);
        let gateway =
            Gateway::new(Arc::new(WorkerRegistry::new())).with_policies(Arc::new(policies));
        let recorder = Arc::new(HeaderRecordingRouter::default());
        gateway.register_router(router_ids::HTTP_REGULAR, recorder.clone());
        gateway.set_default_router(router_ids::HTTP_REGULAR);
        (gateway, recorder)
    }

    /// Under the routing-key override a thread turn routes on its client's
    /// `rid` lineage, as a plain request does: the header carries the rid
    /// itself when the request set none, so placement's one strip gives the
    /// plain request's key, nested suffixes included; a rid over the header's
    /// byte cap goes as its derived key, which places one suffix coarser, and
    /// a nested rid crossing the cap mid-thread moves to that coarser key at
    /// the crossing; a header the client set wins; without the override, a
    /// client `rid` or a `thread`, nothing is added.
    #[tokio::test]
    async fn a_thread_turn_carries_its_client_lineage_as_the_routing_key_under_the_override() {
        use serde_json::json;

        let turn = |rid: serde_json::Value, thread: bool| -> CreateMessageRequest {
            let mut request = json!({
                "model": "m", "max_tokens": 8, "rid": rid,
                "messages": [{"role": "user", "content": "hi"}]
            });
            if thread {
                request["thread"] = json!({"type": "create"});
            }
            body(request)
        };
        let meta = test_tenant_meta();

        let (gateway, seen) = recording_gateway(true);
        let policies = gateway.policies.clone().expect("policies");
        let placed = |seen: &HeaderRecordingRouter| -> Option<String> {
            let headers = seen.last_headers()?;
            policies
                .sticky_header_key(Some(&headers))
                .map(str::to_string)
        };
        gateway
            .route_messages(None, &meta, Arc::new(turn(json!("conv_t2"), true)), "m")
            .await;
        assert_eq!(
            seen.last_routing_key().as_deref(),
            Some("conv_t2"),
            "the header carries the rid itself"
        );
        assert_eq!(
            placed(&seen).as_deref(),
            Some("conv"),
            "placed once stripped"
        );

        gateway
            .route_messages(None, &meta, Arc::new(turn(json!("conv_t1_t2"), true)), "m")
            .await;
        assert_eq!(
            placed(&seen).as_deref(),
            policies.derive_rid_key(Some("conv_t1_t2")),
            "a nested suffix keys as the plain request does"
        );
        assert_eq!(placed(&seen).as_deref(), Some("conv_t1"));

        let base = "a".repeat(ROUTING_KEY_HINT_MAX_BYTES - 3);
        let long = format!("{base}_t1_t2");
        gateway
            .route_messages(None, &meta, Arc::new(turn(json!(long), true)), "m")
            .await;
        assert_eq!(
            seen.last_routing_key().as_deref(),
            policies.derive_rid_key(Some(&long)),
            "a rid over the header's byte cap goes as its derived key"
        );
        assert_eq!(
            placed(&seen).as_deref(),
            Some(base.as_str()),
            "placed one suffix coarser than the plain request's key"
        );

        let near = "b".repeat(ROUTING_KEY_HINT_MAX_BYTES - 6);
        for (rid, key, why) in [
            (
                format!("{near}_t1_t9"),
                format!("{near}_t1"),
                "a nested rid at the cap goes whole and places once stripped",
            ),
            (
                format!("{near}_t1_t10"),
                near.clone(),
                "one byte over the cap, it moves to the coarser key",
            ),
        ] {
            gateway
                .route_messages(None, &meta, Arc::new(turn(json!(rid), true)), "m")
                .await;
            assert_eq!(placed(&seen).as_deref(), Some(key.as_str()), "{why}");
        }

        let mut mine = HeaderMap::new();
        mine.insert("x-smg-routing-key", "mine".parse().unwrap());
        gateway
            .route_messages(
                Some(&mine),
                &meta,
                Arc::new(turn(json!("conv_t2"), true)),
                "m",
            )
            .await;
        assert_eq!(placed(&seen).as_deref(), Some("mine"));

        gateway
            .route_messages(None, &meta, Arc::new(turn(json!(null), true)), "m")
            .await;
        assert_eq!(seen.last_routing_key(), None, "no client rid");

        gateway
            .route_messages(None, &meta, Arc::new(turn(json!("conv_t2"), false)), "m")
            .await;
        assert_eq!(seen.last_routing_key(), None, "a plain request");

        let (gateway, seen) = recording_gateway(false);
        gateway
            .route_messages(None, &meta, Arc::new(turn(json!("conv_t2"), true)), "m")
            .await;
        assert_eq!(seen.last_routing_key(), None, "the override off");
    }

    /// With several routing-key names configured, the thread layer sends the
    /// lineage key under the first, the one placement reads first; a client
    /// header under a later name still wins, since the request then carries a
    /// routing key already.
    #[tokio::test]
    async fn a_thread_turn_sends_its_lineage_key_under_the_first_configured_name() {
        use serde_json::json;

        let (gateway, seen) = recording_gateway_with(RoutingKeyOverrideConfig {
            enabled: true,
            headers: vec!["x-routing-key".to_string(), "x-smg-routing-key".to_string()],
            ..Default::default()
        });
        let policies = gateway.policies.clone().expect("policies");
        let meta = test_tenant_meta();
        let turn = || -> CreateMessageRequest {
            body(json!({
                "model": "m", "max_tokens": 8, "rid": "conv_t2",
                "thread": {"type": "create"},
                "messages": [{"role": "user", "content": "hi"}]
            }))
        };
        let placed = |seen: &HeaderRecordingRouter| -> Option<String> {
            let headers = seen.last_headers()?;
            policies
                .sticky_header_key(Some(&headers))
                .map(str::to_string)
        };

        gateway
            .route_messages(None, &meta, Arc::new(turn()), "m")
            .await;
        assert_eq!(
            seen.last_header("x-routing-key").as_deref(),
            Some("conv_t2"),
            "the key goes out under the first configured name"
        );
        assert_eq!(
            seen.last_header("x-smg-routing-key"),
            None,
            "nothing under the second"
        );
        let names: Vec<String> = seen
            .last_headers()
            .expect("the lineage headers")
            .keys()
            .map(|name| name.as_str().to_owned())
            .collect();
        assert_eq!(
            names,
            ["x-routing-key"],
            "the writer adds the configured name and no other: the loader vets that name"
        );
        assert_eq!(
            placed(&seen).as_deref(),
            Some("conv"),
            "placed once stripped"
        );

        let mut mine = HeaderMap::new();
        mine.insert("x-smg-routing-key", "mine".parse().unwrap());
        gateway
            .route_messages(Some(&mine), &meta, Arc::new(turn()), "m")
            .await;
        assert_eq!(
            seen.last_header("x-routing-key"),
            None,
            "a client header under the second name wins: nothing is added under the first"
        );
        assert_eq!(placed(&seen).as_deref(), Some("mine"));
    }
}
