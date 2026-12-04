//! The gateway: one router-shaped front that owns the family routers and
//! hands each request to the one whose workers serve the model.
//!
//! In single-router mode every request goes to the one router the config
//! built. In IGW mode the choice is made per request from the model's
//! routing snapshot: an external worker sends the request to the provider
//! router that takes it; otherwise the family routers are weighted by the
//! workers that can serve in the pools they would select from, so traffic
//! can migrate between HTTP and gRPC and between regular and disaggregated
//! fleets gradually.

mod lora;

use std::{
    cell::OnceCell,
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
use dashmap::{mapref::entry::Entry, DashMap};
use llm_multimodal::ModelRegistry;
use llm_tokenizer::{registry::TokenizerRegistry, TokenizerTrait};
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    common::{CachePartition, GenerationRequest},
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
    worker::{MmProcessingMode, ProviderType},
    UNKNOWN_MODEL_ID,
};
use serde_json::{Map, Value};
use smg_data_connector::MemoryConfig;
use smg_external_router::spec_for_provider;
use smg_worker::identity::basic::{ConnectionMode, Worker};
use tokio::runtime::Handle;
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
            overload::{
                routable_but_for_overload, routable_but_for_veto, vetoed_by_overload_alone,
            },
            pair_index::PdWire,
            snapshot::{ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        error as route_error,
        factory::{router_ids, RouterId},
        grpc::{
            common::stages::{
                cache_partition::{unforwarded_partition, CachePartitionDemand},
                decode_takes_vision, encode_handoff_carries, encode_handoff_takes_refs,
                encodes_for, engine_binds_encode_plan, uses_overloaded_encoders,
            },
            multimodal::{
                media_plan_chat, media_plan_messages, media_refs_pipeline_pin_of, mm_settings,
                model_has_router_spec, model_media_carries_mrope_grids, worker_language_model_only,
                HintsOutcome, MediaHints, MediaPlan, MultimodalConfigRegistry,
                MultimodalModelConfig, PixelMedia,
            },
            regular::stages::{
                decisions::supports_worker as supports_decisions_worker,
                generate::refuses_media as grpc_generate_refuses_media,
            },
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
/// and between regular and disaggregated workers by moving workers. When a
/// model has more than one family, only the workers that can serve count
/// ([`Gateway::draw_family`]). The gRPC PD family stands aside while the EPD
/// family has registered workers: a fleet with encode workers is served as
/// EPD.
struct RouterFamily {
    router: RouterId,
    /// The transport of the family's router. A gRPC router refuses a
    /// generate request with media.
    transport: ConnectionMode,
    pools: &'static [RoutingPool],
    /// The wire a PD or EPD family pairs its prefill and decode workers on;
    /// `None` for a regular family.
    wire: Option<PdWire>,
    /// The encode pool of an EPD family: a request with media needs a worker
    /// there, a text request does not.
    encode: Option<RoutingPool>,
    /// A family whose weight takes this one's place.
    shadowed_by: Option<RouterId>,
}

/// The families in the order the weighted pick walks them. A family's shadow
/// is judged on the shadowing family's own pools and router, not on the order
/// of this table.
const ROUTER_FAMILIES: [RouterFamily; 5] = [
    RouterFamily {
        router: router_ids::GRPC_EPD,
        transport: ConnectionMode::Grpc,
        pools: &[
            RoutingPool::GrpcEncode,
            RoutingPool::GrpcPrefill,
            RoutingPool::GrpcDecode,
        ],
        wire: Some(PdWire::Grpc),
        encode: Some(RoutingPool::GrpcEncode),
        shadowed_by: None,
    },
    RouterFamily {
        router: router_ids::GRPC_PD,
        transport: ConnectionMode::Grpc,
        pools: &[RoutingPool::GrpcPrefill, RoutingPool::GrpcDecode],
        wire: Some(PdWire::Grpc),
        encode: None,
        shadowed_by: Some(router_ids::GRPC_EPD),
    },
    RouterFamily {
        router: router_ids::HTTP_PD,
        transport: ConnectionMode::Http,
        pools: &[RoutingPool::HttpPrefill, RoutingPool::HttpDecode],
        wire: Some(PdWire::Http),
        encode: None,
        shadowed_by: None,
    },
    RouterFamily {
        router: router_ids::GRPC_REGULAR,
        transport: ConnectionMode::Grpc,
        pools: &[RoutingPool::GrpcPipelineRegular],
        wire: None,
        encode: None,
        shadowed_by: None,
    },
    RouterFamily {
        router: router_ids::HTTP_REGULAR,
        transport: ConnectionMode::Http,
        pools: &[RoutingPool::HttpRegular],
        wire: None,
        encode: None,
        shadowed_by: None,
    },
];

/// What a request needs of the router families, mostly of the EPD family.
/// The EPD router serves only the chat, generate, completion and Messages
/// routes. Every gRPC router refuses a generate request with media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EpdDemand {
    /// The EPD router refuses the request, for example on the responses
    /// route: the family takes no request.
    Refused,
    /// Every gRPC router refuses the request, for example a generate request
    /// with media, or an embedding request with a cache salt or extra key:
    /// only an HTTP family takes it. The EPD family is a gRPC family, so it
    /// takes none either.
    GrpcRefused,
    /// A request with no media item: a prefill and decode pair.
    Pair,
    /// A request with a media item (an image, audio or video): a pair, and
    /// an encode worker for it. The EPD router sends each media item to an
    /// encode worker. With an image or a video (`pixels`), that worker
    /// needs a vision encoder. The handoff to that worker must carry the
    /// request's `samples` ([`encode_handoff_carries`]). Under
    /// `--mm-processing worker`, the `hints` of the items tell if the router
    /// forwards the media as references ([`MediaHints`]).
    PairAndEncoder {
        pixels: PixelMedia,
        samples: u32,
        hints: MediaHints,
    },
}

impl EpdDemand {
    /// The demand of a chat request, whose media and samples are read as
    /// the gRPC chat pipeline reads them. A chat request with a LoRA adapter
    /// can run on SGLang alone.
    fn of_chat(request: &ChatCompletionRequest) -> Self {
        let plan = media_plan_chat(&request.messages, &request.other);
        Self::of_plan(&plan, request.choices(), request.lora_path.is_some())
    }

    /// The demand of a Messages request, whose media is read as the gRPC
    /// Messages pipeline reads it. A Messages request has one sample.
    fn of_messages(request: &CreateMessageRequest) -> Self {
        Self::of_plan(&media_plan_messages(&request.messages), 1, false)
    }

    /// The demand of a generate request. The gRPC generate pipeline sends
    /// no media, so the gRPC routers refuse a request with media
    /// ([`grpc_generate_refuses_media`]).
    fn of_generate(request: &GenerateRequest) -> Self {
        if grpc_generate_refuses_media(request) {
            Self::GrpcRefused
        } else {
            Self::Pair
        }
    }

    /// The demand of an embedding, classify or decisions request, whose
    /// passthrough map is `body`. The EPD router refuses these routes. The
    /// gRPC wire forwards no cache partition field on them, so every gRPC
    /// router refuses a request that carries one ([`unforwarded_partition`]).
    fn of_unforwarded(body: &Map<String, Value>) -> Self {
        if unforwarded_partition(body).any() {
            Self::GrpcRefused
        } else {
            Self::Refused
        }
    }

    /// The `registered` weights of the families that take the request: the
    /// EPD family takes none on a route its router refuses, and no gRPC
    /// family takes a request that every gRPC router refuses.
    fn admit(self, registered: &[usize; ROUTER_FAMILIES.len()]) -> [usize; ROUTER_FAMILIES.len()] {
        let mut registered = *registered;
        for (weight, family) in registered.iter_mut().zip(&ROUTER_FAMILIES) {
            let refused = match self {
                Self::Refused => family.encode.is_some(),
                Self::GrpcRefused => family.transport == ConnectionMode::Grpc,
                Self::Pair | Self::PairAndEncoder { .. } => false,
            };
            if refused {
                *weight = 0;
            }
        }
        registered
    }

    /// The demand of a request whose media is `plan`, with `samples`
    /// samples, that can run on SGLang alone if `pins_sglang`. The draw
    /// reads no placeholder tokens of the model, so it reads the hints with
    /// the pipeline pin of the plan alone ([`media_refs_pipeline_pin_of`]).
    fn of_plan(plan: &MediaPlan, samples: u32, pins_sglang: bool) -> Self {
        if plan.is_empty() {
            Self::Pair
        } else {
            Self::PairAndEncoder {
                pixels: PixelMedia::of_plan(plan),
                samples,
                hints: MediaHints::of(plan, media_refs_pipeline_pin_of(plan), pins_sglang),
            }
        }
    }
}

/// Whether `worker` of `pool` gives the request's cache partition fields
/// (`partition`) to its engine, where its router needs that. A gRPC router
/// refuses a request if no prefill, decode or regular worker that it can
/// select gives them ([`CachePartitionDemand::met_by`]). An encode worker
/// takes no field. An HTTP router sends the fields in the request body.
fn gives_partition(
    partition: CachePartitionDemand,
    pool: RoutingPool,
    worker: &dyn Worker,
) -> bool {
    match pool {
        RoutingPool::GrpcPipelineRegular | RoutingPool::GrpcPrefill | RoutingPool::GrpcDecode => {
            partition.met_by(worker)
        }
        RoutingPool::GrpcEncode
        | RoutingPool::HttpRegular
        | RoutingPool::HttpPrefill
        | RoutingPool::HttpDecode
        | RoutingPool::External => true,
    }
}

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
    /// What the draw reads to tell if a model's images and videos carry
    /// mRoPE grids; `None` where a gateway is built without it (tests).
    media_specs: Option<MediaSpecs>,
    /// Whether the gRPC routers hand on media to an SGLang encode worker
    /// as a prepared input. They turn it on only under
    /// `--epd-disaggregation --backend sglang`, which IGW mode does not
    /// take. Without it, the EPD router refuses a request with media on
    /// such a worker ([`encode_handoff_carries`]).
    prepared_input: bool,
    /// Whether the gRPC routers forward a request's media to the workers as
    /// references (`--mm-processing worker`).
    forwards_media_refs: bool,
}

/// The registries the gRPC pipeline finds a model's media spec in: its
/// tokenizer, its cached config, and the specs. The family draw reads them
/// to tell if a model's images and videos carry mRoPE grids, and loads a
/// config that is not cached.
struct MediaSpecs {
    tokenizers: Arc<TokenizerRegistry>,
    configs: Arc<MultimodalConfigRegistry>,
    specs: ModelRegistry,
    /// The config loads of the draw, by tokenizer id: a load that runs, or
    /// one that failed. A load that ends with the config cached leaves no
    /// entry.
    loads: Arc<DashMap<String, ConfigLoad>>,
}

/// A config load of the family draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConfigLoad {
    Running,
    Failed,
}

/// What the family draw knows of whether a request's images and videos
/// carry mRoPE grids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MediaGrids {
    /// The model's media spec tells.
    Known(bool),
    /// The model's config loads, so its spec cannot tell yet.
    Loading,
    /// The spec cannot tell, and the draw starts no load to change that:
    /// the gateway has no media specs, the model has no tokenizer entry, its
    /// config failed to load, or no spec matches the model.
    Unknown,
}

impl MediaGrids {
    /// Whether the draw takes the images and videos to carry grids. While
    /// the config loads, they do, and [`Gateway::draw_family`] checks if
    /// that changes its weights. If the spec cannot tell, they do not, as
    /// before, and the EPD router decides.
    fn assumed(self) -> bool {
        match self {
            Self::Known(grids) => grids,
            Self::Loading => true,
            Self::Unknown => false,
        }
    }
}

/// What the family draw reads of a model's media spec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecRead<T> {
    /// The answer read from the model's tokenizer and cached config.
    Read(T),
    /// The model's config loads, so the draw cannot read it yet.
    Loading,
    /// The draw cannot read the config, and starts no load to change that:
    /// the gateway has no media specs, the model has no tokenizer entry, or
    /// its config failed to load.
    Unknown,
}

impl MediaSpecs {
    /// What the draw knows of whether the `pixels` of a request to
    /// `model_id` carry mRoPE grids ([`model_media_carries_mrope_grids`]). If
    /// the model's config is not cached, this starts a load of it
    /// ([`Self::load_config`]).
    fn grids(&self, model_id: &str, pixels: PixelMedia) -> MediaGrids {
        let grids = self.read(model_id, |tokenizer, config| {
            model_media_carries_mrope_grids(&self.specs, model_id, tokenizer, config, pixels)
        });
        match grids {
            SpecRead::Read(grids) => grids.map_or(MediaGrids::Unknown, MediaGrids::Known),
            SpecRead::Loading => MediaGrids::Loading,
            SpecRead::Unknown => MediaGrids::Unknown,
        }
    }

    /// Whether the router's own pipeline has a media spec for `model_id`
    /// whose encoder input format the model's gRPC workers in `registry`
    /// read ([`model_has_router_spec`]). If the model's config is not
    /// cached, this starts a load of it ([`Self::load_config`]).
    fn router_spec(&self, registry: &WorkerRegistry, model_id: &str) -> SpecRead<bool> {
        self.read(model_id, |tokenizer, config| {
            model_has_router_spec(&self.specs, registry, model_id, tokenizer, config)
        })
    }

    /// `read` of the tokenizer and cached config of `model_id`, found as the
    /// gRPC pipeline finds them. If the config is not cached, this starts a
    /// load of it ([`Self::load_config`]).
    fn read<T>(
        &self,
        model_id: &str,
        read: impl FnOnce(&dyn TokenizerTrait, &MultimodalModelConfig) -> T,
    ) -> SpecRead<T> {
        let entry = self
            .tokenizers
            .get_by_name(model_id)
            .or_else(|| self.tokenizers.get_by_id(model_id));
        let Some(entry) = entry else {
            return SpecRead::Unknown;
        };
        let Some(config) = self.configs.get(&entry.id) else {
            return self.load_config(&entry.id, &entry.source);
        };
        SpecRead::Read(read(entry.tokenizer.as_ref(), &config))
    }

    /// Starts a load of the config of tokenizer `id` from `source`, as the
    /// gRPC pipeline loads it, unless a load of it runs or failed. Returns
    /// `Loading` while a load runs, and `Unknown` after a load failed or
    /// when no runtime can run one. The load runs in the background, so no
    /// request waits on it.
    fn load_config<T>(&self, id: &str, source: &str) -> SpecRead<T> {
        let load = match self.loads.get(id) {
            Some(load) => *load,
            None => {
                let Ok(runtime) = Handle::try_current() else {
                    return SpecRead::Unknown;
                };
                match self.loads.entry(id.to_string()) {
                    Entry::Occupied(load) => *load.get(),
                    Entry::Vacant(slot) => {
                        slot.insert(ConfigLoad::Running);
                        runtime.spawn(self.config_load(id.to_string(), source.to_string()));
                        ConfigLoad::Running
                    }
                }
            }
        };
        match load {
            ConfigLoad::Running => SpecRead::Loading,
            ConfigLoad::Failed => SpecRead::Unknown,
        }
    }

    /// The load of [`Self::load_config`]. A config that loads stays cached,
    /// where the draw and the gRPC pipeline read it. A load that fails is
    /// kept as failed, so the draw does not try again; a gRPC pipeline that
    /// prepares the model's media still loads the config itself.
    fn config_load(&self, id: String, source: String) -> impl Future<Output = ()> + 'static {
        let (tokenizers, configs, loads) = (
            Arc::clone(&self.tokenizers),
            Arc::clone(&self.configs),
            Arc::clone(&self.loads),
        );
        async move {
            let loaded = configs.get_or_load(&id, &source).await;
            // A tokenizer removed while its config loaded keeps neither.
            if tokenizers.get_by_id(&id).is_none() {
                configs.remove(&id);
                loads.remove(&id);
                return;
            }
            match loaded {
                Ok(_) => {
                    loads.remove(&id);
                }
                Err(error) => {
                    warn!(
                        tokenizer_id = %id,
                        error = %format!("{error:#}"),
                        "The family draw could not load the model's multimodal config; \
                         it takes the model's images and videos to carry no mRoPE grids"
                    );
                    // The failed loads of tokenizers removed since go too.
                    loads.retain(|id, _| tokenizers.get_by_id(id).is_some());
                    loads.insert(id, ConfigLoad::Failed);
                }
            }
        }
    }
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
            media_specs: None,
            prepared_input: false,
            forwards_media_refs: false,
        }
    }

    /// The gateway with the policies a thread turn's routing key is read
    /// through: the registry the routers select workers with.
    pub fn with_policies(mut self, policies: Arc<PolicyRegistry>) -> Self {
        self.policies = Some(policies);
        self
    }

    /// The gateway with the registries a model's media spec is found in, as
    /// the gRPC pipeline finds it.
    fn with_media_specs(
        mut self,
        tokenizers: Arc<TokenizerRegistry>,
        configs: Arc<MultimodalConfigRegistry>,
    ) -> Self {
        self.media_specs = Some(MediaSpecs {
            tokenizers,
            configs,
            specs: ModelRegistry::default(),
            loads: Arc::new(DashMap::new()),
        });
        self
    }

    /// What the draw knows of whether the `pixels` of a request to
    /// `model_id` carry mRoPE grids ([`MediaSpecs::grids`]).
    fn media_grids(&self, model_id: &str, pixels: PixelMedia) -> MediaGrids {
        self.media_specs
            .as_ref()
            .map_or(MediaGrids::Unknown, |media| media.grids(model_id, pixels))
    }

    /// What the draw reads of whether the router's own pipeline has a media
    /// spec for `model_id` ([`MediaSpecs::router_spec`]).
    fn router_spec(&self, model_id: &str) -> SpecRead<bool> {
        self.media_specs
            .as_ref()
            .map_or(SpecRead::Unknown, |media| {
                media.router_spec(&self.worker_registry, model_id)
            })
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
            .with_media_specs(
                Arc::clone(&app_context.tokenizer_registry),
                Arc::clone(&app_context.multimodal_config_registry),
            )
            .with_thread_bounds(&memory);
        gateway.enable_igw = config.router_config.enable_igw;
        // The gRPC routers read the flag from the same config.
        gateway.prepared_input = app_context.router_config.is_sglang_epd();
        gateway.forwards_media_refs = mm_settings().processing.value == MmProcessingMode::Worker;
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

    /// Draws the router for one request. `registered` holds each family's
    /// weight from its registered workers, in [`ROUTER_FAMILIES`] order.
    /// `epd` tells what an EPD family needs to take a request to `model_id`,
    /// and `takes` tells which workers of a pool can take it, such as the
    /// workers that give the request's cache partition fields to their
    /// engine ([`gives_partition`]).
    ///
    /// A router selects only from its own pools. If no worker there can
    /// serve, it refuses the request. So when more than one family has
    /// weight, a family weighs only its workers that can serve. A PD or EPD
    /// family gets weight only if a compatible prefill and decode pair can
    /// serve. An EPD family gets no weight on a route its router refuses. No
    /// gRPC family gets weight for a request that every gRPC router
    /// refuses, such as a generate request with media, or an embedding
    /// request with a cache salt or extra key. If no family takes the
    /// request, the registered weights decide, so a router of the model
    /// gives the refusal, not the default router.
    ///
    /// For a request with images or videos, a gRPC regular worker and the
    /// prefill worker of a gRPC PD pair must have a vision encoder. Their
    /// routers select no other worker for it.
    ///
    /// For a request with media, each worker of that pair also needs an
    /// encode worker that the EPD router can use: one that is available
    /// ([`Worker::is_available`]), has a vision encoder if the request needs
    /// vision, can encode for it ([`encodes_for`]), and has a handoff that
    /// carries the request ([`encode_handoff_carries`]). If the router
    /// forwards the media as references, the encode worker must take them
    /// ([`encode_handoff_takes_refs`]). A push handoff
    /// carries one sample. A prepared-input handoff needs the prepared-input
    /// adapter, which IGW mode does not turn on. The EPD router does
    /// not use a stalled encode worker. It uses an overloaded one only if
    /// overload shedding is off. Under Grand Central, it also needs that no
    /// encode worker of the model that takes the request is available
    /// ([`uses_overloaded_encoders`]). Under Grand Central, the
    /// policy spec in force must bind the model an encode plan
    /// ([`engine_binds_encode_plan`]). For a request that needs vision, the
    /// decode worker of the pair must also take mRoPE grids
    /// ([`decode_takes_vision`]) if the request's images or videos carry
    /// grids. The EPD router asks this of the prepared media.
    /// The draw runs before the request is prepared, so it asks the model's
    /// spec, for each of the two that the request carries
    /// ([`Self::media_grids`]). If the spec needs a config that is not cached,
    /// the draw starts a load of it in the background. While the load runs,
    /// the draw cannot tell if a decode worker that does not take grids can
    /// serve. If that changes the weights, each family that can serve gets
    /// its registered weight, as in a draw by registered workers: a stalled
    /// worker can serve, and the media carry no grids. If the spec cannot
    /// tell, the media carry no grids, as before. The draw asks the engine
    /// and the media specs by the model's canonical id, as a router does,
    /// because a request can name the model by an alias.
    ///
    /// A worker can serve if it is ready, permitted by the circuit breaker,
    /// and not stalled. If no family gets weight, a stalled worker can serve
    /// too, because a router uses a stalled worker when it has no other. If
    /// still no family gets weight, the registered weights decide, and the
    /// router drawn refuses the request.
    ///
    /// Overload does not remove weight. If it did, all requests of a busy
    /// family would move at once. They could move to an HTTP worker whose
    /// engine stopped, because that worker reports no load.
    ///
    /// When only one family has weight, the draw reads no worker.
    fn draw_family(
        &self,
        snapshot: &ModelWorkerSnapshot,
        registered: &[usize; ROUTER_FAMILIES.len()],
        model_id: &str,
        epd: EpdDemand,
        takes: impl Fn(RoutingPool, &dyn Worker) -> bool,
    ) -> Option<Arc<dyn RouterTrait>> {
        // With one family or none, the registered weights decide, as before,
        // and the draw reads no worker.
        if registered.iter().filter(|weight| **weight > 0).count() <= 1 {
            return self.pick_router_by_weights(registered);
        }
        // A router reads the model by its canonical id, not by the alias
        // that the request can name. So the draw asks the engine and the
        // media specs by that id too. It resolves the alias only if it asks.
        let canonical = OnceCell::new();
        let canonical_model_id = || {
            canonical
                .get_or_init(|| self.worker_registry.resolve_model_alias(model_id))
                .as_deref()
                .unwrap_or(model_id)
        };
        // The request's media, read before the rewrite below. The gRPC
        // regular and PD routers ask a vision encoder of their workers,
        // whatever the spec binds for the EPD family.
        let (pixels, samples, hints) = match epd {
            EpdDemand::PairAndEncoder {
                pixels,
                samples,
                hints,
            } => (pixels, samples, hints),
            EpdDemand::Refused | EpdDemand::GrpcRefused | EpdDemand::Pair => {
                (PixelMedia::default(), 1, MediaHints::None)
            }
        };
        let vision = pixels.any();
        // Under `--mm-processing worker`, the items' hints can keep the
        // gateway's own media pipeline (`MediaHints`). Preparation refuses
        // the request with `400` if that pipeline cannot serve it: it does
        // not preprocess a modality of the request, or it has no media spec
        // for the model. Every gRPC router prepares the request in the same
        // way, so then no gRPC family takes it.
        let hinted = if self.forwards_media_refs {
            hints.outcome(&self.worker_registry, canonical_model_id())
        } else {
            HintsOutcome::Forward
        };
        let spec =
            (hinted == HintsOutcome::Pipeline).then(|| self.router_spec(canonical_model_id()));
        let pipeline_refuses =
            hinted == HintsOutcome::Refused || spec == Some(SpecRead::Read(false));
        // Under Grand Central the EPD router refuses a request with media if
        // the policy spec in force binds the model no encode plan.
        let engine = self
            .policies
            .as_ref()
            .and_then(|policies| policies.engine());
        let epd = match epd {
            EpdDemand::PairAndEncoder { .. } if pipeline_refuses => EpdDemand::GrpcRefused,
            EpdDemand::PairAndEncoder { .. }
                if engine.is_some_and(|engine| {
                    !engine_binds_encode_plan(engine, canonical_model_id())
                }) =>
            {
                EpdDemand::Refused
            }
            epd => epd,
        };
        // A request that no family takes still goes to a family of the
        // model, whose router gives the refusal: a gRPC router's `400` for a
        // generate request with media, the EPD router's `501` on a route it
        // refuses. The default router would answer `404 model_not_found`.
        let admitted = epd.admit(registered);
        let registered = if admitted.iter().any(|weight| *weight > 0) {
            admitted
        } else {
            *registered
        };
        if registered.iter().filter(|weight| **weight > 0).count() <= 1 {
            return self.pick_router_by_weights(&registered);
        }
        let mode = self
            .policies
            .as_ref()
            .map(|policies| policies.pd_pairing_mode())
            .unwrap_or_default();
        // What the draw knows of whether the request's images and videos
        // carry mRoPE grids, read once and only for a decode worker that does
        // not take them.
        let grids = OnceCell::new();
        let media_grids = || *grids.get_or_init(|| self.media_grids(canonical_model_id(), pixels));
        let media = matches!(epd, EpdDemand::PairAndEncoder { .. });
        // Whether the EPD router forwards the request's media to the encode
        // worker as references. It does so under the prepared-input adapter,
        // and under `--mm-processing worker` if the items' hints do not keep
        // the gateway's own pipeline.
        let refs = media
            && (self.prepared_input
                || (self.forwards_media_refs && hinted == HintsOutcome::Forward));
        // Whether the EPD router uses an overloaded encode worker when it
        // has no other. Only a request with media asks.
        let overloaded = media
            && uses_overloaded_encoders(
                &self.worker_registry,
                self.policies.as_deref(),
                snapshot,
                vision,
                refs,
            );
        // Whether `pool` holds an encode worker that the EPD router can use
        // for `worker`. The EPD router has no fallback to a stalled encode
        // worker, so this does not change with the check.
        let has_encoder = |pool: RoutingPool, worker: &dyn Worker| {
            snapshot.pool(pool).iter().any(|encoder| {
                (encoder.is_available()
                    || (overloaded && vetoed_by_overload_alone(encoder.as_ref())))
                    && takes(pool, encoder.as_ref())
                    && encode_handoff_carries(
                        encoder.metadata().spec.runtime_type,
                        self.prepared_input,
                        samples,
                    )
                    && (!vision || !worker_language_model_only(encoder.as_ref()))
                    && (!refs || encode_handoff_takes_refs(encoder.as_ref()))
                    && encodes_for(encoder.as_ref(), worker)
            })
        };
        // The weights of the families whose workers `can_serve`.
        // `carries_grids` tells if the request's images or videos carry mRoPE
        // grids.
        let weights_of = |can_serve: fn(&dyn Worker) -> bool, carries_grids: &dyn Fn() -> bool| {
            // Whether `worker` of `pool` can serve, in a family whose encode
            // pool for the request is `encode`. A gRPC regular worker and the
            // prefill worker of a gRPC PD pair run the request's images and
            // videos themselves, so their routers select only a worker with a
            // vision encoder. An encode worker runs them in an EPD family.
            let serves =
                |pool: RoutingPool, encode: Option<RoutingPool>, worker: &Arc<dyn Worker>| {
                    let runs_vision = match pool {
                        RoutingPool::GrpcPipelineRegular => true,
                        RoutingPool::GrpcPrefill => encode.is_none(),
                        _ => false,
                    };
                    takes(pool, worker.as_ref())
                        && can_serve(worker.as_ref())
                        && (!vision || !runs_vision || !worker_language_model_only(worker.as_ref()))
                };
            // A pair serves if both of its workers can serve and, when
            // `encode` is given, each has an encode worker in that pool. With
            // `encode` and vision, the decode worker must also take mRoPE
            // grids if the request's images or videos carry them.
            let pair_serves = |wire: PdWire, encode: Option<RoutingPool>| {
                let side_serves = |pool: RoutingPool, worker: &Arc<dyn Worker>| {
                    serves(pool, encode, worker)
                        && encode.is_none_or(|encode| has_encoder(encode, worker.as_ref()))
                };
                let pairs = snapshot.pd_pairs(wire, mode);
                let (prefill_pool, decode_pool) = wire.pools();
                let decode_serves = |decode: &Arc<dyn Worker>| {
                    side_serves(decode_pool, decode)
                        && (encode.is_none()
                            || !vision
                            || decode_takes_vision(decode.as_ref())
                            || !carries_grids())
                };
                let mut prefills = pairs.prefill.iter().zip(&pairs.partners);
                prefills.any(|(prefill, decodes)| {
                    side_serves(prefill_pool, prefill) && decodes.iter().any(decode_serves)
                })
            };
            let mut weights = [0usize; ROUTER_FAMILIES.len()];
            for (i, family) in ROUTER_FAMILIES.iter().enumerate() {
                let encode = family
                    .encode
                    .filter(|_| matches!(epd, EpdDemand::PairAndEncoder { .. }));
                // A family with no registered weight stays at zero, so the
                // gRPC PD family stays behind the EPD family.
                let can_take =
                    registered[i] > 0 && family.wire.is_none_or(|wire| pair_serves(wire, encode));
                if !can_take {
                    continue;
                }
                weights[i] = family
                    .pools
                    .iter()
                    .map(|pool| {
                        let workers = snapshot.pool(*pool).iter();
                        workers
                            .filter(|worker| serves(*pool, encode, worker))
                            .count()
                    })
                    .sum();
            }
            weights
        };
        let checks: [fn(&dyn Worker) -> bool; 2] =
            [routable_but_for_overload, routable_but_for_veto];
        for can_serve in checks {
            let weights = weights_of(can_serve, &|| media_grids().assumed());
            // While the config loads, the draw cannot tell if a decode worker
            // that does not take grids can serve the media, or if the
            // gateway's own pipeline can serve a request whose hints keep it.
            // If that changes the weights, each family that can serve gets
            // its registered weight, so no more requests fail than in a draw
            // by registered workers. Here a stalled worker can serve, the
            // media carry no grids, and the pipeline serves the request.
            let grids_load = matches!(grids.get(), Some(MediaGrids::Loading))
                && weights != weights_of(can_serve, &|| false);
            let spec_load = spec == Some(SpecRead::Loading)
                && weights != EpdDemand::GrpcRefused.admit(&weights);
            if grids_load || spec_load {
                let serving = weights_of(routable_but_for_veto, &|| false);
                let shares: [usize; ROUTER_FAMILIES.len()] =
                    std::array::from_fn(|i| if serving[i] > 0 { registered[i] } else { 0 });
                return self
                    .pick_router_by_weights(&shares)
                    .or_else(|| self.pick_router_by_weights(&registered));
            }
            if let Some(router) = self.pick_router_by_weights(&weights) {
                return Some(router);
            }
        }
        self.pick_router_by_weights(&registered)
    }

    /// One router drawn with probability proportional to its family's
    /// weight, `weights` in [`ROUTER_FAMILIES`] order ([`Self::draw_family`]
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

    /// The router for `model_id` (the whole fleet when `None`), read from the
    /// model's routing snapshot: the pools are the same projections the
    /// routers select from, cached across requests, so a model with one
    /// family costs a few pool-length reads, not a walk over every worker. A
    /// model with more than one family reads each worker of its pools
    /// ([`Self::draw_family`]).
    ///
    /// An external worker sends the request to its provider's router. A
    /// disaggregated family is weighted only when both of its pools exist on
    /// the wire the family selects over, which is how a worker on a transport
    /// the family cannot use (ZMQ prefill or decode) no longer counts; a
    /// family with one pool missing takes the request only when no family
    /// has weight (see [`Self::incomplete_disaggregated_router`]).
    fn select_router_for_model(
        &self,
        model_id: Option<&str>,
        epd: EpdDemand,
        partition: CachePartitionDemand,
    ) -> Option<Arc<dyn RouterTrait>> {
        let snapshot = self
            .worker_registry
            .get_routing_snapshot(model_id.unwrap_or(UNKNOWN_MODEL_ID));
        if let Some(model) = model_id {
            if let Some(external) = snapshot.pool(RoutingPool::External).first() {
                return self.external_router_for(external.provider_for_model(model));
            }
        }
        let size = |pool: RoutingPool| snapshot.pool(pool).len();
        let registered = self.family_weights(size);
        let model = model_id.unwrap_or(UNKNOWN_MODEL_ID);
        let takes = |pool, worker: &dyn Worker| gives_partition(partition, pool, worker);
        self.draw_family(&snapshot, &registered, model, epd, takes)
            .or_else(|| {
                self.incomplete_disaggregated_router(
                    size(RoutingPool::GrpcEncode),
                    size(RoutingPool::GrpcPrefill) + size(RoutingPool::GrpcDecode),
                    size(RoutingPool::HttpPrefill) + size(RoutingPool::HttpDecode),
                )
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

    /// The router for a cancel. A cancel needs no worker of the family it
    /// goes to: a gRPC router cancels from the response store, and the HTTP
    /// router asks every worker. So the draw weighs the registered workers,
    /// not the workers that can serve. Otherwise a cancel would miss the
    /// router of its response every time while that router's workers cannot
    /// serve. The EPD router refuses a cancel, so the EPD family takes none.
    fn select_router_for_cancel(&self) -> Option<Arc<dyn RouterTrait>> {
        if !self.enable_igw {
            return self.select_router_for_request(None);
        }
        let snapshot = self.worker_registry.get_routing_snapshot(UNKNOWN_MODEL_ID);
        let registered = self.family_weights(|pool| snapshot.pool(pool).len());
        self.pick_router_by_weights(&EpdDemand::Refused.admit(&registered))
            .or_else(|| self.select_router_for_request(None))
    }

    /// Whether an external worker serves `model` through a provider router
    /// this build does not carry. Such a request must fail rather than fall
    /// through to a self-hosted router that would proxy it untranslated.
    fn external_router_missing(&self, model: &str) -> bool {
        self.worker_registry
            .get_routing_snapshot(model)
            .pool(RoutingPool::External)
            .iter()
            .any(|w| {
                self.external_router_for(w.provider_for_model(model))
                    .is_none()
            })
    }

    /// The demand of a request, read by `read` only in IGW mode. In
    /// single-router mode the default router takes every request, so the
    /// gateway reads no media.
    fn demand(&self, read: impl FnOnce() -> EpdDemand) -> EpdDemand {
        if self.enable_igw {
            read()
        } else {
            EpdDemand::Pair
        }
    }

    /// The cache partition fields of a request, read by `read` only in IGW
    /// mode, as [`Self::demand`] reads its media.
    fn partition<'a>(&self, read: impl FnOnce() -> CachePartition<'a>) -> CachePartitionDemand {
        if self.enable_igw {
            CachePartitionDemand::of(&read())
        } else {
            CachePartitionDemand::default()
        }
    }

    /// The router of an embedding or classify request to `model_id`, whose
    /// passthrough map is `body`. In IGW mode the draw reads its cache
    /// partition fields ([`EpdDemand::of_unforwarded`]).
    fn select_router_for_unforwarded(
        &self,
        model_id: &str,
        body: &Map<String, Value>,
    ) -> Option<Arc<dyn RouterTrait>> {
        let epd = if self.enable_igw {
            EpdDemand::of_unforwarded(body)
        } else {
            EpdDemand::Refused
        };
        self.select_router_for_demand(Some(model_id), epd, CachePartitionDemand::default())
    }

    fn requires_explicit_generate_model(&self, model_id: &str) -> bool {
        self.enable_igw && (model_id.trim().is_empty() || model_id == UNKNOWN_MODEL_ID)
    }

    /// The router that serves `model_id` on a route that the EPD router
    /// refuses, or the default router when the fleet gives no answer.
    pub fn select_router_for_request(
        &self,
        model_id: Option<&str>,
    ) -> Option<Arc<dyn RouterTrait>> {
        self.select_router_for_demand(
            model_id,
            EpdDemand::Refused,
            CachePartitionDemand::default(),
        )
    }

    /// [`Self::select_router_for_request`] for a request that needs `epd`
    /// of an EPD family, and whose workers on a gRPC family must give the
    /// `partition` fields to their engine. The chat, generate, completion
    /// and Messages routes use it, because the EPD router serves them. The
    /// embedding and classify routes use it too, for their cache partition
    /// fields ([`EpdDemand::of_unforwarded`]).
    fn select_router_for_demand(
        &self,
        model_id: Option<&str>,
        epd: EpdDemand,
        partition: CachePartitionDemand,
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

        let drawn = self.select_router_for_model(model_id, epd, partition);
        drawn.or_else(|| {
            if let Some(model) = model_id {
                if self.external_router_missing(model) {
                    warn!(
                        model = %model,
                        "No provider router compiled in for this model's external worker"
                    );
                    return None;
                }
            }
            self.default_router
                .load()
                .as_ref()
                .and_then(|default| default.router.clone())
        })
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
    /// engine. Any other request draws by its media.
    fn select_messages_router(
        &self,
        request: &CreateMessageRequest,
        model_id: &str,
    ) -> Option<Arc<dyn RouterTrait>> {
        if self.enable_igw && request.max_tokens == 0 {
            self.select_router_for_empty_message(model_id)
        } else {
            let epd = self.demand(|| EpdDemand::of_messages(request));
            let partition = self.partition(|| request.cache_partition());
            self.select_router_for_demand(Some(model_id), epd, partition)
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
        let response = match self.select_messages_router(&body, model_id) {
            Some(router) => {
                router
                    .route_messages(headers, tenant_meta, Arc::new(body), model_id)
                    .await
            }
            None => no_router(),
        };
        match turn {
            Some(turn) => self.threads.stored(turn, response).await,
            None => response,
        }
    }
}

#[async_trait]
impl RouterTrait for Gateway {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn request_body_policy(&self) -> BodyPolicy {
        if self.router_count() == 1 {
            if let Some(router) = self.select_router_for_request(None) {
                return router.request_body_policy();
            }
        }
        BodyPolicy::MustBuffer(REASON_MODEL_SELECTION)
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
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
        let miss = || route_error::service_unavailable("no_routers", "No routers available");
        Self::dispatch_to(
            self.select_router_for_fleet_info(),
            miss,
            |router| async move { router.get_server_info(req).await },
        )
        .await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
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
        body: GenerateRequest,
        model_id: &str,
    ) -> Response {
        if self.requires_explicit_generate_model(model_id) {
            return route_error::bad_request(
                "missing_model",
                "/generate requests must include a model when IGW routing is enabled",
            );
        }
        let router = self.select_router_for_adapter(
            model_id,
            body.lora_path.as_deref().or(body.lora_id.as_deref()),
            self.demand(|| EpdDemand::of_generate(&body)),
            self.partition(|| body.cache_partition()),
        );
        match router {
            Some(router) => {
                router
                    .route_generate(headers, tenant_meta, body, model_id)
                    .await
            }
            None => no_router(),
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
        let lora_model = match lora::normalize_model(
            &self.worker_registry,
            &mut request.model,
            &mut request.lora_path,
        ) {
            Ok(model) => model,
            Err(response) => return response,
        };
        let model_id = lora_model.as_deref().unwrap_or(model_id);
        let epd = self.demand(|| EpdDemand::of_chat(&body));
        let partition = self.partition(|| body.cache_partition());
        let router = if lora_model.is_some() {
            self.select_lora_router(model_id, epd, partition)
        } else {
            self.select_router_for_adapter(model_id, body.lora_path.as_deref(), epd, partition)
        };
        match router {
            Some(router) => {
                router
                    .route_chat(headers, tenant_meta, body, model_id)
                    .await
            }
            None => no_router(),
        }
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        mut body: CompletionRequest,
        model_id: &str,
    ) -> Response {
        let lora_model = match lora::normalize_model(
            &self.worker_registry,
            &mut body.model,
            &mut body.lora_path,
        ) {
            Ok(model) => model,
            Err(response) => return response,
        };
        let model_id = lora_model.as_deref().unwrap_or(model_id);
        // A completion request carries no media.
        let epd = EpdDemand::Pair;
        let partition = self.partition(|| body.cache_partition());
        let router = if lora_model.is_some() {
            self.select_lora_router(model_id, epd, partition)
        } else {
            self.select_router_for_adapter(model_id, body.lora_path.as_deref(), epd, partition)
        };
        match router {
            Some(router) => {
                router
                    .route_completion(headers, tenant_meta, body, model_id)
                    .await
            }
            None => no_router(),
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
        match self.select_messages_router(&body, model_id) {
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
        let miss = || {
            route_error::not_found(
                "no_router",
                format!("No router available to cancel response '{response_id}'"),
            )
        };
        Self::dispatch_to(self.select_router_for_cancel(), miss, |router| async move {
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
        let router = self.select_router_for_unforwarded(model_id, &body.other);
        Self::dispatch_to(router, no_router, |router| async move {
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
        let router = self.select_router_for_unforwarded(model_id, &body.other);
        Self::dispatch_to(router, no_router, |router| async move {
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
        let router = if self.enable_igw {
            let snapshot = self.worker_registry.get_routing_snapshot(model_id);
            if snapshot.is_empty() {
                return route_error::model_not_found(model_id);
            }
            // Weight only transports that can serve this endpoint. The gRPC
            // pipeline also filters its initial and retry worker selections.
            let takes = |pool: RoutingPool, worker: &dyn Worker| {
                pool == RoutingPool::HttpRegular || supports_decisions_worker(worker)
            };
            let size = |pool: RoutingPool| {
                let workers = snapshot.pool(pool).iter();
                workers
                    .filter(|worker| takes(pool, worker.as_ref()))
                    .count()
            };
            let http = size(RoutingPool::HttpRegular);
            let grpc = size(RoutingPool::GrpcPipelineRegular);
            if http == 0 && grpc == 0 {
                return route_error::not_implemented(
                    "decisions_not_supported",
                    "Decisions requires a regular HTTP or SGLang gRPC worker for this model",
                );
            }
            let weights = [0, 0, 0, grpc, http];
            let epd = EpdDemand::of_unforwarded(&body.other);
            self.draw_family(&snapshot, &weights, model_id, epd, takes)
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
        body: &RealtimeSessionCreateRequest,
    ) -> Response {
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available for realtime session request",
            )
        };
        let model = body.model.as_deref();
        self.dispatch(model, miss, |router| async move {
            router.route_realtime_session(headers, body).await
        })
        .await
    }

    async fn route_realtime_client_secret(
        &self,
        headers: Option<&HeaderMap>,
        body: &RealtimeClientSecretCreateRequest,
    ) -> Response {
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available for realtime client secret request",
            )
        };
        let model = body.session.model.as_deref();
        self.dispatch(model, miss, |router| async move {
            router.route_realtime_client_secret(headers, body).await
        })
        .await
    }

    async fn route_realtime_transcription_session(
        &self,
        headers: Option<&HeaderMap>,
        body: &RealtimeTranscriptionSessionCreateRequest,
    ) -> Response {
        let miss = || {
            route_error::not_found(
                "no_router",
                "No router available for realtime transcription request",
            )
        };
        let model = body.model.as_deref();
        self.dispatch(model, miss, |router| async move {
            router
                .route_realtime_transcription_session(headers, body)
                .await
        })
        .await
    }

    async fn route_realtime_ws(&self, req: Request<Body>, model: &str) -> Response {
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
mod tests {
    use std::{
        collections::{BTreeMap, HashMap},
        fmt::Debug,
        path::Path,
        time::Duration,
    };

    use async_trait::async_trait;
    use axum::{http::StatusCode, response::IntoResponse};
    use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig,
        identity::basic::{RuntimeType, WorkerType},
        labels::CACHE_PARTITION_FIELDS_LABEL,
        pd::pairing::PdPairingMode,
        runtime::StallReason,
    };

    use super::*;
    use crate::{
        config::types::{PolicyConfig, RoutingKeyOverrideConfig},
        middleware::{RouteRequestMeta, TenantKey},
        routers::{
            common::snapshot::WorkerRegistry,
            factory::router_ids,
            grpc::{
                backend_client::BasicWorkerBuilder,
                multimodal::{GATEWAY_PIPELINE_PROCESSOR, MM_ITEM_HINTS_LABEL, MM_PROCESSOR_LABEL},
            },
            tests::error_shape,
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

        let manager = test_gateway(true);
        manager.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        assert_eq!(
            manager.request_body_policy(),
            BodyPolicy::MustBuffer(REASON_MODEL_SELECTION)
        );
    }

    fn test_tenant_meta() -> TenantRequestMeta {
        RouteRequestMeta::new(TenantKey::from("test-tenant"))
    }

    fn body<T: serde::de::DeserializeOwned>(json: Value) -> T {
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
                    .route_realtime_session(None, &body(json!({"type": "realtime"})))
                    .await,
                "No router available for realtime session request",
            ),
            (
                gateway
                    .route_realtime_client_secret(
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

    /// A router that answers chat, completion, generate and Messages requests
    /// with its own name, so a test can read which router the gateway chose.
    #[derive(Debug)]
    struct NamedRouter(&'static str);

    #[async_trait]
    impl RouterTrait for NamedRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn route_chat(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: Arc<ChatCompletionRequest>,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, self.0).into_response()
        }

        async fn route_completion(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: CompletionRequest,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, self.0).into_response()
        }

        async fn route_generate(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: GenerateRequest,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, self.0).into_response()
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

        async fn route_embeddings(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: EmbeddingRequest,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, self.0).into_response()
        }

        async fn route_classify(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: ClassifyRequest,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, self.0).into_response()
        }

        async fn route_decisions(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: DecisionsRequest,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, self.0).into_response()
        }

        async fn route_responses(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: ResponsesRequest,
            _model_id: &str,
        ) -> Response {
            (StatusCode::OK, self.0).into_response()
        }

        async fn cancel_response(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _response_id: &str,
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
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(NamedRouter("http")));
        gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(NamedRouter("grpc")));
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
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(NamedRouter("http")));
        gateway.register_router(router_ids::GRPC_PD, Arc::new(NamedRouter("grpc-pd")));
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
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(NamedRouter("http")));
        gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(NamedRouter("grpc")));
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

    #[tokio::test]
    async fn igw_generate_rejects_default_unknown_model() {
        let manager = test_gateway(true);
        let request = generate_request_without_model();

        assert_eq!(request.model, UNKNOWN_MODEL_ID);

        let response = manager
            .route_generate(None, &test_tenant_meta(), request.clone(), &request.model)
            .await;

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            route_error::extract_error_code_from_response(&response),
            "missing_model"
        );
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
                manager.register_router((*id).clone(), Arc::new(NamedRouter(name)));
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
                .select_router_for_demand(
                    Some("model-x"),
                    EpdDemand::Pair,
                    CachePartitionDemand::default(),
                )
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

    /// The state of one test worker.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Serving {
        Yes,
        NotReady,
        CircuitOpen,
        Stalled,
        Overloaded,
    }

    /// A gateway with the five family routers, each named for its family,
    /// and one worker of model `m`, with the alias `alias`, for each entry.
    /// Each worker runs
    /// TokenSpeed, whose EPD form has an encode role, so an encode worker can
    /// encode for the prefill and decode workers.
    fn named_family_gateway(workers: &[(ConnectionMode, WorkerType, Serving)]) -> Arc<Gateway> {
        named_families_over(Gateway::new(Arc::new(WorkerRegistry::new())), workers)
    }

    /// [`named_family_gateway`] over `gateway`, which can carry policies.
    fn named_families_over(
        mut gateway: Gateway,
        workers: &[(ConnectionMode, WorkerType, Serving)],
    ) -> Arc<Gateway> {
        gateway.enable_igw = true;
        let gateway = Arc::new(gateway);
        for (id, name) in [
            (router_ids::GRPC_EPD, "grpc_epd"),
            (router_ids::GRPC_PD, "grpc_pd"),
            (router_ids::HTTP_PD, "http_pd"),
            (router_ids::GRPC_REGULAR, "grpc"),
            (router_ids::HTTP_REGULAR, "http"),
        ] {
            gateway.register_router(id, Arc::new(NamedRouter(name)));
        }
        for (index, (mode, role, serving)) in workers.iter().enumerate() {
            let url = format!("http://w{index}:8000");
            let status = match serving {
                Serving::NotReady => WorkerStatus::NotReady,
                Serving::Yes | Serving::CircuitOpen | Serving::Stalled | Serving::Overloaded => {
                    WorkerStatus::Ready
                }
            };
            gateway
                .worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(&url)
                        .connection_mode(*mode)
                        .worker_type(*role)
                        .runtime_type(RuntimeType::TokenSpeed)
                        .model(ModelCard::new("m").with_alias("alias"))
                        .status(status)
                        .build(),
                ))
                .unwrap();
            let worker = gateway.worker_registry.get_by_url(&url).unwrap();
            match serving {
                Serving::Yes | Serving::NotReady => {}
                Serving::CircuitOpen => {
                    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
                        worker.record_circuit_breaker_outcome(false);
                    }
                }
                Serving::Stalled => {
                    worker.set_stall(Some(StallReason::Unreachable));
                }
                Serving::Overloaded => {
                    worker.set_overloaded(true);
                }
            }
        }
        gateway
    }

    /// [`assert_drawn`] for a text request, over a [`named_family_gateway`]
    /// of `workers`.
    fn assert_shares(
        workers: &[(ConnectionMode, WorkerType, Serving)],
        expected: &[(&'static str, f64)],
    ) {
        let gateway = named_family_gateway(workers);
        assert_drawn(&gateway, EpdDemand::Pair, workers, expected);
    }

    /// The pixel media of a request with one image.
    const AN_IMAGE: PixelMedia = PixelMedia {
        images: true,
        videos: false,
    };

    /// The pixel media of a request with one video.
    const A_VIDEO: PixelMedia = PixelMedia {
        images: false,
        videos: true,
    };

    /// The demand of a request with media and one sample: an image if
    /// `vision`, audio if not.
    fn media_demand(vision: bool) -> EpdDemand {
        let pixels = if vision {
            AN_IMAGE
        } else {
            PixelMedia::default()
        };
        EpdDemand::PairAndEncoder {
            pixels,
            samples: 1,
            hints: MediaHints::None,
        }
    }

    /// Draws a router for a request to model `m` that needs `epd` many
    /// times. Asserts that only the `expected` families are drawn, each
    /// within 5 points of its share. `fleet` names the workers in the failure
    /// message.
    fn assert_drawn(
        gateway: &Gateway,
        epd: EpdDemand,
        fleet: impl Debug,
        expected: &[(&'static str, f64)],
    ) {
        assert_drawn_for(gateway, "m", epd, fleet, expected);
    }

    /// [`assert_drawn`] for a request that names the model `model`.
    fn assert_drawn_for(
        gateway: &Gateway,
        model: &str,
        epd: EpdDemand,
        fleet: impl Debug,
        expected: &[(&'static str, f64)],
    ) {
        let partition = CachePartitionDemand::default();
        assert_drawn_with(gateway, model, epd, partition, fleet, expected);
    }

    /// [`assert_drawn_for`] for a request whose workers on a gRPC family
    /// must give the `partition` fields to their engine.
    fn assert_drawn_with(
        gateway: &Gateway,
        model: &str,
        epd: EpdDemand,
        partition: CachePartitionDemand,
        fleet: impl Debug,
        expected: &[(&'static str, f64)],
    ) {
        const DRAWS: u32 = 10_000;
        const TOLERANCE: f64 = 0.05;
        let mut drawn = BTreeMap::<_, f64>::new();
        for _ in 0..DRAWS {
            let router = gateway
                .select_router_for_demand(Some(model), epd, partition)
                .expect("a family serves the model");
            *drawn.entry(router.router_type()).or_default() += 1.0 / f64::from(DRAWS);
        }
        let within = drawn.len() == expected.len()
            && expected.iter().all(|(family, share)| {
                drawn
                    .get(family)
                    .is_some_and(|drawn| (drawn - share).abs() < TOLERANCE)
            });
        assert!(
            within,
            "{epd:?}, {partition:?}, {fleet:?}: drew {drawn:?}, expected {expected:?}"
        );
    }

    const HTTP: ConnectionMode = ConnectionMode::Http;
    const GRPC: ConnectionMode = ConnectionMode::Grpc;

    /// A family with no worker that can serve gets no request while another
    /// family can serve, for each transport and each reason a worker cannot
    /// serve. A draw by registered workers gave it its share: all `503`s.
    #[test]
    fn a_family_with_no_worker_that_can_serve_takes_no_request() {
        use Serving::{CircuitOpen, NotReady, Stalled, Yes};
        use WorkerType::{Decode, Prefill, Regular};
        for down in [NotReady, CircuitOpen, Stalled] {
            for (live, dead, expected) in [(GRPC, HTTP, "grpc"), (HTTP, GRPC, "http")] {
                assert_shares(
                    &[
                        (live, Regular, Yes),
                        (dead, Regular, down),
                        (dead, Regular, down),
                    ],
                    &[(expected, 1.0)],
                );
            }
            // A PD family needs a worker that can serve on each side.
            for (prefill, decode) in [(down, Yes), (Yes, down)] {
                assert_shares(
                    &[
                        (GRPC, Regular, Yes),
                        (HTTP, Prefill, prefill),
                        (HTTP, Decode, decode),
                    ],
                    &[("grpc", 1.0)],
                );
            }
        }
    }

    /// Workers that cannot serve add no weight. So one live worker does not
    /// get the share of its whole pool.
    #[test]
    fn a_family_weighs_the_workers_that_can_serve() {
        use Serving::{NotReady, Yes};
        use WorkerType::Regular;
        // 4 HTTP workers, of which 1 can serve, and 1 gRPC worker.
        assert_shares(
            &[
                (HTTP, Regular, Yes),
                (HTTP, Regular, NotReady),
                (HTTP, Regular, NotReady),
                (HTTP, Regular, NotReady),
                (GRPC, Regular, Yes),
            ],
            &[("grpc", 0.5), ("http", 0.5)],
        );
    }

    /// An overloaded worker keeps its weight. If it did not, all requests of
    /// a busy family would move at once. They could move to an HTTP worker
    /// whose engine stopped, which looks ready until its health checks fail.
    #[test]
    fn an_overloaded_family_keeps_its_share() {
        use Serving::{NotReady, Overloaded, Yes};
        use WorkerType::Regular;
        assert_shares(
            &[(HTTP, Regular, Yes), (GRPC, Regular, Overloaded)],
            &[("grpc", 0.5), ("http", 0.5)],
        );
        assert_shares(
            &[(HTTP, Regular, NotReady), (GRPC, Regular, Overloaded)],
            &[("grpc", 1.0)],
        );
    }

    /// When no worker can serve, a stalled worker counts, because its router
    /// still uses it. If no worker is stalled either, the registered workers
    /// decide, and the router drawn refuses the request.
    #[test]
    fn a_fleet_with_no_worker_that_can_serve_draws_by_what_is_left() {
        use Serving::{CircuitOpen, NotReady, Stalled};
        use WorkerType::Regular;
        assert_shares(
            &[
                (HTTP, Regular, NotReady),
                (HTTP, Regular, CircuitOpen),
                (GRPC, Regular, Stalled),
            ],
            &[("grpc", 1.0)],
        );
        // 3 HTTP workers and 1 gRPC worker are registered.
        assert_shares(
            &[
                (HTTP, Regular, NotReady),
                (HTTP, Regular, NotReady),
                (HTTP, Regular, CircuitOpen),
                (GRPC, Regular, NotReady),
            ],
            &[("grpc", 0.25), ("http", 0.75)],
        );
    }

    /// An EPD family takes a request with media only if the EPD router can
    /// use an encode worker. It uses no encode worker that is down or
    /// stalled. It uses an overloaded one only if overload shedding is off.
    /// A text request needs no encode worker, so while the encode worker is
    /// down the EPD family still takes text. The gRPC PD family stays behind
    /// the EPD family.
    #[test]
    fn an_epd_family_takes_media_only_if_an_encode_worker_can_serve() {
        use Serving::{NotReady, Overloaded, Stalled, Yes};
        use WorkerType::{Decode, Encode, Prefill, Regular};
        let (up, down) = ((GRPC, Encode, Yes), (GRPC, Encode, NotReady));
        let (prefill, decode) = ((GRPC, Prefill, Yes), (GRPC, Decode, Yes));
        let (stalled_prefill, stalled_decode) = ((GRPC, Prefill, Stalled), (GRPC, Decode, Stalled));
        let registered = vec![("grpc_epd", 0.75), ("http", 0.25)];
        let pair_and_http = vec![("grpc_epd", 2.0 / 3.0), ("http", 1.0 / 3.0)];
        let (epd, http) = (vec![("grpc_epd", 1.0)], vec![("http", 1.0)]);
        // With overload shedding, the EPD router uses no overloaded encode
        // worker.
        let fleet = [
            (GRPC, Encode, Overloaded),
            prefill,
            decode,
            (HTTP, Regular, Yes),
        ];
        let gateway = named_family_gateway(&fleet);
        gateway.worker_registry.set_overload_shed(true);
        let shed = ("overload shedding", fleet);
        assert_drawn(&gateway, EpdDemand::Pair, shed, &registered);
        let image = media_demand(true);
        assert_drawn(&gateway, image, shed, &http);
        // Each fleet, with the shares of a text request and of a request
        // with media.
        for (fleet, text, media) in [
            (
                vec![up, prefill, decode, (HTTP, Regular, Yes)],
                registered.clone(),
                registered.clone(),
            ),
            (
                vec![down, prefill, decode, (HTTP, Regular, Yes)],
                pair_and_http.clone(),
                http.clone(),
            ),
            // Overload does not remove weight, so the overloaded worker
            // gets only its share of text.
            (
                vec![down, prefill, decode, (HTTP, Regular, Overloaded)],
                pair_and_http.clone(),
                http.clone(),
            ),
            (
                vec![down, prefill, decode, (HTTP, Regular, Stalled)],
                epd.clone(),
                http.clone(),
            ),
            // The second check counts a stalled worker, but not a stalled
            // encode worker.
            (
                vec![
                    (GRPC, Encode, Stalled),
                    prefill,
                    decode,
                    (HTTP, Regular, Stalled),
                ],
                epd.clone(),
                http.clone(),
            ),
            // Without overload shedding, the EPD router uses an overloaded
            // encode worker.
            (
                vec![
                    (GRPC, Encode, Overloaded),
                    prefill,
                    decode,
                    (HTTP, Regular, Yes),
                ],
                registered.clone(),
                registered.clone(),
            ),
            (
                vec![
                    down,
                    stalled_prefill,
                    stalled_decode,
                    (HTTP, Regular, Stalled),
                ],
                pair_and_http,
                http,
            ),
            // A family alone takes every request, and its router refuses
            // the ones it cannot serve.
            (vec![down, prefill, decode], epd.clone(), epd),
        ] {
            let gateway = named_family_gateway(&fleet);
            assert_drawn(&gateway, EpdDemand::Pair, &fleet, &text);
            assert_drawn(&gateway, media_demand(true), &fleet, &media);
        }
    }

    /// The EPD router uses an encode worker only for a pair of the same
    /// runtime. While the TokenSpeed pair is down, the ready TokenSpeed
    /// encode worker cannot encode for the vLLM pair, so a request with
    /// media goes to the stalled HTTP worker. Text still goes to the vLLM
    /// pair.
    #[test]
    fn an_epd_family_takes_media_only_if_an_encode_worker_suits_a_pair_that_can_serve() {
        use RuntimeType::{TokenSpeed, Vllm};
        use WorkerStatus::{NotReady, Ready};
        for (serving, media) in [(TokenSpeed, "grpc_epd"), (Vllm, "http")] {
            let gateway = named_family_gateway(&[(HTTP, WorkerType::Regular, Serving::Stalled)]);
            for (runtime, encode) in [(TokenSpeed, Ready), (Vllm, NotReady)] {
                let pair = if runtime == serving { Ready } else { NotReady };
                for (role, status) in [
                    (WorkerType::Encode, encode),
                    (WorkerType::Prefill, pair),
                    (WorkerType::Decode, pair),
                ] {
                    gateway
                        .worker_registry
                        .register(Arc::new(
                            BasicWorkerBuilder::new(format!("grpc://{runtime:?}-{role:?}:8000"))
                                .connection_mode(GRPC)
                                .worker_type(role)
                                .runtime_type(runtime)
                                .model(ModelCard::new("m"))
                                .status(status)
                                .build(),
                        ))
                        .unwrap();
                }
            }
            let fleet = format!("ready TokenSpeed encode worker, {serving:?} pair can serve");
            assert_drawn(&gateway, EpdDemand::Pair, &fleet, &[("grpc_epd", 1.0)]);
            assert_drawn(&gateway, media_demand(true), &fleet, &[(media, 1.0)]);
        }
    }

    /// An EPD family takes no request on a route its router refuses, such as
    /// responses. Alone, it takes every request, and its router refuses
    /// them, as before.
    #[test]
    fn an_epd_family_takes_no_route_its_router_refuses() {
        use Serving::{NotReady, Stalled, Yes};
        use WorkerType::{Decode, Encode, Prefill, Regular};
        let (prefill, decode) = ((GRPC, Prefill, Yes), (GRPC, Decode, Yes));
        for (encode, other, expected) in [
            (Yes, Some((GRPC, Regular, Yes)), "grpc"),
            (NotReady, Some((GRPC, Regular, Yes)), "grpc"),
            (NotReady, Some((HTTP, Regular, Stalled)), "http"),
            (Yes, None, "grpc_epd"),
        ] {
            let mut fleet = vec![(GRPC, Encode, encode), prefill, decode];
            fleet.extend(other);
            let gateway = named_family_gateway(&fleet);
            assert_drawn(&gateway, EpdDemand::Refused, &fleet, &[(expected, 1.0)]);
        }
    }

    /// A request with an image or a video needs an encode worker with a
    /// vision encoder. The ready encode worker has none
    /// (`supports_vision=false`), and the one with a vision encoder is down.
    /// So an image goes to the stalled HTTP worker, and audio goes to the
    /// EPD family.
    #[test]
    fn an_epd_family_takes_an_image_only_if_an_encode_worker_has_a_vision_encoder() {
        use smg_worker::labels::SUPPORTS_VISION_LABEL;
        use WorkerStatus::{NotReady, Ready};
        let gateway = named_family_gateway(&[
            (GRPC, WorkerType::Prefill, Serving::Yes),
            (GRPC, WorkerType::Decode, Serving::Yes),
            (HTTP, WorkerType::Regular, Serving::Stalled),
        ]);
        for (url, status, vision) in [
            ("grpc://audio:8000", Ready, "false"),
            ("grpc://vision:8000", NotReady, "true"),
        ] {
            gateway
                .worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .connection_mode(GRPC)
                        .worker_type(WorkerType::Encode)
                        .runtime_type(RuntimeType::TokenSpeed)
                        .label(SUPPORTS_VISION_LABEL, vision)
                        .model(ModelCard::new("m"))
                        .status(status)
                        .build(),
                ))
                .unwrap();
        }
        let fleet = "ready pair, ready encode worker with no vision encoder, stalled HTTP";
        let image = media_demand(true);
        let audio = media_demand(false);
        assert_drawn(&gateway, image, fleet, &[("http", 1.0)]);
        assert_drawn(&gateway, audio, fleet, &[("grpc_epd", 1.0)]);
    }

    /// A `qwen2_vl` model's images carry mRoPE grids, and for those the EPD
    /// router takes only a decode worker that takes grids. Here the vLLM
    /// decode worker has no vision encoder, so an image goes to the stalled
    /// HTTP worker, while audio and text go to the EPD family. With a vision
    /// decode worker, the EPD family takes the image too.
    #[tokio::test]
    async fn an_epd_family_takes_an_image_only_if_its_decode_worker_takes_vision() {
        for (decode_vision, image) in [("false", "http"), ("true", "grpc_epd")] {
            let model = model_dir(Some("qwen2_vl"));
            let gateway = media_spec_gateway(model.path()).await;
            let gateway =
                named_families_over(gateway, &[(HTTP, WorkerType::Regular, Serving::Stalled)]);
            assert_eq!(gateway.media_grids("m", AN_IMAGE), MediaGrids::Loading);
            config_loads_end(&gateway).await;
            assert_eq!(gateway.media_grids("m", AN_IMAGE), MediaGrids::Known(true));
            register_vllm_epd(&gateway, decode_vision);
            let fleet = format!("vLLM EPD, decode supports_vision={decode_vision}, stalled HTTP");
            let media = media_demand;
            assert_drawn(&gateway, media(true), &fleet, &[(image, 1.0)]);
            assert_drawn(&gateway, media(false), &fleet, &[("grpc_epd", 1.0)]);
            assert_drawn(&gateway, EpdDemand::Pair, &fleet, &[("grpc_epd", 1.0)]);
        }
    }

    /// Registers a ready vLLM EPD fleet of model `m` whose encode and prefill
    /// workers share an EC connector. The decode worker's `supports_vision`
    /// label is `decode_vision`.
    fn register_vllm_epd(gateway: &Gateway, decode_vision: &str) {
        register_vllm_epd_giving(gateway, decode_vision, &[]);
    }

    /// [`register_vllm_epd`] whose workers of the `giving` roles list
    /// `cache_salt` in their cache partition fields label.
    fn register_vllm_epd_giving(gateway: &Gateway, decode_vision: &str, giving: &[WorkerType]) {
        register_vllm_epd_labelled(gateway, decode_vision, giving, &[]);
    }

    /// [`register_vllm_epd_giving`] whose workers also carry the `extra`
    /// labels, each on the worker of its role.
    fn register_vllm_epd_labelled(
        gateway: &Gateway,
        decode_vision: &str,
        giving: &[WorkerType],
        extra: &[(WorkerType, &str, &str)],
    ) {
        use smg_worker::labels::SUPPORTS_VISION_LABEL;
        for (url, role, labels) in [
            (
                "grpc://e:8000",
                WorkerType::Encode,
                &[("ec_role", "ec_producer")][..],
            ),
            (
                "grpc://p:8000",
                WorkerType::Prefill,
                &[("ec_role", "ec_consumer")][..],
            ),
            (
                "grpc://d:8000",
                WorkerType::Decode,
                &[(SUPPORTS_VISION_LABEL, decode_vision)][..],
            ),
        ] {
            let mut worker = BasicWorkerBuilder::new(url)
                .connection_mode(GRPC)
                .worker_type(role)
                .runtime_type(RuntimeType::Vllm)
                .label("supports_ec_transfer", "true")
                .label("ec_connector", "ECSharedStorageConnector")
                .model(ModelCard::new("m"))
                .status(WorkerStatus::Ready);
            for (key, value) in labels {
                worker = worker.label(*key, *value);
            }
            if giving.contains(&role) {
                worker = worker.label(CACHE_PARTITION_FIELDS_LABEL, "cache_salt");
            }
            for (_, key, value) in extra.iter().filter(|(of, _, _)| *of == role) {
                worker = worker.label(*key, *value);
            }
            gateway
                .worker_registry
                .register(Arc::new(worker.build()))
                .unwrap();
        }
    }

    /// A gateway whose media specs hold a tokenizer for model `m`, loaded
    /// from the model directory `model`, and no cached config.
    async fn media_spec_gateway(model: &Path) -> Gateway {
        use llm_tokenizer::{mock::MockTokenizer, TokenizerTrait};

        let source = model.to_str().expect("the temporary path is UTF-8");
        let tokenizers = Arc::new(TokenizerRegistry::new());
        let mock: Arc<dyn TokenizerTrait> = Arc::new(MockTokenizer::new());
        tokenizers
            .load("tok-m", "m", source, || async { Ok(mock) })
            .await
            .expect("the mock tokenizer loads");
        let configs = Arc::new(MultimodalConfigRegistry::new());
        Gateway::new(Arc::new(WorkerRegistry::new())).with_media_specs(tokenizers, configs)
    }

    /// A model directory whose `config.json` names `model_type`, or, for
    /// `None`, a model directory with no `config.json`.
    fn model_dir(model_type: Option<&str>) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("a temporary directory");
        if let Some(model_type) = model_type {
            let config = serde_json::json!({ "model_type": model_type });
            std::fs::write(dir.path().join("config.json"), config.to_string())
                .expect("config.json is written");
        }
        dir
    }

    /// Waits until no config load of the draw runs.
    async fn config_loads_end(gateway: &Gateway) {
        let media = gateway
            .media_specs
            .as_ref()
            .expect("the gateway has media specs");
        let running = || media.loads.iter().any(|load| *load == ConfigLoad::Running);
        let ended = async {
            while running() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(10), ended)
            .await
            .expect("the config load ends");
    }

    /// The decode worker must take mRoPE grids only if the model's images
    /// carry them, as its media spec tells. While the model's config is not
    /// cached, the draw loads it and cannot tell, so an image goes to each
    /// family by its workers, the stalled HTTP worker too: 3 EPD workers to
    /// 1 HTTP worker. When the load ends, a `llava` model's image goes to the
    /// vLLM pair whose decode worker has no vision encoder. So does a
    /// `minimax_m3_vl` model's image: its processor emits grids, but its
    /// language model reads none. A `qwen2_vl` model's image goes to HTTP.
    /// A Nemotron Omni model lays out grids for its videos only, so its image
    /// goes to the vLLM pair and its video to HTTP. The video of each other
    /// model goes where its image goes. A request that names the model's
    /// alias reads the same spec. If the config cannot load, or the gateway
    /// has no media specs, the spec cannot tell, and the image goes to the
    /// vLLM pair, as before.
    #[tokio::test]
    async fn an_image_needs_a_decode_worker_that_takes_grids_only_if_the_model_has_them() {
        use MediaGrids::{Known, Unknown};
        let image_demand = media_demand(true);
        let video_demand = EpdDemand::PairAndEncoder {
            pixels: A_VIDEO,
            samples: 1,
            hints: MediaHints::None,
        };
        let by_workers = [("grpc_epd", 0.75), ("http", 0.25)];
        let nemotron_omni = "NemotronH_Nano_Omni_Reasoning_V3";
        for (model_type, grids, image, video) in [
            (Some("llava"), Known(false), "grpc_epd", "grpc_epd"),
            (Some("minimax_m3_vl"), Known(false), "grpc_epd", "grpc_epd"),
            (Some("qwen2_vl"), Known(true), "http", "http"),
            (Some(nemotron_omni), Known(false), "grpc_epd", "http"),
            (None, Unknown, "grpc_epd", "grpc_epd"),
        ] {
            let model = model_dir(model_type);
            let gateway = media_spec_gateway(model.path()).await;
            let gateway =
                named_families_over(gateway, &[(HTTP, WorkerType::Regular, Serving::Stalled)]);
            register_vllm_epd(&gateway, "false");
            let fleet = format!(
                "{model_type:?} while its config loads, vLLM EPD, decode supports_vision=false"
            );
            assert_drawn(&gateway, image_demand, &fleet, &by_workers);
            config_loads_end(&gateway).await;
            assert_eq!(gateway.media_grids("m", AN_IMAGE), grids, "{model_type:?}");
            let fleet = format!(
                "{model_type:?} once its config load ended, vLLM EPD, decode supports_vision=false"
            );
            assert_drawn(&gateway, image_demand, &fleet, &[(image, 1.0)]);
            assert_drawn_for(&gateway, "alias", image_demand, &fleet, &[(image, 1.0)]);
            assert_drawn(&gateway, video_demand, &fleet, &[(video, 1.0)]);
        }
        let gateway = named_family_gateway(&[(HTTP, WorkerType::Regular, Serving::Stalled)]);
        register_vllm_epd(&gateway, "false");
        assert_eq!(gateway.media_grids("m", AN_IMAGE), Unknown);
        let fleet = "no media specs, vLLM EPD, decode supports_vision=false";
        assert_drawn(&gateway, image_demand, fleet, &[("grpc_epd", 1.0)]);
    }

    /// While the config of a `llava` model loads, its image keeps the EPD
    /// family's share beside an overloaded HTTP worker, as when the load
    /// ended. A draw that took the images to carry grids sent each one to
    /// HTTP, which sheds it under `--worker-overload-shed`.
    #[tokio::test]
    async fn an_image_keeps_the_epd_share_while_its_config_loads() {
        let model = model_dir(Some("llava"));
        let gateway = media_spec_gateway(model.path()).await;
        let gateway =
            named_families_over(gateway, &[(HTTP, WorkerType::Regular, Serving::Overloaded)]);
        register_vllm_epd(&gateway, "false");
        let image = media_demand(true);
        let shares = [("grpc_epd", 0.75), ("http", 0.25)];
        let fleet = "vLLM EPD, decode supports_vision=false, overloaded HTTP";
        assert_drawn(&gateway, image, format!("{fleet}, config loads"), &shares);
        config_loads_end(&gateway).await;
        assert_eq!(gateway.media_grids("m", AN_IMAGE), MediaGrids::Known(false));
        assert_drawn(&gateway, image, format!("{fleet}, config loaded"), &shares);
    }

    /// While the config loads, no more images fail than in a draw by
    /// registered workers. Beside 1 ready and 2 not-ready HTTP workers, a
    /// `qwen2_vl` image goes to the EPD family, which refuses it, half the
    /// time, as on main. A draw by the workers that can serve sent it there
    /// 3/4 of the time. When the load ends, every image goes to HTTP.
    #[tokio::test]
    async fn while_its_config_loads_no_more_images_fail_than_by_registered_workers() {
        let model = model_dir(Some("qwen2_vl"));
        let gateway = media_spec_gateway(model.path()).await;
        let http = [
            (HTTP, WorkerType::Regular, Serving::Yes),
            (HTTP, WorkerType::Regular, Serving::NotReady),
            (HTTP, WorkerType::Regular, Serving::NotReady),
        ];
        let gateway = named_families_over(gateway, &http);
        register_vllm_epd(&gateway, "false");
        let image = media_demand(true);
        let fleet = "vLLM EPD, decode supports_vision=false, 1 ready and 2 not-ready HTTP";
        let as_on_main = [("grpc_epd", 0.5), ("http", 0.5)];
        assert_drawn(
            &gateway,
            image,
            format!("{fleet}, config loads"),
            &as_on_main,
        );
        config_loads_end(&gateway).await;
        assert_eq!(gateway.media_grids("m", AN_IMAGE), MediaGrids::Known(true));
        assert_drawn(
            &gateway,
            image,
            format!("{fleet}, config loaded"),
            &[("http", 1.0)],
        );
    }

    /// While the config loads, the draw keeps its weights if the answer does
    /// not change them: a decode worker with a vision encoder serves beside
    /// the one with none, so an image goes to the EPD family, not to the
    /// stalled HTTP worker.
    #[tokio::test]
    async fn a_config_load_changes_no_draw_that_a_vision_decode_worker_serves() {
        use smg_worker::labels::SUPPORTS_VISION_LABEL;
        let model = model_dir(Some("qwen2_vl"));
        let gateway = media_spec_gateway(model.path()).await;
        let gateway =
            named_families_over(gateway, &[(HTTP, WorkerType::Regular, Serving::Stalled)]);
        register_vllm_epd(&gateway, "false");
        let vision_decode = BasicWorkerBuilder::new("grpc://dv:8000")
            .connection_mode(GRPC)
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .label("supports_ec_transfer", "true")
            .label("ec_connector", "ECSharedStorageConnector")
            .label(SUPPORTS_VISION_LABEL, "true")
            .model(ModelCard::new("m"))
            .status(WorkerStatus::Ready);
        gateway
            .worker_registry
            .register(Arc::new(vision_decode.build()))
            .unwrap();
        let image = media_demand(true);
        let fleet = "vLLM EPD, decode workers with and without vision, stalled HTTP";
        assert_drawn(
            &gateway,
            image,
            format!("{fleet}, config loads"),
            &[("grpc_epd", 1.0)],
        );
        config_loads_end(&gateway).await;
        assert_eq!(gateway.media_grids("m", AN_IMAGE), MediaGrids::Known(true));
        assert_drawn(
            &gateway,
            image,
            format!("{fleet}, config loaded"),
            &[("grpc_epd", 1.0)],
        );
    }

    /// A tokenizer removed while its config loads keeps no config and no
    /// load entry.
    #[tokio::test]
    async fn a_config_load_keeps_nothing_of_a_removed_tokenizer() {
        let model = model_dir(Some("qwen2_vl"));
        let gateway = media_spec_gateway(model.path()).await;
        assert_eq!(gateway.media_grids("m", AN_IMAGE), MediaGrids::Loading);
        let media = gateway
            .media_specs
            .as_ref()
            .expect("the gateway has media specs");
        let entry = media
            .tokenizers
            .remove("m")
            .expect("the tokenizer is registered");
        config_loads_end(&gateway).await;
        assert!(media.configs.get(&entry.id).is_none());
        assert!(media.loads.is_empty());
    }

    /// A generate request with media for a model that only gRPC regular
    /// workers serve goes to the gRPC router, which refuses it with its own
    /// `400`. It does not go to the default router.
    #[tokio::test]
    async fn a_grpc_only_model_still_refuses_a_generate_request_with_media() {
        let gateway = named_family_gateway(&[(GRPC, WorkerType::Regular, Serving::Yes)]);
        let request = serde_json::json!({
            "model": "m", "text": "hi", "image_data": "https://example.com/cat.png",
        });
        let response = gateway
            .route_generate(None, &test_tenant_meta(), body(request), "m")
            .await;
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(bytes, "grpc");
    }

    /// A chat request needs vision for an image or a video, not for audio,
    /// and tells which of the two it carries. It has the samples it asks
    /// for. Every gRPC router refuses a generate
    /// request with media, whatever the media is. A chat request tells the
    /// hints of its items, and a LoRA adapter pins it to SGLang, as the gRPC
    /// pipeline reads it (`RequestType::pins_sglang`).
    #[test]
    fn a_request_demands_what_its_media_needs() {
        use serde_json::json;

        use crate::routers::{
            common::placement::PipelinePin,
            grpc::{context::RequestType, multimodal::request_needs_vision},
        };
        let media = media_demand;
        let generate = |field: Option<&str>| {
            let mut request = json!({"model": "m", "text": "hi"});
            if let Some(field) = field {
                request[field] = json!("https://example.com/item");
            }
            EpdDemand::of_generate(&body(request))
        };
        assert_eq!(generate(None), EpdDemand::Pair);
        for field in ["image_data", "video_data", "audio_data"] {
            assert_eq!(generate(Some(field)), EpdDemand::GrpcRefused, "{field}");
        }
        let chat = |content| {
            let request = json!({"model": "m", "messages": [{"role": "user", "content": content}]});
            EpdDemand::of_chat(&body(request))
        };
        let image = json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}});
        let audio = json!({"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}});
        let video = json!({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}});
        assert_eq!(chat(json!("hi")), EpdDemand::Pair);
        assert_eq!(chat(json!([image])), media(true));
        assert_eq!(chat(json!([audio])), media(false));
        let pixels = |pixels| EpdDemand::PairAndEncoder {
            pixels,
            samples: 1,
            hints: MediaHints::None,
        };
        assert_eq!(chat(json!([video])), pixels(A_VIDEO));
        let both = PixelMedia {
            images: true,
            videos: true,
        };
        assert_eq!(chat(json!([image, video, audio])), pixels(both));
        // A request needs a vision encoder where the EPD router says it does.
        for content in [json!([image]), json!([video]), json!([audio])] {
            let request: ChatCompletionRequest =
                body(json!({"model": "m", "messages": [{"role": "user", "content": content}]}));
            let plan = media_plan_chat(&request.messages, &request.other);
            let needs_vision = request_needs_vision(None, Some(&plan));
            assert_eq!(PixelMedia::of_plan(&plan).any(), needs_vision, "{content}");
        }
        let samples =
            json!({"model": "m", "n": 2, "messages": [{"role": "user", "content": [image]}]});
        assert_eq!(
            EpdDemand::of_chat(&body(samples)),
            EpdDemand::PairAndEncoder {
                pixels: AN_IMAGE,
                samples: 2,
                hints: MediaHints::None,
            }
        );
        let hinted = json!({"type": "image_url", "image_url": {
            "url": "https://example.com/a.png",
            "max_long_side_pixel": 504,
        }});
        for (lora, hints) in [
            (
                None,
                MediaHints::IfFleetApplies {
                    pin: PipelinePin::Any,
                    router_preprocesses: true,
                },
            ),
            (
                Some("adapter"),
                MediaHints::KeepPipeline {
                    router_preprocesses: true,
                },
            ),
        ] {
            let mut request =
                json!({"model": "m", "messages": [{"role": "user", "content": [hinted.clone()]}]});
            if let Some(lora) = lora {
                request["lora_path"] = json!(lora);
            }
            let request: ChatCompletionRequest = body(request);
            let pins_sglang = RequestType::Chat(Arc::new(request.clone())).pins_sglang();
            assert_eq!(pins_sglang, lora.is_some(), "{lora:?}");
            let demand = EpdDemand::PairAndEncoder {
                pixels: AN_IMAGE,
                samples: 1,
                hints,
            };
            assert_eq!(EpdDemand::of_chat(&request), demand, "{lora:?}");
        }
    }

    /// Every gRPC router refuses a generate request with media, so it goes to
    /// the stalled HTTP worker, though the EPD and gRPC regular families can
    /// serve. A generate request with no media goes to a gRPC family.
    #[tokio::test]
    async fn no_grpc_family_takes_a_generate_request_with_media() {
        use serde_json::json;
        use Serving::{Stalled, Yes};
        use WorkerType::{Decode, Encode, Prefill, Regular};
        let gateway = named_family_gateway(&[
            (GRPC, Encode, Yes),
            (GRPC, Prefill, Yes),
            (GRPC, Decode, Yes),
            (GRPC, Regular, Yes),
            (HTTP, Regular, Stalled),
        ]);
        let tenant = test_tenant_meta();
        let text = json!({"model": "m", "text": "hi"});
        let mut image = text.clone();
        image["image_data"] = json!("https://example.com/cat.png");
        for draw in 0..40 {
            for (media, request) in [(true, &image), (false, &text)] {
                let response = gateway
                    .route_generate(None, &tenant, body(request.clone()), "m")
                    .await;
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                assert_eq!(
                    bytes == "http",
                    media,
                    "media {media}, draw {draw}: {bytes:?}"
                );
            }
        }
    }

    /// A cancel needs no worker of the family it goes to, so it is drawn by
    /// the registered workers, as on main. A gRPC worker that is not ready
    /// keeps its share of the cancels, because the gRPC router cancels from
    /// the response store. The EPD router refuses a cancel, so the EPD
    /// family takes none.
    #[tokio::test]
    async fn a_cancel_is_drawn_by_the_registered_workers() {
        use Serving::{NotReady, Yes};
        use WorkerType::{Decode, Encode, Prefill, Regular};
        const CANCELS: u32 = 2_000;
        const TOLERANCE: f64 = 0.05;
        let tenant = test_tenant_meta();
        for (fleet, expected) in [
            (
                vec![(GRPC, Regular, NotReady), (HTTP, Regular, Yes)],
                vec![("grpc", 0.5), ("http", 0.5)],
            ),
            (
                vec![
                    (GRPC, Encode, Yes),
                    (GRPC, Prefill, Yes),
                    (GRPC, Decode, Yes),
                    (HTTP, Regular, NotReady),
                ],
                vec![("http", 1.0)],
            ),
        ] {
            let gateway = named_family_gateway(&fleet);
            let mut drawn = BTreeMap::<String, f64>::new();
            for _ in 0..CANCELS {
                let response = gateway.cancel_response(None, &tenant, "resp_1").await;
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                let family = String::from_utf8(bytes.to_vec()).expect("a family name");
                *drawn.entry(family).or_default() += 1.0 / f64::from(CANCELS);
            }
            let within = drawn.len() == expected.len()
                && expected.iter().all(|(family, share)| {
                    drawn
                        .get(*family)
                        .is_some_and(|drawn| (drawn - share).abs() < TOLERANCE)
                });
            assert!(within, "{fleet:?}: drew {drawn:?}, expected {expected:?}");
        }
    }

    /// Under Grand Central the engine places the encode workers of a request
    /// with media. It places them only if the policy spec in force binds the
    /// model an encode plan. With overload shedding off, it places an
    /// overloaded encode worker only if no encode worker that takes the
    /// request is available, also one that serves no pair. Where it places
    /// none, the EPD router refuses the request and the HTTP worker gets it.
    /// The TokenSpeed EPD family takes it under an encode plan, also under
    /// one that binds the model by name to a request that names its alias.
    /// Text goes to the EPD family.
    #[test]
    fn under_grand_central_an_epd_family_takes_media_only_if_the_engine_places_encode_workers() {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};
        use Serving::{Overloaded, Stalled, Yes};
        use WorkerType::{Decode, Encode, Prefill, Regular};

        use crate::routers::common::placement::tests::engine_on;

        let under = |document: PolicySpec| {
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            engine_on(
                &policies,
                AppliedSpec::validate(&document).expect("a valid document"),
            );
            Gateway::new(Arc::new(WorkerRegistry::new())).with_policies(Arc::new(policies))
        };
        let encode_plan = || {
            PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
                .expect("the EPD presets")
        };
        let image = media_demand(true);
        let fleet = [
            (GRPC, Encode, Yes),
            (GRPC, Prefill, Yes),
            (GRPC, Decode, Yes),
            (HTTP, Regular, Stalled),
        ];
        // The spec in force, and the family that takes the image.
        for (plan, document, media) in [
            ("encode plan", encode_plan(), "grpc_epd"),
            (
                "pair plan",
                PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets"),
                "http",
            ),
            (
                "single plan",
                PolicySpec::preset("round_robin").expect("a stock preset"),
                "http",
            ),
        ] {
            let gateway = named_families_over(under(document), &fleet);
            let tokenspeed = ("TokenSpeed under Grand Central", plan, fleet);
            assert_drawn(&gateway, image, tokenspeed, &[(media, 1.0)]);
        }
        // A binding names the model by its canonical id, and a request can
        // name it by an alias.
        let mut exact = encode_plan();
        for binding in &mut exact.bindings {
            binding.matcher.model = "m".into();
        }
        let gateway = named_families_over(under(exact), &fleet);
        for model in ["m", "alias"] {
            let tokenspeed = ("TokenSpeed, encode plan of m", fleet);
            assert_drawn_for(&gateway, model, image, tokenspeed, &[("grpc_epd", 1.0)]);
        }
        let fleet = [
            (GRPC, Encode, Overloaded),
            (GRPC, Prefill, Yes),
            (GRPC, Decode, Yes),
            (HTTP, Regular, Yes),
        ];
        let gateway = named_families_over(under(encode_plan()), &fleet);
        assert!(!gateway.worker_registry.overload_shed_enabled());
        let overloaded = ("TokenSpeed under Grand Central", fleet);
        let registered = [("grpc_epd", 0.75), ("http", 0.25)];
        assert_drawn(&gateway, EpdDemand::Pair, overloaded, &registered);
        assert_drawn(&gateway, image, overloaded, &registered);
        // The engine reads only an encode worker that states an end of the
        // handoff. A vLLM encode worker with no EC connector states none, so
        // it keeps no veto, and the image keeps the EPD family's share. That
        // worker adds 1 to it: 4 to 1.
        let vllm_encoder = |url: &str| {
            BasicWorkerBuilder::new(url)
                .connection_mode(GRPC)
                .worker_type(Encode)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("m"))
                .status(WorkerStatus::Ready)
        };
        let no_end = vllm_encoder("grpc://vllm-no-end:8000").build();
        gateway.worker_registry.register(Arc::new(no_end)).unwrap();
        let beside_no_end = ("TokenSpeed beside a vLLM encode worker with no end", fleet);
        let four_to_one = [("grpc_epd", 0.8), ("http", 0.2)];
        assert_drawn(&gateway, image, beside_no_end, &four_to_one);
        // An available vLLM encode worker that states an end serves no
        // TokenSpeed pair, and the engine steers no item past it to the
        // overloaded one.
        let open = vllm_encoder("grpc://vllm-encode:8000")
            .label("supports_ec_transfer", "true")
            .label("ec_role", "ec_producer")
            .label("ec_connector", "ECCPUConnector")
            .build();
        gateway.worker_registry.register(Arc::new(open)).unwrap();
        let beside_open = ("TokenSpeed beside an available vLLM encode worker", fleet);
        assert_drawn(&gateway, image, beside_open, &[("http", 1.0)]);
    }

    /// Registers a ready SGLang EPD fleet of model `m` with vision encoders,
    /// whose encode, prefill and decode workers state compatible prepared
    /// contracts. The encode worker runs the gateway's media pipeline, so it
    /// processes a request's media references itself.
    fn register_sglang_epd(gateway: &Gateway) {
        register_sglang_epd_processing(gateway, GATEWAY_PIPELINE_PROCESSOR);
    }

    /// [`register_sglang_epd`] whose encode worker states `processor` as
    /// its media processor.
    fn register_sglang_epd_processing(gateway: &Gateway, processor: &str) {
        use smg_worker::{
            labels::SUPPORTS_VISION_LABEL,
            pd::prepared_input::{CAPABILITY_LABEL, PAIRING_KEY_LABEL},
        };

        use crate::routers::grpc::common::stages::encode::test_capability;

        for (url, role) in [
            ("grpc://e:8000", WorkerType::Encode),
            ("grpc://p:8000", WorkerType::Prefill),
            ("grpc://d:8000", WorkerType::Decode),
        ] {
            let capability =
                serde_json::to_string(&test_capability(role, 2)).expect("a capability serializes");
            let mut worker = BasicWorkerBuilder::new(url)
                .connection_mode(GRPC)
                .worker_type(role)
                .runtime_type(RuntimeType::Sglang)
                .label(CAPABILITY_LABEL, capability)
                .label(PAIRING_KEY_LABEL, "same-pd-contract")
                .label(SUPPORTS_VISION_LABEL, "true")
                .model(ModelCard::new("m"))
                .status(WorkerStatus::Ready);
            if role == WorkerType::Encode {
                worker = worker.label(MM_PROCESSOR_LABEL, processor);
            }
            gateway
                .worker_registry
                .register(Arc::new(worker.build()))
                .unwrap();
        }
    }

    /// The EPD router hands on media to an SGLang encode worker only with
    /// the prepared-input adapter on, which IGW mode does not turn on.
    /// Without it, the router refuses the request with
    /// `400 sglang_epd_not_enabled`, so an image goes to the stalled HTTP
    /// worker. With it, the router forwards the media as references, so the
    /// encode worker must process them. A vLLM encode worker's push handoff
    /// carries one sample, so an image request with two samples goes to the
    /// HTTP worker too. Text goes to the EPD family.
    #[test]
    fn an_epd_family_takes_media_only_if_its_encode_handoff_carries_the_request() {
        use Serving::Stalled;
        use WorkerType::Regular;
        let image = |samples| EpdDemand::PairAndEncoder {
            pixels: AN_IMAGE,
            samples,
            hints: MediaHints::None,
        };
        let stalled_http = [(HTTP, Regular, Stalled)];
        for (prepared_input, media) in [(false, "http"), (true, "grpc_epd")] {
            let mut gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
            gateway.prepared_input = prepared_input;
            let gateway = named_families_over(gateway, &stalled_http);
            register_sglang_epd(&gateway);
            let sglang = ("SGLang EPD, stalled HTTP, prepared input", prepared_input);
            assert_drawn(&gateway, image(1), sglang, &[(media, 1.0)]);
            assert_drawn(&gateway, EpdDemand::Pair, sglang, &[("grpc_epd", 1.0)]);
        }
        let mut gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
        gateway.prepared_input = true;
        let gateway = named_families_over(gateway, &stalled_http);
        register_sglang_epd_processing(&gateway, "");
        let no_processor = "SGLang EPD with no media processor, stalled HTTP, prepared input";
        assert_drawn(&gateway, image(1), no_processor, &[("http", 1.0)]);
        assert_drawn(
            &gateway,
            EpdDemand::Pair,
            no_processor,
            &[("grpc_epd", 1.0)],
        );
        let gateway = named_family_gateway(&stalled_http);
        register_vllm_epd(&gateway, "true");
        let vllm = "vLLM EPD, stalled HTTP";
        assert_drawn(&gateway, image(1), vllm, &[("grpc_epd", 1.0)]);
        assert_drawn(&gateway, image(2), vllm, &[("http", 1.0)]);
        assert_drawn(&gateway, EpdDemand::Pair, vllm, &[("grpc_epd", 1.0)]);
    }

    /// Under `--mm-processing worker`, the EPD router forwards a request's
    /// media as references, so it uses only an encode worker that processes
    /// them ([`encode_handoff_takes_refs`]). A vLLM encode worker without a
    /// media processor gives the EPD family no weight for media. Under
    /// Grand Central, an overloaded one gives none either. Text still goes
    /// to the EPD family. Without references, the encode worker needs no
    /// processor. Neither does it for an image whose hints keep the
    /// gateway's own pipeline ([`MediaHints`]): one that sets a `detail`,
    /// or one whose model has no worker that processes references. Where a
    /// prefill worker processes references and applies hints, the hints go
    /// with the references, and the encode worker must process them.
    #[test]
    fn an_epd_family_takes_forwarded_media_only_if_an_encode_worker_processes_it() {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};
        use WorkerType::Regular;

        use crate::routers::common::placement::{tests::engine_on, PipelinePin};

        let image = media_demand(true);
        let processor = [(WorkerType::Encode, MM_PROCESSOR_LABEL, "inprocess")];
        let stalled_http = [(HTTP, Regular, Serving::Stalled)];
        for (forwards_media_refs, encoder, media) in [
            (true, &[][..], "http"),
            (true, &processor[..], "grpc_epd"),
            (false, &[][..], "grpc_epd"),
        ] {
            let mut gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
            gateway.forwards_media_refs = forwards_media_refs;
            let gateway = named_families_over(gateway, &stalled_http);
            register_vllm_epd_labelled(&gateway, "true", &[], encoder);
            let fleet = ("vLLM EPD, stalled HTTP", forwards_media_refs, encoder);
            assert_drawn(&gateway, image, fleet, &[(media, 1.0)]);
            assert_drawn(&gateway, EpdDemand::Pair, fleet, &[("grpc_epd", 1.0)]);
        }
        let hinted = |hints| EpdDemand::PairAndEncoder {
            pixels: AN_IMAGE,
            samples: 1,
            hints,
        };
        let applies_hints = [
            (
                WorkerType::Prefill,
                MM_PROCESSOR_LABEL,
                GATEWAY_PIPELINE_PROCESSOR,
            ),
            (WorkerType::Prefill, MM_ITEM_HINTS_LABEL, "true"),
        ];
        let keep = |router_preprocesses| MediaHints::KeepPipeline {
            router_preprocesses,
        };
        let if_fleet_applies = MediaHints::IfFleetApplies {
            pin: PipelinePin::Any,
            router_preprocesses: true,
        };
        // The gateway has no media specs, so the draw cannot tell if the
        // pipeline has a spec for the model, and takes it to have one. A
        // pipeline that does not preprocess a modality of the request
        // refuses it, so no gRPC family takes it.
        for (hints, prefill, media) in [
            (keep(true), &[][..], "grpc_epd"),
            (keep(false), &[][..], "http"),
            (if_fleet_applies, &[][..], "grpc_epd"),
            (if_fleet_applies, &applies_hints[..], "http"),
        ] {
            let mut gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
            gateway.forwards_media_refs = true;
            let gateway = named_families_over(gateway, &stalled_http);
            register_vllm_epd_labelled(&gateway, "true", &[], prefill);
            let fleet = ("vLLM EPD, no media processor on the encode worker", prefill);
            assert_drawn(&gateway, hinted(hints), fleet, &[(media, 1.0)]);
        }
        let under_grand_central = || {
            let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
                .expect("the EPD presets");
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            engine_on(
                &policies,
                AppliedSpec::validate(&document).expect("a valid document"),
            );
            let mut gateway =
                Gateway::new(Arc::new(WorkerRegistry::new())).with_policies(Arc::new(policies));
            gateway.forwards_media_refs = true;
            gateway
        };
        for (encoder, expected) in [
            (&[][..], &[("http", 1.0)][..]),
            (&processor[..], &[("grpc_epd", 0.75), ("http", 0.25)]),
        ] {
            let gateway =
                named_families_over(under_grand_central(), &[(HTTP, Regular, Serving::Yes)]);
            register_vllm_epd_labelled(&gateway, "true", &[], encoder);
            let encode = gateway
                .worker_registry
                .get_by_url("grpc://e:8000")
                .expect("registered");
            gateway.worker_registry.set_worker_overloaded(&encode, true);
            assert!(!gateway.worker_registry.overload_shed_enabled());
            let fleet = (
                "Grand Central, overloaded vLLM encode worker, ready HTTP",
                encoder,
            );
            assert_drawn(&gateway, image, fleet, expected);
            if encoder.is_empty() {
                continue;
            }
            // An available encode worker that processes no references keeps
            // no overload veto for one that does. It adds 1 to the EPD
            // family's weight: 4 to 1.
            let no_refs = BasicWorkerBuilder::new("grpc://e2:8000")
                .connection_mode(GRPC)
                .worker_type(WorkerType::Encode)
                .runtime_type(RuntimeType::Vllm)
                .label("supports_ec_transfer", "true")
                .label("ec_connector", "ECSharedStorageConnector")
                .label("ec_role", "ec_producer")
                .model(ModelCard::new("m"))
                .status(WorkerStatus::Ready)
                .build();
            gateway.worker_registry.register(Arc::new(no_refs)).unwrap();
            let fleet = ("and an available one with no media processor", encoder);
            assert_drawn(&gateway, image, fleet, &[("grpc_epd", 0.8), ("http", 0.2)]);
        }
    }

    /// Under `--mm-processing worker`, hints that keep the gateway's own
    /// pipeline need a media spec for the model: without one, preparation
    /// refuses the request with `400` in every gRPC router. The fleet: 1
    /// ready and 1 not-ready HTTP worker, a vLLM EPD fleet whose workers
    /// process no references, and a gRPC regular worker. While the model's
    /// config loads, the draw cannot tell, so a hinted image goes to each
    /// family by its registered workers, as in a draw by registered workers.
    /// When the load ends, the hinted image of a model with no spec goes to
    /// HTTP. So does that of a Muse Spark model, whose spec the vLLM workers
    /// do not read. That of a `llava` model goes to each family by its
    /// workers that can serve. A request that names the model's alias reads
    /// the same spec. Text goes by those workers all along. While the config
    /// loads, a draw that gives no gRPC family weight does not change: a
    /// stalled gRPC worker gets no hinted image.
    #[tokio::test]
    async fn a_hinted_image_goes_to_no_grpc_family_if_the_pipeline_has_no_spec() {
        use crate::routers::common::placement::PipelinePin;

        let hinted = EpdDemand::PairAndEncoder {
            pixels: AN_IMAGE,
            samples: 1,
            hints: MediaHints::IfFleetApplies {
                pin: PipelinePin::Any,
                router_preprocesses: true,
            },
        };
        let by_registered = [
            ("http", 2.0 / 6.0),
            ("grpc_epd", 3.0 / 6.0),
            ("grpc", 1.0 / 6.0),
        ];
        let by_serving = [("http", 0.2), ("grpc_epd", 0.6), ("grpc", 0.2)];
        for (model_type, spec, image) in [
            ("gpt2", false, &[("http", 1.0)][..]),
            ("muse_spark", false, &[("http", 1.0)]),
            ("llava", true, &by_serving[..]),
        ] {
            let model = model_dir(Some(model_type));
            let mut gateway = media_spec_gateway(model.path()).await;
            gateway.forwards_media_refs = true;
            let workers = [
                (HTTP, WorkerType::Regular, Serving::Yes),
                (HTTP, WorkerType::Regular, Serving::NotReady),
                (GRPC, WorkerType::Regular, Serving::Yes),
            ];
            let gateway = named_families_over(gateway, &workers);
            register_vllm_epd_labelled(&gateway, "true", &[], &[]);
            let fleet = format!("{model_type} while its config loads");
            assert_drawn(&gateway, hinted, &fleet, &by_registered);
            assert_eq!(gateway.router_spec("m"), SpecRead::Loading, "{model_type}");
            assert_drawn(&gateway, EpdDemand::Pair, &fleet, &by_serving);
            config_loads_end(&gateway).await;
            assert_eq!(
                gateway.router_spec("m"),
                SpecRead::Read(spec),
                "{model_type}"
            );
            let fleet = format!("{model_type} once its config load ended");
            assert_drawn(&gateway, hinted, &fleet, image);
            assert_drawn_for(&gateway, "alias", hinted, &fleet, image);
            assert_drawn(&gateway, EpdDemand::Pair, &fleet, &by_serving);
        }
        let model = model_dir(Some("gpt2"));
        let mut gateway = media_spec_gateway(model.path()).await;
        gateway.forwards_media_refs = true;
        let workers = [
            (HTTP, WorkerType::Regular, Serving::Yes),
            (GRPC, WorkerType::Regular, Serving::Stalled),
        ];
        let gateway = named_families_over(gateway, &workers);
        let fleet = "a stalled gRPC worker while the config loads";
        assert_drawn(&gateway, hinted, fleet, &[("http", 1.0)]);
        assert_eq!(gateway.router_spec("m"), SpecRead::Loading);
    }

    /// A gRPC regular worker and the prefill worker of a gRPC PD pair run
    /// a request's images and videos themselves, so their routers select
    /// only a worker with a vision encoder. The PD router refuses an image
    /// with `400` if no prefill worker has one. So the draw counts no other
    /// worker for an image. With a cache salt, it counts only those that
    /// also give the salt. Text counts every worker. In an EPD family the
    /// encode worker runs them, so there the prefill worker needs no vision
    /// encoder. Under Grand Central, a spec that binds the model no encode
    /// plan takes the EPD family out, and the gRPC regular router still asks
    /// a vision encoder of its workers.
    #[test]
    fn a_grpc_regular_or_pd_family_weighs_only_workers_with_vision_for_an_image() {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};
        use smg_worker::labels::SUPPORTS_VISION_LABEL;
        use WorkerType::{Decode, Prefill, Regular};

        use crate::routers::common::placement::tests::engine_on;

        let register =
            |gateway: &Gateway, url: &str, role: WorkerType, vision: &str, fields: &str| {
                let worker = BasicWorkerBuilder::new(url)
                    .connection_mode(GRPC)
                    .worker_type(role)
                    .runtime_type(RuntimeType::Sglang)
                    .label(SUPPORTS_VISION_LABEL, vision)
                    .label(CACHE_PARTITION_FIELDS_LABEL, fields)
                    .model(ModelCard::new("m"))
                    .status(WorkerStatus::Ready)
                    .build();
                gateway.worker_registry.register(Arc::new(worker)).unwrap();
            };
        let gateway = named_family_gateway(&[]);
        register(&gateway, "grpc://r1:8000", Regular, "true", "cache_salt");
        register(&gateway, "grpc://r2:8000", Regular, "true", "");
        register(&gateway, "grpc://r3:8000", Regular, "false", "cache_salt");
        register(&gateway, "grpc://p1:8000", Prefill, "false", "cache_salt");
        register(&gateway, "grpc://d:8000", Decode, "true", "cache_salt");
        let image = media_demand(true);
        let salt = partition(Some("s"), None);
        let none = partition(None, None);
        let fleet = "3 SGLang regular workers, 2 with vision; a pair whose prefill has none";
        for (epd, partition, expected) in [
            (image, none, &[("grpc", 1.0)][..]),
            (image, salt, &[("grpc", 1.0)]),
            (EpdDemand::Pair, none, &[("grpc", 0.6), ("grpc_pd", 0.4)]),
            (EpdDemand::Pair, salt, &[("grpc", 0.5), ("grpc_pd", 0.5)]),
        ] {
            assert_drawn_with(&gateway, "m", epd, partition, fleet, expected);
        }
        register(&gateway, "grpc://p2:8000", Prefill, "true", "cache_salt");
        let fleet = "and a second prefill worker, with vision";
        let third = 1.0 / 3.0;
        for (partition, expected) in [
            (none, &[("grpc", 0.5), ("grpc_pd", 0.5)][..]),
            (salt, &[("grpc", third), ("grpc_pd", 2.0 * third)]),
        ] {
            assert_drawn_with(&gateway, "m", image, partition, fleet, expected);
        }
        let gateway = named_family_gateway(&[(HTTP, Regular, Serving::Stalled)]);
        let blind_prefill = [(Prefill, SUPPORTS_VISION_LABEL, "false")];
        register_vllm_epd_labelled(&gateway, "true", &[], &blind_prefill);
        let fleet = "vLLM EPD whose prefill worker has no vision encoder, stalled HTTP";
        assert_drawn(&gateway, image, fleet, &[("grpc_epd", 1.0)]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let single = PolicySpec::preset("round_robin").expect("a stock preset");
        engine_on(
            &policies,
            AppliedSpec::validate(&single).expect("a valid document"),
        );
        let gateway = named_families_over(
            Gateway::new(Arc::new(WorkerRegistry::new())).with_policies(Arc::new(policies)),
            &[(HTTP, Regular, Serving::Yes)],
        );
        register(&gateway, "grpc://blind:8000", Regular, "false", "");
        let fleet = "Grand Central, single preset, gRPC worker with no vision encoder, ready HTTP";
        assert_drawn(&gateway, image, fleet, &[("http", 1.0)]);
        let halves = [("grpc", 0.5), ("http", 0.5)];
        assert_drawn(&gateway, EpdDemand::Pair, fleet, &halves);
    }

    /// The chat, generate and Messages routes tell the draw if the request
    /// carries media. A completion request is text. The encode worker is
    /// down and the HTTP worker is stalled, so a request with media goes to
    /// HTTP and a text request goes to the EPD family. A responses request
    /// goes to HTTP, because the EPD router refuses it.
    #[tokio::test]
    async fn a_route_draws_by_what_its_request_needs() {
        use serde_json::json;
        use Serving::{NotReady, Stalled, Yes};
        use WorkerType::{Decode, Encode, Prefill, Regular};
        let gateway = named_family_gateway(&[
            (GRPC, Encode, NotReady),
            (GRPC, Prefill, Yes),
            (GRPC, Decode, Yes),
            (HTTP, Regular, Stalled),
        ]);
        let tenant = test_tenant_meta();
        let image = "https://example.com/cat.png";
        let chat_image = json!([{"type": "image_url", "image_url": {"url": image}}]);
        let messages_image = json!([{"type": "image", "source": {"type": "url", "url": image}}]);
        for (media, expected) in [(false, "grpc_epd"), (true, "http")] {
            let chat = json!({
                "model": "m",
                "messages": [{"role": "user", "content": if media { chat_image.clone() } else { json!("hi") }}],
            });
            let mut generate = json!({"model": "m", "text": "hi"});
            let messages = json!({
                "model": "m",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": if media { messages_image.clone() } else { json!("hi") }}],
            });
            if media {
                generate["image_data"] = json!(image);
            }
            for draw in 0..20 {
                let mut answers = vec![
                    (
                        "chat",
                        gateway
                            .route_chat(None, &tenant, Arc::new(body(chat.clone())), "m")
                            .await,
                    ),
                    (
                        "generate",
                        gateway
                            .route_generate(None, &tenant, body(generate.clone()), "m")
                            .await,
                    ),
                    (
                        "messages",
                        gateway
                            .route_messages(None, &tenant, Arc::new(body(messages.clone())), "m")
                            .await,
                    ),
                ];
                if !media {
                    let completion = body(json!({"model": "m", "prompt": "hi"}));
                    answers.push((
                        "completion",
                        gateway
                            .route_completion(None, &tenant, completion, "m")
                            .await,
                    ));
                }
                let responses = body(json!({"model": "m", "input": "hi"}));
                let responses = gateway.route_responses(None, &tenant, responses, "m").await;
                for (route, response, expected) in answers
                    .into_iter()
                    .map(|(route, response)| (route, response, expected))
                    .chain([("responses", responses, "http")])
                {
                    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .unwrap();
                    assert_eq!(bytes, expected, "{route}, media {media}, draw {draw}");
                }
            }
        }
    }

    /// The cache partition fields of a request with `cache_salt` and
    /// `extra_key`.
    fn partition(cache_salt: Option<&str>, extra_key: Option<&str>) -> CachePartitionDemand {
        CachePartitionDemand::of(&CachePartition {
            cache_salt,
            extra_key,
            lora_path: None,
        })
    }

    /// Registers a ready SGLang gRPC regular worker of model `m` at `url`
    /// whose cache partition fields label is `fields`.
    fn register_sglang_regular(gateway: &Gateway, url: &str, fields: &str) {
        let worker = BasicWorkerBuilder::new(url)
            .connection_mode(GRPC)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .label(CACHE_PARTITION_FIELDS_LABEL, fields)
            .model(ModelCard::new("m"))
            .status(WorkerStatus::Ready)
            .build();
        gateway.worker_registry.register(Arc::new(worker)).unwrap();
    }

    /// A gRPC router refuses a request if no worker that it can select
    /// gives the request's cache partition fields to its engine. So a gRPC
    /// family weighs only the workers that give them. The SGLang worker
    /// gives the fields that its label lists, and the TokenSpeed worker
    /// lists none. The HTTP worker sends them in the request body.
    #[test]
    fn a_grpc_family_weighs_only_the_workers_that_give_the_cache_partition_fields() {
        use Serving::Yes;
        use WorkerType::Regular;
        let gateway = named_family_gateway(&[(HTTP, Regular, Yes), (GRPC, Regular, Yes)]);
        register_sglang_regular(&gateway, "grpc://s:8000", "cache_salt");
        let fleet = "HTTP, TokenSpeed gRPC, SGLang gRPC that gives cache_salt";
        let third = 1.0 / 3.0;
        for (demand, expected) in [
            (
                partition(None, None),
                &[("http", third), ("grpc", 2.0 * third)][..],
            ),
            (partition(Some("s"), None), &[("http", 0.5), ("grpc", 0.5)]),
            (partition(None, Some("k")), &[("http", 1.0)]),
        ] {
            assert_drawn_with(&gateway, "m", EpdDemand::Pair, demand, fleet, expected);
        }
    }

    /// The prefill and the decode worker of a pair must both give the
    /// request's cache partition fields. The encode worker takes no field,
    /// so it needs no label. The HTTP worker is stalled, so it gets the
    /// requests that no pair can take. A vLLM wire carries `cache_salt`.
    #[test]
    fn a_pair_takes_a_partitioned_request_only_if_both_its_workers_give_the_fields() {
        use WorkerType::{Decode, Prefill, Regular};
        let salt = partition(Some("s"), None);
        let image = media_demand(true);
        for (giving, expected) in [
            (&[Prefill, Decode][..], "grpc_epd"),
            (&[Prefill], "http"),
            (&[Decode], "http"),
        ] {
            let gateway = named_family_gateway(&[(HTTP, Regular, Serving::Stalled)]);
            register_vllm_epd_giving(&gateway, "true", giving);
            let fleet = ("vLLM EPD, stalled HTTP, cache_salt given by", giving);
            assert_drawn_with(&gateway, "m", image, salt, fleet, &[(expected, 1.0)]);
            assert_drawn_with(
                &gateway,
                "m",
                EpdDemand::Pair,
                salt,
                fleet,
                &[(expected, 1.0)],
            );
            assert_drawn(&gateway, image, fleet, &[("grpc_epd", 1.0)]);
        }
    }

    /// Each route tells the draw the cache partition fields of its request.
    /// The SGLang gRPC worker gives `cache_salt` and not `extra_key`, and
    /// the HTTP worker is stalled. So a chat, generate, completion or
    /// Messages request with an extra key goes to HTTP. The gRPC wire
    /// forwards no field on an embedding, classify or decisions request, so
    /// such a request with a salt goes to HTTP too.
    #[tokio::test]
    async fn a_route_draws_by_the_cache_partition_fields_of_its_request() {
        use serde_json::json;
        let gateway = named_family_gateway(&[(HTTP, WorkerType::Regular, Serving::Stalled)]);
        register_sglang_regular(&gateway, "grpc://s:8000", "cache_salt");
        let tenant = test_tenant_meta();
        for (field, generation, unforwarded) in [
            (None, "grpc", "grpc"),
            (Some("cache_salt"), "grpc", "http"),
            (Some("extra_key"), "http", "http"),
        ] {
            let with = |mut request: Value| {
                if let Some(field) = field {
                    request[field] = json!("secret");
                }
                request
            };
            let chat = with(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            }));
            let generate = with(json!({"model": "m", "text": "hi"}));
            let completion = with(json!({"model": "m", "prompt": "hi"}));
            let messages = with(json!({
                "model": "m",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            }));
            let input = with(json!({"model": "m", "input": "hi"}));
            let decisions = with(json!({
                "model": "m",
                "input": "Evidence.",
                "questions": [{"type": "predicate", "instructions": "Is it true?"}],
            }));
            for draw in 0..20 {
                let answers = [
                    (
                        "chat",
                        gateway
                            .route_chat(None, &tenant, Arc::new(body(chat.clone())), "m")
                            .await,
                        generation,
                    ),
                    (
                        "generate",
                        gateway
                            .route_generate(None, &tenant, body(generate.clone()), "m")
                            .await,
                        generation,
                    ),
                    (
                        "completion",
                        gateway
                            .route_completion(None, &tenant, body(completion.clone()), "m")
                            .await,
                        generation,
                    ),
                    (
                        "messages",
                        gateway
                            .route_messages(None, &tenant, Arc::new(body(messages.clone())), "m")
                            .await,
                        generation,
                    ),
                    (
                        "embeddings",
                        gateway
                            .route_embeddings(None, &tenant, body(input.clone()), "m")
                            .await,
                        unforwarded,
                    ),
                    (
                        "classify",
                        gateway
                            .route_classify(None, &tenant, body(input.clone()), "m")
                            .await,
                        unforwarded,
                    ),
                    (
                        "decisions",
                        gateway
                            .route_decisions(None, &tenant, body(decisions.clone()), "m")
                            .await,
                        unforwarded,
                    ),
                ];
                for (route, response, expected) in answers {
                    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .unwrap();
                    assert_eq!(bytes, expected, "{route}, {field:?}, draw {draw}");
                }
            }
        }
    }

    /// The draw pairs workers by the routers' pairing mode. Under `strict`,
    /// workers that name no runtime cannot pair, so a stalled HTTP worker
    /// gets the requests.
    #[test]
    fn the_draw_pairs_workers_by_the_routers_pairing_mode() {
        use WorkerType::{Decode, Prefill, Regular};
        for (mode, expected) in [
            (PdPairingMode::Lenient, "grpc_pd"),
            (PdPairingMode::Strict, "http"),
        ] {
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(mode);
            let gateway =
                Gateway::new(Arc::new(WorkerRegistry::new())).with_policies(Arc::new(policies));
            let gateway = named_families_over(gateway, &[(HTTP, Regular, Serving::Stalled)]);
            // The fixture's workers run TokenSpeed, which always names a KV
            // transport, so they pair under `strict`. This pair names no
            // runtime.
            for (url, role) in [("grpc://p:8000", Prefill), ("grpc://d:8000", Decode)] {
                register_worker_in(&gateway, url, GRPC, role, WorkerStatus::Ready);
            }
            assert_drawn(
                &gateway,
                EpdDemand::Pair,
                format!("{mode:?}, stalled HTTP worker, pair with no runtime"),
                &[(expected, 1.0)],
            );
        }
    }

    /// A PD family gets weight only from a pair that can serve. On gRPC, an
    /// SGLang prefill and a vLLM decode never pair, so a stalled HTTP worker
    /// gets the requests.
    #[test]
    fn a_pd_family_with_no_pair_that_can_serve_takes_no_request() {
        use RuntimeType::{Sglang, Vllm};
        for (decode, expected) in [(Sglang, "grpc_pd"), (Vllm, "http")] {
            let gateway = named_family_gateway(&[(HTTP, WorkerType::Regular, Serving::Stalled)]);
            for (url, role, runtime) in [
                ("grpc://p:8000", WorkerType::Prefill, Sglang),
                ("grpc://d:8000", WorkerType::Decode, decode),
            ] {
                gateway
                    .worker_registry
                    .register(Arc::new(
                        BasicWorkerBuilder::new(url)
                            .connection_mode(GRPC)
                            .worker_type(role)
                            .runtime_type(runtime)
                            .model(ModelCard::new("m"))
                            .status(WorkerStatus::Ready)
                            .build(),
                    ))
                    .unwrap();
            }
            assert_drawn(
                &gateway,
                EpdDemand::Pair,
                format!("stalled HTTP, SGLang prefill, {decode:?} decode"),
                &[(expected, 1.0)],
            );
        }
    }

    /// The decisions route counts only workers that can take a decision. A
    /// vLLM gRPC worker cannot, so it gives no weight to a gRPC family whose
    /// SGLang worker is down.
    #[tokio::test]
    async fn decisions_go_to_the_family_that_can_serve_them() {
        use RuntimeType::{Sglang, Vllm};
        use WorkerStatus::{NotReady, Ready};
        // The router of the down family does not answer 200.
        let (serves, down) = (router_ids::HTTP_REGULAR, router_ids::GRPC_REGULAR);
        for (serves, down, http, sglang) in [
            (serves.clone(), down.clone(), Ready, NotReady),
            (down, serves, NotReady, Ready),
        ] {
            let gateway = test_gateway(true);
            gateway.register_router(serves, Arc::new(DecisionsStubRouter));
            gateway.register_router(down, Arc::new(PdStubRouter));
            for (url, mode, runtime, status) in [
                ("http://w0:8000", HTTP, Sglang, http),
                ("grpc://w1:8000", GRPC, Sglang, sglang),
                ("grpc://w2:8000", GRPC, Vllm, Ready),
            ] {
                gateway
                    .worker_registry
                    .register(Arc::new(
                        BasicWorkerBuilder::new(url)
                            .connection_mode(mode)
                            .runtime_type(runtime)
                            .model(ModelCard::new("m"))
                            .status(status)
                            .build(),
                    ))
                    .unwrap();
            }
            for call in 0..50 {
                assert_eq!(
                    decision_status(&gateway, "m").await,
                    StatusCode::OK,
                    "call {call}, HTTP {http:?}, SGLang gRPC {sglang:?}"
                );
            }
        }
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

        let turn = |rid: Value, thread: bool| -> CreateMessageRequest {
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
