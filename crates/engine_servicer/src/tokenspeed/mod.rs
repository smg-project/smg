//! The `tokenspeed.grpc.scheduler.TokenSpeedScheduler` servicer in Rust, the
//! default for TokenSpeed: the contract the deprecated Python servicer in
//! `smg_grpc_servicer.tokenspeed` serves, over the msgpack ZMQ wire a
//! headless TokenSpeed scheduler dials (what `ts serve --headless` speaks to
//! the Router's direct lane). The Router cannot tell the two implementations
//! apart; Python keeps the lifecycle, launching the headless scheduler and
//! driving this server through the binding.

mod encode;
mod engine;
mod generate;
mod info;
mod service;
#[cfg(test)]
#[path = "../../tests/unit/tokenspeed/tests.rs"]
mod tests;

use std::{sync::Arc, time::Duration};

use engine_zmq_adapter::{
    EncodeRendezvous, GridTensors, PositionFacts, StructuredOutputBackend,
    StructuredOutputsBackendConfig, StructuredOutputsSupport,
};
use engine_zmq_client::{protocol::handshake::REQUEST_KIND_ENCODE, ConnectedEngine};
use llm_tokenizer::traits::Tokenizer;
use smg_grpc_client::{
    tokenspeed_encoder_proto::token_speed_encoder_server::TokenSpeedEncoderServer,
    tokenspeed_proto::token_speed_scheduler_server::TokenSpeedSchedulerServer,
};
use tonic::service::Routes;

use crate::{
    engine_link::{EngineLink, TokenizerSlot},
    health_probe,
    kv_events::{record_with_queue, KvEventRelay, RankLoads, TOKENSPEED_DISABLED_MESSAGE},
    metrics::{Identity, ServicerMetrics},
    servicer::{self, Shared, WireState},
    servicer_config::{OneAddress, Publisher},
    ServicerConfig, ServicerError,
};

/// The gRPC service name, as the health service reports it.
pub const SERVICE_NAME: &str = "tokenspeed.grpc.scheduler.TokenSpeedScheduler";
/// The encoder service's name, which health reports in the encode role (the
/// gRPC servicer's primary service there).
pub const ENCODER_SERVICE_NAME: &str = "tokenspeed.grpc.encoder.TokenSpeedEncoder";
/// The `wire` label of this servicer's metrics.
const WIRE: &str = "tokenspeed";
/// The knob the Python servicer reads its health probe's bound from, in
/// seconds; this servicer reads the same one.
const HEALTH_CHECK_TIMEOUT_ENV: &str = "TOKENSPEED_HEALTH_CHECK_TIMEOUT";

/// What `GetModelInfo` and `GetServerInfo` report: the facts the Python
/// servicer reads off TokenSpeed's `ModelConfig` and `ServerArgs`, which the
/// launcher computes from the same config before the engine starts.
#[derive(Debug, Clone, Default)]
pub struct TokenSpeedModelInfo {
    pub model_path: String,
    pub served_model_name: String,
    pub tokenizer_path: String,
    pub model_type: String,
    pub architectures: Vec<String>,
    pub max_context_length: i32,
    pub max_req_input_len: i32,
    pub vocab_size: i32,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: i32,
    pub bos_token_id: i32,
    pub weight_version: String,
    pub default_sampling_params_json: String,
    pub supports_vision: bool,
    pub supports_multimodal: bool,
    /// `smg.grpc.common.Modality` values.
    pub supported_modalities: Vec<i32>,
    /// Whether the language model's rotary positions are MRoPE (the text rope
    /// config carries an `mrope_section`), which the launcher reads off the
    /// checkpoint: a multimodal item's grid tensors then feed a position
    /// table the adapter computes for the families whose rule it has (from
    /// `architectures` / `model_type` and the three layout facts below) and
    /// refuses for the rest; `Some(false)` lets a patch-layout grid through;
    /// `None` (a launcher that does not say) refuses as before.
    pub mrope_positions: Option<bool>,
    /// The vision tower's spatial merge size (`vision_config.spatial_merge_size`),
    /// one of the position rule's inputs; `None` when the checkpoint has none.
    pub spatial_merge_size: Option<u32>,
    /// The checkpoint's image placeholder token id (`image_token_id`), which
    /// the position rule checks each image span against.
    pub image_token_id: Option<u32>,
    /// The checkpoint's video placeholder token id (`video_token_id`).
    pub video_token_id: Option<u32>,
    /// The Qwen3-Omni rule's clock (`thinker_config.position_id_per_seconds`):
    /// the positions one second of media spans on the time axis. The launcher
    /// reads it as the engine does, the engine's default for a thinker that
    /// leaves it unsaid; `None` (no thinker, or not a number) refuses the
    /// family's items by the fact's name.
    pub position_id_per_seconds: Option<f64>,
    /// The seconds one temporal grid of a video spans for that rule when the
    /// item carries no `video_second_per_grid` (`thinker_config.seconds_per_chunk`),
    /// read the same way.
    pub seconds_per_chunk: Option<f64>,
    pub model_dtype: String,
    pub multimodal_encoder_dtype: String,
    /// TokenSpeed's `ServerArgs` as a JSON object, reported as
    /// `GetServerInfo.server_args`: the Router reads its labels (`dp_size`,
    /// `pairing_protocol`, `max_running_requests`, ...) from it.
    pub server_args_json: String,
    /// Launcher-side `scheduler_info` entries as a JSON object (such as
    /// `shm_namespace_id`); the handshake supplies the capacity figures.
    pub scheduler_info_json: String,
    pub tokenspeed_version: String,
    /// The engine's declared constrained-decoding policy (`always`, `requested`,
    /// or "" when it declares none), reported as
    /// `GetServerInfo.constrained_decoding` for the Router's `constrained_decoding`
    /// label.
    pub constrained_decoding: String,
    /// The scheduler's admission window (`max_num_seqs`), reported as
    /// `max_running_requests`; the handshake's figure is the fallback.
    pub max_running_requests: i32,
    /// The attention data-parallel size the launcher configured; the
    /// handshake's figure wins once the engines are up.
    pub data_parallel_size: i32,
    /// TokenSpeed's ZMQ KV-event publisher endpoint and topic; an empty
    /// endpoint means `SubscribeKvEvents` is UNIMPLEMENTED.
    pub kv_events_endpoint: String,
    /// The same config's `replay_endpoint` (the publisher's replay ROUTER),
    /// or empty when it runs none: what the relay asks for gaps in flight
    /// and for the batches published before its subscription joined.
    pub kv_events_replay_endpoint: String,
    pub kv_events_topic: String,
}

impl TokenSpeedModelInfo {
    /// What a multimodal item's grid tensors are for this model
    /// ([`GridTensors`]): the family's rule reads the facts it needs of the
    /// ones the launcher shipped.
    pub(super) fn grid_tensors(&self) -> GridTensors {
        GridTensors::for_model(
            &self.architectures,
            &self.model_type,
            self.mrope_positions,
            PositionFacts {
                spatial_merge_size: self.spatial_merge_size,
                image_token_id: self.image_token_id,
                video_token_id: self.video_token_id,
                position_id_per_seconds: self.position_id_per_seconds,
                seconds_per_chunk: self.seconds_per_chunk,
            },
        )
    }
}

/// What the scheduler enforces of a structured request, read off the
/// launcher's `server_args`: the `grammar_backend` the launcher resolved
/// (TokenSpeed's `--grammar-backend`, `xgrammar` or `none`: `none` unless
/// set, `xgrammar` for the checkpoints the engine defaults so). `none`
/// enforces nothing: the scheduler refuses such a request at admission with
/// a 400 that reaches the caller as INTERNAL with `BARE_ENGINE_ABORT` from
/// an engine that declares no status columns, or as INVALID_ARGUMENT with
/// the engine's reason from one that does; refusing before the scheduler
/// gives the caller's error on either. `xgrammar` compiles all four kinds, a JSON
/// schema with the features it lacks dropped. A launcher that wrote no
/// backend could not tell (a checkpoint default not resolved yet, or an
/// older launcher), and a name this servicer does not know is not one the
/// engine starts with: nothing is judged ahead of the engine then. The
/// adapter refuses a constraint outside this before the scheduler, as on
/// every wire.
pub(super) fn structured_outputs_support(model: &TokenSpeedModelInfo) -> StructuredOutputsSupport {
    use StructuredOutputsBackendConfig::{Other, Pinned};

    let args: serde_json::Value = serde_json::from_str(&model.server_args_json).unwrap_or_default();
    let backend = args
        .get("grammar_backend")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    match backend {
        "none" => StructuredOutputsSupport::DISABLED,
        "xgrammar" => Pinned(StructuredOutputBackend::Xgrammar).into(),
        _ => Other.into(),
    }
}

/// The encode role's rendezvous, read off the launch's server args
/// (`disaggregation_mode == "encode"`, `--disaggregation-bootstrap-port`,
/// and `encode_bootstrap_host`, the worker's own address as the launcher
/// adds it, the way the gRPC servicer's encoder fills it); `None` for the
/// other roles. An encode launch without the host or the port is refused
/// before anything starts.
pub(super) fn encode_role(
    model: &TokenSpeedModelInfo,
) -> Result<Option<EncodeRendezvous>, ServicerError> {
    let args: serde_json::Value = serde_json::from_str(&model.server_args_json).unwrap_or_default();
    if args
        .get("disaggregation_mode")
        .and_then(serde_json::Value::as_str)
        != Some("encode")
    {
        return Ok(None);
    }
    let bootstrap_host = args
        .get("encode_bootstrap_host")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|host| !host.is_empty() && !is_unspecified_address(host))
        .ok_or_else(|| {
            ServicerError::InvalidConfig(
                "the encode role needs encode_bootstrap_host in the server args: the worker's \
                 own address, one the prefill side can reach, which the launcher adds (it read \
                 none, or an unspecified one)"
                    .to_string(),
            )
        })?
        .to_string();
    let bootstrap_port = args
        .get("disaggregation_bootstrap_port")
        .and_then(serde_json::Value::as_i64)
        .and_then(|port| i32::try_from(port).ok())
        .filter(|port| *port > 0)
        .ok_or_else(|| {
            ServicerError::InvalidConfig(
                "the encode role needs disaggregation_bootstrap_port in the server args"
                    .to_string(),
            )
        })?;
    Ok(Some(EncodeRendezvous {
        bootstrap_host,
        bootstrap_port,
    }))
}

/// An address no peer can dial (`0.0.0.0`, `::`): a launch's `--host`, never
/// a rendezvous.
fn is_unspecified_address(host: &str) -> bool {
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|address| address.is_unspecified())
}

/// What `SubscribeKvEvents` is refused with when no publisher is relayed:
/// the launcher's line for a publisher it left off for the model's sake
/// (`kv_events_left_off` in the server args), else the wire's standing text.
pub(super) fn kv_events_refusal(model: &TokenSpeedModelInfo) -> String {
    let args: serde_json::Value = serde_json::from_str(&model.server_args_json).unwrap_or_default();
    args.get("kv_events_left_off")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|left_off| !left_off.is_empty())
        .unwrap_or(TOKENSPEED_DISABLED_MESSAGE)
        .to_string()
}

/// The role this servicer was launched for against what the engines'
/// handshakes list: the encode role needs every engine to list the encode
/// request (an engine before the wire carried it lists none and cannot take
/// the role: the Python servicer serves it there); any other role refuses an
/// engine that lists encode alone (a disaggregated encode worker dialled a
/// servicer launched for a language role).
pub(super) fn check_role_against_wire(
    encode_role: bool,
    engines: &[ConnectedEngine],
) -> Result<(), String> {
    let lists_encode = |engine: &ConnectedEngine| {
        engine
            .ready_response
            .lists_request_kind(REQUEST_KIND_ENCODE)
    };
    if encode_role {
        if let Some(engine) = engines.iter().find(|engine| !lists_encode(engine)) {
            return Err(format!(
                "the encode role needs the engine's encode request on the msgpack wire, which \
                 this engine's handshake does not list (request_types {:?}): a TokenSpeed that \
                 serves it, or the Python servicer (--servicer-impl python), serves this worker",
                engine.ready_response.request_types
            ));
        }
        return Ok(());
    }
    if let Some(engine) = engines
        .iter()
        .find(|engine| lists_encode(engine) && !engine.ready_response.takes_generate())
    {
        return Err(format!(
            "the engine's handshake lists the encode request alone (a disaggregated encode \
             worker; request_types {:?}), but this servicer was launched for another role: \
             launch it with --disaggregation-mode encode",
            engine.ready_response.request_types
        ));
    }
    Ok(())
}

/// How to bind, where the engines dial in, and what to advertise.
#[derive(Debug, Clone)]
pub struct TokenSpeedServicerConfig {
    /// The listener, the scheduler's endpoints, the tokenizer directory and
    /// the start-up bounds. `handshake_address` is what the headless
    /// scheduler dials (its `--data-parallel-address`/
    /// `--data-parallel-rpc-port`), `engine_count` the attention
    /// data-parallel size; without `tokenizer_dir`, requests carrying string
    /// stops are refused.
    pub servicer: ServicerConfig,
    pub model: TokenSpeedModelInfo,
}

/// The servicer's `GetLoads` figures, read for the load record the relay
/// attaches to every batch it streams.
impl RankLoads for State {
    fn rank_load_with_status(
        &self,
        dp_rank: Option<i32>,
    ) -> Option<(smg_grpc_client::common_proto::EngineLoad, bool)> {
        // A connected rank reads its own entry (zero-filled until its first
        // load tail), never another rank's figures; a rank past the
        // connected ones gets no record, an encode worker none at all.
        let (load, reported) = info::rank_load_with_status(self, dp_rank)?;
        Some((
            record_with_queue(&load, load.num_waiting_uncached_tokens),
            reported,
        ))
    }

    fn engine_link(&self) -> &EngineLink {
        &self.shared.engine
    }

    fn rank_count(&self) -> usize {
        self.shared.rank_count(self.model.data_parallel_size)
    }
}

pub(super) struct State {
    pub(super) model: TokenSpeedModelInfo,
    /// What every servicer's state shares: the engine link, the admitted
    /// requests, the KV-event relay, the metrics and the serving switch.
    pub(super) shared: Shared,
    /// Loaded once alongside the engine connect; `Some(None)` records a load
    /// that failed (string stops are then refused).
    pub(super) tokenizer: TokenizerSlot,
    /// The disaggregated encode role's rendezvous when this servicer runs it
    /// (`--disaggregation-mode encode`): the encoder service is mounted,
    /// `Generate` refused, and the engine's handshake must list the encode
    /// request.
    pub(super) encode_role: Option<EncodeRendezvous>,
    /// How long `HealthCheck`'s probe waits for the scheduler
    /// ([`HEALTH_CHECK_TIMEOUT_ENV`]).
    pub(super) health_probe_timeout: Duration,
    /// What `SubscribeKvEvents` is refused with when no publisher is relayed
    /// ([`kv_events_refusal`]).
    pub(super) kv_events_disabled: String,
}

impl WireState for State {
    fn shared(&self) -> &Shared {
        &self.shared
    }
}

impl State {
    pub(super) fn tokenizer(&self) -> Option<&Arc<dyn Tokenizer>> {
        self.tokenizer.get().and_then(Option::as_ref)
    }
}

/// A running Rust TokenSpeed servicer. `start` returns once the gRPC
/// listener is bound; the engines connect in the background and gate health.
pub struct TokenSpeedServicerServer {
    server: servicer::Server,
    state: Arc<State>,
}

impl TokenSpeedServicerServer {
    /// Validate, bind, and serve on a dedicated runtime thread.
    pub fn start(config: TokenSpeedServicerConfig) -> Result<Self, ServicerError> {
        Self::start_inner(config, None)
    }

    /// [`Self::start`] with the tokenizer supplied instead of loaded from
    /// `tokenizer_dir`, for a lifecycle owner that already loaded it.
    pub fn start_with_tokenizer(
        config: TokenSpeedServicerConfig,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Result<Self, ServicerError> {
        Self::start_inner(config, Some(tokenizer))
    }

    fn start_inner(
        config: TokenSpeedServicerConfig,
        tokenizer: Option<Arc<dyn Tokenizer>>,
    ) -> Result<Self, ServicerError> {
        config.servicer.validate_with_publisher(&Publisher {
            endpoint: &config.model.kv_events_endpoint,
            replay_endpoint: &config.model.kv_events_replay_endpoint,
            ranks: u32::try_from(config.model.data_parallel_size).unwrap_or(1),
            one_address: OneAddress::Connects("TokenSpeed"),
            binds_ipv6: true,
        })?;
        if config.model.model_path.trim().is_empty() {
            return Err(ServicerError::InvalidConfig(
                "model_path must not be empty".to_string(),
            ));
        }
        // One publisher per data-parallel rank: the launcher's width (the
        // handshake's figure, which may differ, is not known yet).
        let kv_relay = KvEventRelay::for_publisher(
            &config.model.kv_events_endpoint,
            Some(&config.model.kv_events_replay_endpoint),
            &config.model.kv_events_topic,
            u32::try_from(config.model.data_parallel_size).unwrap_or(1),
        );
        let metrics = ServicerMetrics::new(
            &Identity {
                model: config.model.served_model_name.clone(),
                wire: WIRE,
                ranks: config.servicer.engine_count,
                max_model_len: u32::try_from(config.model.max_context_length).unwrap_or(0),
                matches_string_stops: true,
                // Media reach this wire as the router's preprocessed tensors: the
                // router-side families are their measurement.
                processes_media: false,
            },
            config.servicer.metrics_bind_address.is_some(),
        )?;
        let encode_role = encode_role(&config.model)?;
        let kv_events_disabled = kv_events_refusal(&config.model);
        let state = Arc::new(State {
            model: config.model,
            shared: Shared::new(
                kv_relay,
                metrics,
                config.servicer.tokenizer_dir.clone(),
                config.servicer.warmup_nonce.clone(),
            ),
            tokenizer: TokenizerSlot::new(),
            encode_role,
            health_probe_timeout: health_probe::timeout_from_env(HEALTH_CHECK_TIMEOUT_ENV),
            kv_events_disabled,
        });
        if let Some(tokenizer) = tokenizer {
            let _ = state.tokenizer.set(Some(tokenizer));
        }
        let scheduler = TokenSpeedSchedulerServer::new(service::TokenSpeedService {
            state: Arc::clone(&state),
        })
        .max_decoding_message_size(usize::MAX)
        .max_encoding_message_size(usize::MAX);
        // The encode role mounts the encoder service next to the scheduler's
        // discovery surface and reports health under the encoder's name, as
        // the gRPC servicer does.
        let (routes, service_name) = match &state.encode_role {
            Some(rendezvous) => (
                Routes::new(scheduler).add_service(
                    TokenSpeedEncoderServer::new(encode::TokenSpeedEncodeService {
                        state: Arc::clone(&state),
                        rendezvous: rendezvous.clone(),
                    })
                    .max_decoding_message_size(usize::MAX)
                    .max_encoding_message_size(usize::MAX),
                ),
                ENCODER_SERVICE_NAME,
            ),
            None => (Routes::new(scheduler), SERVICE_NAME),
        };
        let connect_state = Arc::clone(&state);
        let server = servicer::Server::start(
            "smg-tokenspeed-servicer",
            config.servicer,
            service_name,
            "TokenSpeed",
            &state,
            routes,
            move |inputs| engine::connect_engine(connect_state, inputs),
        )?;
        Ok(Self { server, state })
    }

    /// The bound `ip:port`.
    pub fn address(&self) -> String {
        self.server.address()
    }

    /// The metrics listener's bound `ip:port`; `None` when none was asked for.
    pub fn metrics_address(&self) -> Option<String> {
        self.server.metrics_address()
    }

    pub fn running(&self) -> bool {
        self.server.running()
    }

    /// Whether the engine handshake completed.
    pub fn engine_ready(&self) -> bool {
        self.state.shared.engine_ready()
    }

    /// Report a sign of life from the scheduler process while the handshake
    /// runs: the lifecycle owner that launched it calls this each time it
    /// polls the process and finds it alive. Each report resets the
    /// handshake's silence bound (`engine_startup_timeout`); the ceiling
    /// (`engine_startup_ceiling`) still holds. A no-op once the scheduler is
    /// connected.
    pub fn note_engine_alive(&self) {
        self.state.shared.note_engine_alive();
    }

    pub fn last_error(&self) -> Result<Option<String>, ServicerError> {
        self.server.last_error()
    }

    /// Announce SERVING (`true`) or drain (`false`): health flips at once,
    /// new admission closes while in-flight streams keep running until `stop`.
    pub fn set_serving(&self, serving: bool) {
        self.state.shared.set_serving(serving);
    }

    /// Hold (`false`) or release (`true`) readiness alone: health flips as
    /// with `set_serving`, admission stays open to the lifecycle owner's own
    /// requests (its planned warm-up before SERVING, `smg-warmup-<nonce>-<n>`
    /// with the configured `warmup_nonce`, else `smg-warmup-<n>`) and to
    /// nothing else, so the warm-up's steps share the engine with no client
    /// request. `set_serving(false)` is the drain switch and closes admission
    /// as well.
    pub fn set_ready(&self, ready: bool) {
        self.state.shared.set_ready(ready);
    }

    /// Whether the KV-event relay's subscriptions have reached the scheduler's
    /// publishers, or there is none to wait for (events off, a relay told to
    /// start lazily, one that gave up). The lifecycle owner holds its planned
    /// warm-up until then, so the warm-up's batches start the relay's
    /// history and a gateway that subscribes later gets the scheduler's whole
    /// life.
    pub fn kv_relay_subscribed(&self) -> bool {
        self.state.shared.kv_relay_subscribed()
    }

    /// Admitted requests still preprocessing, streaming, or unwinding an abort.
    pub fn active_requests(&self) -> usize {
        self.state.shared.registry.active()
    }

    /// Signal shutdown and wait up to `timeout` for the server thread;
    /// in-flight streams are cancelled with it (which aborts their engine
    /// requests).
    pub fn stop(&self, timeout: Duration) -> Result<(), ServicerError> {
        self.server.stop(&self.state.shared, timeout)
    }
}
