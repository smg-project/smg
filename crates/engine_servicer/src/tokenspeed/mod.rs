//! The TokenSpeed scheduler servicer in Rust over the msgpack ZMQ wire a headless TokenSpeed
//! scheduler dials; the Router cannot tell it from the Python servicer.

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
    load_report::Sample,
    metrics::{Identity, ServicerMetrics},
    realtime::{RealtimeAccountingSnapshot, RealtimeDriver, RealtimeMount},
    servicer::{self, Shared, WireState},
    ServicerConfig, ServicerError,
};

/// The gRPC service name, as the health service reports it.
pub const SERVICE_NAME: &str = "tokenspeed.grpc.scheduler.TokenSpeedScheduler";
/// The gRPC service name health reports when the servicer runs in the encode role.
pub const ENCODER_SERVICE_NAME: &str = "tokenspeed.grpc.encoder.TokenSpeedEncoder";
const WIRE: &str = "tokenspeed";
/// The knob the Python servicer reads its health probe's bound from, in
/// seconds; this servicer reads the same one.
const HEALTH_CHECK_TIMEOUT_ENV: &str = "TOKENSPEED_HEALTH_CHECK_TIMEOUT";

/// The model and server facts `GetModelInfo` and `GetServerInfo` report, as TokenSpeed's
/// `ModelConfig` and `ServerArgs` hold them.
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
    pub supported_modalities: Vec<i32>,
    /// Whether rotary positions are MRoPE; for a family without a position rule, `Some(false)` lets
    /// a patch-layout grid through and `None` (launcher does not say) refuses grid tensors.
    pub mrope_positions: Option<bool>,
    pub spatial_merge_size: Option<u32>,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    /// Positions one second of media spans on the time axis; `None` refuses the Qwen3-Omni family's
    /// items.
    pub position_id_per_seconds: Option<f64>,
    pub seconds_per_chunk: Option<f64>,
    pub model_dtype: String,
    pub multimodal_encoder_dtype: String,
    pub server_args_json: String,
    pub scheduler_info_json: String,
    pub tokenspeed_version: String,
    pub constrained_decoding: String,
    pub max_running_requests: i32,
    pub data_parallel_size: i32,
    /// An empty endpoint means `SubscribeKvEvents` is UNIMPLEMENTED.
    pub kv_events_endpoint: String,
    pub kv_events_replay_endpoint: String,
    pub kv_events_topic: String,
}

impl TokenSpeedModelInfo {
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

/// Under `grammar_backend` `none` a structured request is refused before the scheduler; an unset
/// or unknown backend leaves the judgment to the engine.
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

fn is_unspecified_address(host: &str) -> bool {
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|address| address.is_unspecified())
}

pub(super) fn kv_events_refusal(model: &TokenSpeedModelInfo) -> String {
    let args: serde_json::Value = serde_json::from_str(&model.server_args_json).unwrap_or_default();
    args.get("kv_events_left_off")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|left_off| !left_off.is_empty())
        .unwrap_or(TOKENSPEED_DISABLED_MESSAGE)
        .to_string()
}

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
    pub servicer: ServicerConfig,
    pub model: TokenSpeedModelInfo,
}

impl RankLoads for State {
    fn rank_load_with_status(
        &self,
        dp_rank: Option<i32>,
    ) -> Option<(smg_grpc_client::common_proto::EngineLoad, Sample)> {
        // A connected rank reads its own entry (zero-filled until its first load tail); a rank past
        // the connected ones gets no record, an encode worker none at all.
        let (load, reported) = info::rank_load_with_status(self, dp_rank)?;
        Some((
            record_with_queue(&load, load.num_waiting_uncached_tokens, reported),
            reported,
        ))
    }

    fn engine_link(&self) -> &EngineLink {
        &self.shared.engine
    }

    fn rank_count(&self) -> usize {
        self.shared.rank_count(self.model.data_parallel_size)
    }

    fn realtime_load(&self) -> Option<RealtimeAccountingSnapshot> {
        self.shared.realtime_load()
    }
}

pub(super) struct State {
    pub(super) model: TokenSpeedModelInfo,
    pub(super) shared: Shared,
    /// `Some(None)` records a tokenizer load that failed (string stops are then refused).
    pub(super) tokenizer: TokenizerSlot,
    pub(super) encode_role: Option<EncodeRendezvous>,
    pub(super) health_probe_timeout: Duration,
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

/// A running Rust TokenSpeed servicer.
pub struct TokenSpeedServicerServer {
    server: servicer::Server,
    state: Arc<State>,
}

impl TokenSpeedServicerServer {
    /// Validate, bind, and serve on a dedicated runtime thread.
    pub fn start(config: TokenSpeedServicerConfig) -> Result<Self, ServicerError> {
        Self::start_inner(config, None, None)
    }

    /// [`Self::start`] with the tokenizer supplied instead of loaded from `tokenizer_dir`, for a
    /// lifecycle owner that already loaded it.
    pub fn start_with_tokenizer(
        config: TokenSpeedServicerConfig,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Result<Self, ServicerError> {
        Self::start_inner(config, Some(tokenizer), None)
    }

    /// [`Self::start`] with a native [`RealtimeMount`] attached to `RealtimeService`.
    pub fn start_with_realtime(
        config: TokenSpeedServicerConfig,
        tokenizer: Option<Arc<dyn Tokenizer>>,
        realtime: RealtimeMount,
    ) -> Result<Self, ServicerError> {
        Self::start_inner(config, tokenizer, Some(realtime))
    }

    fn start_inner(
        config: TokenSpeedServicerConfig,
        tokenizer: Option<Arc<dyn Tokenizer>>,
        realtime: Option<RealtimeMount>,
    ) -> Result<Self, ServicerError> {
        config.servicer.validate()?;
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
                reports_cache_hits: false,
                serves_realtime: realtime.is_some(),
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
        let (routes, service_name) = match &state.encode_role {
            Some(rendezvous) => {
                if realtime.is_some() {
                    return Err(ServicerError::InvalidConfig(
                        "realtime service cannot be mounted in the encode role".to_string(),
                    ));
                }
                (
                    Routes::new(scheduler).add_service(
                        TokenSpeedEncoderServer::new(encode::TokenSpeedEncodeService {
                            state: Arc::clone(&state),
                            rendezvous: rendezvous.clone(),
                        })
                        .max_decoding_message_size(usize::MAX)
                        .max_encoding_message_size(usize::MAX),
                    ),
                    ENCODER_SERVICE_NAME,
                )
            }
            None => {
                let realtime_driver = RealtimeDriver::for_state(&state, realtime)?;
                (
                    crate::realtime::add_to_routes(
                        Routes::new(scheduler),
                        "tokenspeed",
                        "TokenSpeed",
                        realtime_driver,
                    ),
                    SERVICE_NAME,
                )
            }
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

    /// Each report resets the handshake's silence bound (`engine_startup_timeout`); the ceiling
    /// (`engine_startup_ceiling`) still holds.
    pub fn note_engine_alive(&self) {
        self.state.shared.note_engine_alive();
    }

    pub fn last_error(&self) -> Result<Option<String>, ServicerError> {
        self.server.last_error()
    }

    /// Announce SERVING (`true`) or drain (`false`): health flips at once, new admission closes
    /// while in-flight streams keep running until `stop`.
    pub fn set_serving(&self, serving: bool) {
        self.state.shared.set_serving(serving);
    }

    /// Holds (`false`) or releases (`true`) readiness: health flips as with `set_serving`, and
    /// while held only warm-up requests (`smg-warmup-<nonce>-<n>`, else `smg-warmup-<n>`) get in.
    pub fn set_ready(&self, ready: bool) {
        self.state.shared.set_ready(ready);
    }

    /// The lifecycle owner holds its warm-up until this is true, so the warm-up's batches start the
    /// relay's history.
    pub fn kv_relay_subscribed(&self) -> bool {
        self.state.shared.kv_relay_subscribed()
    }

    /// Admitted requests still preprocessing, streaming, or unwinding an abort.
    pub fn active_requests(&self) -> usize {
        self.state.shared.registry.active()
    }

    /// Lock-free realtime session accounting when started via [`Self::start_with_realtime`].
    pub fn realtime_accounting(&self) -> Option<RealtimeAccountingSnapshot> {
        self.state.shared.realtime_load()
    }

    /// Signal shutdown and wait up to `timeout` for the server thread; in-flight streams are
    /// cancelled with it (which aborts their engine requests).
    pub fn stop(&self, timeout: Duration) -> Result<(), ServicerError> {
        self.server.stop(&self.state.shared, timeout)
    }
}
