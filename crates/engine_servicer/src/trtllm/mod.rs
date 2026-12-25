mod engine;
mod generate;
mod info;
mod service;
#[cfg(test)]
#[path = "../../tests/unit/trtllm/tests.rs"]
mod tests;

use std::{sync::Arc, time::Duration};

use engine_zmq_adapter::{
    ConstraintKinds, StructuredOutputBackend, StructuredOutputsBackendConfig,
    StructuredOutputsSupport,
};
use smg_grpc_client::{
    common_proto as common, trtllm_proto::trtllm_service_server::TrtllmServiceServer,
};
use tonic::service::Routes;

use crate::{
    engine_link::EngineLink,
    kv_events::{record_with_queue, KvEventRelay, RankLoads, Sample},
    metrics::{Identity, ServicerMetrics},
    realtime::{RealtimeAccountingSnapshot, RealtimeDriver, RealtimeMount},
    servicer::{self, Shared, WireState},
    ServicerConfig, ServicerError,
};

/// The gRPC service name, as the health service reports it.
pub const SERVICE_NAME: &str = "trtllm.TrtllmService";
const WIRE: &str = "trtllm";
const HEALTHY: &str = "OK";

/// The model and server facts `GetModelInfo` and `GetServerInfo` report, as TensorRT-LLM's LLM API
/// arguments and tokenizer give them.
#[derive(Debug, Clone, Default)]
pub struct TrtllmModelInfo {
    pub model_path: String,
    pub served_model_name: String,
    pub max_input_len: i32,
    pub max_seq_len: i32,
    pub max_batch_size: i32,
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub supported_features: Vec<String>,
    pub eos_token_ids: Vec<u32>,
    pub backend: String,
    pub trtllm_version: String,
    pub tensor_parallel_size: i32,
    pub pipeline_parallel_size: i32,
    pub context_parallel_size: i32,
    pub data_parallel_size: i32,
    /// The guided-decoding backend as resolved (`xgrammar`, `llguidance`, `none` when unset, ""
    /// when the launcher cannot tell).
    pub guided_decoding_backend: String,
    /// `older` for an xgrammar that predates the `optional`, `plus`, `star` and `token` nodes and
    /// refuses a tag carrying one; empty otherwise.
    pub structural_tag_vocabulary: String,
    pub max_running_requests: i32,
    pub kv_events_endpoint: String,
    pub kv_events_replay_endpoint: String,
    pub kv_events_topic: String,
}

/// `llguidance` fails a structural tag at compile and this wire carries no choice; a launcher that
/// could not tell leaves nothing judged ahead of the engine.
pub(super) fn structured_outputs_support(model: &TrtllmModelInfo) -> StructuredOutputsSupport {
    use StructuredOutputsBackendConfig::{Other, Pinned};

    match model.guided_decoding_backend.trim() {
        "xgrammar" => Pinned(StructuredOutputBackend::Xgrammar).into(),
        "llguidance" => StructuredOutputsSupport::new(
            Pinned(StructuredOutputBackend::Guidance),
            ConstraintKinds {
                json_schema: true,
                json_object: true,
                regex: true,
                ebnf: true,
                choice: false,
                structural_tag: false,
            },
        ),
        "none" => StructuredOutputsSupport::DISABLED,
        _ => Other.into(),
    }
}

/// `first_token` because the engine's guided decoder builds the matcher before the first generated
/// token and no reasoning parser gates it.
pub(super) fn constrained_decoding_start(model: &TrtllmModelInfo) -> &'static str {
    match model.guided_decoding_backend.trim() {
        "xgrammar" | "llguidance" => "first_token",
        _ => "",
    }
}

/// How to bind, where the engines dial in, and what to advertise.
#[derive(Debug, Clone)]
pub struct TrtllmServicerConfig {
    pub servicer: ServicerConfig,
    pub model: TrtllmModelInfo,
}

impl RankLoads for State {
    fn rank_load_with_status(&self, dp_rank: Option<i32>) -> Option<(common::EngineLoad, Sample)> {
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
    pub(super) model: TrtllmModelInfo,
    pub(super) shared: Shared,
}

impl WireState for State {
    fn shared(&self) -> &Shared {
        &self.shared
    }
}

/// A running Rust TensorRT-LLM servicer.
pub struct TrtllmServicerServer {
    server: servicer::Server,
    state: Arc<State>,
}

impl TrtllmServicerServer {
    /// Validate, bind, and serve on a dedicated runtime thread.
    pub fn start(config: TrtllmServicerConfig) -> Result<Self, ServicerError> {
        Self::start_inner(config, None)
    }

    /// [`Self::start`] with a native [`RealtimeMount`] attached to `RealtimeService`.
    pub fn start_with_realtime(
        config: TrtllmServicerConfig,
        realtime: RealtimeMount,
    ) -> Result<Self, ServicerError> {
        Self::start_inner(config, Some(realtime))
    }

    fn start_inner(
        config: TrtllmServicerConfig,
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
        let max_model_len = if config.model.max_seq_len > 0 {
            config.model.max_seq_len
        } else {
            config.model.max_input_len
        };
        let metrics = ServicerMetrics::new(
            &Identity {
                model: config.model.served_model_name.clone(),
                wire: WIRE,
                ranks: config.servicer.engine_count,
                max_model_len: u32::try_from(max_model_len).unwrap_or(0),
                // The engine matches string stops itself.
                matches_string_stops: false,
                // Images cross as the caller's bytes; the engine decodes them.
                processes_media: false,
                reports_cache_hits: false,
                serves_realtime: realtime.is_some(),
            },
            config.servicer.metrics_bind_address.is_some(),
        )?;
        let state = Arc::new(State {
            model: config.model,
            shared: Shared::new(
                kv_relay,
                metrics,
                config.servicer.tokenizer_dir.clone(),
                config.servicer.warmup_nonce.clone(),
            ),
        });
        let realtime_driver = RealtimeDriver::for_state(&state, realtime)?;
        let routes = crate::realtime::add_to_routes(
            Routes::new(
                TrtllmServiceServer::new(service::TrtllmServicer {
                    state: Arc::clone(&state),
                })
                .max_decoding_message_size(usize::MAX)
                .max_encoding_message_size(usize::MAX),
            ),
            "trtllm",
            "TensorRT-LLM",
            realtime_driver,
        );
        let connect_state = Arc::clone(&state);
        let server = servicer::Server::start(
            "smg-trtllm-servicer",
            config.servicer,
            SERVICE_NAME,
            "TensorRT-LLM",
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

    /// Resets the handshake's silence bound (`engine_startup_timeout`), up to its ceiling; call it
    /// each time the engine process is found alive.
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

    /// True also when there is no relay to wait for (events off, a relay told to start lazily, one
    /// that gave up).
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
