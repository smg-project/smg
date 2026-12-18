use std::{collections::HashMap, time::Duration};

use async_trait::async_trait;
use openai_protocol::{worker::GrammarStart, UNKNOWN_MODEL_ID};
use smg_worker::{
    identity::{
        basic::ConnectionMode,
        endpoint::Endpoint,
        sampling_defaults::{SamplingDefaults, DEFAULT_SAMPLING_PARAMS_LABEL},
    },
    labels::CACHE_PARTITION_FIELDS_LABEL,
    workflow::{resolve_model_id, WorkerKind},
};
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowResult};

use crate::{routers::grpc::zmq_client::ZmqDialect, workflow::data::WorkerWorkflowData};

pub(crate) const ZMQ_LABELS_STEP: &str = "discover_zmq_labels";

/// A worker with no model ID inherits the gateway's model if configured. A different model
/// declared by spec or label must not inherit the gateway's sampling defaults.
fn zmq_model(router_model: Option<String>, declared_model: &str) -> Option<String> {
    router_model.filter(|path| declared_model == UNKNOWN_MODEL_ID || declared_model == path)
}

/// Unlike a servicer's `constrained_decoding_start` label, the ZMQ handshake doesn't say
/// whether a reasoning parser gates grammars. The gateway shapes its grammars to start at
/// the first token and close the thought before calls or a schema. It requests that start
/// via `GenerateRequestBuildOptions::first_token_grammar` even on gated engines.
/// Other grammars use the engine's own start.
async fn zmq_worker_labels(model: Option<&str>) -> HashMap<String, String> {
    let mut labels = zmq_model_labels(model).await;
    labels.insert(
        GrammarStart::LABEL.to_string(),
        GrammarStart::FIRST_TOKEN.to_string(),
    );
    labels
}

/// Read sampling defaults from a local model directory or the tokenizer's Hugging Face cache.
/// A Hub cache miss may trigger a fetch. A local file, a missing non-Hub path or an unavailable
/// `generation_config.json` yields no sampling defaults.
async fn zmq_model_labels(model: Option<&str>) -> HashMap<String, String> {
    let Some(model) = model else {
        return HashMap::new();
    };
    let local = std::path::Path::new(model);
    let path = if local.is_dir() {
        local.join("generation_config.json")
    } else if local.exists() || !is_hub_repo_id(model) {
        return HashMap::new();
    } else {
        let fetch = llm_tokenizer::hub::fetch_file(model, "generation_config.json");
        match tokio::time::timeout(HUB_FETCH_TIMEOUT, fetch).await {
            Ok(Ok(path)) => path,
            Ok(Err(e)) => {
                debug!("No generation_config.json for {model} via the Hub cache: {e}");
                return HashMap::new();
            }
            Err(_) => {
                warn!("Hub lookup of generation_config.json for {model} timed out; no sampling defaults");
                return HashMap::new();
            }
        }
    };
    sampling_defaults_label(&path).await
}

/// Bound on fetching `generation_config.json` from the Hub, inside the step's
/// own timeout so an unreachable Hub costs one wait, not the step's retries.
const HUB_FETCH_TIMEOUT: Duration = Duration::from_secs(5);

/// Limit Hub lookups to `owner/name` or legacy bare names to avoid sending paths meant
/// for another host.
fn is_hub_repo_id(model: &str) -> bool {
    !model.starts_with(['/', '.', '~'])
        && model.matches('/').count() <= 1
        && model.split('/').all(|part| {
            !part.is_empty()
                && part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        })
}

async fn sampling_defaults_label(path: &std::path::Path) -> HashMap<String, String> {
    let mut labels = HashMap::new();
    match tokio::fs::read_to_string(path).await {
        Ok(raw) => match SamplingDefaults::canonical_json_from_str(&raw) {
            Ok(Some(canonical)) => {
                labels.insert(DEFAULT_SAMPLING_PARAMS_LABEL.to_string(), canonical);
            }
            Ok(None) => {}
            Err(e) => warn!("Ignoring {}: {}", path.display(), e),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => warn!("Could not read {}: {}", path.display(), e),
    }
    labels
}

/// Run after detection and before worker creation. Detection reads no ZMQ metadata, and the
/// engine reports its geometry at handshake. Cache partition fields must match what
/// the worker's dialect sends to the engine.
pub struct DiscoverZmqLabelsStep;

#[async_trait]
impl StepExecutor<WorkerWorkflowData> for DiscoverZmqLabelsStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        if context.data.worker_kind != Some(WorkerKind::Local)
            || context.data.connection_mode != Some(ConnectionMode::Zmq)
        {
            return Ok(StepResult::Skip);
        }

        let config = &context.data.config;
        // The shared EngineCore handshake cannot identify the runtime. Detection honors
        // explicit runtimes. Set the vLLM default before reading labels so it survives
        // an interrupted attempt.
        if context.data.detected_runtime_type.is_none() {
            warn!(
                worker = %Endpoint::redacted_str(&config.url),
                "runtime_type unspecified for ZMQ worker; defaulting to vLLM \
                 EngineCore. A TokenSpeed or SGLang engine must declare its \
                 runtime to speak the correct wire protocol: `--backend \
                 tokenspeed` / `--backend sglang` for startup --worker-urls \
                 workers, or an explicit runtime_type on the worker API spec \
                 / YAML worker config."
            );
            context.data.detected_runtime_type = Some("vllm".to_string());
        }

        let router_model = context
            .data
            .host
            .as_ref()
            .and_then(|app| app.router_config.model_path.clone());
        let model = zmq_model(router_model, resolve_model_id(config, &config.labels));
        let mut labels = zmq_worker_labels(model.as_deref()).await;
        let fields = context
            .data
            .detected_runtime_type
            .as_deref()
            .and_then(|runtime| runtime.parse().ok())
            .and_then(ZmqDialect::for_runtime)
            .and_then(ZmqDialect::cache_partition_fields);
        if let Some(fields) = fields {
            labels.insert(CACHE_PARTITION_FIELDS_LABEL.to_string(), fields.to_string());
        }

        debug!(
            "Discovered {} labels for {}",
            labels.len(),
            Endpoint::redacted_str(&config.url)
        );
        context.data.discovered_labels = labels;
        Ok(StepResult::Success)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/zmq_labels/tests.rs"]
mod tests;
