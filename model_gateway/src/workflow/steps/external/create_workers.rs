use std::{collections::HashMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg_worker::{
    connection::{engine::EngineConnector, http_client::LazyHttpClient},
    health::{
        circuit_breaker::CircuitBreakerConfig,
        resilience::{resolve_resilience, ResolvedResilience},
    },
    identity::{
        basic::{BasicWorker, ConnectionMode, RuntimeType, Worker, WorkerType},
        endpoint::Endpoint,
    },
    jobs::WorkerRegistrationMode,
    labels::DECLARED_PROVIDER_LABEL,
    workflow::{WorkerKind, WorkerList, WorkflowHost},
};
use tracing::{debug, info};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    routers::{grpc::backend_client::BasicWorkerBuilder, provider_support},
    workflow::data::{require_app_context, WorkerWorkflowData},
};

fn normalize_external_url(url: &str) -> String {
    if url.starts_with("http://") || url.starts_with("https://") {
        url.to_string()
    } else {
        format!("https://{url}")
    }
}

struct ExternalWorkerParts<'a> {
    /// The endpoint, normalized to `https://`.
    url: &'a str,
    engine_connector: Arc<dyn EngineConnector>,
    /// Discovered or configured models; none for a wildcard worker, which accepts any
    /// model and forwards the user's auth.
    model_cards: &'a [ModelCard],
    discovered_models: bool,
    declared_models: &'a openai_protocol::worker::WorkerModels,
    kept_mark: Option<&'a str>,
    provider: Option<openai_protocol::worker::ProviderType>,
    api_key: Option<&'a str>,
    labels: &'a HashMap<String, String>,
    priority: u32,
    cost: f32,
    http_client: Arc<LazyHttpClient>,
    http2: bool,
    resilience: ResolvedResilience,
    circuit_breaker: CircuitBreakerConfig,
    health: HealthCheckConfig,
    health_endpoint: &'a str,
}

fn build_external_worker(parts: ExternalWorkerParts<'_>) -> BasicWorker {
    // No cards is the wildcard worker: the builder reads an empty list so.
    let mut spec = openai_protocol::worker::WorkerSpec::new(parts.url);
    spec.provider = parts.provider;
    spec.models = parts.model_cards.to_vec().into();
    if let Some(m) = parts.kept_mark {
        spec.labels.insert(DECLARED_PROVIDER_LABEL.into(), m.into());
    }
    let mut builder = BasicWorkerBuilder::from_spec(spec)
        .engine_connector(parts.engine_connector)
        .discovered_models(parts.discovered_models)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .runtime_type(RuntimeType::External)
        .circuit_breaker_config(parts.circuit_breaker)
        .http_client_slot(parts.http_client)
        .http2(parts.http2)
        .resilience(parts.resilience)
        .health_config(parts.health)
        .health_endpoint(parts.health_endpoint)
        .priority(parts.priority)
        .cost(parts.cost);

    if parts.kept_mark.is_none() {
        builder = builder.declared_models(parts.declared_models);
    }
    if let Some(api_key) = parts.api_key {
        builder = builder.api_key(api_key);
    }

    if !parts.labels.is_empty() {
        builder = builder.labels(parts.labels.clone());
    }

    builder.build()
}

/// Creates an external worker, a wildcard worker when neither discovery nor config lists models.
pub struct CreateExternalWorkersStep;

#[async_trait]
impl StepExecutor<WorkerWorkflowData> for CreateExternalWorkersStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        if context.data.worker_kind != Some(WorkerKind::External) {
            return Ok(StepResult::Skip);
        }

        let config = &context.data.config;
        let app_context = require_app_context(context.data.host.as_ref())?;
        let discovered_models = !context.data.model_cards.is_empty();
        let model_cards = if discovered_models {
            context.data.model_cards.as_slice()
        } else {
            config.models.all()
        };

        let base_retry = app_context.router_config.effective_retry_config();
        let base_cb = {
            let cfg = app_context.router_config.effective_circuit_breaker_config();
            CircuitBreakerConfig {
                failure_threshold: cfg.failure_threshold,
                success_threshold: cfg.success_threshold,
                timeout_duration: Duration::from_secs(cfg.timeout_duration_secs),
                window_duration: Duration::from_secs(cfg.window_duration_secs),
            }
        };

        let (resolved_resilience, circuit_breaker_config) = resolve_resilience(
            &base_retry,
            &base_cb,
            !app_context.router_config.disable_retries,
            !app_context.router_config.disable_circuit_breaker,
            &config.resilience,
        );

        // TLS negotiates the HTTP version via ALPN; only an explicit `http_pool.http2` pins it.
        let http2 = config.http_pool.http2.unwrap_or(false);
        let http_client = app_context
            .worker_client_cache
            .slot(&config.http_pool, http2)
            .map(Arc::new)
            .map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("create_external_workers"),
                message: e,
            })?;

        let (health_config, health_endpoint) = {
            let base = app_context.router_config.health_check.to_protocol_config();
            let mut merged = config.health.apply_to(&base);
            // External workers are third-party APIs without a /health endpoint, so health checks
            // are off unless the user explicitly overrides it.
            if config.health.disable_health_check.is_none() {
                merged.disable_health_check = true;
            }
            (
                merged,
                app_context.router_config.health_check.endpoint.clone(),
            )
        };

        let labels: HashMap<String, String> = config.labels.clone();

        let normalized_url = normalize_external_url(&config.url);
        let reg = &app_context.worker_registry;
        let standing = match context.data.registration_mode {
            WorkerRegistrationMode::ReplaceById { .. } => reg.get_by_url(&normalized_url),
            _ => None,
        };
        let kept_mark = standing
            .as_deref()
            .filter(|w| config.models.all() == w.metadata().spec.models.all())
            .and_then(|w| w.metadata().spec.labels.get(DECLARED_PROVIDER_LABEL))
            .filter(|&mark| config.labels.get(DECLARED_PROVIDER_LABEL) == Some(mark));
        let provider = provider_support::provider_of(config)
            .or_else(|| openai_protocol::worker::ProviderType::from_url(&normalized_url));

        if model_cards.is_empty() {
            debug!(
                "Creating wildcard worker (no models) for {}",
                Endpoint::redacted_str(&config.url)
            );
        } else {
            debug!(
                "Creating one external worker with {} models for {}",
                model_cards.len(),
                Endpoint::redacted_str(&config.url)
            );
        }

        let worker = Arc::new(build_external_worker(ExternalWorkerParts {
            url: &normalized_url,
            engine_connector: app_context.engine_connector(),
            model_cards,
            discovered_models,
            declared_models: &config.models,
            kept_mark: kept_mark.map(String::as_str),
            provider,
            api_key: config.api_key.as_deref(),
            labels: &labels,
            priority: config.priority,
            cost: config.cost,
            http_client,
            http2,
            resilience: resolved_resilience,
            circuit_breaker: circuit_breaker_config,
            health: health_config,
            health_endpoint: &health_endpoint,
        })) as Arc<dyn Worker>;

        if model_cards.is_empty() {
            info!(
                "Created wildcard worker at {} (accepts any model, user auth forwarded)",
                Endpoint::redacted_str(&normalized_url)
            );
        } else {
            info!(
                "Created external worker at {} with {} models",
                Endpoint::redacted_str(&normalized_url),
                model_cards.len()
            );
        }

        let workers = vec![worker];

        context.data.workers = Some(WorkerList::from_workers(&workers));
        context.data.actual_workers = Some(workers);
        context.data.final_labels = labels;
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/external/create_workers/tests.rs"]
mod tests;
