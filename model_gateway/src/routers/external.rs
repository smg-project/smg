use std::{any::Any, fmt, future::Future, sync::Arc, time::Duration};

use async_trait::async_trait;
use axum::{body::Body, extract::Request, http::HeaderMap, response::Response};
use openai_protocol::{
    chat::ChatCompletionRequest,
    common::GenerationRequest,
    interactions::InteractionsRequest,
    messages::CreateMessageRequest,
    realtime_session::{
        RealtimeClientSecretCreateRequest, RealtimeSessionCreateRequest,
        RealtimeTranscriptionSessionCreateRequest,
    },
    responses::ResponsesRequest,
    worker::ProviderType,
};
use smg_external_router::{
    header_utils::extract_routing_key,
    usage::UsageSink,
    worker::{
        ExternalWorker, ExternalWorkerModel, LoadHold, SelectWorkerRequest, WorkerSource,
        WorkerStats,
    },
    ExternalContext, ExternalRouter, ExternalRouterSpec, RetryConfig,
};
use smg_grand_central::engine::TokenCharge;
use smg_worker::{
    identity::basic::{RuntimeType, Worker, WorkerLoadGuard, WorkerModelResolution},
    labels::shadow_set,
};

use super::{
    common::{
        copies::LiveGuard,
        placement::{charge_provider, CountAtSend, Placed},
        worker_selection::WorkerSelector,
    },
    grpc::utils::{error_reason_for_response, error_type_for_response, route_to_endpoint},
    http::{tenant_rate_limit, token_estimate::TenantCharge},
    inference_pool::{pool_unavailable, scope_of_extensions, scope_of_meta},
    RouterTrait,
};
use crate::{
    app_context::AppContext,
    middleware::TenantRequestMeta,
    observability::metrics::{bool_to_static_str, metrics_labels, Metrics},
    policies::PolicyRegistry,
    rate_limit::RateLimitManager,
    routers::common::snapshot::{RoutingPool, WorkerRegistry},
};

/// A gateway worker as an external router sees it.
pub struct GatewayWorker(Arc<dyn Worker>);

impl GatewayWorker {
    pub fn handle(worker: Arc<dyn Worker>) -> Arc<dyn ExternalWorker> {
        Arc::new(Self(worker))
    }

    pub(crate) fn placed(
        placed: &Placed,
        headers: Option<&HeaderMap>,
        live: Option<LiveGuard>,
    ) -> Arc<dyn ExternalWorker> {
        let guard = placed.guard(extract_routing_key(headers));
        Arc::new(PlacedWorker {
            worker: Self(Arc::clone(placed.worker())),
            _guard: guard,
            _live: live,
            count: parking_lot::Mutex::new(placed.take_count()),
        })
    }
}

impl fmt::Debug for GatewayWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GatewayWorker")
            .field("url", &self.0.redacted_url())
            .finish()
    }
}

impl ExternalWorker for GatewayWorker {
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn url(&self) -> &str {
        self.0.url()
    }

    fn redacted_url(&self) -> &str {
        self.0.redacted_url()
    }

    fn api_key(&self) -> Option<&String> {
        self.0.api_key()
    }

    fn model_id(&self) -> &str {
        self.0.model_id()
    }

    fn canonical_model_id(&self, model: &str) -> Option<String> {
        self.0.canonical_model_id(model)
    }

    fn resolve_model(&self, model: &str) -> ExternalWorkerModel {
        match self.0.resolve_model(model) {
            WorkerModelResolution::Card(id) => ExternalWorkerModel::Card(id),
            WorkerModelResolution::Wildcard => ExternalWorkerModel::Wildcard,
            WorkerModelResolution::Unsupported => ExternalWorkerModel::Unsupported,
        }
    }

    fn is_healthy(&self) -> bool {
        self.0.is_healthy()
    }

    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
        self.0.provider_for_model(model_id)
    }

    fn effective_provider_for_model(&self, model_id: &str) -> Option<ProviderType> {
        self.0.effective_provider_for_model(model_id)
    }

    fn record_outcome(&self, status_code: u16) {
        self.0.record_outcome(status_code);
    }

    fn http_client(&self) -> Arc<reqwest::Client> {
        self.0.http_client()
    }

    fn hold_load(&self, headers: Option<&HeaderMap>) -> LoadHold {
        Box::new(WorkerLoadGuard::with_key(
            Arc::clone(&self.0),
            extract_routing_key(headers),
        ))
    }
}

/// The hold a session asks of its worker is an empty one here: the handle's own guard counts the
/// session once.
struct PlacedWorker {
    worker: GatewayWorker,
    _guard: WorkerLoadGuard,
    _live: Option<LiveGuard>,
    count: parking_lot::Mutex<CountAtSend>,
}

impl fmt::Debug for PlacedWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.worker, f)
    }
}

impl ExternalWorker for PlacedWorker {
    fn as_any(&self) -> Option<&dyn Any> {
        self.worker.as_any()
    }

    fn url(&self) -> &str {
        self.worker.url()
    }

    fn redacted_url(&self) -> &str {
        self.worker.redacted_url()
    }

    fn api_key(&self) -> Option<&String> {
        self.worker.api_key()
    }

    fn model_id(&self) -> &str {
        self.worker.model_id()
    }

    fn canonical_model_id(&self, model: &str) -> Option<String> {
        self.worker.canonical_model_id(model)
    }

    fn resolve_model(&self, model: &str) -> ExternalWorkerModel {
        self.worker.resolve_model(model)
    }

    fn is_healthy(&self) -> bool {
        self.worker.is_healthy()
    }

    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
        self.worker.provider_for_model(model_id)
    }

    fn effective_provider_for_model(&self, model_id: &str) -> Option<ProviderType> {
        self.worker.effective_provider_for_model(model_id)
    }

    fn record_outcome(&self, status_code: u16) {
        self.worker.record_outcome(status_code);
    }

    fn http_client(&self) -> Arc<reqwest::Client> {
        self.worker.http_client()
    }

    fn hold_load(&self, _: Option<&HeaderMap>) -> LoadHold {
        Box::new(())
    }

    fn on_send(&self) {
        std::mem::take(&mut *self.count.lock()).count();
    }
}

/// The worker registry as the external routers' worker source.
pub struct GatewayWorkers {
    registry: Arc<WorkerRegistry>,
}

impl GatewayWorkers {
    /// The registry as a shared worker source.
    pub fn source(registry: Arc<WorkerRegistry>) -> Arc<dyn WorkerSource> {
        Arc::new(Self { registry })
    }
}

impl fmt::Debug for GatewayWorkers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GatewayWorkers")
            .field("workers", &self.registry.stats().total_workers)
            .finish()
    }
}

#[async_trait]
impl WorkerSource for GatewayWorkers {
    async fn select(
        &self,
        req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn ExternalWorker>, Response> {
        WorkerSelector::new(&self.registry)
            .select_worker(req)
            .await
            .map(GatewayWorker::handle)
    }

    fn is_still_eligible(
        &self,
        worker: &dyn ExternalWorker,
        req: &SelectWorkerRequest<'_>,
        require_available: bool,
    ) -> bool {
        const ALL_POOLS: [RoutingPool; RoutingPool::COUNT] = [
            RoutingPool::External,
            RoutingPool::HttpRegular,
            RoutingPool::GrpcPipelineRegular,
            RoutingPool::HttpPrefill,
            RoutingPool::HttpDecode,
            RoutingPool::GrpcPrefill,
            RoutingPool::GrpcDecode,
            RoutingPool::GrpcEncode,
        ];
        let Some(gateway_worker) = worker
            .as_any()
            .and_then(|a| a.downcast_ref::<GatewayWorker>())
        else {
            return false;
        };
        let w = &gateway_worker.0;
        let available = if require_available {
            w.is_available()
        } else {
            w.is_available()
                || (!self.registry.overload_shed_enabled()
                    && w.is_healthy()
                    && w.circuit_breaker_can_execute())
        };
        if !self.registry.is_current_handle(w) || !available {
            return false;
        }
        if req.worker_type.is_some_and(|wt| *w.worker_type() != wt)
            || req
                .connection_mode
                .is_some_and(|cm| *w.connection_mode() != cm)
            || req
                .runtime_type
                .is_some_and(|rt| w.metadata().spec.runtime_type != rt)
            || (req.require_realtime_capable && !w.is_realtime_capable())
        {
            return false;
        }
        let fleet = self.registry.global_generation();
        let routing = fleet.routing();
        let in_fleet = ALL_POOLS
            .into_iter()
            .find(|pool| pool.matches(w.as_ref()))
            .is_some_and(|pool| {
                routing
                    .pool_member_index(pool)
                    .is_some_and(|idx| idx.position_of(routing.pool(pool), w).is_some())
            });
        if !in_fleet {
            return false;
        }
        let Some(filters_providers) =
            routing.filters_providers((req.worker_type, req.connection_mode, req.runtime_type))
        else {
            return false;
        };
        if filters_providers {
            if let Some(router) = req.router.as_ref() {
                let eff = w.effective_provider_for_model(req.model_id);
                let takes_eff = router.takes(eff.as_ref());
                let takes_fallback =
                    eff.is_some() && w.default_provider().is_none() && router.takes(None);
                if !takes_eff && !takes_fallback {
                    return false;
                }
            }
        }
        true
    }

    fn retry_config(&self, model_id: &str) -> Option<RetryConfig> {
        self.registry.get_retry_config(model_id)
    }

    fn stats(&self) -> WorkerStats {
        let stats = self.registry.stats();
        WorkerStats {
            total_workers: stats.total_workers,
            total_models: stats.total_models,
            healthy_workers: stats.healthy_workers,
            unhealthy_workers: stats.unhealthy_workers,
        }
    }

    fn external_workers(&self) -> Vec<Arc<dyn ExternalWorker>> {
        self.registry
            .get_all()
            .into_iter()
            .filter(|w| {
                w.metadata().spec.runtime_type == RuntimeType::External
                    && shadow_set(w.as_ref()).is_none()
            })
            .map(GatewayWorker::handle)
            .collect()
    }
}

/// Everything an external router may use, drawn from the app context.
pub fn external_context(ctx: &AppContext) -> ExternalContext {
    ExternalContext {
        request_timeout: Duration::from_secs(ctx.router_config.request_timeout_secs),
        retry: ctx.router_config.effective_retry_config(),
        workers: GatewayWorkers::source(ctx.worker_registry.clone()),
        mcp: ctx.mcp_orchestrator.clone(),
        mcp_formats: ctx.mcp_format_registry.clone(),
        responses: ctx.response_storage.clone(),
        conversations: ctx.conversation_storage.clone(),
        conversation_items: ctx.conversation_item_storage.clone(),
        realtime: ctx.realtime_registry.clone(),
        webrtc_bind_addr: ctx.webrtc_bind_addr,
        webrtc_stun_server: ctx.webrtc_stun_server.clone(),
    }
}

/// An external router mounted as a gateway router.
pub struct ExternalRouterAdapter {
    spec: ExternalRouterSpec,
    inner: Arc<dyn ExternalRouter>,
    rate_limit_manager: Option<Arc<RateLimitManager>>,
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
}

impl ExternalRouterAdapter {
    /// Builds the router `spec` describes against this gateway, or gives the build's error.
    pub async fn mount(
        spec: ExternalRouterSpec,
        ctx: &AppContext,
    ) -> Result<Box<dyn RouterTrait>, String> {
        let inner = (spec.build)(external_context(ctx)).await?;
        Ok(Box::new(Self {
            spec,
            inner,
            rate_limit_manager: ctx.rate_limit_manager.clone(),
            worker_registry: ctx.worker_registry.clone(),
            policy_registry: ctx.policy_registry.clone(),
        }))
    }

    pub fn spec(&self) -> &ExternalRouterSpec {
        &self.spec
    }

    /// `caller` for a router that states what its calls used: each statement corrects `charge`.
    fn stating(
        &self,
        caller: &TenantRequestMeta,
        charge: Option<TokenCharge>,
    ) -> TenantRequestMeta {
        let mut caller = caller.clone();
        if let Some((engine, charge)) = self.policy_registry.engine().zip(charge) {
            let charge = parking_lot::Mutex::new(charge);
            caller.insert_extension(UsageSink(Arc::new(move |call| {
                engine.correct(&mut charge.lock(), call.input, call.output, call.cached);
            })));
        }
        caller
    }

    async fn route_reserved<T, F, Fut>(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        request: T,
        route: &'static str,
        model_id: &str,
        dispatch: F,
    ) -> Response
    where
        T: TenantCharge + Send,
        F: FnOnce(T, Option<TokenCharge>) -> Fut + Send,
        Fut: Future<Output = Response> + Send,
    {
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return pool_unavailable(format!(
                "External provider routers do not serve InferencePool {scope}"
            ));
        }
        let is_stream = request.is_stream();
        // Resolve once here so the reservation is keyed by the canonical model ID, which the
        // limiter's per-model rules match; the provider router and a refusal's count get the
        // requested name.
        let requested_model = model_id;
        let canonical_model = self.worker_registry.resolve_model_alias(model_id);
        let model_id = canonical_model.as_deref().unwrap_or(model_id);
        let (reservation, denial) = tenant_rate_limit::reserve(
            tenant_rate_limit::estimate(
                self.rate_limit_manager.as_deref(),
                Some(tenant_meta),
                &request,
                None,
            ),
            model_id,
        )
        .await;
        let engine = self.policy_registry.engine();
        let limited = || charge_provider(engine, headers, tenant_meta, &request, model_id);
        let response = match denial.map_or_else(limited, Err) {
            Err(denied) => {
                self.record_denied(requested_model, route, is_stream, &denied);
                denied
            }
            Ok(charge) => dispatch(request, charge).await,
        };
        // A buffered answer is the provider's body, held whole already (the
        // router read it without a bound), so the re-read is unbounded.
        tenant_rate_limit::resolve(reservation.as_ref(), route, is_stream, response, usize::MAX)
            .await
    }

    /// A denied request never reaches the provider router, so its request and refusal are counted
    /// here; a model name the registry does not know counts as `other`.
    fn record_denied(&self, model_id: &str, route: &str, is_stream: bool, denied: &Response) {
        let router_type = self.inner.router_type();
        let endpoint = route_to_endpoint(route);
        let model_label = self.worker_registry.metric_model_label(model_id);
        Metrics::record_router_request(
            router_type,
            metrics_labels::BACKEND_EXTERNAL,
            metrics_labels::CONNECTION_HTTP,
            model_label,
            endpoint,
            bool_to_static_str(is_stream),
        );
        Metrics::record_router_error(
            router_type,
            metrics_labels::BACKEND_EXTERNAL,
            metrics_labels::CONNECTION_HTTP,
            model_label,
            endpoint,
            error_type_for_response(denied),
            error_reason_for_response(denied),
        );
    }
}

impl fmt::Debug for ExternalRouterAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalRouterAdapter")
            .field("router_id", &self.spec.router_id)
            .field("inner", &self.inner)
            .finish()
    }
}

#[async_trait]
impl RouterTrait for ExternalRouterAdapter {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn router_type(&self) -> &'static str {
        self.inner.router_type()
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_unavailable(format!(
                "External provider routers do not serve InferencePool {scope}"
            ));
        }
        self.inner.health_generate(req).await
    }

    async fn get_server_info(&self, req: Request<Body>) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_unavailable(format!(
                "External provider routers do not serve InferencePool {scope}"
            ));
        }
        self.inner.get_server_info(req).await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<ChatCompletionRequest>,
        model_id: &str,
    ) -> Response {
        self.route_reserved(
            headers,
            tenant_meta,
            Arc::unwrap_or_clone(body),
            "/v1/chat/completions",
            model_id,
            |body, _| self.inner.route_chat(headers, tenant_meta, body, model_id),
        )
        .await
    }

    async fn route_responses(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: ResponsesRequest,
        model_id: &str,
    ) -> Response {
        let route = "/v1/responses";
        let dispatch = |body, charge| async move {
            let caller = self.stating(tenant_meta, charge);
            let answer = self.inner.route_responses(headers, &caller, body, model_id);
            answer.await
        };
        self.route_reserved(headers, tenant_meta, body, route, model_id, dispatch)
            .await
    }

    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<CreateMessageRequest>,
        model_id: &str,
    ) -> Response {
        // A provider refuses an unknown top-level field, and a Messages provider posts the typed
        // request, so the gateway's `rid` extension is cleared here.
        let mut body = Arc::unwrap_or_clone(body);
        body.rid = None;
        let route = "/v1/messages";
        self.route_reserved(headers, tenant_meta, body, route, model_id, |body, _| {
            self.inner
                .route_messages(headers, tenant_meta, body, model_id)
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
        let model = model_id
            .or_else(|| body.get_model())
            .unwrap_or_default()
            .to_owned();
        let route = "/v1/interactions";
        self.route_reserved(headers, tenant_meta, body, route, &model, |body, _| {
            self.inner
                .route_interactions(headers, tenant_meta, body, model_id)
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
            return pool_unavailable(format!(
                "External provider routers do not serve InferencePool {scope}"
            ));
        }
        self.inner.route_realtime_session(headers, body).await
    }

    async fn route_realtime_client_secret(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &RealtimeClientSecretCreateRequest,
    ) -> Response {
        if let Some(scope) = scope_of_meta(caller) {
            return pool_unavailable(format!(
                "External provider routers do not serve InferencePool {scope}"
            ));
        }
        self.inner.route_realtime_client_secret(headers, body).await
    }

    async fn route_realtime_transcription_session(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &RealtimeTranscriptionSessionCreateRequest,
    ) -> Response {
        if let Some(scope) = scope_of_meta(caller) {
            return pool_unavailable(format!(
                "External provider routers do not serve InferencePool {scope}"
            ));
        }
        self.inner
            .route_realtime_transcription_session(headers, body)
            .await
    }

    async fn route_realtime_ws(&self, req: Request<Body>, model_id: &str) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_unavailable(format!(
                "External provider routers do not serve InferencePool {scope}"
            ));
        }
        self.inner.route_realtime_ws(req, model_id).await
    }

    async fn route_realtime_webrtc(&self, req: Request<Body>, model_id: &str) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_unavailable(format!(
                "External provider routers do not serve InferencePool {scope}"
            ));
        }
        self.inner.route_realtime_webrtc(req, model_id).await
    }
}

#[cfg(test)]
#[path = "../../tests/unit/routers/external/tests.rs"]
mod tests;
