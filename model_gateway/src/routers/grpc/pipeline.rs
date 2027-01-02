//! Two-phase pipeline: the ingress phase owns the parsed request, which drops at
//! [`RequestContext::into_dispatch`]; the dispatch phase re-selects workers per attempt and replays
//! the retained plan.

use std::{
    future::Future,
    pin::Pin,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::response::Response;
use openai_protocol::{
    chat::{ChatCompletionRequest, ChatCompletionResponse},
    classify::ClassifyRequest,
    common::{InputIds, Usage},
    completion::CompletionRequest,
    decisions::{DecisionUsage, DecisionsRequest},
    embedding::EmbeddingRequest,
    generate::{GenerateRequest, GenerateResponse},
    messages::CreateMessageRequest,
    profile::ProviderProfile,
};
use smg_external_router::header_utils::insert_routed_worker_id;
use smg_grand_central::tracking::Placed;
use tracing::{debug, error};

use super::{
    common::{
        response_formatting::TokenCounts,
        stages::{pd_protocol::PdProtocol, *},
    },
    context::*,
    mode::Mode,
    regular::{
        processor,
        stages::{
            chat::ProfileContentRefusal,
            classify::ClassifyResponseProcessingStage,
            completion::{
                CompletionPreparationStage, CompletionRequestBuildingStage,
                CompletionResponseProcessingStage,
            },
            decisions::{
                DecisionsPreparationStage, DecisionsRequestBuildingStage,
                DecisionsResponseProcessingStage,
            },
            embedding::{
                preparation::EmbeddingPreparationStage,
                request_building::EmbeddingRequestBuildingStage,
                response_processing::EmbeddingResponseProcessingStage,
            },
            messages::{
                MessagePreparationStage, MessageRequestBuildingStage,
                MessageResponseProcessingStage,
            },
            ChatGeneratePreparationStage, ChatGenerateRequestBuildingStage,
            ChatGenerateResponseProcessingStage, TranscriptionPreparationStage,
            TranscriptionRequestBuildingStage, TranscriptionResponseProcessingStage,
        },
        streaming,
    },
    spec::{MessagesTools, ResponseSpec},
    utils::{error_reason_for_response, error_type_for_response},
};
use crate::{
    config::{types::RetryConfig, GroupedDpSticky},
    middleware::{ReportedRefusal, TenantRequestMeta},
    observability::{
        cache_trace,
        metrics::{bool_to_static_str, metrics_labels, Metrics},
        selection_tag,
    },
    policies::PolicyRegistry,
    rate_limit::{RateLimitManager, UsageSettlement},
    routers::{
        common::{
            attempt_ledger, json_response, placement,
            placement::{Candidates, IssuedHeader, WireConstraint},
            prefill_admission::PrefillAdmission,
            retry::{is_retryable_response, BackoffCalculator},
            snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        error,
        inference_pool::{
            backend_tls_unsupported, pool_unavailable, pool_unsupported_mode, scope_of_meta,
            InferencePoolScope,
        },
    },
};

/// A streaming Responses turn carries the original input indices, unlike a direct Chat call.
pub(crate) struct ResponsesInputs(pub(super) Arc<Vec<Option<usize>>>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Endpoint {
    Chat,
    Messages,
    Completion,
    Embeddings,
    Classify,
    Decisions,
    Transcription,
}

#[derive(Clone)]
pub(crate) struct PipelineDeps {
    prepared_input: bool,
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    prefill_admission: Option<Arc<PrefillAdmission>>,
    rate_limit_manager: Option<Arc<RateLimitManager>>,
    /// `--queue-timeout-secs`: a request still ahead of worker selection this
    /// long after the gateway accepted it is refused instead of dispatched.
    queue_timeout: Duration,
    request_timeout: Option<Duration>,
    /// `--grouped-dp-sticky`: whether, and how, an attempt pins a sticky
    /// request to one engine of a grouped data-parallel worker.
    grouped_dp_sticky: GroupedDpSticky,
}

impl PipelineDeps {
    pub(crate) fn new(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        prefill_admission: Option<Arc<PrefillAdmission>>,
        rate_limit_manager: Option<Arc<RateLimitManager>>,
        queue_timeout: Duration,
    ) -> Self {
        Self {
            prepared_input: false,
            worker_registry,
            policy_registry,
            prefill_admission,
            rate_limit_manager,
            queue_timeout,
            request_timeout: None,
            grouped_dp_sticky: GroupedDpSticky::Off,
        }
    }

    /// Use the prepared-input handoff without replacing shared P/D routing.
    #[must_use]
    pub(crate) fn with_prepared_input(mut self, enabled: bool) -> Self {
        self.prepared_input = enabled;
        self
    }

    /// Zero leaves them unbounded.
    #[must_use]
    pub(crate) fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = (!timeout.is_zero()).then_some(timeout);
        self
    }

    #[must_use]
    pub(crate) fn with_grouped_dp_sticky(mut self, sticky: GroupedDpSticky) -> Self {
        self.grouped_dp_sticky = sticky;
        self
    }

    fn processors(
        backend: &'static str,
    ) -> (
        processor::ResponseProcessor,
        Arc<streaming::StreamingProcessor>,
    ) {
        (
            processor::ResponseProcessor::new().with_backend(backend),
            Arc::new(streaming::StreamingProcessor::new(backend)),
        )
    }

    #[cfg(test)]
    fn test_default() -> Self {
        use crate::routers::common::placement::tests::placing;
        Self {
            prepared_input: false,
            worker_registry: Arc::new(WorkerRegistry::new()),
            policy_registry: Arc::new(placing("round_robin")),
            prefill_admission: None,
            rate_limit_manager: None,
            queue_timeout: Duration::from_secs(60),
            request_timeout: None,
            grouped_dp_sticky: GroupedDpSticky::Off,
        }
    }
}

struct PipelineStages {
    preparation: Box<dyn PipelineStage>,
    rate_limit: RateLimitReserveStage,
    worker_selection: WorkerSelectionStage,
    encode: Option<EncodeStage>,
    request_building: Box<dyn BuildStage>,
    response_processing: Box<dyn ProcessStage>,
}

#[derive(Clone)]
pub(crate) struct RequestPipeline {
    prepared_input: bool,
    stages: crate::sync_barrier::SyncArc<PipelineStages>,
    backend_type: &'static str,
    mode: Mode,
    worker_registry: Arc<WorkerRegistry>,
    request_timeout: Option<Duration>,
    /// How each attempt pins a sticky request to an engine of a grouped
    /// data-parallel worker.
    grouped_dp_sticky: GroupedDpSticky,
}

/// Outcome of one full pipeline run.
enum RunOutcome {
    Early(Response),
    Final(Box<DispatchContext>, Instant),
}

type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<RunOutcome, Response>> + Send + 'a>>;

impl RequestPipeline {
    pub(crate) fn build(endpoint: Endpoint, mode: Mode, deps: &PipelineDeps) -> Option<Self> {
        let backend = match mode {
            Mode::Regular => metrics_labels::BACKEND_REGULAR,
            Mode::PrefillDecode | Mode::EncodePrefillDecode => metrics_labels::BACKEND_PD,
        };
        let worker_selection = WorkerSelectionStage::new(
            deps.worker_registry.clone(),
            deps.policy_registry.clone(),
            mode.worker_selection(),
            deps.prefill_admission.clone(),
        )
        .with_queue_timeout(deps.queue_timeout);
        let mut plan_settings = mode.plan_settings();
        plan_settings.inject_pd_metadata |= deps.prepared_input;
        let encode = (matches!(mode, Mode::EncodePrefillDecode) && !deps.prepared_input)
            .then(EncodeStage::new);
        let rate_limit = RateLimitReserveStage::new(deps.rate_limit_manager.clone());

        let stages = match endpoint {
            Endpoint::Decisions => {
                if !matches!(mode, Mode::Regular) {
                    return None;
                }
                PipelineStages {
                    preparation: Box::new(DecisionsPreparationStage),
                    rate_limit,
                    worker_selection,
                    encode: None,
                    request_building: Box::new(DecisionsRequestBuildingStage),
                    response_processing: Box::new(DecisionsResponseProcessingStage),
                }
            }
            Endpoint::Chat => {
                let (processor, streaming_processor) = PipelineDeps::processors(backend);
                PipelineStages {
                    preparation: Box::new(ChatGeneratePreparationStage::new(
                        mode.multimodal_wire_pools(),
                    )),
                    rate_limit,
                    worker_selection,
                    encode,
                    request_building: Box::new(ChatGenerateRequestBuildingStage::new(
                        plan_settings,
                    )),
                    response_processing: Box::new(ChatGenerateResponseProcessingStage::new(
                        processor,
                        streaming_processor,
                    )),
                }
            }
            Endpoint::Messages => {
                let (processor, streaming_processor) = PipelineDeps::processors(backend);
                PipelineStages {
                    preparation: Box::new(MessagePreparationStage::new(
                        mode.multimodal_wire_pools(),
                    )),
                    rate_limit,
                    worker_selection,
                    encode,
                    request_building: Box::new(MessageRequestBuildingStage::new(plan_settings)),
                    response_processing: Box::new(MessageResponseProcessingStage::new(
                        processor,
                        streaming_processor,
                    )),
                }
            }
            Endpoint::Completion => {
                let (processor, streaming_processor) = PipelineDeps::processors(backend);
                PipelineStages {
                    preparation: Box::new(CompletionPreparationStage),
                    rate_limit,
                    worker_selection,
                    encode,
                    request_building: Box::new(CompletionRequestBuildingStage::new(plan_settings)),
                    response_processing: Box::new(CompletionResponseProcessingStage::new(
                        processor,
                        streaming_processor,
                    )),
                }
            }
            Endpoint::Embeddings => {
                if !matches!(mode, Mode::Regular) {
                    return None;
                }
                PipelineStages {
                    preparation: Box::new(EmbeddingPreparationStage::new()),
                    rate_limit,
                    worker_selection,
                    encode: None,
                    request_building: Box::new(EmbeddingRequestBuildingStage::new()),
                    response_processing: Box::new(EmbeddingResponseProcessingStage::new()),
                }
            }
            Endpoint::Classify => {
                if !matches!(mode, Mode::Regular) {
                    return None;
                }
                PipelineStages {
                    preparation: Box::new(EmbeddingPreparationStage::new()),
                    rate_limit,
                    worker_selection,
                    encode: None,
                    request_building: Box::new(EmbeddingRequestBuildingStage::new()),
                    response_processing: Box::new(ClassifyResponseProcessingStage::new()),
                }
            }
            Endpoint::Transcription => {
                if !matches!(mode, Mode::Regular) {
                    return None;
                }
                let (processor, _streaming) = PipelineDeps::processors(backend);
                PipelineStages {
                    preparation: Box::new(TranscriptionPreparationStage),
                    rate_limit,
                    worker_selection,
                    encode: None,
                    request_building: Box::new(TranscriptionRequestBuildingStage::new()),
                    response_processing: Box::new(TranscriptionResponseProcessingStage::new(
                        processor,
                    )),
                }
            }
        };

        Some(Self {
            prepared_input: deps.prepared_input,
            stages: crate::sync_barrier::SyncArc::new(stages),
            backend_type: backend,
            mode,
            worker_registry: deps.worker_registry.clone(),
            request_timeout: deps.request_timeout,
            grouped_dp_sticky: deps.grouped_dp_sticky,
        })
    }

    #[cfg(test)]
    pub(crate) fn request_timeout(&self) -> Option<Duration> {
        self.request_timeout
    }

    #[cfg(test)]
    pub(crate) fn grouped_dp_sticky(&self) -> GroupedDpSticky {
        self.grouped_dp_sticky
    }

    /// Unsupported scopes never reach placement and must not reserve tenant quota.
    pub(super) fn check_pool_support(&self, scope: &InferencePoolScope) -> Result<(), Response> {
        if self.mode != Mode::Regular {
            return Err(pool_unsupported_mode(format!(
                "InferencePool {scope} is not supported in disaggregated gRPC mode ({})",
                self.mode.router_type()
            )));
        }
        if scope.has_tls() {
            return Err(backend_tls_unsupported(format!(
                "BackendTLSPolicy on InferencePool {scope} is not supported for gRPC workers"
            )));
        }
        Ok(())
    }

    /// Check the admitted model only when a refusal or early reply would skip placement.
    pub(super) fn check_inference_pool_scope(
        &self,
        tenant_meta: Option<&TenantRequestMeta>,
        canonical_model_id: &str,
    ) -> Result<(), Response> {
        let Some(scope) = scope_of_meta(tenant_meta) else {
            return Ok(());
        };
        self.check_pool_support(scope)?;
        let snapshot = self
            .worker_registry
            .get_canonical_routing_snapshot(canonical_model_id);
        let counts = snapshot.routing().inference_pool(scope.key());
        if counts.is_none_or(|pool| pool.grpc() == 0) {
            return Err(pool_unavailable(format!(
                "No eligible workers in InferencePool {scope} for model '{canonical_model_id}'"
            )));
        }
        Ok(())
    }

    pub(super) fn check_validation_scope(
        &self,
        tenant: &TenantRequestMeta,
        model: &str,
        components: &SharedComponents,
        has_media: impl FnOnce() -> bool,
    ) -> Result<(), Response> {
        use llm_tokenizer::traits::MediaHandling;

        if scope_of_meta(Some(tenant)).is_some() {
            return self.check_inference_pool_scope(Some(tenant), model);
        }
        self.stages.worker_selection.check_chat_roles(
            model,
            helpers::middleware_request_id(Some(tenant)),
            || {
                // Prepared input lists media before rendering. Until the tokenizer loads,
                // media may still need an encoder. Only a known text renderer rules it out.
                let processes_media = self.prepared_input
                    || components
                        .tokenizer_registry
                        .get(model)
                        .is_none_or(|tokenizer| {
                            tokenizer.renderer_capabilities().media_handling
                                == MediaHandling::Preprocess
                        });
                processes_media && has_media()
            },
        )
    }

    fn stage_refusal(response: &Response) -> bool {
        let code = error::extract_error_code_from_response(response);
        response.extensions().get::<ReportedRefusal>().is_some()
            || error::is_admission_refusal(code)
            || code == placement::PREEMPTED_CODE
    }

    async fn run_ingress(
        &self,
        ctx: &mut RequestContext,
    ) -> Result<(BuildOutput, Option<placement::Preemptible>), Response> {
        macro_rules! step {
            ($stage:expr, $result:expr) => {
                $result.map_err(|response: Response| {
                    // A refusal the failing stage did not report itself gets its one rate-limited
                    // line here; a reported one passes through.
                    let response = self.stages.worker_selection.report_refusal(
                        "RequestPipeline::run_ingress",
                        helpers::middleware_request_id(ctx.input.tenant_request_meta.as_ref()),
                        &ctx.input.model_id,
                        response,
                    );
                    if Self::stage_refusal(&response) || response.status().is_client_error() {
                        debug!(
                            "Stage {} refused the request with status {}",
                            $stage,
                            response.status()
                        );
                    } else {
                        error!("Stage {} failed with status {}", $stage, response.status());
                    }
                    response
                })
            };
        }

        if self.prepared_input {
            let prepared = encode::plan_prepared_input(ctx)
                .map_err(encode::PreparedInputError::into_response)?;
            if let Some(prepared) = prepared {
                ctx.state.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(prepared)));
            }
        }
        let stages = &self.stages;
        step!(
            "CachePartition",
            cache_partition::refuse_unforwarded(&ctx.input.request_type)
        )?;
        // A changed profile can reject content that the canonical name alone accepted.
        // Keep unrelated tokenizer errors and already-reported template refusals intact.
        let prepared = stages.preparation.execute(ctx).await.or_else(|response| {
            if response.status() != http::StatusCode::BAD_REQUEST
                || response.extensions().get::<ReportedRefusal>().is_some()
                || error::extract_error_code_from_response(&response) != "unsupported_content_part"
            {
                return Err(response);
            }
            if let (RequestType::Chat(request), Some(tenant)) = (
                &ctx.input.request_type,
                ctx.input.tenant_request_meta.as_ref(),
            ) {
                if scope_of_meta(Some(tenant)).is_some()
                    || response
                        .extensions()
                        .get::<ProfileContentRefusal>()
                        .is_some()
                {
                    self.check_validation_scope(
                        tenant,
                        &ctx.input.model_id,
                        &ctx.components,
                        || {
                            !super::multimodal::media_plan_chat(&request.messages, &request.other)
                                .is_empty()
                        },
                    )?;
                }
            }
            Err(response)
        });
        step!(stages.preparation.name(), prepared)?;
        step!("RateLimitReserve", stages.rate_limit.execute(ctx).await)?;
        step!(
            "WorkerSelection",
            stages.worker_selection.execute(ctx).await
        )?;
        let wait = (self.mode == Mode::Regular)
            .then(placement::take_preemptible)
            .flatten();
        let workers = stage_output(ctx.state.workers.as_ref(), "run_ingress")?;
        // Keep this post-selection guard for paths without pre-filtering (EPD, direct ZMQ) and for
        // a model card updated during selection.
        let prep = stage_output(ctx.state.preparation.as_ref(), "run_ingress")?;
        step!(
            "ContextLength",
            enforce_context_length(prep, workers, &ctx.input.model_id)
        )?;
        step!(
            "OutputBudget",
            enforce_output_budget(&ctx.input.request_type, workers, &ctx.input.model_id)
        )?;
        ctx.state.clients = Some(step!(
            "ClientAcquisition",
            acquire_clients(
                workers,
                &ctx.input.model_id,
                stages.worker_selection.dispatch_shed(),
            )
            .await
        )?);
        if let Some(encode) = &stages.encode {
            step!(encode.name(), encode.execute(ctx).await)?;
        }
        let mut build = step!(
            stages.request_building.name(),
            stages.request_building.build(ctx).await
        )?;
        // One stamp covers every attempt: a retry and each disaggregated
        // side clone the built requests.
        cache_partition::stamp(
            &mut build.plan,
            cache_partition::request_partition(&ctx.input.request_type),
        );
        Ok((build, wait))
    }

    async fn run_attempt(
        &self,
        dctx: &mut DispatchContext,
        plan: &mut Option<ExecutionPlan>,
        spec: &mut Option<ResponseSpec>,
        stamp: &AttemptStamp,
        attempt: u32,
        last_attempt: bool,
    ) -> Result<Option<Response>, Response> {
        dctx.attempt = attempt;
        let consumed = || {
            error!(function = "run_attempt", "Execution plan already consumed");
            error::internal_error("execution_plan_consumed", "Execution plan already consumed")
        };
        if attempt > 0 || dctx.requeue_hold.is_some() {
            // The reselection's pick is the one the attempt's stream is filed under, never the
            // failed attempt's.
            self.stages
                .worker_selection
                .reselect(dctx, plan.as_ref().ok_or_else(consumed)?)
                .await?;
            let workers = stage_output(dctx.workers.as_ref(), "run_attempt")?;
            dctx.clients = Some(
                acquire_clients(
                    workers,
                    &dctx.model_id,
                    self.stages.worker_selection.dispatch_shed(),
                )
                .await?,
            );
            let retained = plan.as_mut().ok_or_else(consumed)?;
            helpers::restamp_plan_for_attempt(retained, stamp, workers)?;
            if let Some(ResponseSpec::Messages(messages)) = spec.as_mut() {
                messages.context_window = selection_context_length(workers, &dctx.model_id);
            }
            if let Some(decoder) = dctx.response.stop_decoder.as_mut() {
                decoder.reset();
            }
            dctx.response.execution_result = None;
        }

        if let Some(ResponseSpec::Decisions(spec)) = spec {
            if let Some(workers) = dctx.workers.as_ref() {
                enforce_decisions_context_length(spec.max_input_tokens, workers, &dctx.model_id)?;
            }
        }

        // The last allowed attempt moves the plan and the spec (no clone);
        // earlier attempts dispatch a clone and retain the originals for replay.
        let (attempt_plan, attempt_spec) = if last_attempt {
            plan.take().zip(spec.take())
        } else {
            plan.clone().zip(spec.clone())
        }
        .ok_or_else(consumed)?;

        dctx.dispatch = Some(prepare_dispatch_metadata(
            &attempt_plan,
            &dctx.dispatch_model,
            dctx.workers.as_ref(),
            dctx.created,
        ));

        execute_plan(
            dctx,
            attempt_plan,
            last_attempt,
            self.request_timeout,
            self.grouped_dp_sticky,
            &self.stages.worker_selection,
        )
        .await?;
        self.stages
            .response_processing
            .process(dctx, attempt_spec)
            .await
            .inspect_err(|response| {
                error!(
                    "Stage {} failed with status {}",
                    self.stages.response_processing.name(),
                    response.status()
                );
            })
    }

    /// `metrics_endpoint` is `None` for Responses entry points, which run the pipeline once per
    /// tool-loop iteration; the run is boxed once here.
    fn run<'a>(
        &'a self,
        ctx: Box<RequestContext>,
        metrics_endpoint: Option<&'static str>,
        retry_config: Option<&'a RetryConfig>,
    ) -> RunFuture<'a> {
        let requested = cache_trace::requested(ctx.input.headers.as_ref());
        // Each run holds a slot for its cache-aware picks: an attempt's
        // dispatch reads the class of the pick that chose its worker.
        if !cache_trace::enabled() && !requested {
            return Box::pin(selection_tag::scope(self.run_inner(
                ctx,
                metrics_endpoint,
                retry_config,
            )));
        }
        let root_id = helpers::middleware_request_id(ctx.input.tenant_request_meta.as_ref())
            .map(str::to_owned);
        Box::pin(selection_tag::scope(cache_trace::scope(
            requested,
            async move {
                let result = self.run_inner(ctx, metrics_endpoint, retry_config).await;
                if let Err(response) = &result {
                    cache_trace::failure(root_id.as_deref(), response.status().as_u16());
                }
                result
            },
        )))
    }

    /// An `async move` block holds each argument once in the future; an `async fn` would rebind
    /// every argument into a second.
    #[expect(
        clippy::manual_async_fn,
        reason = "an async fn keeps a by-value argument twice in its state machine (the captured argument and the rebound local); the async move block holds each once"
    )]
    fn run_inner<'a>(
        &'a self,
        mut ctx: Box<RequestContext>,
        metrics_endpoint: Option<&'static str>,
        retry_config: Option<&'a RetryConfig>,
    ) -> impl Future<Output = Result<RunOutcome, Response>> + Send + 'a {
        async move {
            let start = Instant::now();
            if let Some(endpoint) = metrics_endpoint {
                self.record_request(endpoint, &ctx.input.model_id, ctx.is_streaming());
            }

            let (build, mut wait) = match self.run_ingress(&mut ctx).await {
                Ok(out) => out,
                Err(response) => {
                    attempt_ledger::charge_pending(&response);
                    self.record_error(metrics_endpoint, &ctx.input.model_id, &response);
                    return Err(response);
                }
            };
            let BuildOutput {
                mut plan,
                spec,
                stamp,
            } = build;

            let model_id = ctx.input.model_id.clone();
            let mut dctx = match ctx.into_dispatch() {
                Ok(dctx) => dctx,
                Err(response) => {
                    self.record_error(metrics_endpoint, &model_id, &response);
                    return Err(response);
                }
            };
            Metrics::record_request_buffers_released_early(plan.wire_len());

            // Skip retries that cannot safely replay an encoder's replica-bound handoff (the
            // selected runtime's encode handoff decides).
            let encode_handoff = PdProtocol::encode_handoff(dctx.wire.runtime);
            let prepared = matches!(dctx.encode_outputs, Some(EncodeOutputs::PreparedInput(_)));
            let retry_config = retry_config.filter(|_| {
                (!prepared
                    || request_execution::plan_sub_requests(&plan, dctx.workers.as_ref()) == 1)
                    && !plan.replays_replica_bound_handoff(encode_handoff)
            });
            let max_attempts = retry_config.map_or(1, |config| config.max_retries.max(1));
            if stamp.id.is_stable()
                || (prepared
                    && request_execution::plan_sub_requests(&plan, dctx.workers.as_ref()) != 1)
            {
                if let Some(w) = wait.take() {
                    use std::task::{Context, Waker};
                    if let Some(answer) =
                        placement::poll_preemptible(&w, &mut Context::from_waker(Waker::noop()))
                    {
                        self.record_error(metrics_endpoint, &dctx.model_id, &answer);
                        return Err(answer);
                    }
                    let _ = placement::restore_preemptible(w);
                }
            }
            // A retry may find individual candidates but no compatible Push pair.
            // Keep the worker's answer until placement succeeds.
            let mut push_answer: Option<Box<Response>> = None;
            let policies = &self.stages.worker_selection.policy_registry;
            let mut plan = Some(plan);
            let mut spec = Some(spec);
            let mut attempt: u32 = 0;
            loop {
                let last_attempt = attempt + 1 >= max_attempts;
                let keep = wait.is_some();
                let saved = keep.then(|| dctx.response.prompt_text.clone()).flatten();
                let ran = {
                    let r = std::pin::pin!(self.run_attempt(
                        &mut dctx,
                        &mut plan,
                        &mut spec,
                        &stamp,
                        attempt,
                        last_attempt && !keep,
                    ));
                    placement::watch_attempt(
                        policies,
                        &model_id,
                        RoutingPool::GrpcPipelineRegular,
                        wait.take(),
                        r,
                    )
                    .await
                };
                let ran = match ran {
                    Ok(res) => res,
                    Err(turning) => {
                        dctx.response.execution_result = None;
                        (dctx.load_guards, dctx.clients, dctx.workers) = (None, None, None);
                        if let Some(cell) = &dctx.rate_limit_cell {
                            cell.reclaim_for_requeue();
                        }
                        match turning.await {
                            Ok(h) => {
                                (dctx.response.prompt_text, dctx.requeue_hold) = (saved, Some(h));
                                continue;
                            }
                            Err(refusal) => Err(refusal),
                        }
                    }
                };
                if let Some(answer) = push_answer.take() {
                    if dctx.workers.is_none()
                        && matches!(&ran, Err(response) if response.status() == http::StatusCode::SERVICE_UNAVAILABLE)
                    {
                        self.record_error(metrics_endpoint, &dctx.model_id, &answer);
                        if let Some(endpoint) = metrics_endpoint {
                            self.record_retries_exhausted(endpoint);
                        }
                        return Err(*answer);
                    }
                }
                let mut failure = match ran {
                    Ok(Some(response)) => {
                        if let Some(endpoint) = metrics_endpoint {
                            self.record_duration(endpoint, &dctx.model_id, start);
                        }
                        return Ok(RunOutcome::Early(Self::routed_response(&dctx, response)));
                    }
                    Ok(None) => return Ok(RunOutcome::Final(dctx, start)),
                    Err(response) => self.stages.worker_selection.report_refusal(
                        "RequestPipeline::run_attempt",
                        dctx.request_id.as_deref(),
                        &dctx.model_id,
                        response,
                    ),
                };

                if Self::stage_refusal(&failure) {
                    debug!(
                        attempt,
                        status = %failure.status(),
                        "pipeline attempt refused"
                    );
                } else {
                    error!(
                        attempt,
                        status = %failure.status(),
                        "pipeline attempt failed"
                    );
                }
                // The failed attempt's worker load must not stay elevated through the backoff; this
                // also releases its PD admission claim, so the retry is not queued behind its own
                // bootstrap rooms. The charge comes first: the released place wakes a held request.
                dctx.ledger.charge_pending(&failure);
                dctx.load_guards = None;
                dctx.pd_prefill_guard = None;
                let may_retry_on_push = if let Some(workers) = dctx.workers.as_ref() {
                    let (pools, has_push) = self.retry_pools(
                        &dctx.model_id,
                        dctx.wire,
                        dctx.routing.nixl_push_unsupported,
                    );
                    let decided_on = dctx.constraint_decided_on;
                    let scope = scope_of_meta(dctx.caller.as_ref());
                    dctx.ledger.settle(
                        &mut failure,
                        workers.workers(),
                        pools
                            .iter()
                            .flat_map(|pool| pool.as_slice().iter())
                            .filter(|worker| {
                                scope.is_none_or(|pool| pool.accepts(worker.as_ref()))
                                    && decided_on.is_none_or(|decoding| {
                                        decoding.decides_alike(worker.as_ref())
                                    })
                                    && dctx
                                        .routing
                                        .context_requirements
                                        .admits(worker.as_ref(), &dctx.model_id)
                            }),
                    );
                    has_push
                } else {
                    false
                };

                // The attempt's failure is the request's answer unless a retry
                // follows: counted once, here, under its class and reason, as
                // the HTTP routers count the answer of a route; the attempts
                // are the retry families' count.
                let refused = failure
                    .extensions()
                    .get::<request_execution::FailedEncode>();
                let retryable = retry_config.filter(|_| {
                    (!prepared || refused.is_some()) && is_retryable_response(&failure)
                });
                let Some(config) = retryable.filter(|_| !last_attempt) else {
                    self.record_error(metrics_endpoint, &dctx.model_id, &failure);
                    if retryable.is_some() {
                        if let Some(endpoint) = metrics_endpoint {
                            self.record_retries_exhausted(endpoint);
                        }
                    }
                    return Err(failure);
                };

                if let Some(request_execution::FailedEncode(engine)) = refused {
                    placement::note_tried(&mut dctx.tried, engine);
                    if let Some(WorkerSelection::Disaggregated {
                        decode,
                        encode_assignments,
                        ..
                    }) = &mut dctx.workers
                    {
                        dctx.pd_stated = decode.stated();
                        // Keep the pair's identity, releasing its placement lease before backoff.
                        *decode = Placed::from(Arc::clone(decode.worker()));
                        *encode_assignments = None;
                    }
                } else if let Some(workers) = dctx.workers.take() {
                    match (&workers, attempt_ledger::is_uncontacted_decode(&failure)) {
                        (WorkerSelection::Disaggregated { prefill, .. }, true) => {
                            placement::note_tried(&mut dctx.tried, prefill.base_url());
                        }
                        _ => {
                            for engine in workers.engines() {
                                placement::note_tried(&mut dctx.tried, engine);
                            }
                        }
                    }
                    if let Some(decode) = workers.decode() {
                        dctx.pd_stated = decode.stated();
                        if may_retry_on_push && attempt_ledger::closes_retry_window(&failure) {
                            push_answer = Some(Box::new(failure));
                        }
                    }
                }

                let next_attempt = attempt + 1;
                let delay = BackoffCalculator::calculate_delay(config, attempt);
                if let Some(endpoint) = metrics_endpoint {
                    self.record_retry(endpoint);
                    Metrics::record_worker_retry_backoff(next_attempt, delay);
                }
                tokio::time::sleep(delay).await;
                attempt = next_attempt;
            }
        }
    }

    fn retry_pools(
        &self,
        model_id: &str,
        wire: WireConstraint,
        exclude_nixl_push: bool,
    ) -> (Vec<Candidates>, bool) {
        let pools: &[RoutingPool] = match self.mode {
            Mode::Regular => &[RoutingPool::GrpcPipelineRegular],
            Mode::PrefillDecode | Mode::EncodePrefillDecode => {
                &[RoutingPool::GrpcPrefill, RoutingPool::GrpcDecode]
            }
        };
        let snapshot = self
            .worker_registry
            .canonical_generation(model_id)
            .for_pd(exclude_nixl_push);
        let has_push = snapshot.routing().without_nixl_push().is_some();
        let pools = pools
            .iter()
            .map(|pool| Candidates::of(&snapshot, *pool, Some(wire)))
            .collect();
        (pools, has_push)
    }

    fn routed_response(ctx: &DispatchContext, mut response: Response) -> Response {
        if let Some(trace) = ctx.cache_trace.as_ref() {
            if let Ok(value) = http::HeaderValue::from_str(trace) {
                response
                    .headers_mut()
                    .insert(cache_trace::REQUEST_HEADER, value);
            }
        }
        if let Some(placed) = Self::placed(ctx) {
            insert_routed_worker_id(response.headers_mut(), placed.worker().redacted_url());
            // The Responses handler reads the issued header from the extensions
            // when it builds a new response from this chat response.
            if let Some(issued) = placement::issued_session_header(placed) {
                response.headers_mut().insert(&issued.0, issued.1.clone());
                response.extensions_mut().insert(issued);
            }
        }
        response
    }

    fn placed(ctx: &DispatchContext) -> Option<&Placed> {
        Some(match ctx.workers.as_ref()? {
            WorkerSelection::Single { worker } => worker,
            WorkerSelection::Disaggregated { decode, .. } => decode,
        })
    }

    fn issued_session_header(ctx: &DispatchContext) -> Option<IssuedHeader> {
        Self::placed(ctx).and_then(placement::issued_session_header)
    }

    pub(crate) fn record_request(&self, endpoint: &'static str, model: &str, streaming: bool) {
        self.record_labeled_request(
            endpoint,
            self.worker_registry.metric_model_label(model),
            streaming,
        );
    }

    pub(super) fn record_labeled_request(
        &self,
        endpoint: &'static str,
        label: &str,
        streaming: bool,
    ) {
        Metrics::record_router_request(
            metrics_labels::ROUTER_GRPC,
            self.backend_type,
            metrics_labels::CONNECTION_GRPC,
            label,
            endpoint,
            bool_to_static_str(streaming),
        );
    }

    pub(crate) fn record_error(
        &self,
        endpoint: Option<&'static str>,
        model: &str,
        response: &Response,
    ) {
        if let Some(endpoint) = endpoint {
            self.record_labeled_error(
                endpoint,
                self.worker_registry.metric_model_label(model),
                response,
            );
        }
    }

    /// The label was bounded at admission. The last serving worker may have left since then.
    pub(super) fn record_labeled_error(
        &self,
        endpoint: &'static str,
        label: &str,
        response: &Response,
    ) {
        Metrics::record_router_error(
            metrics_labels::ROUTER_GRPC,
            self.backend_type,
            metrics_labels::CONNECTION_GRPC,
            label,
            endpoint,
            error_type_for_response(response),
            error_reason_for_response(response),
        );
    }

    /// PD/EPD retries record `prefill` and `decode` labels, never `encode`.
    fn record_retry(&self, endpoint: &'static str) {
        match self.mode {
            Mode::Regular => {
                Metrics::record_worker_retry(metrics_labels::WORKER_REGULAR, endpoint);
            }
            Mode::PrefillDecode | Mode::EncodePrefillDecode => {
                Metrics::record_worker_retry(metrics_labels::WORKER_PREFILL, endpoint);
                Metrics::record_worker_retry(metrics_labels::WORKER_DECODE, endpoint);
            }
        }
    }

    fn record_retries_exhausted(&self, endpoint: &'static str) {
        match self.mode {
            Mode::Regular => {
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_REGULAR, endpoint);
            }
            Mode::PrefillDecode | Mode::EncodePrefillDecode => {
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_PREFILL, endpoint);
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_DECODE, endpoint);
            }
        }
    }

    pub(crate) fn record_duration(&self, endpoint: &'static str, model: &str, start: Instant) {
        self.record_labeled_duration(
            endpoint,
            self.worker_registry.metric_model_label(model),
            start,
        );
    }

    pub(super) fn record_labeled_duration(
        &self,
        endpoint: &'static str,
        label: &str,
        start: Instant,
    ) {
        Metrics::record_router_duration(
            metrics_labels::ROUTER_GRPC,
            self.backend_type,
            metrics_labels::CONNECTION_GRPC,
            label,
            endpoint,
            start.elapsed(),
        );
    }

    fn wrong_response_type(
        &self,
        function: &'static str,
        expected: &'static str,
        response_type: &FinalResponse,
        model: &str,
        endpoint: &'static str,
    ) -> Response {
        error!(
            function = function,
            response_type = %response_type,
            "Wrong response type: expected {expected}, got {response_type}"
        );
        Metrics::record_router_error(
            metrics_labels::ROUTER_GRPC,
            self.backend_type,
            metrics_labels::CONNECTION_GRPC,
            self.worker_registry.metric_model_label(model),
            endpoint,
            metrics_labels::ERROR_INTERNAL,
            metrics_labels::REASON_INTERNAL,
        );
        error::internal_error("wrong_response_type", "Internal error: wrong response type")
    }

    fn no_response_produced(
        &self,
        function: &'static str,
        model: &str,
        endpoint: &'static str,
    ) -> Response {
        error!(function = function, "No response produced by pipeline");
        Metrics::record_router_error(
            metrics_labels::ROUTER_GRPC,
            self.backend_type,
            metrics_labels::CONNECTION_GRPC,
            self.worker_registry.metric_model_label(model),
            endpoint,
            metrics_labels::ERROR_INTERNAL,
            metrics_labels::REASON_INTERNAL,
        );
        error::internal_error("no_response_produced", "No response produced")
    }

    async fn settle_reservation(cell: Option<&RateLimitCell>, usage: UsageSettlement) {
        if let Some(cell) = cell {
            cell.settle(usage).await;
        }
    }

    /// All zeros, a full refund, when no engine counts were recorded.
    fn recorded_settlement(response: &ResponseState) -> UsageSettlement {
        response
            .engine_counts
            .map_or_else(UsageSettlement::default, TokenCounts::settlement)
    }

    pub(in crate::routers::grpc) fn completion_settlement(
        usage: Option<&Usage>,
    ) -> UsageSettlement {
        usage.map_or_else(UsageSettlement::default, |usage| UsageSettlement {
            actual_input_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            cached_input_tokens: usage
                .prompt_tokens_details
                .as_ref()
                .map_or(0, |details| details.cached_tokens),
            reasoning_tokens: usage
                .completion_tokens_details
                .as_ref()
                .and_then(|details| details.reasoning_tokens)
                .unwrap_or(0),
        })
    }

    /// The choices share one prompt, so its count and cache hit are the greatest any choice
    /// reports; the prefilling choice may report fewer hits.
    pub(in crate::routers::grpc) fn generate_settlement(
        responses: &[GenerateResponse],
    ) -> UsageSettlement {
        TokenCounts::of_generated(responses).settlement()
    }

    pub(in crate::routers::grpc) fn prompt_only_settlement(prompt_tokens: u32) -> UsageSettlement {
        UsageSettlement {
            actual_input_tokens: prompt_tokens,
            ..UsageSettlement::default()
        }
    }

    pub(in crate::routers::grpc) fn decisions_settlement(usage: &DecisionUsage) -> UsageSettlement {
        let count = |tokens: u64| u32::try_from(tokens).unwrap_or(u32::MAX);
        UsageSettlement {
            actual_input_tokens: count(usage.input_tokens),
            completion_tokens: 0,
            cached_input_tokens: count(usage.input_tokens_details.cached_tokens),
            reasoning_tokens: count(usage.output_tokens_details.reasoning_tokens),
        }
    }

    /// Execute the complete pipeline for a chat request.
    #[expect(clippy::too_many_arguments)]
    pub async fn execute_chat(
        &self,
        request: Arc<ChatCompletionRequest>,
        responses_inputs: Option<ResponsesInputs>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        provider: ProviderProfile,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
        rate_limit_cell: Option<Arc<RateLimitCell>>,
        retry_config: Option<&RetryConfig>,
    ) -> Response {
        const ENDPOINT: &str = metrics_labels::ENDPOINT_CHAT;
        // The outer Responses route counts the request once, not once per tool turn.
        let metrics_endpoint = responses_inputs.is_none().then_some(ENDPOINT);
        let run = {
            let mut ctx = Box::new(RequestContext::for_resolved_chat(
                request, headers, model_id, provider, components,
            ));
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            ctx.input.message_index_map = responses_inputs.map(|inputs| inputs.0);
            self.run(ctx, metrics_endpoint, retry_config)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Chat(response)) => {
                    Self::settle_reservation(
                        dctx.rate_limit_cell.as_deref(),
                        Self::recorded_settlement(&dctx.response),
                    )
                    .await;
                    if let Some(endpoint) = metrics_endpoint {
                        self.record_duration(endpoint, &dctx.model_id, start);
                    }
                    Self::routed_response(&dctx, json_response(&response))
                }
                Some(_) | None if metrics_endpoint.is_none() => {
                    error!("Responses iteration produced no Chat response");
                    error::internal_error("no_response_produced", "No Chat response produced")
                }
                Some(other) => self.wrong_response_type(
                    "execute_chat",
                    "Chat",
                    &other,
                    &dctx.model_id,
                    ENDPOINT,
                ),
                None => self.no_response_produced("execute_chat", &dctx.model_id, ENDPOINT),
            },
            Err(response) => response,
        }
    }

    /// Execute the complete pipeline for a generate request.
    #[expect(clippy::too_many_arguments)]
    pub async fn execute_generate(
        &self,
        request: Arc<GenerateRequest>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
        rate_limit_cell: Option<Arc<RateLimitCell>>,
        retry_config: Option<&RetryConfig>,
    ) -> Response {
        // `into_dispatch` drops the request by construction, so read its shape for the SGLang-style
        // response now; `InputIds::Batch` never reaches here, preparation 400s it.
        let single_prompt =
            request.text.is_some() || matches!(request.input_ids, Some(InputIds::Single(_)));
        let n = request
            .sampling_params
            .as_ref()
            .and_then(|sp| sp.n)
            .unwrap_or(1);
        const ENDPOINT: &str = metrics_labels::ENDPOINT_GENERATE;
        let run = {
            let mut ctx = RequestType::Generate(request).resolved(headers, model_id, components);
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run(ctx, Some(ENDPOINT), retry_config)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Generate(response)) => {
                    Self::settle_reservation(
                        dctx.rate_limit_cell.as_deref(),
                        Self::generate_settlement(&response),
                    )
                    .await;
                    self.record_duration(ENDPOINT, &dctx.model_id, start);
                    let body = generate_response_body(single_prompt, n, response);
                    Self::routed_response(&dctx, json_response(&body))
                }
                Some(other) => self.wrong_response_type(
                    "execute_generate",
                    "Generate",
                    &other,
                    &dctx.model_id,
                    ENDPOINT,
                ),
                None => self.no_response_produced("execute_generate", &dctx.model_id, ENDPOINT),
            },
            Err(response) => response,
        }
    }

    /// Execute the complete pipeline for a completion request.
    #[expect(clippy::too_many_arguments)]
    pub async fn execute_completion(
        &self,
        request: Arc<CompletionRequest>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
        rate_limit_cell: Option<Arc<RateLimitCell>>,
        retry_config: Option<&RetryConfig>,
    ) -> Response {
        const ENDPOINT: &str = metrics_labels::ENDPOINT_COMPLETIONS;
        let run = {
            let mut ctx = RequestType::Completion(request).resolved(headers, model_id, components);
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run(ctx, Some(ENDPOINT), retry_config)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Completion(response)) => {
                    Self::settle_reservation(
                        dctx.rate_limit_cell.as_deref(),
                        Self::completion_settlement(response.usage.as_ref()),
                    )
                    .await;
                    self.record_duration(ENDPOINT, &dctx.model_id, start);
                    Self::routed_response(&dctx, json_response(&response))
                }
                Some(other) => self.wrong_response_type(
                    "execute_completion",
                    "Completion",
                    &other,
                    &dctx.model_id,
                    ENDPOINT,
                ),
                None => self.no_response_produced("execute_completion", &dctx.model_id, ENDPOINT),
            },
            Err(response) => response,
        }
    }

    /// Execute the complete pipeline for a Messages API request.
    #[expect(clippy::too_many_arguments)]
    pub async fn execute_messages(
        &self,
        request: Arc<CreateMessageRequest>,
        tools: MessagesTools,
        headers: Option<http::HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
        rate_limit_cell: Option<Arc<RateLimitCell>>,
        retry_config: Option<&RetryConfig>,
    ) -> Response {
        const ENDPOINT: &str = metrics_labels::ENDPOINT_MESSAGES;
        let run = {
            let mut ctx = RequestType::Messages(request).resolved(headers, model_id, components);
            ctx.state.messages_tools = Some(tools);
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run(ctx, Some(ENDPOINT), retry_config)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Messages(response)) => {
                    Self::settle_reservation(
                        dctx.rate_limit_cell.as_deref(),
                        Self::recorded_settlement(&dctx.response),
                    )
                    .await;
                    self.record_duration(ENDPOINT, &dctx.model_id, start);
                    Self::routed_response(&dctx, json_response(&response))
                }
                Some(other) => self.wrong_response_type(
                    "execute_messages",
                    "Messages",
                    &other,
                    &dctx.model_id,
                    ENDPOINT,
                ),
                None => self.no_response_produced("execute_messages", &dctx.model_id, ENDPOINT),
            },
            Err(response) => response,
        }
    }

    /// Execute a decision batch and settle its single logical reservation.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches the rate-limited endpoint entry contract"
    )]
    pub async fn execute_decisions(
        &self,
        request: Arc<DecisionsRequest>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
        rate_limit_cell: Option<Arc<RateLimitCell>>,
        retry_config: Option<&RetryConfig>,
    ) -> Response {
        const ENDPOINT: &str = metrics_labels::ENDPOINT_DECISIONS;
        let run = {
            let mut ctx = RequestType::Decisions(request).resolved(headers, model_id, components);
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run(ctx, Some(ENDPOINT), retry_config)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Decisions(response)) => {
                    Self::settle_reservation(
                        dctx.rate_limit_cell.as_deref(),
                        Self::decisions_settlement(&response.usage),
                    )
                    .await;
                    self.record_duration(ENDPOINT, &dctx.model_id, start);
                    Self::routed_response(&dctx, json_response(&response))
                }
                Some(other) => self.wrong_response_type(
                    "execute_decisions",
                    "Decisions",
                    &other,
                    &dctx.model_id,
                    ENDPOINT,
                ),
                None => self.no_response_produced("execute_decisions", &dctx.model_id, ENDPOINT),
            },
            Err(response) => response,
        }
    }

    /// Execute the complete pipeline for an embedding request.
    pub async fn execute_embeddings(
        &self,
        request: Arc<EmbeddingRequest>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
        rate_limit_cell: Option<Arc<RateLimitCell>>,
    ) -> Response {
        const ENDPOINT: &str = metrics_labels::ENDPOINT_EMBEDDINGS;
        let run = {
            let mut ctx = Box::new(RequestContext::for_embedding(
                request, headers, model_id, components,
            ));
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run(ctx, Some(ENDPOINT), None)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Embedding(response)) => {
                    Self::settle_reservation(
                        dctx.rate_limit_cell.as_deref(),
                        Self::prompt_only_settlement(response.usage.prompt_tokens),
                    )
                    .await;
                    self.record_duration(ENDPOINT, &dctx.model_id, start);
                    Self::routed_response(&dctx, json_response(&response))
                }
                Some(other) => self.wrong_response_type(
                    "execute_embeddings",
                    "Embedding",
                    &other,
                    &dctx.model_id,
                    ENDPOINT,
                ),
                None => self.no_response_produced("execute_embeddings", &dctx.model_id, ENDPOINT),
            },
            Err(response) => response,
        }
    }

    /// Execute the complete pipeline for an audio transcription request.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches the rate-limited endpoint entry contract"
    )]
    pub async fn execute_transcription(
        &self,
        request: Arc<openai_protocol::transcription::TranscriptionRequest>,
        audio: Arc<openai_protocol::transcription::AudioFile>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
        rate_limit_cell: Option<Arc<RateLimitCell>>,
        retry_config: Option<&RetryConfig>,
    ) -> Response {
        // Same label the HTTP layer records for /v1/audio/transcriptions, so
        // the endpoint's metrics don't split across backends.
        const ENDPOINT: &str = metrics_labels::ENDPOINT_AUDIO_TRANSCRIPTIONS;
        let run = {
            let req = RequestType::Transcription { request, audio };
            let mut ctx = req.resolved(headers, model_id, components);
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run(ctx, Some(ENDPOINT), retry_config)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Transcription { text, format }) => {
                    Self::settle_reservation(
                        dctx.rate_limit_cell.as_deref(),
                        Self::recorded_settlement(&dctx.response),
                    )
                    .await;
                    self.record_duration(ENDPOINT, &dctx.model_id, start);
                    Self::routed_response(
                        &dctx,
                        super::regular::stages::transcription::render(format, text),
                    )
                }
                Some(other) => self.wrong_response_type(
                    "execute_transcription",
                    "Transcription",
                    &other,
                    &dctx.model_id,
                    ENDPOINT,
                ),
                None => {
                    self.no_response_produced("execute_transcription", &dctx.model_id, ENDPOINT)
                }
            },
            Err(response) => response,
        }
    }

    /// Execute the complete pipeline for a classify request.
    pub async fn execute_classify(
        &self,
        request: Arc<ClassifyRequest>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
        rate_limit_cell: Option<Arc<RateLimitCell>>,
    ) -> Response {
        const ENDPOINT: &str = metrics_labels::ENDPOINT_CLASSIFY;
        let run = {
            let mut ctx = Box::new(RequestContext::for_classify(
                request, headers, model_id, components,
            ));
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run(ctx, Some(ENDPOINT), None)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Classify(response)) => {
                    Self::settle_reservation(
                        dctx.rate_limit_cell.as_deref(),
                        Self::prompt_only_settlement(response.usage.prompt_tokens),
                    )
                    .await;
                    self.record_duration(ENDPOINT, &dctx.model_id, start);
                    Self::routed_response(&dctx, json_response(&response))
                }
                Some(other) => self.wrong_response_type(
                    "execute_classify",
                    "Classify",
                    &other,
                    &dctx.model_id,
                    ENDPOINT,
                ),
                None => self.no_response_produced("execute_classify", &dctx.model_id, ENDPOINT),
            },
            Err(response) => response,
        }
    }

    /// Runs one non-streaming chat iteration of the Responses tool loop and returns the chat
    /// response with any issued session header, or the error response to send.
    #[expect(clippy::too_many_arguments)]
    pub async fn execute_chat_for_responses(
        &self,
        request: Arc<ChatCompletionRequest>,
        message_index_map: Option<Arc<Vec<Option<usize>>>>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        provider: ProviderProfile,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
    ) -> Result<(ChatCompletionResponse, Option<IssuedHeader>), Response> {
        let rate_limit_cell = Arc::new(RateLimitCell::new());
        let run = {
            let mut ctx = Box::new(RequestContext::for_resolved_chat(
                request, headers, model_id, provider, components,
            ));
            ctx.input.tenant_request_meta = tenant_request_meta.as_ref().map(iteration_charge);
            ctx.input.rate_limit_cell = Some(rate_limit_cell.clone());
            ctx.input.message_index_map = message_index_map;
            self.run(ctx, None, None)
        };
        let run = processor::SCORE_LAYOUT.scope(Default::default(), run);
        let result = match run.await {
            Ok(RunOutcome::Early(_)) => {
                error!(
                    function = "execute_chat_for_responses",
                    "Streaming attempted in responses context"
                );
                Err(error::bad_request(
                    "streaming_not_supported",
                    "Streaming is not supported in this context".to_string(),
                ))
            }
            Ok(RunOutcome::Final(mut dctx, _)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Chat(response)) => {
                    rate_limit_cell
                        .settle(Self::recorded_settlement(&dctx.response))
                        .await;
                    Ok((response, Self::issued_session_header(&dctx)))
                }
                Some(_) => {
                    error!(
                        function = "execute_chat_for_responses",
                        "Wrong response type: expected Chat"
                    );
                    Err(error::internal_error(
                        "wrong_response_type",
                        "Internal error: wrong response type",
                    ))
                }
                None => {
                    error!(
                        function = "execute_chat_for_responses",
                        "No response produced by pipeline"
                    );
                    Err(error::internal_error(
                        "no_response_produced",
                        "No response produced",
                    ))
                }
            },
            Err(response) => Err(response),
        };
        if result.is_err() {
            // A failed iteration keeps its reserved debit, as a failed typed request does.
            rate_limit_cell.close_unsettled().await;
        }
        result
    }
}

#[derive(serde::Serialize)]
#[serde(untagged)]
enum GenerateBody {
    One(Box<GenerateResponse>),
    Many(Vec<GenerateResponse>),
}

/// SGLang answers a single prompt with one object and a batch (or `n > 1`) with a list; clients
/// that never batch index `meta_info` directly.
fn generate_response_body(
    single_prompt: bool,
    n: u32,
    responses: Vec<GenerateResponse>,
) -> GenerateBody {
    if single_prompt && n <= 1 && responses.len() == 1 {
        let mut responses = responses;
        return GenerateBody::One(Box::new(responses.remove(0)));
    }
    GenerateBody::Many(responses)
}

#[cfg(test)]
mod tests;
