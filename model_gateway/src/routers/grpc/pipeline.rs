//! Two-phase pipeline orchestrator for gRPC router request processing.
//!
//! Ingress phase (owns the parsed request): preparation → rate-limit reserve
//! → worker selection → client acquisition → encode (EPD) → request building.
//! Request building is the last reader: it yields `(ExecutionPlan,
//! ResponseSpec)` and the request drops at [`RequestContext::into_dispatch`].
//!
//! Dispatch phase (no request, by construction): per-attempt worker
//! re-selection + dispatch of the retained plan, then response processing.
//! The plan is held until the retry window closes (first non-retryable
//! response).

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
};
use reasoning_parser::ParserFactory as ReasoningParserFactory;
use smg_external_router::header_utils::insert_routed_worker_id;
use smg_grand_central::tracking::Placed;
use tool_parser::ParserFactory as ToolParserFactory;
use tracing::{debug, error, warn};

use super::{
    common::{
        response_formatting::TokenCounts,
        responses::{streaming::Relayed, StreamStartupSender},
        stages::{pd_protocol::PdProtocol, *},
    },
    context::*,
    mode::Mode,
    regular::{
        processor,
        stages::{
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
        streaming, symphony,
    },
    spec::{MessagesTools, ResponseSpec},
    utils,
    utils::{error_reason_for_response, error_type_for_response},
};
use crate::{
    config::{types::RetryConfig, GroupedDpSticky, ParserChoice},
    middleware::{ReportedRefusal, TenantRequestMeta},
    observability::{
        cache_trace,
        metrics::{bool_to_static_str, metrics_labels, Metrics},
    },
    policies::PolicyRegistry,
    rate_limit::{RateLimitManager, UsageSettlement},
    routers::{
        common::{
            json_response, placement,
            placement::{Candidates, WireConstraint},
            prefill_admission::PrefillAdmission,
            retry::{is_retryable_response, BackoffCalculator},
            snapshot::{RoutingPool, WorkerRegistry},
        },
        error,
    },
};

/// Which endpoint a pipeline serves. Selects the endpoint-specific stage set
/// (preparation / request-building / response-processing); `Mode` then selects
/// the disaggregation params within that set.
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

/// Construction dependencies shared by every endpoint pipeline.
///
/// The parser factories/overrides are consumed only by the chat/messages
/// processors; completion builds its own default-factory processors and
/// embeddings/classify build none.
#[derive(Clone)]
pub(crate) struct PipelineDeps {
    prepared_input: bool,
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    prefill_admission: Option<Arc<PrefillAdmission>>,
    tool_parser_factory: ToolParserFactory,
    reasoning_parser_factory: ReasoningParserFactory,
    configured_tool_parser: Option<String>,
    configured_reasoning_parser: Option<String>,
    /// `None` when tenant rate limiting is disabled; read by the
    /// `RateLimitReserveStage` of every endpoint.
    rate_limit_manager: Option<Arc<RateLimitManager>>,
    /// `--queue-timeout-secs`: a request still ahead of worker selection this
    /// long after the gateway accepted it is refused instead of dispatched.
    queue_timeout: Duration,
    /// `--grpc-request-timeout-secs`: the deadline of each attempt's calls to
    /// its workers and of the streams they open, counted from the dispatch;
    /// `None` leaves them unbounded.
    request_timeout: Option<Duration>,
    /// `--grouped-dp-sticky`: whether, and how, an attempt pins a sticky
    /// request to one engine of a grouped data-parallel worker.
    grouped_dp_sticky: GroupedDpSticky,
}

impl PipelineDeps {
    /// Full deps for the chat/messages endpoints, which consume the
    /// configured parser factories/overrides.
    #[expect(
        clippy::too_many_arguments,
        reason = "pipeline construction wires the endpoint dependency bundle"
    )]
    pub(crate) fn new(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        prefill_admission: Option<Arc<PrefillAdmission>>,
        tool_parser_factory: ToolParserFactory,
        reasoning_parser_factory: ReasoningParserFactory,
        configured_tool_parser: Option<String>,
        configured_reasoning_parser: Option<String>,
        rate_limit_manager: Option<Arc<RateLimitManager>>,
        queue_timeout: Duration,
    ) -> Self {
        Self {
            prepared_input: false,
            worker_registry,
            policy_registry,
            prefill_admission,
            tool_parser_factory,
            reasoning_parser_factory,
            configured_tool_parser,
            configured_reasoning_parser,
            rate_limit_manager,
            queue_timeout,
            request_timeout: None,
            grouped_dp_sticky: GroupedDpSticky::Off,
        }
    }

    /// Deps for endpoints (embeddings/classify/completion) with no configured
    /// parsers; the parser fields are placeholders those endpoints never read.
    pub(crate) fn pair(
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
            tool_parser_factory: ToolParserFactory::default(),
            reasoning_parser_factory: ReasoningParserFactory::default(),
            configured_tool_parser: None,
            configured_reasoning_parser: None,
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

    /// Bound each attempt's calls to its workers, and the streams they open,
    /// by `timeout` from the dispatch (`--grpc-request-timeout-secs`); zero
    /// leaves them unbounded.
    #[must_use]
    pub(crate) fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = (!timeout.is_zero()).then_some(timeout);
        self
    }

    /// Pin each attempt's sticky request to one engine of a grouped
    /// data-parallel worker as `sticky` says (`--grouped-dp-sticky`).
    #[must_use]
    pub(crate) fn with_grouped_dp_sticky(mut self, sticky: GroupedDpSticky) -> Self {
        self.grouped_dp_sticky = sticky;
        self
    }

    /// Build the chat/messages response processor pair from the configured
    /// parser factories, labeled with `backend`.
    fn configured_processors(
        &self,
        backend: &'static str,
    ) -> (
        processor::ResponseProcessor,
        Arc<streaming::StreamingProcessor>,
    ) {
        let parser_resolver = utils::ParserResolver::new(
            self.worker_registry.clone(),
            self.configured_tool_parser.clone(),
            self.configured_reasoning_parser.clone(),
            &self.tool_parser_factory,
            &self.reasoning_parser_factory,
        );
        let processor = processor::ResponseProcessor::new(
            self.tool_parser_factory.clone(),
            self.reasoning_parser_factory.clone(),
            parser_resolver.clone(),
        )
        .with_backend(backend);
        let streaming_processor = Arc::new(streaming::StreamingProcessor::new(
            self.tool_parser_factory.clone(),
            self.reasoning_parser_factory.clone(),
            parser_resolver,
            backend,
        ));
        (processor, streaming_processor)
    }

    /// Build the completion response processor pair from default parser
    /// factories (completion does not use configured parsers), labeled `backend`.
    fn default_processors(
        backend: &'static str,
    ) -> (
        processor::ResponseProcessor,
        Arc<streaming::StreamingProcessor>,
    ) {
        let processor = processor::ResponseProcessor::new(
            ToolParserFactory::default(),
            ReasoningParserFactory::default(),
            utils::ParserResolver::disabled(),
        )
        .with_backend(backend);
        let streaming_processor = Arc::new(streaming::StreamingProcessor::new(
            ToolParserFactory::default(),
            ReasoningParserFactory::default(),
            utils::ParserResolver::disabled(),
            backend,
        ));
        (processor, streaming_processor)
    }

    #[cfg(test)]
    fn test_default() -> Self {
        use crate::config::types::PolicyConfig;
        Self {
            prepared_input: false,
            worker_registry: Arc::new(WorkerRegistry::new()),
            policy_registry: Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            prefill_admission: None,
            tool_parser_factory: ToolParserFactory::default(),
            reasoning_parser_factory: ReasoningParserFactory::default(),
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            rate_limit_manager: None,
            queue_timeout: Duration::from_secs(60),
            request_timeout: None,
            grouped_dp_sticky: GroupedDpSticky::Off,
        }
    }
}

/// The two-phase stage set. Phase ordering is encoded by the struct itself:
/// ingress stages operate on the request-owning [`RequestContext`], the
/// process stage on the request-free [`DispatchContext`].
struct PipelineStages {
    preparation: Box<dyn PipelineStage>,
    /// The tenant's reservation, taken once per logical request by every
    /// endpoint (a no-op while tenant rate limiting is off).
    rate_limit: RateLimitReserveStage,
    worker_selection: WorkerSelectionStage,
    /// EPD-only encode planning/staging.
    encode: Option<EncodeStage>,
    request_building: Box<dyn BuildStage>,
    response_processing: Box<dyn ProcessStage>,
}

/// Generic request pipeline for all request types.
#[derive(Clone)]
pub(crate) struct RequestPipeline {
    prepared_input: bool,
    stages: Arc<PipelineStages>,
    /// Backend type for metrics labeling
    backend_type: &'static str,
    /// Disaggregation mode, for per-side retry metric labels.
    mode: Mode,
    /// The registry, read at dispatch for `--worker-overload-shed`.
    worker_registry: Arc<WorkerRegistry>,
    /// Shapes a forced tool call's constraint for each attempt's worker.
    tool_parser_factory: ToolParserFactory,
    /// The deadline of each attempt's dispatch and streams, when set.
    request_timeout: Option<Duration>,
    /// How each attempt pins a sticky request to an engine of a grouped
    /// data-parallel worker.
    grouped_dp_sticky: GroupedDpSticky,
}

/// Outcome of one full pipeline run.
enum RunOutcome {
    /// Early response (streaming SSE) already produced by response processing.
    Early(Response),
    /// Buffered completion: the final response (or responses-iteration state)
    /// sits on the dispatch context; the Instant is the request's start, for
    /// the duration record.
    Final(Box<DispatchContext>, Instant),
}

/// One full pipeline run, boxed once in [`RequestPipeline::run`]; the request
/// context reaches it in a box of its own.
type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<RunOutcome, Response>> + Send + 'a>>;

/// Per-attempt dispatch flags carried into [`RequestPipeline::run_attempt`].
struct AttemptControl {
    attempt: u32,
    last_attempt: bool,
    reselect: bool,
}

impl RequestPipeline {
    /// Build the pipeline for `endpoint` in the given disaggregation `mode`,
    /// mapping `mode` to the per-stage worker-selection, execution-plan, and
    /// PD-injection params. `None` for endpoint/mode combinations that have no
    /// pipeline: embeddings/classify are
    /// single-worker only.
    pub(crate) fn build(endpoint: Endpoint, mode: Mode, deps: &PipelineDeps) -> Option<Self> {
        // PD and EPD are both served by the "pd" backend metrics bucket; only
        // plain Regular reports as "regular".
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
        // Text-only requests on a prepared-input pool use ordinary PD dispatch.
        // Media requests keep their instance-bound bootstrap in the adapter.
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
                let (processor, streaming_processor) = deps.configured_processors(backend);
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
                let (processor, streaming_processor) = deps.configured_processors(backend);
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
                // Completion uses default parser factories, not the configured ones.
                let (processor, streaming_processor) = PipelineDeps::default_processors(backend);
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
                // Embeddings are single-worker only.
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
                // Classify is single-worker only.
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
                // Transcription is Regular-only (whole-file, single worker).
                if !matches!(mode, Mode::Regular) {
                    return None;
                }
                // Plain text decode: no configured parsers needed.
                let (processor, _streaming) = PipelineDeps::default_processors(backend);
                PipelineStages {
                    preparation: Box::new(TranscriptionPreparationStage),
                    rate_limit,
                    worker_selection,
                    encode: None,
                    // Regular-only: no PD metadata, single-plan (see the stage).
                    request_building: Box::new(TranscriptionRequestBuildingStage::new()),
                    response_processing: Box::new(TranscriptionResponseProcessingStage::new(
                        processor,
                    )),
                }
            }
        };

        Some(Self {
            prepared_input: deps.prepared_input,
            stages: Arc::new(stages),
            backend_type: backend,
            mode,
            worker_registry: deps.worker_registry.clone(),
            tool_parser_factory: deps.tool_parser_factory.clone(),
            request_timeout: deps.request_timeout,
            grouped_dp_sticky: deps.grouped_dp_sticky,
        })
    }

    /// The deadline each attempt's dispatch and streams run under, when set.
    #[cfg(test)]
    pub(crate) fn request_timeout(&self) -> Option<Duration> {
        self.request_timeout
    }

    /// How each attempt pins a sticky request to an engine of a grouped
    /// data-parallel worker.
    #[cfg(test)]
    pub(crate) fn grouped_dp_sticky(&self) -> GroupedDpSticky {
        self.grouped_dp_sticky
    }

    /// Ingress phase: run the request-owning stages through request building.
    async fn run_ingress(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
        macro_rules! step {
            ($stage:expr, $result:expr) => {
                $result.map_err(|response: Response| {
                    // A refusal the failing stage did not report itself (the
                    // preparation stage's 404 for a model nobody serves)
                    // gets its one rate-limited line here; a reported one,
                    // and every other failure, passes through.
                    let response = self.stages.worker_selection.report_refusal(
                        "RequestPipeline::run_ingress",
                        helpers::middleware_request_id(ctx.input.tenant_request_meta.as_ref()),
                        &ctx.input.model_id,
                        response,
                    );
                    if response.extensions().get::<ReportedRefusal>().is_some()
                        || response.status().is_client_error()
                    {
                        // A refusal is the gateway's answer, not a failure of
                        // its own: a reported one has its line from the stage
                        // that refused, any other 4xx the access log's WARN
                        // line.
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
            // Text-only requests use the existing PD dispatch, admission and cleanup.
            // The prepared-input protocol is needed only for encoder output.
            if let Some(prepared) = prepared {
                ctx.state.encode_outputs = Some(EncodeOutputs::PreparedInput(Arc::new(prepared)));
            }
        }
        let stages = &self.stages;
        step!(
            "CachePartition",
            cache_partition::refuse_unforwarded(&ctx.input.request_type)
        )?;
        step!(
            stages.preparation.name(),
            stages.preparation.execute(ctx).await
        )?;
        step!("RateLimitReserve", stages.rate_limit.execute(ctx).await)?;
        step!(
            "WorkerSelection",
            stages.worker_selection.execute(ctx).await
        )?;
        let workers = stage_output(ctx.state.workers.as_ref(), "run_ingress")?;
        // Keep the post-selection guard for paths without pre-filtering
        // (EPD and direct ZMQ), and for a model card updated during selection.
        // No rejected request acquires a client or reaches an engine (#2380).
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
                self.worker_registry.overload_shed_enabled(),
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
        Ok(build)
    }

    /// One dispatch attempt: (re-)selection for retries, plan stamping,
    /// dispatch metadata, execution, response processing.
    async fn run_attempt(
        &self,
        dctx: &mut DispatchContext,
        plan: &mut Option<ExecutionPlan>,
        spec: &mut Option<ResponseSpec>,
        stamp: &AttemptStamp,
        control: AttemptControl,
    ) -> Result<Option<Response>, Response> {
        let AttemptControl {
            attempt,
            last_attempt,
            reselect,
        } = control;
        dctx.attempt = attempt;
        let consumed = || {
            error!(function = "run_attempt", "Execution plan already consumed");
            error::internal_error("execution_plan_consumed", "Execution plan already consumed")
        };
        if attempt > 0 {
            if reselect {
                // Fresh worker selection per attempt; the retained plan is
                // re-stamped (engine ids, sampling defaults, the forced tool
                // call's shape, PD rooms) for the new workers. Buffered decode
                // state from the failed attempt is reset.
                self.stages
                    .worker_selection
                    .reselect(dctx, plan.as_ref().ok_or_else(consumed)?)
                    .await?;
            }
            let workers = stage_output(dctx.workers.as_ref(), "run_attempt")?;
            dctx.clients = Some(
                acquire_clients(
                    workers,
                    &dctx.model_id,
                    self.worker_registry.overload_shed_enabled(),
                )
                .await?,
            );
            let retained = plan.as_mut().ok_or_else(consumed)?;
            helpers::restamp_plan_for_attempt(retained, stamp, workers, &self.tool_parser_factory)?;
            // The new workers' window, for the stop reason of a `length` finish.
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

    /// Full two-phase run. `metrics_endpoint` enables the request's
    /// router-request, error and duration records, one each per request as
    /// the HTTP routers record a route (the responses-internal entry points
    /// pass `None`: a Responses turn runs the pipeline once per tool-loop
    /// iteration, so the pipeline is not where that turn is counted);
    /// `retry_config` enables the dispatch-phase retry loop.
    ///
    /// The run is boxed once, here. It holds ingress and per-attempt state
    /// across awaits. The ingress context comes in a box of its own, so every
    /// hop from the entry point into this future moves a pointer.
    fn run<'a>(
        &'a self,
        ctx: Box<RequestContext>,
        metrics_endpoint: Option<&'static str>,
        retry_config: Option<&'a RetryConfig>,
    ) -> RunFuture<'a> {
        let requested = cache_trace::requested(ctx.input.headers.as_ref());
        if !cache_trace::enabled() && !requested {
            return Box::pin(self.run_inner(ctx, metrics_endpoint, retry_config));
        }
        let root_id = helpers::middleware_request_id(ctx.input.tenant_request_meta.as_ref())
            .map(str::to_owned);
        Box::pin(cache_trace::scope(requested, async move {
            let result = self.run_inner(ctx, metrics_endpoint, retry_config).await;
            if let Err(response) = &result {
                cache_trace::failure(root_id.as_deref(), response.status().as_u16());
            }
            result
        }))
    }

    /// The run itself, as the future [`Self::run`] boxes: an `async move`
    /// block over the arguments it was handed, so each has one place in that
    /// future (an `async fn` would rebind every argument into a second).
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

            let build = match self.run_ingress(&mut ctx).await {
                Ok(build) => build,
                Err(response) => {
                    self.record_error(metrics_endpoint, &ctx.input.model_id, &response);
                    return Err(response);
                }
            };
            let BuildOutput {
                mut plan,
                spec,
                stamp,
            } = build;

            // Build boundary: the parsed request drops inside into_dispatch —
            // the dispatch phase has no field that could carry it. The built
            // plan's wire size stands in for the released buffers.
            let model_id = ctx.input.model_id.clone();
            let mut dctx = match ctx.into_dispatch() {
                Ok(dctx) => dctx,
                Err(response) => {
                    self.record_error(metrics_endpoint, &model_id, &response);
                    return Err(response);
                }
            };
            Metrics::record_request_buffers_released_early(plan.wire_len());

            // Keep the original failure and metrics, without sleeping for a
            // retry that cannot safely replay an encoder's replica-bound
            // handoff (the selected runtime's encode handoff decides). Retain
            // the Arc handle to `PreparedInputPlan` only when another encoder
            // or a `local_encode_fallback` pair can actually serve a failover.
            let (has_stage1_encoder, has_stage2_fallback) = match dctx.encode_outputs.as_ref() {
                Some(EncodeOutputs::PreparedInput(_)) if !dctx.local_encode_fallback => {
                    self.stages.worker_selection.prepared_failover_capability(
                        &dctx.model_id,
                        dctx.wire,
                        dctx.routing.cache_partition,
                    )
                }
                _ => (false, false),
            };
            let mut retained_prepared_input = if has_stage1_encoder || has_stage2_fallback {
                match dctx.encode_outputs.as_ref() {
                    Some(EncodeOutputs::PreparedInput(input)) => Some(Arc::clone(input)),
                    _ => None,
                }
            } else {
                None
            };
            let mut epd_stage1_retries_left: u8 = u8::from(has_stage1_encoder);
            let mut next_reselect = true;
            let encode_handoff = PdProtocol::encode_handoff(dctx.wire.runtime);
            let retry_config = retry_config.filter(|_| {
                // Only this request's prepared operation is not replayable;
                // installing the adapter must not change ordinary text retries.
                !matches!(dctx.encode_outputs, Some(EncodeOutputs::PreparedInput(_)))
                    && !plan.replays_replica_bound_handoff(encode_handoff)
            });
            let max_attempts = retry_config.map_or(1, |config| config.max_retries.max(1));
            let mut plan = Some(plan);
            let mut spec = Some(spec);
            let mut attempt: u32 = 0;
            loop {
                let can_failover_prepared = !dctx.local_encode_fallback
                    && (epd_stage1_retries_left > 0 || has_stage2_fallback);
                let last_attempt = if retained_prepared_input.is_some() {
                    !can_failover_prepared
                } else {
                    attempt + 1 >= max_attempts
                };
                let mut failure = match self
                    .run_attempt(
                        &mut dctx,
                        &mut plan,
                        &mut spec,
                        &stamp,
                        AttemptControl {
                            attempt,
                            last_attempt,
                            reselect: next_reselect,
                        },
                    )
                    .await
                {
                    Ok(Some(response)) => {
                        if let Some(endpoint) = metrics_endpoint {
                            self.record_duration(endpoint, &dctx.model_id, start);
                        }
                        return Ok(RunOutcome::Early(Self::routed_response(&dctx, response)));
                    }
                    Ok(None) => return Ok(RunOutcome::Final(dctx, start)),
                    Err(response) => response,
                };

                if failure.extensions().get::<ReportedRefusal>().is_some() {
                    // The re-selection wrote this refusal's line (rate-limited,
                    // with the pool's state), as for the first selection.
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
                // The failed attempt's worker load must not stay elevated through
                // the backoff window (a fresh context dropped them here before).
                // This releases its PD admission claim too, so the retry is not
                // queued behind its own predecessor's bootstrap rooms.
                dctx.load_guards = None;
                dctx.pd_prefill_guard = None;

                // Two-stage execution fallback for SGLang Managed EPD: if an
                // assigned encoder failed in RPC dispatch before any client
                // output was emitted and budget remains before the prepared
                // deadline, try one other healthy compatible E and then fall
                // back to a local_encode_fallback P within this single request.
                if let Some(prepared_plan) = retained_prepared_input.as_ref() {
                    if !dctx.local_encode_fallback
                        && dctx.response.execution_result.is_none()
                        && failure
                            .extensions()
                            .get::<request_execution::PreparedEncodeRetryable>()
                            .is_some()
                    {
                        if Instant::now() >= prepared_plan.deadline() {
                            self.record_error(metrics_endpoint, &dctx.model_id, &failure);
                            return Err(failure);
                        }
                        if let Some(workers) = dctx.workers.as_ref() {
                            if let Some(assignments) = workers.encode_assignments() {
                                for assignment in assignments {
                                    placement::note_tried(&mut dctx.tried, assignment.worker.url());
                                }
                            }
                        }
                        let retained_plan = plan.as_ref().ok_or_else(|| {
                            error!(function = "run_inner", "Execution plan already consumed");
                            error::internal_error(
                                "execution_plan_consumed",
                                "Execution plan already consumed",
                            )
                        })?;
                        let mut reselected_stage1 = false;
                        if epd_stage1_retries_left > 0 {
                            epd_stage1_retries_left -= 1;
                            if self
                                .stages
                                .worker_selection
                                .reselect_epd_on_encode_failure(
                                    &mut dctx,
                                    retained_plan,
                                    prepared_plan,
                                    false,
                                )
                                .await
                                .is_ok()
                            {
                                reselected_stage1 = true;
                                warn!(
                                    model_id = %dctx.model_id,
                                    "SGLang Managed EPD encode dispatch failed; retrying with another healthy encode worker"
                                );
                            }
                        }
                        if !reselected_stage1 {
                            epd_stage1_retries_left = 0;
                            if Instant::now() >= prepared_plan.deadline() {
                                self.record_error(metrics_endpoint, &dctx.model_id, &failure);
                                return Err(failure);
                            }
                            if let Err(refusal) = self
                                .stages
                                .worker_selection
                                .reselect_epd_on_encode_failure(
                                    &mut dctx,
                                    retained_plan,
                                    prepared_plan,
                                    true,
                                )
                                .await
                            {
                                // Keep the original encode dispatch failure as the answer when no
                                // local-encode fallback pair can be placed in time, rather than
                                // attributing an encoder outage to healthy P/D pools.
                                debug!(
                                    status = %refusal.status(),
                                    "local encode fallback unavailable after encode failure"
                                );
                                self.record_error(metrics_endpoint, &dctx.model_id, &failure);
                                return Err(failure);
                            }
                            Metrics::record_epd_encode_fallback(
                                &dctx.model_id,
                                "execution",
                                "encode_rpc_failed",
                            );
                            warn!(
                                model_id = %dctx.model_id,
                                prefill = dctx
                                    .workers
                                    .as_ref()
                                    .and_then(WorkerSelection::prefill_worker)
                                    .map(|w| w.redacted_url())
                                    .unwrap_or_default(),
                                decode = dctx
                                    .workers
                                    .as_ref()
                                    .and_then(WorkerSelection::decode_worker)
                                    .map(|w| w.redacted_url())
                                    .unwrap_or_default(),
                                "SGLang Managed EPD execution fell back to Prefill local vision encoding after encode dispatch failure"
                            );
                        }
                        dctx.encode_watch = None;
                        dctx.encode_outputs =
                            Some(EncodeOutputs::PreparedInput(Arc::clone(prepared_plan)));
                        if dctx.local_encode_fallback || !has_stage2_fallback {
                            retained_prepared_input = None;
                        }
                        next_reselect = false;
                        attempt += 1;
                        continue;
                    }
                }

                // A stream that failed after its call was taken is the worker's
                // failure too: charged here, where the request's ledger is.
                dctx.ledger.charge_pending(&failure);
                // A worker's definitive answer closes the retry window on that
                // worker: the next attempt goes to another available worker, or
                // the answer stands as the client's response.
                if let Some(workers) = dctx.workers.as_ref() {
                    // The alternative is sought where the retry would re-select,
                    // among the workers that decide the constraint alike too.
                    let pools = self.retry_pools(&dctx.model_id, dctx.wire);
                    let decided_on = dctx.constraint_decided_on;
                    dctx.ledger.settle(
                        &mut failure,
                        workers.workers(),
                        pools
                            .iter()
                            .flat_map(|pool| pool.as_slice().iter())
                            .filter(|worker| {
                                decided_on
                                    .is_none_or(|decoding| decoding.decides_alike(worker.as_ref()))
                                    && dctx
                                        .routing
                                        .context_requirements
                                        .admits(worker.as_ref(), &dctx.model_id)
                            }),
                    );
                }

                // The attempt's failure is the request's answer unless a retry
                // follows: counted once, here, under its class and reason, as
                // the HTTP routers count the answer of a route; the attempts
                // are the retry families' count.
                let retryable = retry_config.filter(|_| is_retryable_response(&failure));
                let Some(config) = retryable.filter(|_| !last_attempt) else {
                    self.record_error(metrics_endpoint, &dctx.model_id, &failure);
                    if retryable.is_some() {
                        if let Some(endpoint) = metrics_endpoint {
                            self.record_retries_exhausted(endpoint);
                        }
                    }
                    return Err(failure);
                };

                // The retry re-selects away from the engines this attempt used,
                // while another available worker is left to take the request.
                for engine in dctx.workers.iter().flat_map(WorkerSelection::engines) {
                    placement::note_tried(&mut dctx.tried, engine);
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

    /// The pools a retry of `model_id` re-selects from, narrowed to the
    /// retained wire as the re-selection itself is.
    fn retry_pools(&self, model_id: &str, wire: WireConstraint) -> Vec<Candidates> {
        let pools: &[RoutingPool] = match self.mode {
            Mode::Regular => &[RoutingPool::GrpcPipelineRegular],
            Mode::PrefillDecode | Mode::EncodePrefillDecode => {
                &[RoutingPool::GrpcPrefill, RoutingPool::GrpcDecode]
            }
        };
        pools
            .iter()
            .map(|pool| placement::candidates(&self.worker_registry, model_id, *pool, Some(wire)))
            .collect()
    }

    /// Attribute a response to the worker from the successful dispatch attempt.
    fn routed_response(ctx: &DispatchContext, mut response: Response) -> Response {
        if let Some(trace) = ctx.cache_trace.as_ref() {
            if let Ok(value) = http::HeaderValue::from_str(trace) {
                response.headers_mut().insert("x-smg-cache-trace", value);
            }
        }
        // Which parser read a chat completion, so a client comparing the two can tell.
        if let Some(parser) = ctx.parser {
            response.headers_mut().insert(
                symphony::HEADER,
                http::HeaderValue::from_static(parser.name()),
            );
        }
        if let Some(placed) = Self::placed(ctx) {
            insert_routed_worker_id(response.headers_mut(), placed.worker().redacted_url());
            // The session id the request was issued, where the spec issues
            // one. The response's extensions keep the header too, for the
            // Responses road: it builds its own answer of this one's parts,
            // and does not know the name the binding reads.
            if let Some(issued) = placement::issued_session_header(placed) {
                response.headers_mut().insert(&issued.0, issued.1.clone());
                response.extensions_mut().insert(issued);
            }
        }
        response
    }

    /// The answer a response of `ctx` is attributed to: the worker of a
    /// single request, and a pair's decode.
    fn placed(ctx: &DispatchContext) -> Option<&Placed> {
        Some(match ctx.workers.as_ref()? {
            WorkerSelection::Single { worker } => worker,
            WorkerSelection::Disaggregated { decode, .. } => decode,
        })
    }

    /// What a Responses answer carries of the chat answer of `ctx`: the
    /// parser that read it, as the chat route names it, and the header of
    /// the session id its request was issued, where the spec issues one
    /// ([`placement::issued_session_header`]).
    fn relayed(ctx: &DispatchContext) -> Relayed {
        let named = |parser: ParserChoice| http::HeaderValue::from_static(parser.name());
        Relayed {
            parser: ctx.parser.map(named),
            issued: Self::placed(ctx).and_then(placement::issued_session_header),
        }
    }

    /// One router request under this pipeline's labels, the count the
    /// dashboards read: recorded once per request here, at its entry (the
    /// attempts are the retry families' count), and by the router for an
    /// answer it gives without the pipeline, so that traffic stays visible.
    /// The `model` label is the served model's id, or `other` for a model no
    /// worker serves ([`WorkerRegistry::metric_model_label`]), here and in
    /// the error and duration records below.
    pub(crate) fn record_request(&self, endpoint: &'static str, model: &str, streaming: bool) {
        Metrics::record_router_request(
            metrics_labels::ROUTER_GRPC,
            self.backend_type,
            metrics_labels::CONNECTION_GRPC,
            self.worker_registry.metric_model_label(model),
            endpoint,
            bool_to_static_str(streaming),
        );
    }

    /// A refused request under this pipeline's labels, by its class (one of
    /// the gateway's own refusals, or the response's status) and the cause
    /// behind it (the worker's status, the refusal's code).
    pub(crate) fn record_error(
        &self,
        endpoint: Option<&'static str>,
        model: &str,
        response: &Response,
    ) {
        if let Some(endpoint) = endpoint {
            Metrics::record_router_error(
                metrics_labels::ROUTER_GRPC,
                self.backend_type,
                metrics_labels::CONNECTION_GRPC,
                self.worker_registry.metric_model_label(model),
                endpoint,
                error_type_for_response(response),
                error_reason_for_response(response),
            );
        }
    }

    /// Retry metrics for one backoff, labeled per mode: Regular emits a single
    /// `regular` worker label; PD/EPD emit `prefill` and `decode` (never
    /// `encode`).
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

    /// Record retry-exhaustion metrics, labeled per mode (see [`Self::record_retry`]).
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

    fn record_duration(&self, endpoint: &'static str, model: &str, start: Instant) {
        Metrics::record_router_duration(
            metrics_labels::ROUTER_GRPC,
            self.backend_type,
            metrics_labels::CONNECTION_GRPC,
            self.worker_registry.metric_model_label(model),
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

    /// Settle a non-streaming success's reservation with real usage, if this
    /// logical request reserved one ([`RateLimitCell::settle`]; no-op when
    /// the caller set no cell).
    async fn settle_reservation(cell: Option<&RateLimitCell>, usage: UsageSettlement) {
        if let Some(cell) = cell {
            cell.settle(usage).await;
        }
    }

    /// The settlement of a non-streamed chat or messages answer: the engine's
    /// counters the response stage recorded (see `ResponseState::engine_counts`);
    /// all zeros, a full refund, when none were (the stage always records
    /// them with a response).
    fn recorded_settlement(response: &ResponseState) -> UsageSettlement {
        response
            .engine_counts
            .map_or_else(UsageSettlement::default, TokenCounts::settlement)
    }

    /// The settlement of a non-streamed legacy completion: its usage object
    /// carries the counters as `TokenCounts::settlement` takes them (no
    /// unbilled prompt tokens, no parser), summed over the prompts of a batch.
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

    /// The settlement of a non-streamed generate answer, one entry per
    /// choice: the choices share one prompt, so its count and its cache hit
    /// are taken once, the greatest any choice reports, as `TokenCounts::of`
    /// and the streamed paths take them (the choice that prefilled the
    /// shared prefix may report fewer hits than its siblings), and each
    /// choice's own completion and reasoning counts sum.
    pub(in crate::routers::grpc) fn generate_settlement(
        responses: &[GenerateResponse],
    ) -> UsageSettlement {
        TokenCounts::of_generated(responses).settlement()
    }

    /// The settlement of an embeddings or classification answer: the prompt
    /// tokens the engine counted, no completion.
    pub(in crate::routers::grpc) fn prompt_only_settlement(prompt_tokens: u32) -> UsageSettlement {
        UsageSettlement {
            actual_input_tokens: prompt_tokens,
            ..UsageSettlement::default()
        }
    }

    /// The settlement of a decision batch: its input tokens, no completion
    /// (label scoring generates none, as today), and the cache and reasoning
    /// counters its usage reports, zero while the backend reports none.
    pub(in crate::routers::grpc) fn decisions_settlement(usage: &DecisionUsage) -> UsageSettlement {
        let count = |tokens: u64| u32::try_from(tokens).unwrap_or(u32::MAX);
        UsageSettlement {
            actual_input_tokens: count(usage.input_tokens),
            completion_tokens: 0,
            cached_input_tokens: count(usage.input_tokens_details.cached_tokens),
            reasoning_tokens: count(usage.output_tokens_details.reasoning_tokens),
        }
    }

    /// [`Self::run`], reporting to a Responses stream's startup barrier
    /// whether the backend request started, with the parser header the
    /// started stream's answer carries. A run that fails before then hands
    /// its response to the barrier; the caller gets a placeholder the
    /// Responses stream never forwards.
    fn run_signalling<'a>(
        &'a self,
        ctx: Box<RequestContext>,
        metrics_endpoint: Option<&'static str>,
        retry_config: Option<&'a RetryConfig>,
        stream_start: Option<StreamStartupSender>,
    ) -> impl Future<Output = Result<RunOutcome, Response>> + Send + 'a {
        let run = self.run(ctx, metrics_endpoint, retry_config);
        async move {
            let outcome = run.await;
            let Some(startup) = stream_start else {
                return outcome;
            };
            // A dropped receiver means the client left; nothing waits for
            // either message.
            match outcome {
                Ok(outcome) => {
                    // The parser that read the answer, as the Responses stream's
                    // own answer names it, and the session id the request
                    // was issued: a stream answers early, its headers set
                    // by `routed_response`.
                    let relayed = match &outcome {
                        RunOutcome::Early(response) => Relayed::of(response),
                        RunOutcome::Final(dctx, _) => Self::relayed(dctx),
                    };
                    let _ = startup.send(Ok(relayed));
                    Ok(outcome)
                }
                Err(failure) => {
                    let _ = startup.send(Err(failure));
                    Err(error::internal_error(
                        "responses_stream_startup_failed",
                        "Streaming response failed before backend request startup",
                    ))
                }
            }
        }
    }

    /// Execute the complete pipeline for a chat request
    #[expect(clippy::too_many_arguments)]
    pub async fn execute_chat(
        &self,
        request: Arc<ChatCompletionRequest>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
        rate_limit_cell: Option<Arc<RateLimitCell>>,
        retry_config: Option<&RetryConfig>,
        stream_start: Option<StreamStartupSender>,
    ) -> Response {
        const ENDPOINT: &str = metrics_labels::ENDPOINT_CHAT;
        let run = {
            let mut ctx = Box::new(RequestContext::for_chat(
                request, headers, model_id, components,
            ));
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run_signalling(ctx, Some(ENDPOINT), retry_config, stream_start)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Chat(response)) => {
                    // The engine's counts: the usage shown excludes the unbilled
                    // stub and may carry the parser's reasoning split.
                    Self::settle_reservation(
                        dctx.rate_limit_cell.as_deref(),
                        Self::recorded_settlement(&dctx.response),
                    )
                    .await;
                    self.record_duration(ENDPOINT, &dctx.model_id, start);
                    Self::routed_response(&dctx, json_response(&response))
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

    /// Execute the complete pipeline for a generate request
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
        // The response needs to know the request's shape (single prompt vs.
        // batch, and `n`) to answer like SGLang, but `into_dispatch` drops
        // the request by construction (see the module doc) -- the dispatch
        // phase runs with no request, on purpose. Read the two scalars off
        // the request now, before it moves into the context, instead of
        // retaining a handle across dispatch.
        //
        // `single_prompt` is false for `InputIds::Batch`, but that shape
        // never reaches here: the preparation stage 400s it first.
        let single_prompt =
            request.text.is_some() || matches!(request.input_ids, Some(InputIds::Single(_)));
        let n = request
            .sampling_params
            .as_ref()
            .and_then(|sp| sp.n)
            .unwrap_or(1);
        const ENDPOINT: &str = metrics_labels::ENDPOINT_GENERATE;
        let run = {
            let mut ctx = Box::new(RequestContext::for_generate(
                request, headers, model_id, components,
            ));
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

    /// Execute the complete pipeline for a completion request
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
            let mut ctx = Box::new(RequestContext::for_completion(
                request, headers, model_id, components,
            ));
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

    /// Execute the complete pipeline for a Messages API request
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
            let mut ctx = Box::new(RequestContext::for_messages(
                request, tools, headers, model_id, components,
            ));
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run(ctx, Some(ENDPOINT), retry_config)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Messages(response)) => {
                    // The engine's counts: the Messages usage reports no cache
                    // hits and the greater of the engine's and the parser's
                    // thinking count.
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
            let mut ctx = Box::new(RequestContext::for_decisions(
                request, headers, model_id, components,
            ));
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

    /// Execute the complete pipeline for an embedding request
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
                    // The prompt tokens the engine counted; an embedding has
                    // no completion.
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
            let mut ctx = Box::new(RequestContext::for_transcription(
                request, audio, headers, model_id, components,
            ));
            ctx.input.tenant_request_meta = tenant_request_meta;
            ctx.input.rate_limit_cell = rate_limit_cell;
            self.run(ctx, Some(ENDPOINT), retry_config)
        };
        match run.await {
            Ok(RunOutcome::Early(response)) => response,
            Ok(RunOutcome::Final(mut dctx, start)) => match dctx.response.final_response.take() {
                Some(FinalResponse::Transcription { text, format }) => {
                    // The engine's counts of the transcript's generation, as
                    // the response stage recorded them.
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

    /// Execute the complete pipeline for a classify request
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
                    // The prompt tokens the engine counted; a classification
                    // has no completion.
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

    /// Execute chat pipeline for responses endpoint
    ///
    /// Used by ALL non-streaming /v1/responses requests, once per iteration
    /// of a tool loop. Same stages as execute_chat(), the tenant rate-limit
    /// reservation included: every iteration is a generation of its own, so
    /// each takes the reservation a chat request takes (reserved at ingress
    /// under a charge id of its own, settled with the engine's counts, closed
    /// unsettled when the iteration fails). Two differences:
    /// 1. Returns the completion with what the chat route answers in headers
    ///    beside it ([`Relayed`]: the parser that read it, in `x-smg-parser`,
    ///    and the session id the request was issued), as a Result for
    ///    tool_loop composition
    /// 2. Disallows streaming (responses endpoint uses different SSE format)
    pub async fn execute_chat_for_responses(
        &self,
        request: Arc<ChatCompletionRequest>,
        headers: Option<http::HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
        tenant_request_meta: Option<TenantRequestMeta>,
    ) -> Result<(ChatCompletionResponse, Relayed), Response> {
        let rate_limit_cell = Arc::new(RateLimitCell::new());
        let run = {
            let mut ctx = Box::new(RequestContext::for_chat(
                request, headers, model_id, components,
            ));
            ctx.input.tenant_request_meta = tenant_request_meta.as_ref().map(iteration_charge);
            ctx.input.rate_limit_cell = Some(rate_limit_cell.clone());
            self.run(ctx, None, None)
        };
        let result = match run.await {
            Ok(RunOutcome::Early(_)) => {
                // Streaming not supported for responses sync mode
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
                    // The engine's counts the response stage recorded, as
                    // `execute_chat` settles them.
                    rate_limit_cell
                        .settle(Self::recorded_settlement(&dctx.response))
                        .await;
                    Ok((response, Self::relayed(&dctx)))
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
            // A failed iteration keeps its reserved debit, as a failed typed
            // request does (`GrpcRouter::execute_reserved`).
            rate_limit_cell.close_unsettled().await;
        }
        result
    }
}

/// A `/generate` response body: a bare object for a single prompt, a list
/// otherwise. `#[serde(untagged)]` makes `One` serialize as its inner
/// object with no wrapper, matching SGLang's shape -- see the doc comment
/// on [`GenerateResponse`].
#[derive(serde::Serialize)]
#[serde(untagged)]
enum GenerateBody {
    One(Box<GenerateResponse>),
    Many(Vec<GenerateResponse>),
}

/// SGLang answers a single prompt with one object and a batch (or `n > 1`)
/// with a list. Mirror that shape here so native clients that never batch
/// (slime, verl) can index `meta_info` directly instead of unwrapping a
/// one-element list.
///
/// `single_prompt` and `n` are read off the request in `execute_generate`
/// (the only caller) before it moves into the dispatch context, which is
/// request-free by construction -- see the module doc.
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
