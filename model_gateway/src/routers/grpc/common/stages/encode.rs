use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use axum::response::Response;
use futures::future::try_join_all;
use llm_multimodal::{ImageDetail, MediaContentPart};
use smg_grand_central::engine::MediaCounts;
#[cfg(test)]
use smg_grpc_client::sglang_managed::proto;
use smg_grpc_client::{
    common_proto,
    sglang_encoder_proto::EncodeRequest,
    sglang_managed::{Limits, PreparedAttempt, PreparedDetail, PreparedMedia},
    sglang_proto,
    tokenspeed_encoder::tokenspeed_encoder_proto as tokenspeed_encoder,
    vllm_proto as vllm, RequestDeadline,
};
#[cfg(test)]
use smg_worker::identity::basic::WorkerType;
use smg_worker::{
    connection::http_client::STALE_POOL_TLS_POLICY,
    health::liveness,
    identity::basic::{
        is_tls_policy_current, ConnectionMode, RuntimeType, Worker, WorkerLoadGuard,
    },
    metrics::writers::Metrics as WorkerMetrics,
    pd::prepared_input,
    worker::EngineDial,
};
use tracing::error;
use uuid::Uuid;

use super::{
    helpers::{bootstrap_rendezvous, mint_room},
    pd_protocol::{DpPlacement, EncodeHandoff},
    PipelineStage,
};
#[cfg(test)]
use crate::routers::grpc::context;
use crate::routers::{
    common::{attempt_ledger::Charges, placement::CountAtSend},
    error,
    grpc::{
        backend_client::{
            backend_client_if_initialized, send_sglang_encode_rpc, send_tokenspeed_encode_frame,
            send_tokenspeed_encode_rpc, BackendClient, EncodeDispatchFailure,
        },
        client::GrpcClient,
        context::{ClientSelection, EncodeOutputs, RequestContext, RequestType, WorkerSelection},
        multimodal::{
            assemble_media_refs, assemble_tokenspeed_for_encode, assembly_error_response,
            check_forwarded_references,
            ec_push::{push_destination, ImageFanout, PushEncodePlan},
            media_plan_chat, media_plan_messages, mm_rdma_exporter, worker_supports_ec_transfer,
            MmRefsError, MultimodalIntermediate,
        },
        proto_wrapper::{
            cleanup_mm_shm_handles, cleanup_tokenspeed_items_encoder_shm,
            collect_tokenspeed_multimodal_inputs_shm_handles, stage_tokenspeed_tensor_rdma,
            EncodeItemBootstrapInfo, TokenSpeedMultimodalData, TokenSpeedMultimodalItem,
        },
        utils::tonic_ext::TonicStatusExt,
        zmq_client::EncodeRendezvous,
    },
};

pub(crate) struct EncodeStage;

impl EncodeStage {
    pub(crate) fn new() -> Self {
        Self
    }
}

#[async_trait]
impl PipelineStage for EncodeStage {
    async fn execute(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        let Some(workers) = ctx.state.workers.as_ref() else {
            return Ok(());
        };
        if workers
            .encode_assignments()
            .is_none_or(|assignments| assignments.is_empty())
        {
            return Ok(());
        }

        // If a prepared-input encoder is selected without the SGLang EPD adapter enabled, refuse
        // explicitly instead of falling through to Rendezvous.
        if workers.encode_handoff() == Some(EncodeHandoff::PreparedInput) {
            if matches!(
                ctx.state.encode_outputs,
                Some(EncodeOutputs::PreparedInput(_))
            ) {
                return Ok(());
            }
            return Err(error::bad_request(
                "sglang_epd_not_enabled",
                "SGLang prepared-input EPD requires --epd-disaggregation with --backend sglang",
            ));
        }

        if workers.encode_handoff() == Some(EncodeHandoff::Push) {
            let plan = plan_push(
                ctx.input.request_type.sampling_n(),
                workers,
                ctx.state.image_anchor,
            )?;
            ctx.state.encode_outputs = Some(EncodeOutputs::Push(plan));
            return Ok(());
        }

        let Some(intermediate) = ctx.state.multimodal_intermediate.as_ref() else {
            return Ok(());
        };

        let plan = build_plan(
            intermediate,
            ctx.state.clients.as_ref(),
            ctx.state.workers.as_ref(),
        )
        .map_err(|e| {
            error!(function = "EncodeStage::execute", error = %e, "Failed to plan EPD encode");
            assembly_error_response(&e)
        })?;

        // No items resolved to encode work: leave `encode_outputs` unset so request building takes
        // the plain prefill path (with pixels).
        if plan.is_empty() {
            return Ok(());
        }

        let (bootstrap_info, dispatch) = plan.into_parts();
        ctx.state.encode_outputs = Some(EncodeOutputs::Rendezvous {
            bootstrap_info,
            dispatch,
        });
        Ok(())
    }

    fn name(&self) -> &'static str {
        "Encode"
    }
}

pub(crate) struct EncodePlan {
    bootstrap_info: Vec<EncodeItemBootstrapInfo>,
    dispatch: EncodeDispatchPlan,
}

pub(crate) struct EncodeDispatchPlan {
    jobs: Vec<PreparedEncodeJob>,
}

pub(crate) struct PreparedEncodeJob {
    item: PreparedEncodeItem,
    target: EncodeTarget,
    worker: Arc<dyn Worker>,
    bootstrap_room: i64,
}

pub(crate) enum EncodeTarget {
    /// A gRPC encode worker, by its URL.
    Grpc,
    /// On the ZMQ lane the rendezvous is the server's own bootstrap address, which the prefill side
    /// pulls the embedding from.
    Zmq { rendezvous: EncodeRendezvous },
}

impl EncodePlan {
    pub(crate) fn is_empty(&self) -> bool {
        self.dispatch.is_empty()
    }

    pub(crate) fn into_parts(self) -> (Vec<EncodeItemBootstrapInfo>, EncodeDispatchPlan) {
        (self.bootstrap_info, self.dispatch)
    }
}

impl EncodeDispatchPlan {
    fn new(jobs: Vec<PreparedEncodeJob>) -> Self {
        Self { jobs }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.jobs.len()
    }

    pub(crate) fn jobs(&self) -> &[PreparedEncodeJob] {
        &self.jobs
    }

    pub(crate) fn into_jobs(self) -> Vec<PreparedEncodeJob> {
        self.jobs
    }
}

impl PreparedEncodeJob {
    pub(crate) fn worker(&self) -> &Arc<dyn Worker> {
        &self.worker
    }

    pub(crate) async fn dispatch(self, count: CountAtSend) -> Result<(), EncodeDispatchFailure> {
        let _load = WorkerLoadGuard::with_key(Arc::clone(&self.worker), None);
        let result = self
            .item
            .dispatch(
                self.worker.as_ref(),
                self.target,
                self.bootstrap_room,
                count,
            )
            .await;
        if let Err(err) = &result {
            err.cool_down_if_disconnected(&self.worker);
        }
        result
    }
}

pub(crate) enum PreparedEncodeItem {
    TokenSpeed {
        item: Option<TokenSpeedMultimodalItem>,
        shm_enabled: bool,
        shm_min_bytes: usize,
        cleanup_on_drop: bool,
    },
}

impl PreparedEncodeItem {
    fn tokenspeed(item: TokenSpeedMultimodalItem, shm_enabled: bool, shm_min_bytes: usize) -> Self {
        Self::TokenSpeed {
            item: Some(item),
            shm_enabled,
            shm_min_bytes,
            cleanup_on_drop: true,
        }
    }

    pub(crate) async fn dispatch(
        mut self,
        worker: &dyn Worker,
        target: EncodeTarget,
        bootstrap_room: i64,
        count: CountAtSend,
    ) -> Result<(), EncodeDispatchFailure> {
        match &mut self {
            Self::TokenSpeed {
                item,
                shm_enabled,
                shm_min_bytes,
                cleanup_on_drop,
            } => {
                let mut item = item
                    .take()
                    .ok_or_else(|| "encode item was already dispatched".to_string())?;
                *cleanup_on_drop = false;
                // Stage with bootstrap_room as the slot key (load-bearing), so into_proto(false)
                // below does not re-stage with a random key.
                if let (EncodeTarget::Grpc, Some(exporter)) = (&target, mm_rdma_exporter()) {
                    item.encoder_input =
                        stage_tokenspeed_tensor_rdma(exporter, bootstrap_room, item.encoder_input);
                }
                let request = tokenspeed_encoder::EncodeRequest {
                    request_id: format!("encode-{}", Uuid::now_v7()),
                    mm_inputs: Some(
                        TokenSpeedMultimodalData {
                            items: vec![item],
                            shm_enabled: *shm_enabled,
                            shm_min_bytes: *shm_min_bytes,
                        }
                        .into_proto(false),
                    ),
                    items: vec![tokenspeed_encoder::EncodeItemAssignment { bootstrap_room }],
                };
                let shm_handles = request
                    .mm_inputs
                    .as_ref()
                    .map(collect_tokenspeed_multimodal_inputs_shm_handles)
                    .unwrap_or_default();
                let _shm_guard = TokenSpeedShmCleanupGuard(shm_handles);
                match target {
                    // Refuse before checkout too, so a revoked worker cannot replace a keyed pool.
                    EncodeTarget::Grpc if !is_tls_policy_current(worker) => {
                        Err(STALE_POOL_TLS_POLICY.to_string().into())
                    }
                    EncodeTarget::Grpc => {
                        let dial = EngineDial::for_worker(worker).map_err(str::to_string)?;
                        WorkerMetrics::record_worker_request(worker);
                        send_tokenspeed_encode_rpc(worker.base_url(), dial, request, count).await
                    }
                    EncodeTarget::Zmq { rendezvous } => {
                        send_tokenspeed_encode_frame(worker, &rendezvous, request, count).await
                    }
                }
            }
        }
    }
}

struct TokenSpeedShmCleanupGuard(Vec<common_proto::ShmHandle>);

impl Drop for TokenSpeedShmCleanupGuard {
    fn drop(&mut self) {
        cleanup_mm_shm_handles(&self.0);
    }
}

impl Drop for PreparedEncodeItem {
    fn drop(&mut self) {
        if let Self::TokenSpeed {
            item: Some(item),
            cleanup_on_drop: true,
            ..
        } = self
        {
            cleanup_tokenspeed_items_encoder_shm(std::slice::from_ref(item), None);
        }
    }
}

fn plan_push(
    sampling_n: u32,
    workers: &WorkerSelection,
    image_anchor: Option<u32>,
) -> Result<PushEncodePlan, Response> {
    if sampling_n != 1 {
        return Err(error::bad_request(
            "ec_multiple_samples",
            "a push encode handoff requires n=1",
        ));
    }
    let WorkerSelection::Disaggregated {
        encode_assignments: Some(assignments),
        prefill,
        ..
    } = workers
    else {
        return Err(error::service_unavailable(
            "ec_encoder_unavailable",
            "No encoder selected for the push handoff",
        ));
    };
    let Some(first) = assignments.first() else {
        return Err(error::internal_error(
            "ec_encoder_assignment",
            "a push handoff takes an encoder",
        ));
    };
    if image_anchor.is_none() && assignments.len() > 1 {
        return Err(error::internal_error(
            "ec_encoder_assignment",
            "a push handoff takes one encoder per prompt",
        ));
    }
    if !worker_supports_ec_transfer(prefill.as_ref()) {
        return Err(error::service_unavailable(
            "ec_consumer_unsupported",
            "Prefill worker does not support EC transfer",
        ));
    }
    Ok(PushEncodePlan {
        encoder: Arc::clone(&first.worker),
        destination: push_destination(prefill.as_ref())?,
        fanout: image_anchor.map(|anchor| ImageFanout {
            anchor,
            assignments: assignments.clone(),
        }),
    })
}

fn build_plan(
    intermediate: &MultimodalIntermediate,
    clients: Option<&ClientSelection>,
    workers: Option<&WorkerSelection>,
) -> Result<EncodePlan> {
    let workers = workers.ok_or_else(|| anyhow!("Worker selection stage not completed"))?;
    // The ZMQ lane carries an encode request's tensors inline, so a request
    // with an encode server on it assembles without /dev/shm.
    let inline = workers.encode_assignments().is_some_and(|assignments| {
        assignments
            .iter()
            .any(|assignment| *assignment.worker.connection_mode() == ConnectionMode::Zmq)
    });
    let items = prepare_items(intermediate, clients, Some(workers), inline)?;
    if items.is_empty() {
        return Ok(EncodePlan {
            bootstrap_info: Vec::new(),
            dispatch: EncodeDispatchPlan::new(Vec::new()),
        });
    }

    let encode_assignments = workers
        .encode_assignments()
        .filter(|assignments| !assignments.is_empty())
        .ok_or_else(|| anyhow!("Encode planning requires EPD worker selection"))?;

    if encode_assignments.len() != items.len() {
        return Err(anyhow!(
            "EPD encode item/assignment count mismatch: {} items, {} assignments",
            items.len(),
            encode_assignments.len()
        ));
    }

    let mut bootstrap_info = Vec::with_capacity(items.len());
    let mut jobs = Vec::with_capacity(items.len());
    for (global_index, (item, assignment)) in items.into_iter().zip(encode_assignments).enumerate()
    {
        if assignment.item_index != global_index {
            return Err(anyhow!(
                "EPD encode assignment order mismatch: expected item {}, got {}",
                global_index,
                assignment.item_index
            ));
        }

        let worker = &assignment.worker;
        // The encoder and prefill use the same room for the embedding. Its
        // residue sends a rank-aware assignment to the selected encoder.
        let bootstrap_room = mint_room(DpPlacement::RoomResidue, worker, i64::MAX);
        let backend = backend_client_if_initialized(worker.as_ref())?;
        let (bootstrap_host, bootstrap_port) = bootstrap_rendezvous(
            worker.bootstrap_host(),
            worker.bootstrap_port(),
            backend
                .as_deref()
                .and_then(BackendClient::declared_bootstrap),
        );
        bootstrap_info.push(EncodeItemBootstrapInfo {
            item_index: global_index as u32,
            bootstrap_host: bootstrap_host.to_string(),
            bootstrap_port: i32::from(bootstrap_port),
            bootstrap_room,
        });
        let target = match worker.connection_mode() {
            ConnectionMode::Zmq => EncodeTarget::Zmq {
                rendezvous: EncodeRendezvous {
                    bootstrap_host: bootstrap_host.to_string(),
                    bootstrap_port: i32::from(bootstrap_port),
                },
            },
            ConnectionMode::Grpc | ConnectionMode::Http => EncodeTarget::Grpc,
        };
        jobs.push(PreparedEncodeJob {
            item,
            target,
            worker: Arc::clone(worker),
            bootstrap_room,
        });
    }

    Ok(EncodePlan {
        bootstrap_info,
        dispatch: EncodeDispatchPlan::new(jobs),
    })
}

fn prepare_items(
    intermediate: &MultimodalIntermediate,
    clients: Option<&ClientSelection>,
    workers: Option<&WorkerSelection>,
    inline: bool,
) -> Result<Vec<PreparedEncodeItem>> {
    let clients = clients.ok_or_else(|| anyhow!("Client acquisition stage not completed"))?;
    match clients {
        ClientSelection::Disaggregated {
            prefill: BackendClient::Grpc(GrpcClient::TokenSpeed(_)),
            ..
        } => prepare_tokenspeed_items(intermediate, workers, inline),
        ClientSelection::Disaggregated {
            prefill: prefill @ BackendClient::Zmq(_),
            ..
        } if prefill.runtime_type() == RuntimeType::TokenSpeed => {
            prepare_tokenspeed_items(intermediate, workers, inline)
        }
        ClientSelection::Disaggregated { prefill, .. } => Err(anyhow!(
            "EPD encode is not implemented for {} backend",
            backend_name(prefill)
        )),
        ClientSelection::Single { .. } => {
            Err(anyhow!("Encode planning requires EPD client selection"))
        }
    }
}

fn prepare_tokenspeed_items(
    intermediate: &MultimodalIntermediate,
    workers: Option<&WorkerSelection>,
    inline: bool,
) -> Result<Vec<PreparedEncodeItem>> {
    let tokenspeed_mm = assemble_tokenspeed_for_encode(intermediate, workers, inline)?;
    let shm_enabled = tokenspeed_mm.shm_enabled;
    let shm_min_bytes = tokenspeed_mm.shm_min_bytes;
    Ok(tokenspeed_mm
        .items
        .into_iter()
        .map(|item| PreparedEncodeItem::tokenspeed(item, shm_enabled, shm_min_bytes))
        .collect())
}

fn backend_name(client: &BackendClient) -> &'static str {
    match client.runtime_type() {
        RuntimeType::Sglang => "SGLang",
        RuntimeType::Vllm => "vLLM",
        RuntimeType::Trtllm => "TRT-LLM",
        RuntimeType::Mlx => "MLX",
        RuntimeType::TokenSpeed => "TokenSpeed",
        // A gRPC/ZMQ worker is always a local runtime; External, Generic and Unspecified never
        // reach here.
        RuntimeType::External | RuntimeType::Generic | RuntimeType::Unspecified => "unknown",
    }
}

/// Grand Central's `tracking::lease::REMEMBERED_FOR` follows this budget: raise the two together.
const PREPARED_INPUT_TIMEOUT: Duration = Duration::from_secs(120);

/// 256 MiB encoder control budget minus 1 MiB protobuf/JSON framing headroom.
const MAX_MEDIA_REF_BYTES: usize = 255 * 1024 * 1024;

#[derive(Debug)]
pub(crate) enum PreparedInputError {
    MediaRefs(MmRefsError),
    Capability(tonic::Status),
}

impl PreparedInputError {
    pub(crate) fn into_response(self) -> Response {
        match self {
            Self::MediaRefs(err) => err.into_response(),
            Self::Capability(status) => {
                status.to_http_error("sglang_epd_capability", status.message().to_owned())
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct PreparedInputPlan {
    refs: vllm::MediaRefs,
    details: Vec<Option<ImageDetail>>,
    digests: Vec<Vec<u8>>,
    deadline: Instant,
    pub(crate) request_deadline: Option<RequestDeadline>,
}

pub(crate) fn plan_prepared_input(
    ctx: &RequestContext,
) -> Result<Option<PreparedInputPlan>, PreparedInputError> {
    let (plan, unsupported_flags, names_adapter) = match &ctx.input.request_type {
        RequestType::Chat(body) => (
            media_plan_chat(&body.messages, &body.other),
            body.session_params.is_some() || body.return_hidden_states,
            body.lora_path
                .as_deref()
                .is_some_and(|name| !name.trim().is_empty()),
        ),
        RequestType::Messages(body) => (media_plan_messages(&body.messages), false, false),
        _ => return Ok(None),
    };
    if plan.is_empty() {
        return Ok(None);
    }
    let mut details = Vec::with_capacity(plan.parts().len());
    for part in plan.parts() {
        match part {
            MediaContentPart::ImageUrl { detail, .. }
            | MediaContentPart::ImageBase64 { detail, .. }
            | MediaContentPart::VideoUrl { detail, .. } => details.push(*detail),
            MediaContentPart::AudioUrl { .. }
            | MediaContentPart::AudioBase64 { .. }
            | MediaContentPart::AudioData { .. } => {
                return Err(PreparedInputError::Capability(
                    tonic::Status::invalid_argument("backend sglang does not support audio inputs"),
                ))
            }
            _ => details.push(None),
        }
    }
    let max_items = Limits::default().images;
    if unsupported_flags || details.len() > max_items {
        return Err(PreparedInputError::Capability(tonic::Status::invalid_argument(format!(
            "prepared-input requires at most {max_items} media items without session params or hidden states"
        ))));
    }
    // The engine refuses a LoRA adapter on a prepared request at the generate call, behind the
    // encode; refuse here before an encoder works.
    if names_adapter {
        return Err(PreparedInputError::Capability(
            tonic::Status::invalid_argument("prepared-input does not support a LoRA adapter"),
        ));
    }
    check_forwarded_references(&plan).map_err(PreparedInputError::MediaRefs)?;
    let refs = assemble_media_refs(&plan).map_err(PreparedInputError::MediaRefs)?;
    // The prepared-input wire carries only a reference's URL and detail, so a request with sizing
    // hints is refused, never served unsized.
    if refs.items.iter().any(vllm::MediaRef::has_sizing_hints) {
        return Err(PreparedInputError::MediaRefs(MmRefsError::HintUnsupported));
    }
    let mut total_bytes: usize = 0;
    for item in &refs.items {
        total_bytes = total_bytes.saturating_add(item.url.len());
    }
    if total_bytes > MAX_MEDIA_REF_BYTES {
        return Err(PreparedInputError::Capability(
            tonic::Status::invalid_argument(
                "managed media references exceed the 255 MiB control payload limit",
            ),
        ));
    }
    let digests: Vec<Vec<u8>> = refs
        .items
        .iter()
        .zip(&details)
        .map(|(item, detail)| item_digest(item, *detail))
        .collect();
    Ok(Some(PreparedInputPlan {
        refs,
        details,
        digests,
        deadline: Instant::now() + PREPARED_INPUT_TIMEOUT,
        request_deadline: None,
    }))
}

fn to_prepared_detail(detail: ImageDetail) -> PreparedDetail {
    match detail {
        ImageDetail::Low => PreparedDetail::Low,
        ImageDetail::High => PreparedDetail::High,
        ImageDetail::Auto => PreparedDetail::Auto,
    }
}

/// Computes a 32-byte BLAKE3 routing digest for a prepared media item and its detail tier.
fn item_digest(item: &vllm::MediaRef, detail: Option<ImageDetail>) -> Vec<u8> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&item.modality.to_le_bytes());
    hasher.update(&(item.url.len() as u64).to_le_bytes());
    hasher.update(item.url.as_bytes());
    hasher.update(&[match detail {
        None | Some(ImageDetail::Auto) => 0,
        Some(ImageDetail::Low) => 1,
        Some(ImageDetail::High) => 2,
    }]);
    hasher.finalize().as_bytes().to_vec()
}

impl PreparedInputPlan {
    /// Clamp the wire budget and retain the source of the winning deadline.
    pub(super) fn limit_deadline(&mut self, limit: RequestDeadline) {
        let at = limit.at().into_std();
        if at <= self.deadline {
            self.deadline = at;
            self.request_deadline = Some(limit);
        }
    }

    pub(crate) fn hashes(&self) -> &[Vec<u8>] {
        &self.digests
    }

    /// Restate the same media demand when replacing a refused encoder.
    pub(crate) fn media_counts(&self) -> MediaCounts {
        let mut counts = MediaCounts::NONE;
        for item in &self.refs.items {
            if item.modality == common_proto::Modality::Video as i32 {
                counts.video = counts.video.saturating_add(1);
            } else {
                counts.images = counts.images.saturating_add(1);
            }
        }
        counts
    }

    pub(crate) fn remaining(&self) -> Result<Duration, tonic::Status> {
        let left = self.deadline.checked_duration_since(Instant::now());
        left.filter(|d| d.as_millis() > 0)
            .ok_or_else(|| match self.request_deadline {
                Some(limit) => limit.status(),
                None => tonic::Status::deadline_exceeded("prepared request expired"),
            })
    }

    pub(crate) fn active_encoders<'a>(&self, w: &'a WorkerSelection) -> Vec<&'a Arc<dyn Worker>> {
        let mut seen = HashSet::new();
        let it = w.encode_assignments().unwrap_or_default().iter();
        let mut out: Vec<_> = it
            .map(|a| &a.worker)
            .filter(|w| seen.insert(w.url()))
            .collect();
        let m = self.media_counts();
        let (i, v) = (usize::from(m.images), usize::from(m.video));
        out.truncate(i.max(v) + usize::from(v == 1 && i > 0 && i < out.len()));
        out
    }

    pub(crate) fn job(
        self,
        generation: &mut sglang_proto::GenerateRequest,
        workers: &WorkerSelection,
    ) -> Result<PreparedInputJob, tonic::Status> {
        let prefill = workers
            .prefill_worker()
            .ok_or_else(|| tonic::Status::internal("missing P"))?;
        let decode = workers
            .decode_worker()
            .ok_or_else(|| tonic::Status::internal("missing D"))?;
        let assignments = workers
            .encode_assignments()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| tonic::Status::unavailable("missing E"))?;
        let p = prefill
            .prepared_input()
            .ok_or_else(|| tonic::Status::unavailable("missing P capability"))?;
        let d = decode
            .prepared_input()
            .ok_or_else(|| tonic::Status::unavailable("missing D capability"))?;
        let mut seen_urls = HashSet::with_capacity(assignments.len());
        let mut encoders: Vec<Arc<dyn Worker>> = Vec::with_capacity(assignments.len());
        let mut encoder_receive_endpoints = Vec::with_capacity(assignments.len());
        for assignment in assignments {
            if !seen_urls.insert(assignment.worker.url()) {
                continue;
            }
            let e = assignment
                .worker
                .prepared_input()
                .ok_or_else(|| tonic::Status::unavailable("missing E capability"))?;
            if !prepared_input::pipeline_fits(
                assignment.worker.as_ref(),
                prefill.as_ref(),
                decode.as_ref(),
            ) {
                return Err(tonic::Status::failed_precondition(
                    "selected prepared-input contracts differ",
                ));
            }
            encoder_receive_endpoints.push(e.receive_endpoint.clone());
            encoders.push(Arc::clone(&assignment.worker));
        }
        let remaining = self.remaining()?;
        let attempt = Uuid::now_v7().to_string();
        let rendezvous = generation
            .disaggregated_params
            .clone()
            .ok_or_else(|| tonic::Status::internal("missing shared PD rendezvous"))?;
        let bootstrap_room = rendezvous.bootstrap_room;
        let prefill_rid = format!("{attempt}-p");
        let decode_rid = format!("{attempt}-d");
        if self.refs.items.is_empty() {
            return Err(tonic::Status::invalid_argument(
                "prepared input has no media items",
            ));
        }
        let media = self
            .refs
            .items
            .into_iter()
            .zip(self.details)
            .map(|(item, detail)| {
                if item.modality == common_proto::Modality::Video as i32 {
                    PreparedMedia::Video {
                        url: item.url,
                        detail: detail.map(to_prepared_detail),
                    }
                } else {
                    PreparedMedia::Image {
                        url: item.url,
                        detail: detail.map(to_prepared_detail),
                    }
                }
            });
        let layout_contract = if p.supports_layout(prepared_input::LAYOUT_COMPACT)
            && d.supports_layout(prepared_input::LAYOUT_COMPACT)
        {
            prepared_input::LAYOUT_COMPACT
        } else {
            prepared_input::LAYOUT
        };
        let parts: Vec<PreparedInputPart> = PreparedAttempt {
            prefill_rid: &prefill_rid,
            decode_rid: &decode_rid,
            timeout: remaining,
            rendezvous,
            model_revision: p.model_revision.clone(),
            processor_contract: p.processor_contract.clone(),
            prefill_host: &p.bootstrap_host,
            encoder_receive_endpoints,
        }
        .lay_on_with_layout(generation, media, layout_contract)
        .into_iter()
        .map(|part| {
            // The wire module names the encoder of a part by its place in the list it got.
            let worker = Arc::clone(&encoders[part.encoder]);
            PreparedInputPart {
                request: part.request,
                // Hold a load guard per dispatched part so bounded-load encoder policies
                // observe exact in-flight encode concurrency on every selected encoder.
                _load_guard: WorkerLoadGuard::with_key(Arc::clone(&worker), None),
                worker,
            }
        })
        .collect();
        tracing::debug!(
            logical_request_id = %generation.request_id,
            prefill_rid = %prefill_rid,
            decode_rid = %decode_rid,
            num_parts = parts.len(),
            num_encoders = parts
                .iter()
                .map(|part| part.worker.url())
                .collect::<HashSet<_>>()
                .len(),
            bootstrap_room,
            "Prepared EPD plan request mapping"
        );
        Ok(PreparedInputJob {
            parts,
            timeout: remaining,
            deadline: tokio::time::Instant::from_std(self.deadline),
        })
    }
}

pub(crate) struct PreparedInputPart {
    worker: Arc<dyn Worker>,
    request: EncodeRequest,
    _load_guard: WorkerLoadGuard,
}

impl PreparedInputPart {
    async fn dispatch(
        self,
        timeout: Duration,
        count: CountAtSend,
        charges: &Charges,
    ) -> Result<(), EncodeDispatchFailure> {
        let result =
            send_sglang_encode_rpc(self.worker.as_ref(), self.request, timeout, count, charges)
                .await;
        if let Err(err) = &result {
            err.cool_down_if_disconnected(&self.worker);
        } else {
            liveness::on_sibling_contact(&self.worker);
        }
        result.map_err(|failure| failure.on_encoder(self.worker.as_ref()))
    }
}

/// Dropping the dispatch future cancels all in-flight RPCs and releases every encoder's load guard.
pub(crate) struct PreparedInputJob {
    parts: Vec<PreparedInputPart>,
    timeout: Duration,
    deadline: tokio::time::Instant,
}

impl PreparedInputJob {
    pub(crate) fn deadline(&self) -> tokio::time::Instant {
        self.deadline
    }

    /// Distinct encode workers that actually received parts in this prepared job.
    pub(crate) fn encoders(&self) -> Arc<[Arc<dyn Worker>]> {
        let mut encoders: Vec<Arc<dyn Worker>> = Vec::new();
        for part in &self.parts {
            if !encoders.iter().any(|seen| Arc::ptr_eq(seen, &part.worker)) {
                encoders.push(Arc::clone(&part.worker));
            }
        }
        encoders.into()
    }

    /// Dispatch every prepared encode part concurrently, sharing `charges` so one request charges
    /// each encode worker at most one circuit-breaker failure.
    pub(crate) async fn dispatch(
        mut self,
        count: CountAtSend,
        charges: Charges,
    ) -> Result<(), EncodeDispatchFailure> {
        let timeout = self.timeout;
        if self.parts.len() == 1 {
            if let Some(part) = self.parts.pop() {
                return part.dispatch(timeout, count, &charges).await;
            }
        }
        let counts = count.legs(self.parts.len());
        let sends = self.parts.into_iter().zip(counts);
        try_join_all(sends.map(|(part, count)| part.dispatch(timeout, count, &charges)))
            .await
            .map(|_| ())
    }
}

#[cfg(test)]
pub(crate) fn test_capability(role: WorkerType, tp_size: u32) -> proto::Capabilities {
    use smg_grpc_client::sglang_managed::{LAYOUT, VERSION};
    proto::Capabilities {
        version: VERSION,
        role: match role {
            WorkerType::Encode => "encoder",
            WorkerType::Prefill => "prefill",
            WorkerType::Decode => "decode",
            WorkerType::Regular => panic!("expected an EPD role"),
        }
        .into(),
        model_revision: "weights".into(),
        processor_contract: "qwen3-vl".into(),
        layout_contract: LAYOUT.into(),
        embedding_dtype: "bfloat16".into(),
        kv_backend: "mooncake".into(),
        embedding_backend: "mooncake".into(),
        topology_contract: format!("single-host-tp{tp_size}"),
        tp_size,
        ..Default::default()
    }
}

#[cfg(test)]
pub(crate) fn test_components() -> Arc<context::SharedComponents> {
    use llm_tokenizer::TokenizerRegistry;

    use crate::routers::{
        common::snapshot::WorkerRegistry,
        grpc::{
            context::SharedComponents, regular::symphony::template::Templates,
            utils::ParserResolver,
        },
    };
    let tokenizers = Arc::new(TokenizerRegistry::new());
    Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizers))),
        tokenizer_registry: tokenizers,
        worker_registry: Arc::new(WorkerRegistry::new()),
        parser_resolver: ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    })
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/encode/tests.rs"]
pub(crate) mod tests;
