use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{http::HeaderMap, response::Response};
use smg_grpc_client::vllm_proto as vllm;
use smg_worker::{
    health::liveness, identity::basic::Worker, metrics::writers::Metrics as WorkerMetrics,
};
use tracing::{debug, error, warn};

use crate::{
    observability::metrics::{metrics_labels, Metrics},
    routers::{
        common::{
            attempt_ledger::{AttemptLedger, Charges},
            kv_transfer::{
                connector_mode_for_worker, is_moriio_worker, mooncake_decode_params,
                mooncake_prefill_params, KvConnectorMode, NIXL_PREFILL_KV_PARAMS,
            },
            pd_failure::{deregistered_decode_response, PdSide, SidePhase},
            placement::{self, CountAtSend, Placed},
            prefill_load::PrefillLoadGuard,
            retry::mark_non_retryable,
            snapshot::WorkerRegistry,
        },
        error,
        grpc::{
            backend_client::BackendClient,
            common::stages::{
                request_execution::{
                    decode_silence_response, dispatch_prefill_within,
                    first_prefill_response_within, is_prefill_silence, owe_decode_end,
                    pd_start_failure_response, prefill_silence_response, retire_pd_side,
                    tell_prefill_failure, void_round, PdSides, PrefillBound, PrefillWait,
                    Retirement, SideDispatch, StreamResult,
                },
                MovedDecode, RequestAgain, WorkerSelectionStage,
            },
            context::{
                ClientSelection, ExecutionResult, LoadGuards, PdTiming, RoutingSnapshot,
                WireConstraint, WorkerSelection,
            },
            multimodal::worker_language_model_only,
            proto_wrapper::{
                FirstItem, PrefillCachedTokens, PrefillTicket, ProtoGenerateRequest,
                ProtoInputLogProbs, ProtoResponseVariant, ProtoStream,
            },
            utils::{
                account_pd_side_failure, mark_error_reason,
                stream_failure::{cool_down_stream, UpstreamClass},
                tonic_ext::{
                    is_receive_bound_refusal, is_the_engines_own_report, LogStatus, TonicStatusExt,
                },
            },
        },
    },
};

/// Tells a decode side's silence verdict from an engine's own `DEADLINE_EXCEEDED`.
const DECODE_SIDE_SILENCE_MESSAGE: &str = "decode side produced nothing within";
const STEPPING_CAP_KEY: &str = "x-smg-decode-stepping-cap";

/// Only when decode pulls its prompt KV from prefill: with n>1 decode recomputes the prompt and
/// needs the references, even where legacy Mooncake injects host and port.
fn apply_prefill_media_identity(
    decode_request: &mut ProtoGenerateRequest,
    handed_off: bool,
    relay_kv_params: bool,
    solicited: bool,
    identity: Option<vllm::MediaIdentity>,
) {
    if !handed_off || !relay_kv_params || !decode_request.has_vllm_media_refs() {
        return;
    }
    let applied = match identity {
        Some(identity) => decode_request.apply_media_identity(identity),
        None if solicited => {
            warn!(
                request_id = %decode_request.request_id(),
                "prefill worker returned no media identity; decode side will reprocess media"
            );
            return;
        }
        None => return,
    };
    if !applied {
        warn!(
            request_id = %decode_request.request_id(),
            "prefill worker's media identity is unusable; decode side will reprocess media"
        );
    }
}

/// Per-item content hashes key the decode prefix cache, so two requests' media never share a block.
fn identity_serves_a_stripped_side(identity: &vllm::MediaIdentity) -> bool {
    let mut batches = identity
        .mm_inputs
        .iter()
        .chain(&identity.extra_mm_inputs)
        .peekable();
    !identity.prompt_token_ids.is_empty()
        && batches.peek().is_some()
        && batches.all(|batch| !batch.mm_hashes.is_empty())
}

fn apply_refs_media_identity(
    decode_request: &mut ProtoGenerateRequest,
    prefill_media_identity: Option<vllm::MediaIdentity>,
) -> Result<(), Response> {
    let applied = prefill_media_identity.is_some_and(|identity| {
        identity_serves_a_stripped_side(&identity) && decode_request.apply_media_identity(identity)
    });
    if !applied {
        error!(
            request_id = %decode_request.request_id(),
            "prefill worker returned no media identity a language-model-only decode \
             worker can be served with"
        );
        let mut response = error::bad_gateway(
            "pd_decode_missing_media_identity",
            "the prefill worker returned no usable media identity for this request (the \
             expanded prompt ids, and content hashes on every batch), which a decode worker \
             running with --language-model-only needs in place of the media references: \
             the prefill servicer is older than this pairing, or could not describe the \
             request's media"
                .to_string(),
        );
        mark_non_retryable(&mut response);
        return Err(response);
    }
    decode_request.strip_mm_to_hashes();
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct DecodeBound {
    dispatched: Instant,
    deadline: Instant,
    bound: Duration,
    capped: bool,
}

impl DecodeBound {
    fn at(prefills: &Arc<dyn Worker>, prompt_tokens: u64, dispatched: Instant) -> Option<Self> {
        let bound = liveness::decode_side_bound(prefills, prompt_tokens)?;
        // A bound past the clock's range never expires: the side stays unbounded.
        let deadline = dispatched.checked_add(bound)?;
        Some(Self {
            dispatched,
            deadline,
            bound,
            capped: false,
        })
    }

    fn next(&mut self, v: &mut Duration, w: &Arc<dyn Worker>, id: &str) -> Option<Instant> {
        use liveness::DecodeSideReprieve as Rep;
        let now = tokio::time::Instant::now().into_std();
        let cap = liveness::decode_side_reprieve_cap(self.bound)
            .and_then(|c| self.dispatched.checked_add(c));
        self.deadline = cap
            .is_none_or(|c| now < c)
            .then(|| void_round(self.deadline, self.bound, v, w, id))
            .flatten()
            .map(|d| cap.map_or(d, |c| d.min(c)))
            .or_else(|| {
                let waited = now.saturating_duration_since(self.dispatched);
                let rep = liveness::decode_side_reprieve(w, self.bound, waited);
                self.capped |= rep == Rep::Capped;
                match rep {
                    Rep::WithinBound(m) => now.checked_add(m),
                    Rep::Capped | Rep::Silent => None,
                }
            })?;
        Some(self.deadline)
    }
}

/// `handed_off` alone is not enough: legacy Mooncake hands off a fan-out in name only.
fn worker_prefilling_before_decode(
    workers: &WorkerSelection,
    handed_off: bool,
    relay_kv_params: bool,
) -> Option<&Arc<dyn Worker>> {
    if handed_off && relay_kv_params {
        workers.prefill_worker()
    } else {
        workers.decode_worker()
    }
}

fn decode_side_silent(
    worker: &Arc<dyn Worker>,
    connection: &'static str,
    request_id: &str,
    prompt_tokens: u64,
    bound: DecodeBound,
    phase: &'static str,
) -> tonic::Status {
    let (dispatched, bound, capped) = (bound.dispatched, bound.bound, bound.capped);
    let now = tokio::time::Instant::now().into_std();
    let waited = now.saturating_duration_since(dispatched);
    warn!(
        request_id = %request_id,
        worker = worker.redacted_url(),
        worker_type = metrics_labels::WORKER_DECODE,
        phase,
        prompt_tokens,
        capped,
        bound_ms = u64::try_from(bound.as_millis()).unwrap_or(u64::MAX),
        waited_ms = u64::try_from(waited.as_millis()).unwrap_or(u64::MAX),
        "PD decode side produced nothing within its first-token bound after the prefill side had answered (the handoff did not complete, or the decode engine never scheduled it); giving up on it"
    );
    Metrics::record_worker_error(
        metrics_labels::WORKER_DECODE,
        connection,
        metrics_labels::ERROR_TIMEOUT,
    );
    let mut s = tonic::Status::deadline_exceeded(format!(
        "{DECODE_SIDE_SILENCE_MESSAGE} {waited:.1?} of its dispatch ({phase}, bound {bound:.1?})"
    ));
    if capped {
        s.metadata_mut().insert(STEPPING_CAP_KEY, 1u32.into());
    }
    s
}

fn is_decode_side_silence(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::DeadlineExceeded
        && status.message().starts_with(DECODE_SIDE_SILENCE_MESSAGE)
}

fn strip_stepping_cap(mut result: StreamResult) -> StreamResult {
    if let Err(s) = &mut result {
        s.metadata_mut().remove(STEPPING_CAP_KEY);
    }
    result
}

async fn dispatch_decode_within(
    bound: Option<&mut DecodeBound>,
    mut dispatch: SideDispatch,
    worker: Option<Arc<dyn Worker>>,
    connection: &'static str,
    request_id: String,
    prompt_tokens: u64,
    charges: Charges,
) -> StreamResult {
    let (Some(bound), Some(worker)) = (bound, worker) else {
        return strip_stepping_cap(dispatch.await);
    };
    let mut deadline = bound.deadline;
    let mut voided = Duration::ZERO;
    loop {
        if let Ok(result) = tokio::time::timeout_at(deadline.into(), &mut dispatch).await {
            return strip_stepping_cap(result);
        }
        let Some(later) = bound.next(&mut voided, &worker, &request_id) else {
            break;
        };
        deadline = later;
    }
    retire_pd_side(
        PdSide::Decode,
        connection,
        Arc::clone(&worker),
        dispatch,
        bound
            .capped
            .then_some(charges)
            .map_or(Retirement::HandoffSilent, |c| {
                Retirement::HandoffCapped(c, request_id.clone())
            }),
    );
    Err(decode_side_silent(
        &worker,
        connection,
        &request_id,
        prompt_tokens,
        *bound,
        "dispatch",
    ))
}

async fn first_decode_response_within(
    stream: &mut ProtoStream,
    bound: Option<&mut DecodeBound>,
    worker: Option<&Arc<dyn Worker>>,
    connection: &'static str,
    request_id: &str,
    prompt_tokens: u64,
    charges: Charges,
) -> Result<FirstItem, tonic::Status> {
    let (Some(bound), Some(worker)) = (bound, worker) else {
        return Ok(FirstItem::Response);
    };
    let mut deadline = bound.deadline;
    let mut voided = Duration::ZERO;
    loop {
        if let Ok(first) = stream.first_response_within(deadline).await {
            return Ok(first);
        }
        let Some(later) = bound.next(&mut voided, worker, request_id) else {
            break;
        };
        deadline = later;
    }
    if bound.capped {
        let stream = Box::pin(std::future::ready(Ok(stream.take_untracked())));
        let ret = Retirement::HandoffCapped(charges, request_id.to_owned());
        retire_pd_side(PdSide::Decode, connection, Arc::clone(worker), stream, ret);
    }
    Err(decode_side_silent(
        worker,
        connection,
        request_id,
        prompt_tokens,
        *bound,
        "first_response",
    ))
}

fn sequential_decode_failure(
    e: &tonic::Status,
    workers: &WorkerSelection,
    ledger: &AttemptLedger,
    connection: &'static str,
) -> Response {
    if is_decode_side_silence(e) && e.metadata().contains_key(STEPPING_CAP_KEY) {
        return sequential_decode_answer(e, workers, connection);
    }
    if let Some(status) = e.breaker_status() {
        workers.record_outcome_decode(ledger, status);
    }
    let mut response = sequential_decode_answer(e, workers, connection);
    owe_decode_end(&mut response, workers, || e.end_status());
    response
}

fn sequential_decode_answer(
    e: &tonic::Status,
    workers: &WorkerSelection,
    connection: &'static str,
) -> Response {
    if is_decode_side_silence(e) {
        if let Some(decode) = workers.decode_worker() {
            return decode_silence_response(e, decode);
        }
    }
    UpstreamClass::account_dispatch_failure(metrics_labels::WORKER_DECODE, connection, e);
    account_pd_side_failure(metrics_labels::WORKER_DECODE, e);
    pd_start_failure_response(
        PdSide::Decode,
        workers.decode_worker(),
        e,
        "execute_sequential_pd",
    )
}

fn sequential_prefill_failure(
    e: &tonic::Status,
    workers: &WorkerSelection,
    ledger: &AttemptLedger,
    connection: &'static str,
) -> Response {
    if let Some(status) = e.breaker_status() {
        workers.record_outcome_prefill(ledger, status);
    }
    if is_prefill_silence(e) {
        if let Some(prefill) = workers.prefill_worker() {
            return prefill_silence_response(e, prefill);
        }
    }
    UpstreamClass::account_dispatch_failure(metrics_labels::WORKER_PREFILL, connection, e);
    account_pd_side_failure(metrics_labels::WORKER_PREFILL, e);
    pd_start_failure_response(
        PdSide::Prefill,
        workers.prefill_worker(),
        e,
        "execute_sequential_pd",
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SequentialPdDecodeForm {
    Full,
    IdentityOnly,
    TextPlusHashes,
    RefsThenIdentity,
}

#[inline(always)]
fn sequential_pd_decode_form(
    request: &ProtoGenerateRequest,
    decode_language_model_only: bool,
    relay_kv_params: bool,
    identity_solicited: impl FnOnce() -> bool,
    language_model_reads_grids: bool,
) -> Result<SequentialPdDecodeForm, Response> {
    if !decode_language_model_only {
        return Ok(if relay_kv_params {
            SequentialPdDecodeForm::IdentityOnly
        } else {
            SequentialPdDecodeForm::Full
        });
    }
    if language_model_reads_grids && request.has_vllm_mrope_grids() {
        // Grid-dependent models derive decode-side positions from the grid tensors: a
        // language-model-only decode worker rejects them, and stripping them would mis-rotate every
        // token.
        let mut response = error::bad_request(
            "pd_decode_language_model_only_mrope",
            "no decode worker with a vision encoder is paired for this model, and its \
             decode side needs the M-RoPE grid tensors a decode worker running with \
             --language-model-only cannot take; add a decode worker with the vision \
             encoder enabled for this model"
                .to_string(),
        );
        mark_non_retryable(&mut response);
        return Err(response);
    }
    if request.has_vllm_media_refs() {
        let unserved = if !relay_kv_params {
            Some("the request asks for more than one sample")
        } else if language_model_reads_grids {
            Some("the model is not known to leave the grid tensors unread by its language model")
        } else if !identity_solicited() {
            Some(
                "the pair's KV connector does not return the prefill's media identity \
                 (NIXL does, and Mooncake with a discovered engine id)",
            )
        } else {
            None
        };
        let Some(unserved) = unserved else {
            return Ok(SequentialPdDecodeForm::RefsThenIdentity);
        };
        let mut response = error::bad_request(
            "pd_decode_language_model_only_media_refs",
            format!(
                "no decode worker with a vision encoder is paired for this model, and a \
                 decode worker running with --language-model-only cannot expand media \
                 references. Such a worker takes the prefill's media identity in their \
                 place, but not here: {unserved}. Add a decode worker with the vision \
                 encoder, or use router-side multimodal processing \
                 (--mm-processing=router) for this pool."
            ),
        );
        mark_non_retryable(&mut response);
        return Err(response);
    }
    if !relay_kv_params && request.has_mm_inputs() {
        let mut response = error::bad_request(
            "pd_decode_language_model_only_n_samples",
            "no decode worker with a vision encoder is paired for this model, and n>1 \
             parallel sampling of a multimodal prompt recomputes it on the decode \
             side, which a decode worker running with --language-model-only cannot \
             do; add a decode worker with the vision encoder enabled"
                .to_string(),
        );
        mark_non_retryable(&mut response);
        return Err(response);
    }
    Ok(SequentialPdDecodeForm::TextPlusHashes)
}

fn solicits_identity(mode: &KvConnectorMode, relay_kv_params: bool) -> bool {
    relay_kv_params
        && matches!(
            mode,
            KvConnectorMode::Nixl
                | KvConnectorMode::Mooncake {
                    engine_id: Some(_),
                    ..
                }
        )
}

fn moriio_unsupported() -> Response {
    error::not_implemented(
        "moriio_grpc_pd_unsupported",
        "MoRIIOConnector PD is supported by the HTTP PD router only",
    )
}

pub(crate) struct SequentialPlan {
    mode: KvConnectorMode,
    /// The KV handoff is single-consumer: with n>1 each fan-out child on decode would pull, and the
    /// first completion frees the prefill blocks under its siblings (NIXL and Mooncake alike).
    relay_kv_params: bool,
    /// Mooncake is push-based: the engine returns nothing, so the router mints
    /// the transfer correlation id and synthesizes decode params from metadata
    mooncake_transfer_id: Option<String>,
    decode_form: SequentialPdDecodeForm,
    /// A stripped multimodal side has no local-recompute fallback: its image KV exists only on the
    /// prefill worker. Text requests strip to a no-op and keep it: only mm requests check handoff.
    stripped_mm_decode: bool,
    streaming: bool,
}

impl SequentialPlan {
    /// [`Self::refuses`] makes the same refusals without the plan: a refusal added here is added
    /// there.
    pub(crate) fn decide(
        proto_request: &ProtoGenerateRequest,
        workers: &WorkerSelection,
        language_model_reads_grids: bool,
    ) -> Result<Self, Response> {
        let mode = match workers.decode_worker() {
            Some(decode) if is_moriio_worker(decode.as_ref()) => KvConnectorMode::MoriIo,
            _ => workers
                .prefill_worker()
                .map(|w| connector_mode_for_worker(w.as_ref()))
                .unwrap_or(KvConnectorMode::Passthrough),
        };

        match &mode {
            KvConnectorMode::Mooncake {
                host,
                port,
                engine_id,
            } => debug!(
                bootstrap_host = %host,
                bootstrap_port = port,
                engine_id_known = engine_id.is_some(),
                "vLLM PD (Mooncake): will inject kv_transfer_params into decode request"
            ),
            KvConnectorMode::Nixl => debug!(
                "vLLM PD (NIXL): will tag prefill with do_remote_decode and relay returned kv_transfer_params to decode"
            ),
            // Relaying nothing would let the decode engine compute over KV that never arrives.
            KvConnectorMode::MoriIo => return Err(moriio_unsupported()),
            KvConnectorMode::Store => debug!(
                "vLLM PD (KV store): the prefill writes its blocks to the shared store and the \
                 decode reads them back by prefix hash; no connector params on either side"
            ),
            KvConnectorMode::Passthrough => {
                static WARN_ONCE: std::sync::Once = std::sync::Once::new();
                WARN_ONCE.call_once(|| {
                    tracing::warn!(
                        "vLLM PD: no kv_connector detected on prefill worker; KV transfer params \
                         will only be relayed if the engine returns them"
                    );
                });
            }
        }

        let relay_kv_params = proto_request.sampling_n() <= 1;

        let mooncake_transfer_id = match &mode {
            KvConnectorMode::Mooncake {
                engine_id: Some(_), ..
            } if relay_kv_params => Some(format!("xfer-{}", uuid::Uuid::now_v7())),
            _ => None,
        };

        // A `--language-model-only` decode worker has no vision encoder and an encoder-cache budget
        // of 0, so even the identity payload fails to schedule there.
        let decode_language_model_only = proto_request.is_vllm()
            && workers
                .decode_worker()
                .is_some_and(|worker| worker_language_model_only(worker.as_ref()));
        let decode_form = sequential_pd_decode_form(
            proto_request,
            decode_language_model_only,
            relay_kv_params,
            || solicits_identity(&mode, relay_kv_params),
            language_model_reads_grids,
        )?;
        let stripped_mm_decode = match decode_form {
            SequentialPdDecodeForm::TextPlusHashes => proto_request.has_mm_inputs(),
            SequentialPdDecodeForm::RefsThenIdentity => proto_request.has_vllm_media_refs(),
            SequentialPdDecodeForm::Full | SequentialPdDecodeForm::IdentityOnly => false,
        };
        Ok(Self {
            mode,
            relay_kv_params,
            mooncake_transfer_id,
            decode_form,
            stripped_mm_decode,
            streaming: proto_request.stream(),
        })
    }

    pub(crate) fn refuses(
        proto_request: &ProtoGenerateRequest,
        workers: &WorkerSelection,
        language_model_reads_grids: bool,
    ) -> Result<(), Response> {
        let moriio = [workers.decode_worker(), workers.prefill_worker()]
            .into_iter()
            .flatten()
            .any(|worker| is_moriio_worker(worker.as_ref()));
        if moriio {
            return Err(moriio_unsupported());
        }
        let relay_kv_params = proto_request.sampling_n() <= 1;
        let decode_language_model_only = proto_request.is_vllm()
            && workers
                .decode_worker()
                .is_some_and(|worker| worker_language_model_only(worker.as_ref()));
        sequential_pd_decode_form(
            proto_request,
            decode_language_model_only,
            relay_kv_params,
            || {
                workers.prefill_worker().is_some_and(|prefill| {
                    solicits_identity(
                        &connector_mode_for_worker(prefill.as_ref()),
                        relay_kv_params,
                    )
                })
            },
            language_model_reads_grids,
        )
        .map(drop)
    }

    fn identity_solicited(&self) -> bool {
        solicits_identity(&self.mode, self.relay_kv_params)
    }

    fn requests(
        &self,
        mut proto_request: ProtoGenerateRequest,
        workers: &WorkerSelection,
    ) -> (ProtoGenerateRequest, ProtoGenerateRequest) {
        // Prefill reads and unlinks any /dev/shm segments, so a reused ShmHandle is unreadable; the
        // same request_id on both sides is load-bearing for NIXL P/D on vLLM < 0.13.
        let mut decode_request = match self.decode_form {
            SequentialPdDecodeForm::Full => proto_request.clone(),
            SequentialPdDecodeForm::TextPlusHashes => proto_request.clone_without_mm(),
            SequentialPdDecodeForm::RefsThenIdentity => {
                proto_request.clone_without_mm_pixels_or_media_refs()
            }
            // The references stay as the fallback when the prefill side returns no identity.
            SequentialPdDecodeForm::IdentityOnly => proto_request.clone_without_mm_pixels(),
        };
        if let ProtoGenerateRequest::Vllm(request) = &mut decode_request {
            request.ec_transfer_params_json = None;
        }
        let mut prefill_request = proto_request;
        prefill_request.sanitize_sampling_for_prefill(1);
        prefill_request.set_stream(false);
        if let Some(rank) = workers.prefill_worker().and_then(|w| w.dp_rank()) {
            prefill_request.set_data_parallel_rank(rank as i32);
        }
        if self.mode == KvConnectorMode::Nixl {
            if self.relay_kv_params {
                prefill_request.set_kv_transfer_params_json(NIXL_PREFILL_KV_PARAMS.to_string());
            } else {
                debug!(
                    request_id = %prefill_request.request_id(),
                    "vLLM PD (NIXL): n>1 request, skipping kv_transfer_params relay \
                     (decode recomputes the prompt locally)"
                );
            }
        }
        if let Some(ref transfer_id) = self.mooncake_transfer_id {
            prefill_request.set_kv_transfer_params_json(mooncake_prefill_params(transfer_id));
        }
        (prefill_request, decode_request)
    }
}

pub(crate) struct PrefillHarvest {
    stream: ProtoStream,
    kv_params: Option<String>,
    media_identity: Option<vllm::MediaIdentity>,
    prompt_tokens: u32,
    input_logprobs: Option<ProtoInputLogProbs<'static>>,
    cached_tokens: PrefillCachedTokens,
    started: Instant,
    done: Instant,
}

pub(crate) struct DecodeBehindPrefill<'a> {
    pub stage: &'a WorkerSelectionStage,
    pub model_id: &'a str,
    pub routing: &'a RoutingSnapshot,
    pub headers: Option<&'a HeaderMap>,
    pub wire: WireConstraint,
    pub tried: &'a [String],
    pub attempt: Option<u32>,
    pub guards: &'a mut LoadGuards,
    pub moved: &'a mut Option<WorkerSelection>,
}

#[expect(clippy::too_many_arguments)]
pub(crate) async fn execute_sequential_pd(
    plan: SequentialPlan,
    proto_request: ProtoGenerateRequest,
    clients: &mut ClientSelection,
    workers: &WorkerSelection,
    model: &str,
    (prefill_guard, count): (PrefillLoadGuard, CountAtSend),
    ledger: &AttemptLedger,
    behind: Option<DecodeBehindPrefill<'_>>,
    batch_dispatched_at: Option<Instant>,
    worker_registry: &WorkerRegistry,
) -> Result<ExecutionResult, Response> {
    let runtime = workers
        .disaggregated_runtime_type()
        .map(|r| r.as_str())
        .unwrap_or("");
    let (prefill_client, decode_client) =
        clients.disaggregated_or_mismatch("execute_sequential_pd")?;

    let kv_connector_label = plan.mode.metrics_label();
    let (prefill_request, mut decode_request) = plan.requests(proto_request, workers);
    let mut sides = PdSides::of(workers, ledger, &prefill_request, plan.streaming);

    let harvest = sequential_prefill_side(
        &sides,
        Box::pin({
            let mut client = prefill_client.clone();
            let prefill_cooled = workers.prefill_worker().cloned();
            async move {
                let sent = client.generate_with_cache_session(prefill_request, None, count);
                cool_down_stream(sent.await, prefill_cooled.as_ref())
            }
        }),
        prefill_guard,
    )
    .await?;

    debug!("vLLM PD: prefill completed, sending decode request");

    let mut decode_client = decode_client.clone();
    let mut workers = workers;
    let mut guards = None;
    if let Some(behind) = behind {
        let DecodeBehindPrefill {
            stage,
            model_id,
            routing,
            headers,
            wire,
            tried,
            attempt,
            guards: held,
            moved: slot,
        } = behind;
        if let Some(first) = workers.decode() {
            let again = RequestAgain {
                model_id,
                routing,
                headers,
                tokens: &[],
                prefill_prompt_tokens: harvest.prompt_tokens,
                wire,
                tried,
                attempt,
                ledger,
                claimed: held.claimed(),
            };
            let kept_client = clients.disaggregated_mut().map(|(_, decode)| decode);
            let moved = match stage.decode_decider() {
                placement::Decider::Controller(asking) => {
                    let asked =
                        decode_asked_again(stage, asking, again, first, held, decode_request);
                    let (request, moved) = Box::pin(asked).await;
                    decode_request = request;
                    moved
                }
                placement::Decider::Here(_) => {
                    let request = RequestAgain {
                        tokens: decode_request.token_ids(),
                        ..again
                    };
                    let mut moved = None;
                    held.map_decode(|ahead| {
                        let (decode, guard) = stage.decode_again(&request, first, ahead);
                        moved = decode;
                        guard
                    });
                    moved
                }
            };
            if let Some(MovedDecode {
                decode,
                client,
                claim,
            }) = moved
            {
                held.claim_moved(claim);
                if let Some(kept) = kept_client {
                    *kept = client.clone();
                }
                decode_client = client;
                *slot = workers.with_decode(decode);
                workers = slot.as_ref().unwrap_or(workers);
            }
        }
        guards = Some(held);
    }
    sides.workers = workers;
    if let Some(decode) = workers.decode_worker() {
        if !worker_registry.is_current_handle(decode) {
            return Err(deregistered_decode_response(decode.as_ref()));
        }
    }
    // Moved whole: a harvest taken apart where it stands stays in this future beside its parts.
    let PrefillHarvest {
        stream: prefill_stream,
        kv_params,
        media_identity,
        prompt_tokens: _,
        input_logprobs: prefill_input_logprobs,
        cached_tokens: prefill_cached_tokens,
        started: prefill_start,
        done: prefill_done,
    } = std::convert::identity(harvest);

    let handed_off = relay_to_decode(
        &plan,
        workers,
        &mut decode_request,
        kv_params,
        media_identity,
    )?;
    if let (Some(guards), Some(decode)) = (guards, workers.decode()) {
        guards.map_decode(|ahead| decode.sent(ahead));
    }
    let (decode_stream, decode_sent) = sequential_decode_side(
        &sides,
        &plan,
        decode_request,
        decode_client,
        handed_off,
        batch_dispatched_at,
    )
    .await?;
    Metrics::record_pd_kv_connector_mode(kv_connector_label);
    Metrics::record_pd_prefill_duration(
        metrics_labels::BACKEND_PD,
        model,
        runtime,
        prefill_done.duration_since(prefill_start),
    );
    Metrics::record_pd_kv_transfer_duration(
        metrics_labels::BACKEND_PD,
        model,
        runtime,
        decode_sent.duration_since(prefill_done),
    );

    let decode_stream = decode_stream.decode_side(prefill_cached_tokens);

    // The servicer flushes response headers lazily with the first message, so a task-local timer
    // would measure ~0; the PD shape anchors TTFT at prefill dispatch.
    Ok(ExecutionResult::PrefillDecode {
        prefill: prefill_stream,
        decode: Box::new(decode_stream),
        prefill_guards: vec![None],
        pd_timing: PdTiming {
            prefill_start,
            decode_sent,
            runtime,
        },
        prefill_input_logprobs,
    })
}

/// After prefill, the gateway gives the controller a fresh wait to pick the decode; nothing else is
/// awaited between `ask_decode` and `decode_placed`.
async fn decode_asked_again(
    stage: &WorkerSelectionStage,
    asking: placement::Asking,
    again: RequestAgain<'_>,
    first: &Placed,
    held: &mut LoadGuards,
    decode_request: ProtoGenerateRequest,
) -> (ProtoGenerateRequest, Option<MovedDecode>) {
    let request = RequestAgain {
        tokens: decode_request.token_ids(),
        ..again
    };
    let mut moved = None;
    if let Some(wait) = stage.ask_decode(&asking, &request, first) {
        let asked = wait.await;
        held.map_decode(|ahead| {
            let (decode, guard) = stage.decode_placed(&asking, &request, first, ahead, asked);
            moved = decode;
            guard
        });
    }
    (decode_request, moved)
}

pub(crate) async fn sequential_prefill_side(
    sides: &PdSides<'_>,
    dispatch: SideDispatch,
    prefill_guard: PrefillLoadGuard,
) -> Result<PrefillHarvest, Response> {
    let workers = sides.workers;
    debug!(
        request_id = %sides.request_id,
        "vLLM PD: sending prefill request (max_tokens=1)"
    );

    let prefill_worker = workers.prefill_worker();
    let prefill_start = Instant::now();
    let bound = prefill_worker
        .and_then(|worker| PrefillBound::at(worker, sides.prompt_tokens, prefill_start));
    if let Some(prefill) = prefill_worker {
        WorkerMetrics::record_worker_request(prefill.as_ref());
    }
    // Booked before the call is polled, for servicers that send their headers with the first
    // message, and after the bound above is read, so the side's own prompt is not counted twice.
    let prefill_ticket =
        prefill_worker.and_then(|worker| PrefillTicket::book(worker, sides.prompt_tokens));
    let prefill_stream = dispatch_prefill_within(
        PrefillWait {
            bound: bound.clone(),
            encode: None,
        },
        dispatch,
        prefill_worker.cloned(),
        None,
        sides.prefill_label,
        sides.request_id.clone(),
        sides.prompt_tokens,
    )
    .await
    .map_err(|e| {
        tell_prefill_failure(&prefill_guard, &e);
        sequential_prefill_failure(&e, workers, sides.ledger, sides.prefill_label)
    })?;
    let mut prefill_stream = match prefill_worker {
        Some(worker) => {
            prefill_stream.tracked_prefill_side_booked(Arc::clone(worker), prefill_ticket)
        }
        None => prefill_stream,
    };
    if let Err(e) = first_prefill_response_within(
        &mut prefill_stream,
        PrefillWait {
            bound,
            encode: None,
        },
        prefill_worker,
        None,
        sides.prefill_label,
        &sides.request_id,
        sides.prompt_tokens,
    )
    .await
    {
        drop(prefill_stream);
        tell_prefill_failure(&prefill_guard, &e);
        return Err(sequential_prefill_failure(
            &e,
            workers,
            sides.ledger,
            sides.prefill_label,
        ));
    }

    let mut kv_params: Option<String> = None;
    let mut media_identity: Option<vllm::MediaIdentity> = None;
    let mut prompt_tokens = 0;
    let mut input_logprobs = None;
    let mut cached_tokens = PrefillCachedTokens::default();
    while let Some(result) = prefill_stream.next().await {
        match result {
            Ok(response) => {
                if let ProtoResponseVariant::Complete(mut complete) = response.into_response() {
                    cached_tokens.note(&complete);
                    prompt_tokens = prompt_tokens.max(complete.prompt_tokens());
                    if let Some(json) = complete.take_kv_transfer_params_json() {
                        kv_params = Some(json);
                    }
                    if let Some(identity) = complete.take_media_identity() {
                        let ids = u32::try_from(identity.prompt_token_ids.len());
                        prompt_tokens = prompt_tokens.max(ids.unwrap_or(u32::MAX));
                        media_identity = Some(identity);
                    }
                    if let Some(logprobs) = complete.take_input_logprobs() {
                        input_logprobs = Some(logprobs);
                    }
                }
            }
            Err(e) => {
                // A collected answer does not charge the engine's own report,
                // as in the collector; a streamed answer charges it.
                if let Some(status) = e
                    .breaker_status()
                    .filter(|_| sides.streaming || !is_the_engines_own_report(&e))
                {
                    workers.record_outcome_prefill(sides.ledger, status);
                    tell_prefill_failure(&prefill_guard, &e);
                }
                UpstreamClass::account_dispatch_failure(
                    metrics_labels::WORKER_PREFILL,
                    sides.prefill_label,
                    &e,
                );
                account_pd_side_failure(metrics_labels::WORKER_PREFILL, &e);
                debug!(function = "execute_sequential_pd", error = %e, "Worker failure text");
                if let Some(response) = e.constraint_refusal_response() {
                    warn!(
                        function = "execute_sequential_pd",
                        error = %LogStatus(&e),
                        "Prefill stream: the worker refused the request's constraint"
                    );
                    return Err(response);
                }
                error!(function = "execute_sequential_pd", error = %LogStatus(&e), "Prefill stream error");
                let mut response =
                    PdSide::Prefill.answer(SidePhase::Stream, e.http_status(), e.message());
                // An answer above the receive bound is as large from any
                // prefill worker: final, as the collector's drain makes it.
                if is_receive_bound_refusal(&e) {
                    mark_non_retryable(&mut response);
                }
                mark_error_reason(&mut response, e.error_reason());
                return Err(response);
            }
        }
    }
    prefill_stream.mark_completed();
    // Prefill is drained: it is told its good answer through its load, and
    // its admission slot is free while decode runs.
    prefill_guard.end().report(200, || true);
    drop(prefill_guard);
    workers.record_outcome_prefill(sides.ledger, 200);
    let done = Instant::now();
    Ok(PrefillHarvest {
        stream: prefill_stream,
        kv_params,
        media_identity,
        prompt_tokens,
        input_logprobs,
        cached_tokens,
        started: prefill_start,
        done,
    })
}

fn relay_to_decode(
    plan: &SequentialPlan,
    workers: &WorkerSelection,
    decode_request: &mut ProtoGenerateRequest,
    prefill_kv_params: Option<String>,
    prefill_media_identity: Option<vllm::MediaIdentity>,
) -> Result<bool, Response> {
    if let Some(rank) = workers.decode_worker().and_then(|w| w.dp_rank()) {
        decode_request.set_data_parallel_rank(rank as i32);
    }
    let relay_kv_params = plan.relay_kv_params;
    let mut handed_off = false;
    match (&plan.mode, prefill_kv_params) {
        (
            KvConnectorMode::Mooncake {
                host,
                port,
                engine_id: Some(engine_id),
            },
            _,
        ) if plan.mooncake_transfer_id.is_some() => {
            let transfer_id = plan.mooncake_transfer_id.as_deref().unwrap_or_default();
            debug!(
                request_id = %decode_request.request_id(),
                transfer_id = %transfer_id,
                "vLLM PD (Mooncake): injecting minted kv_transfer_params into decode request"
            );
            decode_request.set_kv_transfer_params_json(mooncake_decode_params(
                transfer_id,
                engine_id,
                host,
                *port,
            ));
            handed_off = true;
        }
        (KvConnectorMode::Mooncake { host, port, .. }, _) => {
            debug!(
                remote_host = %host,
                remote_port = port,
                "vLLM PD: injecting kv_transfer_params into decode request"
            );
            decode_request.set_kv_transfer_params(host.clone(), *port);
            handed_off = true;
        }
        (
            KvConnectorMode::Nixl | KvConnectorMode::Store | KvConnectorMode::Passthrough,
            Some(json),
        ) if relay_kv_params => {
            debug!(
                request_id = %decode_request.request_id(),
                params_len = json.len(),
                "vLLM PD: relaying prefill kv_transfer_params to decode request"
            );
            decode_request.set_kv_transfer_params_json(json);
            handed_off = true;
        }
        (KvConnectorMode::Nixl, None) if relay_kv_params => {
            Metrics::record_pd_kv_transfer_failure();
            tracing::warn!(
                request_id = %decode_request.request_id(),
                "vLLM PD (NIXL): prefill returned no kv_transfer_params; decode will \
                 recompute the prompt locally (outdated smg-grpc-servicer or missing \
                 kv-transfer-config?)"
            );
        }
        _ => {}
    }
    match plan.decode_form {
        SequentialPdDecodeForm::RefsThenIdentity => {
            apply_refs_media_identity(decode_request, prefill_media_identity)?;
        }
        SequentialPdDecodeForm::Full
        | SequentialPdDecodeForm::IdentityOnly
        | SequentialPdDecodeForm::TextPlusHashes => apply_prefill_media_identity(
            decode_request,
            handed_off,
            relay_kv_params,
            plan.identity_solicited(),
            prefill_media_identity,
        ),
    }

    if plan.stripped_mm_decode && !decode_request.has_kv_transfer_params() {
        error!(
            function = "execute_sequential_pd",
            request_id = %decode_request.request_id(),
            "stripped multimodal decode side has no kv_transfer_params to pull from"
        );
        let mut response = error::bad_gateway(
            "pd_decode_missing_kv_transfer_params",
            "the prefill worker returned no kv_transfer_params for this multimodal \
             request, and the language-model-only decode worker cannot recompute the \
             prompt locally (outdated smg-grpc-servicer or missing kv-transfer-config \
             on the prefill worker?)"
                .to_string(),
        );
        mark_non_retryable(&mut response);
        return Err(response);
    }
    Ok(handed_off)
}

async fn sequential_decode_side(
    sides: &PdSides<'_>,
    plan: &SequentialPlan,
    decode_request: ProtoGenerateRequest,
    mut decode_client: BackendClient,
    handed_off: bool,
    batch_dispatched_at: Option<Instant>,
) -> Result<(ProtoStream, Instant), Response> {
    let workers = sides.workers;
    if let Some(decode) = workers.decode_worker() {
        WorkerMetrics::record_worker_request(decode.as_ref());
    }
    // The instant is taken before the call so a worker that holds its response headers until the
    // first token still lands in the decode phase.
    let decode_sent = tokio::time::Instant::now().into_std();
    // Streaming only: a non-streaming side's first item is its whole generation, no first-token
    // signal.
    let mut decode_bound = if plan.streaming {
        worker_prefilling_before_decode(workers, handed_off, plan.relay_kv_params)
            .and_then(|worker| DecodeBound::at(worker, sides.prompt_tokens, decode_sent))
    } else {
        None
    };
    let decode_worker = workers.decode_worker().cloned();
    let decode_cooled = decode_worker.clone();
    let decode_stream = dispatch_decode_within(
        decode_bound.as_mut(),
        Box::pin(async move {
            cool_down_stream(
                decode_client.generate(decode_request).await,
                decode_cooled.as_ref(),
            )
        }),
        decode_worker.clone(),
        sides.decode_label,
        sides.request_id.clone(),
        sides.prompt_tokens,
        sides.ledger.charges().clone(),
    )
    .await
    .map_err(|e| sequential_decode_failure(&e, workers, sides.ledger, sides.decode_label))?;

    // Aborting decode mid-transfer can crash or leak on the engine side, so the abort is deferred
    // until the first decode response proves the handoff finished.
    let plain_decode_bound = if plan.streaming {
        None
    } else {
        worker_prefilling_before_decode(workers, handed_off, plan.relay_kv_params)
            .and_then(|worker| liveness::decode_side_bound(worker, sides.prompt_tokens))
    };
    let decode_stream = match plain_decode_bound {
        Some(bound) => decode_stream.defer_abort_within(bound),
        None => decode_stream.defer_abort_until_first_item(),
    };
    let ttft_from = batch_dispatched_at.unwrap_or(decode_sent);
    let mut decode_stream = match &decode_worker {
        Some(worker) => decode_stream
            .tracked_decode_side(Arc::clone(worker), plan.streaming.then_some(ttft_from)),
        None => decode_stream,
    };
    if let Err(e) = first_decode_response_within(
        &mut decode_stream,
        decode_bound.as_mut(),
        decode_worker.as_ref(),
        sides.decode_label,
        &sides.request_id,
        sides.prompt_tokens,
        sides.ledger.charges().clone(),
    )
    .await
    {
        return Err(sequential_decode_failure(
            &e,
            workers,
            sides.ledger,
            sides.decode_label,
        ));
    }
    Ok((decode_stream, decode_sent))
}

#[cfg(test)]
mod tests {
    mod prefill_drain;

    use std::fmt::Write as _;

    use smg_worker::identity::basic::{
        ConnectionMode, RuntimeType, Worker, WorkerType, MOONCAKE_CONNECTOR, NIXL_CONNECTOR,
    };

    use super::*;
    use crate::{
        middleware::test_support::text_of,
        routers::{
            common::{attempt_ledger::FailedSide, retry::is_retryable_response},
            grpc::{
                backend_client::BasicWorkerBuilder,
                common::stages::request_execution::tests::{
                    answers_after, fails_now, failure, media_refs_request, never_answers,
                    tokenspeed_pair, vllm_pd_mm_request,
                },
                proto_wrapper::FanoutStream,
            },
        },
    };

    fn three_second_decode_bound() -> DecodeBound {
        let dispatched = tokio::time::Instant::now().into_std();
        let bound = Duration::from_secs(3);
        DecodeBound {
            dispatched,
            deadline: dispatched + bound,
            bound,
            capped: false,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_sequential_decode_dispatch_past_its_bound_is_given_up_on_at_the_bound() {
        let workers = tokenspeed_pair();
        let decode = Arc::clone(workers.decode_worker().expect("a pair"));
        let started = tokio::time::Instant::now();
        let mut bound = three_second_decode_bound();
        let result = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-decode-silent".to_string(),
            256,
            Charges::default(),
        )
        .await;
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
            "given up on at the bound, not later: {elapsed:?}"
        );
        let status = failure(result);
        assert_eq!(status.code(), tonic::Code::DeadlineExceeded);
        assert!(is_decode_side_silence(&status), "{status:?}");
        assert!(!is_prefill_silence(&status), "{status:?}");

        let ledger = AttemptLedger::default();
        let response =
            sequential_decode_failure(&status, &workers, &ledger, metrics_labels::CONNECTION_GRPC);
        assert_eq!(response.status(), http::StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            response
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .and_then(|value| value.to_str().ok()),
            Some("decode_worker_silent")
        );
        assert!(
            response.extensions().get::<FailedSide>().is_some(),
            "the retry window closes on the decode worker alone"
        );
        assert!(
            is_retryable_response(&response),
            "another decode worker may take the request"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_decode_that_answers_within_its_bound_passes_through() {
        let workers = tokenspeed_pair();
        let decode = Arc::clone(workers.decode_worker().expect("a pair"));
        let mut bound = three_second_decode_bound();
        let status = failure(
            dispatch_decode_within(
                Some(&mut bound),
                answers_after(Duration::from_secs(1)),
                Some(decode),
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-decode-late".to_string(),
                256,
                Charges::default(),
            )
            .await,
        );
        assert_eq!(status.message(), "late side");
        assert!(!is_decode_side_silence(&status));
        assert!(!is_decode_side_silence(&tonic::Status::deadline_exceeded(
            "bootstrap timeout"
        )));
        let status = failure(
            dispatch_decode_within(
                None,
                fails_now("refused"),
                None,
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-decode-unbounded".to_string(),
                256,
                Charges::default(),
            )
            .await,
        );
        assert_eq!(status.message(), "refused");
    }

    #[tokio::test]
    async fn a_decode_stream_that_answers_within_its_bound_is_left_for_its_reader() {
        let workers = tokenspeed_pair();
        let decode = Arc::clone(workers.decode_worker().expect("a pair"));
        let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()))
            .tracked_decode_side(Arc::clone(&decode), None);
        let mut bound = three_second_decode_bound();
        let first = first_decode_response_within(
            &mut stream,
            Some(&mut bound),
            Some(&decode),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-decode-ended",
            256,
            Charges::default(),
        )
        .await
        .expect("ended within the bound");
        assert_eq!(first, FirstItem::End);
        assert!(stream.next().await.is_none(), "the end is replayed");
    }

    #[test]
    fn the_decode_bound_follows_the_worker_that_prefills_the_prompt() {
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://prefill:30000")
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:30000")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        let selection = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode: decode.into(),
            runtime_type: RuntimeType::Vllm,
        };
        let prefilling = |handed_off, relay_kv_params| {
            worker_prefilling_before_decode(&selection, handed_off, relay_kv_params)
                .map(|worker| worker.url().to_string())
        };
        assert_eq!(
            prefilling(true, true).as_deref(),
            Some("grpc://prefill:30000")
        );
        assert_eq!(
            prefilling(true, false).as_deref(),
            Some("grpc://decode:30000")
        );
        assert_eq!(
            prefilling(false, true).as_deref(),
            Some("grpc://decode:30000")
        );
        assert_eq!(
            prefilling(false, false).as_deref(),
            Some("grpc://decode:30000")
        );
    }

    #[test]
    fn mooncake_prefill_params_carry_transfer_id() {
        let value: serde_json::Value =
            serde_json::from_str(&mooncake_prefill_params("xfer-abc")).unwrap();
        assert_eq!(value["do_remote_decode"], true);
        assert_eq!(value["do_remote_prefill"], false);
        assert_eq!(value["transfer_id"], "xfer-abc");
        assert_eq!(value.as_object().unwrap().len(), 3);
    }

    #[test]
    fn mooncake_decode_params_synthesize_full_handoff() {
        let value: serde_json::Value = serde_json::from_str(&mooncake_decode_params(
            "xfer-abc", "engine-1", "10.0.0.1", 8998,
        ))
        .unwrap();
        assert_eq!(value["do_remote_decode"], false);
        assert_eq!(value["do_remote_prefill"], true);
        assert_eq!(value["transfer_id"], "xfer-abc");
        assert_eq!(value["remote_engine_id"], "engine-1");
        assert_eq!(value["remote_bootstrap_addr"], "http://10.0.0.1:8998");
        assert_eq!(value.as_object().unwrap().len(), 5);
    }

    #[test]
    fn nixl_prefill_kv_params_is_valid_json() {
        let value: serde_json::Value = serde_json::from_str(NIXL_PREFILL_KV_PARAMS).unwrap();
        assert_eq!(value["do_remote_decode"], true);
        assert_eq!(value["do_remote_prefill"], false);
        assert_eq!(value.as_object().unwrap().len(), 2);
    }

    fn prompt_ids(request: &ProtoGenerateRequest) -> Vec<u32> {
        match request {
            ProtoGenerateRequest::Vllm(request) => match &request.input {
                Some(vllm::generate_request::Input::Tokenized(tokenized)) => {
                    tokenized.input_ids.clone()
                }
                _ => panic!("the side stays tokenized"),
            },
            _ => panic!("expected vLLM request"),
        }
    }

    fn identity() -> vllm::MediaIdentity {
        vllm::MediaIdentity {
            prompt_token_ids: vec![7, 8, 100, 100, 100, 9],
            mm_inputs: Some(vllm::MultimodalInputs {
                mm_hashes: vec!["h1".to_string(), "h2".to_string()],
                mm_placeholders: vec![
                    vllm::PlaceholderRange {
                        offset: 2,
                        length: 2,
                    },
                    vllm::PlaceholderRange {
                        offset: 4,
                        length: 1,
                    },
                ],
                model_specific_tensors: std::collections::HashMap::from([(
                    "image_grid_thw".to_string(),
                    vllm::TensorData {
                        shape: vec![2, 3],
                        dtype: "int64".to_string(),
                        payload: Some(vllm::tensor_data::Payload::Inline(vec![0; 48].into())),
                    },
                )]),
                batched_keys: vec!["image_grid_thw".to_string()],
                modality: smg_grpc_client::common_proto::Modality::Image as i32,
                ..Default::default()
            }),
            extra_mm_inputs: vec![],
        }
    }

    #[test]
    fn n_greater_than_one_keeps_media_refs_on_decode() {
        let mut decode = media_refs_request("n2", 2).clone_without_mm_pixels();
        apply_prefill_media_identity(&mut decode, false, false, false, Some(identity()));
        assert!(decode.has_vllm_media_refs());
        let ProtoGenerateRequest::Vllm(request) = &decode else {
            panic!("expected vLLM request");
        };
        assert!(request.mm_inputs.is_none());
    }

    #[test]
    fn n_greater_than_one_keeps_media_refs_despite_a_legacy_mooncake_handoff() {
        let mut decode = media_refs_request("n2-mooncake", 2).clone_without_mm_pixels();
        apply_prefill_media_identity(&mut decode, true, false, false, Some(identity()));
        assert!(decode.has_vllm_media_refs());
        let ProtoGenerateRequest::Vllm(request) = &decode else {
            panic!("expected vLLM request");
        };
        assert!(request.mm_inputs.is_none());
    }

    #[test]
    fn an_identity_without_a_kv_handoff_keeps_the_references() {
        let mut decode = media_refs_request("no-kv", 1).clone_without_mm_pixels();
        apply_prefill_media_identity(&mut decode, false, true, true, Some(identity()));
        assert!(decode.has_vllm_media_refs());
        let ProtoGenerateRequest::Vllm(request) = &decode else {
            panic!("expected vLLM request");
        };
        assert!(request.mm_inputs.is_none());
    }

    #[test]
    fn decode_side_from_media_identity_has_no_refs_and_no_pixels() {
        let mut decode = media_refs_request("relay", 1).clone_without_mm_pixels();
        apply_prefill_media_identity(&mut decode, true, true, true, Some(identity()));
        assert!(!decode.has_vllm_media_refs());
        let ProtoGenerateRequest::Vllm(request) = &decode else {
            panic!("expected vLLM request");
        };
        assert!(request.media_refs.is_none());
        let mm = request.mm_inputs.as_ref().expect("identity mm_inputs");
        assert!(mm.pixel_values.is_none());
        assert_eq!(mm.mm_hashes.len(), 2);
        assert_eq!(mm.mm_placeholders.len(), 2);
        assert!(mm.model_specific_tensors.contains_key("image_grid_thw"));
        let Some(vllm::generate_request::Input::Tokenized(tokenized)) = &request.input else {
            panic!("expected tokenized input");
        };
        assert_eq!(tokenized.input_ids, vec![7, 8, 100, 100, 100, 9]);
        assert_eq!(tokenized.original_text, "describe <|image|>");
    }

    #[test]
    fn the_prefill_identity_moves_into_the_decode_side() {
        let identity = identity();
        let ids = identity.prompt_token_ids.as_ptr();
        let hashes = identity
            .mm_inputs
            .as_ref()
            .expect("an image batch")
            .mm_hashes
            .as_ptr();
        let mut decode = media_refs_request("moved", 1).clone_without_mm_pixels();
        apply_prefill_media_identity(&mut decode, true, true, true, Some(identity));
        let ProtoGenerateRequest::Vllm(request) = &decode else {
            panic!("expected vLLM request");
        };
        let Some(vllm::generate_request::Input::Tokenized(tokenized)) = &request.input else {
            panic!("expected tokenized input");
        };
        assert_eq!(
            tokenized.input_ids.as_ptr(),
            ids,
            "the expanded ids are moved in"
        );
        let mm = request.mm_inputs.as_ref().expect("identity mm_inputs");
        assert_eq!(
            mm.mm_hashes.as_ptr(),
            hashes,
            "the per-item hashes are moved in"
        );
    }

    #[test]
    fn an_unusable_identity_leaves_the_decode_side_untouched() {
        let mut empty = identity();
        empty.prompt_token_ids.clear();
        let mut decode = media_refs_request("empty", 1).clone_without_mm_pixels();
        apply_prefill_media_identity(&mut decode, true, true, true, Some(empty));
        assert!(decode.has_vllm_media_refs());
        let ProtoGenerateRequest::Vllm(request) = &decode else {
            panic!("expected vLLM request");
        };
        assert!(request.mm_inputs.is_none());

        let mut decode = media_refs_request("text", 1).clone_without_mm_pixels();
        if let ProtoGenerateRequest::Vllm(request) = &mut decode {
            request.input = Some(vllm::generate_request::Input::Text(
                "describe <|image|>".to_string(),
            ));
        }
        apply_prefill_media_identity(&mut decode, true, true, true, Some(identity()));
        assert!(decode.has_vllm_media_refs());
        let ProtoGenerateRequest::Vllm(request) = &decode else {
            panic!("expected vLLM request");
        };
        assert!(request.mm_inputs.is_none());
        assert!(matches!(
            request.input,
            Some(vllm::generate_request::Input::Text(_))
        ));
    }

    #[test]
    fn missing_identity_leaves_the_decode_side_untouched() {
        for solicited in [true, false] {
            let mut decode = media_refs_request("old", 1).clone_without_mm_pixels();
            apply_prefill_media_identity(&mut decode, true, true, solicited, None);
            assert!(decode.has_vllm_media_refs(), "solicited={solicited}");
        }
    }

    #[test]
    fn sequential_pd_decode_form_picks_the_side_for_the_worker() {
        let mm_request = vllm_pd_mm_request();

        assert_eq!(
            sequential_pd_decode_form(&mm_request, false, true, || true, true)
                .expect("vision decode"),
            SequentialPdDecodeForm::IdentityOnly
        );
        assert_eq!(
            sequential_pd_decode_form(&mm_request, false, false, || true, true)
                .expect("vision decode n>1"),
            SequentialPdDecodeForm::Full
        );

        let mut stripable = vllm_pd_mm_request();
        let ProtoGenerateRequest::Vllm(req) = &mut stripable else {
            panic!("expected vLLM request");
        };
        req.media_refs = None;
        req.mm_inputs
            .as_mut()
            .unwrap()
            .model_specific_tensors
            .clear();
        assert_eq!(
            sequential_pd_decode_form(&stripable, true, true, || true, true)
                .expect("stripped side"),
            SequentialPdDecodeForm::TextPlusHashes
        );
        let text = ProtoGenerateRequest::Vllm(Box::default());
        assert_eq!(
            sequential_pd_decode_form(&text, true, true, || true, true).expect("text request"),
            SequentialPdDecodeForm::TextPlusHashes
        );
        assert_eq!(
            sequential_pd_decode_form(&text, true, false, || true, true).expect("text n>1"),
            SequentialPdDecodeForm::TextPlusHashes
        );
    }

    #[test]
    fn grids_the_language_model_does_not_read_take_the_stripped_side() {
        let mut gridded = vllm_pd_mm_request();
        let ProtoGenerateRequest::Vllm(req) = &mut gridded else {
            panic!("expected vLLM request");
        };
        req.media_refs = None;
        assert!(gridded.has_vllm_mrope_grids());

        assert_eq!(
            sequential_pd_decode_form(&gridded, true, true, || true, false)
                .expect("plain-RoPE grids"),
            SequentialPdDecodeForm::TextPlusHashes
        );
        assert_eq!(
            sequential_pd_decode_form(&gridded, false, true, || true, false)
                .expect("vision decode"),
            SequentialPdDecodeForm::IdentityOnly
        );
        let Err(refused) = sequential_pd_decode_form(&gridded, true, false, || true, false) else {
            panic!("n>1 cannot recompute on a pixel-less decode worker");
        };
        assert_eq!(
            refused
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .unwrap(),
            "pd_decode_language_model_only_n_samples"
        );
    }

    #[test]
    fn sequential_pd_decode_form_serves_refs_on_a_language_model_only_decode() {
        let refs_only = media_refs_request("refs", 1);
        assert_eq!(
            sequential_pd_decode_form(&refs_only, true, true, || true, false)
                .expect("a single-sample refs request of a model that reads no grids"),
            SequentialPdDecodeForm::RefsThenIdentity
        );
        assert_eq!(
            sequential_pd_decode_form(&refs_only, false, true, || true, false)
                .expect("vision decode"),
            SequentialPdDecodeForm::IdentityOnly
        );
        for (name, identity_solicited, reads_grids) in [
            ("no identity asked for", false, false),
            ("grids the language model reads", true, true),
        ] {
            let Err(refused) = sequential_pd_decode_form(
                &refs_only,
                true,
                true,
                || identity_solicited,
                reads_grids,
            ) else {
                panic!("{name}: refused");
            };
            assert_eq!(
                refused
                    .headers()
                    .get(error::HEADER_X_SMG_ERROR_CODE)
                    .unwrap(),
                "pd_decode_language_model_only_media_refs",
                "{name}"
            );
        }
    }

    fn language_model_only_decode_pair(
        connector: &str,
        engine_id: Option<&str>,
    ) -> WorkerSelection {
        let WorkerSelection::Disaggregated { prefill, .. } = connector_pair(connector, engine_id)
        else {
            panic!("a disaggregated pair");
        };
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:30000")
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .label(smg_worker::labels::SUPPORTS_VISION_LABEL, "false")
                .build(),
        );
        WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode: decode.into(),
            runtime_type: RuntimeType::Vllm,
        }
    }

    #[tokio::test]
    async fn the_plan_serves_refs_on_a_language_model_only_decode_only_with_a_solicited_identity() {
        let nixl = language_model_only_decode_pair(NIXL_CONNECTOR, None);
        let plan = SequentialPlan::decide(&media_refs_request("refs-plan", 1), &nixl, false)
            .unwrap_or_else(|_| panic!("a single-sample refs request on a NIXL pair"));
        assert_eq!(plan.decode_form, SequentialPdDecodeForm::RefsThenIdentity);
        assert!(plan.identity_solicited());
        assert!(plan.stripped_mm_decode);

        let minted = language_model_only_decode_pair(MOONCAKE_CONNECTOR, Some("engine-a"));
        let plan = SequentialPlan::decide(&media_refs_request("refs-minted", 1), &minted, false)
            .unwrap_or_else(|_| panic!("a minted Mooncake handoff asks for the identity too"));
        assert_eq!(plan.decode_form, SequentialPdDecodeForm::RefsThenIdentity);
        assert!(
            SequentialPlan::refuses(&media_refs_request("refs-minted", 1), &minted, false).is_ok(),
            "the check reads the same connector"
        );

        let legacy = language_model_only_decode_pair(MOONCAKE_CONNECTOR, None);
        for (name, request, workers, reads_grids) in [
            (
                "the language model reads the grids",
                media_refs_request("refs-grids", 1),
                &nixl,
                true,
            ),
            (
                "several samples",
                media_refs_request("refs-n2", 2),
                &nixl,
                false,
            ),
            (
                "a legacy Mooncake handoff asks for no identity",
                media_refs_request("refs-legacy", 1),
                &legacy,
                false,
            ),
        ] {
            assert!(
                SequentialPlan::refuses(&request, workers, reads_grids).is_err(),
                "{name}: the check refuses it"
            );
            let Err(response) = SequentialPlan::decide(&request, workers, reads_grids) else {
                panic!("{name}: the pairing is refused");
            };
            assert_eq!(response.status(), http::StatusCode::BAD_REQUEST, "{name}");
            assert!(
                text_of(response)
                    .await
                    .contains("pd_decode_language_model_only_media_refs"),
                "{name}"
            );
        }
    }

    fn refs_then_identity_plan() -> SequentialPlan {
        SequentialPlan {
            mode: KvConnectorMode::Nixl,
            relay_kv_params: true,
            mooncake_transfer_id: None,
            decode_form: SequentialPdDecodeForm::RefsThenIdentity,
            stripped_mm_decode: true,
            streaming: false,
        }
    }

    #[test]
    fn refs_then_identity_serves_decode_the_prefill_identity() {
        let plan = refs_then_identity_plan();
        let workers = language_model_only_decode_pair(NIXL_CONNECTOR, None);
        let (prefill, mut decode) = plan.requests(media_refs_request("refs-relay", 1), &workers);
        assert!(
            prefill.has_vllm_media_refs(),
            "the prefill side expands them"
        );
        assert!(
            !decode.has_vllm_media_refs(),
            "the decode side never carries them: the identity replaces them"
        );
        let ProtoGenerateRequest::Vllm(prefill_req) = &prefill else {
            panic!("expected vLLM request");
        };
        assert_eq!(
            prefill_req.kv_transfer_params_json.as_deref(),
            Some(NIXL_PREFILL_KV_PARAMS),
            "the prefill side is tagged for the handoff and the identity"
        );

        let handed_off = relay_to_decode(
            &plan,
            &workers,
            &mut decode,
            Some("{\"do_remote_prefill\":true}".to_string()),
            Some(identity()),
        )
        .unwrap_or_else(|_| panic!("the identity serves the stripped side"));
        assert!(handed_off);

        let ProtoGenerateRequest::Vllm(decode_req) = &decode else {
            panic!("expected vLLM request");
        };
        let Some(vllm::generate_request::Input::Tokenized(tokenized)) = &decode_req.input else {
            panic!("the decode side stays tokenized");
        };
        assert_eq!(tokenized.input_ids, vec![7, 8, 100, 100, 100, 9]);
        assert!(decode_req.media_refs.is_none());
        assert!(
            decode_req.cache_salt.is_none(),
            "the router sets no salt: the hashes key the decode prefix cache"
        );
        let mm = decode_req.mm_inputs.as_ref().expect("the hashes stay");
        assert_eq!(mm.mm_hashes, vec!["h1".to_string(), "h2".to_string()]);
        assert!(mm.pixel_values.is_none());
        assert!(mm.mm_placeholders.is_empty());
        assert!(mm.model_specific_tensors.is_empty());
    }

    #[test]
    fn a_refs_side_without_an_identity_fails_before_the_refs_could_be_sent() {
        let plan = refs_then_identity_plan();
        let workers = language_model_only_decode_pair(NIXL_CONNECTOR, None);
        let kv = Some("{\"do_remote_prefill\":true}".to_string());

        let (_, mut decode) = plan.requests(media_refs_request("refs-noid", 1), &workers);
        let Err(response) = relay_to_decode(&plan, &workers, &mut decode, kv.clone(), None) else {
            panic!("no identity: the request fails");
        };
        assert_eq!(response.status(), http::StatusCode::BAD_GATEWAY);
        assert_eq!(
            response
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .unwrap(),
            "pd_decode_missing_media_identity"
        );
        assert!(
            !is_retryable_response(&response),
            "an older prefill servicer would fail every replay the same way"
        );
        assert_eq!(
            prompt_ids(&decode),
            vec![7, 8, 9],
            "without an identity the side is left as it was built"
        );
        assert!(
            !decode.has_vllm_media_refs(),
            "it never carried the references"
        );

        let mut empty = identity();
        empty.prompt_token_ids.clear();
        let (_, mut decode) = plan.requests(media_refs_request("refs-empty", 1), &workers);
        assert!(
            relay_to_decode(&plan, &workers, &mut decode, kv, Some(empty)).is_err(),
            "an identity without ids is unusable"
        );
        assert_eq!(prompt_ids(&decode), vec![7, 8, 9]);
    }

    #[test]
    fn a_stripped_refs_side_without_a_kv_handoff_is_not_sent() {
        let plan = refs_then_identity_plan();
        let workers = language_model_only_decode_pair(NIXL_CONNECTOR, None);
        let (_, mut decode) = plan.requests(media_refs_request("refs-nokv", 1), &workers);
        let Err(response) = relay_to_decode(&plan, &workers, &mut decode, None, Some(identity()))
        else {
            panic!("no handoff to pull the prompt KV from");
        };
        assert_eq!(response.status(), http::StatusCode::BAD_GATEWAY);
        assert_eq!(
            response
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .unwrap(),
            "pd_decode_missing_kv_transfer_params"
        );
        assert!(
            !is_retryable_response(&response),
            "the prompt's KV is on that prefill alone"
        );
        assert!(
            !decode.has_vllm_media_refs(),
            "the references were stripped before the handoff was checked"
        );
    }

    #[test]
    fn an_identity_without_hashes_for_every_batch_fails_before_the_side_could_be_sent() {
        let without_hashes = || {
            let mut batch = identity().mm_inputs.expect("an image batch");
            batch.mm_hashes.clear();
            batch
        };
        let mut none_hashed = identity();
        none_hashed.mm_inputs = Some(without_hashes());
        let mut one_unhashed = identity();
        one_unhashed.extra_mm_inputs = vec![without_hashes()];
        for (name, identity) in [
            ("no batch carries hashes", none_hashed),
            ("one batch of two carries none", one_unhashed),
        ] {
            let plan = refs_then_identity_plan();
            let workers = language_model_only_decode_pair(NIXL_CONNECTOR, None);
            let (_, mut decode) = plan.requests(media_refs_request("refs-hashless", 1), &workers);
            let Err(response) = relay_to_decode(
                &plan,
                &workers,
                &mut decode,
                Some("{\"do_remote_prefill\":true}".to_string()),
                Some(identity),
            ) else {
                panic!("{name}: the request fails");
            };
            assert_eq!(response.status(), http::StatusCode::BAD_GATEWAY, "{name}");
            assert_eq!(
                response
                    .headers()
                    .get(error::HEADER_X_SMG_ERROR_CODE)
                    .unwrap(),
                "pd_decode_missing_media_identity",
                "{name}"
            );
            assert!(!is_retryable_response(&response), "{name}");
            assert_eq!(
                prompt_ids(&decode),
                vec![7, 8, 9],
                "{name}: the identity is not applied"
            );
        }
    }

    #[tokio::test]
    async fn sequential_pd_decode_form_rejects_incompatible_pairings() {
        async fn refusal(response: Response) -> String {
            assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
            let text = text_of(response).await;
            assert!(
                text.contains("no decode worker with a vision encoder is paired"),
                "{text}"
            );
            text
        }

        let gridded = vllm_pd_mm_request();
        let response = sequential_pd_decode_form(&gridded, true, true, || true, true)
            .expect_err("mRoPE grids need a vision-capable decode worker");
        assert!(refusal(response)
            .await
            .contains("pd_decode_language_model_only_mrope"));

        let mut refs_only = vllm_pd_mm_request();
        let ProtoGenerateRequest::Vllm(req) = &mut refs_only else {
            panic!("expected vLLM request");
        };
        req.mm_inputs = None;
        req.extra_mm_inputs.clear();
        let response = sequential_pd_decode_form(&refs_only, true, true, || true, true)
            .expect_err("media refs need a processing decode worker");
        assert!(refusal(response)
            .await
            .contains("pd_decode_language_model_only_media_refs"));

        let mut fanout = vllm_pd_mm_request();
        let ProtoGenerateRequest::Vllm(req) = &mut fanout else {
            panic!("expected vLLM request");
        };
        req.media_refs = None;
        req.mm_inputs
            .as_mut()
            .unwrap()
            .model_specific_tensors
            .clear();
        let response = sequential_pd_decode_form(&fanout, true, false, || true, true)
            .expect_err("n>1 cannot recompute on a pixel-less decode worker");
        assert!(refusal(response)
            .await
            .contains("pd_decode_language_model_only_n_samples"));
    }

    #[test]
    fn kv_transfer_params_json_request_roundtrip() {
        let mut request = ProtoGenerateRequest::Vllm(Box::default());
        request.set_kv_transfer_params_json(NIXL_PREFILL_KV_PARAMS.to_string());
        let ProtoGenerateRequest::Vllm(req) = request else {
            panic!("expected vLLM request");
        };
        assert_eq!(
            req.kv_transfer_params_json.as_deref(),
            Some(NIXL_PREFILL_KV_PARAMS)
        );
    }

    fn recorded_request(n: u32) -> ProtoGenerateRequest {
        ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "chatcmpl-recorded-pair".to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: "the pair on the wire".to_string(),
                    input_ids: vec![11, 12, 13, 14, 15],
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                temperature: Some(0.7),
                top_p: 0.9,
                max_tokens: Some(48),
                n,
                seed: Some(7),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        }))
    }

    fn connector_pair(connector: &str, engine_id: Option<&str>) -> WorkerSelection {
        let mut prefill = BasicWorkerBuilder::new("grpc://prefill:30000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector(connector)
            .bootstrap_port(Some(8998));
        if let Some(engine_id) = engine_id {
            prefill = prefill.kv_engine_id(engine_id);
        }
        let prefill: Arc<dyn Worker> = Arc::new(prefill.build());
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:30000")
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode: decode.into(),
            runtime_type: RuntimeType::Vllm,
        }
    }

    #[test]
    fn selection_reads_a_prefills_identity_as_the_dispatch_asks_for_it() {
        use smg_worker::identity::basic::MORIIO_CONNECTOR;

        use crate::routers::grpc::multimodal::prefill_returns_media_identity;

        let prefill = |connector: Option<&str>, engine_id: Option<&str>, dp_label: Option<&str>| {
            let mut builder = BasicWorkerBuilder::new("grpc://prefill:30000")
                .worker_type(WorkerType::Prefill)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .bootstrap_port(Some(8998));
            if let Some(connector) = connector {
                builder = builder.kv_connector(connector);
            }
            if let Some(engine_id) = engine_id {
                builder = builder.kv_engine_id(engine_id);
            }
            if let Some(dp_label) = dp_label {
                builder = builder.label("dp_size", dp_label);
            }
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            worker
        };
        for (name, worker, expected) in [
            ("NIXL", prefill(Some(NIXL_CONNECTOR), None, None), true),
            (
                "Mooncake with an engine id",
                prefill(Some(MOONCAKE_CONNECTOR), Some("engine-a"), None),
                true,
            ),
            (
                "Mooncake with an engine id under a valid dp_size label",
                prefill(Some(MOONCAKE_CONNECTOR), Some("engine-a"), Some("1")),
                true,
            ),
            (
                "Mooncake without an engine id",
                prefill(Some(MOONCAKE_CONNECTOR), None, None),
                false,
            ),
            (
                "Mooncake with a dp_size label that does not parse",
                prefill(Some(MOONCAKE_CONNECTOR), Some("engine-a"), Some("two")),
                false,
            ),
            ("no connector", prefill(None, None, None), false),
            (
                "MoRI-IO",
                prefill(Some(MORIIO_CONNECTOR), None, None),
                false,
            ),
        ] {
            let dispatch = solicits_identity(&connector_mode_for_worker(worker.as_ref()), true);
            assert_eq!(dispatch, expected, "{name}: the dispatch");
            assert_eq!(
                prefill_returns_media_identity(worker.as_ref()),
                dispatch,
                "{name}: selection"
            );
        }
    }

    #[test]
    fn the_check_of_a_plans_refusals_answers_as_the_plan_does() {
        use smg_worker::{identity::basic::MORIIO_CONNECTOR, labels::SUPPORTS_VISION_LABEL};

        let side = |url: &str, worker_type, connector: Option<&str>, vision: Option<&str>| {
            let mut worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc);
            if let Some(connector) = connector {
                worker = worker.kv_connector(connector);
            }
            if let Some(vision) = vision {
                worker = worker.label(SUPPORTS_VISION_LABEL, vision);
            }
            let worker: Arc<dyn Worker> = Arc::new(worker.build());
            worker
        };
        let pair = |prefill: Option<&str>, decode: Option<&str>, vision: Option<&str>| {
            WorkerSelection::Disaggregated {
                encode_assignments: None,
                prefill: side("grpc://prefill:30000", WorkerType::Prefill, prefill, None),
                decode: side("grpc://decode:30000", WorkerType::Decode, decode, vision).into(),
                runtime_type: RuntimeType::Vllm,
            }
        };
        let code = |refused: Response| {
            refused
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .and_then(|code| code.to_str().ok())
                .map(str::to_owned)
        };

        let mut gridded = vllm_pd_mm_request();
        let ProtoGenerateRequest::Vllm(req) = &mut gridded else {
            panic!("expected vLLM request");
        };
        req.media_refs = None;
        let mut refs_only = vllm_pd_mm_request();
        let ProtoGenerateRequest::Vllm(req) = &mut refs_only else {
            panic!("expected vLLM request");
        };
        req.mm_inputs = None;
        req.extra_mm_inputs.clear();
        let mut pixels = vllm_pd_mm_request();
        let ProtoGenerateRequest::Vllm(req) = &mut pixels else {
            panic!("expected vLLM request");
        };
        req.media_refs = None;
        req.mm_inputs
            .as_mut()
            .unwrap()
            .model_specific_tensors
            .clear();
        req.sampling_params.get_or_insert_with(Default::default).n = 1;
        let mut fanout = pixels.clone();
        let ProtoGenerateRequest::Vllm(req) = &mut fanout else {
            panic!("expected vLLM request");
        };
        req.sampling_params.get_or_insert_with(Default::default).n = 2;
        let text = recorded_request(1);

        let nixl = Some(NIXL_CONNECTOR);
        let moriio = Some(MORIIO_CONNECTOR);
        let mooncake = Some(MOONCAKE_CONNECTOR);
        let rows = [
            ("a NIXL pair", pair(nixl, None, None), &text, None, None),
            (
                "a MoRI-IO decode",
                pair(nixl, moriio, None),
                &text,
                Some("moriio_grpc_pd_unsupported"),
                Some("moriio_grpc_pd_unsupported"),
            ),
            (
                "a MoRI-IO prefill",
                pair(moriio, None, None),
                &text,
                Some("moriio_grpc_pd_unsupported"),
                Some("moriio_grpc_pd_unsupported"),
            ),
            (
                "grids for a language-model-only decode",
                pair(nixl, None, Some("false")),
                &gridded,
                Some("pd_decode_language_model_only_mrope"),
                None,
            ),
            (
                "media references for a language-model-only decode",
                pair(nixl, None, Some("false")),
                &refs_only,
                Some("pd_decode_language_model_only_media_refs"),
                None,
            ),
            (
                "media references for a language-model-only decode on a legacy Mooncake pair",
                pair(mooncake, None, Some("false")),
                &refs_only,
                Some("pd_decode_language_model_only_media_refs"),
                Some("pd_decode_language_model_only_media_refs"),
            ),
            (
                "samples of a multimodal prompt for a language-model-only decode",
                pair(nixl, None, Some("false")),
                &fanout,
                Some("pd_decode_language_model_only_n_samples"),
                Some("pd_decode_language_model_only_n_samples"),
            ),
            (
                "one sample of a multimodal prompt for a language-model-only decode",
                pair(nixl, None, Some("false")),
                &pixels,
                None,
                None,
            ),
            (
                "text for a language-model-only decode",
                pair(nixl, None, Some("false")),
                &text,
                None,
                None,
            ),
            (
                "grids for a decode with the vision encoder",
                pair(nixl, None, Some("true")),
                &gridded,
                None,
                None,
            ),
        ];
        for (name, workers, request, if_read, if_not_read) in rows {
            for (reads, refused) in [(true, if_read), (false, if_not_read)] {
                let refused = refused.map(|code| Some(code.to_owned()));
                let checked = SequentialPlan::refuses(request, &workers, reads)
                    .err()
                    .map(code);
                let decided = SequentialPlan::decide(request, &workers, reads)
                    .err()
                    .map(code);
                assert_eq!(checked, refused, "{name}, grids read {reads}: the check");
                assert_eq!(
                    decided, refused,
                    "{name}, grids read {reads}: the plan's decision"
                );
            }
        }
    }

    const NIXL_RETURNED: &str = r#"{"do_remote_prefill":true,"remote_block_ids":[3,4,5],"remote_engine_id":"prefill-engine","remote_host":"10.0.0.2","remote_port":5600}"#;

    fn wire(request: &ProtoGenerateRequest) -> String {
        let ProtoGenerateRequest::Vllm(request) = request else {
            panic!("the sequential pair rides one wire");
        };
        prost::Message::encode_to_vec(request.as_ref())
            .into_iter()
            .fold(String::new(), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            })
    }

    fn sent_pair(
        plan: &SequentialPlan,
        request: ProtoGenerateRequest,
        workers: &WorkerSelection,
        prefill_kv_params: Option<&str>,
    ) -> (String, String) {
        let (prefill, mut decode) = plan.requests(request, workers);
        relay_to_decode(
            plan,
            workers,
            &mut decode,
            prefill_kv_params.map(str::to_owned),
            None,
        )
        .expect("a handoff the plan can send");
        (wire(&prefill), wire(&decode))
    }

    const NIXL_PREFILL: &str = "0a1663686174636d706c2d7265636f726465642d70616972121d0a147468652070616972206f6e20746865207769726512050b0c0d0e0f22130d3333333f156666663f400170017801c0010742337b22646f5f72656d6f74655f6465636f6465223a747275652c22646f5f72656d6f74655f70726566696c6c223a66616c73657d";
    const NIXL_DECODE: &str = "0a1663686174636d706c2d7265636f726465642d70616972121d0a147468652070616972206f6e20746865207769726512050b0c0d0e0f22110d3333333f156666663f40307801c0010728014285017b22646f5f72656d6f74655f70726566696c6c223a747275652c2272656d6f74655f626c6f636b5f696473223a5b332c342c355d2c2272656d6f74655f656e67696e655f6964223a2270726566696c6c2d656e67696e65222c2272656d6f74655f686f7374223a2231302e302e302e32222c2272656d6f74655f706f7274223a353630307d";
    const MOONCAKE_MINTED_PREFILL: &str = "0a1663686174636d706c2d7265636f726465642d70616972121d0a147468652070616972206f6e20746865207769726512050b0c0d0e0f22130d3333333f156666663f400170017801c0010742517b22646f5f72656d6f74655f6465636f6465223a747275652c22646f5f72656d6f74655f70726566696c6c223a66616c73652c227472616e736665725f6964223a22786665722d7265636f72646564227d";
    const MOONCAKE_MINTED_DECODE: &str = "0a1663686174636d706c2d7265636f726465642d70616972121d0a147468652070616972206f6e20746865207769726512050b0c0d0e0f22110d3333333f156666663f40307801c001072801429d017b22646f5f72656d6f74655f6465636f6465223a66616c73652c22646f5f72656d6f74655f70726566696c6c223a747275652c227472616e736665725f6964223a22786665722d7265636f72646564222c2272656d6f74655f656e67696e655f6964223a22656e67696e652d61222c2272656d6f74655f626f6f7473747261705f61646472223a22687474703a2f2f70726566696c6c3a38393938227d";
    const MOONCAKE_LEGACY_PREFILL: &str = "0a1663686174636d706c2d7265636f726465642d70616972121d0a147468652070616972206f6e20746865207769726512050b0c0d0e0f22130d3333333f156666663f400170017801c00107";
    const MOONCAKE_LEGACY_DECODE: &str = "0a1663686174636d706c2d7265636f726465642d70616972121d0a147468652070616972206f6e20746865207769726512050b0c0d0e0f22110d3333333f156666663f40307801c001072801320c0a0770726566696c6c10a646";
    const N2_PREFILL: &str = "0a1663686174636d706c2d7265636f726465642d70616972121d0a147468652070616972206f6e20746865207769726512050b0c0d0e0f22130d3333333f156666663f400170017801c00107";
    const N2_DECODE: &str = "0a1663686174636d706c2d7265636f726465642d70616972121d0a147468652070616972206f6e20746865207769726512050b0c0d0e0f22110d3333333f156666663f40307802c001072801";

    #[test]
    fn a_nixl_pair_is_sent_as_recorded() {
        let workers = connector_pair(NIXL_CONNECTOR, None);
        let plan =
            SequentialPlan::decide(&recorded_request(1), &workers, true).expect("a NIXL pair");
        assert_eq!(plan.mode, KvConnectorMode::Nixl);
        assert_eq!(
            sent_pair(&plan, recorded_request(1), &workers, Some(NIXL_RETURNED)),
            (NIXL_PREFILL.to_string(), NIXL_DECODE.to_string())
        );
    }

    #[test]
    fn a_minted_mooncake_pair_is_sent_as_recorded() {
        let workers = connector_pair(MOONCAKE_CONNECTOR, Some("engine-a"));
        let mut plan =
            SequentialPlan::decide(&recorded_request(1), &workers, true).expect("a Mooncake pair");
        assert!(
            matches!(
                plan.mode,
                KvConnectorMode::Mooncake {
                    engine_id: Some(_),
                    ..
                }
            ),
            "{:?}",
            plan.mode
        );
        assert!(plan.mooncake_transfer_id.is_some(), "a minted id");
        // The id is minted fresh per request; the record pins the form under one.
        plan.mooncake_transfer_id = Some("xfer-recorded".to_string());
        assert_eq!(
            sent_pair(&plan, recorded_request(1), &workers, None),
            (
                MOONCAKE_MINTED_PREFILL.to_string(),
                MOONCAKE_MINTED_DECODE.to_string()
            )
        );
    }

    #[test]
    fn a_legacy_mooncake_pair_is_sent_as_recorded() {
        let workers = connector_pair(MOONCAKE_CONNECTOR, None);
        let plan =
            SequentialPlan::decide(&recorded_request(1), &workers, true).expect("a Mooncake pair");
        assert!(
            matches!(
                plan.mode,
                KvConnectorMode::Mooncake {
                    engine_id: None,
                    ..
                }
            ),
            "{:?}",
            plan.mode
        );
        assert_eq!(
            plan.mooncake_transfer_id, None,
            "nothing minted without an engine id"
        );
        assert_eq!(
            sent_pair(&plan, recorded_request(1), &workers, None),
            (
                MOONCAKE_LEGACY_PREFILL.to_string(),
                MOONCAKE_LEGACY_DECODE.to_string()
            )
        );
    }

    #[test]
    fn an_n_greater_than_one_pair_is_sent_as_recorded() {
        let workers = connector_pair(NIXL_CONNECTOR, None);
        let plan =
            SequentialPlan::decide(&recorded_request(2), &workers, true).expect("a NIXL pair");
        assert!(!plan.relay_kv_params, "n>1 relays no handoff");
        assert_eq!(
            sent_pair(&plan, recorded_request(2), &workers, None),
            (N2_PREFILL.to_string(), N2_DECODE.to_string())
        );
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/sequential_pd/deregistered_decode.rs"]
mod deregistered_decode;

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/sequential_pd/decode_reprieve.rs"]
mod decode_reprieve;
