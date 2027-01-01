use std::sync::Arc;

use axum::response::Response;
use smg_grpc_client::is_request_timeout;
use smg_worker::identity::basic::{Worker, WorkerType};
use tracing::{debug, error as trace_error};

use crate::{
    observability::metrics::metrics_labels,
    routers::{
        common::{
            attempt_ledger::mark_pending_charge,
            pd_failure::{PdSide, SidePhase},
            prefill_load::PrefillLoadGuard,
            retry::mark_non_retryable,
        },
        error,
        grpc::{
            common::stages::request_execution::tell_prefill_failure,
            context::ExecutionResult,
            proto_wrapper::{
                FanoutChild, PrefillCachedTokens, ProtoGenerateComplete, ProtoResponseVariant,
                ProtoStream,
            },
            utils::{
                account_pd_side_failure, dead_rendezvous_of, mark_error_reason,
                stream_failure::UpstreamClass,
                tonic_ext::{
                    is_receive_bound_refusal, is_the_engines_own_report, LogStatus, TonicStatusExt,
                },
                DeadRendezvous,
            },
        },
    },
};

pub(crate) trait PrefillReader: Copy + Send {
    fn samples(self, e: &tonic::Status) -> bool;
}

#[derive(Clone, Copy)]
pub(crate) struct CollectedAnswer;

#[derive(Clone, Copy)]
pub(crate) struct StreamedAnswer;

impl PrefillReader for CollectedAnswer {
    #[inline]
    fn samples(self, e: &tonic::Status) -> bool {
        !is_the_engines_own_report(e)
    }
}

impl PrefillReader for StreamedAnswer {
    #[inline]
    fn samples(self, _e: &tonic::Status) -> bool {
        true
    }
}

/// The streams' abort-on-drop stays armed until Decode succeeds; a fan-out's first `Complete` does
/// not finish its siblings.
pub(crate) async fn drain_prefill<S: FanoutChild>(
    stream: &mut S,
    mut guards: Vec<Option<PrefillLoadGuard>>,
    finish_at_complete: bool,
    reader: impl PrefillReader,
    mut on_complete: impl FnMut(ProtoGenerateComplete) + Send,
) -> Result<PrefillCachedTokens, tonic::Status> {
    let mut remaining = guards.len();
    let single_dispatch = remaining == 1;
    let mut cached_tokens = PrefillCachedTokens::default();
    while let Some(response) = stream.next_item().await {
        // A prefill side the engine retires with its rendezvous verdict is
        // counted under the rendezvous family before the failure propagates.
        let response = response.inspect_err(|status| {
            account_pd_side_failure(metrics_labels::WORKER_PREFILL, status);
            if reader.samples(status) {
                for guard in guards.iter().flatten() {
                    tell_prefill_failure(guard, status);
                }
            }
        })?;
        if let ProtoResponseVariant::Complete(complete) = response.into_response() {
            // Fan-out responses are restamped with their dispatch positions. A single dispatch
            // keeps its guard unless `finish_at_complete`: EOF-based collectors release it when
            // the stream ends.
            if !single_dispatch || finish_at_complete {
                let index = if single_dispatch {
                    0
                } else {
                    complete.index() as usize
                };
                if guards
                    .get_mut(index)
                    .is_some_and(|guard| guard.take().is_some())
                {
                    remaining -= 1;
                }
            }
            cached_tokens.note(&complete);
            on_complete(complete);
            if finish_at_complete && remaining == 0 {
                break;
            }
        }
    }
    Ok(cached_tokens)
}

pub(crate) async fn collect_responses(
    execution_result: ExecutionResult,
    merge_logprobs: bool,
) -> Result<Vec<ProtoGenerateComplete>, Response> {
    let all_responses = match execution_result {
        ExecutionResult::Single { mut stream, .. } => {
            let side = stream
                .worker()
                .is_some_and(|w| matches!(w.worker_type(), WorkerType::Decode))
                .then_some(PdSide::Decode);
            let name = if side.is_some() { "Decode" } else { "Single" };
            let responses = collect_stream_responses(&mut stream, name, side, None).await?;
            stream.mark_completed();
            responses
        }
        ExecutionResult::PrefillDecode {
            prefill,
            decode,
            prefill_guards,
            ..
        } => collect_prefill_decode(prefill, *decode, prefill_guards, merge_logprobs).await?,
        ExecutionResult::Embedding { .. } => {
            return Err(error::internal_error(
                "invalid_execution_mode",
                "Embedding result encountered in response collection",
            ));
        }
        ExecutionResult::Batch { .. } => {
            return Err(error::internal_error(
                "invalid_execution_mode",
                "Batch result encountered in response collection",
            ));
        }
    };

    if all_responses.is_empty() {
        return Err(error::internal_error(
            "no_responses_from_server",
            "No responses from server",
        ));
    }

    Ok(all_responses)
}

async fn collect_prefill_decode(
    mut prefill: ProtoStream,
    decode: ProtoStream,
    prefill_guards: Vec<Option<PrefillLoadGuard>>,
    merge_logprobs: bool,
) -> Result<Vec<ProtoGenerateComplete>, Response> {
    let prefill_worker = prefill.worker().cloned();
    let mut prefill_responses = Vec::new();
    let prefill_cached_tokens = drain_prefill(
        &mut prefill,
        prefill_guards,
        false,
        CollectedAnswer,
        |complete| {
            prefill_responses.push(complete);
        },
    )
    .await
    .map_err(|status| {
        let mut failure = stream_failed(Some(PdSide::Prefill), "Prefill", &status, None);
        if let Some(worker) = &prefill_worker {
            if let Some(sample) = status
                .breaker_status()
                .filter(|_| !is_the_engines_own_report(&status))
            {
                mark_pending_charge(&mut failure, worker, sample);
            }
            UpstreamClass::account_collected_failure(worker.as_ref(), &status);
        }
        failure
    })?;

    let mut decode_stream = decode.decode_side(prefill_cached_tokens);
    let mut decode_responses = collect_stream_responses(
        &mut decode_stream,
        "Decode",
        Some(PdSide::Decode),
        prefill_worker.as_ref(),
    )
    .await?;

    prefill.mark_completed();
    decode_stream.mark_completed();

    if merge_logprobs {
        merge_prefill_logprobs(prefill_responses, &mut decode_responses);
    }
    Ok(decode_responses)
}

fn merge_prefill_logprobs(
    prefill_responses: Vec<ProtoGenerateComplete>,
    decode_responses: &mut [ProtoGenerateComplete],
) {
    let Some(ProtoGenerateComplete::Sglang(prefill_first)) = prefill_responses.into_iter().next()
    else {
        return;
    };
    let Some(prefill_input_logprobs) = prefill_first.input_logprobs else {
        return;
    };
    let mut takers = decode_responses.iter_mut().filter_map(|response| {
        if let ProtoGenerateComplete::Sglang(decode_resp) = response {
            Some(decode_resp)
        } else {
            None
        }
    });
    let Some(last) = takers.next_back() else {
        return;
    };
    for decode_resp in takers {
        decode_resp.input_logprobs = Some(prefill_input_logprobs.clone());
    }
    last.input_logprobs = Some(prefill_input_logprobs);
}

fn stream_failed(
    side: Option<PdSide>,
    worker_name: &str,
    status: &tonic::Status,
    rendezvous: Option<&DeadRendezvous>,
) -> Response {
    if let Some(response) = status.constraint_failure_response() {
        return response;
    }
    if let Some(response) = status.constraint_refusal_response() {
        return response;
    }
    match (rendezvous, side) {
        (Some(rendezvous), _) => status.to_http_error(
            "pd_rendezvous_failed",
            format!(
                "{worker_name} stream failed: {}; {rendezvous}",
                status.client_message()
            ),
        ),
        (None, Some(side)) if !is_request_timeout(status) => {
            let mut response = side.answer(
                SidePhase::Stream,
                status.http_status(),
                status.client_message(),
            );
            // An answer above the receive bound is as large from any worker: final.
            if is_receive_bound_refusal(status) {
                mark_non_retryable(&mut response);
            }
            mark_error_reason(&mut response, status.error_reason());
            response
        }
        (None, _) => status.to_http_error(
            "worker_stream_failed",
            format!("{worker_name} stream failed: {}", status.client_message()),
        ),
    }
}

/// A failed stream is not marked completed, so its drop aborts it.
async fn collect_stream_responses<S: FanoutChild>(
    stream: &mut S,
    worker_name: &str,
    side: Option<PdSide>,
    prefill: Option<&Arc<dyn Worker>>,
) -> Result<Vec<ProtoGenerateComplete>, Response> {
    let mut all_responses = Vec::new();
    let mut read_any = false;

    while let Some(response) = stream.next_item().await {
        let gen_response = match response {
            Ok(response) => {
                read_any = true;
                response
            }
            Err(status) => {
                let rendezvous = match side {
                    Some(side) => {
                        account_pd_side_failure(side.name(), &status);
                        // Only before anything was read from the decode stream: once a response
                        // came, a chunk included, the sides met.
                        if side == PdSide::Decode && !read_any {
                            dead_rendezvous_of(prefill, &status).await
                        } else {
                            None
                        }
                    }
                    None => None,
                };
                debug!(worker = %worker_name, error = %status, "Worker failure text");
                match &rendezvous {
                    Some(DeadRendezvous(port)) => trace_error!(
                        function = "collect_stream_responses",
                        worker = %worker_name,
                        grpc_code = ?status.code(),
                        error = %LogStatus(&status),
                        prefill = prefill.map_or("none", |prefill| prefill.redacted_url()),
                        bootstrap_host = port.host.as_str(),
                        bootstrap_port = port.port,
                        bootstrap_port_source = port.source.label(),
                        probe_error = %port.error,
                        "Worker stream error, and the prefill side's bootstrap port did not accept \
                         a connection: the sides could not rendezvous"
                    ),
                    None => trace_error!(
                        function = "collect_stream_responses",
                        worker = %worker_name,
                        grpc_code = ?status.code(),
                        error = %LogStatus(&status),
                        "Worker stream error"
                    ),
                }
                let mut failure = stream_failed(side, worker_name, &status, rendezvous.as_ref());
                // The breaker's sample is taken by the dispatch loop through the request's ledger,
                // so a replayed request charges the worker once; the engine's own report is not
                // charged.
                if let Some(worker) = stream.worker() {
                    UpstreamClass::account_collected_failure(worker.as_ref(), &status);
                    if let Some(sample) = status
                        .breaker_status()
                        .filter(|_| !is_the_engines_own_report(&status))
                    {
                        mark_pending_charge(&mut failure, worker, sample);
                    }
                }
                return Err(failure);
            }
        };
        if let ProtoResponseVariant::Complete(complete) = gen_response.into_response() {
            all_responses.push(complete);
        }
    }

    Ok(all_responses)
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/common/response_collection/tests.rs"]
mod tests;
