use std::{sync::Arc, time::Duration};

use engine_zmq_adapter::ZmqEngineClient;
use futures::StreamExt;
use openai_protocol::worker::SchedulerLoadSnapshot;
use prost_types::Timestamp;
use rustc_hash::FxHashMap;
use smg_grpc_client::tokenspeed_proto as ts;
use tonic::Status;

use super::{generate, State};
use crate::{
    health_probe::{self, Verdict},
    load_report::{mean, rank_entries_verified, rank_entry_with_status, RankFigures, Sample},
    proto_json::{insert_capacity, struct_from_json, value_from_json},
    servicer::{proto_token_ids, RequestOrigin, Shared},
};

/// What `HealthCheck` says of a scheduler that answered the probe, or pushed anything
/// while it was out (the Python servicer's words).
const PASSED: &str = "Health check passed";

/// A disaggregated role answers shallow, as the Python servicer does: its requests pair with a
/// peer, so a lone probe would not reach the scheduler.
pub(super) async fn health_check(state: &Arc<State>) -> ts::HealthCheckResponse {
    health_check_with(state, state.health_probe_timeout).await
}

pub(super) async fn health_check_with(
    state: &Arc<State>,
    timeout: Duration,
) -> ts::HealthCheckResponse {
    if !state.shared.is_serving() {
        return ts::HealthCheckResponse {
            healthy: false,
            message: state.shared.health_message(PASSED).to_string(),
        };
    }
    if health_probe::disaggregated_role(&state.model.server_args_json) {
        return ts::HealthCheckResponse {
            healthy: true,
            message: health_probe::SHALLOW_MESSAGE.to_string(),
        };
    }
    let client = match state.shared.engine() {
        Ok(client) => client,
        Err(status) => {
            return ts::HealthCheckResponse {
                healthy: false,
                message: status.message().to_string(),
            }
        }
    };
    let verdict = health_probe::run(timeout, || client.last_output_at(), probe(state)).await;
    ts::HealthCheckResponse {
        healthy: verdict.healthy(),
        message: match verdict {
            Verdict::Passed => PASSED.to_string(),
            Verdict::Failed => "Scheduler returned no output".to_string(),
            Verdict::TimedOut => format!("Health check timeout after {}s", timeout.as_secs()),
        },
    }
}

/// Dropping the probe before its output aborts the request on the scheduler.
async fn probe(state: &Arc<State>) -> Result<(), Status> {
    let request = ts::GenerateRequest {
        request_id: health_probe::probe_request_id(),
        tokenized: Some(ts::TokenizedInput {
            input_ids: vec![0],
            original_text: String::new(),
        }),
        sampling_params: Some(ts::SamplingParams {
            max_new_tokens: Some(1),
            temperature: Some(0.0),
            ..Default::default()
        }),
        stream: false,
        ..Default::default()
    };
    let mut stream = generate::generate(state, request, RequestOrigin::HealthProbe).await?;
    match stream.next().await {
        Some(Ok(_)) => Ok(()),
        Some(Err(status)) => Err(status),
        None => Err(Status::internal(
            "the probe's stream ended without an output",
        )),
    }
}

pub(super) fn model_info(state: &State) -> ts::GetModelInfoResponse {
    let model = &state.model;
    let max_context_length = state.shared.context_window(model.max_context_length);
    let max_req_input_len = if model.max_req_input_len > 0 {
        model.max_req_input_len
    } else {
        max_context_length
    };
    ts::GetModelInfoResponse {
        model_path: model.model_path.clone(),
        tokenizer_path: model.tokenizer_path.clone(),
        served_model_name: model.served_model_name.clone(),
        model_type: model.model_type.clone(),
        architectures: model.architectures.clone(),
        max_context_length,
        max_req_input_len,
        vocab_size: model.vocab_size,
        eos_token_ids: proto_token_ids(&model.eos_token_ids),
        pad_token_id: model.pad_token_id,
        bos_token_id: model.bos_token_id,
        weight_version: model.weight_version.clone(),
        default_sampling_params_json: model.default_sampling_params_json.clone(),
        supports_vision: model.supports_vision,
        supports_multimodal: model.supports_multimodal,
        supported_modalities: model.supported_modalities.clone(),
        model_dtype: model.model_dtype.clone(),
        multimodal_encoder_dtype: model.multimodal_encoder_dtype.clone(),
    }
}

pub(super) fn server_info(state: &State) -> ts::GetServerInfoResponse {
    let model = &state.model;
    let ready = state.shared.ready();
    let max_total_num_tokens = state.shared.kv_capacity_tokens();
    let mut scheduler_info = struct_from_json(&model.scheduler_info_json);
    if let Some(ready) = ready {
        let client = state.shared.engine.client.get();
        let epochs = client
            .map(ZmqEngineClient::cache_trace_epochs)
            .unwrap_or_default();
        let mut report = |key: &str, value: serde_json::Value| {
            let fields = &mut scheduler_info.fields;
            fields.insert(key.to_string(), value_from_json(value));
        };
        report("cache_trace_epochs", epochs.into());
        if let Some((endpoints, identity)) = client.and_then(ZmqEngineClient::peer_prefix) {
            report("peer_prefix_endpoints", endpoints.into());
            report("peer_prefix_identity", identity.into());
        } else if client.is_some_and(handshake_reported_peer_prefix) {
            scheduler_info.fields.remove("peer_prefix_endpoints");
            scheduler_info.fields.remove("peer_prefix_identity");
        }
        insert_capacity(
            &mut scheduler_info,
            max_total_num_tokens,
            ready.block_size,
            state.shared.running_window(model.max_running_requests),
        );
    } else {
        scheduler_info.fields.remove("peer_prefix_endpoints");
        scheduler_info.fields.remove("peer_prefix_identity");
    }
    let version = state
        .shared
        .engine_version(&model.tokenspeed_version, "tokenspeed-");
    ts::GetServerInfoResponse {
        server_args: Some(struct_from_json(&model.server_args_json)),
        scheduler_info: Some(scheduler_info),
        active_requests: i32::try_from(state.shared.registry.len()).unwrap_or(i32::MAX),
        is_paused: false,
        uptime_seconds: state.shared.started.elapsed().as_secs_f64(),
        max_total_num_tokens,
        tokenspeed_version: version,
        start_time: Some(Timestamp::from(state.shared.started_at)),
        constrained_decoding: model.constrained_decoding.clone(),
    }
}

fn handshake_reported_peer_prefix(client: &ZmqEngineClient) -> bool {
    client.engines().iter().any(|engine| {
        engine.ready_response.peer_prefix_endpoint.is_some()
            || engine.ready_response.peer_prefix_identity.is_some()
    })
}

pub(super) fn loads(state: &State, dp_rank: Option<i32>) -> Result<ts::GetLoadsResponse, Status> {
    let client = state.shared.loads_engine()?;
    if state.encode_role.is_some() {
        // An encode worker has no scheduler, so it answers as the Python servicer does: no rank, an
        // empty aggregate.
        return Ok(ts::GetLoadsResponse {
            timestamp: chrono::Utc::now().to_rfc3339(),
            version: "tokenspeed".to_string(),
            dp_rank_count: 0,
            loads: Vec::new(),
            aggregate: Some(ts::AggregateMetrics::default()),
            dp_rank_count_verified: false,
        });
    }
    let max_running_requests = state
        .shared
        .running_window(state.model.max_running_requests);
    let ranks = crate::kv_events::RankLoads::managed_ranks(state);
    let observed = client.rank_loads_by_rank();
    let waiting = waiting_by_rank(
        observed
            .loads
            .iter()
            .map(|row| (row.snapshot.dp_rank, row.waiting_uncached_tokens)),
    );
    let mut snapshot = observed.into_worker_load_response();
    let now = std::time::Instant::now();
    for load in &mut snapshot.loads {
        if let Some(sampled_at) = load.sampled_at {
            load.rebase_prefill_work(sampled_at, now);
        }
    }
    let (loads, aggregate, dp_rank_count_verified) = rank_entries_verified(
        snapshot,
        |rank| state.shared.kv_capacity_tokens_for_rank(rank),
        &ranks,
        dp_rank,
        |load, figures| {
            let waiting = waiting.get(&load.dp_rank).copied();
            reported_entry_for_shared(&state.shared, load, figures, max_running_requests, waiting)
        },
        |dp_rank, max_total_num_tokens| {
            unreported_entry(
                &state.shared,
                dp_rank,
                max_running_requests,
                max_total_num_tokens,
            )
        },
    );
    if !client.is_alive() {
        return Err(Status::unavailable("engine is not alive"));
    }
    let aggregate = ts::AggregateMetrics {
        total_running_reqs: aggregate.running,
        total_waiting_reqs: aggregate.waiting,
        total_reqs: aggregate.total,
        avg_token_usage: aggregate.avg_usage,
        avg_throughput: mean(loads.iter().map(|load| load.gen_throughput)),
        avg_utilization: mean(loads.iter().map(|load| load.utilization)),
    };
    Ok(ts::GetLoadsResponse {
        timestamp: chrono::Utc::now().to_rfc3339(),
        version: "tokenspeed".to_string(),
        dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
        loads,
        aggregate: Some(aggregate),
        dp_rank_count_verified,
    })
}

/// `None` selects the first rank in `ranks` (`0` if empty); an unreported rank outside `ranks`
/// (or a negative rank) has no entry. Callers filter disconnected engines and encode workers.
pub(super) fn rank_load_for_shared(
    shared: &Shared,
    client: &ZmqEngineClient,
    max_running_requests: i32,
    ranks: &[i32],
    dp_rank: Option<i32>,
) -> Option<(ts::SchedulerLoad, Sample)> {
    let max_running_requests = shared.running_window(max_running_requests);
    rank_entry_with_status(
        |rank| crate::load_report::client_sample(client, rank),
        |rank| shared.kv_capacity_tokens_for_rank(rank),
        ranks,
        dp_rank,
        |sample, figures| {
            let (load, waiting) = (&sample.snapshot, sample.waiting_uncached_tokens);
            reported_entry_for_shared(shared, load, figures, max_running_requests, waiting)
        },
        |rank, max_total_num_tokens| {
            unreported_entry(shared, rank, max_running_requests, max_total_num_tokens)
        },
    )
}

#[cfg(test)]
pub(super) fn rank_load_with_status(
    state: &State,
    dp_rank: Option<i32>,
) -> Option<(ts::SchedulerLoad, Sample)> {
    let client = state.shared.live_engine().ok()?;
    if state.encode_role.is_some() {
        return None;
    }
    let ranks = crate::kv_events::RankLoads::managed_ranks(state);
    rank_load_for_shared(
        &state.shared,
        client,
        state.model.max_running_requests,
        &ranks,
        dp_rank,
    )
}

/// Engine-reported queued work takes precedence over the servicer's
/// estimate, including a reported zero.
fn reported_entry_for_shared(
    shared: &Shared,
    load: &SchedulerLoadSnapshot,
    figures: &RankFigures,
    max_running_requests: i32,
    waiting_uncached_tokens: Option<u64>,
) -> ts::SchedulerLoad {
    let estimate = shared.loads.estimate(load.dp_rank, load.num_waiting_reqs);
    ts::SchedulerLoad {
        dp_rank: figures.dp_rank,
        is_placeholder: false,
        num_running_reqs: figures.running,
        num_waiting_reqs: figures.waiting,
        num_total_reqs: figures.total,
        num_used_tokens: figures.used_tokens,
        max_total_num_tokens: figures.max_total_num_tokens,
        max_running_requests,
        token_usage: figures.usage,
        utilization: figures.usage,
        // The direct TokenSpeed wire reports active pages, excluding retained cache, unlike the
        // Python legacy GetLoad projection.
        active_token_usage: Some(load.active_token_usage.unwrap_or(figures.usage)),
        num_resident_tokens: load.num_resident_tokens,
        estimated_running_prefill_tokens: load.estimated_running_prefill_tokens,
        estimated_prefill_token_rate: load.estimated_prefill_token_rate,
        num_waiting_uncached_tokens: waiting_uncached_tokens
            .map_or(estimate.queued_token_work, |tokens| {
                i32::try_from(tokens).unwrap_or(i32::MAX)
            }),
        gen_throughput: estimate.gen_throughput,
        prefill_throughput: estimate.prefill_throughput,
        cache_hit_rate: estimate.cache_hit_rate,
        ..Default::default()
    }
}

#[cfg(test)]
pub(super) fn reported_entry(
    state: &State,
    load: &SchedulerLoadSnapshot,
    figures: &RankFigures,
    max_running_requests: i32,
    waiting_uncached_tokens: Option<u64>,
) -> ts::SchedulerLoad {
    reported_entry_for_shared(
        &state.shared,
        load,
        figures,
        max_running_requests,
        waiting_uncached_tokens,
    )
}

fn waiting_by_rank(rows: impl IntoIterator<Item = (i32, Option<u64>)>) -> FxHashMap<i32, u64> {
    let mut waiting = FxHashMap::default();
    for (rank, tokens) in rows {
        if rank < 0 {
            continue;
        }
        match tokens {
            Some(tokens) => {
                waiting.insert(rank, tokens);
            }
            None => {
                waiting.remove(&rank);
            }
        }
    }
    waiting
}

fn unreported_entry(
    shared: &Shared,
    dp_rank: i32,
    max_running_requests: i32,
    max_total_num_tokens: i32,
) -> ts::SchedulerLoad {
    let estimate = shared.loads.estimate(dp_rank, i32::MAX);
    ts::SchedulerLoad {
        is_placeholder: true,
        dp_rank,
        max_running_requests,
        max_total_num_tokens,
        num_waiting_uncached_tokens: estimate.queued_token_work,
        gen_throughput: estimate.gen_throughput,
        prefill_throughput: estimate.prefill_throughput,
        cache_hit_rate: estimate.cache_hit_rate,
        ..Default::default()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tokenspeed/info/waiting_by_rank_tests.rs"]
mod waiting_by_rank_tests;
