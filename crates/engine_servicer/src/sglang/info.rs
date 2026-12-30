use std::{sync::Arc, time::Duration};

use engine_zmq_adapter::ZmqEngineClient;
use futures::StreamExt;
use openai_protocol::worker::SchedulerLoadSnapshot;
use prost_types::Timestamp;
use smg_grpc_client::{media_identity::sglang as contract, sglang_proto as sg};
use tonic::Status;

use super::{embed, generate, State};
use crate::{
    health_probe::{self, Verdict},
    load_report::{mean, rank_entries_verified, rank_entry_with_status, RankFigures, Sample},
    proto_json::{insert_capacity, struct_from_json},
    servicer::{proto_token_ids, RequestOrigin},
};

const PASSED: &str = "Health check passed";

/// A disaggregated role answers shallow: its requests pair with a peer, so a lone probe would not
/// reach the scheduler.
pub(super) async fn health_check(state: &Arc<State>) -> sg::HealthCheckResponse {
    health_check_with(state, state.health_probe_timeout).await
}

pub(super) async fn health_check_with(
    state: &Arc<State>,
    timeout: Duration,
) -> sg::HealthCheckResponse {
    if !state.shared.is_serving() {
        return sg::HealthCheckResponse {
            healthy: false,
            message: state.shared.health_message(PASSED).to_string(),
        };
    }
    if state.prepared.get().is_some_and(|runtime| !runtime.ready()) {
        return sg::HealthCheckResponse {
            healthy: false,
            message: "prepared runtime unhealthy or quarantined".to_string(),
        };
    }
    if health_probe::disaggregated_role(&state.model.server_args_json) {
        return sg::HealthCheckResponse {
            healthy: true,
            message: health_probe::SHALLOW_MESSAGE.to_string(),
        };
    }
    let client = match state.shared.engine() {
        Ok(client) => client,
        Err(status) => {
            return sg::HealthCheckResponse {
                healthy: false,
                message: status.message().to_string(),
            }
        }
    };
    // Boxed, the whole-generate probe leaves the health check's future small.
    let probe = Box::pin(probe(state));
    let verdict = health_probe::run(timeout, || client.last_output_at(), probe).await;
    sg::HealthCheckResponse {
        healthy: verdict.healthy(),
        message: match verdict {
            Verdict::Passed => PASSED.to_string(),
            Verdict::Failed => "Health check probe failed".to_string(),
            Verdict::TimedOut => format!("Health check timeout after {}s", timeout.as_secs()),
        },
    }
}

/// Dropping the probe before its output aborts the request on the scheduler; it counts neither as a
/// client's request nor as load.
async fn probe(state: &Arc<State>) -> Result<(), Status> {
    let request_id = health_probe::probe_request_id();
    let tokenized = Some(sg::TokenizedInput {
        input_ids: vec![0],
        original_text: String::new(),
    });
    if !state.model.is_generation {
        let request = sg::EmbedRequest {
            request_id,
            tokenized,
            ..Default::default()
        };
        return embed::embed(state, request).await.map(|_| ());
    }
    let request = sg::GenerateRequest {
        request_id,
        tokenized,
        sampling_params: Some(sg::SamplingParams {
            max_new_tokens: Some(1),
            temperature: 0.0,
            ..Default::default()
        }),
        logprob_start_len: -1,
        stream: false,
        ..Default::default()
    };
    let mut stream = generate::generate(state, request, None, RequestOrigin::HealthProbe).await?;
    match stream.next().await {
        Some(Ok(_)) => Ok(()),
        Some(Err(status)) => Err(status),
        None => Err(Status::internal(
            "the probe's stream ended without an output",
        )),
    }
}

pub(super) fn model_info(state: &State) -> sg::GetModelInfoResponse {
    let model = &state.model;
    let max_context_length = state.shared.context_window(model.max_context_length);
    let max_req_input_len = if model.max_req_input_len > 0 {
        model.max_req_input_len
    } else {
        max_context_length
    };
    sg::GetModelInfoResponse {
        model_path: model.model_path.clone(),
        tokenizer_path: model.tokenizer_path.clone(),
        is_generation: model.is_generation,
        preferred_sampling_params: model.preferred_sampling_params.clone(),
        weight_version: model.weight_version.clone(),
        served_model_name: model.served_model_name.clone(),
        max_context_length,
        vocab_size: model.vocab_size,
        supports_vision: model.supports_vision,
        model_type: model.model_type.clone(),
        eos_token_ids: proto_token_ids(&model.eos_token_ids),
        pad_token_id: model.pad_token_id,
        bos_token_id: model.bos_token_id,
        max_req_input_len,
        architectures: model.architectures.clone(),
        id2label_json: model.id2label_json.clone(),
        num_labels: model.num_labels,
        default_sampling_params_json: model.default_sampling_params_json.clone(),
    }
}

pub(super) fn server_info(state: &State) -> sg::GetServerInfoResponse {
    let model = &state.model;
    let ready = state.shared.ready();
    let max_total_num_tokens = state.shared.kv_capacity_tokens();
    let mut server_args = struct_from_json(&model.server_args_json);
    server_args.fields.remove("supports_thinking_token_budget");
    if state
        .shared
        .engine()
        .is_ok_and(ZmqEngineClient::sglang_supports_thinking_budget)
    {
        server_args.fields.insert(
            "supports_thinking_token_budget".into(),
            prost_types::Value {
                kind: Some(prost_types::value::Kind::BoolValue(true)),
            },
        );
    }

    if let Some(config) = &state.managed_config {
        let managed_ready = state.prepared.get().is_some_and(|runtime| runtime.ready());
        let mut capability = config.capabilities(managed_ready);
        capability.supported_layouts = if state
            .shared
            .engine()
            .is_ok_and(|client| client.ranks_support_compact_managed_layout())
        {
            vec![
                smg_grpc_client::sglang_managed::LAYOUT.into(),
                smg_grpc_client::sglang_managed::LAYOUT_COMPACT.into(),
            ]
        } else {
            Vec::new()
        };
        for (key, value) in [
            (
                "sglang_prepared",
                serde_json::to_string(&capability).unwrap_or_default(),
            ),
            (
                "sglang_prepared_key",
                smg_grpc_client::sglang_managed::prepared_pairing_key(&capability),
            ),
        ] {
            server_args.fields.insert(
                key.into(),
                prost_types::Value {
                    kind: Some(prost_types::value::Kind::StringValue(value)),
                },
            );
        }
    }
    // The servicer writes the key itself because the launcher's package has its own version.
    server_args
        .fields
        .extend([engine_zmq_adapter::cache_partition_fields_arg()]);
    if state.media.is_some() {
        for (key, value) in [
            ("mm_processor", "smg"),
            ("mm_media_ref_schemes", "http,https,data"),
        ] {
            server_args.fields.insert(
                key.to_string(),
                prost_types::Value {
                    kind: Some(prost_types::value::Kind::StringValue(value.to_string())),
                },
            );
        }
    }
    if let Some(key) = super::media_identity::key(state) {
        server_args.fields.insert(
            contract::LABEL.to_string(),
            prost_types::Value {
                kind: Some(prost_types::value::Kind::StringValue(key.to_string())),
            },
        );
    }
    let mut scheduler_info = struct_from_json(&model.scheduler_info_json);
    if let Some(ready) = ready {
        insert_capacity(
            &mut scheduler_info,
            max_total_num_tokens,
            ready.block_size,
            state.shared.running_window(model.max_running_requests),
        );
    }
    sg::GetServerInfoResponse {
        server_args: Some(server_args),
        scheduler_info: Some(scheduler_info),
        active_requests: i32::try_from(state.shared.registry.len()).unwrap_or(i32::MAX),
        is_paused: false,
        last_receive_timestamp: 0.0,
        uptime_seconds: state.shared.started.elapsed().as_secs_f64(),
        sglang_version: state
            .shared
            .engine_version(&model.sglang_version, "sglang-"),
        // The Router strips this label; the two implementations are not told apart by it.
        server_type: "grpc".to_string(),
        start_time: Some(Timestamp::from(state.shared.started_at)),
        max_total_num_tokens,
    }
}

pub(super) fn loads(state: &State, dp_rank: Option<i32>) -> Result<sg::GetLoadsResponse, Status> {
    let client = state.shared.loads_engine()?;
    let ranks = crate::kv_events::RankLoads::managed_ranks(state);
    let (mut loads, aggregate, dp_rank_count_verified) = rank_entries_verified(
        client.get_loads(),
        |rank| state.shared.kv_capacity_tokens_for_rank(rank),
        &ranks,
        dp_rank,
        |load, figures| reported_entry(state, load, figures),
        |dp_rank, max_total_num_tokens| unreported_entry(state, dp_rank, max_total_num_tokens),
    );
    if let Some(realtime) = state.shared.realtime_load() {
        for entry in &mut loads {
            crate::realtime::append_load_values(&mut entry.values, &realtime);
        }
    }
    if !client.is_alive() {
        return Err(Status::unavailable("engine is not alive"));
    }
    let aggregate = sg::AggregateMetrics {
        total_running_reqs: aggregate.running,
        total_waiting_reqs: aggregate.waiting,
        total_reqs: aggregate.total,
        avg_token_usage: aggregate.avg_usage,
        avg_throughput: mean(loads.iter().map(|load| load.gen_throughput)),
        avg_utilization: mean(loads.iter().map(|load| load.utilization)),
    };
    Ok(sg::GetLoadsResponse {
        timestamp: chrono::Utc::now().to_rfc3339(),
        version: state
            .shared
            .engine_version(&state.model.sglang_version, "sglang-"),
        dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
        loads,
        aggregate: Some(aggregate),
        dp_rank_count_verified,
    })
}

/// `None` names the answer's first entry, its lowest managed rank; an unmanaged rank has none.
pub(super) fn rank_load_with_status(
    state: &State,
    dp_rank: Option<i32>,
) -> Option<(sg::SchedulerLoad, Sample)> {
    let client = state.shared.live_engine().ok()?;
    let ranks = crate::kv_events::RankLoads::managed_ranks(state);
    rank_entry_with_status(
        |index| crate::load_report::client_sample(client, index),
        |rank| state.shared.kv_capacity_tokens_for_rank(rank),
        &ranks,
        dp_rank,
        |sample, figures| reported_entry(state, &sample.snapshot, figures),
        |rank, max_total_num_tokens| unreported_entry(state, rank, max_total_num_tokens),
    )
}

fn reported_entry(
    state: &State,
    load: &SchedulerLoadSnapshot,
    figures: &RankFigures,
) -> sg::SchedulerLoad {
    let estimate = state
        .shared
        .loads
        .estimate(load.dp_rank, load.num_waiting_reqs);
    sg::SchedulerLoad {
        dp_rank: figures.dp_rank,
        is_placeholder: false,
        num_running_reqs: figures.running,
        num_waiting_reqs: figures.waiting,
        num_total_reqs: figures.total,
        num_used_tokens: figures.used_tokens,
        max_total_num_tokens: figures.max_total_num_tokens,
        max_running_requests: state.rank_window(figures.dp_rank),
        token_usage: figures.usage,
        active_token_usage: load.active_token_usage,
        utilization: figures.usage,
        num_waiting_uncached_tokens: estimate.queued_token_work,
        gen_throughput: estimate.gen_throughput,
        prefill_throughput: estimate.prefill_throughput,
        cache_hit_rate: estimate.cache_hit_rate,
        ..Default::default()
    }
}

fn unreported_entry(state: &State, dp_rank: i32, max_total_num_tokens: i32) -> sg::SchedulerLoad {
    let estimate = state.shared.loads.estimate(dp_rank, i32::MAX);
    sg::SchedulerLoad {
        is_placeholder: true,
        dp_rank,
        max_running_requests: state.rank_window(dp_rank),
        max_total_num_tokens,
        num_waiting_uncached_tokens: estimate.queued_token_work,
        gen_throughput: estimate.gen_throughput,
        prefill_throughput: estimate.prefill_throughput,
        cache_hit_rate: estimate.cache_hit_rate,
        ..Default::default()
    }
}
