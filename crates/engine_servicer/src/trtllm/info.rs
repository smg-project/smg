use engine_zmq_adapter::ZmqEngineClient;
use openai_protocol::worker::SchedulerLoadSnapshot;
use smg_grpc_client::trtllm_proto as trt;
use tonic::Status;

use super::{State, HEALTHY};
use crate::{
    load_report::{rank_entries_verified, rank_entry_with_status, RankFigures, Sample},
    load_tracker::LoadEstimate,
    servicer::Shared,
};

pub(super) fn health_check(state: &State) -> trt::HealthCheckResponse {
    trt::HealthCheckResponse {
        status: state.shared.health_message(HEALTHY).to_string(),
    }
}

fn dim<T: TryInto<i32>>(value: T) -> i32 {
    value.try_into().unwrap_or(i32::MAX)
}

fn fact_or(fact: i32, handshake: Option<i32>, fallback: i32) -> i32 {
    if fact > 0 {
        fact
    } else {
        handshake.filter(|&figure| figure > 0).unwrap_or(fallback)
    }
}

pub(super) fn model_info(state: &State) -> trt::GetModelInfoResponse {
    let model = &state.model;
    let window = state
        .shared
        .ready()
        .map(|ready| dim(ready.max_model_len))
        .filter(|&window| window > 0);
    let max_seq_len = fact_or(model.max_seq_len, window, model.max_input_len);
    let max_input_len = fact_or(model.max_input_len, window, max_seq_len);
    trt::GetModelInfoResponse {
        model_id: if model.served_model_name.is_empty() {
            model.model_path.clone()
        } else {
            model.served_model_name.clone()
        },
        max_input_len,
        max_seq_len,
        max_batch_size: model.max_batch_size,
        vocab_size: model.vocab_size,
        hidden_size: model.hidden_size,
        num_layers: model.num_layers,
        num_heads: model.num_heads,
        supported_features: model.supported_features.clone(),
    }
}

pub(super) fn server_info(state: &State) -> trt::GetServerInfoResponse {
    let model = &state.model;
    let ready = state.shared.ready();
    let tensor_parallel_size = fact_or(
        model.tensor_parallel_size,
        ready.map(|r| dim(r.tensor_parallel_size)),
        1,
    );
    let pipeline_parallel_size = fact_or(
        model.pipeline_parallel_size,
        ready.map(|r| dim(r.pipeline_parallel_size)),
        1,
    );
    let context_parallel_size = fact_or(
        model.context_parallel_size,
        ready.map(|r| dim(r.decode_context_parallel_size)),
        1,
    );
    trt::GetServerInfoResponse {
        version: state
            .shared
            .engine_version(&model.trtllm_version, "trtllm-"),
        backend: if model.backend.is_empty() {
            "tensorrt-llm".to_string()
        } else {
            model.backend.clone()
        },
        tensor_parallel_size,
        pipeline_parallel_size,
        context_parallel_size,
        // The product of the launcher's sizes when it reported any; else the
        // handshake's world, else the product of the handshake's sizes.
        world_size: if model.tensor_parallel_size > 0
            || model.pipeline_parallel_size > 0
            || model.context_parallel_size > 0
        {
            world_of(
                tensor_parallel_size,
                pipeline_parallel_size,
                context_parallel_size,
            )
        } else {
            fact_or(
                0,
                ready.map(|r| dim(r.world_size)),
                world_of(
                    tensor_parallel_size,
                    pipeline_parallel_size,
                    context_parallel_size,
                ),
            )
        },
        structural_tag_vocabulary: model.structural_tag_vocabulary.clone(),
        constrained_decoding_start: super::constrained_decoding_start(model).to_string(),
    }
}

fn world_of(tensor: i32, pipeline: i32, context: i32) -> i32 {
    tensor.saturating_mul(pipeline).saturating_mul(context)
}

pub(super) fn loads(state: &State, dp_rank: Option<i32>) -> Result<trt::GetLoadsResponse, Status> {
    let client = state.shared.loads_engine()?;
    let max_running_requests = state
        .shared
        .running_window(state.model.max_running_requests);
    let ranks = crate::kv_events::RankLoads::managed_ranks(state);
    let (loads, _, dp_rank_count_verified) = rank_entries_verified(
        client.get_loads(),
        |rank| state.shared.kv_capacity_tokens_for_rank(rank),
        &ranks,
        dp_rank,
        |load, figures| reported_entry(&state.shared, load, figures, max_running_requests),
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
    Ok(trt::GetLoadsResponse {
        timestamp: chrono::Utc::now().to_rfc3339(),
        version: state
            .shared
            .engine_version(&state.model.trtllm_version, "trtllm-"),
        dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
        loads,
        dp_rank_count_verified,
    })
}

/// A `dp_rank` of `None` selects the first rank in `ranks` (`0` if empty); an unreported rank
/// outside `ranks` (or a negative rank) has no entry. Callers filter disconnected engines.
pub(super) fn rank_load_with_status(
    shared: &Shared,
    client: &ZmqEngineClient,
    max_running_requests: i32,
    ranks: &[i32],
    dp_rank: Option<i32>,
) -> Option<(trt::SchedulerLoad, Sample)> {
    let max_running_requests = shared.running_window(max_running_requests);
    rank_entry_with_status(
        |index| crate::load_report::client_sample(client, index),
        |rank| shared.kv_capacity_tokens_for_rank(rank),
        ranks,
        dp_rank,
        |sample, figures| reported_entry(shared, &sample.snapshot, figures, max_running_requests),
        |rank, max_total_num_tokens| {
            unreported_entry(shared, rank, max_running_requests, max_total_num_tokens)
        },
    )
}

fn entry(
    figures: &RankFigures,
    max_running_requests: i32,
    estimate: LoadEstimate,
    is_placeholder: bool,
) -> trt::SchedulerLoad {
    trt::SchedulerLoad {
        dp_rank: figures.dp_rank,
        is_placeholder,
        num_running_reqs: figures.running,
        num_waiting_reqs: figures.waiting,
        num_total_reqs: figures.total,
        num_used_tokens: figures.used_tokens,
        max_total_num_tokens: figures.max_total_num_tokens,
        token_usage: figures.usage,
        utilization: figures.usage,
        max_running_requests,
        num_waiting_uncached_tokens: estimate.queued_token_work,
        gen_throughput: estimate.gen_throughput,
        prefill_throughput: estimate.prefill_throughput,
        cache_hit_rate: estimate.cache_hit_rate,
    }
}

fn reported_entry(
    shared: &Shared,
    load: &SchedulerLoadSnapshot,
    figures: &RankFigures,
    max_running_requests: i32,
) -> trt::SchedulerLoad {
    entry(
        figures,
        max_running_requests,
        shared.loads.estimate(load.dp_rank, load.num_waiting_reqs),
        false,
    )
}

fn unreported_entry(
    shared: &Shared,
    dp_rank: i32,
    max_running_requests: i32,
    max_total_num_tokens: i32,
) -> trt::SchedulerLoad {
    let zero = RankFigures {
        dp_rank,
        running: 0,
        waiting: 0,
        total: 0,
        used_tokens: 0,
        max_total_num_tokens,
        usage: 0.0,
    };
    entry(
        &zero,
        max_running_requests,
        shared.loads.estimate(dp_rank, i32::MAX),
        true,
    )
}
