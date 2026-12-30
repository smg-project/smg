use std::{sync::Arc, time::Duration};

use engine_zmq_adapter::ZmqDialect;
use openai_protocol::worker::SchedulerLoadSnapshot;
use smg_grpc_client::vllm_proto as vllm;
use tonic::Status;
use tracing::info;

use super::{State, HEALTHY, SERVER_TYPE};
use crate::{
    load_report::{rank_entries_verified, rank_entry_with_status, RankFigures, Sample},
    servicer::proto_token_ids,
};

pub(super) const STATS_INTERVAL: Duration = Duration::from_secs(10);

pub(super) async fn log_engine_stats(state: Arc<State>) {
    let mut ticker = tokio::time::interval(STATS_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let (mut last_prompt, mut last_generation) = (0u64, 0u64);
    let mut idle_logged = false;
    loop {
        ticker.tick().await;
        let Some(client) = state.shared.engine.client.get() else {
            continue;
        };
        for (engine_index, transfers) in client.take_kv_transfer() {
            info!(engine_index, "KV Transfer metrics: {}", transfers.summary());
        }
        let prompt = state.shared.metrics.prompt_tokens_total();
        let generation = state.shared.metrics.generation_tokens_total();
        let prompt_delta = prompt.saturating_sub(last_prompt);
        let generation_delta = generation.saturating_sub(last_generation);
        (last_prompt, last_generation) = (prompt, generation);
        let loads = client.get_loads();
        let running: i64 = loads
            .loads
            .iter()
            .map(|load| i64::from(load.num_running_reqs))
            .sum();
        let waiting: i64 = loads
            .loads
            .iter()
            .map(|load| i64::from(load.num_waiting_reqs))
            .sum();
        let kv_usage = loads
            .loads
            .iter()
            .map(|load| load.token_usage)
            .fold(0.0_f64, f64::max);
        let idle = prompt_delta == 0 && generation_delta == 0 && running == 0 && waiting == 0;
        if idle && idle_logged {
            continue;
        }
        idle_logged = idle;
        let secs = STATS_INTERVAL.as_secs_f64();
        info!(
            "Avg prompt throughput: {:.1} tokens/s, Avg generation throughput: {:.1} tokens/s, \
             Running: {running} reqs, Waiting: {waiting} reqs, GPU KV cache usage: {:.1}%",
            prompt_delta as f64 / secs,
            generation_delta as f64 / secs,
            kv_usage * 100.0
        );
    }
}

pub(super) fn health_check(state: &State) -> vllm::HealthCheckResponse {
    vllm::HealthCheckResponse {
        healthy: state.shared.is_serving(),
        message: state.shared.health_message(HEALTHY).to_string(),
    }
}

pub(super) fn model_info(state: &State) -> vllm::GetModelInfoResponse {
    let model = &state.model;
    let max_context_length = state.shared.context_window(model.max_context_length);
    vllm::GetModelInfoResponse {
        model_path: model.model_path.clone(),
        is_generation: model.is_generation,
        max_context_length,
        vocab_size: model.vocab_size,
        supports_vision: model.supports_vision,
        served_model_name: model.served_model_name.clone(),
        tokenizer_path: model.tokenizer_path.clone(),
        model_type: model.model_type.clone(),
        architectures: model.architectures.clone(),
        eos_token_ids: proto_token_ids(&model.eos_token_ids),
        pad_token_id: model.pad_token_id,
        bos_token_id: model.bos_token_id,
        max_req_input_len: i32::try_from(max_context_length).unwrap_or(i32::MAX),
        default_sampling_params_json: model.default_sampling_params_json.clone(),
    }
}

pub(super) async fn server_info(state: &State) -> vllm::GetServerInfoResponse {
    let mut info = server_facts(state);
    // Advertised only while the backend answers and the engine takes multimodal input (a
    // `--language-model-only` engine must not draw media references).
    if let Some(gate) = state.media.as_ref() {
        if state.model.supports_vision && gate.processor.probe().await {
            info.mm_processor = gate.processor.name().to_string();
            info.mm_media_ref_schemes = gate.processor.schemes();
            info.mm_processor_source = gate.processor.source().to_string();
            info.mm_item_hints = gate.processor.applies_item_hints();
            info.mm_item_detail = gate.processor.applies_item_detail();
        }
    }
    info
}

fn server_facts(state: &State) -> vllm::GetServerInfoResponse {
    let ready = state.shared.ready();
    // The connected engines, as `GetLoads` counts them, not the handshake's figure.
    let data_parallel_size =
        i32::try_from(state.shared.rank_count(state.model.data_parallel_size)).unwrap_or(i32::MAX);
    let model = &state.model;
    let block_size = ready
        .map(|ready| i32::try_from(ready.block_size).unwrap_or(i32::MAX))
        .filter(|&size| size > 0)
        .unwrap_or(model.block_size);
    // Model dtype is the launcher's label (`torch.bfloat16`, the spelling PD pairing compares); the
    // handshake's short form is only a fallback.
    let model_dtype = Some(model.model_dtype.clone())
        .filter(|dtype| !dtype.is_empty())
        .or_else(|| ready.map(|ready| ready.dtype.as_str().to_string()))
        .unwrap_or_default();
    vllm::GetServerInfoResponse {
        active_requests: state.active_requests(),
        uptime_seconds: state.shared.started.elapsed().as_secs_f64(),
        server_type: SERVER_TYPE.to_string(),
        data_parallel_size,
        kv_connector: model.kv_connector.clone(),
        kv_role: model.kv_role.clone(),
        kv_engine_id: model.kv_engine_id.clone(),
        supports_ec_transfer: model.supports_ec_transfer,
        ec_connector: model.ec_connector.clone(),
        ec_role: model.ec_role.clone(),
        ec_zmq_addrs: model.ec_zmq_addrs.clone(),
        kv_cache_dtype: model.kv_cache_dtype.clone(),
        attention_backend: model.attention_backend.clone(),
        pairing_protocol: model.pairing_protocol.clone(),
        block_size,
        multimodal_encoder_dtype: match model_dtype.strip_prefix("torch.").unwrap_or(&model_dtype) {
            dtype @ ("float32" | "float16" | "bfloat16") => dtype.to_string(),
            _ => String::new(),
        },
        model_dtype,
        shm_namespace_id: model.shm_namespace_id.clone(),
        mm_device_do_normalize: model.mm_device_do_normalize,
        mm_item_limits: model.mm_item_limits.clone(),
        mm_encoder_budget: model.mm_encoder_budget,
        max_num_seqs: state.shared.running_window(model.max_num_seqs),
        engine_reasoning_parser: model.engine_reasoning_parser.clone(),
        supports_thinking_token_budget: model.supports_thinking_token_budget,
        constrained_decoding_start: model.constrained_decoding_start.clone(),
        structural_tag_vocabulary: model.structural_tag_vocabulary.clone(),
        // The cache partition fields the adapter's translation reads.
        cache_partition_fields: ZmqDialect::Vllm
            .cache_partition_fields()
            .unwrap_or_default()
            .to_string(),
        ..Default::default()
    }
}

fn reported_entry(
    state: &State,
    load: &SchedulerLoadSnapshot,
    figures: &RankFigures,
    max_running_requests: i32,
) -> vllm::SchedulerLoad {
    let estimate = state
        .shared
        .loads
        .estimate(load.dp_rank, load.num_waiting_reqs);
    vllm::SchedulerLoad {
        dp_rank: figures.dp_rank,
        is_placeholder: false,
        num_running_reqs: figures.running,
        num_waiting_reqs: figures.waiting,
        num_total_reqs: figures.total,
        num_used_tokens: figures.used_tokens,
        token_usage: figures.usage,
        active_token_usage: load.active_token_usage,
        utilization: figures.usage,
        max_running_requests,
        max_total_num_tokens: figures.max_total_num_tokens,
        num_waiting_uncached_tokens: estimate.queued_token_work,
        gen_throughput: estimate.gen_throughput,
        prefill_throughput: estimate.prefill_throughput,
        cache_hit_rate: estimate.cache_hit_rate,
        values: Vec::new(),
    }
}

/// The engine has not reported its waiting count yet, so every submitted, unstarted request counts
/// as waiting; the Router reads an empty list as no report at all.
fn unreported_entry(
    state: &State,
    dp_rank: i32,
    max_running_requests: i32,
    max_total_num_tokens: i32,
) -> vllm::SchedulerLoad {
    let estimate = state.shared.loads.estimate(dp_rank, i32::MAX);
    vllm::SchedulerLoad {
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

pub(super) fn loads(state: &State, dp_rank: Option<i32>) -> Result<vllm::GetLoadsResponse, Status> {
    let client = state.shared.loads_engine()?;
    let ready = client.ready_response();
    let max_running_requests = state.shared.running_window(state.model.max_num_seqs);
    let ranks = crate::kv_events::RankLoads::managed_ranks(state);
    let (mut loads, _, dp_rank_count_verified) = rank_entries_verified(
        client.get_loads(),
        |rank| state.shared.kv_capacity_tokens_for_rank(rank),
        &ranks,
        dp_rank,
        |load, figures| reported_entry(state, load, figures, max_running_requests),
        |dp_rank, max_total_num_tokens| {
            unreported_entry(state, dp_rank, max_running_requests, max_total_num_tokens)
        },
    );
    if let Some(realtime) = state.shared.realtime_load() {
        for entry in &mut loads {
            crate::realtime::append_load_values(&mut entry.values, &realtime);
        }
    }
    if !client.is_alive() {
        return Err(Status::unavailable("engine is not alive"));
    }
    let dp_rank_count = i32::try_from(loads.len()).unwrap_or(i32::MAX);
    Ok(vllm::GetLoadsResponse {
        timestamp: chrono::Utc::now().to_rfc3339(),
        version: ready
            .map(|ready| ready.vllm_version.clone())
            .filter(|version| !version.is_empty())
            .unwrap_or_else(|| "1".to_string()),
        dp_rank_count,
        loads,
        dp_rank_count_verified,
    })
}

/// A `dp_rank` of `None` names the lowest managed rank; no entry before the engine connects or for
/// an unmanaged rank.
pub(super) fn rank_load_with_status(
    state: &State,
    dp_rank: Option<i32>,
) -> Option<(vllm::SchedulerLoad, Sample)> {
    let client = state.shared.live_engine().ok()?;
    let max_running_requests = state.shared.running_window(state.model.max_num_seqs);
    let ranks = crate::kv_events::RankLoads::managed_ranks(state);
    rank_entry_with_status(
        |index| crate::load_report::client_sample(client, index),
        |rank| state.shared.kv_capacity_tokens_for_rank(rank),
        &ranks,
        dp_rank,
        |sample, figures| reported_entry(state, &sample.snapshot, figures, max_running_requests),
        |rank, max_total_num_tokens| {
            unreported_entry(state, rank, max_running_requests, max_total_num_tokens)
        },
    )
}
