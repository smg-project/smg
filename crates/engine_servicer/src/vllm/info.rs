use std::{sync::Arc, time::Duration};

use engine_zmq_adapter::{pulls_on_do_remote_prefill, PoolerDefaults, ZmqDialect, ZmqEngineClient};
use engine_zmq_client::protocol::StepTelemetry;
use futures::StreamExt;
use openai_protocol::worker::SchedulerLoadSnapshot;
use smg_grpc_client::{common_proto as common, vllm_proto as vllm};
use tonic::Status;
use tracing::info;

use super::{State, SERVER_TYPE};
use crate::{
    health_probe::{self, Verdict},
    load_report::{rank_entries_verified, rank_entry_with_status, RankFigures, Sample},
    servicer::proto_token_ids,
};

const PASSED: &str = "Health check passed";

pub(super) const STATS_INTERVAL: Duration = Duration::from_secs(10);

pub(super) async fn log_engine_stats(state: Arc<State>) {
    if state.model.log_stats == Some(false) {
        return;
    }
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
        state.shared.take_step_metrics();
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

pub(super) async fn health_check(state: &Arc<State>) -> vllm::HealthCheckResponse {
    health_check_with(state, state.health_probe_timeout).await
}

pub(super) async fn health_check_with(
    state: &Arc<State>,
    timeout: Duration,
) -> vllm::HealthCheckResponse {
    let reply = |healthy, message| vllm::HealthCheckResponse { healthy, message };
    if !state.shared.is_serving() {
        return reply(false, state.shared.health_message(PASSED).to_string());
    }
    let disaggregated = matches!(state.model.kv_role.as_str(), "kv_producer" | "kv_consumer")
        || (state.model.kv_role == "kv_both"
            && (state.model.runs_mooncake
                || state.model.kv_connector == "NixlPushConnector"
                || pulls_on_do_remote_prefill(&state.model.kv_connector, &state.model.kv_role)))
        || state.model.ec_role == "ec_producer";
    if disaggregated {
        return reply(true, health_probe::SHALLOW_MESSAGE.to_string());
    }
    let Ok(client) = state.shared.engine() else {
        return reply(false, state.shared.health_message(PASSED).to_string());
    };
    let probe = Box::pin(probe(state, client));
    let verdict = health_probe::run(timeout, || client.last_scheduler_output_at(), probe).await;
    if !state.shared.is_serving() {
        return reply(false, state.shared.health_message(PASSED).to_string());
    }
    let message = match verdict {
        Verdict::Passed => PASSED.to_string(),
        Verdict::Failed => "Health check probe failed".to_string(),
        Verdict::TimedOut => format!("Health check timeout after {}s", timeout.as_secs()),
    };
    reply(verdict.healthy(), message)
}

/// Dropping the probe before its output aborts the request on EngineCore; it counts neither as a
/// client request nor as load.
async fn probe(state: &State, client: &ZmqEngineClient) -> Result<(), Status> {
    let request_id = health_probe::probe_request_id();
    let (_registration, cancel) = state.shared.registry.register_uncounted(&request_id)?;
    let tokenized = vllm::TokenizedInput {
        input_ids: vec![0],
        original_text: String::new(),
    };
    let work = async {
        if !state.model.is_generation {
            let pooler = PoolerDefaults {
                use_activation: state.model.pooler_use_activation,
                dimensions: state.model.pooler_dimensions,
            };
            let request = vllm::EmbedRequest {
                request_id,
                tokenized: Some(tokenized),
            };
            return client.embed(request, pooler).await.map(|_| ());
        }
        let request = vllm::GenerateRequest {
            request_id,
            input: Some(vllm::generate_request::Input::Tokenized(tokenized)),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(1),
                temperature: Some(0.0),
                n: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        let subs = client.generate_vllm_streams(request).await?;
        let Some(mut stream) = subs.into_iter().next() else {
            return Err(Status::internal(
                "the probe's stream ended without an output",
            ));
        };
        match stream.next().await {
            Some(Ok(_)) => Ok(()),
            Some(Err(status)) => Err(status),
            None => Err(Status::internal(
                "the probe's stream ended without an output",
            )),
        }
    };
    tokio::select! {
        biased;
        _ = cancel => Err(Status::aborted("health probe aborted")),
        result = work => result,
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
        nixl_side_channel_host: model.nixl_side_channel_host.clone(),
        nixl_side_channel_port: model.nixl_side_channel_port,
        nixl_tp_size: model.nixl_tp_size,
        nixl_pp_size: model.nixl_pp_size,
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

fn push_telemetry(out: &mut Vec<common::NamedValue>, t: StepTelemetry, at: std::time::Instant) {
    let mut add = |name: &str, unit: &str, value: f64, obs: Option<std::time::Instant>| {
        if value.is_finite() {
            let age_ms =
                obs.map(|o| crate::kv_events::ceil_millis(at.saturating_duration_since(o)));
            out.push(common::NamedValue {
                name: name.into(),
                unit: unit.into(),
                value,
                age_ms,
            });
        }
    };
    add("preemptions_total", "requests", t.preemptions as f64, None);
    if let Some((eager, obs)) = t.last_step_eager {
        add("eager_steps_total", "steps", t.eager_steps as f64, None);
        add("eager_step", "flag", f64::from(u8::from(eager)), Some(obs));
    }
    if t.saw_kv_transfer {
        if let Some((ms, obs)) = t.last_kv_transfer_latency_ms {
            add("kv_transfer_latency_ms", "ms", ms, Some(obs));
        }
        let (b, f) = (t.kv_transfer_bytes, t.kv_transfer_failures);
        let e = t.kv_transfer_expired;
        add("kv_transfer_bytes_total", "bytes", b as f64, None);
        add("kv_transfer_failures_total", "transfers", f as f64, None);
        add("kv_transfer_expired_total", "requests", e as f64, None);
    }
}

fn reported_entry(
    state: &State,
    load: &SchedulerLoadSnapshot,
    figures: &RankFigures,
    max_running_requests: i32,
    sample: Sample,
) -> vllm::SchedulerLoad {
    let estimate = state
        .shared
        .loads
        .estimate(load.dp_rank, load.num_waiting_reqs);
    let mut values = Vec::new();
    if state.model.log_stats != Some(false) {
        let t = u32::try_from(load.dp_rank)
            .ok()
            .and_then(|r| state.shared.engine.client.get()?.step_telemetry(r))
            .unwrap_or_default();
        let at = sample
            .and_then(|r| r.measured_at.into_std().checked_sub(r.age))
            .unwrap_or_else(|| tokio::time::Instant::now().into_std());
        push_telemetry(&mut values, t, at);
    }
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
        values,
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
        |load, figures| reported_entry(state, load, figures, max_running_requests, None),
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
    let m = max_running_requests;
    rank_entry_with_status(
        |index| crate::load_report::client_sample(client, index),
        |rank| state.shared.kv_capacity_tokens_for_rank(rank),
        &ranks,
        dp_rank,
        |s, f| reported_entry(state, &s.snapshot, f, m, Some(s.reported)),
        |rank, max_total_num_tokens| {
            unreported_entry(state, rank, max_running_requests, max_total_num_tokens)
        },
    )
}
