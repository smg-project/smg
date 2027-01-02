use std::sync::Arc;

use openai_protocol::worker::RuntimeType;

use super::State;
use crate::{
    engine_link::{self, load_tokenizer_once, ConnectInputs, PeerWords},
    kv_events::{self, EndpointLocality},
};

pub(super) async fn connect_engine(state: Arc<State>, inputs: ConnectInputs) {
    load_tokenizer_once(&state.tokenizer, state.shared.tokenizer_dir.as_deref()).await;
    let locality = EndpointLocality::from_base_url(&inputs.ipc_base_url);

    engine_link::connect_engine(
        &state.shared.engine,
        state.model.model_path.clone(),
        &state.model.eos_token_ids,
        RuntimeType::Vllm,
        PeerWords {
            peer: "vLLM engine",
            party: "engine",
        },
        inputs,
        |client| {
            client.adopt_tokenizer_eos(state.tokenizer());
            client.set_structured_outputs_support(super::structured_outputs_support(&state.model));
            // Widened where vLLM's frontend widens it by the tokenizer's largest id (a multimodal
            // placeholder can lie past the model's).
            client.set_vocab_size(
                state.model.vocab_size,
                state
                    .tokenizer()
                    .and_then(|tokenizer| tokenizer.max_token_id()),
            );
            // The engines this process launches inherit its environment, so their cap on distinct
            // stop ids is read here, as vLLM's own frontend reads it.
            if let Some(max) = super::max_stop_token_ids(
                client.stop_token_ids_capped(),
                std::env::var("VLLM_MAX_STOP_TOKEN_IDS").ok().as_deref(),
            )? {
                client.set_max_stop_token_ids(
                    max,
                    super::ranks_launched_here(locality, state.model.data_parallel_size_local),
                );
            }
            client.note_kv_transfer_config(
                &state.model.kv_connector,
                &state.model.kv_role,
                state.model.pd_local_tail,
            );
            // Noted now, so an engine frozen before its first batch is judged as a step reporter.
            if state.model.log_stats == Some(true) {
                client.note_reports_steps();
            } else if state.model.log_stats == Some(false) {
                tracing::warn!(
                    "vLLM servicer started with log_stats=false: engine scheduler load reports \
                     (running/waiting/KV) and step-reporting wedge detection are off; \
                     prefill_throughput falls back to servicer-side PrefillProbe"
                );
            }
            // The stats tick logs the connector's KV-transfer figures
            // (`info::log_engine_stats`): keep them only while that task drains them.
            if state.model.log_stats != Some(false) {
                client.keep_kv_transfer();
            }
            // Only a metrics scrape takes them (`Shared::take_cache_hits` / `take_step_metrics`).
            if state.shared.metrics.enabled() && state.model.log_stats != Some(false) {
                client.keep_cache_hits();
            }
            // Over `tcp://` (multi-node DP), each node reports its own per-rank publisher address
            // and topic at handshake, so the relay is installed here. On same-host `ipc://`, the
            // boot relay (rank `r` on `base_port + r`) stays unless it misses a managed rank.
            kv_events::install_handshake_relay(
                &state.shared,
                client,
                locality,
                &state.model.kv_events_endpoint,
                &state.model.kv_events_replay_endpoint,
                &state.model.kv_events_topic,
            );
            Ok(())
        },
    )
    .await;
}
