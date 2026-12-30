//! Failures gate health and surface as the last error; nothing here retries, the lifecycle owner
//! restarts the pair.

use std::sync::Arc;

use openai_protocol::worker::RuntimeType;

use super::{attention_dp_width, State};
use crate::{
    engine_link::{self, ConnectInputs, PeerWords},
    kv_events::{self, EndpointLocality},
    load_report::rank_windows,
};

pub(super) async fn connect_engine(state: Arc<State>, inputs: ConnectInputs) {
    let locality = EndpointLocality::from_base_url(&inputs.ipc_base_url);
    engine_link::connect_engine(
        &state.shared.engine,
        state.model.model_path.clone(),
        &state.model.eos_token_ids,
        RuntimeType::Sglang,
        PeerWords {
            peer: "SGLang scheduler",
            party: "scheduler",
        },
        inputs,
        |client| {
            let args = serde_json::from_str(&state.model.server_args_json).unwrap_or_default();
            let _ = state.rank_windows.set(rank_windows(
                client.engines(),
                state.model.max_running_requests,
                attention_dp_width(&args),
            ));
            client.set_structured_outputs_support(super::structured_outputs_support(&state.model));
            if super::truncates_long_prompts(&state.model) {
                client.note_engine_truncates_long_prompts();
            }
            if super::places_by_rendezvous_room(&state.model) {
                client.note_engine_places_by_rendezvous_room();
                if super::ranks_are_replicas(&state.model) {
                    client.note_engine_ranks_are_replicas();
                }
            }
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
