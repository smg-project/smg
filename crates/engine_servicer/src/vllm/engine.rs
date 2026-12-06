//! The link to the engine: `None` while the ZMQ handshake runs, then the
//! client or the reason it failed. Health is gated on it.

use std::sync::Arc;

use openai_protocol::worker::RuntimeType;
use tracing::warn;

use super::State;
use crate::{
    engine_link::{self, load_tokenizer_once, ConnectInputs, PeerWords},
    kv_events::{self, EndpointLocality, HandshakeKvSources, KvEventRelay, RelayConfig},
};

/// This wire's connect: the tokenizer is loaded first (string stops need
/// it), then [`engine_link::connect_engine`] with this wire's words; the
/// connected engine takes the tokenizer's EOS, the structured-outputs
/// backend its config names and, when its statistics are on, the note that
/// it reports every scheduler step. The start-up and silence bounds are the
/// link's.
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
            // The model's vocabulary, widened where vLLM's frontend widens
            // it by the tokenizer's largest id (a multimodal placeholder can
            // lie past the model's).
            client.set_vocab_size(
                state.model.vocab_size,
                state
                    .tokenizer()
                    .and_then(|tokenizer| tokenizer.max_token_id()),
            );
            // A PD decode side's prompt KV is pulled only by a consumer of
            // a connector that acts on the request's handoff claim; elsewhere
            // the claim is ignored and the engine computes the prompt itself.
            // Even after a pull it computes the prompt's tail itself.
            client.note_kv_transfer_config(
                &state.model.kv_connector,
                &state.model.kv_role,
                state.model.pd_local_tail,
            );
            // Known at start: the wire reports every scheduler step while the
            // engine's statistics are on, before its first batch shows it.
            if state.model.log_stats == Some(true) {
                client.note_reports_steps();
            }
            // The stats tick logs the connector's KV-transfer figures
            // (`info::log_engine_stats`): keep the samples from the first
            // batch on.
            client.keep_kv_transfer();
            // Over `tcp://` (multi-node DP), the boot-time relay is deferred
            // because each node binds and reports its own per-rank publisher
            // address and topic at handshake. On same-host `ipc://`, keep the
            // boot relay untouched (it already lays out rank `r` on
            // `base_port + r`).
            if locality != EndpointLocality::SameHost {
                match kv_events::sources_from_engines(client.engines(), locality) {
                    HandshakeKvSources::Ready { sources } => {
                        let relay = KvEventRelay::new(RelayConfig::from_sources(sources, ""));
                        state.shared.install_kv_relay(relay);
                    }
                    HandshakeKvSources::Unroutable => {
                        state.shared.disable_kv_relay();
                    }
                    HandshakeKvSources::NoneReported => {
                        if state.shared.kv_relay().is_none()
                            && !state.model.kv_events_endpoint.is_empty()
                        {
                            if let Some(reason) = kv_events::fallback_refusal_reason(
                                &state.model.kv_events_endpoint,
                                &state.model.kv_events_replay_endpoint,
                                locality,
                                client.engine_count(),
                            ) {
                                warn!(
                                    endpoint = %state.model.kv_events_endpoint,
                                    replay_endpoint = %state.model.kv_events_replay_endpoint,
                                    ranks = client.engine_count(),
                                    reason,
                                    "connected engines reported no kv_events_config at handshake; \
                                     leaving KV-event relay disabled"
                                );
                                state.shared.disable_kv_relay();
                            } else {
                                warn!(
                                    endpoint = %state.model.kv_events_endpoint,
                                    ranks = client.engine_count(),
                                    "connected engines reported no kv_events_config at handshake; \
                                     falling back to port-offsetting kv_events_endpoint on a \
                                     single host"
                                );
                                if let Some(relay) = KvEventRelay::for_publisher(
                                    &state.model.kv_events_endpoint,
                                    Some(&state.model.kv_events_replay_endpoint),
                                    &state.model.kv_events_topic,
                                    u32::try_from(client.engine_count()).unwrap_or(1),
                                ) {
                                    state.shared.install_kv_relay(relay);
                                } else {
                                    state.shared.disable_kv_relay();
                                }
                            }
                        } else if state.shared.kv_relay().is_none() {
                            state.shared.disable_kv_relay();
                        }
                    }
                }
            }
            Ok(())
        },
    )
    .await;
}
