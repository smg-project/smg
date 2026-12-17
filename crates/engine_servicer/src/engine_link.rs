//! The link to the engine: unset while the ZMQ handshake runs, then the client or the reason
//! it failed. Health is gated on it.

use std::{
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use engine_zmq_adapter::{connect_with_eos, EosTokenIds, Handshake, ZmqEngineClient};
use engine_zmq_client::{EngineLiveness, LoadSignal, StartupBudget};
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::worker::RuntimeType;
use tracing::{error, info, warn};

use crate::{record_error, servicer_config::SilenceBounds, SharedError};

/// A servicer's tokenizer, set once: by the lifecycle owner that already loaded it, else by
/// [`load_tokenizer_once`]. `None` inside when there is none to load; string stops are refused.
pub(crate) type TokenizerSlot = OnceLock<Option<Arc<dyn Tokenizer>>>;

/// Load the tokenizer from `tokenizer_dir` into `slot`, unless the slot is already set (a
/// pre-seeded tokenizer wins). No directory, or a failed load, leaves `None` in the slot and
/// warns once that string stops will be refused.
pub(crate) async fn load_tokenizer_once(slot: &TokenizerSlot, tokenizer_dir: Option<&str>) {
    let tokenizer = match tokenizer_dir {
        _ if slot.get().is_some() => None,
        Some(dir) => match llm_tokenizer::factory::create_tokenizer_async(dir).await {
            Ok(tokenizer) => Some(tokenizer),
            Err(load_error) => {
                warn!(
                    %dir,
                    %load_error,
                    "tokenizer load failed; string stops will be refused"
                );
                None
            }
        },
        None => {
            warn!("no tokenizer directory configured; string stops will be refused");
            None
        }
    };
    let _ = slot.set(tokenizer);
}

/// The words a wire's connect says of its peer, as that engine's own documents name it:
/// `peer` starts the connected log line and the failure message; `party` is what the startup
/// bound waits on (the failure text says nothing was heard from it).
pub(crate) struct PeerWords {
    pub(crate) peer: &'static str,
    pub(crate) party: &'static str,
}

pub(crate) struct ConnectInputs {
    pub(crate) ipc_base_url: String,
    pub(crate) handshake_address: String,
    pub(crate) engine_count: usize,
    pub(crate) parallel_config:
        std::collections::BTreeMap<String, engine_zmq_client::codec::OpaqueValue>,
    pub(crate) startup_timeout: Duration,
    pub(crate) startup_ceiling: Option<Duration>,
    pub(crate) silence: SilenceBounds,
    pub(crate) last_error: SharedError,
}

/// Connect once in the background while the server listens. Failure blocks health and sets
/// `last_error`. The lifecycle owner restarts the pair.
///
/// `startup_timeout` runs from the latest handshake message or process liveness report.
/// An optional `startup_ceiling` bounds the whole startup. Run the wire's `configure` on the
/// connected client first (e.g. structured outputs and tokenizer EOS). Apply `silence` with
/// the prompt's prefill allowance before publishing the client for its first request.
pub(crate) async fn connect_engine(
    link: &EngineLink,
    model_path: String,
    eos_token_ids: &[u32],
    runtime: RuntimeType,
    words: PeerWords,
    inputs: ConnectInputs,
    configure: impl FnOnce(&ZmqEngineClient) -> Result<(), String>,
) {
    let ConnectInputs {
        ipc_base_url,
        handshake_address,
        engine_count,
        parallel_config,
        startup_timeout,
        startup_ceiling,
        silence,
        last_error,
    } = inputs;
    // The engine stops at EOS itself; the ids only inform the adapter.
    let eos = if eos_token_ids.is_empty() {
        EosTokenIds::default()
    } else {
        EosTokenIds::from_ids(eos_token_ids)
    };
    // A `tcp://<host>:<port>` base is the handshake address itself (the data plane binds
    // ephemeral ports on `<host>`): `Handshake::Derived` lets `zmq_socket_addresses` derive
    // both without rejecting a separate handshake override.
    let handshake = if ipc_base_url.starts_with("tcp://") {
        Handshake::Derived
    } else {
        Handshake::TcpOrIpc(&handshake_address)
    };
    match connect_with_eos(
        &ipc_base_url,
        model_path,
        runtime,
        handshake,
        engine_zmq_client::HandshakeConfig {
            engine_count: engine_count.into(),
            parallel_config,
        },
        eos,
        StartupBudget {
            silence: startup_timeout,
            ceiling: startup_ceiling,
            liveness: Some(link.liveness.clone()),
        },
    )
    .await
    {
        Ok(client) => {
            // What the handshake declared against what this servicer was launched for: a
            // mismatch is a connect failure with its reason, never SERVING for a role the wire
            // cannot serve.
            if let Err(message) = configure(&client) {
                error!(%message);
                link.fail(message.clone());
                record_error(&last_error, message);
                return;
            }
            silence.apply(&client);
            client.signal_loads(link.load_signal.clone());
            info!(
                handshake = %handshake_address,
                engines = engine_count,
                silence_window = ?silence.window,
                prefill_tokens_per_sec = silence.prefill_tokens_per_sec,
                "{} connected",
                words.peer
            );
            let _ = link.client.set(client);
            // The ranks, their capacity and their entries appeared.
            link.load_signal.bump();
        }
        Err(connect_error) => {
            let ceiling = startup_ceiling
                .map_or_else(|| "none".to_string(), |ceiling| format!("{ceiling:?}"));
            let message = format!(
                "{} connection failed: {connect_error} (startup bounds: {startup_timeout:?} \
                 without a sign of life from the {}, ceiling {ceiling})",
                words.peer, words.party
            );
            error!(%message);
            link.fail(message.clone());
            record_error(&last_error, message);
        }
    }
}

#[derive(Default)]
pub(crate) struct EngineLink {
    pub(crate) client: OnceLock<ZmqEngineClient>,
    pub(crate) error: Mutex<Option<String>>,
    /// Signs of life the lifecycle owner reports while the handshake runs (it polls the
    /// engine process); they extend the handshake's silence bound.
    pub(crate) liveness: EngineLiveness,
    /// Bumped on connect, when the state drops, and at every client or load-tracker write that
    /// may move a rank's load record (dispatches, routed batches, releases). Records-only
    /// streams wait on it.
    pub(crate) load_signal: LoadSignal,
}

impl Drop for EngineLink {
    /// Wake records-only streams so they can detect that the state is gone and end.
    fn drop(&mut self) {
        self.load_signal.bump();
    }
}

impl EngineLink {
    pub(crate) fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|slot| slot.clone())
    }

    /// Record why the connect failed; the first reason wins.
    pub(crate) fn fail(&self, message: String) {
        if let Ok(mut slot) = self.error.lock() {
            slot.get_or_insert(message);
        }
    }

    /// `EngineLoad.engine_silence_ms` for in-flight requests reported every step.
    /// `None` while the handshake runs, while no such request is in flight, or right after an
    /// output.
    pub(crate) fn output_silence_ms(&self) -> Option<u32> {
        let silence = self.client.get()?.output_silence()?;
        Some(u32::try_from(silence.as_millis()).unwrap_or(u32::MAX))
    }

    /// `EngineLoad.engine_reports_steps` is true after a stats-only scheduler step with a load
    /// record or launcher confirmation of step reporting. `None` until connected.
    pub(crate) fn reports_steps(&self) -> Option<bool> {
        Some(self.client.get()?.reports_steps())
    }

    /// Prompt tokens awaiting first output (`EngineLoad.prefill_pending_tokens`), if connected.
    pub(crate) fn prefill_pending_tokens(&self) -> Option<u32> {
        let tokens = self.client.get()?.prefill_pending_tokens();
        Some(u32::try_from(tokens).unwrap_or(u32::MAX))
    }

    /// The KV-event publisher sent a batch the relay read live, in the publisher's sequence:
    /// the engine stepped (stored or freed KV blocks), whatever its output wire has said since.
    /// The connected client ends its silence count on it as on an output; no effect during
    /// the handshake.
    pub(crate) fn note_engine_progress(&self) {
        if let Some(client) = self.client.get() {
            client.note_progress();
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/engine_link/tests.rs"]
mod tests;
