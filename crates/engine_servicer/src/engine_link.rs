use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use engine_zmq_adapter::{connect_with_eos, EosTokenIds, Handshake, ZmqEngineClient};
use engine_zmq_client::{
    protocol::vllm::LaunchedLayout, EngineId, EngineLiveness, LoadSignal, StartupBudget,
};
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::worker::RuntimeType;
use tokio::sync::watch;
use tracing::{error, info, warn};

use crate::{record_error, servicer_config::SilenceBounds, SharedError};

pub(crate) type TokenizerSlot = OnceLock<Option<Arc<dyn Tokenizer>>>;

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
    pub(crate) vllm_layout: Option<LaunchedLayout>,
    pub(crate) startup_timeout: Duration,
    pub(crate) startup_ceiling: Option<Duration>,
    pub(crate) silence: SilenceBounds,
    pub(crate) last_error: SharedError,
}

/// Run the wire's `configure` on the connected client first, then apply `silence` with the prefill
/// allowance before publishing the client; failure blocks health.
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
        vllm_layout,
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
    // A `tcp://<host>:<port>` base is the handshake address itself; `Handshake::Derived` lets
    // `zmq_socket_addresses` derive it and the data-plane addresses without rejecting a separate
    // handshake override.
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
            vllm_layout,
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
            let _ = link.managed_ranks.set(RankTable::of(&client));
            let _ = link.client.set(client);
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

pub(crate) fn client_managed_ranks(client: &ZmqEngineClient) -> (Vec<i32>, Option<u64>) {
    let expected = client.engine_count();
    let mut ranks: Vec<i32> = client
        .load_rank_indices(None)
        .into_iter()
        .map(|(rank, _)| rank)
        .chain(
            client
                .engines()
                .iter()
                .filter(|engine| engine.engine_id.engine_index().is_none())
                .map(|engine| {
                    i32::try_from(engine.ready_response.data_parallel_rank).unwrap_or(i32::MAX)
                }),
        )
        .collect();
    ranks.sort_unstable();
    ranks.dedup();
    let mask = (ranks.len() == expected)
        .then(|| smg_grpc_client::engine_load::dp_rank_mask_of(ranks.iter().copied()))
        .flatten();
    (ranks, mask)
}

struct RankTable {
    ranks: Vec<i32>,
    mask: Option<u64>,
    by_id: HashMap<EngineId, i32>,
}

impl RankTable {
    fn of(client: &ZmqEngineClient) -> Self {
        let (ranks, mask) = client_managed_ranks(client);
        let mut by_id = HashMap::with_capacity(client.engines().len());
        for engine in client.engines() {
            let rank = match engine.engine_id.engine_index() {
                Some(index) => client.rank_of_engine(index).unwrap_or(index),
                None => engine.ready_response.data_parallel_rank,
            };
            by_id.insert(engine.engine_id.clone(), i32::try_from(rank).unwrap_or(0));
        }
        Self { ranks, mask, by_id }
    }
}

#[derive(Default)]
pub(crate) struct EngineLink {
    pub(crate) client: OnceLock<ZmqEngineClient>,
    managed_ranks: OnceLock<RankTable>,
    pub(crate) error: Mutex<Option<String>>,
    pub(crate) liveness: EngineLiveness,
    /// Bumped on connect, when the state drops, and at every write that may move a rank's load
    /// record; the streams that carry load records wait on it.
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

    /// `None` while the handshake runs, while no in-flight request reports every step, or right
    /// after an output.
    pub(crate) fn output_silence_ms(&self) -> Option<u32> {
        let silence = self.client.get()?.output_silence()?;
        Some(u32::try_from(silence.as_millis()).unwrap_or(u32::MAX))
    }

    pub(crate) fn reports_steps(&self) -> Option<bool> {
        Some(self.client.get()?.reports_steps())
    }

    pub(crate) fn prefill_pending_tokens(&self) -> Option<u32> {
        let tokens = self.client.get()?.prefill_pending_tokens();
        Some(u32::try_from(tokens).unwrap_or(u32::MAX))
    }

    fn rank_table(&self) -> Option<&RankTable> {
        let client = self.client.get()?;
        Some(self.managed_ranks.get_or_init(|| RankTable::of(client)))
    }

    pub(crate) fn connected_ranks(&self) -> Option<(&[i32], Option<u64>)> {
        let table = self.rank_table()?;
        (!table.ranks.is_empty()).then_some((table.ranks.as_slice(), table.mask))
    }

    pub(crate) fn managed_ranks(&self, fallback: usize) -> Cow<'_, [i32]> {
        match self.connected_ranks() {
            Some((ranks, _)) => Cow::Borrowed(ranks),
            None => Cow::Owned(crate::load_report::rank_ids(fallback).collect()),
        }
    }

    /// O(1) routing rank of the engine handling a request, from the handshake identity-to-rank
    /// index built once at connect (covering both indexed and opaque identities).
    pub(crate) fn rank_for_engine(&self, engine_id: &EngineId) -> i32 {
        if let Some(table) = self.rank_table() {
            if let Some(&rank) = table.by_id.get(engine_id) {
                return rank;
            }
        }
        engine_id
            .engine_index()
            .and_then(|index| i32::try_from(index).ok())
            .unwrap_or(0)
    }

    pub(crate) fn note_engine_progress(&self) {
        if let Some(client) = self.client.get() {
            client.note_progress();
        }
    }

    pub(crate) fn closed(&self) -> Option<watch::Receiver<bool>> {
        self.client.get().map(ZmqEngineClient::closed)
    }
}

#[cfg(test)]
#[path = "../tests/unit/engine_link/tests.rs"]
mod tests;
