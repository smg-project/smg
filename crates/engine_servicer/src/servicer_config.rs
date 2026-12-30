//! What every engine servicer is configured with, whichever engine it serves:
//! the gRPC listener, the engines' ZMQ endpoints, the tokenizer directory,
//! the start-up bounds and the engine-silence bound. The per-engine
//! configurations embed it next to the model facts they advertise, and the
//! per-engine servers validate it the same way before they bind.

use std::time::Duration;

use engine_zmq_adapter::{zmq_handshake_address, ZmqEngineClient};

use crate::{
    ServicerError, DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC, DEFAULT_ENGINE_SILENCE_TIMEOUT,
    DEFAULT_ENGINE_STARTUP_CEILING, DEFAULT_ENGINE_STARTUP_TIMEOUT,
};

/// The settings of a servicer that do not depend on its engine: where it binds, where its engines
/// dial in, and how long their start and their silence may last.
#[derive(Debug, Clone)]
pub struct ServicerConfig {
    pub bind_address: String,
    /// With `tcp://<host>:<port>` the data plane binds ephemeral ports on `<host>`, so `<host>`
    /// must be reachable and not a wildcard.
    pub ipc_base_url: String,
    pub handshake_address: String,
    /// Engines that will dial in: the engine's data-parallel size as the launcher started it.
    pub engine_count: usize,
    pub tokenizer_dir: Option<String>,
    /// A handshake message or the lifecycle owner's report that the engine process is alive resets
    /// this bound.
    pub engine_startup_timeout: Duration,
    pub engine_startup_ceiling: Option<Duration>,
    pub engine_silence_timeout: Duration,
    /// `0` allows nothing.
    pub engine_prefill_tokens_per_sec: u64,
    /// Port 0 binds an ephemeral port; `None` exposes no metrics.
    pub metrics_bind_address: Option<String>,
    /// The mark the lifecycle owner's own request ids carry while it holds
    /// readiness for its planned warm-up: with `Some(nonce)` the hold admits
    /// `smg-warmup-<nonce>-<ordinal>` and nothing else, so a client's own
    /// `rid` cannot spell its way in; `None` admits the bare
    /// `smg-warmup-<ordinal>`, the form of a launcher that draws no nonce.
    /// ASCII letters and digits.
    pub warmup_nonce: Option<String>,
}

impl ServicerConfig {
    /// A servicer on `bind_address` for one engine dialing `handshake_address`, data plane under
    /// `ipc_base_url`, with the crate's default bounds and no tokenizer, metrics or warm-up mark.
    pub fn new(
        bind_address: impl Into<String>,
        ipc_base_url: impl Into<String>,
        handshake_address: impl Into<String>,
    ) -> Self {
        Self {
            bind_address: bind_address.into(),
            ipc_base_url: ipc_base_url.into(),
            handshake_address: handshake_address.into(),
            engine_count: 1,
            tokenizer_dir: None,
            engine_startup_timeout: DEFAULT_ENGINE_STARTUP_TIMEOUT,
            engine_startup_ceiling: Some(DEFAULT_ENGINE_STARTUP_CEILING),
            engine_silence_timeout: DEFAULT_ENGINE_SILENCE_TIMEOUT,
            engine_prefill_tokens_per_sec: DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC,
            metrics_bind_address: None,
            warmup_nonce: None,
        }
    }

    pub(crate) fn silence_bounds(&self) -> SilenceBounds {
        SilenceBounds {
            window: self.engine_silence_timeout,
            prefill_tokens_per_sec: self.engine_prefill_tokens_per_sec,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), ServicerError> {
        let invalid = |message: &str| ServicerError::InvalidConfig(message.to_string());
        if self.bind_address.rsplit_once(':').is_none() {
            return Err(invalid("bind_address must be host:port"));
        }
        if self.ipc_base_url.starts_with("tcp://") {
            zmq_handshake_address(&self.ipc_base_url, None)
                .map_err(ServicerError::InvalidConfig)?;
            if self.handshake_address != self.ipc_base_url {
                return Err(invalid("handshake_address must match tcp:// ipc_base_url"));
            }
        } else if !self.ipc_base_url.starts_with("ipc://") {
            return Err(invalid(
                "ipc_base_url must be ipc://<path> or tcp://<host>:<port>",
            ));
        } else if !self.handshake_address.starts_with("tcp://")
            && !self.handshake_address.starts_with("ipc://")
        {
            return Err(invalid(
                "handshake_address must be tcp://host:port or ipc://<path>",
            ));
        } else if is_invalid_ipc(&self.handshake_address) {
            return Err(invalid(
                "handshake_address has an empty, reserved '.smg-', or overlong ipc:// socket path",
            ));
        } else {
            zmq_handshake_address(&self.ipc_base_url, None)
                .map_err(ServicerError::InvalidConfig)?;
        }
        if self.engine_count == 0 {
            return Err(invalid("engine_count must be positive"));
        }
        if self.engine_startup_timeout.is_zero() {
            return Err(invalid("engine_startup_timeout must be positive"));
        }
        if self
            .engine_startup_ceiling
            .is_some_and(|ceiling| ceiling.is_zero())
        {
            return Err(invalid("engine_startup_ceiling must be positive when set"));
        }
        if self.engine_silence_timeout.is_zero() {
            return Err(invalid("engine_silence_timeout must be positive"));
        }
        if let Some(metrics) = &self.metrics_bind_address {
            let Some((_, port)) = metrics.rsplit_once(':') else {
                return Err(invalid("metrics_bind_address must be host:port"));
            };
            // Port 0 is an ephemeral port on both listeners: two of them.
            if port != "0" && metrics == &self.bind_address {
                return Err(invalid(
                    "metrics_bind_address must differ from bind_address",
                ));
            }
        }
        if self.warmup_nonce.as_deref().is_some_and(|nonce| {
            nonce.is_empty() || !nonce.bytes().all(|b| b.is_ascii_alphanumeric())
        }) {
            return Err(invalid("warmup_nonce must be ASCII letters and digits"));
        }
        Ok(())
    }
}

/// The engine-silence bound of a connected engine: the window its silence may
/// last with nothing pending prefill, and the prefill rate the prompt pending
/// extends it at. Applied to the engine's client as soon as it is connected,
/// before the first request reaches it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SilenceBounds {
    pub(crate) window: Duration,
    pub(crate) prefill_tokens_per_sec: u64,
}

impl SilenceBounds {
    pub(crate) fn apply(self, client: &ZmqEngineClient) {
        client.set_silence_death_timeout(self.window);
        client.set_prefill_tokens_per_sec(self.prefill_tokens_per_sec);
    }
}

fn is_invalid_ipc(address: &str) -> bool {
    let Some(raw) = address.strip_prefix("ipc://") else {
        return false;
    };
    let path = std::path::Path::new(raw);
    let bad_name = path
        .file_name()
        .is_none_or(|n| n.as_encoded_bytes().starts_with(b".smg-"));
    #[cfg(unix)]
    let no_room = {
        use std::os::unix::net::SocketAddr;
        SocketAddr::from_pathname(path).is_err()
            || SocketAddr::from_pathname(path.with_file_name(".smg-0")).is_err()
    };
    #[cfg(not(unix))]
    let no_room = false;
    raw.is_empty() || bad_name || no_room
}

#[cfg(test)]
#[path = "../tests/unit/servicer_config/tests.rs"]
mod tests;
