use std::{fmt, path::PathBuf};

use crate::document::spec::Needs;
pub(crate) use crate::plugins::shared::config::{
    BreakerSpec, EventSet, Exposure, Failure, FrameBudget,
};

/// Client credentials and server verification for mutual TLS.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Tls {
    pub server_name: String,
    pub ca_pem: Vec<u8>,
    pub cert_pem: Vec<u8>,
    pub key_pem: Vec<u8>,
}

impl Tls {
    /// Mutual TLS from the server name to verify, the CA bundle, and the client's certificate and
    /// key, each PEM file given whole.
    #[must_use]
    pub fn of(server_name: String, ca_pem: Vec<u8>, cert_pem: Vec<u8>, key_pem: Vec<u8>) -> Self {
        Self {
            server_name,
            ca_pem,
            cert_pem,
            key_pem,
        }
    }
}

/// Debug output omits all PEMs because one holds the host's private key.
impl fmt::Debug for Tls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tls")
            .field("server_name", &self.server_name)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Transport {
    /// At connect, the Unix peer's UID must match this process's effective UID by default.
    /// Set `peer_uid` to require a different UID when the plugin runs as another user.
    Unix {
        path: PathBuf,
        peer_uid: Option<u32>,
    },
    /// TCP to `host:port` requires mutual TLS with a pinned server name.
    Tls { address: String, tls: Tls },
}

/// The I/O thread runs at least every 4 ms while a frame is in flight, so a longer gap is a host
/// stall, not a plugin failure.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GrpcPluginSpec {
    pub name: String,
    pub transport: Transport,
    pub config: Vec<u8>,
    /// Zero uses [`FrameBudget::DEFAULT_MICROS`].
    pub budget_micros: u32,
    pub connect_micros: u32,
    pub view: Exposure,
    /// The host states the plugin's inputs here; none is learned from the server.
    pub needs: Needs,
    /// One name per counter ID the plugin may increment.
    pub metrics: Vec<String>,
    pub observes: EventSet,
    pub failure: Failure,
    pub breaker: BreakerSpec,
    pub max_candidates: u32,
}

impl GrpcPluginSpec {
    /// The default for `max_candidates`, the most rows one frame carries to the plugin.
    pub const DEFAULT_MAX_CANDIDATES: u32 = 128;

    /// The default time allowed to connect, in microseconds, the same as the WebAssembly host's
    /// `init` frame.
    pub const DEFAULT_CONNECT_MICROS: u32 = 100_000;

    /// A plugin of `name` behind `transport` with every default.
    pub fn new(name: impl Into<String>, transport: Transport) -> Self {
        Self {
            name: name.into(),
            transport,
            config: Vec::new(),
            budget_micros: 0,
            connect_micros: Self::DEFAULT_CONNECT_MICROS,
            view: Exposure::default(),
            needs: Needs::default(),
            metrics: Vec::new(),
            observes: EventSet::default(),
            failure: Failure::default(),
            breaker: BreakerSpec::default(),
            max_candidates: Self::DEFAULT_MAX_CANDIDATES,
        }
    }

    /// The plugin's frame budget from `budget_micros`; the budget caps each deadline at what
    /// remains of the decision.
    pub fn frame(&self) -> FrameBudget {
        FrameBudget {
            micros: self.budget_micros,
            fuel_per_micro: 1,
        }
    }
}
