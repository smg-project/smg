//! The host loads the plugin. A policy spec's `plugins` block names it by [`GrpcPluginSpec::name`]
//! and supplies no address, credentials or budget. Each stream starts with a hello carrying the
//! name, config, exposure, counters, protocol range, stage bits and in-flight limit.

use std::{fmt, path::PathBuf};

use crate::document::spec::Needs;
pub(crate) use crate::plugins::shared::config::{
    BreakerSpec, EventSet, Exposure, Failure, FrameBudget,
};

/// Client credentials and server verification for mutual TLS. Outside this crate,
/// construct with [`Tls::of`] and end patterns with `..` so fields can be added.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Tls {
    /// The server name the plugin's certificate must carry.
    pub server_name: String,
    /// PEM certificate of the authority the plugin's certificate must chain to.
    pub ca_pem: Vec<u8>,
    /// This host's certificate chain, in PEM.
    pub cert_pem: Vec<u8>,
    /// This host's private key, in PEM.
    pub key_pem: Vec<u8>,
}

impl Tls {
    /// None of the four inputs has a neutral value. This constructor checks nothing.
    /// The host reads the PEMs when it connects.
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

/// The host must record the plugin's declared inputs in [`Self::needs`] and supply them.
/// It cannot infer them from the server.
///
/// The I/O thread runs at least every 4 ms while a frame is in flight (its promise): a longer
/// gap is a host stall. A missed frame counts as a plugin failure only if the thread was seen
/// running without a stall, the grant exceeded 4 ms and the plugin hit its own bound. It hits
/// that bound if it got its full frame, or its prior charges in this decision plus the grant
/// reached the initial budget. See [`super::Stats::own_misses`] and [`super::Stats::unread`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GrpcPluginSpec {
    /// The name the trace and the shed carry as the stage.
    pub name: String,
    pub transport: Transport,
    /// Passed in the hello, opaque to the host.
    pub config: Vec<u8>,
    /// Frame budget in microseconds per decision. Zero uses [`FrameBudget::DEFAULT_MICROS`].
    /// Allow at least twice the plugin's usual time for the latency rule (see [`BreakerSpec`]).
    pub budget_micros: u32,
    /// Microseconds per connect, stream open and hello ack. [`super::Plugin::warm`] waits one
    /// such interval for all three. Decisions fall back at once if the stream isn't open.
    pub connect_micros: u32,
    pub view: Exposure,
    /// Only this plugin's token or text hash declaration enables block hashes (eight bytes each).
    /// Longer lists stop at the first [`MAX_BLOCK_HASHES`](crate::document::MAX_BLOCK_HASHES).
    pub needs: Needs,
    /// One name per counter ID the plugin may increment.
    pub metrics: Vec<String>,
    /// Events to forward. An empty set (the default) opens no `Observe` stream. Any entry makes
    /// scorers and pickers request lifecycle calls. A plugin bound only as a filter gets none.
    pub observes: EventSet,
    /// For host-built stages without a fallback, `open` (default) steps aside and `closed` sheds.
    /// Scorers score flat either way. Specs supply their own [`crate::document::PluginFailure`].
    pub failure: Failure,
    /// A host stall excludes the reply or miss from latency samples ([`super::Stats::stalls`]).
    /// For flights of at most 4 ms, only another flight can reveal a stall.
    pub breaker: BreakerSpec,
    /// When the pool exceeds this limit, fall back without a frame and count `too_many`.
    /// Truncation would make the answer depend on candidate order.
    pub max_candidates: u32,
}

impl GrpcPluginSpec {
    /// Example frame sizes before block hashes are 1.5 KB at 64 candidates and 12.6 KB at 512.
    pub const DEFAULT_MAX_CANDIDATES: u32 = 128;

    /// The default connect frame: the WebAssembly host's `init` frame.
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

    /// [`FrameBudget`] caps the deadline at the decision's remainder. gRPC uses no fuel,
    /// so a calibration of one keeps the frame in microseconds.
    pub fn frame(&self) -> FrameBudget {
        FrameBudget {
            micros: self.budget_micros,
            fuel_per_micro: 1,
        }
    }
}
