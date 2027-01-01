use std::{
    collections::BTreeMap,
    fmt,
    net::{IpAddr, Ipv6Addr, SocketAddr},
    path::PathBuf,
    thread,
    time::Duration,
};

use smg_worker::{
    health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING, DEFAULT_WAITING_REQUESTS},
    load::monitor::LEAST_POLL_INTERVAL,
};

#[cfg(feature = "discovery")]
pub use super::workers::discovery::DiscoverySettings;
use super::{
    principal::id_formed,
    replication::election::{ElectionConfig, LeasePlace},
};
use crate::service::elector::ElectError;

/// Worker discovery's settings in a build without the `discovery` feature: a type with no value,
/// since such a build runs no provider.
#[cfg(not(feature = "discovery"))]
#[derive(Clone, Debug, Eq, PartialEq)]
#[expect(clippy::exhaustive_enums, reason = "no case: discovery is not built")]
pub enum DiscoverySettings {}

/// A listener's credential rule is its scopes' rule, so scopes with different rules go on different
/// listeners.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum Scope {
    Gateway,
    Control,
    Replication,
}

impl Scope {
    pub const ALL: [Scope; 3] = [Scope::Gateway, Scope::Control, Scope::Replication];

    /// The scope's name on the command line, in log lines and in refusals.
    pub const fn as_str(self) -> &'static str {
        match self {
            Scope::Gateway => "gateway",
            Scope::Control => "control",
            Scope::Replication => "replication",
        }
    }
}

impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The TLS material of a listener, as paths read once at bind.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Tls {
    pub cert: PathBuf,
    pub key: PathBuf,
    /// The clients' authority. With it the listener is mutual TLS and the verified subject is the
    /// scope's principal (never a message field); without it the credential rides call metadata.
    pub client_ca: Option<PathBuf>,
}

impl Tls {
    /// A listener's TLS under the server's `cert` and `key`, with the clients' authority
    /// `client_ca` where the listener is mutual TLS.
    #[must_use]
    pub fn of(cert: PathBuf, key: PathBuf, client_ca: Option<PathBuf>) -> Self {
        Self {
            cert,
            key,
            client_ca,
        }
    }
}

/// One gRPC listener: an address, the scopes mounted on it and its TLS.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Listener {
    pub name: String,
    /// Port `0` takes an ephemeral one. A following replica's replication listener names its port
    /// ([`ConfigError::ReplicationPortUnnamed`]).
    pub addr: SocketAddr,
    pub scopes: Vec<Scope>,
    pub tls: Option<Tls>,
}

impl Listener {
    /// A listener of `name` on `addr` that serves `scopes` under `tls`.
    #[must_use]
    pub fn of(name: String, addr: SocketAddr, scopes: Vec<Scope>, tls: Option<Tls>) -> Self {
        Self {
            name,
            addr,
            scopes,
            tls,
        }
    }
}

/// The controller's start-up configuration.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Config {
    pub controller_id: String,
    pub listeners: Vec<Listener>,
    pub admin: SocketAddr,
    pub shutdown_settle: Duration,
    /// No bound if the clock cannot add it to now.
    pub shutdown_grace: Duration,
    /// A `WatchRegime` stream is told no faster than this, nor than once a second.
    pub load_poll_interval: Duration,
    /// A `None` here is no default: a worker naming none for that signal is not judged by it.
    pub worker_overload: OverloadThresholds,
    pub decide_shards: usize,
    pub election: ElectionConfig,
    pub discovery: Option<DiscoverySettings>,
}

/// An IPv6 wildcard's coverage of IPv4 is a host socket setting, so addresses in different families
/// do not overlap here.
fn addresses_overlap(first: SocketAddr, second: SocketAddr) -> bool {
    if first.port() == 0 || first.port() != second.port() {
        return false;
    }
    let (a, b) = (first.ip().to_canonical(), second.ip().to_canonical());
    first == second
        || (a.is_ipv6() && b.is_ipv6() && (a.is_unspecified() || b.is_unspecified()))
        || (a.is_ipv4() && b.is_ipv4() && (a == b || a.is_unspecified() || b.is_unspecified()))
}

const DECIDE_SHARDS_CEILING: usize = 256;

impl Config {
    /// The default settle window, the gateway's.
    pub const DEFAULT_SHUTDOWN_SETTLE: Duration = Duration::from_secs(5);
    /// The default bound on a shutdown, settle included, after which the listeners close.
    pub const DEFAULT_SHUTDOWN_GRACE: Duration = Duration::from_secs(30);
    /// The default load poll interval, the gateway's.
    pub const DEFAULT_LOAD_POLL_INTERVAL: Duration = Duration::from_secs(10);
    /// The count is also the store's under an enabled overload block
    /// ([`OVERLOAD_WAITING_REQUESTS`](crate::document::spec::OVERLOAD_WAITING_REQUESTS)).
    pub const DEFAULT_WORKER_OVERLOAD: OverloadThresholds = OverloadThresholds {
        waiting_requests: Some(DEFAULT_WAITING_REQUESTS),
        token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
    };
    /// The most deciding threads a controller starts: 256.
    pub const MAX_DECIDE_SHARDS: usize = DECIDE_SHARDS_CEILING;

    /// The deciding threads a controller starts when its operator names no count: one per CPU
    /// available to the process, eight at most.
    pub fn default_decide_shards() -> usize {
        thread::available_parallelism().map_or(1, |cpus| cpus.get().min(8))
    }

    /// A configuration of `controller_id`, `listeners` and `admin`, the three fields a host must
    /// state.
    #[must_use]
    pub fn of(controller_id: String, listeners: Vec<Listener>, admin: SocketAddr) -> Self {
        Self {
            controller_id,
            listeners,
            admin,
            shutdown_settle: Self::DEFAULT_SHUTDOWN_SETTLE,
            shutdown_grace: Self::DEFAULT_SHUTDOWN_GRACE,
            load_poll_interval: Self::DEFAULT_LOAD_POLL_INTERVAL,
            worker_overload: Self::DEFAULT_WORKER_OVERLOAD,
            decide_shards: Self::default_decide_shards(),
            election: ElectionConfig::default(),
            discovery: None,
        }
    }

    pub(super) fn replica_flags(&self) -> Vec<u8> {
        #[cfg(feature = "discovery")]
        let discovery = self
            .discovery
            .as_ref()
            .map(DiscoverySettings::decision_flags);
        #[cfg(not(feature = "discovery"))]
        let discovery = serde_json::Value::Null;
        let mut flags = serde_json::json!([
            cfg!(feature = "wasm"),
            self.load_poll_interval,
            self.worker_overload.waiting_requests,
            self.worker_overload.token_usage.map(f64::to_bits),
            discovery,
        ]);
        flags.sort_all_objects();
        flags.to_string().into_bytes()
    }

    pub(super) fn overload_in_bounds(overload: OverloadThresholds) -> Result<(), ConfigError> {
        // Zero vetoes an idle worker; counts over `i64::MAX` exceed what any report can state.
        let out_of_count = |count: &usize| *count == 0 || i64::try_from(*count).is_err();
        if let Some(count) = overload.waiting_requests.filter(out_of_count) {
            return Err(ConfigError::OverloadWaitingRequests(count));
        }
        let out_of_range = |usage: f64| !usage.is_finite() || usage <= 0.0 || usage > 1.0;
        if overload.token_usage.is_some_and(out_of_range) {
            return Err(ConfigError::OverloadTokenUsageOutOfRange);
        }
        Ok(())
    }

    /// Under the worker crate's floor the monitor would poll at the floor, not at what was stated,
    /// so a shorter interval is refused.
    pub(super) fn load_poll_in_bounds(every: Duration) -> Result<(), ConfigError> {
        if every.is_zero() {
            return Err(ConfigError::ZeroLoadPollInterval);
        }
        if every < LEAST_POLL_INTERVAL {
            return Err(ConfigError::LoadPollIntervalUnderLeast(every));
        }
        Ok(())
    }

    /// Refuses the configuration by the first field that is wrong.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.controller_id.is_empty() {
            return Err(ConfigError::EmptyControllerId);
        }
        if !id_formed(&self.controller_id) {
            return Err(ConfigError::MalformedControllerId(
                self.controller_id.clone(),
            ));
        }
        if self.listeners.is_empty() {
            return Err(ConfigError::NoListeners);
        }
        let mut names: Vec<&str> = Vec::with_capacity(self.listeners.len());
        for listener in &self.listeners {
            if names.contains(&listener.name.as_str()) {
                return Err(ConfigError::ListenerNameShared(listener.name.clone()));
            }
            names.push(&listener.name);
        }
        let mut mounted: BTreeMap<Scope, &str> = BTreeMap::new();
        for listener in &self.listeners {
            if listener.scopes.is_empty() {
                return Err(ConfigError::ListenerWithoutScope(listener.name.clone()));
            }
            for &scope in &listener.scopes {
                if let Some(first) = mounted.insert(scope, &listener.name) {
                    return Err(ConfigError::ScopeMountedTwice {
                        scope,
                        first: first.to_owned(),
                        second: listener.name.clone(),
                    });
                }
            }
        }
        if let Some(scope) = Scope::ALL.into_iter().find(|s| !mounted.contains_key(s)) {
            return Err(ConfigError::ScopeUnmounted(scope));
        }
        let mut seen: Vec<(SocketAddr, &str)> = Vec::with_capacity(self.listeners.len() + 1);
        let named = self
            .listeners
            .iter()
            .map(|l| (l.addr, l.name.as_str()))
            .chain(std::iter::once((self.admin, "admin")));
        for (addr, name) in named {
            if let Some((_, first)) = seen.iter().find(|(a, _)| addresses_overlap(*a, addr)) {
                return Err(ConfigError::AddressShared {
                    addr,
                    first: (*first).to_owned(),
                    second: name.to_owned(),
                });
            }
            seen.push((addr, name));
        }
        if self.shutdown_grace.is_zero() {
            return Err(ConfigError::ZeroShutdownGrace);
        }
        if self.shutdown_settle > self.shutdown_grace / 2 {
            return Err(ConfigError::SettleOverHalfTheGrace {
                settle: self.shutdown_settle,
                grace: self.shutdown_grace,
            });
        }
        Self::load_poll_in_bounds(self.load_poll_interval)?;
        Self::overload_in_bounds(self.worker_overload)?;
        if !(1..=Self::MAX_DECIDE_SHARDS).contains(&self.decide_shards) {
            return Err(ConfigError::DecideShards(self.decide_shards));
        }
        // The holder identity names the gateway listener; every scope is mounted by now, so it
        // exists.
        if let Some(gateway) = self
            .listeners
            .iter()
            .find(|listener| listener.scopes.contains(&Scope::Gateway))
        {
            self.election.validate(gateway.addr)?;
        }
        Ok(())
    }
}

impl ElectionConfig {
    pub(crate) fn validate(&self, gateway: SocketAddr) -> Result<(), ConfigError> {
        use crate::service::elector::term_said;

        if let Err(ElectError::Settings(why)) = self.settings.validate() {
            return Err(ConfigError::ElectionSettings(why));
        }
        term_said(self.last_shared_term).map_err(|_| {
            ConfigError::ElectionSettings("the last shared term must leave a 31-bit successor")
        })?;
        match &self.advertise {
            // The port is a stand-in: the form alone is judged before the bind names the real one.
            Some(advertise) => {
                dialable(advertise, 1)?;
            }
            None if self.lease.is_shared() && is_wildcard(gateway.ip()) => {
                return Err(ConfigError::AdvertiseAddressRequired);
            }
            None => {}
        }
        match &self.lease {
            LeasePlace::Process => {}
            LeasePlace::File(path) => {
                if path.as_os_str().is_empty() {
                    return Err(ConfigError::EmptyLeaseName);
                }
            }
            #[cfg(feature = "kubernetes")]
            LeasePlace::Kubernetes { namespace, name } => {
                if name.is_empty() {
                    return Err(ConfigError::EmptyLeaseName);
                }
                if namespace.as_ref().is_some_and(String::is_empty) {
                    return Err(ConfigError::EmptyLeaseNamespace);
                }
                // The object stores whole seconds: a fraction would be refused at the first
                // write, after the listeners serve.
                if self.settings.duration.subsec_nanos() != 0 {
                    return Err(ConfigError::LeaseDurationNotWholeSeconds(
                        self.settings.duration,
                    ));
                }
            }
        }
        Ok(())
    }

    /// `None` when no client could be told one (a lone controller behind a wildcard listener).
    pub(crate) fn address(&self, gateway: SocketAddr) -> Result<Option<String>, ConfigError> {
        match &self.advertise {
            Some(advertise) => dialable(advertise, gateway.port()).map(Some),
            None if is_wildcard(gateway.ip()) => Ok(None),
            None => Ok(Some(gateway.to_string())),
        }
    }
}

fn dialable(advertise: &str, port: u16) -> Result<String, ConfigError> {
    let malformed = || ConfigError::MalformedAdvertiseAddress(advertise.to_owned());
    let dialed = |ip: IpAddr| {
        if is_wildcard(ip) {
            Err(ConfigError::WildcardAdvertiseAddress(advertise.to_owned()))
        } else {
            Ok(ip)
        }
    };
    if let Some(bracketed) = advertise
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
    {
        let ip = bracketed.parse::<Ipv6Addr>().map_err(|_| malformed())?;
        return Ok(SocketAddr::new(dialed(IpAddr::V6(ip))?, port).to_string());
    }
    if let Ok(ip) = advertise.parse::<IpAddr>() {
        return Ok(SocketAddr::new(dialed(ip)?, port).to_string());
    }
    if let Ok(addr) = advertise.parse::<SocketAddr>() {
        dialed(addr.ip())?;
        return if addr.port() == 0 {
            Err(malformed())
        } else {
            Ok(addr.to_string())
        };
    }
    let (host, port) = match advertise.rsplit_once(':') {
        Some((host, given)) => (
            host,
            given
                .parse::<u16>()
                .ok()
                .filter(|port| *port != 0)
                .ok_or_else(malformed)?,
        ),
        None => (advertise, port),
    };
    let named = !host.is_empty()
        && host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
    if !named {
        return Err(malformed());
    }
    if ends_in_a_number(host) {
        return Err(ConfigError::NumericAdvertiseHost(advertise.to_owned()));
    }
    Ok(format!("{host}:{port}"))
}

fn is_wildcard(ip: IpAddr) -> bool {
    ip.to_canonical().is_unspecified()
}

fn ends_in_a_number(host: &str) -> bool {
    let last = host
        .strip_suffix('.')
        .unwrap_or(host)
        .rsplit('.')
        .next()
        .unwrap_or_default();
    let hexadecimal = last
        .strip_prefix("0x")
        .or_else(|| last.strip_prefix("0X"))
        .is_some_and(|digits| digits.bytes().all(|b| b.is_ascii_hexdigit()));
    hexadecimal || (!last.is_empty() && last.bytes().all(|b| b.is_ascii_digit()))
}

/// A controller setting refused by name.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    #[error("the controller id is empty")]
    EmptyControllerId,
    #[error("the controller id {0:?} has a character outside letters, digits, '.', '_' and '-'")]
    MalformedControllerId(String),
    #[error("no listener is configured")]
    NoListeners,
    #[error("listener {0} mounts no scope")]
    ListenerWithoutScope(String),
    #[error("two listeners are named {0}: a listener's name is its own")]
    ListenerNameShared(String),
    #[error("scope {scope} is mounted on listeners {first} and {second}")]
    ScopeMountedTwice {
        scope: Scope,
        first: String,
        second: String,
    },
    #[error("scope {0} is mounted on no listener")]
    ScopeUnmounted(Scope),
    #[error("listeners {first} and {second} share the address {addr}")]
    AddressShared {
        addr: SocketAddr,
        first: String,
        second: String,
    },
    #[error("no listener is named {0:?}: identities are taken as told on a listener of the configuration")]
    UnknownListener(String),
    #[error("listener {0} verifies its callers against a client CA: it takes no identity as told")]
    AsToldBesideClientCa(String),
    #[error("listener {0} serves the replication scope on port 0, and this replica follows a leader: a standby dials its leader at its own replication port, so name this listener's port")]
    ReplicationPortUnnamed(String),
    #[error("the shutdown grace period is zero")]
    ZeroShutdownGrace,
    #[error("the load poll interval is zero")]
    ZeroLoadPollInterval,
    #[error("the load poll interval of {0:?} is under {least:?}, the least a worker is polled at", least = LEAST_POLL_INTERVAL)]
    LoadPollIntervalUnderLeast(Duration),
    #[error("a default overload threshold of {0} queued requests: the count is from 1 to {max}, the most a load report states", max = i64::MAX)]
    OverloadWaitingRequests(usize),
    #[error("the default overload threshold of usage is not above 0 and at most 1: a worker at or above it is vetoed")]
    OverloadTokenUsageOutOfRange,
    #[error("{0} deciding threads: the count is from 1 to {max}", max = DECIDE_SHARDS_CEILING)]
    DecideShards(usize),
    #[error("the shutdown settle window of {settle:?} is over half the grace period of {grace:?}")]
    SettleOverHalfTheGrace {
        settle: Duration,
        /// The grace period.
        grace: Duration,
    },
    #[error("the election's settings: {0}")]
    ElectionSettings(&'static str),
    #[error("a shared lease needs an advertised address: the gateway listener binds every address, and the holder identity is what a client dials")]
    AdvertiseAddressRequired,
    #[error("the advertised address {0:?} is not a host or a host:port a client could dial")]
    MalformedAdvertiseAddress(String),
    #[error(
        "the advertised address {0:?} is the wildcard: a client that dials it reaches its own host"
    )]
    WildcardAdvertiseAddress(String),
    #[error("the advertised address {0:?} ends in a number: a resolver reads it as an address, and an address is written in its standard form")]
    NumericAdvertiseHost(String),
    #[error("the lease's place has an empty name")]
    EmptyLeaseName,
    #[error("the lease's namespace is empty: none given takes the client configuration's own")]
    EmptyLeaseNamespace,
    #[error("the lease duration of {0:?} has a fraction of a second: a Lease object stores whole seconds")]
    LeaseDurationNotWholeSeconds(Duration),
    #[error(
        "--tls-{given} without --tls-{missing}: the server identity is a certificate with its key"
    )]
    TlsHalfConfigured {
        given: &'static str,
        missing: &'static str,
    },
    #[error("a client CA for the {0} scope without a server certificate: mutual TLS needs TLS")]
    ClientCaWithoutTls(Scope),
    #[error("{flag}: {reason}")]
    DiscoveryFlag {
        flag: &'static str,
        /// Why the flag was refused.
        reason: String,
    },
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/config/tests.rs"]
pub(crate) mod tests;
