//! What every engine servicer is configured with, whichever engine it serves:
//! the gRPC listener, the engines' ZMQ endpoints, the tokenizer directory,
//! the start-up bounds and the engine-silence bound. The per-engine
//! configurations embed it next to the model facts they advertise, and the
//! per-engine servers validate it the same way before they bind.

use std::{net::IpAddr, time::Duration};

use engine_zmq_adapter::{zmq_handshake_address, ZmqEngineClient};

use crate::{
    ServicerError, ServicerTls, DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC,
    DEFAULT_ENGINE_SILENCE_TIMEOUT, DEFAULT_ENGINE_STARTUP_CEILING, DEFAULT_ENGINE_STARTUP_TIMEOUT,
};

/// How a servicer binds, where its engines dial in, how long their start may
/// take and how long their silence may: the part of a servicer's
/// configuration that does not depend on the engine it serves.
#[derive(Debug, Clone)]
pub struct ServicerConfig {
    /// `host:port` for the gRPC listener.
    pub bind_address: String,
    /// `ipc://<path>` base for same-host data-plane sockets (`<path>-in.sock`
    /// and `<path>-out.sock`, owned by this process's uid), or
    /// `tcp://<host>:<port>` for engines spanning hosts (the handshake binds at
    /// that address and the data plane binds ephemeral ports on `<host>`, so
    /// `<host>` must be reachable and not a wildcard).
    pub ipc_base_url: String,
    /// `tcp://host:port` the headless engine dials for the handshake, as the
    /// launcher hands it to the engine. Must match `ipc_base_url` when
    /// `ipc_base_url` is `tcp://`. An `ipc://<path>` endpoint is accepted too:
    /// one per test, so parallel tests never share a probed TCP port.
    pub handshake_address: String,
    /// Engines that will dial in: the engine's data-parallel size as the
    /// launcher started it.
    pub engine_count: usize,
    /// Local directory holding the model's tokenizer files, bundled by
    /// `GetTokenizer`; a servicer that matches string stops itself loads it
    /// and refuses requests carrying string stops without it.
    pub tokenizer_dir: Option<String>,
    /// Bound on silence during the engine's startup handshake: a handshake
    /// message or the lifecycle owner's report that the engine process is
    /// alive (each servicer's `note_engine_alive`) resets it; see
    /// [`DEFAULT_ENGINE_STARTUP_TIMEOUT`].
    pub engine_startup_timeout: Duration,
    /// Bound on the whole startup handshake however alive the engine is;
    /// `None` leaves that to the silence bound and the lifecycle owner. See
    /// [`DEFAULT_ENGINE_STARTUP_CEILING`].
    pub engine_startup_ceiling: Option<Duration>,
    /// Bound on the connected engine's silence: how long it may hold requests
    /// in flight, in total since its last output or other sign of progress
    /// (a KV-event batch its publisher sent, read live by the relay), with
    /// nothing pending prefill, before the servicer treats it as dead and
    /// fails them. The prompt tokens pending prefill extend it at
    /// `engine_prefill_tokens_per_sec`. See [`DEFAULT_ENGINE_SILENCE_TIMEOUT`].
    pub engine_silence_timeout: Duration,
    /// The prefill rate the silence bound allows the engine: the prompt tokens
    /// of the in-flight requests without a first output yet extend the bound
    /// by the time they take at this rate. `0` allows nothing. See
    /// [`DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC`].
    pub engine_prefill_tokens_per_sec: u64,
    /// `host:port` for the Prometheus `GET /metrics` listener (port 0 binds
    /// an ephemeral one); `None` exposes no metrics. The listener binds
    /// beside the gRPC one, before the engine connects, on its own thread.
    pub metrics_bind_address: Option<String>,
    /// The mark the lifecycle owner's own request ids carry while it holds
    /// readiness for its planned warm-up: with `Some(nonce)` the hold admits
    /// `smg-warmup-<nonce>-<ordinal>` and nothing else, so a client's own
    /// `rid` cannot spell its way in; `None` admits the bare
    /// `smg-warmup-<ordinal>`, the form of a launcher that draws no nonce.
    /// ASCII letters and digits.
    pub warmup_nonce: Option<String>,
    /// The TLS of the gRPC listener: with `Some`, it serves only clients
    /// whose certificate passes the peer rules, and each of them only the
    /// methods of its rule. `None` serves the plain listener.
    ///
    /// The engine's wire (`ipc_base_url`, `handshake_address`) is plain
    /// text, and so is its KV-event publisher. With `Some` they stay on
    /// this host: an `ipc://` path or a loopback `tcp://` address, and any
    /// other is refused.
    pub tls: Option<ServicerTls>,
}

impl ServicerConfig {
    /// A servicer on `bind_address` for one engine that dials
    /// `handshake_address`, with its data plane under `ipc_base_url`, no
    /// tokenizer directory, the crate's start-up bounds
    /// ([`DEFAULT_ENGINE_STARTUP_TIMEOUT`], [`DEFAULT_ENGINE_STARTUP_CEILING`])
    /// and its silence bound ([`DEFAULT_ENGINE_SILENCE_TIMEOUT`],
    /// [`DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC`]).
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
            tls: None,
        }
    }

    /// The engine-silence bound as the connected engine's client takes it.
    pub(crate) fn silence_bounds(&self) -> SilenceBounds {
        SilenceBounds {
            window: self.engine_silence_timeout,
            prefill_tokens_per_sec: self.engine_prefill_tokens_per_sec,
        }
    }

    /// The checks every servicer runs before it binds: the shape of the
    /// three endpoints, at least one engine, and positive bounds. The first
    /// check that fails names its field.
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
        if let Some(tls) = &self.tls {
            tls.validate()?;
            // Under TLS a caller of the gRPC side shows a certificate that
            // passes. The engine's wire carries the same requests in plain
            // text, with no check of who connects. So it stays on this
            // host: an address another host reaches would be a way around
            // the listener's rules.
            for (field, address) in [
                ("ipc_base_url", &self.ipc_base_url),
                ("handshake_address", &self.handshake_address),
            ] {
                if !stays_on_this_host(address) {
                    return Err(ServicerError::InvalidConfig(format!(
                        "{field} must be ipc://<path> or a loopback tcp:// address when the \
                         servicer serves under TLS: the engine's wire is plain text"
                    )));
                }
            }
        }
        Ok(())
    }

    /// [`Self::validate`], with the engine's KV-event publisher as the
    /// launcher configured it. Every servicer runs this before it binds.
    ///
    /// Under TLS the publisher stays on this host, as the engine's wire
    /// does. Its events carry the token ids of cached prompts in plain
    /// text, to any subscriber: an address another host reaches would hand
    /// them to a peer the listener's rules never saw. And it is an address
    /// the engine binds ([`OneAddress`]): the servicer would relay nothing
    /// from any other, and no error would say so. Nor is it an `ipc://`
    /// path for several data-parallel ranks, which reaches the first rank
    /// alone ([`Publisher::ranks`]). Nor an IPv6 address for a publisher
    /// that binds none ([`Publisher::binds_ipv6`]). Nor `localhost`: the
    /// publisher binds the address, and a bind may resolve no name.
    pub(crate) fn validate_with_publisher(
        &self,
        publisher: &Publisher<'_>,
    ) -> Result<(), ServicerError> {
        self.validate()?;
        if self.tls.is_none() {
            return Ok(());
        }
        publisher.under_tls().map_err(ServicerError::InvalidConfig)
    }
}

/// An engine's KV-event publisher, as its launcher configured it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Publisher<'a> {
    /// Where the publisher sends its events: empty when events are off.
    pub(crate) endpoint: &'a str,
    /// Where it answers a request for past events: empty when it answers
    /// none. Every engine binds this one, whatever it names.
    pub(crate) replay_endpoint: &'a str,
    /// How many data-parallel ranks the engine runs. Each has a publisher
    /// of its own, laid out from the two addresses: a `tcp://` address
    /// gives rank `r` the port `r` after its own. An `ipc://` path has no
    /// such layout here. vLLM and TokenSpeed refuse a rank past the first
    /// on one, SGLang gives it a path of its own, and the servicer's relay
    /// reads the first rank's path for every rank.
    pub(crate) ranks: u32,
    /// What the engine does with a `tcp://` `endpoint` of one address.
    pub(crate) one_address: OneAddress,
    /// Whether the publisher binds an IPv6 address it is given. vLLM's and
    /// SGLang's turn no IPv6 on for one (`ZMQ_IPV6`): the bind of
    /// `tcp://[::1]:5557` fails, and the engine does not start.
    pub(crate) binds_ipv6: bool,
}

/// What an engine's publisher does with a `tcp://` `endpoint` that names one
/// address, such as `tcp://127.0.0.1:5557`.
///
/// The publishers bind an `ipc://` path and an address of every interface
/// (`tcp://*:5557`). To an address of one host they connect: the rule is
/// for a subscriber that binds there. The servicer's relay binds nothing.
/// It connects too, so nothing listens, and no event flows. Without TLS the
/// address of every interface is there to use. Under TLS it is refused, and
/// a loopback address is the one `tcp://` address left.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OneAddress {
    /// The engine binds it, or its rule is not known here.
    Binds,
    /// The engine connects to it: vLLM and TokenSpeed. One whose publisher
    /// binds IPv6 binds an address with `::` in it all the same
    /// ([`Publisher::binds_ipv6`]). The name is the engine's, as a refusal
    /// says it.
    Connects(&'static str),
    /// SGLang. It connects, unless its `--kv-events-config` says
    /// `"bind": true` on a release that reads the flag (0.5.23 and later).
    /// `"bind": false` has such a release connect to every endpoint, an
    /// `ipc://` path too, which it binds when left to itself. `told` is
    /// what this launch says, on such a release: `None` where it says
    /// nothing, or the release reads no flag.
    BindsWhenTold { told: Option<bool> },
}

impl Publisher<'_> {
    /// The check of a servicer under TLS. The refusal starts with the name
    /// of its field, and names the addresses that work for the ranks the
    /// engine runs: an address that the next launch would refuse is no
    /// answer.
    fn under_tls(&self) -> Result<(), String> {
        const ON_THIS_HOST: &str = "ipc://<path> or a loopback tcp:// address";
        const LOOPBACK: &str = "a loopback tcp:// address";
        const UNDER_TLS: &str = "when the servicer serves under TLS";
        const NEXT_PORT: &str = "use a loopback tcp:// address: each rank takes the next port";
        const NO_EVENTS: &str = "leave --kv-events-config out to serve without KV events";
        const IPV6_LOOPBACK: &str = "tcp://[::1]:<port>";
        // What the refusals of `endpoint` name: the addresses that work for
        // one rank, and for several, where an `ipc://` path is refused
        // below. A publisher that binds IPv6 binds the loopback address of
        // IPv6 for the `::` in it, and gives each rank the next port there:
        // TokenSpeed's. vLLM's binds no IPv6, and has none for several.
        let (bound, bound_for_ranks) = match self.one_address {
            OneAddress::Binds => (ON_THIS_HOST, Some(LOOPBACK)),
            OneAddress::Connects(_) if self.binds_ipv6 => {
                ("ipc://<path> or tcp://[::1]:<port>", Some(IPV6_LOOPBACK))
            }
            OneAddress::Connects(_) => ("ipc://<path>", None),
            OneAddress::BindsWhenTold { .. } => (
                "ipc://<path>, or a loopback tcp:// address with \"bind\": true,",
                Some("a loopback tcp:// address with \"bind\": true"),
            ),
        };
        let ranks = self.ranks;
        // The refusal of an address by `reason`, with what works in its
        // place: `one` for one rank, `several` for more.
        let refusal = |field: &str, one: &str, several: Option<&str>, reason: &str| {
            if ranks < 2 {
                return format!("{field} must be {one} {UNDER_TLS}: {reason}");
            }
            match several {
                Some(left) => format!(
                    "{field} must be {left} {UNDER_TLS} with {ranks} data-parallel ranks: \
                     {reason}"
                ),
                None => format!(
                    "{field} has no address left {UNDER_TLS} with {ranks} data-parallel \
                     ranks: {reason}, and an ipc:// path reaches the first rank alone; \
                     {NO_EVENTS}"
                ),
            }
        };
        let addresses = [
            ("kv_events_endpoint", self.endpoint, bound, bound_for_ranks),
            (
                "kv_events_replay_endpoint",
                self.replay_endpoint,
                ON_THIS_HOST,
                Some(LOOPBACK),
            ),
        ];
        for (field, address, one, several) in addresses {
            if !address.is_empty() && !stays_on_this_host(address) {
                return Err(refusal(
                    field,
                    one,
                    several,
                    "the publisher sends the token ids of cached prompts in plain text",
                ));
            }
        }
        // Told not to bind, SGLang connects to its endpoint whatever that
        // names. The servicer's relay connects too, so nothing listens.
        if self.one_address == (OneAddress::BindsWhenTold { told: Some(false) })
            && !self.endpoint.is_empty()
        {
            // An `ipc://` path is refused below for several ranks: the
            // address left for them is the one SGLang is told to bind.
            let instead = if ranks < 2 {
                "leave \"bind\" out for an ipc:// path, or say \"bind\": true".to_string()
            } else {
                format!(
                    "with {ranks} data-parallel ranks, say \"bind\": true with a loopback \
                     tcp:// address: each rank takes the next port"
                )
            };
            return Err(format!(
                "kv_events_endpoint cannot go with \"bind\": false {UNDER_TLS}: SGLang's \
                 publisher (0.5.23 and later) then connects to its endpoint, an ipc:// path \
                 too, and binds nothing there, so no KV event would reach the servicer; \
                 {instead}"
            ));
        }
        let engine = match self.one_address {
            OneAddress::Binds => "the engine",
            OneAddress::Connects(engine) => engine,
            OneAddress::BindsWhenTold { .. } => "SGLang",
        };
        // The loopback address of IPv6 stays on this host, and a publisher
        // that turns no IPv6 on binds nothing there: the engine would end
        // at that bind.
        if !self.binds_ipv6 {
            for (field, address, one, several) in addresses {
                if names_an_ipv6_host(address) {
                    return Err(refusal(
                        field,
                        one,
                        several,
                        &format!(
                            "{engine}'s publisher turns no IPv6 on for an address it is \
                             given, and would not bind this one: its loopback address is \
                             127.0.0.1"
                        ),
                    ));
                }
            }
        }
        // The rule of a publisher that binds IPv6 binds an address with
        // `::` in it, which `tcp://[::1]:5557` has.
        let bound_by_its_form =
            !self.endpoint.starts_with("tcp://") || self.endpoint.contains("::");
        let connects = match self.one_address {
            OneAddress::Connects(engine) if !bound_by_its_form => Some(format!(
                "{engine}'s publisher connects to a tcp:// address of one host{unless}",
                unless = if self.binds_ipv6 {
                    ", unless the address has :: in it"
                } else {
                    ""
                }
            )),
            OneAddress::BindsWhenTold { told: None } if !bound_by_its_form => Some(
                "SGLang's publisher connects to a tcp:// address of one host, unless told to \
                 bind (0.5.23 and later)"
                    .to_string(),
            ),
            _ => None,
        };
        if let Some(connects) = connects {
            return Err(refusal(
                "kv_events_endpoint",
                bound,
                bound_for_ranks,
                &format!(
                    "{connects}, and binds nothing there, so no KV event would reach the \
                     servicer"
                ),
            ));
        }
        // A publisher binds its replay address whatever that names, and
        // the `endpoint` that came this far. A bind may resolve no host
        // name: libzmq 4.3.4 and older resolve none, and end the bind of
        // `tcp://localhost:5557` in "No such device". The engine would end
        // there, after it loaded the model, and its error names no flag.
        for (field, address, one, several) in addresses {
            if names_localhost(address) {
                return Err(refusal(
                    field,
                    one,
                    several,
                    &format!(
                        "{engine}'s publisher binds this address, and a bind may resolve no \
                         host name (libzmq 4.3.4 and older resolve none): write its \
                         loopback address as {loopback}",
                        loopback = if self.binds_ipv6 {
                            "127.0.0.1 or [::1]"
                        } else {
                            "127.0.0.1"
                        }
                    ),
                ));
            }
        }
        if self.ranks < 2 {
            return Ok(());
        }
        // What is left on this host for several ranks. Without TLS an
        // address of every interface serves them, as before.
        let endpoint_instead = match self.one_address {
            OneAddress::Binds => NEXT_PORT,
            OneAddress::Connects(_) if self.binds_ipv6 => {
                "use tcp://[::1]:<port>: each rank takes the next port"
            }
            OneAddress::Connects(_) => NO_EVENTS,
            OneAddress::BindsWhenTold { .. } => {
                "use a loopback tcp:// address with \"bind\": true (SGLang 0.5.23 and later): \
                 each rank takes the next port"
            }
        };
        for (field, address, instead) in [
            ("kv_events_endpoint", self.endpoint, endpoint_instead),
            ("kv_events_replay_endpoint", self.replay_endpoint, NEXT_PORT),
        ] {
            if address.starts_with("ipc://") {
                return Err(format!(
                    "{field} cannot be an ipc:// path {UNDER_TLS} with {ranks} data-parallel \
                     ranks: each rank has a publisher of its own, and the servicer reaches \
                     the first alone on an ipc:// path; {instead}",
                    ranks = self.ranks
                ));
            }
        }
        Ok(())
    }
}

/// Whether a `tcp://` address names its host by an IPv6 address, as
/// `tcp://[::1]:5557` does.
fn names_an_ipv6_host(address: &str) -> bool {
    address.strip_prefix("tcp://").is_some_and(|authority| {
        authority
            .rsplit_once(':')
            .is_some_and(|(host, _port)| host.contains(':'))
    })
}

/// Whether an engine address is one this host alone reaches: an `ipc://`
/// path, or a `tcp://` address on the loopback interface.
fn stays_on_this_host(address: &str) -> bool {
    match tcp_host(address) {
        Some(host) => host == LOCALHOST || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback()),
        None => address.starts_with("ipc://"),
    }
}

/// The name of this host's loopback interface. It stays on this host
/// ([`stays_on_this_host`]), and is no address for a publisher to bind
/// ([`names_localhost`]).
const LOCALHOST: &str = "localhost";

/// Whether a `tcp://` address names its host as `localhost`, where an IP
/// address such as `127.0.0.1` would stand.
fn names_localhost(address: &str) -> bool {
    tcp_host(address) == Some(LOCALHOST)
}

/// The host of a `tcp://` address, without the brackets of an IPv6
/// address. `None` for an address of another transport.
fn tcp_host(address: &str) -> Option<&str> {
    let authority = address.strip_prefix("tcp://")?;
    let host = authority
        .rsplit_once(':')
        .map_or(authority, |(host, _port)| host);
    Some(
        host.strip_prefix('[')
            .and_then(|host| host.strip_suffix(']'))
            .unwrap_or(host),
    )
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

#[cfg(test)]
#[path = "../tests/unit/servicer_config/tests.rs"]
mod tests;
