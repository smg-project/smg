//! One parser and one canonical key for every worker address in the gateway.
//!
//! Worker addresses arrive in several spellings for the same backend: bare
//! `host:port` from discovery, `http://`/`grpc://` forms from configuration
//! and the admin API, `ipc://` paths and `tcp://` addresses for ZMQ, and a
//! `@rank` suffix that the registration workflow appends when it expands a
//! data-parallel worker. Before this module each consumer stripped what it
//! cared about with its own ad-hoc string handling, and those implementations disagreed — notably on `@` inside
//! an IPC path or an address such as `http://user@worker:3000`, and on
//! uppercase schemes.
//!
//! [`Endpoint`] parses a spelling once; [`EndpointKey`] answers "is this the
//! same backend?" for snapshot uniqueness, registry lookup, ownership grouping,
//! and removal. The key is scheme- and rank-stripped, so `http://h:p`,
//! `grpc://h:p`, `h:p`, and `h:p@3` all share one key — which is what lets the
//! reconciler notice a stale-scheme sibling occupying an address it wants.
//!
//! What the key deliberately does *not* normalize: a missing port is not filled
//! in from the scheme's default, so `http://h` and `h:80` stay distinct. The
//! gateway never dials a worker on an implied port, and guessing one would make
//! two genuinely different registrations collide.

use std::{
    fmt,
    net::{IpAddr, Ipv6Addr},
};

/// Transports a worker endpoint can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Scheme {
    Http,
    Https,
    Grpc,
    Grpcs,
    Ipc,
    /// A ZMQ worker whose engines dial from other hosts.
    Tcp,
}

impl Scheme {
    /// The prefix as written, including `://`.
    pub fn as_prefix(self) -> &'static str {
        match self {
            Scheme::Http => "http://",
            Scheme::Https => "https://",
            Scheme::Grpc => "grpc://",
            Scheme::Grpcs => "grpcs://",
            Scheme::Ipc => "ipc://",
            Scheme::Tcp => "tcp://",
        }
    }

    /// Match a scheme prefix case-insensitively, returning it and the rest.
    /// An address has a scheme when it starts with one of these, and has
    /// none otherwise: a `://` further in is part of what follows.
    pub fn split_from(input: &str) -> Option<(Scheme, &str)> {
        const SCHEMES: [Scheme; 6] = [
            Scheme::Http,
            Scheme::Https,
            Scheme::Grpc,
            Scheme::Grpcs,
            Scheme::Ipc,
            Scheme::Tcp,
        ];
        SCHEMES.into_iter().find_map(|scheme| {
            let prefix = scheme.as_prefix();
            let head = input.get(..prefix.len())?;
            head.eq_ignore_ascii_case(prefix)
                .then(|| (scheme, &input[prefix.len()..]))
        })
    }

    /// Whether an explicit network URL adds only a transport to a legacy bare address.
    pub fn qualifies_bare_url(url: &str, bare: &str) -> bool {
        matches!(Self::split_from(url),
            Some((Self::Http | Self::Https | Self::Grpc | Self::Grpcs, rest)) if rest == bare)
    }

    /// Legacy publications can omit a network scheme. Two explicit URLs
    /// agree only on the same transport, and everything after the scheme
    /// (including the port, credentials and path) keeps its spelling.
    pub fn matching_worker_urls(left: &str, right: &str) -> bool {
        left == right
            || match (Self::split_from(left), Self::split_from(right)) {
                (Some((a, rest)), Some((b, other))) => {
                    matches!(a, Self::Http | Self::Https | Self::Grpc | Self::Grpcs)
                        && a == b
                        && rest == other
                }
                (Some(_), None) => Self::qualifies_bare_url(left, right),
                (None, Some(_)) => Self::qualifies_bare_url(right, left),
                (None, None) => false,
            }
    }

    /// Whether this scheme carries a socket path rather than a host and port.
    fn is_ipc(self) -> bool {
        matches!(self, Scheme::Ipc)
    }
}

/// The address half of an endpoint.
///
/// `ipc://` lives here rather than in a separate `ipc_path` field so that an
/// IPC endpoint cannot also carry a port.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Host {
    /// An IPv4 or IPv6 literal. IPv6 is stored parsed, so `[::1]` and
    /// `[0:0:0:0:0:0:0:1]` compare and render identically.
    Ip(IpAddr),
    /// A DNS name, lowercased (DNS is case-insensitive).
    Name(String),
    /// A filesystem socket path from an `ipc://` endpoint.
    IpcPath(String),
}

/// Why a spelling could not be parsed as a worker endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointError {
    /// Nothing, or only a scheme.
    Empty,
    /// A `@rank` suffix where a base endpoint was required.
    UnexpectedRank { rank: usize },
    /// A bracketed host that is not a valid IPv6 literal, or an unclosed one.
    MalformedIpv6 { host: String },
    /// A port that is not a number in `1..=65535`.
    InvalidPort { port: String },
    /// A host containing a character that cannot appear in one.
    InvalidHost { host: String },
}

impl fmt::Display for EndpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EndpointError::Empty => write!(f, "endpoint is empty"),
            EndpointError::UnexpectedRank { rank } => write!(
                f,
                "endpoint carries a DP rank suffix '@{rank}'; a base endpoint was expected"
            ),
            EndpointError::MalformedIpv6 { host } => {
                write!(f, "malformed IPv6 host '{host}'")
            }
            EndpointError::InvalidPort { port } => write!(f, "invalid port '{port}'"),
            EndpointError::InvalidHost { host } => write!(f, "invalid host '{host}'"),
        }
    }
}

impl std::error::Error for EndpointError {}

/// A worker address, parsed once.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Endpoint {
    scheme: Option<Scheme>,
    /// Anything before the authority's final `@`. `validate_worker_url`
    /// accepts `http://user:pass@worker:3000`, so it has to survive into the
    /// key rather than being rejected or folded into the host, where its
    /// second colon would look like an unbracketed IPv6 literal.
    userinfo: Option<String>,
    host: Host,
    port: Option<u16>,
    /// What follows the authority, when the address carries anything: a
    /// path prefix (`validate_worker_url` accepts `http://proxy:8080/engine`,
    /// and `endpoint_url` appends the route to it, so the prefix is part of
    /// which backend this names), with any query or fragment as written.
    /// Stored from its leading `/`, `?` or `#` and without a trailing slash.
    path: Option<String>,
}

/// Canonical identity of a backend: scheme- and rank-stripped.
///
/// Two endpoints share a key exactly when they name the same backend, however
/// they were spelled.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EndpointKey(String);

impl fmt::Debug for EndpointKey {
    /// A key that carries userinfo would print a password, and the bare
    /// string cannot say which half is which. A key holding an `@` is
    /// therefore masked whole; one without is printed, because that is the
    /// common case and the one worth reading in a failing assertion.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.contains('@') {
            f.write_str("EndpointKey(<redacted>)")
        } else {
            f.debug_tuple("EndpointKey").field(&self.0).finish()
        }
    }
}

impl EndpointKey {
    /// The key as stored.
    ///
    /// This is a lookup and comparison value, and it retains any userinfo the
    /// address carried, so it can name credentials. It is deliberately not
    /// `Display`: use [`Endpoint::redacted`] for anything a person reads.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Endpoint {
    /// Parse a base endpoint, rejecting a `@rank` suffix.
    ///
    /// Provider records and configuration name backends, not the per-rank
    /// workers the registration workflow derives from them, so a rank here is
    /// a mistake worth surfacing rather than silently dropping.
    pub fn parse(input: &str) -> Result<Self, EndpointError> {
        match Self::parse_with_rank(input)? {
            (_, Some(rank)) => Err(EndpointError::UnexpectedRank { rank }),
            (endpoint, None) => Ok(endpoint),
        }
    }

    /// Parse an endpoint that may carry the workflow's `@rank` suffix.
    ///
    /// A suffix counts as a rank only when every character after the final `@`
    /// is a digit. An `@` followed by anything else stays put: in an authority
    /// it is split off as userinfo further down, and in an IPC path it is part
    /// of the path. An `@` and digits at the end are always split off, even
    /// where they are a userinfo before a host of digits or the end of a socket
    /// path: an address that carries no rank goes through `parse_unranked`.
    pub fn parse_with_rank(input: &str) -> Result<(Self, Option<usize>), EndpointError> {
        let (body, rank) = split_rank(input.trim());
        Ok((Self::parse_body(body)?, rank))
    }

    /// Parse an address that carries no rank: nothing is split off its end.
    /// An `@` and digits there are a userinfo before a host of digits, or
    /// bytes of an IPC path. A worker's spec says which of its addresses
    /// carries a rank (`WorkerSpec::url_is_ranked`).
    fn parse_unranked(input: &str) -> Result<Self, EndpointError> {
        Self::parse_body(input.trim())
    }

    /// The address behind the rank's split: an IPC path whole, or an
    /// authority and the path behind it.
    fn parse_body(body: &str) -> Result<Self, EndpointError> {
        let (scheme, rest) = match Scheme::split_from(body) {
            Some((scheme, rest)) => (Some(scheme), rest),
            None => (None, body),
        };
        if rest.is_empty() {
            return Err(EndpointError::Empty);
        }

        if scheme.is_some_and(Scheme::is_ipc) {
            return Ok(Endpoint {
                scheme,
                userinfo: None,
                host: Host::IpcPath(rest.to_string()),
                port: None,
                path: None,
            });
        }

        let (authority, path) = split_path(rest);
        if authority.is_empty() {
            return Err(EndpointError::Empty);
        }
        let (userinfo, hostport) = match authority.rsplit_once('@') {
            Some((userinfo, hostport)) => (Some(userinfo.to_string()), hostport),
            None => (None, authority),
        };
        if hostport.is_empty() {
            return Err(EndpointError::Empty);
        }
        let (host, port) = split_host_port(hostport)?;
        Ok(Endpoint {
            scheme,
            userinfo,
            host,
            port,
            path,
        })
    }

    pub fn scheme(&self) -> Option<Scheme> {
        self.scheme
    }

    pub fn host(&self) -> &Host {
        &self.host
    }

    pub fn port(&self) -> Option<u16> {
        self.port
    }

    /// What follows the authority (a path prefix, query or fragment), if the
    /// address carries anything.
    pub fn path(&self) -> Option<&str> {
        self.path.as_deref()
    }

    /// Whether this endpoint names an `ipc://` socket.
    pub fn is_ipc(&self) -> bool {
        matches!(self.host, Host::IpcPath(_))
    }

    /// The canonical identity: no scheme, no rank, IPv6 in its shortest form.
    ///
    /// `ipc://` is stripped like every other scheme, so a scheme-less query
    /// selects an IPC registration just as it selects an HTTP one. A socket
    /// path is a filesystem path, so in practice it cannot collide with a
    /// `host:port`; a contrived path shaped like one would.
    pub fn key(&self) -> EndpointKey {
        let path = self.path.as_deref().unwrap_or("");
        let user = self
            .userinfo
            .as_deref()
            .map(|u| format!("{u}@"))
            .unwrap_or_default();
        EndpointKey(match (&self.host, self.port) {
            (Host::IpcPath(socket), _) => socket.clone(),
            (host, Some(port)) => format!("{user}{}:{port}{path}", render_host(host)),
            (host, None) => format!("{user}{}{path}", render_host(host)),
        })
    }

    /// The form to submit when something has to look this endpoint up again
    /// by string, as a removal job does.
    ///
    /// Identical to [`Self::key`] for a network address. An IPC endpoint keeps
    /// its `ipc://` prefix, because its key is a bare socket path and a bare
    /// path is not a parseable address — feeding the key back would select
    /// nothing.
    pub fn lookup_form(&self) -> String {
        match &self.host {
            Host::IpcPath(socket) => format!("ipc://{socket}"),
            _ => self.key().0,
        }
    }

    /// Render the endpoint as written, preserving the scheme and bracketing
    /// IPv6. Round-trips through [`Self::parse`].
    pub fn render(&self) -> String {
        let prefix = self.scheme.map(Scheme::as_prefix).unwrap_or("");
        let path = self.path.as_deref().unwrap_or("");
        let user = self
            .userinfo
            .as_deref()
            .map(|u| format!("{u}@"))
            .unwrap_or_default();
        match (&self.host, self.port) {
            (Host::IpcPath(socket), _) => format!("ipc://{socket}"),
            (host, Some(port)) => format!("{prefix}{user}{}:{port}{path}", render_host(host)),
            (host, None) => format!("{prefix}{user}{}{path}", render_host(host)),
        }
    }

    /// A form safe to log: any userinfo is masked whole, and the address
    /// ends at its path (a query or fragment is no part of the address and
    /// may carry a token).
    ///
    /// The username goes with the secret: a token is often the username (the
    /// API-key shape `http://token@host`, or `https://token:x-oauth-basic@host`),
    /// so a mask that kept it would print the credential. Two registrations
    /// at one address are told apart by their key, never by a log line.
    pub fn redacted(&self) -> String {
        Endpoint {
            userinfo: self.userinfo.as_ref().map(|_| "***".to_string()),
            path: self
                .path
                .as_deref()
                .map(|path| path.split(['?', '#']).next().unwrap_or_default())
                .filter(|path| !path.is_empty() && *path != "/")
                .map(str::to_string),
            ..self.clone()
        }
        .render()
    }

    /// `redacted` for an address string, as a log line writes a worker's
    /// address: parsed with the workflow's `@rank` suffix a DP-aware worker's
    /// address carries and masked, the rank written back after the masked
    /// address; one the parser refuses (no registered address is) is written
    /// as a marker, never raw. The one rendering every log line, refusal
    /// message and start-up line of the gateway writes a worker's address
    /// through.
    pub fn redacted_str(input: &str) -> String {
        match Self::parse_with_rank(input) {
            Ok((endpoint, Some(rank))) => format!("{}@{rank}", endpoint.redacted()),
            Ok((endpoint, None)) => endpoint.redacted(),
            Err(_) => "<unparsable address>".to_string(),
        }
    }

    /// [`Self::redacted_str`] for an address that carries no rank: nothing
    /// is split off its end. A userinfo before a host of digits is masked,
    /// and a socket path that ends in an `@` and digits is written whole.
    pub(crate) fn redacted_str_unranked(input: &str) -> String {
        Self::parse_unranked(input).map_or_else(
            |_| "<unparsable address>".to_string(),
            |endpoint| endpoint.redacted(),
        )
    }

    /// The address as a request's success path shows it: the routed-worker
    /// response header, the cache-trace header and the request-sent event.
    /// An address without userinfo, query or fragment is the registered
    /// string, byte for byte, so the header a client matches against the
    /// address it registered does not change; one with userinfo is
    /// [`Self::redacted_str`]'s form (the userinfo masked whole, a DP rank
    /// kept), one with a query or fragment is cut at its path like it (they
    /// may carry a token), and so is one the parser refuses. It reads a
    /// rank out of any address it is handed. A worker's own address is
    /// rendered by its spec's rule (`WorkerSpec::redacted_url`), once at
    /// registration, and nothing on a request path parses.
    pub fn redacted_url(input: &str) -> String {
        match Self::parse_with_rank(input) {
            Ok((endpoint, _)) if endpoint.shows_as_written(input) => input.to_string(),
            _ => Self::redacted_str(input),
        }
    }

    /// [`Self::redacted_url`] for an address that carries no rank, over
    /// [`Self::redacted_str_unranked`]'s parse.
    pub(crate) fn redacted_url_unranked(input: &str) -> String {
        match Self::parse_unranked(input) {
            Ok(endpoint) if endpoint.shows_as_written(input) => input.to_string(),
            _ => Self::redacted_str_unranked(input),
        }
    }

    /// Whether the address shows as the string it was parsed from, byte for
    /// byte: it holds no userinfo, and the string no query or fragment.
    fn shows_as_written(&self, input: &str) -> bool {
        self.userinfo.is_none() && !input.contains(['?', '#'])
    }

    /// Whether the address carries userinfo: a username, a password or a
    /// token.
    pub fn has_credentials(&self) -> bool {
        self.userinfo.is_some()
    }

    /// Whether the userinfo holds a character `ends` takes. The worker URL
    /// door asks with the characters at which a URL client ends an
    /// authority: the userinfo here runs to the last `@` before the path,
    /// which starts behind a bracketed host, so it may run past one of them.
    pub fn userinfo_holds(&self, ends: impl Fn(char) -> bool) -> bool {
        self.userinfo
            .as_deref()
            .is_some_and(|userinfo| userinfo.contains(ends))
    }

    /// The address without its userinfo: what is written where an address
    /// must be read back and may not carry a credential (the manifest
    /// export). The scheme, host, port and path stay.
    pub fn without_credentials(&self) -> Self {
        Self {
            userinfo: None,
            ..self.clone()
        }
    }
}

impl fmt::Debug for Endpoint {
    /// Masked like [`Self::redacted`]. The derive would have printed
    /// `userinfo: Some("user:pass")`, and `?endpoint` is the usual idiom when
    /// debugging the reconciler.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Endpoint").field(&self.redacted()).finish()
    }
}

impl fmt::Display for Endpoint {
    /// Redacted, so an endpoint cannot leak a password into a log by being
    /// formatted. [`Endpoint::render`] gives the exact address.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.redacted())
    }
}

/// Canonical key for a spelling, without building an [`Endpoint`].
///
/// Convenience for lookup paths that only need identity.
pub fn endpoint_key(input: &str) -> Result<EndpointKey, EndpointError> {
    Endpoint::parse_with_rank(input).map(|(endpoint, _)| endpoint.key())
}

fn render_host(host: &Host) -> String {
    match host {
        Host::Ip(IpAddr::V6(addr)) => format!("[{addr}]"),
        Host::Ip(IpAddr::V4(addr)) => addr.to_string(),
        Host::Name(name) => name.clone(),
        Host::IpcPath(path) => path.clone(),
    }
}

/// Split a trailing `@<digits>` rank suffix, if there is one.
fn split_rank(input: &str) -> (&str, Option<usize>) {
    let Some(at) = input.rfind('@') else {
        return (input, None);
    };
    let suffix = &input[at + 1..];
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return (input, None);
    }
    match suffix.parse::<usize>() {
        Ok(rank) => (&input[..at], Some(rank)),
        // A run of digits too long for usize is not a rank anyone assigned.
        Err(_) => (input, None),
    }
}

/// Split an authority from what follows it: a path prefix, or a query or
/// fragment written without one.
///
/// The authority ends at the first `/`, `?` or `#`, as a URL's does, so an
/// `@` inside a query or fragment (`host:port?token=a@b`) is never read as
/// the userinfo delimiter further down. The search starts after a bracketed
/// IPv6 host so the brackets' own colons and the authority are never
/// mistaken for a path.
fn split_path(rest: &str) -> (&str, Option<String>) {
    // Only a bracketed host has brackets to skip. Searching for `]`
    // unconditionally let one inside a path hide the `/` that preceded it.
    let after_brackets = if rest.starts_with('[') {
        rest.find(']').map_or(0, |close| close + 1)
    } else {
        0
    };
    let Some(offset) = rest[after_brackets..].find(['/', '?', '#']) else {
        return (rest, None);
    };
    let at = after_brackets + offset;
    let path = rest[at..].trim_end_matches('/');
    if path.is_empty() {
        // A bare trailing slash names the same backend; `endpoint_url` appends
        // a route that already starts with one.
        return (&rest[..at], None);
    }
    (&rest[..at], Some(path.to_string()))
}

fn split_host_port(rest: &str) -> Result<(Host, Option<u16>), EndpointError> {
    if let Some(close) = rest.find(']') {
        // Bracketed IPv6, optionally followed by `:port`.
        if !rest.starts_with('[') {
            return Err(EndpointError::MalformedIpv6 {
                host: rest.to_string(),
            });
        }
        let literal = &rest[1..close];
        let addr: Ipv6Addr = literal.parse().map_err(|_| EndpointError::MalformedIpv6 {
            host: literal.to_string(),
        })?;
        let tail = &rest[close + 1..];
        let port = match tail.strip_prefix(':') {
            Some(port) => Some(parse_port(port)?),
            None if tail.is_empty() => None,
            None => {
                return Err(EndpointError::MalformedIpv6 {
                    host: rest.to_string(),
                })
            }
        };
        return Ok((Host::Ip(IpAddr::V6(addr)), port));
    }

    if rest.starts_with('[') {
        return Err(EndpointError::MalformedIpv6 {
            host: rest.to_string(),
        });
    }

    // An unbracketed IPv6 literal has more than one colon; treat it as a host
    // with no port rather than mis-splitting it.
    if rest.matches(':').count() > 1 {
        let addr: Ipv6Addr = rest.parse().map_err(|_| EndpointError::MalformedIpv6 {
            host: rest.to_string(),
        })?;
        return Ok((Host::Ip(IpAddr::V6(addr)), None));
    }

    let (host, port) = match rest.split_once(':') {
        Some((host, port)) => (host, Some(parse_port(port)?)),
        None => (rest, None),
    };
    Ok((parse_host(host)?, port))
}

fn parse_port(port: &str) -> Result<u16, EndpointError> {
    match port.parse::<u16>() {
        Ok(0) | Err(_) => Err(EndpointError::InvalidPort {
            port: port.to_string(),
        }),
        Ok(port) => Ok(port),
    }
}

fn parse_host(host: &str) -> Result<Host, EndpointError> {
    if host.is_empty() {
        return Err(EndpointError::Empty);
    }
    if let Ok(addr) = host.parse::<IpAddr>() {
        return Ok(Host::Ip(addr));
    }
    // Conservative: a DNS name, and nothing that would change how the key is
    // read back (no path, query, or whitespace).
    // Userinfo was split off at the authority's final `@` before this point,
    // so a host reaching here can no longer contain one — `@` is rejected to
    // hold that invariant here rather than leaving it implied by the caller.
    if host.bytes().any(|b| {
        b.is_ascii_whitespace() || matches!(b, b'/' | b'?' | b'#' | b'\\' | b'[' | b']' | b'@')
    }) {
        return Err(EndpointError::InvalidHost {
            host: host.to_string(),
        });
    }
    Ok(Host::Name(host.to_ascii_lowercase()))
}

/// `url` without `scheme` when it starts with it, in any letter case.
pub fn strip_scheme<'a>(url: &'a str, scheme: &str) -> Option<&'a str> {
    url.get(..scheme.len())
        .filter(|prefix| prefix.eq_ignore_ascii_case(scheme))
        .map(|_| &url[scheme.len()..])
}

/// Strip protocol prefix (http://, https://, grpc://, grpcs://) from URL.
pub fn strip_protocol(url: &str) -> String {
    for scheme in ["http://", "https://", "grpc://", "grpcs://"] {
        if let Some(rest) = strip_scheme(url, scheme) {
            return rest.to_string();
        }
    }
    url.to_string()
}

/// Ensure URL has a gRPC scheme — handles bare `host:port` and HTTP(S) inputs.
/// An `https://` address becomes `grpcs://`, never a plaintext dial.
pub fn grpc_base_url(url: &str) -> String {
    if strip_scheme(url, "grpc://").is_some() || strip_scheme(url, "grpcs://").is_some() {
        url.trim_end_matches('/').to_string()
    } else if let Some(address) = strip_scheme(url, "https://") {
        format!("grpcs://{}", address.trim_end_matches('/'))
    } else {
        format!("grpc://{}", strip_protocol(url).trim_end_matches('/'))
    }
}

/// The registration address of a gRPC worker whose address is written as a
/// dial URI. A gRPC channel is dialled by an HTTP-scheme URI, while a
/// registration names a gRPC worker by the `grpc://` scheme: a leading
/// `http://` becomes `grpc://`. Any other address is given back as written;
/// unlike [`grpc_base_url`], an `https://` scheme, a bare `host:port`, an
/// upper-case scheme and a closing slash all stay.
pub fn grpc_registration_url(url: &str) -> String {
    url.strip_prefix("http://")
        .map_or_else(|| url.to_owned(), |address| format!("grpc://{address}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_of(input: &str) -> String {
        endpoint_key(input).expect(input).as_str().to_string()
    }

    #[test]
    fn every_scheme_spelling_of_one_backend_shares_a_key() {
        for spelling in [
            "10.0.0.1:8080",
            "http://10.0.0.1:8080",
            "https://10.0.0.1:8080",
            "grpc://10.0.0.1:8080",
            "grpcs://10.0.0.1:8080",
            "HTTP://10.0.0.1:8080",
            "GrPc://10.0.0.1:8080",
            "10.0.0.1:8080@0",
            "http://10.0.0.1:8080@7",
        ] {
            assert_eq!(key_of(spelling), "10.0.0.1:8080", "{spelling}");
        }
    }

    #[test]
    fn ipv6_spellings_normalize_to_one_key() {
        for spelling in [
            "[::1]:8080",
            "[0:0:0:0:0:0:0:1]:8080",
            "http://[::1]:8080",
            "grpc://[0000:0000:0000:0000:0000:0000:0000:0001]:8080@2",
        ] {
            assert_eq!(key_of(spelling), "[::1]:8080", "{spelling}");
        }
    }

    #[test]
    fn dns_names_are_case_folded() {
        assert_eq!(key_of("Worker-1.NS.svc:8080"), "worker-1.ns.svc:8080");
    }

    #[test]
    fn ipc_paths_are_scheme_stripped_and_survive_at_signs() {
        assert_eq!(key_of("ipc:///tmp/w.sock"), "/tmp/w.sock");
        // The old `split('@').next()` truncated this to `/tmp/a`.
        assert_eq!(key_of("ipc:///tmp/a@b.sock"), "/tmp/a@b.sock");
        // A scheme-less query reaches an IPC registration, as it always has.
        assert_eq!(key_of("ipc://worker:3000"), key_of("worker:3000"));
    }

    /// A ZMQ worker served over TCP is a host and port like any network
    /// address, and renders back with its scheme.
    #[test]
    fn a_tcp_zmq_address_is_a_host_and_port() {
        let endpoint = Endpoint::parse("tcp://10.0.0.5:31000").unwrap();
        assert_eq!(endpoint.scheme(), Some(Scheme::Tcp));
        assert_eq!(endpoint.port(), Some(31000));
        assert!(!endpoint.is_ipc());
        assert_eq!(endpoint.key().as_str(), "10.0.0.5:31000");
        assert_eq!(endpoint.render(), "tcp://10.0.0.5:31000");
    }

    #[test]
    fn ipc_rank_suffix_is_a_rank_not_part_of_the_path() {
        let (endpoint, rank) = Endpoint::parse_with_rank("ipc:///tmp/w.sock@3").unwrap();
        assert_eq!(rank, Some(3));
        assert_eq!(endpoint.key().as_str(), "/tmp/w.sock");
        assert_eq!(endpoint.render(), "ipc:///tmp/w.sock");
    }

    #[test]
    fn rank_is_split_only_when_the_suffix_is_all_digits() {
        assert_eq!(
            Endpoint::parse_with_rank("10.0.0.1:8080@2").unwrap().1,
            Some(2)
        );
        // Not a rank, so the `@` separates userinfo from a host, which is how
        // `url::Url` reads it too. Either way the key is not truncated.
        let (endpoint, rank) = Endpoint::parse_with_rank("10.0.0.1:8080@abc").unwrap();
        assert_eq!(rank, None);
        assert_eq!(endpoint.key().as_str(), "10.0.0.1:8080@abc");
    }

    /// The registry holds workers registered as `http://user@worker:3000`, so
    /// an `@` in the address belongs to the address. `canonical_host_port`
    /// split on the first one and returned `user`.
    #[test]
    fn an_at_sign_in_the_address_is_kept_not_truncated() {
        assert_eq!(key_of("http://user@worker:3000"), "user@worker:3000");
        // Credentials carry a second colon, which read as an unbracketed IPv6
        // literal before userinfo became its own component. `url::Url` accepts
        // this shape, so `validate_worker_url` lets it register.
        assert_eq!(
            key_of("http://user:pass@worker:3000"),
            "user:pass@worker:3000"
        );
        assert_eq!(
            key_of("grpc://user:pass@worker:3000@1"),
            "user:pass@worker:3000"
        );
        let (endpoint, rank) = Endpoint::parse_with_rank("http://user@worker:3000@0").unwrap();
        assert_eq!(rank, Some(0));
        assert_eq!(endpoint.key().as_str(), "user@worker:3000");
        // A prefix of the address is not the same backend.
        assert_ne!(key_of("http://user"), key_of("http://user@worker:3000"));
    }

    /// The authority ends at the first `/`, `?` or `#`, so an `@` inside a
    /// query or fragment written without a path is part of it, not the
    /// userinfo delimiter. Before, `grpc://host:9000?token=a@b` parsed as the
    /// userinfo `host:9000?token=a` on the host `b`: a spurious "carries
    /// userinfo" warning, a masked form naming the wrong host and a key that
    /// was not the backend's. The same tail without an `@` parses the same
    /// way; before, the port parser read `9000?token=x` and refused it, while
    /// `validate_worker_url` accepted the URL, so such a worker registered but
    /// could not be found again by its address.
    #[test]
    fn an_at_sign_inside_a_query_or_fragment_is_not_userinfo() {
        for (spelling, key, masked) in [
            (
                "grpc://host:9000?token=a@b",
                "host:9000?token=a@b",
                "grpc://host:9000",
            ),
            (
                "grpc://host:9000?token=x",
                "host:9000?token=x",
                "grpc://host:9000",
            ),
            ("http://host:9000#a@b", "host:9000#a@b", "http://host:9000"),
            (
                "http://[fd00::1]:9000?token=a@b",
                "[fd00::1]:9000?token=a@b",
                "http://[fd00::1]:9000",
            ),
        ] {
            let endpoint = Endpoint::parse(spelling).expect(spelling);
            assert!(!endpoint.has_credentials(), "{spelling}");
            assert_eq!(endpoint.port(), Some(9000), "{spelling}");
            assert_eq!(endpoint.key().as_str(), key, "{spelling}");
            assert_eq!(endpoint.redacted(), masked, "{spelling}");
            assert_eq!(Endpoint::redacted_url(spelling), masked, "{spelling}");
            assert_eq!(endpoint.render(), spelling, "{spelling}");
        }
        // Userinfo is still read, at the authority's own last `@`: a
        // username, a `user:p@ss` pair, and either beside a query.
        for (spelling, key) in [
            ("http://user@host:9000", "user@host:9000"),
            ("http://user:p@ss@host:9000", "user:p@ss@host:9000"),
            ("http://user@host:9000?x@y", "user@host:9000?x@y"),
        ] {
            let endpoint = Endpoint::parse(spelling).expect(spelling);
            assert!(endpoint.has_credentials(), "{spelling}");
            assert_eq!(endpoint.key().as_str(), key, "{spelling}");
            assert_eq!(endpoint.redacted(), "http://***@host:9000", "{spelling}");
        }
        // A rank after a query is still the rank.
        let (endpoint, rank) = Endpoint::parse_with_rank("grpc://host:9000?x@y@2").unwrap();
        assert_eq!(rank, Some(2));
        assert!(!endpoint.has_credentials());
        assert_eq!(endpoint.key().as_str(), "host:9000?x@y");
    }

    #[test]
    fn parse_rejects_a_rank_but_parse_with_rank_accepts_it() {
        assert_eq!(
            Endpoint::parse("10.0.0.1:8080@2").unwrap_err(),
            EndpointError::UnexpectedRank { rank: 2 }
        );
        assert!(Endpoint::parse_with_rank("10.0.0.1:8080@2").is_ok());
    }

    #[test]
    fn render_round_trips_through_parse() {
        for spelling in [
            "10.0.0.1:8080",
            "http://10.0.0.1:8080",
            "grpcs://worker.ns.svc:9000",
            "[::1]:8080",
            "http://[fd00::1]:8080",
            "ipc:///tmp/w.sock",
            "worker",
        ] {
            let parsed = Endpoint::parse(spelling).expect(spelling);
            let rendered = parsed.render();
            let reparsed = Endpoint::parse(&rendered).expect(&rendered);
            assert_eq!(parsed, reparsed, "{spelling} -> {rendered}");
        }
    }

    #[test]
    fn render_brackets_ipv6_so_the_port_stays_readable() {
        let endpoint = Endpoint::parse("http://[fd00::1]:8080").unwrap();
        assert_eq!(endpoint.render(), "http://[fd00::1]:8080");
    }

    #[test]
    fn a_missing_port_is_not_filled_in_from_the_scheme() {
        assert_ne!(key_of("http://worker"), key_of("worker:80"));
        assert_eq!(key_of("http://worker"), "worker");
    }

    #[test]
    fn malformed_input_is_rejected() {
        assert_eq!(Endpoint::parse("").unwrap_err(), EndpointError::Empty);
        assert_eq!(
            Endpoint::parse("http://").unwrap_err(),
            EndpointError::Empty
        );
        assert!(matches!(
            Endpoint::parse("10.0.0.1:0").unwrap_err(),
            EndpointError::InvalidPort { .. }
        ));
        assert!(matches!(
            Endpoint::parse("10.0.0.1:99999").unwrap_err(),
            EndpointError::InvalidPort { .. }
        ));
        assert!(matches!(
            Endpoint::parse("[::1:8080").unwrap_err(),
            EndpointError::MalformedIpv6 { .. }
        ));
        assert!(matches!(
            Endpoint::parse("[not-v6]:8080").unwrap_err(),
            EndpointError::MalformedIpv6 { .. }
        ));
        assert!(matches!(
            Endpoint::parse("ho st:8080").unwrap_err(),
            EndpointError::InvalidHost { .. }
        ));
        assert_eq!(
            Endpoint::parse("/just/a/path").unwrap_err(),
            EndpointError::Empty
        );
    }

    #[test]
    fn bare_ipv6_without_brackets_is_a_host_not_a_host_port() {
        let endpoint = Endpoint::parse("fd00::1").unwrap();
        assert_eq!(endpoint.port(), None);
        assert_eq!(endpoint.key().as_str(), "[fd00::1]");
    }

    /// `validate_worker_url` accepts a path prefix and `endpoint_url` appends
    /// the route to it, so the prefix names part of the backend and has to
    /// survive into the key. Rejecting these made a worker registered behind a
    /// path unfindable for removal and update.
    #[test]
    fn a_path_prefix_is_part_of_the_backend() {
        assert_eq!(key_of("http://proxy:8080/engine"), "proxy:8080/engine");
        assert_eq!(key_of("https://api.example.com/v1"), "api.example.com/v1");
        assert_eq!(key_of("http://[fd00::1]:8080/v1"), "[fd00::1]:8080/v1");

        // Same backend, different spellings.
        assert_eq!(key_of("grpc://proxy:8080/engine@2"), "proxy:8080/engine");
        // Different path, different backend.
        assert_ne!(key_of("http://proxy:8080/a"), key_of("http://proxy:8080/b"));
        // A path is not optional decoration.
        assert_ne!(key_of("http://proxy:8080/a"), key_of("http://proxy:8080"));
    }

    /// The key retains userinfo because two registrations at one address with
    /// different credentials are different backends. That makes the key unsafe
    /// to log, so `Display` is redacted and `EndpointKey` has none at all —
    /// a caller wanting the raw value has to ask for `as_str`.
    #[test]
    fn a_password_is_masked_for_display_but_kept_for_lookup() {
        let endpoint = Endpoint::parse("http://user:pass@worker:3000").unwrap();

        assert_eq!(endpoint.redacted(), "http://***@worker:3000");
        assert_eq!(format!("{endpoint}"), "http://***@worker:3000");
        assert!(!endpoint.redacted().contains("pass"));

        // Identity and lookup keep the exact value.
        assert_eq!(endpoint.key().as_str(), "user:pass@worker:3000");
        assert_eq!(endpoint.lookup_form(), "user:pass@worker:3000");
        assert_eq!(endpoint.render(), "http://user:pass@worker:3000");

        // Two credentials at one address stay distinct.
        assert_ne!(
            key_of("http://user:a@worker:3000"),
            key_of("http://user:b@worker:3000")
        );
    }

    /// `{:?}` is the usual idiom when debugging the reconciler, and the
    /// structs that hold an endpoint derive `Debug`. A derived impl would
    /// have printed `userinfo: Some("user:pass")` verbatim.
    #[test]
    fn debug_masks_credentials_too() {
        let endpoint = Endpoint::parse("http://user:pass@worker:3000").unwrap();
        let shown = format!("{endpoint:?}");
        assert!(!shown.contains("pass"), "{shown}");
        assert!(shown.contains("***@worker"), "{shown}");

        // A key cannot tell userinfo from the rest of its own string, so one
        // carrying an `@` is masked whole.
        assert!(!format!("{:?}", endpoint.key()).contains("pass"));

        // The common case stays readable, so a failing assertion still says
        // which key it got.
        let plain = Endpoint::parse("http://worker:3000").unwrap();
        assert_eq!(
            format!("{:?}", plain.key()),
            r#"EndpointKey("worker:3000")"#
        );
        assert!(format!("{plain:?}").contains("http://worker:3000"));
    }

    #[test]
    fn redaction_leaves_addresses_without_userinfo_alone() {
        for spelling in [
            "http://worker:3000",
            "grpc://[fd00::1]:8080/v1",
            "ipc:///tmp/w.sock",
            "http://Worker:3000/v1",
        ] {
            let endpoint = Endpoint::parse(spelling).expect(spelling);
            assert_eq!(endpoint.redacted(), endpoint.render(), "{spelling}");
        }
    }

    /// A userinfo is masked whole, whatever its shape: a token used as the
    /// username (the API-key shape) and the username of a `token:x-oauth-basic`
    /// pair are credentials too, and a mask that kept the username printed
    /// them. The same mask on every surface that calls the rendering.
    #[test]
    fn a_userinfo_is_masked_whole_whatever_its_shape() {
        for (spelling, masked) in [
            ("http://api-token@worker:8000", "http://***@worker:8000"),
            (
                "https://tok-123456:x-oauth-basic@worker:8000",
                "https://***@worker:8000",
            ),
            (
                "http://user:pass@worker:8000/v1",
                "http://***@worker:8000/v1",
            ),
            ("grpc://user@[fd00::1]:8080", "grpc://***@[fd00::1]:8080"),
        ] {
            let endpoint = Endpoint::parse(spelling).expect(spelling);
            assert_eq!(endpoint.redacted(), masked, "{spelling}");
            assert_eq!(format!("{endpoint}"), masked, "{spelling}");
            assert_eq!(Endpoint::redacted_str(spelling), masked, "{spelling}");
            for credential in ["api-token", "tok-123456", "x-oauth-basic", "pass", "user"] {
                assert!(!endpoint.redacted().contains(credential), "{spelling}");
                assert!(!format!("{endpoint:?}").contains(credential), "{spelling}");
            }
            // Lookup and the exact form keep the registration's identity.
            assert_eq!(endpoint.render(), spelling, "{spelling}");
        }
    }

    /// A `]` in a path used to abort the path scan, leaving the whole string
    /// as an authority that then failed as a malformed IPv6 host. `url::Url`
    /// leaves brackets unencoded in a path, so this registers.
    #[test]
    fn brackets_inside_a_path_do_not_hide_it() {
        assert_eq!(key_of("http://proxy:8080/v1/[x]"), "proxy:8080/v1/[x]");
        // A genuinely bracketed host still splits at the right place.
        assert_eq!(
            key_of("http://[fd00::1]:8080/v1/[x]"),
            "[fd00::1]:8080/v1/[x]"
        );
    }

    #[test]
    fn a_trailing_slash_names_the_same_backend() {
        assert_eq!(key_of("http://proxy:8080/"), key_of("http://proxy:8080"));
        assert_eq!(
            key_of("http://proxy:8080/v1/"),
            key_of("http://proxy:8080/v1")
        );
        assert_eq!(
            Endpoint::parse("http://proxy:8080/v1/").unwrap().render(),
            "http://proxy:8080/v1"
        );
    }

    /// An IPC key is a bare socket path, which is not a parseable address, so
    /// a removal that re-submits the key by string must use the lookup form.
    #[test]
    fn lookup_form_round_trips_where_the_key_cannot() {
        let ipc = Endpoint::parse("ipc:///tmp/w.sock").unwrap();
        assert_eq!(ipc.key().as_str(), "/tmp/w.sock");
        assert!(Endpoint::parse(ipc.key().as_str()).is_err());

        assert_eq!(ipc.lookup_form(), "ipc:///tmp/w.sock");
        assert_eq!(
            Endpoint::parse(&ipc.lookup_form()).unwrap().key(),
            ipc.key()
        );

        // For a network address the two coincide, and stay scheme-less so a
        // removal still reaches every spelling of the backend.
        let net = Endpoint::parse("http://proxy:8080/engine").unwrap();
        assert_eq!(net.lookup_form(), net.key().as_str());
        assert_eq!(
            Endpoint::parse(&net.lookup_form()).unwrap().key(),
            net.key()
        );
    }

    #[test]
    fn distinct_backends_keep_distinct_keys() {
        let keys = [
            key_of("10.0.0.1:8080"),
            key_of("10.0.0.1:8081"),
            key_of("10.0.0.2:8080"),
            key_of("[::1]:8080"),
            key_of("ipc:///tmp/w.sock"),
            key_of("ipc:///tmp/other.sock"),
            key_of("worker.ns.svc:8080"),
        ];
        let mut unique = keys.to_vec();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), keys.len(), "keys collided: {keys:?}");
    }

    /// A log line writes a worker's address through `redacted_str`: any
    /// userinfo masked whole, a plain address as it is, a
    /// DP-aware worker's ranked address masked with its rank kept, a query or
    /// fragment cut, and an address the parser refuses as a marker rather than
    /// raw.
    #[test]
    fn redacted_str_masks_the_secret_and_never_writes_an_address_raw() {
        let masked = Endpoint::redacted_str("http://user:secret@worker:3000");
        assert!(!masked.contains("secret"), "{masked}");
        assert_eq!(masked, "http://***@worker:3000");
        assert_eq!(
            Endpoint::redacted_str("grpc://worker:30000"),
            Endpoint::parse("grpc://worker:30000").unwrap().render()
        );
        // A DP-aware worker's address carries its rank: masked, the rank kept.
        assert_eq!(
            Endpoint::redacted_str("http://u:s@w:3000@2"),
            "http://***@w:3000@2"
        );
        // A query or a fragment carries no address and may carry a token: cut.
        assert_eq!(
            Endpoint::redacted_str("http://u:s@w:3000/v1?token=secret"),
            "http://***@w:3000/v1"
        );
        assert_eq!(
            Endpoint::redacted_str("http://w:3000/v1#frag"),
            "http://w:3000/v1"
        );
        assert_eq!(
            Endpoint::redacted_str("http://w:3000/?x=1"),
            "http://w:3000"
        );
        assert_eq!(
            Endpoint::redacted_str("not an address"),
            "<unparsable address>"
        );
    }

    /// `redacted_url` is what the request path renders: an address without
    /// userinfo byte for byte as registered (its spelling, rank, path, IPC
    /// and IPv6 forms included), one with userinfo in `redacted_str`'s form.
    #[test]
    fn redacted_url_keeps_an_address_without_userinfo_byte_for_byte() {
        for plain in [
            "http://worker:3000",
            "http://Worker:3000/",
            "grpc://10.0.0.1:30000@2",
            "http://[0:0:0:0:0:0:0:1]:8000/v1",
            "ipc:///tmp/engine.sock",
            "worker:3000",
        ] {
            assert_eq!(Endpoint::redacted_url(plain), plain);
        }
        assert_eq!(
            Endpoint::redacted_url("http://user:secret@worker:3000"),
            "http://***@worker:3000"
        );
        assert_eq!(
            Endpoint::redacted_url("http://user:secret@worker:3000@2"),
            "http://***@worker:3000@2"
        );
        assert_eq!(
            Endpoint::redacted_url("http://api-token@worker:3000"),
            "http://***@worker:3000"
        );
        // A query or a fragment may carry a token: cut at the path, as the
        // log rendering does.
        assert_eq!(
            Endpoint::redacted_url("http://worker:3000/v1?token=abc"),
            "http://worker:3000/v1"
        );
        assert_eq!(
            Endpoint::redacted_url("http://worker:3000/v1#frag"),
            "http://worker:3000/v1"
        );
        assert_eq!(
            Endpoint::redacted_url("not an address"),
            "<unparsable address>"
        );
    }

    /// An address that carries no rank has nothing split off its end: a
    /// socket path stays whole, and an `@` before a host of digits parts a
    /// userinfo from it. The byte-for-byte rule and the marker are the
    /// ranked form's.
    #[test]
    fn an_unranked_address_has_nothing_split_off_its_end() {
        for socket in ["ipc:///tmp/w", "ipc:///tmp/w@0", "ipc:///tmp/w@00"] {
            assert_eq!(Endpoint::redacted_url_unranked(socket), socket);
            assert_eq!(Endpoint::redacted_str_unranked(socket), socket);
        }
        for (address, masked) in [
            ("http://pebble@2130706433", "http://***@2130706433"),
            ("http://worker:8000@1", "http://***@1"),
            ("http://user:secret@worker:3000", "http://***@worker:3000"),
        ] {
            assert_eq!(Endpoint::redacted_url_unranked(address), masked);
            assert_eq!(Endpoint::redacted_str_unranked(address), masked);
        }
        for plain in ["http://Worker:3000/", "worker:3000"] {
            assert_eq!(Endpoint::redacted_url_unranked(plain), plain);
        }
        assert_eq!(
            Endpoint::redacted_url_unranked("http://worker:3000/v1?token=abc"),
            "http://worker:3000/v1"
        );
        assert_eq!(
            Endpoint::redacted_url_unranked("not an address"),
            "<unparsable address>"
        );
    }

    /// The gRPC base keeps a gRPC scheme as the address has it, the secure
    /// one too, names an `https://` address `grpcs://` and any other
    /// `grpc://`, and ends without a slash.
    #[test]
    fn the_grpc_base_keeps_a_secure_scheme_and_ends_without_a_slash() {
        for (url, base) in [
            ("grpc://p:1", "grpc://p:1"),
            ("grpcs://p:1", "grpcs://p:1"),
            ("grpcs://p:1/", "grpcs://p:1"),
            ("https://p:1/", "grpcs://p:1"),
            ("HTTPS://p:1", "grpcs://p:1"),
            ("http://p:1/", "grpc://p:1"),
            ("p:1", "grpc://p:1"),
        ] {
            assert_eq!(grpc_base_url(url), base, "{url}");
        }
    }

    /// The registration address names a plain `http://` dial URI `grpc://`
    /// and gives every other address back as written, a closing slash too.
    #[test]
    fn the_registration_address_renames_a_plain_http_scheme_alone() {
        for (url, address) in [
            ("http://p:1", "grpc://p:1"),
            ("http://p:1/", "grpc://p:1/"),
            ("http://p:1@2", "grpc://p:1@2"),
            ("http://u:w@p:1", "grpc://u:w@p:1"),
            ("http://http://p:1", "grpc://http://p:1"),
            ("http://", "grpc://"),
            ("grpc://p:1", "grpc://p:1"),
            ("grpcs://p:1", "grpcs://p:1"),
            ("https://p:1", "https://p:1"),
            ("HTTP://p:1", "HTTP://p:1"),
            (" http://p:1", " http://p:1"),
            ("p:1", "p:1"),
            ("", ""),
        ] {
            assert_eq!(grpc_registration_url(url), address, "{url}");
        }
    }
}
