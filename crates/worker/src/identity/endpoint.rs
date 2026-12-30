//! One parser and one canonical key for every worker address. The key is scheme- and rank-stripped,
//! and a missing port is not filled in from the scheme's default.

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

/// The host of an endpoint: an IP address, a name or an `ipc://` socket path.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Host {
    Ip(IpAddr),
    Name(String),
    IpcPath(String),
}

/// Why a spelling could not be parsed as a worker endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointError {
    Empty,
    UnexpectedRank { rank: usize },
    MalformedIpv6 { host: String },
    InvalidPort { port: String },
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
    /// Anything before the authority's final `@`. `validate_worker_url` accepts
    /// `http://user:pass@worker:3000`, so it must survive into the key.
    userinfo: Option<String>,
    host: Host,
    port: Option<u16>,
    /// Path prefix (part of which backend this names) with any query or fragment, stored from its
    /// leading `/`, `?` or `#` and without a trailing slash.
    path: Option<String>,
}

/// Canonical identity of a backend: scheme- and rank-stripped.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EndpointKey(String);

impl fmt::Debug for EndpointKey {
    /// Userinfo would print a password and the bare key cannot say which half is which, so a key
    /// holding an `@` is masked whole.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.contains('@') {
            f.write_str("EndpointKey(<redacted>)")
        } else {
            f.debug_tuple("EndpointKey").field(&self.0).finish()
        }
    }
}

impl EndpointKey {
    /// Retains any userinfo, so it can name credentials; use [`Endpoint::redacted`] for anything a
    /// person reads.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Endpoint {
    /// Parse a base endpoint, rejecting a `@rank` suffix.
    pub fn parse(input: &str) -> Result<Self, EndpointError> {
        match Self::parse_with_rank(input)? {
            (_, Some(rank)) => Err(EndpointError::UnexpectedRank { rank }),
            (endpoint, None) => Ok(endpoint),
        }
    }

    /// A suffix is a rank only when every character after the final `@` is a digit; such a suffix
    /// is always split off, so an address without a rank goes through `parse_unranked`.
    pub fn parse_with_rank(input: &str) -> Result<(Self, Option<usize>), EndpointError> {
        let (body, rank) = split_rank(input.trim());
        Ok((Self::parse_body(body)?, rank))
    }

    /// Nothing is split off the end of an unranked address; a worker's spec says which of its
    /// addresses carries a rank (`WorkerSpec::url_is_ranked`).
    pub(crate) fn parse_unranked(input: &str) -> Result<Self, EndpointError> {
        Self::parse_body(input.trim())
    }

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

    /// What follows the authority (a path prefix, query or fragment), if the address carries
    /// anything.
    pub fn path(&self) -> Option<&str> {
        self.path.as_deref()
    }

    /// Whether this endpoint names an `ipc://` socket.
    pub fn is_ipc(&self) -> bool {
        matches!(self.host, Host::IpcPath(_))
    }

    /// The canonical identity: no scheme, no rank, IPv6 in its shortest form.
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

    /// An IPC endpoint keeps its `ipc://` prefix, because its key is a bare socket path, which is
    /// not a parseable address.
    pub fn lookup_form(&self) -> String {
        match &self.host {
            Host::IpcPath(socket) => format!("ipc://{socket}"),
            _ => self.key().0,
        }
    }

    /// Render the endpoint as an address with its scheme and any userinfo, IPv6 in brackets.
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

    /// Userinfo is masked whole, the username too, since a token is often the username; the address
    /// ends at its path because a query or fragment may carry a token.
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

    /// `redacted` for an address string, keeping any `@rank` suffix; an address the parser refuses
    /// is written as a marker, never raw.
    pub fn redacted_str(input: &str) -> String {
        match Self::parse_with_rank(input) {
            Ok((endpoint, Some(rank))) => format!("{}@{rank}", endpoint.redacted()),
            Ok((endpoint, None)) => endpoint.redacted(),
            Err(_) => "<unparsable address>".to_string(),
        }
    }

    pub(crate) fn redacted_str_unranked(input: &str) -> String {
        Self::parse_unranked(input).map_or_else(
            |_| "<unparsable address>".to_string(),
            |endpoint| endpoint.redacted(),
        )
    }

    /// `redacted_str` for an unverified address whose trailing `@<digits>` may be either a DP rank
    /// or a numeric host behind userinfo: masks ambiguous authorities to their scheme alone.
    #[cfg(any(feature = "runtime", test))]
    pub(crate) fn redacted_str_unmatched(input: &str) -> String {
        let Ok(unranked) = Self::parse_unranked(input) else {
            return "<unparsable address>".to_string();
        };
        if unranked.is_ipc() || unranked.path.is_some() {
            return unranked.redacted();
        }
        match Self::parse_with_rank(input) {
            Ok((ranked, Some(_))) => {
                format!("{}***", ranked.scheme.map_or("", Scheme::as_prefix))
            }
            _ => unranked.redacted(),
        }
    }

    /// An address without userinfo, query or fragment is returned byte for byte, so the header a
    /// client matches against its registered address does not change.
    pub fn redacted_url(input: &str) -> String {
        match Self::parse_with_rank(input) {
            Ok((endpoint, _)) if endpoint.shows_as_written(input) => input.to_string(),
            _ => Self::redacted_str(input),
        }
    }

    pub(crate) fn redacted_url_unranked(input: &str) -> String {
        match Self::parse_unranked(input) {
            Ok(endpoint) if endpoint.shows_as_written(input) => input.to_string(),
            _ => Self::redacted_str_unranked(input),
        }
    }

    fn shows_as_written(&self, input: &str) -> bool {
        self.userinfo.is_none() && !input.contains(['?', '#'])
    }

    /// Whether the address carries userinfo: a username, a password or a token.
    pub fn has_credentials(&self) -> bool {
        self.userinfo.is_some()
    }

    /// Whether the userinfo holds a character for which `ends` returns true.
    pub fn userinfo_holds(&self, ends: impl Fn(char) -> bool) -> bool {
        self.userinfo
            .as_deref()
            .is_some_and(|userinfo| userinfo.contains(ends))
    }

    /// The address without its userinfo: what is written where an address must be read back and may
    /// not carry a credential (the manifest export).
    pub fn without_credentials(&self) -> Self {
        Self {
            userinfo: None,
            ..self.clone()
        }
    }
}

impl fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Endpoint").field(&self.redacted()).finish()
    }
}

impl fmt::Display for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.redacted())
    }
}

/// The canonical key of an address, any `@rank` suffix dropped.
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
        Err(_) => (input, None),
    }
}

/// The authority ends at the first `/`, `?` or `#`, so an `@` inside a query or fragment is never
/// read as the userinfo delimiter.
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
        // `endpoint_url` appends a route that already starts with a slash.
        return (&rest[..at], None);
    }
    (&rest[..at], Some(path.to_string()))
}

fn split_host_port(rest: &str) -> Result<(Host, Option<u16>), EndpointError> {
    if let Some(close) = rest.find(']') {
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
    // Userinfo was split off at the authority's final `@` before this point, so `@` is rejected
    // here to hold that invariant rather than leaving it implied by the caller.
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

/// `url` without a leading `http://`, `https://`, `grpc://` or `grpcs://` in any letter case.
pub fn strip_protocol(url: &str) -> String {
    for scheme in ["http://", "https://", "grpc://", "grpcs://"] {
        if let Some(rest) = strip_scheme(url, scheme) {
            return rest.to_string();
        }
    }
    url.to_string()
}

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

/// Only a leading `http://` becomes `grpc://`; unlike [`grpc_base_url`], every other address is
/// returned as written.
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
        assert_eq!(key_of("ipc:///tmp/a@b.sock"), "/tmp/a@b.sock");
        assert_eq!(key_of("ipc://worker:3000"), key_of("worker:3000"));
    }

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
        let (endpoint, rank) = Endpoint::parse_with_rank("10.0.0.1:8080@abc").unwrap();
        assert_eq!(rank, None);
        assert_eq!(endpoint.key().as_str(), "10.0.0.1:8080@abc");
    }

    #[test]
    fn an_at_sign_in_the_address_is_kept_not_truncated() {
        assert_eq!(key_of("http://user@worker:3000"), "user@worker:3000");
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
        assert_ne!(key_of("http://user"), key_of("http://user@worker:3000"));
    }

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

    #[test]
    fn a_path_prefix_is_part_of_the_backend() {
        assert_eq!(key_of("http://proxy:8080/engine"), "proxy:8080/engine");
        assert_eq!(key_of("https://api.example.com/v1"), "api.example.com/v1");
        assert_eq!(key_of("http://[fd00::1]:8080/v1"), "[fd00::1]:8080/v1");

        assert_eq!(key_of("grpc://proxy:8080/engine@2"), "proxy:8080/engine");
        assert_ne!(key_of("http://proxy:8080/a"), key_of("http://proxy:8080/b"));
        assert_ne!(key_of("http://proxy:8080/a"), key_of("http://proxy:8080"));
    }

    #[test]
    fn a_password_is_masked_for_display_but_kept_for_lookup() {
        let endpoint = Endpoint::parse("http://user:pass@worker:3000").unwrap();

        assert_eq!(endpoint.redacted(), "http://***@worker:3000");
        assert_eq!(format!("{endpoint}"), "http://***@worker:3000");
        assert!(!endpoint.redacted().contains("pass"));

        assert_eq!(endpoint.key().as_str(), "user:pass@worker:3000");
        assert_eq!(endpoint.lookup_form(), "user:pass@worker:3000");
        assert_eq!(endpoint.render(), "http://user:pass@worker:3000");

        assert_ne!(
            key_of("http://user:a@worker:3000"),
            key_of("http://user:b@worker:3000")
        );
    }

    #[test]
    fn debug_masks_credentials_too() {
        let endpoint = Endpoint::parse("http://user:pass@worker:3000").unwrap();
        let shown = format!("{endpoint:?}");
        assert!(!shown.contains("pass"), "{shown}");
        assert!(shown.contains("***@worker"), "{shown}");

        assert!(!format!("{:?}", endpoint.key()).contains("pass"));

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
            assert_eq!(endpoint.render(), spelling, "{spelling}");
        }
    }

    #[test]
    fn brackets_inside_a_path_do_not_hide_it() {
        assert_eq!(key_of("http://proxy:8080/v1/[x]"), "proxy:8080/v1/[x]");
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

    #[test]
    fn redacted_str_masks_the_secret_and_never_writes_an_address_raw() {
        let masked = Endpoint::redacted_str("http://user:secret@worker:3000");
        assert!(!masked.contains("secret"), "{masked}");
        assert_eq!(masked, "http://***@worker:3000");
        assert_eq!(
            Endpoint::redacted_str("grpc://worker:30000"),
            Endpoint::parse("grpc://worker:30000").unwrap().render()
        );
        assert_eq!(
            Endpoint::redacted_str("http://u:s@w:3000@2"),
            "http://***@w:3000@2"
        );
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

    #[test]
    fn redacted_str_unmatched_masks_ambiguous_authorities() {
        for (input, expected) in [
            ("http://nowhere:1", "http://nowhere:1"),
            ("http://secret:pass@host:8000", "http://***@host:8000"),
            (
                "http://secret:pass@host:8000/v1?token=q#f",
                "http://***@host:8000/v1",
            ),
            ("http://secret@2130706433", "http://***"),
            ("grpc://user@2130706433", "grpc://***"),
            ("http://secret:1234@2130706433", "http://***"),
            ("http://secret:8000@0", "http://***"),
            ("http://user:p@ssword@2130706433", "http://***"),
            ("secret@2130706433", "***"),
            ("http://user:pass@2130706433", "http://***@2130706433"),
            ("http://secret@2130706433/", "http://***@2130706433"),
            ("http://worker:8000?token=q@1234", "http://worker:8000"),
            ("http://worker:8000#frag@5678", "http://worker:8000"),
            ("ipc:///tmp/w.sock@0", "ipc:///tmp/w.sock@0"),
            ("http://proxy:8000/v1@0", "http://proxy:8000/v1@0"),
            (
                "http://secret:pass@proxy:8000/v1@0",
                "http://***@proxy:8000/v1@0",
            ),
            ("ws://secret:pass@host:8000", "<unparsable address>"),
            ("not an address", "<unparsable address>"),
        ] {
            assert_eq!(Endpoint::redacted_str_unmatched(input), expected, "{input}");
        }
    }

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
