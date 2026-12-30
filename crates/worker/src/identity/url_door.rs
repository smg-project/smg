//! The worker URL door: which addresses a host takes as a worker's. One door
//! stands behind every way an address arrives (a start-up list, the worker
//! API, a discovery manifest), so each refuses the same addresses in the same
//! words. A manifest's address is asked as its registration keeps it: its
//! scheme in lowercase however the manifest spells it, and a scheme before
//! an address that has none. The other ways ask of the address as written,
//! so `HTTP://` passes from a manifest and is refused from the worker API.

use std::net::IpAddr;

use super::endpoint::{Endpoint, EndpointError, Host as EndpointHost, Scheme};

/// Why a worker address is refused: the address in a form safe to show, and the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UrlRefusal {
    pub named: String,
    pub reason: String,
}

impl UrlRefusal {
    fn new(named: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            named: named.into(),
            reason: reason.into(),
        }
    }
}

/// Host-level switches extending the URL door's fixed rules.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DoorSettings {
    pub grpcs: bool,
}

impl DoorSettings {
    #[must_use]
    pub const fn with_grpcs(mut self, grpcs: bool) -> Self {
        self.grpcs = grpcs;
        self
    }
}

/// Why the door refuses `url`, `None` when it takes it. The door takes an
/// address that is not empty, starts with an allowed scheme, holds a host the
/// URL library reads, and is one address to both of its readers
/// (`read_two_ways`: the URL library a client dials by and this crate's own
/// type every line names by), as written and without trailing HTTP slashes.
pub fn worker_url_refusal(url: &str) -> Option<UrlRefusal> {
    worker_url_refusal_under(url, DoorSettings::default())
}

/// [`worker_url_refusal`] evaluated under explicit `settings`.
pub fn worker_url_refusal_under(url: &str, settings: DoorSettings) -> Option<UrlRefusal> {
    if url.is_empty() {
        return Some(UrlRefusal::new(url, "URL cannot be empty"));
    }

    // Exact (lowercase) scheme allow-list. Case-insensitive matching is
    // tempting but wrong here: the AddWorker workflow's normalize_url
    // matches schemes case-sensitively, so a mixed-case scheme would be
    // rewritten downstream and diverge from the reservation key — the
    // same orphan failure as a schemeless URL.
    const ALLOWED_SCHEMES: &[&str] = &["http", "https", "grpc", "grpcs", "ipc", "tcp"];
    let scheme = url.split_once("://").map_or("", |(s, _)| s);
    // Refuse grpcs:// by name when this host has not enabled TLS on its gRPC connector.
    if scheme == "grpcs" && !settings.grpcs {
        return Some(UrlRefusal::new(
            named_in_a_refusal(url),
            "grpcs:// workers are not supported without TLS configured on this host",
        ));
    }
    // A refusal names the address through the address type's masking: it
    // is written to stderr at start-up and answered to the API caller, and
    // the URL may carry credentials. What the address parser accepts (a
    // schemeless address, a known scheme in upper case) is written with
    // its userinfo masked and its scheme lowercase; what it refuses (an
    // unknown scheme, no host, a parse failure) reads `<unparsable
    // address>`; what it reads with a rank shows its scheme alone
    // (`named_in_a_refusal`). The scheme is what this refusal is about and
    // the masked address no longer shows it as written, so the reason names
    // it when it is one (RFC 3986 scheme characters): the prefix before a
    // `://` further into a URL could be a userinfo, and is left out.
    if !ALLOWED_SCHEMES.contains(&scheme) {
        let rule = if settings.grpcs {
            "URL must start with a lowercase http://, https://, grpc://, grpcs://, ipc://, \
             or tcp:// scheme"
        } else {
            "URL must start with a lowercase http://, https://, grpc://, ipc://, or tcp:// scheme"
        };
        let is_a_scheme = !scheme.is_empty()
            && scheme
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
        let reason = if is_a_scheme {
            format!("scheme '{scheme}://' is not allowed; {rule}")
        } else {
            rule.to_string()
        };
        return Some(UrlRefusal::new(named_in_a_refusal(url), reason));
    }

    // ipc:// worker URLs are same-host ZMQ unix-socket paths (no host); validate
    // the path is present rather than requiring a host below.
    if scheme == "ipc" {
        let path = url.strip_prefix("ipc://").unwrap_or("");
        if path.is_empty() {
            return Some(UrlRefusal::new(
                named_in_a_refusal(url),
                "ipc:// worker URL must include a socket path",
            ));
        }
        let derived = format!("{path}-out.sock");
        let socket = std::path::Path::new(&derived);
        let reason = if socket
            .file_name()
            .is_none_or(|n| n.as_encoded_bytes().starts_with(b".smg-"))
        {
            Some("ipc:// socket file name must not start with '.smg-' (reserved)")
        } else {
            #[cfg(unix)]
            let too_long = {
                use std::os::unix::net::SocketAddr;
                SocketAddr::from_pathname(socket).is_err()
            };
            #[cfg(not(unix))]
            let too_long = false;
            too_long.then_some("ipc:// socket path leaves no room in sun_path")
        };
        if let Some(reason) = reason {
            return Some(UrlRefusal::new(named_in_a_refusal(url), reason));
        }
        return None;
    }

    let dialled = match ::url::Url::parse(url) {
        Ok(parsed) if parsed.host_str().is_some() => parsed,
        Ok(_) => {
            return Some(UrlRefusal::new(
                named_in_a_refusal(url),
                "URL must have a valid host",
            ));
        }
        Err(e) => {
            return Some(UrlRefusal::new(
                named_in_a_refusal(url),
                format!("Invalid URL format: {e}"),
            ));
        }
    };
    // The ZMQ adapter's own reading, so registration refuses no tcp:// address this door passes.
    if url
        .strip_prefix("tcp://")
        .is_some_and(|authority| authority.contains('@'))
    {
        return Some(UrlRefusal::new(
            named_in_a_refusal(url),
            "a tcp:// worker URL takes no userinfo: the gateway binds its ZMQ sockets at the \
             host and port",
        ));
    }
    // An endpoint key drops trailing slashes even in a query. A request
    // keeps them there, but the key must never look like a ranked address.
    let base = url.trim_end_matches('/');
    let read_apart = read_two_ways(url, &dialled).or_else(|| {
        (matches!(scheme, "http" | "https") && base.len() != url.len())
            .then(|| read_two_ways(base, &dialled))
            .flatten()
    });
    if let Some(reason) = read_apart {
        // No part of the address is shown: what one reading takes for a host the other may take for
        // a credential.
        return Some(UrlRefusal::new(format!("{scheme}://***"), reason));
    }
    None
}

/// Why a worker address a discovery manifest lists is refused, `None` when it is accepted: the
/// reason alone, which names no part of the address behind its scheme.
pub fn listed_worker_url_refusal(url: &str) -> Option<String> {
    listed_worker_url_refusal_under(url, DoorSettings::default())
}

/// [`listed_worker_url_refusal`] evaluated under explicit `settings`.
pub fn listed_worker_url_refusal_under(url: &str, settings: DoorSettings) -> Option<String> {
    let refusal_reason = |u: &str| worker_url_refusal_under(u, settings).map(|r| r.reason);
    match Scheme::split_from(url) {
        Some((scheme, rest)) => refusal_reason(&format!("{}{rest}", scheme.as_prefix())),
        None => {
            let http = format!("http://{url}");
            if ::url::Url::parse(&http).is_ok() {
                refusal_reason(&http)
            } else {
                refusal_reason(&format!("grpc://{url}"))
            }
        }
    }
}

fn named_in_a_refusal(url: &str) -> String {
    match Endpoint::parse_with_rank(url) {
        Ok((ranked, Some(_))) => {
            format!("{}***", ranked.scheme().map_or("", Scheme::as_prefix))
        }
        _ => Endpoint::redacted_str(url),
    }
}

fn read_two_ways(url: &str, dialled: &::url::Url) -> Option<&'static str> {
    let named = match Endpoint::parse(url) {
        Ok(named) => named,
        Err(EndpointError::UnexpectedRank { .. }) => {
            return Some(
                "a worker URL cannot end in '@' and digits, trailing slashes aside: the gateway \
                 reads them as a rank suffix, which only its own registration appends",
            );
        }
        Err(_) => {
            return Some(
                "the gateway cannot read this address as a host and a port, though a URL \
                 client can: write it as scheme://host:port, with a port from 1 to 65535",
            );
        }
    };
    let same_host = match (dialled.host(), named.host()) {
        (Some(::url::Host::Ipv4(dialled)), EndpointHost::Ip(IpAddr::V4(named))) => {
            dialled == *named
        }
        (Some(::url::Host::Ipv6(dialled)), EndpointHost::Ip(IpAddr::V6(named))) => {
            dialled == *named
        }
        // A client reads an IPv4 address in more notations than the address type does
        // (`2130706433`, `0x7f.1`).
        (Some(::url::Host::Ipv4(dialled)), EndpointHost::Name(named)) => {
            matches!(::url::Host::parse(named), Ok(::url::Host::Ipv4(same)) if same == dialled)
        }
        // The library keeps the host of a `grpc://` or `tcp://` URL as
        // text, an address literal included.
        (Some(::url::Host::Domain(dialled)), EndpointHost::Ip(named)) => {
            dialled.parse::<IpAddr>().is_ok_and(|ip| ip == *named)
        }
        (Some(::url::Host::Domain(dialled)), EndpointHost::Name(named)) => {
            dialled.eq_ignore_ascii_case(named)
                || matches!(
                    ::url::Host::parse(named),
                    Ok(::url::Host::Domain(same)) if same == dialled
                )
                || matches!(
                    ::url::Host::parse_opaque(named),
                    Ok(::url::Host::Domain(same)) if same.eq_ignore_ascii_case(dialled)
                )
        }
        _ => false,
    };
    let same_port = match (dialled.port(), named.port()) {
        (dialled, named) if dialled == named => true,
        (None, Some(named)) => dialled.port_or_known_default() == Some(named),
        _ => false,
    };
    if !(same_host && same_port) {
        return Some(
            "the address reads two ways: a client would dial one host and port and the gateway \
             would name another; percent-encode an '@' or a '\\' inside a userinfo",
        );
    }
    let ends_a_clients_authority = |c: char| {
        matches!(c, '/' | '?' | '#') || (c == '\\' && matches!(dialled.scheme(), "http" | "https"))
    };
    named.userinfo_holds(ends_a_clients_authority).then_some(
        "the address reads two ways: a client ends the authority inside what the gateway \
         reads as a userinfo, and joins its routes under the rest as a path; percent-encode \
         a '/', a '?', a '#' or a '\\' inside a userinfo",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const WITH_GRPCS: DoorSettings = DoorSettings { grpcs: true };

    #[test]
    fn default_door_refuses_grpcs_with_masked_userinfo() {
        let refusal = worker_url_refusal("grpcs://user:secret@worker:50051").expect("refused");
        assert_eq!(refusal.named, "grpcs://***@worker:50051");
        assert!(refusal
            .reason
            .contains("grpcs:// workers are not supported"));
        assert!(!refusal.reason.contains("secret"));
        let listed =
            listed_worker_url_refusal("grpcs://user:secret@worker:50051").expect("refused");
        assert!(listed.contains("grpcs:// workers are not supported"));
        assert!(!listed.contains("secret"));
    }

    #[test]
    fn door_with_grpcs_accepts_valid_grpcs_urls() {
        let settings = DoorSettings::default().with_grpcs(true);
        assert_eq!(settings, WITH_GRPCS);
        for url in [
            "grpcs://worker:50051",
            "grpcs://127.0.0.1:50051",
            "grpcs://[::1]:50051",
            "grpcs://worker.ns.svc:8443/",
        ] {
            assert_eq!(worker_url_refusal_under(url, settings), None, "{url}");
            assert_eq!(
                listed_worker_url_refusal_under(url, settings),
                None,
                "{url}"
            );
        }
        assert_eq!(
            listed_worker_url_refusal_under("GRPCS://worker:50051", settings),
            None
        );
    }

    #[test]
    fn door_with_grpcs_still_enforces_other_rules() {
        for (url, expected) in [
            ("grpcs://", "URL must have a valid host"),
            ("GRPCS://worker:50051", "scheme 'GRPCS://' is not allowed"),
            ("grpcs://worker:50051@7", "a rank suffix"),
        ] {
            let refusal = worker_url_refusal_under(url, WITH_GRPCS).expect("refused");
            assert!(
                refusal.reason.contains(expected),
                "{url}: {}",
                refusal.reason
            );
        }
    }

    #[test]
    fn default_door_refusal_and_scheme_list_reflect_tls_configuration() {
        let refusal = worker_url_refusal("grpcs://worker:50051").expect("refused");
        assert!(
            refusal.reason.contains("without TLS configured"),
            "{}",
            refusal.reason
        );
        assert!(
            !refusal.reason.contains("holds no certificate store"),
            "{}",
            refusal.reason
        );
        let upper_default = worker_url_refusal("GRPCS://worker:50051").expect("refused");
        assert!(
            !upper_default.reason.contains("grpcs://"),
            "{}",
            upper_default.reason
        );
        let upper_tls =
            worker_url_refusal_under("GRPCS://worker:50051", WITH_GRPCS).expect("refused");
        assert!(
            upper_tls.reason.contains("grpcs://"),
            "{}",
            upper_tls.reason
        );
    }

    #[test]
    fn ipc_urls_with_reserved_smg_socket_prefix_are_refused() {
        for url in [
            "ipc:///tmp/.smg-engine",
            "ipc:///tmp/.smg",
            "ipc:///tmp/.smg-",
            "ipc://.smg-engine",
            "ipc://.smg",
            "ipc:///tmp/.smg-dir/.smg-engine",
        ] {
            let refusal = worker_url_refusal(url).expect("refused");
            assert!(
                refusal.reason.contains(".smg-"),
                "{url}: {}",
                refusal.reason
            );
            let listed = listed_worker_url_refusal(url).expect("refused");
            assert!(listed.contains(".smg-"), "{url}: {listed}");
        }
        for url in [
            "ipc:///tmp/engine",
            "ipc:///tmp/.smg-dir/engine",
            "ipc:///tmp/my.smg-engine",
            "ipc:///tmp/.smg2",
        ] {
            assert_eq!(worker_url_refusal(url), None, "{url}");
            assert_eq!(listed_worker_url_refusal(url), None, "{url}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn ipc_urls_exceeding_sun_path_capacity_are_refused() {
        use std::os::unix::net::SocketAddr;

        let max_base = (1..200)
            .map(|n| format!("/{}/e", "d".repeat(n)))
            .take_while(|b| SocketAddr::from_pathname(format!("{b}-out.sock")).is_ok())
            .last()
            .unwrap();
        let ok_url = format!("ipc://{max_base}");
        assert_eq!(worker_url_refusal(&ok_url), None, "{ok_url}");
        assert_eq!(listed_worker_url_refusal(&ok_url), None, "{ok_url}");

        let over_url = format!("ipc://{max_base}x");
        let refusal = worker_url_refusal(&over_url).expect("overlong ipc url refused");
        assert!(refusal.reason.contains("sun_path"), "{}", refusal.reason);
        assert!(listed_worker_url_refusal(&over_url).is_some());
    }
}
