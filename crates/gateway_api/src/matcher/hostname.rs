//! Hostname matching and intersection, as the Gateway API defines them.
//!
//! A hostname is a fully qualified domain name, or a wildcard whose first
//! label is `*`. `*.example.com` matches `foo.example.com` and
//! `foo.bar.example.com` but not `example.com`. Hostnames compare
//! case-insensitively; this module lowercases them once at compile time.

/// How closely a hostname pattern matches a host, ordered from least to
/// most specific: any host, then wildcards by the length of their suffix,
/// then an exact name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Specificity {
    Any,
    Wildcard(usize),
    Exact,
}

/// The suffix of a wildcard pattern, with its leading dot (`.example.com`),
/// or `None` for an exact name or malformed wildcard.
pub(crate) fn wildcard_suffix(pattern: &str) -> Option<&str> {
    (pattern.starts_with("*.") && pattern.len() > 2).then(|| &pattern[1..])
}

/// Whether `pattern` (an exact name or a wildcard) matches the exact `host`.
pub(crate) fn matches(pattern: &str, host: &str) -> bool {
    match wildcard_suffix(pattern) {
        Some(suffix) => host.len() > suffix.len() && host.ends_with(suffix),
        None => pattern == host,
    }
}

/// How closely an optional pattern matches `host`, or `None` when it does
/// not match. No pattern matches every host.
pub(crate) fn specificity(pattern: Option<&str>, host: &str) -> Option<Specificity> {
    match pattern {
        None => Some(Specificity::Any),
        Some(p) if !matches(p, host) => None,
        Some(p) => Some(match wildcard_suffix(p) {
            Some(suffix) => Specificity::Wildcard(suffix.len()),
            None => Specificity::Exact,
        }),
    }
}

/// The hostname both a listener and a route hostname admit: the more
/// specific of the two when one covers the other, `None` when they admit no
/// common host.
pub(crate) fn intersect(listener: &str, route: &str) -> Option<String> {
    let narrower = match (wildcard_suffix(listener), wildcard_suffix(route)) {
        (None, None) => (listener == route).then_some(route),
        (Some(_), None) => matches(listener, route).then_some(route),
        (None, Some(_)) => matches(route, listener).then_some(listener),
        (Some(l), Some(r)) if r.ends_with(l) => Some(route),
        (Some(l), Some(r)) if l.ends_with(r) => Some(listener),
        (Some(_), Some(_)) => None,
    };
    narrower.map(str::to_owned)
}

/// The hostnames a route is indexed under on a listener: those of the
/// route's own hostnames, lowercased, that admit a host the listener also
/// admits. `Some(empty)` serves every host the listener admits; `None` serves
/// none, so the route does not attach to the listener.
///
/// The route's hostnames are kept as written rather than narrowed to their
/// intersection with the listener's: a request only reaches a listener whose
/// hostname matches its host, so the listener already narrows them, and
/// keeping them is what lets a more specific route hostname win precedence.
/// On listener `api.example.com` a route for `api.example.com` beats one for
/// `*.example.com`, which beats one without hostnames, whatever their paths.
pub fn effective_hostnames(listener: Option<&str>, route: &[String]) -> Option<Vec<String>> {
    let route: Vec<String> = route.iter().map(|h| h.to_ascii_lowercase()).collect();
    let Some(listener) = listener.map(str::to_ascii_lowercase) else {
        return Some(route);
    };
    if route.is_empty() {
        return Some(Vec::new());
    }
    let mut hosts: Vec<String> = route
        .into_iter()
        .filter(|r| intersect(&listener, r).is_some())
        .collect();
    hosts.sort();
    hosts.dedup();
    (!hosts.is_empty()).then_some(hosts)
}

/// The host of a `Host` header or `:authority`, lowercased, without its
/// port or the brackets of an IPv6 literal.
///
/// Borrows directly from `host` when already lowercase ASCII (zero allocations
/// on the common hot path).
pub(crate) fn normalize_host(host: &str) -> std::borrow::Cow<'_, str> {
    let host = host.trim();
    let bare = if let Some(rest) = host.strip_prefix('[') {
        rest.split_once(']').map_or(rest, |(ip, _)| ip)
    } else {
        match host.rsplit_once(':') {
            Some((name, port))
                if !name.contains(':') && port.bytes().all(|b| b.is_ascii_digit()) =>
            {
                name
            }
            _ => host,
        }
    };
    let trimmed = bare.trim_end_matches('.');
    if trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
        std::borrow::Cow::Owned(trimmed.to_ascii_lowercase())
    } else {
        std::borrow::Cow::Borrowed(trimmed)
    }
}
