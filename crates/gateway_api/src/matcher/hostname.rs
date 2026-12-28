//! Hostnames compare case-insensitively; `matches`, `specificity` and `intersect` compare bytes,
//! so callers lowercase both sides first. `*.example.com` matches `foo.bar.example.com` but not
//! `example.com`.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Specificity {
    Any,
    Wildcard(usize),
    Exact,
}

/// `None` for an exact name or malformed wildcard.
pub(crate) fn wildcard_suffix(pattern: &str) -> Option<&str> {
    (pattern.starts_with("*.") && pattern.len() > 2).then(|| &pattern[1..])
}

pub(crate) fn matches(pattern: &str, host: &str) -> bool {
    match wildcard_suffix(pattern) {
        Some(suffix) => host.len() > suffix.len() && host.ends_with(suffix),
        None => pattern == host,
    }
}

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

/// Route hostnames are lowercased, not narrowed to the listener's, so a more specific one wins
/// precedence. `Some(empty)` serves every host the listener admits; `None` does not attach.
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
