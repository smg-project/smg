//! The filters of a rule or a backend, compiled to apply to a request.

use http::{
    header::{HeaderName, HeaderValue},
    HeaderMap,
};

use super::backend::BackendTarget;

/// A filter of a rule or a backend, in the order the route lists them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteFilter {
    /// Edit the request headers before forwarding.
    RequestHeaderModifier(HeaderModifier),
    /// Edit the response headers before answering.
    ResponseHeaderModifier(HeaderModifier),
    /// Answer with a redirect instead of forwarding.
    RequestRedirect(RequestRedirect),
    /// Rewrite the host or path before forwarding.
    UrlRewrite(UrlRewrite),
    /// Mirror a fraction of requests to another backend.
    RequestMirror(RequestMirror),
}

/// Fraction of requests to mirror (`numerator / denominator`, `denominator >= 1`,
/// `numerator <= denominator`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirrorFraction {
    /// Numerator (`0..=denominator`).
    pub numerator: u32,
    /// Denominator (`>= 1`).
    pub denominator: u32,
}

impl MirrorFraction {
    /// Mirror 100% of matched requests.
    pub const ALL: Self = Self {
        numerator: 1,
        denominator: 1,
    };

    /// Deterministic sampling decision from a caller-supplied roll.
    pub fn should_mirror(self, roll: u64) -> bool {
        if self.numerator == 0 {
            return false;
        }
        if self.numerator >= self.denominator {
            return true;
        }
        (roll % u64::from(self.denominator)) < u64::from(self.numerator)
    }
}

/// A compiled `RequestMirror` filter targeting a resolved Service or
/// InferencePool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestMirror {
    /// The resolved backend receiving mirrored copies.
    pub target: BackendTarget,
    /// Fraction of matched requests to mirror.
    pub fraction: MirrorFraction,
}

/// Header edits, applied in the order `set`, `add`, `remove`: `set` replaces,
/// `add` appends, `remove` deletes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeaderModifier {
    /// Headers to set, replacing any value present.
    pub set: Vec<(HeaderName, HeaderValue)>,
    /// Headers to add beside any value present.
    pub add: Vec<(HeaderName, HeaderValue)>,
    /// Headers to remove.
    pub remove: Vec<HeaderName>,
}

impl HeaderModifier {
    /// Apply the edits to `headers`.
    pub fn apply(&self, headers: &mut HeaderMap) {
        for (name, value) in &self.set {
            headers.insert(name.clone(), value.clone());
        }
        for (name, value) in &self.add {
            headers.append(name.clone(), value.clone());
        }
        for name in &self.remove {
            headers.remove(name);
        }
    }
}

/// A path change of a redirect or rewrite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathModifier {
    /// Replace the whole path.
    ReplaceFullPath(String),
    /// Replace the part of the path the rule's prefix match matched.
    ReplacePrefixMatch(String),
}

impl PathModifier {
    /// The path after the change. `matched_prefix` is the value of the
    /// prefix match the request took ([`super::RouteMatch::matched_prefix`]);
    /// without one a prefix replacement leaves the path as it is.
    pub fn apply(&self, path: &str, matched_prefix: Option<&str>) -> String {
        match self {
            Self::ReplaceFullPath(full) => full.clone(),
            Self::ReplacePrefixMatch(replacement) => {
                let Some(prefix) = matched_prefix else {
                    return path.to_owned();
                };
                let Some(rest) = path.strip_prefix(prefix) else {
                    return path.to_owned();
                };
                if rest.is_empty() {
                    return if replacement.is_empty() {
                        "/".to_owned()
                    } else {
                        replacement.clone()
                    };
                }
                let joined = match (replacement.ends_with('/'), rest.starts_with('/')) {
                    (true, true) => format!("{replacement}{}", &rest[1..]),
                    (false, false) => {
                        if replacement.is_empty() {
                            format!("/{rest}")
                        } else {
                            format!("{replacement}/{rest}")
                        }
                    }
                    _ => format!("{replacement}{rest}"),
                };
                if joined.is_empty() {
                    "/".to_owned()
                } else if joined.starts_with('/') {
                    joined
                } else {
                    format!("/{joined}")
                }
            }
        }
    }
}

/// A redirect answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestRedirect {
    /// The scheme of the target; the request's when unset.
    pub scheme: Option<String>,
    /// The hostname of the target; the request's when unset.
    pub hostname: Option<String>,
    /// The path change; the request's path when unset.
    pub path: Option<PathModifier>,
    /// The port of the target; derived from the scheme when unset.
    pub port: Option<u16>,
    /// The status code of the answer.
    pub status_code: u16,
}

impl RequestRedirect {
    /// The `Location` of the redirect for a request. `host` is the request
    /// host without its port, `listener_port` the port it arrived on.
    pub fn location(
        &self,
        request_scheme: &str,
        host: &str,
        listener_port: u16,
        path: &str,
        query: Option<&str>,
        matched_prefix: Option<&str>,
    ) -> String {
        let scheme = self.scheme.as_deref().unwrap_or(request_scheme);
        let port = self.port.or_else(|| match self.scheme.as_deref() {
            Some(s) => well_known_port(s),
            None => Some(listener_port),
        });
        let host = self.hostname.as_deref().unwrap_or(host);
        let formatted_host = if host.contains(':') && !host.starts_with('[') {
            format!("[{host}]")
        } else {
            host.to_owned()
        };
        let path = match &self.path {
            Some(modifier) => modifier.apply(path, matched_prefix),
            None => path.to_owned(),
        };
        let authority = match port {
            Some(p) if Some(p) != well_known_port(scheme) => format!("{formatted_host}:{p}"),
            _ => formatted_host,
        };
        match query {
            Some(q) if !q.is_empty() => format!("{scheme}://{authority}{path}?{q}"),
            _ => format!("{scheme}://{authority}{path}"),
        }
    }
}

fn well_known_port(scheme: &str) -> Option<u16> {
    match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

/// A rewrite of the request before it is forwarded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UrlRewrite {
    /// The host to send to the backend.
    pub hostname: Option<String>,
    /// The path change.
    pub path: Option<PathModifier>,
}
