use http::{
    header::{HeaderName, HeaderValue},
    HeaderMap,
};

use super::backend::BackendTarget;

/// A filter of a rule or a backend, in the order the route lists them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteFilter {
    RequestHeaderModifier(HeaderModifier),
    ResponseHeaderModifier(HeaderModifier),
    RequestRedirect(RequestRedirect),
    UrlRewrite(UrlRewrite),
    RequestMirror(RequestMirror),
}

/// `denominator >= 1`, `numerator <= denominator`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirrorFraction {
    pub numerator: u32,
    pub denominator: u32,
}

impl MirrorFraction {
    pub const ALL: Self = Self {
        numerator: 1,
        denominator: 1,
    };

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestMirror {
    pub target: BackendTarget,
    pub fraction: MirrorFraction,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeaderModifier {
    pub set: Vec<(HeaderName, HeaderValue)>,
    pub add: Vec<(HeaderName, HeaderValue)>,
    pub remove: Vec<HeaderName>,
}

impl HeaderModifier {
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathModifier {
    ReplaceFullPath(String),
    ReplacePrefixMatch(String),
}

impl PathModifier {
    /// `matched_prefix` is the value of the prefix match the request took; without one a prefix
    /// replacement leaves the path as it is.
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestRedirect {
    pub scheme: Option<String>,
    pub hostname: Option<String>,
    pub path: Option<PathModifier>,
    /// The port of the target; derived from the scheme when unset.
    pub port: Option<u16>,
    pub status_code: u16,
}

impl RequestRedirect {
    /// `host` is the request host without its port, `listener_port` the port it arrived on.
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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UrlRewrite {
    pub hostname: Option<String>,
    pub path: Option<PathModifier>,
}
