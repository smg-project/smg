use std::{borrow::Cow, fmt::Write as _};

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
    /// Mirror 100% of matched requests.
    pub const ALL: Self = Self {
        numerator: 1,
        denominator: 1,
    };

    /// Whether to mirror a request, given a random `roll` from the caller.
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

/// A compiled `RequestMirror` filter targeting a resolved Service or InferencePool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestMirror {
    pub target: BackendTarget,
    pub fraction: MirrorFraction,
}

/// Header edits, applied in the order `set`, `add`, `remove`.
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

/// A path change of a redirect or rewrite.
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
        let port = port.filter(|&p| Some(p) != well_known_port(scheme));
        let host = self.hostname.as_deref().unwrap_or(host);
        let bracket = host.contains(':') && !host.starts_with('[');
        let path = match &self.path {
            Some(modifier) => Cow::Owned(modifier.apply(path, matched_prefix)),
            None => Cow::Borrowed(path),
        };
        let query = query.filter(|q| !q.is_empty());
        let cap = scheme.len()
            + 3
            + host.len()
            + if bracket { 2 } else { 0 }
            + if port.is_some() { 6 } else { 0 }
            + path.len()
            + query.map_or(0, |q| 1 + q.len());
        let mut out = String::with_capacity(cap);
        out.push_str(scheme);
        out.push_str("://");
        if bracket {
            out.push('[');
        }
        out.push_str(host);
        if bracket {
            out.push(']');
        }
        if let Some(p) = port {
            let _ = write!(out, ":{p}");
        }
        out.push_str(&path);
        if let Some(q) = query {
            out.push('?');
            out.push_str(q);
        }
        out
    }
}

fn well_known_port(scheme: &str) -> Option<u16> {
    match scheme {
        s if s.eq_ignore_ascii_case("http") => Some(80),
        s if s.eq_ignore_ascii_case("https") => Some(443),
        _ => None,
    }
}

/// A rewrite of the request before it is forwarded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UrlRewrite {
    pub hostname: Option<String>,
    pub path: Option<PathModifier>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redirect_location_omits_well_known_ports_case_insensitively_and_presizes_once() {
        for (scheme, port, expected) in [
            ("HTTP", 80, "HTTP://a.com/x"),
            ("Http", 80, "Http://a.com/x"),
            ("HTTPS", 443, "HTTPS://a.com/x"),
            ("Https", 443, "Https://a.com/x"),
            ("HTTP", 443, "HTTP://a.com:443/x"),
            ("HTTPS", 80, "HTTPS://a.com:80/x"),
            ("ftp", 80, "ftp://a.com:80/x"),
            ("ftp", 443, "ftp://a.com:443/x"),
        ] {
            let redirect = RequestRedirect {
                scheme: Some(scheme.to_owned()),
                hostname: None,
                path: None,
                port: Some(port),
                status_code: 301,
            };
            assert_eq!(
                redirect.location("http", "a.com", 8080, "/x", None, None),
                expected,
                "explicit {scheme} port {port}"
            );
        }

        // Derived port when self.scheme is uppercase and self.port is None.
        let derived_https = RequestRedirect {
            scheme: Some("HTTPS".to_owned()),
            hostname: None,
            path: None,
            port: None,
            status_code: 301,
        };
        assert_eq!(
            derived_https.location("http", "a.com", 8080, "/x", None, None),
            "HTTPS://a.com/x"
        );
        // Inherited uppercase request_scheme with matching default listener_port.
        let inherit = RequestRedirect {
            scheme: None,
            hostname: Some("b.com".to_owned()),
            path: None,
            port: None,
            status_code: 302,
        };
        assert_eq!(
            inherit.location("HTTPS", "a.com", 443, "/x", Some("q=1"), None),
            "HTTPS://b.com/x?q=1"
        );
        assert_eq!(
            inherit.location("HTTP", "a.com", 80, "/x", Some(""), None),
            "HTTP://b.com/x"
        );

        // IPv6 bracketing (unbracketed and already bracketed), path modifier, query, and exact capacity.
        let plain = derived_https.location("http", "a.com", 80, "/x", None, None);
        assert_eq!(plain, "HTTPS://a.com/x");
        assert_eq!(plain.capacity(), plain.len());

        let with_query = derived_https.location("http", "a.com", 80, "/x", Some("q=1"), None);
        assert_eq!(with_query, "HTTPS://a.com/x?q=1");
        assert_eq!(with_query.capacity(), with_query.len());

        let ipv6_max_port = RequestRedirect {
            scheme: Some("https".to_owned()),
            hostname: None,
            path: Some(PathModifier::ReplaceFullPath("/new".to_owned())),
            port: Some(65535),
            status_code: 308,
        };
        let v6_bare = ipv6_max_port.location("http", "2001:db8::1", 80, "/old", Some("k=v"), None);
        assert_eq!(v6_bare, "https://[2001:db8::1]:65535/new?k=v");
        assert_eq!(v6_bare.capacity(), v6_bare.len());

        let v6_bracketed = ipv6_max_port.location("http", "[2001:db8::1]", 80, "/old", None, None);
        assert_eq!(v6_bracketed, "https://[2001:db8::1]:65535/new");
        assert_eq!(v6_bracketed.capacity(), v6_bracketed.len());
    }
}
