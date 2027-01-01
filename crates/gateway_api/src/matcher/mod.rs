//! Routes follow Gateway API precedence: hostname specificity, path kind (`Exact`, longest
//! `PathPrefix`, regex), method, most headers, most query params, oldest route, rule and match
//! order.

mod backend;
mod filter;
pub(crate) mod hostname;

use std::{borrow::Cow, cmp::Ordering, collections::HashMap, sync::Arc, time::Duration};

pub use backend::{
    AppProtocol, BackendSelection, BackendTarget, WeightedBackend, WeightedBackends,
};
pub use filter::{
    HeaderModifier, MirrorFraction, PathModifier, RequestMirror, RequestRedirect, RouteFilter,
    UrlRewrite,
};
pub use hostname::effective_hostnames;
use http::{header::HeaderName, HeaderMap, Method};
use k8s_openapi::apimachinery::pkg::apis::meta::v1::Time;
use regex::Regex;

use crate::{compiler::CompiledClientValidation, ObjectKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ListenerProtocol {
    Http,
    Https,
}

#[derive(Clone, Debug)]
pub enum PathMatcher {
    Exact(String),
    /// A trailing `/` on the value is ignored, as the Gateway API asks: `PathPrefix: /v2/` matches
    /// `/v2`, `/v2/` and `/v2/foo`, not `/v2foo`.
    Prefix(String),
    Regex(Regex),
}

impl PathMatcher {
    fn matches(&self, path: &str) -> bool {
        match self {
            Self::Exact(value) => path == value,
            Self::Prefix(prefix) => {
                let prefix = trim_prefix(prefix);
                if prefix.is_empty() {
                    path.starts_with('/')
                } else {
                    path.strip_prefix(prefix)
                        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
                }
            }
            Self::Regex(regex) => regex.is_match(path),
        }
    }

    fn rank(&self) -> (u8, usize) {
        match self {
            Self::Exact(value) => (2, value.len()),
            Self::Prefix(prefix) => (1, trim_prefix(prefix).len()),
            Self::Regex(_) => (0, 0),
        }
    }
}

fn trim_prefix(prefix: &str) -> &str {
    prefix.trim_end_matches('/')
}

#[derive(Clone, Debug)]
pub enum ValueMatcher {
    Exact(String),
    Regex(Regex),
}

impl ValueMatcher {
    fn matches(&self, value: &str) -> bool {
        match self {
            Self::Exact(expected) => value == expected,
            Self::Regex(regex) => regex.is_match(value),
        }
    }
}

/// The conditions of one match of a rule; all must hold.
#[derive(Clone, Debug)]
pub struct RequestMatcher {
    pub path: PathMatcher,
    /// A header that appears more than once matches when any of its values does.
    pub headers: Vec<(HeaderName, ValueMatcher)>,
    /// Query parameter conditions, on the first value of each parameter.
    pub query_params: Vec<(String, ValueMatcher)>,
    pub method: Option<Method>,
}

impl RequestMatcher {
    fn matches<'q>(
        &self,
        method: &Method,
        path: &str,
        raw_query: Option<&'q str>,
        parsed_query: &mut Option<Vec<(Cow<'q, str>, Cow<'q, str>)>>,
        headers: &HeaderMap,
    ) -> bool {
        if !self.method.as_ref().is_none_or(|m| m == method) {
            return false;
        }
        if !self.path.matches(path) {
            return false;
        }
        if !self.headers.iter().all(|(name, value)| {
            headers
                .get_all(name)
                .iter()
                .any(|v| v.to_str().is_ok_and(|v| value.matches(v)))
        }) {
            return false;
        }
        if self.query_params.is_empty() {
            return true;
        }
        let query = parsed_query.get_or_insert_with(|| parse_query(raw_query.unwrap_or_default()));
        self.query_params.iter().all(|(name, value)| {
            query
                .iter()
                .find(|(n, _)| n.as_ref() == name)
                .is_some_and(|(_, v)| value.matches(v.as_ref()))
        })
    }

    fn precedence(&self) -> (u8, usize, bool, usize, usize) {
        let (kind, len) = self.path.rank();
        (
            kind,
            len,
            self.method.is_some(),
            self.headers.len(),
            self.query_params.len(),
        )
    }
}

/// `None` leaves the gateway's default; a zero duration disables the timeout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteTimeouts {
    pub request: Option<Duration>,
    pub backend_request: Option<Duration>,
}

/// Compiled retry policy of a rule (GEP-1731).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteRetry {
    pub codes: Vec<u16>,
    pub backoff: Option<Duration>,
    pub attempts: Option<u32>,
}

/// One rule of a route, shared by the matches it lists.
#[derive(Clone, Debug)]
pub struct CompiledRule {
    pub route: ObjectKey,
    pub route_created: Option<Time>,
    pub rule_index: usize,
    pub rule_name: Option<String>,
    pub filters: Vec<RouteFilter>,
    pub backends: WeightedBackends,
    pub timeouts: RouteTimeouts,
    pub retry: Option<RouteRetry>,
}

impl CompiledRule {
    /// The redirect of the rule, when it answers with one instead of forwarding.
    pub fn redirect(&self) -> Option<&RequestRedirect> {
        self.filters.iter().find_map(|f| match f {
            RouteFilter::RequestRedirect(r) => Some(r),
            _ => None,
        })
    }

    /// All resolved `RequestMirror` filters on the rule, in order.
    pub fn mirrors(&self) -> impl Iterator<Item = &RequestMirror> {
        self.filters.iter().filter_map(|f| match f {
            RouteFilter::RequestMirror(m) => Some(m),
            _ => None,
        })
    }
}

/// One match of a rule, attached to a listener with the hostnames the route serves there.
#[derive(Clone, Debug)]
pub struct RouteEntry {
    pub rule: Arc<CompiledRule>,
    pub match_index: usize,
    pub matcher: RequestMatcher,
    /// Lowercased; empty for a route without hostnames. They order precedence.
    pub hostnames: Vec<String>,
}

impl RouteEntry {
    fn cmp_precedence(&self, other: &Self) -> Ordering {
        other
            .matcher
            .precedence()
            .cmp(&self.matcher.precedence())
            .then_with(
                || match (&self.rule.route_created, &other.rule.route_created) {
                    (Some(a), Some(b)) => a.cmp(b),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => Ordering::Equal,
                },
            )
            // `{namespace}/{name}` in alphabetical order, which differs from comparing the
            // namespace first when one namespace is a prefix of the other.
            .then_with(|| {
                let (a, b) = (&self.rule.route, &other.rule.route);
                (a.namespace.bytes().chain(*b"/").chain(a.name.bytes()))
                    .cmp(b.namespace.bytes().chain(*b"/").chain(b.name.bytes()))
            })
            .then_with(|| self.rule.rule_index.cmp(&other.rule.rule_index))
            .then_with(|| self.match_index.cmp(&other.match_index))
    }
}

/// Gateway API precedence ranks every `Exact` path match above every `Prefix` and `Regex` match
/// within a hostname bucket, so looking in `exact_paths` first keeps that order.
#[derive(Clone, Debug, Default)]
struct RouteBucket {
    exact_paths: HashMap<String, Vec<Arc<RouteEntry>>>,
    other: Vec<Arc<RouteEntry>>,
}

impl RouteBucket {
    fn push(&mut self, entry: Arc<RouteEntry>) {
        match &entry.matcher.path {
            PathMatcher::Exact(path) => {
                self.exact_paths
                    .entry(path.clone())
                    .or_default()
                    .push(entry);
            }
            PathMatcher::Prefix(_) | PathMatcher::Regex(_) => {
                self.other.push(entry);
            }
        }
    }

    fn sort(&mut self) {
        let sort = |entries: &mut Vec<Arc<RouteEntry>>| {
            entries.sort_by(|a, b| a.cmp_precedence(b));
        };
        self.exact_paths.values_mut().for_each(sort);
        sort(&mut self.other);
    }

    fn find<'q>(
        &self,
        method: &Method,
        path: &str,
        raw_query: Option<&'q str>,
        parsed_query: &mut Option<Vec<(Cow<'q, str>, Cow<'q, str>)>>,
        headers: &HeaderMap,
    ) -> Option<&RouteEntry> {
        if let Some(exact_entries) = self.exact_paths.get(path) {
            if let Some(found) = exact_entries.iter().find(|entry| {
                entry
                    .matcher
                    .matches(method, path, raw_query, parsed_query, headers)
            }) {
                return Some(found.as_ref());
            }
        }
        self.other
            .iter()
            .find(|entry| {
                entry
                    .matcher
                    .matches(method, path, raw_query, parsed_query, headers)
            })
            .map(Arc::as_ref)
    }

    fn len(&self) -> usize {
        self.exact_paths.values().map(Vec::len).sum::<usize>() + self.other.len()
    }
}

#[derive(Clone, Debug, Default)]
struct HostIndex {
    exact: HashMap<String, RouteBucket>,
    /// Wildcard buckets by suffix (`.example.com`), longest suffix first.
    wildcard: Vec<(String, RouteBucket)>,
    any: RouteBucket,
}

impl HostIndex {
    fn new(entries: Vec<RouteEntry>) -> Self {
        let mut index = Self::default();
        let mut wildcard: HashMap<String, RouteBucket> = HashMap::new();
        for entry in entries {
            let entry = Arc::new(entry);
            if entry.hostnames.is_empty() {
                index.any.push(entry.clone());
            }
            for host in &entry.hostnames {
                match hostname::wildcard_suffix(host) {
                    Some(suffix) => wildcard
                        .entry(suffix.to_owned())
                        .or_default()
                        .push(entry.clone()),
                    None => index
                        .exact
                        .entry(host.clone())
                        .or_default()
                        .push(entry.clone()),
                }
            }
        }
        index.wildcard = wildcard.into_iter().collect();
        index
            .wildcard
            .sort_by(|(a, _), (b, _)| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        index.exact.values_mut().for_each(RouteBucket::sort);
        index
            .wildcard
            .iter_mut()
            .for_each(|(_, bucket)| bucket.sort());
        index.any.sort();
        index
    }

    fn buckets<'s: 'h, 'h>(&'s self, host: &'h str) -> impl Iterator<Item = &'s RouteBucket> + 'h {
        let exact = self.exact.get(host);
        let wildcard = self
            .wildcard
            .iter()
            .filter(move |(suffix, _)| host.len() > suffix.len() && host.ends_with(suffix.as_str()))
            .map(|(_, bucket)| bucket);
        exact
            .into_iter()
            .chain(wildcard)
            .chain(std::iter::once(&self.any))
    }

    fn len(&self) -> usize {
        self.exact
            .values()
            .chain(self.wildcard.iter().map(|(_, b)| b))
            .map(RouteBucket::len)
            .sum::<usize>()
            + self.any.len()
    }
}

/// The TLS settings of an `HTTPS` listener.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListenerTls {
    pub certificate_refs: Vec<ObjectKey>,
    pub client_validation: Option<CompiledClientValidation>,
}

/// A programmed listener of a Gateway with the route entries attached to it.
#[derive(Clone, Debug)]
pub struct CompiledListener {
    pub gateway: ObjectKey,
    pub name: String,
    pub port: u16,
    pub protocol: ListenerProtocol,
    pub hostname: Option<String>,
    pub tls: Option<ListenerTls>,
    routes: HostIndex,
}

impl CompiledListener {
    /// A listener with the given route entries attached.
    pub fn new(
        gateway: ObjectKey,
        name: String,
        port: u16,
        protocol: ListenerProtocol,
        hostname: Option<String>,
        tls: Option<ListenerTls>,
        entries: Vec<RouteEntry>,
    ) -> Self {
        Self {
            gateway,
            name,
            port,
            protocol,
            hostname: hostname.map(|h| h.to_ascii_lowercase()),
            tls,
            routes: HostIndex::new(entries),
        }
    }

    /// The number of route entries indexed on the listener, counting an entry once per hostname
    /// bucket it sits in.
    pub fn indexed_entries(&self) -> usize {
        self.routes.len()
    }

    fn find(
        &self,
        host: &str,
        method: &Method,
        path: &str,
        raw_query: Option<&str>,
        headers: &HeaderMap,
    ) -> Option<&RouteEntry> {
        let mut parsed_query = None;
        for bucket in self.routes.buckets(host) {
            if let Some(entry) = bucket.find(method, path, raw_query, &mut parsed_query, headers) {
                return Some(entry);
            }
        }
        None
    }
}

/// The listener, rule and match entry a request matched.
#[derive(Clone, Copy, Debug)]
pub struct RouteMatch<'a> {
    pub listener: &'a CompiledListener,
    pub rule: &'a CompiledRule,
    pub entry: &'a RouteEntry,
}

impl RouteMatch<'_> {
    /// The value of the prefix match the request took, the input of a `ReplacePrefixMatch` path
    /// change.
    pub fn matched_prefix(&self) -> Option<&str> {
        match &self.entry.matcher.path {
            PathMatcher::Prefix(prefix) => Some(match trim_prefix(prefix) {
                "" => "/",
                trimmed => trimmed,
            }),
            _ => None,
        }
    }
}

/// The routing table of every programmed listener.
#[derive(Clone, Debug, Default)]
pub struct RouteTable {
    listeners: Vec<CompiledListener>,
}

impl RouteTable {
    /// Listeners that tie on a port and hostname are tried in the order given.
    pub fn new(listeners: Vec<CompiledListener>) -> Self {
        Self { listeners }
    }

    pub fn listeners(&self) -> &[CompiledListener] {
        &self.listeners
    }

    /// The listener a request on `port` for `host` lands on: the one whose hostname matches most
    /// specifically.
    pub fn listener_for(&self, port: u16, host: &str) -> Option<&CompiledListener> {
        let host = hostname::normalize_host(host);
        self.listener_for_normalized(port, &host)
    }

    fn listener_for_normalized(&self, port: u16, host: &str) -> Option<&CompiledListener> {
        let mut best: Option<(hostname::Specificity, &CompiledListener)> = None;
        for listener in self.listeners.iter().filter(|l| l.port == port) {
            let Some(rank) = hostname::specificity(listener.hostname.as_deref(), host) else {
                continue;
            };
            if best.is_none_or(|(b, _)| rank > b) {
                best = Some((rank, listener));
            }
        }
        best.map(|(_, l)| l)
    }

    /// `path` is the path without its query, as received; `query` is the raw query without its `?`.
    /// `None` means no rule matched, which the Gateway API answers with 404.
    pub fn match_request<'a>(
        &'a self,
        listener_port: u16,
        host: &str,
        method: &Method,
        path: &str,
        query: Option<&str>,
        headers: &HeaderMap,
    ) -> Option<RouteMatch<'a>> {
        let host = hostname::normalize_host(host);
        let listener = self.listener_for_normalized(listener_port, &host)?;
        let entry = listener.find(&host, method, path, query, headers)?;
        Some(RouteMatch {
            listener,
            rule: &entry.rule,
            entry,
        })
    }
}

fn parse_query(query: &str) -> Vec<(Cow<'_, str>, Cow<'_, str>)> {
    query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            (percent_decode(name), percent_decode(value))
        })
        .collect()
}

fn percent_decode(input: &str) -> Cow<'_, str> {
    let bytes = input.as_bytes();
    let Some(first) = bytes.iter().position(|&b| b == b'%') else {
        return Cow::Borrowed(input);
    };
    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&bytes[..first]);
    let mut i = first;
    while i < bytes.len() {
        let decoded = match (bytes[i], bytes.get(i + 1..i + 3)) {
            // Both bytes must be hex digits: `from_str_radix` would take a
            // leading `+`, decoding `%+a` to a newline.
            (b'%', Some(hex)) if hex.iter().all(u8::is_ascii_hexdigit) => std::str::from_utf8(hex)
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok()),
            _ => None,
        };
        match decoded {
            Some(byte) => {
                out.push(byte);
                i += 3;
            }
            None => {
                out.push(bytes[i]);
                i += 1;
            }
        }
    }
    Cow::Owned(
        String::from_utf8(out)
            .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned()),
    )
}

#[cfg(test)]
mod tests;
