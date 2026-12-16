//! The compiled routing table of the gateway's listeners, and the match of
//! a request against it.
//!
//! A request first picks a listener: among the listeners on the port it
//! arrived on, the one whose hostname matches its host most specifically.
//! Within the listener it takes the first rule, in Gateway API precedence
//! order, that matches it:
//!
//! 1. the most specific matching hostname: an exact name, then wildcards
//!    with the longest suffix, then routes that serve every host;
//! 2. an `Exact` path match, then the longest `PathPrefix` match, then
//!    `RegularExpression` matches;
//! 3. a method match;
//! 4. the most header matches;
//! 5. the most query parameter matches;
//! 6. the oldest route by creation time, then by namespace and name;
//! 7. the rule's place in its route, then the match's place in its rule.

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

/// The protocol of a listener.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ListenerProtocol {
    /// Cleartext HTTP.
    Http,
    /// HTTP over TLS terminated at the gateway.
    Https,
}

/// What a request's path is compared with.
#[derive(Clone, Debug)]
pub enum PathMatcher {
    /// The path equals the value.
    Exact(String),
    /// The path starts with the value, element by element. A trailing `/`
    /// on the value is ignored, as the Gateway API asks: `PathPrefix: /v2/`
    /// matches `/v2`, `/v2/` and `/v2/foo`, not `/v2foo`.
    Prefix(String),
    /// The whole path matches the regular expression.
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

    /// The precedence of the path match: its kind, then its length for Exact
    /// and PathPrefix. RegularExpression ties are broken by method, headers
    /// and query parameters.
    fn rank(&self) -> (u8, usize) {
        match self {
            Self::Exact(value) => (2, value.len()),
            Self::Prefix(prefix) => (1, trim_prefix(prefix).len()),
            Self::Regex(_) => (0, 0),
        }
    }
}

/// A prefix without its trailing `/`s; empty for `/`.
fn trim_prefix(prefix: &str) -> &str {
    prefix.trim_end_matches('/')
}

/// What a header or query parameter value is compared with.
#[derive(Clone, Debug)]
pub enum ValueMatcher {
    /// The value equals the given value.
    Exact(String),
    /// The whole value matches the regular expression.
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
    /// The path condition.
    pub path: PathMatcher,
    /// Header conditions; a header that appears more than once matches when
    /// any of its values does.
    pub headers: Vec<(HeaderName, ValueMatcher)>,
    /// Query parameter conditions, on the first value of each parameter.
    pub query_params: Vec<(String, ValueMatcher)>,
    /// The method condition.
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

/// The timeouts of a rule. `None` leaves the gateway's default; a zero
/// duration disables the timeout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteTimeouts {
    /// The time the gateway gives the whole request.
    pub request: Option<Duration>,
    /// The time the gateway gives one request to a backend.
    pub backend_request: Option<Duration>,
}

/// Compiled retry policy of a rule (GEP-1731).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteRetry {
    /// HTTP status codes (`400..=599`) eligible for retry.
    pub codes: Vec<u16>,
    /// Minimum backoff duration between retries.
    pub backoff: Option<Duration>,
    /// Maximum number of retry attempts.
    pub attempts: Option<u32>,
}

/// One rule of a route, shared by the matches it lists.
#[derive(Clone, Debug)]
pub struct CompiledRule {
    /// The route the rule belongs to.
    pub route: ObjectKey,
    /// The route's creation time, the first tie-break between routes.
    pub route_created: Option<Time>,
    /// The rule's place in its route.
    pub rule_index: usize,
    /// The rule's name, when it has one.
    pub rule_name: Option<String>,
    /// The filters of the rule, applied in order.
    pub filters: Vec<RouteFilter>,
    /// The backends of the rule.
    pub backends: WeightedBackends,
    /// The timeouts of the rule.
    pub timeouts: RouteTimeouts,
    /// The retry policy of the rule (GEP-1731), when configured.
    pub retry: Option<RouteRetry>,
}

impl CompiledRule {
    /// The redirect of the rule, when it answers with one instead of
    /// forwarding.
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

/// One match of a rule, attached to a listener with the hostnames the
/// route serves there.
#[derive(Clone, Debug)]
pub struct RouteEntry {
    /// The rule.
    pub rule: Arc<CompiledRule>,
    /// The match's place in its rule.
    pub match_index: usize,
    /// The conditions of the match.
    pub matcher: RequestMatcher,
    /// The hostnames the entry is indexed under, lowercased: the route's own
    /// hostnames that intersect the listener's, as written, not narrowed to
    /// the listener's ([`effective_hostnames`]); empty for a route without
    /// hostnames. They order precedence: the hosts the route serves are
    /// these as further narrowed by the listener's hostname, since a request
    /// only reaches a listener whose hostname matches its host.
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
            // `{namespace}/{name}` in alphabetical order, which differs from
            // comparing the namespace first when one namespace is a prefix of
            // the other (`team-b/r` sorts before `team/r`).
            .then_with(|| {
                let (a, b) = (&self.rule.route, &other.rule.route);
                (a.namespace.bytes().chain(*b"/").chain(a.name.bytes()))
                    .cmp(b.namespace.bytes().chain(*b"/").chain(b.name.bytes()))
            })
            .then_with(|| self.rule.rule_index.cmp(&other.rule.rule_index))
            .then_with(|| self.match_index.cmp(&other.match_index))
    }
}

/// Entries sharing one hostname specificity bucket, split so `Exact` path
/// matches resolve in O(1) before falling back to `Prefix`/`Regex` entries.
///
/// Gateway API precedence always ranks every `Exact` path match above every
/// `PathPrefix` and `RegularExpression` match within the same hostname bucket,
/// so checking `exact_paths.get(path)` before scanning `other` preserves exact
/// Gateway API precedence.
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

/// The entries of a listener, indexed by hostname, each bucket in
/// precedence order.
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

    /// The buckets that serve `host`, most specific first.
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
    /// The certificate Secrets, in the Gateway's namespace or permitted by a
    /// `ReferenceGrant`.
    pub certificate_refs: Vec<ObjectKey>,
    /// Optional frontend client-certificate validation configuration
    /// (`Gateway.spec.tls.frontend`, GEP-91).
    pub client_validation: Option<CompiledClientValidation>,
}

/// A programmed listener of a Gateway with the route entries attached to
/// it.
#[derive(Clone, Debug)]
pub struct CompiledListener {
    /// The Gateway the listener belongs to.
    pub gateway: ObjectKey,
    /// The listener's name.
    pub name: String,
    /// The port.
    pub port: u16,
    /// The protocol.
    pub protocol: ListenerProtocol,
    /// The hostname the listener serves, lowercased; every host when unset.
    pub hostname: Option<String>,
    /// The TLS settings, for an `HTTPS` listener.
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

    /// The number of route entries indexed on the listener, counting an
    /// entry once per hostname bucket it sits in.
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

/// The rule a request matched.
#[derive(Clone, Copy, Debug)]
pub struct RouteMatch<'a> {
    /// The listener the request was matched on.
    pub listener: &'a CompiledListener,
    /// The rule: its filters, backends and timeouts.
    pub rule: &'a CompiledRule,
    /// The match of the rule the request took.
    pub entry: &'a RouteEntry,
}

impl RouteMatch<'_> {
    /// The value of the prefix match the request took, the input of a
    /// `ReplacePrefixMatch` path change.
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
    /// A table of the given listeners. Listeners that tie on a port and
    /// hostname are tried in the order given.
    pub fn new(listeners: Vec<CompiledListener>) -> Self {
        Self { listeners }
    }

    /// The listeners, in the order given.
    pub fn listeners(&self) -> &[CompiledListener] {
        &self.listeners
    }

    /// The listener a request on `port` for `host` lands on: the one whose
    /// hostname matches most specifically.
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

    /// Match a request. `host` is the `Host` header or `:authority`, with or
    /// without a port; `path` is the path without its query, as received;
    /// `query` is the raw query string without its `?`. `None` means no rule
    /// matched, which the Gateway API answers with 404.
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

/// The parameters of a query string, percent-decoded, in order.
///
/// Borrows slices directly whenever no `%` escape is present.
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
    if !bytes.contains(&b'%') {
        return Cow::Borrowed(input);
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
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
    Cow::Owned(String::from_utf8_lossy(&out).into_owned())
}

#[cfg(test)]
mod tests;
