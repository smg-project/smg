use std::{any::Any, borrow::Cow, fmt::Debug, sync::Arc};

use async_trait::async_trait;
use axum::{http::HeaderMap, response::Response};
use openai_protocol::worker::{ConnectionMode, ProviderType, RuntimeType, WorkerType};

use crate::{ExternalRouterSpec, RetryConfig};

/// Dropping it releases the load.
pub type LoadHold = Box<dyn Any + Send + Sync>;

/// One worker as an external router may use it.
pub trait ExternalWorker: Send + Sync + Debug {
    fn url(&self) -> &str;
    /// The registered URL byte for byte when it has no userinfo, query or fragment, otherwise the
    /// gateway's masked rendering.
    fn redacted_url(&self) -> &str;
    fn api_key(&self) -> Option<&String>;
    fn model_id(&self) -> &str;
    fn is_healthy(&self) -> bool;
    /// Spec-only provider for `model_id`; see [`Self::effective_provider_for_model`].
    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType>;
    /// Effective provider for `model_id`, honoring runtime model-card overrides.
    fn effective_provider_for_model(&self, model_id: &str) -> Option<ProviderType> {
        self.provider_for_model(model_id).cloned()
    }
    /// Report the upstream status so health and circuit state follow it.
    fn record_outcome(&self, status_code: u16);
    fn http_client(&self) -> Arc<reqwest::Client>;
    /// Count a long-lived session in the worker's load until the returned hold is dropped.
    #[must_use = "dropping the hold releases the worker's load at once"]
    fn hold_load(&self, headers: Option<&HeaderMap>) -> LoadHold;
    /// Called as the request goes to the upstream's client, after every check the router makes.
    fn on_send(&self) {}
}

/// What a worker selection asks for.
#[derive(Debug, Default)]
pub struct SelectWorkerRequest<'a> {
    pub model_id: &'a str,

    pub headers: Option<&'a HeaderMap>,

    /// The router selecting, so only workers it takes are candidates: a
    /// caller's credentials must not reach a worker of another provider.
    pub router: Option<ExternalRouterSpec>,

    pub worker_type: Option<WorkerType>,

    pub connection_mode: Option<ConnectionMode>,

    pub runtime_type: Option<RuntimeType>,

    pub require_realtime_capable: bool,
}

/// Counts of the registered workers and models, and how many workers are healthy.
#[derive(Debug, Clone, Copy, Default)]
pub struct WorkerStats {
    pub total_workers: usize,
    pub total_models: usize,
    pub healthy_workers: usize,
    pub unhealthy_workers: usize,
}

/// The gateway's worker registry as an external router may use it.
#[async_trait]
pub trait WorkerSource: Send + Sync + Debug {
    /// Pick a worker for a request, or answer with the response that says why none fits.
    async fn select(
        &self,
        req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn ExternalWorker>, Response>;
    /// A retry policy a worker registered for the model, if any.
    fn retry_config(&self, model_id: &str) -> Option<RetryConfig>;
    fn stats(&self) -> WorkerStats;
    /// Every worker that fronts a third-party provider.
    fn external_workers(&self) -> Vec<Arc<dyn ExternalWorker>>;
}

/// Special schemes end the authority at `\`, so an `@` after one lands in the path, unmasked.
pub(crate) fn backslash_hides_userinfo(url: &str) -> bool {
    let raw_authority = url
        .split_once(':')
        .map_or(url, |(_, rest)| rest)
        .trim_start_matches(|c: char| {
            matches!(c, '/' | '\\') || c.is_ascii_whitespace() || c.is_ascii_control()
        })
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    raw_authority
        .split_once('\\')
        .is_some_and(|(_, tail)| tail.contains('@'))
}

fn redact_parsed_url(url: &str) -> Option<Cow<'_, str>> {
    if let Some(mut parsed) = url::Url::parse(url)
        .ok()
        .filter(|p| p.host_str().is_some_and(|h| !h.is_empty()))
    {
        if backslash_hides_userinfo(url) {
            return Some(Cow::Owned("<redacted-url>".to_string()));
        }
        let has_userinfo = !parsed.username().is_empty() || parsed.password().is_some();
        if !has_userinfo && parsed.query().is_none() && parsed.fragment().is_none() {
            return Some(Cow::Borrowed(url));
        }
        if has_userinfo
            && (parsed.set_username("***").is_err() || parsed.set_password(None).is_err())
        {
            return Some(Cow::Owned("<redacted-url>".to_string()));
        }
        parsed.set_query(None);
        parsed.set_fragment(None);
        let lone_slash = parsed.path() == "/";
        let mut masked = String::from(parsed);
        if lone_slash && masked.ends_with('/') {
            masked.pop();
        }
        return Some(Cow::Owned(masked));
    }
    let has_scheme = url
        .find("://")
        .is_some_and(|at| scheme_start_before(url.as_bytes(), 0, at) == Some(0));
    let before_query = url.split(['?', '#']).next().unwrap_or(url);
    let ambiguous_at = before_query
        .split_once(['/', '\\'])
        .is_some_and(|(head, tail)| !head.contains('@') && tail.contains('@'));
    (has_scheme || ambiguous_at).then(|| Cow::Owned("<redacted-url>".to_string()))
}

pub(crate) fn redacted_url(url: &str) -> Cow<'_, str> {
    if !url.contains(['@', '?', '#']) {
        return Cow::Borrowed(url);
    }
    if let Some(redacted) = redact_parsed_url(url) {
        return redacted;
    }
    let authority_start = url
        .find("://")
        .filter(|&at| {
            url[..at]
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"+-.".contains(&byte))
        })
        .map_or(0, |at| at + 3);
    let authority_end = url[authority_start..]
        .find(['/', '?', '#'])
        .map_or(url.len(), |at| authority_start + at);
    let host_start = url[authority_start..authority_end]
        .rfind('@')
        .map(|at| authority_start + at + 1);
    let cut = url[authority_end..]
        .find(['?', '#'])
        .map(|at| authority_end + at);
    if host_start.is_none() && cut.is_none() {
        return Cow::Borrowed(url);
    }
    let mut path_end = cut.unwrap_or(url.len());
    // As the gateway renders it: a lone `/` is no path.
    if &url[authority_end..path_end] == "/" {
        path_end = authority_end;
    }
    let mut masked = String::with_capacity(path_end);
    masked.push_str(&url[..authority_start]);
    if host_start.is_some() {
        masked.push_str("***@");
    }
    masked.push_str(&url[host_start.unwrap_or(authority_start)..path_end]);
    Cow::Owned(masked)
}

fn is_scheme_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"+-.".contains(&b)
}

fn percent_encoded_before(bytes: &[u8], at: usize) -> bool {
    at >= 3
        && bytes[at - 3] == b'%'
        && bytes[at - 2].is_ascii_hexdigit()
        && bytes[at - 1].is_ascii_hexdigit()
}

fn scheme_start_before(bytes: &[u8], limit: usize, sep: usize) -> Option<usize> {
    let mut start = sep;
    while start > limit && is_scheme_byte(bytes[start - 1]) {
        start -= 1;
    }
    while start < sep && !bytes[start].is_ascii_alphabetic() {
        start += 1;
    }
    (start < sep).then_some(start)
}

fn starts_with_scheme(bytes: &[u8]) -> bool {
    if !bytes.first().is_some_and(u8::is_ascii_alphabetic) {
        return false;
    }
    let len = bytes.iter().take_while(|&&b| is_scheme_byte(b)).count();
    bytes[len..].starts_with(b"://")
}

fn http_scheme_len(bytes: &[u8]) -> Option<usize> {
    [&b"https:"[..], b"http:"].into_iter().find_map(|scheme| {
        bytes
            .get(..scheme.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(scheme))
            .then_some(scheme.len())
    })
}

#[derive(Default, Clone, Copy)]
struct QuoteRun {
    pos: usize,
    end: usize,
    in_q: bool,
    ok: bool,
    last_at: Option<usize>,
}

#[derive(Default)]
struct ScanCache {
    authority_at: (usize, Option<usize>),
    quote_runs: [[QuoteRun; 2]; 3],
    auth_runs: [[QuoteRun; 2]; 3],
}

fn quote_idx(b: u8) -> Option<usize> {
    match b {
        b'"' => Some(0),
        b'\'' => Some(1),
        b'`' => Some(2),
        _ => None,
    }
}

fn is_quote_opener(prev: u8) -> bool {
    matches!(prev, b'=' | b':' | b',' | b';' | b'(' | b'[' | b'{' | b'<')
}

fn is_quote_closer_tail(tail: &str) -> bool {
    tail.trim_start_matches('.').chars().next().is_none_or(|c| {
        c.is_whitespace() || c.is_control() || matches!(c, ',' | ';' | ':' | ')' | ']' | '}' | '>')
    })
}

fn scan_quote_run(
    runs: &mut [QuoteRun; 2],
    text: &str,
    from: usize,
    close: u8,
    stop_on_delim: bool,
) -> QuoteRun {
    let bytes = text.as_bytes();
    for run in runs.iter_mut() {
        if run.pos <= from && from < run.end {
            for &b in &bytes[run.pos..from] {
                if b == close {
                    run.in_q = !run.in_q;
                }
            }
            run.pos = from;
            if !run.in_q {
                return *run;
            }
        }
    }
    let mut in_q = false;
    let (mut end, mut ok, mut last_at) = (text.len(), true, None);
    for (offset, ch) in text[from..].char_indices() {
        let i = from + offset;
        if (stop_on_delim || !in_q)
            && (ch.is_whitespace()
                || ch.is_control()
                || (stop_on_delim && matches!(ch, '/' | '?' | '#')))
        {
            end = i;
            break;
        }
        if !in_q && ch == '@' {
            last_at = Some(i);
        }
        if ch == char::from(close) {
            let valid = if in_q {
                is_quote_closer_tail(&text[i + 1..])
            } else {
                i > 0 && is_quote_opener(bytes[i - 1])
            };
            if !valid {
                end = i + 1;
                ok = false;
                break;
            }
            in_q = !in_q;
        }
    }
    if ok && in_q {
        ok = false;
    }
    let run = QuoteRun {
        pos: from,
        end,
        in_q: false,
        ok,
        last_at,
    };
    let slot = usize::from(runs[0].pos <= from && from < runs[0].end);
    runs[slot] = run;
    run
}

impl ScanCache {
    fn has_authority_at(&mut self, text: &str, at: usize) -> bool {
        if at >= self.authority_at.0 {
            let end = text[at..]
                .find(|c: char| matches!(c, '/' | '?' | '#') || c.is_whitespace() || c.is_control())
                .map_or(text.len(), |i| at + i);
            self.authority_at = (end, text[at..end].rfind('@').map(|i| at + i));
        }
        self.authority_at.1.is_some_and(|pos| pos >= at)
    }

    fn suffix_quotes_valid(&mut self, text: &str, from: usize, close: u8) -> bool {
        let Some(idx) = quote_idx(close) else {
            return true;
        };
        scan_quote_run(&mut self.quote_runs[idx], text, from, close, false).ok
    }

    fn unquoted_authority_at(&mut self, text: &str, from: usize, close: u8) -> bool {
        let Some(idx) = quote_idx(close) else {
            return self.has_authority_at(text, from);
        };
        let run = scan_quote_run(&mut self.auth_runs[idx], text, from, close, true);
        if run.last_at.is_some_and(|pos| pos >= from) {
            return true;
        }
        !run.ok && !self.suffix_quotes_valid(text, from, close) && self.has_authority_at(text, from)
    }
}

fn next_quote_continues_query(rest: &str, close: u8, stop_at_field_sep: bool) -> bool {
    let mut inner_quote: Option<char> = None;
    for (i, ch) in rest.char_indices() {
        if ch.is_whitespace() || ch.is_control() {
            return false;
        }
        if ch == char::from(close) {
            return rest
                .as_bytes()
                .get(i + 1)
                .is_some_and(|b| matches!(b, b'&' | b'#' | b';'));
        }
        if stop_at_field_sep {
            if let Some(q) = inner_quote {
                if ch == q {
                    inner_quote = None;
                }
            } else if i == 0 && matches!(ch, '"' | '\'' | '`') {
                inner_quote = Some(ch);
            } else if matches!(ch, ',' | ';') {
                return false;
            }
        }
    }
    false
}

#[derive(Clone, Copy)]
struct DelimState {
    in_query: bool,
    in_path: bool,
    nested: bool,
    invalid_host: bool,
    eq_close_allowed: bool,
}

fn named_field_value(rest: &str) -> Option<&str> {
    let s = rest
        .trim_start_matches([')', ']', '}', '>'])
        .strip_prefix([',', ';'])?;
    let (quote, b) = match s.as_bytes() {
        [q @ (b'"' | b'\''), tail @ ..] => (Some(*q), tail),
        b => (None, b),
    };
    let n = b
        .iter()
        .take_while(|c| c.is_ascii_alphanumeric() || b"_.-".contains(c))
        .count();
    if n == 0 || !(b[0].is_ascii_alphabetic() || b[0] == b'_') {
        return None;
    }
    let tail = match quote {
        Some(q) if b.get(n) == Some(&q) => &b[n + 1..],
        Some(_) => return None,
        None => &b[n..],
    };
    matches!(tail.first(), Some(b'=' | b':')).then(|| &rest[rest.len() - tail.len() + 1..])
}

fn named_field_boundary_before(text: &str, min_at: usize, after_punct_at: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let sep = if after_punct_at > min_at && matches!(bytes[after_punct_at - 1], b',' | b';') {
        after_punct_at - 1
    } else if after_punct_at > min_at + 1
        && matches!(bytes[after_punct_at - 1], b'"' | b'\'')
        && matches!(bytes[after_punct_at - 2], b',' | b';')
    {
        after_punct_at - 2
    } else {
        return None;
    };
    named_field_value(&text[sep..])?;
    let mut lead = sep;
    while lead > min_at && matches!(bytes[lead - 1], b')' | b']' | b'}' | b'>') {
        lead -= 1;
    }
    (lead > min_at).then_some(lead - 1)
}

enum DelimClose {
    Closed,
    AuthorityBlocked,
    Open,
}

fn is_closing_delim(
    text: &str,
    at: usize,
    close: u8,
    allow_bare_http: bool,
    state: DelimState,
    skip: &mut (usize, usize),
    cache: &mut ScanCache,
) -> DelimClose {
    let rest = &text[at + 1..];
    if state.in_query && quote_idx(close).is_some() && rest.as_bytes().first() == Some(&close) {
        return DelimClose::Open;
    }
    if at >= skip.0 {
        let after = if allow_bare_http {
            rest.trim_start_matches([',', '.', ';', ':', ')', ']', '}', '\'', '"', '>'])
        } else {
            rest.trim_start_matches([',', '.', ';', ':', ')', ']', '}', '\''])
        };
        let Some(next) = after.chars().next() else {
            return DelimClose::Closed;
        };
        if next.is_whitespace()
            || next.is_control()
            || (!allow_bare_http && matches!(next, '"' | '<' | '>'))
        {
            return DelimClose::Closed;
        }
        skip.0 = text.len() - after.len();
    }
    if state.nested || at < skip.1 {
        return DelimClose::Open;
    }
    let after_punct = &text[skip.0..];
    let had_punct = after_punct.len() != rest.len();
    let after_open = after_punct
        .strip_prefix(['(', '[', '{', '<'])
        .unwrap_or(after_punct);
    let after_open = after_open
        .strip_prefix(['`', '\'', '"'])
        .unwrap_or(after_open);
    let next_bytes = after_open.as_bytes();
    let next_is_url = starts_with_scheme(next_bytes)
        || (allow_bare_http && http_scheme_len(next_bytes).is_some());
    let open = match close {
        b')' => b'(',
        b']' => b'[',
        b'}' => b'{',
        b'>' => b'<',
        quote => quote,
    };
    let next_open = text.as_bytes()[text.len() - after_open.len() - 1];
    let apparent_scheme = (had_punct || after_open.len() != after_punct.len()) && next_is_url;
    let is_scheme = apparent_scheme
        && (state.in_query
            || state.in_path
            || !if !state.invalid_host
                && quote_idx(close).is_some()
                && quote_idx(next_open).is_some()
                && cache.suffix_quotes_valid(text, at + 1, close)
            {
                cache.unquoted_authority_at(text, at + 1, next_open)
            } else {
                cache.has_authority_at(text, at + 1)
            })
        && (!state.in_query
            || if next_open == open {
                cache.suffix_quotes_valid(text, at + 1, close)
                    || (close == b'`' && {
                        let end = after_open
                            .find(|c: char| c == '`' || c.is_whitespace() || c.is_control())
                            .unwrap_or(after_open.len());
                        after_open[..end].contains(['?', '#'])
                    })
            } else {
                quote_idx(close).is_some()
                    && quote_idx(next_open).is_some()
                    && !next_quote_continues_query(rest, close, false)
                    && cache.suffix_quotes_valid(text, at + 1, close)
                    && cache.suffix_quotes_valid(text, at + 1, next_open)
            });
    let field_value = if allow_bare_http && !next_is_url {
        named_field_value(rest)
    } else {
        None
    };
    let apparent_field = field_value.is_some();
    let is_field = field_value.is_some_and(|value| {
        if state.in_query {
            quote_idx(close).is_some()
                && (text.as_bytes()[at - 1] != b'=' || state.eq_close_allowed)
                && !next_quote_continues_query(value, close, true)
                && cache.suffix_quotes_valid(text, at + 1, close)
        } else {
            state.in_path
                || !if !state.invalid_host && quote_idx(close).is_some() {
                    cache.unquoted_authority_at(text, at + 1, close)
                } else {
                    cache.has_authority_at(text, at + 1)
                }
        }
    });
    if is_scheme || is_field {
        return DelimClose::Closed;
    }
    skip.1 = if allow_bare_http
        && !state.in_path
        && !state.in_query
        && !apparent_scheme
        && !apparent_field
    {
        named_field_boundary_before(text, at + 1, skip.0).unwrap_or(skip.0)
    } else {
        skip.0
    };
    if !state.in_query
        && !state.in_path
        && (apparent_scheme
            || apparent_field
            || (allow_bare_http
                && http_scheme_len(rest.as_bytes()).is_some()
                && cache.has_authority_at(text, at + 1)))
    {
        DelimClose::AuthorityBlocked
    } else {
        DelimClose::Open
    }
}

fn url_span_end(
    text: &str,
    scheme_start: usize,
    after_prefix: usize,
    allow_bare_http: bool,
    cache: &mut ScanCache,
) -> usize {
    let bytes = text.as_bytes();
    let prev = scheme_start.checked_sub(1).map(|i| bytes[i]);
    let closing = match prev {
        Some(b'`') => Some((None, b'`')),
        Some(b'{') if allow_bare_http => Some((Some(b'{'), b'}')),
        Some(b'<') if allow_bare_http => Some((Some(b'<'), b'>')),
        Some(b'(') if allow_bare_http => Some((Some(b'('), b')')),
        Some(b'[') if allow_bare_http => Some((Some(b'['), b']')),
        Some(b'"') if allow_bare_http => Some((None, b'"')),
        Some(b'\'') if allow_bare_http => Some((None, b'\'')),
        _ => None,
    };
    let is_named_url_field = scheme_start >= 3 && prev.is_some_and(|b| quote_idx(b).is_some()) && {
        let mut head = &bytes[..scheme_start - 1];
        while let [rest @ .., b' ' | b'\t'] = head {
            head = rest;
        }
        head.split_last().is_some_and(|(&sep, before)| {
            matches!(sep, b'=' | b':')
                && before
                    .last()
                    .is_some_and(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'"' | b'\''))
        })
    };
    let authority_start = after_prefix
        + bytes[after_prefix..]
            .iter()
            .take_while(|&&b| matches!(b, b'/' | b'\\'))
            .count();
    let (mut end, mut in_path, mut in_query, mut depth) = (text.len(), false, false, 0usize);
    let (mut query_nested, mut inner_quote_open, mut skip) = ([0usize; 3], false, (0usize, 0usize));
    let (mut in_brackets, mut in_port, mut invalid_host, mut query_param_state) =
        (false, false, false, 0u8);
    let (mut port, mut port_digits, mut has_host) = (0u16, false, false);
    // A wrapper boundary merged into the authority cannot bound the query that follows.
    let mut closer_in_authority = false;
    for (offset, ch) in text[after_prefix..].char_indices() {
        let at = after_prefix + offset;
        in_query |= matches!(ch, '?' | '#');
        in_path |= !in_query && at >= authority_start && ch == '/';
        let nested =
            in_query && (query_nested != [0; 3] || inner_quote_open || closer_in_authority);
        let closing_wrapper = match closing {
            Some((Some(open), _)) if ch == char::from(open) => {
                depth += 1;
                false
            }
            Some((open, close)) if ch == char::from(close) => {
                if depth > 0 {
                    depth -= 1;
                    false
                } else {
                    let closed = match is_closing_delim(
                        text,
                        at,
                        close,
                        allow_bare_http,
                        DelimState {
                            in_query,
                            in_path,
                            nested,
                            invalid_host: invalid_host || in_brackets || (in_port && !port_digits),
                            eq_close_allowed: query_param_state == 2 || is_named_url_field,
                        },
                        &mut skip,
                        cache,
                    ) {
                        DelimClose::Closed => true,
                        DelimClose::AuthorityBlocked => {
                            closer_in_authority = true;
                            false
                        }
                        DelimClose::Open => false,
                    };
                    if !closed
                        && in_query
                        && open.is_none()
                        && (close != b'`' || bytes.get(at + 1) != Some(&b'&'))
                    {
                        inner_quote_open = !inner_quote_open;
                    }
                    closed
                }
            }
            _ => false,
        };
        if in_query {
            match ch {
                '(' => query_nested[0] += 1,
                ')' => query_nested[0] = query_nested[0].saturating_sub(1),
                '[' => query_nested[1] += 1,
                ']' => query_nested[1] = query_nested[1].saturating_sub(1),
                '{' => query_nested[2] += 1,
                '}' => query_nested[2] = query_nested[2].saturating_sub(1),
                _ => {}
            }
        }
        let hard_end = ch.is_whitespace()
            || ch.is_control()
            || (!allow_bare_http && matches!(ch, '"' | '<' | '>'))
            || closing_wrapper
            || (ch == '`' && prev != Some(b'`') && !allow_bare_http && !in_query)
            || (!allow_bare_http && !in_query && matches!(ch, '{' | '}'));
        if hard_end {
            end = at;
            break;
        }
        if in_query {
            if matches!(ch, '?' | '&' | '#' | ',' | ';') {
                query_param_state = 0;
            } else if ch == '=' {
                if query_param_state == 0 {
                    query_param_state = 1;
                }
            } else if query_param_state == 1 {
                query_param_state = 2;
            }
        } else if !in_path && at >= authority_start {
            match ch {
                '@' => {
                    in_brackets = false;
                    in_port = false;
                    port = 0;
                    port_digits = false;
                    has_host = false;
                    invalid_host = false;
                }
                '[' => {
                    if has_host || in_brackets {
                        invalid_host = true;
                    }
                    in_brackets = true;
                    has_host = true;
                    in_port = false;
                    port = 0;
                    port_digits = false;
                }
                ']' => {
                    if !in_brackets {
                        invalid_host = true;
                    }
                    in_brackets = false;
                }
                '\\' => invalid_host = true,
                ':' if !in_brackets && !in_port => {
                    if !has_host {
                        invalid_host = true;
                    }
                    in_port = true;
                }
                _ if in_port => {
                    if ch.is_ascii_digit() {
                        port_digits = true;
                        match port
                            .checked_mul(10)
                            .and_then(|p| p.checked_add(u16::from(ch as u8 - b'0')))
                        {
                            Some(p) => port = p,
                            None => invalid_host = true,
                        }
                    } else {
                        invalid_host = true;
                    }
                }
                _ => has_host = true,
            }
        }
        if !in_query {
            if bytes[at..].starts_with(b"://") {
                if let Some(next) = scheme_start_before(bytes, after_prefix, at) {
                    end = next;
                    break;
                }
            }
            if allow_bare_http
                && at > after_prefix
                && (matches!(
                    bytes[at - 1],
                    b',' | b';' | b'=' | b'`' | b'(' | b'[' | b'{' | b'\'' | b'"' | b'<' | b'>'
                ) || (in_path
                    && (!is_scheme_byte(bytes[at - 1]) || percent_encoded_before(bytes, at))))
                && http_scheme_len(&bytes[at..]).is_some()
                && (in_path || !cache.has_authority_at(text, at))
            {
                end = at;
                break;
            }
        }
    }

    if closing.is_some_and(|(_, close)| bytes.get(end) == Some(&close)) {
        return end;
    }

    while end > after_prefix && matches!(bytes[end - 1], b',' | b'.' | b';' | b':') {
        end -= 1;
    }
    if end > after_prefix {
        let last = bytes[end - 1];
        let drop_close = match prev {
            Some(b'(') => last == b')',
            Some(b'\'') => last == b'\'',
            Some(b'[') => last == b']',
            Some(b'{') => last == b'}',
            Some(b'"') if allow_bare_http => last == b'"',
            Some(b'<') if allow_bare_http => last == b'>',
            _ => {
                matches!(last, b')' | b']' | b'}') && {
                    let open = match last {
                        b')' => b'(',
                        b']' => b'[',
                        _ => b'{',
                    };
                    let span = &bytes[scheme_start..end];
                    span.iter().filter(|&&b| b == last).count()
                        > span.iter().filter(|&&b| b == open).count()
                }
            }
        };
        if drop_close {
            end -= 1;
        }
    }
    end
}

fn next_url_prefix(text: &str, mut pos: usize, allow_bare_http: bool) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    if allow_bare_http {
        for at in pos..bytes.len() {
            if at == 0 || !is_scheme_byte(bytes[at - 1]) || percent_encoded_before(bytes, at) {
                if let Some(len) = http_scheme_len(&bytes[at..]) {
                    return Some((at, at + len));
                }
            }
            if bytes[at..].starts_with(b"://") {
                if let Some(start) = scheme_start_before(bytes, pos, at) {
                    return Some((start, at + 3));
                }
            }
        }
        return None;
    }
    while let Some(rel) = text[pos..].find("://") {
        let sep = pos + rel;
        if let Some(start) = scheme_start_before(bytes, pos, sep) {
            return Some((start, sep + 3));
        }
        pos = sep + 3;
    }
    None
}

fn redact_text_urls(text: &str, allow_bare_http: bool) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let (mut copied, mut search) = (0, 0);
    let mut cache = ScanCache::default();

    while let Some((scheme_start, after_prefix)) = next_url_prefix(text, search, allow_bare_http) {
        let url_end = url_span_end(
            text,
            scheme_start,
            after_prefix,
            allow_bare_http,
            &mut cache,
        );
        if let Cow::Owned(masked) = redacted_url(&text[scheme_start..url_end]) {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[copied..scheme_start]);
            buf.push_str(&masked);
            copied = url_end;
        }
        search = url_end;
    }

    out.map_or(Cow::Borrowed(text), |mut buf| {
        buf.push_str(&text[copied..]);
        Cow::Owned(buf)
    })
}

/// Mask userinfo and drop query/fragment from every `<scheme>://` URL embedded in `text`,
/// borrowing `text` when nothing changes.
pub(crate) fn redact_urls_in_text(text: &str) -> Cow<'_, str> {
    redact_text_urls(text, false)
}

pub(crate) fn redact_http_urls_in_text(text: &str) -> Cow<'_, str> {
    redact_text_urls(text, true)
}

#[cfg(test)]
#[path = "../tests/unit/worker/tests.rs"]
mod tests;
