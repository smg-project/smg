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
    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType>;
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

fn is_closing_delim(text: &str, at: usize, allow_bare_http: bool, skip_before: &mut usize) -> bool {
    if at < *skip_before {
        return false;
    }
    let rest = &text[at + 1..];
    let after_punct = if allow_bare_http {
        rest.trim_start_matches([',', '.', ';', ':', ')', ']', '}', '\'', '"', '>'])
    } else {
        rest.trim_start_matches([',', '.', ';', ':', ')', ']', '}', '\''])
    };
    let had_punct = after_punct.len() != rest.len();
    let Some(next) = after_punct.chars().next() else {
        return true;
    };
    if next.is_whitespace()
        || next.is_control()
        || (!allow_bare_http && matches!(next, '"' | '<' | '>'))
    {
        return true;
    }
    let after_open = after_punct
        .strip_prefix(['(', '[', '{', '<'])
        .unwrap_or(after_punct);
    let after_open = after_open
        .strip_prefix(['`', '\'', '"'])
        .unwrap_or(after_open);
    let is_scheme = (had_punct || after_open.len() != after_punct.len()) && {
        let next_bytes = after_open.as_bytes();
        starts_with_scheme(next_bytes) || (allow_bare_http && http_scheme_len(next_bytes).is_some())
    };
    if !is_scheme {
        *skip_before = text.len() - after_punct.len();
    }
    is_scheme
}

fn url_span_end(
    text: &str,
    scheme_start: usize,
    after_prefix: usize,
    allow_bare_http: bool,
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
    let (mut end, mut in_query, mut depth, mut skip_before) = (text.len(), false, 0usize, 0usize);
    for (offset, ch) in text[after_prefix..].char_indices() {
        let at = after_prefix + offset;
        in_query |= matches!(ch, '?' | '#');
        let closing_wrapper = match closing {
            Some((Some(open), _)) if ch == char::from(open) => {
                depth += 1;
                false
            }
            Some((_, close)) if ch == char::from(close) => {
                if depth > 0 {
                    depth -= 1;
                    false
                } else {
                    is_closing_delim(text, at, allow_bare_http, &mut skip_before)
                }
            }
            _ => false,
        };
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
        if !in_query {
            if bytes[at..].starts_with(b"://") {
                if let Some(next) = scheme_start_before(bytes, after_prefix, at) {
                    end = next;
                    break;
                }
            }
            if allow_bare_http
                && at > after_prefix
                && matches!(
                    bytes[at - 1],
                    b',' | b';' | b'`' | b'(' | b'[' | b'{' | b'\'' | b'"' | b'<' | b'>'
                )
                && http_scheme_len(&bytes[at..]).is_some()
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
        return (pos..bytes.len()).find_map(|at| {
            (at == 0 || !is_scheme_byte(bytes[at - 1]))
                .then(|| http_scheme_len(&bytes[at..]).map(|len| (at, at + len)))
                .flatten()
        });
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

    while let Some((scheme_start, after_prefix)) = next_url_prefix(text, search, allow_bare_http) {
        let url_end = url_span_end(text, scheme_start, after_prefix, allow_bare_http);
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
