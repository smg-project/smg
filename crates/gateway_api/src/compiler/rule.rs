//! The translation of one `HTTPRoute` rule's matches, filters and timeouts
//! into their compiled form.
//!
//! Every function here is pure and fails closed: a value the gateway cannot
//! honor exactly is an error, never a best effort.

use std::time::Duration;

use http::{
    header::{HeaderName, HeaderValue},
    Method,
};
use regex::{Regex, RegexBuilder};
use thiserror::Error;

use crate::{
    crds::{
        Fraction, HTTPHeaderFilter, HTTPPathModifier, HTTPPathModifierType,
        HTTPRequestMirrorFilter, HTTPRouteFilter, HTTPRouteFilterType, HTTPRouteMatch,
        HTTPRouteRetry, HTTPRouteTimeouts, PathMatchType, StringMatchType,
    },
    matcher::{
        BackendTarget, HeaderModifier, MirrorFraction, PathMatcher, PathModifier, RequestMatcher,
        RequestMirror, RequestRedirect, RouteFilter, RouteRetry, RouteTimeouts, UrlRewrite,
        ValueMatcher,
    },
};

/// The largest compiled regular expression a route may ask for, in bytes.
const REGEX_SIZE_LIMIT: usize = 1 << 20;

/// Why a rule cannot be compiled.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum RuleError {
    /// A regular expression does not compile.
    #[error("invalid regular expression {pattern:?}: {reason}")]
    InvalidRegex {
        /// The pattern.
        pattern: String,
        /// Why it does not compile.
        reason: String,
    },
    /// A value the gateway does not support.
    #[error("unsupported {what}: {value}")]
    Unsupported {
        /// What the value is.
        what: &'static str,
        /// The value.
        value: String,
    },
    /// A value that is not valid.
    #[error("invalid {what}: {value}")]
    Invalid {
        /// What the value is.
        what: &'static str,
        /// The value.
        value: String,
    },
    /// Filters that cannot be combined in one rule.
    #[error("incompatible filters: {0}")]
    IncompatibleFilters(String),
}

impl RuleError {
    /// The Gateway API reason for a route's `Accepted: False` condition.
    pub fn reason(&self) -> &'static str {
        match self {
            Self::IncompatibleFilters(_) => "IncompatibleFilters",
            _ => "UnsupportedValue",
        }
    }
}

fn unsupported(what: &'static str, value: impl Into<String>) -> RuleError {
    RuleError::Unsupported {
        what,
        value: value.into(),
    }
}

fn invalid(what: &'static str, value: impl Into<String>) -> RuleError {
    RuleError::Invalid {
        what,
        value: value.into(),
    }
}

/// Compile a pattern that must match the whole input.
fn full_match_regex(pattern: &str) -> Result<Regex, RuleError> {
    let build = |source: &str| {
        RegexBuilder::new(source)
            .size_limit(REGEX_SIZE_LIMIT)
            .build()
            .map_err(|e| RuleError::InvalidRegex {
                pattern: pattern.to_owned(),
                reason: e.to_string(),
            })
    };
    // The pattern must be valid on its own, or a stray `)` in it would close
    // the anchoring group and leave an unanchored alternation.
    build(pattern)?;
    build(&format!("^(?:{pattern})$"))
}

fn value_matcher(type_: Option<StringMatchType>, value: &str) -> Result<ValueMatcher, RuleError> {
    match type_.unwrap_or_default() {
        StringMatchType::Exact => Ok(ValueMatcher::Exact(value.to_owned())),
        StringMatchType::RegularExpression => full_match_regex(value).map(ValueMatcher::Regex),
        StringMatchType::Unknown => Err(unsupported("match type", value)),
    }
}

/// Compile the matches of a rule. A rule without matches matches every
/// request, as a prefix match on `/`.
pub fn compile_matches(
    matches: Option<&[HTTPRouteMatch]>,
) -> Result<Vec<RequestMatcher>, RuleError> {
    match matches {
        Some(list) if !list.is_empty() => list.iter().map(compile_match).collect(),
        _ => Ok(vec![RequestMatcher {
            path: PathMatcher::Prefix("/".to_owned()),
            headers: Vec::new(),
            query_params: Vec::new(),
            method: None,
        }]),
    }
}

/// A `PathPrefix` value without its trailing `/`, which the Gateway API
/// ignores: `/v2/` matches `/v2` and `/v2/foo` as `/v2` does.
fn normalize_prefix(value: &str) -> &str {
    match value.trim_end_matches('/') {
        "" => "/",
        trimmed => trimmed,
    }
}

/// Compile one match. Of header (or query parameter) matches with
/// equivalent names only the first counts, as the Gateway API asks.
pub fn compile_match(m: &HTTPRouteMatch) -> Result<RequestMatcher, RuleError> {
    let path_type = m.path.as_ref().and_then(|p| p.type_).unwrap_or_default();
    let value = m
        .path
        .as_ref()
        .and_then(|p| p.value.as_deref())
        .unwrap_or("/");
    let path = match path_type {
        PathMatchType::Exact | PathMatchType::PathPrefix if !value.starts_with('/') => {
            return Err(invalid("path", value));
        }
        PathMatchType::Exact => PathMatcher::Exact(value.to_owned()),
        PathMatchType::PathPrefix => PathMatcher::Prefix(normalize_prefix(value).to_owned()),
        PathMatchType::RegularExpression => PathMatcher::Regex(full_match_regex(value)?),
        PathMatchType::Unknown => return Err(unsupported("path match type", value)),
    };

    let mut headers: Vec<(HeaderName, ValueMatcher)> = Vec::new();
    for header in m.headers.iter().flatten() {
        let name = HeaderName::from_bytes(header.name.as_bytes())
            .map_err(|_| invalid("header name", &header.name))?;
        if !headers.iter().any(|(n, _)| *n == name) {
            headers.push((name, value_matcher(header.type_, &header.value)?));
        }
    }

    let mut query_params: Vec<(String, ValueMatcher)> = Vec::new();
    for param in m.query_params.iter().flatten() {
        if !query_params.iter().any(|(n, _)| *n == param.name) {
            query_params.push((
                param.name.clone(),
                value_matcher(param.type_, &param.value)?,
            ));
        }
    }

    let method = m
        .method
        .as_deref()
        .map(|method| Method::from_bytes(method.as_bytes()).map_err(|_| invalid("method", method)))
        .transpose()?;

    Ok(RequestMatcher {
        path,
        headers,
        query_params,
        method,
    })
}

fn header_pairs(
    headers: Option<&Vec<crate::crds::HTTPHeader>>,
) -> Result<Vec<(HeaderName, HeaderValue)>, RuleError> {
    headers
        .into_iter()
        .flatten()
        .map(|h| {
            let name = HeaderName::from_bytes(h.name.as_bytes())
                .map_err(|_| invalid("header name", &h.name))?;
            let value =
                HeaderValue::from_str(&h.value).map_err(|_| invalid("header value", &h.value))?;
            Ok((name, value))
        })
        .collect()
}

fn header_modifier(
    filter: Option<&HTTPHeaderFilter>,
    kind: &'static str,
) -> Result<HeaderModifier, RuleError> {
    let filter = filter.ok_or_else(|| invalid("filter", format!("{kind} without settings")))?;
    let remove = filter
        .remove
        .iter()
        .flatten()
        .map(|n| HeaderName::from_bytes(n.as_bytes()).map_err(|_| invalid("header name", n)))
        .collect::<Result<_, _>>()?;
    Ok(HeaderModifier {
        set: header_pairs(filter.set.as_ref())?,
        add: header_pairs(filter.add.as_ref())?,
        remove,
    })
}

fn path_modifier(modifier: &HTTPPathModifier) -> Result<PathModifier, RuleError> {
    match modifier.type_ {
        HTTPPathModifierType::ReplaceFullPath => {
            let value = modifier.replace_full_path.as_deref().ok_or_else(|| {
                invalid("path modifier", "ReplaceFullPath without replaceFullPath")
            })?;
            if !value.starts_with('/') {
                return Err(invalid("path modifier", value));
            }
            Ok(PathModifier::ReplaceFullPath(value.to_owned()))
        }
        HTTPPathModifierType::ReplacePrefixMatch => {
            let value = modifier.replace_prefix_match.as_deref().ok_or_else(|| {
                invalid(
                    "path modifier",
                    "ReplacePrefixMatch without replacePrefixMatch",
                )
            })?;
            if !value.is_empty() && !value.starts_with('/') {
                return Err(invalid("path modifier", value));
            }
            Ok(PathModifier::ReplacePrefixMatch(value.to_owned()))
        }
        HTTPPathModifierType::Unknown => Err(unsupported("path modifier type", "unknown")),
    }
}

fn port(value: i32) -> Result<u16, RuleError> {
    u16::try_from(value)
        .ok()
        .filter(|p| *p != 0)
        .ok_or_else(|| invalid("port", value.to_string()))
}

fn compile_filter(filter: &HTTPRouteFilter) -> Result<RouteFilter, RuleError> {
    match filter.type_ {
        HTTPRouteFilterType::RequestHeaderModifier => header_modifier(
            filter.request_header_modifier.as_ref(),
            "RequestHeaderModifier",
        )
        .map(RouteFilter::RequestHeaderModifier),
        HTTPRouteFilterType::ResponseHeaderModifier => header_modifier(
            filter.response_header_modifier.as_ref(),
            "ResponseHeaderModifier",
        )
        .map(RouteFilter::ResponseHeaderModifier),
        HTTPRouteFilterType::RequestRedirect => {
            let redirect = filter
                .request_redirect
                .as_ref()
                .ok_or_else(|| invalid("filter", "RequestRedirect without settings"))?;
            if let Some(scheme) = redirect
                .scheme
                .as_deref()
                .filter(|s| !matches!(*s, "http" | "https"))
            {
                return Err(unsupported("redirect scheme", scheme));
            }
            let status_code = match redirect.status_code.unwrap_or(302) {
                code @ (301 | 302 | 303 | 307 | 308) => code as u16,
                code => return Err(unsupported("redirect status code", code.to_string())),
            };
            Ok(RouteFilter::RequestRedirect(RequestRedirect {
                scheme: redirect.scheme.clone(),
                hostname: redirect.hostname.as_deref().map(str::to_ascii_lowercase),
                path: redirect.path.as_ref().map(path_modifier).transpose()?,
                port: redirect.port.map(port).transpose()?,
                status_code,
            }))
        }
        HTTPRouteFilterType::UrlRewrite => {
            let rewrite = filter
                .url_rewrite
                .as_ref()
                .ok_or_else(|| invalid("filter", "URLRewrite without settings"))?;
            Ok(RouteFilter::UrlRewrite(UrlRewrite {
                hostname: rewrite.hostname.clone(),
                path: rewrite.path.as_ref().map(path_modifier).transpose()?,
            }))
        }
        // Serving a request without the CORS policy or the external
        // authorization a route asks for would bypass it, so both refuse the
        // rule.
        HTTPRouteFilterType::Cors => Err(unsupported("filter", "CORS")),
        HTTPRouteFilterType::ExternalAuth => Err(unsupported("filter", "ExternalAuth")),
        other => Err(unsupported("filter", format!("{other:?}"))),
    }
}

/// Compile a `RequestMirror` ratio (`percent` or `fraction`, defaulting to
/// 100% when neither is set). Rejects mutually exclusive or out-of-range
/// ratios fail-closed.
pub fn compile_mirror_fraction(
    percent: Option<i32>,
    fraction: Option<Fraction>,
) -> Result<MirrorFraction, RuleError> {
    match (percent, fraction) {
        (Some(_), Some(_)) => Err(invalid(
            "requestMirror",
            "percent and fraction are mutually exclusive",
        )),
        (Some(p), None) => {
            if !(0..=100).contains(&p) {
                return Err(invalid("requestMirror.percent", p.to_string()));
            }
            Ok(MirrorFraction {
                numerator: p.unsigned_abs(),
                denominator: 100,
            })
        }
        (None, Some(f)) => {
            let denom = f.denominator.unwrap_or(100);
            if denom <= 0 || f.numerator < 0 || f.numerator > denom {
                return Err(invalid(
                    "requestMirror.fraction",
                    format!("{}/{denom}", f.numerator),
                ));
            }
            Ok(MirrorFraction {
                numerator: f.numerator.unsigned_abs(),
                denominator: denom.unsigned_abs(),
            })
        }
        (None, None) => Ok(MirrorFraction::ALL),
    }
}

fn validate_filter_combinations(filters: &[HTTPRouteFilter]) -> Result<(), RuleError> {
    for (i, filter) in filters.iter().enumerate() {
        if filter.type_ != HTTPRouteFilterType::RequestMirror
            && filters[..i].iter().any(|f| f.type_ == filter.type_)
        {
            return Err(RuleError::IncompatibleFilters(format!(
                "{:?} appears twice",
                filter.type_
            )));
        }
    }
    let has = |t| filters.iter().any(|f| f.type_ == t);
    if has(HTTPRouteFilterType::RequestRedirect) && has(HTTPRouteFilterType::UrlRewrite) {
        return Err(RuleError::IncompatibleFilters(
            "RequestRedirect with URLRewrite".to_owned(),
        ));
    }
    Ok(())
}

/// Compile the filters of a rule without resolving backends. A
/// `RequestMirror` filter is refused as unsupported here; mirrors compile
/// only through [`compile_rule_filters`]. A redirect cannot be combined with
/// a rewrite, and no filter kind may appear twice. An unsupported filter is
/// reported before either conflict.
pub fn compile_filters(filters: Option<&[HTTPRouteFilter]>) -> Result<Vec<RouteFilter>, RuleError> {
    let filters = filters.unwrap_or_default();
    let compiled = filters
        .iter()
        .map(compile_filter)
        .collect::<Result<Vec<_>, _>>()?;
    validate_filter_combinations(filters)?;
    Ok(compiled)
}

/// Compile the filters of a rule, resolving `RequestMirror` backends via
/// `resolve_mirror`. Returning `None` from `resolve_mirror` omits an
/// unresolved or unauthorized mirror fail-closed.
pub fn compile_rule_filters(
    filters: Option<&[HTTPRouteFilter]>,
    mut resolve_mirror: impl FnMut(&HTTPRequestMirrorFilter) -> Option<BackendTarget>,
) -> Result<Vec<RouteFilter>, RuleError> {
    let filters = filters.unwrap_or_default();
    let mut compiled = Vec::with_capacity(filters.len());
    for filter in filters {
        if filter.type_ == HTTPRouteFilterType::RequestMirror {
            let mirror = filter
                .request_mirror
                .as_ref()
                .ok_or_else(|| invalid("filter", "RequestMirror without settings"))?;
            let fraction = compile_mirror_fraction(mirror.percent, mirror.fraction)?;
            if let Some(target) = resolve_mirror(mirror) {
                compiled.push(RouteFilter::RequestMirror(RequestMirror {
                    target,
                    fraction,
                }));
            }
        } else {
            compiled.push(compile_filter(filter)?);
        }
    }
    validate_filter_combinations(filters)?;
    Ok(compiled)
}

/// Compile the filters of one backend: only header modifiers apply there.
pub fn compile_backend_filters(
    filters: Option<&[HTTPRouteFilter]>,
) -> Result<Vec<RouteFilter>, RuleError> {
    for filter in filters.unwrap_or_default() {
        if !matches!(
            filter.type_,
            HTTPRouteFilterType::RequestHeaderModifier
                | HTTPRouteFilterType::ResponseHeaderModifier
        ) {
            return Err(unsupported("backend filter", format!("{:?}", filter.type_)));
        }
    }
    compile_filters(filters)
}

/// A `ReplacePrefixMatch` path change needs every match of its rule to be a
/// prefix match.
pub fn check_prefix_replacement(
    matchers: &[RequestMatcher],
    filters: &[RouteFilter],
) -> Result<(), RuleError> {
    let replaces_prefix = filters.iter().any(|f| {
        let path = match f {
            RouteFilter::RequestRedirect(r) => r.path.as_ref(),
            RouteFilter::UrlRewrite(r) => r.path.as_ref(),
            _ => None,
        };
        matches!(path, Some(PathModifier::ReplacePrefixMatch(_)))
    });
    if replaces_prefix
        && matchers
            .iter()
            .any(|m| !matches!(m.path, PathMatcher::Prefix(_)))
    {
        return Err(invalid(
            "path modifier",
            "ReplacePrefixMatch with a match that is not PathPrefix",
        ));
    }
    Ok(())
}

/// Parse a Gateway API duration (GEP-2257): one to four `<number><unit>`
/// parts with units `h`, `m`, `s` and `ms`, numbers of at most five digits.
pub fn parse_duration(input: &str) -> Result<Duration, RuleError> {
    let err = || invalid("duration", input);
    let mut rest = input;
    let mut total = Duration::ZERO;
    let mut parts = 0;
    while !rest.is_empty() {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 || digits > 5 {
            return Err(err());
        }
        let number: u64 = rest[..digits].parse().map_err(|_| err())?;
        rest = &rest[digits..];
        let (unit, len) = if rest.starts_with("ms") {
            (Duration::from_millis(1), 2)
        } else if rest.starts_with('h') {
            (Duration::from_secs(3600), 1)
        } else if rest.starts_with('m') {
            (Duration::from_secs(60), 1)
        } else if rest.starts_with('s') {
            (Duration::from_secs(1), 1)
        } else {
            return Err(err());
        };
        rest = &rest[len..];
        let part = unit
            .checked_mul(u32::try_from(number).map_err(|_| err())?)
            .ok_or_else(err)?;
        total = total.checked_add(part).ok_or_else(err)?;
        parts += 1;
    }
    if parts == 0 || parts > 4 {
        return Err(err());
    }
    Ok(total)
}

/// Compile the timeouts of a rule.
///
/// Per GEP-2257, when `request` is non-zero, `backendRequest` must not exceed
/// `request`.
pub fn compile_timeouts(timeouts: Option<&HTTPRouteTimeouts>) -> Result<RouteTimeouts, RuleError> {
    let Some(timeouts) = timeouts else {
        return Ok(RouteTimeouts::default());
    };
    let request = timeouts
        .request
        .as_deref()
        .map(parse_duration)
        .transpose()?;
    let backend_request = timeouts
        .backend_request
        .as_deref()
        .map(parse_duration)
        .transpose()?;
    if let (Some(req), Some(backend)) = (request, backend_request) {
        if !req.is_zero() && backend > req {
            return Err(invalid(
                "timeouts",
                "backendRequest must not exceed request timeout",
            ));
        }
    }
    Ok(RouteTimeouts {
        request,
        backend_request,
    })
}

/// Compile the GEP-1731 retry policy of a rule, validating HTTP status codes
/// (`400..=599`, upstream `HTTPRouteRetryStatusCode`), the attempt limit
/// (`0..=u32::MAX`) and parsing `backoff` via GEP-2257 duration syntax. The
/// CRD fields keep the upstream wire types so an out-of-range value rejects
/// only this route instead of failing to decode the whole route list.
pub fn compile_retry(retry: Option<&HTTPRouteRetry>) -> Result<Option<RouteRetry>, RuleError> {
    let Some(retry) = retry else {
        return Ok(None);
    };
    let codes = retry
        .codes
        .iter()
        .flatten()
        .map(|&code| {
            u16::try_from(code)
                .ok()
                .filter(|c| (400..=599).contains(c))
                .ok_or_else(|| invalid("retry status code", code.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let attempts = retry
        .attempts
        .map(|a| u32::try_from(a).map_err(|_| invalid("retry attempts", a.to_string())))
        .transpose()?;
    let backoff = retry.backoff.as_deref().map(parse_duration).transpose()?;
    Ok(Some(RouteRetry {
        codes,
        backoff,
        attempts,
    }))
}

#[cfg(test)]
mod tests;
