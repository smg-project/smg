use std::time::Duration;

use super::*;
use crate::crds::HTTPRouteRule;

fn rule(yaml: &str) -> HTTPRouteRule {
    serde_yaml::from_str(yaml).unwrap()
}

#[test]
fn a_rule_without_matches_matches_every_path() {
    let matchers = compile_matches(None).unwrap();
    assert_eq!(matchers.len(), 1);
    assert!(matches!(&matchers[0].path, PathMatcher::Prefix(p) if p == "/"));
}

#[test]
fn path_prefixes_drop_their_trailing_slash() {
    let r = rule(
        "matches: [{path: {type: PathPrefix, value: /v1/}}, {path: {value: /}}, {path: {value: //}}]",
    );
    let matchers = compile_matches(r.matches.as_deref()).unwrap();
    assert!(matches!(&matchers[0].path, PathMatcher::Prefix(p) if p == "/v1"));
    assert!(matches!(&matchers[1].path, PathMatcher::Prefix(p) if p == "/"));
    assert!(matches!(&matchers[2].path, PathMatcher::Prefix(p) if p == "/"));
}

#[test]
fn regular_expressions_match_the_whole_value() {
    let r = rule("matches: [{path: {type: RegularExpression, value: '/v[0-9]+/.*'}}]");
    let matchers = compile_matches(r.matches.as_deref()).unwrap();
    let PathMatcher::Regex(regex) = &matchers[0].path else {
        panic!("regex expected")
    };
    assert!(regex.is_match("/v1/chat"));
    assert!(!regex.is_match("/api/v1/chat"));
}

#[test]
fn invalid_values_fail_closed() {
    for yaml in [
        "matches: [{path: {type: RegularExpression, value: '('}}]",
        // Valid only once wrapped in the anchoring group.
        "matches: [{path: {type: RegularExpression, value: '/a)|(/b'}}]",
        "matches: [{headers: [{type: RegularExpression, name: x, value: 'a)|(b'}]}]",
        "matches: [{path: {type: Exact, value: 'no-slash'}}]",
        "matches: [{path: {type: Glob, value: '/a'}}]",
        "matches: [{headers: [{name: 'bad header', value: x}]}]",
        "matches: [{method: 'GE T'}]",
    ] {
        assert!(
            compile_matches(rule(yaml).matches.as_deref()).is_err(),
            "{yaml}"
        );
    }
}

#[test]
fn only_the_first_of_equivalent_header_matches_counts() {
    let r = rule("matches: [{headers: [{name: X-Model, value: a}, {name: x-model, value: b}]}]");
    let matchers = compile_matches(r.matches.as_deref()).unwrap();
    assert_eq!(matchers[0].headers.len(), 1);
    assert!(matches!(&matchers[0].headers[0].1, ValueMatcher::Exact(v) if v == "a"));
}

#[test]
fn filters_compile_in_order() {
    let r = rule(
        "filters:
         - type: RequestHeaderModifier
           requestHeaderModifier: {set: [{name: x-a, value: '1'}], remove: [x-b]}
         - type: URLRewrite
           urlRewrite: {path: {type: ReplaceFullPath, replaceFullPath: /new}}",
    );
    let filters = compile_filters(r.filters.as_deref()).unwrap();
    assert!(matches!(&filters[0], RouteFilter::RequestHeaderModifier(m) if m.remove.len() == 1));
    assert!(matches!(
        &filters[1],
        RouteFilter::UrlRewrite(UrlRewrite { path: Some(PathModifier::ReplaceFullPath(p)), .. }) if p == "/new"
    ));
}

#[test]
fn redirect_defaults_to_302_and_refuses_odd_schemes() {
    let r = rule("filters: [{type: RequestRedirect, requestRedirect: {hostname: Example.com}}]");
    let filters = compile_filters(r.filters.as_deref()).unwrap();
    let RouteFilter::RequestRedirect(redirect) = &filters[0] else {
        panic!("redirect expected")
    };
    assert_eq!(redirect.status_code, 302);
    assert_eq!(redirect.hostname.as_deref(), Some("example.com"));

    let r = rule("filters: [{type: RequestRedirect, requestRedirect: {scheme: ftp}}]");
    assert!(compile_filters(r.filters.as_deref()).is_err());
    let r = rule("filters: [{type: RequestRedirect, requestRedirect: {statusCode: 304}}]");
    assert!(compile_filters(r.filters.as_deref()).is_err());

    // Path modifiers must begin with `/` (or be empty for ReplacePrefixMatch).
    for bad in [
        "filters: [{type: RequestRedirect, requestRedirect: {path: {type: ReplaceFullPath, replaceFullPath: '@evil.com'}}}]",
        "filters: [{type: RequestRedirect, requestRedirect: {path: {type: ReplaceFullPath, replaceFullPath: ''}}}]",
        "filters: [{type: URLRewrite, urlRewrite: {path: {type: ReplacePrefixMatch, replacePrefixMatch: '@evil.com'}}}]",
    ] {
        assert!(compile_filters(rule(bad).filters.as_deref()).is_err(), "{bad}");
    }
    let empty_prefix = rule(
        "filters: [{type: URLRewrite, urlRewrite: {path: {type: ReplacePrefixMatch, replacePrefixMatch: ''}}}]",
    );
    assert!(compile_filters(empty_prefix.filters.as_deref()).is_ok());
}

#[test]
fn unsupported_and_incompatible_filters_are_refused() {
    let mirror =
        rule("filters: [{type: RequestMirror, requestMirror: {backendRef: {name: m, port: 80}}}]");
    let err = compile_filters(mirror.filters.as_deref()).unwrap_err();
    assert_eq!(err.reason(), "UnsupportedValue");

    let both = rule(
        "filters:
         - {type: RequestRedirect, requestRedirect: {scheme: https}}
         - {type: URLRewrite, urlRewrite: {hostname: a}}",
    );
    let err = compile_filters(both.filters.as_deref()).unwrap_err();
    assert_eq!(err.reason(), "IncompatibleFilters");

    // Repeatable but unsupported filters report the unsupported kind, not
    // the repetition.
    let mirrors = rule(
        "filters:
         - {type: RequestMirror, requestMirror: {backendRef: {name: m, port: 80}}}
         - {type: RequestMirror, requestMirror: {backendRef: {name: n, port: 80}}}",
    );
    let err = compile_filters(mirrors.filters.as_deref()).unwrap_err();
    assert_eq!(err.reason(), "UnsupportedValue");

    let twice = rule(
        "filters:
         - {type: RequestHeaderModifier, requestHeaderModifier: {remove: [a]}}
         - {type: RequestHeaderModifier, requestHeaderModifier: {remove: [b]}}",
    );
    let err = compile_filters(twice.filters.as_deref()).unwrap_err();
    assert_eq!(err.reason(), "IncompatibleFilters");

    // A rule asking for a CORS policy or external authorization is refused,
    // never served without it.
    for yaml in [
        "filters: [{type: CORS, cors: {allowOrigins: ['https://app.example.com']}}]",
        "filters: [{type: ExternalAuth, externalAuth: {protocol: HTTP, backendRef: {name: auth}}}]",
    ] {
        let err = compile_filters(rule(yaml).filters.as_deref()).unwrap_err();
        assert_eq!(err.reason(), "UnsupportedValue", "{yaml}");
    }

    let missing = rule("filters: [{type: RequestHeaderModifier}]");
    assert!(compile_filters(missing.filters.as_deref()).is_err());

    let backend = rule("filters: [{type: URLRewrite, urlRewrite: {hostname: a}}]");
    assert!(compile_backend_filters(backend.filters.as_deref()).is_err());
}

#[test]
fn prefix_replacement_needs_prefix_matches() {
    let r = rule(
        "matches: [{path: {type: Exact, value: /a}}]\nfilters: [{type: URLRewrite, urlRewrite: {path: {type: ReplacePrefixMatch, replacePrefixMatch: /b}}}]",
    );
    let matchers = compile_matches(r.matches.as_deref()).unwrap();
    let filters = compile_filters(r.filters.as_deref()).unwrap();
    assert!(check_prefix_replacement(&matchers, &filters).is_err());
    let prefix = compile_matches(None).unwrap();
    assert!(check_prefix_replacement(&prefix, &filters).is_ok());
}

#[test]
fn durations_follow_gep_2257() {
    assert_eq!(parse_duration("10s").unwrap(), Duration::from_secs(10));
    assert_eq!(parse_duration("1h30m").unwrap(), Duration::from_secs(5400));
    assert_eq!(parse_duration("500ms").unwrap(), Duration::from_millis(500));
    assert_eq!(
        parse_duration("1m1s1ms").unwrap(),
        Duration::from_millis(61_001)
    );
    assert_eq!(parse_duration("0s").unwrap(), Duration::ZERO);
    for bad in [
        "",
        "10",
        "s",
        "1.5s",
        "123456s",
        "1h1h1h1h1h",
        "-1s",
        "10us",
    ] {
        assert!(parse_duration(bad).is_err(), "{bad}");
    }
    let r = rule("timeouts: {request: 30s, backendRequest: 10s}");
    let timeouts = compile_timeouts(r.timeouts.as_ref()).unwrap();
    assert_eq!(timeouts.request, Some(Duration::from_secs(30)));
    assert_eq!(timeouts.backend_request, Some(Duration::from_secs(10)));

    // GEP-2257: backendRequest must not exceed a non-zero request timeout.
    let bad = rule("timeouts: {request: 10s, backendRequest: 30s}");
    assert!(compile_timeouts(bad.timeouts.as_ref()).is_err());
    let equal = rule("timeouts: {request: 10s, backendRequest: 10s}");
    assert!(compile_timeouts(equal.timeouts.as_ref()).is_ok());
    let disabled_req = rule("timeouts: {request: 0s, backendRequest: 10s}");
    assert!(compile_timeouts(disabled_req.timeouts.as_ref()).is_ok());
}

#[test]
fn mirror_fraction_and_retry_validation() {
    assert_eq!(
        compile_mirror_fraction(None, None).unwrap(),
        MirrorFraction::ALL
    );
    assert_eq!(
        compile_mirror_fraction(Some(25), None).unwrap(),
        MirrorFraction {
            numerator: 25,
            denominator: 100,
        }
    );
    assert_eq!(
        compile_mirror_fraction(
            None,
            Some(Fraction {
                numerator: 3,
                denominator: Some(10),
            })
        )
        .unwrap(),
        MirrorFraction {
            numerator: 3,
            denominator: 10,
        }
    );
    assert_eq!(
        compile_mirror_fraction(
            None,
            Some(Fraction {
                numerator: 5,
                denominator: None,
            })
        )
        .unwrap(),
        MirrorFraction {
            numerator: 5,
            denominator: 100,
        }
    );
    for (p, f) in [
        (
            Some(10),
            Some(Fraction {
                numerator: 1,
                denominator: Some(10),
            }),
        ),
        (Some(-1), None),
        (Some(101), None),
        (
            None,
            Some(Fraction {
                numerator: 1,
                denominator: Some(0),
            }),
        ),
        (
            None,
            Some(Fraction {
                numerator: -1,
                denominator: Some(10),
            }),
        ),
        (
            None,
            Some(Fraction {
                numerator: 11,
                denominator: Some(10),
            }),
        ),
    ] {
        assert!(compile_mirror_fraction(p, f).is_err(), "{p:?} {f:?}");
    }

    let r = rule("retry: {codes: [502, 503, 504], backoff: 250ms, attempts: 3}");
    let retry = compile_retry(r.retry.as_ref()).unwrap().unwrap();
    assert_eq!(retry.codes, vec![502, 503, 504]);
    assert_eq!(retry.backoff, Some(Duration::from_millis(250)));
    assert_eq!(retry.attempts, Some(3));

    assert!(compile_retry(rule("retry: {codes: [99]}").retry.as_ref()).is_err());
    assert!(compile_retry(rule("retry: {codes: [600]}").retry.as_ref()).is_err());
    // GEP-1731 retries only 4xx/5xx: successes and redirects are refused.
    assert!(compile_retry(rule("retry: {codes: [200]}").retry.as_ref()).is_err());
    assert!(compile_retry(rule("retry: {codes: [302]}").retry.as_ref()).is_err());
    assert!(compile_retry(rule("retry: {codes: [399]}").retry.as_ref()).is_err());
    assert!(compile_retry(rule("retry: {codes: [70000]}").retry.as_ref()).is_err());
    // Upstream `attempts` is an unbounded int: decode it, then refuse
    // values that do not fit.
    assert!(compile_retry(rule("retry: {attempts: -1}").retry.as_ref()).is_err());
    assert!(compile_retry(rule("retry: {attempts: 4294967296}").retry.as_ref()).is_err());
    assert_eq!(
        compile_retry(
            rule("retry: {codes: [400, 599], attempts: 0}")
                .retry
                .as_ref()
        )
        .unwrap()
        .unwrap()
        .attempts,
        Some(0)
    );
    assert!(compile_retry(rule("retry: {backoff: bad}").retry.as_ref()).is_err());
}
