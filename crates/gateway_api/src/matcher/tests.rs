use std::{collections::HashMap, sync::Arc};

use http::{HeaderMap, HeaderValue, Method};
use k8s_openapi::{apimachinery::pkg::apis::meta::v1::Time, jiff::Timestamp};

use super::*;
use crate::{
    compiler::rule::{compile_filters, compile_matches},
    crds::HTTPRouteSpec,
};

struct TestRoute {
    name: &'static str,
    created: i64,
    spec: &'static str,
}

fn backend(name: &str) -> WeightedBackends {
    WeightedBackends::new(vec![WeightedBackend {
        weight: 1,
        target: Some(BackendTarget::Service {
            namespace: "default".to_owned(),
            name: name.to_owned(),
            port: 80,
            filters: Arc::from(Vec::new()),
        }),
    }])
}

fn entries(listener_host: Option<&str>, routes: &[TestRoute]) -> Vec<RouteEntry> {
    let mut out = Vec::new();
    for route in routes {
        let spec: HTTPRouteSpec = serde_yaml::from_str(route.spec).unwrap();
        let hosts = spec.hostnames.clone().unwrap_or_default();
        let Some(hostnames) = effective_hostnames(listener_host, &hosts) else {
            continue;
        };
        for (rule_index, r) in spec.rules.iter().flatten().enumerate() {
            let rule = Arc::new(CompiledRule {
                route: ObjectKey::new("default", route.name),
                route_created: Some(Time(Timestamp::from_second(route.created).unwrap())),
                rule_index,
                rule_name: r.name.clone(),
                filters: compile_filters(r.filters.as_deref()).unwrap(),
                backends: backend(&format!("{}-{rule_index}", route.name)),
                timeouts: RouteTimeouts::default(),
                retry: None,
            });
            for (match_index, matcher) in compile_matches(r.matches.as_deref())
                .unwrap()
                .into_iter()
                .enumerate()
            {
                out.push(RouteEntry {
                    rule: rule.clone(),
                    match_index,
                    matcher,
                    hostnames: hostnames.clone(),
                });
            }
        }
    }
    out
}

fn table(listener_host: Option<&str>, routes: &[TestRoute]) -> RouteTable {
    RouteTable::new(vec![CompiledListener::new(
        ObjectKey::new("default", "gw"),
        "http".to_owned(),
        80,
        ListenerProtocol::Http,
        listener_host.map(str::to_owned),
        None,
        entries(listener_host, routes),
    )])
}

fn route_to(
    table: &RouteTable,
    host: &str,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
) -> Option<String> {
    let (path, query) = target
        .split_once('?')
        .map_or((target, None), |(p, q)| (p, Some(q)));
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        map.append(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    let method = Method::from_bytes(method.as_bytes()).unwrap();
    let m = table.match_request(80, host, &method, path, query, &map)?;
    match m.rule.backends.select(0) {
        BackendSelection::Target(t) => Some(t.key().name),
        other => panic!("unexpected selection {other:?}"),
    }
}

#[test]
fn exact_beats_prefix_and_longest_prefix_wins() {
    let t = table(
        None,
        &[TestRoute {
            name: "r",
            created: 1,
            spec: "rules:
                   - matches: [{path: {value: /}}]
                   - matches: [{path: {value: /v1}}]
                   - matches: [{path: {type: Exact, value: /v1/models}}]
                   - matches: [{path: {value: /v1/chat}}]",
        }],
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1/models", &[]).as_deref(),
        Some("r-2")
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1/models/x", &[]).as_deref(),
        Some("r-1")
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1/chat/completions", &[]).as_deref(),
        Some("r-3")
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1/chatty", &[]).as_deref(),
        Some("r-1")
    );
    assert_eq!(route_to(&t, "a", "GET", "/v2", &[]).as_deref(), Some("r-0"));
}

#[test]
fn prefix_matches_whole_path_elements_and_trailing_slash() {
    let no_slash = table(
        None,
        &[TestRoute {
            name: "r",
            created: 1,
            spec: "rules: [{matches: [{path: {value: /abc}}]}]",
        }],
    );
    assert!(route_to(&no_slash, "a", "GET", "/abc", &[]).is_some());
    assert!(route_to(&no_slash, "a", "GET", "/abc/", &[]).is_some());
    assert!(route_to(&no_slash, "a", "GET", "/abc/def", &[]).is_some());
    assert!(route_to(&no_slash, "a", "GET", "/abcdef", &[]).is_none());

    // A trailing slash is ignored: `/v2/` matches `/v2`, `/v2/` and
    // `/v2/foo`, and ties with `/v2`, so the earlier rule wins.
    let with_slash = table(
        None,
        &[TestRoute {
            name: "r",
            created: 1,
            spec: "rules:
                   - matches: [{path: {value: /v2/}}]
                   - matches: [{path: {value: /v2}}]",
        }],
    );
    for path in ["/v2", "/v2/", "/v2/foo"] {
        assert_eq!(
            route_to(&with_slash, "a", "GET", path, &[]).as_deref(),
            Some("r-0"),
            "{path}"
        );
    }
    assert!(route_to(&with_slash, "a", "GET", "/v2foo", &[]).is_none());

    // A trailing slash does not lengthen the prefix: `/v2/` loses to the longer `/v2/chat`.
    let longer = table(
        None,
        &[TestRoute {
            name: "r",
            created: 1,
            spec: "rules:
                   - matches: [{path: {value: /v2/}}]
                   - matches: [{path: {value: /v2/chat}}]",
        }],
    );
    assert_eq!(
        route_to(&longer, "a", "GET", "/v2/chat", &[]).as_deref(),
        Some("r-1")
    );
}

#[test]
fn regex_ranks_below_prefix_and_breaks_ties_by_method_headers_query() {
    let t = table(
        None,
        &[TestRoute {
            name: "r",
            created: 1,
            spec: "rules:
                   - matches: [{path: {type: RegularExpression, value: '/v1/embeddings/[a-z0-9_-]+'}}]
                   - matches: [{path: {type: RegularExpression, value: '/v1/.*'}, method: POST}]
                   - matches: [{path: {value: /v1/chat}}]",
        }],
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1/chat", &[]).as_deref(),
        Some("r-2")
    );
    // Method beats regex even when the other regex pattern is longer.
    assert_eq!(
        route_to(&t, "a", "POST", "/v1/embeddings/text-1", &[]).as_deref(),
        Some("r-1")
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1/embeddings/text-1", &[]).as_deref(),
        Some("r-0")
    );
}

#[test]
fn method_then_headers_then_query_break_path_ties() {
    let t = table(
        None,
        &[TestRoute {
            name: "r",
            created: 1,
            spec: "rules:
                   - matches: [{path: {value: /v1}}]
                   - matches: [{path: {value: /v1}, queryParams: [{name: debug, value: 'true'}]}]
                   - matches: [{path: {value: /v1}, headers: [{name: x-model, value: llama}]}]
                   - matches: [{path: {value: /v1}, headers: [{name: x-model, value: llama}, {name: x-tier, value: gold}]}]
                   - matches: [{path: {value: /v1}, method: POST}]",
        }],
    );
    let both = [("x-model", "llama"), ("x-tier", "gold")];
    assert_eq!(
        route_to(&t, "a", "POST", "/v1", &both).as_deref(),
        Some("r-4")
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1", &both).as_deref(),
        Some("r-3")
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1?debug=true", &[("X-Model", "llama")]).as_deref(),
        Some("r-2")
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1?debug=%74rue", &[]).as_deref(),
        Some("r-1")
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1?debug=false", &[]).as_deref(),
        Some("r-0")
    );
}

#[test]
fn header_regex_and_repeated_headers() {
    let t = table(
        None,
        &[TestRoute {
            name: "r",
            created: 1,
            spec: "rules: [{matches: [{headers: [{type: RegularExpression, name: x-tenant, value: 'team-[a-z]+'}]}]}]",
        }],
    );
    assert!(route_to(&t, "a", "GET", "/", &[("x-tenant", "team-ml")]).is_some());
    assert!(route_to(&t, "a", "GET", "/", &[("x-tenant", "team-ml-2")]).is_none());
    assert!(route_to(
        &t,
        "a",
        "GET",
        "/",
        &[("x-tenant", "other"), ("x-tenant", "team-ml")]
    )
    .is_some());
}

#[test]
fn older_route_wins_a_full_tie_then_namespace_and_name() {
    let spec = "rules: [{matches: [{path: {value: /v1}}]}]";
    let t = table(
        None,
        &[
            TestRoute {
                name: "newer",
                created: 20,
                spec,
            },
            TestRoute {
                name: "older",
                created: 10,
                spec,
            },
            TestRoute {
                name: "b-same",
                created: 30,
                spec: "rules: [{matches: [{path: {value: /v2}}]}]",
            },
            TestRoute {
                name: "a-same",
                created: 30,
                spec: "rules: [{matches: [{path: {value: /v2}}]}]",
            },
        ],
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v1", &[]).as_deref(),
        Some("older-0")
    );
    assert_eq!(
        route_to(&t, "a", "GET", "/v2", &[]).as_deref(),
        Some("a-same-0")
    );
}

#[test]
fn route_order_is_alphabetical_by_namespace_slash_name() {
    let rule = |namespace: &str| {
        Arc::new(CompiledRule {
            route: ObjectKey::new(namespace, "r"),
            route_created: Some(Time(Timestamp::from_second(1).unwrap())),
            rule_index: 0,
            rule_name: None,
            filters: Vec::new(),
            backends: backend(namespace),
            timeouts: RouteTimeouts::default(),
            retry: None,
        })
    };
    let entry = |namespace: &str| RouteEntry {
        rule: rule(namespace),
        match_index: 0,
        matcher: compile_matches(None).unwrap().remove(0),
        hostnames: Vec::new(),
    };
    // `-` sorts before `/`, so `team-b/r` comes before `team/r`.
    let t = RouteTable::new(vec![CompiledListener::new(
        ObjectKey::new("default", "gw"),
        "http".to_owned(),
        80,
        ListenerProtocol::Http,
        None,
        None,
        vec![entry("team"), entry("team-b")],
    )]);
    assert_eq!(
        route_to(&t, "a", "GET", "/", &[]).as_deref(),
        Some("team-b")
    );
}

#[test]
fn route_hostname_specificity_beats_path_on_an_exact_listener() {
    let t = table(
        Some("api.example.com"),
        &[
            TestRoute {
                name: "any",
                created: 1,
                spec: "rules: [{matches: [{path: {value: /v1/chat}}]}]",
            },
            TestRoute {
                name: "wild",
                created: 2,
                spec: "hostnames: ['*.example.com']\nrules: [{matches: [{path: {value: /v1}}]}]",
            },
            TestRoute {
                name: "exact",
                created: 3,
                spec: "hostnames: [api.example.com]\nrules: [{}]",
            },
        ],
    );
    assert_eq!(
        route_to(&t, "api.example.com", "GET", "/v1/chat", &[]).as_deref(),
        Some("exact-0")
    );

    let t = table(
        Some("api.example.com"),
        &[
            TestRoute {
                name: "any",
                created: 1,
                spec: "rules: [{matches: [{path: {value: /v1/chat}}]}]",
            },
            TestRoute {
                name: "wild",
                created: 2,
                spec: "hostnames: ['*.example.com']\nrules: [{}]",
            },
        ],
    );
    assert_eq!(
        route_to(&t, "api.example.com", "GET", "/v1/chat", &[]).as_deref(),
        Some("wild-0")
    );
}

#[test]
fn exact_hostname_beats_wildcard_beats_catch_all() {
    let t = table(
        None,
        &[
            TestRoute {
                name: "any",
                created: 1,
                spec: "rules: [{matches: [{path: {type: Exact, value: /x}}]}]",
            },
            TestRoute {
                name: "wild",
                created: 2,
                spec: "hostnames: ['*.example.com']\nrules: [{}]",
            },
            TestRoute {
                name: "deeper",
                created: 3,
                spec: "hostnames: ['*.ml.example.com']\nrules: [{}]",
            },
            TestRoute {
                name: "exact",
                created: 4,
                spec: "hostnames: [llm.example.com]\nrules: [{matches: [{path: {value: /v1}}]}]",
            },
        ],
    );
    assert_eq!(
        route_to(&t, "LLM.example.com:8080", "GET", "/v1/x", &[]).as_deref(),
        Some("exact-0")
    );
    assert_eq!(
        route_to(&t, "llm.example.com", "GET", "/v2", &[]).as_deref(),
        Some("wild-0")
    );
    assert_eq!(
        route_to(&t, "a.ml.example.com", "GET", "/", &[]).as_deref(),
        Some("deeper-0")
    );
    assert_eq!(
        route_to(&t, "a.b.example.com", "GET", "/", &[]).as_deref(),
        Some("wild-0")
    );
    assert_eq!(
        route_to(&t, "example.com", "GET", "/x", &[]).as_deref(),
        Some("any-0")
    );
    assert_eq!(route_to(&t, "example.com", "GET", "/y", &[]), None);
}

#[test]
fn route_hostnames_intersect_the_listener_hostname() {
    let t = table(
        Some("*.example.com"),
        &[
            TestRoute {
                name: "inherit",
                created: 1,
                spec: "rules: [{matches: [{path: {value: /a}}]}]",
            },
            TestRoute {
                name: "narrow",
                created: 2,
                spec: "hostnames: [foo.example.com]\nrules: [{}]",
            },
            TestRoute {
                name: "elsewhere",
                created: 3,
                spec: "hostnames: [foo.other.com]\nrules: [{}]",
            },
        ],
    );
    assert_eq!(
        route_to(&t, "foo.example.com", "GET", "/b", &[]).as_deref(),
        Some("narrow-0")
    );
    assert_eq!(
        route_to(&t, "bar.example.com", "GET", "/a", &[]).as_deref(),
        Some("inherit-0")
    );
    assert_eq!(route_to(&t, "bar.example.com", "GET", "/b", &[]), None);
    assert_eq!(route_to(&t, "foo.other.com", "GET", "/", &[]), None);
}

#[test]
fn hostname_intersection() {
    use hostname::{effective_hostnames, intersect};
    assert_eq!(
        intersect("*.example.com", "foo.example.com").as_deref(),
        Some("foo.example.com")
    );
    assert_eq!(
        intersect("foo.example.com", "*.example.com").as_deref(),
        Some("foo.example.com")
    );
    assert_eq!(
        intersect("*.example.com", "*.ml.example.com").as_deref(),
        Some("*.ml.example.com")
    );
    assert_eq!(intersect("*.example.com", "example.com"), None);
    assert_eq!(intersect("*.example.com", "*"), None);
    assert_eq!(intersect("*.example.com", "*example.com"), None);
    assert_eq!(intersect("*.example.com", "*."), None);
    assert!(!hostname::matches("*", "foo.example.com"));
    assert!(!hostname::matches("*example.com", "fooexample.com"));
    assert_eq!(intersect("a.com", "b.com"), None);
    assert_eq!(effective_hostnames(None, &[]), Some(vec![]));
    assert_eq!(effective_hostnames(Some("a.com"), &[]), Some(vec![]));
    assert_eq!(
        effective_hostnames(
            Some("API.example.com"),
            &["*.Example.com".to_owned(), "other.com".to_owned()]
        ),
        Some(vec!["*.example.com".to_owned()])
    );
    assert_eq!(
        effective_hostnames(Some("*.ml.example.com"), &["*.example.com".to_owned()]),
        Some(vec!["*.example.com".to_owned()])
    );
    assert_eq!(
        effective_hostnames(Some("a.com"), &["b.com".to_owned()]),
        None
    );
}

#[test]
fn host_normalization() {
    use hostname::normalize_host;
    assert_eq!(normalize_host("Example.COM:443"), "example.com");
    assert_eq!(normalize_host("example.com."), "example.com");
    assert_eq!(normalize_host("[2001:db8::1]:8080"), "2001:db8::1");
    assert_eq!(normalize_host("2001:db8::1"), "2001:db8::1");
}

#[test]
fn the_most_specific_listener_on_a_port_takes_the_request() {
    let routes = [TestRoute {
        name: "r",
        created: 1,
        spec: "rules: [{}]",
    }];
    let listener = |name: &str, host: Option<&str>| {
        CompiledListener::new(
            ObjectKey::new("default", "gw"),
            name.to_owned(),
            80,
            ListenerProtocol::Http,
            host.map(str::to_owned),
            None,
            entries(host, &routes),
        )
    };
    let t = RouteTable::new(vec![
        listener("any", None),
        listener("wild", Some("*.example.com")),
        listener("exact", Some("a.example.com")),
    ]);
    assert_eq!(t.listener_for(80, "a.example.com").unwrap().name, "exact");
    assert_eq!(t.listener_for(80, "b.example.com").unwrap().name, "wild");
    assert_eq!(t.listener_for(80, "other.com").unwrap().name, "any");
    assert!(t.listener_for(81, "other.com").is_none());
    let m = t
        .match_request(
            80,
            "b.example.com",
            &Method::GET,
            "/",
            None,
            &HeaderMap::new(),
        )
        .unwrap();
    assert_eq!(m.listener.name, "wild");
}

fn service(name: &str) -> BackendTarget {
    BackendTarget::Service {
        namespace: "ns".to_owned(),
        name: name.to_owned(),
        port: 80,
        filters: Arc::from(Vec::new()),
    }
}

#[test]
fn weighted_selection_is_deterministic_and_proportional() {
    let backends = WeightedBackends::new(vec![
        WeightedBackend {
            weight: 90,
            target: Some(service("stable")),
        },
        WeightedBackend {
            weight: 0,
            target: Some(service("off")),
        },
        WeightedBackend {
            weight: 10,
            target: Some(service("canary")),
        },
    ]);
    assert_eq!(backends.total_weight(), 100);
    let mut counts = HashMap::new();
    for roll in 0..1000u64 {
        let BackendSelection::Target(t) = backends.select(roll) else {
            panic!("target expected")
        };
        *counts.entry(t.key().name).or_insert(0) += 1;
    }
    assert_eq!(counts["stable"], 900);
    assert_eq!(counts["canary"], 100);
    assert!(!counts.contains_key("off"));
    assert_eq!(backends.select(95), backends.select(195));
}

#[test]
fn invalid_backends_keep_their_share_as_errors() {
    let backends = WeightedBackends::new(vec![
        WeightedBackend {
            weight: 1,
            target: Some(service("ok")),
        },
        WeightedBackend {
            weight: 1,
            target: None,
        },
    ]);
    assert!(matches!(backends.select(0), BackendSelection::Target(_)));
    assert_eq!(backends.select(1), BackendSelection::Invalid);
    assert_eq!(
        WeightedBackends::new(Vec::new()).select(7),
        BackendSelection::NoBackend
    );
    let zero = WeightedBackends::new(vec![WeightedBackend {
        weight: 0,
        target: Some(service("ok")),
    }]);
    assert_eq!(zero.select(0), BackendSelection::NoBackend);
}

#[test]
fn path_modifiers() {
    let prefix = PathModifier::ReplacePrefixMatch("/v2".to_owned());
    assert_eq!(prefix.apply("/v1/chat", Some("/v1")), "/v2/chat");
    assert_eq!(prefix.apply("/v1", Some("/v1")), "/v2");
    assert_eq!(prefix.apply("/v1/", Some("/v1")), "/v2/");
    assert_eq!(prefix.apply("/v1/chat", Some("/v1/")), "/v2/chat");
    assert_eq!(prefix.apply("/v1/", Some("/v1/")), "/v2");
    assert_eq!(prefix.apply("/chat", Some("/")), "/v2/chat");
    assert_eq!(prefix.apply("/", Some("/")), "/v2");

    let trailing = PathModifier::ReplacePrefixMatch("/v2/".to_owned());
    assert_eq!(trailing.apply("/v1", Some("/v1")), "/v2/");
    assert_eq!(trailing.apply("/v1/", Some("/v1")), "/v2/");
    assert_eq!(trailing.apply("/v1/chat", Some("/v1")), "/v2/chat");

    let root = PathModifier::ReplacePrefixMatch("/".to_owned());
    assert_eq!(root.apply("/v1/chat", Some("/v1")), "/chat");
    assert_eq!(root.apply("/v1", Some("/v1")), "/");
    assert_eq!(root.apply("/v1/", Some("/v1")), "/");
    assert_eq!(root.apply("/v1/chat", Some("/v1/")), "/chat");

    let empty = PathModifier::ReplacePrefixMatch(String::new());
    assert_eq!(empty.apply("/v1/chat", Some("/v1")), "/chat");
    assert_eq!(empty.apply("/v1", Some("/v1")), "/");

    let full = PathModifier::ReplaceFullPath("/new".to_owned());
    assert_eq!(full.apply("/old/x", None), "/new");
}

#[test]
fn redirect_location() {
    let redirect = RequestRedirect {
        scheme: Some("https".to_owned()),
        hostname: None,
        path: None,
        port: None,
        status_code: 301,
    };
    assert_eq!(
        redirect.location("http", "a.com", 8080, "/x", Some("q=1"), None),
        "https://a.com/x?q=1"
    );
    let same_scheme = RequestRedirect {
        scheme: None,
        ..redirect.clone()
    };
    assert_eq!(
        same_scheme.location("http", "a.com", 8080, "/x", None, None),
        "http://a.com:8080/x"
    );
    let port = RequestRedirect {
        port: Some(8443),
        ..redirect.clone()
    };
    assert_eq!(
        port.location("http", "a.com", 80, "/x", None, None),
        "https://a.com:8443/x"
    );
    assert_eq!(
        redirect.location("http", "2001:db8::1", 8080, "/x", None, None),
        "https://[2001:db8::1]/x"
    );
    assert_eq!(
        port.location("http", "2001:db8::1", 80, "/x", None, None),
        "https://[2001:db8::1]:8443/x"
    );
}

#[test]
fn header_modifier_applies_set_add_remove() {
    let modifier = HeaderModifier {
        set: vec![(
            HeaderName::from_static("x-a"),
            HeaderValue::from_static("1"),
        )],
        add: vec![(
            HeaderName::from_static("x-b"),
            HeaderValue::from_static("2"),
        )],
        remove: vec![HeaderName::from_static("x-c")],
    };
    let mut headers = HeaderMap::new();
    headers.insert("x-a", HeaderValue::from_static("old"));
    headers.insert("x-b", HeaderValue::from_static("1"));
    headers.insert("x-c", HeaderValue::from_static("gone"));
    modifier.apply(&mut headers);
    assert_eq!(headers["x-a"], "1");
    assert_eq!(headers.get_all("x-b").iter().count(), 2);
    assert!(!headers.contains_key("x-c"));
}

#[test]
fn matched_prefix_is_reported() {
    let t = table(
        None,
        &[TestRoute {
            name: "r",
            created: 1,
            spec: "rules: [{matches: [{path: {value: /v1/}}]}]",
        }],
    );
    let m = t
        .match_request(80, "a", &Method::GET, "/v1/chat", None, &HeaderMap::new())
        .unwrap();
    // Without the trailing `/` the Gateway API ignores, so a prefix
    // replacement keeps the `/` between it and the rest of the path.
    assert_eq!(m.matched_prefix(), Some("/v1"));
    assert_eq!(m.rule.route, ObjectKey::new("default", "r"));
    let rewrite = PathModifier::ReplacePrefixMatch("/v2".to_owned());
    assert_eq!(rewrite.apply("/v1/chat", m.matched_prefix()), "/v2/chat");
    let m = t
        .match_request(80, "a", &Method::GET, "/v1", None, &HeaderMap::new())
        .unwrap();
    assert_eq!(rewrite.apply("/v1", m.matched_prefix()), "/v2");
}

#[test]
fn query_percent_decoding_needs_two_hex_digits() {
    let parsed: Vec<(String, String)> = parse_query("a=%74rue&b=%+a&c=%+0&d=%4&e=%zz")
        .into_iter()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    assert_eq!(
        parsed,
        vec![
            ("a".to_owned(), "true".to_owned()),
            ("b".to_owned(), "%+a".to_owned()),
            ("c".to_owned(), "%+0".to_owned()),
            ("d".to_owned(), "%4".to_owned()),
            ("e".to_owned(), "%zz".to_owned()),
        ]
    );
}

#[test]
fn exact_path_bucket_falls_through_to_prefix_when_method_mismatches() {
    let t = table(
        None,
        &[
            TestRoute {
                name: "exact-post",
                created: 1,
                spec: "rules: [{matches: [{path: {type: Exact, value: /v1/chat}, method: POST}]}]",
            },
            TestRoute {
                name: "prefix-any",
                created: 2,
                spec: "rules: [{matches: [{path: {type: PathPrefix, value: /v1}}]}]",
            },
        ],
    );
    let post = t
        .match_request(
            80,
            "api.example.com",
            &Method::POST,
            "/v1/chat",
            None,
            &HeaderMap::new(),
        )
        .unwrap();
    assert_eq!(post.rule.route.name, "exact-post");

    let get = t
        .match_request(
            80,
            "api.example.com",
            &Method::GET,
            "/v1/chat",
            None,
            &HeaderMap::new(),
        )
        .unwrap();
    assert_eq!(get.rule.route.name, "prefix-any");
}

#[test]
fn mirror_fraction_sampling_is_deterministic() {
    assert!(MirrorFraction::ALL.should_mirror(0));
    let zero = MirrorFraction {
        numerator: 0,
        denominator: 100,
    };
    assert!(!zero.should_mirror(0));
    let quarter = MirrorFraction {
        numerator: 1,
        denominator: 4,
    };
    let hits = (0..100u64).filter(|&r| quarter.should_mirror(r)).count();
    assert_eq!(hits, 25);
}

#[test]
fn percent_decode_preserves_utf8_parity_and_reuses_buffer_for_valid_utf8() {
    assert!(matches!(percent_decode(""), Cow::Borrowed("")));
    assert!(matches!(
        percent_decode("plain-value"),
        Cow::Borrowed("plain-value")
    ));

    for (encoded, expected) in [
        ("%20", " "),
        ("hello%20world%2Fpath", "hello world/path"),
        ("check=%E2%9C%93&rocket=%f0%9f%9a%80", "check=✓&rocket=🚀"),
        ("prefix%74rue", "prefixtrue"),
        ("%+a&%zz&%4&%", "%+a&%zz&%4&%"),
    ] {
        let decoded = percent_decode(encoded);
        assert_eq!(decoded.as_ref(), expected, "input={encoded:?}");
        match decoded {
            Cow::Owned(s) => assert_eq!(
                s.capacity(),
                encoded.len(),
                "valid UTF-8 decode should reuse the initial Vec buffer without a second copy: {encoded:?}"
            ),
            Cow::Borrowed(_) => panic!("expected Cow::Owned for percent-containing {encoded:?}"),
        }
    }

    for (encoded, expected) in [
        ("%FF", "\u{FFFD}"),
        ("%E2%9C", "\u{FFFD}"),
        ("ok%FF%E2%9C%93", "ok\u{FFFD}✓"),
        ("a%C0%AFb", "a\u{FFFD}\u{FFFD}b"),
        ("%ED%A0%80", "\u{FFFD}\u{FFFD}\u{FFFD}"),
    ] {
        assert_eq!(
            percent_decode(encoded).as_ref(),
            expected,
            "invalid UTF-8 input={encoded:?}"
        );
    }
}
