use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use axum::http::{Request, StatusCode, Uri};
use openai_protocol::worker::WorkerSpec;
use smg_worker::{
    identity::basic::{RuntimeType, Worker, WorkerType},
    test_support::no_health_check,
};

use super::*;
use crate::{
    config::types::TenantApiKeyEntry, middleware::test_support::json_of,
    routers::grpc::backend_client::BasicWorkerBuilder, server::http_client,
};

/// An inventory with no model in it answers the gateway's JSON error
/// envelope with a typed code, as every other refusal does, in the
/// caller's shape: the OpenAI envelope, or the Messages envelope with its
/// `request_id` for a Messages client.
#[tokio::test]
async fn an_empty_inventory_answers_the_error_envelope_in_the_callers_shape() {
    let registry = WorkerRegistry::new();

    let response = registry_models_response(
        &registry,
        ModelShape::OpenAi,
        &Default::default(),
        "req_1".to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], "no_models_available", "{body}");
    assert_eq!(body["error"]["message"], "No models available", "{body}");
    assert!(body["error"]["type"].is_string(), "{body}");

    let response = registry_models_response(
        &registry,
        ModelShape::Anthropic,
        &Default::default(),
        "req_2".to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = json_of(response).await;
    assert_eq!(body["type"], "error", "{body}");
    assert_eq!(body["error"]["message"], "No models available", "{body}");
    assert_eq!(body["request_id"], "req_2", "{body}");
}

/// A tenant-scoped credential must never reach the upstream fan-out:
/// that would forward the gateway's own secret to an external provider
/// as if it were the caller's BYOK token. Verified against a real mock
/// upstream that counts hits, since a stubbed HTTP client can't
/// distinguish "short-circuited" from "fell through and failed" by
/// response alone: both end up returning registry models on failure.
#[tokio::test]
#[expect(clippy::disallowed_methods, reason = "test infrastructure")]
async fn a_gateway_credential_never_fans_out_upstream() {
    let hit_count = Arc::new(AtomicUsize::new(0));
    let hit_count_clone = hit_count.clone();
    let mock_app = axum::Router::new().route(
        "/v1/models",
        axum::routing::get(move || {
            let hit_count = hit_count_clone.clone();
            async move {
                hit_count.fetch_add(1, Ordering::SeqCst);
                Json(serde_json::json!({"object": "list", "data": []}))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, mock_app).await;
    });

    let registry = WorkerRegistry::new();
    let external_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr}"))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .health_config(no_health_check())
            .build(),
    );
    registry.register(external_worker);
    // A non-external worker so the short-circuit path has something to
    // return besides 503.
    let internal_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://internal.invalid:8000")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("internal-model")])
            .health_config(no_health_check())
            .build(),
    );
    registry.register(internal_worker);

    let client = http_client();
    let gateway_auth = AuthConfig::with_tenant_keys(
        Some("shared-secret".to_string()),
        &[TenantApiKeyEntry {
            tenant_id: "team-red".to_string(),
            key: "team-red-secret".to_string(),
        }],
    );

    let req = Request::builder()
        .header(header::AUTHORIZATION, "Bearer team-red-secret")
        .body(())
        .unwrap();
    let response = list_models_with(
        &registry,
        &client,
        &gateway_auth,
        req.headers(),
        None,
        "req_test".to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        hit_count.load(Ordering::SeqCst),
        0,
        "a tenant-scoped key must never trigger upstream BYOK fan-out"
    );

    // Control: a genuinely unrecognized token still fans out, which
    // confirms the short-circuit is keyed on the gateway's own
    // credentials rather than disabled entirely.
    let req = Request::builder()
        .header(header::AUTHORIZATION, "Bearer not-a-gateway-key")
        .body(())
        .unwrap();
    let _ = list_models_with(
        &registry,
        &client,
        &gateway_auth,
        req.headers(),
        None,
        "req_test".to_string(),
    )
    .await;
    assert_eq!(
        hit_count.load(Ordering::SeqCst),
        1,
        "an unrecognized token should still fan out to upstream providers"
    );
}

/// A stub provider at a loopback address: it records the credential
/// headers of every request it gets and answers a one-model catalogue
/// named after `label`.
#[expect(clippy::disallowed_methods, reason = "test infrastructure")]
async fn recording_provider(label: &'static str) -> (String, Arc<Mutex<Vec<String>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_by_app = seen.clone();
    let app = axum::Router::new().route(
        "/v1/models",
        axum::routing::get(move |headers: HeaderMap| {
            let seen = seen_by_app.clone();
            async move {
                let credentials: Vec<String> = ["authorization", "x-api-key"]
                    .iter()
                    .filter_map(|name| {
                        headers
                            .get(*name)
                            .and_then(|value| value.to_str().ok())
                            .map(|value| format!("{name}={value}"))
                    })
                    .collect();
                seen.lock().unwrap().push(credentials.join(" "));
                Json(serde_json::json!({
                    "object": "list",
                    "data": [{"id": format!("{label}-model"), "object": "model"}]
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), seen)
}

/// An external worker built from the spec a registration would carry.
fn external_worker(spec: Value) -> Arc<dyn Worker> {
    let spec: WorkerSpec = serde_json::from_value(spec).unwrap();
    Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .health_config(no_health_check())
            .build(),
    )
}

/// A caller's own credential reaches the providers of the API family the
/// caller speaks and no other: an OpenAI-style bearer goes to the
/// OpenAI-compatible upstreams, a Messages-style key to the Anthropic
/// ones, so a key for one provider is never presented to another family's
/// provider by the listing, and each caller is listed its own family's
/// catalogue.
#[tokio::test]
async fn a_callers_credential_reaches_the_providers_of_its_api_family_alone() {
    let (unnamed_url, seen_by_unnamed) = recording_provider("open").await;
    let (anthropic_url, seen_by_anthropic) = recording_provider("claude").await;
    let registry = WorkerRegistry::new();
    // An address naming no provider: the OpenAI-compatible router's
    // fallback, as an OpenAI-compatible endpoint registers.
    registry.register(external_worker(serde_json::json!({
        "url": unnamed_url,
        "runtime_type": "external",
    })));
    registry.register(external_worker(serde_json::json!({
        "url": anthropic_url,
        "runtime_type": "external",
        "provider": "anthropic",
    })));
    let client = http_client();
    let gateway_auth = AuthConfig::with_tenant_keys(None, &[]);

    let mut openai_style = HeaderMap::new();
    openai_style.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer key-for-one-provider"),
    );
    let listed = json_of(
        list_models_with(
            &registry,
            &client,
            &gateway_auth,
            &openai_style,
            None,
            rid(),
        )
        .await,
    )
    .await;
    assert_eq!(listed_ids(&listed), ["open-model"], "{listed}");
    assert_eq!(
        *seen_by_unnamed.lock().unwrap(),
        ["authorization=Bearer key-for-one-provider"],
        "the OpenAI-compatible upstream is asked with the caller's credential"
    );
    assert!(
        seen_by_anthropic.lock().unwrap().is_empty(),
        "an OpenAI-style credential reached the Anthropic upstream: {:?}",
        seen_by_anthropic.lock().unwrap()
    );

    let mut messages_style = HeaderMap::new();
    messages_style.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    messages_style.insert(
        "x-api-key",
        HeaderValue::from_static("key-for-one-provider"),
    );
    let listed = json_of(
        list_models_with(
            &registry,
            &client,
            &gateway_auth,
            &messages_style,
            None,
            rid(),
        )
        .await,
    )
    .await;
    assert_eq!(listed_ids(&listed), ["claude-model"], "{listed}");
    assert_eq!(
        *seen_by_anthropic.lock().unwrap(),
        ["authorization=Bearer key-for-one-provider"],
        "the Anthropic upstream is asked with the caller's credential"
    );
    assert_eq!(
        seen_by_unnamed.lock().unwrap().len(),
        1,
        "a Messages-style credential reached the OpenAI-compatible upstream: {:?}",
        seen_by_unnamed.lock().unwrap()
    );
}

/// The list is in id order, not the registry's: the registry's map
/// iterates in no fixed order, so a cursor would name another position
/// on another replica or after a worker came or went. Two registries
/// holding one inventory in different insertion orders serve the same
/// pages, the first page is the first id, and the OpenAI-shaped list
/// reads the same order.
#[tokio::test]
async fn the_list_is_in_id_order_whatever_the_registrys() {
    let inventory = || {
        let mut aliased = ModelCard::new("m-b");
        aliased.aliases = vec!["alias-z".to_owned(), "alias-a".to_owned()];
        vec![ModelCard::new("m-c"), aliased, ModelCard::new("m-a")]
    };
    let one = WorkerRegistry::new();
    for (index, card) in inventory().into_iter().enumerate() {
        register_worker(
            &one,
            &format!("http://one-{index}.invalid:8000"),
            vec![card],
        );
    }
    let other = WorkerRegistry::new();
    for (index, card) in inventory().into_iter().rev().enumerate() {
        register_worker(
            &other,
            &format!("http://other-{index}.invalid:8000"),
            vec![card],
        );
    }
    async fn list(registry: &WorkerRegistry, headers: &HeaderMap, query: Option<&str>) -> Response {
        let client = http_client();
        let gateway_auth = AuthConfig::with_tenant_keys(None, &[]);
        list_models_with(registry, &client, &gateway_auth, headers, query, rid()).await
    }
    let mut headers = HeaderMap::new();
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));

    for query in [
        None,
        Some("limit=1"),
        Some("limit=2&after_id=m-b"),
        Some("before_id=alias-z"),
    ] {
        let listed = json_of(list(&one, &headers, query).await).await;
        let same = json_of(list(&other, &headers, query).await).await;
        assert_eq!(listed, same, "{query:?}");
    }
    let all = json_of(list(&one, &headers, None).await).await;
    assert_eq!(
        listed_ids(&all),
        ["m-a", "m-b", "m-c", "alias-a", "alias-z"],
        "{all}"
    );
    let first = json_of(list(&other, &headers, Some("limit=1")).await).await;
    assert_eq!(listed_ids(&first), ["m-a"], "{first}");
    assert_eq!(first["has_more"], true, "{first}");
    let openai = json_of(list(&other, &HeaderMap::new(), None).await).await;
    assert_eq!(
        listed_ids(&openai),
        ["m-a", "m-b", "m-c", "alias-a", "alias-z"],
        "{openai}"
    );
}

/// A stub Anthropic upstream at a loopback address: it records the query
/// of every request and answers one page in the Messages shape, an
/// entry the upstream marks `deprecated` with `has_more` for the rest.
#[expect(clippy::disallowed_methods, reason = "test infrastructure")]
async fn paging_provider() -> (String, Arc<Mutex<Vec<String>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_by_app = seen.clone();
    let app = axum::Router::new().route(
        "/v1/models",
        axum::routing::get(move |uri: Uri| {
            let seen = seen_by_app.clone();
            async move {
                seen.lock()
                    .unwrap()
                    .push(uri.query().unwrap_or("").to_owned());
                Json(serde_json::json!({
                    "data": [{
                        "type": "model", "id": "claude-old", "display_name": "Claude Old",
                        "created_at": "2024-01-01T00:00:00Z", "lifecycle": "deprecated",
                        "deprecated_at": "2025-06-01T00:00:00Z", "retires_at": "2026-06-01T00:00:00Z",
                        "max_tokens": 8192, "max_input_tokens": 200000
                    }],
                    "has_more": true, "first_id": "claude-old", "last_id": "claude-old"
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), seen)
}

/// A Messages client's own credential is answered with the page its
/// upstream serves for the client's query, as the upstream served it:
/// the upstream is asked for the query's parameters (and nothing the
/// contract does not name), and its entry's `lifecycle`, token limits
/// and dates and its page markers reach the client unchanged, where the
/// gateway's own inventory would call every model `active` and page the
/// upstream's first page as if it were the whole.
#[tokio::test]
async fn a_messages_clients_upstream_page_is_relayed_as_served() {
    let (upstream, seen) = paging_provider().await;
    let registry = WorkerRegistry::new();
    registry.register(external_worker(serde_json::json!({
        "url": upstream,
        "runtime_type": "external",
        "provider": "anthropic",
    })));
    let client = http_client();
    let gateway_auth = AuthConfig::with_tenant_keys(None, &[]);
    let mut headers = HeaderMap::new();
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    headers.insert("x-api-key", HeaderValue::from_static("the-callers-own-key"));

    let response = list_models_with(
        &registry,
        &client,
        &gateway_auth,
        &headers,
        Some("limit=1&after_id=claude-new&foo=bar"),
        rid(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let page = json_of(response).await;
    assert_eq!(
        *seen.lock().unwrap(),
        ["limit=1&after_id=claude-new"],
        "the upstream is asked for the client's page, the contract's parameters alone"
    );
    assert_eq!(listed_ids(&page), ["claude-old"], "{page}");
    assert_eq!(page["data"][0]["lifecycle"], "deprecated", "{page}");
    assert_eq!(
        page["data"][0]["deprecated_at"], "2025-06-01T00:00:00Z",
        "{page}"
    );
    assert_eq!(page["data"][0]["max_tokens"], 8192, "{page}");
    assert_eq!(page["data"][0]["max_input_tokens"], 200000, "{page}");
    assert_eq!(page["has_more"], true, "{page}");
    assert_eq!(page["last_id"], "claude-old", "{page}");

    let response = list_models_with(&registry, &client, &gateway_auth, &headers, None, rid()).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        seen.lock().unwrap().last().map(String::as_str),
        Some(""),
        "a query naming nothing asks the upstream for its defaults"
    );
}

/// What an upstream's body is taken for: a Messages-shaped page is the
/// page (an empty one only when the query narrows the list), a
/// Messages-shaped body whose entries the contract cannot read is an
/// upstream failure (never the whole inventory paged a second time),
/// and for an OpenAI client any body is its ids.
#[test]
fn an_upstream_body_is_a_page_the_ids_or_a_failure() {
    let query = |q: &str| messages::ListModelsQuery::parse(Some(q)).expect("a query");
    let page = serde_json::json!({
        "data": [{"type": "model", "id": "m", "display_name": "M", "created_at": "2024-01-01T00:00:00Z", "lifecycle": "active"}],
        "has_more": true, "first_id": "m", "last_id": "m"
    });
    let slim = serde_json::json!({"data": [{"id": "m"}], "has_more": false, "first_id": "m", "last_id": "m"});
    let empty =
        serde_json::json!({"data": [], "has_more": false, "first_id": null, "last_id": null});
    let whole = serde_json::json!({"object": "list", "data": [{"id": "m", "object": "model"}]});

    assert!(
        matches!(upstream_models(&page, None, Some(&query(""))), Some(UpstreamModels::Page(list)) if list.has_more)
    );
    assert!(
        matches!(upstream_models(&page, None, None), Some(UpstreamModels::Cards(cards)) if cards.len() == 1)
    );
    assert!(upstream_models(&slim, None, Some(&query("after_id=x"))).is_none());
    assert!(
        matches!(upstream_models(&slim, None, None), Some(UpstreamModels::Cards(cards)) if cards[0].id == "m")
    );
    assert!(upstream_models(&empty, None, Some(&query(""))).is_none());
    assert!(upstream_models(&empty, None, Some(&query("limit=5"))).is_none());
    assert!(
        matches!(upstream_models(&empty, None, Some(&query("after_id=x"))), Some(UpstreamModels::Page(list)) if list.data.is_empty())
    );
    assert!(matches!(
        upstream_models(&empty, None, Some(&query("lifecycle=retired"))),
        Some(UpstreamModels::Page(_))
    ));
    assert!(matches!(
        upstream_models(&whole, None, Some(&query("limit=1"))),
        Some(UpstreamModels::Cards(_))
    ));
    assert!(upstream_models(
        &serde_json::json!({"data": []}),
        None,
        Some(&query("after_id=x"))
    )
    .is_none());
}

/// An OpenAI-shaped inventory the gateway pages is sorted by id first, so
/// a cursor names the same position whichever upstream answered; listed
/// whole for an OpenAI client, it keeps the upstream's order.
#[test]
fn an_inventory_the_gateway_pages_is_sorted_by_id() {
    let query = |q: &str| messages::ListModelsQuery::parse(Some(q)).expect("a query");
    let whole = serde_json::json!({
        "object": "list",
        "data": [{"id": "m-b", "object": "model"}, {"id": "m-a", "object": "model"}]
    });
    let ids = |models: Option<UpstreamModels>| match models {
        Some(UpstreamModels::Cards(cards)) => {
            cards.into_iter().map(|card| card.id).collect::<Vec<_>>()
        }
        _ => panic!("the whole inventory lists as cards"),
    };
    assert_eq!(
        ids(upstream_models(&whole, None, Some(&query("limit=1")))),
        ["m-a", "m-b"]
    );
    assert_eq!(
        ids(upstream_models(&whole, None, Some(&query("")))),
        ["m-a", "m-b"]
    );
    assert_eq!(ids(upstream_models(&whole, None, None)), ["m-b", "m-a"]);
}

fn registry_with(cards: Vec<ModelCard>) -> WorkerRegistry {
    let registry = WorkerRegistry::new();
    register_worker(&registry, "http://internal.invalid:8000", cards);
    registry
}

/// Register a self-hosted worker at `url` serving `cards`.
fn register_worker(registry: &WorkerRegistry, url: &str, cards: Vec<ModelCard>) {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .models(cards)
            .health_config(no_health_check())
            .build(),
    );
    registry.register(worker);
}

/// A request id for the tests that do not read it back.
fn rid() -> String {
    "req_test".to_owned()
}

/// The same inventory answers both API families, each in its own shape:
/// the OpenAI list by default, the Anthropic list (page markers, `type`,
/// `display_name`, `created_at`) when the request carries the header
/// every Anthropic client sends.
#[tokio::test]
async fn the_list_takes_the_shape_of_the_callers_api_family() {
    let mut card = ModelCard::new("m1");
    card.display_name = Some("Model One".to_owned());
    let registry = registry_with(vec![card]);
    let client = http_client();
    let gateway_auth = AuthConfig::with_tenant_keys(None, &[]);

    let openai = json_of(
        list_models_with(
            &registry,
            &client,
            &gateway_auth,
            &HeaderMap::new(),
            None,
            "req_test".to_string(),
        )
        .await,
    )
    .await;
    assert_eq!(openai["object"], "list");
    assert_eq!(openai["data"][0]["object"], "model");
    assert_eq!(openai["data"][0]["id"], "m1");
    assert!(openai.get("has_more").is_none());

    let mut headers = HeaderMap::new();
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    let anthropic = json_of(
        list_models_with(
            &registry,
            &client,
            &gateway_auth,
            &headers,
            None,
            "req_test".to_string(),
        )
        .await,
    )
    .await;
    assert_eq!(anthropic["has_more"], false);
    assert_eq!(anthropic["first_id"], "m1");
    assert_eq!(anthropic["last_id"], "m1");
    assert_eq!(
        anthropic["data"][0],
        serde_json::json!({
            "type": "model",
            "id": "m1",
            "display_name": "Model One",
            "created_at": "1970-01-01T00:00:00Z",
            "lifecycle": "active",
            "capabilities": null,
            "line": null,
            "max_tokens": null,
            "max_input_tokens": null,
            "deprecated_at": null,
            "retires_at": null
        })
    );
}

/// The Messages-shaped list serves the page its query asks for over the
/// listed names (the models, then their aliases): `limit` entries from
/// the start, after the `after_id` entry or just before the `before_id`
/// one, `has_more` for the rest; a value the contract does not take is a
/// 400 in the Messages envelope naming the parameter. The entry carries
/// `lifecycle` and the card's context length as both token limits. The
/// OpenAI-shaped list has no paging and reads no query.
#[tokio::test]
async fn the_messages_shaped_list_pages_by_limit_and_cursor() {
    async fn page(
        registry: &WorkerRegistry,
        headers: &HeaderMap,
        query: Option<&str>,
    ) -> (StatusCode, Value) {
        let client = http_client();
        let gateway_auth = AuthConfig::with_tenant_keys(None, &[]);
        let response =
            list_models_with(registry, &client, &gateway_auth, headers, query, rid()).await;
        (response.status(), json_of(response).await)
    }
    let mut aliased = ModelCard::new("m1");
    aliased.aliases = vec!["alias-1a".to_owned(), "alias-1b".to_owned()];
    aliased.context_length = Some(4096);
    let registry = registry_with(vec![aliased, ModelCard::new("m2")]);
    let mut headers = HeaderMap::new();
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));

    let (status, first) = page(&registry, &headers, Some("limit=1")).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(listed_ids(&first), ["m1"], "{first}");
    assert_eq!(first["has_more"], true, "{first}");
    assert_eq!(first["last_id"], "m1", "{first}");
    assert_eq!(first["data"][0]["lifecycle"], "active", "{first}");
    assert_eq!(first["data"][0]["max_tokens"], 4096, "{first}");
    assert_eq!(first["data"][0]["max_input_tokens"], 4096, "{first}");
    assert!(first["data"][0]["capabilities"].is_null(), "{first}");
    assert!(first["data"][0]["retires_at"].is_null(), "{first}");

    let (_, second) = page(&registry, &headers, Some("after_id=m1&limit=2")).await;
    assert_eq!(listed_ids(&second), ["m2", "alias-1a"], "{second}");
    assert_eq!(second["has_more"], true, "{second}");
    let (_, last) = page(&registry, &headers, Some("after_id=alias-1a")).await;
    assert_eq!(listed_ids(&last), ["alias-1b"], "{last}");
    assert_eq!(last["has_more"], false, "{last}");
    let (_, back) = page(&registry, &headers, Some("before_id=alias-1b&limit=2")).await;
    assert_eq!(listed_ids(&back), ["m2", "alias-1a"], "{back}");
    assert_eq!(back["has_more"], true, "{back}");
    assert_eq!(back["first_id"], "m2", "{back}");
    let (_, start) = page(&registry, &headers, Some("before_id=alias-1a&limit=5")).await;
    assert_eq!(listed_ids(&start), ["m1", "m2"], "{start}");
    assert_eq!(start["has_more"], false, "{start}");
    let (_, none) = page(&registry, &headers, Some("lifecycle=retired")).await;
    assert!(listed_ids(&none).is_empty(), "{none}");
    assert_eq!(none["has_more"], false, "{none}");
    assert!(none["first_id"].is_null(), "{none}");
    let (_, all) = page(&registry, &headers, None).await;
    assert_eq!(
        listed_ids(&all),
        ["m1", "m2", "alias-1a", "alias-1b"],
        "{all}"
    );
    assert_eq!(all["has_more"], false, "{all}");

    for (query, names) in [
        ("limit=0", "limit"),
        ("limit=1001", "limit"),
        ("limit=many", "limit"),
        ("after_id=nope", "after_id"),
        ("after_id=m1&before_id=m2", "after_id and before_id"),
        ("lifecycle=bogus", "lifecycle"),
    ] {
        let (status, body) = page(&registry, &headers, Some(query)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {body}");
        assert_eq!(body["type"], "error", "{query}: {body}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|message| message.starts_with(names)),
            "{query}: {body}"
        );
    }

    let (status, openai) = page(&registry, &HeaderMap::new(), Some("limit=0")).await;
    assert_eq!(status, StatusCode::OK, "{openai}");
    assert_eq!(
        listed_ids(&openai),
        ["m1", "m2", "alias-1a", "alias-1b"],
        "{openai}"
    );
}

/// A single model is found by its id or by an alias and answered in the
/// caller's shape; an unknown id is the 404 every other route gives.
#[tokio::test]
async fn a_single_model_is_retrieved_by_id_or_alias() {
    let mut card = ModelCard::new("m1");
    card.aliases = vec!["alias-1".to_owned()];
    let registry = registry_with(vec![card]);

    let by_id = retrieve_model_with(&registry, &HeaderMap::new(), "m1", rid()).await;
    assert_eq!(by_id.status(), StatusCode::OK);
    let body = json_of(by_id).await;
    assert_eq!(body["object"], "model");
    assert_eq!(body["id"], "m1");

    let mut headers = HeaderMap::new();
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    let by_alias = retrieve_model_with(&registry, &headers, "alias-1", rid()).await;
    assert_eq!(by_alias.status(), StatusCode::OK);
    let body = json_of(by_alias).await;
    assert_eq!(body["type"], "model");
    assert_eq!(body["id"], "m1");

    let unknown = retrieve_model_with(&registry, &headers, "nope", rid()).await;
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
}

/// An unknown id is refused in the envelope of the API the caller speaks:
/// the OpenAI-shaped one by default, the Messages envelope (top-level
/// `type`, `error.type` `not_found_error`, `request_id`) under the header
/// every Anthropic client sends, as `/v1/messages` refuses the same model.
#[tokio::test]
async fn an_unknown_model_is_refused_in_the_callers_envelope() {
    let registry = registry_with(vec![ModelCard::new("m1")]);

    let openai = retrieve_model_with(&registry, &HeaderMap::new(), "nope", rid()).await;
    assert_eq!(openai.status(), StatusCode::NOT_FOUND);
    let body = json_of(openai).await;
    assert_eq!(body["error"]["code"], "model_not_found", "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert!(body.get("type").is_none(), "{body}");

    let mut headers = HeaderMap::new();
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    let messages =
        retrieve_model_with(&registry, &headers, "nope", "req_models_1".to_owned()).await;
    assert_eq!(messages.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        messages.headers()["content-type"],
        "application/json",
        "{:?}",
        messages.headers()
    );
    let body = json_of(messages).await;
    assert_eq!(body["type"], "error", "{body}");
    assert_eq!(body["error"]["type"], "not_found_error", "{body}");
    assert_eq!(
        body["error"]["message"], "No worker available for model 'nope'",
        "{body}"
    );
    assert_eq!(body["request_id"], "req_models_1", "{body}");
    assert!(body["error"].get("code").is_none(), "{body}");
    assert!(body["error"].get("param").is_none(), "{body}");
}

/// Every alias of a self-hosted model is listed as an entry of its own,
/// after the models' own ids, with its model's `owned_by`, `created` and
/// display name, in either shape of the list: a name a client may send
/// is a name it can discover. A model without aliases lists as before.
#[tokio::test]
async fn every_alias_is_listed_as_an_entry_of_its_own() {
    let mut aliased = ModelCard::new("m1");
    aliased.display_name = Some("Model One".to_owned());
    aliased.aliases = vec!["alias-1a".to_owned(), "alias-1b".to_owned()];
    let registry = registry_with(vec![aliased, ModelCard::new("m2")]);

    let openai = json_of(
        registry_models_response(&registry, ModelShape::OpenAi, &Default::default(), rid()).await,
    )
    .await;
    assert_eq!(
        listed_ids(&openai),
        ["m1", "m2", "alias-1a", "alias-1b"],
        "{openai}"
    );
    assert_eq!(
        openai["data"][2],
        serde_json::json!({
            "id": "alias-1a",
            "object": "model",
            "created": 0,
            "owned_by": "self_hosted"
        }),
        "{openai}"
    );

    let anthropic = json_of(
        registry_models_response(&registry, ModelShape::Anthropic, &Default::default(), rid())
            .await,
    )
    .await;
    assert_eq!(
        listed_ids(&anthropic),
        ["m1", "m2", "alias-1a", "alias-1b"],
        "{anthropic}"
    );
    assert_eq!(anthropic["data"][1]["display_name"], "m2", "{anthropic}");
    assert_eq!(
        anthropic["data"][3]["display_name"], "Model One",
        "{anthropic}"
    );
    assert_eq!(anthropic["first_id"], "m1", "{anthropic}");
    assert_eq!(anthropic["last_id"], "alias-1b", "{anthropic}");
}

/// An alias two workers' cards declare is listed once, under the card
/// the registry resolves it to (the first registered keeps it), whatever
/// order the workers come back in: the entry describes the model routing
/// sends the name to.
#[tokio::test]
async fn a_contested_alias_is_listed_under_the_card_the_registry_resolves_it_to() {
    let registry = WorkerRegistry::new();
    let mut first = ModelCard::new("org/first");
    first.display_name = Some("First".to_owned());
    first.aliases = vec!["shared".to_owned()];
    register_worker(&registry, "http://first.invalid:8000", vec![first]);
    let mut second = ModelCard::new("org/second");
    second.display_name = Some("Second".to_owned());
    second.aliases = vec!["shared".to_owned()];
    register_worker(&registry, "http://second.invalid:8000", vec![second]);
    assert_eq!(
        registry.resolve_model_alias("shared").as_deref(),
        Some("org/first")
    );

    let body = json_of(
        registry_models_response(&registry, ModelShape::Anthropic, &Default::default(), rid())
            .await,
    )
    .await;
    let shared: Vec<&Value> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| entry["id"] == "shared")
        .collect();
    assert_eq!(shared.len(), 1, "{body}");
    assert_eq!(shared[0]["display_name"], "First", "{body}");
}

/// A name is listed once: a model's own id is never re-listed as another
/// card's alias, and an alias two cards declare makes one entry.
#[tokio::test]
async fn a_name_is_listed_once_and_a_models_own_id_wins() {
    let mut first = ModelCard::new("org/first");
    first.aliases = vec!["org/second".to_owned(), "shared".to_owned()];
    let mut third = ModelCard::new("org/third");
    third.aliases = vec!["shared".to_owned()];
    let registry = registry_with(vec![first, ModelCard::new("org/second"), third]);

    let body = json_of(
        registry_models_response(&registry, ModelShape::OpenAi, &Default::default(), rid()).await,
    )
    .await;
    assert_eq!(
        listed_ids(&body),
        ["org/first", "org/second", "org/third", "shared"],
        "{body}"
    );
}

/// The ids of a list body, in order.
fn listed_ids(body: &Value) -> Vec<&str> {
    body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap())
        .collect()
}

/// A canonical id that is also another card's alias names its own card:
/// the lookup goes by the resolved canonical id, never by a raw alias.
#[tokio::test]
async fn a_canonical_id_that_is_another_cards_alias_answers_its_own_card() {
    let mut aliased = ModelCard::new("org/first");
    aliased.aliases = vec!["org/second".to_owned()];
    let registry = registry_with(vec![aliased, ModelCard::new("org/second")]);

    let response = retrieve_model_with(&registry, &HeaderMap::new(), "org/second", rid()).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_of(response).await;
    assert_eq!(body["id"], "org/second");
}

/// The in-place walk skips external workers and reads past the first
/// self-hosted one: an external worker's card is not in the self-hosted
/// inventory (404), each self-hosted worker's card is (200), whichever of
/// the two the walk visits first.
#[tokio::test]
async fn the_card_walk_skips_external_workers_and_reads_every_self_hosted_one() {
    let registry = WorkerRegistry::new();
    let external_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://external.invalid:8000")
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .models(vec![ModelCard::new("m1")])
            .health_config(no_health_check())
            .build(),
    );
    registry.register(external_worker);
    register_worker(
        &registry,
        "http://internal-a.invalid:8000",
        vec![ModelCard::new("m0")],
    );
    register_worker(
        &registry,
        "http://internal-b.invalid:8000",
        vec![ModelCard::new("m2")],
    );

    let response = retrieve_model_with(&registry, &HeaderMap::new(), "m1", rid()).await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    // `get_all` order is the DashMap's, not registration order: looking
    // up both cards means one of them always sits on the second
    // self-hosted worker the walk visits.
    for id in ["m0", "m2"] {
        let response = retrieve_model_with(&registry, &HeaderMap::new(), id, rid()).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_of(response).await;
        assert_eq!(body["id"], id);
    }
}

/// The bearer scheme is matched without regard to case on the header's
/// first seven bytes; a header too short for a scheme and a space is no
/// bearer token and the lookup falls through to `x-api-key`.
#[test]
fn the_bearer_scheme_is_case_insensitive_and_a_short_header_falls_through() {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("BEARER abc"),
    );
    assert_eq!(bearer_token(&headers).as_deref(), Some("abc"));
    headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("bearer xyz"),
    );
    assert_eq!(bearer_token(&headers).as_deref(), Some("xyz"));

    headers.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer"));
    assert_eq!(bearer_token(&headers), None);
    headers.insert("x-api-key", HeaderValue::from_static("key-1"));
    assert_eq!(bearer_token(&headers).as_deref(), Some("key-1"));
}

/// An upstream at an address with a query whose model list is no JSON:
/// the line about it does not repeat the query. The HTTP client's text of
/// a failed body read ends with the request URL too.
#[tokio::test]
async fn an_unparsed_upstream_list_goes_without_the_clients_url_in_its_line() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only server answering no JSON; handle is aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            axum::Router::new().fallback(|| async { "not json" }),
        )
        .await
        .unwrap();
    });

    let models = fetch_models_from(
        http_client(),
        format!("http://127.0.0.1:{port}?token=s3cret"),
        None,
        None,
    )
    .await;
    server.abort();

    assert!(models.is_none());
    assert!(logs.contain("Failed to parse upstream models"));
    assert!(!logs.contain("s3cret"));
}

/// The opt-in lists immutable registration cards, never lazy caller catalogues,
/// and makes no provider request under either shared or tenant gateway keys.
#[tokio::test]
async fn external_inventory_opt_in_uses_registration_cards_without_provider_requests() {
    let (url, seen) = recording_provider("live-provider").await;
    let registry = WorkerRegistry::new();
    register_worker(
        &registry,
        "http://local.invalid",
        vec![ModelCard::new("local")],
    );
    let external = external_worker(serde_json::json!({
        "url": url, "runtime_type": "external", "api_key": "operator-secret",
        "models": [
            {"id": "registered-external", "aliases": ["external-alias"],
             "metadata": {"private": "operator-private-metadata"}},
            {"id": "local", "provider": "openai"}
        ]
    }));
    registry.register(Arc::clone(&external));
    let wildcard = external_worker(serde_json::json!({
        "url": "http://wildcard.invalid", "runtime_type": "external"
    }));
    registry.register(Arc::clone(&wildcard));
    let auth = AuthConfig::with_tenant_keys(
        Some("shared".into()),
        &[TenantApiKeyEntry {
            tenant_id: "red".into(),
            key: "tenant".into(),
        }],
    );
    let client = http_client();
    for private in ["tenant-a-private", "tenant-b-private"] {
        registry.refresh_models(&external, vec![ModelCard::new(private)]);
        registry.refresh_models(&wildcard, vec![ModelCard::new("wildcard-private")]);
        for key in ["shared", "tenant"] {
            for anthropic in [false, true] {
                let mut headers = HeaderMap::new();
                headers.insert(
                    header::AUTHORIZATION,
                    format!("Bearer {key}").parse().unwrap(),
                );
                if anthropic {
                    headers.insert("anthropic-version", "2023-06-01".parse().unwrap());
                }
                for query in [
                    None,
                    Some("include_external=false"),
                    Some("include_external=true"),
                ] {
                    let response =
                        list_models_with(&registry, &client, &auth, &headers, query, rid()).await;
                    assert_eq!(response.status(), StatusCode::OK);
                    let body = json_of(response).await;
                    let ids: Vec<_> = body["data"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|card| card["id"].as_str().unwrap())
                        .collect();
                    let expected = if query == Some("include_external=true") {
                        vec!["local", "registered-external"]
                    } else {
                        vec!["local"]
                    };
                    assert_eq!(ids, expected, "{query:?}, anthropic={anthropic}, {body}");
                    assert!(!body.to_string().contains(private));
                    assert!(!body.to_string().contains("wildcard-private"));
                    assert!(!body.to_string().contains("operator-secret"));
                    assert!(!body.to_string().contains("operator-private-metadata"));
                    if !anthropic {
                        assert_eq!(body["data"][0]["owned_by"], "self_hosted");
                    }
                }
                if anthropic {
                    let response = list_models_with(
                        &registry,
                        &client,
                        &auth,
                        &headers,
                        Some("include_external=true&limit=1&after_id=local"),
                        rid(),
                    )
                    .await;
                    let body = json_of(response).await;
                    assert_eq!(body["data"].as_array().unwrap().len(), 1);
                    assert_eq!(body["data"][0]["id"], "registered-external");
                }
            }
        }
    }
    assert!(
        seen.lock().unwrap().is_empty(),
        "inventory must never call a provider"
    );
}

/// Under the opt-in an external card that names no provider is listed under
/// its worker's: a provider the worker's spec carries, else the one its
/// address reads as, the spec's first where both stand. An address is read
/// for a worker of one card as for a worker of two. A card's own provider
/// comes before either. A worker with neither leaves its card under
/// `self_hosted`, as a self-hosted card reads. The Messages shape lists the
/// same ids and names no provider: each entry is held whole, one of them with
/// the name and the context length its card registered. The workers whose
/// spec carries a provider are built from a spec: a worker registered as an
/// external endpoint carries none today. Every request carries a gateway key:
/// three workers stand at a provider's real address, and the list dials an
/// upstream for a caller's own key alone.
#[tokio::test]
async fn external_inventory_opt_in_lists_a_card_under_its_workers_provider() {
    let registry = WorkerRegistry::new();
    register_worker(
        &registry,
        "http://local.invalid",
        vec![ModelCard::new("self-hosted")],
    );
    for spec in [
        serde_json::json!({
            "url": "http://from-spec.invalid", "runtime_type": "external", "provider": "anthropic",
            "models": [{"id": "from-spec"}, {"id": "card-first", "provider": "xai"}]
        }),
        serde_json::json!({
            "url": "https://api.openai.com", "runtime_type": "external",
            "models": [
                {"id": "by-address"},
                {"id": "named", "display_name": "Named By Its Card", "context_length": 4096}
            ]
        }),
        serde_json::json!({
            "url": "https://api.anthropic.com", "runtime_type": "external",
            "models": [{"id": "lone-card"}]
        }),
        serde_json::json!({
            "url": "http://own-word.invalid", "runtime_type": "external", "provider": "partner",
            "models": [{"id": "own-word"}]
        }),
        serde_json::json!({
            "url": "https://api.x.ai", "runtime_type": "external", "provider": "anthropic",
            "models": [{"id": "spec-first"}]
        }),
        serde_json::json!({
            "url": "http://unnamed.invalid", "runtime_type": "external",
            "models": [{"id": "unnamed"}]
        }),
    ] {
        registry.register(external_worker(spec));
    }
    let auth = AuthConfig::with_tenant_keys(Some("gateway".into()), &[]);
    let client = http_client();
    let mut headers = HeaderMap::new();
    headers.insert(header::AUTHORIZATION, "Bearer gateway".parse().unwrap());
    let query = Some("include_external=true");

    let response = list_models_with(&registry, &client, &auth, &headers, query, rid()).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_of(response).await;
    let owners: Vec<_> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            (
                entry["id"].as_str().unwrap(),
                entry["owned_by"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        owners,
        [
            ("by-address", "openai"),
            ("card-first", "xai"),
            ("from-spec", "anthropic"),
            ("lone-card", "anthropic"),
            ("named", "openai"),
            ("own-word", "partner"),
            ("self-hosted", "self_hosted"),
            ("spec-first", "anthropic"),
            ("unnamed", "self_hosted"),
        ]
    );

    headers.insert("anthropic-version", "2023-06-01".parse().unwrap());
    let response = list_models_with(&registry, &client, &auth, &headers, query, rid()).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_of(response).await;
    assert_eq!(
        listed_ids(&body),
        [
            "by-address",
            "card-first",
            "from-spec",
            "lone-card",
            "named",
            "own-word",
            "self-hosted",
            "spec-first",
            "unnamed"
        ]
    );
    for entry in body["data"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        let (name, window) = if id == "named" {
            ("Named By Its Card", Some(4096))
        } else {
            (id, None)
        };
        assert_eq!(
            *entry,
            serde_json::json!({
                "type": "model",
                "id": id,
                "display_name": name,
                "created_at": "1970-01-01T00:00:00Z",
                "lifecycle": "active",
                "capabilities": null,
                "line": null,
                "max_tokens": window,
                "max_input_tokens": window,
                "deprecated_at": null,
                "retires_at": null
            })
        );
    }
}

/// Opting in cannot turn a BYOK credential, or an unauthenticated request,
/// into access to the operator catalogue, nor trigger a provider request.
#[tokio::test]
async fn external_inventory_opt_in_requires_a_gateway_key_and_valid_boolean() {
    let (url, seen) = recording_provider("provider").await;
    let registry = WorkerRegistry::new();
    registry.register(external_worker(serde_json::json!({
        "url": url, "runtime_type": "external", "models": [{"id":"operator-model"}]
    })));
    let auth = AuthConfig::with_tenant_keys(Some("gateway".into()), &[]);
    let client = http_client();
    for credential in [None, Some("foreign")] {
        for header_name in ["authorization", "x-api-key"] {
            let mut headers = HeaderMap::new();
            if let Some(key) = credential {
                let value = if header_name == "authorization" {
                    format!("Bearer {key}")
                } else {
                    key.into()
                };
                headers.insert(header_name, value.parse().unwrap());
            }
            let response = list_models_with(
                &registry,
                &client,
                &auth,
                &headers,
                Some("include_external=true"),
                rid(),
            )
            .await;
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
            assert_eq!(
                json_of(response).await["error"]["code"],
                "external_inventory_requires_gateway_key"
            );
        }
    }
    let mut headers = HeaderMap::new();
    headers.insert("x-api-key", "gateway".parse().unwrap());
    for query in [
        "include_external=1",
        "include_external=",
        "include_external=true&include_external=false",
    ] {
        let response =
            list_models_with(&registry, &client, &auth, &headers, Some(query), rid()).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{query}");
        assert_eq!(
            json_of(response).await["error"]["code"],
            "invalid_query_parameter"
        );
    }
    let response = list_models_with(
        &registry,
        &client,
        &auth,
        &headers,
        Some("include_external=true"),
        rid(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_of(response).await["data"][0]["id"], "operator-model");
    assert!(seen.lock().unwrap().is_empty());
}

/// Only the opt-in distinguishes a registered wildcard's empty catalogue
/// from a gateway with no workers; the default empty-inventory 503 stays.
#[tokio::test]
async fn external_inventory_opt_in_keeps_empty_catalogue_and_empty_registry_distinct() {
    let registry = WorkerRegistry::new();
    let auth = AuthConfig::with_tenant_keys(Some("gateway".into()), &[]);
    let client = http_client();
    let mut headers = HeaderMap::new();
    headers.insert(header::AUTHORIZATION, "Bearer gateway".parse().unwrap());
    for anthropic in [false, true] {
        if anthropic {
            headers.insert("anthropic-version", "2023-06-01".parse().unwrap());
        }
        let response = list_models_with(
            &registry,
            &client,
            &auth,
            &headers,
            Some("include_external=true"),
            rid(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }
    registry.register(external_worker(serde_json::json!({
        "url":"http://wildcard.invalid", "runtime_type":"external"
    })));
    for query in [
        None,
        Some("include_external=false"),
        Some("include_external=true"),
    ] {
        let response = list_models_with(&registry, &client, &auth, &headers, query, rid()).await;
        if query == Some("include_external=true") {
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json_of(response).await["data"], serde_json::json!([]));
        } else {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }
}

/// Retrieving or listing served models reads the published fleet snapshot in O(1)
/// without walking the workers, so metadata reads stay zero as the fleet grows.
#[tokio::test]
async fn model_endpoints_read_the_published_cards_without_walking_the_fleet() {
    use crate::routers::common::snapshot::test_support::counted;

    async fn measure(count: usize) -> usize {
        let reads = Arc::new(AtomicUsize::new(0));
        let registry = WorkerRegistry::new();
        registry.batch_membership(count + 1, || {
            for index in 0..count {
                let worker = BasicWorkerBuilder::new(format!("http://local-{index}.invalid:8000"))
                    .worker_type(WorkerType::Regular)
                    .models(vec![ModelCard::new("m").with_alias("m-alias")])
                    .health_config(no_health_check())
                    .build();
                registry
                    .register(counted(worker, Arc::clone(&reads)))
                    .expect("register self-hosted worker");
            }
            let external = BasicWorkerBuilder::new("https://api.openai.com")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(vec![ModelCard::new("ext")])
                .health_config(no_health_check())
                .build();
            registry
                .register(counted(external, Arc::clone(&reads)))
                .expect("register external worker");
        });

        reads.store(0, Ordering::SeqCst);
        let client = http_client();
        let auth = AuthConfig::with_tenant_keys(Some("gateway".into()), &[]);
        let mut headers = HeaderMap::new();
        headers.insert(header::AUTHORIZATION, "Bearer gateway".parse().unwrap());

        assert_eq!(
            retrieve_model_with(&registry, &HeaderMap::new(), "m", rid())
                .await
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            retrieve_model_with(&registry, &HeaderMap::new(), "m-alias", rid())
                .await
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            list_models_with(&registry, &client, &auth, &headers, None, rid())
                .await
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            list_models_with(
                &registry,
                &client,
                &auth,
                &headers,
                Some("include_external=true"),
                rid(),
            )
            .await
            .status(),
            StatusCode::OK
        );
        reads.load(Ordering::SeqCst)
    }

    let at_8 = measure(8).await;
    let at_512 = measure(512).await;
    assert_eq!(at_512, at_8, "reads must not grow with worker count");
    assert_eq!(at_8, 0, "reads must touch no worker metadata");

    // A BYOK token against a self-hosted-only fleet also touches zero workers.
    let byok_reads = Arc::new(AtomicUsize::new(0));
    let self_only = WorkerRegistry::new();
    self_only.batch_membership(64, || {
        for index in 0..64 {
            let worker = BasicWorkerBuilder::new(format!("http://self-{index}.invalid:8000"))
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("m")])
                .health_config(no_health_check())
                .build();
            self_only
                .register(counted(worker, Arc::clone(&byok_reads)))
                .expect("register self-hosted worker");
        }
    });
    byok_reads.store(0, Ordering::SeqCst);
    let mut byok = HeaderMap::new();
    byok.insert(header::AUTHORIZATION, "Bearer caller-key".parse().unwrap());
    let response = list_models_with(
        &self_only,
        &http_client(),
        &AuthConfig::with_tenant_keys(None, &[]),
        &byok,
        None,
        rid(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(byok_reads.load(Ordering::SeqCst), 0);
}

/// Mid-batch promotion of an alias to a canonical id keeps both endpoints on the
/// published snapshot, so the promoted name never vanishes or leaks ahead of publish.
#[tokio::test]
async fn a_batch_promoting_an_alias_keeps_endpoints_on_the_published_snapshot() {
    let registry = WorkerRegistry::new();
    register_worker(
        &registry,
        "http://a.invalid:8000",
        vec![ModelCard::new("a")
            .with_context_length(4_096)
            .with_alias("m")],
    );
    let client = http_client();
    let auth = AuthConfig::with_tenant_keys(None, &[]);
    let mut anthropic = HeaderMap::new();
    anthropic.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));

    let (mid_list_status, mid_list, mid_after_status, mid_get) =
        registry.batch_membership(2, || {
            register_worker(
                &registry,
                "http://m.invalid:8000",
                vec![ModelCard::new("m").with_context_length(8_192)],
            );
            assert_eq!(registry.global_generation().len(), 1);
            futures::executor::block_on(async {
                let list_resp =
                    list_models_with(&registry, &client, &auth, &anthropic, None, rid()).await;
                let list_status = list_resp.status();
                let list_body = json_of(list_resp).await;
                let after_resp = list_models_with(
                    &registry,
                    &client,
                    &auth,
                    &anthropic,
                    Some("after_id=m"),
                    rid(),
                )
                .await;
                let after_status = after_resp.status();
                let get_body =
                    json_of(retrieve_model_with(&registry, &anthropic, "m", rid()).await).await;
                (list_status, list_body, after_status, get_body)
            })
        });

    assert_eq!(mid_list_status, StatusCode::OK, "{mid_list}");
    assert_eq!(mid_after_status, StatusCode::OK, "cursor after_id=m");
    assert_eq!(listed_ids(&mid_list), ["a", "m"], "{mid_list}");
    assert_eq!(mid_list["data"][1]["max_tokens"], 4_096, "{mid_list}");
    assert_eq!(mid_get["id"], "a", "{mid_get}");
    assert_eq!(mid_get["max_tokens"], 4_096, "{mid_get}");

    let post_list =
        json_of(list_models_with(&registry, &client, &auth, &anthropic, None, rid()).await).await;
    let post_get = json_of(retrieve_model_with(&registry, &anthropic, "m", rid()).await).await;
    assert_eq!(listed_ids(&post_list), ["a", "m"], "{post_list}");
    assert_eq!(post_list["data"][1]["max_tokens"], 8_192, "{post_list}");
    assert_eq!(post_get["id"], "m", "{post_get}");
    assert_eq!(post_get["max_tokens"], 8_192, "{post_get}");
}

/// An alias always reports the same card as its canonical model across divergent
/// replicas and across self-hosted card refreshes that omit the alias list.
#[tokio::test]
async fn an_alias_matches_its_canonical_card_across_divergent_replicas_and_refreshes() {
    let registry = WorkerRegistry::new();
    let id_a = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://replica-a.invalid:8000")
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("m")])
                .health_config(no_health_check())
                .build(),
        ))
        .expect("register replica a");
    let id_b = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://replica-b.invalid:8000")
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("m")])
                .health_config(no_health_check())
                .build(),
        ))
        .expect("register replica b");

    // Assign the higher limit to whichever worker sits first in the fleet snapshot
    // and place the alias on the second worker via in-place replacements.
    let first_url = registry.global_generation()[0].url().to_owned();
    let (first_id, second_id, second_url) = if first_url == "http://replica-a.invalid:8000" {
        (id_a, id_b, "http://replica-b.invalid:8000")
    } else {
        (id_b, id_a, "http://replica-a.invalid:8000")
    };
    assert!(registry.replace(
        &first_id,
        Arc::new(
            BasicWorkerBuilder::new(&first_url)
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("m").with_context_length(8_192)])
                .health_config(no_health_check())
                .build(),
        ),
    ));
    assert!(registry.replace(
        &second_id,
        Arc::new(
            BasicWorkerBuilder::new(second_url)
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("m")
                    .with_context_length(4_096)
                    .with_alias("x")])
                .health_config(no_health_check())
                .build(),
        ),
    ));

    let mut anthropic = HeaderMap::new();
    anthropic.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    let by_id = json_of(retrieve_model_with(&registry, &anthropic, "m", rid()).await).await;
    let by_alias = json_of(retrieve_model_with(&registry, &anthropic, "x", rid()).await).await;
    let list = json_of(
        registry_models_response(&registry, ModelShape::Anthropic, &Default::default(), rid())
            .await,
    )
    .await;
    assert_eq!(by_id["max_tokens"], 8_192, "{by_id}");
    assert_eq!(by_alias["id"], "m", "{by_alias}");
    assert_eq!(by_alias["max_tokens"], 8_192, "{by_alias}");
    assert_eq!(listed_ids(&list), ["m", "x"], "{list}");
    assert_eq!(list["data"][0]["max_tokens"], 8_192, "{list}");
    assert_eq!(list["data"][1]["max_tokens"], 8_192, "{list}");

    // Refreshing a worker's cards without repeating aliases updates the card
    // while keeping the routed alias listed and retrievable.
    let solo = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://solo.invalid:8000")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("qwen")
                .with_context_length(4_096)
                .with_alias("qwen-latest")])
            .health_config(no_health_check())
            .build(),
    );
    solo.register(Arc::clone(&worker)).expect("register solo");
    assert!(solo.refresh_models(
        &worker,
        vec![ModelCard::new("qwen").with_context_length(16_384)],
    ));
    assert_eq!(
        solo.resolve_model_alias("qwen-latest").as_deref(),
        Some("qwen")
    );
    let refreshed_list = json_of(
        registry_models_response(&solo, ModelShape::Anthropic, &Default::default(), rid()).await,
    )
    .await;
    assert_eq!(
        listed_ids(&refreshed_list),
        ["qwen", "qwen-latest"],
        "{refreshed_list}"
    );
    assert_eq!(
        refreshed_list["data"][0]["max_tokens"], 16_384,
        "{refreshed_list}"
    );
    assert_eq!(
        refreshed_list["data"][1]["max_tokens"], 16_384,
        "{refreshed_list}"
    );
    let refreshed_alias =
        json_of(retrieve_model_with(&solo, &anthropic, "qwen-latest", rid()).await).await;
    assert_eq!(refreshed_alias["id"], "qwen", "{refreshed_alias}");
    assert_eq!(refreshed_alias["max_tokens"], 16_384, "{refreshed_alias}");

    // Dropping the model on refresh removes both the canonical id and its alias from served cards.
    assert!(solo.refresh_models(&worker, vec![ModelCard::new("llama")]));
    assert_eq!(
        retrieve_model_with(&solo, &anthropic, "qwen-latest", rid())
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    let dropped_list = json_of(
        registry_models_response(&solo, ModelShape::Anthropic, &Default::default(), rid()).await,
    )
    .await;
    assert_eq!(listed_ids(&dropped_list), ["llama"], "{dropped_list}");
}

/// Published served cards track contested alias handoff, shadowing without
/// resurrection, replacement promotion/removal, and external canonical shadowing.
#[tokio::test]
async fn served_cards_follow_alias_handoff_shadowing_and_replacement() {
    let mut anthropic = HeaderMap::new();
    anthropic.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));

    // 1. Contested alias hands off to the remaining declaring model when the winner leaves.
    let registry = WorkerRegistry::new();
    let owner = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://owner.invalid:8000")
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("org/first")
                    .with_context_length(4_096)
                    .with_alias("shared")])
                .health_config(no_health_check())
                .build(),
        ))
        .expect("register owner");
    register_worker(
        &registry,
        "http://loser.invalid:8000",
        vec![ModelCard::new("org/second")
            .with_context_length(8_192)
            .with_alias("shared")],
    );
    registry.remove(&owner).expect("remove owner");
    let handed = json_of(retrieve_model_with(&registry, &anthropic, "shared", rid()).await).await;
    assert_eq!(handed["id"], "org/second", "{handed}");
    assert_eq!(handed["max_tokens"], 8_192, "{handed}");
    let list = json_of(
        registry_models_response(&registry, ModelShape::Anthropic, &Default::default(), rid())
            .await,
    )
    .await;
    assert_eq!(listed_ids(&list), ["org/second", "shared"], "{list}");
    assert_eq!(list["data"][1]["max_tokens"], 8_192, "{list}");

    // 2. A shadowed alias never resurrects when the canonical model leaves.
    let registry = WorkerRegistry::new();
    let canonical = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://canonical.invalid:8000")
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("m")])
                .health_config(no_health_check())
                .build(),
        ))
        .expect("register canonical");
    register_worker(
        &registry,
        "http://other.invalid:8000",
        vec![ModelCard::new("n").with_alias("m")],
    );
    registry.remove(&canonical).expect("remove canonical");
    assert_eq!(
        retrieve_model_with(&registry, &anthropic, "m", rid())
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    let list = json_of(
        registry_models_response(&registry, ModelShape::Anthropic, &Default::default(), rid())
            .await,
    )
    .await;
    assert_eq!(listed_ids(&list), ["n"], "{list}");

    // 3. Replacement promoting an alias to canonical and dropping an alias updates served cards.
    let registry = WorkerRegistry::new();
    let worker_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://replace.invalid:8000")
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("m")
                    .with_context_length(4_096)
                    .with_alias("y")
                    .with_alias("drop-me")])
                .health_config(no_health_check())
                .build(),
        ))
        .expect("register replaceable");
    assert!(registry.replace(
        &worker_id,
        Arc::new(
            BasicWorkerBuilder::new("http://replace.invalid:8000")
                .worker_type(WorkerType::Regular)
                .models(vec![
                    ModelCard::new("y").with_context_length(4_096),
                    ModelCard::new("m").with_context_length(32_768),
                ])
                .health_config(no_health_check())
                .build(),
        ),
    ));
    let get_y = json_of(retrieve_model_with(&registry, &anthropic, "y", rid()).await).await;
    let get_m = json_of(retrieve_model_with(&registry, &anthropic, "m", rid()).await).await;
    assert_eq!(get_y["id"], "y", "{get_y}");
    assert_eq!(get_y["max_tokens"], 4_096, "{get_y}");
    assert_eq!(get_m["id"], "m", "{get_m}");
    assert_eq!(get_m["max_tokens"], 32_768, "{get_m}");
    assert_eq!(
        retrieve_model_with(&registry, &anthropic, "drop-me", rid())
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    let list = json_of(
        registry_models_response(&registry, ModelShape::Anthropic, &Default::default(), rid())
            .await,
    )
    .await;
    assert_eq!(listed_ids(&list), ["m", "y"], "{list}");
    assert_eq!(list["data"][0]["max_tokens"], 32_768, "{list}");
    assert_eq!(list["data"][1]["max_tokens"], 4_096, "{list}");

    // 4. An external canonical id evicts a colliding self-hosted alias.
    let registry = WorkerRegistry::new();
    register_worker(
        &registry,
        "http://local.invalid:8000",
        vec![ModelCard::new("m").with_alias("ext")],
    );
    registry.register(external_worker(serde_json::json!({
        "url": "https://api.openai.com",
        "runtime_type": "external",
        "models": [{"id": "ext"}]
    })));
    assert_eq!(
        retrieve_model_with(&registry, &anthropic, "ext", rid())
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    let self_only = json_of(
        registry_models_response(&registry, ModelShape::OpenAi, &Default::default(), rid()).await,
    )
    .await;
    assert_eq!(listed_ids(&self_only), ["m"], "{self_only}");
    let auth = AuthConfig::with_tenant_keys(Some("gateway".into()), &[]);
    let mut headers = HeaderMap::new();
    headers.insert(header::AUTHORIZATION, "Bearer gateway".parse().unwrap());
    let with_ext = json_of(
        list_models_with(
            &registry,
            &http_client(),
            &auth,
            &headers,
            Some("include_external=true"),
            rid(),
        )
        .await,
    )
    .await;
    assert_eq!(listed_ids(&with_ext), ["ext", "m"], "{with_ext}");
    assert_eq!(with_ext["data"][0]["owned_by"], "openai", "{with_ext}");
}

/// An alias declared only by an external worker must not appear in the
/// self-hosted inventory or retrieval even when a local worker serves the same id.
#[tokio::test]
async fn external_only_alias_is_excluded_from_self_hosted_inventory() {
    let registry = WorkerRegistry::new();
    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local.invalid:8000")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("m")
                .with_context_length(4_096)
                .with_alias("m-local")])
            .health_config(no_health_check())
            .build(),
    );
    registry.register(Arc::clone(&local)).expect("local");
    registry
        .register(external_worker(serde_json::json!({
            "url": "https://api.openai.com",
            "runtime_type": "external",
            "models": [{"id": "m", "aliases": ["m-pinned"]}]
        })))
        .expect("external");

    let list = json_of(
        registry_models_response(&registry, ModelShape::OpenAi, &Default::default(), rid()).await,
    )
    .await;
    assert_eq!(listed_ids(&list), ["m", "m-local"], "{list}");
    assert_eq!(
        retrieve_model_with(&registry, &HeaderMap::new(), "m-pinned", rid())
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        retrieve_model_with(&registry, &HeaderMap::new(), "m-local", rid())
            .await
            .status(),
        StatusCode::OK
    );

    // Refreshing the local worker without aliases preserves its self-hosted alias claim
    // while continuing to exclude the external-only alias.
    assert!(registry.refresh_models(
        &local,
        vec![ModelCard::new("m").with_context_length(16_384)],
    ));
    let refreshed = json_of(
        registry_models_response(&registry, ModelShape::OpenAi, &Default::default(), rid()).await,
    )
    .await;
    assert_eq!(listed_ids(&refreshed), ["m", "m-local"], "{refreshed}");
    assert_eq!(
        retrieve_model_with(&registry, &HeaderMap::new(), "m-pinned", rid())
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
}

/// Replacing an external worker whose refreshed cards already included an id
/// evicts any colliding local alias instead of publishing it as self-hosted.
#[tokio::test]
async fn replacing_refreshed_external_worker_evicts_shadowed_local_alias() {
    let registry = WorkerRegistry::new();
    register_worker(
        &registry,
        "http://local.invalid:8000",
        vec![ModelCard::new("m").with_alias("x")],
    );
    let ext = external_worker(serde_json::json!({
        "url": "https://api.openai.com",
        "runtime_type": "external"
    }));
    let ext_id = registry.register(Arc::clone(&ext)).expect("external");
    assert!(registry.refresh_models(&ext, vec![ModelCard::new("x")]));

    assert!(registry.replace(
        &ext_id,
        external_worker(serde_json::json!({
            "url": "https://api.openai.com",
            "runtime_type": "external",
            "models": [{"id": "x"}]
        })),
    ));

    assert!(registry.resolve_model_alias("x").is_none());
    assert_eq!(
        retrieve_model_with(&registry, &HeaderMap::new(), "x", rid())
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    let self_only = json_of(
        registry_models_response(&registry, ModelShape::OpenAi, &Default::default(), rid()).await,
    )
    .await;
    assert_eq!(listed_ids(&self_only), ["m"], "{self_only}");

    let auth = AuthConfig::with_tenant_keys(Some("gateway".into()), &[]);
    let mut headers = HeaderMap::new();
    headers.insert(header::AUTHORIZATION, "Bearer gateway".parse().unwrap());
    let with_ext = json_of(
        list_models_with(
            &registry,
            &http_client(),
            &auth,
            &headers,
            Some("include_external=true"),
            rid(),
        )
        .await,
    )
    .await;
    assert_eq!(listed_ids(&with_ext), ["m", "x"], "{with_ext}");
    assert_eq!(with_ext["data"][1]["owned_by"], "openai", "{with_ext}");

    // Removing the external worker must not resurrect the evicted alias.
    registry.remove(&ext_id).expect("remove external");
    assert_eq!(
        retrieve_model_with(&registry, &HeaderMap::new(), "x", rid())
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
}

/// A refresh-only self-hosted card cannot shadow an active registered alias:
/// retrieval and listing follow the registered canonical-id and alias precedence.
#[tokio::test]
async fn refreshed_self_hosted_card_does_not_shadow_active_registered_alias() {
    let registry = WorkerRegistry::new();
    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local.invalid:8000")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("m")
                .with_context_length(4_096)
                .with_alias("x")])
            .health_config(no_health_check())
            .build(),
    );
    registry.register(Arc::clone(&local)).expect("local");

    assert!(registry.refresh_models(
        &local,
        vec![
            ModelCard::new("m").with_context_length(4_096),
            ModelCard::new("x").with_context_length(8_192),
        ],
    ));
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("m"));

    let mut anthropic = HeaderMap::new();
    anthropic.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    let got = json_of(retrieve_model_with(&registry, &anthropic, "x", rid()).await).await;
    assert_eq!(got["id"], "m", "{got}");
    assert_eq!(got["max_tokens"], 4_096, "{got}");

    let list = json_of(
        registry_models_response(&registry, ModelShape::Anthropic, &Default::default(), rid())
            .await,
    )
    .await;
    assert_eq!(listed_ids(&list), ["m", "x"], "{list}");
    assert_eq!(list["data"][1]["max_tokens"], 4_096, "{list}");

    // Refreshing away the canonical card while leaving only the refresh-only
    // name still matches routing (alias resolves to absent `m` -> 404).
    assert!(registry.refresh_models(&local, vec![ModelCard::new("x").with_context_length(8_192)],));
    assert_eq!(
        retrieve_model_with(&registry, &anthropic, "x", rid())
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
}

/// BYOK discovery reads zero metadata from opposite-family external workers and
/// skips external workers that are not Ready.
#[tokio::test]
async fn byok_discovery_skips_opposite_family_and_unhealthy_external_workers() {
    use smg_worker::worker::WorkerStatus;

    use crate::routers::common::snapshot::test_support::counted;

    let reads = Arc::new(AtomicUsize::new(0));
    let registry = WorkerRegistry::new();
    registry.batch_membership(513, || {
        register_worker(
            &registry,
            "http://local.invalid:8000",
            vec![ModelCard::new("m")],
        );
        for index in 0..512 {
            let mut spec = WorkerSpec::new(format!("https://anthropic-{index}.invalid"));
            spec.runtime_type = RuntimeType::External;
            spec.provider = Some(ProviderType::Anthropic);
            let worker = BasicWorkerBuilder::from_spec(spec)
                .health_config(no_health_check())
                .build();
            registry
                .register(counted(worker, Arc::clone(&reads)))
                .expect("register anthropic external");
        }
    });

    reads.store(0, Ordering::SeqCst);
    let mut openai_byok = HeaderMap::new();
    openai_byok.insert(header::AUTHORIZATION, "Bearer caller-key".parse().unwrap());
    let resp = list_models_with(
        &registry,
        &http_client(),
        &AuthConfig::with_tenant_keys(None, &[]),
        &openai_byok,
        None,
        rid(),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "OpenAI BYOK must not inspect Anthropic external workers"
    );

    // Symmetrically, an Anthropic BYOK request inspects zero OpenAI external workers.
    let openai_reads = Arc::new(AtomicUsize::new(0));
    let openai_only = WorkerRegistry::new();
    openai_only.batch_membership(65, || {
        register_worker(
            &openai_only,
            "http://local.invalid:8000",
            vec![ModelCard::new("m")],
        );
        for index in 0..64 {
            let mut spec = WorkerSpec::new(format!("https://openai-{index}.invalid"));
            spec.runtime_type = RuntimeType::External;
            spec.provider = Some(ProviderType::OpenAI);
            let worker = BasicWorkerBuilder::from_spec(spec)
                .health_config(no_health_check())
                .build();
            openai_only
                .register(counted(worker, Arc::clone(&openai_reads)))
                .expect("register openai external");
        }
    });
    openai_reads.store(0, Ordering::SeqCst);
    let mut anthropic_byok = HeaderMap::new();
    anthropic_byok.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    anthropic_byok.insert("x-api-key", HeaderValue::from_static("caller-key"));
    let resp = list_models_with(
        &openai_only,
        &http_client(),
        &AuthConfig::with_tenant_keys(None, &[]),
        &anthropic_byok,
        None,
        rid(),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        openai_reads.load(Ordering::SeqCst),
        0,
        "Anthropic BYOK must not inspect OpenAI external workers"
    );

    // An unhealthy same-family external worker is skipped live after transition_status.
    let (upstream_url, seen) = recording_provider("open").await;
    let healthy_reg = WorkerRegistry::new();
    register_worker(
        &healthy_reg,
        "http://local.invalid:8000",
        vec![ModelCard::new("local-only")],
    );
    let ext_id = healthy_reg
        .register(external_worker(serde_json::json!({
            "url": upstream_url,
            "runtime_type": "external",
            "provider": "openai"
        })))
        .expect("register openai external");
    healthy_reg.transition_status(&ext_id, WorkerStatus::NotReady);

    let fallback = json_of(
        list_models_with(
            &healthy_reg,
            &http_client(),
            &AuthConfig::with_tenant_keys(None, &[]),
            &openai_byok,
            None,
            rid(),
        )
        .await,
    )
    .await;
    assert!(
        seen.lock().unwrap().is_empty(),
        "unhealthy upstream was contacted"
    );
    assert_eq!(listed_ids(&fallback), ["local-only"], "{fallback}");
}
