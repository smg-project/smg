use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use axum::http::{Request, StatusCode, Uri};
use futures::FutureExt;
use openai_protocol::worker::WorkerSpec;
use smg_worker::{
    identity::basic::{BasicWorker, RuntimeType, Worker, WorkerType},
    test_support::no_health_check,
};

use super::*;
use crate::{
    config::types::TenantApiKeyEntry,
    middleware::test_support::json_of,
    routers::{common::snapshot::test_support::counted, grpc::backend_client::BasicWorkerBuilder},
    server::http_client,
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

/// A name a batch registers a self-hosted model under is listed once and retrieved as that model
/// while the batch holds it back and once it publishes it: a name one or two cards claimed as an
/// alias, and a name an external worker's refreshed catalogue shows.
#[tokio::test]
async fn a_name_a_batch_registers_a_model_under_answers_it_throughout() {
    for (claimants, refreshed) in [
        (vec!["base"], false),
        (vec!["base", "other"], false),
        (vec!["base"], true),
    ] {
        let cards = claimants
            .iter()
            .map(|&id| {
                let mut card = ModelCard::new(id);
                card.aliases = vec!["m".to_owned()];
                card
            })
            .collect();
        let registry = registry_with(cards);
        if refreshed {
            let external: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://external.invalid:8000")
                    .runtime_type(RuntimeType::External)
                    .models(vec![ModelCard::new("e")])
                    .health_config(no_health_check())
                    .build(),
            );
            registry.register(Arc::clone(&external));
            assert!(registry.refresh_models(&external, vec![ModelCard::new("m")]));
        }
        let page = Default::default();
        let list = || registry_models_response(&registry, ModelShape::OpenAi, &page, rid());

        let (found, listed) = registry.batch_membership(2, || {
            register_worker(
                &registry,
                "http://second.invalid:8000",
                vec![ModelCard::new("m")],
            );
            let found =
                retrieve_model_with(&registry, &HeaderMap::new(), "m", rid()).now_or_never();
            (found, list().now_or_never())
        });
        let during = (
            found.expect("an answer without waiting"),
            listed.expect("a list without waiting"),
        );
        let after = (
            retrieve_model_with(&registry, &HeaderMap::new(), "m", rid()).await,
            list().await,
        );
        let mut orders = Vec::new();
        for (when, (found, listed)) in [("during", during), ("after", after)] {
            let case = format!("{when} the batch, {claimants:?}, refreshed: {refreshed}");
            assert_eq!(json_of(found).await["id"], "m", "{case}");
            let listed = json_of(listed).await;
            let ids: Vec<String> = listed_ids(&listed).into_iter().map(str::to_owned).collect();
            assert_eq!(
                ids.iter().filter(|&id| id == "m").count(),
                1,
                "{case}: {listed}"
            );
            orders.push(ids);
        }
        assert_eq!(
            orders[0], orders[1],
            "{claimants:?}, refreshed: {refreshed}"
        );
    }
}

/// Every card the list shows is the card its id retrieves: after a refresh renames a self-hosted
/// model, and where replicas register different cards of one id.
#[tokio::test]
async fn every_listed_card_is_the_card_its_id_retrieves() {
    let renamed = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://renamed.invalid:8000")
            .models(vec![ModelCard::new("qwen")])
            .health_config(no_health_check())
            .build(),
    );
    renamed.register(Arc::clone(&worker)).expect("register");
    assert!(renamed.refresh_models(&worker, vec![ModelCard::new("llama")]));
    let replicas = WorkerRegistry::new();
    for replica in 1..=8u32 {
        let mut card = ModelCard::new("m").with_context_length(1_024 * replica);
        if replica == 2 {
            card = card.with_alias("x");
        }
        register_worker(
            &replicas,
            &format!("http://replica-{replica}.invalid:8000"),
            vec![card],
        );
    }

    // The Messages shape shows each card's context length, which the replicas' cards differ by.
    let page = Default::default();
    let mut messages = HeaderMap::new();
    messages.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    for (case, registry, wanted) in [
        ("renamed", renamed, &["llama"][..]),
        ("replicas", replicas, &["m", "x"][..]),
    ] {
        let listed = registry_models_response(&registry, ModelShape::Anthropic, &page, rid()).await;
        let listed = json_of(listed).await;
        assert_eq!(listed_ids(&listed), wanted, "{case}");
        for entry in listed["data"].as_array().expect("a list") {
            let id = entry["id"].as_str().expect("an id");
            let mut found =
                json_of(retrieve_model_with(&registry, &messages, id, rid()).await).await;
            // The alias retrieves its model's card under the model's id.
            if id == "x" {
                assert_eq!(found["id"], "m", "{case}");
                found["id"] = Value::from(id);
                found["display_name"] = Value::from(id);
            }
            assert_eq!(found, *entry, "{case}: {id}");
        }
    }
}

/// A list read from a fleet captured before a replacement made a model id or contested alias
/// resolve to another card still lists that name with the card retrieval answers it with, not
/// the captured fleet's stale card.
#[tokio::test]
async fn an_id_a_replacement_makes_an_alias_is_listed_from_the_captured_fleet() {
    for (case, captured_cards, wanted) in [
        (
            "canonical shadowed alias",
            vec![
                ModelCard::new("x").with_context_length(4_096),
                ModelCard::new("b")
                    .with_alias("x")
                    .with_context_length(32_768),
            ],
            vec![("b", Some(32_768)), ("x", Some(4_096))],
        ),
        (
            "contested alias handoff",
            vec![
                ModelCard::new("a")
                    .with_alias("x")
                    .with_context_length(4_096),
                ModelCard::new("b")
                    .with_alias("x")
                    .with_context_length(32_768),
            ],
            vec![("a", Some(4_096)), ("b", Some(32_768)), ("x", Some(4_096))],
        ),
    ] {
        let registry = registry_with(captured_cards);
        let captured = registry.global_generation();
        registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new("http://internal.invalid:8000")
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("b")
                    .with_alias("x")
                    .with_context_length(4_096)])
                .health_config(no_health_check())
                .build(),
        ));

        let mut messages = HeaderMap::new();
        messages.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        let found = json_of(retrieve_model_with(&registry, &messages, "x", rid()).await).await;
        assert_eq!(found["id"], "b", "{case}");
        assert_eq!(found["max_input_tokens"], 4_096, "{case}");
        let listed: Vec<(String, Option<u32>)> = listed_cards(&registry, captured.routing())
            .into_iter()
            .map(|card| (card.id, card.context_length))
            .collect();
        let wanted: Vec<(String, Option<u32>)> = wanted
            .into_iter()
            .map(|(id, limit)| (id.to_owned(), limit))
            .collect();
        assert_eq!(listed, wanted, "{case}");
    }
}

/// Replacing an aliased model in a batch or via in-place refresh never makes listing advertise a
/// stale context limit that disagrees with retrieval.
#[tokio::test]
async fn a_batch_or_refresh_replacing_an_aliased_model_lists_the_limit_it_retrieves() {
    let mut messages = HeaderMap::new();
    messages.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    let page = Default::default();

    let registry = WorkerRegistry::new();
    register_worker(
        &registry,
        "http://first.invalid:8000",
        vec![ModelCard::new("m")
            .with_alias("x")
            .with_context_length(32_768)],
    );
    let (retrieved, listed) = registry.batch_membership(2, || {
        register_worker(
            &registry,
            "http://second.invalid:8000",
            vec![ModelCard::new("m")
                .with_alias("x")
                .with_context_length(4_096)],
        );
        assert!(registry
            .remove_by_url("http://first.invalid:8000")
            .is_some());
        (
            retrieve_model_with(&registry, &messages, "x", rid())
                .now_or_never()
                .expect("retrieve without waiting"),
            registry_models_response(&registry, ModelShape::Anthropic, &page, rid())
                .now_or_never()
                .expect("list without waiting"),
        )
    });
    let retrieved = json_of(retrieved).await;
    let listed = json_of(listed).await;
    let listed_x = listed["data"]
        .as_array()
        .expect("data")
        .iter()
        .find(|entry| entry["id"] == "x")
        .expect("x listed");
    assert_eq!(retrieved["max_input_tokens"], 4_096);
    assert_eq!(listed_x["max_input_tokens"], 4_096);

    let refreshed = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://refresh.invalid:8000")
            .models(vec![ModelCard::new("m")
                .with_alias("x")
                .with_context_length(32_768)])
            .health_config(no_health_check())
            .build(),
    );
    refreshed.register(Arc::clone(&worker)).expect("register");
    let captured = refreshed.global_generation();
    assert!(refreshed.refresh_models(
        &worker,
        vec![ModelCard::new("m")
            .with_alias("x")
            .with_context_length(4_096)]
    ));
    let from_captured: Vec<(String, Option<u32>)> = listed_cards(&refreshed, captured.routing())
        .into_iter()
        .map(|card| (card.id, card.context_length))
        .collect();
    assert_eq!(
        from_captured,
        [
            ("m".to_owned(), Some(32_768)),
            ("x".to_owned(), Some(4_096)),
        ]
    );
    let from_current: Vec<(String, Option<u32>)> =
        listed_cards(&refreshed, refreshed.global_generation().routing())
            .into_iter()
            .map(|card| (card.id, card.context_length))
            .collect();
    assert_eq!(
        from_current,
        [("m".to_owned(), Some(4_096)), ("x".to_owned(), Some(4_096)),]
    );
}

/// A model's alias card follows its live workers across replacements: when an alias moves to a
/// replaced or brand-new model, or is promoted to a canonical id while the old target's limit
/// rises, listing from a captured fleet matches live retrieval.
#[test]
fn an_alias_card_is_read_again_once_its_models_workers_change() {
    let cards_of = |registry: &WorkerRegistry, captured: &RoutingSnapshot| {
        listed_cards(registry, captured)
            .into_iter()
            .map(|card| (card.id, card.context_length))
            .collect::<Vec<_>>()
    };

    // Case 1: replacement drops m's limit from 32,768 to 4,096 and moves y onto m.
    let registry = registry_with(vec![
        ModelCard::new("m")
            .with_alias("x")
            .with_context_length(32_768),
        ModelCard::new("n")
            .with_alias("y")
            .with_context_length(4_096),
    ]);
    let captured = registry.global_generation();
    let Answer::Alias {
        card: Some(before), ..
    } = answer(&registry, captured.routing().served_cards(), "x")
    else {
        panic!("x resolves to m before replacement");
    };
    assert_eq!(before.context_length, Some(32_768));
    registry.register_or_replace(Arc::new(
        BasicWorkerBuilder::new("http://internal.invalid:8000")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("m")
                .with_alias("x")
                .with_alias("y")
                .with_context_length(4_096)])
            .health_config(no_health_check())
            .build(),
    ));
    let Answer::Alias {
        card: Some(after), ..
    } = answer(&registry, captured.routing().served_cards(), "y")
    else {
        panic!("y resolves to m after replacement");
    };
    assert_eq!(after.context_length, Some(4_096));
    assert_eq!(
        cards_of(&registry, captured.routing()),
        [
            ("m".to_owned(), Some(32_768)),
            ("n".to_owned(), Some(4_096)),
            ("x".to_owned(), Some(4_096)),
            ("y".to_owned(), Some(4_096)),
        ]
    );

    // Case 2: replacement promotes alias y to canonical y@4096 while raising m to 32,768.
    let promoted = registry_with(vec![ModelCard::new("m")
        .with_alias("x")
        .with_alias("y")
        .with_context_length(4_096)]);
    let captured = promoted.global_generation();
    promoted.register_or_replace(Arc::new(
        BasicWorkerBuilder::new("http://internal.invalid:8000")
            .worker_type(WorkerType::Regular)
            .models(vec![
                ModelCard::new("y").with_context_length(4_096),
                ModelCard::new("m")
                    .with_alias("x")
                    .with_context_length(32_768),
            ])
            .health_config(no_health_check())
            .build(),
    ));
    assert_eq!(
        cards_of(&promoted, captured.routing()),
        [
            ("m".to_owned(), Some(4_096)),
            ("y".to_owned(), Some(4_096)),
            ("x".to_owned(), Some(32_768)),
        ]
    );
}

/// An alias that only an external card declares retrieves the card its model does, whichever of
/// the model's self-hosted workers registered first.
#[tokio::test]
async fn an_alias_retrieves_the_card_its_model_retrieves() {
    let registry = WorkerRegistry::new();
    registry.register(external_worker(serde_json::json!({
        "url": "https://api.openai.com",
        "runtime_type": "external",
        "models": [{"id": "m", "aliases": ["x"]}],
    })));
    for url in ["http://local-1.invalid:8000", "http://local-2.invalid:8000"] {
        register_worker(&registry, url, vec![ModelCard::new("q")]);
    }
    let local_order: Vec<String> = registry
        .global_generation()
        .routing()
        .members()
        .iter()
        .filter(|w| w.metadata().spec.runtime_type != RuntimeType::External)
        .map(|w| w.url().to_owned())
        .collect();
    assert_eq!(local_order.len(), 2);

    // Replace in place (preserving DashMap fleet order) while entering `m`'s model index in the
    // opposite order so fleet-first (8,192) and index-first (4,096) are deterministically distinct.
    let replace = |url: &str, limit: u32| {
        registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("m").with_context_length(limit)])
                .health_config(no_health_check())
                .build(),
        ));
    };
    replace(&local_order[1], 4_096);
    replace(&local_order[0], 8_192);
    let first_indexed = registry
        .model_generation("m")
        .expect("model")
        .routing()
        .self_hosted_card("m")
        .expect("card")
        .context_length;
    assert_eq!(first_indexed, Some(4_096));

    // The Messages shape shows each card's context length, which the replicas' cards differ by.
    let mut headers = HeaderMap::new();
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    let model = json_of(retrieve_model_with(&registry, &headers, "m", rid()).await).await;
    let alias = json_of(retrieve_model_with(&registry, &headers, "x", rid()).await).await;
    assert_eq!(model["max_input_tokens"], 8_192);
    assert_eq!(alias, model);
}

/// Alias lookup and listing do not scan replicas even when every replica has a distinct context
/// limit.
#[tokio::test]
async fn an_alias_lookup_reads_no_replica_when_limits_differ() {
    async fn reads_of_lookup_and_list(fleet: u16) -> usize {
        let registry = WorkerRegistry::new();
        let reads = Arc::new(AtomicUsize::new(0));
        for port in 20000..20000 + fleet {
            let inner = BasicWorkerBuilder::new(format!("http://127.0.0.1:{port}"))
                .models(vec![ModelCard::new("m")
                    .with_alias("alias")
                    .with_context_length(u32::from(port))])
                .health_config(no_health_check())
                .build();
            registry
                .register(counted(inner, Arc::clone(&reads)))
                .expect("register");
        }
        reads.store(0, Ordering::Relaxed);
        let mut headers = HeaderMap::new();
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        let model = json_of(retrieve_model_with(&registry, &headers, "m", rid()).await).await;
        let alias = json_of(retrieve_model_with(&registry, &headers, "alias", rid()).await).await;
        assert_eq!(alias, model);
        let listed =
            registry_models_response(&registry, ModelShape::Anthropic, &Default::default(), rid())
                .await;
        assert_eq!(listed.status(), StatusCode::OK);
        reads.load(Ordering::Relaxed)
    }

    assert_eq!(reads_of_lookup_and_list(8).await, 0);
    assert_eq!(reads_of_lookup_and_list(512).await, 0);
}

/// An alias the registry dropped when a model took its name stays dropped once that model goes.
#[tokio::test]
async fn an_alias_a_removed_model_shadowed_answers_no_card() {
    let mut base = ModelCard::new("base");
    base.aliases = vec!["m".to_owned()];
    let registry = registry_with(vec![base]);
    register_worker(
        &registry,
        "http://second.invalid:8000",
        vec![ModelCard::new("m")],
    );
    assert!(registry
        .remove_by_url("http://second.invalid:8000")
        .is_some());

    let found = retrieve_model_with(&registry, &HeaderMap::new(), "m", rid()).await;
    assert_eq!(found.status(), StatusCode::NOT_FOUND);
}

/// Alias `x` passes from external `a` to external `b` while the batch removes the local `b`, which
/// declares `x` too in the second case. The list shows `x` exactly while `x` retrieves.
#[tokio::test]
async fn an_alias_handed_on_in_a_removal_batch_answers_no_removed_card() {
    for local_aliases in [vec![], vec!["x".to_owned()]] {
        let registry = WorkerRegistry::new();
        for (url, id) in [
            ("http://a.invalid:8000", "a"),
            ("http://b.invalid:8000", "b"),
        ] {
            registry.register(external_worker(serde_json::json!({
                "url": url,
                "runtime_type": "external",
                "models": [{"id": id, "aliases": ["x"]}],
            })));
        }
        let mut local = ModelCard::new("b");
        local.aliases.clone_from(&local_aliases);
        register_worker(&registry, "http://local-b.invalid:8000", vec![local]);
        let headers = HeaderMap::new();
        let page = Default::default();
        let retrieve = || retrieve_model_with(&registry, &headers, "x", rid());
        let list = || registry_models_response(&registry, ModelShape::OpenAi, &page, rid());

        let before = (retrieve().await, list().await);
        let during = registry.batch_membership(2, || {
            assert!(registry
                .remove_by_url("http://local-b.invalid:8000")
                .is_some());
            assert!(registry.remove_by_url("http://a.invalid:8000").is_some());
            (
                retrieve()
                    .now_or_never()
                    .expect("an answer without waiting"),
                list().now_or_never().expect("a list without waiting"),
            )
        });
        let after = (retrieve().await, list().await);
        let mut found = Vec::new();
        for (when, (retrieved, listed)) in
            [("before", before), ("during", during), ("after", after)]
        {
            let listed = json_of(listed).await;
            let shows_x = listed["data"]
                .as_array()
                .is_some_and(|data| data.iter().any(|entry| entry["id"] == "x"));
            let case = format!("{when} the batch, local aliases {local_aliases:?}: {listed}");
            assert_eq!(shows_x, retrieved.status() == StatusCode::OK, "{case}");
            found.push(retrieved.status());
        }
        if local_aliases.is_empty() {
            assert_eq!(found, [StatusCode::NOT_FOUND; 3]);
        }
    }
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

/// What one lookup and two listings read of the workers does not grow with
/// the fleet.
#[tokio::test]
async fn the_models_endpoints_read_the_served_cards_not_the_fleet() {
    async fn reads_of_one_lookup_and_two_listings(fleet: u16) -> usize {
        let registry = WorkerRegistry::new();
        let reads = Arc::new(AtomicUsize::new(0));
        for port in 20000..20000 + fleet {
            let inner = BasicWorkerBuilder::new(format!("http://127.0.0.1:{port}"))
                .models(vec![ModelCard::new("m").with_alias("alias")])
                .health_config(no_health_check())
                .build();
            registry
                .register(counted(inner, Arc::clone(&reads)))
                .expect("register");
        }
        reads.store(0, Ordering::Relaxed);
        let found = retrieve_model_with(&registry, &HeaderMap::new(), "alias", rid()).await;
        assert_eq!(json_of(found).await["id"], "m");
        let auth = AuthConfig::with_tenant_keys(None, &[]);
        let listed = list_models_with(
            &registry,
            &http_client(),
            &auth,
            &HeaderMap::new(),
            None,
            rid(),
        )
        .await;
        let body = json_of(listed).await;
        assert_eq!(body["data"][0]["id"], "m");
        assert_eq!(body["data"][1]["id"], "alias");
        let mut caller = HeaderMap::new();
        caller.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer sk-caller"),
        );
        let listed = list_models_with(&registry, &http_client(), &auth, &caller, None, rid()).await;
        assert_eq!(listed.status(), StatusCode::OK);
        reads.load(Ordering::Relaxed)
    }

    assert_eq!(
        reads_of_one_lookup_and_two_listings(512).await,
        reads_of_one_lookup_and_two_listings(8).await
    );
}

/// A lookup of a model a cardless self-hosted worker serves reads none of the
/// model's external replicas, however many it has.
#[tokio::test]
async fn a_lookup_reads_no_external_replica_beside_a_cardless_self_hosted_worker() {
    async fn reads_of_one_lookup(replicas: u16) -> usize {
        let registry = WorkerRegistry::new();
        let reads = Arc::new(AtomicUsize::new(0));
        let cardless = BasicWorkerBuilder::new("http://127.0.0.1:19999")
            .label("model_id", "m")
            .health_config(no_health_check())
            .build();
        registry
            .register(counted(cardless, Arc::clone(&reads)))
            .expect("register");
        for port in 20000..20000 + replicas {
            let inner = BasicWorkerBuilder::new(format!("http://127.0.0.1:{port}"))
                .runtime_type(RuntimeType::External)
                .models(vec![ModelCard::new("m")])
                .health_config(no_health_check())
                .build();
            registry
                .register(counted(inner, Arc::clone(&reads)))
                .expect("register");
        }
        reads.store(0, Ordering::Relaxed);
        let found = retrieve_model_with(&registry, &HeaderMap::new(), "m", rid()).await;
        assert_eq!(found.status(), StatusCode::NOT_FOUND);
        reads.load(Ordering::Relaxed)
    }

    assert_eq!(reads_of_one_lookup(512).await, reads_of_one_lookup(8).await);
}

/// A lookup of an alias two external models claim reads none of the
/// winner's replicas, however many it has.
#[tokio::test]
async fn a_contested_external_alias_reads_no_replica() {
    async fn reads_of_one_lookup(fleet: u16) -> usize {
        let registry = WorkerRegistry::new();
        let reads = Arc::new(AtomicUsize::new(0));
        for port in 20000..20000 + fleet {
            // `e1` registers first and keeps the alias.
            let id = if port == 20000 + fleet - 1 {
                "e2"
            } else {
                "e1"
            };
            let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
                "url": format!("http://127.0.0.1:{port}"),
                "runtime_type": "external",
                "provider": "openai",
                "models": [{"id": id, "aliases": ["x"]}],
            }))
            .expect("worker spec");
            let inner = BasicWorkerBuilder::from_spec(spec)
                .health_config(no_health_check())
                .build();
            registry
                .register(counted(inner, Arc::clone(&reads)))
                .expect("register");
        }
        reads.store(0, Ordering::Relaxed);
        let found = retrieve_model_with(&registry, &HeaderMap::new(), "x", rid()).await;
        assert_eq!(found.status(), StatusCode::NOT_FOUND);
        reads.load(Ordering::Relaxed)
    }

    assert_eq!(reads_of_one_lookup(512).await, reads_of_one_lookup(8).await);
}

/// What one listing of the registered external inventory reads of the
/// workers does not grow with the fleet.
#[tokio::test]
async fn the_external_inventory_reads_the_published_cards_not_the_fleet() {
    async fn reads_of_one_listing(fleet: u16) -> usize {
        let registry = WorkerRegistry::new();
        let reads = Arc::new(AtomicUsize::new(0));
        for port in 20000..20000 + fleet {
            let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
                "url": format!("http://127.0.0.1:{port}"),
                "runtime_type": "external",
                "provider": "openai",
                "models": [{"id": "e"}],
            }))
            .expect("worker spec");
            let inner = BasicWorkerBuilder::from_spec(spec)
                .health_config(no_health_check())
                .build();
            registry
                .register(counted(inner, Arc::clone(&reads)))
                .expect("register");
        }
        reads.store(0, Ordering::Relaxed);
        let auth = AuthConfig::with_tenant_keys(Some("gateway-key".to_owned()), &[]);
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer gateway-key"),
        );
        let listed = list_models_with(
            &registry,
            &http_client(),
            &auth,
            &headers,
            Some("include_external=true"),
            rid(),
        )
        .await;
        let body = json_of(listed).await;
        assert_eq!(body["data"].as_array().map(Vec::len), Some(1), "{body}");
        assert_eq!(body["data"][0]["id"], "e");
        reads.load(Ordering::Relaxed)
    }

    assert_eq!(
        reads_of_one_listing(512).await,
        reads_of_one_listing(8).await
    );
}

type GenHook = Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>;

struct HookedWorker {
    inner: BasicWorker,
    on_generation: GenHook,
    on_any_model: GenHook,
}

impl std::fmt::Debug for HookedWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HookedWorker")
            .field("inner", &self.inner)
            .finish()
    }
}

mod hooked_worker_impl {
    use std::any::Any;

    use async_trait::async_trait;
    use openai_protocol::worker::WorkerStatus;
    use smg_worker::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{
            basic::{ConnectionMode, Worker, WorkerMetadata, WorkerType},
            error::WorkerResult,
        },
    };

    use super::{Arc, HookedWorker, ModelCard};

    #[async_trait]
    impl Worker for HookedWorker {
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        fn models_generation(&self) -> u64 {
            let hook = self.on_generation.lock().expect("hook lock").take();
            if let Some(hook) = hook {
                hook();
            }
            self.inner.models_generation()
        }
        fn any_model(&self, pick: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
            let hook = self.on_any_model.lock().expect("hook lock").take();
            if let Some(hook) = hook {
                hook();
            }
            self.inner.any_model(pick)
        }
        fn set_models(&self, models: Vec<ModelCard>) {
            self.inner.set_models(models);
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }
}

/// Fast-path `holds_self_hosted` hits and retries both revalidate the alias binding after
/// selecting the card so a concurrent promotion cannot expose the former target's context limit.
#[tokio::test]
async fn an_alias_fast_path_and_retry_revalidate_after_card_selection() {
    let hooked = |url: &str, cards: Vec<ModelCard>, on_generation: GenHook| -> Arc<dyn Worker> {
        Arc::new(HookedWorker {
            inner: BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(cards)
                .health_config(no_health_check())
                .build(),
            on_generation,
            on_any_model: Arc::new(Mutex::new(None)),
        })
    };

    let mut messages = HeaderMap::new();
    messages.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));

    // Fast path via retrieve_model_with: promotion during holds_self_hosted must revalidate.
    let registry = Arc::new(WorkerRegistry::new());
    let hook: GenHook = Arc::new(Mutex::new(None));
    registry.register_or_replace(hooked(
        "http://fast.invalid:8000",
        vec![ModelCard::new("m")
            .with_alias("y")
            .with_context_length(32_768)],
        Arc::clone(&hook),
    ));
    *hook.lock().expect("lock") = Some(Box::new({
        let registry = Arc::clone(&registry);
        move || {
            registry.register_or_replace(Arc::new(
                BasicWorkerBuilder::new("http://fast.invalid:8000")
                    .worker_type(WorkerType::Regular)
                    .models(vec![
                        ModelCard::new("y").with_context_length(4_096),
                        ModelCard::new("m").with_context_length(32_768),
                    ])
                    .health_config(no_health_check())
                    .build(),
            ));
        }
    }));
    let found = json_of(retrieve_model_with(&registry, &messages, "y", rid()).await).await;
    assert_eq!(found["id"], "y", "fast path must revalidate promoted alias");
    assert_eq!(found["max_input_tokens"], 4_096);

    // Fast path via listed_cards: promotion during alias lookup lists canonical y@4096.
    let listed_registry = Arc::new(WorkerRegistry::new());
    let listed_hook: GenHook = Arc::new(Mutex::new(None));
    listed_registry.register_or_replace(hooked(
        "http://list.invalid:8000",
        vec![ModelCard::new("m")
            .with_alias("y")
            .with_context_length(32_768)],
        Arc::clone(&listed_hook),
    ));
    *listed_hook.lock().expect("lock") = Some(Box::new({
        let listed_registry = Arc::clone(&listed_registry);
        move || {
            listed_registry.register_or_replace(Arc::new(
                BasicWorkerBuilder::new("http://list.invalid:8000")
                    .worker_type(WorkerType::Regular)
                    .models(vec![
                        ModelCard::new("y").with_context_length(4_096),
                        ModelCard::new("m").with_context_length(32_768),
                    ])
                    .health_config(no_health_check())
                    .build(),
            ));
        }
    }));
    let listed = json_of(
        registry_models_response(
            &listed_registry,
            ModelShape::Anthropic,
            &Default::default(),
            rid(),
        )
        .await,
    )
    .await;
    let listed_y = listed["data"]
        .as_array()
        .expect("data")
        .iter()
        .find(|entry| entry["id"] == "y")
        .expect("y listed");
    assert_eq!(listed_y["max_input_tokens"], 4_096);

    // Retry path: a second rebinding/promotion during the retry must also revalidate.
    let retry_registry = Arc::new(WorkerRegistry::new());
    let hook1: GenHook = Arc::new(Mutex::new(None));
    retry_registry.register_or_replace(hooked(
        "http://retry.invalid:8000",
        vec![ModelCard::new("m")
            .with_alias("y")
            .with_context_length(16_384)],
        Arc::clone(&hook1),
    ));
    *hook1.lock().expect("lock") = Some(Box::new({
        let retry_registry = Arc::clone(&retry_registry);
        move || {
            let hook2: GenHook = Arc::new(Mutex::new(None));
            retry_registry.register_or_replace(hooked(
                "http://retry.invalid:8000",
                vec![ModelCard::new("n")
                    .with_alias("y")
                    .with_context_length(32_768)],
                Arc::clone(&hook2),
            ));
            *hook2.lock().expect("lock") = Some(Box::new({
                let retry_registry = Arc::clone(&retry_registry);
                move || {
                    retry_registry.register_or_replace(Arc::new(
                        BasicWorkerBuilder::new("http://retry.invalid:8000")
                            .worker_type(WorkerType::Regular)
                            .models(vec![
                                ModelCard::new("y").with_context_length(4_096),
                                ModelCard::new("n").with_context_length(32_768),
                            ])
                            .health_config(no_health_check())
                            .build(),
                    ));
                }
            }));
        }
    }));
    let retried = json_of(retrieve_model_with(&retry_registry, &messages, "y", rid()).await).await;
    assert_eq!(retried["id"], "y", "retry path must also revalidate");
    assert_eq!(retried["max_input_tokens"], 4_096);
}

/// When a fleet-first worker refreshed from another model publishes the same card as an indexed
/// replica B, aliases of that model still validate against B and match the canonical lookup.
#[tokio::test]
async fn an_alias_matches_its_model_when_a_refreshed_worker_shares_a_replicas_card() {
    for refreshed_card in [
        ModelCard::new("m")
            .with_alias("x")
            .with_context_length(4_096),
        ModelCard::new("m").with_context_length(4_096),
    ] {
        let registry = WorkerRegistry::new();
        for url in [
            "http://w-1.invalid:8000",
            "http://w-2.invalid:8000",
            "http://w-3.invalid:8000",
        ] {
            register_worker(&registry, url, vec![ModelCard::new("q")]);
        }
        let fleet_urls: Vec<String> = registry
            .global_generation()
            .routing()
            .members()
            .iter()
            .map(|w| w.url().to_owned())
            .collect();
        let (url_c, url_a, url_b) = (&fleet_urls[0], &fleet_urls[1], &fleet_urls[2]);

        let replace = |url: &str, card: ModelCard| {
            registry.register_or_replace(Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .models(vec![card])
                    .health_config(no_health_check())
                    .build(),
            ));
        };
        replace(url_a, ModelCard::new("m").with_context_length(32_768));
        replace(
            url_b,
            ModelCard::new("m")
                .with_alias("x")
                .with_context_length(4_096),
        );
        let worker_c = registry.get_by_url(url_c).expect("worker c");
        assert!(registry.refresh_models(&worker_c, vec![refreshed_card.clone()]));

        let mut headers = HeaderMap::new();
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        let model = json_of(retrieve_model_with(&registry, &headers, "m", rid()).await).await;
        let alias = json_of(retrieve_model_with(&registry, &headers, "x", rid()).await).await;
        assert_eq!(model["max_input_tokens"], 4_096);
        assert_eq!(alias, model, "{refreshed_card:?}");
    }
}

/// A surviving replica of a superseded fleet-first card must not validate that stale card for a
/// newly bound alias when the current fleet already serves a replacement card.
#[tokio::test]
async fn a_surviving_replica_cannot_validate_a_superseded_card_for_a_newly_bound_alias() {
    let registry = WorkerRegistry::new();
    for url in [
        "http://w-0.invalid:8000",
        "http://w-1.invalid:8000",
        "http://w-2.invalid:8000",
    ] {
        register_worker(&registry, url, vec![ModelCard::new("q")]);
    }
    let fleet_urls: Vec<String> = registry
        .global_generation()
        .routing()
        .members()
        .iter()
        .map(|w| w.url().to_owned())
        .collect();
    let (url_replaced, url_index_first, url_surviving) =
        (&fleet_urls[0], &fleet_urls[1], &fleet_urls[2]);

    let replace = |url: &str, cards: Vec<ModelCard>| {
        registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(cards)
                .health_config(no_health_check())
                .build(),
        ));
    };
    replace(
        url_index_first,
        vec![ModelCard::new("b").with_context_length(4_096)],
    );
    replace(
        url_surviving,
        vec![ModelCard::new("b").with_context_length(32_768)],
    );
    replace(
        url_replaced,
        vec![
            ModelCard::new("x").with_context_length(4_096),
            ModelCard::new("b")
                .with_alias("x")
                .with_context_length(32_768),
        ],
    );

    let captured = registry.global_generation();
    assert_eq!(
        captured
            .routing()
            .served_cards()
            .card("b")
            .and_then(|c| c.context_length),
        Some(32_768)
    );

    replace(
        url_replaced,
        vec![ModelCard::new("b")
            .with_alias("x")
            .with_context_length(4_096)],
    );

    let mut messages = HeaderMap::new();
    messages.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    let retrieved = json_of(retrieve_model_with(&registry, &messages, "x", rid()).await).await;
    assert_eq!(retrieved["id"], "b");
    assert_eq!(retrieved["max_input_tokens"], 4_096);

    let listed = listed_cards(&registry, captured.routing());
    let listed_x = listed
        .iter()
        .find(|card| card.id == "x")
        .expect("x must stay listed");
    assert_eq!(
        listed_x.context_length,
        Some(4_096),
        "listing must match retrieval instead of validating the stale 32,768 card via surviving replica"
    );
}

/// When alias revalidation lands in the window where `resolve_model_alias` transiently returns
/// `None` and the alias hands off to another owner before returning a canonical miss, both
/// retrieval and listing must retry with the new target instead of returning 404 or omitting it.
#[tokio::test]
async fn a_contested_alias_handoff_recovers_before_returning_a_canonical_miss() {
    let hooked = |url: &str,
                  cards: Vec<ModelCard>,
                  on_generation: GenHook,
                  on_any_model: GenHook|
     -> Arc<dyn Worker> {
        Arc::new(HookedWorker {
            inner: BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(cards)
                .health_config(no_health_check())
                .build(),
            on_generation,
            on_any_model,
        })
    };

    let mut messages = HeaderMap::new();
    messages.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));

    for via_listing in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let hook1: GenHook = Arc::new(Mutex::new(None));
        let hook2: GenHook = Arc::new(Mutex::new(None));
        registry.register_or_replace(hooked(
            "http://m.invalid:8000",
            vec![ModelCard::new("m")
                .with_alias("x")
                .with_context_length(4_096)],
            Arc::clone(&hook1),
            Arc::new(Mutex::new(None)),
        ));
        *hook1.lock().expect("lock") = Some(Box::new({
            let registry = Arc::clone(&registry);
            let hook2 = Arc::clone(&hook2);
            move || {
                assert!(registry.remove_by_url("http://m.invalid:8000").is_some());
                let mid = hooked(
                    "http://mid.invalid:8000",
                    vec![ModelCard::new("x").with_context_length(4_096)],
                    Arc::new(Mutex::new(None)),
                    Arc::clone(&hook2),
                );
                registry.register(Arc::clone(&mid)).expect("register mid");
                *hook2.lock().expect("lock") = Some(Box::new({
                    let registry = Arc::clone(&registry);
                    move || {
                        assert!(registry.remove_by_url("http://mid.invalid:8000").is_some());
                        // Simulate `model_generation("x")` reaching `n`'s cards where no card has
                        // literal id `"x"`, while `resolve_model_alias("x")` now points to `"n"`.
                        mid.set_models(vec![ModelCard::new("n")
                            .with_alias("x")
                            .with_context_length(8_192)]);
                        // Register `n` off the batch thread so `add_model_alias` publishes `x -> n`
                        // immediately rather than holding it until `batch_membership` exits.
                        std::thread::scope(|scope| {
                            scope.spawn(|| {
                                register_worker(
                                    &registry,
                                    "http://n.invalid:8000",
                                    vec![ModelCard::new("n")
                                        .with_alias("x")
                                        .with_context_length(8_192)],
                                );
                            });
                        });
                        assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("n"));
                    }
                }));
            }
        }));

        if via_listing {
            let listed = registry.batch_membership(2, || {
                listed_cards(&registry, registry.global_generation().routing())
            });
            let listed_x = listed
                .iter()
                .find(|card| card.id == "x")
                .expect("listing must retry alias handoff instead of dropping x");
            assert_eq!(listed_x.context_length, Some(8_192));
        } else {
            let response = registry.batch_membership(2, || {
                retrieve_model_with(&registry, &messages, "x", rid())
                    .now_or_never()
                    .expect("retrieve without waiting")
            });
            assert_eq!(
                response.status(),
                axum::http::StatusCode::OK,
                "retrieval must retry alias handoff instead of returning 404"
            );
            let found = json_of(response).await;
            assert_eq!(found["id"], "n");
            assert_eq!(found["max_input_tokens"], 8_192);
        }
    }
}

/// Between fleet publication and indexing a promoted alias as a canonical model, both retrieval
/// and listing from an earlier fleet must honor the newly published canonical card rather than
/// inheriting the former target's context limit through a surviving replica.
#[tokio::test]
async fn a_promoted_alias_honors_its_published_canonical_card_before_indexing() {
    let registry = WorkerRegistry::new();
    for url in ["http://p-0.invalid:8000", "http://p-1.invalid:8000"] {
        register_worker(&registry, url, vec![ModelCard::new("q")]);
    }
    let fleet_urls: Vec<String> = registry
        .global_generation()
        .routing()
        .members()
        .iter()
        .map(|w| w.url().to_owned())
        .collect();
    let (url_first, url_surviving) = (&fleet_urls[0], &fleet_urls[1]);

    let replace = |url: &str, cards: Vec<ModelCard>| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(cards)
                .health_config(no_health_check())
                .build(),
        );
        registry.register_or_replace(Arc::clone(&worker));
        worker
    };
    let first = replace(
        url_first,
        vec![ModelCard::new("m")
            .with_alias("x")
            .with_context_length(4_096)],
    );
    let _surviving = replace(
        url_surviving,
        vec![ModelCard::new("m").with_context_length(32_768)],
    );

    let captured = registry.global_generation();
    assert_eq!(
        captured
            .routing()
            .served_cards()
            .card("m")
            .and_then(|c| c.context_length),
        Some(4_096)
    );

    // Publish canonical x@4_096 and m@32_768 into the global fleet while `model_alias_index`
    // still maps `x -> m` and `model_index` has not yet indexed `x` (same state as between
    // `replace_as`'s fleet publication and its index update).
    assert!(registry.refresh_models(
        &first,
        vec![
            ModelCard::new("x").with_context_length(4_096),
            ModelCard::new("m").with_context_length(32_768),
        ],
    ));
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("m"));

    let mut messages = HeaderMap::new();
    messages.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    let retrieved = json_of(retrieve_model_with(&registry, &messages, "x", rid()).await).await;
    assert_eq!(
        retrieved["id"], "x",
        "retrieval must honor published canonical x before indexing"
    );
    assert_eq!(retrieved["max_input_tokens"], 4_096);

    let listed = listed_cards(&registry, captured.routing());
    let listed_x = listed
        .iter()
        .find(|card| card.id == "x")
        .expect("x must stay listed");
    assert_eq!(
        listed_x.context_length,
        Some(4_096),
        "listing must honor published canonical x@4_096 instead of former target m@32_768"
    );

    // Conversely, when canonical x is removed in a batch before fleet publish and an alias x -> m
    // is active, answer() must not return the stale pre-batch canonical card.
    let demote = Arc::new(WorkerRegistry::new());
    register_worker(
        &demote,
        "http://canon.invalid:8000",
        vec![ModelCard::new("x").with_context_length(4_096)],
    );
    let demoted = demote.batch_membership(2, || {
        assert!(demote.remove_by_url("http://canon.invalid:8000").is_some());
        // Register the alias worker off the batch thread so `x -> m` publishes while the
        // pre-batch fleet still carries removed `canon.invalid`'s canonical `x@4_096`.
        let stale_fleet = demote.global_generation();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                register_worker(
                    &demote,
                    "http://alias.invalid:8000",
                    vec![ModelCard::new("m")
                        .with_alias("x")
                        .with_context_length(8_192)],
                );
            });
        });
        assert_eq!(demote.resolve_model_alias("x").as_deref(), Some("m"));
        let response = retrieve_model_with(&demote, &messages, "x", rid())
            .now_or_never()
            .expect("retrieve without waiting");
        let cards = listed_cards(&demote, stale_fleet.routing());
        (response, cards)
    });
    let found = json_of(demoted.0).await;
    assert_eq!(found["id"], "m");
    assert_eq!(found["max_input_tokens"], 8_192);
    let listed_demoted_x = demoted
        .1
        .iter()
        .find(|card| card.id == "x")
        .expect("demoted alias x must stay listed");
    assert_eq!(listed_demoted_x.context_length, Some(8_192));
}
