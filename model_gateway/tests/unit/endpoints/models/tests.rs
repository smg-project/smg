use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use axum::http::{Request, StatusCode, Uri};
use openai_protocol::worker::{WorkerSpec, WorkerStatus};
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    test_support::no_health_check,
};

use super::*;
use crate::{
    config::types::TenantApiKeyEntry,
    middleware::test_support::{json_of, text_of},
    routers::{common::snapshot::test_support::counted, grpc::backend_client::BasicWorkerBuilder},
    server::http_client,
};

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

fn external_worker(spec: Value) -> Arc<dyn Worker> {
    let spec: WorkerSpec = serde_json::from_value(spec).unwrap();
    Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .health_config(no_health_check())
            .build(),
    )
}

#[tokio::test]
async fn a_callers_credential_reaches_the_providers_of_its_api_family_alone() {
    let (unnamed_url, seen_by_unnamed) = recording_provider("open").await;
    let (anthropic_url, seen_by_anthropic) = recording_provider("claude").await;
    let registry = WorkerRegistry::new();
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

#[tokio::test]
async fn a_callers_credential_for_models_does_not_reach_a_proxy_declared_for_another_provider() {
    let (unnamed_url, seen_by_unnamed) = recording_provider("open").await;
    let (claude_proxy_url, seen_by_claude_proxy) = recording_provider("claude").await;
    let registry = WorkerRegistry::new();
    registry.register(external_worker(serde_json::json!({
        "url": unnamed_url,
        "runtime_type": "external",
    })));
    registry.register(external_worker(serde_json::json!({
        "url": claude_proxy_url,
        "runtime_type": "external",
        "models": [{"id": "proxied-claude", "provider": "anthropic"}],
    })));
    let client = http_client();
    let gateway_auth = AuthConfig::with_tenant_keys(None, &[]);

    let mut openai_style = HeaderMap::new();
    openai_style.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer openai-caller-key"),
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
        ["authorization=Bearer openai-caller-key"]
    );
    assert!(
        seen_by_claude_proxy.lock().unwrap().is_empty(),
        "an OpenAI-style key reached the Anthropic-declared proxy: {:?}",
        seen_by_claude_proxy.lock().unwrap()
    );

    let mut messages_style = HeaderMap::new();
    messages_style.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    messages_style.insert(
        "x-api-key",
        HeaderValue::from_static("anthropic-caller-key"),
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
        *seen_by_claude_proxy.lock().unwrap(),
        ["authorization=Bearer anthropic-caller-key"]
    );
    assert_eq!(seen_by_unnamed.lock().unwrap().len(), 1);
}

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

fn rid() -> String {
    "req_test".to_owned()
}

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

fn listed_ids(body: &Value) -> Vec<&str> {
    body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap())
        .collect()
}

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
    // `get_all` order is the DashMap's, not registration order, so one of the two cards always sits
    // on the second self-hosted worker the walk visits.
    for id in ["m0", "m2"] {
        let response = retrieve_model_with(&registry, &HeaderMap::new(), id, rid()).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_of(response).await;
        assert_eq!(body["id"], id);
    }
}

fn counted_fleet(
    replicas: usize,
    reads: &Arc<AtomicUsize>,
    template_bytes: usize,
) -> WorkerRegistry {
    let template = "t".repeat(template_bytes);
    let registry = WorkerRegistry::new();
    registry.batch_membership(replicas + 1, || {
        for index in 0..replicas {
            let card = ModelCard::new("m")
                .with_display_name("Model M")
                .with_alias("m-alias")
                .with_context_length(4096)
                .with_chat_template(template.as_str());
            let replica = BasicWorkerBuilder::new(format!("http://replica-{index}.invalid:8000"))
                .worker_type(WorkerType::Regular)
                .models(vec![card])
                .health_config(no_health_check())
                .build();
            registry
                .register(counted(replica, Arc::clone(reads)))
                .expect("a replica registers");
        }
        let external = BasicWorkerBuilder::new("https://api.openai.com")
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .models(vec![
                ModelCard::new("ext").with_chat_template(template.as_str())
            ])
            .health_config(no_health_check())
            .build();
        registry
            .register(counted(external, Arc::clone(reads)))
            .expect("the external worker registers");
    });
    registry
}

struct Caller {
    client: reqwest::Client,
    auth: AuthConfig,
    openai: HeaderMap,
    anthropic: HeaderMap,
}

impl Caller {
    const ASKS: [&'static str; 6] = [
        "a model by its id",
        "a model by its alias",
        "an unknown id",
        "the list",
        "a page of the list",
        "the list with the external cards",
    ];

    fn new() -> Self {
        let mut openai = HeaderMap::new();
        openai.insert(header::AUTHORIZATION, "Bearer gateway".parse().unwrap());
        let mut anthropic = openai.clone();
        anthropic.insert("anthropic-version", "2023-06-01".parse().unwrap());
        Self {
            client: http_client(),
            auth: AuthConfig::with_tenant_keys(Some("gateway".into()), &[]),
            openai,
            anthropic,
        }
    }

    async fn ask(&self, registry: &WorkerRegistry, ask: usize) -> Response {
        let (client, auth) = (&self.client, &self.auth);
        match ask {
            0 => retrieve_model_with(registry, &self.openai, "m", rid()).await,
            1 => retrieve_model_with(registry, &self.anthropic, "m-alias", rid()).await,
            2 => retrieve_model_with(registry, &self.openai, "nope", rid()).await,
            3 => list_models_with(registry, client, auth, &self.openai, None, rid()).await,
            4 => {
                let page = Some("limit=1&after_id=m");
                list_models_with(registry, client, auth, &self.anthropic, page, rid()).await
            }
            _ => {
                let opt_in = Some("include_external=true");
                list_models_with(registry, client, auth, &self.openai, opt_in, rid()).await
            }
        }
    }
}

#[tokio::test]
async fn a_request_for_models_reads_no_worker_whatever_their_count() {
    const MODEL: &str = r#"{"id":"m","object":"model","created":0,"owned_by":"self_hosted"}"#;
    const BY_ALIAS: &str = concat!(
        r#"{"type":"model","id":"m","display_name":"Model M","#,
        r#""created_at":"1970-01-01T00:00:00Z","lifecycle":"active","capabilities":null,"#,
        r#""line":null,"max_tokens":4096,"max_input_tokens":4096,"deprecated_at":null,"#,
        r#""retires_at":null}"#,
    );
    const LIST: &str = concat!(
        r#"{"object":"list","data":["#,
        r#"{"id":"m","object":"model","created":0,"owned_by":"self_hosted"},"#,
        r#"{"id":"m-alias","object":"model","created":0,"owned_by":"self_hosted"}]}"#,
    );
    const PAGE: &str = concat!(
        r#"{"data":[{"type":"model","id":"m-alias","display_name":"Model M","#,
        r#""created_at":"1970-01-01T00:00:00Z","lifecycle":"active","capabilities":null,"#,
        r#""line":null,"max_tokens":4096,"max_input_tokens":4096,"deprecated_at":null,"#,
        r#""retires_at":null}],"has_more":false,"first_id":"m-alias","last_id":"m-alias"}"#,
    );
    const WITH_EXTERNAL: &str = concat!(
        r#"{"object":"list","data":["#,
        r#"{"id":"ext","object":"model","created":0,"owned_by":"openai"},"#,
        r#"{"id":"m","object":"model","created":0,"owned_by":"self_hosted"},"#,
        r#"{"id":"m-alias","object":"model","created":0,"owned_by":"self_hosted"}]}"#,
    );
    // The refusal of an unknown id is held by the test of its envelope.
    let bodies = [
        Some(MODEL),
        Some(BY_ALIAS),
        None,
        Some(LIST),
        Some(PAGE),
        Some(WITH_EXTERNAL),
    ];
    let caller = Caller::new();

    let mut reads_by_size = Vec::new();
    for replicas in [8, 64, 512] {
        let reads = Arc::new(AtomicUsize::new(0));
        let registry = counted_fleet(replicas, &reads, 0);
        let mut by_ask = [0; 6];
        for (ask, body) in bodies.into_iter().enumerate() {
            let before = reads.load(Ordering::Relaxed);
            let response = caller.ask(&registry, ask).await;
            by_ask[ask] = reads.load(Ordering::Relaxed) - before;
            let case = format!("{replicas} workers, {}", Caller::ASKS[ask]);
            match body {
                Some(body) => assert_eq!(text_of(response).await, body, "{case}"),
                None => assert_eq!(response.status(), StatusCode::NOT_FOUND, "{case}"),
            }
        }
        reads_by_size.push((replicas, by_ask));

        let before = reads.load(Ordering::Relaxed);
        registry.publish_again();
        assert_eq!(
            reads.load(Ordering::Relaxed),
            before,
            "{replicas} workers: publishing the fleet again read a worker"
        );
        let listed = caller.ask(&registry, 3).await;
        assert_eq!(
            text_of(listed).await,
            LIST,
            "{replicas} workers, published again"
        );
    }
    assert_eq!(
        reads_by_size,
        [(8, [0; 6]), (64, [0; 6]), (512, [0; 6])],
        "(workers, worker reads of one request for each of {:?})",
        Caller::ASKS
    );
}

#[tokio::test]
async fn a_list_for_a_callers_own_key_reads_no_worker_behind_any_change() {
    let caller = Caller::new();
    let mut own_key = HeaderMap::new();
    own_key.insert(header::AUTHORIZATION, "Bearer own-key".parse().unwrap());

    let mut reads_by_size = Vec::new();
    for replicas in [8, 512] {
        let reads = Arc::new(AtomicUsize::new(0));
        let registry = counted_fleet(replicas, &reads, 0);
        let ask = async || {
            let before = reads.load(Ordering::Relaxed);
            let (client, auth) = (&caller.client, &caller.auth);
            let listed = list_models_with(&registry, client, auth, &own_key, None, rid()).await;
            assert_eq!(listed.status(), StatusCode::OK);
            reads.load(Ordering::Relaxed) - before
        };
        // Not ready, so no request leaves for the provider.
        let external = registry.get_id_by_url("https://api.openai.com").unwrap();
        registry.transition_status(&external, WorkerStatus::NotReady);
        let behind_a_status = ask().await;
        register_worker(
            &registry,
            "http://late.invalid:8000",
            vec![ModelCard::new("m")],
        );
        reads_by_size.push((replicas, behind_a_status, ask().await));
    }
    assert_eq!(
        reads_by_size,
        [(8, 0, 0), (512, 0, 0)],
        "(self-hosted workers, worker reads behind a status change, behind a registration)"
    );
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_request_for_models_copies_no_card_whatever_their_count() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    const TEMPLATE_BYTES: usize = 64 << 10;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let caller = rt.block_on(async { Caller::new() });
    let allocated = |registry: &WorkerRegistry, ask: usize| {
        // The first request of a kind may fill what the process keeps for every later one.
        drop(rt.block_on(caller.ask(registry, ask)));
        bytes_allocated_during(|| drop(rt.block_on(caller.ask(registry, ask))))
    };

    let mut copies_by_size = Vec::new();
    for replicas in [8, 64, 512] {
        let reads = Arc::new(AtomicUsize::new(0));
        let plain = counted_fleet(replicas, &reads, 0);
        let heavy = counted_fleet(replicas, &reads, TEMPLATE_BYTES);
        let copies: [u64; 6] = std::array::from_fn(|ask| {
            let more = allocated(&heavy, ask) - allocated(&plain, ask);
            assert_eq!(
                more % TEMPLATE_BYTES as u64,
                0,
                "{replicas} workers, {}: {more} bytes more is no count of card copies",
                Caller::ASKS[ask]
            );
            more / TEMPLATE_BYTES as u64
        });
        copies_by_size.push((replicas, copies));
    }
    assert_eq!(
        copies_by_size,
        [(8, [0; 6]), (64, [0; 6]), (512, [0; 6])],
        "(workers, cards copied by one request for each of {:?})",
        Caller::ASKS
    );
}

fn self_hosted(url: &str, cards: Vec<ModelCard>) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .models(cards)
            .health_config(no_health_check())
            .build(),
    )
}

fn walked_card(registry: &WorkerRegistry, name: &str) -> Option<ModelCard> {
    let canonical = registry.resolve_self_hosted_model_alias(name);
    let wanted = canonical.as_deref().unwrap_or(name);
    registry
        .get_all()
        .iter()
        .filter(|worker| worker.metadata().spec.runtime_type != RuntimeType::External)
        .find_map(|worker| worker.models().into_iter().find(|card| card.id == wanted))
}

fn walked_list(registry: &WorkerRegistry) -> Vec<ModelCard> {
    let mut cards: Vec<ModelCard> = registry
        .get_all()
        .iter()
        .filter(|worker| worker.metadata().spec.runtime_type != RuntimeType::External)
        .flat_map(|worker| worker.models())
        .collect();
    cards.sort_by(|a, b| a.id.cmp(&b.id));
    let mut aliased: Vec<ModelCard> = cards
        .iter()
        .flat_map(|card| {
            card.aliases
                .iter()
                .filter(|alias| {
                    registry.resolve_self_hosted_model_alias(alias).as_deref()
                        == Some(card.id.as_str())
                })
                .map(|alias| ModelCard {
                    id: alias.clone(),
                    aliases: Vec::new(),
                    ..card.clone()
                })
        })
        .collect();
    aliased.sort_by(|a, b| a.id.cmp(&b.id));
    cards.extend(aliased);
    cards
}

fn walked_inventory(registry: &WorkerRegistry) -> Vec<ModelCard> {
    let mut cards = walked_list(registry);
    for worker in registry.get_all() {
        let spec = &worker.metadata().spec;
        if spec.runtime_type == RuntimeType::External {
            let provider = provider_support::provider_of(spec);
            cards.extend(spec.models.iter().cloned().map(|mut card| {
                if card.provider.is_none() {
                    card.provider.clone_from(&provider);
                }
                card
            }));
        }
    }
    cards.sort_by(|a, b| a.id.cmp(&b.id));
    cards.dedup_by(|a, b| a.id == b.id);
    cards
}

async fn answer(response: Response) -> (StatusCode, String) {
    (response.status(), text_of(response).await)
}

async fn assert_answers_as_a_walk(registry: &WorkerRegistry, names: &[&str], case: &str) {
    let caller = Caller::new();
    let (client, auth) = (&caller.client, &caller.auth);
    let whole = messages::ListModelsQuery {
        limit: Some(messages::ListModelsQuery::MAX_LIMIT),
        ..Default::default()
    };
    for (shape, headers) in [
        (ModelShape::OpenAi, &caller.openai),
        (ModelShape::Anthropic, &caller.anthropic),
    ] {
        let walked = walked_list(registry);
        let wanted = if walked.is_empty() {
            shape.no_models(rid()).await
        } else {
            shape.list(walked, &whole, rid()).await
        };
        let query = Some("limit=1000");
        let listed = list_models_with(registry, client, auth, headers, query, rid()).await;
        assert_eq!(
            answer(listed).await,
            answer(wanted).await,
            "{case}: the list, {shape:?}"
        );

        let wanted = if registry.is_empty() {
            shape.no_models(rid()).await
        } else {
            let walked = walked_inventory(registry);
            shape.list(walked, &whole, rid()).await
        };
        let query = Some("include_external=true&limit=1000");
        let listed = list_models_with(registry, client, auth, headers, query, rid()).await;
        assert_eq!(
            answer(listed).await,
            answer(wanted).await,
            "{case}: the list with the external cards, {shape:?}"
        );

        for name in names {
            let wanted = match (walked_card(registry, name), shape) {
                (Some(card), ModelShape::OpenAi) => Json(card.into_model_object()).into_response(),
                (Some(card), ModelShape::Anthropic) => {
                    Json(messages::ModelInfo::from_model_card(&card)).into_response()
                }
                (None, _) => shape.not_found(name, rid()).await,
            };
            let got = retrieve_model_with(registry, headers, name, rid()).await;
            assert_eq!(
                answer(got).await,
                answer(wanted).await,
                "{case}: {name}, {shape:?}"
            );
        }
    }
}

#[tokio::test]
async fn the_published_models_answer_as_a_walk_of_the_workers_does() {
    const NAMES: [&str; 17] = [
        "m",
        "n",
        "x",
        "y",
        "y2",
        "shared",
        "pinned",
        "m-pinned",
        "ext",
        "ext2",
        "n2",
        "tenant-private",
        "late",
        "z",
        "q",
        "m2",
        "nope",
    ];
    let registry = WorkerRegistry::new();
    assert_answers_as_a_walk(&registry, &NAMES, "no worker").await;

    let a = self_hosted(
        "http://a.invalid:8000",
        vec![ModelCard::new("m")
            .with_display_name("M of a")
            .with_context_length(4096)
            .with_aliases(["x", "shared"])],
    );
    let a_id = registry.register(Arc::clone(&a)).expect("a registers");
    assert_answers_as_a_walk(&registry, &NAMES, "one worker").await;

    let b = self_hosted(
        "http://b.invalid:8000",
        vec![
            ModelCard::new("m")
                .with_display_name("M of b")
                .with_provider(ProviderType::Custom("b-provider".to_owned()))
                .with_alias("y"),
            ModelCard::new("n").with_aliases(["shared", "m"]),
        ],
    );
    let b_id = registry.register(b).expect("b registers");
    assert_answers_as_a_walk(&registry, &NAMES, "replicas whose cards differ").await;

    let e = external_worker(serde_json::json!({
        "url": "https://api.openai.com", "runtime_type": "external",
        "models": [
            {"id": "ext"},
            {"id": "m", "aliases": ["m-pinned"]},
            {"id": "n2", "aliases": ["pinned"]}
        ]
    }));
    let e_id = registry.register(Arc::clone(&e)).expect("e registers");
    assert_answers_as_a_walk(&registry, &NAMES, "an external worker").await;

    assert!(registry.refresh_models(&e, vec![ModelCard::new("tenant-private")]));
    assert_answers_as_a_walk(&registry, &NAMES, "an external worker's cards refreshed").await;

    let refreshed = vec![
        ModelCard::new("m").with_display_name("M of a, refreshed"),
        ModelCard::new("x").with_display_name("A card named as an alias"),
    ];
    assert!(registry.refresh_models(&a, refreshed));
    assert_answers_as_a_walk(&registry, &NAMES, "a self-hosted worker's cards refreshed").await;

    registry.publish_again();
    assert_answers_as_a_walk(&registry, &NAMES, "the fleet published again").await;

    registry.remove(&a_id).expect("a leaves");
    assert_answers_as_a_walk(&registry, &NAMES, "a worker removed").await;

    registry.batch_membership(2, || {
        let c = self_hosted(
            "http://c.invalid:8000",
            vec![ModelCard::new("late").with_alias("z")],
        );
        registry.register(c).expect("c registers");
        registry.remove(&e_id).expect("e leaves");
    });
    assert_answers_as_a_walk(&registry, &NAMES, "a batch").await;

    let b = self_hosted(
        "http://b.invalid:8000",
        vec![ModelCard::new("m").with_alias("y2")],
    );
    assert!(registry.replace(&b_id, b));
    assert_answers_as_a_walk(&registry, &NAMES, "a worker replaced").await;

    let d = self_hosted("http://d.invalid:8000", vec![ModelCard::new("q")]);
    d.set_models(vec![ModelCard::new("m2").with_alias("q")]);
    registry.register(d).expect("d registers");
    assert_answers_as_a_walk(&registry, &NAMES, "cards set before registration").await;

    let e2 = external_worker(serde_json::json!({
        "url": "https://api.anthropic.com", "runtime_type": "external",
        "models": [{"id": "ext2"}]
    }));
    let e2_id = registry.register(Arc::clone(&e2)).expect("e2 registers");
    assert!(registry.refresh_models(&e2, vec![ModelCard::new("y2")]));
    let named_as_the_alias = external_worker(serde_json::json!({
        "url": "https://api.anthropic.com", "runtime_type": "external",
        "models": [{"id": "y2"}]
    }));
    assert!(registry.replace(&e2_id, named_as_the_alias));
    assert_answers_as_a_walk(&registry, &NAMES, "an alias's name registered as a model").await;
}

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
        format!("http://127.0.0.1:{port}?token=s3cret").into(),
        None,
        None,
    )
    .await;
    server.abort();

    assert!(models.is_none());
    assert!(logs.contain("Failed to parse upstream models"));
    assert!(!logs.contain("s3cret"));
}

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

#[test]
fn batched_cross_model_handoff_waits_for_publication_in_model_endpoints() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let registry = WorkerRegistry::new();
    let ext_a_id = registry
        .register(external_worker(serde_json::json!({
            "url": "https://ext-a.example.com",
            "runtime_type": "external",
            "models": [{"id": "A", "aliases": ["x"]}]
        })))
        .expect("ext A");

    registry.batch_membership(2, || {
        register_worker(
            &registry,
            "http://local-b.invalid:8000",
            vec![ModelCard::new("B").with_alias("x")],
        );
        registry.remove(&ext_a_id).expect("remove ext A");
        assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("B"));
        rt.block_on(async {
            let list =
                registry_models_response(&registry, ModelShape::OpenAi, &Default::default(), rid())
                    .await;
            assert_eq!(list.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                retrieve_model_with(&registry, &HeaderMap::new(), "x", rid())
                    .await
                    .status(),
                StatusCode::NOT_FOUND
            );
        });
    });

    rt.block_on(async {
        let list = json_of(
            registry_models_response(&registry, ModelShape::OpenAi, &Default::default(), rid())
                .await,
        )
        .await;
        assert_eq!(listed_ids(&list), ["B", "x"], "{list}");
        let response = retrieve_model_with(&registry, &HeaderMap::new(), "x", rid()).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_of(response).await["id"], "B");
    });
}

/// Duplicate card ids collapse in both shapes (first wins) so `ServedModels::model`
/// never pairs misaligned OpenAI and Anthropic rows by index.
#[test]
fn model_list_deduplicates_both_shapes_by_id_so_rows_stay_aligned() {
    let list = ModelList::of(vec![
        ModelCard::new("a")
            .with_display_name("First A")
            .with_context_length(4096),
        ModelCard::new("a")
            .with_display_name("Second A")
            .with_context_length(8192),
        ModelCard::new("b").with_display_name("B"),
    ]);
    let openai_ids: Vec<&str> = list.openai.data.iter().map(|m| m.id.as_str()).collect();
    let anthropic_ids: Vec<&str> = list.anthropic.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(openai_ids, ["a", "b"]);
    assert_eq!(anthropic_ids, ["a", "b"]);
    assert_eq!(list.anthropic[0].display_name, "First A");
    assert_eq!(list.anthropic[0].max_tokens, Some(4096));
    assert_eq!(list.anthropic[1].display_name, "B");
}

/// Fleet publication copies only emitted fields, not `chat_template` or full alias lists,
/// for self-hosted, alias, and external rows.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn publishing_served_models_does_not_copy_unemitted_card_fields_or_alias_lists() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    const TEMPLATE_BYTES: usize = 64 << 10;
    let active: Vec<String> = (0..32).map(|i| format!("a{i:02}")).collect();
    let published: Vec<PublishedModelAlias> = active
        .iter()
        .map(|alias| PublishedModelAlias {
            alias: alias.clone(),
            canonical_id: Arc::from("m"),
            self_hosted: true,
        })
        .collect();
    let make_members = |heavy: bool| -> Vec<Arc<dyn Worker>> {
        let mut local_card = ModelCard::new("m")
            .with_display_name("Model M")
            .with_context_length(4096)
            .with_aliases(active.iter().cloned());
        let mut ext_card = ModelCard::new("ext");
        if heavy {
            let template = "t".repeat(TEMPLATE_BYTES);
            local_card = local_card.with_chat_template(template.as_str());
            ext_card = ext_card.with_chat_template(template.as_str());
            for i in 0..128 {
                local_card
                    .aliases
                    .push(format!("unused-{i:03}-{}", "x".repeat(1024)));
            }
        }
        let local = self_hosted("http://local.invalid:8000", vec![local_card]);
        let ext: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("https://api.openai.com")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(vec![ext_card])
                .health_config(no_health_check())
                .build(),
        );
        vec![local, ext]
    };

    let plain = make_members(false);
    let heavy = make_members(true);
    let measure = |members: &[Arc<dyn Worker>]| {
        drop(ServedModels::of(members, &published));
        bytes_allocated_during(|| drop(ServedModels::of(members, &published)))
    };
    let extra = measure(&heavy).saturating_sub(measure(&plain));
    assert_eq!(
        extra, 0,
        "publication copied {extra} extra bytes from unemitted card fields or alias lists"
    );
}

#[tokio::test]
async fn anthropic_cursor_pagination_uses_published_positions_without_scanning() {
    let mut unindexed = ModelList::of(vec![
        ModelCard::new("m-a"),
        ModelCard::new("m-b"),
        ModelCard::new("m-b").with_display_name("Duplicate B"),
        ModelCard::new("m-c"),
        ModelCard::new("alias-a"),
        ModelCard::new("alias-z"),
    ]);
    assert_eq!(unindexed.positions.get("m-b"), Some(&1));
    assert_eq!(unindexed.positions.len(), unindexed.anthropic.len());
    assert_eq!(unindexed.positions.remove("m-b"), Some(1));

    for (raw, expected_err) in [
        (
            "after_id=m-b&limit=1",
            "after_id: no model \"m-b\" in the list",
        ),
        (
            "before_id=m-b&limit=1",
            "before_id: no model \"m-b\" in the list",
        ),
    ] {
        let query = messages::ListModelsQuery::parse(Some(raw)).expect("valid query");
        let resp = ModelShape::Anthropic
            .published(&unindexed, &query, rid())
            .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{raw}");
        let body = json_of(resp).await;
        assert_eq!(body["error"]["message"], expected_err, "{body}");
    }
    let after_alias = messages::ListModelsQuery::parse(Some("after_id=alias-a&limit=2")).unwrap();
    let resp = ModelShape::Anthropic
        .published(&unindexed, &after_alias, rid())
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(listed_ids(&json_of(resp).await), ["alias-z"]);

    let registry = WorkerRegistry::new();
    let aliased = ModelCard::new("m-b").with_aliases(["alias-z", "alias-a"]);
    register_worker(
        &registry,
        "http://self-hosted.invalid:8000",
        vec![ModelCard::new("m-c"), aliased, ModelCard::new("m-a")],
    );
    let ext: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://api.openai.com")
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .models(vec![ModelCard::new("ext-1"), ModelCard::new("m-a")])
            .health_config(no_health_check())
            .build(),
    );
    registry.register(ext).expect("external registers");

    let served = registry.served_models();
    assert_eq!(served.listed.positions.len(), served.listed.anthropic.len());
    for (id, &row) in &served.listed.positions {
        assert_eq!(served.listed.anthropic[row].id, *id);
    }
    assert_eq!(served.listed.positions.get("alias-a"), Some(&3));
    assert_eq!(served.by_name.get("alias-a"), Some(&1));

    let with_external = served.with_external.as_ref().expect("merged inventory");
    assert_eq!(with_external.positions.len(), with_external.anthropic.len());
    for (id, &row) in &with_external.positions {
        assert_eq!(with_external.anthropic[row].id, *id);
    }
    assert_eq!(with_external.positions.get("alias-a"), Some(&0));

    let caller = Caller::new();

    for (query, want_ids, want_more, want_first, want_last) in [
        (
            "after_id=alias-a&limit=2",
            vec!["alias-z"],
            false,
            Some("alias-z"),
            Some("alias-z"),
        ),
        (
            "before_id=alias-a&limit=2",
            vec!["m-b", "m-c"],
            true,
            Some("m-b"),
            Some("m-c"),
        ),
        ("after_id=alias-z&limit=2", vec![], false, None, None),
        ("before_id=m-a&limit=2", vec![], false, None, None),
        ("lifecycle=retired", vec![], false, None, None),
        (
            "include_external=true&after_id=alias-a&limit=2",
            vec!["alias-z", "ext-1"],
            true,
            Some("alias-z"),
            Some("ext-1"),
        ),
        (
            "include_external=true&before_id=alias-a&limit=2",
            vec![],
            false,
            None,
            None,
        ),
        (
            "include_external=true&before_id=m-b&limit=2",
            vec!["ext-1", "m-a"],
            true,
            Some("ext-1"),
            Some("m-a"),
        ),
        (
            "include_external=true&after_id=m-c&limit=2",
            vec![],
            false,
            None,
            None,
        ),
    ] {
        let resp = list_models_with(
            &registry,
            &caller.client,
            &caller.auth,
            &caller.anthropic,
            Some(query),
            rid(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK, "{query}");
        let body = json_of(resp).await;
        assert_eq!(listed_ids(&body), want_ids, "{query}: {body}");
        assert_eq!(body["has_more"], want_more, "{query}: {body}");
        assert_eq!(body["first_id"].as_str(), want_first, "{query}: {body}");
        assert_eq!(body["last_id"].as_str(), want_last, "{query}: {body}");
    }

    for (query, needle) in [
        (
            "after_id=missing&limit=1",
            "after_id: no model \"missing\" in the list",
        ),
        (
            "before_id=missing&limit=1",
            "before_id: no model \"missing\" in the list",
        ),
        (
            "after_id=ext-1&limit=1",
            "after_id: no model \"ext-1\" in the list",
        ),
        (
            "include_external=true&after_id=missing&limit=1",
            "after_id: no model \"missing\" in the list",
        ),
        (
            "lifecycle=retired&after_id=m-a",
            "after_id: no model \"m-a\" in the list",
        ),
        ("after_id=m-a&before_id=m-c", "after_id and before_id"),
    ] {
        let resp = list_models_with(
            &registry,
            &caller.client,
            &caller.auth,
            &caller.anthropic,
            Some(query),
            rid(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{query}");
        let body = json_of(resp).await;
        assert_eq!(body["type"], "error", "{query}: {body}");
        let msg = body["error"]["message"].as_str().unwrap_or("");
        assert!(msg.contains(needle), "{query}: {body}");
    }

    let retrieved = retrieve_model_with(&registry, &caller.anthropic, "alias-a", rid()).await;
    assert_eq!(retrieved.status(), StatusCode::OK);
    assert_eq!(json_of(retrieved).await["id"], "m-b");

    let openai = list_models_with(
        &registry,
        &caller.client,
        &caller.auth,
        &caller.openai,
        None,
        rid(),
    )
    .await;
    assert_eq!(openai.status(), StatusCode::OK);
    assert_eq!(
        listed_ids(&json_of(openai).await),
        ["m-a", "m-b", "m-c", "alias-a", "alias-z"]
    );
    let openai_ext = list_models_with(
        &registry,
        &caller.client,
        &caller.auth,
        &caller.openai,
        Some("include_external=true"),
        rid(),
    )
    .await;
    assert_eq!(openai_ext.status(), StatusCode::OK);
    assert_eq!(
        listed_ids(&json_of(openai_ext).await),
        ["alias-a", "alias-z", "ext-1", "m-a", "m-b", "m-c"]
    );
}

#[tokio::test]
async fn external_only_fleet_preserves_sorted_cursor_order_without_self_hosted_models() {
    let registry = WorkerRegistry::new();
    let ext: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://api.openai.com")
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .models(vec![
                ModelCard::new("c"),
                ModelCard::new("b"),
                ModelCard::new("a"),
            ])
            .health_config(no_health_check())
            .build(),
    );
    registry.register(ext).expect("external registers");

    let served = registry.served_models();
    assert!(served.listed.anthropic.is_empty());
    let with_external = served.with_external.as_ref().expect("merged inventory");
    assert_eq!(
        with_external
            .anthropic
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["a", "b", "c"]
    );
    assert_eq!(with_external.positions.get("a"), Some(&0));
    assert_eq!(with_external.positions.get("b"), Some(&1));
    assert_eq!(with_external.positions.get("c"), Some(&2));

    let caller = Caller::new();
    let after = list_models_with(
        &registry,
        &caller.client,
        &caller.auth,
        &caller.anthropic,
        Some("include_external=true&after_id=b&limit=1"),
        rid(),
    )
    .await;
    assert_eq!(after.status(), StatusCode::OK);
    let body = json_of(after).await;
    assert_eq!(listed_ids(&body), ["c"], "{body}");
    assert_eq!(body["has_more"], false, "{body}");
    assert_eq!(body["first_id"].as_str(), Some("c"), "{body}");
    assert_eq!(body["last_id"].as_str(), Some("c"), "{body}");

    let before = list_models_with(
        &registry,
        &caller.client,
        &caller.auth,
        &caller.anthropic,
        Some("include_external=true&before_id=b&limit=1"),
        rid(),
    )
    .await;
    assert_eq!(before.status(), StatusCode::OK);
    let body = json_of(before).await;
    assert_eq!(listed_ids(&body), ["a"], "{body}");
    assert_eq!(body["has_more"], false, "{body}");

    let missing = list_models_with(
        &registry,
        &caller.client,
        &caller.auth,
        &caller.anthropic,
        Some("include_external=true&after_id=missing&limit=1"),
        rid(),
    )
    .await;
    assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
}
