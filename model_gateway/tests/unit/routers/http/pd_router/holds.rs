use std::{collections::HashMap, time::Duration};

use openai_protocol::worker::WorkerStatus;
use serde_json::json;

use super::{
    tests::{
        pd_router_without_engine, register_fleet, spawn_recording_stub, spawn_stub, Shape,
        PENDING_ANSWER,
    },
    *,
};
use crate::{
    config::RouterConfig,
    routers::{
        common::placement::{
            hold::{engine_under, holding_engine, in_flight_spec, until},
            HOLD_TIMEOUT_CODE,
        },
        gateway::Gateway,
    },
    tenant::TenantKey,
};

const DECODE: &str = "http://127.0.0.1:9721";

fn holding_router(prefill: &str, wait_ms: u32) -> PDRouter {
    let router = pd_router_without_engine();
    register_fleet(&router, Shape::Parallel, prefill, &[DECODE]);
    let engine = holding_engine(&router.worker_registry, wait_ms, false);
    router.policy_registry.set_engine(engine);
    router
}

fn ahead_of(router: &PDRouter) -> Placed {
    placement::select_single(
        &router.worker_registry,
        &router.policy_registry,
        UNKNOWN_MODEL_ID,
        RoutingPool::HttpPrefill,
        None,
        PlacementInputs::default(),
        placement::Stated::nothing,
    )
    .expect("the load limit has room")
}

async fn count(router: &PDRouter) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let written = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let body = serde_json::from_value(written).expect("a count request");
    let counting = router.route_messages_count_tokens(None, &tenant, body, UNKNOWN_MODEL_ID);
    counting.await
}

#[tokio::test]
async fn a_held_token_count_waits_for_its_turn_and_is_counted() {
    let (prefill, seen) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
    let sent = || seen.lock().map_or(0, |seen| seen.len());
    let router = holding_router(&prefill, 60_000);
    let ahead = ahead_of(&router);
    let waiting = count(&router);
    tokio::pin!(waiting);
    let waits = tokio::time::timeout(Duration::from_millis(300), &mut waiting).await;
    assert!(waits.is_err(), "the count waits for its turn");
    assert_eq!(sent(), 0, "a held count sends no byte");
    drop(ahead);
    let counted = waiting.await;
    assert_eq!(counted.status(), StatusCode::OK);
    assert_eq!(sent(), 1, "the worker counts it at its turn");
}

#[tokio::test(start_paused = true)]
async fn a_held_token_count_whose_wait_runs_out_is_answered_429() {
    let router = holding_router("http://127.0.0.1:9720", 50);
    let _ahead = ahead_of(&router);
    let late = count(&router).await;
    assert_eq!(late.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&late);
    assert_eq!(code, HOLD_TIMEOUT_CODE);
    let hint = late.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|sent| sent.to_str().ok()), Some("3"));
}

fn holding_pair_router(prefill: &str, decode: &str, wait_ms: u32) -> PDRouter {
    let admission = PrefillAdmission::new(1, 1, PENDING_ANSWER);
    let router = PDRouter {
        prefill_admission: Some(Arc::new(admission)),
        ..pd_router_without_engine()
    };
    register_fleet(&router, Shape::Parallel, prefill, &[decode]);
    let engine = holding_engine(&router.worker_registry, wait_ms, true);
    router.policy_registry.set_engine(engine);
    router
}

async fn pair_ahead_of(router: &PDRouter) -> (PdPair, PdLoadGuards) {
    let selecting = router.select_pd_pair_with_admission(
        UNKNOWN_MODEL_ID,
        PlacementInputs::default(),
        None,
        placement::Stated::nothing,
        || None,
    );
    selecting.await.expect("the load limit has room")
}

async fn generate(router: &PDRouter) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body = serde_json::from_value(json!({"text": "hi"})).expect("a generate request");
    let generating = router.route_generate(None, &tenant, body, UNKNOWN_MODEL_ID);
    generating.await
}

fn seen_by<T>(stub: &std::sync::Mutex<Vec<T>>) -> usize {
    stub.lock().map_or(0, |seen| seen.len())
}

#[tokio::test]
async fn a_held_pair_waits_for_its_turn_and_reaches_both_workers() {
    let (prefill, prefill_seen) = spawn_recording_stub("{}").await;
    let (decode, decode_seen) = spawn_recording_stub("{}").await;
    let sent = || (seen_by(&prefill_seen), seen_by(&decode_seen));
    let router = holding_pair_router(&prefill, &decode, 60_000);
    let ahead = pair_ahead_of(&router).await;
    let waiting = generate(&router);
    tokio::pin!(waiting);
    let waits = tokio::time::timeout(Duration::from_millis(300), &mut waiting).await;
    assert!(waits.is_err(), "the pair waits for its turn");
    let queue = router.prefill_admission.as_deref();
    let queued = queue.map(PrefillAdmission::queued_requests);
    assert_eq!(queued, Some(0), "a held pair leaves the prefill queue");
    assert_eq!(sent(), (0, 0), "a held pair sends no byte");
    drop(ahead);
    let answered = waiting.await;
    assert_eq!(answered.status(), StatusCode::OK);
    assert_eq!(sent(), (1, 1), "both workers answer it at its turn");
}

#[tokio::test(start_paused = true)]
async fn a_held_pair_whose_wait_runs_out_is_answered_429() {
    let router = holding_pair_router("http://127.0.0.1:9720", DECODE, 50);
    let _ahead = pair_ahead_of(&router).await;
    let late = generate(&router).await;
    assert_eq!(late.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&late);
    assert_eq!(code, HOLD_TIMEOUT_CODE);
    let hint = late.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|sent| sent.to_str().ok()), Some("3"));
}

fn counted(router: &PDRouter, family: &str, last: &str) -> u64 {
    let engine = router.policy_registry.engine().expect("the engine runs");
    let mut page = String::new();
    engine.render_series(&mut page);
    let family = format!("smg_policy_admission_{family}{{");
    let last = format!("{last}\"}} ");
    let counts = page.lines().filter_map(|row| {
        let (labels, count) = row.split_once(&last)?;
        let ours = labels.starts_with(&family);
        ours.then(|| count.parse::<u64>().expect("a count"))
    });
    counts.sum()
}

#[tokio::test]
async fn with_no_prefill_admission_a_pair_waits_on_its_ticket_alone() {
    let (prefill, prefill_seen) = spawn_recording_stub("{}").await;
    let (decode, decode_seen) = spawn_recording_stub("{}").await;
    let sent = || (seen_by(&prefill_seen), seen_by(&decode_seen));
    let router = pd_router_without_engine();
    assert!(router.prefill_admission.is_none());
    register_fleet(&router, Shape::Parallel, &prefill, &[&decode]);
    let engine = holding_engine(&router.worker_registry, 60_000, true);
    router.policy_registry.set_engine(engine);
    let ahead = pair_ahead_of(&router).await;
    let waiting = generate(&router);
    tokio::pin!(waiting);
    let waits = tokio::time::timeout(Duration::from_millis(300), &mut waiting).await;
    assert!(waits.is_err(), "the spec's load limit holds the pair");
    assert_eq!(counted(&router, "held", ""), 1, "it waits on a ticket");
    assert_eq!(sent(), (0, 0), "a held pair sends no byte");
    drop(ahead);
    let answered = waiting.await;
    assert_eq!(answered.status(), StatusCode::OK);
    assert_eq!(sent(), (1, 1), "both workers answer it at its turn");
}

#[tokio::test]
async fn the_ask_behind_a_held_pairs_turn_states_its_ticket() {
    // If the run count spanned rounds, `at_run` would mark the first run after a turn as a repeat.
    // It would skip the hold and omit its ticket, leaving the turn open until the host gave it up.
    let (prefill, _) = spawn_recording_stub("{}").await;
    let (decode, _) = spawn_recording_stub("{}").await;
    let router = holding_pair_router(&prefill, &decode, 60_000);
    let ended = |end: &str| counted(&router, "tickets_total", &format!("end=\"{end}"));
    let ahead = pair_ahead_of(&router).await;
    let waiting = generate(&router);
    tokio::pin!(waiting);
    let waits = tokio::time::timeout(Duration::from_millis(300), &mut waiting).await;
    assert!(waits.is_err(), "the pair waits for its turn");
    let held = counted(&router, "held", "");
    assert_eq!(held, 1, "the pair waits on a ticket");
    assert_eq!(ended("turn"), 0, "no turn came yet");
    drop(ahead);
    let answered = waiting.await;
    assert_eq!(answered.status(), StatusCode::OK);
    assert_eq!(ended("turn"), 1, "the ask took the turn up");
    let left = ended("client") + ended("abandoned");
    assert_eq!(left, 0, "no turn was left on file");
}

fn in_flight_router(prefill: &str, decode: &str, limit: u32) -> PDRouter {
    let router = pd_router_without_engine();
    register_fleet(&router, Shape::Parallel, prefill, &[decode]);
    let engine = engine_under(&router.worker_registry, &in_flight_spec(limit, 8));
    router.policy_registry.set_engine(engine);
    router
}

#[tokio::test]
async fn a_selected_pair_counts_once_on_its_prefill_ahead_of_its_send() {
    let router = in_flight_router("http://127.0.0.1:9720", DECODE, 2);
    let first = pair_ahead_of(&router).await;
    let prefill = Arc::clone(&first.0 .0);
    let second = tokio::time::timeout(Duration::from_secs(5), pair_ahead_of(&router)).await;
    let second = second.expect("the first pair counts once: its worker has room for a second");
    assert_eq!(prefill.load(), 2);
    let third = pair_ahead_of(&router);
    tokio::pin!(third);
    let waits = tokio::time::timeout(Duration::from_millis(300), &mut third).await;
    assert!(waits.is_err(), "the worker is at its limit");
    assert_eq!(counted(&router, "held", ""), 1, "it waits on a ticket");
    assert_eq!(prefill.load(), 2, "a held pair takes no load");
    drop(first);
    let third = third.await;
    assert_eq!(prefill.load(), 2, "the third pair takes the place");
    assert_eq!(counted(&router, "held", ""), 0);
    drop((second, third));
}

struct HeldPrefill {
    go: tokio::sync::Semaphore,
    /// `[in_flight, peak, total]`.
    counts: [AtomicUsize; 3],
}

impl HeldPrefill {
    fn count(&self, at: usize) -> usize {
        self.counts[at].load(Ordering::SeqCst)
    }
}

async fn spawn_held_prefill() -> (String, Arc<HeldPrefill>) {
    let held = Arc::new(HeldPrefill {
        go: tokio::sync::Semaphore::new(0),
        counts: Default::default(),
    });
    let server = Arc::clone(&held);
    let app = axum::Router::new().fallback(axum::routing::any(move || {
        let server = Arc::clone(&server);
        async move {
            let now = server.counts[0].fetch_add(1, Ordering::SeqCst) + 1;
            server.counts[1].fetch_max(now, Ordering::SeqCst);
            server.counts[2].fetch_add(1, Ordering::SeqCst);
            server.go.acquire().await.expect("an open gate").forget();
            server.counts[0].fetch_sub(1, Ordering::SeqCst);
            ([(CONTENT_TYPE, "application/json")], "{}")
        }
    }));
    (spawn_stub(app).await, held)
}

#[tokio::test]
async fn a_burst_of_pairs_keeps_its_prefill_worker_at_the_limit() {
    let (prefill, server) = spawn_held_prefill().await;
    let (decode, _) = spawn_recording_stub("{}").await;
    let router = in_flight_router(&prefill, &decode, 2);
    let burst = futures::future::join_all((0..5).map(|_| generate(&router)));
    tokio::pin!(burst);
    for (took, held) in [(2, 3), (3, 2), (4, 1), (5, 0)] {
        let reached = || server.count(2) == took && counted(&router, "held", "") == held;
        tokio::select! {
            _ = &mut burst => panic!("no pair is answered while a prefill is held"),
            () = until("the next prefill and the held pairs behind it", reached) => {}
        }
        assert_eq!(server.count(0), 2, "two prefills in flight on the worker");
        server.go.add_permits(1);
    }
    server.go.add_permits(1);
    for answered in burst.await {
        assert_eq!(answered.status(), StatusCode::OK);
    }
    assert_eq!(server.count(1), 2, "never a third prefill at once");
}

type ChatGate = (Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>);
type ChatGates = Arc<std::sync::Mutex<HashMap<String, ChatGate>>>;

pub(super) struct GatedChats {
    pub(super) url: String,
    order: Arc<std::sync::Mutex<Vec<String>>>,
    gates: ChatGates,
}

impl GatedChats {
    pub(super) async fn start(reply: &'static str) -> Self {
        let reply: Value = serde_json::from_str(reply).expect("a JSON reply");
        let order = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let gates: ChatGates = Arc::new(std::sync::Mutex::new(HashMap::new()));
        let state = (Arc::clone(&order), Arc::clone(&gates), reply);
        let chat = axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
            let (order, gates, reply) = state.clone();
            async move {
                let text = body["messages"][0]["content"].as_str().unwrap_or("");
                let tag = text.split(':').next().unwrap_or("").to_owned();
                order
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(tag.clone());
                let gate = gates
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&tag)
                    .cloned();
                if let Some((reached, release)) = gate {
                    reached.notify_one();
                    release.notified().await;
                }
                axum::Json(reply)
            }
        });
        let app = axum::Router::new()
            .route(ChatCompletionRequest::ROUTE, chat.clone())
            .route("/v1/messages/count_tokens", chat)
            .fallback(axum::routing::any(|| async { axum::Json(json!({})) }));
        Self {
            url: spawn_stub(app).await,
            order,
            gates,
        }
    }

    pub(super) fn hold(&self, tag: &str) -> (Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>) {
        let reached = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        self.gates
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(tag.to_owned(), (Arc::clone(&reached), Arc::clone(&release)));
        (reached, release)
    }

    pub(super) fn seen(&self) -> Vec<String> {
        self.order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

pub(super) fn smallest_first_pair_spec() -> &'static str {
    r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"gate":{"load_limits":{"decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
            "scheduler":{"retry_after_s":{"min":1,"max":5},
                "queues":[{"size":10,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
        "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#
}

pub(super) fn fit_pair_spec(order: &str) -> String {
    let rules = if order == "best-fit" {
        r#"{"limit":10,"metrics":[{"name":"sent.tokens"}]}"#
    } else {
        r#"{"limit":2,"metrics":[{"name":"sent.requests"}]},{"limit":10,"metrics":[{"name":"sent.tokens"}]}"#
    };
    format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"gate":{{"load_limits":{{"decode":[{rules}]}},
                "scheduler":{{"retry_after_s":{{"min":1,"max":5}},
                    "queues":[{{"size":10,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"{order}"}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},"admission":"gate"}}]}}"#
    )
}

fn sent_uncached_pair_spec(role: &str) -> String {
    format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin","sent_report_delay_ms":600000}}}},
            "admissions":{{"gate":{{"load_limits":{{"{role}":[{{"limit":60,"metrics":[{{"name":"sent.uncached_tokens"}}]}}]}},
                "scheduler":{{"retry_after_s":{{"min":1,"max":5}},
                    "queues":[{{"size":4,"timeout_ms":60000}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},"admission":"gate"}}]}}"#
    )
}

pub(super) fn hash_prefix_affinity_pair_spec() -> &'static str {
    r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"block_size":16,"boundaries":[16]},
        "index":{"*":{"kind":"hash","ttl_s":300}},
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
            "cache_p":{"filter":["healthy"],"score":[{"prefix-affinity":{"weight":4.0}},"least-requests"],"pick":"best"},
            "plain":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"cache_p","decode":"plain"}}]}"#
}

async fn engine_pd_router(spec_json: &str, prefills: &[&str], decodes: &[&str]) -> PDRouter {
    use smg_grand_central::document::PolicySpec;

    use crate::{
        config::types::{PolicyConfig, RoutingKeyOverrideConfig},
        routers::grpc::backend_client::BasicWorkerBuilder,
    };

    let policies = Arc::new(PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    ));
    let router = PDRouter {
        policy_registry: policies,
        ..pd_router_without_engine()
    };
    let register = |url: &str, role: WorkerType| {
        let worker = BasicWorkerBuilder::new(url.to_owned())
            .worker_type(role)
            .build();
        worker.set_status(WorkerStatus::Ready);
        router.worker_registry.register_or_replace(Arc::new(worker));
    };
    for &url in prefills {
        register(url, WorkerType::Prefill);
    }
    for &url in decodes {
        register(url, WorkerType::Decode);
    }
    let document: PolicySpec = serde_json::from_str(spec_json).expect("a policy spec");
    let engine = engine_under(&router.worker_registry, &document);
    router.policy_registry.set_engine(engine);
    // The engine's task reads the registry at its first run, and a worker's join drops the sends
    // counted on it: that run comes ahead of the case's first request.
    tokio::task::yield_now().await;
    router
}

pub(super) fn tagged_prompt(
    tag: &str,
    tokens: usize,
    via_header: bool,
) -> (String, Option<HeaderMap>) {
    if via_header {
        let mut headers = HeaderMap::new();
        let ids = (1..=tokens)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(",");
        headers.insert(
            "x-smg-routing-tokens",
            HeaderValue::from_str(&ids).expect("valid token header"),
        );
        (format!("{tag}:hi"), Some(headers))
    } else {
        let prefix = format!("{tag}:");
        let pad = (tokens * 4).saturating_sub(prefix.len());
        (format!("{prefix}{}", "a".repeat(pad)), None)
    }
}

async fn send_chat(router: &PDRouter, content: String, headers: Option<HeaderMap>) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": content}],
    }))
    .expect("a chat request");
    router
        .route_chat(headers.as_ref(), &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
        .await
}

async fn wait_held(router: &PDRouter, expected: u64) {
    let waited = tokio::time::timeout(Duration::from_secs(5), async {
        while counted(router, "held", "") < expected {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(
        waited.is_ok(),
        "timed out waiting for held >= {expected}; saw {}",
        counted(router, "held", "")
    );
}

#[tokio::test]
async fn standalone_http_pair_smallest_first_orders_plain_text_and_routing_tokens() {
    for (label, via_header) in [("plain-text", false), ("routing-tokens-header", true)] {
        let (prefill, _) = spawn_recording_stub("{}").await;
        let decode = GatedChats::start(r#"{"choices":[]}"#).await;
        let (ahead_reached, ahead_release) = decode.hold("ahead");
        let router =
            engine_pd_router(smallest_first_pair_spec(), &[&prefill], &[&decode.url]).await;

        let (p_ahead, h_ahead) = tagged_prompt("ahead", 4, via_header);
        let fut_ahead = send_chat(&router, p_ahead, h_ahead);
        tokio::pin!(fut_ahead);
        tokio::select! {
            biased;
            waited = tokio::time::timeout(Duration::from_secs(5), ahead_reached.notified()) => {
                waited.expect("ahead reached decode");
            }
            res = &mut fut_ahead => panic!("ahead finished before release: {}", res.status()),
        }

        let (p_large, h_large) = tagged_prompt("large", 32, via_header);
        let fut_large = send_chat(&router, p_large, h_large);
        tokio::pin!(fut_large);
        tokio::select! {
            biased;
            () = wait_held(&router, 1) => {}
            res = &mut fut_ahead => panic!("ahead finished early: {}", res.status()),
            res = &mut fut_large => panic!("large finished before ahead released: {}", res.status()),
        }

        let (p_small, h_small) = tagged_prompt("small", 4, via_header);
        let fut_small = send_chat(&router, p_small, h_small);
        tokio::pin!(fut_small);
        tokio::select! {
            biased;
            () = wait_held(&router, 2) => {}
            res = &mut fut_ahead => panic!("ahead finished early: {}", res.status()),
            res = &mut fut_large => panic!("large finished early: {}", res.status()),
            res = &mut fut_small => panic!("small finished early: {}", res.status()),
        }

        ahead_release.notify_one();
        let (r_ahead, r_large, r_small) = tokio::join!(fut_ahead, fut_large, fut_small);
        for res in [r_ahead, r_large, r_small] {
            assert_eq!(res.status(), StatusCode::OK, "{label}");
        }
        assert_eq!(
            decode.seen(),
            vec!["ahead", "small", "large"],
            "smallest-first must dispatch small before large ({label})"
        );
    }
}

#[tokio::test]
async fn standalone_http_pair_first_fit_and_best_fit_order_plain_text_and_routing_tokens() {
    for (label, via_header) in [("plain-text", false), ("routing-tokens-header", true)] {
        let (prefill, _) = spawn_recording_stub("{}").await;
        let decode = GatedChats::start(r#"{"choices":[]}"#).await;
        let (stays_reached, stays_release) = decode.hold("stays");
        let (leaves_reached, leaves_release) = decode.hold("leaves");
        let router =
            engine_pd_router(&fit_pair_spec("first-fit"), &[&prefill], &[&decode.url]).await;
        assert_eq!(
            send_chat(&router, "prime:hi".to_owned(), None)
                .await
                .status(),
            StatusCode::OK
        );

        let (p_s, h_s) = tagged_prompt("stays", 5, via_header);
        let fut_stays = send_chat(&router, p_s, h_s);
        tokio::pin!(fut_stays);
        tokio::select! {
            biased;
            waited = tokio::time::timeout(Duration::from_secs(5), stays_reached.notified()) => {
                waited.expect("stays reached decode");
            }
            res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
        }

        let (p_l, h_l) = tagged_prompt("leaves", 5, via_header);
        let fut_leaves = send_chat(&router, p_l, h_l);
        tokio::pin!(fut_leaves);
        tokio::select! {
            biased;
            waited = tokio::time::timeout(Duration::from_secs(5), leaves_reached.notified()) => {
                waited.expect("leaves reached decode");
            }
            res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
            res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
        }

        let (p_big, h_big) = tagged_prompt("too_big", 8, via_header);
        let fut_big = send_chat(&router, p_big, h_big);
        tokio::pin!(fut_big);
        tokio::select! {
            biased;
            () = wait_held(&router, 1) => {}
            res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
            res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
            res = &mut fut_big => panic!("too_big finished before release: {}", res.status()),
        }

        let (p_fits, h_fits) = tagged_prompt("fits", 4, via_header);
        let fut_fits = send_chat(&router, p_fits, h_fits);
        tokio::pin!(fut_fits);
        tokio::select! {
            biased;
            () = wait_held(&router, 2) => {}
            res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
            res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
            res = &mut fut_big => panic!("too_big finished early: {}", res.status()),
            res = &mut fut_fits => panic!("fits finished early: {}", res.status()),
        }

        leaves_release.notify_one();
        let (mut r_leaves, mut r_fits, mut r_big) = (None, None, None);
        while r_leaves.is_none() || r_fits.is_none() {
            tokio::select! {
                res = &mut fut_leaves, if r_leaves.is_none() => r_leaves = Some(res),
                res = &mut fut_fits, if r_fits.is_none() => r_fits = Some(res),
                res = &mut fut_big, if r_big.is_none() => r_big = Some(res),
                res = &mut fut_stays => panic!("stays finished before release: {}", res.status()),
            }
        }
        stays_release.notify_one();
        let r_stays = fut_stays.await;
        let r_big = match r_big {
            Some(res) => res,
            None => fut_big.await,
        };
        for res in [
            r_stays,
            r_leaves.expect("leaves"),
            r_fits.expect("fits"),
            r_big,
        ] {
            assert_eq!(res.status(), StatusCode::OK, "{label}");
        }
        assert_eq!(
            decode.seen(),
            vec!["prime", "stays", "leaves", "fits", "too_big"],
            "first-fit must admit fits before oversized too_big ({label})"
        );
    }

    for (label, via_header) in [("plain-text", false), ("routing-tokens-header", true)] {
        let (prefill, _) = spawn_recording_stub("{}").await;
        let decode = GatedChats::start(r#"{"choices":[]}"#).await;
        let (stays_reached, stays_release) = decode.hold("stays");
        let (leaves_reached, leaves_release) = decode.hold("leaves");
        let router =
            engine_pd_router(&fit_pair_spec("best-fit"), &[&prefill], &[&decode.url]).await;
        assert_eq!(
            send_chat(&router, "prime:hi".to_owned(), None)
                .await
                .status(),
            StatusCode::OK
        );

        let (p_s, h_s) = tagged_prompt("stays", 5, via_header);
        let fut_stays = send_chat(&router, p_s, h_s);
        tokio::pin!(fut_stays);
        tokio::select! {
            biased;
            waited = tokio::time::timeout(Duration::from_secs(5), stays_reached.notified()) => {
                waited.expect("stays reached decode");
            }
            res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
        }

        let (p_l, h_l) = tagged_prompt("leaves", 5, via_header);
        let fut_leaves = send_chat(&router, p_l, h_l);
        tokio::pin!(fut_leaves);
        tokio::select! {
            biased;
            waited = tokio::time::timeout(Duration::from_secs(5), leaves_reached.notified()) => {
                waited.expect("leaves reached decode");
            }
            res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
            res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
        }

        let (p_small, h_small) = tagged_prompt("small", 2, via_header);
        let fut_small = send_chat(&router, p_small, h_small);
        tokio::pin!(fut_small);
        tokio::select! {
            biased;
            () = wait_held(&router, 1) => {}
            res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
            res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
            res = &mut fut_small => panic!("small finished early: {}", res.status()),
        }

        let (p_snug, h_snug) = tagged_prompt("snug", 5, via_header);
        let fut_snug = send_chat(&router, p_snug, h_snug);
        tokio::pin!(fut_snug);
        tokio::select! {
            biased;
            () = wait_held(&router, 2) => {}
            res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
            res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
            res = &mut fut_small => panic!("small finished early: {}", res.status()),
            res = &mut fut_snug => panic!("snug finished early: {}", res.status()),
        }

        leaves_release.notify_one();
        let (mut r_leaves, mut r_snug, mut r_small) = (None, None, None);
        while r_leaves.is_none() || r_snug.is_none() || r_small.is_none() {
            tokio::select! {
                res = &mut fut_leaves, if r_leaves.is_none() => r_leaves = Some(res),
                res = &mut fut_snug, if r_snug.is_none() => r_snug = Some(res),
                res = &mut fut_small, if r_small.is_none() => r_small = Some(res),
                res = &mut fut_stays => panic!("stays finished before release: {}", res.status()),
            }
        }
        stays_release.notify_one();
        let r_stays = fut_stays.await;
        for res in [
            r_stays,
            r_leaves.expect("leaves"),
            r_snug.expect("snug"),
            r_small.expect("small"),
        ] {
            assert_eq!(res.status(), StatusCode::OK, "{label}");
        }
        assert_eq!(
            decode.seen(),
            vec!["prime", "stays", "leaves", "snug", "small"],
            "best-fit must admit snug before small ({label})"
        );
    }
}

#[tokio::test]
async fn standalone_http_pair_sent_uncached_tokens_holds_on_prefill_and_decode() {
    for role in ["prefill", "decode"] {
        let prefill = GatedChats::start("{}").await;
        let decode = GatedChats::start(r#"{"choices":[]}"#).await;
        let gated = if role == "prefill" { &prefill } else { &decode };
        let (first_reached, first_release) = gated.hold("first");
        let router = engine_pd_router(
            &sent_uncached_pair_spec(role),
            &[&prefill.url],
            &[&decode.url],
        )
        .await;

        let (p1, _) = tagged_prompt("first", 65, false);
        let fut1 = send_chat(&router, p1, None);
        tokio::pin!(fut1);
        tokio::select! {
            biased;
            waited = tokio::time::timeout(Duration::from_secs(5), first_reached.notified()) => {
                waited.expect("first reached gated worker");
            }
            res = &mut fut1 => panic!("first finished before release: {}", res.status()),
        }

        let (p2, _) = tagged_prompt("second", 65, false);
        let fut2 = send_chat(&router, p2, None);
        tokio::pin!(fut2);
        tokio::select! {
            biased;
            () = wait_held(&router, 1) => {}
            res = &mut fut1 => panic!("first finished early: {}", res.status()),
            res = &mut fut2 => panic!(
                "second must be held under sent.uncached_tokens on {role}, got {}",
                res.status()
            ),
        }
        assert_eq!(counted(&router, "held", ""), 1, "role={role}");
        assert_eq!(gated.seen(), vec!["first"], "role={role}");

        first_release.notify_one();
        let (r1, r2) = tokio::join!(fut1, fut2);
        assert_eq!(r1.status(), StatusCode::OK, "role={role}");
        assert_eq!(r2.status(), StatusCode::OK, "role={role}");
        assert_eq!(gated.seen(), vec!["first", "second"], "role={role}");
    }
}

#[tokio::test]
async fn standalone_http_pair_prefix_affinity_hash_index_honors_routing_tokens() {
    let (p1_url, p1_seen) = spawn_recording_stub("{}").await;
    let (p2_url, p2_seen) = spawn_recording_stub("{}").await;
    let (d1_url, _) = spawn_recording_stub(r#"{"choices":[]}"#).await;
    let router = engine_pd_router(
        hash_prefix_affinity_pair_spec(),
        &[&p1_url, &p2_url],
        &[&d1_url],
    )
    .await;
    let p1 = router
        .worker_registry
        .get_by_url(&p1_url)
        .expect("p1 registered");
    let p2 = router
        .worker_registry
        .get_by_url(&p2_url)
        .expect("p2 registered");

    p2.increment_load();
    p2.increment_load();
    let (prompt, headers) = tagged_prompt("prefix", 16, true);
    let first = send_chat(&router, prompt.clone(), headers.clone()).await;
    assert_eq!(first.status(), StatusCode::OK);
    assert_eq!(
        (seen_by(&p1_seen), seen_by(&p2_seen)),
        (1, 0),
        "initial request lands on idle p1"
    );

    p2.decrement_load();
    p2.decrement_load();
    p1.increment_load();
    p1.increment_load();

    let mut other_headers = HeaderMap::new();
    other_headers.insert(
        "x-smg-routing-tokens",
        HeaderValue::from_static("101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116"),
    );
    let miss = send_chat(&router, "other:hi".to_owned(), Some(other_headers)).await;
    assert_eq!(miss.status(), StatusCode::OK);
    assert_eq!(
        (seen_by(&p1_seen), seen_by(&p2_seen)),
        (1, 1),
        "unmatched tokens steer to idle p2"
    );

    for _ in 0..4 {
        let repeat = send_chat(&router, prompt.clone(), headers.clone()).await;
        assert_eq!(repeat.status(), StatusCode::OK);
    }
    assert_eq!(
        (seen_by(&p1_seen), seen_by(&p2_seen)),
        (5, 1),
        "hash-indexed prefix-affinity must route repeated x-smg-routing-tokens back to p1"
    );
}

#[tokio::test]
async fn standalone_http_count_tokens_honors_routing_tokens_header() {
    let spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"block_size":16,"boundaries":[16]},
        "index":{"*":{"kind":"hash","ttl_s":300}},
        "profiles":{
            "cache_p":{"filter":["healthy"],"score":[{"prefix-affinity":{"weight":4.0}},"least-requests"],"pick":"best"}
        },
        "bindings":[{"match":{"model":"*"},"profile":"cache_p"}]}"#;

    let (p1_url, p1_seen) = spawn_recording_stub(r#"{"input_tokens":16}"#).await;
    let (p2_url, p2_seen) = spawn_recording_stub(r#"{"input_tokens":16}"#).await;
    let router = engine_pd_router(spec, &[&p1_url, &p2_url], &[DECODE]).await;
    let p1 = router
        .worker_registry
        .get_by_url(&p1_url)
        .expect("p1 registered");
    let p2 = router
        .worker_registry
        .get_by_url(&p2_url)
        .expect("p2 registered");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body = || -> CountMessageTokensRequest {
        serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("a count request")
    };
    let (_, headers) = tagged_prompt("count", 16, true);

    p2.increment_load();
    let res = router
        .route_messages_count_tokens(headers.as_ref(), &tenant, body(), UNKNOWN_MODEL_ID)
        .await;
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!((seen_by(&p1_seen), seen_by(&p2_seen)), (1, 0));

    p2.decrement_load();
    p1.increment_load();
    p1.increment_load();
    for _ in 0..3 {
        let res = router
            .route_messages_count_tokens(headers.as_ref(), &tenant, body(), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(res.status(), StatusCode::OK);
    }
    assert_eq!(
        (seen_by(&p1_seen), seen_by(&p2_seen)),
        (4, 0),
        "count_tokens must pass x-smg-routing-tokens so hash-indexed prefix-affinity hits p1"
    );
}

async fn send_count_tokens(
    router: &PDRouter,
    content: String,
    headers: Option<HeaderMap>,
) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body: CountMessageTokensRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": content}],
    }))
    .expect("a count request");
    router
        .route_messages_count_tokens(headers.as_ref(), &tenant, body, UNKNOWN_MODEL_ID)
        .await
}

#[tokio::test]
async fn standalone_http_count_tokens_smallest_first_orders_mixed_hinted_and_unhinted() {
    let spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"gate":{"load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
            "scheduler":{"retry_after_s":{"min":1,"max":5},
                "queues":[{"size":10,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
            {"match":{"model":"*"},"profile":"p","admission":"gate"}
        ]}"#;

    let prefill = GatedChats::start(r#"{"input_tokens":16}"#).await;
    let (ahead_reached, ahead_release) = prefill.hold("ahead");
    let router = engine_pd_router(spec, &[&prefill.url], &[DECODE]).await;
    assert!(!router.policies_need_request_text());

    let (p_ahead, h_ahead) = tagged_prompt("ahead", 4, true);
    let fut_ahead = send_count_tokens(&router, p_ahead, h_ahead);
    tokio::pin!(fut_ahead);
    tokio::select! {
        biased;
        waited = tokio::time::timeout(Duration::from_secs(5), ahead_reached.notified()) => {
            waited.expect("ahead reached prefill");
        }
        res = &mut fut_ahead => panic!("ahead finished early: {}", res.status()),
    }

    let (p_unhinted, _) = tagged_prompt("large_unhinted", 32, false);
    let fut_unhinted = send_count_tokens(&router, p_unhinted, None);
    tokio::pin!(fut_unhinted);
    tokio::select! {
        biased;
        () = wait_held(&router, 1) => {}
        res = &mut fut_ahead => panic!("ahead finished early: {}", res.status()),
        res = &mut fut_unhinted => panic!("large_unhinted finished early: {}", res.status()),
    }

    let (p_malformed, _) = tagged_prompt("large_malformed", 32, false);
    let mut bad_headers = HeaderMap::new();
    bad_headers.insert("x-smg-routing-tokens", HeaderValue::from_static("1,,3"));
    let fut_malformed = send_count_tokens(&router, p_malformed, Some(bad_headers));
    tokio::pin!(fut_malformed);
    tokio::select! {
        biased;
        () = wait_held(&router, 2) => {}
        res = &mut fut_ahead => panic!("ahead finished early: {}", res.status()),
        res = &mut fut_unhinted => panic!("large_unhinted finished early: {}", res.status()),
        res = &mut fut_malformed => panic!("large_malformed finished early: {}", res.status()),
    }

    let (p_small, h_small) = tagged_prompt("small_hinted", 4, true);
    let fut_small = send_count_tokens(&router, p_small, h_small);
    tokio::pin!(fut_small);
    tokio::select! {
        biased;
        () = wait_held(&router, 3) => {}
        res = &mut fut_ahead => panic!("ahead finished early: {}", res.status()),
        res = &mut fut_unhinted => panic!("large_unhinted finished early: {}", res.status()),
        res = &mut fut_malformed => panic!("large_malformed finished early: {}", res.status()),
        res = &mut fut_small => panic!("small_hinted finished early: {}", res.status()),
    }

    ahead_release.notify_one();
    let (r_ahead, r_unhinted, r_malformed, r_small) =
        tokio::join!(fut_ahead, fut_unhinted, fut_malformed, fut_small);
    for res in [r_ahead, r_unhinted, r_malformed, r_small] {
        assert_eq!(res.status(), StatusCode::OK);
    }
    assert_eq!(
        prefill.seen(),
        vec!["ahead", "small_hinted", "large_unhinted", "large_malformed"],
        "smallest-first must dispatch small hinted count before larger unhinted or malformed-hint ones"
    );

    let (ahead2_reached, ahead2_release) = prefill.hold("ahead2");
    let (p_ahead2, h_ahead2) = tagged_prompt("ahead2", 4, true);
    let fut_ahead2 = send_count_tokens(&router, p_ahead2, h_ahead2);
    tokio::pin!(fut_ahead2);
    tokio::select! {
        biased;
        waited = tokio::time::timeout(Duration::from_secs(5), ahead2_reached.notified()) => {
            waited.expect("ahead2 reached prefill");
        }
        res = &mut fut_ahead2 => panic!("ahead2 finished early: {}", res.status()),
    }

    let (p_big_hinted, h_big_hinted) = tagged_prompt("large_hinted", 32, true);
    let fut_big_hinted = send_count_tokens(&router, p_big_hinted, h_big_hinted);
    tokio::pin!(fut_big_hinted);
    tokio::select! {
        biased;
        () = wait_held(&router, 1) => {}
        res = &mut fut_ahead2 => panic!("ahead2 finished early: {}", res.status()),
        res = &mut fut_big_hinted => panic!("large_hinted finished early: {}", res.status()),
    }

    let (p_small_plain, _) = tagged_prompt("small_plain", 4, false);
    let fut_small_plain = send_count_tokens(&router, p_small_plain, None);
    tokio::pin!(fut_small_plain);
    tokio::select! {
        biased;
        () = wait_held(&router, 2) => {}
        res = &mut fut_ahead2 => panic!("ahead2 finished early: {}", res.status()),
        res = &mut fut_big_hinted => panic!("large_hinted finished early: {}", res.status()),
        res = &mut fut_small_plain => panic!("small_plain finished early: {}", res.status()),
    }

    ahead2_release.notify_one();
    let (r_a2, r_big, r_sp) = tokio::join!(fut_ahead2, fut_big_hinted, fut_small_plain);
    for res in [r_a2, r_big, r_sp] {
        assert_eq!(res.status(), StatusCode::OK);
    }
    assert_eq!(
        prefill.seen(),
        vec![
            "ahead",
            "small_hinted",
            "large_unhinted",
            "large_malformed",
            "ahead2",
            "small_plain",
            "large_hinted",
        ],
        "smallest-first must also dispatch small unhinted count before larger hinted one"
    );
}

#[tokio::test]
async fn standalone_http_count_tokens_charges_warmed_pair_prefill_sent_tokens_limit() {
    let spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"gate":{"load_limits":{"prefill":[{"limit":10,"metrics":[{"name":"sent.tokens"}]}]},
            "scheduler":{"retry_after_s":{"min":1,"max":5},
                "queues":[{"size":4,"timeout_ms":60000}]}}},
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
            {"match":{"model":"*"},"profile":"p"}
        ]}"#;

    let prefill = GatedChats::start(r#"{"input_tokens":16}"#).await;
    let decode = GatedChats::start(r#"{"choices":[]}"#).await;
    let router = engine_pd_router(spec, &[&prefill.url], &[&decode.url]).await;

    let (warm_prompt, _) = tagged_prompt("warm", 4, false);
    let warm = send_chat(&router, warm_prompt, None).await;
    assert_eq!(warm.status(), StatusCode::OK);

    let (count_reached, count_release) = prefill.hold("count");
    let (count_prompt, _) = tagged_prompt("count", 20, false);
    let fut_count = send_count_tokens(&router, count_prompt, None);
    tokio::pin!(fut_count);
    tokio::select! {
        biased;
        waited = tokio::time::timeout(Duration::from_secs(5), count_reached.notified()) => {
            waited.expect("count reached prefill");
        }
        res = &mut fut_count => panic!("count finished before release: {}", res.status()),
    }

    let (chat_prompt, _) = tagged_prompt("chat", 4, false);
    let fut_chat = send_chat(&router, chat_prompt, None);
    tokio::pin!(fut_chat);
    tokio::select! {
        biased;
        () = wait_held(&router, 1) => {}
        res = &mut fut_count => panic!("count finished early: {}", res.status()),
        res = &mut fut_chat => panic!(
            "concurrent chat must wait while unhinted count holds pair prefill sent.tokens, got {}",
            res.status()
        ),
    }
    assert_eq!(counted(&router, "held", ""), 1);
    assert_eq!(prefill.seen(), vec!["warm", "count"]);

    count_release.notify_one();
    let (r_count, r_chat) = tokio::join!(fut_count, fut_chat);
    assert_eq!(r_count.status(), StatusCode::OK);
    assert_eq!(r_chat.status(), StatusCode::OK);
    assert_eq!(prefill.seen(), vec!["warm", "count", "chat"]);
}

#[tokio::test]
async fn standalone_http_count_tokens_charges_warmed_pair_prefill_bucket() {
    let spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
            "bucketed":{"filter":["healthy"],"score":[{"bucket":{"abs_threshold":64,"rel_threshold":1.5,"adjust_interval_s":60}}],"pick":"best"},
            "plain_single":{"filter":["healthy"],"score":["least-requests"],"pick":"best"},
            "plain_decode":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"bucketed","decode":"plain_decode"}},
            {"match":{"model":"*"},"profile":"plain_single"}
        ]}"#;

    let (p1_url, p1_seen) = spawn_recording_stub(r#"{"input_tokens":100}"#).await;
    let (p2_url, p2_seen) = spawn_recording_stub(r#"{"input_tokens":100}"#).await;
    let (d1_url, _) = spawn_recording_stub(r#"{"choices":[]}"#).await;
    let router = engine_pd_router(spec, &[&p1_url, &p2_url], &[&d1_url]).await;
    let p1 = router
        .worker_registry
        .get_by_url(&p1_url)
        .expect("p1 registered");
    let p2 = router
        .worker_registry
        .get_by_url(&p2_url)
        .expect("p2 registered");

    let warm = send_chat(&router, "hi".to_owned(), None).await;
    assert_eq!(warm.status(), StatusCode::OK);
    let (other, owner_seen, other_seen) = match (seen_by(&p1_seen), seen_by(&p2_seen)) {
        (1, 0) => (p2, p1_seen, p2_seen),
        (0, 1) => (p1, p2_seen, p1_seen),
        both => panic!("first pair chat should hit exactly one prefill worker, saw {both:?}"),
    };

    other.increment_load();
    let count_res = send_count_tokens(&router, "x".repeat(400), None).await;
    other.decrement_load();
    assert_eq!(count_res.status(), StatusCode::OK);
    assert_eq!(
        (seen_by(&owner_seen), seen_by(&other_seen)),
        (2, 0),
        "plain single least-requests should send unhinted count_tokens to the warmed bucket owner"
    );

    let second = send_chat(&router, "hi".to_owned(), None).await;
    assert_eq!(second.status(), StatusCode::OK);
    assert_eq!(
        (seen_by(&owner_seen), seen_by(&other_seen)),
        (2, 1),
        "large unhinted count_tokens must book into the warmed prefill bucket so the second pair spills to the lighter worker"
    );
}

async fn igw_gateway_with_loads(
    config: &RouterConfig,
    workers: &[(&str, &str, WorkerType, i32)],
) -> Arc<Gateway> {
    use openai_protocol::model_card::ModelCard;
    use smg_grand_central::engine::{InProcess, WorkerData};
    use smg_worker::{
        identity::basic::ConnectionMode,
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
        test_support::no_health_check,
    };
    use tokio::sync::watch;

    use crate::{
        app_context::testing::app_context_placed_by,
        routers::grpc::backend_client::BasicWorkerBuilder, server::ServerConfig,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let mut queued = Vec::with_capacity(workers.len());
    for &(url, model, role, waiting) in workers {
        let worker = BasicWorkerBuilder::new(url.to_owned())
            .worker_type(role)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(model))
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::new(worker));
        queued.push((url.to_owned(), one_rank_load_reqs_only(waiting, 0.0, 0.0)));
    }
    let document = config.policy_document().expect("igw flag policy");
    let spec = config
        .hosted_policy(&document, &config.stage_table(None))
        .expect("valid igw spec");
    let (feed, loads) = watch::channel(LoadSnapshot::from_loads_for_test(queued));
    let members = Arc::clone(&registry);
    let (engine, task) = InProcess::start(spec, WorkerData::of(members, Some(loads), None));
    let mut task = Box::pin(task);
    assert!(futures::poll!(&mut task).is_pending());
    let policies =
        PolicyRegistry::for_engine(config.policy.clone(), config.routing_key_override.clone());
    policies.set_engine(engine);
    #[expect(
        clippy::disallowed_methods,
        reason = "test engine upkeep task lives for the duration of the case"
    )]
    let _upkeep = tokio::spawn(async move {
        let _feed = feed;
        task.await;
    });
    let app = app_context_placed_by(policies, config.clone(), registry);
    let server = ServerConfig::minimal(config.clone());
    Box::pin(Gateway::from_config(&server, &app))
        .await
        .expect("igw gateway")
}

async fn count_for(gateway: &Gateway, model: &str) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body: CountMessageTokensRequest = serde_json::from_value(json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("a count request");
    gateway
        .route_messages_count_tokens(None, &tenant, body, model)
        .await
}

#[tokio::test]
async fn igw_http_pd_count_tokens_sheds_under_prefill_overload_while_regular_stays_unprotected() {
    let base_igw = RouterConfig {
        grand_central: true,
        enable_igw: true,
        worker_overload_shed: true,
        ..RouterConfig::default()
    };

    // 1) Steers around an overloaded prefill to an idle prefill even with zero decode workers.
    let (over_url, over_seen) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
    let (free_url, free_seen) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
    let gateway = Box::pin(igw_gateway_with_loads(
        &base_igw,
        &[
            (&over_url, "pd-m", WorkerType::Prefill, 12),
            (&free_url, "pd-m", WorkerType::Prefill, 0),
        ],
    ))
    .await;
    for _ in 0..4 {
        let res = count_for(&gateway, "pd-m").await;
        assert_eq!(res.status(), StatusCode::OK);
    }
    assert_eq!(
        (seen_by(&over_seen), seen_by(&free_seen)),
        (0, 4),
        "IGW HTTP PD count_tokens must steer around an overloaded prefill worker"
    );

    // 2) Sheds when all prefills are overloaded, while an equally overloaded regular worker is
    //    still served because plain single workers omit default overload limits.
    let (pd_url, pd_seen) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
    let (reg_url, reg_seen) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
    let gateway = Box::pin(igw_gateway_with_loads(
        &base_igw,
        &[
            (&pd_url, "pd-m", WorkerType::Prefill, 12),
            (&reg_url, "reg-m", WorkerType::Regular, 12),
        ],
    ))
    .await;
    let pd_res = count_for(&gateway, "pd-m").await;
    assert_eq!(
        pd_res.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "IGW HTTP PD count_tokens must shed under default prefill overload limits"
    );
    assert_eq!(
        error::extract_error_code_from_response(&pd_res),
        "no_prefill_servers"
    );
    assert_eq!(seen_by(&pd_seen), 0);

    let reg_res = count_for(&gateway, "reg-m").await;
    assert_eq!(
        reg_res.status(),
        StatusCode::OK,
        "IGW regular single HTTP workers must stay unprotected until overload flags are stated"
    );
    assert_eq!(seen_by(&reg_seen), 1);

    // 3) Stating --worker-overload-protection sheds both prefill and regular workers.
    let (pd_url2, pd_seen2) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
    let (reg_url2, reg_seen2) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
    let protected_igw = RouterConfig {
        worker_overload_stated: (true, true),
        ..base_igw
    };
    let gateway = Box::pin(igw_gateway_with_loads(
        &protected_igw,
        &[
            (&pd_url2, "pd-m", WorkerType::Prefill, 12),
            (&reg_url2, "reg-m", WorkerType::Regular, 12),
        ],
    ))
    .await;
    assert_eq!(
        count_for(&gateway, "pd-m").await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        count_for(&gateway, "reg-m").await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!((seen_by(&pd_seen2), seen_by(&reg_seen2)), (0, 0));
}

#[tokio::test]
async fn igw_http_pd_count_tokens_holds_on_prefill_scheduler_without_decode_workers() {
    use smg_grand_central::document::PolicySpec;

    use crate::{
        app_context::testing::app_context_placed_by,
        config::types::{PolicyConfig, RoutingKeyOverrideConfig},
        routers::grpc::backend_client::BasicWorkerBuilder,
    };

    let spec_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"gate":{
            "load_limits":{
                "prefill":[{"limit":1,"metrics":[{"name":"sent.requests"}]}],
                "decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]
            },
            "scheduler":{"retry_after_s":{"min":1,"max":5},
                "queues":[{"size":4,"timeout_ms":60000}]}}},
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
            {"match":{"model":"*"},"profile":"p"}
        ]}"#;
    let document: PolicySpec = serde_json::from_str(spec_json).expect("a policy spec");
    let registry = Arc::new(WorkerRegistry::new());
    let prefill = GatedChats::start(r#"{"input_tokens":16}"#).await;
    let worker = BasicWorkerBuilder::new(prefill.url.clone())
        .worker_type(WorkerType::Prefill)
        .build();
    worker.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::new(worker));

    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    let engine = engine_under(&registry, &document);
    policies.set_engine(engine);
    tokio::task::yield_now().await;

    let config = RouterConfig {
        grand_central: true,
        enable_igw: true,
        ..RouterConfig::default()
    };
    let app = app_context_placed_by(policies, config, registry);
    let router = PDRouter::new(&app).await.expect("igw pd router");

    let (first_reached, first_release) = prefill.hold("first");
    let (p1, _) = tagged_prompt("first", 4, false);
    let fut_first = send_count_tokens(&router, p1, None);
    tokio::pin!(fut_first);
    tokio::select! {
        biased;
        waited = tokio::time::timeout(Duration::from_secs(5), first_reached.notified()) => {
            waited.expect("first count reached prefill even with zero decode workers");
        }
        res = &mut fut_first => panic!("first count finished early: {}", res.status()),
    }

    let (p2, _) = tagged_prompt("second", 4, false);
    let fut_second = send_count_tokens(&router, p2, None);
    tokio::pin!(fut_second);
    tokio::select! {
        biased;
        () = wait_held(&router, 1) => {}
        res = &mut fut_first => panic!("first count finished early: {}", res.status()),
        res = &mut fut_second => panic!(
            "second count must hold under pd-pair prefill load limit, got {}",
            res.status()
        ),
    }
    assert_eq!(counted(&router, "held", ""), 1);
    assert_eq!(prefill.seen(), vec!["first"]);

    first_release.notify_one();
    let (r1, r2) = tokio::join!(fut_first, fut_second);
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(prefill.seen(), vec!["first", "second"]);
}
