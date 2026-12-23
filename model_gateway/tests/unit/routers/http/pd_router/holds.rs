use std::time::Duration;

use serde_json::json;

use super::{
    tests::{
        create_test_pd_router, register_fleet, spawn_recording_stub, spawn_stub, Shape,
        PENDING_ANSWER,
    },
    *,
};
use crate::{
    routers::common::placement::{
        hold::{engine_under, holding_engine, in_flight_spec, until},
        HOLD_TIMEOUT_CODE,
    },
    tenant::TenantKey,
};

const DECODE: &str = "http://127.0.0.1:9721";

fn holding_router(prefill: &str, wait_ms: u32) -> PDRouter {
    let router = create_test_pd_router();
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
        ..create_test_pd_router()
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
    let router = create_test_pd_router();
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
    let router = create_test_pd_router();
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
