//! Here a token count is a single request to the prefill pool. Pairs also face prefill
//! admission. Neither request states a band. Engine upkeep grants a turn after the preceding
//! request ends. Cases that reach servers use real time. Hold timeouts need no listeners.

use std::time::Duration;

use serde_json::json;

use super::{
    tests::{create_test_pd_router, register_fleet, spawn_recording_stub, Shape, PENDING_ANSWER},
    *,
};
use crate::{
    routers::common::placement::{hold::holding_engine, HOLD_TIMEOUT_CODE},
    tenant::TenantKey,
};

const DECODE: &str = "http://127.0.0.1:9721";

/// `holding_engine` holds a single request behind one send for at most `wait_ms`.
fn holding_router(prefill: &str, wait_ms: u32) -> PDRouter {
    let router = create_test_pd_router();
    register_fleet(&router, Shape::Parallel, prefill, &[DECODE]);
    let engine = holding_engine(&router.worker_registry, wait_ms, false);
    router.policy_registry.set_engine(engine);
    router
}

/// Holds the prefill worker's only send until drop.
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

/// `holding_engine` holds a pair behind one prefill send for at most `wait_ms`.
/// Prefill admission has one seat per worker and one queue slot. Its queue timeout
/// outlasts the test.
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

/// Holds both the prefill send and the admission seat until drop.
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

/// The pair waits outside the prefill queue and takes the seat when it returns with its ticket.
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

/// Sum admission rows in `family` whose labels end in `last`.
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

/// Beside a supplied spec the gateway keeps no prefill admission of its own. The spec's load
/// limit of the `prefill` role then bounds the prefill worker, and its ticket is the one wait.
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
