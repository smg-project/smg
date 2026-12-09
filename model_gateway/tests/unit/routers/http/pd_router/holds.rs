//! The cases of what an admission of the policy spec holds on the pair
//! route: a token count, and a pair with the prefill admission on. The
//! count is a single request over the prefill pool. Each waits in its
//! route for its ticket's turn, with no byte sent. A prefill worker counts
//! the count then, and both workers answer the pair. A wait that runs out
//! answers the hold's 503.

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

/// The decode worker's address. Nothing listens there: a count reaches no
/// decode.
const DECODE: &str = "http://127.0.0.1:9721";

/// A pair router over one prefill worker at `prefill` and its decode,
/// whose engine holds a single request behind one send on a worker
/// ([`holding_engine`]). A ticket waits `wait_ms` at the longest.
fn holding_router(prefill: &str, wait_ms: u32) -> PDRouter {
    let router = create_test_pd_router();
    register_fleet(&router, Shape::Parallel, prefill, &[DECODE]);
    let engine = holding_engine(&router.worker_registry, wait_ms, false);
    router.policy_registry.set_engine(engine);
    router
}

/// The request ahead of a count: it takes the prefill worker's one send
/// and keeps it until it is dropped.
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

/// One count on `router`, for a tenant that states no band.
async fn count(router: &PDRouter) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let written = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let body = serde_json::from_value(written).expect("a count request");
    let counting = router.route_messages_count_tokens(None, &tenant, body, UNKNOWN_MODEL_ID);
    counting.await
}

/// A count that an admission holds waits in its route. A request ahead
/// takes the prefill worker's one send. The count takes a ticket and
/// waits, and no byte of it reaches the worker. The turn comes behind that
/// request's end, at the engine's upkeep, and the worker counts it then.
/// The clock is the machine's own: the count reaches a server.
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

/// A held count whose wait runs out is answered the hold's 503 under its
/// own code, with the admission's retry hint. Nothing listens at its
/// prefill worker's address: no byte is sent.
#[tokio::test(start_paused = true)]
async fn a_held_token_count_whose_wait_runs_out_is_answered_503() {
    let router = holding_router("http://127.0.0.1:9720", 50);
    let _ahead = ahead_of(&router);
    let late = count(&router).await;
    assert_eq!(late.status(), StatusCode::SERVICE_UNAVAILABLE);
    let code = error::extract_error_code_from_response(&late);
    assert_eq!(code, HOLD_TIMEOUT_CODE);
    let hint = late.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|sent| sent.to_str().ok()), Some("3"));
}

/// A pair router with the prefill admission on, one seat a prefill worker
/// and a queue of one, over one prefill worker at `prefill` and one decode
/// at `decode`. Its engine holds a pair behind one send on a prefill
/// ([`holding_engine`]). A ticket waits `wait_ms` at the longest, and the
/// queue's own wait is far past a case's.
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

/// The pair ahead of a request, by the route's own selection: it takes the
/// prefill worker's one send and the prefill admission's one seat, and
/// keeps both until it is dropped.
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

/// One generate request on `router`, for a tenant that states no band.
async fn generate(router: &PDRouter) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body = serde_json::from_value(json!({"text": "hi"})).expect("a generate request");
    let generating = router.route_generate(None, &tenant, body, UNKNOWN_MODEL_ID);
    generating.await
}

/// How many requests a recording stub has seen.
fn seen_by<T>(stub: &std::sync::Mutex<Vec<T>>) -> usize {
    stub.lock().map_or(0, |seen| seen.len())
}

/// A pair that an admission holds waits in its route, with the prefill
/// admission on. A pair ahead takes the prefill worker's one send and its
/// one seat. The request takes a ticket and waits by it: it stands in no
/// queue of the prefill admission, and no byte of it reaches a worker. The
/// turn comes behind that pair's end, at the engine's upkeep. The request
/// is asked again with its ticket and takes the seat, and both workers
/// answer it. The clock is the machine's own: the request reaches two
/// servers.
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

/// A held pair whose wait runs out is answered the hold's 503 under its
/// own code, with the admission's retry hint, with the prefill admission
/// on. Nothing listens at its workers' addresses: no byte is sent.
#[tokio::test(start_paused = true)]
async fn a_held_pair_whose_wait_runs_out_is_answered_503() {
    let router = holding_pair_router("http://127.0.0.1:9720", DECODE, 50);
    let _ahead = pair_ahead_of(&router).await;
    let late = generate(&router).await;
    assert_eq!(late.status(), StatusCode::SERVICE_UNAVAILABLE);
    let code = error::extract_error_code_from_response(&late);
    assert_eq!(code, HOLD_TIMEOUT_CODE);
    let hint = late.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|sent| sent.to_str().ok()), Some("3"));
}

/// What the page of `router`'s engine counts in an admission's `family`,
/// summed over the rows whose labels end with `last`.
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

/// The ask behind a held pair's turn states the turned ticket. Each round
/// of the route's wait counts the runs of its selection anew
/// ([`PlacementInputs::at_run`]): the first run behind a turn states the
/// pair as it stands, with its ticket, and the engine takes the turn up.
/// A run stated as asked again states no ticket. Were the count kept
/// across the wait, the pair would pass the hold by that word, and its
/// turn would stay on file until its host gave it up. So the ticket ends
/// `turn`, and none ends given up or abandoned.
#[tokio::test]
async fn the_ask_behind_a_held_pairs_turn_states_its_ticket() {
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
