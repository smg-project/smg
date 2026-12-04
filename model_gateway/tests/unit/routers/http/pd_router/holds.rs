//! The cases of a token count that an admission of the policy spec holds,
//! on the pair route. The count is a single request over the prefill pool.
//! It waits in its route for its ticket's turn, with no byte sent, and a
//! prefill worker counts it then. A wait that runs out answers the hold's
//! 429.

use std::time::Duration;

use serde_json::json;

use super::{
    tests::{create_test_pd_router, register_fleet, spawn_recording_stub, Shape},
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
    .expect("the line has room")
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

/// A held count whose wait runs out is answered the hold's 429 under its
/// own code, with the admission's retry hint. Nothing listens at its
/// prefill worker's address: no byte is sent.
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
