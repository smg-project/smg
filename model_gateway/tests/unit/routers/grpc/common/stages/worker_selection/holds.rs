//! The cases of a pair that an admission of the policy spec holds, through
//! the stage's entry, in the pair mode and in the encode mode. The pair
//! waits in the stage for its turn and is placed then, and the time on its
//! ticket is no part of the queue bound. A wait that runs out answers the
//! hold's 429. The encode mode's pair is that of a request with no item.

use axum::http::StatusCode;

use super::{
    tests::{prepared_ctx_of, register_pd_workers, round_robin_pd_stage},
    *,
};
use crate::routers::common::placement::{hold::holding_engine, HOLD_TIMEOUT_CODE};

const MODEL: &str = "test-model";

/// A stage of `mode` over one prefill and one decode of [`MODEL`], whose
/// engine holds a pair behind one send on the prefill ([`holding_engine`]).
/// A ticket waits `wait_ms` at the longest.
fn holding_stage(
    mode: WorkerSelectionMode,
    wait_ms: u32,
) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 1);
    let mut stage = round_robin_pd_stage(Arc::clone(&registry));
    stage.mode = mode;
    let engine = holding_engine(&registry, wait_ms, true);
    stage.policy_registry.set_engine(engine);
    (stage, registry)
}

/// A generate request's context for [`MODEL`], accepted now. It carries
/// no item.
fn accepted_now(registry: &Arc<WorkerRegistry>) -> RequestContext {
    let body = serde_json::json!({"model": MODEL, "text": "Hello"});
    prepared_ctx_of(Arc::clone(registry), Some(AcceptedAt::clock_now()), body)
}

/// A pair that an admission holds waits in a stage of `mode`. The first
/// pair takes the prefill's one send and keeps it with its context. The
/// second waits five seconds on its ticket, past the queue bound of two:
/// the stage moves the pair's acceptance on by the wait, so that time is
/// no part of the bound. The turn comes behind the first pair's end, and
/// the pair is placed then.
async fn waits_past_the_queue_bound_and_is_placed(mode: WorkerSelectionMode) {
    let (stage, registry) = holding_stage(mode, 60_000);
    let stage = stage.with_queue_timeout(Duration::from_secs(2));
    let mut first = accepted_now(&registry);
    let placed = stage.execute(&mut first).await;
    assert!(placed.is_ok(), "the line has room");
    let mut held = accepted_now(&registry);
    {
        let waiting = stage.execute(&mut held);
        tokio::pin!(waiting);
        let waits = tokio::time::timeout(Duration::from_secs(5), &mut waiting).await;
        assert!(waits.is_err(), "the pair waits for its turn");
        drop(first);
        let placed = waiting.await;
        assert!(placed.is_ok(), "the pair is placed at its turn");
    }
    assert!(held.state.workers.is_some(), "the stage placed the pair");
}

/// A held pair whose wait runs out in a stage of `mode` is answered the
/// hold's 429 under its own code, with the admission's retry hint, and no
/// worker.
async fn is_answered_429_where_its_wait_runs_out(mode: WorkerSelectionMode) {
    let (stage, registry) = holding_stage(mode, 50);
    let mut first = accepted_now(&registry);
    let placed = stage.execute(&mut first).await;
    assert!(placed.is_ok(), "the line has room");
    let mut held = accepted_now(&registry);
    let Err(late) = stage.execute(&mut held).await else {
        panic!("no turn came");
    };
    assert_eq!(late.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&late);
    assert_eq!(code, HOLD_TIMEOUT_CODE);
    let hint = late.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|sent| sent.to_str().ok()), Some("3"));
    assert!(held.state.workers.is_none());
}

#[tokio::test(start_paused = true)]
async fn a_held_pair_waits_in_the_stage_past_the_queue_bound_and_is_placed() {
    waits_past_the_queue_bound_and_is_placed(WorkerSelectionMode::PrefillDecode).await;
}

#[tokio::test(start_paused = true)]
async fn a_held_pair_whose_wait_runs_out_is_answered_429() {
    is_answered_429_where_its_wait_runs_out(WorkerSelectionMode::PrefillDecode).await;
}

#[tokio::test(start_paused = true)]
async fn a_held_pair_of_the_encode_mode_waits_in_the_stage_and_is_placed() {
    waits_past_the_queue_bound_and_is_placed(WorkerSelectionMode::EncodePrefillDecode).await;
}

#[tokio::test(start_paused = true)]
async fn a_held_pair_of_the_encode_mode_whose_wait_runs_out_is_answered_429() {
    is_answered_429_where_its_wait_runs_out(WorkerSelectionMode::EncodePrefillDecode).await;
}
