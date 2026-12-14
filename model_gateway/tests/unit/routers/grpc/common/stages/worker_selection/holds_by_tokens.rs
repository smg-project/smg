//! A prefill counts the uncached tokens of each cold prompt until its pair ends.

use axum::http::StatusCode;
use smg_grand_central::{document::PolicySpec, engine::AdmissionResult};

use super::{
    tests::{prepared_ctx_of, register_pd_workers, round_robin_pd_stage},
    *,
};
use crate::routers::common::placement::{
    hold::{engine_under, read},
    HOLD_FULL_CODE, HOLD_TIMEOUT_CODE,
};

const MODEL: &str = "test-model";

/// The tokens that the cases' load limit takes a prefill: one large
/// prompt.
const ROOM: usize = 12;

/// The time a case sleeps where no turn may come: five seconds. The
/// engine's upkeep comes once a second, so four whole passes of it read
/// the load limit meanwhile.
const NO_TURN: Duration = Duration::from_secs(5);

/// A stage of the pair mode over one prefill and one decode of [`MODEL`],
/// with the engine in process and no controller. Its admission holds a
/// pair in `enforce` behind a load limit of the binding's prefill side
/// that reads the tokens left to prefill (`sent.uncached_tokens`),
/// [`ROOM`] of them a worker. The admission keeps `tickets` tickets, each
/// for `wait_ms` at the longest, and hints three seconds. The gateway's
/// own check takes the spec over its own table, as its start does, and
/// the engine's task runs on the case's runtime, so a turn comes at its
/// upkeep ([`engine_under`]).
fn token_stage(wait_ms: u32, tickets: u32) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 1);
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":{{
                    "prefill":[{{
                        "limit":{ROOM},
                        "metrics":[{{"name":"sent.uncached_tokens"}}]
                    }}]
                }},
                "scheduler":{{"mode":"enforce","retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":{tickets},
                        "timeout_ms":{wait_ms}}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair",
                "profile":{{"prefill":"p","decode":"p"}},"admission":"batch"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    stage
        .policy_registry
        .set_engine(engine_under(&registry, &document));
    (stage, registry)
}

/// A generate request's context for [`MODEL`], accepted now, whose prompt
/// is `tokens` token ids. It carries no item.
fn sized(registry: &Arc<WorkerRegistry>, tokens: usize) -> RequestContext {
    let body = serde_json::json!({"model": MODEL, "text": "Hello"});
    let mut ctx = prepared_ctx_of(Arc::clone(registry), Some(AcceptedAt::clock_now()), body);
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; tokens],
    });
    ctx
}

/// The requests that the stage's engine counts as passed at once, and the
/// tickets it gave.
fn passed_and_tickets(stage: &WorkerSelectionStage) -> (u64, u64) {
    let engine = stage.policy_registry.engine();
    let (mut passes, mut tickets) = (0, 0);
    engine
        .expect("the stage's engine")
        .admission_counts(|row| match row.result {
            AdmissionResult::Passed => passes += row.count,
            AdmissionResult::Held => tickets += row.count,
            _ => {}
        });
    (passes, tickets)
}

#[tokio::test(start_paused = true)]
async fn a_wave_of_pairs_waits_for_its_prefills_tokens_and_goes_in_turn() {
    let (stage, registry) = token_stage(60_000, 4);
    let mut first = sized(&registry, ROOM);
    let placed = stage.execute(&mut first).await;
    assert!(placed.is_ok(), "the limit has room for one large prompt");
    let mut second = sized(&registry, ROOM);
    let mut third = sized(&registry, ROOM);
    let mut fourth = sized(&registry, ROOM);
    let mut second_turn = Box::pin(stage.execute(&mut second));
    let mut third_turn = Box::pin(stage.execute(&mut third));
    let mut fourth_turn = Box::pin(stage.execute(&mut fourth));
    // Each pair takes its ticket at its first poll, in the wave's order.
    let polled = futures::poll!(second_turn.as_mut());
    assert!(polled.is_pending(), "the prefill is full: the second waits");
    let polled = futures::poll!(third_turn.as_mut());
    assert!(polled.is_pending(), "the prefill is full: the third waits");
    let polled = futures::poll!(fourth_turn.as_mut());
    assert!(polled.is_pending(), "the prefill is full: the fourth waits");
    tokio::time::sleep(NO_TURN).await;
    let polled = futures::poll!(second_turn.as_mut());
    assert!(polled.is_pending(), "no room came: the wave waits on");

    drop(first);
    let placed = second_turn.await;
    assert!(
        placed.is_ok(),
        "the second pair goes at the first one's end"
    );
    assert!(
        second.state.workers.is_some(),
        "the stage placed the second"
    );
    tokio::time::sleep(NO_TURN).await;
    let polled = futures::poll!(third_turn.as_mut());
    assert!(
        polled.is_pending(),
        "the third pair waits behind the second"
    );
    let polled = futures::poll!(fourth_turn.as_mut());
    assert!(
        polled.is_pending(),
        "the fourth pair waits behind the third"
    );
    assert_eq!(passed_and_tickets(&stage), (1, 3), "one passed, three held");

    drop(second);
    let placed = third_turn.await;
    assert!(
        placed.is_ok(),
        "the third pair goes at the second one's end"
    );
    assert!(third.state.workers.is_some(), "the stage placed the third");
    tokio::time::sleep(NO_TURN).await;
    let polled = futures::poll!(fourth_turn.as_mut());
    assert!(
        polled.is_pending(),
        "the fourth pair waits behind the third"
    );

    drop(third);
    let placed = fourth_turn.await;
    assert!(
        placed.is_ok(),
        "the fourth pair goes at the third one's end"
    );
    assert!(
        fourth.state.workers.is_some(),
        "the stage placed the fourth"
    );
}

#[tokio::test(start_paused = true)]
async fn a_pair_held_by_its_prefills_tokens_whose_wait_runs_out_is_answered_429() {
    let (stage, registry) = token_stage(50, 4);
    let mut first = sized(&registry, ROOM);
    let placed = stage.execute(&mut first).await;
    assert!(placed.is_ok(), "the limit has room for one large prompt");
    let mut held = sized(&registry, ROOM);
    let Err(late) = stage.execute(&mut held).await else {
        panic!("no turn came");
    };
    let limit = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(read(&late), (limit, HOLD_TIMEOUT_CODE, Some("3")));
    assert!(held.state.workers.is_none(), "a refused pair has no worker");
}

#[tokio::test(start_paused = true)]
async fn a_pair_behind_a_full_queue_of_its_prefills_tokens_is_answered_429() {
    let (stage, registry) = token_stage(60_000, 1);
    let mut first = sized(&registry, ROOM);
    let placed = stage.execute(&mut first).await;
    assert!(placed.is_ok(), "the limit has room for one large prompt");
    let mut waited = sized(&registry, ROOM);
    let mut turn = Box::pin(stage.execute(&mut waited));
    let polled = futures::poll!(turn.as_mut());
    assert!(polled.is_pending(), "the second pair takes the one ticket");

    let mut late = sized(&registry, ROOM);
    let Err(full) = stage.execute(&mut late).await else {
        panic!("the queue is full");
    };
    let limit = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(read(&full), (limit, HOLD_FULL_CODE, Some("3")));
    assert!(late.state.workers.is_none(), "a refused pair has no worker");

    drop(first);
    let placed = turn.await;
    assert!(
        placed.is_ok(),
        "the waiting pair goes at the first one's end"
    );
    assert!(waited.state.workers.is_some(), "the stage placed the pair");
}

#[tokio::test(start_paused = true)]
async fn the_tokens_of_a_pair_leave_its_prefills_limit_at_its_end() {
    let (stage, registry) = token_stage(60_000, 4);
    let mut first = sized(&registry, ROOM);
    let placed = stage.execute(&mut first).await;
    assert!(placed.is_ok(), "the limit has room for one large prompt");
    let mut second = sized(&registry, ROOM);
    let mut turn = Box::pin(stage.execute(&mut second));
    let polled = futures::poll!(turn.as_mut());
    assert!(polled.is_pending(), "the second large pair waits");
    drop(first);
    let placed = turn.await;
    assert!(
        placed.is_ok(),
        "the second pair goes at the first one's end"
    );
    drop(second);

    let mut most = sized(&registry, ROOM - 1);
    let placed = stage.execute(&mut most).await;
    assert!(
        placed.is_ok(),
        "nothing of the wave is left: the prefill has room"
    );
    let mut rest = sized(&registry, 1);
    let placed = stage.execute(&mut rest).await;
    assert!(placed.is_ok(), "the two fill the limit to its last token");
    let mut over = sized(&registry, 1);
    let mut turn = Box::pin(stage.execute(&mut over));
    let polled = futures::poll!(turn.as_mut());
    assert!(polled.is_pending(), "the prefill stands at its limit");
    assert_eq!(passed_and_tickets(&stage), (3, 2), "three passed, two held");
}
