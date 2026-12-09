//! The cases of a pair that an admission of the policy spec holds, through
//! the stage's entry, in the pair mode and in the encode mode. The pair
//! waits in the stage for its turn and is placed then, and the time on its
//! ticket is no part of the queue bound. A wait that runs out answers the
//! hold's 429. The encode mode's pair is that of a request with no item.
//! One case ahead of the last asks an encode request with an item of its
//! `epd` binding's limit in `enforce`.
//!
//! One case is of a pair that waits in the stage for a prefill's slot
//! under an admission's limit in `enforce`.
//!
//! A request with an item waits the same way under an admission of an
//! `epd` binding, and the engine is asked for it once ahead of its turn.

use axum::http::StatusCode;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{AdmissionResult, Members, WorkerData},
};

use super::{
    pair_callers::side_shadows,
    tests::{prepared_ctx_of, register_pd_workers, round_robin_pd_stage},
    *,
};
use crate::{
    config::RouterConfig,
    routers::common::placement::{
        hold::holding_engine, tests::engine_on, HOLD_TIMEOUT_CODE, POLICY_RATE_LIMIT_CODE,
    },
};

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
    assert!(placed.is_ok(), "the load limit has room");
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
    assert!(placed.is_ok(), "the load limit has room");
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

/// A stage of the encode mode over one encoder, one prefill and one decode
/// of [`MODEL`]. Its engine runs the stock encode document, every side by
/// turns, under an admission whose one limit passes one request a minute,
/// in `enforce`.
fn limiting_encode_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = tests::ec_registry(
        MODEL,
        &[
            (9160, WorkerType::Encode, "ECCPUConnector"),
            (9161, WorkerType::Prefill, "ECCPUConnector"),
            (9162, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let mut stage = round_robin_pd_stage(Arc::clone(&registry));
    stage.mode = WorkerSelectionMode::EncodePrefillDecode;
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let limits = serde_json::json!([
        { "by": "admission", "requests_per_minute": 1, "mode": "enforce" }
    ]);
    let document = placement::hold::limited_spec(presets.expect("the encode presets"), limits);
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    engine_on(&stage.policy_registry, spec);
    (stage, registry)
}

/// An encode request is asked of its `epd` binding's admission, through
/// the stage. The limit passes one request a minute, in `enforce`. The
/// first request carries an image: one unit passes the whole request, and
/// the stage places its encoder and its pair. A second request with an
/// image is over the budget: the stage answers it the limit's 429 with a
/// `Retry-After`, and no worker.
#[tokio::test]
async fn an_encode_request_over_its_bindings_limit_is_answered_429() {
    let (stage, registry) = limiting_encode_stage();
    let pictured = || {
        let mut ctx = tests::prepared_ctx(Arc::clone(&registry), None);
        ctx.state.multimodal_intermediate = Some(tests::image_intermediate(None));
        ctx
    };
    let mut first = pictured();
    let placed = stage.execute(&mut first).await;
    assert!(placed.is_ok(), "the budget has room for one request");
    let encoders = match first.state.workers.as_ref().expect("a selection") {
        WorkerSelection::Disaggregated {
            encode_assignments: Some(encoders),
            ..
        } => encoders.len(),
        _ => 0,
    };
    assert_eq!(encoders, 1, "the image's encoder beside the pair");

    let mut late = pictured();
    let Err(refused) = stage.execute(&mut late).await else {
        panic!("a second request is over the budget");
    };
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&refused);
    assert_eq!(code, POLICY_RATE_LIMIT_CODE);
    assert!(refused.headers().contains_key(RETRY_AFTER));
    assert!(late.state.workers.is_none());
}

/// A stage of the pair mode over one prefill and one decode of [`MODEL`].
/// The prefill takes one send at a time, and one pair waits for it. The
/// stage's engine runs the stock pair document under an admission whose
/// one limit passes two requests a minute, in `enforce`.
fn limiting_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 1);
    let mut stage = round_robin_pd_stage(Arc::clone(&registry));
    let wait = Duration::from_secs(5);
    stage.prefill_admission = Some(Arc::new(PrefillAdmission::new(1, 1, wait)));
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let limits = serde_json::json!([
        { "by": "admission", "requests_per_minute": 2, "mode": "enforce" }
    ]);
    let document = placement::hold::limited_spec(presets.expect("presets"), limits);
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    engine_on(&stage.policy_registry, spec);
    (stage, registry)
}

/// A pair that waits in the stage for a prefill's slot under a limit in
/// `enforce` is placed when the slot opens: its own charge does not refuse
/// it. The first pair takes the prefill's one send and keeps it with its
/// context. The second takes the limit's last unit as it arrives, and
/// waits. The stage asks the engine again at the queue's head and says so,
/// and the pair is placed. A third pair is a new request's, over the
/// budget: the stage answers it the limit's 429 with a `Retry-After`, and
/// no worker.
#[tokio::test]
async fn a_pair_that_waits_for_a_prefills_slot_is_not_refused_under_enforce() {
    let (stage, registry) = limiting_stage();
    let mut first = accepted_now(&registry);
    let placed = stage.execute(&mut first).await;
    assert!(placed.is_ok(), "the budget and the prefill have room");
    let mut waited = accepted_now(&registry);
    {
        let waiting = stage.execute(&mut waited);
        tokio::pin!(waiting);
        let polled = futures::poll!(waiting.as_mut());
        assert!(polled.is_pending(), "the prefill is full");
        drop(first);
        let placed = waiting.await;
        assert!(placed.is_ok(), "its own charge does not refuse the pair");
    }
    assert!(waited.state.workers.is_some(), "the stage placed the pair");

    let mut late = accepted_now(&registry);
    let Err(refused) = stage.execute(&mut late).await else {
        panic!("a new pair is over the budget");
    };
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&refused);
    assert_eq!(code, POLICY_RATE_LIMIT_CODE);
    assert!(refused.headers().contains_key(RETRY_AFTER));
    assert!(late.state.workers.is_none());
}

/// An encode stage over one encoder, one prefill and one decode of
/// [`MODEL`], whose engine holds a request behind one send on the prefill
/// under a binding of the plan `epd`. The gateway's own check takes the
/// spec over its own table, as its start does, and the engine's task runs
/// on the case's runtime, so a turn comes at its upkeep
/// ([`holding_engine`]). The admission keeps four tickets, each for a
/// minute at the longest. The binding names a shadow for each side of its
/// pair: every decision asks each once, so their counts read the decisions.
fn holding_encode_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = tests::ec_registry(
        MODEL,
        &[
            (9170, WorkerType::Encode, "ECCPUConnector"),
            (9171, WorkerType::Prefill, "ECCPUConnector"),
            (9172, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"},
                    "twin":{"pick":"round-robin"}},
        "admissions":{"batch":{
            "load_limits":{
                "prefill":[{
                    "limit":1,
                    "metrics":[{"name":"sent.requests"}]
                }]
            },
            "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
                "queues":[{"priority":{"max":0},"size":4,"timeout_ms":60000}]}}},
        "bindings":[{"match":{"model":"*"},"plan":"epd",
            "profile":{"encode":"p","prefill":"p","decode":"p"},
            "shadow":{"prefill":"twin","decode":"twin"},"admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let config = RouterConfig::default();
    let spec = config.hosted_policy(&document, &config.stage_table(None));
    let spec = spec.expect("the gateway's table takes a hold under the plan `epd`");
    let members = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, None));
    #[expect(
        clippy::disallowed_methods,
        reason = "A case's engine: its task ends with the case's runtime"
    )]
    let _upkeep = tokio::spawn(task);
    let mut stage = round_robin_pd_stage(Arc::clone(&registry));
    stage.mode = WorkerSelectionMode::EncodePrefillDecode;
    stage.policy_registry.set_engine(engine);
    (stage, registry)
}

/// A request with an item that an admission of an `epd` binding holds
/// waits in the stage and is placed at its turn, with its item's encoder.
/// The engine is asked for it once ahead of that turn: no classic line and
/// no second ask follow the miss. Of three requests two pass at once: the
/// one that keeps the prefill's one send, and one behind the held one's
/// end. The held one takes one ticket.
///
/// An ask made once more ahead of the turn states no ticket, so the
/// engine reads it as judged already and decides the request there. The
/// stage would throw that decision away and wait on. The binding's
/// shadows show that none is made: three requests are decided three
/// times.
#[tokio::test(start_paused = true)]
async fn a_held_request_with_an_item_is_asked_once_ahead_of_its_turn() {
    let (stage, registry) = holding_encode_stage();
    let mut first = accepted_now(&registry);
    let placed = stage.execute(&mut first).await;
    assert!(placed.is_ok(), "the load limit has room");
    let mut held = accepted_now(&registry);
    held.state.multimodal_intermediate = Some(tests::image_intermediate(None));
    {
        let waiting = stage.execute(&mut held);
        tokio::pin!(waiting);
        let waits = tokio::time::timeout(Duration::from_secs(5), &mut waiting).await;
        assert!(waits.is_err(), "the request waits for its turn");
        drop(first);
        let placed = waiting.await;
        assert!(placed.is_ok(), "the request is placed at its turn");
    }
    let Some(WorkerSelection::Disaggregated {
        encode_assignments, ..
    }) = held.state.workers.as_ref()
    else {
        panic!("the stage placed the request on a pair");
    };
    let encoders = encode_assignments.as_ref().map(Vec::len);
    assert_eq!(encoders, Some(1), "its item's encoder");
    drop(held);
    let mut third = accepted_now(&registry);
    let placed = stage.execute(&mut third).await;
    assert!(placed.is_ok(), "the load limit has room again");
    let engine = stage.policy_registry.engine();
    let (mut passes, mut tickets) = (0, 0);
    engine
        .expect("the stage's engine")
        .admission_counts(|row| match row.result {
            AdmissionResult::Passed => passes += row.count,
            AdmissionResult::Held => tickets += row.count,
            _ => {}
        });
    assert_eq!((passes, tickets), (2, 1), "one ticket, and its turn");
    // Each decision asks each side's shadow once. A fourth would be the
    // held request's, made ahead of its turn and thrown away.
    for [agreed, other, rest] in side_shadows(&stage, 0) {
        assert_eq!((agreed + other, rest), (3, 0), "one decision a request");
    }
}
