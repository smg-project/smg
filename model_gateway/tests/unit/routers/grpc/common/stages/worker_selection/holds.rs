use axum::http::StatusCode;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{AdmissionResult, Members, WorkerData},
};

use super::{
    pair_callers::side_shadows,
    tests::{prepared_ctx_of, register_pd_workers, stage_without_engine},
    *,
};
use crate::{
    config::RouterConfig,
    routers::common::placement::{
        hold::{engine_under, holding_engine, in_flight_spec},
        tests::engine_on,
        HOLD_TIMEOUT_CODE, POLICY_RATE_LIMIT_CODE,
    },
};

const MODEL: &str = "test-model";

fn holding_stage(
    mode: WorkerSelectionMode,
    wait_ms: u32,
) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 1);
    let mut stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
    stage.mode = mode;
    let engine = holding_engine(&registry, wait_ms, true);
    stage.policy_registry.set_engine(engine);
    (stage, registry)
}

fn accepted_now(registry: &Arc<WorkerRegistry>) -> RequestContext {
    let body = serde_json::json!({"model": MODEL, "text": "Hello"});
    prepared_ctx_of(Arc::clone(registry), Some(AcceptedAt::clock_now()), body)
}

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

/// The three-second retry hint comes from the admission, independently of the ticket timeout.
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

fn limiting_encode_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = tests::ec_registry(
        MODEL,
        &[
            (9160, WorkerType::Encode, "ECCPUConnector"),
            (9161, WorkerType::Prefill, "ECCPUConnector"),
            (9162, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let mut stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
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

fn limiting_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 1);
    let mut stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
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
            "scheduler":{"retry_after_s":{"min":3,"max":3},
                "queues":[{"priority":0,"size":4,"timeout_ms":60000}]}}},
        "bindings":[{"match":{"model":"*"},"plan":"epd",
            "profile":{"encode":"p","prefill":"p","decode":"p"},
            "compare":{"prefill":"twin","decode":"twin"},"admission":"batch"}]}"#;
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
    let mut stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
    stage.mode = WorkerSelectionMode::EncodePrefillDecode;
    stage.policy_registry.set_engine(engine);
    (stage, registry)
}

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
    // A repeat without the ticket would look already judged and yield a discarded fourth decision.
    for [agreed, other, rest] in side_shadows(&stage, 0) {
        assert_eq!((agreed + other, rest), (3, 0), "one decision a request");
    }
}

fn held_now(stage: &WorkerSelectionStage) -> u64 {
    let engine = stage.policy_registry.engine().expect("the stage's engine");
    let mut page = String::new();
    engine.render_series(&mut page);
    let rows = page.lines();
    let rows = rows.filter(|row| row.starts_with("smg_policy_admission_held{"));
    let counts = rows.filter_map(|row| row.rsplit(' ').next()?.parse::<u64>().ok());
    counts.sum()
}

async fn a_burst_keeps_its_prefill_worker_at_the_limit(mode: WorkerSelectionMode) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 1);
    let mut stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
    stage.mode = mode;
    let engine = engine_under(&registry, &in_flight_spec(2, 8));
    stage.policy_registry.set_engine(engine);
    let prefill = Arc::clone(&registry.get_prefill_workers()[0]);

    let mut first = accepted_now(&registry);
    let mut second = accepted_now(&registry);
    for ctx in [&mut first, &mut second] {
        let placed = tokio::time::timeout(Duration::from_secs(5), stage.execute(ctx)).await;
        let placed = placed.expect("a pair counts once: the worker has room for two");
        assert!(placed.is_ok(), "the load limit has room");
    }
    assert_eq!(prefill.load(), 2);
    let mut third = accepted_now(&registry);
    let mut fourth = accepted_now(&registry);
    {
        let waiting = stage.execute(&mut third);
        let behind = stage.execute(&mut fourth);
        tokio::pin!(waiting, behind);
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        assert!(futures::poll!(behind.as_mut()).is_pending());
        assert_eq!(held_now(&stage), 2, "each waits on a ticket");
        assert_eq!(prefill.load(), 2, "a held pair takes no load");
        drop(first);
        assert!(waiting.await.is_ok(), "the next pair takes its place");
        assert!(futures::poll!(behind.as_mut()).is_pending(), "one place");
        assert_eq!((prefill.load(), held_now(&stage)), (2, 1));
        drop(second);
        assert!(behind.await.is_ok());
    }
    assert_eq!((prefill.load(), held_now(&stage)), (2, 0));
}

#[tokio::test(start_paused = true)]
async fn a_burst_of_pairs_keeps_its_prefill_worker_at_the_limit() {
    a_burst_keeps_its_prefill_worker_at_the_limit(WorkerSelectionMode::PrefillDecode).await;
}

#[tokio::test(start_paused = true)]
async fn a_burst_of_pairs_of_the_encode_mode_keeps_its_prefill_worker_at_the_limit() {
    a_burst_keeps_its_prefill_worker_at_the_limit(WorkerSelectionMode::EncodePrefillDecode).await;
}
