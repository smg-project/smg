//! Paid rate-limit status survives a decision unwind after `Tickets::admit`.

use std::{
    borrow::Cow,
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use smg_worker::{
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    worker::WorkerLoadResponse,
};

use super::{
    super::{counted, stood, url, MODEL},
    *,
};
use crate::{
    document::spec::{AppliedSpec, FilterSpec},
    engine::{
        decision::{LimitAmount, ADMISSION_LIMIT},
        decision_engine::DecisionRefused,
        framework::{
            admission::{AdmissionResult, DECODES, FIRST},
            EncodeItems, EncodePlaced, Filter,
        },
        in_process::single::tests::{keyed_by_block, lending},
        view::{Candidate, Constraints, Identity},
        EncodeLists, EncoderFacts, HeaderRead, Prompt, PromptEntry, TokenKey,
    },
    stages::registry::StageRegistry,
    store::EncodeHandoff,
    tracking::{
        lease::{Outcome, ReleaseReason, TransportClass, DISPATCH_TTL},
        Placement,
    },
};

const PROMPT: u32 = 4_096;
const PAIR_POOLS: u8 = FIRST | DECODES;
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];
const PLAIN: EncoderFacts = EncoderFacts {
    class: 1,
    handoff: EncodeHandoff::Rendezvous,
    references: false,
};

#[derive(Debug)]
struct PanicOnce(Arc<AtomicBool>);

impl Filter for PanicOnce {
    fn name(&self) -> &'static str {
        "panic_once"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        assert!(
            !self.0.swap(false, Ordering::SeqCst),
            "simulated post-admit filter panic"
        );
        true
    }
}

struct PromptSlice<'a>(&'a [u32]);

impl PromptEntry for PromptSlice<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.0), 0))
    }
}

struct EncodeThree {
    sides: Sides,
    encoders: PublishedList,
}

impl EncodeThree {
    fn one_prefill() -> Self {
        Self {
            sides: Sides::one_prefill(),
            encoders: PublishedList::new(pool(1)),
        }
    }

    fn lists(&self) -> EncodeLists<'_> {
        EncodeLists {
            pair: self.sides.lists(),
            encoders: self.encoders.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &[PLAIN],
            prefill_classes: &[1, 1],
            prepared_input: false,
        }
    }
}

fn tokens(first: u32) -> Vec<u32> {
    (first..first + PROMPT).collect()
}

fn with_panic_filter(
    mut doc: PolicySpec,
    load_limits: Value,
    requests_per_min: u32,
) -> (PolicySpec, Arc<AtomicBool>, StageRegistry) {
    doc = holding(doc, 1, load_limits, 4);
    for profile in doc.profiles.values_mut() {
        profile
            .filter
            .push(FilterSpec::Name("panic_once".to_owned()));
    }
    let limits = json!([{
        "by": "admission",
        "requests_per_minute": requests_per_min,
        "mode": "enforce"
    }]);
    for admission in doc.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let armed = Arc::new(AtomicBool::new(false));
    let mut catalog = StageRegistry::builtin().holding_requests();
    let flag = Arc::clone(&armed);
    catalog
        .filter("panic_once", move || Box::new(PanicOnce(Arc::clone(&flag))))
        .expect("free filter name");
    (doc, armed, catalog)
}

fn make_engine(doc: &PolicySpec, catalog: &StageRegistry) -> &'static InProcess {
    let applied = AppliedSpec::validate_in(doc, catalog, &[]).expect("spec validates");
    let engine = Box::leak(Box::new(InProcess::new(applied)));
    freeze_budget(engine);
    engine
}

fn make_lending_engine(doc: &PolicySpec, catalog: &StageRegistry) -> &'static InProcess {
    let applied = AppliedSpec::validate_in(doc, catalog, &[]).expect("spec validates");
    let (engine, _tree) = lending(applied);
    let engine = Box::leak(Box::new(engine));
    freeze_budget(engine);
    engine
}

fn freeze_budget(engine: &InProcess) {
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admission on");
    admitted.limits_of(0)[0].freeze_refill();
}

fn limit_judged(engine: &InProcess) -> (u64, u64) {
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admission on");
    let mut counts = (0, 0);
    admitted.limit_counts(|_, _, by| counts = (by.results[0], by.results[1]));
    counts
}

fn load_snapshot(runs: &[i32], at: Instant) -> Arc<LoadSnapshot> {
    let mut map = HashMap::new();
    for (i, &r) in runs.iter().enumerate() {
        let mut report = WorkerLoadResponse {
            sampled_at: Some(at),
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        report.loads[0].num_running_reqs = r;
        map.insert(url(i), report);
    }
    LoadSnapshot::from_loads_for_test(map.into_iter().collect())
}

fn asker_for(ticket: Option<u64>, gateway: GatewayId) -> Asker {
    Asker {
        ticket,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway,
        body_tokens: 0,
    }
}

fn encode_item() -> EncodeItems<'static> {
    EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    }
}

fn shed_by_limit(answer: &Result<(), Unplaced>) -> bool {
    matches!(
        answer,
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            emptied_by: ADMISSION_LIMIT,
            ..
        })
    )
}

#[tokio::test]
async fn single_non_sized_unwind_after_admit_preserves_paid_and_expires() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let (doc, armed, catalog) = with_panic_filter(stock("round_robin"), load_limits, 2);
    let engine = make_engine(&doc, &catalog);
    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let hold_one = place(None).expect("first request fills single worker");
    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("second request must queue at 1/1");
    };
    assert_eq!(limit_judged(engine), (2, 0), "budget exhausted");

    let t_turn = Instant::now();
    drop(hold_one);
    engine.sweep(t_turn);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(stood(engine).1, 1);

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(Some(ticket)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert!(!armed.load(Ordering::SeqCst), "filter panic must fire");
    assert_eq!(
        stood(engine).1,
        0,
        "admit removed granted turn before panic"
    );

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(Some(ticket)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted)),
        "second consecutive unwind must also preserve paid status"
    );

    let placed = place(Some(ticket)).expect("retry must reuse paid status on exhausted budget");
    assert_eq!(limit_judged(engine), (2, 0), "no double charge on retry");
    assert!(
        !engine.tickets.turned_for(ticket.id, MODEL, FIRST),
        "normal completion must pop taken-paid without restoring to charged_here"
    );
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        1,
        "restored retries must not inflate passed admission count"
    );
    assert_eq!(
        counted(engine, AdmissionResult::Held),
        1,
        "ticket hold must be counted once"
    );
    drop(placed);

    let (doc_ctrl, armed_ctrl, catalog_ctrl) = with_panic_filter(
        stock("round_robin"),
        json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }]
            }]
        }),
        1,
    );
    let ctrl = make_engine(&doc_ctrl, &catalog_ctrl);
    let members_ctrl = PublishedList::new(pool(1));
    let gw = GatewayId(7);
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(1);
    let busy = load_snapshot(&[1], t0);
    let idle = load_snapshot(&[0], t1);
    let ask_ctrl = |ticket: Option<u64>, loads: &Arc<LoadSnapshot>, at: Instant| {
        let mut asks = Asks::of(stated(), Some(&members_ctrl));
        asks.request.facts.priority = -100;
        asks.loads = Some(Arc::clone(loads));
        let asker = asker_for(ticket, gw);
        let in_force = ctrl.in_force();
        ctrl.under(&in_force)
            .for_ticket(ticket, gw)
            .decide_without_lease_beside(&asks, Some(&asker), at, None)
            .map(|(decision, _)| decision)
    };
    ctrl.reported(&busy, t0);
    let Decision::Queue(queued) = ask_ctrl(None, &busy, t0).expect("queues") else {
        panic!("controller arrival must queue while worker is busy");
    };
    let id = queued.ticket;
    ctrl.reported(&idle, t1);
    ctrl.sweep(t1);
    assert_eq!(stood(ctrl).1, 1);

    armed_ctrl.store(true, Ordering::SeqCst);
    assert_eq!(
        ask_ctrl(Some(id), &idle, t1).err(),
        Some(DecisionRefused::Faulted)
    );
    assert_eq!(stood(ctrl).1, 0, "admit removed granted turn before panic");
    assert!(
        ctrl.tickets.own_for(id, gw, "batch", MODEL, FIRST),
        "controller paid status preserved right after unwind"
    );
    ctrl.sweep(t1 + DISPATCH_TTL);
    assert!(
        !ctrl.tickets.own_for(id, gw, "batch", MODEL, FIRST),
        "preserved paid status must expire after DISPATCH_TTL"
    );
    let expired = ask_ctrl(Some(id), &idle, t1 + DISPATCH_TTL).expect("decision");
    assert!(
        matches!(expired, Decision::Shed(s) if s.emptied_by == ADMISSION_LIMIT),
        "retry after DISPATCH_TTL must be shed on exhausted budget, got {expired:?}"
    );
}

#[tokio::test]
async fn single_sized_unwind_after_admit_preserves_paid_and_expires() {
    let load_limits = json!({
        "single": [{
            "limit": 10_000,
            "metrics": [
                { "name": "load.running", "multiplier": 10_000.0 },
                { "name": "sent.uncached_tokens" }
            ]
        }]
    });
    let (doc, armed, catalog) =
        with_panic_filter(keyed_by_block(stock("cache_aware")), load_limits, 1);
    let engine = make_lending_engine(&doc, &catalog);
    let members = PublishedList::new(pool(1));
    let prompt = tokens(0);
    let entry = PromptSlice(&prompt);
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(1);
    let busy = load_snapshot(&[1], t0);
    let idle = load_snapshot(&[0], t1);
    let gw = GatewayId(9);

    let ask = |ticket: Option<u64>, loads: &Arc<LoadSnapshot>, at: Instant| {
        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        asks.request.facts.prompt_tokens = PROMPT;
        asks.key = Some(&prompt);
        asks.loads = Some(Arc::clone(loads));
        let asker = asker_for(ticket, gw);
        let in_force = engine.in_force();
        engine
            .under(&in_force)
            .for_ticket(ticket, gw)
            .decide_without_lease_beside(&asks, Some(&asker), at, None)
            .map(|(decision, _)| decision)
    };

    engine.reported(&busy, t0);
    let Decision::Queue(queued) = ask(None, &busy, t0).expect("queues") else {
        panic!("sized arrival must queue while worker is busy");
    };
    let id = queued.ticket;
    engine.reported(&idle, t1);
    engine.sweep(t1);
    assert_eq!(stood(engine).1, 1);

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        ask(Some(id), &idle, t1).err(),
        Some(DecisionRefused::Faulted)
    );
    assert!(!armed.load(Ordering::SeqCst));
    assert_eq!(
        stood(engine).1,
        0,
        "sized SteppedBy must have removed granted ticket before non-row-wise filter panicked"
    );
    assert!(engine.tickets.own_for(id, gw, "batch", MODEL, FIRST));

    let retry = ask(Some(id), &idle, t1 + Duration::from_millis(1)).expect("retry succeeds");
    assert!(matches!(retry, Decision::Pick(_)), "{retry:?}");
    assert_eq!(
        limit_judged(engine),
        (1, 0),
        "no double charge on sized retry"
    );

    let (doc2, armed2, catalog2) = with_panic_filter(
        keyed_by_block(stock("cache_aware")),
        json!({
            "single": [{ "limit": PROMPT, "metrics": [{ "name": "sent.uncached_tokens" }] }]
        }),
        2,
    );
    let engine2 = make_lending_engine(&doc2, &catalog2);
    let members2 = PublishedList::new(pool(1));
    let place2 = |ticket: Option<Ticket>| {
        engine2.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&prompt),
                entry: Some(&entry),
                ..Prompt::NONE
            },
            ..request(-100, 0, ticket, WorkerLists::Single(members2.lent()))
        })
    };

    let first = place2(None).expect("fills sized single limit");
    let Err(Unplaced::Held(ticket2)) = place2(None) else {
        panic!("second sized single request must queue");
    };
    drop(first);
    let t_turn = Instant::now();
    engine2.sweep(t_turn);
    assert_eq!(engine2.turn(ticket2).await, Turn::Now);
    assert_eq!(stood(engine2).1, 1);

    armed2.store(true, Ordering::SeqCst);
    assert_eq!(
        place2(Some(ticket2)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert_eq!(stood(engine2).1, 0);
    assert!(engine2.tickets.turned_for(ticket2.id, MODEL, FIRST));

    engine2.sweep(t_turn + DISPATCH_TTL - Duration::from_secs(1));
    assert!(engine2.tickets.turned_for(ticket2.id, MODEL, FIRST));
    engine2.sweep(t_turn + DISPATCH_TTL);
    assert!(!engine2.tickets.turned_for(ticket2.id, MODEL, FIRST));
    let expired = place2(Some(ticket2)).map(|_| ());
    assert!(shed_by_limit(&expired), "{expired:?}");
}

#[tokio::test]
async fn single_unbooked_unwind_after_admit_preserves_paid() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let (doc1, armed1, catalog1) = with_panic_filter(stock("round_robin"), load_limits, 2);
    let engine = make_engine(&doc1, &catalog1);
    let members = PublishedList::new(pool(1));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let first = place(-100, None).expect("fills gen 1");
    let Err(Unplaced::Held(t_push)) = place(-100, None) else {
        panic!("queues on gen 1");
    };
    let t_turn = Instant::now();
    drop(first);
    engine.sweep(t_turn);
    assert_eq!(engine.turn(t_push).await, Turn::Now);
    assert_eq!(stood(engine).1, 1);

    let mut doc2 = doc1;
    doc2.generation = 2;
    let mut adm = doc2.admissions.remove("batch").expect("batch admission");
    adm.rate_limits = serde_json::from_value(json!([{
        "by": "admission",
        "requests_per_minute": 1,
        "mode": "enforce"
    }]))
    .expect("valid limits");
    doc2.admissions.insert("bulk".to_owned(), adm);
    doc2.bindings[0].admission = Some("bulk".to_owned());
    let applied2 = AppliedSpec::validate_in(&doc2, &catalog1, &[]).expect("gen 2 validates");
    engine.apply(applied2).expect("apply gen 2");
    freeze_budget(engine);

    let spend = place(0, None).expect("spends gen 2 budget");
    assert_eq!(limit_judged(engine), (1, 0), "gen 2 budget exhausted");
    drop(spend);

    armed1.store(true, Ordering::SeqCst);
    assert_eq!(
        place(-100, Some(t_push)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert!(!armed1.load(Ordering::SeqCst));
    assert!(
        engine.tickets.turned_for(t_push.id, MODEL, FIRST),
        "Passed {{ booked: None }} unwind across spec push must preserve paid status"
    );
    let retry = place(-100, Some(t_push)).expect("retry after cross-gen unwind succeeds");
    assert_eq!(limit_judged(engine), (1, 0));
    drop(retry);
}

#[tokio::test]
async fn pair_non_sized_and_sized_unwind_after_admit_preserves_paid() {
    let pair_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let (doc, armed, catalog) = with_panic_filter(presets, pair_limits.clone(), 2);
    let engine = make_engine(&doc, &catalog);
    let sides = Sides::one_prefill();
    let place = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            ticket,
            ..sides.request(false)
        })
    };

    let hold_one = place(None).expect("fills single prefill");
    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("second pair must queue at 1/1");
    };
    let t_turn = Instant::now();
    drop(hold_one);
    engine.sweep(t_turn);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(stood(engine).1, 2);

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(Some(ticket)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert_eq!(stood(engine).1, 0);
    let placed = place(Some(ticket)).expect("pair retry reuses paid status");
    assert_eq!(limit_judged(engine), (2, 0));
    drop(placed);

    let presets_ctrl = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let (doc_ctrl, armed_ctrl, catalog_ctrl) = with_panic_filter(presets_ctrl, pair_limits, 2);
    let ctrl = make_engine(&doc_ctrl, &catalog_ctrl);
    let sides_ctrl = Sides::one_prefill();
    let gw = GatewayId(13);
    let t0 = Instant::now();
    let ask_ctrl = |ticket: Option<u64>, at: Instant| {
        let mut req = stated();
        req.facts.phase = Phase::Prefill;
        req.facts.priority = -100;
        let asks = Asks {
            members: WorkerLists::Pair(sides_ctrl.lists()),
            ..Asks::of(req, None)
        };
        let asker = asker_for(ticket, gw);
        let in_force = ctrl.in_force();
        ctrl.under(&in_force)
            .for_ticket(ticket, gw)
            .decide_without_lease_beside(&asks, Some(&asker), at, None)
            .map(|(decision, _)| decision)
    };
    let fill = ctrl
        .place(&sides_ctrl.request(false))
        .expect("fills prefill for controller pair");
    let Decision::Queue(q_ctrl) = ask_ctrl(None, t0).expect("queues") else {
        panic!("controller pair must queue");
    };
    drop(fill);
    let t1 = t0 + Duration::from_millis(1);
    ctrl.sweep(t1);
    assert_eq!(stood(ctrl).1, 2);

    armed_ctrl.store(true, Ordering::SeqCst);
    assert_eq!(
        ask_ctrl(Some(q_ctrl.ticket), t1).err(),
        Some(DecisionRefused::Faulted)
    );
    assert_eq!(stood(ctrl).1, 0);
    let retry_ctrl = ask_ctrl(Some(q_ctrl.ticket), t1 + Duration::from_millis(1)).expect("retry");
    assert!(matches!(retry_ctrl, Decision::Pick(_)), "{retry_ctrl:?}");
    assert_eq!(limit_judged(ctrl), (2, 0));

    let sized_limits = json!({
        "prefill": [{ "limit": PROMPT, "metrics": [{ "name": "sent.uncached_tokens" }] }],
        "decode": [{ "limit": PROMPT * 4, "metrics": [{ "name": "sent.uncached_tokens" }] }],
    });
    let sized_presets = PolicySpec::pair_presets("cache_aware", "round_robin").expect("presets");
    let (doc_s, armed_s, catalog_s) =
        with_panic_filter(keyed_by_block(sized_presets), sized_limits, 2);
    let engine_s = make_lending_engine(&doc_s, &catalog_s);
    let sides_s = Sides::one_prefill();
    let prompt = tokens(0);
    let entry = PromptSlice(&prompt);
    let place_s = |ticket: Option<Ticket>| {
        engine_s.place(&PlaceRequest {
            ticket,
            prompt: Prompt {
                tokens: Some(&prompt),
                entry: Some(&entry),
                ..Prompt::NONE
            },
            ..sides_s.request(false)
        })
    };

    let fill_s = place_s(None).expect("fills sized pair prefill");
    let Err(Unplaced::Held(t_s)) = place_s(None) else {
        panic!("second sized pair must queue");
    };
    let t_turn_s = Instant::now();
    drop(fill_s);
    engine_s.sweep(t_turn_s);
    assert_eq!(engine_s.turn(t_s).await, Turn::Now);
    assert_eq!(stood(engine_s).1, 2);

    armed_s.store(true, Ordering::SeqCst);
    assert_eq!(
        place_s(Some(t_s)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert_eq!(stood(engine_s).1, 0);
    assert!(engine_s.tickets.turned_for(t_s.id, MODEL, PAIR_POOLS));

    let retry_s = place_s(Some(t_s)).expect("sized pair retry reuses paid status");
    assert_eq!(limit_judged(engine_s), (2, 0));
    drop(retry_s);
}

#[tokio::test]
async fn encode_non_sized_and_sized_unwind_after_admit_preserves_paid() {
    let encode_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
    let (doc, armed, catalog) = with_panic_filter(presets, encode_limits.clone(), 2);
    let engine = make_engine(&doc, &catalog);
    let three = EncodeThree::one_prefill();
    let place = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            encode: Some(encode_item()),
            ..request(-100, 0, ticket, WorkerLists::Encode(three.lists()))
        })
    };

    let hold_one = place(None).expect("fills encode prefill");
    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("second encode must queue");
    };
    let t_turn = Instant::now();
    drop(hold_one);
    engine.sweep(t_turn);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(stood(engine).1, 2);

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(Some(ticket)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert_eq!(stood(engine).1, 0);
    let placed = place(Some(ticket)).expect("encode retry reuses paid status");
    assert_eq!(limit_judged(engine), (2, 0));
    drop(placed);

    let presets_ctrl =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
    let (doc_ctrl, armed_ctrl, catalog_ctrl) = with_panic_filter(presets_ctrl, encode_limits, 2);
    let ctrl = make_engine(&doc_ctrl, &catalog_ctrl);
    let three_ctrl = EncodeThree::one_prefill();
    let gw = GatewayId(17);
    let t0 = Instant::now();
    let ask_ctrl = |ticket: Option<u64>, at: Instant| {
        let mut req = stated();
        req.facts.phase = Phase::Prefill;
        req.facts.priority = -100;
        let asks = Asks {
            members: WorkerLists::Encode(three_ctrl.lists()),
            ..Asks::of(req, None)
        };
        let asker = asker_for(ticket, gw);
        let mut placed_out = EncodePlaced::default();
        let in_force = ctrl.in_force();
        ctrl.under(&in_force)
            .for_ticket(ticket, gw)
            .decide_encode_without_lease(
                &asks,
                encode_item(),
                &mut placed_out,
                Some(&asker),
                at,
                None,
            )
    };
    let fill = ctrl
        .place(&PlaceRequest {
            encode: Some(encode_item()),
            ..request(-100, 0, None, WorkerLists::Encode(three_ctrl.lists()))
        })
        .expect("fills encode prefill for controller");
    let Decision::Queue(q_ctrl) = ask_ctrl(None, t0).expect("queues") else {
        panic!("controller encode must queue");
    };
    drop(fill);
    let t1 = t0 + Duration::from_millis(1);
    ctrl.sweep(t1);
    assert_eq!(stood(ctrl).1, 2);

    armed_ctrl.store(true, Ordering::SeqCst);
    assert_eq!(
        ask_ctrl(Some(q_ctrl.ticket), t1).err(),
        Some(DecisionRefused::Faulted)
    );
    assert_eq!(stood(ctrl).1, 0);
    let retry_ctrl = ask_ctrl(Some(q_ctrl.ticket), t1 + Duration::from_millis(1)).expect("retry");
    assert!(matches!(retry_ctrl, Decision::Pick(_)), "{retry_ctrl:?}");
    assert_eq!(limit_judged(ctrl), (2, 0));

    let sized_limits = json!({
        "prefill": [{ "limit": PROMPT, "metrics": [{ "name": "sent.uncached_tokens" }] }],
        "decode": [{ "limit": PROMPT * 4, "metrics": [{ "name": "sent.uncached_tokens" }] }],
    });
    let sized_presets =
        PolicySpec::epd_presets("round_robin", "cache_aware", "round_robin").expect("presets");
    let (doc_s, armed_s, catalog_s) =
        with_panic_filter(keyed_by_block(sized_presets), sized_limits, 2);
    let engine_s = make_lending_engine(&doc_s, &catalog_s);
    let three_s = EncodeThree::one_prefill();
    let prompt = tokens(0);
    let entry = PromptSlice(&prompt);
    let place_s = |ticket: Option<Ticket>| {
        engine_s.place(&PlaceRequest {
            encode: Some(encode_item()),
            prompt: Prompt {
                tokens: Some(&prompt),
                entry: Some(&entry),
                ..Prompt::NONE
            },
            ..request(-100, 0, ticket, WorkerLists::Encode(three_s.lists()))
        })
    };

    let fill_s = place_s(None).expect("fills sized encode prefill");
    let Err(Unplaced::Held(t_s)) = place_s(None) else {
        panic!("second sized encode must queue");
    };
    let t_turn_s = Instant::now();
    drop(fill_s);
    engine_s.sweep(t_turn_s);
    assert_eq!(engine_s.turn(t_s).await, Turn::Now);
    assert_eq!(stood(engine_s).1, 2);

    armed_s.store(true, Ordering::SeqCst);
    assert_eq!(
        place_s(Some(t_s)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert_eq!(stood(engine_s).1, 0);
    assert!(engine_s.tickets.turned_for(t_s.id, MODEL, PAIR_POOLS));

    let retry_s = place_s(Some(t_s)).expect("sized encode retry reuses paid status");
    assert_eq!(limit_judged(engine_s), (2, 0));
    drop(retry_s);
}

#[tokio::test]
async fn single_estimated_cached_unwind_after_admit_does_not_double_untrue_or_charge() {
    let load_limits = json!({
        "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
    });
    let mut doc = holding(stock("cache_aware"), 1, load_limits, 4);
    for profile in doc.profiles.values_mut() {
        profile
            .filter
            .push(FilterSpec::Name("panic_once".to_owned()));
    }
    let limits = json!([{
        "by": "admission",
        "uncached_tokens_per_minute": PROMPT * 3,
        "cached_tokens_per_minute": PROMPT * 2,
        "mode": "enforce"
    }]);
    for admission in doc.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let armed = Arc::new(AtomicBool::new(false));
    let mut catalog = StageRegistry::builtin().holding_requests();
    let flag = Arc::clone(&armed);
    catalog
        .filter("panic_once", move || Box::new(PanicOnce(Arc::clone(&flag))))
        .expect("free filter name");
    let engine = make_lending_engine(&doc, &catalog);
    let members = PublishedList::new(pool(1));
    let prompt = tokens(0);
    let entry = PromptSlice(&prompt);
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            body_tokens: PROMPT,
            prompt: Prompt {
                tokens: Some(&prompt),
                entry: Some(&entry),
                ..Prompt::NONE
            },
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let spent = || -> [f64; 2] {
        let doc = engine.in_force();
        let adm = doc.spec.engine().admitted().expect("admission on");
        let lim = &adm.limits_of(0)[0];
        [LimitAmount::UncachedTokens, LimitAmount::CachedTokens]
            .map(|amt| lim.spent_of(0, amt).expect("budget tracked"))
    };

    let mut warm = place(0, None).expect("warm placement");
    warm.sent(Side::Single);
    let mut ok = Outcome::reported(200, TransportClass::Ok);
    ok.tokens_in = PROMPT;
    ok.tokens_out = 1;
    warm.ended(Side::Single, ok);
    drop(warm);
    let whole = f64::from(PROMPT);
    assert_eq!(spent(), [whole, 0.0]);

    let blocker = place(-100, None).expect("fills 1/1 worker");
    assert_eq!(spent(), [whole, whole]);
    let Err(Unplaced::Held(ticket)) = place(-100, None) else {
        panic!("warm ticket must queue at 1/1");
    };
    assert_eq!(spent(), [whole, 2.0 * whole]);

    let t_turn = Instant::now();
    drop(blocker);
    assert_eq!(spent(), [2.0 * whole, whole]);
    engine.sweep(t_turn);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(stood(engine).1, 1);

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(-100, Some(ticket)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert_eq!(stood(engine).1, 0);
    assert_eq!(
        spent(),
        [3.0 * whole, 0.0],
        "first unwind untrues cached estimate to uncached once"
    );

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(-100, Some(ticket)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert_eq!(
        spent(),
        [3.0 * whole, 0.0],
        "second unwind must not untrue cached estimate twice or double-charge"
    );

    let placed = place(-100, Some(ticket))
        .map(Placement::kept)
        .expect("retry succeeds without double-charging");
    assert_eq!(spent(), [3.0 * whole, 0.0]);
    drop(placed);
}

struct PanickingHeaders(Arc<AtomicBool>);

impl HeaderRead for PanickingHeaders {
    fn header(&self, name: &str) -> Option<&[u8]> {
        if name == "x-explain-id" {
            assert!(
                !self.0.swap(false, Ordering::SeqCst),
                "simulated explain header panic"
            );
            return Some(b"req-after");
        }
        None
    }
}

#[tokio::test]
async fn sampling_header_panic_after_keep_does_not_fault_or_double_charge() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let (mut doc, _, catalog) = with_panic_filter(stock("round_robin"), load_limits, 2);
    doc.explain.sample = 1;
    let engine = make_engine(&doc, &catalog);
    let members = PublishedList::new(pool(1));
    let header_panics = Arc::new(AtomicBool::new(false));
    let headers = PanickingHeaders(Arc::clone(&header_panics));
    let place = |ticket: Option<Ticket>, explain_id: Option<&'static str>| {
        engine.place(&PlaceRequest {
            headers: &headers,
            explain_id,
            explain_id_header: Some("x-explain-id"),
            ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };

    let hold_one = place(None, Some("req-setup")).expect("first fills 1/1");
    let Err(Unplaced::Held(ticket)) = place(None, Some("req-setup")) else {
        panic!("second must queue at 1/1");
    };
    assert_eq!(limit_judged(engine), (2, 0));

    drop(hold_one);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let faults = engine.faults();
    header_panics.store(true, Ordering::SeqCst);
    let placed = place(Some(ticket), None)
        .expect("sampling header panic must not fault a completed decision or lose paid state");
    assert!(!header_panics.load(Ordering::SeqCst));
    assert_eq!(
        engine.faults(),
        faults + 1,
        "sampling panic must count toward decision faults"
    );
    assert_eq!(limit_judged(engine), (2, 0));
    assert!(engine.explained(b"req-after").is_none());
    drop(placed);
    assert_eq!(held(engine), (vec![0.0], 0));
}

#[tokio::test]
async fn give_up_after_unwind_clears_restored_paid_record() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let (doc, armed, catalog) = with_panic_filter(stock("round_robin"), load_limits, 2);
    let engine = make_engine(&doc, &catalog);
    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let hold_one = place(None).expect("first fills 1/1");
    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("second must queue at 1/1");
    };
    drop(hold_one);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        place(Some(ticket)).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert!(engine.tickets.turned_for(ticket.id, MODEL, FIRST));

    engine.give_up(ticket, ReleaseReason::Abandoned);
    assert!(
        !engine.tickets.turned_for(ticket.id, MODEL, FIRST),
        "give_up must clear restored paid record from charged_here"
    );
    let after = place(Some(ticket)).map(|_| ());
    assert!(shed_by_limit(&after), "{after:?}");
}

#[test]
fn lead_taken_arrival_that_unwinds_does_not_inflate_admission_counts() {
    let load_limits = json!({
        "single": [{
            "limit": 1,
            "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }]
        }]
    });
    let (doc, armed, catalog) = with_panic_filter(stock("round_robin"), load_limits, 1);
    let engine = make_engine(&doc, &catalog);
    let members = PublishedList::new(pool(1));
    let gw = GatewayId(21);
    let term1 = 1 << LeaseId::MINTED_UNDER;
    let term3 = 3 << LeaseId::MINTED_UNDER;
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(1);
    let busy = load_snapshot(&[1], t0);
    let idle = load_snapshot(&[0], t1);

    let ask = |ticket: Option<u64>, term: u64, loads: &Arc<LoadSnapshot>, at: Instant| {
        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        asks.loads = Some(Arc::clone(loads));
        let asker = Asker {
            minted_under: term,
            ..asker_for(ticket, gw)
        };
        let in_force = engine.in_force();
        engine
            .under(&in_force)
            .for_ticket(ticket, gw)
            .decide_without_lease_beside(&asks, Some(&asker), at, None)
            .map(|(decision, _)| decision)
    };

    engine.reported(&busy, t0);
    let Decision::Queue(queued) = ask(None, term1, &busy, t0).expect("queues") else {
        panic!("controller arrival must queue while busy");
    };
    let id = queued.ticket;
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(counted(engine, AdmissionResult::Passed), 0);

    let in_force = engine.in_force();
    assert!(engine.tickets.lead_taken(&*in_force, term3, t1));
    drop(in_force);

    engine.reported(&idle, t1);
    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        ask(Some(id), term3, &idle, t1).err(),
        Some(DecisionRefused::Faulted)
    );
    assert!(!armed.load(Ordering::SeqCst));
    assert!(engine.tickets.own_for(id, gw, "batch", MODEL, FIRST));

    let retry = ask(Some(id), term3, &idle, t1 + Duration::from_millis(1)).expect("retry places");
    assert!(matches!(retry, Decision::Pick(_)), "{retry:?}");
    assert_eq!(limit_judged(engine), (1, 0));
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        0,
        "restored lead-taken retry must not inflate passed admission count"
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
}

/// The charge a ticket keeps for a turn behind a pushed spec, on every road that files one.
#[test]
fn a_pairs_and_an_encodes_ticket_keeps_its_charge_for_a_host_and_a_controller() {
    let requests = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let sized = json!({
        "prefill": [{ "limit": PROMPT, "metrics": [{ "name": "sent.uncached_tokens" }] }],
        "decode": [{ "limit": PROMPT * 4, "metrics": [{ "name": "sent.uncached_tokens" }] }],
    });
    let budget = json!([{
        "by": "admission", "tokens_per_minute": PROMPT * 8, "mode": "enforce"
    }]);
    let prompt = tokens(0);
    let entry = PromptSlice(&prompt);
    let gateway = GatewayId(23);
    for (encode, load_limits, controller) in [false, true].into_iter().flat_map(|encode| {
        [&requests, &sized]
            .into_iter()
            .flat_map(move |limits| [(encode, limits, false), (encode, limits, true)])
    }) {
        let presets = if encode {
            PolicySpec::epd_presets("round_robin", "cache_aware", "round_robin")
        } else {
            PolicySpec::pair_presets("cache_aware", "round_robin")
        };
        let presets = keyed_by_block(presets.expect("presets"));
        let (mut document, _, catalog) = with_panic_filter(presets, load_limits.clone(), 1);
        for admission in document.admissions.values_mut() {
            admission.rate_limits = serde_json::from_value(budget.clone()).expect("limits");
        }
        let engine = make_lending_engine(&document, &catalog);
        let three = EncodeThree::one_prefill();
        let lists = || {
            if encode {
                WorkerLists::Encode(three.lists())
            } else {
                WorkerLists::Pair(three.sides.lists())
            }
        };
        let place = || {
            engine.place(&PlaceRequest {
                body_tokens: PROMPT,
                encode: encode.then(encode_item),
                prompt: Prompt {
                    tokens: Some(&prompt),
                    entry: Some(&entry),
                    ..Prompt::NONE
                },
                ..request(-100, 0, None, lists())
            })
        };
        let _fill = place().expect("fills the prefill");

        let named = format!("encode {encode}, controller {controller}, {load_limits}");
        let (id, gateway) = if controller {
            let mut asked = stated();
            asked.facts.phase = Phase::Prefill;
            asked.facts.priority = -100;
            asked.facts.prompt_tokens = PROMPT;
            let asks = Asks {
                members: lists(),
                ..Asks::of(asked, None)
            };
            let asker = Asker {
                body_tokens: PROMPT,
                ..asker_for(None, gateway)
            };
            let in_force = engine.in_force();
            let (front, now) = (engine.under(&in_force), Instant::now());
            let decision = if encode {
                let mut placed = EncodePlaced::default();
                let item = encode_item();
                front.decide_encode_without_lease(&asks, item, &mut placed, Some(&asker), now, None)
            } else {
                let decided = front.decide_without_lease_beside(&asks, Some(&asker), now, None);
                decided.map(|(decision, _)| decision)
            };
            let Decision::Queue(queue) = decision.expect("a decision") else {
                panic!("the prefill is full: {named}");
            };
            (queue.ticket, gateway)
        } else {
            let Err(Unplaced::Held(ticket)) = place().map(|_| ()) else {
                panic!("the prefill is full: {named}");
            };
            (ticket.id, GatewayId::LOCAL)
        };
        let own = engine
            .tickets
            .own_under(id, gateway, "batch", MODEL, PAIR_POOLS);
        let (.., charge) = own.expect("its ticket");
        assert!(charge.is_first(), "{named}");
    }
}
