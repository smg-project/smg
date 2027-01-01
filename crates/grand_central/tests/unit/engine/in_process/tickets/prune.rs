use serde_json::json;
use smg_worker::{
    identity::basic::Worker,
    test_support::worker_with_model_aliases,
    worker::{WorkerStatus, WorkerType},
};

use super::*;
use crate::{
    engine::{
        decision::ShedReason,
        decision_engine::DecisionEngine,
        framework::admission::{edges::tests::logged, BandTerms},
        FixedFacts, LentList, ListCell, PublishedList, Unplaced,
    },
    stages::StageRegistry,
    tracking::{Outcome, Side, TransportClass},
};

fn cat() -> StageRegistry {
    StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
        .stating_hosts()
}

fn adm_spec(generation: u64, admission: &str) -> AppliedSpec {
    let val = json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            admission: {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "metrics": [{ "name": "sent.requests", "multiplier": 1.0 }], "limit": 1.0 }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [{ "size": 4, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "plan": "single", "profile": "p", "admission": admission }]
    });
    let spec: PolicySpec = serde_json::from_value(val).expect("valid policy spec");
    AppliedSpec::validate_in(&spec, &cat(), &[]).expect("valid applied spec")
}

fn plain_spec(generation: u64) -> AppliedSpec {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": { "p": { "pick": "random" } }
    }))
    .expect("valid plain spec");
    AppliedSpec::validate_in(&spec, &cat(), &[]).expect("valid applied plain spec")
}

fn ready_worker(url: &str) -> Arc<dyn Worker> {
    let worker = worker_with_model_aliases(url, "model-a", &[], WorkerType::Regular);
    worker.set_status(WorkerStatus::Ready);
    worker
}

fn render_admissions(engine: &InProcess) -> String {
    let mut out = String::new();
    engine.render_admissions(&mut out);
    out
}

fn leaked_engine(spec: AppliedSpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(spec)))
}

#[test]
fn admission_reloads_and_model_churn_prune_held_and_orders() {
    let engine = leaked_engine(adm_spec(1, "adm_1"));
    let worker = ready_worker("http://w0:8000");

    for gen in 1..=50_u64 {
        let admission = format!("adm_{gen}");
        if gen > 1 {
            engine
                .apply(adm_spec(gen, &admission))
                .expect("reload applies");
        }
        let list =
            PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
        let model = format!("model_{gen}");
        let req = PlaceRequest::of(&model, WorkerLists::Single(list.lent()));
        let mut p1 = engine.place(&req).expect("first placed");
        p1.sent(Side::Single);
        match engine.place(&req) {
            Err(Unplaced::Held(t)) => engine.give_up(t, ReleaseReason::Abandoned),
            other => panic!("expected Held, got {other:?}"),
        }
        p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    }

    assert!(
        engine.tickets.file.lock().held.is_empty(),
        "draining tickets across reloads must leave file.held empty"
    );
    assert!(engine.tickets.waiting().is_empty());

    for m in 0..200_u64 {
        let list =
            PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
        let model = format!("ephemeral_model_{m}");
        let req = PlaceRequest::of(&model, WorkerLists::Single(list.lent()));
        let mut p1 = engine.place(&req).expect("first placed");
        p1.sent(Side::Single);
        match engine.place(&req) {
            Err(Unplaced::Held(t)) => engine.give_up(t, ReleaseReason::Abandoned),
            other => panic!("expected Held on {model}, got {other:?}"),
        }
        p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    }

    assert!(
        engine.tickets.file.lock().held.is_empty(),
        "draining ephemeral models without reload must prune held and orders"
    );
    assert!(engine.tickets.waiting().is_empty());
    let admitted = Arc::clone(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    assert!(
        admitted.retained_rooms().0 <= 1,
        "ephemeral model churn must bound retained LoadLimits rooms: {:?}",
        admitted.retained_rooms()
    );
    engine.sweep(Instant::now());
    assert_eq!(
        admitted.retained_rooms(),
        (0, 0, 0),
        "sweep after drain must retire every quiescent LoadLimits room"
    );
    let rendered = render_admissions(engine);
    assert!(
        rendered.contains(r#"smg_policy_admission_held{admission="adm_50"} 0"#),
        "active admission metric must still render 0 when pruned:\n{rendered}"
    );
    assert!(
        !rendered.contains("ephemeral_model_"),
        "retired ephemeral rooms must not linger in scraped metrics:\n{rendered}"
    );

    engine.apply(plain_spec(100)).expect("plain reload applies");
    {
        let file = engine.tickets.file.lock();
        assert!(file.held.is_empty());
        assert!(file.spare_held.admission.is_none());
        assert!(file.spare_held.model.is_none());
        assert!(file.spare_held.orders.is_none());
        assert!(file.spare_held.arrivals.is_none());
    }
    assert!(engine.tickets.waiting().is_empty());
    assert!(!render_admissions(engine).contains("adm_50"));
}

#[test]
fn cells_only_host_keeps_ephemeral_model_rooms_bounded_without_sweep() {
    #[derive(Debug)]
    struct CellsOnly;

    impl crate::engine::ModelLists for CellsOnly {
        fn lists_of(&self, _: &str, _: &mut dyn FnMut(LentList<'_>)) {}
    }

    let engine = leaked_engine(adm_spec(1, "adm_cells_only"));
    engine.set_lists(Arc::new(CellsOnly));
    let worker = ready_worker("http://w-cells-only:8000");

    for m in 0..200_u64 {
        let list =
            PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
        let model = format!("cells_only_ephemeral_{m}");
        let req = PlaceRequest::of(&model, WorkerLists::Single(list.lent()));
        let mut p1 = engine.place(&req).expect("first placed");
        p1.sent(Side::Single);
        match engine.place(&req) {
            Err(Unplaced::Held(t)) => engine.give_up(t, ReleaseReason::Abandoned),
            other => panic!("expected Held on {model}, got {other:?}"),
        }
        p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    }

    let admitted = Arc::clone(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    assert!(
        admitted.retained_rooms().0 <= 1,
        "cells-only host must keep ephemeral rooms bounded without sweep: {:?}",
        admitted.retained_rooms()
    );
    engine.sweep(Instant::now());
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
}

#[test]
fn pruning_drained_model_preserves_other_models_active_turns_out_and_metrics() {
    let engine = leaked_engine(adm_spec(1, "batch"));
    let worker_a = ready_worker("http://w0:8000");
    let worker_b = ready_worker("http://w1:8000");
    let list_a = PublishedList::with_facts(Arc::from([Arc::clone(&worker_a)]), |_| {
        FixedFacts::default()
    });
    let list_b = PublishedList::with_facts(Arc::from([Arc::clone(&worker_b)]), |_| {
        FixedFacts::default()
    });
    let req_a = PlaceRequest::of("model-a", WorkerLists::Single(list_a.lent()));
    let req_b = PlaceRequest::of("model-b", WorkerLists::Single(list_b.lent()));

    let mut p_a = engine.place(&req_a).expect("model-a fills limit");
    p_a.sent(Side::Single);
    let t_a = match engine.place(&req_a) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-a, got {other:?}"),
    };

    let mut p_b = engine.place(&req_b).expect("model-b fills limit");
    p_b.sent(Side::Single);
    let t_b = match engine.place(&req_b) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on model-b, got {other:?}"),
    };

    {
        let file = engine.tickets.file.lock();
        let held = file.held.get("batch").expect("batch held");
        assert_eq!(held.orders.len(), 2);
        assert_eq!(held.waiting, 2);
    }
    assert!(render_admissions(engine).contains(r#"smg_policy_admission_held{admission="batch"} 2"#));

    p_a.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    {
        let file = engine.tickets.file.lock();
        let held = file.held.get("batch").expect("model-b still waiting");
        assert_eq!(held.orders.len(), 1, "drained model-a order must be pruned");
        assert!(held.orders.contains_key("model-b"));
        assert!(!held.orders.contains_key("model-a"));
        assert_eq!(held.waiting, 1);
    }
    assert_eq!(engine.tickets.waiting(), [(Arc::from("batch"), 1)]);

    match engine.place(&req_a) {
        Err(Unplaced::Held(extra)) => engine.give_up(extra, ReleaseReason::Abandoned),
        other => panic!("active turns_out for t_a must still hold arrivals, got {other:?}"),
    }
    {
        let file = engine.tickets.file.lock();
        let held = file.held.get("batch").expect("model-b still waiting");
        assert_eq!(held.orders.len(), 1);
        assert!(!held.orders.contains_key("model-a"));
    }

    let mut req_a_turn = PlaceRequest::of("model-a", WorkerLists::Single(list_a.lent()));
    req_a_turn.ticket = Some(t_a);
    let mut p_a2 = engine.place(&req_a_turn).expect("t_a takes up its turn");
    p_a2.sent(Side::Single);
    p_a2.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    engine.give_up(t_b, ReleaseReason::Abandoned);
    p_b.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    assert!(engine.tickets.file.lock().held.is_empty());
    assert!(engine.tickets.waiting().is_empty());
    let rendered = render_admissions(engine);
    assert!(
        rendered.contains(r#"smg_policy_admission_held{admission="batch"} 0"#),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="turn"} 1"#
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="client"} 2"#
        ),
        "{rendered}"
    );
}

#[test]
fn wake_leave_and_sweep_prune_empty_entries_while_preserving_booked_turns() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let t1 = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(tickets.file.lock().held.is_empty());
    assert!(tickets.waiting().is_empty());
    assert!(!spec.pool().waits.get());
    assert_eq!(spec.pool().booked.get(), 1, "active booked turn preserved");

    let again = Asked {
        ticket: Some(t1),
        ..asked(-100, 1)
    };
    let passed = tickets.admit(&again, spec.pool(), &spec, now);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    spec.pool().unbook(PART, 1);
    assert_eq!(spec.pool().booked.get(), 0);

    spec.pool().free.set(0);
    let t2 = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    tickets.reported(&spec, now);
    assert!(tickets.file.lock().held.is_empty());
    assert_eq!(spec.pool().booked.get(), 1);
    tickets.sweep(&spec, now + DISPATCH_TTL);
    assert_eq!(
        spec.pool().booked.get(),
        0,
        "abandoned turn unbooked by sweep"
    );
    assert!(tickets.file.lock().held.is_empty());
    assert!(tickets.waiter(t2).is_none());

    spec.pool().free.set(0);
    let t3 = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    assert!(matches!(
        tickets.waited(t3, &spec, now + TERMS.queue_timeout),
        Waited::Hint(_)
    ));
    assert!(tickets.file.lock().held.is_empty());
    assert!(!spec.pool().waits.get());
    tickets.sweep(&spec, now + TERMS.queue_timeout + DISPATCH_TTL);
    {
        let file = tickets.file.lock();
        assert!(file.held.is_empty());
        assert!(file.spare_held.admission.is_none());
        assert!(file.spare_held.model.is_none());
        assert!(file.spare_held.orders.is_none());
        assert!(file.spare_held.arrivals.is_none());
    }
}

#[test]
fn applied_close_and_lead_taken_prune_empty_entries_and_keep_live_state() {
    let now = Instant::now();
    let keep = Pool {
        entries: BandEntries::of([
            BandTerms {
                bands: (-100, -100),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 0,
                queue_size: 4,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-10, -10),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 0,
                queue_size: 4,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
        ])
        .over([-100, -10]),
        ..Pool::with_room(0)
    };
    let before = Spec::default()
        .with("retire", MODEL, Pool::with_room(0))
        .with("keep", MODEL, keep);
    let tickets = Tickets::default();
    let retired = held(tickets.admit(
        &Asked {
            admission: "retire",
            ..asked(-100, 1)
        },
        before.room("retire", MODEL, 1).expect("retire pool"),
        &before,
        now,
    ));
    let kept = held(tickets.admit(
        &Asked {
            admission: "keep",
            ..asked(-100, 2)
        },
        before.room("keep", MODEL, 1).expect("keep pool"),
        &before,
        now,
    ));

    let after_keep = Pool {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -10),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 4,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        }])
        .over([-10]),
        ..Pool::with_room(0)
    };
    let after = Spec::default().later().with("keep", MODEL, after_keep);
    tickets.pushing().applied(&after, now);
    assert_eq!(stands(&tickets, retired), Some(Wait::Now));
    assert_eq!(stands(&tickets, kept), None);
    {
        let file = tickets.file.lock();
        assert!(
            !file.held.contains_key("retire"),
            "retired admission pruned"
        );
        assert_eq!(file.held.len(), 1);
        assert_eq!(file.held["keep"].waiting, 1);
    }
    assert_eq!(tickets.waiting(), [(Arc::from("keep"), 1)]);

    let turned_id = held(tickets.admit(
        &Asked {
            admission: "keep",
            ..asked(-10, 3)
        },
        after.room("keep", MODEL, 1).expect("keep pool"),
        &after,
        now,
    ));
    after.room("keep", MODEL, 1).expect("keep pool").free.set(1);
    wake(
        &tickets,
        "keep",
        MODEL,
        after.room("keep", MODEL, 1).expect("keep pool"),
        now,
    );
    assert_eq!(stands(&tickets, kept), Some(Wait::Now));
    assert_eq!(stands(&tickets, turned_id), None);
    assert_eq!(
        after
            .room("keep", MODEL, 1)
            .expect("keep pool")
            .booked
            .get(),
        1
    );

    assert_eq!(tickets.close(&after, now), Some(1));
    assert!(tickets.file.lock().held.is_empty());
    assert!(tickets.waiting().is_empty());
    assert!(!after.room("keep", MODEL, 1).expect("keep pool").waits.get());
    let take_up = tickets.admit(
        &Asked {
            admission: "keep",
            ticket: Some(kept),
            ..asked(-100, 2)
        },
        after.room("keep", MODEL, 1).expect("keep pool"),
        &after,
        now,
    );
    assert_eq!(
        take_up,
        Admitted::Passed {
            booked: Some((PART, 1))
        },
        "standing booked turn survives close when held is cleared"
    );

    let (tickets2, spec2) = (Tickets::default(), Spec::of(0));
    held(tickets2.admit(&asked(-100, 1), spec2.pool(), &spec2, now));
    assert!(tickets2.lead_taken(&spec2, 3 << LeaseId::MINTED_UNDER, now));
    assert!(tickets2.file.lock().held.is_empty());
    assert!(tickets2.waiting().is_empty());
}

#[test]
fn starved_ahead_and_fits_behind_prune_emptied_orders() {
    let now = Instant::now();
    let age = Duration::from_millis(500);
    let aged_pool = Pool {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -100),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 4,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        }]),
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, aged_pool);
    let tickets = Tickets::default();
    let starved = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    let arrived = tickets.admit(&asked(-10, 2), spec.pool(), &spec, now + age);
    assert_eq!(
        arrived,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    assert_eq!(stands(&tickets, starved), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 2);
    assert!(!spec.pool().waits.get());
    assert!(
        tickets.file.lock().held.is_empty(),
        "starved_ahead emptying order must prune held and orders"
    );

    for order in [
        QueueOrder::FirstFit,
        QueueOrder::SmallestFirst,
        QueueOrder::TenantFair,
    ] {
        let pool = Pool {
            entries: BandEntries::of([BandTerms {
                bands: (-100, -100),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 500,
                queue_size: 4,
                queue_order: order,
                limit_percent: 100,
            }]),
            ..Pool::with_room(1)
        };
        pool.loses.set(1);
        let spec = Spec::default().with(ADMISSION, MODEL, pool);
        let tickets = Tickets::default();
        let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
        assert_eq!(stands(&tickets, id), Some(Wait::Now));
        assert_eq!(spec.pool().booked.get(), 1);
        assert!(!spec.pool().waits.get());
        assert!(
            tickets.file.lock().held.is_empty(),
            "fits_behind emptying order ({order:?}) must prune held and orders"
        );
    }
}

#[test]
fn filed_back_without_lent_room_prunes_empty_order() {
    let engine = leaked_engine(adm_spec(1, "batch"));
    let worker = ready_worker("http://w0:8000");
    let list =
        PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
    let req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    drop(engine.place(&req).expect("creates model room"));
    let old_room = {
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admission active");
        admitted.load_limits(0, MODEL).expect("model load limits")
    };
    engine.apply(plain_spec(2)).expect("plain reload applies");
    let now = Instant::now();
    let back = PutBack {
        room: &old_room,
        lent: None,
        model: MODEL,
        band: 0,
        part: PART,
        pools: 1,
        carried: Carried {
            seed: 1,
            waited: Duration::ZERO,
            held_tokens: 0,
            under: None,
        },
    };
    let answer = engine.tickets.put_back(&back, &*engine.in_force(), now);
    assert!(matches!(answer, Back::Filed { .. }), "{answer:?}");
    assert!(
        engine.tickets.file.lock().held.is_empty(),
        "filed_back with lent=None must prune emptied order and held"
    );
}

#[test]
fn stale_waited_racing_reload_clears_current_room_waits() {
    let now = Instant::now();
    let before = Spec::of(0);
    let tickets = Tickets::default();
    let turned = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let waiting = held(tickets.admit(&asked(-100, 2), before.pool(), &before, now));
    before.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now);
    assert_eq!(stands(&tickets, turned), Some(Wait::Now));
    assert_eq!(stands(&tickets, waiting), None);

    let after = Spec::default()
        .later()
        .with(ADMISSION, MODEL, Pool::with_room(0));
    tickets.pushing().applied(&after, now);
    assert!(
        after.pool().waits.get(),
        "reload keeps waiting ticket on new room"
    );

    let late = now + TERMS.queue_timeout;
    assert_eq!(tickets.waited(waiting, &before, late), Waited::Earlier);
    assert!(matches!(
        tickets.waited(waiting, &after, late),
        Waited::Hint(_)
    ));
    assert!(tickets.give_up(turned, &after, late));
    assert!(tickets.file.lock().held.is_empty());
    assert!(
        !after.pool().waits.get(),
        "stale waited racing reload must not leave current room WAITS flag set"
    );
}

#[test]
fn draining_oversized_orders_rejects_tombstoned_spare() {
    struct ManyModels(Vec<(String, Pool)>);
    impl Rooms for ManyModels {
        type Room<'a> = &'a Pool;
        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<&'a Pool> {
            (admission == ADMISSION)
                .then(|| self.0.iter().find(|(m, _)| m == model).map(|(_, p)| p))
                .flatten()
        }
        fn number(&self) -> u64 {
            0
        }
        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    let now = Instant::now();
    let pool_with = || Pool {
        terms: Terms {
            queue_size: 256,
            ..TERMS
        },
        entries: BandEntries::of([BandTerms {
            bands: (-100, -100),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 256,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        }]),
        ..Pool::with_room(0)
    };
    let rooms = ManyModels(
        (0..56_u64)
            .map(|i| (format!("m_{i}"), pool_with()))
            .collect(),
    );
    let tickets = Tickets::default();
    let mut ids = Vec::new();
    for (i, (model, pool)) in rooms.0.iter().enumerate() {
        let req = Asked {
            model,
            ..asked(-100, i as u64 + 1)
        };
        ids.push(held(tickets.admit(&req, pool, &rooms, now)));
    }
    assert_eq!(tickets.file.lock().held[ADMISSION].orders.len(), 56);
    for id in ids {
        assert!(tickets.give_up(id, &rooms, now));
    }
    let file = tickets.file.lock();
    assert!(file.held.is_empty());
    assert!(
        file.spare_held.orders.is_none(),
        "oversized drained orders map must not be cached in spare_held (cap={:?})",
        file.spare_held.orders.as_ref().map(FxHashMap::capacity)
    );
}

#[test]
fn draining_oversized_rings_rejects_tombstoned_spare() {
    let now = Instant::now();
    let fair_pool = Pool {
        terms: Terms {
            queue_size: 200,
            ..TERMS
        },
        entries: BandEntries::of([BandTerms {
            bands: (-100, -100),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 200,
            queue_order: QueueOrder::TenantFair,
            limit_percent: 100,
        }])
        .over([-100]),
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, fair_pool);
    let tickets = Tickets::default();
    let mut ids = Vec::new();
    for i in 1..=112_u64 {
        let req = Asked {
            tenant: 1,
            ..asked(-100, i)
        };
        ids.push(held(tickets.admit(&req, spec.pool(), &spec, now)));
    }
    assert_eq!(
        tickets.file.lock().held[ADMISSION].orders[MODEL]
            .tenants
            .as_deref()
            .map(tenant_fair::Rings::len),
        Some(112)
    );
    for id in ids {
        assert!(tickets.give_up(id, &spec, now));
    }
    let file = tickets.file.lock();
    assert!(file.held.is_empty());
    assert!(
        file.spare_held.rings.is_none(),
        "oversized drained rings must not be cached in spare_held"
    );
}

#[tokio::test(start_paused = true)]
async fn close_between_waited_attempts_returns_closed_and_removes_ticket() {
    let spec_with_retry = |generation: u64, retry_after: u16| {
        let val = json!({
            "apiVersion": "smg.policy/v1",
            "generation": generation,
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "admissions": {
                "batch": {
                    "share": 1.0,
                    "load_limits": {
                        "single": [{ "metrics": [{ "name": "sent.requests", "multiplier": 1.0 }], "limit": 1.0 }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": retry_after, "max": retry_after },
                        "queues": [{ "size": 4, "timeout_ms": 1000 }]
                    }
                }
            },
            "bindings": [{ "match": { "model": "*" }, "plan": "single", "profile": "p", "admission": "batch" }]
        });
        let spec: PolicySpec = serde_json::from_value(val).expect("valid policy spec");
        AppliedSpec::validate_in(&spec, &cat(), &[]).expect("valid applied spec")
    };

    let engine = leaked_engine(spec_with_retry(1, 2));
    let worker = ready_worker("http://w0:8000");
    let list =
        PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
    let req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    let mut active = engine.place(&req).expect("first placed");
    active.sent(Side::Single);
    let probe = match engine.place(&req) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected first Held, got {other:?}"),
    };
    let held_ticket = match engine.place(&req) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected second Held, got {other:?}"),
    };
    let held_id = held_ticket.id;
    let reloaded = spec_with_retry(2, 9);

    at_the_file(move || {
        engine.apply(reloaded).expect("reload applies");
        assert_eq!(
            engine.tickets.file.lock().tickets[&held_id].stands,
            Stands::Waiting,
            "second waiter stays waiting across reload"
        );
        at_the_file(move || engine.close_admission());
    });

    let turn = engine.turn(held_ticket).await;
    assert_eq!(
        turn,
        Turn::Closed {
            retry_after_secs: 9
        },
        "close between waited retry attempts must return Turn::Closed with stored hint"
    );
    assert!(
        engine.tickets.waiter(held_id).is_none(),
        "closed ticket must be removed from file.tickets instead of waiting for sweep"
    );
    engine.give_up(probe, ReleaseReason::Abandoned);
    active.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
}

#[test]
fn active_list_booking_waiting_or_turned_ticket_pins_room_until_drained() {
    let engine = leaked_engine(adm_spec(1, "active"));
    let worker = ready_worker("http://w-pin:8000");
    let admitted = Arc::clone(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );

    // 1. Live worker list pins the room across sweep; dropping it lets sweep retire the room.
    let list_a =
        PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
    let req_a = PlaceRequest::of("m-list", WorkerLists::Single(list_a.lent()));
    let mut p_a = engine.place(&req_a).expect("placed on m-list");
    p_a.sent(Side::Single);
    p_a.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p_a);
    engine.sweep(Instant::now());
    assert_eq!(admitted.retained_rooms(), (1, 1, 1));
    assert!(admitted.published_room(0, "m-list").is_some());
    drop(list_a);
    engine.sweep(Instant::now());
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
    assert!(admitted.published_room(0, "m-list").is_none());

    // 2. Active unsent booking pins the room; ending and dropping list lets sweep retire it.
    let list_b =
        PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
    let req_b = PlaceRequest::of("m-booked", WorkerLists::Single(list_b.lent()));
    let p_b = engine.place(&req_b).expect("placed unsent on m-booked");
    engine.sweep(Instant::now());
    assert_eq!(admitted.retained_rooms(), (1, 1, 1));
    drop(p_b);
    drop(list_b);
    engine.sweep(Instant::now());
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));

    // 3. Turned ticket (turns_out > 0) and waiting ticket (WAITS) pin the room even with no list.
    let list_c =
        PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
    let req_c = PlaceRequest::of("m-tickets", WorkerLists::Single(list_c.lent()));
    let mut p_c = engine.place(&req_c).expect("fills limit on m-tickets");
    p_c.sent(Side::Single);
    let held = || match engine.place(&req_c) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected Held on m-tickets, got {other:?}"),
    };
    let (t1, t2, t3) = (held(), held(), held());
    let room_num = admitted
        .published_room(0, "m-tickets")
        .expect("m-tickets room")
        .number();
    // Ending p_c grants t1 a booked turn while t2 and t3 stay waiting.
    p_c.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p_c);
    drop(list_c);

    // First sweep clears worker membership, wakes t2 via UNLISTED, leaving t1 turned and t3 waiting.
    engine.sweep(Instant::now());
    assert_eq!(
        admitted.published_room(0, "m-tickets").map(|r| r.number()),
        Some(room_num),
        "room with turned and waiting tickets must survive list drop and sweep"
    );

    // Giving up t1 and t2 leaves only waiting ticket t3 (WAITS set, turns_out == 0, no list).
    engine.give_up(t1, ReleaseReason::Abandoned);
    engine.give_up(t2, ReleaseReason::Abandoned);
    engine.admitted_swept(Instant::now());
    assert_eq!(
        admitted.published_room(0, "m-tickets").map(|r| r.number()),
        Some(room_num),
        "waiting ticket alone must pin room across admitted_swept"
    );

    // Giving up t3 drains the room; the next sweep retires it completely.
    engine.give_up(t3, ReleaseReason::Abandoned);
    engine.sweep(Instant::now());
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
    assert!(admitted.published_room(0, "m-tickets").is_none());
}

#[tokio::test]
async fn retired_model_rearrival_creates_fresh_room_and_enforces_limits_without_aliasing() {
    let engine = leaked_engine(adm_spec(1, "rearrive"));
    let worker = ready_worker("http://w-rearrive:8000");
    let admitted = Arc::clone(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );

    // First lifecycle: fill limit, hold and abandon a ticket, drain, and retire the room.
    let list1 =
        PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
    let req1 = PlaceRequest::of("reborn", WorkerLists::Single(list1.lent()));
    let mut p1 = engine.place(&req1).expect("first placement");
    p1.sent(Side::Single);
    let old_number = admitted
        .published_room(0, "reborn")
        .expect("initial room")
        .number();
    match engine.place(&req1) {
        Err(Unplaced::Held(t1)) => engine.give_up(t1, ReleaseReason::Abandoned),
        other => panic!("expected Held, got {other:?}"),
    }
    p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p1);
    drop(list1);
    engine.sweep(Instant::now());
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
    assert!(admitted.published_room(0, "reborn").is_none());

    // Re-arrival: must create a fresh room with a strictly newer number and enforce limits/tickets.
    let list2 =
        PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
    let req2 = PlaceRequest::of("reborn", WorkerLists::Single(list2.lent()));
    let mut p2 = engine.place(&req2).expect("re-arrival placement");
    p2.sent(Side::Single);
    let new_number = admitted
        .published_room(0, "reborn")
        .expect("recreated room")
        .number();
    assert!(
        new_number > old_number,
        "recreated room number ({new_number}) must exceed retired room number ({old_number})"
    );
    assert_eq!(admitted.retained_rooms(), (1, 1, 1));

    let t2 = match engine.place(&req2) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("recreated room must enforce limit and hold second arrival: {other:?}"),
    };
    p2.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p2);
    assert_eq!(engine.turn(t2).await, Turn::Now);

    // Drop list2 before t2 takes up its turn: booked turn must pin the new room until taken up.
    drop(list2);
    engine.sweep(Instant::now());
    assert_eq!(
        admitted.published_room(0, "reborn").map(|r| r.number()),
        Some(new_number),
        "booked turn on recreated room must pin it across list replacement"
    );

    let list3 =
        PublishedList::with_facts(Arc::from([Arc::clone(&worker)]), |_| FixedFacts::default());
    let mut req3 = PlaceRequest::of("reborn", WorkerLists::Single(list3.lent()));
    req3.ticket = Some(t2);
    let mut p3 = engine.place(&req3).expect("t2 takes up its turn");
    p3.sent(Side::Single);
    p3.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p3);
    drop(list3);
    engine.sweep(Instant::now());
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));

    let rendered = render_admissions(engine);
    assert!(
        rendered.contains(
            r#"smg_policy_admission_tickets_total{admission="rearrive",band="0",end="client"} 1"#
        ),
        "admission ticket counts must survive room retirement:\n{rendered}"
    );
    assert!(
        rendered.contains(
            r#"smg_policy_admission_tickets_total{admission="rearrive",band="0",end="turn"} 1"#
        ),
        "recreated room ticket end must accumulate on shared admission counts:\n{rendered}"
    );
}

#[test]
fn unserved_model_churn_with_shared_empty_list_retires_quiescent_rooms() {
    let engine = leaked_engine(adm_spec(1, "wildcard_empty"));
    let admitted = Arc::clone(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    let shared_empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);

    for m in 0..200_u64 {
        let cell = ListCell::default();
        let model = format!("unserved_model_{m}");
        let req = PlaceRequest::of(
            &model,
            WorkerLists::Single(LentList::of(&shared_empty, &cell)),
        );
        let miss = engine.place(&req).expect_err("empty pool must not place");
        assert!(
            matches!(
                miss,
                Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    ..
                }
            ),
            "expected Shed(NoEndpoints) for unserved {model}, got {miss:?}"
        );
    }

    assert!(
        admitted.retained_rooms().0 <= 1,
        "shared empty-list churn must bound retained LoadLimits rooms: {:?}",
        admitted.retained_rooms()
    );
    engine.sweep(Instant::now());
    assert_eq!(
        admitted.retained_rooms(),
        (0, 0, 0),
        "sweep must retire quiescent rooms while shared empty Arc stays alive"
    );
    assert_eq!(Arc::strong_count(&shared_empty), 1);

    let held_empty = PublishedList::new(Arc::clone(&shared_empty));
    let req = PlaceRequest::of("unserved_held", WorkerLists::Single(held_empty.lent()));
    assert!(matches!(
        engine.place(&req),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
    let room = admitted
        .published_room(0, "unserved_held")
        .expect("room created while cell lives");
    assert!(room.unstaffed());
    assert!(!room.unlisted());
    drop(room);
    engine.sweep(Instant::now());
    assert_eq!(
        admitted.retained_rooms(),
        (1, 1, 1),
        "live empty PublishedList cell must keep its room until dropped"
    );
    drop(held_empty);
    engine.sweep(Instant::now());
    assert_eq!(
        admitted.retained_rooms(),
        (0, 0, 0),
        "dropping empty cell must retire room while shared empty Arc lives"
    );
    assert_eq!(Arc::strong_count(&shared_empty), 1);
}

#[test]
fn a_wildcard_model_retires_quietly_whether_or_not_a_worker_served_it() {
    let engine = leaked_engine(adm_spec(1, "wildcard_edges"));
    let admitted = Arc::clone(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    let shared_empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    let now = Instant::now();

    let unserved_logs = logged(|| {
        for attempt in 0..5_u64 {
            let cell = ListCell::default();
            let req = PlaceRequest::of(
                "unserved_typo",
                WorkerLists::Single(LentList::of(&shared_empty, &cell)),
            );
            assert!(matches!(
                engine.place(&req),
                Err(Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    ..
                })
            ));
            drop(cell);
            engine.sweep(now + Duration::from_secs(attempt + 1));
            assert_eq!(admitted.retained_rooms(), (0, 0, 0));
        }
    });
    assert!(
        unserved_logs.is_empty(),
        "unserved model with per-cell empty list must emit no WARN or retirement INFO:\n{unserved_logs}"
    );

    let worker = ready_worker("http://edge-served-w0:8000");
    let served_list = PublishedList::with_facts(Arc::from([worker]), |_| FixedFacts::default());
    let healthy_logs = logged(|| {
        let req = PlaceRequest::of("served_model", WorkerLists::Single(served_list.lent()));
        let placed = engine.place(&req).expect("served model must place");
        drop(placed);
    });
    assert!(
        healthy_logs.is_empty(),
        "healthy served model must stay quiet:\n{healthy_logs}"
    );

    drop(served_list);
    let served_loss_logs = logged(|| {
        engine.sweep(now + Duration::from_secs(10));
    });
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
    assert!(
        served_loss_logs.is_empty(),
        "a list that went says nothing of the workers of the next:\n{served_loss_logs}"
    );
}

#[test]
fn served_model_replaced_directly_by_empty_list_before_sweep_warns_and_closes() {
    let engine = leaked_engine(adm_spec(1, "wildcard_edges_direct"));
    let admitted = Arc::clone(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admission active"),
    );
    let shared_empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    let now = Instant::now();

    let worker = ready_worker("http://edge-direct-w0:8000");
    let served_list = PublishedList::with_facts(Arc::from([worker]), |_| FixedFacts::default());
    let healthy_logs = logged(|| {
        let req = PlaceRequest::of("served_direct", WorkerLists::Single(served_list.lent()));
        let placed = engine.place(&req).expect("served model must place");
        drop(placed);
    });
    assert!(
        healthy_logs.is_empty(),
        "healthy served model must stay quiet:\n{healthy_logs}"
    );

    drop(served_list);

    let cell = ListCell::default();
    let direct_empty_logs = logged(|| {
        let req = PlaceRequest::of(
            "served_direct",
            WorkerLists::Single(LentList::of(&shared_empty, &cell)),
        );
        assert!(matches!(
            engine.place(&req),
            Err(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                ..
            })
        ));
    });
    let warn_lines: Vec<_> = direct_empty_logs.lines().collect();
    assert_eq!(
        warn_lines.len(),
        1,
        "direct healthy-to-empty replacement before sweep must emit Edge::Stale WARN:\n{direct_empty_logs}"
    );
    for word in [
        "WARN",
        "counts no worker",
        "admission=wildcard_edges_direct",
        "model=served_direct",
    ] {
        assert!(warn_lines[0].contains(word), "{word}: {}", warn_lines[0]);
    }

    drop(cell);
    let retire_logs = logged(|| {
        engine.sweep(now + Duration::from_secs(1));
    });
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
    let info_lines: Vec<_> = retire_logs.lines().collect();
    assert_eq!(
        info_lines.len(),
        1,
        "retiring warned room after empty replacement must emit closing INFO:\n{retire_logs}"
    );
    for word in [
        "INFO",
        "an admission's load limit is retired: no list names the model",
        "admission=wildcard_edges_direct",
        "model=served_direct",
    ] {
        assert!(info_lines[0].contains(word), "{word}: {}", info_lines[0]);
    }
}
