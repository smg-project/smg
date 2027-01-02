use super::*;
use crate::engine::{
    framework::admission::booked::{DECODES, FIRST},
    in_process::tickets::tests::take_wake,
};

/// The engine of the pair's document of these cases ([`pair_presets`],
/// under a hash index with a boundary at every block and the load limits of
/// [`pair_load_limits`]) whose admission holds the band -100 in a queue of
/// its own, which ages and states `order`, or no order.
fn ordered(order: Option<&str>) -> &'static InProcess {
    let presets = keyed_by_block(pair_presets());
    // The queue's own longest wait leaves its threshold far off: no
    // ticket of a case turns starved while the case runs.
    let mut own = json!({
        "priority": -100,
        "size": 8,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
    });
    if let Some(order) = order {
        own["order"] = json!(order);
    }
    let queues = json!([
        { "priority": -101, "size": 8, "timeout_ms": 1000 },
        own,
        { "priority": -1, "size": 8, "timeout_ms": 1000 },
    ]);
    hosted(&queued(holding(presets, 1, pair_load_limits(), 8), queues))
}

#[tokio::test]
async fn a_pair_whose_estimate_fits_passes_a_waiting_ticket_under_an_order_that_fits() {
    let whole = f64::from(PROMPT);
    let (seen, other, unseen) = (prompt(0), prompt(1_000_000), prompt(2_000_000));
    for order in [Some("first-fit"), Some("best-fit"), Some("fifo"), None] {
        let engine = ordered(order);
        let sides = Sides::one_prefill();
        let place = |priority: i32, ticket: Option<Ticket>, tokens: &[u32]| {
            let entry = Entry(tokens);
            let placed = engine.place(&pairing(priority, ticket, sides.lists(), &entry, &()));
            placed.map(Placement::kept)
        };
        let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("{order:?}: the prefill has no room for it: {other:?}"),
        };
        let pools = FIRST | DECODES;
        let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, pools);
        let mut sent = Vec::new();
        for (priority, tokens) in [(0, &seen), (-100, &other), (-100, &seen)] {
            let mut pair = place(priority, None, tokens).expect("room");
            pair.sent(Side::Prefill);
            sent.push(pair);
        }
        let full = (vec![2.0 * whole + FLOOR], 0);
        assert_eq!((loads(engine), stood(engine).1), full, "{order:?}");
        let large = waits(place(-100, None, &unseen));
        let small = waits(place(-100, None, &seen));
        let reads = (loads(engine), stood(engine).1);
        assert_eq!(reads, full, "{order:?}: both wait");

        drop(sent.remove(2));
        engine.sweep(Instant::now());
        let sized = matches!(order, Some("first-fit" | "best-fit"));
        let (goes, stands, tokens, part) = if sized {
            (small, large, &seen, FLOOR)
        } else {
            (large, small, &unseen, whole)
        };
        let turns = [goes, stands].map(turned);
        assert_eq!(turns, [true, false], "{order:?}: the other waits on");
        assert_eq!(engine.turn(goes).await, Turn::Now, "{order:?}");
        let placed = place(-100, Some(goes), tokens).expect("its turn came");
        assert!(Arc::ptr_eq(&placed.worker, &sent[0].worker), "its holder");
        let reads = (loads(engine), stood(engine).1);
        let stand = (vec![2.0 * whole + part], 0);
        assert_eq!(reads, stand, "{order:?}: its part, and no turn out");
        assert_eq!(counted(engine, AdmissionResult::Held), 2, "{order:?}");
        drop((sent, placed));
    }
}

#[tokio::test]
async fn returning_sized_turn_waits_past_full_queue_and_places_after_recovery() {
    let ids = [9_u32; 100];
    for order in ["first-fit", "best-fit"] {
        let load_limits = json!({
            "single": [{
                "limit": 100,
                "metrics": [{ "name": "sent.tokens" }],
                "reopen_at_percent": 100,
            }],
        });
        let queues = json!([{
            "priority": -100,
            "size": 1,
            "timeout_ms": 60_000,
            "order": order,
        }]);
        let engine = hosted(&queued(
            holding(stock("round_robin"), 1, load_limits, 1),
            queues,
        ));
        let members = PublishedList::new(pool(1));
        let place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            engine.place(&PlaceRequest {
                prompt,
                ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
            })
        };

        let blocker = place(-100, 100, None).expect("initial fill fits").kept();
        let Err(Unplaced::Held(t1)) = place(-100, 50, None) else {
            panic!("{order}: t1 must wait while worker is full");
        };
        assert_eq!(engine.tickets.waiting(), vec![(Arc::from("batch"), 1)]);
        assert_eq!(counted(engine, AdmissionResult::Held), 1);

        drop(blocker);
        assert_eq!(engine.turn(t1).await, Turn::Now, "{order}: t1 gets turn");
        assert!(engine.tickets.waiting().is_empty());

        let mut refill = place(0, 100, None).expect("priority 0 passes").kept();
        refill.sent(Side::Single);
        let Err(Unplaced::Held(t2)) = place(-100, 50, None) else {
            panic!("{order}: t2 must fill queue while t1 turn is out");
        };
        assert_eq!(engine.tickets.waiting(), vec![(Arc::from("batch"), 1)]);
        assert_eq!(counted(engine, AdmissionResult::Held), 2);

        let wake_orders = engine.tickets.orders_wake();
        let _ = take_wake(&wake_orders);
        let Err(Unplaced::Held(requeued)) = place(-100, 50, Some(t1)) else {
            panic!("{order}: returning sized turn must wait past full queue");
        };
        assert_eq!(requeued.id, t1.id, "{order}: keeps original ticket id");
        assert_eq!(
            counted(engine, AdmissionResult::Held),
            2,
            "{order}: requeue must not double-count held arrivals"
        );
        assert_eq!(engine.tickets.waiting(), vec![(Arc::from("batch"), 2)]);
        assert!(
            take_wake(&wake_orders),
            "{order}: deferred off-path wake must be notified"
        );

        let Err(Unplaced::Shed { reason, .. }) = place(-100, 50, None) else {
            panic!("{order}: brand-new arrival must shed while queue is over cap");
        };
        assert_eq!(reason, ShedReason::FlowLimit);
        assert_eq!(counted(engine, AdmissionResult::Full), 1);

        let mut wait1 = Box::pin(engine.turn(requeued));
        let mut wait2 = Box::pin(engine.turn(t2));
        drop(refill);
        assert_eq!(
            wait1.as_mut().await,
            Turn::Now,
            "{order}: t1 wakes on recovery"
        );
        let p1 = place(-100, 50, Some(requeued))
            .expect("t1 places after recovery")
            .kept();
        assert_eq!(
            wait2.as_mut().await,
            Turn::Now,
            "{order}: t2 wakes after t1"
        );
        let p2 = place(-100, 50, Some(t2))
            .expect("t2 places after recovery")
            .kept();
        assert!(engine.tickets.waiting().is_empty());
        drop((p1, p2));

        let blocker = place(-100, 100, None).expect("second fill").kept();
        let Err(Unplaced::Held(d1)) = place(-100, 50, None) else {
            panic!("{order}: d1 waits");
        };
        drop(blocker);
        assert_eq!(engine.turn(d1).await, Turn::Now);
        let mut refill = place(0, 100, None).expect("priority 0 refill").kept();
        refill.sent(Side::Single);
        let Err(Unplaced::Held(d2)) = place(-100, 50, None) else {
            panic!("{order}: d2 fills queue");
        };
        let Err(Unplaced::Held(d1_again)) = place(-100, 50, Some(d1)) else {
            panic!("{order}: d1 waits past full queue");
        };
        assert_eq!(engine.tickets.waiting(), vec![(Arc::from("batch"), 2)]);
        drop(engine.turn(d1_again));
        assert_eq!(engine.tickets.waiting(), vec![(Arc::from("batch"), 1)]);
        drop(engine.turn(d2));
        assert!(engine.tickets.waiting().is_empty());
        drop(refill);
    }
}
