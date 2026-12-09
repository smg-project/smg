//! The order inside a band for a pair that is sized by its estimate: under
//! a queue that says `first-fit` or `best-fit`, a pair whose estimate fits
//! passes a waiting ticket of its band whose whole prompt does not.

use super::*;

/// The engine of the pair's document of these cases ([`pair_presets`],
/// under a hash index with a boundary at every block and the load limits of
/// [`pair_load_limits`]) whose admission holds the band -100 in a queue of
/// its own, which ages and states `order`, or no order.
fn ordered(order: Option<&str>) -> &'static InProcess {
    let presets = keyed_by_block(pair_presets());
    // The queue's own longest wait leaves its threshold far off: no
    // ticket of a case turns starved while the case runs.
    let mut own = json!({
        "priority": { "min": -100, "max": -100 },
        "size": 8,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
    });
    if let Some(order) = order {
        own["order"] = json!(order);
    }
    let queues = json!([
        { "priority": { "max": -101 }, "size": 8, "timeout_ms": 1000 },
        own,
        { "priority": { "min": -99, "max": -1 }, "size": 8, "timeout_ms": 1000 },
    ]);
    hosted(&queued(holding(presets, 1, pair_load_limits(), 8), queues))
}

/// Three prefill sends stand first, of 9,216 tokens together under a
/// ceiling of 12,288: two of prompts nobody held, and one to the holder of
/// its prompt at the floor. A pair of a prompt nobody holds then has no
/// room, and waits on a ticket. A pair of the prompt that a prefill holds
/// whole arrives behind it: it fits by its estimate, the floor. It passes
/// no waiting ticket, so it reads a ticket. Under `first-fit`, and under
/// `best-fit`, the order then chooses it by that estimate: its turn comes
/// at once, with the floor booked, and the pair placed again with the
/// ticket passes on that booking and goes to its holder. The first ticket
/// waits on. Under `fifo`, and under a queue that states no order, the same
/// pair waits, and books nothing.
#[tokio::test]
async fn a_pair_whose_estimate_fits_passes_a_waiting_ticket_under_an_order_that_fits() {
    let whole = f64::from(PROMPT);
    let (seen, other, unseen) = (prompt(0), prompt(1_000_000), prompt(2_000_000));
    for order in [Some("first-fit"), Some("best-fit"), Some("fifo"), None] {
        let engine = ordered(order);
        let sides = Sides::two();
        let place = |priority: i32, ticket: Option<Ticket>, tokens: &[u32]| {
            let entry = Entry(tokens);
            let placed = engine.place(&pairing(priority, ticket, sides.lists(), &entry, &()));
            placed.map(Placement::kept)
        };
        let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("{order:?}: no room for it: {other:?}"),
        };
        let mut sent = Vec::new();
        for (priority, tokens) in [(0, &seen), (-100, &other), (-100, &seen)] {
            let mut pair = place(priority, None, tokens).expect("room");
            pair.sent(Side::Prefill);
            sent.push(pair);
        }
        let stood = 2.0 * whole + FLOOR;
        assert_eq!((held(engine).0[0], held(engine).1), (stood, 0), "{order:?}");
        let _large = waits(place(-100, None, &unseen));
        assert_eq!((held(engine).0[0], held(engine).1), (stood, 0), "{order:?}");

        let small = waits(place(-100, None, &seen));
        if !matches!(order, Some("first-fit" | "best-fit")) {
            let reads = (held(engine).0[0], held(engine).1);
            assert_eq!(reads, (stood, 0), "{order:?}: it waits");
            continue;
        }
        assert_eq!(
            held(engine).0[0],
            stood + FLOOR,
            "its turn booked the floor"
        );
        assert_eq!(engine.turn(small).await, Turn::Now);
        let placed = place(-100, Some(small), &seen).expect("its turn came");
        assert!(Arc::ptr_eq(&placed.worker, &sent[0].worker), "its holder");
        let reads = (held(engine).0[0], held(engine).1);
        assert_eq!(reads, (stood + FLOOR, 1), "on the turn's booking");
        assert_eq!(counted(engine, AdmissionResult::Held), 2);
        drop((sent, placed));
    }
}
