//! The order inside a queue for a pair that is sized by its estimate,
//! against one prefill's own room. Under `first-fit` or `best-fit`, a pair
//! whose estimate fits there passes a waiting ticket of the same queue
//! whose whole prompt does not.

use super::*;
use crate::engine::framework::admission::booked::{DECODES, FIRST};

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

/// Three prefill sends stand first on the one prefill that is ready, of
/// 9,216 tokens together: two of prompts nobody held, and one to the holder
/// of its prompt at the floor. The prefill stands at its limit. A pair of a
/// prompt nobody holds waits on a ticket, and a pair of the prompt that the
/// prefill holds whole waits behind it. The send at the floor then ends:
/// the prefill has room for the floor, and for no whole prompt. Under
/// `first-fit`, and under `best-fit`, the order chooses the later pair by
/// its estimate, the floor: its pick puts the floor on its holder, and the
/// first ticket waits on. Under `fifo`, and under a queue that states no
/// order, the earlier ticket has the turn whatever its size.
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

        // The send at the floor ends: the prefill has the floor free.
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
