//! The look for a request to put out: what it credits a listed request with, and what it reads
//! of a worker whose restate is under way.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

use super::{
    load_limit, room_holding, BandEntries, Hold, LoadLimitRule, Part, Room, COUNT_ONLY, FIRST,
};
use crate::{
    engine::{
        decision::Target,
        framework::admission::{booked::Key, BandTerms},
    },
    stages::cost_terms::CostTerm,
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::Side,
    },
};

thread_local! {
    /// What a case runs inside a worker's restate, between its take of the sends out of the
    /// worker's tally and the part that states them.
    static AT_THE_LOOK: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
}

/// Runs the step once, where one is set: `Held::restate` calls it under the test gate.
pub(crate) fn run_the_look_step() {
    if let Some(mut step) = AT_THE_LOOK.with(RefCell::take) {
        step();
    }
}

/// Two entries, the higher first: its bands may put a request out.
pub(super) fn putting_out() -> Hold {
    let entries = [(0, 99), (-100, -1)].map(|bands| BandTerms {
        bands,
        ..BandTerms::default()
    });
    Hold {
        enforce: true,
        entries: BandEntries::of(entries).putting_out([true, false]),
        ..COUNT_ONLY
    }
}

/// What the end of a listed request frees is what its send counts, by the listing's record, and
/// never its part as filed. One worker of 8,192 tokens left to prefill has room again at 4,096,
/// and holds the request beside another part, 8,192 together. A request filed at 1,024 left
/// whose worker held nothing counts 4,096: its end brings the worker back, and it is put out.
/// One filed at 4,096 whose worker held 1,024 counts 3,072: its end leaves 5,120, and it stays.
#[test]
fn the_look_credits_a_sent_request_what_its_send_counts() {
    let rule = || {
        let floor = SentSettings {
            uncached_floor: Some(1024),
            credits_text: true,
            ..SentSettings::default()
        };
        LoadLimitRule {
            uncached: 1.0,
            left: Some(Arc::new(DispatchCredit::new(floor))),
            ..load_limit(&[], 8192.0, None)
        }
    };
    let out = |filed: u32, held: u32, rest: u32| {
        let room = room_holding(putting_out(), |_| vec![rule()], 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0)], start), start);
        let (admitted, load_limits) = (&room.admitted, &room.load_limits);
        let target = Target {
            id: room.ids[0],
            ..Target::default()
        };
        let victim = Part {
            tokens: 4096,
            uncached: filed,
        };
        assert!(room.pick(1, 0, victim), "the victim");
        let listed = admitted.list_placed(load_limits, (victim, FIRST, -50), &target);
        let listed = listed.expect("a band under the right");
        let sent = Part {
            tokens: 4096,
            uncached: 0,
        };
        let moved = admitted.sent_booked(Key::Seed(1), FIRST, (room.ids[0], 0), (sent, Some(held)));
        assert!(moved, "the part stood on the worker it went to");
        load_limits.sent_listed(&listed, Side::Single, Some(held));
        let other = Part {
            tokens: rest,
            uncached: rest,
        };
        assert!(room.pick(2, 0, other), "the rest");
        assert_eq!(room.first().0, 8192.0, "full");
        load_limits.put_out(0)
    };
    assert_eq!(
        out(1024, 0, 4096),
        Some(-50),
        "the send's 4,096 bring the worker back"
    );
    assert_eq!(out(4096, 1024, 5120), None, "the send's 3,072 do not");
}

/// A restate takes a send of 8 out of the worker's tally ahead of the part that states it. A
/// look inside it would read the send in neither, and find the worker back at 0 of 10 with the
/// listed request of 2 off it: it puts nobody out there, and nobody behind the restate, where
/// the worker holds 8 over its reopen mark of 5.
#[test]
fn a_look_inside_a_restate_reads_the_send_it_moves() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    // Behind the report's sample: the restate keeps the send.
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 8, sent);
    let victim = Part {
        tokens: 2,
        uncached: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, victim));
    let listed = (victim, FIRST, -50);
    let listed = room
        .admitted
        .list_placed(&room.load_limits, listed, &target);
    assert!(listed.is_some(), "listed");
    let inside = Rc::new(Cell::new(Some(Some(0))));
    let looked = Rc::clone(&inside);
    let look = move || looked.set(Some(room.load_limits.put_out(0)));
    AT_THE_LOOK.with(|step| *step.borrow_mut() = Some(Box::new(look)));
    inside.set(None);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(inside.get(), Some(None), "the look inside the restate");
    assert_eq!(room.first().0, 10.0, "the send, restated, and the victim");
    assert_eq!(room.load_limits.put_out(0), None, "and behind it: 8 over 5");
}

/// A sent request of two to the 60th against a cap of 1, restated into what its worker holds:
/// the part stands beside both bounds of the look, where it absorbs them, and its end empties
/// the worker all the same.
#[test]
fn an_arrival_puts_out_a_request_whose_size_dwarfs_the_cap() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let weight = f64::from(1_u32 << 30);
    let rule = load_limit(&[(CostTerm::SentTokens, weight)], 1.0, Some(&tally));
    let room = room_holding(putting_out(), |_| vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let large = Part {
        tokens: 1 << 30,
        uncached: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, large.tokens, sent);
    let listed = (large, FIRST, -50);
    let listed = room
        .admitted
        .list_placed(&room.load_limits, listed, &target);
    assert!(listed.is_some(), "listed");
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first().0, weight * weight, "restated");
    assert_eq!(
        room.load_limits.put_out(0),
        Some(-50),
        "its end empties the worker"
    );
}
