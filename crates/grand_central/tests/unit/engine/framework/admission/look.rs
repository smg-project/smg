//! The look for a request to put out: what it credits a listed request with, and the order
//! in which it reads the sums.

use std::{
    cell::RefCell,
    sync::Arc,
    time::{Duration, Instant},
};

use super::{
    load_limit, room_holding, BandEntries, Hold, LoadLimitRule, Part, Room, COUNT_ONLY, FIRST,
};
use crate::{
    engine::framework::admission::{booked::Left, BandTerms},
    stages::cost_terms::CostTerm,
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::Side,
    },
};

thread_local! {
    /// What a case runs inside the look for a request to put out, between
    /// its read of the host's part and its read of the workers' sums.
    static AT_THE_LOOK: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
}

/// Runs the look's step once, where one is set: `LoadLimits::lacks` calls it
/// under the test gate.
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

/// A part of `tokens` tokens, all of them left to prefill.
const fn whole(tokens: u32) -> Part {
    Part {
        tokens,
        uncached: tokens,
    }
}

/// A listed request estimated at 4,096 tokens left goes to a worker that holds 1,024 of them:
/// its send counts 3,072, and so does the look. One worker of 8,192 holds it and 5,120 more.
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
    let out = |arrival: u32| {
        let room = room_holding(putting_out(), |_| vec![rule()], 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0)], start), start);
        let load_limits = &room.load_limits;
        let list = load_limits.put_out_list().expect("a right is stated");
        assert!(load_limits.book(Left(whole(4096)), FIRST), "the victim");
        let listed = list.list(whole(4096), FIRST, -50).expect("listed");
        room.admitted.sent_left(
            room.ids[0],
            0,
            Part {
                uncached: 0,
                ..whole(4096)
            },
            1024,
        );
        load_limits.unbook(whole(4096), FIRST);
        load_limits.sent_listed(&listed, Side::Single, Some(1024));
        assert!(load_limits.book(Left(whole(5120)), FIRST), "the rest");
        assert_eq!(room.first().0, 8192.0, "{arrival}: full");
        load_limits.put_out(whole(arrival), FIRST, 0)
    };
    assert_eq!(out(3072), Some(-50), "the send's 3,072 make its room");
    assert_eq!(out(3073), None, "and no more");
}

/// A restate moves a send of 8 from the host's part into its worker's while the look reads.
/// The look reads it in one of the two or both, never in neither: the listed request of 2
/// frees too little for an arrival of 4 under a ceiling of 10, and stays.
#[test]
fn a_restate_inside_the_look_leaves_the_send_it_moves_counted() {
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
    assert!(room.load_limits.book(victim, FIRST));
    let list = room.load_limits.put_out_list().expect("a right is stated");
    assert!(list.list(victim, FIRST, -50).is_some(), "listed");
    let restate = move || room.admitted.swept(&room.clock, sent);
    AT_THE_LOOK.with(|step| *step.borrow_mut() = Some(Box::new(restate)));
    let arrival = Part {
        tokens: 4,
        uncached: 0,
    };
    assert_eq!(room.load_limits.put_out(arrival, FIRST, 0), None);
    assert_eq!(room.first().0, 10.0, "the send, restated, and the victim");
}
