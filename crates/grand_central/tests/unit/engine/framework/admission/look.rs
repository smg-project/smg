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
    document::spec::QueuePreemptible,
    engine::framework::admission::{
        booked::{Left, DECODES},
        put_out::Carried,
        BandTerms,
    },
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
    let words = [
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ];
    Hold {
        enforce: true,
        entries: BandEntries::of(entries).putting_out(words),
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
        let listed = list
            .list(whole(4096), FIRST, -50, Carried::default())
            .expect("listed");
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
        let out = load_limits.put_out(whole(arrival), FIRST, 0);
        if out.is_some() {
            assert!(listed.sent_none());
            assert!(list.let_go(&listed));
        } else {
            assert!(list.commit(&listed));
        }
        assert_eq!(listed.part(), whole(4096), "a put-back keeps the estimate");
        assert_eq!(load_limits.frees(&listed, 0), [1, 4096, 3072]);
        assert_eq!(list.ended(&listed), out.is_some());
        assert_eq!(load_limits.frees(&listed, 0), [0; 3]);
        out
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
    assert!(
        list.list(victim, FIRST, -50, Carried::default()).is_some(),
        "listed"
    );
    let restate = move || room.admitted.swept(&room.clock, sent);
    AT_THE_LOOK.with(|step| *step.borrow_mut() = Some(Box::new(restate)));
    let arrival = Part {
        tokens: 4,
        uncached: 0,
    };
    assert_eq!(room.load_limits.put_out(arrival, FIRST, 0), None);
    assert_eq!(room.first().0, 10.0, "the send, restated, and the victim");
}

/// A decode's credit is what a count of sends holds of it: under 2^31 tokens.
#[test]
fn a_decode_is_credited_no_more_than_its_count_holds() {
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, None);
    let room = room_holding(putting_out(), |_| vec![rule], 1);
    let load_limits = &room.load_limits;
    let list = load_limits.put_out_list().expect("a right is stated");
    let listed = list
        .list(whole(1), FIRST | DECODES, -50, Carried::default())
        .expect("listed");
    load_limits.sent_listed(&listed, Side::Decode, Some(1 << 31));
    assert_eq!(load_limits.frees(&listed, 1), [1, (1 << 31) - 1, 0]);
}

/// A listed pair's decode grows from 1 token to 2 inside the first look, under a ceiling of 12
/// that 9 other tokens share. The first look reads 10, and the new credit of 2 would put the
/// pair out for an arrival of 4 that its end leaves at 13: the second look reads the 11 behind
/// the credit, and keeps the pair.
#[test]
fn a_decode_that_grows_inside_the_look_is_judged_by_the_counts_behind_its_credit() {
    let rule = LoadLimitRule {
        role: "decode",
        pool: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 12.0, None)
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    let (workers, loads) = (
        (&room.workers, &*room.ids, None),
        room.loads(&[(0, 0)], start),
    );
    let load_limits = &room.load_limits;
    room.admitted
        .staffed(load_limits, 1, workers, Some(&loads), &room.clock, start);
    let list = load_limits.put_out_list().expect("a right is stated");
    assert!(load_limits.book(whole(9), DECODES), "the others");
    assert!(load_limits.book(whole(1), DECODES), "the pair's decode");
    let listed: &'static _ = Box::leak(Box::new(
        list.list(whole(1), FIRST | DECODES, -50, Carried::default())
            .expect("listed"),
    ));
    load_limits.sent_listed(listed, Side::Decode, Some(1));
    let grows = move || {
        assert!(
            room.load_limits.book(whole(1), DECODES),
            "the decode's growth"
        );
        room.load_limits.sent_listed(listed, Side::Decode, Some(2));
    };
    AT_THE_LOOK.with(|step| *step.borrow_mut() = Some(Box::new(grows)));
    assert_eq!(load_limits.put_out(whole(4), DECODES, 0), None);
}

/// A pair's decode of 2^31 tokens fills a decode ceiling of 1: its count of sends holds it at
/// 2^31 - 1, and so do the load limits' sums and the listing's credit. Its end frees the pool
/// for an arrival of 1, both before the restate and behind it.
#[test]
fn a_decode_over_what_a_count_holds_frees_what_it_counts() {
    let out = |restated: bool| {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = LoadLimitRule {
            role: "decode",
            pool: 1,
            ..load_limit(&[(CostTerm::SentTokens, 1.0)], 1.0, Some(&tally))
        };
        let room = room_holding(putting_out(), |_| vec![rule], 1);
        let start = Instant::now();
        let (workers, loads) = (
            (&room.workers, &*room.ids, None),
            room.loads(&[(0, 0)], start),
        );
        let load_limits = &room.load_limits;
        room.admitted
            .staffed(load_limits, 1, workers, Some(&loads), &room.clock, start);
        let list = load_limits.put_out_list().expect("a right is stated");
        let listed = list
            .list(whole(1), FIRST | DECODES, -50, Carried::default())
            .expect("listed");
        let sent = start + Duration::from_secs(1);
        room.send(&tally, 0, 1 << 31, sent);
        load_limits.sent_listed(&listed, Side::Decode, Some(1 << 31));
        if restated {
            room.admitted.swept(&room.clock, sent);
        }
        load_limits.put_out(whole(1), DECODES, 0)
    };
    assert_eq!(out(false), Some(-50), "before the restate");
    assert_eq!(out(true), Some(-50), "behind it");
}
