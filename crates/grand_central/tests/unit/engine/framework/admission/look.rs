use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::{atomic::Ordering::SeqCst, Arc},
    time::{Duration, Instant},
};

use super::{
    load_limit, room_holding, BandEntries, Hold, LoadLimitRule, Part, Room, Worker, COUNT_ONLY,
    FIRST,
};
use crate::{
    document::spec::{QueueOrder, QueuePreemptible},
    engine::{
        decision::{Pair, Target},
        framework::admission::{
            booked::{Key, DECODES},
            put_out::Carried,
            BandTerms,
        },
    },
    stages::cost_terms::CostTerm,
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::Side,
    },
};

thread_local! {
    static AT_THE_LOOK: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
    static AT_THE_REOPEN: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(crate) fn run_the_look_step() {
    if let Some(mut step) = AT_THE_LOOK.with(RefCell::take) {
        step();
    }
}

pub(crate) fn run_the_reopen_step() {
    if let Some(step) = AT_THE_REOPEN.with(RefCell::take) {
        step();
    }
}

pub(crate) fn at_the_reopen(step: impl FnOnce() + 'static) {
    AT_THE_REOPEN.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

pub(crate) fn at_the_look(step: impl FnOnce() + 'static) {
    let mut step = Some(step);
    AT_THE_LOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            if let Some(step) = step.take() {
                step();
            }
        }));
    });
}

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
            output: 0,
        };
        assert!(room.pick(1, 0, victim), "the victim");
        let listed = admitted.list_placed(
            load_limits,
            (victim, FIRST, -50),
            &target,
            Carried::default(),
        );
        let listed = listed.expect("a band under the right");
        let sent = Part {
            tokens: 4096,
            uncached: 0,
            output: 0,
        };
        let moved = admitted.sent_booked(
            (0, Key::Seed(1)),
            FIRST,
            (room.ids[0], 0),
            (sent, Some(held)),
        );
        assert!(moved, "the part stood on the worker it went to");
        load_limits.sent_listed(&listed, Side::Single, Some((sent.tokens, held)));
        let other = Part {
            tokens: rest,
            uncached: rest,
            output: 0,
        };
        assert!(room.pick(2, 0, other), "the rest");
        assert_eq!(room.first().0, 8192.0, "full");
        let list = load_limits.put_out_list().expect("a right is stated");
        let out = load_limits.put_out(0, None);
        if out.is_some() {
            assert!(listed.sent_none());
            assert!(list.let_go(&listed));
        } else {
            assert!(list.commit(&listed));
        }
        assert_eq!(listed.part(), victim, "a put-back keeps the estimate");
        assert_eq!(
            load_limits.frees(&listed, 0),
            [1, 4096, i64::from(4096 - held)]
        );
        assert_eq!(list.ended(&listed), out.is_some());
        assert_eq!(load_limits.frees(&listed, 0), [0; 3]);
        out
    };
    assert_eq!(
        out(1024, 0, 4096),
        Some(-50),
        "the send's 4,096 bring the worker back"
    );
    assert_eq!(out(4096, 1024, 5120), None, "the send's 3,072 do not");
}

#[test]
fn a_look_inside_a_restate_reads_the_send_it_moves() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 8, sent);
    let victim = Part {
        tokens: 2,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, victim));
    let listed = (victim, FIRST, -50);
    let listed = room
        .admitted
        .list_placed(&room.load_limits, listed, &target, Carried::default());
    assert!(listed.is_some(), "listed");
    let inside = Rc::new(Cell::new(Some(Some(0))));
    let looked = Rc::clone(&inside);
    let look = move || looked.set(Some(room.load_limits.put_out(0, None)));
    AT_THE_LOOK.with(|step| *step.borrow_mut() = Some(Box::new(look)));
    inside.set(None);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(inside.get(), Some(None), "the look inside the restate");
    assert_eq!(room.first().0, 10.0, "the send, restated, and the victim");
    assert_eq!(
        room.load_limits.put_out(0, None),
        None,
        "and behind it: 8 over 5"
    );
}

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
        output: 0,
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
        .list_placed(&room.load_limits, listed, &target, Carried::default());
    assert!(listed.is_some(), "listed");
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first().0, weight * weight, "restated");
    assert_eq!(
        room.load_limits.put_out(0, None),
        Some(-50),
        "its end empties the worker"
    );
}

#[test]
fn the_second_look_reads_the_decodes_credit_after_its_send() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        role: "decode",
        pool: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally))
    };
    let room = room_holding(putting_out(), |_| vec![rule], 1);
    let start = Instant::now();
    let workers = (&room.workers, &*room.ids, None);
    let loads = room.loads(&[(0, 0)], start);
    let limits = &room.load_limits;
    room.admitted
        .staffed(limits, 1, workers, Some(&loads), &room.clock, start);
    let target = Target {
        pair: Some(Pair {
            decode_id: room.ids[0],
            ..Pair::default()
        }),
        ..Target::default()
    };
    let estimate = Part {
        tokens: 6,
        uncached: 0,
        output: 0,
    };
    let listed = room
        .admitted
        .list_placed(
            limits,
            (estimate, DECODES, -50),
            &target,
            Carried::default(),
        )
        .expect("listed");
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 6, sent);
    room.send(&tally, 0, 4, sent);
    // The dispatch has moved the count. Its listing still credits the estimate.
    let (room, victim) = (Arc::clone(limits), Arc::clone(&listed));
    let dispatch = move || room.sent_listed(&victim, Side::Decode, Some((4, 0)));
    AT_THE_LOOK.with(|step| *step.borrow_mut() = Some(Box::new(dispatch)));
    assert_eq!(
        limits.put_out(0, None),
        None,
        "six remain above the reopen mark of five"
    );
    assert_eq!(
        limits.frees(&listed, 1),
        [1, 4, 0],
        "the first look chose it"
    );
}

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
        let loads = room.loads(&[(0, 0)], start);
        let (admitted, load_limits) = (&room.admitted, &room.load_limits);
        let workers = (&room.workers, &*room.ids, None);
        admitted.staffed(load_limits, 1, workers, Some(&loads), &room.clock, start);
        let target = Target {
            pair: Some(Pair {
                decode_id: room.ids[0],
                ..Pair::default()
            }),
            ..Target::default()
        };
        let pair = Part {
            tokens: 1,
            uncached: 0,
            output: 0,
        };
        let listed = admitted.list_placed(
            load_limits,
            (pair, DECODES, -50),
            &target,
            Carried::default(),
        );
        let listed = listed.expect("listed");
        let sent = start + Duration::from_secs(1);
        room.send(&tally, 0, 1 << 31, sent);
        load_limits.sent_listed(&listed, Side::Decode, Some((1 << 31, 0)));
        assert_eq!(load_limits.frees(&listed, 1), [1, (1 << 31) - 1, 0]);
        if restated {
            admitted.swept(&room.clock, sent);
        }
        load_limits.put_out(0, None)
    };
    assert_eq!(out(false), Some(-50), "before the restate");
    assert_eq!(out(true), Some(-50), "behind it");
}

pub(super) fn on_the_look_step(step: impl FnMut() + 'static) {
    AT_THE_LOOK.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

struct Paired {
    room: &'static Room,
    tallies: [Arc<DispatchCredit>; 2],
    sent: Instant,
}

impl Paired {
    fn of(ttl_ms: Option<u32>) -> Self {
        let entries = [(0, 99), (-100, -1)].map(|bands| BandTerms {
            bands,
            queue_order: QueueOrder::BestFit,
            ..BandTerms::default()
        });
        let words = [
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ];
        let hold = Hold {
            entries: BandEntries::of(entries).putting_out(words),
            ..putting_out()
        };
        let settings = [ttl_ms, None].map(|ttl_ms| SentSettings {
            ttl_ms,
            ..SentSettings::default()
        });
        let tallies = settings.map(|settings| Arc::new(DispatchCredit::new(settings)));
        let rule = |pool: usize, role| LoadLimitRule {
            role,
            index: pool,
            pool,
            reopen: 100,
            ..load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tallies[pool]))
        };
        let rules = vec![rule(0, "prefill"), rule(1, "decode")];
        let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| rules, 2)));
        let start = Instant::now();
        let loads = room.loads(&[(0, 0), (1, 0)], start);
        for pool in 0..2 {
            let workers: Arc<[Arc<dyn Worker>]> = Arc::from(&room.workers[pool..=pool]);
            let workers: &'static _ = Box::leak(Box::new(workers));
            let list = (workers, &room.ids[pool..=pool], None);
            let limits = &room.load_limits;
            room.admitted
                .staffed(limits, pool, list, Some(&loads), &room.clock, start);
        }
        let target = Target {
            id: room.ids[0],
            pair: Some(Pair {
                decode_id: room.ids[1],
                ..Pair::default()
            }),
            ..Target::default()
        };
        let pair = Part {
            tokens: 1,
            uncached: 0,
            output: 0,
        };
        let pools = FIRST | DECODES;
        let limits = &room.load_limits;
        assert!(room
            .admitted
            .record(Key::Seed(1), limits, pair, pools, &target));
        let listed =
            room.admitted
                .list_placed(limits, (pair, pools, -50), &target, Carried::default());
        assert!(listed.is_some(), "listed");
        let sent = start + Duration::from_secs(1);
        Self {
            room,
            tallies,
            sent,
        }
    }

    fn send(&self, pool: usize, tokens: u32) {
        self.room.send(&self.tallies[pool], pool, tokens, self.sent);
    }

    fn put_out(&self, tokens: u32, pools: u8) -> Option<i32> {
        let part = Part {
            tokens,
            uncached: 0,
            output: 0,
        };
        self.room.load_limits.put_out(0, Some((part, pools)))
    }
}

#[test]
fn a_count_that_keeps_its_sends_frees_no_room_for_an_arrival_by_an_end() {
    for (ttl_ms, out) in [(None, Some(-50)), (Some(60_000), None)] {
        let paired = Paired::of(ttl_ms);
        paired.send(1, 9);
        paired.send(0, 8);
        // The decode is full and the pair's end reopens it. The prefill holds
        // 9 of 10: the end leaves room for 2 more only where the count lets it go.
        assert_eq!(paired.put_out(2, FIRST), out, "{ttl_ms:?}");
    }
}

#[test]
fn the_second_look_reads_anew_which_pools_take_the_arrival() {
    for (dispatch, out) in [(false, Some(-50)), (true, None)] {
        let paired = Paired::of(None);
        paired.send(0, 9);
        paired.send(1, 6);
        // The prefill is full and the pair's end reopens it. The decode at 7
        // of 10 takes 3 more, and at 9 it does not, even behind the pair's end.
        let (room, tally, sent) = (paired.room, Arc::clone(&paired.tallies[1]), paired.sent);
        if dispatch {
            on_the_look_step(move || room.send(&tally, 1, 2, sent));
        }
        assert_eq!(paired.put_out(3, DECODES), out, "{dispatch}");
        drop(AT_THE_LOOK.with(RefCell::take));
    }
}

#[test]
fn a_worker_whose_restate_is_under_way_takes_no_arrival_for_a_put_out() {
    for under_way in [false, true] {
        let paired = Paired::of(None);
        paired.send(0, 9);
        paired.send(1, 8);
        if under_way {
            let named = (paired.room.ids[1], 0);
            let member = paired
                .room
                .admitted
                .member_of(&paired.room.load_limits, 1, named);
            let load = &member.expect("a load limit counts the decode").load;
            load.restating.fetch_add(1, SeqCst);
            load.on.less(load.sent.take());
        }
        assert_eq!(paired.put_out(3, DECODES), None, "{under_way}");
    }
}

#[test]
fn lost_first_byte_race_returns_none_not_turns_out_despite_unrelated_turn() {
    use crate::engine::framework::admission::put_out::PutOut;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let room = room_holding(putting_out(), |_| vec![rule], 3);
    let start = Instant::now();
    let loads = room.loads(&[(0, 0), (1, 0), (2, 0)], start);
    let (admitted, limits) = (&room.admitted, &room.load_limits);
    let workers = (&room.workers, &*room.ids, None);
    admitted.staffed(limits, 0, workers, Some(&loads), &room.clock, start);

    let one = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let target0 = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let target1 = Target {
        id: room.ids[1],
        ..Target::default()
    };
    assert!(admitted.record(Key::Seed(1), limits, one, FIRST, &target0));
    let v0 = admitted
        .list_placed(limits, (one, FIRST, -50), &target0, Carried::default())
        .expect("v0 listed");
    assert!(admitted.record(Key::Seed(2), limits, one, FIRST, &target1));
    let _v1 = admitted
        .list_placed(limits, (one, FIRST, -50), &target1, Carried::default())
        .expect("v1 listed");
    assert!(limits.book(one, FIRST));

    let list_limits = Arc::clone(limits);
    let race_victim = Arc::clone(&v0);
    let race_victim2 = Arc::clone(&_v1);
    at_the_look(move || {
        let list = list_limits.put_out_list().expect("list");
        let _ = list.first_byte(&race_victim);
        let _ = list.first_byte(&race_victim2);
    });
    let res = limits.put_out_at(0, false, None);
    drop(AT_THE_LOOK.with(RefCell::take));
    assert_eq!(
        res,
        PutOut::None,
        "lost first-byte CAS must return PutOut::None, not PutOut::TurnsOut"
    );
    limits.unbook(FIRST);
}

#[test]
fn lacking_checked_reports_turns_out_and_pd_turn_release_retries() {
    use crate::engine::framework::admission::put_out::PutOut;

    let paired = Paired::of(None);
    let limits = &paired.room.load_limits;
    let one = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let nine = Part {
        tokens: 9,
        uncached: 0,
        output: 0,
    };
    let prefill_target = Target {
        id: paired.room.ids[0],
        ..Target::default()
    };

    assert_eq!(limits.lacking_checked(0), (0, false, false));
    assert!(limits.book(one, FIRST | DECODES));
    assert_eq!(limits.lacking_checked(0), (FIRST | DECODES, false, true));

    assert!(paired
        .room
        .admitted
        .record(Key::Seed(2), limits, nine, FIRST, &prefill_target));
    paired.send(1, 9);

    let admitted_ref = &paired.room.admitted;
    let fill_limits = Arc::clone(limits);
    at_the_look(move || {
        admitted_ref.unbook(Key::Seed(2), FIRST);
        fill_limits.unbook(FIRST | DECODES);
    });
    let first = limits.put_out_at(0, false, None);
    drop(AT_THE_LOOK.with(RefCell::take));
    assert_eq!(
        first,
        PutOut::TurnsOut,
        "turn release during look must still report PutOut::TurnsOut from observed saw_turns"
    );
    assert!(
        !limits.has_turns_out(),
        "turn already released so seek_with retries immediately"
    );
    assert_eq!(
        limits.put_out_at(0, false, None),
        PutOut::Evicted(-50),
        "immediate retry after turn release evicts the victim"
    );

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let open = room_holding(putting_out(), |_| vec![rule], 3);
    let start = Instant::now();
    let loads = open.loads(&[(0, 0), (1, 0), (2, 0)], start);
    let workers = (&open.workers, &*open.ids, None);
    open.admitted.staffed(
        &open.load_limits,
        0,
        workers,
        Some(&loads),
        &open.clock,
        start,
    );
    let t0 = Target {
        id: open.ids[0],
        ..Target::default()
    };
    assert!(open
        .admitted
        .record(Key::Seed(9), &open.load_limits, one, FIRST, &t0));
    let _v = open
        .admitted
        .list_placed(
            &open.load_limits,
            (one, FIRST, -50),
            &t0,
            Carried::default(),
        )
        .expect("listed");
    assert!(open.load_limits.book(one, FIRST));
    assert_eq!(open.load_limits.lacking_checked(0), (0, false, true));
    assert_eq!(
        open.load_limits.put_out_at(0, false, None),
        PutOut::TurnsOut,
        "lacking == 0 while a turn is out must return PutOut::TurnsOut so an Arrived caller does not consume the deferred head"
    );
    open.load_limits.unbook(FIRST);
    assert_eq!(open.load_limits.put_out_at(0, false, None), PutOut::None);
}

#[test]
fn a_concurrent_first_report_filling_a_rule_stops_preemption() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mixed = load_limit(
        &[
            (CostTerm::Load(LoadField::Running), 1.0),
            (CostTerm::SentRequests, 1.0),
        ],
        4.0,
        Some(&tally),
    );
    let local = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(
        putting_out(),
        |_| vec![mixed, local],
        1,
    )));
    let start = Instant::now();
    room.staffed(&LoadSnapshot::default(), start);
    let sent = start + Duration::from_secs(1);
    let victim = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    room.send(&tally, 0, victim.tokens, sent);
    let listed = room
        .admitted
        .list_placed(
            &room.load_limits,
            (victim, FIRST, -50),
            &target,
            Carried::default(),
        )
        .expect("listed");
    let reported_at = sent + Duration::from_secs(1);
    let mut full = one_rank_load_reqs_only(0, 0.0, 0.0);
    full.loads[0].num_running_reqs = 4;
    full.sampled_at = Some(reported_at);
    let snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), full)]);
    let fired = Rc::new(Cell::new(false));
    let mark = Rc::clone(&fired);
    at_the_look(move || {
        at_the_reopen(move || {
            room.admitted.reported(&snapshot, &room.clock, reported_at);
            mark.set(true);
        });
    });
    assert_eq!(
        room.load_limits.put_out(0, None),
        None,
        "a concurrent first report filling the mixed rule must prevent preemption"
    );
    drop(AT_THE_LOOK.with(RefCell::take));
    drop(AT_THE_REOPEN.with(RefCell::take));
    assert!(fired.get(), "the concurrent report must run inside reopens");
    assert!(
        room.load_limits
            .put_out_list()
            .expect("list")
            .commit(&listed),
        "the victim stayed listed"
    );
}
