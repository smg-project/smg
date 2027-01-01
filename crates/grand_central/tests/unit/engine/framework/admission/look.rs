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
        assert_eq!(room.first().0, f64::from(4096 - held + rest), "full");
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
        "the send's 4,096 bring the worker below ceiling"
    );
    assert_eq!(out(4096, 1024, 8192), None, "the send's 3,072 do not");
}

#[test]
fn a_look_inside_a_restate_reads_the_send_it_moves() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 10, sent);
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
    assert_eq!(room.first().0, 12.0, "the send, restated, and the victim");
    assert_eq!(
        room.load_limits.put_out(0, None),
        None,
        "and behind it: 10 reaches ceiling 10"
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
        tokens: 1 << 29,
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
    assert_eq!(room.first().0, weight * f64::from(large.tokens), "restated");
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
    room.send(&tally, 0, 5, sent);
    // The dispatch has moved the count. Its listing still credits the estimate.
    let (room, victim) = (Arc::clone(limits), Arc::clone(&listed));
    let dispatch = move || room.sent_listed(&victim, Side::Decode, Some((1, 0)));
    AT_THE_LOOK.with(|step| *step.borrow_mut() = Some(Box::new(dispatch)));
    assert_eq!(
        limits.put_out(0, None),
        None,
        "ten remain at the ceiling of ten"
    );
    assert_eq!(
        limits.frees(&listed, 1),
        [1, 1, 0],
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
        room.send(&tally, 0, 1 << 30, sent);
        load_limits.sent_listed(&listed, Side::Decode, Some((1 << 30, 0)));
        assert_eq!(load_limits.frees(&listed, 1), [1, (1 << 30) - 1, 0]);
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
    full.loads[0].num_running_reqs = 5;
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

#[test]
fn a_concurrent_report_during_final_probe_raising_load_past_ceiling_stops_preemption() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(
        &[
            (CostTerm::Load(LoadField::Running), 1.0),
            (CostTerm::SentRequests, 1.0),
        ],
        4.0,
        Some(&tally),
    );
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    let mut initial = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial.loads[0].num_running_reqs = 3;
    initial.sampled_at = Some(start);
    let initial_snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), initial)]);
    room.staffed(&initial_snapshot, start);
    let victim = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, victim), "victim booking fills ceiling 4");
    assert!(
        !room.load_limits.open_at(0),
        "closed at running 3 + booking 1 == ceiling 4"
    );
    let listed = room
        .admitted
        .list_placed(
            &room.load_limits,
            (victim, FIRST, -50),
            &target,
            Carried::default(),
        )
        .expect("listed");
    let reported_at = start + Duration::from_secs(1);
    let mut raised = one_rank_load_reqs_only(0, 0.0, 0.0);
    raised.loads[0].num_running_reqs = 5;
    raised.sampled_at = Some(reported_at);
    let snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), raised)]);
    let fired = Rc::new(Cell::new(false));
    let mark = Rc::clone(&fired);
    at_the_look(move || {
        at_the_reopen(move || {
            at_the_reopen(move || {
                room.admitted.reported(&snapshot, &room.clock, reported_at);
                mark.set(true);
            });
        });
    });
    assert_eq!(
        room.load_limits.put_out(0, None),
        None,
        "a concurrent report raising running load from 3 to 5 during final probe must stop preemption"
    );
    drop(AT_THE_LOOK.with(RefCell::take));
    drop(AT_THE_REOPEN.with(RefCell::take));
    assert!(
        fired.get(),
        "the concurrent report must run inside the final holds probe"
    );
    assert!(
        room.load_limits
            .put_out_list()
            .expect("list")
            .commit(&listed),
        "the victim stayed listed"
    );
}

#[test]
fn a_concurrent_falling_report_during_final_probe_reopens_without_evicting() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    use crate::{engine::framework::admission::put_out::PutOut, stages::cost_terms::LoadField};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(
        &[
            (CostTerm::Load(LoadField::Running), 1.0),
            (CostTerm::SentRequests, 1.0),
        ],
        4.0,
        Some(&tally),
    );
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    let mut initial = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial.loads[0].num_running_reqs = 3;
    initial.sampled_at = Some(start);
    let initial_snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), initial)]);
    room.staffed(&initial_snapshot, start);
    let victim = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, victim), "victim booking fills ceiling 4");
    assert!(
        !room.load_limits.open_at(0),
        "closed at running 3 + booking 1 == ceiling 4"
    );
    let listed = room
        .admitted
        .list_placed(
            &room.load_limits,
            (victim, FIRST, -50),
            &target,
            Carried::default(),
        )
        .expect("listed");
    let reported_at = start + Duration::from_secs(1);
    let mut fallen = one_rank_load_reqs_only(0, 0.0, 0.0);
    fallen.loads[0].num_running_reqs = 2;
    fallen.sampled_at = Some(reported_at);
    let snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), fallen)]);
    let fired = Rc::new(Cell::new(false));
    let mark = Rc::clone(&fired);
    at_the_look(move || {
        at_the_reopen(move || {
            at_the_reopen(move || {
                room.admitted.reported(&snapshot, &room.clock, reported_at);
                mark.set(true);
            });
        });
    });
    let outcome = room.load_limits.put_out_checked((0, false), None, true);
    drop(AT_THE_LOOK.with(RefCell::take));
    drop(AT_THE_REOPEN.with(RefCell::take));
    assert!(
        fired.get(),
        "the concurrent report must run inside the final holds probe"
    );
    assert_eq!(
        outcome,
        PutOut::Reopened(None),
        "a falling report from 3 to 2 (3/4, above 50% mark) during final probe must reopen without evicting"
    );
    assert!(
        room.load_limits.open_at(0),
        "worker must reopen at running 2 + booking 1 == 3/4"
    );
    assert!(
        room.load_limits
            .put_out_list()
            .expect("list")
            .commit(&listed),
        "the victim stayed listed"
    );
}

#[test]
fn a_concurrent_unchanged_report_during_final_probe_still_evicts() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    use crate::{engine::framework::admission::put_out::PutOut, stages::cost_terms::LoadField};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(
        &[
            (CostTerm::Load(LoadField::Running), 1.0),
            (CostTerm::SentRequests, 1.0),
        ],
        4.0,
        Some(&tally),
    );
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    let mut initial = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial.loads[0].num_running_reqs = 3;
    initial.sampled_at = Some(start);
    let initial_snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), initial)]);
    room.staffed(&initial_snapshot, start);
    let victim = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, victim), "victim booking fills ceiling 4");
    let listed = room
        .admitted
        .list_placed(
            &room.load_limits,
            (victim, FIRST, -50),
            &target,
            Carried::default(),
        )
        .expect("listed");
    let reported_at = start + Duration::from_secs(1);
    let mut same = one_rank_load_reqs_only(0, 0.0, 0.0);
    same.loads[0].num_running_reqs = 3;
    same.sampled_at = Some(reported_at);
    let snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), same)]);
    let fired = Rc::new(Cell::new(false));
    let mark = Rc::clone(&fired);
    at_the_look(move || {
        at_the_reopen(move || {
            at_the_reopen(move || {
                room.admitted.reported(&snapshot, &room.clock, reported_at);
                mark.set(true);
            });
        });
    });
    let outcome = room.load_limits.put_out_checked((0, false), None, true);
    drop(AT_THE_LOOK.with(RefCell::take));
    drop(AT_THE_REOPEN.with(RefCell::take));
    assert!(
        fired.get(),
        "the concurrent report must run inside the final holds probe"
    );
    assert_eq!(
        outcome,
        PutOut::Evicted(-50),
        "an unchanged report keeping load at 4/4 during final probe must still evict"
    );
    assert!(
        !room
            .load_limits
            .put_out_list()
            .expect("list")
            .commit(&listed),
        "the victim was evicted"
    );
}

#[test]
fn an_in_progress_restate_during_final_probe_defers_seek_instead_of_stranding() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    use crate::{engine::framework::admission::put_out::PutOut, stages::cost_terms::LoadField};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(
        &[
            (CostTerm::Load(LoadField::Running), 1.0),
            (CostTerm::SentRequests, 1.0),
        ],
        4.0,
        Some(&tally),
    );
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    let mut initial = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial.loads[0].num_running_reqs = 3;
    initial.sampled_at = Some(start);
    let initial_snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), initial)]);
    room.staffed(&initial_snapshot, start);
    let victim = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, victim), "victim booking fills ceiling 4");
    let listed = room
        .admitted
        .list_placed(
            &room.load_limits,
            (victim, FIRST, -50),
            &target,
            Carried::default(),
        )
        .expect("listed");
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    let member_cb = Arc::clone(&member);
    let fired = Rc::new(Cell::new(false));
    let mark = Rc::clone(&fired);
    at_the_look(move || {
        at_the_reopen(move || {
            at_the_reopen(move || {
                member_cb.load.restating.fetch_add(1, SeqCst);
                mark.set(true);
            });
        });
    });
    let outcome = room.load_limits.put_out_checked((0, false), None, true);
    member.load.restating.fetch_add(1, SeqCst);
    drop(AT_THE_LOOK.with(RefCell::take));
    drop(AT_THE_REOPEN.with(RefCell::take));
    assert!(
        fired.get(),
        "the odd restate turn must start inside the final holds probe"
    );
    assert_eq!(
        outcome,
        PutOut::OffPath,
        "an in-progress restate (odd turn) during final probe must defer seek off-path instead of returning PutOut::None"
    );
    assert!(
        room.load_limits
            .put_out_list()
            .expect("list")
            .commit(&listed),
        "the victim stayed listed while restate was under way"
    );
}

#[test]
fn a_concurrent_falling_report_during_committing_probe_reopens_without_evicting() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    use crate::{engine::framework::admission::put_out::PutOut, stages::cost_terms::LoadField};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(
        &[
            (CostTerm::Load(LoadField::Running), 1.0),
            (CostTerm::SentRequests, 1.0),
        ],
        4.0,
        Some(&tally),
    );
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    let mut initial = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial.loads[0].num_running_reqs = 3;
    initial.sampled_at = Some(start);
    let initial_snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), initial)]);
    room.staffed(&initial_snapshot, start);
    let victim = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, victim), "victim booking fills ceiling 4");
    assert!(
        !room.load_limits.open_at(0),
        "closed at running 3 + booking 1 == ceiling 4"
    );
    let listed = room
        .admitted
        .list_placed(
            &room.load_limits,
            (victim, FIRST, -50),
            &target,
            Carried::default(),
        )
        .expect("listed");
    let reported_at = start + Duration::from_secs(1);
    let mut fallen = one_rank_load_reqs_only(0, 0.0, 0.0);
    fallen.loads[0].num_running_reqs = 2;
    fallen.sampled_at = Some(reported_at);
    let snapshot =
        LoadSnapshot::from_loads_for_test(vec![(room.workers[0].url().to_owned(), fallen)]);
    let fired = Rc::new(Cell::new(false));
    let mark = Rc::clone(&fired);
    at_the_look(move || {
        at_the_reopen(move || {
            room.admitted.reported(&snapshot, &room.clock, reported_at);
            mark.set(true);
        });
    });
    let outcome = room.load_limits.put_out_checked((0, false), None, true);
    drop(AT_THE_LOOK.with(RefCell::take));
    drop(AT_THE_REOPEN.with(RefCell::take));
    assert!(
        fired.get(),
        "the concurrent report must run inside the committing holds probe"
    );
    assert_eq!(
        outcome,
        PutOut::Reopened(None),
        "a falling report from 3 to 2 (3/4, above 50% mark) during committing probe must reopen without evicting"
    );
    assert!(
        room.load_limits.open_at(0),
        "worker must reopen at running 2 + booking 1 == 3/4"
    );
    assert!(
        room.load_limits
            .put_out_list()
            .expect("list")
            .commit(&listed),
        "the victim stayed listed"
    );
}

#[test]
fn a_generation_retry_recomputes_untaken_when_decode_fills_past_arrival() {
    let paired = Paired::of(None);
    paired.send(0, 9);
    paired.send(1, 6);
    let (room, decode_tally, sent) = (paired.room, Arc::clone(&paired.tallies[1]), paired.sent);
    let fired = Rc::new(Cell::new(false));
    let mark = Rc::clone(&fired);
    at_the_look(move || {
        at_the_reopen(move || {
            at_the_reopen(move || {
                room.send(&decode_tally, 1, 2, sent);
                room.admitted
                    .swept(&room.clock, sent + Duration::from_secs(1));
                mark.set(true);
            });
        });
    });
    let outcome = paired.put_out(3, DECODES);
    drop(AT_THE_LOOK.with(RefCell::take));
    drop(AT_THE_REOPEN.with(RefCell::take));
    assert!(
        fired.get(),
        "concurrent decode fill and prefill restate must run during final probe"
    );
    assert_eq!(
        outcome, None,
        "generation retry must recompute untaken() and block eviction once decode rises from 7/10 to 9/10"
    );
}

#[test]
fn hysteresis_reopen_survives_overlapping_restate_without_evicting() {
    use std::{sync::Barrier, thread};

    use crate::{engine::framework::admission::put_out::PutOut, stages::cost_terms::LoadField};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[
                (CostTerm::Load(LoadField::Queued), 1.0),
                (CostTerm::SentRequests, 1.0),
            ],
            60.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(putting_out(), |_| vec![rule], 1)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 59)], start), start);
    assert!(room.load_limits.open_at(0), "initially open at 59/60");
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
    let t1 = sent + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 60)], t1), &room.clock, t1);
    assert!(!room.load_limits.open_at(0), "closed at 60/60");
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 59)], t2), &room.clock, t2);
    assert!(
        !room.load_limits.open_at(0),
        "stays closed in hysteresis band at 59/60 (> 54)"
    );

    let start_restate = Arc::new(Barrier::new(2));
    let restate_begun = Arc::new(Barrier::new(2));
    let rejudge_deferred = Arc::new(Barrier::new(2));

    let b_start = Arc::clone(&start_restate);
    let b_begun = Arc::clone(&restate_begun);
    let b_deferred = Arc::clone(&rejudge_deferred);
    let t3 = t2 + Duration::from_secs(1);
    let report_59 = room.loads(&[(0, 59)], t3);
    let restate_thread = thread::spawn(move || {
        at_the_look(move || {
            b_begun.wait();
            b_deferred.wait();
        });
        b_start.wait();
        room.admitted.reported(&report_59, &room.clock, t3)
    });

    let a_start = Arc::clone(&start_restate);
    let a_begun = Arc::clone(&restate_begun);
    super::at_the_room_step(move || {
        a_start.wait();
        a_begun.wait();
    });

    let outcome = room.load_limits.put_out_checked((0, false), None, true);
    rejudge_deferred.wait();
    let _ = restate_thread
        .join()
        .expect("overlapping restate thread must complete");

    assert_eq!(
        outcome,
        PutOut::None,
        "deferred rejudge returns PutOut::None without evicting"
    );
    assert!(
        room.load_limits.open_at(0),
        "overlapping Held::restate must observe armed preempt_reopen and reopen 59/60"
    );
    assert!(
        room.load_limits
            .put_out_list()
            .expect("list")
            .commit(&listed),
        "victim must stay listed (not evicted) when hysteresis reopen overlaps Held::restate"
    );

    // After reopening and clearing preempt_reopen, non-preempted drops honor reopen_at_percent: 90.
    let t4 = t3 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 60)], t4), &room.clock, t4);
    assert!(!room.load_limits.open_at(0), "closed back at 60/60");
    let t5 = t4 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 59)], t5), &room.clock, t5);
    assert!(
        !room.load_limits.open_at(0),
        "non-preempted drop to 59/60 must stay closed under reopen_at_percent: 90"
    );
    let t6 = t5 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 54)], t6), &room.clock, t6);
    assert!(
        room.load_limits.open_at(0),
        "drop to 54/60 reopens normally under reopen_at_percent: 90"
    );
}
