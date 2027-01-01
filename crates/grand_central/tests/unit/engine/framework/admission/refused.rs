//! The room's counts of members that a verdict refuses and of members that are usable for a turn,
//! each beside a recount.

use std::{
    cell::Cell,
    rc::Rc,
    sync::atomic::{AtomicU8, Ordering::SeqCst},
};

use smg_worker::test_support::{panicking_reads, PANIC_METADATA, PANIC_ROUTING_STATE};

use super::{
    super::{has_room, RequestTerms, RETIRED},
    *,
};

type List = Arc<[Arc<dyn Worker>]>;

struct Bed {
    room: Room,
    start: Instant,
}

impl Bed {
    /// Four workers under a limit of five waiting requests.
    fn new() -> Self {
        let room = room(vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)], 4);
        let start = Instant::now();
        Self { room, start }
    }

    /// Four workers under a limit of two sends, beside the one of [`Self::new`] on a request's size.
    fn sized() -> Self {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        Self::beside(load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            2.0,
            Some(&tally),
        ))
    }

    fn beside(sends: LoadLimitRule) -> Self {
        let request = LoadLimitRule {
            index: 1,
            request_terms: RequestTerms {
                prompt: 1.0,
                output: 0.0,
            },
            ..load_limit(&[(QUEUED, 1.0)], 5.0, None)
        };
        let start = Instant::now();
        let room = room(vec![sends, request], 4);
        Self { room, start }
    }

    /// [`Self::new`], with a first worker whose readiness read panics while the mask is up.
    fn panicking() -> (Self, Arc<AtomicU8>) {
        Self::new().masked()
    }

    fn masked(mut self) -> (Self, Arc<AtomicU8>) {
        let mask = Arc::new(AtomicU8::new(0));
        let mut workers = self.room.workers.to_vec();
        workers[0] = panicking_reads(Arc::clone(&workers[0]), Arc::clone(&mask));
        self.room.workers = workers.into();
        (self, mask)
    }

    fn listed(&self) -> (List, Vec<WorkerId>) {
        (Arc::clone(&self.room.workers), self.room.ids.clone())
    }

    fn at(&self, second: u64) -> Instant {
        self.start + Duration::from_secs(second)
    }

    fn joins(&self, list: &List, ids: &[WorkerId], second: u64) {
        let (admitted, clock) = (&self.room.admitted, &self.room.clock);
        let of = &self.room.load_limits;
        admitted.staffed(of, 0, (list, ids, None), None, clock, self.at(second));
    }

    fn published(&self, list: &List, live: &Arc<()>, second: u64) {
        let (admitted, clock) = (&self.room.admitted, &self.room.clock);
        let (of, ids) = (&self.room.load_limits, &*self.room.ids);
        let list = (list, Some(live), ids, None, 0);
        admitted.staffed_published(of, 0, list, None, clock, self.at(second));
    }

    fn report(&self, queued: [i32; 4], second: u64) {
        let queued: Vec<_> = queued.into_iter().enumerate().collect();
        let at = self.at(second);
        let loads = self.room.loads(&queued, at);
        self.room.admitted.reported(&loads, &self.room.clock, at);
    }

    fn sweep(&self, second: u64) {
        drop(self.room.admitted.swept(&self.room.clock, self.at(second)));
    }

    fn usable(&self) -> (i32, usize) {
        let Room {
            admitted,
            load_limits: limits,
            ids,
            ..
        } = &self.room;
        let usable = |id: &&WorkerId| {
            let member = admitted.member_of(limits, 0, (**id, 0));
            member.is_some_and(|member| {
                let over = member.load.over.load(SeqCst);
                over & RETIRED == 0 && has_room(limits.usable_word(over), 0)
            })
        };
        let recount = ids.iter().filter(usable).count();
        (limits.pools[0].usable[0].load(SeqCst), recount)
    }

    fn told(&self) -> (i32, usize) {
        told(&self.room.admitted, &self.room.load_limits, &self.room.ids)
    }
}

fn told(admitted: &Admitted, limits: &Arc<LoadLimits>, ids: &[WorkerId]) -> (i32, usize) {
    let verdicts = admitted.verdicts(limits, None);
    let refused = |id: &&WorkerId| verdicts.overloaded(Role::Single, (**id, 0)) == Some(true);
    let recount = ids.iter().filter(refused).count();
    assert_eq!(limits.refuses_one(), recount != 0, "the draw's one read");
    (limits.refused.load(SeqCst), recount)
}

#[test]
fn the_count_of_refused_members_is_a_recount_by_verdict_behind_each_change() {
    let bed = Bed::new();
    let (all, ids) = bed.listed();
    bed.joins(&all, &ids, 0);
    assert_eq!(bed.told(), (0, 0), "no report");
    bed.report([9, 1, 9, 1], 1);
    assert_eq!(bed.told(), (2, 2), "two are at their limit");
    bed.report([9, 1, 9, 1], 2);
    assert_eq!(bed.told(), (2, 2), "a repeat moves nothing");
    bed.report([9, 1, 3, 1], 3);
    assert_eq!(bed.told(), (2, 2), "one is over its reopen mark");
    bed.report([9, 1, 1, 1], 4);
    assert_eq!(bed.told(), (1, 1), "and under it");
    all[0].set_status(WorkerStatus::NotReady);
    bed.sweep(5);
    assert_eq!(bed.told(), (1, 1), "readiness is no load limit's");
    all[0].set_status(WorkerStatus::Ready);
    bed.sweep(6);
    assert_eq!(bed.told(), (1, 1));

    let left: List = all[1..].into();
    bed.joins(&left, &ids[1..], 7);
    let Bed { mut room, start } = bed;
    room.workers = Arc::clone(&left);
    drop(all);
    let bed = Bed { room, start };
    bed.sweep(8);
    assert_eq!(bed.told(), (0, 0), "the refused worker left");
    assert_eq!(bed.room.load_limits.members[0].load(SeqCst), 2, "staffed");
}

#[test]
fn the_count_of_usable_members_is_a_recount_behind_each_change() {
    let bed = Bed::sized();
    let (all, ids) = bed.listed();
    bed.joins(&all, &ids, 0);
    assert_eq!(bed.usable(), (4, 4), "no report refuses none");
    bed.report([9, 1, 9, 1], 1);
    assert_eq!(bed.usable(), (2, 2), "the request limit refuses two");
    bed.report([9, 1, 1, 1], 2);
    assert_eq!(bed.usable(), (3, 3), "one is under its reopen mark");
    for seed in [1, 2] {
        assert!(bed.room.pick(seed, 1, Part::default()));
    }
    assert_eq!(bed.usable(), (2, 2), "one is full of sends");
    bed.room.admitted.unbook(Key::Seed(2), FIRST);
    assert_eq!(bed.usable(), (3, 3));
    all[3].set_status(WorkerStatus::NotReady);
    bed.sweep(3);
    assert_eq!(bed.usable(), (2, 2));
    all[3].set_status(WorkerStatus::Ready);
    bed.sweep(4);
    assert_eq!(bed.usable(), (3, 3));

    // The refused worker leaves, then a usable one.
    let Bed { mut room, start } = bed;
    let mut held = all;
    for (second, usable) in [(5, (3, 3)), (7, (2, 2))] {
        let left: List = held[1..].into();
        let at = start + Duration::from_secs(second);
        let first = ids.len() - left.len();
        let list = (&left, &ids[first..], None);
        (room.admitted).staffed(&room.load_limits, 0, list, None, &room.clock, at);
        room.workers = Arc::clone(&left);
        held = left;
        let bed = Bed { room, start };
        bed.sweep(second + 1);
        assert_eq!(bed.usable(), usable);
        room = bed.room;
    }
}

#[test]
fn a_member_whose_window_read_panics_leaves_the_usable_ones_and_returns_once() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let (bed, mask) = Bed::beside(LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    })
    .masked();
    let (all, ids) = bed.listed();
    bed.joins(&all, &ids, 0);
    assert_eq!(bed.usable(), (4, 4));
    let steps = [
        (PANIC_METADATA, WorkerStatus::NotReady),
        (PANIC_METADATA, WorkerStatus::Ready),
        (0, WorkerStatus::Ready),
    ];
    let mut seen = Vec::new();
    for (second, (panics, status)) in (1..).zip(steps.into_iter().cycle().take(6)) {
        mask.store(panics, SeqCst);
        all[0].set_status(status);
        bed.sweep(second);
        seen.push(bed.usable());
    }
    let each = [(3, 3), (3, 3), (4, 4)];
    assert_eq!(seen, [each, each].concat(), "the count, beside a recount");
}

#[test]
fn a_member_that_returns_or_is_replaced_is_counted_by_its_own_reports() {
    let bed = Bed::new();
    let (all, ids) = bed.listed();
    let first = Arc::new(());
    bed.published(&all, &first, 0);
    bed.report([9, 9, 1, 1], 1);
    assert_eq!(bed.told(), (2, 2));
    drop(first);
    bed.sweep(2);
    assert_eq!(bed.told(), (0, 0), "each member is parked");
    let again = Arc::new(());
    bed.published(&all, &again, 3);
    assert_eq!(
        bed.told(),
        (2, 2),
        "and read again by the report that stands"
    );

    let mut others = all.to_vec();
    others[0] = ready_worker(all[0].url(), MODEL);
    let others: List = others.into();
    bed.joins(&others, &ids, 4);
    assert_eq!(bed.told(), (2, 2), "a new registration at the address");
    bed.report([1, 9, 1, 1], 5);
    assert_eq!(bed.told(), (1, 1));
}

#[test]
fn a_member_whose_judgment_panics_keeps_its_place_in_the_count() {
    let (bed, mask) = Bed::panicking();
    let (all, ids) = bed.listed();
    bed.joins(&all, &ids, 0);
    bed.report([1, 9, 1, 1], 1);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    bed.report([9, 9, 1, 1], 2);
    assert_eq!(bed.told(), (1, 1), "its last judgment stands");
    mask.store(0, SeqCst);
    bed.sweep(3);
    assert_eq!(bed.told(), (2, 2), "judged at the next sweep");
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    bed.report([1, 1, 1, 1], 4);
    assert_eq!(bed.told(), (1, 1), "refused until it is judged again");
    mask.store(0, SeqCst);
    bed.sweep(5);
    assert_eq!(bed.told(), (0, 0));
}

#[test]
fn a_member_that_joins_is_refused_until_its_first_judgment() {
    let (bed, mask) = Bed::panicking();
    let (all, ids) = bed.listed();
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    bed.joins(&all, &ids, 0);
    assert_eq!(bed.told(), (1, 1), "its first judgment panicked");
    bed.sweep(1);
    assert_eq!(bed.told(), (1, 1), "and its second");
    mask.store(0, SeqCst);
    bed.sweep(2);
    assert_eq!(bed.told(), (0, 0));

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let second: List = all.to_vec().into();
    bed.joins(&second, &ids, 3);
    assert_eq!(
        bed.told(),
        (0, 0),
        "a second list of its worker begins none"
    );
}

#[test]
fn a_registration_in_anothers_place_is_refused_until_its_first_judgment() {
    let (bed, mask) = Bed::panicking();
    let (all, ids) = bed.listed();
    let mut others = all.to_vec();
    others[0] = ready_worker(all[0].url(), MODEL);
    let others: List = others.into();
    bed.joins(&others, &ids, 0);
    assert_eq!(bed.told(), (0, 0));
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    bed.joins(&all, &ids, 1);
    assert_eq!(bed.told(), (1, 1), "by the first ask of a second live list");
    mask.store(0, SeqCst);
    bed.sweep(2);
    assert_eq!(bed.told(), (0, 0));

    bed.joins(&others, &ids, 3);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    drop(others);
    bed.sweep(4);
    assert_eq!(bed.told(), (1, 1), "by the sweep behind the other's list");
    mask.store(0, SeqCst);
    bed.sweep(5);
    assert_eq!(bed.told(), (0, 0));
}

/// A booking can hold a member whose list is gone. The list's next ask takes that member back.
#[test]
fn a_parked_member_that_returns_is_refused_until_its_first_judgment() {
    let (bed, mask) = Bed::panicking();
    let (all, ids) = bed.listed();
    let publish = |second| {
        let live = Arc::new(());
        bed.published(&all, &live, second);
        live
    };
    let member = || {
        let member = bed
            .room
            .admitted
            .member_of(&bed.room.load_limits, 0, (ids[0], 0));
        member.expect("a load limit counts the worker")
    };
    let live = publish(0);
    let booked = member();
    drop(live);
    bed.sweep(1);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let live = publish(2);
    assert!(
        Arc::ptr_eq(&member(), &booked),
        "the member that was parked"
    );
    assert_eq!(bed.told(), (1, 1), "back, and its judgment panicked");
    drop(live);
    bed.sweep(3);
    assert_eq!(bed.told(), (0, 0), "it left with no judgment");
    mask.store(0, SeqCst);
    let _live = publish(4);
    assert!(Arc::ptr_eq(&member(), &booked));
    assert_eq!(bed.told(), (0, 0));
}

#[test]
fn a_member_is_refused_inside_the_pass_that_enters_it() {
    let bed = Rc::new(Bed::new());
    let (all, ids) = bed.listed();
    let mut others = all.to_vec();
    others[2] = ready_worker(all[2].url(), MODEL);
    let others: List = others.into();
    for (list, second, entered) in [(&all, 0, (4, 4)), (&others, 1, (1, 1))] {
        let seen = Rc::new(Cell::new(None));
        let (inside, told) = (Rc::clone(&bed), Rc::clone(&seen));
        look::on_the_look_step(move || told.set(Some(inside.told())));
        bed.joins(list, &ids, second);
        assert_eq!(seen.get(), Some(entered), "not judged yet");
        assert_eq!(bed.told(), (0, 0), "and judged behind it");
    }
}

#[test]
fn a_member_whose_value_expires_is_counted_until_reports_are_switched_off() {
    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("the admission");
    let workers = list(0, 2);
    let ids: Vec<_> = workers.iter().map(|worker| worker_id(&**worker)).collect();
    let (clock, start) = (DecisionClock::new(), Instant::now());
    let reports = workers.iter().map(|worker| {
        let mut report = one_rank_load_reqs_only(1, 0.0, 0.0);
        report.sampled_at = Some(start);
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 1.0,
            age_ms: None,
        }];
        (worker.url().to_owned(), report)
    });
    let loads = LoadSnapshot::from_loads_for_test(reports.collect());
    let listed = (&workers, &*ids, None);
    admitted.staffed(&limits, 0, listed, Some(&loads), &clock, start);
    assert_eq!(told(&admitted, &limits, &ids), (0, 0));
    let late = start + MAX_AGE + Duration::from_secs(1);
    let _refreshed = admitted.refresh(&clock, late);
    assert_eq!(
        told(&admitted, &limits, &ids),
        (2, 2),
        "a value too old counts no worker"
    );
    admitted.hear_no_report();
    let _refreshed = admitted.refresh(&clock, late);
    assert_eq!(told(&admitted, &limits, &ids), (0, 0));
}

#[test]
fn turn_stands_counts_usable_workers_for_sized_turns_and_honors_bypasses() {
    let bed = Bed::sized();
    let (all, ids) = bed.listed();
    bed.joins(&all, &ids, 0);
    bed.report([9, 1, 9, 9], 1);
    assert_eq!(bed.usable(), (1, 1));
    let limits = &bed.room.load_limits;
    assert!(limits.book(Part::default(), FIRST));
    assert!(limits.book(Part::default(), FIRST));

    assert!(
        !limits.turn_stands(Part::default(), FIRST, 0, true),
        "sized turn needs usable (1) > others (1)"
    );
    assert!(
        limits.turn_stands(Part::default(), FIRST, 0, false),
        "non-sized or aged turn checks free (4) > others (1) only"
    );
    assert!(
        limits.turn_stands(Part::default(), DECODES, 0, true),
        "unbooked pool skips usable check while free (4) > turns_out (2)"
    );

    limits.unbook(FIRST);
    assert!(
        limits.turn_stands(Part::default(), FIRST, 0, true),
        "sized turn stands once usable (1) > others (0)"
    );

    assert!(limits.book(Part::default(), FIRST));
    assert!(!limits.turn_stands(Part::default(), FIRST, 0, true));
    bed.room.admitted.hear_no_report();
    assert!(
        limits.turn_stands(Part::default(), FIRST, 0, true),
        "hears_no_report bypasses usable check"
    );
    limits.unbook(FIRST);
    limits.unbook(FIRST);
}
