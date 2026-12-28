//! The room's count of members that a report-only rule refuses, beside a recount by verdict.

use std::sync::atomic::{AtomicU8, Ordering::SeqCst};

use smg_worker::test_support::{panicking_reads, PANIC_ROUTING_STATE};

use super::*;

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

    fn at(&self, second: u64) -> Instant {
        self.start + Duration::from_secs(second)
    }

    fn joins(&self, list: &List, ids: &[WorkerId], second: u64) {
        let (admitted, clock) = (&self.room.admitted, &self.room.clock);
        let of = &self.room.load_limits;
        admitted.staffed(of, 0, (list, ids, None), None, clock, self.at(second));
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
    let (all, ids) = (Arc::clone(&bed.room.workers), bed.room.ids.clone());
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
fn a_member_that_returns_or_is_replaced_is_counted_by_its_own_reports() {
    let bed = Bed::new();
    let (all, ids) = (Arc::clone(&bed.room.workers), bed.room.ids.clone());
    let (of, clock) = (&bed.room.load_limits, &bed.room.clock);
    let publish = |live: &Arc<()>, second| {
        let list = (&all, Some(live), &*ids, None, 0);
        let admitted = &bed.room.admitted;
        admitted.staffed_published(of, 0, list, None, clock, bed.at(second));
    };
    let first = Arc::new(());
    publish(&first, 0);
    bed.report([9, 9, 1, 1], 1);
    assert_eq!(bed.told(), (2, 2));
    drop(first);
    bed.sweep(2);
    assert_eq!(bed.told(), (0, 0), "each member is parked");
    let again = Arc::new(());
    publish(&again, 3);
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
    let mask = Arc::new(AtomicU8::new(0));
    let mut bed = Bed::new();
    let mut workers = bed.room.workers.to_vec();
    workers[0] = panicking_reads(Arc::clone(&workers[0]), Arc::clone(&mask));
    bed.room.workers = workers.into();
    let (all, ids) = (Arc::clone(&bed.room.workers), bed.room.ids.clone());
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

/// The pass refuses such a worker, for a word that no judgment has written yet. No report says that
/// it is over a limit, so a draw may take it.
#[test]
fn a_member_whose_first_judgment_panics_is_not_counted() {
    let mask = Arc::new(AtomicU8::new(PANIC_ROUTING_STATE));
    let bed = Bed::new();
    let mut workers = bed.room.workers.to_vec();
    workers[0] = panicking_reads(Arc::clone(&workers[0]), Arc::clone(&mask));
    let list: List = workers.into();
    bed.joins(&list, &bed.room.ids, 0);
    let limits = &bed.room.load_limits;
    assert_eq!(limits.refused.load(SeqCst), 0);
    assert!(bed.room.overloaded(0), "the verdict of the pass");
    mask.store(0, SeqCst);
    bed.sweep(1);
    assert_eq!(bed.told(), (0, 0));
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
