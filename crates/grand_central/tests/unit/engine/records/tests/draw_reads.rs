//! What a draw of two reads of a list's reports: the two it draws.

use super::*;

/// No draw of two reads every report of its list: a decision on a
/// request's path reads its two workers' reports by key.
#[test]
#[ignore = "finding: the draw that pays a list's last look-up converts every report of the list"]
fn a_draw_of_two_reads_no_report_but_the_two_it_draws() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| at * 10).collect();
    let (loads, _) = reports(&queued, Duration::from_millis(5));
    for seed in 1..=200 {
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let mut facts = RequestFacts { seed, ..single() };
        let cx = Constraints::default();
        let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
        assert_eq!(pool.conversions(), 0, "draw {seed} read all 64 reports");
    }
}
