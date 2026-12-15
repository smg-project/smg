//! A stage panic during issue counts as one unheard notification. The guard keeps the issued
//! sides for dispatch and completion. The classic gateway picks both sides together, asks
//! each policy for one pick and sends those policies no issue notifications.

use super::*;

/// The decode profile records events before the prefill picker can panic on the selected issue.
fn stopping(prefill: bool) -> (AppliedSpec, Arc<Mutex<Vec<Word>>>) {
    let stage: OwnPicker = if prefill {
        ("stops-at", || Box::new(StopsAt(Side::Prefill)))
    } else {
        ("stops-at", || Box::new(StopsAt(Side::Decode)))
    };
    hearing_with(Some(stage))
}

#[test]
fn a_stage_that_panics_at_a_decode_calls_issue_costs_the_call_nothing() {
    let host = Host::under(stopping(false), 1, 2);
    let classes = every(1, 2);
    let (asks, now) = (host.asks(&classes, true), Instant::now());
    let mut guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now)
        .expect("a decision");
    assert!(guard.decode_chosen());
    let first = target_at(guard.decision(), 0);
    let at = guard.lease().expect("a lease").lease.issued_micros;
    guard.dispatched(now);
    let call = now + Duration::from_millis(1);
    let again = *guard.decide_decode_under(&asks, call).expect("a decision");
    let decode = target_at(&again, 0).pair.expect("a pair").decode_id;
    assert!(!guard.decode_chosen(), "the call's pick issued the side");
    guard.dispatched_decode(call);
    guard.completed(&outcome(Side::Prefill, first.id), call);
    guard.completed(&outcome(Side::Decode, decode), call);
    drop(guard);
    assert_eq!(
        host.words(),
        [
            ("issued", Side::Prefill, first.id, at),
            ("dispatched", Side::Prefill, first.id, at),
            ("issued", Side::Decode, decode, at + 1_000),
            ("dispatched", Side::Decode, decode, at),
            ("completed", Side::Prefill, first.id, at),
            ("completed", Side::Decode, decode, at),
        ]
    );
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 1));
}

#[test]
fn a_stage_that_panics_at_a_pairs_first_issue_costs_the_request_nothing() {
    let host = Host::under(stopping(false), 1, 2);
    let classes = every(1, 2);
    let (asks, now) = (host.asks(&classes, false), Instant::now());
    let mut guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now)
        .expect("a decision");
    assert!(!guard.decode_chosen(), "the pick issued both sides");
    let first = target_at(guard.decision(), 0);
    let decode = first.pair.expect("a pair").decode_id;
    let at = guard.lease().expect("a lease").lease.issued_micros;
    guard.dispatched(now);
    guard.dispatched_decode(now);
    guard.completed(&outcome(Side::Prefill, first.id), now);
    guard.completed(&outcome(Side::Decode, decode), now);
    drop(guard);
    assert_eq!(
        host.words(),
        [
            ("issued", Side::Prefill, first.id, at),
            ("issued", Side::Decode, decode, at),
            ("dispatched", Side::Prefill, first.id, at),
            ("dispatched", Side::Decode, decode, at),
            ("completed", Side::Prefill, first.id, at),
            ("completed", Side::Decode, decode, at),
        ]
    );
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 1));
}

/// One catch covers both issues. A stage may hear decode dispatch and completion without issue.
#[test]
fn a_stage_that_panics_at_a_pairs_prefill_issue_leaves_the_decode_side_untold() {
    let host = Host::under(stopping(true), 1, 2);
    let classes = every(1, 2);
    let (asks, now) = (host.asks(&classes, false), Instant::now());
    let mut guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now)
        .expect("a decision");
    assert!(!guard.decode_chosen(), "the pick issued both sides");
    let first = target_at(guard.decision(), 0);
    let decode = first.pair.expect("a pair").decode_id;
    let at = guard.lease().expect("a lease").lease.issued_micros;
    guard.dispatched(now);
    guard.dispatched_decode(now);
    guard.completed(&outcome(Side::Prefill, first.id), now);
    guard.completed(&outcome(Side::Decode, decode), now);
    drop(guard);
    assert_eq!(
        host.words(),
        [
            ("issued", Side::Prefill, first.id, at),
            ("dispatched", Side::Prefill, first.id, at),
            ("dispatched", Side::Decode, decode, at),
            ("completed", Side::Prefill, first.id, at),
            ("completed", Side::Decode, decode, at),
        ]
    );
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 1));
}

#[derive(Debug)]
struct StopsAt(Side);

impl Lifecycle for StopsAt {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        assert!(lease.side != self.0, "this stage panics there");
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Issued])
    }
}

impl Picker for StopsAt {
    fn name(&self) -> &'static str {
        "stops-at"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        rows: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Best.pick(facts, rows, kept, scores, band, out);
    }
}
