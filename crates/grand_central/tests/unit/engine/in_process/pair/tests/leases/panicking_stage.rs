//! A stage that panics at an issue costs its call or its request nothing:
//! at a decode call's issue, at a pair's first issue, and at a pair's
//! prefill issue, which leaves the decode side untold.

use super::*;

/// [`hearing`] with a prefill side that picks through [`StopsAt`]: at
/// the decode side's issue, or at the prefill side's where `prefill`.
/// The decode profile's stage, which keeps what it hears, is told each
/// word ahead of it.
fn stopping(prefill: bool) -> (AppliedSpec, Arc<Mutex<Vec<Word>>>) {
    let stage: OwnPicker = if prefill {
        ("stops-at", || Box::new(StopsAt(Side::Prefill)))
    } else {
        ("stops-at", || Box::new(StopsAt(Side::Decode)))
    };
    hearing_with(Some(stage))
}

/// A stage that panics at the issue of a decode decided again is held
/// and counted with the words a stage did not hear. The call answers
/// its pick and its guard holds the side as issued, so the stage that
/// heard the issue ahead of the panic hears the side's dispatch and its
/// end. Before, the call answered a fault, its guard kept the first
/// decode as chosen, and no word ended the issue that stage had heard.
///
/// The gateway's own routing picks a pair's decode with its prefill and
/// has no stage that hears an issue
/// (`model_gateway/src/routers/common/placement.rs:1227`).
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
    // The held panic alone is counted, and no later word of the side.
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 1));
}

/// A stage that panics at an issue of a pair's first decision is held
/// and counted with the words a stage did not hear. The decision
/// answers its pick and its lease, so the guard holds both sides as
/// issued: the stage that heard each issue ahead of the panic hears
/// each side's dispatch and its end. Before, the request was answered
/// a fault and no word ended the two issues that stage had heard.
///
/// The classic pass tells a policy nothing where a pick is issued: it
/// asks each side's policy for one pick
/// (`model_gateway/src/routers/common/placement.rs:2758`, `:2820`).
#[test]
fn a_stage_that_panics_at_a_pairs_first_issue_costs_the_request_nothing() {
    let host = Host::under(stopping(false), 1, 2);
    let classes = every(1, 2);
    // The decode is issued with its prefill: its issue is the one the
    // stage panics at, behind the prefill side's.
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
    // The held panic alone is counted: no decision faulted.
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 1));
}

/// Where the stage panics at the prefill side's issue, the one catch
/// holds both issues: the stage ahead of it heard the prefill's, and
/// no stage hears the decode side's. The decision answers its pick and
/// its lease all the same, so the guard holds both sides as issued,
/// and a stage hears the decode side's dispatch and its end with no
/// issue ahead of them, as the lifecycle's doc says a stage may.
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

/// A picker that picks as [`Best`] and panics at the issue of the side
/// it names.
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
