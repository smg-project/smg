//! The profile places the first request for an `x-talk` key. Later requests follow
//! the pin on each side. The sessions rule keeps those picks from the profile.
//!
//! Where a load limit reads sends, admissions record kept picks separately by role
//! at dispatch. Without a time limit, the limit subtracts ended sends from both
//! the profile's count and the admissions' own count.
//!
//! With unchanged settings, the admissions' own count shares rows from the first
//! takeover and retains the record of ended sends. It also keeps the earliest
//! lease generation whose ends it accepts. When the report delay changes here,
//! the final takeover replaces the first copy with a fresh one.
//!
//! Without a time limit, a fresh or copied count of kept sends treats held sends
//! as ended. It accepts ends only for leases issued in the new generation or later.

use super::*;
use crate::engine::in_process::task::tests::publish_reports;

fn keeping() -> PolicySpec {
    let mut document = admitting(stock("round_robin"), 1, sends_alone(100));
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    document
}

fn talked<'a>(engine: &'static InProcess, members: &'a PublishedList) -> Placement<'a> {
    let request = PlaceRequest {
        headers: &[("x-talk", "talk-1")],
        ..request(0, 0, WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    placement
}

/// The profile never saw the kept send, so its end must leave the profile's ended sends alone.
#[test]
fn an_end_of_a_pick_kept_from_its_profile_leaves_its_load_limit_by_the_own_count() {
    let engine = hosted(&keeping());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let kept = talked(engine, &members);
    assert!(Arc::ptr_eq(&kept.worker, &first.worker), "the pin");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)]);
    drop(kept);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the kept send left, and the side's count reads what it read"
    );
    drop(first);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "the profile's send ended"
    );
}

#[test]
fn a_load_limit_reads_the_kept_sends_in_flight_past_a_rows_far_bound() {
    let engine = hosted(&keeping());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    for _ in 0..60_000 {
        drop(talked(engine, &members));
    }
    let flying: Vec<_> = (0..3).map(|_| talked(engine, &members)).collect();
    swept(engine);
    let document = engine.document.load_full();
    assert!(
        own_at(&document.spec, 0) < 60_000,
        "the far bound let sends go"
    );
    assert_eq!(
        load_limits_of(engine),
        [(4.0, 100.0, 1)],
        "the three kept sends in flight, and the profile's send"
    );
    drop(flying);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)]);
    drop(first);
}

/// A stage in [`counting`] reads sends, so the profile can specify a report delay.
fn keeping_under(number: u64, delay_ms: Option<u32>) -> PolicySpec {
    let mut document = counting(number, None, delay_ms);
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    document
}

/// Sends the admissions' own count holds for `url(at)` in the first pool, including ended sends.
fn own_at(spec: &AppliedSpec, at: usize) -> u32 {
    let row = Candidate {
        id: WorkerId::from_address(&url(at)),
        ..Candidate::default()
    };
    let admitted = spec.engine().admitted();
    admitted.expect("an admission is on").untold_sent(0, &row)
}

/// The old engine receives the worker's first kept send between the two takeovers.
/// Return the new engine's own count just before and just after `succeed_again`.
fn told_while_a_push_works(delay_ms: Option<u32>) -> (u32, u32) {
    let engine = hosted(&keeping_under(1, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let mut next = applied(&keeping_under(2, delay_ms));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    let kept = talked(engine, &members);
    assert_eq!(own_at(&standing.spec, 0), 1, "the standing count took it");
    let between = own_at(&next, 0);
    next.engine().succeed_again(standing.spec.engine(), None);
    let held = own_at(&next, 0);
    drop(kept);
    drop(first);
    (between, held)
}

#[test]
fn a_kept_pick_told_while_a_push_does_its_work_is_in_the_next_copy() {
    assert_eq!(told_while_a_push_works(Some(60_000)), (0, 1));
}

#[test]
fn a_workers_first_kept_pick_told_while_a_push_does_its_work_is_in_the_next_count() {
    assert_eq!(told_while_a_push_works(None), (1, 1));
}

#[test]
fn a_pick_told_ahead_of_a_pushs_first_take_over_is_counted_once_behind_its_last_step() {
    for delay_ms in [Some(60_000), None] {
        let engine = hosted(&keeping_under(1, None));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let first = talked(engine, &members);
        let early = talked(engine, &members);
        let mut next = applied(&keeping_under(2, delay_ms));
        let standing = engine.document.load_full();
        next.keep_from(&standing.spec);
        next.engine().succeed(standing.spec.engine());
        assert_eq!(own_at(&next, 0), 1, "the first take-over holds it");
        next.engine().succeed_again(standing.spec.engine(), None);
        assert_eq!(own_at(&next, 0), 1, "and the second holds it once");
        drop(early);
        drop(first);
    }
}

/// A worker can leave between decision and dispatch. The final membership check
/// must follow the second copy because that copy can restore the departed worker's row.
#[test]
fn an_own_counts_row_under_an_id_that_stands_no_more_is_dropped_at_a_pushs_last_step() {
    let engine = hosted(&keeping_under(1, None));
    let live = registry(2);
    engine.set_registry(handed(&live));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let gone = usize::from(first.worker.url() == url(1));
    let again = PlaceRequest {
        headers: &[("x-talk", "talk-1")],
        ..request(0, 0, WorkerLists::Single(members.lent()))
    };
    let mut late = engine.place(&again).expect("a placement");
    remove(&live, gone);
    late.sent(Side::Single);
    let standing = engine.document.load_full();
    assert_eq!(own_at(&standing.spec, gone), 1, "the row is entered");
    let pushed = engine.apply(applied(&keeping_under(2, Some(60_000))));
    pushed.expect("a number above the standing one");
    let document = engine.document.load_full();
    assert_eq!(
        own_at(&document.spec, gone),
        0,
        "the list dropped the row behind the second copy"
    );
    drop(late);
    drop(first);
}

fn kept_by(mut document: PolicySpec) -> PolicySpec {
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    document
}

fn keeping_with(number: u64, load_limits: Value) -> PolicySpec {
    kept_by(admitting(stock("round_robin"), number, load_limits))
}

/// Under a time limit both counts ignore request ends. Between reports, sends count to expiry.
#[test]
fn a_kept_pick_under_a_time_limit_counts_to_its_limit() {
    let engine = hosted(&kept_by(counting(1, Some(60_000), None)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    drop(talked(engine, &members));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "the kept pick counts on behind its end"
    );
    drop(first);
}

#[test]
fn a_kept_pick_in_flight_at_a_push_under_the_standing_settings_ends_behind_it() {
    let engine = hosted(&keeping_under(1, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    drop(talked(engine, &members));
    let early = talked(engine, &members);
    let next = applied(&keeping_under(2, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "the kept pick in flight and the profile's send, less the pick that ended"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "its end takes it out"
    );
    drop(first);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 100.0, 1)]);
}

#[test]
fn a_push_under_another_report_delay_reads_a_kept_pick_in_flight_as_ended() {
    let engine = hosted(&keeping_under(1, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let early = talked(engine, &members);
    let next = applied(&keeping_under(2, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the profile's send, whose count goes on: the copy reads the kept pick as ended"
    );
    thread::sleep(Duration::from_millis(2));
    let late = talked(engine, &members);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "and a kept pick since"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "the earlier pick's end takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)]);
    drop(first);
}

/// The old count retains the ended send until the worker's next report. The copy
/// counts it again because the new time limit makes request ends irrelevant.
#[test]
fn a_push_that_sets_a_time_limit_leaves_the_kept_sends_as_they_stand() {
    let engine = hosted(&keeping_under(1, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    drop(talked(engine, &members));
    let early = talked(engine, &members);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "the profile's send and the kept pick in flight"
    );
    let next = applied(&kept_by(counting(2, Some(60_000), None)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 100.0, 1)],
        "each send that stands, the ended pick too"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 100.0, 1)],
        "no end is taken under a time limit"
    );
    drop(first);
}

/// Without admission, no row recorded the kept send. Its end cannot remove a later kept send.
#[test]
fn a_kept_pick_sent_under_a_spec_with_no_admission_takes_nothing_at_its_end() {
    let mut plain = kept_by(stock("round_robin"));
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let early = talked(engine, &members);
    let next = applied(&keeping_with(2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    let late = talked(engine, &members);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the pick since the push"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the end of a send that no row took takes nothing"
    );
    drop(late);
    drop(first);
}

/// With matching settings, both engines see a new row even after the final takeover.
#[test]
fn a_kept_pick_told_to_the_engine_before_a_push_counts_under_the_next_one() {
    let engine = hosted(&keeping_with(1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    // Leave the first engine active to receive the worker's first kept send after both steps.
    let standing = engine.document.load_full();
    let mut next = applied(&keeping_with(2, sends_alone(100)));
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    next.engine().succeed_again(standing.spec.engine(), None);
    let own = || {
        let admitted = next.engine().admitted().expect("an admission is on");
        let row = Candidate {
            id: WorkerId::from_address(list[0].url()),
            ..Candidate::default()
        };
        admitted.untold_sent(0, &row)
    };
    assert_eq!(own(), 0, "no kept pick yet");
    let late = talked(engine, &members);
    assert_eq!(own(), 1, "a kept pick told to the first engine since");
    drop(late);
    drop(first);
}

/// The prefill limit counts local sends. With `decode_sends` off, the decode limit reads
/// only worker reports, so admissions keep no separate count for kept decode sends.
fn keeping_pairs(number: u64, decode_sends: bool) -> PolicySpec {
    let decode = if decode_sends {
        "sent.requests"
    } else {
        "load.queued"
    };
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": decode }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = kept_by(admitting(presets, number, load_limits));
    document.view.max_report_age_ms = Some(15_000);
    document
}

/// The two lists of a pair's bed, the prefills' first.
type Sides = [Arc<[Arc<dyn Worker>]>; 2];

fn one_a_side() -> (Sides, [PublishedList; 2]) {
    let sides = [
        side("prefill", WorkerType::Prefill, 1),
        side("decode", WorkerType::Decode, 1),
    ];
    let published = [&sides[0], &sides[1]].map(|list| PublishedList::new(Arc::clone(list)));
    (sides, published)
}

fn with_decode_report(engine: &InProcess) -> (Sides, [PublishedList; 2]) {
    let (sides, published) = one_a_side();
    let decode = sides[1][0].url().to_owned();
    let report = one_rank_load_reqs_only(0, 0.0, 0.0);
    publish_reports(engine, &[(decode, report)].into());
    (sides, published)
}

/// Places both sides of `talk-1` without dispatching either.
fn talk_paired<'a>(
    engine: &'static InProcess,
    published: &'a [PublishedList; 2],
    classes: &'a PartnerClasses,
) -> Placement<'a> {
    let request = PlaceRequest {
        headers: &[("x-talk", "talk-1")],
        ..request(0, 0, WorkerLists::Pair(paired(published, classes)))
    };
    engine.place(&request).expect("a placement")
}

fn talked_pair<'a>(
    engine: &'static InProcess,
    published: &'a [PublishedList; 2],
    classes: &'a PartnerClasses,
) -> Placement<'a> {
    let mut pair = talk_paired(engine, published, classes);
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    pair
}

/// Kept sends held for the first worker on each side, in [`Sides`] order.
fn own_of_sides(engine: &InProcess, sides: &Sides) -> [u32; 2] {
    let document = engine.document.load_full();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    [0, 1].map(|pool| {
        let row = Candidate {
            id: WorkerId::from_address(sides[pool][0].url()),
            ..Candidate::default()
        };
        admitted.untold_sent(pool, &row)
    })
}

fn decodes_use(engine: &InProcess) -> f64 {
    swept(engine);
    load_limits_of(engine)[1].0
}

#[test]
fn a_kept_side_of_a_pair_leaves_its_own_pools_load_limit_at_its_own_end() {
    let engine = hosted(&keeping_pairs(1, true));
    let (sides, published) = one_a_side();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut kept = talked_pair(engine, &published, &classes);
    assert_eq!(
        own_of_sides(engine, &sides),
        [1, 1],
        "the rule keeps both sides of the key's later pair"
    );
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 100.0, 1), (2.0, 100.0, 1)]);
    let ended = Outcome::reported(200, TransportClass::Ok);
    kept.ended(Side::Prefill, ended);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (2.0, 100.0, 1)],
        "the kept prefill's end takes the prefills'"
    );
    kept.ended(Side::Decode, ended);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "the kept decode's end takes the decodes'"
    );
    drop(kept);
    drop(first);
}

/// A host may list one worker on both sides. Each kept send and end updates
/// only the admission count for its role.
#[test]
fn a_kept_decodes_end_leaves_the_prefills_count_of_a_worker_on_both_sides() {
    let engine = hosted(&keeping_pairs(1, true));
    let both = side("both", WorkerType::Regular, 1);
    let published = [&both, &both].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let ended = Outcome::reported(200, TransportClass::Ok);
    let mut first = talked_pair(engine, &published, &classes);
    first.ended(Side::Prefill, ended);
    first.ended(Side::Decode, ended);
    let mut kept = talked_pair(engine, &published, &classes);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "the kept pair, a side a load limit"
    );
    kept.ended(Side::Decode, ended);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (0.0, 100.0, 1)],
        "the kept prefill counts on"
    );
    drop(kept);
    drop(first);
}

/// Issuing a kept decode with its prefill records no decode send until dispatch.
#[test]
fn a_kept_decode_released_in_the_place_of_its_send_ends_nothing() {
    let engine = hosted(&keeping_pairs(1, true));
    let (sides, published) = one_a_side();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut unsent = talk_paired(engine, &published, &classes);
    unsent.sent(Side::Prefill);
    let late = talked_pair(engine, &published, &classes);
    assert_eq!(
        own_of_sides(engine, &sides),
        [2, 1],
        "two kept prefills, and the one kept decode that went"
    );
    drop(unsent);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1), (2.0, 100.0, 1)],
        "the unsent pair's prefill ended, and its decode's release took nothing"
    );
    drop(late);
    drop(first);
}

/// A kept decode decided before the limit starts reading sends but dispatched afterward
/// enters the new count as ended. The first pair's decode still counts through its profile.
#[test]
fn a_kept_decode_decided_ahead_of_its_pools_first_load_limit_of_sends_reads_as_nothing() {
    let engine = hosted(&keeping_pairs(1, false));
    let (sides, published) = with_decode_report(engine);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut early = talk_paired(engine, &published, &classes);
    early.sent(Side::Prefill);
    let next = applied(&keeping_pairs(2, true));
    engine.apply(next).expect("a number above the standing one");
    early.sent(Side::Decode);
    assert_eq!(
        own_of_sides(engine, &sides)[1],
        1,
        "the decodes' own count took the send"
    );
    let late = talked_pair(engine, &published, &classes);
    assert_eq!(decodes_use(engine), 2.0, "ahead of the early decode's end");
    early.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(decodes_use(engine), 2.0, "and behind it");
    drop(late);
    drop(early);
    drop(first);
}

#[test]
fn a_kept_decode_born_ended_stays_ended_across_the_next_push() {
    let engine = hosted(&keeping_pairs(1, false));
    let (_sides, published) = with_decode_report(engine);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut early = talk_paired(engine, &published, &classes);
    early.sent(Side::Prefill);
    for number in [2, 3] {
        let next = applied(&keeping_pairs(number, true));
        engine.apply(next).expect("a number above the standing one");
        if number == 2 {
            early.sent(Side::Decode);
        }
    }
    let late = talked_pair(engine, &published, &classes);
    assert_eq!(
        decodes_use(engine),
        2.0,
        "the first pair's decode and the late pair's"
    );
    early.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        decodes_use(engine),
        2.0,
        "the end of a decode that was born ended takes nothing"
    );
    drop(late);
    drop(early);
    drop(first);
}

/// When the decode limit reads only reports, no admission row records the kept send.
/// Its end cannot remove a later kept send from the same worker's new row.
#[test]
fn a_kept_decode_sent_ahead_of_its_pools_first_load_limit_of_sends_takes_nothing_at_its_end() {
    let engine = hosted(&keeping_pairs(1, false));
    let (_sides, published) = with_decode_report(engine);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut early = talked_pair(engine, &published, &classes);
    let next = applied(&keeping_pairs(2, true));
    engine.apply(next).expect("a number above the standing one");
    let late = talked_pair(engine, &published, &classes);
    assert_eq!(
        decodes_use(engine),
        2.0,
        "the first pair's decode and the late pair's"
    );
    early.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        decodes_use(engine),
        2.0,
        "the end of a send that no row took takes nothing"
    );
    drop(late);
    drop(early);
    drop(first);
}
