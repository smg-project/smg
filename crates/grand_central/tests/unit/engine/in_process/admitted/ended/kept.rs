//! The picks a sessions rule keeps from their profile: the admissions' own
//! count takes their sends and their ends, across a push too, for a single
//! request and for each side of a pair.

use super::*;
use crate::engine::in_process::task::tests::publish_reports;

/// The document of the two cases of a pick kept from its profile: the
/// stock `round_robin` whose binding's sessions rule keeps the picks it
/// places from the profile, with one load limit of this host's sends alone.
/// A key's first request is its profile's, and each later one follows
/// the pin: the rule places it alone.
fn keeping() -> PolicySpec {
    let mut document = admitting(stock("round_robin"), 1, sends_alone(100));
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    document
}

/// One request of the key `talk-1` over `members`, placed and sent.
fn talked<'a>(engine: &'static InProcess, members: &'a PublishedList) -> Placement<'a> {
    let request = PlaceRequest {
        headers: &[("x-talk", "talk-1")],
        ..request(0, 0, WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    placement
}

/// The end of a pick that its sessions rule keeps from the profile is
/// told to the admissions' own count, which took its send: the send
/// leaves its load limit there. The side's count never took it: its ended
/// sends do not move, and the send of the key's first request counts on
/// beside it.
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

/// A load limit reads the admissions' own count less its ended sends, as it
/// reads a side's count. Past a row's far bound the count holds fewer
/// sends than it took, and the load limit still reads the kept sends in
/// flight.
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

/// The document of [`counting`] under the generation `number` and the
/// report delay given, whose binding's sessions rule keeps the picks it
/// places from the profile, as [`keeping`]'s does: a stage of its
/// profile reads the count of sends, so the profile states a delay.
fn keeping_under(number: u64, delay_ms: Option<u32>) -> PolicySpec {
    let mut document = counting(number, None, delay_ms);
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    document
}

/// What the admissions' own count of `spec`'s first pool holds of sends
/// to the worker at `url(at)`.
fn own_at(spec: &AppliedSpec, at: usize) -> u32 {
    let row = Candidate {
        id: WorkerId::from_address(&url(at)),
        ..Candidate::default()
    };
    let admitted = spec.engine().admitted();
    admitted.expect("an admission is on").untold_sent(0, &row)
}

/// One push with picks kept from the profile, to a document under the
/// report delay given. A key's first request is its profile's. The next
/// engine takes over, and the engine that still stands is then told the
/// worker's first pick that the rule places alone. The answer is what
/// the next document's own count holds of that pick: behind the first
/// take-over, and behind the push's last step.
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

/// A push under another report delay, with picks kept from the profile.
/// The admissions' own count is built new and takes a copy where the
/// next engine takes over, and once more as the push's last step, as a
/// count of sends does. A pick that the standing engine is told between
/// the two is in no copy until the second holds it.
#[test]
fn a_kept_pick_told_while_a_push_does_its_work_is_in_the_next_copy() {
    assert_eq!(told_while_a_push_works(Some(60_000)), (0, 1));
}

/// A push under the standing settings. The admissions' own count
/// follows the standing one from the first take-over on: a row that a
/// worker's first kept pick lays behind it stands in the one set of
/// entries. The next count reads the pick at once, and once behind
/// the push's last step.
#[test]
fn a_workers_first_kept_pick_told_while_a_push_does_its_work_is_in_the_next_count() {
    assert_eq!(told_while_a_push_works(None), (1, 1));
}

/// A pick told ahead of a push's first take-over is counted once behind
/// its last step. Under another report delay the second copy is made
/// anew from the standing count and stands in the place of the first.
/// Under the standing count's settings the own count follows the
/// standing one, and the second run finds it so.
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

/// The second copy brings back a row that the standing own count holds
/// under an id that stands no more: a worker left the registry between
/// a kept pick's decision and its send. The list told behind that copy
/// drops the row again, as it drops such a row of a count of sends.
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

/// `document` whose first binding's sessions rule keeps the picks it
/// places from the profile, by the header `x-talk`, as [`keeping`]'s
/// does.
fn kept_by(mut document: PolicySpec) -> PolicySpec {
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    document
}

/// The stock `round_robin` under the generation `number`, whose rule
/// keeps its picks from the profile ([`kept_by`]), with the admission's
/// load limits `load_limits`.
fn keeping_with(number: u64, load_limits: Value) -> PolicySpec {
    kept_by(admitting(stock("round_robin"), number, load_limits))
}

/// Under a time limit the admissions' own count takes no end, as a
/// side's count takes none there: a kept pick counts on its load limit past
/// its request's end, to that limit.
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

/// A push under the standing settings: the admissions' own count goes on
/// with the standing count's entries and their ended sends, and takes
/// ends on as that count did. A kept pick in flight at the push counts
/// on, and its end under the next document takes it out.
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

/// A push under another report delay: the admissions' own count is a
/// copy, and takes ends from the next document's leases on. It reads
/// each kept pick it holds as ended, so a pick in flight at the push
/// leaves the load limit there, and its end takes nothing of a later pick.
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

/// A push that sets a time limit: the admissions' own count under the
/// limit is a copy of the kept sends that stand, and takes no end. The
/// load limit reads a kept pick in flight at the push, and reads it on past
/// its end, to its time limit. It reads again a kept pick that ended ahead
/// of the push: the standing count holds an ended send until its
/// worker's next report, and a count under a time limit reads no send
/// as ended.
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

/// A kept pick sent under a spec with no admission ends behind the push
/// that states the first load limit: no count of the admissions' own stood,
/// and no row took its send. The next spec's own count takes ends from
/// its own leases on, so that end takes nothing of the row a later kept
/// pick lays for its worker.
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

/// A kept pick told to the engine before a push, behind the push's last
/// step and as its worker's first, counts under the next engine too. The
/// next engine's own count follows the standing one under the same two
/// settings: the two read one set of entries.
#[test]
fn a_kept_pick_told_to_the_engine_before_a_push_counts_under_the_next_one() {
    let engine = hosted(&keeping_with(1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    // The key's first request is its profile's: no own count takes it.
    let first = talked(engine, &members);
    // The push as an apply runs it, with the first engine left in force.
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

/// The document of the cases of a pair whose sides a sessions rule keeps
/// from their profiles: the stock pair of `round_robin` under the
/// generation `number`, with one load limit per role. The prefills' load
/// limit reads this host's sends. The decodes' reads them too, or the
/// workers' reports alone: no metric of that role reads a send then, and the
/// admissions keep no count of their own for it.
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

/// One worker a side, and the two lists as their host publishes them:
/// every send of a side is one member's.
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

/// One pair of the key `talk-1` over `published`, placed and not sent.
/// The key's first pair is its profiles', and each later one follows the
/// pin on both sides: the rule places it alone.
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

/// [`talk_paired`], sent on both sides.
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

/// What the admissions' own counts of the engine's document hold of the
/// one worker of each side: the prefills' pool first.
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

/// What the decodes' load limit of the engine's document reads, behind the
/// upkeep's pass.
fn decodes_use(engine: &InProcess) -> f64 {
    swept(engine);
    load_limits_of(engine)[1].0
}

/// A pair's side that its sessions rule keeps from the profile leaves
/// its own role's load limit at its own end. The admissions' own count
/// for that role takes the end, and the other role's does not move.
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

/// A host may list one worker on both sides of a pair. The admissions
/// keep a count of their own a pool, and an end is told to the counts
/// of its own side's pool alone, as its send was. So that worker's kept
/// prefill counts on behind the end of its kept decode.
#[test]
fn a_kept_decodes_end_leaves_the_prefills_count_of_a_worker_on_both_sides() {
    let engine = hosted(&keeping_pairs(1, true));
    let both = side("both", WorkerType::Regular, 1);
    let published = [&both, &both].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let ended = Outcome::reported(200, TransportClass::Ok);
    // The key's first pair is its profiles': it ends, and the load limits
    // read the kept pair alone.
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

/// A kept decode that was issued with its prefill and never sent is
/// released in the place of its send. No count took it: the admissions'
/// own count takes a kept side at its dispatch. So the release ends
/// nothing there, and a later kept decode of that worker counts whole.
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

/// The first load limit that reads the decodes' sends, behind a document
/// whose decodes' load limit read reports alone: no count of the admissions'
/// own stood for that pool. The next document's takes ends from its own
/// leases on. A kept decode decided under the document before and sent
/// behind the push is born ended there: the load limit reads nothing of it,
/// ahead of its end and behind it. It reads the decode of the key's
/// first pair, which its stages heard of, and the late pair's.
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

/// A kept decode that is born ended under one document stays ended
/// under the next: a push under the standing settings carries the
/// generation the own count takes ends from, as it carries a side's
/// count's. So the decode's end takes nothing of the count that goes on
/// from the first: the load limit reads on the decode of the key's first
/// pair, which its stages heard of, and the late pair's.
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

/// A kept decode sent under a document that kept no count of the
/// admissions' own for its role ends behind the push that states the
/// role's first load limit of sends: no row took its send. Its end takes
/// nothing of the row a later kept decode lays for its worker: the load limit
/// reads on that decode, and the one of the key's first pair, which its
/// stages heard of.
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
