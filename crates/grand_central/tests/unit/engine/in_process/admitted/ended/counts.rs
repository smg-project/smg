//! Load limits read worker lists at placement. After a spec push, placing and
//! dropping an unsent pair lets the new limits read both lists.
//!
//! With load limits in both specs, counts of whole sends without a time limit can
//! survive a change in report delay. Reused rows follow the new delay, and ended
//! sends stay excluded. Match counts by the settings in use, even after a delay change.
//! To identify a limit's previous count, match admission name and role, then look
//! for the rows its handle reads. Profile names need not match.
//!
//! Within one spec, different delays need separate rows. A shorter delay can discard
//! sends a longer one still needs. When the paired limits here split a shared count,
//! one keeps it. The other copies its sends, including which ones ended, and receives
//! later updates from the old engine.

use super::*;
use crate::document::spec::ProfileNames;

#[test]
fn a_push_under_another_report_delay_reads_each_earlier_send_until_its_end() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..6 {
        drop(sent(engine, &members, 0));
    }
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    thread::sleep(Duration::from_millis(2));
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 200.0, 2)],
        "and the sends since"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "the earlier send's end takes it out"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

#[test]
fn a_second_push_under_another_report_delay_reads_each_earlier_documents_sends() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let second = sent(engine, &members, 0);
    let next = applied(&counting(3, None, Some(30_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "one of each document"
    );
    drop(first);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the first one's end"
    );
    drop(second);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "the second one's end"
    );
}

/// The remainder metric needs matching settings. Here the new delay has no match.
/// Without a time limit the copy treats old sends as ended, protecting later credit.
#[test]
fn the_count_of_the_tokens_left_goes_on_under_its_own_settings_alone() {
    let left = |number, delay_ms| admitting(under(None, delay_ms), number, tokens_left());
    let engine = hosted(&left(1, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = [7_u32; 300];
    let early = sent_of(engine, &members, &ids);
    let next = applied(&left(2, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(300.0, 8192.0, 2)],
        "the send in flight"
    );
    let next = applied(&left(3, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 8192.0, 2)],
        "no count takes it on"
    );
    thread::sleep(Duration::from_millis(2));
    let late = sent_of(engine, &members, &ids);
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(300.0, 8192.0, 2)],
        "the earlier send's end takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 8192.0, 2)]);
}

#[test]
fn a_send_decided_two_pushes_back_counts_and_ends_on_the_one_count() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = sent(engine, &members, 0);
    let mut early = decided(engine, &members);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let second = sent(engine, &members, 0);
    let next = applied(&counting(3, None, Some(30_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 200.0, 2)],
        "it counts, with two"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "and its end takes it out"
    );
    drop(first);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the first document's send ended"
    );
    drop(second);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// Rejoining does not restore the discarded row or its in-flight send.
#[test]
fn a_worker_that_leaves_behind_such_a_push_takes_its_earlier_sends_with_it() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the send in flight"
    );
    thread::sleep(Duration::from_millis(2));
    engine.forget(list[0].url());
    engine.joined(list[0].url());
    asked(engine, &members);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 100.0, 1)],
        "it left with its row"
    );
    drop(early);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 100.0, 1)]);
}

/// No binding names `stood`. It keeps the preset's settings.
fn beside_stood(mut document: PolicySpec) -> PolicySpec {
    let stood = stock("least_load").profiles.get("least_load").cloned();
    let stood = stood.expect("the preset's profile");
    document.profiles.insert("stood".to_owned(), stood);
    document
}

/// No limit needs the old delay, so the load limit keeps the rows and `stood` gets a copy.
#[test]
fn a_load_limits_count_goes_on_where_another_profile_keeps_the_settings_before() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&beside_stood(counting(2, None, Some(60_000))));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// Even unchanged stages must be rebuilt because they hold the count moving to the new delay.
#[test]
fn a_profile_that_keeps_the_settings_of_a_load_limits_count_is_built_anew_over_a_copy() {
    let engine = hosted(&beside_stood(counting(1, None, None)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let was = engine.document.load_full();
    let next = applied(&beside_stood(counting(2, None, Some(60_000))));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    // The profiles in their names' order: `least_load`, then `stood`.
    assert!(
        !Arc::ptr_eq(&now.profiles()[1], &was.profiles()[1]),
        "the profile that keeps the settings is built anew"
    );
    let stands = &was.sent_credits[0];
    let goes_on = now
        .sent_credits
        .iter()
        .filter(|count| Arc::ptr_eq(count, stands));
    assert_eq!(
        goes_on.count(),
        1,
        "one count goes on with the standing one"
    );
    let row = Candidate {
        id: WorkerId::from_address(early.worker.url()),
        ..Candidate::default()
    };
    let own = now
        .sent_credits
        .iter()
        .find(|count| !Arc::ptr_eq(count, stands));
    let own = own.expect("the other profile's count, its own");
    let held = own.read(&RequestFacts::default(), &row).requests;
    assert_eq!(held, 1, "the copy holds the earlier send whole");
    // The copy needs separate rows because each count receives the later send once.
    let later = sent(engine, &members, 0);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "each send once");
    drop(early);
    drop(later);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and each end takes its send out of the load limit"
    );
}

/// Before the push, only `stood` shares the limit's whole-send count. See [`crediting`].
#[test]
fn a_load_limits_count_goes_on_where_its_own_profile_credits_a_remainder() {
    let engine = hosted(&beside_stood(crediting(1, None)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&beside_stood(crediting(2, Some(60_000))));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// The old profile keeps its settings even though the role moves to a new profile and delay.
#[test]
fn a_load_limits_count_goes_on_where_its_pool_is_bound_to_another_profile() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let mut next = counting(2, None, None);
    let other = stock("least_load").profiles.get("least_load").cloned();
    let mut other = other.expect("the preset's profile");
    other.sent_report_delay_ms = Some(60_000);
    next.profiles.insert("other".to_owned(), other);
    next.bindings[0].profile = Some("other".into());
    let next = applied(&next);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// After the first push the limit's handle follows the original count through its rows.
#[test]
fn a_load_limits_count_that_follows_one_goes_on_beside_a_profile_that_keeps_its_delay() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let second = sent(engine, &members, 0);
    let mut next = counting(3, None, Some(30_000));
    let between = stock("least_load").profiles.get("least_load").cloned();
    let mut between = between.expect("the preset's profile");
    between.sent_report_delay_ms = Some(60_000);
    next.profiles.insert("stood".to_owned(), between);
    let next = applied(&next);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "one of each document"
    );
    drop(first);
    drop(second);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and each end takes its send out"
    );
}

/// Decode keeps the shared count because its delay stays the same. Prefill gets the copy.
#[test]
fn of_two_load_limits_on_one_count_the_load_limit_whose_delay_changes_reads_its_sends_on() {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = || PolicySpec::pair_presets("least_load", "least_load").expect("presets");
    let engine = hosted(&admitting(presets(), 1, load_limits.clone()));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    let mut pair = engine.place(&request).expect("a placement");
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
    let mut next = admitting(presets(), 2, load_limits);
    let prefill = next
        .profiles
        .get_mut("prefill")
        .expect("the prefills' profile");
    prefill.sent_report_delay_ms = Some(60_000);
    engine
        .apply(applied(&next))
        .expect("a number above the standing one");
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "each load limit reads its side's send in flight"
    );
    let now = engine.document.load_full();
    let counts = &now.spec.engine().sent_credits;
    let delayed = |delay_ms| delay_ms == Some(60_000);
    let own = counts
        .iter()
        .any(|count| delayed(count.settings.report_delay_ms));
    assert!(own, "the changed load limit's count is no standing one");
    // The new engine updates both counts directly. Forwarding those updates would count them twice.
    let mut later = engine.place(&request).expect("a placement");
    later.sent(Side::Prefill);
    later.sent(Side::Decode);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1), (2.0, 100.0, 1)],
        "a send of the next engine counts once"
    );
    drop((pair, later));
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 100.0, 1), (0.0, 100.0, 1)],
        "and each side's end takes its send"
    );
}

/// When both delays change, the first of the two limits' counts keeps the rows.
/// The other gets a copy even though `stood` still uses the original delay.
#[test]
fn of_two_load_limits_counts_that_read_one_standing_count_each_reads_its_sends_on() {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = || PolicySpec::pair_presets("least_load", "least_load").expect("presets");
    let engine = hosted(&admitting(beside_stood(presets()), 1, load_limits.clone()));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    let mut pair = engine.place(&request).expect("a placement");
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
    let mut next = admitting(beside_stood(presets()), 2, load_limits);
    for (name, delay_ms) in [("prefill", 60_000), ("decode", 30_000)] {
        let profile = next.profiles.get_mut(name).expect("a side's profile");
        profile.sent_report_delay_ms = Some(delay_ms);
    }
    let was = engine.document.load_full();
    engine
        .apply(applied(&next))
        .expect("a number above the standing one");
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    let stands = &was.sent_credits[0];
    let goes_on = now
        .sent_credits
        .iter()
        .filter(|count| Arc::ptr_eq(count, stands));
    assert_eq!(
        goes_on.count(),
        1,
        "one count goes on with the standing one"
    );
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    let reads = || -> Vec<f64> {
        load_limits_of(engine)
            .iter()
            .map(|load_limit| load_limit.0)
            .collect()
    };
    assert_eq!(
        reads(),
        [1.0, 1.0],
        "each load limit reads its send in flight"
    );
    drop(pair);
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(reads(), [0.0, 0.0], "and each side's end takes its send");
}

/// The prefill copy must receive even a new worker's first send through the old
/// engine after `succeed_again`, along with ends for workers already in the copy.
#[test]
fn a_copy_that_is_told_on_takes_each_word_told_behind_a_pushs_last_step() {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = || PolicySpec::pair_presets("least_load", "least_load").expect("presets");
    let engine = hosted(&admitting(presets(), 1, load_limits.clone()));
    let prefills = ["prefill", "late-prefill"].map(|name| side(name, WorkerType::Prefill, 1));
    let decodes = ["decode", "late-decode"].map(|name| side(name, WorkerType::Decode, 1));
    let lists =
        |at: usize| [&prefills[at], &decodes[at]].map(|list| PublishedList::new(Arc::clone(list)));
    let published = [lists(0), lists(1)];
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let both = |at: usize| {
        let lists = WorkerLists::Pair(paired(&published[at], &classes));
        let mut pair = engine.place(&request(0, 0, lists)).expect("a placement");
        pair.sent(Side::Prefill);
        pair.sent(Side::Decode);
        pair
    };
    let ended = both(0);
    let mut document = admitting(presets(), 2, load_limits);
    let prefill = document.profiles.get_mut("prefill");
    prefill.expect("the prefills' profile").sent_report_delay_ms = Some(60_000);
    let mut next = applied(&document);
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    next.engine().succeed_again(standing.spec.engine(), None);
    let counts = next.engine().sent_credits.iter();
    let mut delayed = counts.filter(|count| count.settings.report_delay_ms == Some(60_000));
    let copy = delayed.next().expect("the prefills' count");
    let flying = || {
        prefills.each_ref().map(|list| {
            let row = Candidate {
                id: WorkerId::from_address(list[0].url()),
                ..Candidate::default()
            };
            copy.pass(&RequestFacts::default()).flying(&row).requests
        })
    };
    assert_eq!(flying(), [1, 0], "the send in flight at the push");
    let late = both(1);
    assert_eq!(flying(), [1, 1], "a send to a worker first heard of there");
    drop(ended);
    assert_eq!(flying(), [0, 1], "and the end of the earlier send");
    drop(late);
    assert_eq!(flying(), [0, 0]);
}

/// Prefill report delays in milliseconds, `batch` first and `other` (`model-b`) second.
/// Without delays all four load limits share one count.
fn two_models(number: u64, delays: [Option<u32>; 2]) -> PolicySpec {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("least_load", "least_load").expect("presets");
    let mut document = admitting(presets, number, load_limits);
    let mut other = document.bindings[0].clone();
    "model-b".clone_into(&mut other.matcher.model);
    let Some(ProfileNames::Sides(sides)) = &mut other.profile else {
        panic!("expected profiles by side");
    };
    for (side, live) in sides {
        let copy = format!("{side}-of-model-b");
        let profile = document.profiles[&*live].clone();
        document.profiles.insert(copy.clone(), profile);
        *live = copy;
    }
    let batch = document.admissions["batch"].clone();
    document.admissions.insert("other".to_owned(), batch);
    other.admission = Some("other".to_owned());
    document.bindings.insert(0, other);
    for (name, delay_ms) in ["prefill", "prefill-of-model-b"].into_iter().zip(delays) {
        let profile = document.profiles.get_mut(name);
        profile.expect("a prefills' profile").sent_report_delay_ms = delay_ms;
    }
    document
}

/// The first push makes one prefill copy from the other. When only the 30 s copy
/// remains, the original count must forward late sends and ends to it directly.
#[test]
fn a_copy_of_a_copy_reads_on_where_a_later_push_drops_the_copy_between() {
    let engine = hosted(&two_models(1, [None, None]));
    let prefills = ["prefill", "late-prefill"].map(|name| side(name, WorkerType::Prefill, 1));
    let decodes = ["decode", "late-decode"].map(|name| side(name, WorkerType::Decode, 1));
    let lists =
        |at: usize| [&prefills[at], &decodes[at]].map(|list| PublishedList::new(Arc::clone(list)));
    let published = [lists(0), lists(1)];
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let both = |at: usize| {
        let lists = WorkerLists::Pair(paired(&published[at], &classes));
        let mut pair = engine.place(&request(0, 0, lists)).expect("a placement");
        pair.sent(Side::Prefill);
        pair.sent(Side::Decode);
        pair
    };
    let ended = both(0);
    // Each push as an apply runs it, with the first engine left in force.
    let over = |document: &PolicySpec, stood: &AppliedSpec| {
        let mut next = applied(document);
        next.keep_from(stood);
        next.engine().succeed(stood.engine());
        next.engine().succeed_again(stood.engine(), None);
        next
    };
    let under = |spec: &AppliedSpec, delay_ms: u32| {
        let mut counts = spec.engine().sent_credits.iter();
        let count = counts.find(|count| count.settings.report_delay_ms == Some(delay_ms));
        Arc::clone(count.expect("a prefills' count"))
    };
    let standing = engine.document.load_full();
    let second = over(&two_models(2, [Some(60_000), Some(30_000)]), &standing.spec);
    let third = over(&two_models(3, [Some(30_000); 2]), &second);
    let between = Arc::downgrade(&under(&second, 60_000));
    let last = under(&third, 30_000);
    let stands = Arc::ptr_eq(&last, &under(&second, 30_000));
    assert!(stands, "the last copy goes on under the third engine");
    drop(second);
    assert_eq!(between.strong_count(), 0, "the copy between fell");
    let flying = || {
        prefills.each_ref().map(|list| {
            let row = Candidate {
                id: WorkerId::from_address(list[0].url()),
                ..Candidate::default()
            };
            last.pass(&RequestFacts::default()).flying(&row).requests
        })
    };
    assert_eq!(flying(), [1, 0], "the send in flight at the pushes");
    let late = both(1);
    assert_eq!(flying(), [1, 1], "a send told to the first engine since");
    drop(ended);
    assert_eq!(flying(), [0, 1], "and the end of the earlier send");
    drop(late);
    assert_eq!(flying(), [0, 0]);
}

/// Unbound `a_other` sorts first, so choosing by position would pick its shorter delay.
#[test]
fn a_load_limits_count_goes_on_with_the_count_its_load_limit_read_among_those_left() {
    let mut document = counting(1, None, Some(30_000));
    let other = stock("least_load").profiles.get("least_load").cloned();
    let mut other = other.expect("the preset's profile");
    other.sent_report_delay_ms = Some(1_000);
    document.profiles.insert("a_other".to_owned(), other);
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let flies = sent(engine, &members, 0);
    let was = engine.document.load_full();
    engine
        .apply(applied(&counting(2, None, Some(60_000))))
        .expect("a number above the standing one");
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    let read = |count: &Arc<_>| Arc::ptr_eq(count, &now.sent_credits[0]);
    let read = was.sent_credits.iter().position(read);
    let delay = read.map(|at| was.sent_credits[at].settings.report_delay_ms);
    assert_eq!(delay, Some(Some(30_000)), "the count its load limit read");
    drop(flies);
}

/// Add a decode limit with a pair in flight. The arguments are the decode report delays
/// in milliseconds before and after the push. Results list prefill first.
fn decodes_load_limit_stated_anew(
    before: Option<u32>,
    behind: Option<u32>,
) -> Vec<(f64, f64, u32)> {
    let load_limit = json!({ "limit": 100, "metrics": [{ "name": "sent.requests" }] });
    let presets = |delay_ms: Option<u32>| {
        let presets = PolicySpec::pair_presets("least_load", "least_load");
        let mut document = presets.expect("presets");
        let decode = document.profiles.get_mut("decode");
        decode.expect("the decodes' profile").sent_report_delay_ms = delay_ms;
        document
    };
    let engine = hosted(&admitting(
        presets(before),
        1,
        json!({ "prefill": [load_limit] }),
    ));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    let mut pair = engine.place(&request).expect("a placement");
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)]);
    let load_limits = json!({ "prefill": [load_limit], "decode": [load_limit] });
    let next = applied(&admitting(presets(behind), 2, load_limits));
    engine.apply(next).expect("a number above the standing one");
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    let read = load_limits_of(engine);
    drop(pair);
    read
}

/// The matching count already tracks sends and ends for both sides.
#[test]
fn a_load_limit_stated_anew_beside_another_reads_the_sends_in_flight() {
    let read = decodes_load_limit_stated_anew(None, None);
    assert_eq!(read, [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
}

/// No count matches the new delay, but decode leaves its separate count available for reuse.
#[test]
fn a_load_limit_stated_anew_under_another_delay_goes_on_with_a_count_left() {
    let read = decodes_load_limit_stated_anew(Some(30_000), Some(60_000));
    assert_eq!(read, [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
}

/// Prefill keeps the only count. The new decode limit treats the copied send as ended.
#[test]
fn a_load_limit_stated_anew_under_another_delay_starts_with_no_send() {
    let read = decodes_load_limit_stated_anew(None, Some(60_000));
    assert_eq!(read, [(1.0, 100.0, 1), (0.0, 100.0, 1)]);
}

/// The new name has no prior count. The delay changes and another profile keeps the old count.
#[test]
fn a_load_limit_under_an_admission_of_another_name_is_stated_anew() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let mut next = beside_stood(counting(2, None, Some(60_000)));
    let batch = next.admissions.remove("batch").expect("the admission");
    next.admissions.insert("other".to_owned(), batch);
    next.bindings[0].admission = Some("other".to_owned());
    let next = applied(&next);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    let mut read = Vec::new();
    engine.admission_load_limits(|load_limit| {
        read.push((load_limit.admission.to_owned(), load_limit.used));
    });
    assert_eq!(read, [("other".to_owned(), 0.0)], "none of the name before");
    drop(early);
}

/// The third profile keeps decode's old settings while prefill has a separate count.
#[test]
fn a_pairs_load_limit_goes_on_with_the_count_that_its_own_pools_load_limit_read() {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = |delay_ms: u32| {
        let presets = PolicySpec::pair_presets("least_load", "least_load");
        let mut document = presets.expect("presets");
        let decode = document.profiles.get_mut("decode");
        decode.expect("the decodes' profile").sent_report_delay_ms = Some(delay_ms);
        let stood = stock("least_load").profiles.get("least_load").cloned();
        let mut stood = stood.expect("the preset's profile");
        stood.sent_report_delay_ms = Some(30_000);
        document.profiles.insert("stood".to_owned(), stood);
        document
    };
    let engine = hosted(&admitting(presets(30_000), 1, load_limits.clone()));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    let mut pair = engine.place(&request).expect("a placement");
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
    let next = applied(&admitting(presets(60_000), 2, load_limits));
    engine.apply(next).expect("a number above the standing one");
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "each load limit reads on"
    );
    drop(pair);
}

/// Counts miss ends while no load limit is active. Without a time limit, the
/// returning load limit treats every send still held as ended.
#[test]
fn a_load_limit_stated_again_behind_a_document_with_none_reads_no_send_that_ended_meanwhile() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    let mut plain = under(None, Some(60_000));
    plain.generation = 3;
    let next = applied(&plain);
    engine.apply(next).expect("a number above the standing one");
    drop(early);
    let next = applied(&counting(4, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "its end reached no count, and no load limit reads it"
    );
}

/// Neither delay matches. The profile without a load limit sorts first but cannot claim the count.
#[test]
fn a_load_limits_count_goes_on_with_the_count_left_whatever_its_place() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let mut next = counting(2, None, Some(60_000));
    let other = stock("least_load").profiles.get("least_load").cloned();
    let mut other = other.expect("the preset's profile");
    other.sent_report_delay_ms = Some(30_000);
    next.profiles.insert("a_other".to_owned(), other);
    let next = applied(&next);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// The other profile counts whole sends without a time limit in both specs.
/// No limit reads its count, so it gets a copy even though its old count is free.
#[test]
fn a_count_that_no_load_limit_reads_goes_on_with_no_count_left() {
    let beside = |number: u64, delay_ms: u32| {
        let mut next = counting(number, None, None);
        let other = stock("least_load").profiles.get("least_load").cloned();
        let mut other = other.expect("the preset's profile");
        other.sent_report_delay_ms = Some(delay_ms);
        next.profiles.insert("a_other".to_owned(), other);
        next
    };
    let engine = hosted(&beside(1, 30_000));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let was = engine.document.load_full();
    let next = applied(&beside(2, 45_000));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    assert_eq!((was.sent_credits.len(), now.sent_credits.len()), (2, 2));
    let kept = |own: &&Arc<_>| was.sent_credits.iter().any(|at| Arc::ptr_eq(own, at));
    assert_eq!(
        now.sent_credits.iter().filter(kept).count(),
        1,
        "the load limit's count goes on, and the other profile's is its own"
    );
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)], "and its end");
}

/// The report was sampled after dispatch, past the old delay but within the new one.
#[test]
fn a_count_that_goes_on_is_read_by_a_raised_delay() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "a report sooner than the delay behind the send"
    );
    drop(early);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)], "its end");
}

/// The next report clears the send under the shorter delay, leaving its end nothing to deduct.
#[test]
fn a_count_that_goes_on_is_read_by_a_lowered_delay() {
    let engine = hosted(&counting(1, None, Some(60_000)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let early = sent(engine, &members, 0);
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "kept by the delay"
    );
    let next = applied(&counting(2, None, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "the next report states it"
    );
    drop(early);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// `a_plain` sorts first but uses the original delay, so it gets a separate count.
/// When both profiles stay unchanged at the next push, each keeps its count.
#[test]
fn a_count_that_went_on_is_found_under_the_settings_it_is_read_under() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let beside = |number: u64| {
        let mut next = counting(number, None, Some(60_000));
        let plain = stock("least_load").profiles.get("least_load").cloned();
        let plain = plain.expect("the preset's profile");
        next.profiles.insert("a_plain".to_owned(), plain);
        applied(&next)
    };
    let next = beside(3);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    let late = sent(engine, &members, 0);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "each send once");
    let next = beside(4);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "and behind a push that changes nothing"
    );
    drop(early);
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// At takeover the profile without admission matches the original delay only.
/// It copies the sends into independent rows because the existing count uses the new delay.
#[test]
fn a_count_under_the_settings_a_count_that_went_on_was_made_under_takes_a_copy() {
    use crate::tracking::DispatchCredit;
    let engine = hosted(&counting(1, None, None));
    // One worker: the later send lands on the row that holds the earlier one.
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let was = engine.document.load_full();
    let mut plain = under(None, None);
    plain.generation = 3;
    let next = applied(&plain);
    engine.apply(next).expect("a number above the standing one");
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    let (stands, own) = (&was.sent_credits[0], &now.sent_credits[0]);
    assert!(!Arc::ptr_eq(own, stands), "the next document's own count");
    let held = |count: &DispatchCredit| {
        let row = |worker: &Arc<dyn Worker>| Candidate {
            id: WorkerId::from_address(worker.url()),
            ..Candidate::default()
        };
        let read = |row: Candidate| count.read(&RequestFacts::default(), &row).requests;
        list.iter().map(row).map(read).sum::<u32>()
    };
    assert_eq!((held(stands), held(own)), (1, 1), "the earlier send");
    let late = sent(engine, &members, 0);
    assert_eq!(
        (held(stands), held(own)),
        (1, 2),
        "a send under the next document is in its own count alone"
    );
    drop(early);
    drop(late);
}

/// The profile credits the uncached remainder. The load limit counts each local send
/// whole, so it needs a separate count even at the same report delay.
fn crediting(number: u64, delay_ms: Option<u32>) -> PolicySpec {
    let mut document = stock("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    profile.sent_report_delay_ms = delay_ms;
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            let spill = prefix.spill.get_or_insert_with(Default::default);
            spill.uncached_credit = Some(true);
        }
    }
    admitting(document, number, sends_alone(100))
}

/// The profile's remainder count comes first among the two counts left by the delay change.
#[test]
fn a_load_limits_count_goes_on_with_the_whole_count_a_push_leaves() {
    let engine = hosted(&crediting(1, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&crediting(2, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// The time limit and report delay of the whole-send count stay the same.
#[test]
fn a_profile_that_turns_the_uncached_credit_on_moves_no_load_limit() {
    let plain = admitting(stock("cache_aware"), 1, sends_alone(100));
    let engine = hosted(&plain);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&crediting(2, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// The count at the new delay already tracks sends and ends under the old spec.
#[test]
fn a_load_limits_count_under_a_delay_that_another_count_stands_under_is_that_count() {
    let beside = |number: u64, delay_ms: Option<u32>| {
        let mut document = counting(number, None, delay_ms);
        let other = stock("least_load").profiles.get("least_load").cloned();
        let mut other = other.expect("the preset's profile");
        other.sent_report_delay_ms = Some(60_000);
        document.profiles.insert("a_other".to_owned(), other);
        document
    };
    let engine = hosted(&beside(1, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&beside(2, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}
