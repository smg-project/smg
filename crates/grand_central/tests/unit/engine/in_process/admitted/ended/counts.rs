//! A load limit's count of sends across a push of a document: under which
//! settings it is found, which standing count it goes on with, what a copy of
//! it reads, and what a load limit stated anew begins with.

use super::*;
use crate::document::spec::ProfileNames;

/// A push under another report delay of a load limit's count, under no time
/// limit: the count that stood goes on, and the count built for the next
/// document reads its rows by the next delay. So a send in flight at the
/// push counts until its end, and one that had ended counts no more.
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

/// Two such pushes, each under another delay again: the one count goes
/// on across both, and the load limit reads a send of each earlier document
/// until that send ends.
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

/// The count that a load limit's own term reads goes on across a push that
/// keeps its three settings: the term reads a send in flight at the push
/// until that send ends. It credits a remainder, so no count that a push
/// leaves behind takes it on under another report delay: under no time
/// limit, as here, the term starts with no send there, and the end of a
/// send in flight at the push takes nothing.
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

/// A send decided two such pushes back and sent behind the second: the
/// one count takes it as it takes a send of the document in force, and
/// its end takes it out.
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

/// A membership change reaches the count that goes on. A worker's send
/// is in flight at a push under another delay, and the worker leaves and
/// returns. Its row leaves the count, and takes the send with it: the
/// load limit reads nothing of the worker behind its return, and the send's
/// end takes nothing.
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

/// `document` with a second profile, `stood`, that no binding names:
/// the stock `least_load`'s, under the settings the preset states.
fn beside_stood(mut document: PolicySpec) -> PolicySpec {
    let stood = stock("least_load").profiles.get("least_load").cloned();
    let stood = stood.expect("the preset's profile");
    document.profiles.insert("stood".to_owned(), stood);
    document
}

/// Where another profile of the next document keeps the settings the load
/// limit's count stood under, the standing count stays with the load limit:
/// the load limit's count goes on with it and reads its rows by the next
/// delay. The other profile's count, which no load limit reads, is built
/// new and takes a copy. So the load limit reads each earlier send until
/// its end.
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

/// The same where the other profile stood ahead of the push and nothing
/// of it changes. Its stages hold the standing count, which goes on
/// under the load limit's next delay: so the push builds that profile anew
/// over a count of its own, a copy of the standing sends that it reads
/// whole. The load limit's count is the standing one.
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
    // A later send is told to each count once: the copy shares no row
    // with the count the load limit reads.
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

/// The same where the load limit's own profile credits a send's remainder.
/// That profile's stages read a count of their own, and no profile
/// reads the load limit's whole count but one that stands under its two
/// settings. A push changes the report delay of the load limit's profile, and
/// the other profile keeps the settings before. The standing count is
/// found by the load limit that read it, and no profile's name is asked: the
/// load limit reads on.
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

/// And where the push binds the load limit's pool to another profile, under
/// another report delay, while the profile it named before stands on
/// under the old settings. No profile of the next document bears the
/// name of one that read the standing count: the load limit that read it
/// finds it, and reads on.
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

/// And across a second push. Behind the first, the load limit's count follows
/// the standing count, which the engine holds in its place. The second
/// changes the delay again, and another profile keeps the delay
/// between. The standing count is found by the rows that the load limit's
/// handle reads: the load limit reads a send of each earlier document.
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

/// Two load limits on one count. A pair's two profiles stand under the same
/// settings, and each side's load limit reads the one count. A push changes
/// the prefill profile's report delay alone. The standing count stays
/// with the load limit that keeps the settings, the decodes'. The prefills'
/// load limit takes a copy of it with its ended sends and is told each later
/// word: it reads its send in flight until that send ends.
#[test]
fn of_two_load_limits_on_one_count_the_load_limit_whose_delay_changes_reads_its_sends_on() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
    ]);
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
    // The load limits read at the placing call: one more pair asks.
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "each load limit reads its side's send in flight"
    );
    // The load limit whose delay changed reads a count of its own: the
    // standing count stays with the load limit whose settings stand.
    let now = engine.document.load_full();
    let counts = &now.spec.engine().sent_credits;
    let delayed = |delay_ms| delay_ms == Some(60_000);
    let own = counts
        .iter()
        .any(|count| delayed(count.settings.report_delay_ms));
    assert!(own, "the changed load limit's count is no standing one");
    // The next engine tells each of its counts itself: the standing
    // count hands none of its words on.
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

/// One standing count goes on with one count. A pair's two profiles
/// and a third, which no load limit reads, stand under one count. A push
/// changes both sides' report delays, each to its own: two load limits' counts
/// read the standing count, and the third profile keeps its settings.
/// The first of the two counts goes on with it: no two counts share
/// rows under two delays. The second takes a copy of it with its ended
/// sends and is told each later word. So each load limit reads its side's
/// send in flight until that send ends.
#[test]
fn of_two_load_limits_counts_that_read_one_standing_count_each_reads_its_sends_on() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
    ]);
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
    // The load limits read at the placing call: one more pair asks.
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

/// A copy that is told on misses no word of a thread that still speaks
/// to the engine that stood. Two load limits read one count, and a push
/// changes the prefills' report delay: the prefills' load limit takes a copy
/// of the standing count. Behind the push's last step the engine that
/// stood is told a pair's two sends, to workers that neither count had
/// heard of, and then the end of the earlier pair. The copy counts the
/// late send on that worker's row, and the end takes the earlier send
/// out of it.
#[test]
fn a_copy_that_is_told_on_takes_each_word_told_behind_a_pushs_last_step() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
    ]);
    let presets = || PolicySpec::pair_presets("least_load", "least_load").expect("presets");
    let engine = hosted(&admitting(presets(), 1, load_limits.clone()));
    // Two lists a side, one worker each: the pairs behind the push go
    // to the second.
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
    // The prefills' count under the next delay is the copy.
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
    // Told to the engine that still stands, behind the copy's read.
    let late = both(1);
    assert_eq!(flying(), [1, 1], "a send to a worker first heard of there");
    drop(ended);
    assert_eq!(flying(), [0, 1], "and the end of the earlier send");
    drop(late);
    assert_eq!(flying(), [0, 0]);
}

/// A pair's document under the generation `number` whose two bindings
/// each name an admission of two load limits. The stock binding names
/// `batch`. A copy of it for the model `model-b`, over a copy of each
/// profile, names `other`. `delays` states the report delays of the
/// two prefills' profiles, the stock binding's first. Under no delay
/// the four load limits read one count.
fn two_models(number: u64, delays: [Option<u32>; 2]) -> PolicySpec {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
    ]);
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

/// A copy of a copy reads on where a later push drops the copy between
/// them. Four load limits read one count. A push states the two prefills'
/// load limits under two report delays: the first load limit's count takes
/// a copy of the standing count, and the second load limit's a copy of that
/// copy. A second push states both under the second delay, and the first
/// copy falls with the engine that held it. A thread that still speaks to
/// the first engine then tells a pair's two sends, to workers that no count
/// had heard of, and the end of the earlier pair. The standing count hands
/// each word to the last copy itself.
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

/// A load limit's count goes on with the count its load limit read where a push
/// leaves that one behind beside another. A second profile, which no
/// binding names, stands under a shorter delay, and its count stands
/// first. The push drops that profile and changes the load limit's delay: the
/// load limit's count goes on with its own, and not with the first one left.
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

/// A pair's prefills stand under a load limit, with a pair in flight, and a
/// push states the decodes' load limit beside it. `before` and `behind` are
/// the report delays of the decodes' profile under the two documents.
/// The answer is what the two load limits read behind the push, the prefills'
/// first.
fn decodes_load_limit_stated_anew(
    before: Option<u32>,
    behind: Option<u32>,
) -> Vec<(f64, f64, u32)> {
    let load_limit = |pool: &str| json!({ "pool": pool, "used": { "sent.requests": 1 }, "capacity_per_worker": 100 });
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
        json!([load_limit("prefill")]),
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
    let load_limits = json!([load_limit("prefill"), load_limit("decode")]);
    let next = applied(&admitting(presets(behind), 2, load_limits));
    engine.apply(next).expect("a number above the standing one");
    // The load limits read at the placing call: one more pair asks.
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    let read = load_limits_of(engine);
    drop(pair);
    read
}

/// A load limit stated anew beside a load limit that stood, under settings
/// that a standing count stands under: its count is that standing count,
/// which took each send and each end under the document before. The
/// decodes' new load limit reads the decode in flight.
#[test]
fn a_load_limit_stated_anew_beside_another_reads_the_sends_in_flight() {
    let read = decodes_load_limit_stated_anew(None, None);
    assert_eq!(read, [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
}

/// The same under a report delay that no standing count stands under,
/// where the push leaves a count behind: the decodes' profile stood
/// under a delay of its own, and the push changes it. The new load limit's
/// count goes on with the count left, and reads the decode in flight.
#[test]
fn a_load_limit_stated_anew_under_another_delay_goes_on_with_a_count_left() {
    let read = decodes_load_limit_stated_anew(Some(30_000), Some(60_000));
    assert_eq!(read, [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
}

/// And where the push leaves none: both profiles stood under one count,
/// which the prefills' load limit keeps. The new load limit read no count
/// ahead of the push, so its count takes a copy and the load limit starts
/// with no send.
#[test]
fn a_load_limit_stated_anew_under_another_delay_starts_with_no_send() {
    let read = decodes_load_limit_stated_anew(None, Some(60_000));
    assert_eq!(read, [(1.0, 100.0, 1), (0.0, 100.0, 1)]);
}

/// A load limit under an admission of another name is a load limit stated
/// anew: an admission is told from another by its name across a push. The
/// push renames the admission and changes its profile's report delay, and
/// another profile keeps the settings before. No load limit read a count
/// under the new name, so the load limit starts with no send.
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

/// A pair's two load limits stand under two report delays, each on a count of
/// its own, and a third profile stands under the decodes' settings. A
/// push changes the decodes' delay. The decodes' load limit finds the count
/// that the load limit of its own pool read, not the prefills': it reads on,
/// and so do the prefills.
#[test]
fn a_pairs_load_limit_goes_on_with_the_count_that_its_own_pools_load_limit_read() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
    ]);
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
    // The load limits read at the placing call: one more pair asks.
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "each load limit reads on"
    );
    drop(pair);
}

/// A load limit stated again behind a document that states none. No end
/// reaches a count under that document, so the load limit's return reads each
/// send the count holds as ended: a send that ended meanwhile is read by
/// no load limit, on no count.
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

/// Two counts of the next document find no standing count under their
/// settings, and the push leaves one behind: the load limit's count goes on
/// with it, whatever the order of the two. The other profile's name
/// sorts ahead of the load limit's, and its count stands first.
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

/// A count that no load limit reads goes on with no count left. The next
/// document changes the report delay of a profile beside the load limit's,
/// and its load limit stands as it stood. That profile's count finds no
/// standing count under its settings, and the push leaves the count it
/// read behind: both count each send whole under no time limit, as a
/// load limit's count and the count it goes on with do. The count is the next
/// engine's own all the same, and takes a copy: the load limit's count alone
/// is a standing one.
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

/// The count that goes on is read by the next document's delay. A send
/// is in flight at a push that raises the delay, and its worker's
/// report is sampled behind the send and sooner than the next delay:
/// the report leaves the send counted, where the delay before would
/// have let it go.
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

/// And by a lowered one: the report that the delay before kept from
/// letting the send go lets it go under the next document, and the
/// send's end takes nothing more.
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

/// A count that went on under another delay is found under the settings
/// its document reads it under, and not under those it was made under.
/// The next document adds a profile under the settings the count was
/// made under, whose name sorts ahead of the load limit's: that profile takes
/// a count of its own, and each send is counted once. So it is across a
/// push that changes nothing, where each count is the standing one.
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

/// At a take-over too, a count that went on under another delay is
/// found under the settings its document reads it under. The load limit's
/// delay changes, and its count goes on with the standing one. The
/// next document states no admission, and its profile reads a count
/// under the settings that standing count was made under. No count of
/// that document goes on with the standing one, so the profile's count
/// takes a copy of its sends and shares no row with it: a send under
/// the next document is in that document's count alone.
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

/// The stock `cache_aware` under the generation `number`, whose profile
/// credits a send's remainder and sets the report delay given, with one
/// load limit of this host's sends alone. The profile's stages read a count of
/// their own, by that remainder, and the load limit reads a second one, which
/// counts each send whole.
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

/// A push that changes the report delay of a profile that credits a
/// send's remainder leaves two counts behind: the profile's own, which
/// stands first, and the load limit's, which counts each send whole. The
/// load limit's count goes on with the whole one, and reads a send in flight
/// as it stood: one request, whatever the profile's count holds of it.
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

/// A push that turns the uncached credit of the load limit's profile on moves
/// no load limit. The profile's stages read a count of their own from there,
/// by a send's remainder. The load limit's count is whole under the same two
/// settings: it is the standing count, and the load limit reads on.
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

/// A push that changes the report delay of the load limit's profile to one
/// that another standing count stands under: the load limit's count is that
/// standing count, which took every send and each end, and the load limit
/// reads on.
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
