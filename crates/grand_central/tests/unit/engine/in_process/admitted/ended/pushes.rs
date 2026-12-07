//! The sends in flight at a push of a document: what a push that lifts or
//! sets a time limit or turns the first load limit on takes over, a send
//! decided ahead of a push and sent behind it, and a word told while a push
//! does its work.

use super::*;

/// Pushes one after another, each with a send in flight that ends under
/// the next document: the report delay changed twice, a time limit set,
/// the limit lifted, the delay changed again. Each document is asked
/// under a list of its own: a list keeps what a document made of it for
/// the list's life. Once the thread has let the last document replaced
/// go, no count of an earlier engine stands but the one the engine goes
/// on with.
#[test]
fn the_counts_of_the_documents_replaced_go_with_them() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let count = || {
        let document = engine.document.load_full();
        Arc::downgrade(&document.spec.engine().sent_credits[0])
    };
    let mut made = vec![count()];
    let settings = [
        (None, Some(2_000)),
        (None, Some(3_000)),
        (Some(60_000), Some(3_000)),
        (None, Some(3_000)),
        (None, Some(6_000)),
    ];
    for (number, (ttl_ms, delay_ms)) in (2..).zip(settings) {
        let members = PublishedList::new(Arc::clone(&list));
        let early = sent(engine, &members, 0);
        let next = applied(&counting(number, ttl_ms, delay_ms));
        engine.apply(next).expect("a number above the standing one");
        drop(early);
        made.push(count());
    }
    // The thread keeps the document it read last: its next entry lets
    // the last one replaced go.
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    swept(engine);
    let stands = made.iter().filter_map(std::sync::Weak::upgrade);
    let stands: Vec<_> = stands.collect();
    let first = stands.first().expect("the engine's count stands");
    assert!(
        stands.iter().all(|count| Arc::ptr_eq(count, first)),
        "one count stands, of {} handles",
        stands.len()
    );
}

/// A push that lifts a count's time limit copies the sends of a count
/// that took no end: which of them ended is known to nobody. The copy
/// reads each as ended, so the load limits read the sends from the push on.
/// A send in flight at the push is not read, and its end takes nothing.
#[test]
fn a_push_that_lifts_a_time_limit_reads_the_sends_from_the_push_on() {
    let engine = hosted(&counting(1, Some(60_000), None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..6 {
        drop(sent(engine, &members, 0));
    }
    let early = sent(engine, &members, 0);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(7.0, 200.0, 2)],
        "a count under a time limit keeps each send to its limit"
    );
    let next = applied(&counting(2, None, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "none of the copy"
    );
    thread::sleep(Duration::from_millis(2));
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "the sends since");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "the end of a copied send takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// A push that sets a time limit on a load limit's count leaves the load
/// limit's sends as they stand. The count under the limit is a copy, and no
/// end is taken under a time limit: the load limit reads a send in flight
/// at the push, and reads it on past its end, to the limit.
#[test]
fn a_push_that_sets_a_time_limit_leaves_the_load_limits_sends_as_they_stand() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, Some(60_000), None));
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
        [(1.0, 200.0, 2)],
        "no end is taken under a time limit"
    );
}

/// A push that lifts the time limit of a load limit's count goes on where it
/// leaves a whole count under no time limit behind: another profile's,
/// which took every send and each end. The load limit's count goes on with
/// that one: the load limit reads a send in flight at the push, and the
/// send's end takes it out.
#[test]
fn a_push_that_lifts_a_time_limit_goes_on_with_a_whole_count_left() {
    let mut standing = counting(1, Some(60_000), None);
    let other = stock("least_load").profiles.get("least_load").cloned();
    let mut other = other.expect("the preset's profile");
    other.sent_report_delay_ms = Some(30_000);
    standing.profiles.insert("a_other".to_owned(), other);
    let engine = hosted(&standing);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, None));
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

/// A push that turns the first load limit on takes over a count whose sends
/// took no end: which of them ended is known to nobody. The count reads
/// each as ended, so the load limits read the sends from the push on, under
/// workers with no report. A send in flight at the push is not read, and
/// its end takes nothing.
#[test]
fn a_push_that_turns_the_first_load_limit_on_reads_the_sends_from_the_push_on() {
    let mut plain = stock("least_load");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..6 {
        drop(sent(engine, &members, 0));
    }
    let early = sent(engine, &members, 0);
    let next = applied(&admitting(stock("least_load"), 2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "none of the sends ahead of the push"
    );
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "the sends since");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "the end of a send ahead of the push takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// A send decided ahead of its worker's leave and made while the worker
/// is away, whose request ends behind that worker's return. No row that
/// stands took the send. The row that stands for the worker again counts
/// its ended sends behind the change's instant, so the end takes nothing
/// of the sends since, under a worker with no report.
#[test]
fn an_end_of_a_send_made_while_its_worker_was_away_takes_nothing_behind_the_return() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let placed = request(0, 0, WorkerLists::Single(members.lent()));
    let mut early = engine.place(&placed).expect("a placement");
    thread::sleep(Duration::from_millis(2));
    engine.forget(list[0].url());
    early.sent(Side::Single);
    engine.joined(list[0].url());
    thread::sleep(Duration::from_millis(2));
    let late = sent(engine, &members, 0);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)], "the send since");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the end of a send made while the worker was away takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 100.0, 1)]);
}

/// A send decided ahead of a push that turns the first load limit on, and
/// sent behind it. Its place held no lease under the document before, and
/// its placement states its send to the document that stands by then.
/// Each count of that document records it whole, and the placement tells
/// them its end: the load limit reads it from its dispatch to its
/// request's end, and its worker's next report finds nothing of it left.
#[test]
fn a_send_decided_ahead_of_the_first_load_limit_and_sent_behind_it_leaves_at_its_end() {
    let mut plain = stock("least_load");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut early = decided(engine, &members);
    assert!(early.owes_events(), "a send is owed, under no lease");
    let next = applied(&admitting(stock("least_load"), 2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "ahead of its end"
    );
    let late = sent(engine, &members, 0);
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "its end takes it, and the send since reads whole"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)], "both ended");
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "its worker's report finds nothing of it"
    );
}

/// A send under a lease, decided ahead of a push that lifts its count's
/// time limit and sent behind it. The next count's rows are a copy,
/// which takes ends from the next document's leases on: the send joins
/// its row's ended sends at its dispatch, and reads as nothing on the
/// load limit, ahead of its end and behind it.
#[test]
fn a_send_decided_ahead_of_a_lifted_time_limit_and_sent_behind_it_reads_as_nothing() {
    let engine = hosted(&counting(1, Some(60_000), None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut early = decided(engine, &members);
    let next = applied(&counting(2, None, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "ahead of its end"
    );
    let late = sent(engine, &members, 0);
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "behind it: the send since"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// Between two documents that state a load limit under two report delays, a
/// send decided under the first and sent under the second counts on the
/// count that goes on, and its end takes it out.
#[test]
fn a_send_decided_under_another_report_delay_and_sent_behind_the_push_counts_and_ends() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut early = decided(engine, &members);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "it counts");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// Between two documents that both state a load limit, a send decided under
/// the first and sent under the second still counts, and its end takes
/// it out: the count took every end until the push, and takes them on.
#[test]
fn a_send_decided_under_one_line_and_sent_under_the_next_counts_and_ends() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut early = decided(engine, &members);
    let next = applied(&admitting(stock("round_robin"), 2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "it counts");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// A send told to the engine that stood while a push does its own work:
/// behind the next engine's take-over of the counts and ahead of the
/// store that puts its document in force. No word ends it. The push's
/// last step reads the count's held sends as ended once more, so the
/// load limit reads nothing of it, under a worker with no report.
#[test]
fn a_send_told_while_a_push_takes_over_reads_as_nothing() {
    let mut plain = stock("least_load");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    // The count holds a row of the worker ahead of the push.
    drop(sent(engine, &members, 0));
    let mut early = decided(engine, &members);
    // The next document's engine keeps the standing count and takes the
    // counts over, as a push has it do first, and the send is told to
    // the engine that still stands.
    let mut next = applied(&admitting(stock("least_load"), 2, sends_alone(100)));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    early.sent(Side::Single);
    let row = Candidate {
        id: WorkerId::from_address(list[0].url()),
        ..Candidate::default()
    };
    let flying = || {
        let count = &next.engine().sent_credits[0];
        count.pass(&RequestFacts::default()).flying(&row).requests
    };
    assert_eq!(flying(), 1, "the take-over read the row ahead of the send");
    next.engine().succeed_again(standing.spec.engine(), None);
    assert_eq!(flying(), 0, "the push's last step reads it as ended");
    drop(early);
}

/// A store's word of membership states its instant to the counts of
/// sends, as a gateway's word does: the worker it names is noted beside
/// that instant, with a row or with none. So the end of a send decided
/// ahead of the word, which no row took, takes nothing of the row that
/// stands for the worker behind it.
#[test]
fn a_stores_word_of_membership_states_its_instant_to_the_counts() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let id = WorkerId::from_address(list[0].url());
    let document = engine.document.load_full();
    let lease = |issued_micros| Lease {
        generation: document.spec.generation(),
        issued_micros,
        tokens: 1,
        ..Lease::default()
    };
    thread::sleep(Duration::from_millis(2));
    let early = lease(engine.clock.micros(Instant::now()));
    thread::sleep(Duration::from_millis(2));
    engine.on_membership(&Membership::Removed(id));
    thread::sleep(Duration::from_millis(2));
    let count = &document.spec.engine().sent_credits[0];
    let target = Target {
        id,
        ..Target::default()
    };
    let later = lease(engine.clock.micros(Instant::now()));
    count.dispatched(&later, &target, Side::Single, 0, || true);
    count.send_ended(0, (id, 0), &early, Side::Single, 0);
    let row = Candidate {
        id,
        ..Candidate::default()
    };
    let flying = count.pass(&RequestFacts::default()).flying(&row).requests;
    assert_eq!(flying, 1, "the row's own send stands");
}

/// What the first count of `spec`'s engine reads of the sends in flight
/// to the first rank of the worker at `url(at)`, as a load limit reads it.
fn flying_at(spec: &AppliedSpec, at: usize) -> u32 {
    let row = Candidate {
        id: WorkerId::from_address(&url(at)),
        ..Candidate::default()
    };
    let count = &spec.engine().sent_credits[0];
    count.pass(&RequestFacts::default()).flying(&row).requests
}

/// What the first count of `spec`'s engine holds of sends to the first
/// rank of the worker at `url(at)`, as a stage that reads it whole.
fn held_at(spec: &AppliedSpec, at: usize) -> u32 {
    let row = Candidate {
        id: WorkerId::from_address(&url(at)),
        ..Candidate::default()
    };
    let count = &spec.engine().sent_credits[0];
    count.read(&RequestFacts::default(), &row).requests
}

/// A push that lifts the count's time limit copies each row where the
/// next engine takes over, and once more as its last step: the second
/// copy holds each send the standing count took, for the stages that
/// read the count whole. The copy takes ends from the next document's
/// leases alone, so its load limits read none of the sends it holds, whatever
/// the engine that stood is told around that step: an end and two sends
/// ahead of it, and an end behind it and ahead of the store.
#[test]
fn a_copy_reads_no_word_told_around_a_pushs_last_step() {
    let engine = hosted(&counting(1, Some(60_000), None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let [ended, flies] = [sent(engine, &members, 0), sent(engine, &members, 0)];
    let mut next = applied(&counting(2, None, None));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    // Told to the engine that still stands: an end and two sends.
    drop(ended);
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    assert_eq!(held_at(&next, 0), 2, "the copy as the take-over read it");
    next.engine().succeed_again(standing.spec.engine(), None);
    assert_eq!(held_at(&next, 0), 4, "each send the standing count took");
    assert_eq!(flying_at(&next, 0), 0, "a load limit reads none of them");
    // An end told behind the last step: the copy's row never hears it.
    drop(flies);
    assert_eq!(flying_at(&next, 0), 0, "and no end is missed");
    drop(late);
}

/// A push under the count's own settings goes on with the standing
/// count: the next engine holds that count itself, and no map is taken
/// over. A rank's first send told to the engine that stood while the
/// push does its work enters the one map. The next engine's load limit counts
/// it at once, and the send's end takes its own part.
#[test]
fn a_rank_first_heard_while_a_push_does_its_work_enters_the_one_map() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let mut next = applied(&admitting(stock("round_robin"), 2, sends_alone(100)));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    // The worker's first send, told to the engine that still stands.
    let first = sent(engine, &members, 0);
    assert_eq!(flying_at(&next, 0), 1, "the one map holds the rank");
    next.engine().succeed_again(standing.spec.engine(), None);
    assert_eq!(flying_at(&next, 0), 1, "behind the last step too");
    drop(first);
    assert_eq!(flying_at(&next, 0), 0, "its end takes its own part");
}

/// The second take-over brings back a row that the standing count holds
/// under an id that stands no more: a worker left the registry between
/// its decision and its send. The list told behind that take-over drops
/// the row again, so a copy does not hold the rank once the push
/// returns. A count under the standing count's settings is that count
/// itself and takes nothing over.
#[test]
fn a_row_under_an_id_that_stands_no_more_is_dropped_at_a_pushs_last_step() {
    let engine = hosted(&admitting(stock("least_load"), 1, sends_alone(100)));
    let live = registry(2);
    engine.set_registry(handed(&live));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut late = decided(engine, &members);
    let gone = usize::from(late.worker.url() == url(1));
    remove(&live, gone);
    late.sent(Side::Single);
    let standing = engine.document.load_full();
    assert_eq!(flying_at(&standing.spec, gone), 1, "the rank is entered");
    // The later document's count stands under a time limit: it is built
    // new, and takes a copy.
    let later = applied(&counting(2, Some(60_000), None));
    let pushed = engine.apply(later);
    pushed.expect("a number above the standing one");
    let document = engine.document.load_full();
    let row = Candidate {
        id: WorkerId::from_address(&url(gone)),
        ..Candidate::default()
    };
    let count = &document.spec.engine().sent_credits[0];
    assert!(!Arc::ptr_eq(count, &standing.spec.engine().sent_credits[0]));
    assert_eq!(
        count.read(&RequestFacts::default(), &row).requests,
        0,
        "the list dropped the row behind the second copy"
    );
    drop(late);
}

/// A push tells each worker that stands as joined to the stages built
/// new. That is no change of membership, and no count hears it: a count
/// under the standing count's settings is that count itself. So a send
/// decided ahead of the push and sent behind its store, to a rank the
/// count held no row of, lays a row that counts its ended sends behind
/// the worker's true last change: its end takes its own part, under a
/// worker with no report.
#[test]
fn a_send_decided_ahead_of_a_push_ends_on_the_row_it_lays_behind_it() {
    let engine = hosted(&admitting(stock("least_load"), 1, sends_alone(100)));
    engine.set_registry(handed(&registry(1)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    thread::sleep(Duration::from_millis(2));
    let mut early = decided(engine, &members);
    thread::sleep(Duration::from_millis(2));
    // The later document's profile has another text: it is built anew,
    // and its count goes on.
    let mut later = stock("least_load");
    let profile = later.profiles.get_mut("least_load");
    profile.expect("the preset's profile").filter.reverse();
    let pushed = engine.apply(applied(&admitting(later, 2, sends_alone(100))));
    pushed.expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)], "it counts");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 100.0, 1)],
        "its end takes its own part"
    );
}

/// A push that builds a profile anew under its count's settings goes
/// on with the standing count: no reader of the count is kept, and the
/// next engine still holds the standing count itself. So a rank's first
/// send that the engine that stood is told behind the push's last step
/// is counted by the next engine's load limit, and the end of that send takes
/// its own part: a later send to the rank stands whole.
#[test]
fn a_rank_first_heard_behind_a_pushs_last_step_is_counted_and_ends_on_its_own_row() {
    let engine = hosted(&admitting(stock("least_load"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    // The later document's profile has another text: it is built anew.
    let mut later = stock("least_load");
    let profile = later.profiles.get_mut("least_load");
    profile.expect("the preset's profile").filter.reverse();
    let mut next = applied(&admitting(later, 2, sends_alone(100)));
    let standing = engine.document.load_full();
    // The push's own steps on the counts: the keep, the take-over, and
    // the take-over once more as its last step.
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    next.engine().succeed_again(standing.spec.engine(), None);
    // The worker's first send, told to the engine that still stands.
    let early = sent(engine, &members, 0);
    assert_eq!(
        flying_at(&next, 0),
        1,
        "the next engine's load limit counts it"
    );
    // A later send to the rank, told to the next engine's count, and the
    // early send's end.
    let target = Target {
        id: WorkerId::from_address(list[0].url()),
        ..Target::default()
    };
    let late = Lease {
        generation: 2,
        issued_micros: engine.clock.micros(Instant::now()),
        tokens: 1,
        ..Lease::default()
    };
    let count = &next.engine().sent_credits[0];
    count.dispatched(&late, &target, Side::Single, 0, || true);
    assert_eq!(flying_at(&next, 0), 2, "both sends");
    drop(early);
    assert_eq!(flying_at(&next, 0), 1, "the later send stands whole");
}
