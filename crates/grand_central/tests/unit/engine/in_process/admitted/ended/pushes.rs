use super::*;

/// Use fresh lists because each retains what the spec built for it throughout its lifetime.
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
    // Reenter to release the thread's last cached spec.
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

#[test]
fn a_send_told_while_a_push_takes_over_reads_as_nothing() {
    let mut plain = stock("least_load");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    drop(sent(engine, &members, 0));
    let mut early = decided(engine, &members);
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

fn flying_at(spec: &AppliedSpec, at: usize) -> u32 {
    let row = Candidate {
        id: WorkerId::from_address(&url(at)),
        ..Candidate::default()
    };
    let count = &spec.engine().sent_credits[0];
    count.pass(&RequestFacts::default()).flying(&row).requests
}

fn held_at(spec: &AppliedSpec, at: usize) -> u32 {
    let row = Candidate {
        id: WorkerId::from_address(&url(at)),
        ..Candidate::default()
    };
    let count = &spec.engine().sent_credits[0];
    count.read(&RequestFacts::default(), &row).requests
}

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
    drop(ended);
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    assert_eq!(held_at(&next, 0), 2, "the copy as the take-over read it");
    next.engine().succeed_again(standing.spec.engine(), None);
    assert_eq!(held_at(&next, 0), 4, "each send the standing count took");
    assert_eq!(flying_at(&next, 0), 0, "a load limit reads none of them");
    drop(flies);
    assert_eq!(flying_at(&next, 0), 0, "and no end is missed");
    drop(late);
}

#[test]
fn a_rank_first_heard_while_a_push_does_its_work_enters_the_one_map() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let mut next = applied(&admitting(stock("round_robin"), 2, sends_alone(100)));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    let first = sent(engine, &members, 0);
    assert_eq!(flying_at(&next, 0), 1, "the one map holds the rank");
    next.engine().succeed_again(standing.spec.engine(), None);
    assert_eq!(flying_at(&next, 0), 1, "behind the last step too");
    drop(first);
    assert_eq!(flying_at(&next, 0), 0, "its end takes its own part");
}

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

#[test]
fn a_send_decided_ahead_of_a_push_ends_on_the_row_it_lays_behind_it() {
    let engine = hosted(&admitting(stock("least_load"), 1, sends_alone(100)));
    engine.set_registry(handed(&registry(1)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    thread::sleep(Duration::from_millis(2));
    let mut early = decided(engine, &members);
    thread::sleep(Duration::from_millis(2));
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

#[test]
fn a_rank_first_heard_behind_a_pushs_last_step_is_counted_and_ends_on_its_own_row() {
    let engine = hosted(&admitting(stock("least_load"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let mut later = stock("least_load");
    let profile = later.profiles.get_mut("least_load");
    profile.expect("the preset's profile").filter.reverse();
    let mut next = applied(&admitting(later, 2, sends_alone(100)));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    next.engine().succeed_again(standing.spec.engine(), None);
    let early = sent(engine, &members, 0);
    assert_eq!(
        flying_at(&next, 0),
        1,
        "the next engine's load limit counts it"
    );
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

#[test]
fn a_send_decided_ahead_of_a_report_only_load_limit_is_not_stranded_under_a_later_send_limit() {
    let report_only = |mut document: PolicySpec, number: u64, sample: u32| {
        let written = json!({
            "load_limits": { "single": [{ "limit": 100, "metrics": [{ "name": "load.queued" }] }] },
        });
        let admission: Admission =
            serde_json::from_value(written).expect("a well-formed admission");
        document.generation = number;
        document.explain.sample = sample;
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        document
    };
    for ttl_ms in [Some(60_000), None] {
        for gen2_sample in [0, 1] {
            let mut first = under(ttl_ms, None);
            first.generation = 1;
            first.explain.sample = 1;
            let engine = hosted(&first);
            let list = pool(2);
            let members = PublishedList::new(Arc::clone(&list));
            let mut early_done = decided(engine, &members);
            let mut early_late = decided(engine, &members);
            let second = applied(&report_only(under(None, None), 2, gen2_sample));
            engine
                .apply(second)
                .expect("a number above the standing one");
            asked(engine, &members);
            early_done.sent(Side::Single);
            early_late.sent(Side::Single);
            drop(early_done);
            drop(sent(engine, &members, 0));
            let in_flight = (gen2_sample != 0).then(|| sent(engine, &members, 0));
            let third = applied(&admitting(under(None, None), 3, sends_alone(100)));
            engine
                .apply(third)
                .expect("a number above the standing one");
            asked(engine, &members);
            swept(engine);
            assert_eq!(
                load_limits_of(engine),
                [(0.0, 200.0, 2)],
                "report-only gen 2 ends no sends, so gen 3 starts clear (ttl_ms={ttl_ms:?}, sample={gen2_sample})"
            );
            let live_gen3 = sent(engine, &members, 0);
            swept(engine);
            assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)]);
            drop(early_late);
            drop(in_flight);
            swept(engine);
            assert_eq!(
                load_limits_of(engine),
                [(1.0, 200.0, 2)],
                "completing earlier sends takes nothing (ttl_ms={ttl_ms:?}, sample={gen2_sample})"
            );
            drop(live_gen3);
            swept(engine);
            assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
        }
    }
}
