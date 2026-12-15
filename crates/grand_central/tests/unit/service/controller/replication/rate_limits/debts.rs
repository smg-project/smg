//! What a hand-off waits for while the leader's replay moves a copy's debt.

use super::*;

/// A policy's copy points on, and the limits return in two copies before its replacement.
#[test]
fn each_copy_of_a_returned_policy_inherits_the_wait_of_the_pointer_it_replaces() {
    let leader = Leader::leading();
    let mut feed = leader.feed(Position { seq: 5, term: 1 }, RING);
    feed.place.seq = 9;
    feed.baseline(10, [11].into_iter(), &[], true);
    feed.owe(11, [(11, 13)]);
    feed.baseline(12, [13, 14].into_iter(), &[], true);
    feed.place.seq = 14;
    feed.ack(13);
    assert_eq!(feed.owed, vec![(12, 14)]);
    assert_eq!(feed.said.load(Ordering::Relaxed), 11);
    feed.ack(14);
    assert!(feed.owed.is_empty());
    assert_eq!(feed.said.load(Ordering::Relaxed), 14);
}

#[test]
fn a_policy_without_limits_releases_the_sample_of_the_one_before() {
    let leader = Leader::leading();
    let source = source(&leader);
    let documents = Arc::clone(source.documents.as_ref().expect("the door"));
    let sample = source
        .sample(leader.term, leader.at, true, || leader.at)
        .expect("a sample");
    drop(sample);
    source.release_old_samples();
    assert!(source.samples.lock().is_some(), "its policy still runs");
    documents
        .apply(PLAIN.into(), Format::Yaml)
        .expect("a policy with no limit");
    source.release_old_samples();
    assert!(source.samples.lock().is_none(), "no stream holds it");
}

#[test]
fn a_redial_reporting_a_copy_behind_its_place_that_it_lacks_is_restored_not_credited() {
    // The copies' places, what the standby reports installed at its place 100, and
    // whether the leader restores it: replay never sends a copy at or behind the place.
    type Row = (&'static [u64], &'static [u64], bool);
    let cases: [Row; 7] = [
        (&[90, 95], &[100, 100], false),
        (&[90, 95], &[0, 100], true),
        (&[90, 95], &[100, 0], true),
        (&[90, 95], &[80, 100], true),
        (&[90, 95], &[], false),
        (&[90, 120], &[100, 0], false),
        (&[90, 120], &[0, 0], true),
    ];
    let leader = Leader::leading();
    for (copies, installed, restores) in cases {
        let mut feed = leader.feed(Position { seq: 100, term: 1 }, RING);
        assert!(matches!(feed.restore, Restore::No), "{copies:?}");
        feed.takes_copies(copies.iter().copied(), installed);
        let credit = feed.said.load(Ordering::Relaxed);
        if restores {
            assert_eq!(
                resync(&mut feed, leader.at),
                Why::Uncovered,
                "{copies:?} {installed:?}"
            );
            assert_eq!(credit, 0, "{copies:?} {installed:?}");
        } else {
            assert!(
                matches!(feed.restore, Restore::No),
                "{copies:?} {installed:?}"
            );
        }
    }
}

/// A policy landing in the replay window releases the sample, and a copy waits for the next.
#[test]
fn a_negotiated_stream_idles_where_the_sample_of_a_limits_entry_is_gone() {
    let leader = Leader::leading();
    let source = source(&leader);
    let mut feed = follows_from(&source, &leader, START, true);
    batch(feed.look(leader.at));
    let at = leader.at + BEAT;
    assert!(passes(&leader.store, 7, 0, at));
    let wake = source
        .sample(leader.term, at, false, || at)
        .expect("a sample")
        .wake(at + BEAT);
    *source.samples.lock() = None;
    let placed = feed.place;
    let step = feed.replay(at, wake, || at);
    assert!(matches!(step, Step::Idle), "{step:?}");
    assert_eq!(feed.place, placed);
    let set = source
        .sample(leader.term, at, false, || at)
        .expect("the next sample");
    let live = batch(feed.replay(at, set.wake(at + BEAT), || at));
    assert_eq!(
        live.first_seq,
        placed.seq + 1,
        "the pending copy goes first"
    );
    assert!(!live.events.is_empty());
    assert_eq!(copies(&live).len(), live.events.len());
}

/// The policy removing the limits, replaced before replay sends it, lands with its replacement.
#[test]
fn a_removal_sent_without_its_document_lands_with_the_policy_that_carries_it() {
    let leader = Leader::leading();
    let source = source(&leader);
    let documents = Arc::clone(source.documents.as_ref().expect("the door"));
    let mut feed = follows_from(&source, &leader, START, true);
    batch(feed.look(leader.at));
    feed.ack(feed.place.seq);
    documents
        .apply(PLAIN.into(), Format::Yaml)
        .expect("the limits removed");
    let removal = leader.log.head().seq;
    documents
        .apply(PLAIN.replace("random", "round-robin").into(), Format::Yaml)
        .expect("another policy with no limit");
    feed.backlog = 1;
    let pointer = batch(feed.look(leader.at));
    assert_eq!((pointer.first_seq, pointer.events.len()), (removal, 1));
    assert!(matches!(
        &pointer.events[0].event,
        Some(Sent::Generation(told)) if told.document.is_none()
    ));
    feed.ack(removal);
    assert_eq!(
        feed.said.load(Ordering::Relaxed),
        removal - 1,
        "the standby still runs the limits"
    );
    let replacement = batch(feed.look(leader.at));
    assert!(matches!(
        &replacement.events[0].event,
        Some(Sent::Generation(told)) if told.document.is_some()
    ));
    feed.ack(removal + 1);
    assert_eq!(feed.said.load(Ordering::Relaxed), removal + 1);
}

/// With no limits left, a hand-off waits for the latest policy only where the standby may run removed ones.
#[test]
fn a_removal_sent_with_its_document_lands_at_its_own_place() {
    // Whether replay sends the removal with its document (none: a redial at the removal),
    // and whether its acknowledgement lands it.
    type Reached = (&'static str, Option<bool>, bool);
    let cases: [Reached; 3] = [
        ("with its document", Some(true), true),
        ("without its document", Some(false), false),
        ("a redial", None, false),
    ];
    let leader = Leader::leading();
    let source = source(&leader);
    let documents = Arc::clone(source.documents.as_ref().expect("the door"));
    let before = leader.log.head();
    documents
        .apply(PLAIN.into(), Format::Yaml)
        .expect("the limits removed");
    let removal = leader.log.head();
    documents
        .apply(PLAIN.replace("random", "round-robin").into(), Format::Yaml)
        .expect("another policy with no limit");
    assert_eq!(leader.log.spending_through(), Some(removal.seq + 1));
    for (how, sent, lands) in cases {
        let place = if sent.is_some() { before } else { removal };
        // A replayed row joins without copies: the join's own debt would hide the row's.
        let mut feed = follows_from(&source, &leader, place, sent.is_none());
        if let Some(document) = sent {
            feed.baseline(removal.seq, std::iter::empty(), &[], document);
        }
        feed.place = removal;
        feed.ack(removal.seq);
        let said = feed.said.load(Ordering::Relaxed);
        assert_eq!(said == removal.seq, lands, "{how}: {said}");
    }
}

/// A policy's document lands at its place where the sample counted it or no limit runs from there.
#[test]
fn a_document_replaced_past_the_door_lands_where_no_limit_runs_from_it_on() {
    let limited = POLICY.replace("requests_per_minute: 1", "requests_per_minute: 2");
    for (how, managed, lands) in [
        ("limits", limited.as_str(), false),
        ("no limit", PLAIN, true),
    ] {
        let leader = Leader::leading();
        let source = source(&leader);
        let documents = Arc::clone(source.documents.as_ref().expect("the door"));
        let mut feed = follows_from(&source, &leader, START, true);
        batch(feed.look(leader.at));
        feed.ack(feed.place.seq);
        documents
            .apply(managed.into(), Format::Yaml)
            .expect("the door's policy");
        let at = leader.log.head().seq;
        // The door still holds its document: the store's policy moved past it.
        let past = leader.store.snapshot().spec().generation() + 1;
        leader
            .store
            .apply(preset("random", past))
            .expect("a policy with no limit");
        feed.backlog = 1;
        let sent = batch(feed.look(leader.at));
        assert_eq!((sent.first_seq, sent.events.len()), (at, 1));
        assert!(matches!(
            &sent.events[0].event,
            Some(Sent::Generation(told)) if told.document.is_some()
        ));
        feed.ack(at);
        let said = feed.said.load(Ordering::Relaxed);
        assert_eq!(said == at, lands, "{how}: {said}");
    }
}
