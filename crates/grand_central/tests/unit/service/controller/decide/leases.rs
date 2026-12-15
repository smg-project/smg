//! In `two_queued` the first two leases are on file when the answers queue.
//! The third belongs to a separate job and must survive the stream's drop.
//! A stopped send or stream drop hands back the affected leases. With one decider,
//! the decider may apply a release as it finishes work, or the next read may.

use super::*;
use crate::tracking::lease::Dispatch;

/// A gateway can stall past renewal, so the fence must still show the decision's term at send.
#[tokio::test]
async fn a_decision_leaves_as_busy_once_the_fence_no_longer_shows_its_term() {
    let (step, at_read, release) = hold();
    let mut bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = two_queued(&bed, at_read, &release).await;
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    let first = next().await;
    assert_eq!(
        (busy(&first), first.request_id.as_slice(), first.term),
        (Reason::NotLeader, &[1][..], 1)
    );
    assert!(bed.elector.release().expect("the release"));
    bed.takes(2);
    let second = next().await;
    assert_eq!(
        (busy(&second), second.request_id.as_slice(), second.term),
        (Reason::NotLeader, &[2][..], 2)
    );
    assert_eq!(bed.busied(Reason::NotLeader), 2);
}

/// With the decider idle, a term mismatch releases the lease at send and notifies its engine once.
#[tokio::test]
async fn a_decision_stopped_for_the_fence_gives_its_lease_up_at_the_send() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.live(gateway), 3);
    assert_eq!(*heard.lock(), [(id(1), None), (id(2), None), (id(3), None)]);
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    let first = next().await;
    let lease = lease_of(&first);
    assert_eq!((first.term, lease.term, lease.id), (1, 1, id(1)));
    assert_eq!(store.live(gateway), 3);
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    let second = next().await;
    assert_eq!(
        (busy(&second), second.request_id.as_slice(), second.term),
        (Reason::NotLeader, &[2][..], 1)
    );
    settled(|| store.get(gateway, LeaseId(id(2))).is_none()).await;
    assert_eq!(store.live(gateway), 2);
    let abandoned = (id(2), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [abandoned]);
}

/// `again` assumes the old stream ended. The send fence checks only term and dispatch span.
#[tokio::test]
async fn an_answer_queued_before_its_request_is_asked_again_leaves_with_the_ended_lease() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.live(gateway), 3);
    // A retry cannot recall a sent answer, but its ended lease cannot authorize dispatch.
    let mut repeat = frame(1, 1);
    repeat.again = true;
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(repeat).expect("a frame the record holds"),
        gateway,
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    let anew = timeout(PATIENCE, answers.recv()).await;
    let leased = matches!(anew, Ok(Some(Decided::Decision { lease: Some(_), .. })));
    assert!(leased, "{anew:?}");
    // The engine must hear of abandonment before the replacement lease.
    let ended = (id(1), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [ended, (id(4), None)]);
    assert!(store.get(gateway, LeaseId(id(1))).is_none());
    assert_eq!(store.live(gateway), 3);
    let first = match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    let lease = lease_of(&first);
    assert_eq!((first.request_id.as_slice(), lease.id), (&[1][..], id(1)));
    assert!(store.get(gateway, LeaseId(id(1))).is_none());
    assert_eq!(store.live(gateway), 3);
}

/// A gateway reads its answer, reports the dispatch and ends the stream. Asking again then ends no lease.
#[tokio::test]
async fn a_request_asked_again_after_its_dispatch_keeps_its_lease() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    let first = match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    assert_eq!(first.request_id.as_slice(), &[1][..]);
    let sent = LeaseId(lease_of(&first).id);
    let store: &MemoryStore = bed.store.as_ref();
    assert!(store.dispatched(gateway, sent, Dispatch::default(), bed.now()));
    drop(stream);
    let mut repeat = frame(1, 1);
    repeat.again = true;
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(repeat).expect("a frame the record holds"),
        gateway,
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    let anew = timeout(PATIENCE, answers.recv()).await;
    let leased = matches!(anew, Ok(Some(Decided::Decision { lease: Some(_), .. })));
    assert!(leased, "{anew:?}");
    // Only the unread lease of request 2 ends: the engine hears nothing of the dispatched one.
    let abandoned = (id(2), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [abandoned, (id(4), None)]);
    assert!(store.get(gateway, sent).is_some());
    assert_eq!(store.live(gateway), 3);
    let again = [0, 1].map(|ended| bed.count(DecideCounter::AskedAgain(ended)));
    assert_eq!(again, [1, 0]);
}

/// On drop the engine must hear of each unread lease's abandonment exactly once.
#[tokio::test]
async fn a_stream_that_ends_gives_up_the_leases_of_the_decisions_in_its_queue() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.live(gateway), 3);
    drop(stream);
    settled(|| store.live(gateway) == 1).await;
    let abandoned = |count| (id(count), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [abandoned(1), abandoned(2)]);
    assert!(store.get(gateway, LeaseId(id(3))).is_some());
    assert_eq!(bed.count(DecideCounter::StreamGone), 2);
}

/// Apply releases from stream drop before looking for the earlier lease on a retry.
#[tokio::test]
async fn a_request_asked_again_behind_its_streams_end_finds_no_lease_to_end() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    drop(stream);
    let mut repeat = frame(1, 1);
    repeat.again = true;
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(repeat).expect("a frame the record holds"),
        gateway,
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    let anew = timeout(PATIENCE, answers.recv()).await;
    assert!(matches!(anew, Ok(Some(_))), "{anew:?}");
    let abandoned = |count| (id(count), Some(ReleaseReason::Abandoned));
    let told = [abandoned(1), abandoned(2), (id(4), None)];
    assert_eq!(heard.lock()[3..], told);
    // The repeat found no lease that waits: `none` is counted, not `ended`.
    let again = [0, 1].map(|lease| bed.count(DecideCounter::AskedAgain(lease)));
    assert_eq!(again, [1, 0]);
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.live(gateway), 2);
}

/// Drop returns the stream's hand, applying releases even on idle files watched by a decider.
#[tokio::test]
async fn a_stream_that_ends_at_a_watched_file_applies_its_releases_as_it_leaves() {
    let (step, at_read, release) = hold();
    let bed = bed_with((2, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, stream) = two_queued(&bed, at_read, &release).await;
    // With multiple deciders, live leases keep a file watched and releases normally wait
    // for its decider. The watch can predate the third job, so wait for that job to finish.
    let store = Arc::clone(&bed.store);
    settled(|| store.watches() == 1 && store.working() == 0).await;
    let issued: Vec<u64> = heard.lock().iter().map(|&(id, _)| id).collect();
    assert_eq!(issued.len(), 3);
    drop(stream);
    let abandoned = Some(ReleaseReason::Abandoned);
    let told = [(issued[0], abandoned), (issued[1], abandoned)];
    assert_eq!(heard.lock()[3..], told);
}

/// A lease needs 1 ms left at send. Delay after the decision does not raise `BudgetOutlasted`.
#[tokio::test]
async fn a_decision_sent_past_its_leases_span_leaves_as_busy_and_gives_the_lease_up() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    bed.at(DISPATCH_TTL - MS);
    let first = next().await;
    let lease = lease_of(&first);
    assert_eq!((lease.id, lease.dispatch_ttl_ms), (id(1), 1));
    bed.at(DISPATCH_TTL - MS + Duration::from_micros(1));
    let second = next().await;
    assert_eq!(
        (busy(&second), second.request_id.as_slice(), second.term),
        (Reason::BudgetGoneOnArrival, &[2][..], 1)
    );
    let store: &MemoryStore = bed.store.as_ref();
    settled(|| store.get(gateway, LeaseId(id(2))).is_none()).await;
    assert_eq!(store.live(gateway), 2);
    let late = (id(2), Some(ReleaseReason::LateDecision));
    assert_eq!(heard.lock()[3..], [late]);
    assert_eq!(bed.busied(Reason::BudgetGoneOnArrival), 1);
    assert_eq!(bed.count(DecideCounter::BudgetOutlasted), 0);
}

/// Under a sessions rule, applying the late release removes the new key's claim.
#[tokio::test]
async fn a_decision_sent_with_under_a_millisecond_of_its_span_takes_its_keys_claim_back() {
    use crate::engine::sticky_sessions::SessionVerdict;
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let ruled = bed.store.apply(preset("manual", 2));
    ruled.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let keyed = |id: u8| {
        let mut frame = frame(id, 1);
        let facts = frame.facts.as_mut();
        facts.expect("the case's frame has facts").session_key = Some(proto::Identity {
            form: Some(Form::Hash(u64::from(id))),
        });
        frame
    };
    let (_frames, mut stream) = two_queued_of(&bed, at_read, &release, keyed).await;
    let gateway = told(NAME).gateway();
    let store: &MemoryStore = bed.store.as_ref();
    let filed = |count: u64| {
        let filed = store.get(gateway, LeaseId(1 << 32 | count));
        filed.expect("the lease is on file").lease
    };
    let (first, second) = (filed(1), filed(2));
    let pins = |session| pins_of(&bed.store, session);
    let claim = |verdict: SessionVerdict| {
        let SessionVerdict::Claimed(worker) = verdict else {
            panic!("a new key's decision claims its worker: {verdict:?}");
        };
        Some([worker, WorkerId(0)])
    };
    let claims = (claim(first.session_verdict), claim(second.session_verdict));
    assert_eq!((pins(first.session), pins(second.session)), claims);
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    bed.at(DISPATCH_TTL - MS);
    assert_eq!(lease_of(&next().await).id, first.id.0);
    bed.at(DISPATCH_TTL - MS + Duration::from_micros(1));
    assert_eq!(busy(&next().await), Reason::BudgetGoneOnArrival);
    settled(|| store.get(gateway, second.id).is_none()).await;
    assert_eq!(pins(first.session), claims.0, "a millisecond left");
    assert_eq!(pins(second.session), Some([WorkerId(0); 2]), "given up");
}
