//! A queued decision's lease: at the send, at its request asked again, and at the stream's end.

use super::*;

/// A decision waits in its stream's queue for as long as its gateway
/// reads nothing, so the fence is read where one is sent, and the term
/// it must show is the decision's own. One made inside the renew
/// deadline and sent past it leaves as `Busy` for the leader that is
/// elsewhere, and so does one sent once the replica leads under the
/// next term. Each is counted at that reason.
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
    // The clock passes the renew deadline before the stream is polled
    // again: the fence shows no term.
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    let first = next().await;
    assert_eq!(
        (busy(&first), first.request_id.as_slice(), first.term),
        (Reason::NotLeader, &[1][..], 1)
    );
    // The replica gives its lease up and takes it again under term 2:
    // the fence shows a term, and not the second decision's.
    assert!(bed.elector.release().expect("the release"));
    bed.takes(2);
    let second = next().await;
    assert_eq!(
        (busy(&second), second.request_id.as_slice(), second.term),
        (Reason::NotLeader, &[2][..], 2)
    );
    assert_eq!(bed.busied(Reason::NotLeader), 2);
}

/// A decision its stream stops for the fence keeps no lease. A lease
/// stands on file while its decision waits in the queue, its engine
/// told of the issue, and a decision that leaves keeps its own. The
/// stream that stops one hands its lease's release where it would send
/// it. With no decider at work the lease is off the file at that send,
/// the engine that issued it told once, as of a lease whose answer
/// never left.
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
    // Two leases of the stream's decisions and the case's own.
    assert_eq!(store.live(gateway), 3);
    assert_eq!(*heard.lock(), [(id(1), None), (id(2), None), (id(3), None)]);
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    // The first leaves under the open fence, its lease under its term,
    // and the lease stands.
    let first = next().await;
    let lease = lease_of(&first);
    assert_eq!((first.term, lease.term, lease.id), (1, 1, id(1)));
    assert_eq!(store.live(gateway), 3);
    // The clock passes the renew deadline before the second is sent:
    // the fence shows no term.
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    let second = next().await;
    assert_eq!(
        (busy(&second), second.request_id.as_slice(), second.term),
        (Reason::NotLeader, &[2][..], 1)
    );
    // The lease's release was handed at the send: its file's decider
    // applies it as it leaves its work, or this read does.
    settled(|| store.get(gateway, LeaseId(id(2))).is_none()).await;
    assert_eq!(store.live(gateway), 2);
    let abandoned = (id(2), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [abandoned]);
}

/// The word is for a request whose stream ended (the contract's field).
/// Said while the earlier answer waits in an open stream's queue, it
/// ends the lease all the same, and nothing holds that answer back: it
/// leaves with the ended lease, which no dispatch can name. The send's
/// fence reads the term and the span alone, and no read there could
/// call back an answer that left before the repeat was read.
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
    // Request 1 again, as on a second stream of its gateway, while the
    // answer to its first ask waits in the open stream's queue.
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
    // The word ended the first ask's lease, its engine told ahead of
    // the repeat's own lease: one lease of the request is on file.
    let ended = (id(1), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [ended, (id(4), None)]);
    assert!(store.get(gateway, LeaseId(id(1))).is_none());
    assert_eq!(store.live(gateway), 3);
    // The queued answer leaves all the same, with the ended lease.
    let first = match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    let lease = lease_of(&first);
    assert_eq!((first.request_id.as_slice(), lease.id), (&[1][..], id(1)));
    assert!(store.get(gateway, LeaseId(id(1))).is_none());
    assert_eq!(store.live(gateway), 3);
}

/// A stream that ends gives up the lease of each decision still in
/// its queue: no gateway will read one. Both leave the file at the
/// stream's drop, and the engine that issued them is told once of
/// each, as of a lease whose answer never left. A lease that another
/// stream's decision holds stands.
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
    // Two leases of the stream's decisions and the case's own.
    assert_eq!(store.live(gateway), 3);
    drop(stream);
    // Their releases were handed at the drop: the file's decider
    // applies them as it leaves its work, or this read does.
    settled(|| store.live(gateway) == 1).await;
    let abandoned = |count| (id(count), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [abandoned(1), abandoned(2)]);
    assert!(store.get(gateway, LeaseId(id(3))).is_some());
    // Both answers are counted as dropped for a stream that is gone.
    assert_eq!(bed.counts().dropped_gone.load(Ordering::Relaxed), 2);
}

/// A request asked again behind its stream's end finds the lease of
/// its queued answer given up already. The stream's word is applied
/// ahead of the search: the engine hears of that lease once, the
/// repeat ends none, and one lease stands for the request.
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
    let again = bed.counts().again.each_ref();
    assert_eq!(again.map(|count| count.load(Ordering::Relaxed)), [1, 0]);
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.live(gateway), 2);
}

/// A stream's end gives its hand back, as a session's end does. With
/// more than one decider a file that holds a lease keeps its decider's
/// watch, and a hand leaves its frame there for that decider's next
/// look. The stream's last look applies it in place: the engine has
/// heard of both leases by the time the stream is gone.
#[tokio::test]
async fn a_stream_that_ends_at_a_watched_file_applies_its_releases_as_it_leaves() {
    let (step, at_read, release) = hold();
    let bed = bed_with((2, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, stream) = two_queued(&bed, at_read, &release).await;
    // Three leases stand on the decider's file, so it keeps its watch
    // there. The watch can start ahead of the case's own request: the
    // case goes on once the decider has left that work too.
    let store = Arc::clone(&bed.store);
    settled(|| store.watches() == 1 && store.working() == 0).await;
    let issued: Vec<u64> = heard.lock().iter().map(|&(id, _)| id).collect();
    assert_eq!(issued.len(), 3);
    drop(stream);
    let abandoned = Some(ReleaseReason::Abandoned);
    let told = [(issued[0], abandoned), (issued[1], abandoned)];
    assert_eq!(heard.lock()[3..], told);
}

/// A lease tells what its dispatch span has left where its stream
/// sends it, and under a millisecond is none to hand over. A decision
/// sent with a millisecond of the span left leaves with its lease,
/// which tells that millisecond. One sent a microsecond later leaves
/// as the `Busy` a late decision is told, its lease given up as a late
/// decision's. The count of decisions that ended while they were made
/// stands: this one was made in time.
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
    // The lease's release was handed at the send: its file's decider
    // applies it as it leaves its work, or this read does.
    settled(|| store.get(gateway, LeaseId(id(2))).is_none()).await;
    assert_eq!(store.live(gateway), 2);
    let late = (id(2), Some(ReleaseReason::LateDecision));
    assert_eq!(heard.lock()[3..], [late]);
    assert_eq!(bed.busied(Reason::BudgetGoneOnArrival), 1);
    assert_eq!(bed.counts().outlasted.load(Ordering::Relaxed), 0);
}

/// A decision sent with under a millisecond of its lease's dispatch span
/// left gives its key's claim back with the lease: that is no span to
/// hand over. Under a sessions rule the decisions of two new keys each
/// claimed a worker. The one sent with a millisecond left keeps its claim
/// for its dispatch. The one sent a microsecond later leaves as `Busy`.
/// Its stream hands its release to its file at the send, and its key
/// holds no pin once that release is applied.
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
    // Both decisions wait in the queue: each lease is on file, and each
    // key holds its decision's claim.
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
    // The lease's release was handed at the send: its file's decider
    // applies it as it leaves its work, or this read does.
    settled(|| store.get(gateway, second.id).is_none()).await;
    assert_eq!(pins(first.session), claims.0, "a millisecond left");
    assert_eq!(pins(second.session), Some([WorkerId(0); 2]), "given up");
}
