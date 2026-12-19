//! Lease accounting and delivery to the gateway and policy stages.

use super::*;

mod asked_again;
mod give_up;
mod marks;
mod unheard;

/// The decider queues the decision unbuilt, with the dispatch span left at its last read.
/// The stream recomputes that span when it sends, and builds the frame there.
#[tokio::test]
async fn a_decision_is_handed_to_its_stream_as_it_was_made_and_a_busy_as_its_frame() {
    let steps = [Duration::ZERO, Duration::ZERO, BUDGET].map(Step::At);
    let mut bed = leading(steps);
    assert_eq!(bed.submit(frame(1, 1)), None);
    let handed = timeout(PATIENCE, bed.answers.recv()).await;
    let Ok(Some(wire::Decided::Decision {
        id,
        term,
        decision,
        lease: Some(leased),
        encode: None,
        minted: None,
        would_refuse: None,
    })) = handed
    else {
        panic!("a decision as it was made, with its lease: {handed:?}");
    };
    assert_eq!((id.as_slice(), term), (&[1][..], 1));
    let first = decision.pick().and_then(|pick| pick.targets.first());
    let first = first.expect("a pick names a target");
    assert!(bed.workers.contains(&first.id), "{decision:?}");
    assert_eq!(leased.lease.id, LeaseId(1 << 32 | 1));
    assert_eq!(leased.left, DISPATCH_TTL);
    // The budget is gone when the decider takes the request, so it answers without a list.
    assert_eq!(bed.submit(frame(2, 2)), None);
    let handed = timeout(PATIENCE, bed.answers.recv()).await;
    let Ok(Some(wire::Decided::Frame(told))) = handed else {
        panic!("a Busy as its frame: {handed:?}");
    };
    assert_eq!(busy(&told), Reason::BudgetGoneOnArrival);
    assert_eq!(told.request_id, [2]);
}

/// In-flight counts here come from outstanding lease bookings.
#[tokio::test]
async fn a_decision_by_the_fewest_requests_reads_the_leases_the_decisions_before_it_left() {
    let mut document = PolicySpec::power_of_two(PowerOfTwoMetric::LeastRequests)
        .expect("a form of this build's preset");
    document.generation = 1;
    let mut bed = bed(Some(applied(&document)), true, (2, 8), []);
    let mut held = Vec::new();
    for round in 0..3u8 {
        let mut named = BTreeSet::new();
        for turn in 1..=3u8 {
            let id = round * 3 + turn;
            let answer = bed.ask(frame(id, u64::from(id))).await;
            named.insert(picked(&answer));
            held.push((picked(&answer), LeaseId(lease_of(&answer).id)));
        }
        assert_eq!(named.len(), 3, "round {round} named {named:?}");
    }
    let (freed, _) = held[0];
    for &(_, lease) in held.iter().filter(|(worker, _)| *worker == freed) {
        let ended = bed
            .store
            .released(GATEWAY, lease, None, ReleaseReason::ClientGone);
        assert!(ended, "{lease:?} was on file");
    }
    for id in 10..=12u8 {
        let answer = bed.ask(frame(id, u64::from(id))).await;
        assert_eq!(picked(&answer), freed, "request {id}");
    }
}

/// Reusing the seed reproduces the first pick if the release precedes the count read.
#[tokio::test]
async fn a_decision_reads_its_rows_behind_what_was_handed_ahead_of_it() {
    let mut document = PolicySpec::power_of_two(PowerOfTwoMetric::LeastRequests)
        .expect("a form of this build's preset");
    document.generation = 1;
    let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
    let first = bed.ask(frame(1, 7)).await;
    // Holding the clock read leaves the release for the busy decider.
    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    let hold = Step::Hold { reached, go: word };
    bed.script.steps.lock().push_back(hold);
    assert_eq!(bed.submit(frame(2, 7)), None);
    held.recv_timeout(PATIENCE)
        .expect("the decider reads the clock");
    let gone = Said::Released(None, ReleaseReason::ClientGone);
    let hand = Hand::new(GATEWAY);
    bed.store.hand(&hand, LeaseId(lease_of(&first).id), gone);
    let live = MemoryStore::live(&bed.store, GATEWAY);
    assert_eq!(live, 1, "the hand leaves the release to the decider");
    go.send(()).expect("the decider holds the other end");
    let second = bed.answer().await;
    assert_eq!(picked(&second), picked(&first), "no request stands there");
}

#[tokio::test]
async fn a_picks_answer_carries_the_lease_the_store_filed_under_the_fences_term() {
    let mut bed = leading([]);
    let answer = bed.ask(frame(7, 7)).await;
    let lease = *lease_of(&answer);
    assert_eq!(lease.id, 1 << 32 | 1, "the term over its first count");
    assert_eq!(
        (lease.term, lease.origin(), lease.kind(), lease.side()),
        (
            answer.term,
            proto::LeaseOrigin::Controller,
            proto::LeaseKind::Credit,
            proto::Side::Single
        )
    );
    assert_eq!(
        (lease.target_index, lease.generation, lease.session_key),
        (0, 1, 0)
    );
    assert_eq!(u128::from(lease.dispatch_ttl_ms), DISPATCH_TTL.as_millis());
    let store: &MemoryStore = bed.store.as_ref();
    let filed = store
        .get(GATEWAY, LeaseId(lease.id))
        .expect("the lease is on file");
    assert_eq!(
        (filed.target, filed.term, filed.state, filed.request),
        (picked(&answer), 1, LeaseState::ISSUED, fingerprint(&[7]))
    );
    assert_eq!(filed.dispatch_deadline, filed.issued_at + DISPATCH_TTL);
    assert_eq!(lease.tokens, 0, "a request that states no prompt");
    let mut prompted = frame(8, 8);
    let facts = prompted.facts.as_mut();
    let facts = facts.expect("the case's frame has facts");
    facts.prompt_tokens = 48;
    facts.session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(17)),
    });
    let next = bed.ask(prompted).await;
    assert_eq!(
        (lease_of(&next).id, lease_of(&next).tokens),
        (1 << 32 | 2, 48)
    );
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!((store.live(GATEWAY), store.live(OTHER)), (2, 0));
    // For a supplied session, the lease key must be nonzero and match on file and on the wire.
    let session = lease_of(&next).session_key;
    let filed = store.get(GATEWAY, LeaseId(1 << 32 | 2));
    let filed = filed.expect("the lease is on file").lease;
    assert_ne!(session, 0);
    assert_eq!(filed.session.get(), session);
}

/// An unsized dispatch costs the load stage's mean prompt size until the worker's next report.
#[tokio::test]
async fn a_dispatched_request_that_stated_no_size_is_priced_until_its_workers_next_report() {
    let mut bed = bed(Some(preset("least_load", 1)), true, (2, 8), []);
    // Sample before all sends at equal rates. Each busy worker has a quarter of a mean prompt.
    let at = bed.script.taken;
    let loads = ["w0", "w1", "w2"].iter().enumerate();
    let loads = loads.map(|(turn, name)| {
        let mut report = one_rank_load(if turn == 0 { 0 } else { 256 }, 0.1, 1_000.0);
        report.sampled_at = Some(at - Duration::from_millis(1));
        (format!("http://{name}:8000"), report)
    });
    bed.loads
        .send_replace(LoadSnapshot::from_loads_for_test(loads.collect()));
    // If missing size cost nothing, every pick would see the first worker as free.
    let mut named = Vec::new();
    for id in 1..=3u8 {
        let answer = bed.ask(frame(id, u64::from(id))).await;
        assert_eq!(
            lease_of(&answer).tokens,
            0,
            "the lease states what the request did"
        );
        named.push(picked(&answer));
        let frame = proto::Dispatched {
            lease_id: lease_of(&answer).id,
            target_index: 0,
            side: proto::Side::Single.into(),
            since_decision_micros: 250,
        };
        let hand = Hand::new(GATEWAY);
        lifecycle::dispatched(&bed.store, &hand, &frame, bed.script.taken)
            .expect("the frame reads");
    }
    assert_eq!(named[0], bed.workers[0], "the member with no work");
    let members: BTreeSet<WorkerId> = named.iter().copied().collect();
    assert_eq!(members.len(), 3, "each member took one request: {named:?}");
}

/// Closed-loop clients end their requests on one step and ask again within a fraction of a
/// millisecond, ahead of either dispatch's word. Each report still reads one request running, so
/// the leases on file add nothing: the second request reads the first in the count from its issue.
#[tokio::test]
async fn two_requests_asked_ahead_of_either_dispatch_go_to_two_workers_behind_a_report_of_one() {
    let mut bed = bed(Some(preset("least_load", 1)), true, (2, 8), []);
    // The first member waits on nothing, each other on a quarter of a mean prompt.
    let at = bed.script.taken;
    let loads = ["w0", "w1", "w2"].iter().enumerate();
    let loads = loads.map(|(turn, name)| {
        let mut report = one_rank_load(if turn == 0 { 0 } else { 256 }, 0.1, 1_000.0);
        report.loads[0].num_running_reqs = 1;
        report.sampled_at = Some(at - Duration::from_millis(1));
        (format!("http://{name}:8000"), report)
    });
    bed.loads
        .send_replace(LoadSnapshot::from_loads_for_test(loads.collect()));
    let first = picked(&bed.ask(frame(1, 1)).await);
    assert_eq!(first, bed.workers[0], "the member with no work");
    let second = picked(&bed.ask(frame(2, 2)).await);
    assert_ne!(second, first, "the second reads the first, sent or not");
}

#[tokio::test]
async fn an_answer_that_names_no_worker_or_does_not_leave_files_no_lease() {
    let mut bed = leading([]);
    let answer = bed.ask(frame_for("model-none", 1, 1)).await;
    assert!(matches!(outcome(&answer), Outcome::Shed(_)), "{answer:?}");
    assert_eq!(unleased(answer.clone()), answer, "a shed carries no lease");
    assert_eq!(bed.store.live(GATEWAY), 0);
    for (second_read, reason) in [
        (FENCED, Reason::NotLeader),
        (BUDGET, Reason::BudgetGoneOnArrival),
    ] {
        let mut bed = leading([Step::At(Duration::ZERO), Step::At(second_read)]);
        assert_eq!(busy(&bed.ask(frame(2, 2)).await), reason);
        assert_eq!(bed.store.live(GATEWAY), 0, "{reason:?}");
    }
}

#[tokio::test]
async fn a_pick_the_store_mints_no_lease_for_leaves_as_busy() {
    let mut bed = leading([]);
    bed.store.spend_ids(1);
    let last = bed.ask(frame(1, 1)).await;
    assert_eq!(lease_of(&last).id, 1 << 32 | u64::from(u32::MAX));
    for id in 2..=3 {
        assert_eq!(busy(&bed.ask(frame(id, 1)).await), Reason::Unspecified);
    }
    assert_eq!(bed.counts.unleased.load(Ordering::Relaxed), 2);
    assert_eq!(bed.store.live(GATEWAY), 1, "the last id's lease alone");
    let mut bed = leading([]);
    bed.store.set_term(2);
    let answer = bed.ask(frame(4, 1)).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    // This refusal carries the replica's last lease term even though the store has advanced.
    assert_eq!(answer.term, 1);
    assert_eq!(bed.counts.unleased.load(Ordering::Relaxed), 0);
    assert_eq!(bed.store.live(GATEWAY), 0);
}

/// A newer store term takes priority over a missing worker. A keyed lease would count for its key.
#[tokio::test]
async fn a_pick_that_is_no_member_of_the_store_gets_no_lease_and_leaves_as_busy() {
    let mut bed = leading([]);
    for worker in bed.workers.clone() {
        row_taken_out(&bed, worker);
    }
    for asked in [frame(1, 1), keyed(7, 3)] {
        assert_eq!(busy(&bed.ask(asked).await), Reason::Unspecified);
    }
    let counted = |count: &AtomicU64| count.load(Ordering::Relaxed);
    assert_eq!(
        (
            counted(&bed.counts.no_member),
            counted(&bed.counts.unleased)
        ),
        (2, 0)
    );
    bed.store.set_term(2);
    assert_eq!(busy(&bed.ask(frame(2, 1)).await), Reason::NotLeader);
    assert_eq!(counted(&bed.counts.no_member), 2, "under another term");
    assert_eq!(bed.store.live(GATEWAY), 0, "a lease went on file");
}

/// Patching outside the holder makes its removal revision stale without removing the worker.
#[tokio::test]
async fn a_pick_behind_a_refused_removal_of_its_worker_gets_its_lease() {
    let mut bed = leading([]);
    let (store, objects) = (Arc::clone(&bed.store), Arc::clone(&bed.reads.objects));
    for &worker in &bed.workers {
        let read = objects.read_row(worker).expect("the holder's row");
        let late = WorkerPatch {
            priority: Some(7),
            ..WorkerPatch::default()
        };
        let moved = store.patch_handed(read.clone(), late);
        assert!(moved.is_some(), "the write around the holder");
        let removed = objects.remove(&store, worker, read.revision);
        assert_eq!(removed, None, "the store took the removal");
    }
    let answer = bed.ask(frame(1, 1)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!(lease_of(&answer).side(), proto::Side::Single);
    assert_eq!(bed.counts.no_member.load(Ordering::Relaxed), 0);
    assert_eq!(bed.store.live(GATEWAY), 1, "the pick's lease");
}

/// A stage from a fresh registry gets no abandonment notice for an issue it never saw.
#[tokio::test]
async fn a_later_generations_engine_is_not_told_of_a_lease_it_did_not_issue() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let spec = |generation: u64| hearing(&told, generation);
    let mut bed = bed(Some(spec(1)), true, (2, 8), []);
    let id = |count: u64| 1 << 32 | count;
    bed.ask(frame(1, 1)).await;
    bed.store.apply(spec(2)).expect("a later generation");
    let late = DISPATCH_TTL + Duration::from_secs(1);
    bed.script.steps.lock().push_back(Step::At(late));
    assert_eq!(bed.submit_at(frame(2, 1), GATEWAY, late), None);
    bed.answer().await;
    assert_eq!(*told.lock(), [(id(1), None), (id(2), None)]);
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.get(GATEWAY, LeaseId(id(1))), None);
    assert_eq!(store.live(GATEWAY), 1);
}

/// Worker records include lease counts even when the profile declares no dependency on them.
#[tokio::test]
async fn a_decision_reads_the_leases_on_file_in_its_workers_records() {
    let rows = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&rows);
    let mut catalog = StageRegistry::builtin();
    let seen = move || -> Box<dyn Picker> {
        let rows = Arc::clone(&kept);
        Box::new(Seen { rows })
    };
    catalog.picker("seen", seen).expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "seen".into();
    let digest = document.digest().expect("the document digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage");
    let mut bed = bed(Some(spec), true, (2, 8), []);
    for request in 1..=4u8 {
        bed.ask(frame(request, u64::from(request))).await;
    }
    let rows = rows.lock();
    let (read, own): (Vec<u32>, Vec<u32>) = rows[3].iter().copied().unzip();
    assert_eq!(read.iter().sum::<u32>(), 3, "{rows:?}");
    assert_eq!(own.iter().sum::<u32>(), 3, "{rows:?}");
}
