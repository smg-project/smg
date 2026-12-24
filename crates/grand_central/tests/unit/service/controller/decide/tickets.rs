use std::collections::BTreeSet;

use super::*;

const FILLERS: [u8; 3] = [7, 8, 9];

async fn holds_every_request(step: Step) -> Bed {
    let fill = [Duration::ZERO; 2 * FILLERS.len()].map(Step::At);
    let bed = bed_with((1, 8), None, fill.into_iter().chain([step])).await;
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let lines = serde_json::json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests", "multiplier": 8 }] }] });
    let spec = holding_with(document, lines, StageRegistry::builtin());
    bed.store.apply(spec).expect("above the bed's generation");
    bed
}

fn held_frame(id: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = frame(id, u64::from(id));
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

async fn filled(bed: &Bed) {
    let mut workers = BTreeSet::new();
    for id in FILLERS {
        let (sender, mut answers) = mpsc::channel(1);
        let frame = held_frame(id, None);
        let job = Job {
            request: Checked::new(frame).expect("a frame the record holds"),
            gateway: told(NAME).gateway(),
            received: bed.now(),
            answers: sender,
        };
        assert!(bed.shared.deciders.submit(job).is_none());
        let filler = timeout(PATIENCE, answers.recv()).await;
        let Ok(Some(Decided::Decision {
            lease: Some(leased),
            ..
        })) = filler
        else {
            panic!("a filler's lease: {filler:?}");
        };
        assert!(workers.insert(leased.lease.booked), "one filler per worker");
    }
}

async fn asked_with(bed: &Bed, id: u8, ticket: u64) -> u64 {
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(held_frame(id, Some(ticket))).expect("a frame the record holds"),
        gateway: told(NAME).gateway(),
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    match timeout(PATIENCE, answers.recv()).await {
        Ok(Some(decided)) => match outcome(&decided.frame()) {
            Outcome::Queue(queue) => queue.ticket,
            other => panic!("a queue answer: {other:?}"),
        },
        other => panic!("a queue answer: {other:?}"),
    }
}

#[tokio::test]
async fn a_held_answer_stopped_for_the_fence_gives_its_ticket_up_at_the_send() {
    let (step, at_read, release) = hold();
    let bed = holds_every_request(step).await;
    let seat = bed.welcomed(NAME, 1);
    seat.said(TAKES_TICKETS, "");
    filled(&bed).await;
    let made = |id| held_frame(id, None);
    let (_frames, mut stream) = two_queued_of(&bed, at_read, &release, made).await;
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    let first = next().await;
    let Outcome::Queue(queue) = outcome(&first) else {
        panic!("a ticket: {first:?}");
    };
    let heard = queue.ticket;
    assert_eq!(heard >> LeaseId::MINTED_UNDER, 1, "term 1");
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    let second = next().await;
    assert_eq!(busy(&second), Reason::NotLeader);
    bed.at(Duration::ZERO);
    assert_eq!(asked_with(&bed, 1, heard).await, heard, "a heard ticket");
    let anew = asked_with(&bed, 2, heard + 1).await;
    assert_eq!(anew, heard + 2, "the unheard ticket was given up");
}

#[tokio::test]
async fn a_stream_that_ends_gives_up_the_tickets_of_the_answers_in_its_queue() {
    let (step, at_read, release) = hold();
    let bed = holds_every_request(step).await;
    let seat = bed.welcomed(NAME, 1);
    seat.said(TAKES_TICKETS, "");
    filled(&bed).await;
    let made = |id| held_frame(id, None);
    let (_frames, stream) = two_queued_of(&bed, at_read, &release, made).await;
    drop(stream);
    let third = asked_with(&bed, 3, FIRST).await;
    assert_eq!(asked_with(&bed, 1, third - 2).await, third + 1);
    assert_eq!(asked_with(&bed, 2, third - 1).await, third + 2);
}

async fn enforced_single_bed(limit: u64) -> Bed {
    let bed = bed_with((1, 8), None, []).await;
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let lines = serde_json::json!({
        "single": [{
            "limit": limit,
            "metrics": [{ "name": "sent.requests" }],
            "reopen_at_percent": 100
        }]
    });
    let spec = holding_with(document, lines, StageRegistry::builtin());
    bed.store.apply(spec).expect("above the bed's generation");
    let seat = bed.welcomed(NAME, 1);
    seat.said(TAKES_TICKETS, "");
    bed
}

async fn decide_once(bed: &Bed, id: u8) -> Decided {
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(held_frame(id, None)).expect("a frame the record holds"),
        gateway: told(NAME).gateway(),
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    timeout(PATIENCE, answers.recv())
        .await
        .expect("decider answered within patience")
        .expect("answer channel stayed open")
}

#[tokio::test]
async fn deregister_drain_on_idle_worker_immediately_closes_enforced_load_limit() {
    let bed = enforced_single_bed(1).await;
    let mut busy = BTreeSet::new();
    for id in [1, 2] {
        let Decided::Decision {
            lease: Some(leased),
            ..
        } = decide_once(&bed, id).await
        else {
            panic!("request {id} must pick a ready worker");
        };
        assert!(busy.insert(leased.lease.booked));
    }
    let idle = *bed
        .workers
        .iter()
        .find(|w| !busy.contains(w))
        .expect("one worker stays idle");
    let row = bed
        .shared
        .objects
        .read_row(idle)
        .expect("idle worker row stands");
    let req = proto::DeregisterWorkerRequest {
        worker_id: idle.0,
        revision: row.revision,
        drain: true,
    };
    bed.shared
        .door
        .deregister(&told(NAME), || Ok(1), &req)
        .expect("drain succeeds");

    let next = decide_once(&bed, 3).await;
    let answer = next.frame();
    assert!(
        matches!(outcome(&answer), Outcome::Queue(_)),
        "draining the sole idle worker must hold excess requests instead of over-admitting: {answer:?}"
    );
}

#[tokio::test]
async fn deregister_drain_on_busy_worker_does_not_open_room_when_inflight_completes() {
    use crate::{
        service::controller::lifecycle::ticket_given_up,
        store::Hand,
        tracking::lease::{Dispatch, Outcome as LeaseOutcome, Said, Side, TransportClass},
    };

    let bed = enforced_single_bed(1).await;
    let gateway = told(NAME).gateway();
    let mut leases = Vec::new();
    for id in [1, 2, 3] {
        let Decided::Decision {
            lease: Some(leased),
            ..
        } = decide_once(&bed, id).await
        else {
            panic!("request {id} must saturate one worker");
        };
        leases.push((leased.lease.booked, leased.lease.id));
    }
    let hand = Hand::new(gateway);
    for &(_, lease_id) in &leases {
        bed.store.hand(
            &hand,
            lease_id,
            Said::Dispatched(Dispatch::default(), bed.now()),
        );
    }
    bed.store.hand_back(hand);

    let (draining_worker, draining_lease) = leases[0];
    let row = bed
        .shared
        .objects
        .read_row(draining_worker)
        .expect("draining worker row stands");
    let req = proto::DeregisterWorkerRequest {
        worker_id: draining_worker.0,
        revision: row.revision,
        drain: true,
    };
    bed.shared
        .door
        .deregister(&told(NAME), || Ok(1), &req)
        .expect("drain succeeds");

    let hand = Hand::new(gateway);
    bed.store.hand(
        &hand,
        draining_lease,
        Said::Completed(
            LeaseOutcome::reported(200, TransportClass::Ok)
                .with_served(Side::Single, draining_worker),
        ),
    );
    bed.store.hand_back(hand);

    let after_drain_end = decide_once(&bed, 4).await;
    let answer = after_drain_end.frame();
    let Outcome::Queue(queue) = outcome(&answer) else {
        panic!("completing work on a draining worker must not open PoolRoom::free: {answer:?}");
    };
    ticket_given_up(&bed.store, gateway, queue.ticket, ReleaseReason::ClientGone);

    let (survivor_worker, survivor_lease) = leases[1];
    let hand = Hand::new(gateway);
    bed.store.hand(
        &hand,
        survivor_lease,
        Said::Completed(
            LeaseOutcome::reported(200, TransportClass::Ok)
                .with_served(Side::Single, survivor_worker),
        ),
    );
    bed.store.hand_back(hand);

    let Decided::Decision {
        lease: Some(leased),
        ..
    } = decide_once(&bed, 5).await
    else {
        panic!("completing work on a surviving ready worker must reopen PoolRoom::free");
    };
    assert_eq!(leased.lease.booked, survivor_worker);
}

#[tokio::test]
async fn health_probe_not_ready_immediately_closes_enforced_load_limit_and_sweep_reopens() {
    use smg_worker::worker::WorkerStatus as ObjectStatus;

    use crate::service::controller::lifecycle::ticket_given_up;

    let bed = enforced_single_bed(1).await;
    let mut busy = BTreeSet::new();
    for id in [1, 2] {
        let Decided::Decision {
            lease: Some(leased),
            ..
        } = decide_once(&bed, id).await
        else {
            panic!("request {id} must pick a ready worker");
        };
        assert!(busy.insert(leased.lease.booked));
    }
    let idle = *bed
        .workers
        .iter()
        .find(|w| !busy.contains(w))
        .expect("one worker stays idle");
    let obj_id = bed.shared.objects.object(idle).expect("idle object id");
    let rev = bed
        .shared
        .objects
        .registry()
        .get(&obj_id)
        .expect("idle worker stands")
        .revision();
    let moved = bed
        .shared
        .objects
        .registry()
        .apply_if_revision(&obj_id, rev, |_| ((), Some(ObjectStatus::NotReady)))
        .and_then(|((), moved)| moved)
        .expect("moved to NotReady");
    let told_down = bed
        .shared
        .objects
        .tell_status(&bed.store, &obj_id, rev, moved, &|| true);
    assert!(told_down.moved().is_some(), "store took NotReady");

    let held = decide_once(&bed, 3).await;
    let answer = held.frame();
    let Outcome::Queue(queue) = outcome(&answer) else {
        panic!("NotReady transition must close enforced load limit immediately: {answer:?}");
    };
    let gateway = told(NAME).gateway();
    ticket_given_up(&bed.store, gateway, queue.ticket, ReleaseReason::ClientGone);

    let moved = bed
        .shared
        .objects
        .registry()
        .apply_if_revision(&obj_id, rev, |_| ((), Some(ObjectStatus::Ready)))
        .and_then(|((), moved)| moved)
        .expect("moved back to Ready");
    let told_up = bed
        .shared
        .objects
        .tell_status(&bed.store, &obj_id, rev, moved, &|| true);
    assert!(told_up.moved().is_some(), "store took Ready");

    // Recovery stays on the 1 s sweep: room reopens when the sweep runs.
    let before_sweep = decide_once(&bed, 4).await;
    let before_answer = before_sweep.frame();
    let Outcome::Queue(queue2) = outcome(&before_answer) else {
        panic!("close-only observer must not reopen before sweep: {before_answer:?}");
    };
    ticket_given_up(
        &bed.store,
        gateway,
        queue2.ticket,
        ReleaseReason::ClientGone,
    );

    bed.at(Duration::from_secs(1));
    bed.store.deciding(|world| world.applied().sweep(bed.now()));

    let picked_after = decide_once(&bed, 5).await;
    let Decided::Decision {
        lease: Some(leased),
        ..
    } = picked_after
    else {
        panic!("sweep must reopen recovered worker: {picked_after:?}");
    };
    assert_eq!(leased.lease.booked, idle);
}
