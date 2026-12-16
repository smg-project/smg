//! A held answer's ticket: at a send the fence stops, and in the queue as its stream ends.

use std::collections::BTreeSet;

use super::*;

/// The requests that fill the bed: one for each of its three workers.
const FILLERS: [u8; 3] = [7, 8, 9];

/// A bed whose document holds every band under zero, under one load limit
/// that a single request fills on its worker. A request on each of the
/// three workers takes every worker's room ([`filled`]), and each one
/// behind them takes a ticket. The decider's clock stands still for the
/// fillers' reads and then runs `step`.
async fn holds_every_request(step: Step) -> Bed {
    // Each filler's two reads of the clock, then the hold.
    let fill = [Duration::ZERO; 2 * FILLERS.len()].map(Step::At);
    let bed = bed_with((1, 8), None, fill.into_iter().chain([step])).await;
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let lines = serde_json::json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests", "multiplier": 8 }] }] });
    let spec = holding_with(document, lines, StageRegistry::builtin());
    bed.store.apply(spec).expect("above the bed's generation");
    bed
}

/// The frame of request `id` in a held band, which states `ticket`.
fn held_frame(id: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = frame(id, u64::from(id));
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

/// One request of a held band goes to each of the bed's workers, through
/// the bed's decider, which reads the clock twice for each. Round robin
/// gives each a worker of its own, and the lease that its pick is filed
/// keeps its part on that worker for the case.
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

/// The ticket request `id` is answered where the bed's decider is asked
/// with `ticket`: a case reads the file of tickets by it. A ticket on file
/// is answered again, and any other request takes the file's next number.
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

/// A held frame's answer that its stream stops for the fence leaves as
/// `Busy`, which names no number. The ticket it minted is given up at
/// that send, as a lease is. The answer that left before it told its
/// gateway a ticket, and that one stands.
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
    // The first leaves under the open fence, with its ticket.
    let first = next().await;
    let Outcome::Queue(queue) = outcome(&first) else {
        panic!("a ticket: {first:?}");
    };
    let heard = queue.ticket;
    assert_eq!(heard >> LeaseId::MINTED_UNDER, 1, "term 1");
    // The clock passes the renew deadline before the second is sent.
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    let second = next().await;
    assert_eq!(busy(&second), Reason::NotLeader);
    // The clock is set back, and each ticket is asked of the file.
    bed.at(Duration::ZERO);
    assert_eq!(asked_with(&bed, 1, heard).await, heard, "a heard ticket");
    let anew = asked_with(&bed, 2, heard + 1).await;
    assert_eq!(anew, heard + 2, "the unheard ticket was given up");
}

/// A stream that ends gives up the ticket of each queue answer still in
/// its queue, as it gives up a lease: no gateway will read the number.
/// Asked with it, each request is a new arrival. The two numbers are the
/// ones ahead of the file's next, which a third request takes.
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
