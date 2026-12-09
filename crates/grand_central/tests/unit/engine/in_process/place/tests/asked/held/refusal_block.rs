//! The scheduler's `refusal` block beside the answers that a host makes
//! itself where its controller gave none: the ticket that it mints, and
//! its shed at the admission's cap. And the block beside a controller's
//! answer: a host reads it off its own document where it keeps its
//! controller's ticket, and where its controller sheds the request at the
//! hold's cap. Each later ask that keeps a ticket names the block again.

use std::cell::Cell;

use super::*;
use crate::engine::RefusalBlock;

/// An engine whose admission's scheduler writes a `refusal` block, a
/// status and one header, under a host that holds requests and says that
/// it answers by the block. Its queue holds a request one second at the
/// most.
fn answering() -> InProcess {
    answering_for(1_000)
}

/// [`answering`]'s engine with a queue that holds a request `wait_ms` at
/// the most.
fn answering_for(wait_ms: u32) -> InProcess {
    answering_by(written(wait_ms))
}

/// The document of [`answering_for`]: its one binding names the admission
/// whose scheduler writes the block.
fn written(wait_ms: u32) -> PolicySpec {
    let mut document = admitting("enforce");
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    scheduler.queues[0].timeout_ms = Some(wait_ms);
    let written = json!({ "status": 529, "headers": { "x-busy": "queue" } });
    scheduler.refusal = serde_json::from_value(written).expect("a well-formed block");
    document
}

/// The engine of `document` under a host that holds requests and says that
/// it answers by the block.
fn answering_by(mut document: PolicySpec) -> InProcess {
    document.generation = 1;
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

/// What `cell` holds, taken out of it: the block's status and how many
/// headers it adds.
fn read(cell: &Cell<Option<RefusalBlock>>) -> Option<(u16, usize)> {
    let block = cell.take();
    block.map(|block| (block.status().as_u16(), block.headers().len()))
}

/// A request whose first ask gets no answer waits on the host's own
/// ticket, and reads the scheduler's block of the host's document beside
/// it, for the refusal that its wait may end in. One over the admission's
/// cap is shed by the host, and reads the same block. Both are the host's
/// own answers: the mint names the block in the cell that the request
/// lends ([`PlaceRequest::refusal_block`]). Behind the host's close the
/// shed is no refusal of the scheduler's, and the cell reads none.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_and_its_shed_at_the_cap_read_the_schedulers_block() {
    // A window for each ask of the case: an ask with no credit sends none.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(answering(), 2, &peer);
    // Each ask lends a cell that holds none.
    let kept: [Cell<Option<RefusalBlock>>; 10] = Default::default();
    let mut request = host.request();
    for cell in &kept[..8] {
        request.refusal_block_kept = Some(cell);
        own_ticket(&host, &mut peer, &request).await;
        assert_eq!(read(cell), Some((529, 1)), "beside the host's own ticket");
    }
    let shed = |reason, emptied_by| Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs: HINT,
        side: None,
    };
    request.refusal_block_kept = Some(&kept[8]);
    let refused = unanswered(&host, &mut peer, &request).await;
    assert_eq!(refused.err(), Some(shed(ShedReason::FlowLimit, ADMISSION)));
    assert_eq!(read(&kept[8]), Some((529, 1)), "beside the shed at the cap");

    let line = logged(|| host.engine.close_admission());
    assert!(line.contains("refused=8"), "the host's own tickets: {line}");
    request.refusal_block_kept = Some(&kept[9]);
    let refused = unanswered(&host, &mut peer, &request).await;
    let closed = shed(ShedReason::PolicyDeclined, ADMISSION_CLOSED);
    assert_eq!(refused.err(), Some(closed));
    assert_eq!(read(&kept[9]), None, "the close's shed names no block");
}

/// A request that its controller queues keeps the ticket, and reads the
/// scheduler's block of its own document beside it, for the refusal that
/// its wait may end in. A request that its controller sheds at the hold's
/// cap reads the same block. The controller's answer carries neither: the
/// asked call names the block in the cell that the request lends
/// ([`PlaceRequest::refusal_block`]).
#[tokio::test(start_paused = true)]
async fn a_ticket_and_a_full_hold_of_its_controller_read_the_hosts_own_block() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(answering(), 2, &peer);
    // Each ask lends a cell that holds none.
    let kept: [Cell<Option<RefusalBlock>>; 2] = Default::default();
    let mut request = host.request();
    request.refusal_block_kept = Some(&kept[0]);
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    assert_eq!(ticket.id, TICKET);
    assert_eq!(read(&kept[0]), Some((529, 1)), "beside the ticket");

    request.refusal_block_kept = Some(&kept[1]);
    let (_, asked) = host
        .asked(&mut peer, &host.request(), shed_at_the_cap())
        .await;
    assert!(asked.place(&request).is_err(), "a shed at the cap");
    assert_eq!(
        read(&kept[1]),
        Some((529, 1)),
        "beside the full hold's shed"
    );
}

/// A request that waits on the host's own ticket asks again at its turn,
/// with the ticket, and lends that call a cell that holds none. Where the
/// later ask gets no answer either, the request keeps the ticket, and the
/// asked call names the scheduler's block in that cell again. So a host
/// that keeps the last block a call wrote beside a ticket answers the wait
/// that runs out behind the later ask by the block. The queue's wait is
/// longer than the pause before the request asks again, so the ticket
/// stands at the later ask.
#[tokio::test(start_paused = true)]
async fn a_later_ask_that_keeps_the_hosts_own_ticket_reads_the_schedulers_block() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(answering_for(3_000), 2, &peer);
    // Each ask lends a cell that holds none.
    let kept: [Cell<Option<RefusalBlock>>; 2] = Default::default();
    let mut request = host.request();
    request.refusal_block_kept = Some(&kept[0]);
    let own = own_ticket(&host, &mut peer, &request).await;
    assert_eq!(read(&kept[0]), Some((529, 1)), "beside its own ticket");
    asks_again_a_second_on(&host, own).await;

    let mut again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    again.refusal_block_kept = Some(&kept[1]);
    let later = kept_by(unanswered(&host, &mut peer, &again).await);
    assert_eq!(later.id, own.id, "the request keeps its ticket");
    assert_eq!(read(&kept[1]), Some((529, 1)), "beside the kept ticket");
}

/// The host's own ticket keeps the name of its admission, and a later ask
/// that keeps the ticket names the scheduler's block by that name. The
/// mint holds a request by its model alone, under the admission that every
/// binding of the model names. So it holds a request that no binding
/// takes: here the document's one binding takes a prompt of a million
/// tokens or more, and the request states no prompt. A lookup of the
/// request's binding at the later ask would find none, and the kind's own
/// answer would stand in the place of the block that the mint wrote.
#[tokio::test(start_paused = true)]
async fn a_kept_ticket_of_the_hosts_own_reads_its_admissions_block_with_no_binding_found() {
    use crate::document::spec::Bounds;

    let mut document = written(3_000);
    let long = Bounds {
        min: Some(1 << 20),
        max: None,
    };
    document.bindings[0].matcher.prompt_tokens = Some(long);
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(answering_by(document), 2, &peer);
    // Each ask lends a cell that holds none.
    let kept: [Cell<Option<RefusalBlock>>; 2] = Default::default();
    let mut request = host.request();
    request.refusal_block_kept = Some(&kept[0]);
    let own = own_ticket(&host, &mut peer, &request).await;
    assert_eq!(read(&kept[0]), Some((529, 1)), "beside its own ticket");
    asks_again_a_second_on(&host, own).await;

    let mut again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    again.refusal_block_kept = Some(&kept[1]);
    let later = kept_by(unanswered(&host, &mut peer, &again).await);
    assert_eq!(later.id, own.id, "the request keeps its ticket");
    assert_eq!(read(&kept[1]), Some((529, 1)), "beside the kept ticket");
}
