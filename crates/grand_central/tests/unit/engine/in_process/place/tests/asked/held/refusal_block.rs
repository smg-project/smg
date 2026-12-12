//! The scheduler's `refusal` block beside the answers that a host makes
//! itself where its controller gave none: the ticket that it mints, and
//! its shed at the admission's cap.

use std::cell::Cell;

use super::*;
use crate::engine::RefusalBlock;

/// An engine whose admission's scheduler writes a `refusal` block, a
/// status and one header, under a host that holds requests and says that
/// it answers by the block.
fn answering() -> InProcess {
    let mut document = admitting("enforce");
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    let written = json!({ "status": 529, "headers": { "x-busy": "queue" } });
    scheduler.refusal = serde_json::from_value(written).expect("a well-formed block");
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
