use std::cell::Cell;

use super::*;
use crate::engine::RefusalBlock;

fn answering() -> InProcess {
    let mut document = admitting("enforce");
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    let written = json!({ "status": 529, "headers": { "x-busy": "queue" } });
    scheduler.refusal = serde_json::from_value(written).expect("a well-formed block");
    document.generation = 1;
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

fn read(cell: &Cell<Option<RefusalBlock>>) -> Option<(u16, usize)> {
    let block = cell.take();
    block.map(|block| (block.status().as_u16(), block.headers().len()))
}

#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_and_its_shed_at_the_cap_read_the_schedulers_block() {
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(answering(), 2, &peer);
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
