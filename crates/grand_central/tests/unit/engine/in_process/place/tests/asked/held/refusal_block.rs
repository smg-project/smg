use std::{cell::Cell, num::NonZeroU16};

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

#[tokio::test(start_paused = true)]
async fn a_controllers_wire_refusal_block_populates_the_requests_cell() {
    use crate::engine::decision::{LimitAmount, ADMISSION_LIMIT, ADMISSION_PREEMPTED};

    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(answering(), 2, &peer);

    let wire_block = |status, k: &str, v: &str| {
        Some(Box::new(proto::RefusalBlock {
            status,
            headers: vec![proto::RefusalHeader {
                name: k.to_owned(),
                value: v.to_owned(),
            }],
        }))
    };

    let retry_after = NonZeroU16::new(7);
    let cases = [
        (
            proto::ShedReason::FlowLimit,
            ADMISSION_LIMIT,
            proto::LimitAmount::Requests,
            wire_block(403, "x-busy", "budget"),
            Some(Refusal::Limit { retry_after }),
            Some((403, 1)),
            Some(LimitAmount::Requests),
        ),
        (
            proto::ShedReason::FlowLimit,
            ADMISSION,
            proto::LimitAmount::Unspecified,
            wire_block(503, "x-busy", "queue"),
            Some(Refusal::Full { retry_after }),
            Some((503, 1)),
            None,
        ),
        (
            proto::ShedReason::Saturated,
            "has-capacity",
            proto::LimitAmount::Unspecified,
            wire_block(529, "x-busy", "workers"),
            None,
            Some((529, 1)),
            None,
        ),
        (
            proto::ShedReason::PolicyDeclined,
            ADMISSION_CLOSED,
            proto::LimitAmount::Unspecified,
            wire_block(503, "x-busy", "ignored"),
            Some(Refusal::Closed { retry_after }),
            None,
            None,
        ),
        (
            proto::ShedReason::Saturated,
            ADMISSION_PREEMPTED,
            proto::LimitAmount::Unspecified,
            wire_block(503, "x-busy", "ignored"),
            Some(Refusal::Preempted { retry_after }),
            None,
            None,
        ),
        (
            proto::ShedReason::FlowLimit,
            ADMISSION_LIMIT,
            proto::LimitAmount::Requests,
            None,
            Some(Refusal::Limit { retry_after }),
            None,
            Some(LimitAmount::Requests),
        ),
    ];

    for (reason, name, amount, block, expected_refusal, expected_block, expected_amount) in cases {
        let kept = Cell::new(None);
        let lacked = Cell::new(None);
        let mut request = host.request();
        request.refusal_block_kept = Some(&kept);
        request.refusal_amount_kept = Some(&lacked);
        let told = Answer::Decision(proto::Decision {
            outcome: Some(Told::Shed(proto::Shed {
                reason: reason.into(),
                emptied_by: name.to_owned(),
                retry_after_secs: 7,
                amount: amount.into(),
                ..proto::Shed::default()
            })),
            refusal: block,
            ..proto::Decision::default()
        });
        let (_, asked) = host.asked(&mut peer, &request, told).await;
        let unplaced = asked.place(&request).expect_err("controller shed");
        assert_eq!(unplaced.refusal(), expected_refusal, "{name}");
        assert_eq!(read(&kept), expected_block, "{name}");
        assert_eq!(lacked.get(), expected_amount, "{name}");
    }

    let kept = Cell::new(None);
    let mut request = host.request();
    request.refusal_block_kept = Some(&kept);
    let queued_with_block = Answer::Decision(proto::Decision {
        outcome: Some(Told::Queue(proto::Queue {
            ticket: TICKET,
            max_wait_micros: 10_000,
        })),
        refusal: wire_block(503, "x-busy", "queue"),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &request, queued_with_block).await;
    assert!(matches!(asked.place(&request), Err(Unplaced::Held(_))));
    assert_eq!(read(&kept), Some((503, 1)), "queued ticket carries block");

    let kept = Cell::new(None);
    let lacked = Cell::new(None);
    let mut request = host.request();
    request.refusal_block_kept = Some(&kept);
    request.refusal_amount_kept = Some(&lacked);
    let bad_wire = Answer::Decision(proto::Decision {
        outcome: Some(Told::Shed(proto::Shed {
            reason: proto::ShedReason::FlowLimit.into(),
            emptied_by: ADMISSION_LIMIT.to_owned(),
            retry_after_secs: 7,
            amount: proto::LimitAmount::Requests.into(),
            ..proto::Shed::default()
        })),
        refusal: wire_block(200, "x-busy", "bad"),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &request, bad_wire).await;
    assert!(
        asked.unavailable().is_none(),
        "malformed refusal keeps decision instead of failing open"
    );
    assert_eq!(
        asked.place(&request).err(),
        Some(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            emptied_by: ADMISSION_LIMIT,
            retry_after_secs: 7,
            side: None,
        })
    );
    assert_eq!(lacked.get(), Some(LimitAmount::Requests));
    assert_eq!(read(&kept), None, "malformed refusal block is dropped");

    let kept = Cell::new(None);
    let mut request = host.request();
    request.refusal_block_kept = Some(&kept);
    let queued_bad_wire = Answer::Decision(proto::Decision {
        outcome: Some(Told::Queue(proto::Queue {
            ticket: TICKET + 1,
            max_wait_micros: 10_000,
        })),
        refusal: wire_block(200, "x-busy", "bad"),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &request, queued_bad_wire).await;
    assert!(
        asked.unavailable().is_none(),
        "malformed refusal on Queue keeps controller ticket"
    );
    assert!(matches!(asked.place(&request), Err(Unplaced::Held(_))));
    assert_eq!(read(&kept), None, "malformed queued block is dropped");
}
