use std::time::Instant;

use super::*;
use crate::{
    engine::{
        decision::{Overlap, OverlapSource, Targets},
        sticky_sessions::SessionVerdict,
        view::{Session, WorkerId},
    },
    store::{DecodeMark, GatewayId, LeaseRecord, LeaseState, PickRecord},
    tracking::lease::{Dispatch, LeaseId, DISPATCH_TTL},
};

fn single_stating() -> Sides {
    let mut targets = Targets::new();
    targets.push(Target {
        id: WorkerId(7),
        ..Target::default()
    });
    let stated = Overlap {
        blocks: 192,
        of: 256,
        source: OverlapSource::Index,
        ..Overlap::NONE
    };
    let now = Instant::now();
    let record = LeaseRecord {
        lease: Lease {
            id: LeaseId(1),
            tokens: 4_096,
            ..Lease::default()
        },
        gateway: GatewayId(1),
        request: 1,
        target: WorkerId(7),
        picked: PickRecord::of(&targets).stating(stated),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now + DISPATCH_TTL,
        state: LeaseState::ISSUED,
    };
    Sides {
        record,
        decode: None,
    }
}

#[test]
fn a_singles_send_is_read_as_a_singles_under_any_side() {
    let found = single_stating();
    for side in [Side::Single, Side::Prefill, Side::Decode, Side::Encode] {
        let dispatch = Dispatch {
            side,
            ..Dispatch::default()
        };
        let said = Said::Dispatched(dispatch, Instant::now());
        let sent = sent_on_file(&found, said, dispatch);
        assert_eq!(
            sent,
            (Side::Single, Some((4_096, 3_072)), false),
            "{side:?}"
        );
    }
}

fn pair_decode(state: LeaseState, untold: bool) -> Sides {
    let mut targets = Targets::new();
    for decode_id in [WorkerId(11), WorkerId(12)] {
        targets.push(Target {
            id: WorkerId(7),
            pair: Some(Pair {
                decode_id,
                ..Pair::default()
            }),
            ..Target::default()
        });
    }
    let now = Instant::now();
    let record = LeaseRecord {
        lease: Lease {
            id: LeaseId(1),
            side: Side::Prefill,
            tokens: 4_096,
            ..Lease::default()
        },
        gateway: GatewayId(1),
        request: 1,
        target: WorkerId(7),
        picked: PickRecord::of(&targets),
        decode: Some(DecodeMark),
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now + DISPATCH_TTL,
        state: LeaseState::Dispatched { at: now },
    };
    let decode = DecodeSide {
        target: WorkerId(11),
        picked: PickRecord::of_decodes(&targets),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state,
        tokens: 512,
        target_index: 0,
        untold,
    };
    Sides {
        record,
        decode: Some(decode),
    }
}

#[test]
fn sent_on_file_marks_only_newly_counted_decode_dispatches() {
    let cases = [
        ("issued told index 0", LeaseState::ISSUED, false, 0, false),
        (
            "issued told index 1 with target",
            LeaseState::ISSUED,
            false,
            1,
            true,
        ),
        (
            "issued told index without target",
            LeaseState::ISSUED,
            false,
            2,
            false,
        ),
        ("issued untold index 0", LeaseState::ISSUED, true, 0, true),
        ("chosen index 0", LeaseState::Chosen, false, 0, true),
    ];
    for (case, state, untold, target_index, newly_counted) in cases {
        let found = pair_decode(state, untold);
        let dispatch = Dispatch {
            side: Side::Decode,
            target_index,
            ..Dispatch::default()
        };
        let said = Said::Dispatched(dispatch, Instant::now());
        assert_eq!(
            sent_on_file(&found, said, dispatch),
            (Side::Decode, Some((512, 0)), newly_counted),
            "{case}"
        );
    }
}
