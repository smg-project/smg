use std::time::Instant;

use super::*;
use crate::{
    engine::{
        decision::{Overlap, OverlapSource, Targets},
        view::WorkerId,
    },
    store::{GatewayId, LeaseRecord, LeaseState, PickRecord},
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
