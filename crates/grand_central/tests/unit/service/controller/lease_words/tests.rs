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
        assert_eq!(sent, (Side::Single, Some((4_096, 3_072))), "{side:?}");
    }
}

#[test]
fn a_pairs_second_abandoned_side_no_longer_ends_alone() {
    use std::{
        sync::{Arc, Mutex},
        time::Duration,
    };

    use crate::{
        engine::{sticky_sessions::SessionVerdict, view::Session},
        store::DecodeMark,
        tracking::lease::ReleaseReason,
    };

    let mut targets = Targets::new();
    targets.push(Target {
        id: WorkerId(7),
        pair: Some(Pair {
            decode_id: WorkerId(11),
            ..Pair::default()
        }),
        ..Target::default()
    });
    let now = Instant::now();
    let record = LeaseRecord {
        lease: Lease {
            id: LeaseId(1),
            side: Side::Prefill,
            tokens: 128,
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
        state: LeaseState::ISSUED,
    };
    let decode = DecodeSide {
        target: WorkerId(11),
        picked: PickRecord::of_decodes(&targets),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: 128,
        target_index: 0,
        untold: false,
    };

    let store = MemoryStore::new();
    store.set_term(1);
    let heard = Arc::new(Mutex::new(Vec::new()));
    let capture = Arc::clone(&heard);
    assert!(store.tell_through(move |_, _, found, said, _| {
        capture
            .lock()
            .expect("test lock")
            .push((ended_alone(found, said), said));
    }));
    store
        .issue_decided_pair(record, decode, (false, 0), |_| ())
        .expect("pair files");
    assert_eq!(
        store
            .expire(now + DISPATCH_TTL + Duration::from_secs(1))
            .len(),
        1
    );

    let abandoned = |side| Said::Released(Some(side), ReleaseReason::Abandoned);
    assert_eq!(
        *heard.lock().expect("test lock"),
        [
            (Some(Side::Prefill), abandoned(Side::Prefill)),
            (None, abandoned(Side::Decode)),
        ]
    );
}
