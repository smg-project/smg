use std::time::Instant;

use super::*;
use crate::{
    engine::{
        decision::{Overlap, OverlapSource, Targets},
        sticky_sessions::SessionVerdict,
        view::{Session, WorkerId},
    },
    store::{memory::UNSAID, DecodeMark, GatewayId, LeaseRecord, LeaseState, PickRecord},
    tracking::lease::{Dispatch, LeaseId, Outcome, ReleaseReason, TransportClass, DISPATCH_TTL},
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

#[test]
fn a_pairs_second_abandoned_side_no_longer_ends_alone() {
    use std::{
        sync::{Arc, Mutex},
        time::Duration,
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
        .issue_decided_pair(record, decode, UNSAID, |_| ())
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

fn single_with_fallback(
    first: (WorkerId, u16),
    second: (WorkerId, u16),
    stored_index: u8,
) -> Sides {
    let mut targets = Targets::new();
    for (id, dp_rank) in [first, second] {
        targets.push(Target {
            id,
            dp_rank,
            ..Target::default()
        });
    }
    let stated = Overlap {
        blocks: 192,
        of: 256,
        source: OverlapSource::Index,
        ..Overlap::NONE
    };
    let now = Instant::now();
    let (target, state) = if stored_index == 0 {
        (first.0, LeaseState::ISSUED)
    } else {
        (second.0, LeaseState::Dispatched { at: now })
    };
    let record = LeaseRecord {
        lease: Lease {
            id: LeaseId(1),
            target_index: stored_index,
            tokens: 4_096,
            ..Lease::default()
        },
        gateway: GatewayId(1),
        request: 1,
        target,
        picked: PickRecord::of(&targets).stating(stated),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now + DISPATCH_TTL,
        state,
    };
    Sides {
        record,
        decode: None,
    }
}

fn pair_with_two_prefills() -> Sides {
    let mut targets = Targets::new();
    for (id, dp_rank, decode_id) in [
        (WorkerId(7), 0, WorkerId(11)),
        (WorkerId(8), 2, WorkerId(12)),
    ] {
        targets.push(Target {
            id,
            dp_rank,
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
        state: LeaseState::ISSUED,
    };
    let decode = DecodeSide {
        target: WorkerId(11),
        picked: PickRecord::of_decodes(&targets),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: 512,
        target_index: 0,
        untold: false,
    };
    Sides {
        record,
        decode: Some(decode),
    }
}

#[test]
fn stood_on_resolves_single_dispatch_target_index_and_retains_stored_index_on_ends() {
    let now = Instant::now();
    let found = single_with_fallback((WorkerId(7), 0), (WorkerId(8), 2), 0);
    for side in [Side::Single, Side::Prefill, Side::Decode, Side::Encode] {
        let primary = Dispatch {
            side,
            target_index: 0,
            ..Dispatch::default()
        };
        let said_primary = Said::Dispatched(primary, now);
        let at_primary = stood_on(&found, said_primary);
        assert_eq!(
            (at_primary.id, at_primary.dp_rank),
            (WorkerId(7), 0),
            "{side:?}"
        );
        assert_eq!(
            sent_on_file(&found, said_primary, primary),
            (Side::Single, Some((4_096, 3_072)), false),
            "{side:?}: primary keeps cached overlap"
        );

        let fallback = Dispatch {
            side,
            target_index: 1,
            ..Dispatch::default()
        };
        let said_fallback = Said::Dispatched(fallback, now);
        let at_fallback = stood_on(&found, said_fallback);
        assert_eq!(
            (at_fallback.id, at_fallback.dp_rank),
            (WorkerId(8), 2),
            "{side:?}: fallback resolves worker and DP rank from dispatch.target_index"
        );
        assert_eq!(
            sent_on_file(&found, said_fallback, fallback),
            (Side::Single, Some((4_096, 0)), false),
            "{side:?}: fallback carries zero cached overlap"
        );

        for invalid in [2, u8::MAX] {
            let oob = Dispatch {
                side,
                target_index: invalid,
                ..Dispatch::default()
            };
            let said_oob = Said::Dispatched(oob, now);
            let at_oob = stood_on(&found, said_oob);
            assert_eq!(
                (at_oob.id, at_oob.dp_rank),
                (WorkerId(7), 0),
                "{side:?}, index={invalid}: out-of-range dispatch falls back to stored target"
            );
            assert_eq!(
                sent_on_file(&found, said_oob, oob),
                (Side::Single, None, false),
                "{side:?}, index={invalid}: out-of-range dispatch counts no send"
            );
        }
    }

    let same_worker = single_with_fallback((WorkerId(7), 0), (WorkerId(7), 3), 0);
    let rank_fallback = Said::Dispatched(
        Dispatch {
            side: Side::Single,
            target_index: 1,
            ..Dispatch::default()
        },
        now,
    );
    let at_rank = stood_on(&same_worker, rank_fallback);
    assert_eq!(
        (at_rank.id, at_rank.dp_rank),
        (WorkerId(7), 3),
        "same worker at different DP rank resolves fallback rank"
    );

    let dispatched = single_with_fallback((WorkerId(7), 0), (WorkerId(8), 2), 1);
    let same_worker_dispatched = single_with_fallback((WorkerId(7), 0), (WorkerId(7), 3), 1);
    let ends = [
        Said::Completed(
            Outcome::reported(499, TransportClass::Cancelled)
                .with_served(Side::Single, WorkerId(8)),
        ),
        Said::Released(None, ReleaseReason::Abandoned),
        Said::Released(Some(Side::Single), ReleaseReason::ClientGone),
    ];
    for end in ends {
        let at_end = stood_on(&dispatched, end);
        assert_eq!(
            (at_end.id, at_end.dp_rank),
            (WorkerId(8), 2),
            "{end:?}: end retains stored fallback worker and DP rank"
        );
        let at_same = stood_on(&same_worker_dispatched, end);
        assert_eq!(
            (at_same.id, at_same.dp_rank),
            (WorkerId(7), 3),
            "{end:?}: end retains stored fallback DP rank on same worker"
        );
    }

    let pair = pair_with_two_prefills();
    let pair_prefill = Said::Dispatched(
        Dispatch {
            side: Side::Prefill,
            target_index: 1,
            ..Dispatch::default()
        },
        now,
    );
    let at_pair = stood_on(&pair, pair_prefill);
    assert_eq!(
        (at_pair.id, at_pair.dp_rank),
        (WorkerId(7), 0),
        "single-lease fallback override must leave pair prefill listing on its stored index"
    );
    assert_eq!(
        at_pair.pair.expect("a pair's target").decode_id,
        WorkerId(11),
        "a prefill's dispatch leaves the decode listed on its stored index"
    );

    let decode_moved = Said::Dispatched(
        Dispatch {
            side: Side::Decode,
            target_index: 1,
            ..Dispatch::default()
        },
        now,
    );
    let at_decode = stood_on(&pair, decode_moved);
    let paired = at_decode.pair.expect("a pair's target");
    assert_eq!(
        ((at_decode.id, at_decode.dp_rank), paired.decode_id),
        ((WorkerId(7), 0), WorkerId(12)),
        "a decode's dispatch lists its dispatched decode; the prefill keeps its stored index"
    );

    let decode_oob = Said::Dispatched(
        Dispatch {
            side: Side::Decode,
            target_index: 2,
            ..Dispatch::default()
        },
        now,
    );
    let at_decode_oob = stood_on(&pair, decode_oob);
    assert_eq!(
        at_decode_oob.pair.expect("a pair's target").decode_id,
        WorkerId(11),
        "out-of-range decode dispatch falls back to stored decode target"
    );
}
