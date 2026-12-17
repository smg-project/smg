//! What a dispatch of a lease on file moves of its listing, as the file lends the dispatch.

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

/// A single's lease of 4,096 tokens on file, whose pick states that its first target holds
/// three quarters of the prompt.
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

/// A single's send is read as a single's, at what its worker holds, under whatever side its
/// frame names: the counts take it so.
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

/// A panicking lifecycle callback must still retire the lease's provisional
/// prefill reservation via [`RetirePrefill`]'s drop guard.
#[test]
fn retire_prefill_guard_runs_on_unwind() {
    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::view::{Candidate, LoadRow},
        stages::StageRegistry,
        tracking::dispatch_credit::ReportedSends,
    };

    let document = PolicySpec::preset("least_load").expect("least_load preset");
    let digest = document.digest().expect("digest");
    let applied = AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("applied spec");
    let engine = applied.engine();
    let rank = (WorkerId(7), 0);
    engine.prefill_reserved(rank, 42, 1_000_000, 8_192, 0, || true);
    let read_prefill = || {
        let row = Candidate {
            id: WorkerId(7),
            load: Some(LoadRow::default()),
            ..Candidate::default()
        };
        engine.sent_credits[0]
            .reads_unlimited()
            .rows()
            .reported_with_prefill(&row)
            .1
    };
    assert!(read_prefill() > 1_000_000);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _guard = RetirePrefill(engine, rank, 42);
        panic!("simulated release callback panic");
    }));
    assert!(unwound.is_err());
    assert_eq!(
        read_prefill(),
        0,
        "RetirePrefill drop guard must retire provisional prefill even when a callback unwinds"
    );
}
