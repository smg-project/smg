use super::*;
use crate::{
    stages::cost_terms::{Coefficients, CostTerm, LoadField},
    tracking::{
        dispatch_credit::SentSettings,
        rank_credit::{RankSend, SendSize},
    },
};

#[test]
fn follower_forwards_dispatches_sends_and_ends_to_leaders_heirs() {
    let leader = Arc::new(DispatchCredit::new(SentSettings::default()));
    let follower = Arc::new(DispatchCredit::new(SentSettings::default()));
    follower.follow(&leader);

    let heir1 = Arc::new(DispatchCredit::new(SentSettings::default()));
    let heir2 = Arc::new(DispatchCredit::new(SentSettings::default()));
    leader.copy_told(&heir1, 2);
    heir1.copy_told(&heir2, 3);

    let r = row(7, 0);
    let rank = (r.id, r.dp_rank);
    let lease = Lease {
        generation: 1,
        issued_micros: START,
        tokens: 120,
        ..Lease::default()
    };

    // Dispatched through follower (teller = 1 < made = 2 <= copied) must forward to both heirs.
    follower.dispatched_from::<false>((1, 0), &lease, &target(&r), Side::Single, DELAY, &|| true);
    for (label, heir) in [("heir1", &heir1), ("heir2", &heir2)] {
        let c = heir.pass(&clock(START + 500)).counts(&r);
        assert_eq!(
            (c.requests, c.tokens),
            (1, 120),
            "{label} missed follower dispatched_from"
        );
    }

    // Sent through follower (teller = 1 < made = 2) must also forward to both heirs.
    let send = RankSend {
        rank,
        at_micros: START + 10,
        size: SendSize::stated(80),
        share: Default::default(),
    };
    follower.sent_from(1, send, &|| true, false);
    for (label, heir) in [("heir1", &heir1), ("heir2", &heir2)] {
        let c = heir.pass(&clock(START + 500)).counts(&r);
        assert_eq!(
            (c.requests, c.tokens),
            (2, 200),
            "{label} missed follower sent_from"
        );
    }

    // End through follower (teller = 1 < made = 2) must forward to both heirs.
    follower.send_ended(1, rank, &lease, Side::Single, 0);
    for (label, heir) in [("heir1", &heir1), ("heir2", &heir2)] {
        let f = heir.pass(&clock(START + 500)).flying(&r);
        assert_eq!(
            (f.requests, f.tokens),
            (1, 80),
            "{label} missed follower send_ended"
        );
    }

    let later = Arc::new(DispatchCredit::new(SentSettings::default()));
    leader.copy_told(&later, 4);
    let gen2_lease = Lease {
        generation: 2,
        issued_micros: START + 20,
        tokens: 50,
        ..Lease::default()
    };
    follower.dispatched_from::<false>(
        (2, 0),
        &gen2_lease,
        &target(&r),
        Side::Single,
        DELAY,
        &|| true,
    );
    let c1 = heir1.pass(&clock(START + 500)).counts(&r);
    assert_eq!(
        (c1.requests, c1.tokens),
        (2, 200),
        "teller == made must not forward to heir1"
    );
    let cl = later.pass(&clock(START + 500)).counts(&r);
    assert_eq!(
        (cl.requests, cl.tokens),
        (3, 250),
        "teller = 2 < made = 4 must forward to later heir"
    );

    // Follower on heir1 resolves root = heir1 and must not double-count into heir1.
    let heir1_follower = Arc::new(DispatchCredit::new(SentSettings::default()));
    heir1_follower.follow(&heir1);
    heir1_follower.dispatched_from::<false>(
        (1, 0),
        &gen2_lease,
        &target(&r),
        Side::Single,
        DELAY,
        &|| true,
    );
    let c1_after = heir1.pass(&clock(START + 500)).counts(&r);
    assert_eq!(
        (c1_after.requests, c1_after.tokens),
        (3, 250),
        "heir1 follower must record once into heir1 without forwarding back into heir1"
    );
    let c2_after = heir2.pass(&clock(START + 500)).counts(&r);
    assert_eq!(
        (c2_after.requests, c2_after.tokens),
        (3, 250),
        "heir1 follower must forward to heir2"
    );
}

#[test]
fn reconciled_saturates_observed_at_without_overflow_at_u64_max() {
    let credit = DispatchCredit::new(SentSettings::default());
    let terms = Coefficients::of(&[
        (CostTerm::Load(LoadField::WaitingUncachedTokens), 1.0),
        (CostTerm::SentTokens, 1.0),
    ]);

    // Seed a send on (WorkerId(9), 0) so `self.tally.get` hits and runs `observed_at`.
    let seed_row = row(9, 0);
    let seed_lease = Lease {
        issued_micros: START + 15_000,
        tokens: 4_000,
        ..Lease::default()
    };
    credit.dispatched(
        &seed_lease,
        &target(&seed_row),
        Side::Single,
        Some(0),
        || true,
    );

    // Normal millisecond-to-microsecond scaling (20 ms = 20_000 us) reconciles send at +15_000 us.
    let mut normal = Candidate {
        id: WorkerId(9),
        load: Some(LoadRow {
            waiting_uncached_tokens: 4_000,
            lone_estimate_lead_ms: 20,
            ..LoadRow::default()
        }),
        load_sampled_at_micros: START,
        ..Candidate::default()
    };
    let normal_counts = credit
        .pass(&RequestFacts::default())
        .reconciled(&mut normal, &terms);
    assert_eq!(normal_counts.tokens, 0);

    // Near/at u64::MAX, saturating_add avoids debug panic and release wraparound.
    for sampled_at in [u64::MAX, u64::MAX - 5_000] {
        let mut extreme = Candidate {
            id: WorkerId(9),
            load: Some(LoadRow {
                waiting_uncached_tokens: 4_000,
                lone_estimate_lead_ms: 20,
                ..LoadRow::default()
            }),
            load_sampled_at_micros: sampled_at,
            ..Candidate::default()
        };
        let counts = credit
            .pass(&RequestFacts::default())
            .reconciled(&mut extreme, &terms);
        assert_eq!(counts.requests, 0);
        assert_eq!(counts.tokens, 0);
    }
}

#[test]
fn flying_live_includes_u16_max_rank_and_stops_cleanly_at_overflow() {
    let credit = DispatchCredit::new(SentSettings::default());
    let id = WorkerId(11);
    for (dp_rank, tokens) in [(0u16, 999u32), (u16::MAX - 1, 100), (u16::MAX, 250)] {
        let r = row(id.0, dp_rank);
        let lease = Lease {
            issued_micros: START,
            tokens,
            ..Lease::default()
        };
        credit.dispatched(&lease, &target(&r), Side::Single, DELAY, || true);
    }

    assert_eq!(
        credit.flying_live((id, u16::MAX, 1), None),
        Some((1.0, 250.0, true)),
        "single u16::MAX rank must not be dropped"
    );
    assert_eq!(
        credit.flying_live((id, u16::MAX - 1, 2), None),
        Some((2.0, 350.0, true)),
        "range ending at u16::MAX must include both u16::MAX - 1 and u16::MAX"
    );
    assert_eq!(
        credit.flying_live((id, u16::MAX, 4), None),
        Some((1.0, 250.0, true)),
        "overflow past u16::MAX must stop without wrapping onto rank 0"
    );
    assert_eq!(
        credit.flying_live((id, u16::MAX, 0), None),
        Some((0.0, 0.0, false))
    );
}
