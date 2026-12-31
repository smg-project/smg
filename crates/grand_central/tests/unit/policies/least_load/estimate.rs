use super::*;

const SAMPLED: u64 = 100_000;
const LEAD_MS: u8 = 20;
const ARRIVED: u64 = SAMPLED + LEAD_MS as u64 * 1_000;

/// A lead of zero makes the report a measured one.
pub(super) fn waiting(role: Role, in_flight: u32, tokens: u32, lead_ms: u8) -> Candidate {
    let mut row = candidate(0, in_flight);
    row.role = role;
    row.load = Some(LoadRow {
        lone_estimate_lead_ms: lead_ms,
        ..report(0, tokens)
    });
    row.load_sampled_at_micros = SAMPLED;
    row
}

/// Holds the pair, the walk and the front to one price: `row` ties a measured peer that waits for
/// `owed` tokens, and no other.
pub(super) fn assert_owed(
    ll: &LeastLoad,
    facts: &RequestFacts<'_>,
    row: Candidate,
    owed: u32,
    case: &str,
) {
    let peer = |position: u32, tokens: u32| Candidate {
        position,
        id: WorkerId(2_000 + u64::from(position)),
        load: row.load.map(|load| LoadRow {
            running: 0,
            waiting_uncached_tokens: tokens,
            lone_estimate_lead_ms: 0,
            ..load
        }),
        ..waiting(row.role, 0, 0, 0)
    };
    for (tokens, expected) in [
        (owed - 1, [0.0, 1.0]),
        (owed, [1.0, 1.0]),
        (owed + 1, [1.0, 0.0]),
    ] {
        let mut pair = [0.0f32; 2];
        ll.score(facts, &[row, peer(1, tokens)], &kept(2), &mut pair);
        assert_eq!(pair, expected, "{case}: a pair, the peer at {tokens}");

        let pool = [row, peer(1, tokens), peer(2, owed + 2_000)];
        let mut walk = [0.0f32; 3];
        ll.score(facts, &pool, &kept(3), &mut walk);
        let order = walk[0].total_cmp(&walk[1]);
        assert_eq!(order, expected[0].total_cmp(&expected[1]), "{case}: a walk");

        let mut front = [0.0f32; 2];
        ll.score_front(facts, &pool, &kept(3), &[0, 1], &mut front);
        assert_eq!(front, expected, "{case}: a front, the peer at {tokens}");
    }
}

pub(super) fn facts() -> RequestFacts<'static> {
    RequestFacts {
        estimates: true,
        ..RequestFacts::default()
    }
}

fn send(ll: &LeastLoad, row: &Candidate, at_micros: u64, (tokens, bytes): (u32, u32)) {
    let lease = Lease {
        issued_micros: at_micros,
        tokens,
        bytes,
        ..Lease::default()
    };
    ll.on_dispatched(&lease, &target_of(row), Side::Single, 0);
}

fn under(ttl_ms: Option<u32>, report_delay_ms: Option<u32>) -> LeastLoad {
    let settings = SentSettings {
        ttl_ms,
        report_delay_ms,
        ..SentSettings::default()
    };
    LeastLoad {
        feeds: true,
        ..LeastLoad::of_profile(
            0.15,
            1_024,
            2_000.0,
            Arc::new(DispatchCredit::new(settings)),
        )
    }
}

#[test]
fn a_token_that_an_estimate_and_a_send_both_hold_is_owed_once() {
    // The waiting tokens, the lead, the sends as (instant, (tokens, bytes)), and the tokens owed.
    type Case = (&'static str, u32, u8, &'static [(u64, (u32, u32))], u32);
    let cases: [Case; 12] = [
        ("covered", 4_000, LEAD_MS, &[(110_000, (4_000, 0))], 4_000),
        (
            "as it came",
            4_000,
            LEAD_MS,
            &[(ARRIVED, (4_000, 0))],
            4_000,
        ),
        (
            "behind it",
            4_000,
            LEAD_MS,
            &[(ARRIVED + 1, (4_000, 0))],
            8_000,
        ),
        (
            "one covered, one behind",
            4_000,
            LEAD_MS,
            &[(110_000, (3_000, 0)), (ARRIVED + 1, (1_000, 0))],
            5_000,
        ),
        (
            "a larger send",
            1_000,
            LEAD_MS,
            &[(110_000, (4_000, 0))],
            4_000,
        ),
        (
            "a smaller send",
            4_000,
            LEAD_MS,
            &[(110_000, (1_000, 0))],
            4_000,
        ),
        ("no send", 4_000, LEAD_MS, &[], 4_000),
        (
            "a measured report",
            4_000,
            0,
            &[(110_000, (4_000, 0))],
            8_000,
        ),
        // Let go by the sample: in flight, and in no count that the estimate states.
        ("let go", 4_000, LEAD_MS, &[(SAMPLED, (4_000, 0))], 5_024),
        ("of no size", 4_000, LEAD_MS, &[(110_000, (0, 0))], 5_024),
        (
            "of text alone",
            4_000,
            LEAD_MS,
            &[(110_000, (0, 16_000))],
            5_024,
        ),
        (
            "of text beside a covered one",
            4_000,
            LEAD_MS,
            &[(110_000, (4_000, 0)), (110_000, (0, 16_000))],
            9_024,
        ),
    ];
    for (case, tokens, lead_ms, sends, owed) in cases {
        for (role, live_rate) in [
            (Role::Single, 2_000),
            (Role::Prefill, 500),
            (Role::Prefill, 0),
        ] {
            let ll = LeastLoad::new(0.15, 1_024, 2_000.0);
            let mut row = waiting(role, sends.len() as u32, tokens, lead_ms);
            row.load.as_mut().expect("a report").live_rate = live_rate;
            for &(at_micros, size) in sends {
                send(&ll, &row, at_micros, size);
            }
            let case = format!("{case}, {role:?} at {live_rate}");
            assert_owed(&ll, &facts(), row, owed, &case);
        }
    }
}

#[test]
fn the_report_delay_and_the_time_limit_date_what_an_estimate_covers() {
    // The limit and the delay in milliseconds, the clock, the send's instant, and the tokens owed.
    type Case = (Option<u32>, Option<u32>, u64, u64, u32);
    let cases: [Case; 8] = [
        (None, Some(50), 125_000, 50_000, 5_024),
        (None, Some(50), 125_000, 50_001, 4_000),
        (None, Some(50), 125_000, 70_000, 4_000),
        (None, Some(50), 125_000, 70_001, 8_000),
        (Some(30), None, 145_000, 115_000, 5_024),
        (Some(30), None, 145_000, 115_001, 4_000),
        (Some(30), None, 160_000, 125_000, 5_024),
        (Some(30), None, 160_000, 130_001, 8_000),
    ];
    for (ttl_ms, delay_ms, now_micros, at_micros, owed) in cases {
        let ll = under(ttl_ms, delay_ms);
        let row = waiting(Role::Single, 1, 4_000, LEAD_MS);
        send(&ll, &row, at_micros, (4_000, 0));
        let facts = RequestFacts {
            now_micros,
            ..facts()
        };
        let case = format!("limit {ttl_ms:?}, delay {delay_ms:?}, sent at {at_micros}");
        assert_owed(&ll, &facts, row, owed, &case);
    }
}

#[test]
fn a_send_counted_ahead_of_its_dispatch_is_owed_beside_an_estimate() {
    for role in [Role::Single, Role::Prefill, Role::Decode, Role::Encode] {
        for (since_decision, owed) in [(None, 8_000), (Some(0), 4_000)] {
            let ll = LeastLoad::new(0.15, 1_024, 2_000.0);
            let row = waiting(role, 1, 4_000, LEAD_MS);
            let lease = Lease {
                issued_micros: 110_000,
                tokens: 4_000,
                ..Lease::default()
            };
            let target = target_of(&row);
            ll.sent
                .dispatched(&lease, &target, Side::Single, since_decision, || true);
            let case = format!("{role:?}, since the decision: {since_decision:?}");
            assert_owed(&ll, &facts(), row, owed, &case);
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn an_estimate_elsewhere_leaves_a_half_measured_pair_of_decoders_as_it_was() {
    let pages = [kv_page([60_000; DECODE_PAGE])];
    let decode_kv = DecodeKv {
        pages: &pages,
        mean_active_tokens: 60_000,
        pool_rows: 2,
        covered: false,
        #[cfg(feature = "in-process")]
        unread: None,
    };
    let ll = LeastLoad::new(0.15, 1_024, 2_000.0);
    let mut measured = waiting(Role::Decode, 0, 1_000, 0);
    measured.decode_slot = std::num::NonZeroU32::new(1);
    let unmeasured = Candidate {
        position: 1,
        id: WorkerId(2_001),
        ..waiting(Role::Decode, 0, 2_000, 0)
    };
    for estimates in [false, true] {
        let facts = RequestFacts {
            decode_kv: Some(&decode_kv),
            estimates,
            ..facts()
        };
        let mut scores = [0.0f32; 2];
        ll.score(&facts, &[measured, unmeasured], &kept(2), &mut scores);
        assert_eq!(scores, [1.0, 0.0], "an estimate elsewhere: {estimates}");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_send_of_no_size_that_lands_as_the_shared_tokens_are_read_keeps_the_whole_sum() {
    use crate::tracking::rank_credit::tests::on_next_lock_lanes_pause;

    for rows in [2usize, 3] {
        let ll = Arc::new(LeastLoad::new(0.15, 1_024, 2_000.0));
        let row = waiting(Role::Single, 2, 4_000, LEAD_MS);
        send(&ll, &row, 110_000, (4_000, 0));
        let late = Arc::clone(&ll);
        on_next_lock_lanes_pause(move || send(&late, &row, 111_000, (0, 0)));

        let peer = |position: u32, tokens: u32| Candidate {
            position,
            id: WorkerId(2_000 + u64::from(position)),
            ..waiting(Role::Single, 0, tokens, 0)
        };
        let pool = [row, peer(1, 9_024), peer(2, 20_000)];
        let mut scores = [0.0f32; 3];
        ll.score(&facts(), &pool, &kept(rows as u32), &mut scores[..rows]);
        assert_eq!(scores[0], scores[1], "{rows} rows: {scores:?}");
    }
}

#[test]
fn an_estimate_older_than_the_clock_covers_no_send() {
    let ll = LeastLoad::new(0.15, 1_024, 2_000.0);
    let mut row = waiting(Role::Single, 1, 4_000, LEAD_MS);
    row.load_sampled_at_micros = 0;
    send(&ll, &row, 10_000, (4_000, 0));
    assert_owed(&ll, &facts(), row, 8_000, "no date");
}
