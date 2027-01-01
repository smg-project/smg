use super::{RankCredit, SendSize};

#[test]
fn cut_to_clamps_values_above_most_and_preserves_flags() {
    let over_cases = [
        SendSize::MOST + 1,       // overlaps EARLY (1 << 30)
        SendSize::MOST + 42,      // overlaps EARLY + payload bits
        SendSize::ESTIMATE,       // overlaps ESTIMATE (1 << 31)
        SendSize::ESTIMATE | 123, // overlaps ESTIMATE + payload bits
        SendSize::ESTIMATE | SendSize::EARLY,
        u32::MAX, // overlaps ESTIMATE | EARLY | MOST
    ];

    let base_cases = [
        (SendSize::stated(100), false, false),
        (SendSize::stated(100).early(), false, true),
        (SendSize::estimated(50), true, false),
        (SendSize::estimated(50).early(), true, true),
    ];

    for (base, expect_unsized, expect_early) in base_cases {
        for tokens in over_cases {
            let cut = base.cut_to(tokens);
            assert_eq!(
                cut.is_unsized(),
                expect_unsized,
                "cut_to({tokens:#x}) must preserve ESTIMATE flag on {base:?}"
            );
            assert_eq!(
                cut.is_early(),
                expect_early,
                "cut_to({tokens:#x}) must preserve EARLY flag on {base:?}"
            );
            assert_eq!(
                cut.read(),
                SendSize::MOST,
                "cut_to({tokens:#x}) must clamp payload to MOST"
            );
            if expect_unsized {
                assert_eq!(cut.tokens(), 0);
                assert_eq!(cut.estimate(), SendSize::MOST);
            } else {
                assert_eq!(cut.tokens(), SendSize::MOST);
                assert_eq!(cut.estimate(), 0);
            }
        }
    }
}

#[test]
fn cut_to_keeps_exact_values_up_to_most_and_preserves_flags() {
    let exact_cases = [0, 1, 42, 1_000_000, SendSize::MOST - 1, SendSize::MOST];
    let base_cases = [
        (SendSize::stated(500), false, false),
        (SendSize::stated(500).early(), false, true),
        (SendSize::estimated(250), true, false),
        (SendSize::estimated(250).early(), true, true),
    ];

    for (base, expect_unsized, expect_early) in base_cases {
        for tokens in exact_cases {
            let cut = base.cut_to(tokens);
            assert_eq!(cut.is_unsized(), expect_unsized);
            assert_eq!(cut.is_early(), expect_early);
            assert_eq!(cut.read(), tokens);
            if expect_unsized {
                assert_eq!(cut.tokens(), 0);
                assert_eq!(cut.estimate(), tokens);
            } else {
                assert_eq!(cut.tokens(), tokens);
                assert_eq!(cut.estimate(), 0);
            }
        }
    }
}

#[test]
fn rank_credit_records_clamped_cut_to_without_flipping_to_unsized() {
    let row = RankCredit::default();
    let clamped = SendSize::stated(100).cut_to(u32::MAX);
    row.record(10, clamped);
    let sent = row.sent_now();
    assert_eq!(sent.requests, 1);
    assert_eq!(sent.unsized_requests, 0);
    assert_eq!(sent.tokens, u64::from(SendSize::MOST));
}
