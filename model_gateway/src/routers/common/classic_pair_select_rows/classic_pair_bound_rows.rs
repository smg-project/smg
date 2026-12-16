//! In the normal pass, `pair_pass` checks the admission bound only for open prefills
//! with an open partner. If all such candidates are full, the route waits on
//! `at_capacity` even if a prefill without an open partner has room. With no open
//! pair, placement fails before checking capacity unless the least-loaded default
//! finds a pair and checks its chosen prefill.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_pair_select_rows::classic_pair_bound_rows -- --ignored --nocapture
//! ```

use super::{fleet, write, Row, State};

const BOUND: u32 = 4;

fn rows() -> Vec<Row> {
    use State::{Down, Free, Over, Stalled};
    const BY_COUNT: &str = "power_of_two:least_requests";
    let bound = |name, shed, prefills, decodes| {
        fleet(name, (BY_COUNT, BY_COUNT), shed, prefills, decodes)
            .bound(BOUND)
            .sequence(2)
    };
    let at_bound = [(BOUND, Free), (BOUND + 1, Free)];
    let down = [(0, Down), (0, Down), (0, Down)];
    let over = [(2, Over), (1, Over), (0, Over)];
    vec![
        bound(
            "bound-every-prefill-at-capacity-and-no-decode-ready",
            false,
            at_bound,
            down,
        ),
        bound(
            "bound-the-prefill-at-capacity-has-the-only-open-partner",
            false,
            [(BOUND, Free), (1, Free)],
            [(0, Free), (0, Down), (0, Down)],
        ),
        bound(
            "bound-the-second-prefill-at-capacity-has-the-only-open-partner",
            false,
            [(1, Free), (BOUND, Free)],
            [(0, Down), (0, Free), (0, Down)],
        ),
        // Without shedding, an entirely overloaded decode pool opens by load.
        // Both prefills have partners but are full, so the route waits.
        bound(
            "bound-every-prefill-at-capacity-and-every-decode-over",
            false,
            at_bound,
            over,
        ),
        // Shedding rejects the overloaded pool before the bound applies.
        bound(
            "bound-every-prefill-at-capacity-and-every-decode-over-under-shedding",
            true,
            at_bound,
            over,
        ),
        // With every decode stalled, the least-loaded default applies.
        bound(
            "bound-every-prefill-at-capacity-and-every-decode-stalled",
            false,
            at_bound,
            [(2, Stalled), (1, Stalled), (0, Stalled)],
        ),
        bound(
            "bound-the-only-ready-prefill-at-capacity",
            false,
            [(BOUND, Free), (0, Down)],
            [(2, Free), (1, Free), (0, Free)],
        ),
        bound(
            "bound-a-prefill-with-room-and-an-open-partner-takes-the-request",
            false,
            [(BOUND, Free), (1, Free)],
            [(0, Free), (1, Free), (2, Free)],
        ),
    ]
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_pair_bound_rows() {
    write("pair_bound.json", "pair-bound", rows());
}
