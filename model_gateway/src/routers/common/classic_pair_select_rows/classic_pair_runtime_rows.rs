//! On gRPC, `PdWire::mismatch` separates different known runtimes. An unknown runtime
//! can pair with any runtime, subject to transport compatibility.
//!
//! If any eligible prefill has an open partner on its own known runtime, `pair_pass`
//! considers only such prefills, with no preference between known runtimes. Only those
//! prefills face any admission bound, and the decode must share the pick's runtime.
//! Otherwise each eligible prefill can use any of its open partners.
//! The least-loaded default ignores this preference.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_pair_select_rows::classic_pair_runtime_rows -- --ignored --nocapture
//! ```

use super::{member, write, Cell, Member, Row, State};

const BY_COUNT: &str = "power_of_two:least_requests";

const BOUND: u32 = 4;

fn cell(name: &'static str, shed: bool, prefills: Vec<Member>, decodes: Vec<Member>) -> Cell {
    Cell {
        name,
        prefill_policy: BY_COUNT,
        decode_policy: BY_COUNT,
        shed,
        prefill_bound: None,
        wire: Some("grpc"),
        prefills,
        decodes,
    }
}

/// Both prefills can pair with both decodes. Only index 1 on each side has a known runtime.
fn mixed(
    name: &'static str,
    shed: bool,
    prefills: [(u32, State); 2],
    decodes: [(u32, State); 2],
) -> Cell {
    let [(p0, s0), (p1, s1)] = prefills;
    let [(d0, t0), (d1, t1)] = decodes;
    cell(
        name,
        shed,
        vec![member(p0, s0, None).on("unknown"), member(p1, s1, None)],
        vec![member(d0, t0, None).on("unknown"), member(d1, t1, None)],
    )
}

fn rows() -> Vec<Row> {
    use State::{Down, Free, Over};
    let busier = [(0, Free), (3, Free)];
    let over = [(0, Over), (3, Over)];
    vec![
        mixed(
            "runtime-a-pair-on-one-known-runtime-goes-first",
            false,
            busier,
            busier,
        )
        .sequence(2),
        // The route waits for the known pair even though the other prefill has room.
        mixed(
            "runtime-the-known-prefill-at-its-bound-keeps-the-request",
            false,
            [(0, Free), (BOUND, Free)],
            [(0, Free), (0, Free)],
        )
        .bound(BOUND)
        .sequence(2),
        mixed(
            "runtime-the-known-prefill-not-ready-leaves-every-pair",
            false,
            [(0, Free), (0, Down)],
            busier,
        )
        .sequence(2),
        mixed(
            "runtime-the-known-prefill-over-leaves-every-pair",
            false,
            [(1, Free), (0, Over)],
            busier,
        )
        .sequence(2),
        mixed(
            "runtime-the-known-decode-not-ready-pairs-with-any-partner",
            false,
            [(5, Free), (1, Free)],
            [(0, Free), (0, Down)],
        )
        .sequence(2),
        // With all decodes overloaded, runtime outranks load unless shedding blocks the pool.
        mixed(
            "runtime-every-decode-over-keeps-the-known-pair",
            false,
            busier,
            over,
        )
        .sequence(2),
        mixed(
            "runtime-every-decode-over-under-shedding",
            true,
            busier,
            over,
        )
        .sequence(2),
        mixed(
            "runtime-every-prefill-over-pairs-by-load-with-any-partner",
            false,
            [(5, Over), (0, Over)],
            busier,
        )
        .sequence(2),
        cell(
            "runtime-two-known-runtimes-pair-apart",
            false,
            vec![member(2, Free, None).on("other"), member(1, Free, None)],
            vec![member(0, Free, None), member(0, Free, None).on("other")],
        )
        .sequence(2),
        cell(
            "runtime-a-known-prefill-with-no-partner-on-its-runtime-stands-behind",
            false,
            vec![member(0, Free, None).on("other"), member(3, Free, None)],
            vec![member(0, Free, None).on("unknown"), member(3, Free, None)],
        )
        .sequence(2),
    ]
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_pair_runtime_rows() {
    write("pair_runtime.json", "pair-runtime", rows());
}
