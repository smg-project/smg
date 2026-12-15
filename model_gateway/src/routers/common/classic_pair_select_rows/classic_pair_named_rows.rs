//! Only `consistent_hashing` uses `x-smg-target-worker` to pick a worker. Each time
//! `pair_pass` calls it, `target_among` indexes that side's candidates from zero.
//! These are eligible prefills with an open partner or, for decode, the chosen
//! prefill's open partners. An invalid index makes that side refuse the request
//! without trying another worker or switching prefills.
//!
//! A strict target skips admission prefilters and retry exclusions on that side.
//! A named prefill at its admission bound makes the route wait. A named decode with
//! no free room still takes the request in these rows.
//! On a side without a strict target, admission and retry filters still apply.
//!
//! With every decode overloaded, placement sheds the pool if configured to shed,
//! or picks the chosen prefill's least-loaded partner otherwise. With all prefills
//! overloaded and shedding off, the policies here give way to the least-loaded default
//! for both sides. Neither fallback uses the target for the choice it makes by load.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_pair_select_rows::classic_pair_named_rows -- --ignored --nocapture
//! ```

use axum::http::HeaderMap;

use super::{member, write, Answer, Bed, Cell, Member, Outcome, Row, State};

const RING: &str = "consistent_hashing";

const BY_COUNT: &str = "power_of_two:least_requests";

const BOUND: u32 = 4;

struct Named {
    cell: Cell,
    target: &'static str,
    tried: Option<(usize, usize)>,
}

impl Named {
    fn retried(mut self, prefill: usize, decode: usize) -> Self {
        self.tried = Some((prefill, decode));
        self
    }

    fn run(&self, requests: u32) -> Vec<Answer> {
        let bed = Bed::new(&self.cell);
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-smg-target-worker",
            self.target.parse().expect("the header's text"),
        );
        let tried: Vec<String> = self.tried.map_or_else(Vec::new, |(prefill, decode)| {
            vec![
                bed.prefills[prefill].base_url().to_string(),
                bed.decodes[decode].base_url().to_string(),
            ]
        });
        (0..requests)
            .map(|_| bed.pick_with(Some(&headers), &tried))
            .collect()
    }

    fn sequence(self, requests: u32) -> Row {
        let first = self.run(requests);
        for _ in 0..19 {
            assert!(
                self.run(requests) == first,
                "{}: a sequence row must not depend on a draw",
                self.cell.name
            );
        }
        let (target, tried) = (self.target, self.tried);
        let mut row = self.cell.row(requests, Outcome::Sequence(first));
        row.target = Some(target);
        row.tried = tried;
        row
    }
}

/// With no KV transports on HTTP, every prefill pairs with every decode.
fn named(
    name: &'static str,
    policies: (&'static str, &'static str),
    target: &'static str,
    prefills: &[(u32, State)],
    decodes: &[(u32, State)],
) -> Named {
    let members = |side: &[(u32, State)]| -> Vec<Member> {
        side.iter()
            .map(|&(held, state)| member(held, state, None))
            .collect()
    };
    Named {
        cell: Cell {
            name,
            prefill_policy: policies.0,
            decode_policy: policies.1,
            shed: false,
            prefill_bound: None,
            wire: None,
            prefills: members(prefills),
            decodes: members(decodes),
        },
        target,
        tried: None,
    }
}

fn rows() -> Vec<Row> {
    use State::{Down, Free, Over};
    const BOTH: (&str, &str) = (RING, RING);
    const PREFILL: (&str, &str) = (RING, BY_COUNT);
    const DECODE: (&str, &str) = (BY_COUNT, RING);
    let free = [(0, Free), (0, Free), (0, Free)];
    let pair = [(0, Free), (0, Free)];
    let held = [(3, Free), (1, Free), (2, Free)];
    let over = [(3, Over), (1, Over)];
    // Prefill 0 pairs with decodes 0, 2 and 3. The lighter prefill 1 pairs with 1 and 2,
    // so its second partner is decode 2 and it has no third partner.
    let apart = |name: &'static str, target: &'static str| Named {
        cell: Cell {
            name,
            prefill_policy: BY_COUNT,
            decode_policy: RING,
            shed: false,
            prefill_bound: None,
            wire: None,
            prefills: vec![member(2, Free, Some("a")), member(0, Free, Some("b"))],
            decodes: vec![
                member(0, Free, Some("a")),
                member(0, Free, Some("b")),
                member(0, Free, None),
                member(0, Free, Some("a")),
            ],
        },
        target,
        tried: None,
    };
    let mut shedding = named(
        "named-both-every-decode-over-under-shedding",
        BOTH,
        "0",
        &pair,
        &over,
    );
    shedding.cell.shed = true;
    let mut at_bound = named(
        "named-both-the-named-prefill-at-its-bound-keeps-the-request",
        BOTH,
        "0",
        &[(BOUND, Free), (0, Free)],
        &pair,
    );
    at_bound.cell = at_bound.cell.bound(BOUND);
    let mut full = named(
        "named-both-the-named-decode-with-no-free-room-is-taken",
        BOTH,
        "0",
        &pair,
        &pair,
    );
    full.cell = full.cell.rooms([2, 0, 0]);
    let mut roomy = named(
        "named-prefill-the-decode-side-keeps-the-decodes-with-a-room",
        PREFILL,
        "1",
        &free,
        &held,
    );
    roomy.cell = roomy.cell.rooms([0, 2, 0]);
    let mut full_alone = named(
        "named-decode-the-named-decode-with-no-free-room-is-taken",
        DECODE,
        "0",
        &[(1, Free), (0, Free)],
        &pair,
    );
    full_alone.cell = full_alone.cell.rooms([2, 0, 0]);
    // The gRPC runtime preference excludes both workers at index 0 despite the lighter prefill.
    let first_partners = Named {
        cell: Cell {
            name: "named-decode-is-counted-among-the-first-partners",
            prefill_policy: BY_COUNT,
            decode_policy: RING,
            shed: false,
            prefill_bound: None,
            wire: Some("grpc"),
            prefills: vec![member(0, Free, None).on("unknown"), member(3, Free, None)],
            decodes: vec![
                member(0, Free, None).on("unknown"),
                member(0, Free, None),
                member(0, Free, None),
            ],
        },
        target: "1",
        tried: None,
    };
    vec![
        named(
            "named-both-each-side-counts-the-workers-that-can-be-sent-to",
            BOTH,
            "1",
            &[(0, Free), (0, Down), (0, Free), (0, Free)],
            &[(0, Free), (0, Free), (0, Down), (0, Free)],
        )
        .sequence(2),
        named(
            "named-both-a-prefill-over-its-thresholds-is-not-counted",
            BOTH,
            "0",
            &[(0, Over), (0, Free), (0, Free)],
            &pair,
        )
        .sequence(2),
        named(
            "named-both-a-number-past-the-prefills-is-refused",
            BOTH,
            "2",
            &pair,
            &free,
        )
        .sequence(2),
        named(
            "named-both-a-number-past-the-partners-is-refused",
            BOTH,
            "2",
            &free,
            &pair,
        )
        .sequence(2),
        named(
            "named-both-a-text-that-is-no-number-is-refused",
            BOTH,
            "first",
            &pair,
            &pair,
        )
        .sequence(2),
        at_bound.sequence(2),
        full.sequence(2),
        named(
            "named-both-every-decode-over-goes-by-load",
            BOTH,
            "0",
            &pair,
            &over,
        )
        .sequence(2),
        shedding.sequence(2),
        named(
            "named-both-every-prefill-over-pairs-by-load",
            BOTH,
            "0",
            &[(5, Over), (0, Over)],
            &[(2, Free), (0, Free)],
        )
        .sequence(2),
        named(
            "named-both-a-retry-keeps-the-named-pair",
            BOTH,
            "1",
            &free,
            &free,
        )
        .retried(1, 1)
        .sequence(2),
        named(
            "named-prefill-the-decode-is-its-own-policys-pick",
            PREFILL,
            "2",
            &free,
            &held,
        )
        .sequence(2),
        named(
            "named-prefill-a-number-past-the-prefills-is-refused",
            PREFILL,
            "3",
            &free,
            &held,
        )
        .sequence(2),
        // The least-loaded decode is full, so the next lightest takes this request.
        roomy.sequence(2),
        named(
            "named-prefill-a-retry-keeps-the-prefill-and-leaves-the-decode",
            PREFILL,
            "0",
            &free,
            &held,
        )
        .retried(0, 1)
        .sequence(2),
        named(
            "named-decode-is-counted-behind-the-prefill-its-policy-picks",
            DECODE,
            "1",
            &[(2, Free), (0, Free), (1, Free)],
            &[(0, Free), (0, Down), (0, Free), (0, Free)],
        )
        .sequence(2),
        apart("named-decode-is-counted-among-the-picks-partners", "1").sequence(2),
        apart(
            "named-decode-a-number-past-the-picks-partners-is-refused",
            "2",
        )
        .sequence(2),
        named(
            "named-decode-every-decode-over-goes-by-load",
            DECODE,
            "0",
            &[(1, Free), (0, Free)],
            &over,
        )
        .sequence(2),
        full_alone.sequence(2),
        first_partners.sequence(2),
        named(
            "named-decode-a-retry-leaves-the-prefill-and-keeps-the-decode",
            DECODE,
            "0",
            &pair,
            &pair,
        )
        .retried(0, 0)
        .sequence(2),
        // The only free decode pairs with a down prefill. The default takes the overloaded
        // prefill and its overloaded partner without consulting the decode target.
        Named {
            cell: Cell {
                name: "named-decode-no-open-prefill-pairs-by-load",
                prefill_policy: BY_COUNT,
                decode_policy: RING,
                shed: false,
                prefill_bound: None,
                wire: None,
                prefills: vec![member(0, Over, Some("a")), member(0, Down, Some("b"))],
                decodes: vec![member(0, Over, Some("a")), member(0, Free, Some("b"))],
            },
            target: "0",
            tried: None,
        }
        .sequence(2),
    ]
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_pair_named_rows() {
    write("pair_named.json", "pair-named", rows());
}
