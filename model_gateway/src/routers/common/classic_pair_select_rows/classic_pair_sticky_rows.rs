//! Placement asks the registry once per role, among prefills with open partners and then
//! among the pick's open partners. `PolicyRegistry::sticky_for` skips the override for
//! `consistent_hashing` and `manual` because those policies handle keys themselves.
//!
//! A valid `x-smg-routing-key` takes precedence over the caller's ID-derived key.
//! Turn and retry suffixes drop from header keys (`conv_t2_r1` becomes `conv`).
//! Without a key, each policy picks without setting a pin.
//!
//! The map separates pins by model and role. The cap uses each worker's in-flight
//! count for the key text alone. Below two requests a pin among candidates bypasses the policy.
//! At or above the cap, placement picks again for that role. Even a pick at the cap
//! takes the request, but the pin moves only to a different worker below the cap.
//!
//! With no usable pin, `delegate` puts the policy's pick ahead of older pins. Other
//! modes let the map choose without consulting the policy and append the new worker
//! behind earlier pins, so a returning worker can lead again.
//!
//! Both sticky recorders use a fresh map per run and skip eviction since rows are short.
//! Taking 100 times as many draws as replay cuts the standard deviation of recorded
//! shares to a tenth of replay's, reducing chance failures.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_pair_select_rows::classic_pair_sticky_rows -- --ignored --nocapture
//! ```

use axum::http::HeaderMap;
use openai_protocol::worker::WorkerStatus;
use serde::Serialize;

use super::{config_of, member, write, Answer, Bed, Cell, Member, State};
use crate::{
    config::types::{ManualAssignmentMode, RoutingKeyOverrideConfig},
    policies::{PolicyFactory, PolicyRegistry},
    routers::common::placement::{select_pair, PlacementInputs, Stated},
};

const BY_COUNT: &str = "power_of_two:least_requests";

const RING: &str = "consistent_hashing";

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Side {
    Prefill,
    Decode,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    /// `key` is the header value and `id` the caller's ID-derived key. On retries, `tried`
    /// holds the failed attempt's pool indices in (prefill, decode) order.
    Pick {
        key: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'static str>,
        model: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        tried: Option<(usize, usize)>,
    },
    Down(Side, usize),
    Up(Side, usize),
    /// Replace the in-flight request counts in pool order for subsequent steps.
    Loads(Side, Vec<u32>),
    /// Set the cap's per-worker counts for this key and side for subsequent steps.
    Held {
        key: &'static str,
        side: Side,
        on: Vec<u32>,
    },
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    /// The answer to each `Pick` step, in order.
    Sequence(Vec<Answer>),
    /// Nonzero (prefill index, decode index, count) triples for the last request.
    Counts {
        draws: u32,
        pairs: Vec<(usize, usize, u32)>,
    },
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    prefill_policy: &'static str,
    decode_policy: &'static str,
    /// The sticky map's assignment mode, in its configuration spelling.
    assignment: &'static str,
    prefills: Vec<Member>,
    decodes: Vec<Member>,
    steps: Vec<Step>,
    outcome: Outcome,
}

struct Sticky {
    cell: Cell,
    assignment: &'static str,
    steps: Vec<Step>,
}

impl Sticky {
    fn bed(&self) -> Bed {
        let mut bed = Bed::new(&self.cell);
        let assignment_mode = match self.assignment {
            "random" => ManualAssignmentMode::Random,
            "min_load" => ManualAssignmentMode::MinLoad,
            "min_group" => ManualAssignmentMode::MinGroup,
            "delegate" => ManualAssignmentMode::Delegate,
            other => panic!("{}: no assignment mode {other}", self.cell.name),
        };
        bed.policies = PolicyRegistry::with_override(
            config_of("random"),
            RoutingKeyOverrideConfig {
                enabled: true,
                eviction_interval_secs: 0,
                max_idle_secs: 0,
                assignment_mode,
                ..RoutingKeyOverrideConfig::default()
            },
        );
        let side = |policy: &str| PolicyFactory::create_from_config(&config_of(policy));
        bed.policies
            .set_prefill_policy(side(self.cell.prefill_policy));
        bed.policies
            .set_decode_policy(side(self.cell.decode_policy));
        bed
    }

    fn step(bed: &Bed, step: &Step) -> Option<Answer> {
        let pool = |side: Side| match side {
            Side::Prefill => &bed.prefills,
            Side::Decode => &bed.decodes,
        };
        match step {
            Step::Pick {
                key,
                id,
                model,
                tried,
            } => {
                let mut headers = HeaderMap::new();
                if let Some(key) = key {
                    headers.insert("x-smg-routing-key", key.parse().expect("the key's text"));
                }
                let tried: Vec<String> = tried.map_or_else(Vec::new, |(prefill, decode)| {
                    vec![
                        bed.prefills[prefill].base_url().to_string(),
                        bed.decodes[decode].base_url().to_string(),
                    ]
                });
                let inputs = PlacementInputs {
                    headers: Some(&headers),
                    rid_key: *id,
                    tried: &tried,
                    ..PlacementInputs::default()
                };
                Some(bed.answer(&select_pair(
                    &bed.registry,
                    &bed.policies,
                    model,
                    &bed.pairs,
                    None,
                    None,
                    inputs,
                    Stated::nothing,
                    None,
                )))
            }
            Step::Down(side, place) => {
                pool(*side)[*place].set_status(WorkerStatus::NotReady);
                None
            }
            Step::Up(side, place) => {
                pool(*side)[*place].set_status(WorkerStatus::Ready);
                None
            }
            Step::Loads(side, loads) => {
                for (worker, &want) in pool(*side).iter().zip(loads) {
                    while worker.load() < want as usize {
                        worker.increment_load();
                    }
                    while worker.load() > want as usize {
                        worker.decrement_load();
                    }
                }
                None
            }
            Step::Held { key, side, on } => {
                for (worker, &want) in pool(*side).iter().zip(on) {
                    while worker.routing_key_inflight(key) < want as usize {
                        worker.increment_routing_key_load(key);
                    }
                    while worker.routing_key_inflight(key) > want as usize {
                        worker.decrement_routing_key_load(key);
                    }
                }
                None
            }
        }
    }

    fn run(&self) -> Vec<Answer> {
        let bed = self.bed();
        self.steps
            .iter()
            .filter_map(|step| Self::step(&bed, step))
            .collect()
    }

    fn row(self, outcome: Outcome) -> Row {
        Row {
            name: self.cell.name,
            prefill_policy: self.cell.prefill_policy,
            decode_policy: self.cell.decode_policy,
            assignment: self.assignment,
            prefills: self.cell.prefills,
            decodes: self.cell.decodes,
            steps: self.steps,
            outcome,
        }
    }

    fn sequence(self) -> Row {
        let first = self.run();
        for _ in 0..19 {
            assert!(
                self.run() == first,
                "{}: a sequence row must not depend on a draw",
                self.cell.name
            );
        }
        self.row(Outcome::Sequence(first))
    }

    fn drawn(self) -> Row {
        const DRAWS: u32 = 600_000;
        let mut counts = vec![vec![0u32; self.cell.decodes.len()]; self.cell.prefills.len()];
        for _ in 0..DRAWS {
            match self.run().pop() {
                Some(Answer::Pair(prefill, decode)) => counts[prefill][decode] += 1,
                _ => panic!("{}: a drawn row places its last request", self.cell.name),
            }
        }
        let pairs = counts
            .iter()
            .enumerate()
            .flat_map(|(prefill, row)| {
                row.iter()
                    .enumerate()
                    .filter(|(_, &count)| count > 0)
                    .map(move |(decode, &count)| (prefill, decode, count))
            })
            .collect();
        self.row(Outcome::Counts {
            draws: DRAWS,
            pairs,
        })
    }
}

fn open(
    name: &'static str,
    policies: (&'static str, &'static str),
    assignment: &'static str,
    prefills: [u32; 3],
    decodes: [u32; 3],
    steps: Vec<Step>,
) -> Sticky {
    let side = |loads: [u32; 3]| {
        loads
            .iter()
            .map(|&in_flight| member(in_flight, State::Free, None))
            .collect()
    };
    Sticky {
        cell: Cell {
            name,
            prefill_policy: policies.0,
            decode_policy: policies.1,
            shed: false,
            prefill_bound: None,
            wire: None,
            prefills: side(prefills),
            decodes: side(decodes),
        },
        assignment,
        steps,
    }
}

/// Same partners as [`super::fleet`], with `delegate` on both sides.
fn two_transports(
    name: &'static str,
    prefills: [u32; 2],
    decodes: [u32; 3],
    steps: Vec<Step>,
) -> Sticky {
    let [p0, p1] = prefills;
    let [d0, d1, d2] = decodes;
    Sticky {
        cell: Cell {
            name,
            prefill_policy: BY_COUNT,
            decode_policy: BY_COUNT,
            shed: false,
            prefill_bound: None,
            wire: None,
            prefills: vec![
                member(p0, State::Free, Some("a")),
                member(p1, State::Free, Some("b")),
            ],
            decodes: vec![
                member(d0, State::Free, Some("a")),
                member(d1, State::Free, Some("b")),
                member(d2, State::Free, None),
            ],
        },
        assignment: "delegate",
        steps,
    }
}

fn keyed(key: &'static str) -> Step {
    under(key, "m")
}

fn under(key: &'static str, model: &'static str) -> Step {
    asked(Some(key), None, model)
}

fn keyless() -> Step {
    asked(None, None, "m")
}

fn by_id(key: &'static str) -> Step {
    asked(None, Some(key), "m")
}

fn with_id(key: &'static str, id: &'static str) -> Step {
    asked(Some(key), Some(id), "m")
}

fn asked(key: Option<&'static str>, id: Option<&'static str>, model: &'static str) -> Step {
    Step::Pick {
        key,
        id,
        model,
        tried: None,
    }
}

fn retried(key: &'static str, prefill: usize, decode: usize) -> Step {
    Step::Pick {
        key: Some(key),
        id: None,
        model: "m",
        tried: Some((prefill, decode)),
    }
}

fn loads(side: Side, loads: [u32; 3]) -> Step {
    Step::Loads(side, loads.to_vec())
}

fn held(key: &'static str, side: Side, on: [u32; 3]) -> Step {
    Step::Held {
        key,
        side,
        on: on.to_vec(),
    }
}

fn rows() -> Vec<Row> {
    use Side::{Decode, Prefill};
    use Step::{Down, Up};
    const DELEGATE: &str = "delegate";
    const COUNTS: (&str, &str) = (BY_COUNT, BY_COUNT);
    const DRAWS: (&str, &str) = ("random", "random");
    vec![
        open(
            "sticky-pair-delegate-a-key-keeps-its-pair-past-the-loads",
            COUNTS,
            DELEGATE,
            [3, 1, 2],
            [2, 0, 1],
            vec![
                keyed("k1"),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                keyed("k1"),
                keyed("k2"),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-a-request-with-no-key-is-each-policys-own",
            COUNTS,
            DELEGATE,
            [3, 1, 2],
            [2, 0, 1],
            vec![
                keyless(),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                keyless(),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-one-key-pins-apart-under-two-models",
            COUNTS,
            DELEGATE,
            [3, 1, 2],
            [2, 0, 1],
            vec![
                under("k1", "m1"),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                under("k1", "m2"),
                loads(Prefill, [9, 9, 0]),
                loads(Decode, [9, 9, 0]),
                under("k1", "m1"),
                under("k1", "m2"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-a-key-from-the-requests-id-pins-as-a-headers-does-and-behind-it",
            COUNTS,
            DELEGATE,
            [3, 1, 2],
            [2, 0, 1],
            vec![
                keyed("k1"),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                by_id("k2"),
                loads(Prefill, [9, 9, 0]),
                loads(Decode, [9, 9, 0]),
                by_id("k1"),
                with_id("k1", "k2"),
                with_id("k3", "k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-a-keys-turns-and-retries-share-its-pair-and-its-cap",
            COUNTS,
            DELEGATE,
            [3, 1, 2],
            [2, 0, 1],
            vec![
                keyed("conv_t1"),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                keyed("conv_t2_r1"),
                held("conv", Prefill, [0, 2, 0]),
                keyed("conv_t3"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-min-load-a-new-key-takes-each-sides-least-load-and-keeps-it",
            DRAWS,
            "min_load",
            [3, 1, 2],
            [2, 0, 1],
            vec![
                keyed("k1"),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                keyed("k1"),
                keyed("k2"),
                keyed("k1"),
            ],
        )
        .sequence(),
        // `min_group` prefers the fewest distinct keys in flight even on a busier worker.
        open(
            "sticky-pair-min-group-a-new-key-takes-each-sides-fewest-keys",
            DRAWS,
            "min_group",
            [0, 5, 0],
            [5, 0, 0],
            vec![
                held("x1", Prefill, [1, 0, 1]),
                held("x2", Prefill, [1, 0, 0]),
                held("x1", Decode, [1, 1, 0]),
                held("x2", Decode, [0, 1, 0]),
                keyed("k1"),
                held("k1", Prefill, [0, 1, 0]),
                held("x3", Prefill, [0, 1, 0]),
                held("x4", Prefill, [0, 1, 0]),
                held("k1", Decode, [0, 0, 1]),
                held("x3", Decode, [0, 0, 1]),
                held("x4", Decode, [0, 0, 1]),
                keyed("k2"),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-random-a-new-key-is-drawn-on-each-side",
            COUNTS,
            "random",
            [3, 1, 2],
            [2, 0, 1],
            vec![keyed("k1"), keyed("k1")],
        )
        .drawn(),
        open(
            "sticky-pair-the-prefills-cap-moves-the-prefill-alone",
            COUNTS,
            DELEGATE,
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                held("k1", Prefill, [0, 2, 0]),
                loads(Prefill, [0, 3, 2]),
                keyed("k1"),
                held("k1", Prefill, [0, 0, 0]),
                loads(Prefill, [9, 0, 9]),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-the-decodes-cap-moves-the-decode-alone",
            COUNTS,
            DELEGATE,
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                held("k1", Decode, [0, 2, 0]),
                loads(Decode, [0, 3, 2]),
                keyed("k1"),
                held("k1", Decode, [0, 0, 0]),
                loads(Decode, [9, 0, 9]),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-at-the-cap-a-pinned-prefill-picked-again-keeps-its-pin",
            COUNTS,
            DELEGATE,
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                held("k1", Prefill, [0, 2, 0]),
                keyed("k1"),
                held("k1", Prefill, [0, 0, 0]),
                loads(Prefill, [0, 5, 9]),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-at-the-cap-a-pick-at-the-cap-too-moves-no-pin",
            COUNTS,
            DELEGATE,
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                held("k1", Prefill, [2, 2, 0]),
                loads(Prefill, [0, 3, 2]),
                keyed("k1"),
                held("k1", Prefill, [0, 0, 0]),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-delegate-a-prefill-down-moves-its-pin-for-good",
            COUNTS,
            DELEGATE,
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                Down(Prefill, 1),
                keyed("k1"),
                Up(Prefill, 1),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-delegate-a-decode-down-moves-its-pin-for-good",
            COUNTS,
            DELEGATE,
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                Down(Decode, 1),
                keyed("k1"),
                Up(Decode, 1),
                keyed("k1"),
            ],
        )
        .sequence(),
        // When the replacement goes down, `delegate` reuses the role's earlier pin
        // despite its higher load.
        open(
            "sticky-pair-delegate-a-prefill-down-again-goes-back-to-the-one-before",
            COUNTS,
            DELEGATE,
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                Down(Prefill, 1),
                keyed("k1"),
                Up(Prefill, 1),
                loads(Prefill, [1, 5, 0]),
                Down(Prefill, 0),
                keyed("k1"),
                Up(Prefill, 0),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-delegate-a-decode-down-again-goes-back-to-the-one-before",
            COUNTS,
            DELEGATE,
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                Down(Decode, 1),
                keyed("k1"),
                Up(Decode, 1),
                loads(Decode, [1, 5, 0]),
                Down(Decode, 0),
                keyed("k1"),
                Up(Decode, 0),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-min-load-a-prefill-down-lends-the-key-another-until-it-is-back",
            DRAWS,
            "min_load",
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                Down(Prefill, 1),
                keyed("k1"),
                Up(Prefill, 1),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-min-load-a-decode-down-lends-the-key-another-until-it-is-back",
            DRAWS,
            "min_load",
            [1, 0, 2],
            [1, 0, 2],
            vec![
                keyed("k1"),
                Down(Decode, 1),
                keyed("k1"),
                Up(Decode, 1),
                keyed("k1"),
            ],
        )
        .sequence(),
        two_transports(
            "sticky-pair-a-pinned-decode-no-partner-of-the-new-prefill-is-placed-again",
            [0, 1],
            [0, 1, 2],
            vec![
                keyed("k1"),
                Down(Prefill, 0),
                keyed("k1"),
                Up(Prefill, 0),
                keyed("k1"),
            ],
        )
        .sequence(),
        two_transports(
            "sticky-pair-a-pinned-decode-that-pairs-with-both-prefills-stays",
            [0, 1],
            [5, 5, 0],
            vec![
                keyed("k1"),
                Down(Prefill, 0),
                keyed("k1"),
                Up(Prefill, 0),
                keyed("k1"),
            ],
        )
        .sequence(),
        two_transports(
            "sticky-pair-a-pinned-prefill-with-no-open-partner-is-placed-again",
            [0, 1],
            [0, 1, 9],
            vec![
                keyed("k1"),
                Down(Decode, 0),
                Down(Decode, 2),
                keyed("k1"),
                Up(Decode, 0),
                Up(Decode, 2),
                keyed("k1"),
            ],
        )
        .sequence(),
        // Each side avoids the failed engine while an untried candidate remains.
        open(
            "sticky-pair-delegate-a-retry-steps-off-its-pair-and-moves-both-pins",
            COUNTS,
            DELEGATE,
            [1, 0, 2],
            [1, 0, 2],
            vec![keyed("k1"), retried("k1", 1, 1), keyed("k1")],
        )
        .sequence(),
        open(
            "sticky-pair-min-load-a-retry-steps-off-its-pair-for-that-request",
            DRAWS,
            "min_load",
            [1, 0, 2],
            [1, 0, 2],
            vec![keyed("k1"), retried("k1", 1, 1), keyed("k1")],
        )
        .sequence(),
        open(
            "sticky-pair-a-hash-prefill-is-the-rings-beside-a-pinned-decode",
            (RING, BY_COUNT),
            DELEGATE,
            [3, 1, 2],
            [2, 0, 1],
            vec![
                keyed("k1"),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                keyed("k1"),
                keyed("k2"),
                keyed("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-pair-a-hash-decode-is-the-rings-beside-a-pinned-prefill",
            (BY_COUNT, RING),
            DELEGATE,
            [3, 1, 2],
            [2, 0, 1],
            vec![
                keyed("k1"),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                keyed("k1"),
                keyed("k2"),
                keyed("k1"),
            ],
        )
        .sequence(),
    ]
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_pair_sticky_rows() {
    write("pair_sticky.json", "pair-sticky", rows());
}
