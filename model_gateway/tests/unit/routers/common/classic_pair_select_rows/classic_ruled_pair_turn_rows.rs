//! These rows record `select_pair` with round robin on both sides. Each pool applies the
//! request's filter before its policy and excludes unready workers even without a filter.
//! Narrowing a pool gives that candidate set its own rotation. An unchanged pool shares
//! its rotation with plain requests.
//!
//! Each policy starts new rotations from a shared counter. The rows give each rotation
//! a whole number of cycles regardless of its first worker. Recordings must agree
//! across fresh pools and policies.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_pair_select_rows::classic_ruled_pair_turn_rows -- --ignored --nocapture
//! ```

use serde::Serialize;
use smg_worker::identity::basic::Worker;

use super::{member, write, Answer, Bed, Cell, State, MODEL};
use crate::routers::common::placement::{select_pair, CandidateFilter, PlacementInputs, Stated};

const ROUNDS: usize = 600;
const SHOWN: usize = 12;
const TIMES: usize = 20;

/// `None` omits the filter. `Some` refuses only the listed positions, prefill then decode.
#[derive(Clone, Serialize)]
struct Asked {
    #[serde(skip_serializing_if = "Option::is_none")]
    refused: Option<[Vec<usize>; 2]>,
}

const fn plain() -> Asked {
    Asked { refused: None }
}

fn ruled(prefills: &[usize], decodes: &[usize]) -> Asked {
    Asked {
        refused: Some([prefills.to_vec(), decodes.to_vec()]),
    }
}

/// Pool entries put prefill before decode. `first` keeps the first `SHOWN` rounds of pairs.
/// `shares` counts rounds per request position, then by pool and worker.
#[derive(Serialize)]
struct Row {
    name: &'static str,
    workers: [usize; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    down: Option<[Vec<usize>; 2]>,
    round: Vec<Asked>,
    rounds: usize,
    first: Vec<Vec<[usize; 2]>>,
    shares: Vec<[Vec<usize>; 2]>,
}

struct Turns {
    name: &'static str,
    workers: [usize; 2],
    down: Option<[Vec<usize>; 2]>,
    round: Vec<Asked>,
}

impl Turns {
    /// Every worker starts idle and names no transport, so every prefill pairs with every decode.
    fn cell(&self) -> Cell {
        let pool = |side: usize| {
            let down = self.down.as_ref().map_or(&[][..], |down| &down[side][..]);
            let state = |place: usize| {
                if down.contains(&place) {
                    State::Down
                } else {
                    State::Free
                }
            };
            (0..self.workers[side])
                .map(|place| member(0, state(place), None))
                .collect()
        };
        Cell {
            name: self.name,
            prefill_policy: "round_robin",
            decode_policy: "round_robin",
            shed: false,
            prefill_bound: None,
            wire: None,
            prefills: pool(0),
            decodes: pool(1),
        }
    }

    fn placed(&self) -> Vec<Vec<[usize; 2]>> {
        let bed = Bed::new(&self.cell());
        let ask = |asked: &Asked| {
            let refused: Vec<&str> = asked
                .refused
                .iter()
                .flat_map(|[prefills, decodes]| {
                    let prefills = prefills.iter().map(|&place| bed.prefills[place].url());
                    prefills.chain(decodes.iter().map(|&place| bed.decodes[place].url()))
                })
                .collect();
            let rule = |worker: &dyn Worker| !refused.contains(&worker.url());
            let inputs = PlacementInputs {
                candidate_filter: asked
                    .refused
                    .is_some()
                    .then_some(&rule as CandidateFilter<'_>),
                ..PlacementInputs::default()
            };
            let placed = select_pair(
                &bed.registry,
                &bed.policies,
                MODEL,
                &bed.pairs,
                None,
                None,
                inputs,
                Stated::nothing,
                None,
            );
            match bed.answer(&placed) {
                Answer::Pair(prefill, decode) => [prefill, decode],
                Answer::None { role, why } => {
                    panic!("{}: no pair for the {role}: {why}", self.name)
                }
            }
        };
        (0..ROUNDS)
            .map(|_| self.round.iter().map(&ask).collect())
            .collect()
    }

    fn recorded(self) -> Row {
        let placed = self.placed();
        for _ in 1..TIMES {
            assert_eq!(self.placed(), placed, "{}: a recording differs", self.name);
        }
        let none = || [vec![0; self.workers[0]], vec![0; self.workers[1]]];
        let mut shares: Vec<[Vec<usize>; 2]> = self.round.iter().map(|_| none()).collect();
        for round in &placed {
            for (request, pair) in round.iter().enumerate() {
                for (side, &place) in pair.iter().enumerate() {
                    shares[request][side][place] += 1;
                }
            }
        }
        Row {
            name: self.name,
            workers: self.workers,
            down: self.down,
            round: self.round,
            rounds: ROUNDS,
            first: placed[..SHOWN].to_vec(),
            shares,
        }
    }
}

fn rows() -> Vec<Row> {
    let turns = |name, workers, round: Vec<Asked>| {
        Turns {
            name,
            workers,
            down: None,
            round,
        }
        .recorded()
    };
    let beside_one_down = |name, workers, down: [Vec<usize>; 2], round: Vec<Asked>| {
        Turns {
            name,
            workers,
            down: Some(down),
            round,
        }
        .recorded()
    };
    vec![
        turns(
            "ruled-pairs-turn-among-the-prefills-their-rule-takes",
            [3, 3],
            vec![ruled(&[0], &[])],
        ),
        turns(
            "ruled-pairs-turn-among-the-decodes-their-rule-takes",
            [3, 3],
            vec![ruled(&[], &[0])],
        ),
        turns(
            "a-rule-that-refuses-the-last-prefill-turns-the-first-two",
            [3, 3],
            vec![ruled(&[2], &[])],
        ),
        turns(
            "a-rule-that-refuses-the-last-decode-turns-the-first-two",
            [3, 3],
            vec![ruled(&[], &[2])],
        ),
        turns(
            "a-plain-pair-and-one-ruled-on-its-prefills-keep-their-own-turns",
            [3, 3],
            vec![plain(), ruled(&[0], &[])],
        ),
        turns(
            "a-plain-pair-and-one-ruled-on-its-decodes-keep-their-own-turns",
            [3, 3],
            vec![plain(), ruled(&[], &[0])],
        ),
        turns(
            "two-plain-pairs-and-one-ruled-on-its-prefills-keep-their-own-turns",
            [3, 4],
            vec![plain(), plain(), ruled(&[0], &[])],
        ),
        turns(
            "two-plain-pairs-and-one-ruled-on-its-decodes-keep-their-own-turns",
            [4, 3],
            vec![plain(), plain(), ruled(&[], &[0])],
        ),
        turns(
            "a-rule-that-takes-every-worker-takes-each-pools-turn",
            [3, 3],
            vec![plain(), ruled(&[], &[])],
        ),
        turns(
            "a-rule-that-narrows-both-pools-turns-a-rotation-of-each",
            [3, 3],
            vec![plain(), ruled(&[0], &[2])],
        ),
        turns(
            "two-rules-turn-two-rotations-of-the-prefills",
            [3, 3],
            vec![ruled(&[0], &[]), ruled(&[2], &[])],
        ),
        turns(
            "a-rule-that-takes-one-worker-of-each-pool-leaves-the-plain-pairs-their-turns",
            [3, 3],
            vec![plain(), ruled(&[0, 1], &[0, 1])],
        ),
        turns(
            "a-rule-that-refuses-two-of-five-decodes-turns-the-three-it-takes",
            [3, 5],
            vec![plain(), ruled(&[], &[1, 3])],
        ),
        beside_one_down(
            "a-prefill-the-rule-takes-that-is-not-ready-leaves-the-others-their-order",
            [4, 3],
            [vec![1], vec![]],
            vec![plain(), ruled(&[0], &[])],
        ),
        beside_one_down(
            "a-decode-the-rule-takes-that-is-not-ready-leaves-the-others-their-order",
            [3, 4],
            [vec![], vec![1]],
            vec![plain(), ruled(&[], &[0])],
        ),
    ]
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_ruled_pair_turn_rows() {
    write("ruled_pair_turns.json", "ruled-pair-turns", rows());
}
