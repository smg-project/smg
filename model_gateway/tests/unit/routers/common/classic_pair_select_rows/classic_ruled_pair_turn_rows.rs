//! The recorder of round robin's turns of a pair under a request's own
//! rule: a prefill pool and a decode pool, every worker pairing with every
//! worker of the other pool and holding nothing, and one round of requests
//! placed again and again by the gateway's pair placement (`select_pair`)
//! under round robin on both sides. A request of the round states no rule,
//! or a candidate filter that refuses the workers at the places it names,
//! of either pool. The pair placement recorder ([`super`]) lends its bed
//! and its writer; the rows are of a shape of their own, on a sheet of
//! their own.
//!
//! The placement narrows each side by a request's filter ahead of that
//! side's policy (the `admitted` test of `pair_pass` in `placement.rs`),
//! and round robin turns the rotation of the candidates it is handed
//! (`policies/round_robin.rs`): a narrowed set turns a rotation of its own.
//! So a pair under a rule takes no turn of the pool its rule narrows, and
//! the pairs with no rule keep that pool's turns to themselves. On a pool
//! its rule refuses no worker of, it takes the turn every pair takes. A
//! worker that is not ready is no candidate, under a rule or under none.
//!
//! A row holds the pairs its first rounds went to, a round a line, and of
//! each request of the round how many of the row's rounds each worker of
//! each pool took. A fresh policy starts a set it sees first at a count
//! all its sets share, so a rotation's first worker is this recording's
//! own. Each row's pools and round are sized so that every share is whole
//! wherever a rotation starts.
//!
//! A row is recorded twenty times from fresh pools and fresh policies and
//! must come out the same each time. To record this sheet again:
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_pair_select_rows::classic_ruled_pair_turn_rows -- --ignored --nocapture
//! ```

use serde::Serialize;
use smg_worker::identity::basic::Worker;

use super::{member, write, Answer, Bed, Cell, State, MODEL};
use crate::routers::common::placement::{select_pair, CandidateFilter, PlacementInputs, Stated};

/// The rounds a row places.
const ROUNDS: usize = 600;
/// The first rounds a row writes down whole.
const SHOWN: usize = 12;
/// The recordings a row must come out the same in.
const TIMES: usize = 20;

/// One request of a round: it states no rule, or a candidate filter that
/// refuses the workers at these places and no other: the prefills', then
/// the decodes'.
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

/// A recorded row: each pool's size, the workers that are not ready, the
/// round, how many rounds were placed, the pairs the first of them went
/// to, and of each request of the round how many rounds each worker took.
/// What names a worker of each pool stands the prefills' first.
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

/// A row before its answers are recorded.
struct Turns {
    name: &'static str,
    workers: [usize; 2],
    down: Option<[Vec<usize>; 2]>,
    round: Vec<Asked>,
}

impl Turns {
    /// The row's two pools as the bed takes them: each worker holds
    /// nothing and names no transport, so every prefill pairs with every
    /// decode.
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

    /// Every round of the row from fresh pools under fresh policies: the
    /// pair each request went to, the prefill's place and the decode's.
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
        // The two workers a rule takes of a pool share its pairs, turn
        // about, and the other pool goes round whole.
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
        // A ruled pair takes no turn of the pool its rule narrows: the
        // pairs with no rule go round all three workers of it beside the
        // ruled one. Both kinds turn the other pool's one rotation.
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
        // A filter that refuses nobody narrows nothing.
        turns(
            "a-rule-that-takes-every-worker-takes-each-pools-turn",
            [3, 3],
            vec![plain(), ruled(&[], &[])],
        ),
        // Each narrowed set turns a rotation of its own, a pool at a time.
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
        // A worker the rule takes that is not ready is no candidate: the
        // ones left turn in their order.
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
