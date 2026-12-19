use std::{env, process::Command, thread};

use super::{fresh_seed, same_seeds_each_run, Draw};
use crate::engine::fingerprint;

#[cfg(feature = "operator")]
pub(crate) mod logs;

#[test]
fn the_draw_is_deterministic_per_seed_and_stays_below_the_bound() {
    let mut a = Draw::new(7);
    let mut b = Draw::new(7);
    for _ in 0..64 {
        let x = a.below(13);
        assert_eq!(x, b.below(13));
        assert!(x < 13);
    }
    assert_eq!(Draw::new(1).below(0), 0);
}

/// A stage's stream shares no value, place for place, with the seed's
/// own stream, which the picker reads: under the empty name too. It is
/// the seed's stream under the fingerprint of the stage's name: the
/// equality a stage that keeps its fingerprint opens its stream by.
#[test]
fn a_stages_stream_is_the_seeds_under_its_names_fingerprint() {
    for seed in [0, 1, 7, 0x9e37_79b9_7f4a_7c15, u64::MAX] {
        for name in ["pack", "spread", "a", ""] {
            let mut own = Draw::for_stage(seed, name);
            let mut pickers = Draw::new(seed);
            let mut by_hand = Draw::new(seed ^ fingerprint(name.as_bytes()));
            for place in 0..8 {
                let value = own.next_u64();
                assert_ne!(value, pickers.next_u64(), "{name} at {seed}, {place}");
                assert_eq!(value, by_hand.next_u64(), "{name} at {seed}, {place}");
            }
        }
    }
}

/// The two names, of two fingerprints, open two streams from one seed.
/// One name opens the same stream from one seed every time: the call
/// keeps nothing between two calls.
#[test]
fn two_names_open_two_streams_and_one_name_replays() {
    for seed in 0..256u64 {
        let first = |name| Draw::for_stage(seed, name).next_u64();
        assert_ne!(first("pack"), first("spread"), "seed {seed}");
        assert_eq!(first("pack"), first("pack"), "seed {seed}");
    }
}

/// Each run is a process of its own: only two processes show that their seeds agree.
#[test]
#[expect(
    clippy::print_stdout,
    reason = "a run reports its seeds to the case that started it"
)]
fn two_runs_draw_the_same_seeds_only_where_the_program_asks() {
    const NAME: &str = "tests::two_runs_draw_the_same_seeds_only_where_the_program_asks";
    const RUN: &str = "SMG_POLICY_SEEDS_RUN";

    if let Some(asked) = env::var_os(RUN) {
        let named = asked != "random";
        let draws = move |stream: u64| {
            if named {
                same_seeds_each_run(stream);
            }
            [fresh_seed(), fresh_seed()]
        };
        let mut seeds = vec![draws(0)];
        if asked == "later threads" {
            // As a caller's receiver does to the callers spawned after it: their IDs move on.
            thread::spawn(|| ()).join().expect("the thread ends");
        }
        let callers: Vec<_> = (1..4)
            .map(|caller| thread::spawn(move || draws(caller)))
            .collect();
        seeds.extend(
            callers
                .into_iter()
                .map(|caller| caller.join().expect("the caller ends")),
        );
        let mut apart = seeds.clone();
        apart.sort_unstable();
        apart.dedup();
        assert_eq!(apart.len(), 4, "two threads start apart: {seeds:?}");
        println!("seeds {seeds:?}");
        return;
    }
    let seeds = |asked| {
        let this = env::current_exe().expect("this executable");
        let run = Command::new(this)
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env(RUN, asked)
            .output()
            .expect("the run's own process");
        let mut said = String::from_utf8_lossy(&run.stdout).into_owned();
        said.push_str(&String::from_utf8_lossy(&run.stderr));
        assert!(run.status.success() && said.contains("1 passed"), "{said}");
        let (_, seeds) = said.split_once("seeds ").expect("the run's seeds");
        seeds.lines().next().map(str::to_owned)
    };
    assert_eq!(seeds("same"), seeds("later threads"));
    assert_ne!(seeds("random"), seeds("random"));
}
