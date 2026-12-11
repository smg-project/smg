//! A pick of two over a host's refused places ([`RefusedPlaces`]), held
//! to the whole pass.

use super::*;
use crate::{
    engine::{decision::Survivors, records::RECORDS_WRITTEN},
    Draw,
};

const UNMASKED: [[&[u32]; 2]; 2] = [[&[], &[]], [&[], &[]]];

/// A host that refuses the places `full` names and keeps the sets `held` names.
#[derive(Debug)]
struct Kept {
    full: [Vec<bool>; 2],
    held: [RefusedPlaces; 2],
}

type Pattern<'a> = &'a dyn Fn(usize) -> bool;

impl Kept {
    fn new(sizes: [usize; 2], full: [Pattern<'_>; 2], held: [Pattern<'_>; 2]) -> Self {
        let set = |places: usize, held: Pattern<'_>| {
            let set = RefusedPlaces::new(places);
            (0..places).filter(|&at| held(at)).for_each(|at| {
                set.refuse(at);
            });
            set
        };
        Self {
            full: [0, 1].map(|side| (0..sizes[side]).map(full[side]).collect()),
            held: [0, 1].map(|side| set(sizes[side], held[side])),
        }
    }

    fn exact(sizes: [usize; 2], full: [Pattern<'_>; 2]) -> Self {
        Self::new(sizes, full, full)
    }

    fn admits(&self, side: usize, place: usize) -> bool {
        !self.full[side][place]
    }
}

impl PairAdmission for Kept {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.admits(0, prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        self.admits(1, decode)
    }

    fn refused_places(&self) -> (Option<&RefusedPlaces>, Option<&RefusedPlaces>) {
        let [prefills, decodes] = &self.held;
        (Some(prefills), Some(decodes))
    }
}

/// A pick-of-two pair; with no `loaded`, every two rows drawn tie.
fn drawing(prefills: usize, decodes: usize, loaded: bool) -> Host {
    let spec = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("the presets");
    let spec = AppliedSpec::validate(&spec).expect("a valid document");
    let host = Host::under((spec, Arc::default()), prefills, decodes);
    if loaded {
        for (at, worker) in host.prefills.iter().chain(host.decodes.iter()).enumerate() {
            for _ in 0..at % 3 {
                worker.increment_load();
            }
        }
    }
    host
}

/// The decision of `seed`, its records written, and the whole pass's.
fn both_roads(host: &Host, kept: &Kept, seed: u64) -> (Decision, u32, Decision) {
    let every_prefill: Vec<u32> = (0..host.prefills.len() as u32).collect();
    let decide = |places| {
        let cx = Constraints::default();
        host.decide_vetoed(kept, (seed, None), cx, places, UNMASKED)
    };
    RECORDS_WRITTEN.with(|written| written.set(0));
    let drawn = decide([None, None]);
    let written = RECORDS_WRITTEN.with(Cell::get);
    (drawn, written, decide([Some(&every_prefill), None]))
}

fn patterns(places: usize, seed: u64) -> Vec<(String, Vec<bool>)> {
    let mut draw = Draw::new(seed);
    let mut random = |share: usize| (0..places).map(|_| draw.below(10) < share).collect();
    let by = |name: &str, refused: &dyn Fn(usize) -> bool| {
        (
            name.to_owned(),
            (0..places).map(refused).collect::<Vec<_>>(),
        )
    };
    let mut patterns = vec![
        by("none", &|_| false),
        by("the first", &|at| at == 0),
        by("the last", &|at| at + 1 == places),
        by("every other", &|at| at.is_multiple_of(2)),
        by("the first half", &|at| at < places / 2),
        by("all but the first", &|at| at != 0),
        by("all but the last", &|at| at + 1 != places),
        by("all but 63", &|at| at != 63.min(places - 1)),
        by("all but 64", &|at| at != 64.min(places - 1)),
        by("all", &|_| true),
    ];
    patterns.push(("a third".to_owned(), random(3)));
    patterns.push(("nine in ten".to_owned(), random(9)));
    patterns
}

#[test]
fn a_pick_of_two_over_an_exact_set_is_decided_as_the_whole_pass_decides_it() {
    let sizes = [8, 15, 16, 17, 63, 64, 65, 127, 128, 129, 192];
    for (case, decodes) in sizes.into_iter().enumerate() {
        let host = drawing(16, decodes, case % 2 == 1);
        let prefill_patterns = patterns(16, case as u64);
        for (at, (name, full)) in patterns(decodes, case as u64).into_iter().enumerate() {
            let (prefill_name, prefill_full) = &prefill_patterns[at % prefill_patterns.len()];
            let kept = Kept::exact([16, decodes], [&|at| prefill_full[at], &|at| full[at]]);
            let open = [prefill_full, &full].map(|full| full.iter().filter(|&&f| !f).count());
            for seed in 0..48 {
                let case = format!(
                    "{decodes} decodes, {name} beside prefills {prefill_name}, seed {seed}"
                );
                let (mut drawn, written, whole) = both_roads(&host, &kept, seed);
                let records = open.map(|open| open.min(2) as u32);
                if open.contains(&0) {
                    assert_eq!(written, (16 + decodes) as u32, "{case}");
                } else {
                    assert_eq!(written, records[0] + records[1], "{case}: by its draws");
                    if open[0] < 16 {
                        let (Decision::Pick(pick), Some(whole)) = (&mut drawn, whole.pick()) else {
                            panic!("{case}: a pick both ways");
                        };
                        assert_eq!(pick.trace.survivors, Survivors::NOT_COUNTED, "{case}");
                        pick.trace.survivors = whole.trace.survivors;
                    }
                }
                assert_eq!(format!("{drawn:?}"), format!("{whole:?}"), "{case}");
            }
        }
    }
}

#[test]
fn a_pick_of_two_over_a_set_spreads_its_picks_level_over_the_open_places() {
    const PLACES: usize = 16;
    const SEEDS: u64 = 16_000;
    let host = drawing(PLACES, PLACES, false);
    let odd = |at: usize| at % 2 == 1;
    let kept = Kept::exact([PLACES, PLACES], [&|_| false, &odd]);
    let (mut picks, mut lower_first) = ([0_u32; PLACES], 0_u64);
    for seed in 0..SEEDS {
        let decision = host.decide(&kept, seed, None);
        let pick = decision.pick().expect("a pick");
        let decodes: Vec<usize> = pick
            .targets
            .iter()
            .map(|target| target.pair.expect("a pair").decode_position as usize)
            .collect();
        picks[decodes[0]] += 1;
        lower_first += u64::from(decodes[0] < decodes[1]);
    }
    for (place, &picked) in picks.iter().enumerate() {
        let case = format!("place {place} picked {picked} of {SEEDS}");
        if odd(place) {
            assert_eq!(picked, 0, "{case}");
        } else {
            assert!((1_800..=2_200).contains(&picked), "{case}");
        }
    }
    let share = lower_first as f64 / SEEDS as f64;
    assert!((share - 0.5).abs() < 0.012, "share {share:.4}");
}

#[test]
fn a_set_that_lags_its_host_hands_out_no_place_the_host_refuses() {
    const PLACES: usize = 64;
    let host = drawing(PLACES, PLACES, true);
    let full = |at: usize| at.is_multiple_of(2);
    let lagging: [(&str, Pattern<'_>); 2] = [
        ("holds full places open", &|at| at.is_multiple_of(4)),
        ("holds open places refused", &|at| {
            at.is_multiple_of(2) || at < 8
        }),
    ];
    for (name, held) in lagging {
        let kept = Kept::new([PLACES, PLACES], [&|_| false, &full], [&|_| false, held]);
        let mut decided = 0;
        for seed in 0..512 {
            let (drawn, written, _) = both_roads(&host, &kept, seed);
            decided += u32::from(written < 2 * PLACES as u32);
            let pick = drawn.pick().expect("a pick");
            for target in pick.targets.iter() {
                let decode = target.pair.expect("a pair").decode_position as usize;
                assert!(
                    kept.admits(1, decode),
                    "{name}, seed {seed}: decode {decode}"
                );
                let undrawn = held(decode) && written < 2 * PLACES as u32;
                assert!(!undrawn, "{name}, seed {seed}: decode {decode} drawn");
            }
        }
        assert!(decided > 400, "{name}: {decided} of 512 by the draws");
    }
}

#[test]
fn a_set_that_holds_every_place_refused_leaves_the_side_to_the_whole_pass() {
    const PLACES: usize = 64;
    let host = drawing(PLACES, PLACES, false);
    let kept = Kept::new(
        [PLACES, PLACES],
        [&|_| false, &|at| at != 5],
        [&|_| false, &|_| true],
    );
    for seed in 0..64 {
        let (drawn, written, whole) = both_roads(&host, &kept, seed);
        assert_eq!(written, 2 * PLACES as u32, "seed {seed}");
        assert_eq!(host.picked(&drawn).1, 5, "seed {seed}");
        assert_eq!(format!("{drawn:?}"), format!("{whole:?}"), "seed {seed}");
    }
}
