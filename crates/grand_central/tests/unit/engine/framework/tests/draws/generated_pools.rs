use super::*;

const RUN_SEED: u64 = 0x6a3d_1f20_9c4b_e871;

const CASES_PER_PRESET: usize = 1_000;

/// The presets that draw first, `cache_aware` behind the rows a host names;
/// not `manual`, whose placement is its sticky rule's, which `whole_pass` does not run.
const DRAWING: [&str; 6] = [
    "passthrough",
    "random",
    "round_robin",
    "power_of_two",
    "power_of_two/requests",
    "cache_aware",
];

#[test]
fn a_draw_over_generated_pools_hands_out_only_rows_the_whole_pass_keeps() {
    let mut seeds = Draw::new(RUN_SEED);
    for name in DRAWING {
        let (mut drew, mut widened) = (0, 0);
        for _ in 0..CASES_PER_PRESET {
            match generated_case(name, seeds.next_u64()) {
                Some(true) => drew += 1,
                Some(false) => widened += 1,
                None => {}
            }
        }
        assert!(
            drew > CASES_PER_PRESET / 10 && widened > CASES_PER_PRESET / 10,
            "{name}: {drew} drew, {widened} widened"
        );
    }
}

/// One case under the preset `name`, every input drawn from `seed`. A
/// failure names the call that replays it.
fn generated_case(name: &str, seed: u64) -> Option<bool> {
    let mut draw = Draw::new(seed);
    // As many sizes in each octave from 1 to 511 rows, across the draw's floor.
    let octave = draw.below(9);
    let rows = (1 << octave) + draw.below(1 << octave);
    let refused_of_16 = [0, 1, 4, 8, 15, 16][draw.below(6)];
    let load_below = [1, 4, 1024][draw.below(3)];
    let pool: Vec<Candidate> = (0..rows as u32)
        .map(|row| {
            let healthy = draw.below(16) >= refused_of_16;
            let in_flight = draw.below(load_below) as u32;
            Candidate {
                health: Health {
                    healthy,
                    ..Health::default()
                },
                ..candidate(row, in_flight)
            }
        })
        .collect();
    // One request in three is a retry: a rotation does not draw for it.
    let tried: Vec<WorkerId> = match draw.below(3) {
        0 => {
            let count = 1 + draw.below(3);
            distinct_rows(&mut draw, rows, count)
        }
        _ => Vec::new(),
    }
    .iter()
    .map(|&row| pool[row as usize].id)
    .collect();
    let count = draw.below(5);
    let holders: Vec<_> = distinct_rows(&mut draw, rows, count)
        .iter()
        .map(|&row| holding(row, 8))
        .collect();
    let facts = RequestFacts {
        tried: &tried,
        ..naming(draw.next_u64(), &holders)
    };
    let (engine, twin) = (preset(name), preset(name));
    // A drawn count, under 32, of earlier first attempts starts a rotation at a drawn turn.
    let first = request(seed);
    for _ in 0..draw.below(rows.min(32)) {
        drawn(&engine, &first, &pool);
    }
    let at = format!("generated_case({name:?}, {seed:#x}), {rows} rows");
    held_against_the_whole_pass(name, &engine, &twin, &facts, &pool, &at)
}

/// `count` draws of a row under `rows`, ascending, none twice.
fn distinct_rows(draw: &mut Draw, rows: usize, count: usize) -> Vec<u32> {
    let mut picked: Vec<u32> = (0..count).map(|_| draw.below(rows) as u32).collect();
    picked.sort_unstable();
    picked.dedup();
    picked
}
