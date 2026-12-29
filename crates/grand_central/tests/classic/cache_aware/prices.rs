//! Which worker a request goes to behind a long queue, through the whole preset.

use super::*;

/// The tokens of a mean prompt: the least queue that is long, and the margin of a price.
const MEAN: u64 = 1_024;

#[derive(Clone, Copy, Debug)]
struct Worker {
    open: u32,
    running: u32,
    waiting: u32,
    kv_permille: u16,
    held: u32,
}

const fn worker(held: u32, waiting: u32, running: u32) -> Worker {
    Worker {
        open: 0,
        running,
        waiting,
        kv_permille: 400,
        held,
    }
}

/// How the prompt is stated: its tokens, or its blocks alone.
#[derive(Clone, Copy, Debug)]
struct Prompt {
    tokens: u32,
    hashes: usize,
    /// A placement map names the holders by the tokens they hold.
    mapped: bool,
}

fn pick(config: Config, workers: &[Worker], prompt: Prompt, seed: u64) -> usize {
    let row = Row {
        name: "prices".to_owned(),
        matcher: Matcher::Events,
        config,
        workers: workers
            .iter()
            .map(|worker| WorkerState {
                in_flight: worker.open,
                state: State::Free,
                report: Some(Report {
                    dp_rank_count: None,
                    running: worker.running,
                    queued: worker.waiting.div_ceil(3_000),
                    resident_tokens: None,
                    waiting_tokens: worker.waiting,
                    throughput: 0,
                    kv_usage_permille: worker.kv_permille,
                }),
            })
            .collect(),
        steps: Vec::new(),
        outcome: Outcome::Sequence(Vec::new()),
    };
    let spec = row.spec().expect("valid cache-aware policy");
    let mut bed = Bed::new(&row, &spec).expect("an engine");
    let column: Vec<AffinityFacts> = workers
        .iter()
        .map(|worker| {
            let mut held = AffinityFacts::default();
            held.overlap_blocks = worker.held / config.block_size;
            held.indexed_blocks = 5_000;
            held.indexed_growth = 5_000;
            held.admitted_age_ms = u32::MAX;
            held
        })
        .collect();
    let holders: Vec<AffinityHolder> = (0u32..)
        .zip(workers)
        .filter(|(_, worker)| worker.held > 0)
        .map(|(row, _)| {
            let mut holder = AffinityHolder::default();
            holder.row = row;
            holder
        })
        .collect();
    let hashes = vec![0; prompt.hashes];
    let mut facts = RequestFacts::default();
    facts.model = MODEL;
    facts.prompt_tokens = prompt.tokens;
    facts.block_hashes = &hashes;
    facts.block_size = config.block_size;
    facts.seed = seed;
    facts.now_micros = bed.clock + 1;
    if prompt.mapped {
        let mut head = TreeMatch::default();
        head.matched = workers.iter().map(|worker| worker.held).max().unwrap_or(0);
        head.of = prompt.tokens;
        head.counted = true;
        let mut named = AffinityRows::default();
        named.holders = &holders;
        named.tree = Some(head);
        facts.named = Some(named);
    } else {
        facts.affinity = &column;
    }
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = workers.len() as u32;
    pool_facts.generation = 1;
    let decision = bed.engine.decide(
        &facts,
        &pool_facts,
        &bed.pool,
        &Constraints::default(),
        &mut bed.scratch,
    );
    match &decision {
        Decision::Pick(pick) => pick.targets.first().expect("a target").position as usize,
        Decision::Shed(_) | Decision::Queue(_) => workers.len(),
    }
}

const fn tokens(tokens: u32) -> Prompt {
    Prompt {
        tokens,
        hashes: 0,
        mapped: false,
    }
}

#[test]
fn a_long_queue_sends_the_request_to_the_worker_where_it_costs_least() {
    let limits = Config {
        balance_token_usage_threshold: 0.5,
        overload_token_usage_threshold: 0.9,
        ..NAMED
    };
    let (busy, idle) = (worker(0, 20_000, 8), worker(0, 0, 0));
    let full = worker(0, 200_000, 8);
    let hot = Worker {
        kv_permille: 950,
        ..worker(16_000, 20_000, 8)
    };
    let short = Worker {
        kv_permille: 950,
        ..worker(15_984, 0, 4)
    };
    let hashes = Prompt {
        tokens: 0,
        hashes: 194,
        mapped: false,
    };
    let mapped = Prompt {
        mapped: true,
        ..tokens(64)
    };
    let mut wrong = Vec::new();
    for (case, config, prompt, workers, expected) in [
        (
            "a free worker one block short of the holder",
            NAMED,
            tokens(16_256),
            [worker(16_000, 20_000, 8), worker(15_984, 0, 0), busy, busy],
            1,
        ),
        (
            "the same behind a longer queue, beside workers with no queue",
            NAMED,
            tokens(16_256),
            [worker(16_000, 100_000, 8), worker(15_984, 0, 4), idle, idle],
            1,
        ),
        (
            "a free equal holder beside one past the KV limits",
            limits,
            tokens(16_256),
            [hot, worker(16_000, 0, 4), idle, idle],
            1,
        ),
        (
            "a free holder beside a worker one block short that is past the KV limits",
            limits,
            tokens(16_256),
            [worker(16_000, 20_000, 8), short, worker(16_000, 0, 4), idle],
            2,
        ),
        (
            "a holder with a short wait beside that same worker",
            limits,
            tokens(16_256),
            [worker(16_000, 3_000, 8), short, idle, idle],
            0,
        ),
        (
            "that same worker, where 200,000 tokens wait at each other one",
            limits,
            tokens(16_256),
            [worker(16_000, 200_000, 8), short, full, full],
            1,
        ),
        (
            "a prompt shorter than a block, held whole",
            Config {
                block_size: 128,
                ..NAMED
            },
            mapped,
            [
                worker(64, 400_000, 8),
                worker(0, 377_500, 8),
                worker(0, 400_000, 8),
                worker(0, 400_000, 8),
            ],
            0,
        ),
        (
            "a draw among holders, and a free one that holds more",
            Config {
                selection_temperature: 1.0,
                ..NAMED
            },
            hashes,
            [
                worker(1_120, 1_500, 8),
                worker(1_280, 0, 32),
                worker(0, 2_000, 8),
                worker(0, 2_000, 8),
            ],
            1,
        ),
    ] {
        let picks = (0..50).map(|seed| pick(config, &workers, prompt, seed));
        let others: BTreeSet<usize> = picks.filter(|&picked| picked != expected).collect();
        if !others.is_empty() {
            wrong.push((case, others));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Random pools with whole, nearly whole, partial and no matches. Behind a long queue the pick costs
/// no more than any other worker would with a mean prompt more in its queue. With none, it is one of
/// the deepest holders.
#[test]
fn a_pick_behind_a_long_queue_is_within_the_margin_of_the_lowest_price() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut of = |from: &[u32]| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        from[((state >> 33) % from.len() as u64) as usize]
    };
    let mut waited = 0;
    for case in 0..2_000 {
        let size = of(&[384, 3_104, 16_256]);
        let whole = (size - 1) / 16 * 16;
        let deepest = of(&[size / 3 / 16 * 16, size * 2 / 3 / 16 * 16, whole]);
        let count = of(&[2, 3, 5, 8, 16]);
        let first = case as u32 % count;
        let workers: Vec<Worker> = (0..count)
            .map(|at| {
                let held = of(&[deepest, deepest - 16, deepest / 2 / 16 * 16, 0, 0]);
                Worker {
                    open: of(&[0, 1, 2, 4]),
                    ..worker(
                        if at == first { deepest } else { held },
                        of(&[0, 0, 900, 3_000, 20_000, 60_000, 200_000]),
                        of(&[0, 2, 8, 16]),
                    )
                }
            })
            .collect();
        let price = |worker: &Worker, more: u64| {
            let text = u64::from(size - worker.held) + MEAN;
            text * (2 * (u64::from(worker.waiting) + more) + text)
        };
        let picked = &workers[pick(NAMED, &workers, tokens(size), case)];
        let deep = |worker: &&Worker| worker.held == deepest;
        if workers
            .iter()
            .filter(deep)
            .any(|worker| u64::from(worker.waiting) > MEAN)
        {
            waited += 1;
            let least = workers.iter().map(|worker| price(worker, MEAN)).min();
            assert!(
                Some(price(picked, 0)) <= least,
                "{case}: {picked:?} of {workers:?}"
            );
        } else {
            assert_eq!(picked.held, deepest, "{case}: {picked:?} of {workers:?}");
        }
    }
    assert!(waited > 500, "{waited} pools with a long queue");
}
