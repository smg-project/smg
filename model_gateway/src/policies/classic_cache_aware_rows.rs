//! Record cache-aware single-worker placements for Grand Central replay
//! (`crates/grand_central/tests/classic_rows.rs`). Each run uses a fresh pool and policy.
//! Sequence rows must agree across 20 runs. Drawn rows must place every request.
//!
//! Tree matchers add the prompt to its worker on placement. Only worker reports (`Stored` and
//! `Removed`) change the event index. Every `Events` pick requires a stored block because
//! the policy uses the token tree when the index is empty.
//!
//! Prompts and shared prefixes span whole blocks of 16 token IDs or 16 text characters.
//! Text uses four hex digits per ID.
//!
//! Set `CLASSIC_ROWS_COMMIT` to the checkout being recorded. Replay sheets live in
//! `crates/grand_central/tests/classic/sheets`.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib policies::classic_cache_aware_rows -- --ignored --nocapture
//! ```

use std::{collections::HashMap, fs, path::PathBuf, sync::Arc, thread, time::Duration};

use kv_index::{
    compute_content_hash, request_prefix_hashes, ContentHash, SequenceHash, StoredBlock,
};
use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus};
use serde::Serialize;
use smg_worker::{identity::basic::Worker, load::state::TestFeed, test_support::ready_worker};

use super::{
    kv_index::{
        event_monitor::KvEventMonitor,
        index_backend::{KvIndex, WorkerBlocks},
    },
    normalize_model_key, PolicyRegistry,
};
use crate::{
    config::types::PolicyConfig,
    routers::common::{
        placement::{self, PlacementFailure, PlacementInputs},
        snapshot::{RoutingPool, WorkerRegistry},
    },
};

const MODEL: &str = "m";

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Matcher {
    Text,
    /// Token tree without worker block reports.
    Tokens,
    Events,
}

/// Use gateway configuration names. Omitted temperature, decay and accounting time
/// default to zero. Uncached credit defaults to off.
#[derive(Clone, Copy, Serialize)]
struct Config {
    cache_threshold: f32,
    balance_abs_threshold: usize,
    balance_rel_threshold: f32,
    block_size: usize,
    balance_token_usage_threshold: f32,
    overload_token_usage_threshold: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    selection_temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    overlap_decay: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    selection_accounting_ttl_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    balance_uncached_credit: Option<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum State {
    /// Ready and under its overload thresholds.
    Free,
    /// Ready and over its overload thresholds.
    Over,
    Down,
}

/// `resident_tokens` counts context when reported. `waiting_tokens` counts uncached queue
/// work. Throughput is in tokens per second, with zero for unknown.
#[derive(Clone, Copy, Serialize)]
struct Report {
    running: u32,
    queued: u32,
    resident_tokens: Option<u32>,
    waiting_tokens: u32,
    throughput: u32,
    kv_usage_permille: u16,
}

#[derive(Clone, Copy, Serialize)]
struct WorkerState {
    in_flight: u32,
    state: State,
    report: Option<Report>,
}

/// A prompt: runs of token ids, `[first, count]` each.
type Prompt = Vec<[u32; 2]>;

#[derive(Clone, Serialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    /// `tried` lists workers tried for this request. Placement adds one in-flight request.
    Pick { prompt: Prompt, tried: Vec<usize> },
    /// Index of an earlier successful `Pick` among all picks. Decrement load and notify the policy.
    Complete(usize),
    /// The requests the router holds on each worker, from here on.
    Loads(Vec<u32>),
    /// Each worker's state, from here on.
    States(Vec<State>),
    /// One sample per worker after preceding dispatches. `None` means no report for that worker.
    Reports(Vec<Option<Report>>),
    /// A worker reports that it stored the blocks of a prompt.
    Stored { worker: usize, prompt: Prompt },
    /// A worker reports removing the prompt's blocks after the first `kept_blocks`.
    Removed {
        worker: usize,
        prompt: Prompt,
        kept_blocks: usize,
    },
    /// That many milliseconds pass before the next step.
    Wait(u64),
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    /// The answer to each `Pick` step, in order.
    Sequence(Vec<usize>),
    /// Count only the last request of each draw, by worker.
    Counts { draws: u32, counts: Vec<u32> },
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    matcher: Matcher,
    config: Config,
    workers: Vec<WorkerState>,
    steps: Vec<Step>,
    outcome: Outcome,
}

#[derive(Serialize)]
struct Sheet {
    recorded_from: String,
    policy: &'static str,
    rows: Vec<Row>,
}

fn url(i: usize) -> String {
    format!("http://w{i}:8000")
}

fn ids(prompt: &[[u32; 2]]) -> Vec<u32> {
    prompt
        .iter()
        .flat_map(|&[first, count]| first..first + count)
        .collect()
}

fn text(ids: &[u32]) -> String {
    ids.iter().map(|id| format!("{id:04x}")).collect()
}

/// Each whole block's content hash is keyed by the prefix hash through that block.
fn blocks(ids: &[u32], block_size: usize) -> Vec<StoredBlock> {
    let contents: Vec<ContentHash> = ids
        .chunks_exact(block_size)
        .map(compute_content_hash)
        .collect();
    contents
        .iter()
        .zip(request_prefix_hashes(&contents))
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect()
}

fn snapshot(report: Report) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: report.running as i32,
            num_waiting_reqs: report.queued as i32,
            num_resident_tokens: report.resident_tokens.map(i64::from),
            num_waiting_uncached_tokens: report.waiting_tokens as i32,
            gen_throughput: f64::from(report.throughput),
            token_usage: Some(f64::from(report.kv_usage_permille) / 1000.0),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn loads_of(reports: impl Iterator<Item = Option<Report>>) -> HashMap<String, WorkerLoadResponse> {
    reports
        .enumerate()
        .filter_map(|(i, report)| Some((url(i), snapshot(report?))))
        .collect()
}

/// Disable eviction sweeps and leave room for every prompt in a row.
fn config_of(config: &Config) -> PolicyConfig {
    let mut text = serde_json::to_value(config).expect("the row's configuration");
    let fields = text.as_object_mut().expect("an object of fields");
    fields.insert("type".into(), "cache_aware".into());
    fields.insert("eviction_interval_secs".into(), 0.into());
    fields.insert("max_tree_size".into(), 1_000_000.into());
    serde_json::from_value(text).expect("the policy's configuration")
}

/// `held` pairs each worker's index ID with its blocks.
struct Index {
    indexer: Arc<KvIndex>,
    held: Vec<(u32, WorkerBlocks)>,
}

struct Bed {
    registry: WorkerRegistry,
    policies: PolicyRegistry,
    workers: Vec<Arc<dyn Worker>>,
    feed: TestFeed,
    matcher: Matcher,
    block_size: usize,
    index: Option<Index>,
    picked: Vec<usize>,
}

impl Bed {
    fn new(matcher: Matcher, config: &Config, workers: &[WorkerState]) -> Self {
        let registry = WorkerRegistry::new();
        let pool: Vec<Arc<dyn Worker>> = (0..workers.len())
            .map(|i| {
                let worker = ready_worker(&url(i), MODEL);
                registry
                    .register(Arc::clone(&worker))
                    .expect("the worker registers");
                worker
            })
            .collect();
        let policies = PolicyRegistry::new(config_of(config));
        let feed = TestFeed::attached_to(|rx| policies.set_load_receiver(rx));
        let index = (matcher == Matcher::Events).then(|| {
            let indexer = Arc::new(KvIndex::chain());
            let held = (0..workers.len())
                .map(|i| {
                    let id = indexer.intern_worker(&url(i)).expect("an index number");
                    (id, WorkerBlocks::default())
                })
                .collect();
            let monitor = Arc::new(KvEventMonitor::new());
            monitor
                .indexers
                .insert(normalize_model_key(MODEL).to_string(), Arc::clone(&indexer));
            policies.set_kv_event_monitor(Some(monitor));
            Index { indexer, held }
        });
        let bed = Self {
            registry,
            policies,
            workers: pool,
            feed,
            matcher,
            block_size: config.block_size,
            index,
            picked: Vec::new(),
        };
        bed.loads(&workers.iter().map(|w| w.in_flight).collect::<Vec<_>>());
        bed.states(&workers.iter().map(|w| w.state).collect::<Vec<_>>());
        bed.feed
            .publish(&loads_of(workers.iter().map(|w| w.report)));
        bed
    }

    fn loads(&self, loads: &[u32]) {
        assert_eq!(loads.len(), self.workers.len(), "a load of every worker");
        for (worker, &want) in self.workers.iter().zip(loads) {
            while worker.load() < want as usize {
                worker.increment_load();
            }
            while worker.load() > want as usize {
                worker.decrement_load();
            }
        }
    }

    fn states(&self, states: &[State]) {
        assert_eq!(states.len(), self.workers.len(), "a state of every worker");
        for (worker, &state) in self.workers.iter().zip(states) {
            worker.set_status(if state == State::Down {
                WorkerStatus::NotReady
            } else {
                WorkerStatus::Ready
            });
            self.registry
                .set_worker_overloaded(worker, state == State::Over);
        }
    }

    /// Return the worker's index in the row, the worker count for an overload shed,
    /// or the count plus one for any other placement failure.
    fn pick(&mut self, prompt: &[[u32; 2]], tried: &[usize]) -> usize {
        if let Some(index) = &self.index {
            assert!(
                !index.indexer.is_empty(),
                "a request under the index matcher is decided over a block stored before it"
            );
        }
        let ids = ids(prompt);
        let text = text(&ids);
        let tried: Vec<String> = tried.iter().map(|&i| url(i)).collect();
        let inputs = match self.matcher {
            Matcher::Text => PlacementInputs {
                text: Some(&text),
                tried: &tried,
                ..Default::default()
            },
            Matcher::Tokens | Matcher::Events => PlacementInputs {
                tokens: Some(&ids),
                tried: &tried,
                ..Default::default()
            },
        };
        let picked = placement::select_single(
            &self.registry,
            &self.policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            inputs,
            placement::Stated::nothing,
        );
        let place = match picked {
            Ok(worker) => {
                let place = self
                    .workers
                    .iter()
                    .position(|w| w.url() == worker.url())
                    .expect("a worker of the pool");
                worker.increment_load();
                place
            }
            Err(miss) => {
                let failure = placement::single_failure(
                    &self.registry,
                    MODEL,
                    RoutingPool::HttpRegular,
                    None,
                    miss,
                );
                match failure {
                    PlacementFailure::AllOverloaded(_) => self.workers.len(),
                    _ => self.workers.len() + 1,
                }
            }
        };
        self.picked.push(place);
        place
    }

    fn complete(&self, n: usize) {
        let worker = self
            .workers
            .get(self.picked[n])
            .expect("a row ends a request it placed");
        worker.decrement_load();
        self.policies
            .policy_for_worker(worker.as_ref())
            .on_request_complete(worker.url());
    }

    fn stored(&mut self, worker: usize, prompt: &[[u32; 2]]) {
        let blocks = blocks(&ids(prompt), self.block_size);
        let index = self.index.as_mut().expect("a row under the index matcher");
        let (id, held) = &mut index.held[worker];
        index
            .indexer
            .apply_stored(*id, &blocks, None, held)
            .expect("the blocks are stored");
    }

    fn removed(&mut self, worker: usize, prompt: &[[u32; 2]], kept_blocks: usize) {
        let hashes: Vec<SequenceHash> = blocks(&ids(prompt), self.block_size)
            .iter()
            .skip(kept_blocks)
            .map(|block| block.seq_hash)
            .collect();
        let index = self.index.as_mut().expect("a row under the index matcher");
        let (id, held) = &mut index.held[worker];
        index.indexer.apply_removed(*id, &hashes, held);
    }

    fn step(&mut self, step: &Step) -> Option<usize> {
        match step {
            Step::Pick { prompt, tried } => return Some(self.pick(prompt, tried)),
            Step::Complete(n) => self.complete(*n),
            Step::Loads(loads) => self.loads(loads),
            Step::States(states) => self.states(states),
            Step::Reports(reports) => {
                thread::sleep(Duration::from_millis(2));
                self.feed.publish(&loads_of(reports.iter().copied()));
            }
            Step::Stored { worker, prompt } => self.stored(*worker, prompt),
            Step::Removed {
                worker,
                prompt,
                kept_blocks,
            } => self.removed(*worker, prompt, *kept_blocks),
            Step::Wait(millis) => thread::sleep(Duration::from_millis(*millis)),
        }
        None
    }

    fn run(
        matcher: Matcher,
        config: &Config,
        workers: &[WorkerState],
        steps: &[Step],
    ) -> Vec<usize> {
        let mut bed = Self::new(matcher, config, workers);
        steps.iter().filter_map(|step| bed.step(step)).collect()
    }
}

fn sequence_row(
    name: &'static str,
    matcher: Matcher,
    config: Config,
    workers: Vec<WorkerState>,
    steps: Vec<Step>,
) -> Row {
    let first = Bed::run(matcher, &config, &workers, &steps);
    for _ in 0..19 {
        assert_eq!(
            Bed::run(matcher, &config, &workers, &steps),
            first,
            "{name}: a sequence row must not depend on a draw"
        );
    }
    Row {
        name,
        matcher,
        config,
        workers,
        steps,
        outcome: Outcome::Sequence(first),
    }
}

fn drawn_row(
    name: &'static str,
    matcher: Matcher,
    config: Config,
    workers: Vec<WorkerState>,
    steps: Vec<Step>,
) -> Row {
    const DRAWS: u32 = 6_000;
    let mut counts = vec![0u32; workers.len()];
    for _ in 0..DRAWS {
        let picked = Bed::run(matcher, &config, &workers, &steps);
        assert!(
            picked.iter().all(|&place| place < workers.len()),
            "{name}: a drawn row places every request, and a draw answered {picked:?}"
        );
        counts[*picked.last().expect("a drawn row ends with a request")] += 1;
    }
    Row {
        name,
        matcher,
        config,
        workers,
        steps,
        outcome: Outcome::Counts {
            draws: DRAWS,
            counts,
        },
    }
}

/// A tree hit requires more than half the prompt. Both KV gates are off.
const PLAIN: Config = Config {
    cache_threshold: 0.5,
    balance_abs_threshold: 32,
    balance_rel_threshold: 1.1,
    block_size: 16,
    balance_token_usage_threshold: 1.0,
    overload_token_usage_threshold: 1.0,
    selection_temperature: None,
    overlap_decay: None,
    selection_accounting_ttl_ms: None,
    balance_uncached_credit: None,
};

/// Command-line defaults differ from the policy's own. A tree match over 30% is a hit.
const COMMAND_LINE: Config = Config {
    cache_threshold: 0.3,
    balance_abs_threshold: 64,
    balance_rel_threshold: 1.5,
    ..PLAIN
};

/// A count gate whose absolute margin is set under its floor of four.
const UNDER_THE_FLOOR: Config = Config {
    balance_abs_threshold: 2,
    balance_rel_threshold: 1.5,
    ..PLAIN
};

fn free(in_flight: &[u32]) -> Vec<WorkerState> {
    in_flight
        .iter()
        .map(|&in_flight| WorkerState {
            in_flight,
            state: State::Free,
            report: None,
        })
        .collect()
}

fn usage(kv_usage_permille: u16) -> Report {
    Report {
        running: 0,
        queued: 0,
        resident_tokens: None,
        waiting_tokens: 0,
        throughput: 0,
        kv_usage_permille,
    }
}

/// Pairs of in-flight count and KV usage in thousandths for free workers.
fn reporting(workers: &[(u32, u16)]) -> Vec<WorkerState> {
    workers
        .iter()
        .map(|&(in_flight, kv_usage_permille)| WorkerState {
            in_flight,
            state: State::Free,
            report: Some(usage(kv_usage_permille)),
        })
        .collect()
}

fn pick(prompt: &[[u32; 2]]) -> Step {
    Step::Pick {
        prompt: prompt.to_vec(),
        tried: vec![],
    }
}

fn retry(prompt: &[[u32; 2]], tried: &[usize]) -> Step {
    Step::Pick {
        prompt: prompt.to_vec(),
        tried: tried.to_vec(),
    }
}

fn stored(worker: usize, prompt: &[[u32; 2]]) -> Step {
    Step::Stored {
        worker,
        prompt: prompt.to_vec(),
    }
}

fn removed(worker: usize, prompt: &[[u32; 2]], kept_blocks: usize) -> Step {
    Step::Removed {
        worker,
        prompt: prompt.to_vec(),
        kept_blocks,
    }
}

const WHOLE: [[u32; 2]; 1] = [[1000, 64]];
const FIRST: [[u32; 2]; 1] = [[1000, 16]];
const HALF: [[u32; 2]; 1] = [[1000, 32]];
const MOST: [[u32; 2]; 1] = [[1000, 48]];
const THREE: [[u32; 2]; 2] = [[1000, 48], [5000, 16]];
const TWO: [[u32; 2]; 2] = [[1000, 32], [6000, 32]];
/// Four times the load scorer's mean prefill of 1,024 tokens.
const LONG: [[u32; 2]; 1] = [[1000, 4096]];
const LONG_HEAD: [[u32; 2]; 1] = [[1000, 2048]];
const OTHER_SHORT: [[u32; 2]; 1] = [[9000, 512]];
const OTHER_HALF: [[u32; 2]; 1] = [[9000, 2048]];
const OTHER_MOST: [[u32; 2]; 1] = [[9000, 3072]];
const OTHER: [[u32; 2]; 1] = [[9000, 64]];
const ANOTHER: [[u32; 2]; 1] = [[8000, 64]];
const ASIDE: [[u32; 2]; 1] = [[7000, 16]];
/// Four IDs fill a text block. Distinct run starts differ in their first character.
const TEXT_WHOLE: [[u32; 2]; 1] = [[100, 16]];
const TEXT_THREE: [[u32; 2]; 2] = [[100, 12], [9000, 4]];
const TEXT_TWO: [[u32; 2]; 2] = [[100, 8], [9000, 8]];

fn rows() -> Vec<Row> {
    use Matcher::{Events, Text, Tokens};
    use State::{Down, Free, Over};
    let spread = Config {
        balance_token_usage_threshold: 0.3,
        ..PLAIN
    };
    let ceiling = Config {
        overload_token_usage_threshold: 0.8,
        ..PLAIN
    };
    let hot = vec![Some(usage(900)), Some(usage(100)), Some(usage(100))];
    let mut rows = vec![
        sequence_row(
            "tokens-a-holder-keeps-its-prefix-over-an-idle-worker",
            Tokens,
            PLAIN,
            free(&[2, 0, 2]),
            vec![pick(&WHOLE), Step::Loads(vec![1, 3, 0]), pick(&THREE)],
        ),
        // The spill goes to the fewest in flight under the gate. Load then breaks the
        // tie between the two holders.
        sequence_row(
            "tokens-a-holder-over-the-count-gate-spills-and-the-prefix-gains-a-holder",
            Tokens,
            PLAIN,
            free(&[2, 0, 2]),
            vec![
                pick(&WHOLE),
                Step::Loads(vec![1, 9, 0]),
                pick(&WHOLE),
                pick(&WHOLE),
                Step::Loads(vec![0, 2, 5]),
                pick(&WHOLE),
            ],
        ),
        sequence_row(
            "tokens-a-match-at-the-threshold-is-a-miss",
            Tokens,
            PLAIN,
            free(&[2, 0, 2]),
            vec![pick(&WHOLE), Step::Loads(vec![0, 3, 1]), pick(&TWO)],
        ),
        sequence_row(
            "tokens-at-the-command-lines-defaults-a-match-of-half-is-a-hit",
            Tokens,
            COMMAND_LINE,
            free(&[2, 0, 2]),
            vec![pick(&WHOLE), Step::Loads(vec![0, 3, 1]), pick(&TWO)],
        ),
        sequence_row(
            "tokens-a-completion-frees-its-worker-for-the-next-miss",
            Tokens,
            PLAIN,
            free(&[2, 0, 3]),
            vec![
                pick(&WHOLE),
                pick(&OTHER),
                Step::Complete(0),
                pick(&ANOTHER),
            ],
        ),
        // The tree returns only the deepest matches. Once the deepest holder has been
        // tried, a three-block match on another worker cannot prevent this miss.
        sequence_row(
            "tokens-the-deepest-holder-tried-is-a-miss-beside-a-shallower-holder",
            Tokens,
            PLAIN,
            free(&[0, 3, 3]),
            vec![
                pick(&WHOLE),
                Step::Loads(vec![3, 0, 3]),
                retry(&THREE, &[0]),
                Step::Loads(vec![1, 2, 0]),
                retry(&WHOLE, &[0]),
            ],
        ),
        sequence_row(
            "tokens-a-holder-that-is-not-ready-is-a-miss-and-holds-again-when-it-is-back",
            Tokens,
            PLAIN,
            free(&[0, 3, 3]),
            vec![
                pick(&WHOLE),
                Step::States(vec![Down, Free, Free]),
                Step::Loads(vec![0, 2, 1]),
                pick(&WHOLE),
                Step::States(vec![Free, Free, Free]),
                Step::Loads(vec![1, 0, 4]),
                pick(&WHOLE),
            ],
        ),
        sequence_row(
            "tokens-a-holder-over-its-thresholds-is-a-miss",
            Tokens,
            PLAIN,
            free(&[0, 3, 3]),
            vec![
                pick(&WHOLE),
                Step::States(vec![Over, Free, Free]),
                Step::Loads(vec![0, 2, 1]),
                pick(&WHOLE),
            ],
        ),
    ];
    // Either KV gate can drop affinity pool-wide in favor of lowest expected wait.
    for (name, config) in [
        (
            "tokens-under-the-kv-spread-gate-a-hot-holder-yields-to-the-expected-wait",
            spread,
        ),
        (
            "tokens-under-the-kv-ceiling-a-hot-holder-yields-to-the-expected-wait",
            ceiling,
        ),
        (
            "tokens-with-the-kv-gates-off-the-hot-holder-keeps-its-prefix",
            PLAIN,
        ),
    ] {
        rows.push(sequence_row(
            name,
            Tokens,
            config,
            reporting(&[(0, 100), (1, 100), (2, 100)]),
            vec![pick(&WHOLE), Step::Reports(hot.clone()), pick(&WHOLE)],
        ));
    }
    // Equal loads on a miss are drawn, over the tied workers alone.
    rows.push(drawn_row(
        "tokens-a-miss-over-equal-loads-is-drawn",
        Tokens,
        PLAIN,
        free(&[1, 1, 3]),
        vec![pick(&OTHER)],
    ));

    rows.push(sequence_row(
        "events-the-deepest-holder-keeps-the-request-and-equal-holders-go-by-load",
        Events,
        PLAIN,
        free(&[3, 1, 0]),
        vec![
            stored(0, &WHOLE),
            stored(1, &HALF),
            pick(&WHOLE),
            pick(&TWO),
        ],
    ));
    // The index counts a match at any depth: one block of four holds.
    rows.push(sequence_row(
        "events-a-one-block-overlap-keeps-its-holder",
        Events,
        PLAIN,
        free(&[2, 0, 0]),
        vec![stored(0, &FIRST), pick(&WHOLE)],
    ));
    rows.push(sequence_row(
        "events-a-holder-over-the-count-gate-spills-and-holds-again-under-it",
        Events,
        PLAIN,
        free(&[9, 1, 0]),
        vec![
            stored(0, &WHOLE),
            pick(&WHOLE),
            Step::Loads(vec![5, 1, 0]),
            pick(&WHOLE),
        ],
    ));
    rows.push(sequence_row(
        "events-a-miss-goes-to-the-fewest-in-flight",
        Events,
        PLAIN,
        free(&[2, 1, 0]),
        vec![stored(0, &WHOLE), pick(&OTHER)],
    ));
    // The event index can still prefer a shallower holder to an idle worker when
    // the deepest holder was tried or is overloaded.
    rows.push(sequence_row(
        "events-the-deepest-holder-tried-a-shallower-holder-takes-the-request",
        Events,
        PLAIN,
        free(&[1, 2, 0]),
        vec![stored(0, &WHOLE), stored(1, &MOST), retry(&WHOLE, &[0])],
    ));
    rows.push(sequence_row(
        "events-the-deepest-holder-over-its-thresholds-a-shallower-holder-takes-the-request",
        Events,
        PLAIN,
        free(&[1, 2, 0]),
        vec![
            Step::States(vec![Over, Free, Free]),
            stored(0, &WHOLE),
            stored(1, &MOST),
            pick(&WHOLE),
        ],
    ));
    // `ASIDE` keeps the index nonempty after the last matching block is removed.
    rows.push(sequence_row(
        "events-a-removed-block-shortens-the-hold-and-the-last-one-ends-it",
        Events,
        PLAIN,
        free(&[2, 1, 0]),
        vec![
            stored(0, &WHOLE),
            stored(1, &HALF),
            stored(2, &ASIDE),
            pick(&WHOLE),
            removed(0, &WHOLE, 1),
            pick(&WHOLE),
            removed(1, &HALF, 0),
            pick(&WHOLE),
            removed(0, &WHOLE, 0),
            pick(&WHOLE),
        ],
    ));
    // In both cases the holder exceeds the effective absolute margin above the mean.
    // Only the second exceeds 1.5 times the mean and spills.
    for (name, in_flight) in [
        (
            "events-at-the-command-lines-defaults-a-holder-under-the-factor-keeps-its-prefix",
            [37, 19, 19],
        ),
        (
            "events-at-the-command-lines-defaults-a-holder-over-the-factor-spills",
            [39, 19, 18],
        ),
    ] {
        rows.push(sequence_row(
            name,
            Events,
            COMMAND_LINE,
            free(&in_flight),
            vec![stored(0, &WHOLE), pick(&WHOLE)],
        ));
    }
    rows.push(sequence_row(
        "events-a-margin-under-the-floor-spills-a-holder-the-floor-would-keep",
        Events,
        UNDER_THE_FLOOR,
        free(&[8, 3, 4]),
        vec![stored(0, &WHOLE), pick(&WHOLE)],
    ));
    for (name, config) in [
        (
            "events-under-the-kv-spread-gate-a-hot-holder-yields-to-the-expected-wait",
            spread,
        ),
        (
            "events-with-the-kv-gates-off-the-hot-holder-keeps-the-request",
            PLAIN,
        ),
    ] {
        rows.push(sequence_row(
            name,
            Events,
            config,
            reporting(&[(1, 900), (1, 100), (2, 100)]),
            vec![stored(0, &WHOLE), pick(&WHOLE)],
        ));
    }
    // Only tied holders enter this draw, even beside an idle nonholder.
    rows.push(drawn_row(
        "events-equal-holders-at-equal-loads-are-drawn",
        Events,
        PLAIN,
        free(&[2, 2, 0]),
        vec![stored(0, &WHOLE), stored(1, &WHOLE), pick(&WHOLE)],
    ));
    // Temperature weights each holder by relative depth. The draw selects a depth,
    // then load decides among holders at that depth. Nonholders do not enter the draw.
    let at = |selection_temperature| Config {
        selection_temperature: Some(selection_temperature),
        ..COMMAND_LINE
    };
    let equal = vec![stored(0, &WHOLE), stored(1, &WHOLE), pick(&WHOLE)];
    let deeper = vec![stored(0, &WHOLE), stored(1, &HALF), pick(&WHOLE)];
    let lone = vec![stored(0, &WHOLE), pick(&WHOLE)];
    for (name, temperature, in_flight) in [
        (
            "events-at-a-temperature-of-0.05-equal-holders-go-by-load",
            0.05,
            [1, 3, 2, 2],
        ),
        (
            "events-at-a-temperature-of-0.3-equal-holders-go-by-load",
            0.3,
            [1, 3, 2, 2],
        ),
        (
            "events-at-a-temperature-of-0.05-equal-holders-go-by-load-beside-an-idle-worker",
            0.05,
            [2, 3, 0, 6],
        ),
        (
            "events-at-a-temperature-of-0.3-equal-holders-go-by-load-beside-an-idle-worker",
            0.3,
            [2, 3, 0, 6],
        ),
    ] {
        rows.push(sequence_row(
            name,
            Events,
            at(temperature),
            free(&in_flight),
            equal.clone(),
        ));
    }
    for (name, temperature) in [
        (
            "events-at-a-temperature-of-0.05-a-lone-holder-keeps-the-request",
            0.05,
        ),
        (
            "events-at-a-temperature-of-0.3-a-lone-holder-keeps-the-request",
            0.3,
        ),
    ] {
        rows.push(sequence_row(
            name,
            Events,
            at(temperature),
            free(&[3, 0, 0, 0]),
            lone.clone(),
        ));
    }
    // The shallower holder's relative weight is exp(-20) at 0.05 and exp(-1/0.3) at 0.3,
    // about one pick in thirty at the higher temperature.
    rows.push(sequence_row(
        "events-at-a-temperature-of-0.05-the-deeper-holder-keeps-the-request",
        Events,
        at(0.05),
        free(&[3, 1, 0, 0]),
        deeper.clone(),
    ));
    rows.push(drawn_row(
        "events-at-a-temperature-of-0.3-holders-of-two-depths-are-drawn-by-depth",
        Events,
        at(0.3),
        free(&[3, 1, 0, 0]),
        deeper,
    ));
    // At temperature 1, normalizing between the shallowest and deepest gives weights
    // of 1, exp(-1/2) and exp(-1) from deepest to shallowest.
    rows.push(drawn_row(
        "events-at-a-temperature-of-1-holders-of-three-depths-are-drawn-by-depth",
        Events,
        at(1.0),
        free(&[0, 0, 0, 0]),
        vec![
            stored(0, &WHOLE),
            stored(1, &MOST),
            stored(2, &HALF),
            pick(&WHOLE),
        ],
    ));
    // Two shallower holders give their depth twice the weight of one, 2 × exp(-1).
    rows.push(drawn_row(
        "events-at-a-temperature-of-1-two-holders-of-a-depth-weigh-twice-and-go-by-load",
        Events,
        at(1.0),
        free(&[0, 1, 0, 0]),
        vec![
            stored(0, &WHOLE),
            stored(1, &HALF),
            stored(2, &HALF),
            pick(&WHOLE),
        ],
    ));

    // Divide depth by (1 + decay × excess backlog). Measure waiting uncached tokens above
    // the minimum among reporting holders in units of this four-block request (64 tokens).
    // Holders at the minimum or without a report keep their full depth.
    let decayed = |overlap_decay| Config {
        overlap_decay: Some(overlap_decay),
        ..COMMAND_LINE
    };
    let waiting = |workers: &[(u32, Option<u32>)]| -> Vec<WorkerState> {
        workers
            .iter()
            .map(|&(in_flight, waiting_tokens)| WorkerState {
                in_flight,
                state: Free,
                report: waiting_tokens.map(|waiting_tokens| Report {
                    waiting_tokens,
                    ..usage(100)
                }),
            })
            .collect()
    };
    let two_depths = vec![stored(0, &WHOLE), stored(1, &MOST), pick(&WHOLE)];
    // One request behind, four blocks score below three at decay 0.5 and above at 0.1.
    let behind = waiting(&[(0, Some(64)), (0, Some(0)), (0, Some(0)), (0, Some(0))]);
    rows.push(sequence_row(
        "events-under-a-decay-of-0.5-a-backlog-gives-the-request-to-a-shallower-holder",
        Events,
        decayed(0.5),
        behind.clone(),
        two_depths.clone(),
    ));
    rows.push(sequence_row(
        "events-under-a-decay-of-0.1-the-deeper-holder-keeps-the-request",
        Events,
        decayed(0.1),
        behind,
        two_depths.clone(),
    ));
    rows.push(sequence_row(
        "events-under-a-decay-one-backlog-on-every-holder-decays-nobody",
        Events,
        decayed(0.5),
        waiting(&[(0, Some(512)), (0, Some(512)), (0, Some(0)), (0, Some(0))]),
        two_depths.clone(),
    ));
    rows.push(sequence_row(
        "events-under-a-decay-a-holder-with-no-report-is-not-decayed",
        Events,
        decayed(0.5),
        waiting(&[(0, Some(640)), (0, None), (0, Some(0)), (0, Some(0))]),
        vec![
            stored(0, &WHOLE),
            stored(1, &MOST),
            stored(2, &FIRST),
            pick(&WHOLE),
        ],
    ));
    // At decay 1, four blocks one request behind tie two at the minimum. Load breaks the tie.
    let alike = vec![stored(0, &WHOLE), stored(1, &HALF), pick(&WHOLE)];
    for (name, in_flight) in [
        (
            "events-under-a-decay-two-depths-that-stand-alike-go-by-load",
            [3, 1],
        ),
        (
            "events-under-a-decay-two-depths-that-stand-alike-go-by-load-the-other-way",
            [1, 3],
        ),
    ] {
        rows.push(sequence_row(
            name,
            Events,
            decayed(1.0),
            waiting(&[
                (in_flight[0], Some(64)),
                (in_flight[1], Some(0)),
                (2, Some(0)),
                (2, Some(0)),
            ]),
            alike.clone(),
        ));
    }
    // Decay reduces four blocks to 4 / 3, giving weight exp(-1) relative to three blocks.
    rows.push(drawn_row(
        "events-under-a-decay-and-a-temperature-holders-are-drawn-by-their-decayed-depths",
        Events,
        Config {
            selection_temperature: Some(1.0),
            ..decayed(0.5)
        },
        waiting(&[(0, Some(256)), (0, Some(0)), (0, Some(0)), (0, Some(0))]),
        two_depths,
    ));
    // Decay breaks a token-tree tie in favor of the empty queue despite more requests
    // in flight. The other holder is four request sizes behind.
    rows.push(sequence_row(
        "tokens-under-a-decay-the-holder-at-the-least-takes-the-request",
        Tokens,
        decayed(0.5),
        free(&[1, 0, 2]),
        vec![
            pick(&WHOLE),
            retry(&WHOLE, &[1]),
            Step::Loads(vec![0, 3, 2]),
            Step::Reports(vec![
                Some(Report {
                    waiting_tokens: 256,
                    ..usage(100)
                }),
                Some(usage(100)),
                None,
            ]),
            pick(&WHOLE),
        ],
    ));

    // With accounting enabled, only `Events` books dispatches by prefix hash. Until expiry,
    // a deeper booking overrides reported overlap without decay, even before any matching
    // block report. A minute covers these rows. A 60 ms wait outlasts a 20 ms booking.
    let timed = |selection_accounting_ttl_ms| Config {
        selection_accounting_ttl_ms: Some(selection_accounting_ttl_ms),
        ..PLAIN
    };
    // Changing the loads makes a miss choose a different worker from the first pick.
    let again = |second: &[[u32; 2]], wait: Option<u64>| {
        let mut steps = vec![
            stored(0, &OTHER),
            pick(&WHOLE),
            Step::Loads(vec![0, 5, 9, 9]),
        ];
        steps.extend(wait.map(Step::Wait));
        steps.push(pick(second));
        steps
    };
    let idlest_second = free(&[3, 0, 2, 3]);
    rows.push(sequence_row(
        "events-inside-an-accounting-time-an-equal-prompt-follows-the-first",
        Events,
        timed(60_000),
        idlest_second.clone(),
        again(&WHOLE, None),
    ));
    rows.push(sequence_row(
        "events-with-no-accounting-time-an-equal-prompt-is-a-miss",
        Events,
        PLAIN,
        idlest_second.clone(),
        again(&WHOLE, None),
    ));
    rows.push(sequence_row(
        "events-behind-an-accounting-time-an-equal-prompt-is-a-miss",
        Events,
        timed(20),
        idlest_second.clone(),
        again(&WHOLE, Some(60)),
    ));
    rows.push(sequence_row(
        "events-inside-an-accounting-time-a-prompt-follows-the-blocks-it-shares",
        Events,
        timed(60_000),
        idlest_second.clone(),
        again(&THREE, None),
    ));
    // The retry excludes the indexed half's holder. The idlest remaining worker wins
    // and can book the full prompt. Without accounting the indexed half wins next.
    let deeper = vec![
        stored(2, &HALF),
        retry(&WHOLE, &[2]),
        Step::Loads(vec![0, 5, 1, 9]),
        pick(&WHOLE),
    ];
    rows.push(sequence_row(
        "events-inside-an-accounting-time-a-booking-past-the-index-leads",
        Events,
        timed(60_000),
        idlest_second.clone(),
        deeper.clone(),
    ));
    rows.push(sequence_row(
        "events-with-no-accounting-time-the-index-holder-takes-the-request",
        Events,
        PLAIN,
        idlest_second.clone(),
        deeper,
    ));
    // A backlog of eight prompts stays below the 1,024-token queue spill floor, isolating
    // the full booking's advantage over three reported blocks on an empty queue.
    rows.push(sequence_row(
        "events-inside-an-accounting-time-a-booking-takes-no-decay",
        Events,
        Config {
            overlap_decay: Some(0.5),
            ..timed(60_000)
        },
        idlest_second,
        vec![
            stored(2, &MOST),
            retry(&WHOLE, &[2]),
            Step::Loads(vec![0, 5, 1, 9]),
            Step::Reports(vec![
                Some(usage(100)),
                Some(Report {
                    waiting_tokens: 512,
                    ..usage(100)
                }),
                Some(usage(100)),
                Some(usage(100)),
            ]),
            pick(&WHOLE),
        ],
    ));

    // Here uncached credit books a hit's remaining prefill, at least the 1,024-token mean.
    // Without credit or on a miss or spill, book the whole prompt. In the idle pairs the
    // reported queues are empty, so the least booked worker wins a miss.
    let credited = Config {
        balance_uncached_credit: Some(true),
        ..PLAIN
    };
    let idle = |workers: usize| reporting(&vec![(0, 0); workers]);
    // Only credit puts the full holder below the other worker's 2,048-token booking
    // for the third pick.
    let whole_held = vec![
        stored(0, &LONG),
        pick(&LONG),
        pick(&OTHER_HALF),
        pick(&ASIDE),
    ];
    rows.push(sequence_row(
        "events-under-the-uncached-credit-a-holder-of-the-whole-prompt-is-booked-the-mean-prefill",
        Events,
        credited,
        idle(2),
        whole_held.clone(),
    ));
    rows.push(sequence_row(
        "events-with-no-uncached-credit-a-holder-of-the-whole-prompt-is-booked-the-prompt",
        Events,
        PLAIN,
        idle(2),
        whole_held,
    ));
    // The half hit books 2,048 tokens with credit, below the next miss's 3,072.
    let half_held = vec![
        stored(0, &LONG_HEAD),
        pick(&LONG),
        pick(&OTHER_MOST),
        pick(&ASIDE),
    ];
    rows.push(sequence_row(
        "events-under-the-uncached-credit-a-holder-of-half-the-prompt-is-booked-the-other-half",
        Events,
        credited,
        idle(2),
        half_held.clone(),
    ));
    rows.push(sequence_row(
        "events-with-no-uncached-credit-a-holder-of-half-the-prompt-is-booked-the-prompt",
        Events,
        PLAIN,
        idle(2),
        half_held,
    ));
    // The 1,024-token floor leaves the worker booked for the 512-token miss lightest.
    rows.push(sequence_row(
        "events-under-the-uncached-credit-a-booking-is-never-under-the-mean-prefill",
        Events,
        credited,
        idle(2),
        vec![
            stored(0, &LONG_HEAD),
            pick(&LONG_HEAD),
            pick(&OTHER_SHORT),
            pick(&ASIDE),
        ],
    ));
    // A count-gate spill books the entire prompt even on a half-prefix holder. That puts
    // it above the third worker's 3,072 waiting tokens for the next miss.
    rows.push(sequence_row(
        "events-under-the-uncached-credit-a-spill-is-booked-the-whole-prompt",
        Events,
        Config {
            balance_uncached_credit: Some(true),
            ..UNDER_THE_FLOOR
        },
        idle(3),
        vec![
            stored(0, &LONG),
            stored(1, &LONG_HEAD),
            Step::Loads(vec![9, 0, 0]),
            Step::Reports(vec![
                Some(usage(0)),
                Some(usage(0)),
                Some(Report {
                    waiting_tokens: 3_072,
                    ..usage(0)
                }),
            ]),
            pick(&LONG),
            pick(&ASIDE),
        ],
    ));

    rows.push(sequence_row(
        "text-a-holder-keeps-its-prefix-over-an-idle-worker",
        Text,
        PLAIN,
        free(&[2, 0, 2]),
        vec![
            pick(&TEXT_WHOLE),
            Step::Loads(vec![1, 3, 0]),
            pick(&TEXT_THREE),
        ],
    ));
    rows.push(sequence_row(
        "text-a-match-at-the-threshold-is-a-miss",
        Text,
        PLAIN,
        free(&[2, 0, 2]),
        vec![
            pick(&TEXT_WHOLE),
            Step::Loads(vec![0, 3, 1]),
            pick(&TEXT_TWO),
        ],
    ));
    rows.push(sequence_row(
        "text-a-holder-over-the-count-gate-spills",
        Text,
        PLAIN,
        free(&[2, 0, 2]),
        vec![
            pick(&TEXT_WHOLE),
            Step::Loads(vec![1, 9, 0]),
            pick(&TEXT_WHOLE),
        ],
    ));
    rows
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_cache_aware_rows() {
    let out = PathBuf::from(
        std::env::var_os("CLASSIC_ROWS_OUT").expect("CLASSIC_ROWS_OUT names the output directory"),
    );
    let commit =
        std::env::var("CLASSIC_ROWS_COMMIT").expect("CLASSIC_ROWS_COMMIT names the commit");
    let sheet = Sheet {
        recorded_from: commit,
        policy: "cache_aware",
        rows: rows(),
    };
    fs::create_dir_all(&out).expect("the output directory");
    let path = out.join("cache_aware.json");
    let text = serde_json::to_string_pretty(&sheet).expect("the sheet serializes");
    fs::write(&path, text + "\n").expect("the sheet is written");
    println!("{} rows -> {}", sheet.rows.len(), path.display());
}
