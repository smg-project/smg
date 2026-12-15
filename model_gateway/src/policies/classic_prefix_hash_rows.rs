//! Record gateway prefix hash placements for Grand Central replay
//! (`crates/grand_central/tests/classic/prefix_hash.rs`). Sequence rows must agree across
//! 20 fresh pools and policies. Run each pairs or spread row twice on an idle pool.
//! The two results must agree.
//! Avoid ties when choosing the fewest requests because pool order breaks them.
//!
//! Rings can assign the same request to different workers. With `ring`, loads, readiness,
//! tried lists and answers use that request's failover order (`ring_order`), starting at
//! 0 for its owner. `levels` records the shallower head's order relative to that ring.
//! Replay looks for its own prompt with the same relation. Without `ring`, use pool order.
//!
//! A request supplies tokens, text, a routing key or nothing to hash. Text uses four hex digits
//! per ID to match the policy's four characters per token. Replay must generate the same
//! IDs for pairs and spread rows, including the substitution in each twin.
//!
//! Run from the repository root.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib policies::classic_prefix_hash_rows -- --ignored --nocapture
//! ```

use std::{fs, path::PathBuf, sync::Arc};

use http::HeaderMap;
use openai_protocol::worker::WorkerStatus;
use serde::Serialize;
use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::PolicyRegistry;
use crate::{
    config::types::PolicyConfig,
    routers::common::{
        placement::{self, PlacementInputs},
        snapshot::{RoutingPool, WorkerRegistry},
    },
};

const MODEL: &str = "m";

#[derive(Clone, Copy, Serialize)]
struct Config {
    prefix_token_count: usize,
    load_factor: f64,
    balance_abs_threshold: usize,
    /// Ascending boundaries. Empty selects the single depth `prefix_token_count`.
    #[serde(skip_serializing_if = "<[usize]>::is_empty")]
    cache_boundaries: &'static [usize],
}

const DEFAULT: Config = Config {
    prefix_token_count: 256,
    load_factor: 1.25,
    balance_abs_threshold: 10,
    cache_boundaries: &[],
};

const LEVELLED: Config = Config {
    cache_boundaries: &[64, 256],
    ..DEFAULT
};

impl Config {
    fn policy(self) -> PolicyConfig {
        PolicyConfig::PrefixHash {
            prefix_token_count: self.prefix_token_count,
            load_factor: self.load_factor,
            balance_abs_threshold: self.balance_abs_threshold,
            cache_boundaries: self.cache_boundaries.to_vec(),
        }
    }
}

/// A prompt: runs of consecutive token ids, `[first, count]` each.
type Runs = &'static [[u32; 2]];

fn ids(runs: Runs) -> Vec<u32> {
    runs.iter()
        .flat_map(|&[first, count]| first..first + count)
        .collect()
}

fn spell(tokens: &[u32]) -> String {
    tokens
        .iter()
        .map(|&id| {
            assert!(id < 0x1_0000, "a spelled token id fits four hex digits");
            format!("{id:04x}")
        })
        .collect()
}

#[derive(Clone, Copy, Serialize)]
struct Request {
    #[serde(skip_serializing_if = "Option::is_none")]
    key: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens: Option<Runs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<Runs>,
    /// The workers an earlier attempt of the request already tried.
    #[serde(skip_serializing_if = "<[usize]>::is_empty")]
    tried: &'static [usize],
}

const NOTHING: Request = Request {
    key: None,
    tokens: None,
    text: None,
    tried: &[],
};

const fn tokens(runs: Runs) -> Request {
    Request {
        tokens: Some(runs),
        ..NOTHING
    }
}

const fn text(runs: Runs) -> Request {
    Request {
        text: Some(runs),
        ..NOTHING
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Pick(Request),
    /// The requests the router holds on each worker, from here on.
    Loads(Vec<u32>),
    /// Whether each worker is ready, from here on.
    Ready(Vec<bool>),
}

#[derive(Clone, Copy, Serialize)]
struct Prompts {
    count: u32,
    tokens: u32,
    /// A pairs row: the one place a prompt's twin differs at.
    #[serde(skip_serializing_if = "Option::is_none")]
    differ_at: Option<u32>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    text: bool,
}

impl Prompts {
    fn prompt(self, i: u32) -> Vec<u32> {
        let first = if self.text { 0 } else { 1_000_000 };
        (0..self.tokens)
            .map(|place| first + 1_000 * i + place)
            .collect()
    }

    fn twin(self, i: u32, differ_at: u32) -> Vec<u32> {
        let mut twin = self.prompt(i);
        twin[differ_at as usize] = if self.text { 65_000 } else { 2_000_000_000 } + i;
        twin
    }
}

#[derive(PartialEq, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    /// The answer to each `Pick` step, in order.
    Sequence(Vec<usize>),
    /// For `draws` pairs, count same-worker then split placements. For `draws` single
    /// prompts, sort worker counts highest first because ring shares can differ.
    Counts { draws: u32, counts: Vec<u32> },
}

#[derive(Serialize)]
struct Level {
    boundary: usize,
    order: Vec<usize>,
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    config: Config,
    #[serde(skip_serializing_if = "Option::is_none")]
    ring: Option<Request>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    levels: Vec<Level>,
    /// The requests the router holds on each worker at the start.
    workers: Vec<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    steps: Vec<Step>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompts: Option<Prompts>,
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

struct Bed {
    registry: WorkerRegistry,
    policies: PolicyRegistry,
    workers: Vec<Arc<dyn Worker>>,
    /// Map row indices to registered pool indices.
    places: Vec<usize>,
}

impl Bed {
    fn new(config: Config, loads: &[u32], places: &[usize]) -> Self {
        assert_eq!(places.len(), loads.len(), "a place of every worker");
        let registry = WorkerRegistry::new();
        let workers: Vec<Arc<dyn Worker>> = (0..loads.len())
            .map(|i| {
                let worker = ready_worker(&url(i), MODEL);
                registry
                    .register(Arc::clone(&worker))
                    .expect("the worker registers");
                worker
            })
            .collect();
        let bed = Self {
            registry,
            policies: PolicyRegistry::new(config.policy()),
            workers,
            places: places.to_vec(),
        };
        bed.loads(loads);
        bed
    }

    fn loads(&self, loads: &[u32]) {
        assert_eq!(loads.len(), self.workers.len(), "a load of every worker");
        for (&place, &want) in self.places.iter().zip(loads) {
            let worker = &self.workers[place];
            while worker.load() < want as usize {
                worker.increment_load();
            }
            while worker.load() > want as usize {
                worker.decrement_load();
            }
        }
    }

    fn ready(&self, ready: &[bool]) {
        assert_eq!(ready.len(), self.workers.len(), "a word on every worker");
        for (&place, &ready) in self.places.iter().zip(ready) {
            self.workers[place].set_status(if ready {
                WorkerStatus::Ready
            } else {
                WorkerStatus::NotReady
            });
        }
    }

    fn place(
        &self,
        key: Option<&str>,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        tried: &[usize],
    ) -> usize {
        let mut headers = HeaderMap::new();
        if let Some(key) = key {
            headers.insert("x-smg-routing-key", key.parse().expect("a header value"));
        }
        let tried: Vec<String> = tried.iter().map(|&i| url(self.places[i])).collect();
        let inputs = PlacementInputs {
            text,
            tokens,
            headers: Some(&headers),
            tried: &tried,
            ..Default::default()
        };
        let worker = placement::select_single(
            &self.registry,
            &self.policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            inputs,
            placement::Stated::nothing,
        )
        .expect("the request is placed");
        let place = self
            .workers
            .iter()
            .position(|w| w.url() == worker.url())
            .expect("a worker of the pool");
        self.places
            .iter()
            .position(|&p| p == place)
            .expect("a worker of the row")
    }

    fn pick(&self, request: Request) -> usize {
        let tokens = request.tokens.map(ids);
        let text = request.text.map(|runs| spell(&ids(runs)));
        self.place(
            request.key,
            tokens.as_deref(),
            text.as_deref(),
            request.tried,
        )
    }

    fn run(config: Config, loads: &[u32], steps: &[Step], places: &[usize]) -> Vec<usize> {
        let bed = Self::new(config, loads, places);
        let mut answers = Vec::new();
        for step in steps {
            match step {
                Step::Pick(request) => answers.push(bed.pick(*request)),
                Step::Loads(loads) => bed.loads(loads),
                Step::Ready(ready) => bed.ready(ready),
            }
        }
        answers
    }
}

fn in_order(workers: usize) -> Vec<usize> {
    (0..workers).collect()
}

/// Find failover order on an idle pool by marking each successive owner down.
fn ring_order(config: Config, workers: usize, request: Request) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::with_capacity(workers);
    while order.len() < workers {
        let bed = Bed::new(config, &vec![0; workers], &in_order(workers));
        let ready: Vec<bool> = (0..workers).map(|place| !order.contains(&place)).collect();
        bed.ready(&ready);
        let next = bed.pick(request);
        assert!(
            !order.contains(&next),
            "the request's next member is a worker not yet placed, got {next}"
        );
        order.push(next);
    }
    order
}

fn recorded(name: &str, times: usize, record: impl Fn() -> Outcome) -> Outcome {
    let first = record();
    for _ in 1..times {
        assert_eq!(record(), first, "{name}: a row must not depend on a draw");
    }
    first
}

fn sequence_row(
    name: &'static str,
    config: Config,
    ring: Option<Request>,
    workers: &[u32],
    steps: Vec<Step>,
) -> Row {
    let places = match ring {
        Some(request) => {
            let places = ring_order(config, workers.len(), request);
            assert_eq!(
                ring_order(config, workers.len(), request),
                places,
                "{name}: the ring's order must not depend on a draw"
            );
            places
        }
        None => in_order(workers.len()),
    };
    let outcome = recorded(name, 20, || {
        Outcome::Sequence(Bed::run(config, workers, &steps, &places))
    });
    Row {
        name,
        config,
        ring,
        levels: Vec::new(),
        workers: workers.to_vec(),
        steps,
        prompts: None,
        outcome,
    }
}

const POOL: usize = 8;

fn prompts_row(name: &'static str, config: Config, prompts: Prompts) -> Row {
    let outcome = recorded(name, 2, || {
        let bed = Bed::new(config, &[0; POOL], &in_order(POOL));
        let place = |tokens: &[u32]| {
            if prompts.text {
                bed.place(None, None, Some(&spell(tokens)), &[])
            } else {
                bed.place(None, Some(tokens), None, &[])
            }
        };
        match prompts.differ_at {
            Some(differ_at) => {
                let together = (0..prompts.count)
                    .filter(|&i| place(&prompts.prompt(i)) == place(&prompts.twin(i, differ_at)))
                    .count();
                let together = u32::try_from(together).expect("a count of pairs");
                Outcome::Counts {
                    draws: prompts.count,
                    counts: vec![together, prompts.count - together],
                }
            }
            None => {
                let mut counts = vec![0u32; POOL];
                for i in 0..prompts.count {
                    counts[place(&prompts.prompt(i))] += 1;
                }
                counts.sort_unstable_by(|a, b| b.cmp(a));
                Outcome::Counts {
                    draws: prompts.count,
                    counts,
                }
            }
        }
    });
    Row {
        name,
        config,
        ring: None,
        levels: Vec::new(),
        workers: vec![0; POOL],
        steps: Vec::new(),
        prompts: Some(prompts),
        outcome,
    }
}

/// A head of 256 tokens with one tail, and the same head with another.
const A1: Runs = &[[100, 256], [9_000, 44]];
const A2: Runs = &[[100, 256], [9_500, 300]];
const B: Runs = &[[20_000, 300]];
const SHORT: Runs = &[[700, 100]];
const TINY: Runs = &[[40_000, 10]];

const KEYED: Request = Request {
    key: Some("k1"),
    ..NOTHING
};

fn pick(request: Request) -> Step {
    Step::Pick(request)
}

fn ring(name: &'static str, request: Request, workers: &[u32], steps: Vec<Step>) -> Row {
    sequence_row(name, DEFAULT, Some(request), workers, steps)
}

fn key_rows() -> Vec<Row> {
    let idle = [0u32; 4];
    let mut forty = [3u32; 40];
    forty[0] = 50;
    forty[37] = 0;
    vec![
        ring(
            "a-ten-token-prompt-keeps-its-key-s-worker-over-the-fewest-requests",
            tokens(TINY),
            &[3, 0, 1, 2],
            vec![pick(tokens(TINY)); 2],
        ),
        ring(
            "a-key-s-worker-is-found-among-forty",
            tokens(A1),
            &[0; 40],
            vec![pick(tokens(A1))],
        ),
        ring(
            "a-passed-key-takes-the-fewest-requests-among-forty",
            tokens(A1),
            &forty,
            vec![pick(tokens(A1))],
        ),
        ring(
            "a-prompt-lands-on-its-key-s-worker-every-time",
            tokens(A1),
            &idle,
            vec![pick(tokens(A1)); 3],
        ),
        ring(
            "prompts-that-share-their-first-256-tokens-land-together",
            tokens(A1),
            &idle,
            vec![pick(tokens(A1)), pick(tokens(A2))],
        ),
        ring(
            "a-prompt-under-256-tokens-lands-on-its-key-s-worker-every-time",
            tokens(SHORT),
            &idle,
            vec![pick(tokens(SHORT)); 2],
        ),
        ring(
            "a-prompt-as-text-lands-on-its-key-s-worker-every-time",
            text(B),
            &idle,
            vec![pick(text(B)); 2],
        ),
        ring(
            "texts-that-share-their-first-1024-characters-land-together",
            text(A1),
            &idle,
            vec![pick(text(A1)), pick(text(A2))],
        ),
        ring(
            "a-routing-key-leads-the-prompt",
            KEYED,
            &idle,
            vec![
                pick(Request {
                    key: Some("k1"),
                    ..tokens(A1)
                }),
                pick(Request {
                    key: Some("k1"),
                    ..tokens(B)
                }),
            ],
        ),
        ring(
            "a-key-whose-worker-is-down-passes-to-the-ring-s-next-member-and-returns",
            tokens(A1),
            &idle,
            vec![
                Step::Ready(vec![false, true, true, true]),
                pick(tokens(A1)),
                Step::Ready(vec![true; 4]),
                pick(tokens(A1)),
            ],
        ),
        ring(
            "a-retry-that-tried-the-key-s-worker-passes-to-the-ring-s-next-member",
            tokens(A1),
            &idle,
            vec![pick(Request {
                tried: &[0],
                ..tokens(A1)
            })],
        ),
    ]
}

fn bound_rows() -> Vec<Row> {
    let one = || vec![pick(tokens(A1))];
    let wide = Config {
        load_factor: 2.0,
        balance_abs_threshold: 4,
        ..DEFAULT
    };
    vec![
        ring(
            "an-owner-past-the-relative-margin-alone-keeps-its-key",
            tokens(A1),
            &[12, 1, 2, 0],
            one(),
        ),
        ring(
            "an-owner-past-the-absolute-margin-alone-keeps-its-key",
            tokens(A1),
            &[130, 100, 110, 90],
            one(),
        ),
        ring(
            "an-owner-past-both-margins-passes-its-key-to-the-fewest-requests",
            tokens(A1),
            &[140, 100, 110, 90],
            one(),
        ),
        ring(
            "a-passed-key-takes-the-fewest-requests-and-not-the-ring-s-next-member",
            tokens(A1),
            &[30, 5, 2, 3],
            one(),
        ),
        ring(
            "a-passed-key-takes-the-ring-s-next-member-when-it-holds-the-fewest-requests",
            tokens(A1),
            &[30, 2, 5, 3],
            one(),
        ),
        ring(
            "an-owner-at-the-bound-keeps-its-key",
            tokens(A1),
            &[14, 1, 0, 0],
            one(),
        ),
        ring(
            "an-owner-one-request-past-the-bound-passes-its-key",
            tokens(A1),
            &[15, 1, 0, 2],
            one(),
        ),
        ring(
            "the-request-being-placed-counts-in-the-mean",
            tokens(A1),
            &[21, 0],
            vec![pick(tokens(A1)), Step::Loads(vec![22, 0]), pick(tokens(A1))],
        ),
        ring(
            "a-worker-that-is-down-is-outside-the-mean",
            tokens(A1),
            &[16, 40, 1, 0],
            vec![
                Step::Ready(vec![true, false, true, true]),
                pick(tokens(A1)),
                Step::Loads(vec![17, 40, 1, 0]),
                pick(tokens(A1)),
            ],
        ),
        ring(
            "a-routing-key-is-held-to-the-bound-as-a-prompt-is",
            KEYED,
            &[30, 5, 2, 3],
            vec![pick(KEYED)],
        ),
        sequence_row(
            "the-two-margins-are-the-configuration-s",
            wide,
            Some(tokens(A1)),
            &[14, 3, 4, 5],
            one(),
        ),
        sequence_row(
            "an-owner-at-1-3-times-the-mean-keeps-its-key-under-a-factor-of-1-3",
            Config {
                load_factor: 1.3,
                ..DEFAULT
            },
            Some(tokens(A1)),
            &[52, 27],
            vec![
                pick(tokens(A1)),
                Step::Loads(vec![53, 27]),
                pick(tokens(A1)),
            ],
        ),
        sequence_row(
            "a-product-that-rounds-under-the-owner-s-count-passes-its-key",
            Config {
                load_factor: 1.2,
                balance_abs_threshold: 2,
                ..DEFAULT
            },
            Some(tokens(A1)),
            &[14, 9, 11],
            one(),
        ),
        sequence_row(
            "a-request-with-nothing-to-hash-takes-the-fewest-requests",
            DEFAULT,
            None,
            &[3, 1, 2, 5],
            vec![pick(NOTHING)],
        ),
    ]
}

fn depth_rows() -> Vec<Row> {
    let pairs = |tokens: u32, differ_at: u32| Prompts {
        count: 64,
        tokens,
        differ_at: Some(differ_at),
        text: false,
    };
    let shallow = Config {
        prefix_token_count: 64,
        ..DEFAULT
    };
    vec![
        prompts_row("the-256th-token-is-in-the-key", DEFAULT, pairs(300, 255)),
        prompts_row(
            "the-257th-token-is-outside-the-key",
            DEFAULT,
            pairs(300, 256),
        ),
        prompts_row(
            "the-last-token-of-a-prompt-under-256-tokens-is-in-the-key",
            DEFAULT,
            pairs(100, 99),
        ),
        prompts_row(
            "the-256th-token-of-a-text-is-in-the-key",
            DEFAULT,
            Prompts {
                text: true,
                ..pairs(300, 255)
            },
        ),
        prompts_row(
            "the-257th-token-of-a-text-is-outside-the-key",
            DEFAULT,
            Prompts {
                text: true,
                ..pairs(300, 256)
            },
        ),
        prompts_row(
            "at-a-depth-of-64-the-64th-token-is-in-the-key",
            shallow,
            pairs(300, 63),
        ),
        prompts_row(
            "at-a-depth-of-64-the-65th-token-is-outside-the-key",
            shallow,
            pairs(300, 64),
        ),
        prompts_row(
            "two-thousand-prompts-spread-over-eight-workers",
            DEFAULT,
            Prompts {
                count: 2_000,
                tokens: 300,
                differ_at: None,
                text: false,
            },
        ),
    ]
}

/// Rows live for the recording, so a leaked run can back their static slices.
fn run(first: u32, count: usize) -> Runs {
    let count = u32::try_from(count).expect("a count of tokens");
    Box::leak(Box::new([[first, count]]))
}

/// How many tokens a level row's prompt holds: past the deeper boundary.
const LEVEL_TOKENS: usize = 300;

/// Find the first prompt whose shallower head visits workers in `want` order relative
/// to its full ring order. Return that ring order in pool indices with the request.
/// The search relies on the ring spreading keys across workers.
fn level_request(workers: usize, want: &[usize]) -> (Request, Vec<usize>) {
    let boundary = LEVELLED.cache_boundaries[0];
    (0..1_000u32)
        .find_map(|i| {
            let first = 3_000_000 + 1_000 * i;
            let request = tokens(run(first, LEVEL_TOKENS));
            let places = ring_order(LEVELLED, workers, request);
            let head = ring_order(LEVELLED, workers, tokens(run(first, boundary)));
            let order: Vec<usize> = head
                .iter()
                .map(|worker| {
                    places
                        .iter()
                        .position(|place| place == worker)
                        .expect("a worker of the pool")
                })
                .collect();
            (order == want).then_some((request, places))
        })
        .expect("a prompt whose two keys stand in the wanted order")
}

fn level_row(name: &'static str, want: &[usize], workers: &[u32], before: Vec<Step>) -> Row {
    let (request, places) = level_request(workers.len(), want);
    let mut steps = before;
    steps.push(pick(request));
    let outcome = recorded(name, 20, || {
        Outcome::Sequence(Bed::run(LEVELLED, workers, &steps, &places))
    });
    Row {
        name,
        config: LEVELLED,
        ring: Some(request),
        levels: vec![Level {
            boundary: LEVELLED.cache_boundaries[0],
            order: want.to_vec(),
        }],
        workers: workers.to_vec(),
        steps,
        prompts: None,
        outcome,
    }
}

/// Try reached boundaries deepest first. An owner over the bound passes the key to
/// the next shallower boundary. If no owner keeps it, use fewest in flight.
fn level_rows() -> Vec<Row> {
    // `apart` distinguishes the shallower owner from the deep owner and its successor.
    let apart = [2, 0, 1, 3];
    vec![
        level_row(
            "under-boundaries-a-worker-under-the-bound-keeps-the-deepest-boundary-s-key",
            &apart,
            &[12, 0, 5, 1],
            Vec::new(),
        ),
        level_row(
            "a-worker-past-the-bound-passes-the-key-to-the-next-boundary-s-worker",
            &apart,
            &[30, 0, 5, 1],
            Vec::new(),
        ),
        level_row(
            "workers-past-the-bound-at-every-boundary-pass-the-key-to-the-fewest-requests",
            &apart,
            &[30, 3, 28, 0],
            Vec::new(),
        ),
        level_row(
            "one-worker-at-both-boundaries-passes-the-key-to-the-fewest-requests",
            &[0, 2, 1, 3],
            &[30, 5, 0, 1],
            Vec::new(),
        ),
        level_row(
            "a-down-worker-at-the-next-boundary-hands-the-key-to-that-ring-s-next-member",
            &[2, 3, 0, 1],
            &[30, 0, 5, 1],
            vec![Step::Ready(vec![true, true, false, true])],
        ),
        level_row(
            "a-down-worker-at-the-deepest-boundary-hands-the-key-to-that-ring-s-next-member",
            &apart,
            &[0, 5, 0, 1],
            vec![Step::Ready(vec![false, true, true, true])],
        ),
    ]
}

fn level_depth_rows() -> Vec<Row> {
    let pairs = |tokens: u32, differ_at: u32| Prompts {
        count: 64,
        tokens,
        differ_at: Some(differ_at),
        text: false,
    };
    let other_depth = Config {
        prefix_token_count: 128,
        ..LEVELLED
    };
    vec![
        prompts_row(
            "under-boundaries-the-256th-token-of-a-prompt-that-reaches-256-is-in-the-key",
            LEVELLED,
            pairs(300, 255),
        ),
        prompts_row(
            "under-boundaries-the-257th-token-of-a-prompt-that-reaches-256-is-outside-the-key",
            LEVELLED,
            pairs(300, 256),
        ),
        prompts_row(
            "under-boundaries-the-64th-token-of-a-prompt-that-reaches-64-alone-is-in-the-key",
            LEVELLED,
            pairs(100, 63),
        ),
        prompts_row(
            "under-boundaries-the-65th-token-of-a-prompt-that-reaches-64-alone-is-outside-the-key",
            LEVELLED,
            pairs(100, 64),
        ),
        prompts_row(
            "under-boundaries-a-prompt-that-reaches-none-is-keyed-at-the-one-depth",
            LEVELLED,
            pairs(48, 47),
        ),
        prompts_row(
            "a-prompt-that-reaches-a-boundary-is-not-keyed-at-the-one-depth",
            other_depth,
            pairs(300, 200),
        ),
        prompts_row(
            "under-boundaries-the-256th-token-of-a-text-that-reaches-256-is-in-the-key",
            LEVELLED,
            Prompts {
                text: true,
                ..pairs(300, 255)
            },
        ),
        prompts_row(
            "under-boundaries-the-257th-token-of-a-text-that-reaches-256-is-outside-the-key",
            LEVELLED,
            Prompts {
                text: true,
                ..pairs(300, 256)
            },
        ),
    ]
}

fn rows() -> Vec<Row> {
    let mut rows = key_rows();
    rows.extend(bound_rows());
    rows.extend(depth_rows());
    rows.extend(level_rows());
    rows.extend(level_depth_rows());
    rows
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_prefix_hash_rows() {
    let out = PathBuf::from(
        std::env::var_os("CLASSIC_ROWS_OUT").expect("CLASSIC_ROWS_OUT names the output directory"),
    );
    let commit =
        std::env::var("CLASSIC_ROWS_COMMIT").expect("CLASSIC_ROWS_COMMIT names the commit");
    let sheet = Sheet {
        recorded_from: commit,
        policy: "prefix_hash",
        rows: rows(),
    };
    fs::create_dir_all(&out).expect("the output directory");
    let path = out.join("prefix_hash.json");
    let text = serde_json::to_string_pretty(&sheet).expect("the sheet serializes");
    fs::write(&path, text + "\n").expect("the sheet is written");
    println!("{} rows -> {}", sheet.rows.len(), path.display());
}
