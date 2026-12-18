//! Replay classic cache-aware single placements. Prompts and their shared prefixes span
//! whole blocks in these rows. The direct replay reconstructs affinity from placement
//! history for trees and from stored and removed blocks for the event index. See
//! `Row::hosted` for rows requiring worker objects instead.
//!
//! Workers are as young as the row and each index holds fewer than a thousand blocks,
//! so these rows exercise neither the warm-up slice nor diversion.

use std::time::Instant;

use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};
use serde::Deserialize;
use smg_grand_central::{
    document::{AppliedSpec, BindingSpec, PolicySpec, ProfileNames},
    engine::{
        AffinityFacts, AffinityHolder, AffinityRows, Candidate, Constraints, Decision, Engine,
        HashKind, Health, LoadRow, PoolFacts, RequestFacts, Role, Scratch, ShedReason,
        SignalSource, Target, TreeMatch, WorkerId,
    },
    stages::Lifecycle,
    tracking::{Lease, Side, TransportClass},
};

use crate::{Outcome, Recorded, Replayed};

pub const POLICY: &str = "cache_aware";

const MODEL: &str = "m";

/// The recorder spells each text id as four hex digits, estimated as one token.
const CHARS_PER_ID: u32 = 4;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Matcher {
    Text,
    Tokens,
    /// The index of the blocks the workers report.
    Events,
}

/// Rows use gateway field names and omit unset temperature, decay, accounting time and
/// uncached credit.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Config {
    cache_threshold: f32,
    balance_abs_threshold: u32,
    balance_rel_threshold: f32,
    block_size: u32,
    balance_token_usage_threshold: f32,
    overload_token_usage_threshold: f32,
    #[serde(default)]
    selection_temperature: f32,
    #[serde(default)]
    overlap_decay: f32,
    #[serde(default)]
    selection_accounting_ttl_ms: u64,
    #[serde(default)]
    balance_uncached_credit: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum State {
    /// Ready and under its overload thresholds.
    Free,
    /// Ready and over its overload thresholds.
    Over,
    /// Not ready.
    Down,
}

impl State {
    fn health(self) -> Health {
        let mut health = Health::default();
        health.healthy = self != Self::Down;
        health.overloaded = self == Self::Over;
        health
    }
}

/// Resident tokens count request contexts where reported. Waiting tokens measure queued
/// work. Throughput is tokens per second, with zero meaning unknown.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Report {
    dp_rank_count: Option<i32>,
    running: u32,
    queued: u32,
    resident_tokens: Option<u32>,
    waiting_tokens: u32,
    throughput: u32,
    kv_usage_permille: u16,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct WorkerState {
    in_flight: u32,
    state: State,
    report: Option<Report>,
}

/// A prompt: runs of token ids, `[first, count]` each.
type Prompt = Vec<[u32; 2]>;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    /// `tried` lists workers from earlier attempts.
    Pick { prompt: Prompt, tried: Vec<usize> },
    /// Count all picks. Completing an unplaced or future pick fails the row.
    Complete(usize),
    /// The requests the host holds on each worker, from here on.
    Loads(Vec<u32>),
    /// Each worker's state, from here on.
    States(Vec<State>),
    /// A new report of every worker, sampled after the picks before it.
    Reports(Vec<Option<Report>>),
    /// A worker reports that it stored the blocks of a prompt.
    Stored { worker: usize, prompt: Prompt },
    /// Remove this prompt's blocks after the first `kept_blocks`.
    Removed {
        worker: usize,
        prompt: Prompt,
        kept_blocks: usize,
    },
    /// That many milliseconds pass before the next step.
    Wait(u64),
}

#[derive(Debug, Deserialize)]
pub struct Row {
    name: String,
    matcher: Matcher,
    config: Config,
    workers: Vec<WorkerState>,
    steps: Vec<Step>,
    outcome: Outcome,
}

/// Gateway command-line defaults, implicit in the named preset.
const NAMED: Config = Config {
    cache_threshold: 0.3,
    balance_abs_threshold: 64,
    balance_rel_threshold: 1.5,
    block_size: 16,
    balance_token_usage_threshold: 1.0,
    overload_token_usage_threshold: 1.0,
    selection_temperature: 0.0,
    overlap_decay: 0.0,
    selection_accounting_ttl_ms: 0,
    balance_uncached_credit: false,
};

fn same(one: f32, other: f32) -> bool {
    one.to_bits() == other.to_bits()
}

impl Row {
    /// Keep the preset's filters, stage order, weights and picker under test. Override
    /// settings that differ from `NAMED`. At defaults only tree rows need a change because
    /// trees predict placements.
    fn spec(&self) -> Result<PolicySpec, String> {
        let config = &self.config;
        let preset = PolicySpec::preset(POLICY).map_err(|err| err.to_string())?;
        let mut document = serde_json::to_value(&preset).map_err(|err| err.to_string())?;
        if config.block_size != NAMED.block_size {
            document["view"]["block_size"] = config.block_size.into();
        }
        let spill = config.balance_abs_threshold != NAMED.balance_abs_threshold
            || !same(config.balance_rel_threshold, NAMED.balance_rel_threshold);
        let gates = !same(
            config.balance_token_usage_threshold,
            NAMED.balance_token_usage_threshold,
        ) || !same(
            config.overload_token_usage_threshold,
            NAMED.overload_token_usage_threshold,
        );
        let stages = document["profiles"][POLICY]["score"]
            .as_array_mut()
            .ok_or("the preset states its score stages as a list")?;
        let (mut gated, mut pressed) = (false, false);
        for stage in stages {
            if let Some(affinity) = stage.get_mut("prefix-affinity") {
                gated = true;
                if !same(config.cache_threshold, NAMED.cache_threshold) {
                    affinity["threshold"] = config.cache_threshold.into();
                }
                if self.matcher != Matcher::Events {
                    affinity["source"] = "predictor".into();
                }
                if spill {
                    affinity["spill"] = serde_json::json!({
                        "abs": config.balance_abs_threshold,
                        "rel": config.balance_rel_threshold
                    });
                }
                // Temperature controls the draw among holders.
                if !same(config.selection_temperature, NAMED.selection_temperature) {
                    affinity["temperature"] = config.selection_temperature.into();
                }
                // Backlog decays a holder's overlap.
                if !same(config.overlap_decay, NAMED.overlap_decay) {
                    affinity["decay"] = config.overlap_decay.into();
                }
                if config.selection_accounting_ttl_ms != NAMED.selection_accounting_ttl_ms {
                    affinity["accounting_ttl_ms"] = config.selection_accounting_ttl_ms.into();
                }
                // Keep any spill thresholds when enabling credit for the remaining prefill work.
                if config.balance_uncached_credit != NAMED.balance_uncached_credit {
                    affinity["spill"]["uncached_credit"] = config.balance_uncached_credit.into();
                }
            }
            // A stage at its defaults is stated by its bare name.
            if stage.as_str() == Some("kv-pressure") || stage.get("kv-pressure").is_some() {
                pressed = true;
                if gates {
                    *stage = serde_json::json!({ "kv-pressure": {
                        "spread": config.balance_token_usage_threshold,
                        "ceiling": config.overload_token_usage_threshold
                    } });
                }
            }
        }
        if !(gated && pressed) {
            return Err("the preset holds no prefix-affinity stage or no kv-pressure stage".into());
        }
        serde_json::from_value(document).map_err(|err| err.to_string())
    }

    /// The classic policy books dispatches for the accounting window only with the
    /// event index. Tree rows ignore the TTL even when it is nonzero.
    fn accounted(&self) -> bool {
        self.matcher == Matcher::Events && self.config.selection_accounting_ttl_ms != 0
    }

    /// Uncached credit needs the decision's statement of what the worker holds at dispatch.
    /// The direct replay omits that information.
    fn hosted(&self) -> bool {
        self.accounted() || self.config.balance_uncached_credit
    }

    /// Text blocks count characters. Token trees and the event index count ids.
    fn ids_per_block(&self) -> usize {
        let block = self.config.block_size as usize;
        match self.matcher {
            Matcher::Text => block / CHARS_PER_ID as usize,
            Matcher::Tokens | Matcher::Events => block,
        }
    }
}

fn ids(prompt: &[[u32; 2]]) -> Vec<u32> {
    prompt
        .iter()
        .flat_map(|&[first, count]| first..first + count)
        .collect()
}

fn wire(report: Report) -> WorkerLoadResponse {
    let count = |n: u32| i32::try_from(n).expect("a recorded count fits the wire's field");
    WorkerLoadResponse {
        dp_rank_count: report.dp_rank_count.unwrap_or(1),
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: count(report.running),
            num_waiting_reqs: count(report.queued),
            num_waiting_uncached_tokens: count(report.waiting_tokens),
            token_usage: f64::from(report.kv_usage_permille) / 1000.0,
            gen_throughput: f64::from(report.throughput),
            num_resident_tokens: report.resident_tokens.map(i64::from),
            ..SchedulerLoadSnapshot::default()
        }],
        ..WorkerLoadResponse::default()
    }
}

/// Replay a polled report outside a pair, read at its sample instant.
fn load_row(report: Report) -> LoadRow {
    let now = Instant::now();
    smg_grand_central::load::load_row(&wire(report), Role::Single, now, now, SignalSource::Poll)
}

fn id(i: usize) -> WorkerId {
    WorkerId(1_000 + i as u64)
}

struct Bed {
    engine: Engine,
    pool: Vec<Candidate>,
    scratch: Scratch,
    /// Host microseconds, with distinct instants for report steps and decisions.
    clock: u64,
    matcher: Matcher,
    block_size: u32,
    ids_per_block: usize,
    /// Token ids of placed prompts for trees, or of each stored, unremoved whole-block
    /// prefix for the event index.
    held: Vec<Vec<Vec<u32>>>,
    picked: Vec<Option<(Lease, Target, usize)>>,
    parted: Option<String>,
}

impl Bed {
    fn new(row: &Row, spec: &PolicySpec) -> Result<Self, String> {
        let engine = spec.validate().map_err(|err| err.to_string())?;
        let clock = 1_000;
        let pool = row
            .workers
            .iter()
            .enumerate()
            .map(|(place, worker)| {
                let mut candidate = Candidate::default();
                candidate.position = place as u32;
                candidate.id = id(place);
                candidate.key = 1_000 + place as u32;
                candidate.health = worker.state.health();
                candidate.in_flight = worker.in_flight;
                candidate.load = worker.report.map(load_row);
                candidate.load_sampled_at_micros = clock;
                candidate
            })
            .collect();
        Ok(Self {
            engine,
            pool,
            scratch: Scratch::new(),
            clock,
            matcher: row.matcher,
            block_size: row.config.block_size,
            ids_per_block: row.ids_per_block(),
            held: vec![Vec::new(); row.workers.len()],
            picked: Vec::new(),
            parted: None,
        })
    }

    /// Reconstruct each worker's index depth by counting consecutive leading blocks it holds.
    fn column(&self, prompt: &[u32]) -> Vec<AffinityFacts> {
        let per = self.ids_per_block;
        let depth = |held: &Vec<Vec<u32>>| {
            let overlap = (1..=prompt.len() / per)
                .take_while(|&blocks| held.iter().any(|h| h[..] == prompt[..blocks * per]))
                .count();
            let mut affinity = AffinityFacts::default();
            affinity.overlap_blocks = overlap as u32;
            affinity.indexed_growth = held.len() as u32;
            affinity.indexed_blocks = held.len() as u32;
            affinity
        };
        self.held.iter().map(depth).collect()
    }

    /// Only holders of the deepest positive match in the pool qualify. Measure both match
    /// and prompt in the tree's units. Token trees walk whole blocks and text trees compare
    /// characters. Holder rows always count whole blocks.
    fn tree_rows(&self, prompt: &[u32]) -> (Vec<AffinityHolder>, TreeMatch) {
        let text = self.matcher == Matcher::Text;
        let asked = spelled(prompt);
        let shared = |other: &Vec<u32>| {
            if text {
                let other = spelled(other);
                let alike = asked.bytes().zip(other.bytes());
                alike.take_while(|(a, b)| a == b).count() as u32
            } else {
                shared_blocks(prompt, other, self.ids_per_block) * self.block_size
            }
        };
        let depths: Vec<u32> = self
            .held
            .iter()
            .map(|placed| placed.iter().map(shared).max().unwrap_or(0))
            .collect();
        let deepest = depths.iter().copied().max().unwrap_or(0);
        let holders = (0u32..)
            .zip(&depths)
            .filter(|&(_, &depth)| deepest > 0 && depth == deepest)
            .map(|(row, _)| {
                let mut holder = AffinityHolder::default();
                holder.row = row;
                holder.predicted_blocks = deepest / self.block_size;
                holder
            })
            .collect();
        let mut tree = TreeMatch::default();
        tree.matched = deepest;
        tree.of = if text {
            asked.len() as u32
        } else {
            prompt.len() as u32
        };
        (holders, tree)
    }

    /// Both replays return the worker position, pool size for a saturation shed, or
    /// pool size plus one for any other failure to place.
    fn pick(&mut self, prompt: &[[u32; 2]], tried: &[usize], seed: u64) -> usize {
        self.clock += 1_000;
        let prompt = ids(prompt);
        let (column, (holders, tree)) = if self.matcher == Matcher::Events {
            (self.column(&prompt), (Vec::new(), None))
        } else {
            let (holders, tree) = self.tree_rows(&prompt);
            (Vec::new(), (holders, Some(tree)))
        };
        let mut named = AffinityRows::default();
        named.holders = &holders;
        named.tree = tree;
        let tried: Vec<WorkerId> = tried.iter().map(|&i| id(i)).collect();
        let text = self.matcher == Matcher::Text;
        let mut facts = RequestFacts::default();
        facts.model = MODEL;
        facts.prompt_tokens = prompt.len() as u32;
        facts.hash_kind = if text {
            HashKind::Text
        } else {
            HashKind::Token
        };
        facts.block_size = self.block_size;
        facts.attempt = u8::from(!tried.is_empty());
        facts.tried = &tried;
        facts.seed = seed;
        facts.now_micros = self.clock;
        facts.affinity = &column;
        facts.named = tree.map(|_| named);
        let mut pool_facts = PoolFacts::default();
        pool_facts.pool_size = self.pool.len() as u32;
        pool_facts.generation = 1;
        let decision = self.engine.decide(
            &facts,
            &pool_facts,
            &self.pool,
            &Constraints::default(),
            &mut self.scratch,
        );
        let pick = match &decision {
            Decision::Pick(pick) => pick,
            Decision::Shed(_) | Decision::Queue(_) => {
                self.picked.push(None);
                let saturated = matches!(&decision, Decision::Shed(shed) if shed.reason == ShedReason::Saturated);
                return self.pool.len() + usize::from(!saturated);
            }
        };
        let target = *pick.targets.first().expect("a target");
        let mut lease = Lease::default();
        lease.issued_micros = self.clock;
        // Text dispatches omit size so the load stage credits its own mean.
        lease.tokens = if text { 0 } else { prompt.len() as u32 };
        self.engine.on_dispatched(&lease, &target, Side::Single, 0);
        let place = target.position as usize;
        self.pool[place].in_flight += 1;
        self.picked.push(Some((lease, target, place)));
        if self.matcher != Matcher::Events {
            self.held[place].push(prompt);
        }
        place
    }

    fn complete(&mut self, n: usize) {
        let Some((lease, target, place)) = self.picked.get(n).copied().flatten() else {
            self.parted.get_or_insert_with(|| {
                format!("the row ends the request of pick {n}, which no worker holds")
            });
            return;
        };
        self.pool[place].in_flight -= 1;
        let mut ended = smg_grand_central::tracking::Outcome::reported(200, TransportClass::Ok)
            .with_served(Side::Single, target.id);
        ended.tokens_in = lease.tokens;
        self.engine.on_completed(&lease, &ended);
    }

    fn step(&mut self, step: &Step, seed: u64) -> Option<usize> {
        let per = self.ids_per_block;
        match step {
            Step::Pick { prompt, tried } => return Some(self.pick(prompt, tried, seed)),
            Step::Complete(n) => self.complete(*n),
            Step::Loads(loads) => {
                assert_eq!(loads.len(), self.pool.len(), "a load of every worker");
                for (candidate, &load) in self.pool.iter_mut().zip(loads) {
                    candidate.in_flight = load;
                }
            }
            Step::States(states) => {
                assert_eq!(states.len(), self.pool.len(), "a state of every worker");
                for (candidate, state) in self.pool.iter_mut().zip(states) {
                    candidate.health = state.health();
                }
            }
            Step::Reports(reports) => {
                assert_eq!(reports.len(), self.pool.len(), "a report of every worker");
                self.clock += 1_000;
                for (candidate, report) in self.pool.iter_mut().zip(reports) {
                    candidate.load = report.map(load_row);
                    candidate.load_sampled_at_micros = self.clock;
                }
            }
            Step::Stored { worker, prompt } => {
                let prompt = ids(prompt);
                let held = &mut self.held[*worker];
                for blocks in 1..=prompt.len() / per {
                    let prefix = &prompt[..blocks * per];
                    if !held.iter().any(|h| h[..] == *prefix) {
                        held.push(prefix.to_vec());
                    }
                }
            }
            Step::Removed {
                worker,
                prompt,
                kept_blocks,
            } => {
                let prompt = ids(prompt);
                self.held[*worker]
                    .retain(|h| h.len() <= kept_blocks * per || !prompt.starts_with(h));
            }
            Step::Wait(millis) => self.clock += millis * 1_000,
        }
        None
    }
}

fn spelled(prompt: &[u32]) -> String {
    prompt.iter().map(|id| format!("{id:04x}")).collect()
}

fn shared_blocks(a: &[u32], b: &[u32], ids_per_block: usize) -> u32 {
    let shared = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    (shared / ids_per_block) as u32
}

/// Each draw gets a fresh engine and separate seeds. Sequence rows use draw zero.
fn run(row: &Row, spec: &PolicySpec, draw: u64) -> Result<Vec<usize>, String> {
    if row.hosted() {
        return accounted::run(row, spec, draw);
    }
    let mut bed = Bed::new(row, spec)?;
    let picked = row
        .steps
        .iter()
        .enumerate()
        .filter_map(|(n, step)| bed.step(step, draw * 1_000 + n as u64 + 1))
        .collect();
    match bed.parted.take() {
        Some(why) => Err(why),
        None => Ok(picked),
    }
}

/// The host lends its event index instead of a reconstructed affinity column.
/// Dispatch through the guard lets the engine record sent prefixes for the accounting
/// window. Decide and send one millisecond after the preceding step. A wait advances
/// the clock by the recorded milliseconds in place of sleeping.
mod accounted {
    use std::{
        collections::HashMap,
        sync::Arc,
        time::{Duration, Instant},
    };

    use kv_index::{
        request_prefix_hashes, ChainBlockMap, ChainIndex, ContentHash, SequenceHash, StoredBlock,
    };
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            CacheIndex, CacheIndexes, Decision, HashSeeds, InProcess, LendsLists, LentList,
            ListCell, PromptHashes, Request, RequestFacts, RequestMaker, ShedReason, WorkerId,
            WorkerLists,
        },
        store::GatewayId,
        tracking::{self, DecisionGuard, TransportClass},
    };
    use smg_worker::{
        identity::basic::Worker,
        load::state::{LoadSnapshot, TestFeed},
        test_support::ready_worker,
        worker::WorkerStatus,
    };

    use super::{ids, wire, Report, Row, State, Step, MODEL};

    fn address(place: usize) -> String {
        format!("http://worker-{place}:8000")
    }

    /// The row's block size stands in for the size a host learns from worker events.
    struct Lends {
        index: Arc<ChainIndex>,
        block_size: u32,
    }

    impl CacheIndexes for Lends {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::clone(&self.index) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            Some(self.block_size)
        }
    }

    struct Asks<'a> {
        request: Request<'a>,
        members: LentList<'a>,
        loads: Option<&'a Arc<LoadSnapshot>>,
    }

    impl RequestMaker for Asks<'_> {
        fn model(&self) -> &str {
            MODEL
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.request
        }

        fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
            self.loads
        }
    }

    impl LendsLists for Asks<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.members)
        }
    }

    struct Host<'e> {
        engine: &'e InProcess,
        /// The row's document, for the hashes of a prompt's blocks.
        document: &'e AppliedSpec,
        list: Arc<[Arc<dyn Worker>]>,
        cell: ListCell,
        index: Arc<ChainIndex>,
        /// The index's number of each worker and the map of its blocks.
        stored: Vec<(u32, ChainBlockMap)>,
        loads: Arc<LoadSnapshot>,
        feed: Option<TestFeed>,
        block_size: u32,
        start: Instant,
        /// Microseconds since `start`.
        clock: u64,
        picked: Vec<Option<(DecisionGuard<&'e InProcess>, usize)>>,
        parted: Option<String>,
    }

    impl<'e> Host<'e> {
        fn new(engine: &'e InProcess, document: &'e AppliedSpec, row: &Row, watched: bool) -> Self {
            let list: Arc<[Arc<dyn Worker>]> = (0..row.workers.len())
                .map(|place| ready_worker(&address(place), MODEL))
                .collect();
            let index = Arc::new(ChainIndex::new());
            let stored = (0..list.len())
                .map(|place| {
                    let number = index.intern_worker(&address(place));
                    (number.expect("an index number"), ChainBlockMap::new())
                })
                .collect();
            let block_size = row.config.block_size;
            engine.affinity().set_indexes(Arc::new(Lends {
                index: Arc::clone(&index),
                block_size,
            }));
            let mut host = Self {
                engine,
                document,
                list,
                cell: ListCell::default(),
                index,
                stored,
                loads: LoadSnapshot::from_loads_for_test(Vec::new()),
                feed: watched.then(|| {
                    TestFeed::attached_to(|receiver| {
                        engine.set_loads(receiver.expect("the report receiver"));
                    })
                }),
                block_size,
                start: Instant::now(),
                clock: 1_000,
                picked: Vec::new(),
                parted: None,
            };
            let workers = &row.workers;
            host.loads(&workers.iter().map(|w| w.in_flight).collect::<Vec<_>>());
            host.states(&workers.iter().map(|w| w.state).collect::<Vec<_>>());
            host.publish(&workers.iter().map(|w| w.report).collect::<Vec<_>>());
            host
        }

        fn now(&self) -> Instant {
            self.start + Duration::from_micros(self.clock)
        }

        fn hashed(&self, ids: &[u32]) -> PromptHashes {
            let block = Some(self.block_size);
            PromptHashes::under_document(self.document, block, Some(ids), None, HashSeeds::PLAIN)
        }

        /// Use the same hashes for simulated worker events and requests. Each whole block
        /// is keyed by the hash of the prefix ending there.
        fn blocks(&self, ids: &[u32]) -> Vec<StoredBlock> {
            let prompt = self.hashed(ids);
            let mut facts = RequestFacts::default();
            prompt.write_to(&mut facts);
            let contents: Vec<ContentHash> = facts
                .block_hashes
                .iter()
                .map(|&hash| ContentHash(hash))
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

        fn loads(&self, loads: &[u32]) {
            assert_eq!(loads.len(), self.list.len(), "a load of every worker");
            for (worker, &want) in self.list.iter().zip(loads) {
                while worker.load() < want as usize {
                    worker.increment_load();
                }
                while worker.load() > want as usize {
                    worker.decrement_load();
                }
            }
        }

        fn states(&self, states: &[State]) {
            assert_eq!(states.len(), self.list.len(), "a state of every worker");
            for (worker, &state) in self.list.iter().zip(states) {
                worker.set_status(if state == State::Down {
                    WorkerStatus::NotReady
                } else {
                    WorkerStatus::Ready
                });
                worker.set_overloaded(state == State::Over);
            }
        }

        /// Sample all reports at the host clock's current instant.
        fn publish(&mut self, reports: &[Option<Report>]) {
            assert_eq!(reports.len(), self.list.len(), "a report of every worker");
            let at = self.now();
            let sampled = reports.iter().enumerate().filter_map(|(place, report)| {
                let mut wire = wire((*report)?);
                wire.sampled_at = Some(at);
                Some((address(place), wire))
            });
            if let Some(feed) = &self.feed {
                feed.publish(&sampled.collect::<HashMap<_, _>>());
            } else {
                self.loads = LoadSnapshot::from_loads_for_test(sampled.collect());
            }
        }

        /// Use the same placement codes as `Bed::pick`.
        fn pick(&mut self, prompt: &[[u32; 2]], tried: &[usize], seed: u64) -> usize {
            self.clock += 1_000;
            let now = self.now();
            let ids = ids(prompt);
            let hashed = self.hashed(&ids);
            let tried: Vec<WorkerId> = tried
                .iter()
                .map(|&place| WorkerId::from_address(&address(place)))
                .collect();
            let mut facts = RequestFacts::default();
            facts.model = MODEL;
            facts.prompt_tokens = ids.len() as u32;
            facts.attempt = u8::from(!tried.is_empty());
            facts.tried = &tried;
            facts.seed = seed;
            hashed.write_to(&mut facts);
            let asks = Asks {
                request: Request::of(b"request", facts),
                members: LentList::of(&self.list, &self.cell),
                loads: self.feed.is_none().then_some(&self.loads),
            };
            let decided = DecisionGuard::decide_under(self.engine, GatewayId::LOCAL, &asks, now);
            let count = self.list.len();
            let Ok(mut guard) = decided else {
                self.picked.push(None);
                return count + 1;
            };
            let place = match guard.decision() {
                Decision::Pick(pick) => pick.targets.first().expect("a target").position as usize,
                Decision::Shed(shed) if shed.reason == ShedReason::Saturated => {
                    self.picked.push(None);
                    return count;
                }
                Decision::Shed(_) | Decision::Queue(_) => {
                    self.picked.push(None);
                    return count + 1;
                }
            };
            guard.dispatched(now);
            self.list[place].increment_load();
            self.picked.push(Some((guard, place)));
            place
        }

        fn complete(&mut self, n: usize) {
            let now = self.now();
            let Some((guard, place)) = self.picked.get_mut(n).and_then(Option::as_mut) else {
                self.parted.get_or_insert_with(|| {
                    format!("the row ends the request of pick {n}, which no worker holds")
                });
                return;
            };
            let pick = guard.decision().pick().expect("a placed request");
            let served = pick.targets.first().expect("a target").id;
            let ended = tracking::Outcome::reported(200, TransportClass::Ok)
                .with_served(tracking::Side::Single, served);
            guard.completed(&ended, now);
            self.list[*place].decrement_load();
        }

        fn step(&mut self, step: &Step, seed: u64) -> Option<usize> {
            match step {
                Step::Pick { prompt, tried } => return Some(self.pick(prompt, tried, seed)),
                Step::Complete(n) => self.complete(*n),
                Step::Loads(loads) => self.loads(loads),
                Step::States(states) => self.states(states),
                Step::Reports(reports) => {
                    self.clock += 1_000;
                    self.publish(reports);
                }
                Step::Stored { worker, prompt } => {
                    let blocks = self.blocks(&ids(prompt));
                    let (number, map) = &mut self.stored[*worker];
                    let stored = self.index.apply_stored(*number, &blocks, None, map);
                    stored.expect("the blocks are stored");
                }
                Step::Removed {
                    worker,
                    prompt,
                    kept_blocks,
                } => {
                    let blocks = self.blocks(&ids(prompt));
                    let hashes: Vec<SequenceHash> = blocks
                        .iter()
                        .skip(*kept_blocks)
                        .map(|block| block.seq_hash)
                        .collect();
                    let (number, map) = &mut self.stored[*worker];
                    self.index.apply_removed(*number, &hashes, map);
                }
                Step::Wait(millis) => self.clock += millis * 1_000,
            }
            None
        }
    }

    pub(super) fn run(row: &Row, spec: &PolicySpec, draw: u64) -> Result<Vec<usize>, String> {
        run_report_source(row, spec, draw, false)
    }

    pub(super) fn run_report_source(
        row: &Row,
        spec: &PolicySpec,
        draw: u64,
        watched: bool,
    ) -> Result<Vec<usize>, String> {
        let applied = || AppliedSpec::validate(spec).map_err(|err| err.to_string());
        let engine = InProcess::new(applied()?);
        let document = applied()?;
        let mut host = Host::new(&engine, &document, row, watched);
        if watched {
            // The first poll takes the initial report synchronously; stop before it waits
            // for another report. This fixture uses only the initial watched snapshot.
            tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .map_err(|err| err.to_string())?
                .block_on(async {
                    tokio::select! {
                        biased;
                        () = engine.run() => {},
                        () = std::future::ready(()) => {},
                    }
                });
        }
        let picked = row
            .steps
            .iter()
            .enumerate()
            .filter_map(|(n, step)| host.step(step, draw * 1_000 + n as u64 + 1))
            .collect();
        match host.parted.take() {
            Some(why) => Err(why),
            None => Ok(picked),
        }
    }
}

fn replay(row: &Row) -> Replayed {
    let spec = match row.spec() {
        Ok(spec) => spec,
        Err(why) => return Replayed::Refused(why),
    };
    match &row.outcome {
        Outcome::Sequence(_) => match run(row, &spec, 0) {
            Ok(picked) => Replayed::Ran(Outcome::Sequence(picked)),
            Err(why) => Replayed::Refused(why),
        },
        Outcome::Counts { draws, .. } => {
            // As in the recording, count only the last request. Every request must place,
            // so return a mismatching sequence if even an earlier pick failed.
            let mut counts = vec![0u32; row.workers.len()];
            for draw in 1..=u64::from(*draws) {
                match run(row, &spec, draw) {
                    Ok(picked) => {
                        if picked.iter().any(|&place| place >= counts.len()) {
                            return Replayed::Ran(Outcome::Sequence(picked));
                        }
                        let last = *picked.last().expect("a drawn row ends with a request");
                        counts[last] += 1;
                    }
                    Err(why) => return Replayed::Refused(why),
                }
            }
            Replayed::Ran(Outcome::Counts {
                draws: *draws,
                counts,
            })
        }
    }
}

impl Recorded for Row {
    const POLICY: &'static str = POLICY;

    fn name(&self) -> &str {
        &self.name
    }

    fn outcome(&self) -> &Outcome {
        &self.outcome
    }

    fn replay(&self) -> Replayed {
        held(self, replay(self))
    }
}

/// An exception must match `here` and still differ from the recording.
/// With uncached credit the gateway charges the remainder only for picks among the
/// deepest holders kept by its count gate. All other picks cost the full prompt.
struct Apart {
    row: &'static str,
    here: &'static [usize],
    rule: &'static str,
}

/// With uncached credit the engine charges only what the decision says remains to
/// prefill, even after a spill to a shallower match.
const APART: &[Apart] = &[Apart {
    row: "events-under-the-uncached-credit-a-spill-is-booked-the-whole-prompt",
    here: &[1, 1],
    rule: "a send counts the prompt its worker has left to prefill, after a spill too",
}];

fn held(row: &Row, here: Replayed) -> Replayed {
    let Some(apart) = APART.iter().find(|apart| apart.row == row.name) else {
        return here;
    };
    match (&here, &row.outcome) {
        (Replayed::Ran(Outcome::Sequence(picks)), Outcome::Sequence(recorded))
            if picks == recorded =>
        {
            Replayed::Refused(format!(
                "it replays as recorded now ({}): take the row out of APART",
                apart.rule
            ))
        }
        (Replayed::Ran(Outcome::Sequence(picks)), Outcome::Sequence(recorded))
            if picks == apart.here =>
        {
            Replayed::Ran(Outcome::Sequence(recorded.clone()))
        }
        _ => here,
    }
}

/// Recorded examples for both trees and the event index.
pub const INLINE: &str = r#"{
  "recorded_from": "c980fab8e689d8286ee55d6932b0669c2b4c46b1",
  "policy": "cache_aware",
  "rows": [
    {
      "name": "tokens-a-holder-keeps-its-prefix-over-an-idle-worker",
      "matcher": "tokens",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 2, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null},
        {"in_flight": 2, "state": "free", "report": null}
      ],
      "steps": [
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"loads": [1, 3, 0]},
        {"pick": {"prompt": [[1000, 48], [5000, 16]], "tried": []}}
      ],
      "outcome": {"sequence": [1, 1]}
    },
    {
      "name": "tokens-a-holder-over-the-count-gate-spills-and-the-prefix-gains-a-holder",
      "matcher": "tokens",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 2, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null},
        {"in_flight": 2, "state": "free", "report": null}
      ],
      "steps": [
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"loads": [1, 9, 0]},
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"loads": [0, 2, 5]},
        {"pick": {"prompt": [[1000, 64]], "tried": []}}
      ],
      "outcome": {"sequence": [1, 2, 2, 1]}
    },
    {
      "name": "tokens-a-match-at-the-threshold-is-a-miss",
      "matcher": "tokens",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 2, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null},
        {"in_flight": 2, "state": "free", "report": null}
      ],
      "steps": [
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"loads": [0, 3, 1]},
        {"pick": {"prompt": [[1000, 32], [6000, 32]], "tried": []}}
      ],
      "outcome": {"sequence": [1, 0]}
    },
    {
      "name": "tokens-the-deepest-holder-tried-is-a-miss-beside-a-shallower-holder",
      "matcher": "tokens",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 0, "state": "free", "report": null},
        {"in_flight": 3, "state": "free", "report": null},
        {"in_flight": 3, "state": "free", "report": null}
      ],
      "steps": [
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"loads": [3, 0, 3]},
        {"pick": {"prompt": [[1000, 48], [5000, 16]], "tried": [0]}},
        {"loads": [1, 2, 0]},
        {"pick": {"prompt": [[1000, 64]], "tried": [0]}}
      ],
      "outcome": {"sequence": [0, 1, 2]}
    },
    {
      "name": "tokens-under-the-kv-spread-gate-a-hot-holder-yields-to-the-expected-wait",
      "matcher": "tokens",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 0.3, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 0, "state": "free", "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 100}},
        {"in_flight": 1, "state": "free", "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 100}},
        {"in_flight": 2, "state": "free", "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 100}}
      ],
      "steps": [
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"reports": [{"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 900}, {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 100}, {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 100}]},
        {"pick": {"prompt": [[1000, 64]], "tried": []}}
      ],
      "outcome": {"sequence": [0, 1]}
    },
    {
      "name": "events-the-deepest-holder-keeps-the-request-and-equal-holders-go-by-load",
      "matcher": "events",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 3, "state": "free", "report": null},
        {"in_flight": 1, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null}
      ],
      "steps": [
        {"stored": {"worker": 0, "prompt": [[1000, 64]]}},
        {"stored": {"worker": 1, "prompt": [[1000, 32]]}},
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"pick": {"prompt": [[1000, 32], [6000, 32]], "tried": []}}
      ],
      "outcome": {"sequence": [0, 1]}
    },
    {
      "name": "events-the-deepest-holder-tried-a-shallower-holder-takes-the-request",
      "matcher": "events",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 1, "state": "free", "report": null},
        {"in_flight": 2, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null}
      ],
      "steps": [
        {"stored": {"worker": 0, "prompt": [[1000, 64]]}},
        {"stored": {"worker": 1, "prompt": [[1000, 48]]}},
        {"pick": {"prompt": [[1000, 64]], "tried": [0]}}
      ],
      "outcome": {"sequence": [1]}
    },
    {
      "name": "events-a-removed-block-shortens-the-hold-and-the-last-one-ends-it",
      "matcher": "events",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 2, "state": "free", "report": null},
        {"in_flight": 1, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null}
      ],
      "steps": [
        {"stored": {"worker": 0, "prompt": [[1000, 64]]}},
        {"stored": {"worker": 1, "prompt": [[1000, 32]]}},
        {"stored": {"worker": 2, "prompt": [[7000, 16]]}},
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"removed": {"worker": 0, "prompt": [[1000, 64]], "kept_blocks": 1}},
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"removed": {"worker": 1, "prompt": [[1000, 32]], "kept_blocks": 0}},
        {"pick": {"prompt": [[1000, 64]], "tried": []}},
        {"removed": {"worker": 0, "prompt": [[1000, 64]], "kept_blocks": 0}},
        {"pick": {"prompt": [[1000, 64]], "tried": []}}
      ],
      "outcome": {"sequence": [0, 1, 0, 2]}
    },
    {
      "name": "events-equal-holders-at-equal-loads-are-drawn",
      "matcher": "events",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 2, "state": "free", "report": null},
        {"in_flight": 2, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null}
      ],
      "steps": [
        {"stored": {"worker": 0, "prompt": [[1000, 64]]}},
        {"stored": {"worker": 1, "prompt": [[1000, 64]]}},
        {"pick": {"prompt": [[1000, 64]], "tried": []}}
      ],
      "outcome": {"counts": {"draws": 6000, "counts": [2957, 3043, 0]}}
    },
    {
      "name": "events-at-a-temperature-of-0.3-holders-of-two-depths-are-drawn-by-depth",
      "matcher": "events",
      "config": {"cache_threshold": 0.3, "balance_abs_threshold": 64, "balance_rel_threshold": 1.5, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0, "selection_temperature": 0.3},
      "workers": [
        {"in_flight": 3, "state": "free", "report": null},
        {"in_flight": 1, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null}
      ],
      "steps": [
        {"stored": {"worker": 0, "prompt": [[1000, 64]]}},
        {"stored": {"worker": 1, "prompt": [[1000, 32]]}},
        {"pick": {"prompt": [[1000, 64]], "tried": []}}
      ],
      "outcome": {"counts": {"draws": 6000, "counts": [5783, 217, 0, 0]}}
    },
    {
      "name": "events-under-a-decay-of-0.5-a-backlog-gives-the-request-to-a-shallower-holder",
      "matcher": "events",
      "config": {"cache_threshold": 0.3, "balance_abs_threshold": 64, "balance_rel_threshold": 1.5, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0, "overlap_decay": 0.5},
      "workers": [
        {"in_flight": 0, "state": "free", "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 64, "throughput": 0, "kv_usage_permille": 100}},
        {"in_flight": 0, "state": "free", "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 100}},
        {"in_flight": 0, "state": "free", "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 100}},
        {"in_flight": 0, "state": "free", "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 100}}
      ],
      "steps": [
        {"stored": {"worker": 0, "prompt": [[1000, 64]]}},
        {"stored": {"worker": 1, "prompt": [[1000, 48]]}},
        {"pick": {"prompt": [[1000, 64]], "tried": []}}
      ],
      "outcome": {"sequence": [1]}
    },
    {
      "name": "text-a-match-at-the-threshold-is-a-miss",
      "matcher": "text",
      "config": {"cache_threshold": 0.5, "balance_abs_threshold": 32, "balance_rel_threshold": 1.1, "block_size": 16, "balance_token_usage_threshold": 1.0, "overload_token_usage_threshold": 1.0},
      "workers": [
        {"in_flight": 2, "state": "free", "report": null},
        {"in_flight": 0, "state": "free", "report": null},
        {"in_flight": 2, "state": "free", "report": null}
      ],
      "steps": [
        {"pick": {"prompt": [[100, 16]], "tried": []}},
        {"loads": [0, 3, 1]},
        {"pick": {"prompt": [[100, 8], [9000, 8]], "tried": []}}
      ],
      "outcome": {"sequence": [1, 0]}
    }
  ]
}"#;

#[test]
fn a_row_at_the_command_lines_defaults_asks_the_preset_as_it_is_named() {
    let sheet: serde_json::Value =
        serde_json::from_str(include_str!("sheets/cache_aware.json")).expect("the sheet parses");
    let rows: Vec<Row> = serde_json::from_value(sheet["rows"].clone()).expect("the sheet's rows");
    let preset = PolicySpec::preset(POLICY).expect("a preset of this build");
    let named = serde_json::to_value(&preset).expect("the preset is a document");
    let (mut index, mut tree) = (0, 0);
    for row in &rows {
        let config = &row.config;
        let at_defaults = same(config.cache_threshold, NAMED.cache_threshold)
            && config.balance_abs_threshold == NAMED.balance_abs_threshold
            && same(config.balance_rel_threshold, NAMED.balance_rel_threshold)
            && config.block_size == NAMED.block_size
            && same(
                config.balance_token_usage_threshold,
                NAMED.balance_token_usage_threshold,
            )
            && same(
                config.overload_token_usage_threshold,
                NAMED.overload_token_usage_threshold,
            )
            && same(config.selection_temperature, NAMED.selection_temperature)
            && same(config.overlap_decay, NAMED.overlap_decay)
            && config.selection_accounting_ttl_ms == NAMED.selection_accounting_ttl_ms;
        if !at_defaults {
            continue;
        }
        let spec = row.spec().expect("a row's profile");
        if row.matcher == Matcher::Events {
            assert_eq!(spec, preset, "{}", row.name);
            index += 1;
        } else {
            let mut sourced = named.clone();
            for stage in sourced["profiles"][POLICY]["score"]
                .as_array_mut()
                .expect("the preset's score list")
            {
                if let Some(affinity) = stage.get_mut("prefix-affinity") {
                    affinity["source"] = "predictor".into();
                }
            }
            let stated = serde_json::to_value(&spec).expect("a profile is a document");
            assert_eq!(stated, sourced, "{}", row.name);
            tree += 1;
        }
    }
    assert!(
        index >= 2 && tree >= 1,
        "{index} index rows and {tree} tree rows at the command line's defaults"
    );
}

#[test]
fn a_request_placed_nowhere_fails_its_row() {
    let row = |steps: serde_json::Value, outcome: serde_json::Value| -> Row {
        let down = serde_json::json!({"in_flight": 0, "state": "down", "report": null});
        serde_json::from_value(serde_json::json!({
            "name": "a-request-placed-nowhere",
            "matcher": "tokens",
            "config": {
                "cache_threshold": 0.3,
                "balance_abs_threshold": 64,
                "balance_rel_threshold": 1.5,
                "block_size": 16,
                "balance_token_usage_threshold": 1.0,
                "overload_token_usage_threshold": 1.0
            },
            "workers": [down, down, down],
            "steps": steps,
            "outcome": outcome
        }))
        .expect("a row of the sheet's shape")
    };
    let pick = serde_json::json!({"pick": {"prompt": [[1000, 32]], "tried": []}});
    let refused = |row: &Row| match replay(row) {
        Replayed::Refused(why) => why,
        Replayed::Ran(outcome) => panic!("the row ran: {outcome:?}"),
    };

    let ended = row(
        serde_json::json!([pick, {"complete": 0}]),
        serde_json::json!({"sequence": [4]}),
    );
    assert!(refused(&ended).contains("pick 0"), "{}", refused(&ended));
    let early = row(
        serde_json::json!([{"complete": 1}, pick]),
        serde_json::json!({"sequence": [4]}),
    );
    assert!(refused(&early).contains("pick 1"), "{}", refused(&early));

    let drawn = row(
        serde_json::json!([pick, {"states": ["free", "free", "free"]}, pick]),
        serde_json::json!({"counts": {"draws": 6, "counts": [2, 2, 2]}}),
    );
    match replay(&drawn) {
        Replayed::Ran(Outcome::Sequence(picked)) => {
            assert!(picked[0] >= 3 && picked[1] < 3, "{picked:?}");
        }
        Replayed::Ran(outcome) => panic!("the draws were counted: {outcome:?}"),
        Replayed::Refused(why) => panic!("{why}"),
    }
}

#[test]
fn fresh_backend_queue_spills_a_prefix_hit_without_local_requests() {
    let idle = Report {
        dp_rank_count: None,
        running: 0,
        queued: 0,
        resident_tokens: None,
        waiting_tokens: 0,
        throughput: 0,
        kv_usage_permille: 100,
    };
    // One queued request cannot trip the count gate. Its uncached work can.
    let short_queue = Report { queued: 1, ..idle };
    let long_queue = Report {
        waiting_tokens: 8 * 1024,
        ..short_queue
    };
    let unmeasured_queue = Report {
        queued: 100,
        ..idle
    };
    let queue_free_but_running = Report { running: 1, ..idle };
    let partial_idle = Report {
        dp_rank_count: Some(2),
        ..idle
    };
    let prompt = vec![[1000, 64]];
    for (case, reports, expected) in [
        ("healthy hit", [Some(idle), Some(idle)], 0usize),
        ("missing reports", [None, None], 0),
        (
            "same queue depth, little work",
            [Some(short_queue), Some(idle)],
            0,
        ),
        (
            "partial peer is not an idle baseline",
            [Some(long_queue), Some(partial_idle)],
            0,
        ),
        (
            "depth without known uncached work",
            [Some(unmeasured_queue), Some(idle)],
            0,
        ),
        (
            "existing local-count decision",
            [Some(long_queue), Some(idle)],
            0,
        ),
        (
            "queue-free peer still running",
            [Some(long_queue), Some(queue_free_but_running)],
            0,
        ),
        ("external queue", [Some(long_queue), Some(idle)], 1),
    ] {
        let pick = |tried| Step::Pick {
            prompt: prompt.clone(),
            tried,
        };
        let mut row = Row {
            name: case.to_owned(),
            matcher: Matcher::Events,
            config: Config {
                selection_accounting_ttl_ms: 1000,
                ..NAMED
            },
            workers: reports
                .into_iter()
                .enumerate()
                .map(|(worker, report)| WorkerState {
                    in_flight: u32::from(worker == 0 && case == "existing local-count decision"),
                    state: State::Free,
                    report,
                })
                .collect(),
            steps: vec![
                Step::Stored {
                    worker: 0,
                    prompt: prompt.clone(),
                },
                pick(Vec::new()),
            ],
            outcome: Outcome::Sequence(vec![expected]),
        };
        let spec = row.spec().expect("valid cache-aware policy");
        if case == "external queue" {
            // Under the exact same report, each worker remains selectable when
            // the other was tried. The preference is not a hard exclusion.
            for eligible in 0..2 {
                row.steps[1] = pick(vec![1 - eligible]);
                assert_eq!(
                    run(&row, &spec, 0).expect("one placement"),
                    [eligible],
                    "worker {eligible} must still be eligible"
                );
            }
            row.steps[1] = pick(Vec::new());
            check_backlog_load_contract(&row);
        }
        assert_eq!(
            run(&row, &spec, 0).expect("one placement"),
            [expected],
            "{case}"
        );
    }
}

/// Compare the same two reports and held prefix with the actual preset and
/// with the prefix stage paired only with a local counts stage.
fn check_backlog_load_contract(row: &Row) {
    let pick = |document: &PolicySpec, watched| {
        accounted::run_report_source(row, document, 0, watched).expect("one placement")
    };
    let stock = PolicySpec::preset(POLICY).expect("the stock preset");
    assert_eq!(pick(&stock, true), [1], "stock reads its reported backlog");
    let mut renamed = stock.clone();
    let profile = renamed.profiles.remove(POLICY).expect("the stock profile");
    renamed.profiles.insert("renamed".into(), profile);
    renamed.bindings[0].profile = Some(ProfileNames::One("renamed".into()));
    let saved = serde_json::to_string(&renamed).expect("save the composition");
    let reloaded = serde_json::from_str(&saved).expect("reload the composition");
    assert_eq!(
        pick(&reloaded, true),
        [1],
        "the composition survives rename and reload"
    );

    let mut cheap = stock;
    let profile = cheap.profiles.get_mut(POLICY).expect("the profile");
    profile.score = vec!["prefix-affinity".into(), "least-requests".into()];
    let needs_loads = |spec: &PolicySpec| {
        AppliedSpec::validate(spec)
            .expect("valid document")
            .needs()
            .loads
    };
    assert!(!needs_loads(&cheap));
    assert_eq!(
        pick(&cheap, true),
        [0],
        "cheap profile with a watched snapshot"
    );
    assert_eq!(
        pick(&cheap, false),
        [0],
        "even when the request supplies the snapshot"
    );

    let other = PolicySpec::preset("least_load").expect("a report-reading profile");
    cheap.profiles.extend(other.profiles);
    let mut binding: BindingSpec = other.bindings[0].clone();
    binding.matcher.model = "unrelated".into();
    cheap.bindings.insert(0, binding);
    assert!(needs_loads(&cheap));
    assert_eq!(
        pick(&cheap, true),
        [0],
        "another binding reads the reports, not this scorer"
    );
}
