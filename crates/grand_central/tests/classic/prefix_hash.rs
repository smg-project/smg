//! Classic prefix hash replay. Each `[first, count]` describes consecutive token IDs.
//! For a prompt key the gateway policy hashes the full prefix at the chosen depth.
//! Like the gateway host, the replay hashes each block independently. The local ring
//! folds only whole blocks up to the chosen depth into the key.
//! See `APART` for exceptions to the recorded outcomes.
//!
//! A ring row lists workers in the recorded ring order for its request. On rows without
//! levels, the local replay keeps that order if the request lacks both a key and a whole block.
//! [`replay_on_a_lent_ring`] also checks step rows that locate every request.
//!
//! On an idle pool, count prompt pairs placed together, then apart.
//! Spreads list counts per worker, largest first.

use serde::Deserialize;
use smg_grand_central::{
    document::PolicySpec,
    engine::{
        fingerprint, Candidate, Constraints, Engine, HashKind, Identity, PoolFacts, RequestFacts,
        Scratch, WorkerId,
    },
    policies::consistent_hashing::LentRing,
};

use crate::{same_outcome, Outcome};

pub const POLICY: &str = "prefix_hash";

/// The view's default block size, in tokens for IDs or characters for text.
const BLOCK: usize = 16;

/// Without a draw, fresh engines with different seeds must give the same sequence.
const RUNS: u32 = 32;

/// The policy's configuration, in the gateway's own spelling.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Config {
    prefix_token_count: u32,
    load_factor: f64,
    balance_abs_threshold: u32,
    /// Ascending token boundaries. An empty list uses `prefix_token_count` alone.
    #[serde(default)]
    cache_boundaries: Vec<u32>,
}

const DEFAULT: Config = Config {
    prefix_token_count: 256,
    load_factor: 1.25,
    balance_abs_threshold: 10,
    cache_boundaries: Vec::new(),
};

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    tokens: Option<Vec<[u32; 2]>>,
    #[serde(default)]
    text: Option<Vec<[u32; 2]>>,
    /// The workers an earlier attempt of the request already tried.
    #[serde(default)]
    tried: Vec<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Pick(Request),
    /// In-flight requests per worker until the next load update.
    Loads(Vec<u32>),
    /// Readiness per worker until the next readiness update.
    Ready(Vec<bool>),
}

/// Generated prompt IDs and twin substitutions must match the recorder's.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompts {
    count: u32,
    tokens: u32,
    #[serde(default)]
    differ_at: Option<u32>,
    #[serde(default)]
    text: bool,
}

/// Worker order for the request's prefix at a shallower boundary it reaches.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Level {
    boundary: u32,
    order: Vec<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    name: String,
    config: Config,
    #[serde(default)]
    ring: Option<Request>,
    #[serde(default)]
    levels: Vec<Level>,
    /// Initial in-flight requests per worker.
    workers: Vec<u32>,
    #[serde(default)]
    steps: Vec<Step>,
    #[serde(default)]
    prompts: Option<Prompts>,
    outcome: Outcome,
}

impl Config {
    /// Rows recorded with gateway defaults must test the preset's own settings unchanged.
    fn spec(&self) -> PolicySpec {
        let preset = PolicySpec::preset(POLICY).expect("the preset's form");
        if *self == DEFAULT {
            return preset;
        }
        let mut document = serde_json::to_value(preset).expect("the preset serializes");
        document["view"]["boundaries"] = self.cache_boundaries.clone().into();
        let stage = &mut document["profiles"][POLICY]["score"][0]["consistent-hash"];
        stage["prefix_tokens"] = self.prefix_token_count.into();
        stage["bounded_load"] = serde_json::json!({
            "factor": self.load_factor,
            "abs_margin": self.balance_abs_threshold,
        });
        serde_json::from_value(document).expect("the preset with the row's numbers")
    }
}

fn ids(runs: &[[u32; 2]]) -> Vec<u32> {
    runs.iter()
        .flat_map(|&[first, count]| first..first + count)
        .collect()
}

fn blocks(bytes: &[u8], block: usize) -> Vec<u64> {
    bytes.chunks_exact(block).map(fingerprint).collect()
}

#[derive(Clone)]
struct Hashed {
    key: Option<String>,
    hashes: Vec<u64>,
    kind: HashKind,
    tokens: u32,
    tried: Vec<usize>,
    places: Vec<u64>,
}

impl Hashed {
    fn of_tokens(ids: &[u32]) -> Self {
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        Self {
            key: None,
            hashes: blocks(&bytes, 4 * BLOCK),
            kind: HashKind::Token,
            tokens: ids.len() as u32,
            tried: Vec::new(),
            places: Vec::new(),
        }
    }

    /// Each ID in the text fixtures occupies four hex digits.
    fn of_text(ids: &[u32]) -> Self {
        let text: String = ids.iter().map(|id| format!("{id:04x}")).collect();
        Self {
            key: None,
            hashes: blocks(text.as_bytes(), BLOCK),
            kind: HashKind::Text,
            tokens: ids.len() as u32,
            tried: Vec::new(),
            places: Vec::new(),
        }
    }

    fn of(request: &Request) -> Self {
        let hashed = match (&request.tokens, &request.text) {
            (Some(runs), _) => Self::of_tokens(&ids(runs)),
            (None, Some(runs)) => Self::of_text(&ids(runs)),
            (None, None) => Self::of_tokens(&[]),
        };
        Self {
            key: request.key.clone(),
            tried: request.tried.clone(),
            ..hashed
        }
    }

    fn keyed(&self) -> bool {
        self.key.is_some() || !self.hashes.is_empty()
    }
}

fn address(i: usize) -> String {
    format!("worker-{i}")
}

/// Position `n` walks workers in the gateway's recorded order `n`.
#[derive(Debug)]
struct ByOrders(Vec<Vec<usize>>);

impl LentRing for ByOrders {
    fn position(&self, _: &str) -> u64 {
        0
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        let order = self.0.get(position as usize).map_or(&[][..], Vec::as_slice);
        let _ = order.iter().any(|&i| take(&address(i)));
    }
}

/// `places[i]` maps worker `i` in the row to its position in the replay pool.
struct Bed {
    engine: Engine,
    pool: Vec<Candidate>,
    places: Vec<usize>,
    lent: Option<ByOrders>,
    scratch: Scratch,
    seed: u64,
}

impl Bed {
    /// `run` separates the seeds of successive runs of the same row.
    fn new(config: &Config, loads: &[u32], places: &[usize], run: u32) -> Result<Self, String> {
        assert_eq!(places.len(), loads.len(), "a place of every worker");
        let engine = config.spec().validate().map_err(|err| err.to_string())?;
        let pool = (0..loads.len())
            .map(|i| {
                let mut row = Candidate::default();
                row.position = i as u32;
                row.id = WorkerId(1_000 + i as u64);
                row.key = 1_000 + i as u32;
                row.health.healthy = true;
                row
            })
            .collect();
        let mut bed = Self {
            engine,
            pool,
            places: places.to_vec(),
            lent: None,
            scratch: Scratch::new(),
            seed: u64::from(run) * 1_000_000,
        };
        bed.loads(loads);
        Ok(bed)
    }

    /// Worker IDs must match the addresses returned by the lent ring.
    fn lend(mut self, ring: ByOrders) -> Self {
        for row in &mut self.pool {
            row.id = WorkerId::from_address(&address(row.position as usize));
        }
        self.lent = Some(ring);
        self
    }

    fn loads(&mut self, loads: &[u32]) {
        assert_eq!(loads.len(), self.pool.len(), "a load of every worker");
        for (&place, &load) in self.places.iter().zip(loads) {
            self.pool[place].in_flight = load;
        }
    }

    fn ready(&mut self, ready: &[bool]) {
        assert_eq!(ready.len(), self.pool.len(), "a word on every worker");
        for (&place, &ready) in self.places.iter().zip(ready) {
            self.pool[place].health.healthy = ready;
        }
    }

    /// Return the first target's index in the row's worker order.
    fn place(&mut self, request: &Hashed) -> usize {
        self.seed += 1;
        let tried: Vec<WorkerId> = request
            .tried
            .iter()
            .map(|&i| self.pool[self.places[i]].id)
            .collect();
        let ring = self.lent.as_ref().map(|ring| ring as &dyn LentRing);
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.session_key = request
            .key
            .as_deref()
            .map_or(Identity::NONE, Identity::plain);
        facts.prompt_tokens = request.tokens;
        // On a lent ring the caller supplies positions instead of block hashes.
        facts.block_hashes = if ring.is_some() { &[] } else { &request.hashes };
        facts.hash_kind = request.kind;
        facts.tried = &tried;
        facts.seed = self.seed;
        facts.ring = ring;
        facts.ring_positions = &request.places;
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
        let target = *decision
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target");
        self.places
            .iter()
            .position(|&place| place == target.position as usize)
            .expect("a worker of the row")
    }
}

fn in_order(workers: usize) -> Vec<usize> {
    (0..workers).collect()
}

/// Match the recorder's method for finding ring order. Start with all workers ready
/// and idle, then mark each winner down for the remaining picks.
fn ring_order(config: &Config, workers: usize, request: &Hashed) -> Result<Vec<usize>, String> {
    let mut order: Vec<usize> = Vec::with_capacity(workers);
    while order.len() < workers {
        let mut bed = Bed::new(config, &vec![0; workers], &in_order(workers), 0)?;
        let ready: Vec<bool> = (0..workers).map(|place| !order.contains(&place)).collect();
        bed.ready(&ready);
        let next = bed.place(request);
        assert!(
            !order.contains(&next),
            "the request's next member is a worker not yet placed, got {next}"
        );
        order.push(next);
    }
    Ok(order)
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

impl Row {
    fn places(&self) -> Result<(Vec<usize>, Option<Hashed>), String> {
        let workers = self.workers.len();
        match self.ring.as_ref().map(Hashed::of) {
            Some(_) if !self.levels.is_empty() => {
                let (own, places) = self.level_request()?;
                Ok((places, Some(own)))
            }
            Some(request) if request.keyed() => {
                Ok((ring_order(&self.config, workers, &request)?, None))
            }
            _ => Ok((in_order(workers), None)),
        }
    }

    /// The rings can order the same heads differently. Look for the first run of consecutive
    /// IDs of the recorded length that matches every shallower order relative to the deepest.
    fn level_request(&self) -> Result<(Hashed, Vec<usize>), String> {
        let workers = self.workers.len();
        let tokens = self
            .ring
            .as_ref()
            .and_then(|ring| ring.tokens.as_deref())
            .map_or(0, |runs| ids(runs).len() as u32);
        for i in 0..1_000u32 {
            let first = 3_000_000 + 1_000 * i;
            let prompt: Vec<u32> = (first..first + tokens).collect();
            let request = Hashed::of_tokens(&prompt);
            let places = ring_order(&self.config, workers, &request)?;
            let mut stands = true;
            for level in &self.levels {
                let head = prompt
                    .get(..level.boundary as usize)
                    .ok_or("a level past the row's request")?;
                let order: Vec<usize> =
                    ring_order(&self.config, workers, &Hashed::of_tokens(head))?
                        .iter()
                        .map(|worker| {
                            places
                                .iter()
                                .position(|place| place == worker)
                                .expect("a worker of the pool")
                        })
                        .collect();
                stands &= order == level.order;
            }
            if stands {
                return Ok((request, places));
            }
        }
        Err("no prompt among a thousand stands as the row's levels do".to_string())
    }

    /// Matching routing keys give position zero. With no key on either request, compare
    /// heads through `prefix_token_count`. Matching nonempty heads of the same kind give
    /// zero and the level positions. As in classic, a request with neither key nor head
    /// has nothing to hash (an empty vector).
    /// `None` means the row cannot locate the request.
    fn stands(&self, request: &Request) -> Option<Vec<u64>> {
        let head = |request: &Request| {
            let (runs, text) = match (&request.tokens, &request.text) {
                (Some(runs), _) => (runs, false),
                (None, Some(runs)) => (runs, true),
                (None, None) => return None,
            };
            let mut ids = ids(runs);
            ids.truncate(self.config.prefix_token_count as usize);
            (!ids.is_empty()).then_some((ids, text))
        };
        if request.key.is_none() && head(request).is_none() {
            return Some(Vec::new());
        }
        let ring = self.ring.as_ref()?;
        if request.key.is_some() {
            return (request.key == ring.key).then(|| vec![0]);
        }
        (ring.key.is_none() && head(request) == head(ring))
            .then(|| (0..=self.levels.len() as u64).collect())
    }

    /// On the local ring, `own` substitutes for the level row's ring request alone.
    fn run(
        &self,
        places: &[usize],
        own: Option<&Hashed>,
        run: u32,
        lent: bool,
    ) -> Result<Vec<usize>, String> {
        let mut bed = Bed::new(&self.config, &self.workers, places, run)?;
        if lent {
            let levels = self.levels.iter().map(|level| level.order.clone());
            let orders = std::iter::once(places.to_vec()).chain(levels);
            bed = bed.lend(ByOrders(orders.collect()));
        }
        let mut answers = Vec::new();
        for step in &self.steps {
            match step {
                Step::Pick(request) => {
                    let mut hashed = match own {
                        Some(own) if Some(request) == self.ring.as_ref() => own.clone(),
                        _ => Hashed::of(request),
                    };
                    if lent {
                        hashed.places = self.stands(request).unwrap_or_default();
                    }
                    answers.push(bed.place(&hashed));
                }
                Step::Loads(loads) => bed.loads(loads),
                Step::Ready(ready) => bed.ready(ready),
            }
        }
        Ok(answers)
    }

    /// If sequences differ, count final picks so the result cannot match a recorded sequence.
    fn sequence(&self, lent: bool) -> Result<Outcome, String> {
        let (places, own) = if lent {
            (in_order(self.workers.len()), None)
        } else {
            self.places()?
        };
        let first = self.run(&places, own.as_ref(), 0, lent)?;
        let mut counts = vec![0u32; self.workers.len()];
        let mut one = true;
        for run in 0..RUNS {
            let answers = self.run(&places, own.as_ref(), run, lent)?;
            one &= answers == first;
            if let Some(&last) = answers.last() {
                counts[last] += 1;
            }
        }
        Ok(if one {
            Outcome::Sequence(first)
        } else {
            Outcome::Counts {
                draws: RUNS,
                counts,
            }
        })
    }

    fn counted(&self, prompts: Prompts) -> Result<Outcome, String> {
        let workers = self.workers.len();
        let mut bed = Bed::new(&self.config, &self.workers, &in_order(workers), 0)?;
        let mut place = |ids: &[u32]| {
            bed.place(&if prompts.text {
                Hashed::of_text(ids)
            } else {
                Hashed::of_tokens(ids)
            })
        };
        let counts = match prompts.differ_at {
            Some(differ_at) => {
                let together = (0..prompts.count)
                    .filter(|&i| place(&prompts.prompt(i)) == place(&prompts.twin(i, differ_at)))
                    .count() as u32;
                vec![together, prompts.count - together]
            }
            None => {
                let mut counts = vec![0u32; workers];
                for i in 0..prompts.count {
                    counts[place(&prompts.prompt(i))] += 1;
                }
                counts.sort_unstable_by(|a, b| b.cmp(a));
                counts
            }
        };
        Ok(Outcome::Counts {
            draws: prompts.count,
            counts,
        })
    }
}

impl Row {
    fn replay(&self) -> Result<Outcome, String> {
        match self.prompts {
            Some(prompts) => self.counted(prompts),
            None => self.sequence(false),
        }
    }

    fn on_a_lent_ring(&self) -> Option<Result<Outcome, String>> {
        let stated = self.steps.iter().all(|step| match step {
            Step::Pick(request) => self.stands(request).is_some(),
            Step::Loads(_) | Step::Ready(_) => true,
        });
        (self.prompts.is_none() && stated).then(|| self.sequence(true))
    }
}

#[derive(Debug)]
enum Here {
    Sequence(&'static [usize]),
    Counts(&'static [u32]),
}

impl Here {
    fn is(&self, outcome: &Outcome) -> bool {
        match (self, outcome) {
            (Self::Sequence(here), Outcome::Sequence(picks)) => picks == here,
            (Self::Counts(here), Outcome::Counts { counts, .. }) => counts == here,
            _ => false,
        }
    }
}

/// An exception must match `here`. Matching the recording makes the entry stale and
/// also fails the replay.
struct Apart {
    row: &'static str,
    here: Here,
    rule: &'static str,
}

/// On the local ring a prompt shorter than one block has no prefix key.
/// Without a routing key it falls back to the worker with the fewest requests.
const APART: &[Apart] = &[
    Apart {
        row: "a-ten-token-prompt-keeps-its-key-s-worker-over-the-fewest-requests",
        here: Here::Sequence(&[1, 1]),
        rule: "a request under one block carries no hash, so it has no key",
    },
    Apart {
        row: "the-last-token-of-a-prompt-under-256-tokens-is-in-the-key",
        here: Here::Counts(&[64, 0]),
        rule: "a key folds whole blocks, so the tokens past the last whole block are outside it",
    },
];

fn held(name: &str, recorded: &Outcome, here: &Outcome) -> Option<String> {
    let same = same_outcome(recorded, here);
    match APART.iter().find(|apart| apart.row == name) {
        None => (!same).then(|| format!("recorded {recorded:?}, replayed {here:?}")),
        Some(apart) if same => Some(format!(
            "it replays as recorded now ({}): take the row out of APART",
            apart.rule
        )),
        Some(apart) => (!apart.here.is(here)).then(|| {
            format!(
                "recorded {recorded:?}, apart by its entry {:?}, replayed {here:?}",
                apart.here
            )
        }),
    }
}

#[derive(Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

pub fn replay_rows(text: &str, source: &str) -> (usize, Vec<String>) {
    let sheet: Sheet = match serde_json::from_str(text) {
        Ok(sheet) => sheet,
        Err(err) => {
            return (
                0,
                vec![format!("{source} is not a sheet of {POLICY} rows: {err}")],
            )
        }
    };
    let defects = sheet
        .rows
        .iter()
        .filter_map(|row| {
            let why = match row.replay() {
                Ok(here) => held(&row.name, &row.outcome, &here),
                Err(why) => Some(format!("refused here: {why}")),
            };
            why.map(|why| format!("{source}: {}: {why}", row.name))
        })
        .collect();
    (sheet.rows.len(), defects)
}

/// Replay step rows where `Row::stands` can locate every request. The caller supplies
/// positions regardless of prompt length, so `APART` grants no exceptions here.
/// Return the number replayed and any defects.
pub fn replay_on_a_lent_ring(text: &str) -> (usize, Vec<String>) {
    let sheet: Sheet = serde_json::from_str(text).expect("a sheet of these rows");
    let replayed: Vec<(&Row, Result<Outcome, String>)> = sheet
        .rows
        .iter()
        .filter_map(|row| Some((row, row.on_a_lent_ring()?)))
        .collect();
    let defects = replayed.iter().filter_map(|(row, here)| match here {
        Ok(here) if same_outcome(&row.outcome, here) => None,
        Ok(here) => Some(format!(
            "{}: recorded {:?}, replayed {here:?}",
            row.name, row.outcome
        )),
        Err(why) => Some(format!("{}: refused here: {why}", row.name)),
    });
    (replayed.len(), defects.collect())
}

/// Through `InProcess::place` the caller lends the ring without stating positions.
/// The engine cuts the heads and asks the lender for their positions.
#[cfg(feature = "in-process")]
pub mod through_the_one_call {
    use std::sync::Arc;

    use openai_protocol::worker::WorkerStatus;
    use smg_grand_central::{
        document::AppliedSpec,
        engine::{HeaderRead, InProcess, LentList, ListCell, PlaceRequest, WorkerId, WorkerLists},
        policies::consistent_hashing::{Head, LentRing},
    };
    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    use super::{ids, in_order, same_outcome, Outcome, Request, Row, Sheet, Step};

    const MODEL: &str = "m";

    fn url(i: usize) -> String {
        format!("http://worker-{i}:8000")
    }

    fn spelled(ids: &[u32]) -> String {
        ids.iter().map(|id| format!("{id:04x}")).collect()
    }

    #[derive(Debug)]
    enum Kept {
        Tokens(Vec<u32>),
        Text(String),
    }

    /// Each requested head must occur in `heads`. Its index selects the corresponding
    /// recorded worker order in `orders`.
    #[derive(Debug)]
    struct Lender {
        heads: Vec<Kept>,
        orders: Vec<Vec<usize>>,
    }

    impl LentRing for Lender {
        // Prefix lookups must use `head_position`. No worker is reachable from this position.
        fn position(&self, _: &str) -> u64 {
            u64::MAX
        }

        fn head_position(&self, head: Head<'_>) -> Option<u64> {
            let stands = |kept: &Kept| match (kept, head) {
                (Kept::Tokens(kept), Head::Tokens(ids)) => kept == ids,
                (Kept::Text(kept), Head::Text(text)) => kept == text,
                _ => false,
            };
            let at = self.heads.iter().position(stands);
            Some(at.expect("a head the row places") as u64)
        }

        fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
            let order = self.orders.get(position as usize);
            let _ = order.is_some_and(|order| order.iter().any(|&i| take(&url(i))));
        }
    }

    impl Row {
        /// Keep a routing key whole. Otherwise a nonempty list of token runs takes precedence
        /// over text, including when choosing the depth in `lender`.
        fn kept(request: &Request, tokens: usize) -> Option<Kept> {
            if let Some(key) = &request.key {
                return Some(Kept::Text(key.clone()));
            }
            let cut = |runs: &[[u32; 2]]| {
                let mut ids = ids(runs);
                ids.truncate(tokens);
                ids
            };
            let ids_stated = |runs: &&Vec<[u32; 2]>| !runs.is_empty();
            match (request.tokens.as_ref().filter(ids_stated), &request.text) {
                (Some(runs), _) => Some(Kept::Tokens(cut(runs))),
                (None, Some(runs)) => Some(Kept::Text(spelled(&cut(runs)))),
                (None, None) => None,
            }
        }

        /// Position zero uses row order at the deepest boundary reached, or at the configured
        /// prefix depth if none is reached. Shallower levels follow in recorded order.
        fn lender(&self) -> Lender {
            let mut heads = Vec::new();
            if let Some(ring) = &self.ring {
                let stated = ring.tokens.as_ref().filter(|runs| !runs.is_empty());
                let runs = stated.or(ring.text.as_ref());
                let length = runs.map_or(0, |runs| ids(runs).len());
                let reached = |&&at: &&u32| at as usize <= length;
                let boundaries = self.config.cache_boundaries.iter();
                let deepest = boundaries.filter(reached).max();
                let depth = deepest.unwrap_or(&self.config.prefix_token_count);
                heads.extend(Self::kept(ring, *depth as usize));
                for level in &self.levels {
                    heads.extend(Self::kept(ring, level.boundary as usize));
                }
            }
            let levels = self.levels.iter().map(|level| level.order.clone());
            let orders = std::iter::once(in_order(self.workers.len())).chain(levels);
            Lender {
                heads,
                orders: orders.collect(),
            }
        }

        fn through(&self) -> Result<Vec<usize>, String> {
            let spec = AppliedSpec::validate(&self.config.spec()).map_err(|err| err.to_string())?;
            // An engine as its host holds it: for the life of the process.
            let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
            let list: Arc<[Arc<dyn Worker>]> = (0..self.workers.len())
                .map(|i| ready_worker(&url(i), MODEL))
                .collect();
            // The list as its host lends it: with the cell it keeps beside it.
            let cell = ListCell::default();
            let members = LentList::of(&list, &cell);
            let hold = |loads: &[u32]| {
                for (worker, &load) in list.iter().zip(loads) {
                    while worker.load() < load as usize {
                        worker.increment_load();
                    }
                    while worker.load() > load as usize {
                        worker.decrement_load();
                    }
                }
            };
            hold(&self.workers);
            let lender = self.lender();
            let mut answers = Vec::new();
            for step in &self.steps {
                let request = match step {
                    Step::Pick(request) => request,
                    Step::Loads(loads) => {
                        hold(loads);
                        continue;
                    }
                    Step::Ready(ready) => {
                        for (worker, &ready) in list.iter().zip(ready) {
                            worker.set_status(if ready {
                                WorkerStatus::Ready
                            } else {
                                WorkerStatus::NotReady
                            });
                        }
                        continue;
                    }
                };
                let tokens = request.tokens.as_deref().map(ids);
                let text = request.text.as_deref().map(|runs| spelled(&ids(runs)));
                let keyed = request
                    .key
                    .as_deref()
                    .map(|key| [("x-smg-routing-key", key)]);
                let headers: &dyn HeaderRead = keyed.as_ref().map_or(&(), |keyed| keyed);
                let tried = request
                    .tried
                    .iter()
                    .map(|&i| WorkerId::from_address(&url(i)));
                let tried: Vec<WorkerId> = tried.collect();
                let mut asked = PlaceRequest::of(MODEL, WorkerLists::Single(members));
                asked.prompt.tokens = tokens.as_deref();
                asked.prompt.text = text.as_deref();
                asked.headers = headers;
                asked.tried = &tried;
                asked.ring = Some(&lender);
                let placement = engine.place(&asked).map_err(|why| format!("{why:?}"))?;
                let went = |held: &Arc<dyn Worker>| Arc::ptr_eq(held, &placement.worker);
                answers.push(list.iter().position(went).expect("a worker of the row"));
            }
            Ok(answers)
        }
    }

    /// Rows eligible for `replay_on_a_lent_ring` must match the recording on all four attempts.
    pub fn replay(text: &str) -> (usize, Vec<String>) {
        let sheet: Sheet = serde_json::from_str(text).expect("a sheet of these rows");
        let stated = |row: &&Row| row.on_a_lent_ring().is_some();
        let rows: Vec<&Row> = sheet.rows.iter().filter(stated).collect();
        let defect = |row: &&Row| {
            (0..4).find_map(|_| match row.through() {
                Ok(picks) if same_outcome(&row.outcome, &Outcome::Sequence(picks.clone())) => None,
                Ok(picks) => Some(format!(
                    "{}: recorded {:?}, through the one call {picks:?}",
                    row.name, row.outcome
                )),
                Err(why) => Some(format!("{}: refused here: {why}", row.name)),
            })
        };
        (rows.len(), rows.iter().filter_map(defect).collect())
    }
}

/// Include each row kind and every `APART` case so exceptions run even without a sheet.
pub const INLINE: &str = r#"{
  "recorded_from": "d92647556e91a3601ef647f12ae5784df2080dc3",
  "policy": "prefix_hash",
  "rows": [
    {
      "name": "a-prompt-lands-on-its-key-s-worker-every-time",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [0, 0, 0, 0],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}},
        {"pick": {"tokens": [[100, 256], [9000, 44]]}},
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [0, 0, 0]}
    },
    {
      "name": "prompts-that-share-their-first-256-tokens-land-together",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [0, 0, 0, 0],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}},
        {"pick": {"tokens": [[100, 256], [9500, 300]]}}
      ],
      "outcome": {"sequence": [0, 0]}
    },
    {
      "name": "texts-that-share-their-first-1024-characters-land-together",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"text": [[100, 256], [9000, 44]]},
      "workers": [0, 0, 0, 0],
      "steps": [
        {"pick": {"text": [[100, 256], [9000, 44]]}},
        {"pick": {"text": [[100, 256], [9500, 300]]}}
      ],
      "outcome": {"sequence": [0, 0]}
    },
    {
      "name": "a-routing-key-leads-the-prompt",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"key": "k1"},
      "workers": [0, 0, 0, 0],
      "steps": [
        {"pick": {"key": "k1", "tokens": [[100, 256], [9000, 44]]}},
        {"pick": {"key": "k1", "tokens": [[20000, 300]]}}
      ],
      "outcome": {"sequence": [0, 0]}
    },
    {
      "name": "a-key-whose-worker-is-down-passes-to-the-ring-s-next-member-and-returns",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [0, 0, 0, 0],
      "steps": [
        {"ready": [false, true, true, true]},
        {"pick": {"tokens": [[100, 256], [9000, 44]]}},
        {"ready": [true, true, true, true]},
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [1, 0]}
    },
    {
      "name": "a-ten-token-prompt-keeps-its-key-s-worker-over-the-fewest-requests",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"tokens": [[40000, 10]]},
      "workers": [3, 0, 1, 2],
      "steps": [
        {"pick": {"tokens": [[40000, 10]]}},
        {"pick": {"tokens": [[40000, 10]]}}
      ],
      "outcome": {"sequence": [0, 0]}
    },
    {
      "name": "a-passed-key-takes-the-fewest-requests-among-forty",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [50, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 3, 3],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [37]}
    },
    {
      "name": "an-owner-past-both-margins-passes-its-key-to-the-fewest-requests",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [140, 100, 110, 90],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [3]}
    },
    {
      "name": "a-passed-key-takes-the-fewest-requests-and-not-the-ring-s-next-member",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [30, 5, 2, 3],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [2]}
    },
    {
      "name": "an-owner-at-the-bound-keeps-its-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [14, 1, 0, 0],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [0]}
    },
    {
      "name": "the-request-being-placed-counts-in-the-mean",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [21, 0],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}},
        {"loads": [22, 0]},
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [0, 1]}
    },
    {
      "name": "the-two-margins-are-the-configuration-s",
      "config": {"prefix_token_count": 256, "load_factor": 2.0, "balance_abs_threshold": 4},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [14, 3, 4, 5],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [1]}
    },
    {
      "name": "an-owner-at-1-3-times-the-mean-keeps-its-key-under-a-factor-of-1-3",
      "config": {"prefix_token_count": 256, "load_factor": 1.3, "balance_abs_threshold": 10},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [52, 27],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}},
        {"loads": [53, 27]},
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [0, 1]}
    },
    {
      "name": "a-product-that-rounds-under-the-owner-s-count-passes-its-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.2, "balance_abs_threshold": 2},
      "ring": {"tokens": [[100, 256], [9000, 44]]},
      "workers": [14, 9, 11],
      "steps": [
        {"pick": {"tokens": [[100, 256], [9000, 44]]}}
      ],
      "outcome": {"sequence": [1]}
    },
    {
      "name": "a-request-with-nothing-to-hash-takes-the-fewest-requests",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "workers": [3, 1, 2, 5],
      "steps": [
        {"pick": {}}
      ],
      "outcome": {"sequence": [1]}
    },
    {
      "name": "the-256th-token-is-in-the-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "workers": [0, 0, 0, 0, 0, 0, 0, 0],
      "prompts": {"count": 64, "tokens": 300, "differ_at": 255},
      "outcome": {"counts": {"draws": 64, "counts": [15, 49]}}
    },
    {
      "name": "the-257th-token-is-outside-the-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "workers": [0, 0, 0, 0, 0, 0, 0, 0],
      "prompts": {"count": 64, "tokens": 300, "differ_at": 256},
      "outcome": {"counts": {"draws": 64, "counts": [64, 0]}}
    },
    {
      "name": "the-256th-token-of-a-text-is-in-the-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "workers": [0, 0, 0, 0, 0, 0, 0, 0],
      "prompts": {"count": 64, "tokens": 300, "differ_at": 255, "text": true},
      "outcome": {"counts": {"draws": 64, "counts": [13, 51]}}
    },
    {
      "name": "the-257th-token-of-a-text-is-outside-the-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "workers": [0, 0, 0, 0, 0, 0, 0, 0],
      "prompts": {"count": 64, "tokens": 300, "differ_at": 256, "text": true},
      "outcome": {"counts": {"draws": 64, "counts": [64, 0]}}
    },
    {
      "name": "the-last-token-of-a-prompt-under-256-tokens-is-in-the-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "workers": [0, 0, 0, 0, 0, 0, 0, 0],
      "prompts": {"count": 64, "tokens": 100, "differ_at": 99},
      "outcome": {"counts": {"draws": 64, "counts": [6, 58]}}
    },
    {
      "name": "two-thousand-prompts-spread-over-eight-workers",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10},
      "workers": [0, 0, 0, 0, 0, 0, 0, 0],
      "prompts": {"count": 2000, "tokens": 300},
      "outcome": {"counts": {"draws": 2000, "counts": [311, 276, 272, 243, 239, 229, 224, 206]}}
    },
    {
      "name": "under-boundaries-a-worker-under-the-bound-keeps-the-deepest-boundary-s-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10, "cache_boundaries": [64, 256]},
      "ring": {"tokens": [[3059000, 300]]},
      "levels": [{"boundary": 64, "order": [2, 0, 1, 3]}],
      "workers": [12, 0, 5, 1],
      "steps": [
        {"pick": {"tokens": [[3059000, 300]]}}
      ],
      "outcome": {"sequence": [0]}
    },
    {
      "name": "a-worker-past-the-bound-passes-the-key-to-the-next-boundary-s-worker",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10, "cache_boundaries": [64, 256]},
      "ring": {"tokens": [[3059000, 300]]},
      "levels": [{"boundary": 64, "order": [2, 0, 1, 3]}],
      "workers": [30, 0, 5, 1],
      "steps": [
        {"pick": {"tokens": [[3059000, 300]]}}
      ],
      "outcome": {"sequence": [2]}
    },
    {
      "name": "workers-past-the-bound-at-every-boundary-pass-the-key-to-the-fewest-requests",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10, "cache_boundaries": [64, 256]},
      "ring": {"tokens": [[3059000, 300]]},
      "levels": [{"boundary": 64, "order": [2, 0, 1, 3]}],
      "workers": [30, 3, 28, 0],
      "steps": [
        {"pick": {"tokens": [[3059000, 300]]}}
      ],
      "outcome": {"sequence": [3]}
    },
    {
      "name": "a-down-worker-at-the-next-boundary-hands-the-key-to-that-ring-s-next-member",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10, "cache_boundaries": [64, 256]},
      "ring": {"tokens": [[3017000, 300]]},
      "levels": [{"boundary": 64, "order": [2, 3, 0, 1]}],
      "workers": [30, 0, 5, 1],
      "steps": [
        {"ready": [true, true, false, true]},
        {"pick": {"tokens": [[3017000, 300]]}}
      ],
      "outcome": {"sequence": [3]}
    },
    {
      "name": "under-boundaries-the-64th-token-of-a-prompt-that-reaches-64-alone-is-in-the-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10, "cache_boundaries": [64, 256]},
      "workers": [0, 0, 0, 0, 0, 0, 0, 0],
      "prompts": {"count": 64, "tokens": 100, "differ_at": 63},
      "outcome": {"counts": {"draws": 64, "counts": [7, 57]}}
    },
    {
      "name": "under-boundaries-the-65th-token-of-a-prompt-that-reaches-64-alone-is-outside-the-key",
      "config": {"prefix_token_count": 256, "load_factor": 1.25, "balance_abs_threshold": 10, "cache_boundaries": [64, 256]},
      "workers": [0, 0, 0, 0, 0, 0, 0, 0],
      "prompts": {"count": 64, "tokens": 100, "differ_at": 64},
      "outcome": {"counts": {"draws": 64, "counts": [64, 0]}}
    },
    {
      "name": "a-prompt-that-reaches-a-boundary-is-not-keyed-at-the-one-depth",
      "config": {"prefix_token_count": 128, "load_factor": 1.25, "balance_abs_threshold": 10, "cache_boundaries": [64, 256]},
      "workers": [0, 0, 0, 0, 0, 0, 0, 0],
      "prompts": {"count": 64, "tokens": 300, "differ_at": 200},
      "outcome": {"counts": {"draws": 64, "counts": [9, 55]}}
    }
  ]
}"#;

mod tests {
    use serde_json::{json, Value};

    use super::{replay_rows, Here, APART, INLINE, POLICY};

    fn alone(row: &Value) -> Vec<String> {
        let sheet = json!({ "recorded_from": "a commit", "policy": POLICY, "rows": [row] });
        replay_rows(&sheet.to_string(), "a sheet").1
    }

    #[test]
    fn a_row_decided_apart_is_held_to_its_entry_until_it_replays() {
        let sheet: Value = serde_json::from_str(INLINE).expect("the inline sheet");
        let rows = sheet["rows"].as_array().expect("its rows");
        for apart in APART {
            let row = rows
                .iter()
                .find(|row| row["name"] == apart.row)
                .unwrap_or_else(|| panic!("{} is no inline row", apart.row));
            assert_eq!(alone(row), Vec::<String>::new(), "{}", apart.row);
            let mut as_here = row.clone();
            as_here["outcome"] = match apart.here {
                Here::Sequence(picks) => json!({ "sequence": picks }),
                Here::Counts(counts) => {
                    json!({ "counts": { "draws": counts.iter().sum::<u32>(), "counts": counts } })
                }
            };
            let defects = alone(&as_here);
            assert!(
                matches!(defects.as_slice(), [one]
                    if one.contains("take the row out of APART") && one.contains(apart.rule)),
                "{}: {defects:#?}",
                apart.row
            );
        }
    }

    #[test]
    fn a_row_no_entry_names_is_held_to_what_was_recorded() {
        let sheet: Value = serde_json::from_str(INLINE).expect("the inline sheet");
        let mut row = sheet["rows"][0].clone();
        assert_eq!(alone(&row), Vec::<String>::new());
        row["outcome"] = json!({ "sequence": [1, 0, 0] });
        let defects = alone(&row);
        assert!(
            matches!(defects.as_slice(), [one] if one.contains("recorded Sequence([1, 0, 0])")),
            "{defects:#?}"
        );
    }
}
