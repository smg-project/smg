//! The engine against a reference engine written for clarity, not speed: a
//! profile's filters, then the weighted sum of its scorers, then its picker.
//! Specs, pools and requests are generated from fixed seeds.
//!
//! `best` picks a row the reference scores best, `count-first` the best of
//! the survivors with the fewest requests in flight, `passthrough` the first
//! survivor, and `round-robin` each survivor once a row over a whole cycle.
//! Every target of a drawn picker is a survivor, named once, and a two-draw
//! picker names both its draws, the better first. Where the hard filters
//! keep a row only once a veto is lifted, every picker takes a row with the
//! fewest requests in flight.
//!
//! The scorers are those that read a row's count and report alone. The
//! generated values are small multiples of powers of two, so the engine's
//! costs equal the reference's exactly; only the scores' rounding differs.
#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use std::fmt;

use serde_json::{json, Map, Value};
use smg_grand_central::{
    document::PolicySpec,
    engine::{
        Candidate, Constraints, Decision, Engine, LoadRow, PoolFacts, RequestFacts, Role, Scratch,
        WorkerId,
    },
};

const CASES: u64 = 1_000;

const CLOCK_MICROS: u64 = 1_000_000;

/// The engine's mean prompt for a request of unknown size.
const MEAN_PREFILL_TOKENS: f64 = 1024.0;

/// The tie band of a scorer whose values are exact (`TieBand::NORMALIZED`).
const EXACT_BAND: f64 = 1e-6;

/// How far the engine's `f32` sums may stray from these `f64` ones.
const ROUNDING: f64 = 1e-5;

/// SplitMix64: a fixed stream per case, so a failure names its case.
struct Generator(u64);

impl Generator {
    /// Seeded by a draw, so no case's stream is a shifted copy of another's.
    fn new(case: u64, picker: Picker) -> Self {
        let mut start = Self(case ^ ((picker as u64) << 32));
        Self(start.next())
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn up_to(&mut self, most: u32) -> u32 {
        (self.next() % (u64::from(most) + 1)) as u32
    }

    fn one_in(&mut self, of: u64) -> bool {
        self.next().is_multiple_of(of)
    }

    fn one_of<T: Copy>(&mut self, items: &[T]) -> T {
        items[(self.next() % items.len() as u64) as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Filter {
    Healthy,
    NotOverloaded,
    HasCapacity,
    HasRoom,
}

impl Filter {
    const ALL: [Self; 4] = [
        Self::Healthy,
        Self::NotOverloaded,
        Self::HasCapacity,
        Self::HasRoom,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::NotOverloaded => "not-overloaded",
            Self::HasCapacity => "has-capacity",
            Self::HasRoom => "has-room",
        }
    }

    fn keeps(self, row: &Candidate, lifted: Lifted) -> bool {
        let health = row.health;
        match self {
            Self::Healthy => {
                health.healthy
                    && !health.breaker_open
                    && (!health.stalled || lifted.stall)
                    && !health.draining
            }
            Self::NotOverloaded => !health.overloaded || lifted.overload,
            Self::HasCapacity => row.has_capacity && (!health.overloaded || lifted.overload),
            Self::HasRoom => row.has_room,
        }
    }

    /// A soft filter that would keep no row keeps every row.
    fn soft(self) -> bool {
        self == Self::HasRoom
    }
}

/// The vetoes a pass sets aside.
#[derive(Clone, Copy)]
struct Lifted {
    overload: bool,
    stall: bool,
}

impl Lifted {
    const NONE: Self = Self {
        overload: false,
        stall: false,
    };
}

/// A value `least-cost` sums.
#[derive(Clone, Copy, Debug)]
enum Term {
    InFlight,
    Running,
    Queued,
    KvUsage,
    ActiveKv,
    ResidentTokens,
    WaitingUncachedTokens,
}

impl Term {
    const ALL: [Self; 7] = [
        Self::InFlight,
        Self::Running,
        Self::Queued,
        Self::KvUsage,
        Self::ActiveKv,
        Self::ResidentTokens,
        Self::WaitingUncachedTokens,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::InFlight => "candidate.in_flight",
            Self::Running => "load.running",
            Self::Queued => "load.queued",
            Self::KvUsage => "load.kv_usage_permille",
            Self::ActiveKv => "load.active_kv_permille",
            Self::ResidentTokens => "load.resident_tokens",
            Self::WaitingUncachedTokens => "load.waiting_uncached_tokens",
        }
    }

    fn reads_report(self) -> bool {
        !matches!(self, Self::InFlight)
    }

    /// The row's value, `None` where the row lacks it.
    fn value(self, row: &Candidate) -> Option<f64> {
        let value = match self {
            Self::InFlight => row.in_flight,
            Self::Running => row.load?.running,
            Self::Queued => row.load?.queued,
            Self::KvUsage => u32::from(row.load?.kv_usage_permille),
            Self::ActiveKv => u32::from(row.load?.active_kv_permille),
            Self::ResidentTokens => {
                let report = row.load.filter(|report| report.resident_counted)?;
                report.resident_tokens
            }
            Self::WaitingUncachedTokens => {
                let report = row.load?;
                // A queue reported by its depth alone states no tokens.
                if report.waiting_uncached_tokens == 0 && report.queued != 0 {
                    return None;
                }
                report.waiting_uncached_tokens
            }
        };
        Some(f64::from(value))
    }
}

/// What `least-cost` charges a row that lacks a value.
#[derive(Clone, Copy, Debug)]
enum Unreported {
    MissingAsZero,
    /// The least complete cost, plus this much per request in flight.
    OverLeast(f64),
}

#[derive(Clone, Debug)]
enum Scorer {
    LeastRequests {
        weight: f64,
    },
    ResidentWork {
        weight: f64,
        request_tokens: u32,
    },
    LeastCost {
        weight: f64,
        terms: Vec<(Term, f64)>,
        absolute_margin: f64,
        relative_margin: f64,
        unreported: Unreported,
    },
}

impl Scorer {
    fn weight(&self) -> f64 {
        match *self {
            Self::LeastRequests { weight }
            | Self::ResidentWork { weight, .. }
            | Self::LeastCost { weight, .. } => weight,
        }
    }

    fn document(&self) -> Value {
        match self {
            Self::LeastRequests { weight } => json!({"least-requests": {"weight": weight}}),
            Self::ResidentWork {
                weight,
                request_tokens,
            } => json!({"resident-work": {"weight": weight, "request_tokens": request_tokens}}),
            Self::LeastCost {
                weight,
                terms,
                absolute_margin,
                relative_margin,
                unreported,
            } => {
                let named: Map<String, Value> = terms
                    .iter()
                    .map(|(term, coefficient)| (term.name().to_string(), json!(coefficient)))
                    .collect();
                let mut params = json!({
                    "weight": weight,
                    "terms": named,
                    "margin": {"absolute": absolute_margin, "relative": relative_margin},
                });
                // Written only where a term reads a report, which requires it.
                if terms.iter().any(|(term, _)| term.reads_report()) {
                    params["unreported"] = match unreported {
                        Unreported::MissingAsZero => json!("missing-as-zero"),
                        Unreported::OverLeast(request_cost) => {
                            json!({"over-least": {"request_cost": request_cost}})
                        }
                    };
                }
                json!({"least-cost": params})
            }
        }
    }

    /// The scores of `rows`, higher better, and the band within which two
    /// of them tie.
    fn scores(&self, pool: &[Candidate], rows: &[usize]) -> (Vec<f64>, f64) {
        match self {
            Self::LeastRequests { .. } => {
                let costs = rows.iter().map(|&i| f64::from(pool[i].in_flight));
                (normalized(costs.collect()).0, EXACT_BAND)
            }
            Self::ResidentWork { request_tokens, .. } => {
                let costs = resident_work(pool, rows, f64::from(*request_tokens));
                let (scores, span) = normalized(costs);
                let band = if span > 0.0 {
                    (1e-6 / span).min(1.0)
                } else {
                    EXACT_BAND
                };
                (scores, band)
            }
            Self::LeastCost {
                terms,
                absolute_margin,
                relative_margin,
                unreported,
                ..
            } => {
                let costs = least_cost(pool, rows, terms, *unreported);
                let least = costs.iter().copied().fold(f64::INFINITY, f64::min);
                let greatest = costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let limit = least + absolute_margin + relative_margin * least.abs();
                let score = |cost: f64| {
                    if greatest == least || cost <= limit {
                        1.0
                    } else {
                        1.0 - (cost - least) / (greatest - least)
                    }
                };
                (costs.into_iter().map(score).collect(), 0.0)
            }
        }
    }
}

/// Lower cost scores higher: the least scores 1, the greatest 0, and all
/// score 1 where every cost is equal. The span of the costs comes back.
fn normalized(costs: Vec<f64>) -> (Vec<f64>, f64) {
    let least = costs.iter().copied().fold(f64::INFINITY, f64::min);
    let greatest = costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = greatest - least;
    let score = |cost: f64| {
        if span > 0.0 {
            1.0 - (cost - least) / span
        } else {
            1.0
        }
    };
    (costs.into_iter().map(score).collect(), span.max(0.0))
}

/// The context tokens each row holds, and `request_tokens` for each request
/// on it. A row whose report counts no resident tokens costs the least of
/// the rows that do, plus its requests in flight at the mean prompt; where
/// no row counts them, the requests in flight alone decide.
fn resident_work(pool: &[Candidate], rows: &[usize], request_tokens: f64) -> Vec<f64> {
    let counted = |row: &Candidate| row.load.filter(|report| report.resident_counted);
    let reported_cost = |row: &Candidate, report: LoadRow| {
        let reported = report.running + report.queued;
        let unaccounted = row.in_flight.saturating_sub(reported);
        let resident = f64::from(report.resident_tokens);
        let mean_context = if reported > 0 {
            resident / f64::from(reported)
        } else {
            MEAN_PREFILL_TOKENS
        };
        resident
            + f64::from(unaccounted) * mean_context
            + request_tokens * f64::from(reported + unaccounted)
    };
    let own: Vec<Option<f64>> = rows
        .iter()
        .map(|&i| counted(&pool[i]).map(|report| reported_cost(&pool[i], report)))
        .collect();
    let least_counted = own.iter().flatten().copied().fold(f64::INFINITY, f64::min);
    rows.iter()
        .zip(own)
        .map(|(&i, cost)| {
            let in_flight = f64::from(pool[i].in_flight);
            match cost {
                Some(cost) => cost,
                None if least_counted.is_finite() => {
                    least_counted + in_flight * (MEAN_PREFILL_TOKENS + request_tokens)
                }
                None => in_flight,
            }
        })
        .collect()
}

/// Each row's terms times their coefficients. A row that lacks a value
/// sums the rest under `missing-as-zero`, and under `over-least` costs the
/// least complete sum (zero where none is) plus its price per request.
fn least_cost(
    pool: &[Candidate],
    rows: &[usize],
    terms: &[(Term, f64)],
    unreported: Unreported,
) -> Vec<f64> {
    let sums: Vec<Result<f64, f64>> = rows
        .iter()
        .map(|&i| {
            let row = &pool[i];
            let mut sum = 0.0;
            let mut lacks = false;
            for &(term, coefficient) in terms {
                match term.value(row) {
                    Some(value) => sum += value * coefficient,
                    None => lacks = true,
                }
            }
            match unreported {
                Unreported::OverLeast(price) if lacks => Err(f64::from(row.in_flight) * price),
                _ => Ok(sum),
            }
        })
        .collect();
    let least = sums.iter().flatten().copied().fold(f64::INFINITY, f64::min);
    let baseline = if least.is_finite() { least } else { 0.0 };
    sums.into_iter()
        .map(|sum| sum.unwrap_or_else(|price| baseline + price))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Picker {
    Best,
    Passthrough,
    RoundRobin,
    Random,
    PowerOfTwo,
    CountFirst,
    PowerOfTwoCountFirst,
    BestWithTemperature,
}

impl Picker {
    const ALL: [Self; 8] = [
        Self::Best,
        Self::Passthrough,
        Self::RoundRobin,
        Self::Random,
        Self::PowerOfTwo,
        Self::CountFirst,
        Self::PowerOfTwoCountFirst,
        Self::BestWithTemperature,
    ];

    const DRAWN: [Self; 4] = [
        Self::Random,
        Self::PowerOfTwo,
        Self::PowerOfTwoCountFirst,
        Self::BestWithTemperature,
    ];

    fn document(self) -> Value {
        match self {
            Self::Best => json!("best"),
            Self::Passthrough => json!("passthrough"),
            Self::RoundRobin => json!("round-robin"),
            Self::Random => json!("random"),
            Self::PowerOfTwo => json!("power-of-two"),
            Self::CountFirst => json!("count-first"),
            Self::PowerOfTwoCountFirst => json!("power-of-two-count-first"),
            Self::BestWithTemperature => json!({"best-with-temperature": {"temperature": 1.0}}),
        }
    }

    /// The two-draw pickers compare their draws by the profile's scorers.
    fn needs_a_scorer(self) -> bool {
        matches!(self, Self::PowerOfTwo | Self::PowerOfTwoCountFirst)
    }
}

/// A generated profile, and the reference's reading of it.
#[derive(Debug)]
struct Profile {
    filters: Vec<Filter>,
    scorers: Vec<Scorer>,
    picker: Picker,
}

impl Profile {
    fn generate(generator: &mut Generator, picker: Picker) -> Self {
        let mut filters: Vec<Filter> = Filter::ALL
            .into_iter()
            .filter(|_| generator.one_in(2))
            .collect();
        // Any order: a soft filter's place moves no row, while the hard
        // filters' order decides which vetoes the last resort lifts.
        for i in (1..filters.len()).rev() {
            filters.swap(i, generator.up_to(i as u32) as usize);
        }
        let weights = [0.5, 1.0, 2.0, 3.0];
        let mut scorers = Vec::new();
        if generator.one_in(2) {
            let weight = generator.one_of(&weights);
            scorers.push(Scorer::LeastRequests { weight });
        }
        if generator.one_in(2) {
            scorers.push(Scorer::ResidentWork {
                weight: generator.one_of(&weights),
                request_tokens: generator.one_of(&[0, 128, 512]),
            });
        }
        if generator.one_in(2) {
            let weight = generator.one_of(&weights);
            scorers.push(least_cost_scorer(generator, weight));
        }
        if picker.needs_a_scorer() && scorers.is_empty() {
            scorers.push(Scorer::LeastRequests { weight: 1.0 });
        }
        Self {
            filters,
            scorers,
            picker,
        }
    }

    fn engine(&self) -> Engine {
        let filters: Vec<&str> = self.filters.iter().map(|filter| filter.name()).collect();
        let scorers: Vec<Value> = self.scorers.iter().map(Scorer::document).collect();
        let document = json!({
            "apiVersion": "smg.policy/v1",
            "profiles": {"default": {
                "filter": filters,
                "score": scorers,
                "pick": self.picker.document(),
            }},
        });
        let spec: PolicySpec =
            serde_json::from_value(document).expect("a generated document parses");
        spec.validate().expect("a generated document validates")
    }

    /// The rows every hard filter keeps, narrowed by each soft filter that
    /// keeps one of them.
    fn survivors(&self, pool: &[Candidate]) -> Vec<usize> {
        let hard = self.hard_survivors(pool);
        let soft: Vec<usize> = hard
            .iter()
            .copied()
            .filter(|&i| {
                self.filters
                    .iter()
                    .filter(|filter| filter.soft())
                    .all(|filter| filter.keeps(&pool[i], Lifted::NONE))
            })
            .collect();
        if soft.is_empty() {
            hard
        } else {
            soft
        }
    }

    /// Where the hard filters keep no row, the last resort: a pass with the
    /// overload veto lifted, where it ran and a row is overloaded, then one
    /// with a stalled row's doubt lifted too, where the health filter ran
    /// and a row is refused for that doubt alone.
    fn hard_survivors(&self, pool: &[Candidate]) -> Vec<usize> {
        let mut emptied_by = match self.hard_pass(pool, Lifted::NONE) {
            Ok(rows) => return rows,
            Err(filter) => filter,
        };
        let overloaded = pool.iter().any(|row| row.health.overloaded);
        if overloaded
            && (self.ran_by(Filter::NotOverloaded, emptied_by)
                || self.ran_by(Filter::HasCapacity, emptied_by))
        {
            let lifted = Lifted {
                overload: true,
                stall: false,
            };
            match self.hard_pass(pool, lifted) {
                Ok(rows) => return rows,
                Err(filter) => emptied_by = filter,
            }
        }
        let stalled_alone = pool.iter().any(|row| {
            let health = row.health;
            health.stalled && health.healthy && !health.breaker_open && !health.draining
        });
        if stalled_alone && self.ran_by(Filter::Healthy, emptied_by) {
            let lifted = Lifted {
                overload: true,
                stall: true,
            };
            return self.hard_pass(pool, lifted).unwrap_or_default();
        }
        Vec::new()
    }

    /// The rows every hard filter keeps, or the first filter that keeps none.
    fn hard_pass(&self, pool: &[Candidate], lifted: Lifted) -> Result<Vec<usize>, Filter> {
        let mut rows: Vec<usize> = (0..pool.len()).collect();
        for &filter in self.filters.iter().filter(|filter| !filter.soft()) {
            rows.retain(|&i| filter.keeps(&pool[i], lifted));
            if rows.is_empty() {
                return Err(filter);
            }
        }
        Ok(rows)
    }

    /// Whether the hard filters keep a row only with a veto lifted: the
    /// engine then picks the fewest requests in flight, whatever the picker.
    fn steers(&self, pool: &[Candidate]) -> bool {
        self.hard_pass(pool, Lifted::NONE).is_err()
    }

    /// Whether `veto` is a hard filter at or before `emptied_by`.
    fn ran_by(&self, veto: Filter, emptied_by: Filter) -> bool {
        let at = |wanted: Filter| self.filters.iter().position(|&filter| filter == wanted);
        matches!((at(veto), at(emptied_by)), (Some(veto), Some(ended)) if veto <= ended)
    }

    /// The survivors whose weighted score lies within the tie band of the
    /// best, or within the rounding of it.
    fn best(&self, pool: &[Candidate], survivors: &[usize]) -> Vec<usize> {
        let total: f64 = self.scorers.iter().map(Scorer::weight).sum();
        let mut sums = vec![0.0; survivors.len()];
        let mut band = if self.scorers.is_empty() {
            EXACT_BAND
        } else {
            0.0
        };
        for scorer in &self.scorers {
            let share = scorer.weight() / total;
            let (scores, scorer_band) = scorer.scores(pool, survivors);
            band += share * scorer_band.clamp(0.0, 1.0);
            for (sum, score) in sums.iter_mut().zip(scores) {
                *sum += share * score.clamp(0.0, 1.0);
            }
        }
        let top = sums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        survivors
            .iter()
            .zip(sums)
            .filter(|&(_, sum)| sum >= top - band - ROUNDING)
            .map(|(&i, _)| i)
            .collect()
    }

    /// A two-draw picker names both its draws, or the one survivor, and the
    /// better of the two leads. Other pickers are not held to it.
    fn keeps_the_two_draw_rule(
        &self,
        pool: &[Candidate],
        survivors: &[usize],
        targets: &[usize],
    ) -> bool {
        let lead_is_better = |lead: &usize| match self.picker {
            Picker::PowerOfTwoCountFirst => self
                .best(pool, &fewest_in_flight(pool, targets))
                .contains(lead),
            _ => self.best(pool, targets).contains(lead),
        };
        match (self.picker, targets) {
            (Picker::PowerOfTwo | Picker::PowerOfTwoCountFirst, [lead, _]) => lead_is_better(lead),
            (Picker::PowerOfTwo | Picker::PowerOfTwoCountFirst, _) => {
                targets.len() == survivors.len().min(2)
            }
            _ => true,
        }
    }
}

/// The rows of `survivors` with the fewest requests in flight.
fn fewest_in_flight(pool: &[Candidate], survivors: &[usize]) -> Vec<usize> {
    let fewest = survivors.iter().map(|&i| pool[i].in_flight).min();
    let rows = survivors.iter().copied();
    rows.filter(|&i| Some(pool[i].in_flight) == fewest)
        .collect()
}

fn least_cost_scorer(generator: &mut Generator, weight: f64) -> Scorer {
    let mut terms: Vec<(Term, f64)> = Term::ALL
        .into_iter()
        .filter_map(|term| {
            let coefficient = generator.one_of(&[-1.0, 0.5, 1.0, 2.0]);
            generator.one_in(3).then_some((term, coefficient))
        })
        .collect();
    if terms.is_empty() {
        terms.push((Term::InFlight, 1.0));
    }
    let unreported = if generator.one_in(2) {
        Unreported::MissingAsZero
    } else {
        Unreported::OverLeast(generator.one_of(&[0.0, 1.0, 4.0]))
    };
    Scorer::LeastCost {
        weight,
        terms,
        absolute_margin: generator.one_of(&[0.0, 0.0, 1.0, 4.0]),
        relative_margin: generator.one_of(&[0.0, 0.0, 0.25]),
        unreported,
    }
}

/// One to twenty workers, some refused by each filter, some without a
/// report, many alike so that ties are common.
fn generate_pool(generator: &mut Generator) -> Vec<Candidate> {
    let size = 1 + generator.up_to(19);
    (0..size)
        .map(|position| {
            let mut row = Candidate::ready(
                position,
                WorkerId(1_000 + u64::from(position)),
                Role::Single,
            );
            row.health.healthy = !generator.one_in(8);
            row.health.breaker_open = generator.one_in(16);
            row.health.stalled = generator.one_in(16);
            row.health.draining = generator.one_in(16);
            row.health.overloaded = generator.one_in(5);
            row.has_capacity = !generator.one_in(5);
            row.has_room = !generator.one_in(3);
            row.in_flight = generator.up_to(6);
            row.load = (!generator.one_in(5)).then(|| generate_report(generator));
            row.load_sampled_at_micros = CLOCK_MICROS;
            row
        })
        .collect()
}

fn generate_report(generator: &mut Generator) -> LoadRow {
    let mut report = LoadRow::default();
    report.running = generator.up_to(4);
    report.queued = generator.up_to(2);
    let context = generator.one_of(&[0, 256, 512, 1024]);
    report.resident_tokens = context * (report.running + report.queued);
    report.resident_counted = !generator.one_in(4);
    report.waiting_uncached_tokens = if generator.one_in(4) {
        0
    } else {
        report.queued * 256
    };
    report.kv_usage_permille = generator.one_of(&[0, 250, 500, 1000]);
    report.active_kv_permille = generator.one_of(&[0, 250, 500, 1000]);
    report
}

/// One generated case: its profile, its engine, its pool and the rows the
/// reference keeps.
struct Case {
    number: u64,
    profile: Profile,
    engine: Engine,
    pool: Vec<Candidate>,
    survivors: Vec<usize>,
    steered: bool,
    scratch: Scratch,
}

impl Case {
    fn new(number: u64, picker: Picker) -> Self {
        let mut generator = Generator::new(number, picker);
        let profile = Profile::generate(&mut generator, picker);
        let pool = generate_pool(&mut generator);
        Self::of(number, profile, pool)
    }

    fn of(number: u64, profile: Profile, pool: Vec<Candidate>) -> Self {
        Self {
            number,
            engine: profile.engine(),
            survivors: profile.survivors(&pool),
            steered: profile.steers(&pool),
            profile,
            pool,
            scratch: Scratch::new(),
        }
    }

    /// The engine's targets for the request of `seed`: a shed exactly where
    /// nothing survives, else each target a survivor named once, led in a
    /// steered pool by a survivor with the fewest requests in flight, and
    /// elsewhere keeping the two-draw rule.
    fn targets(&mut self, seed: u64) -> Vec<usize> {
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.seed = seed;
        facts.now_micros = CLOCK_MICROS;
        let mut pool = PoolFacts::default();
        pool.pool_size = self.pool.len() as u32;
        pool.generation = 1;
        let decision = self.engine.decide(
            &facts,
            &pool,
            &self.pool,
            &Constraints::default(),
            &mut self.scratch,
        );
        let shed = matches!(decision, Decision::Shed(_));
        let targets: Vec<usize> = decision
            .pick()
            .map(|pick| {
                pick.targets
                    .iter()
                    .map(|target| target.position as usize)
                    .collect()
            })
            .unwrap_or_default();
        let survivors = &self.survivors;
        assert_eq!(
            shed,
            survivors.is_empty(),
            "a shed where no row survives\n{self}"
        );
        assert_eq!(
            targets.is_empty(),
            survivors.is_empty(),
            "a pick where a row survives\n{self}"
        );
        for (at, target) in targets.iter().enumerate() {
            assert!(
                survivors.contains(target) && !targets[..at].contains(target),
                "target {target} of {targets:?} is no fresh survivor of {survivors:?}\n{self}"
            );
        }
        if let (true, Some(&pick)) = (self.steered, targets.first()) {
            let fewest = fewest_in_flight(&self.pool, survivors);
            assert!(fewest.contains(&pick), "steered to {pick}\n{self}");
        }
        assert!(
            self.steered
                || self
                    .profile
                    .keeps_the_two_draw_rule(&self.pool, survivors, &targets),
            "{targets:?} breaks the two-draw rule\n{self}"
        );
        targets
    }
}

impl fmt::Display for Case {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "case {}: {:?}", self.number, self.profile)?;
        for row in &self.pool {
            writeln!(
                f,
                "  {}: {:?} capacity {} room {} in flight {} {:?}",
                row.position, row.health, row.has_capacity, row.has_room, row.in_flight, row.load
            )?;
        }
        Ok(())
    }
}

#[test]
fn best_picks_a_row_the_reference_scores_best() {
    for number in 0..CASES {
        let mut case = Case::new(number, Picker::Best);
        let best = case.profile.best(&case.pool, &case.survivors);
        for seed in 1..=4 {
            if let (false, Some(&pick)) = (case.steered, case.targets(seed).first()) {
                assert!(best.contains(&pick), "picked {pick}, best {best:?}\n{case}");
            }
        }
    }
}

#[test]
fn count_first_picks_the_best_of_the_fewest_in_flight() {
    for number in 0..CASES {
        let mut case = Case::new(number, Picker::CountFirst);
        let fewest = fewest_in_flight(&case.pool, &case.survivors);
        let best = case.profile.best(&case.pool, &fewest);
        for seed in 1..=4 {
            if let (false, Some(&pick)) = (case.steered, case.targets(seed).first()) {
                assert!(best.contains(&pick), "picked {pick}, best {best:?}\n{case}");
            }
        }
    }
}

#[test]
fn passthrough_picks_the_first_survivor() {
    for number in 0..CASES {
        let mut case = Case::new(number, Picker::Passthrough);
        let targets = case.targets(1);
        if !case.steered {
            assert_eq!(targets.first(), case.survivors.first(), "{case}");
        }
    }
}

/// A turn of the pool lands on each row once, and a turn that lands on a
/// refused row goes to the survivors' own rotation. Over as many turns of
/// the pool as there are survivors, each survivor is picked once a row.
#[test]
fn round_robin_picks_each_survivor_once_a_row_over_a_cycle() {
    for number in 0..CASES {
        let mut case = Case::new(number, Picker::RoundRobin);
        let rows = case.pool.len();
        let mut picks = vec![0; rows];
        for seed in 1..=(rows * case.survivors.len().max(1)) as u64 {
            if let Some(&pick) = case.targets(seed).first() {
                picks[pick] += 1;
            }
        }
        let expected: Vec<usize> = (0..rows)
            .map(|i| usize::from(case.survivors.contains(&i)) * rows)
            .collect();
        assert!(case.steered || picks == expected, "{picks:?}\n{case}");
    }
}

#[test]
fn every_target_of_a_drawn_pick_is_a_survivor_named_once() {
    for picker in Picker::DRAWN {
        for number in 0..CASES {
            let mut case = Case::new(number, picker);
            for seed in 1..=4 {
                case.targets(seed);
            }
        }
    }
}

/// Two rows a lifted veto keeps, the busier first and scored best: every
/// picker takes the second.
#[test]
fn a_lifted_veto_picks_the_fewer_in_flight_of_two() {
    let refused_by = [Filter::Healthy, Filter::NotOverloaded, Filter::HasCapacity];
    for (number, (veto, picker)) in refused_by
        .into_iter()
        .flat_map(|veto| Picker::ALL.map(|picker| (veto, picker)))
        .enumerate()
    {
        let mut pool = pool_in_flight(&[3, 1]);
        for row in &mut pool {
            row.health.stalled = veto == Filter::Healthy;
            row.health.overloaded = veto != Filter::Healthy;
        }
        let profile = Profile {
            filters: vec![veto],
            scorers: vec![busier_costs_less()],
            picker,
        };
        let mut case = Case::of(number as u64, profile, pool);
        assert!(case.steered, "{case}");
        assert_eq!(case.profile.best(&case.pool, &[0, 1]), [0], "{case}");
        for seed in 1..=4 {
            assert_eq!(case.targets(seed).first(), Some(&1), "{case}");
        }
    }
}

/// Over rows with 2, 6 and 4 in flight, which picks the two-draw rule allows.
#[test]
fn the_two_draw_rule_names_both_draws_the_better_first() {
    let pool = pool_in_flight(&[2, 6, 4]);
    let table: [(&[usize], &[usize], bool); 9] = [
        (&[0, 1, 2], &[0, 1], true),
        (&[0, 1, 2], &[2, 1], true),
        (&[0, 1, 2], &[1, 0], false),
        (&[0, 1, 2], &[0], false),
        (&[0, 1, 2], &[1], false),
        (&[0, 1, 2], &[0, 1, 2], false),
        (&[0, 1], &[0, 1], true),
        (&[1], &[1], true),
        (&[1], &[], false),
    ];
    for picker in [Picker::PowerOfTwo, Picker::PowerOfTwoCountFirst] {
        let profile = Profile {
            filters: Vec::new(),
            scorers: vec![Scorer::LeastRequests { weight: 1.0 }],
            picker,
        };
        for (survivors, targets, keeps) in table {
            let verdict = profile.keeps_the_two_draw_rule(&pool, survivors, targets);
            assert_eq!(verdict, keeps, "{picker:?} {targets:?} of {survivors:?}");
        }
    }
    // Scored busier first, the lead `power-of-two` wants is the one count-first refuses.
    for (picker, keeps) in [
        (Picker::PowerOfTwo, true),
        (Picker::PowerOfTwoCountFirst, false),
    ] {
        let profile = Profile {
            filters: Vec::new(),
            scorers: vec![busier_costs_less()],
            picker,
        };
        let verdict = profile.keeps_the_two_draw_rule(&pool, &[0, 1, 2], &[1, 0]);
        assert_eq!(verdict, keeps, "{picker:?} [1, 0] scored busier first");
    }
}

/// A `least-cost` scorer that ranks the row with more requests in flight first.
fn busier_costs_less() -> Scorer {
    Scorer::LeastCost {
        weight: 1.0,
        terms: vec![(Term::InFlight, -1.0)],
        absolute_margin: 0.0,
        relative_margin: 0.0,
        unreported: Unreported::MissingAsZero,
    }
}

/// Ready rows with these requests in flight.
fn pool_in_flight(counts: &[u32]) -> Vec<Candidate> {
    (0..)
        .zip(counts)
        .map(|(position, &in_flight)| {
            let mut row = Candidate::ready(position, WorkerId(u64::from(position)), Role::Single);
            row.in_flight = in_flight;
            row
        })
        .collect()
}

/// No case's stream starts on a draw of the case before it.
#[test]
fn consecutive_cases_draw_apart() {
    for number in 1..CASES {
        let mut before = Generator::new(number - 1, Picker::Best);
        let first = Generator::new(number, Picker::Best).next();
        assert!((0..256).all(|_| before.next() != first), "case {number}");
    }
}
