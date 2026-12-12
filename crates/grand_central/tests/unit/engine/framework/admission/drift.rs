//! The sums of the `sent.` metrics, and the look's credit of each listed request, under seeded
//! sequences of every move that touches them, against both made fresh from the live requests.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

use super::{
    churn::Seeded, list, load_limit, look::putting_out, Admitted, LoadLimitRule, LoadLimits, Part,
    Worker, DECODES, FIRST, MAX_AGE, MODEL,
};
use crate::{
    engine::{
        decision::Target,
        framework::admission::{
            booked::{Booked, Left},
            put_out::{Carried, Listed},
        },
        records::{worker_id, DecisionClock},
        view::WorkerId,
    },
    stages::cost_terms::CostTerm,
    tracking::{
        dispatch_credit::{left, DispatchCredit, SentSettings},
        lease::{Lease, Side},
    },
};

/// The floor of the count of tokens left to prefill.
const FLOOR: u32 = 16;
/// Each worker's capacity: no booking is ever refused.
const ROOMY: f64 = 1e9;
/// The workers of the first pool, then of the decodes'.
const SIZES: [usize; 2] = [3, 2];
/// Every side a word may name.
const ANY_SIDE: [Side; 4] = [Side::Single, Side::Prefill, Side::Decode, Side::Encode];

/// One side of a request: booked on its pool, sent to a worker with what it held of the prompt,
/// or sent by a dispatch that named no target.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stands {
    Booked,
    Sent {
        worker: usize,
        held: u32,
        at: Duration,
    },
    Untaken,
}

/// A live request: its numbers, its listing and its sides, the first pool's and the decodes'.
struct Request {
    part: Part,
    listed: Arc<Listed>,
    sides: [Option<Stands>; 2],
}

impl Request {
    /// What the request holds of pool `pool`'s counts by its side there: one request, its tokens
    /// and its tokens left to prefill, as a booking or a send counts them.
    fn holds(&self, pool: usize) -> [i64; 3] {
        let tokens = i64::from(self.part.tokens);
        match self.sides[pool] {
            Some(Stands::Booked) => [1, tokens, i64::from(Left(self.part).whole().uncached)],
            Some(Stands::Sent { held, .. }) => [1, tokens, uncached(pool, self.part.tokens, held)],
            _ => [0; 3],
        }
    }
}

/// What a send to pool `pool` counts of its tokens left to prefill: the first pool alone counts
/// them.
fn uncached(pool: usize, tokens: u32, held: u32) -> i64 {
    if pool == 0 {
        i64::from(left(tokens, held, FLOOR))
    } else {
        0
    }
}

/// One worker as the sums should hold it: whether its pool counts it, what its last restate
/// stated of its live sends, and what was sent to it since.
#[derive(Clone, Copy, Debug, Default)]
struct Kept {
    counted: bool,
    held: [i64; 3],
    since: [i64; 3],
}

/// The room, the counts its load limits read, and what the sums should hold.
struct Bed {
    admitted: Admitted,
    load_limits: Arc<LoadLimits>,
    clock: DecisionClock,
    start: Instant,
    whole: Arc<DispatchCredit>,
    remainder: Arc<DispatchCredit>,
    workers: [Arc<[Arc<dyn Worker>]>; 2],
    ids: [Vec<WorkerId>; 2],
    lists: [Arc<[Arc<dyn Worker>]>; 2],
    loads: Arc<LoadSnapshot>,
    kept: [Vec<Kept>; 2],
    requests: Vec<Request>,
    /// The microseconds of the sequence's clock: one more for each move.
    micros: u64,
}

/// The three `sent.` metrics of the first pool and two of the decodes', in that order.
fn rules(whole: &Arc<DispatchCredit>, remainder: &Arc<DispatchCredit>) -> Vec<LoadLimitRule> {
    let of = |term, pool, index| LoadLimitRule {
        role: if pool == 0 { "single" } else { "decode" },
        index,
        pool,
        ..load_limit(&[(term, 1.0)], ROOMY, Some(whole))
    };
    let uncached = LoadLimitRule {
        index: 2,
        uncached: 1.0,
        left: Some(Arc::clone(remainder)),
        ..load_limit(&[], ROOMY, None)
    };
    vec![
        of(CostTerm::SentRequests, 0, 0),
        of(CostTerm::SentTokens, 0, 1),
        uncached,
        of(CostTerm::SentRequests, 1, 0),
        of(CostTerm::SentTokens, 1, 1),
    ]
}

/// Each rule's pool and weights of the three counts.
const WEIGHTS: [(usize, [i64; 3]); 5] = [
    (0, [1, 0, 0]),
    (0, [0, 1, 0]),
    (0, [0, 0, 1]),
    (1, [1, 0, 0]),
    (1, [0, 1, 0]),
];

fn weighed(counts: [i64; 3], weights: [i64; 3]) -> i64 {
    counts
        .iter()
        .zip(weights)
        .map(|(count, weight)| count * weight)
        .sum()
}

impl Bed {
    fn new() -> Self {
        let whole = Arc::new(DispatchCredit::new(SentSettings::default()));
        let floor = SentSettings {
            uncached_floor: Some(FLOOR),
            credits_text: true,
            ..SentSettings::default()
        };
        let remainder = Arc::new(DispatchCredit::new(floor));
        let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
        let mut admitted = Admitted::new(1, max_age);
        admitted.admit(
            "batch",
            (i32::MIN, -1),
            rules(&whole, &remainder),
            putting_out(),
            [0],
        );
        let load_limits = admitted.load_limits(0, MODEL).expect("the admission is on");
        let workers = [list(0, SIZES[0]), list(SIZES[0], SIZES[1])];
        let ids = workers.each_ref().map(|workers| {
            let ids = workers.iter().map(|worker| worker_id(&**worker));
            ids.collect::<Vec<_>>()
        });
        let clock = DecisionClock::new();
        let start = Instant::now();
        let sampled = start + Duration::from_micros(1);
        let reports = workers
            .iter()
            .flat_map(|workers| workers.iter())
            .map(|worker| {
                let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
                report.sampled_at = Some(sampled);
                (worker.url().to_owned(), report)
            });
        let loads = LoadSnapshot::from_loads_for_test(reports.collect());
        let lists = workers
            .each_ref()
            .map(|workers| Arc::from(workers.to_vec()));
        let kept = SIZES.map(|size| vec![Kept::default(); size]);
        let mut bed = Self {
            admitted,
            load_limits,
            clock,
            start,
            whole,
            remainder,
            workers,
            ids,
            lists,
            loads,
            kept,
            requests: Vec::new(),
            micros: 10,
        };
        for pool in 0..2 {
            bed.kept[pool]
                .iter_mut()
                .for_each(|kept| kept.counted = true);
            bed.staff(pool);
        }
        bed
    }

    /// The sequence's clock now.
    fn now(&self) -> Instant {
        self.start + Duration::from_micros(self.micros)
    }

    /// Asks the pool's list anew, its counted workers as its cut, in the place of the one that
    /// stood. The pass restates every worker.
    fn staff(&mut self, pool: usize) {
        let cut: Vec<u32> = (0..)
            .zip(&self.kept[pool])
            .filter(|(_, kept)| kept.counted)
            .map(|(at, _)| at)
            .collect();
        self.lists[pool] = Arc::from(self.workers[pool].to_vec());
        let now = self.now();
        let list = (&self.lists[pool], &*self.ids[pool], Some(&*cut));
        self.admitted.staffed(
            &self.load_limits,
            pool,
            list,
            Some(&self.loads),
            &self.clock,
            now,
        );
        self.restated(None);
    }

    /// What the live sends to a worker of `pool` count, as a restate states them.
    fn live(&self, pool: usize, worker: usize) -> [i64; 3] {
        let mut live = [0; 3];
        for request in &self.requests {
            let side = request.sides[pool];
            if let Some(Stands::Sent {
                worker: to, held, ..
            }) = side
            {
                if to == worker {
                    let tokens = request.part.tokens;
                    let sent = [1, i64::from(tokens), uncached(pool, tokens, held)];
                    live.iter_mut()
                        .zip(sent)
                        .for_each(|(sum, sent)| *sum += sent);
                }
            }
        }
        live
    }

    /// The model of a restate of the counted workers: of `only` alone, or of every one.
    fn restated(&mut self, only: Option<(usize, usize)>) {
        for pool in 0..2 {
            for worker in 0..SIZES[pool] {
                let named = only.is_none_or(|only| only == (pool, worker));
                if named && self.kept[pool][worker].counted {
                    let held = self.live(pool, worker);
                    self.kept[pool][worker] = Kept {
                        counted: true,
                        held,
                        since: [0; 3],
                    };
                }
            }
        }
    }

    fn lease(&self, tokens: u32, at: Duration) -> Lease {
        Lease {
            issued_micros: self.clock.micros(self.start + at),
            tokens,
            ..Lease::default()
        }
    }

    fn target(&self, pool: usize, worker: usize) -> Target {
        Target {
            id: self.ids[pool][worker],
            ..Target::default()
        }
    }

    /// A request of `part` books and is listed, on the first pool or as a pair on both.
    fn book(&mut self, part: Part, pair: bool, band: i32) {
        let pools = if pair { FIRST | DECODES } else { FIRST };
        assert!(self.load_limits.book(Left(part), pools), "the room is wide");
        let list = self.load_limits.put_out_list().expect("a right is stated");
        let listed = list
            .list(part, pools, band, Carried::default())
            .expect("a band under the right");
        let sides = [Some(Stands::Booked), pair.then_some(Stands::Booked)];
        self.requests.push(Request {
            part,
            listed,
            sides,
        });
    }

    /// The send of request `at`'s side on `pool`, whose word names `named`: to `worker` holding
    /// `held` of the prompt, or by a dispatch that names no target (`None`). The counts take a
    /// single's send as a single's, and a side that stood booked ends its booking.
    fn send(&mut self, at: usize, pool: usize, named: Side, to: Option<(usize, u32)>) {
        let (part, pools) = (self.requests[at].part, [FIRST, DECODES][pool]);
        let side = [Side::Single, Side::Decode][pool];
        let booked = self.requests[at].sides[pool] == Some(Stands::Booked);
        let held = to.map(|(worker, held)| {
            let sent = Duration::from_micros(self.micros);
            let (lease, target) = (self.lease(part.tokens, sent), self.target(pool, worker));
            self.whole.dispatched(&lease, &target, side, 0, || true);
            if pool == 0 {
                self.remainder
                    .dispatched_holding(&lease, &target, side, 0, || true, held);
            }
            let id = self.ids[pool][worker];
            let tokens = Part {
                tokens: part.tokens,
                uncached: 0,
            };
            if pool == 0 {
                self.admitted.sent_left(id, 0, tokens, held);
            } else {
                self.admitted.sent(id, 0, tokens);
            }
            let kept = &mut self.kept[pool][worker];
            if kept.counted {
                let counts = [1, i64::from(part.tokens), uncached(pool, part.tokens, held)];
                kept.since
                    .iter_mut()
                    .zip(counts)
                    .for_each(|(sum, count)| *sum += count);
            }
            self.requests[at].sides[pool] = Some(Stands::Sent {
                worker,
                held,
                at: sent,
            });
            held
        });
        if to.is_none() {
            self.requests[at].sides[pool] = Some(Stands::Untaken);
        }
        if booked {
            self.load_limits.unbook(part, pools);
        }
        let listed = Arc::clone(&self.requests[at].listed);
        let counted = held.map(|held| if pool == 0 { held } else { part.tokens });
        self.load_limits.sent_listed(&listed, named, counted);
    }

    /// Request `at` ends: each send ends in the counts and each booking ends. A request put out
    /// restates the workers it was sent to, or `restate` where it was sent nowhere.
    fn end(&mut self, at: usize, out: bool, restate: (usize, usize)) {
        let request = self.requests.swap_remove(at);
        let mut went = Vec::new();
        for (pool, side) in request.sides.iter().enumerate() {
            match *side {
                Some(Stands::Sent {
                    worker,
                    held,
                    at: sent,
                }) => {
                    let lease = self.lease(request.part.tokens, sent);
                    let (rank, side) = (
                        (self.ids[pool][worker], 0),
                        [Side::Single, Side::Decode][pool],
                    );
                    self.whole.send_ended(0, rank, &lease, side, held);
                    if pool == 0 {
                        self.remainder.send_ended(0, rank, &lease, side, held);
                    }
                    went.push((pool, worker));
                }
                Some(Stands::Booked) => {
                    self.load_limits
                        .unbook(request.part, [FIRST, DECODES][pool]);
                }
                _ => {}
            }
        }
        let list = self.load_limits.put_out_list().expect("a right is stated");
        let _ = list.ended(&request.listed);
        if out {
            if went.is_empty() {
                went.push(restate);
            }
            for (pool, worker) in went {
                self.restate(pool, worker);
            }
        }
    }

    /// One worker's restate, as a report or the end of a request put out restates it.
    fn restate(&mut self, pool: usize, worker: usize) {
        let target = self.target(pool, worker);
        self.admitted.restated_of(&target, &self.clock, self.now());
        self.restated(Some((pool, worker)));
    }

    /// The upkeep's pass: every counted worker is restated.
    fn sweep(&mut self) {
        self.admitted.swept(&self.clock, self.now());
        self.restated(None);
    }

    /// Each load limit's use as its readers are told it.
    fn uses(&self) -> Vec<f64> {
        let mut uses = Vec::new();
        self.admitted.uses(|load_limit| uses.push(load_limit.used));
        uses
    }

    /// Each load limit's use made fresh: the counted workers' restated and since parts, and the
    /// live bookings.
    fn fresh(&self) -> Vec<f64> {
        let weights = WEIGHTS.iter();
        let fresh = weights.map(|&(pool, weights)| {
            let workers = self.kept[pool].iter().filter(|kept| kept.counted);
            let held: i64 = workers
                .map(|kept| weighed(kept.held, weights) + weighed(kept.since, weights))
                .sum();
            let booked = self
                .requests
                .iter()
                .filter(|request| request.sides[pool] == Some(Stands::Booked));
            let booked: i64 = booked
                .map(|request| weighed(request.holds(pool), weights))
                .sum();
            (held + booked) as f64
        });
        fresh.collect()
    }

    /// Whether the side of `request` on `pool` stands in its pool's sums, so that its end frees
    /// what it holds: a request sent to a worker the pool no longer counts frees nothing, as the
    /// page says.
    fn counted(&self, request: &Request, pool: usize) -> bool {
        match request.sides[pool] {
            Some(Stands::Sent { worker, .. }) => self.kept[pool][worker].counted,
            _ => true,
        }
    }

    /// The checks of one step: every use against the fresh one, and every listed request's credit
    /// against what it holds.
    fn check(&self, seed: u64, step: usize) {
        let fresh = self.fresh();
        assert_eq!(self.uses(), fresh, "seed {seed}, step {step}: the sums");
        let look = self.load_limits.preemption_sums();
        for (rule, observed) in look.into_iter().enumerate() {
            let pool = WEIGHTS[rule].0;
            let workers = self.kept[pool].iter().filter(|kept| kept.counted).count();
            let expected = (fresh[rule], ROOMY * workers as f64);
            assert_eq!(observed, expected, "seed {seed}, step {step}, rule {rule}");
        }
        for request in &self.requests {
            for (rule, &(pool, weights)) in WEIGHTS.iter().enumerate() {
                let frees = weighed(self.load_limits.frees(&request.listed, pool), weights);
                let holds = weighed(request.holds(pool), weights);
                if self.counted(request, pool) {
                    assert_eq!(
                        frees, holds,
                        "seed {seed}, step {step}, rule {rule}: the credit of {:?}",
                        request.sides
                    );
                } else {
                    assert!(frees >= holds, "seed {seed}, step {step}, rule {rule}");
                }
            }
        }
    }
}

/// One seeded sequence of `steps` moves, checked behind each, and ended with nothing live.
fn drifted(seed: u64, steps: usize) {
    let mut bed = Bed::new();
    let mut seeded = Seeded(seed);
    for step in 0..steps {
        bed.micros += 10;
        let live = bed.requests.len();
        match seeded.below(16) {
            0..=4 => {
                let tokens = 1 + seeded.below(64) as u32;
                let uncached = seeded.below(u64::from(tokens) + 1) as u32;
                let band = -50 - seeded.below(50) as i32;
                bed.book(Part { tokens, uncached }, seeded.below(4) == 0, band);
            }
            5..=8 if live > 0 => {
                // A booked side, or a decode that a dispatch naming no target left chosen.
                let at = seeded.below(live as u64) as usize;
                let sides = bed.requests[at].sides;
                let sendable = (0..2).filter(|&pool| {
                    let stands = sides[pool];
                    stands == Some(Stands::Booked) || (pool == 1 && stands == Some(Stands::Untaken))
                });
                if let Some(pool) = sendable.min() {
                    let to = (seeded.below(4) != 0).then(|| {
                        let worker = seeded.below(SIZES[pool] as u64) as usize;
                        let tokens = bed.requests[at].part.tokens;
                        (worker, seeded.below(u64::from(tokens) + 1) as u32)
                    });
                    // A single's word may name any side; a pair's names its own.
                    let named = match (sides[1].is_some(), pool) {
                        (false, _) => ANY_SIDE[seeded.below(4) as usize],
                        (true, 0) => Side::Prefill,
                        (true, _) => Side::Decode,
                    };
                    bed.send(at, pool, named, to);
                }
            }
            9..=11 if live > 0 => {
                let at = seeded.below(live as u64) as usize;
                let restate = (0, seeded.below(SIZES[0] as u64) as usize);
                bed.end(at, seeded.below(2) == 0, restate);
            }
            12 => {
                let pool = seeded.below(2) as usize;
                bed.restate(pool, seeded.below(SIZES[pool] as u64) as usize);
            }
            13 => bed.sweep(),
            15 if live > 0 => {
                // A pair's word of a side it does not hold sends nothing.
                let at = seeded.below(live as u64) as usize;
                if bed.requests[at].sides[1].is_some() {
                    let named = [Side::Single, Side::Encode][seeded.below(2) as usize];
                    let listed = Arc::clone(&bed.requests[at].listed);
                    bed.load_limits.sent_listed(&listed, named, None);
                }
            }
            14 => {
                let pool = seeded.below(2) as usize;
                let worker = seeded.below(SIZES[pool] as u64) as usize;
                let others = bed.kept[pool].iter().filter(|kept| kept.counted).count();
                let kept = &mut bed.kept[pool][worker];
                if !kept.counted || others > 1 {
                    *kept = Kept {
                        counted: !kept.counted,
                        ..Kept::default()
                    };
                    bed.staff(pool);
                }
            }
            _ => {}
        }
        bed.check(seed, step);
    }
    while !bed.requests.is_empty() {
        bed.end(0, false, (0, 0));
    }
    for pool in 0..2 {
        bed.kept[pool]
            .iter_mut()
            .for_each(|kept| kept.counted = true);
        bed.staff(pool);
    }
    bed.micros += 10;
    bed.sweep();
    bed.check(seed, steps);
    assert!(
        bed.uses().iter().all(|used| *used == 0.0),
        "seed {seed}: {:?} with nothing live",
        bed.uses()
    );
}

/// Whatever moves came in whatever order, the sums read as sums made fresh of the live requests,
/// each listed request's credit is what it holds, and with nothing live every sum is 0.
#[test]
fn the_sent_sums_and_each_credit_read_as_fresh_ones_under_seeded_moves() {
    for seed in 1..=300 {
        drifted(seed, 300);
    }
}
