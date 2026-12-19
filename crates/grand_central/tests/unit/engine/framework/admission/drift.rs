//! Each worker's own counts, the turns out and the look's credit of each listed request, under
//! seeded sequences of every move that touches them, against all three made fresh from the live
//! requests.

use std::{
    sync::{atomic::Ordering::Relaxed, Arc},
    time::{Duration, Instant},
};

use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

use super::{
    list, load_limit, look::putting_out, Admitted, LoadLimitRule, LoadLimits, Part, Worker,
    DECODES, FIRST, MAX_AGE, MODEL,
};
use crate::{
    engine::{
        decision::{Pair, Target},
        framework::admission::{
            booked::{Booked, Key, Left},
            put_out::{Carried, Listed},
        },
        records::{worker_id, DecisionClock},
        view::{Phase, WorkerId},
    },
    stages::cost_terms::CostTerm,
    tracking::{
        dispatch_credit::{left, DispatchCredit, SentSettings},
        lease::{Lease, Side},
    },
};

/// A seeded sequence (SplitMix64): the same steps on every run.
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The floor of the count of tokens left to prefill.
const FLOOR: u32 = 16;
/// Each worker's capacity: no worker is ever overloaded.
const ROOMY: f64 = 1e9;
/// The workers of the first pool, then of the decodes'.
const SIZES: [usize; 2] = [3, 2];
/// Every side a word may name.
const ANY_SIDE: [Side; 4] = [Side::Single, Side::Prefill, Side::Decode, Side::Encode];

/// One side of a request: picked, its part on a worker's member as that member joined (`None`
/// where no load limit counted the worker); sent to a worker with what it held of the prompt; or
/// sent by a dispatch that named no target.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stands {
    Picked {
        worker: usize,
        joined: Option<u32>,
    },
    Sent {
        worker: usize,
        held: u32,
        at: Duration,
    },
    Untaken,
}

/// A live request: its key, its numbers, its listing and its sides, the first pool's and the
/// decodes'.
struct Request {
    key: Key,
    part: Part,
    listed: Arc<Listed>,
    sides: [Option<Stands>; 2],
}

impl Request {
    /// What the request holds of pool `pool`'s counts by its side there: one request, its tokens
    /// and its tokens left to prefill, as a pick or a send counts them.
    fn holds(&self, pool: usize) -> [i64; 3] {
        let tokens = i64::from(self.part.tokens);
        match self.sides[pool] {
            Some(Stands::Picked { .. }) => [1, tokens, booked_left(pool, self.part)],
            Some(Stands::Sent { held, .. }) => [1, tokens, uncached(pool, self.part.tokens, held)],
            _ => [0; 3],
        }
    }
}

/// What a pick counts of its part's tokens left to prefill on pool `pool`: its estimate, on the
/// first pool alone.
fn booked_left(pool: usize, part: Part) -> i64 {
    if pool == 0 {
        i64::from(Left(part).whole().uncached)
    } else {
        0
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

/// One worker as its member should hold it: whether its pool counts it, how many times it joined,
/// what its last restate stated of its live sends, and what was sent to it since.
#[derive(Clone, Copy, Debug, Default)]
struct Kept {
    counted: bool,
    joined: u32,
    held: [i64; 3],
    since: [i64; 3],
}

/// The room, the counts its load limits read, and what each worker should hold.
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
    /// The turns out, the earliest first: each a part, its pools and its band.
    turns: Vec<(Part, u8, i32)>,
    /// The seed of the next request's key.
    keys: u64,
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
            turns: Vec::new(),
            keys: 0,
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
        let list = (&self.lists[pool], &*self.ids[pool], Some((1, &*cut)));
        self.admitted.staffed(
            &self.load_limits,
            (
                pool,
                if pool == 0 {
                    Phase::Single
                } else {
                    Phase::Prefill
                },
            ),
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
            if matches!(side, Some(Stands::Sent { worker: to, .. }) if to == worker) {
                add(&mut live, request.holds(pool));
            }
        }
        live
    }

    /// What the picks that stand on a worker's member count: the parts that no send took yet.
    fn picked(&self, pool: usize, worker: usize) -> [i64; 3] {
        let member = Some(self.kept[pool][worker].joined);
        let mut picked = [0; 3];
        for request in &self.requests {
            let on = Some(Stands::Picked {
                worker,
                joined: member,
            });
            if request.sides[pool] == on {
                add(&mut picked, request.holds(pool));
            }
        }
        picked
    }

    /// The model of a restate of the counted workers: of `only` alone, or of every one.
    fn restated(&mut self, only: Option<(usize, usize)>) {
        for pool in 0..2 {
            for worker in 0..SIZES[pool] {
                let named = only.is_none_or(|only| only == (pool, worker));
                if named && self.kept[pool][worker].counted {
                    let held = self.live(pool, worker);
                    let kept = &mut self.kept[pool][worker];
                    (kept.held, kept.since) = (held, [0; 3]);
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

    /// How many turns are out on `pool`.
    fn out(&self, pool: usize) -> usize {
        let on = |turn: &&(Part, u8, i32)| turn.1 & (1 << pool) != 0;
        self.turns.iter().filter(on).count()
    }

    /// A waiting request of `part` asks its turn, on the first pool or as a pair on both. The
    /// turn stands where each pool has a counted worker beyond the turns out, and is no load.
    fn turn(&mut self, part: Part, pair: bool, band: i32) {
        let pools = if pair { FIRST | DECODES } else { FIRST };
        let free = |pool: usize| self.kept[pool].iter().filter(|kept| kept.counted).count();
        let stands = (0..2).all(|pool| free(pool) > self.out(pool));
        let took = self.load_limits.book(Left(part), pools);
        assert_eq!(took, stands, "a turn for each worker with room");
        if took {
            self.turns.push((part, pools, band));
        }
    }

    /// The earliest turn ends: its request is given up, or its placing call picks a worker of
    /// each of its pools, where its part goes, and it is listed.
    fn place(&mut self, given_up: bool, picks: [usize; 2]) {
        let (part, pools, band) = self.turns.remove(0);
        if given_up {
            self.load_limits.unbook(pools);
            return;
        }
        let pair = pools & DECODES != 0;
        let decode = pair.then(|| Pair {
            decode_id: self.ids[1][picks[1]],
            ..Pair::default()
        });
        let target = Target {
            pair: decode,
            ..self.target(0, picks[0])
        };
        self.keys += 1;
        let key = Key::Seed(self.keys);
        let load_limits = &self.load_limits;
        assert!(self.admitted.record(key, load_limits, part, pools, &target));
        load_limits.unbook(pools);
        let listed = self.admitted.list_placed(
            load_limits,
            (part, pools, band),
            &target,
            Carried::default(),
        );
        let on = |pool: usize, worker: usize| {
            let kept = self.kept[pool][worker];
            Stands::Picked {
                worker,
                joined: kept.counted.then_some(kept.joined),
            }
        };
        self.requests.push(Request {
            key,
            part,
            listed: listed.expect("a band under the right"),
            sides: [Some(on(0, picks[0])), pair.then(|| on(1, picks[1]))],
        });
    }

    fn send(&mut self, at: usize, pool: usize, named: Side, to: Option<(usize, u32)>) {
        let (part, key) = (self.requests[at].part, self.requests[at].key);
        let (bit, side) = ([FIRST, DECODES][pool], [Side::Single, Side::Decode][pool]);
        let stood = self.requests[at].sides[pool];
        let Some((worker, held)) = to else {
            self.admitted.unbook(key, bit);
            self.requests[at].sides[pool] = Some(Stands::Untaken);
            let listed = Arc::clone(&self.requests[at].listed);
            self.load_limits.sent_listed(&listed, named, None);
            return;
        };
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
        let stated = if pool == 0 { held } else { 0 };
        let moved = self.admitted.sent_booked(
            (self.admitted.generation, key),
            bit,
            (id, 0),
            (tokens, Some(stated)),
        );
        let kept = &mut self.kept[pool][worker];
        let member = Some(Stands::Picked {
            worker,
            joined: Some(kept.joined),
        });
        assert_eq!(
            moved,
            kept.counted && stood == member,
            "only the same member can convert a booking"
        );
        if !moved {
            self.admitted.sent_left(id, 0, tokens, stated);
        }
        if kept.counted {
            let counts = [1, i64::from(part.tokens), uncached(pool, part.tokens, held)];
            add(&mut kept.since, counts);
        }
        self.requests[at].sides[pool] = Some(Stands::Sent {
            worker,
            held,
            at: sent,
        });
        let listed = Arc::clone(&self.requests[at].listed);
        self.load_limits
            .sent_listed(&listed, named, Some((part.tokens, held)));
    }

    /// Request `at` ends: each send ends in the counts and each part that still stands comes off
    /// its worker. A request put out restates the workers it was sent to, or `restate` where it
    /// was sent nowhere.
    fn end(&mut self, at: usize, out: bool, restate: (usize, usize)) {
        let request = self.requests.swap_remove(at);
        let mut went = Vec::new();
        for (pool, side) in request.sides.iter().enumerate() {
            if let Some(Stands::Sent {
                worker,
                held,
                at: sent,
            }) = *side
            {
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
        }
        self.admitted.unbook(request.key, FIRST | DECODES);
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
        let _ = self.admitted.restated_of(&target, &self.clock, self.now());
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

    /// What a worker's member holds of the host's parts, made fresh: the picks that stand on it,
    /// and the sends since its restate.
    fn on(&self, pool: usize, worker: usize) -> [i64; 3] {
        let mut on = self.picked(pool, worker);
        add(&mut on, self.kept[pool][worker].since);
        on
    }

    /// Each load limit's use made fresh: what each counted worker's restate stated, and what its
    /// member holds since.
    fn fresh(&self) -> Vec<f64> {
        let weights = WEIGHTS.iter();
        let fresh = weights.map(|&(pool, weights)| {
            let workers = (0..SIZES[pool]).filter(|worker| self.kept[pool][*worker].counted);
            let held: i64 = workers
                .map(|worker| {
                    let stated = weighed(self.kept[pool][worker].held, weights);
                    stated + weighed(self.on(pool, worker), weights)
                })
                .sum();
            held as f64
        });
        fresh.collect()
    }

    /// The checks of one step: each counted worker's own counts and each pool's turns out against
    /// the fresh ones, every use against the fresh one, and every listed request's credit against
    /// what it holds.
    fn check(&self, seed: u64, step: usize) {
        for pool in 0..2 {
            let out = self.load_limits.pools[pool].turns_out.load(Relaxed);
            assert_eq!(
                out as usize,
                self.out(pool),
                "seed {seed}, step {step}: the turns out on pool {pool}"
            );
            for worker in 0..SIZES[pool] {
                let named = (self.ids[pool][worker], 0);
                let member = self.admitted.member_of(&self.load_limits, pool, named);
                let counted = self.kept[pool][worker].counted;
                assert_eq!(member.is_some(), counted, "seed {seed}, step {step}");
                if let Some(member) = member {
                    let (requests, tokens, left) = member.load.on.read();
                    assert_eq!(
                        [requests, tokens, left],
                        self.on(pool, worker),
                        "seed {seed}, step {step}: worker {worker} of pool {pool}"
                    );
                }
            }
        }
        assert_eq!(
            self.uses(),
            self.fresh(),
            "seed {seed}, step {step}: the uses"
        );
        for request in &self.requests {
            for (rule, &(pool, weights)) in WEIGHTS.iter().enumerate() {
                let frees = weighed(self.load_limits.frees(&request.listed, pool), weights);
                let holds = weighed(request.holds(pool), weights);
                assert_eq!(
                    frees, holds,
                    "seed {seed}, step {step}, rule {rule}: the credit of {:?}",
                    request.sides
                );
            }
        }
    }
}

/// Adds `counts` to `sum`, count by count.
fn add(sum: &mut [i64; 3], counts: [i64; 3]) {
    sum.iter_mut()
        .zip(counts)
        .for_each(|(sum, count)| *sum += count);
}

/// One seeded sequence of `steps` moves, checked behind each, and ended with nothing live.
fn drifted(seed: u64, steps: usize) {
    let mut bed = Bed::new();
    let mut seeded = Seeded(seed);
    for step in 0..steps {
        bed.micros += 10;
        let live = bed.requests.len();
        match seeded.below(18) {
            0..=3 => {
                let tokens = 1 + seeded.below(64) as u32;
                let uncached = seeded.below(u64::from(tokens) + 1) as u32;
                let band = -50 - seeded.below(50) as i32;
                bed.turn(Part { tokens, uncached }, seeded.below(4) == 0, band);
            }
            4 | 16 | 17 if !bed.turns.is_empty() => {
                let picks = [0, 1].map(|pool| seeded.below(SIZES[pool] as u64) as usize);
                bed.place(seeded.below(5) == 0, picks);
            }
            5..=8 if live > 0 => {
                // A picked side, or a decode that a dispatch naming no target left chosen.
                let at = seeded.below(live as u64) as usize;
                let sides = bed.requests[at].sides;
                let sendable = (0..2).filter(|&pool| {
                    let picked = matches!(sides[pool], Some(Stands::Picked { .. }));
                    picked || (pool == 1 && sides[pool] == Some(Stands::Untaken))
                });
                if let Some(pool) = sendable.min() {
                    let to = (seeded.below(4) != 0).then(|| {
                        // Its picked worker three times in four, and else any of the pool.
                        let any = seeded.below(SIZES[pool] as u64) as usize;
                        let worker = match sides[pool] {
                            Some(Stands::Picked { worker, .. }) if seeded.below(4) != 0 => worker,
                            _ => any,
                        };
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
                    // A worker that joins again stands on a new member.
                    *kept = Kept {
                        counted: !kept.counted,
                        joined: kept.joined + 1,
                        ..Kept::default()
                    };
                    bed.staff(pool);
                }
            }
            _ => {}
        }
        bed.check(seed, step);
    }
    while !bed.turns.is_empty() {
        bed.place(true, [0, 0]);
    }
    while !bed.requests.is_empty() {
        bed.end(0, false, (0, 0));
    }
    for pool in 0..bed.kept.len() {
        for kept in &mut bed.kept[pool] {
            (kept.counted, kept.joined) = (true, kept.joined + u32::from(!kept.counted));
        }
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

#[test]
fn each_workers_counts_and_each_credit_read_as_fresh_ones_under_seeded_moves() {
    for seed in 1..=300 {
        drifted(seed, 300);
    }
}

#[test]
fn a_send_after_the_worker_rejoins_counts_on_the_new_member_before_a_restate() {
    let mut bed = Bed::new();
    let part = Part {
        tokens: 64,
        uncached: 16,
    };
    bed.turn(part, false, -50);
    bed.place(false, [0, 0]);
    for counted in [false, true] {
        let kept = &mut bed.kept[0][0];
        kept.counted = counted;
        kept.joined += 1;
        bed.staff(0);
    }
    bed.send(0, 0, Side::Single, Some((0, 8)));
    bed.check(0, 0);
    assert_eq!(bed.on(0, 0), [1, 64, 56]);
}

#[test]
fn each_dispatch_replaces_only_its_own_side_of_the_listing() {
    let mut bed = Bed::new();
    bed.turn(
        Part {
            tokens: 80,
            uncached: 70,
        },
        true,
        -50,
    );
    bed.place(false, [0, 0]);
    let limits = &bed.load_limits;
    let listed = &bed.requests[0].listed;
    let credits = || [0, 1].map(|pool| limits.frees(listed, pool));
    assert_eq!(credits(), [[1, 80, 70], [1, 80, 0]]);
    limits.sent_listed(listed, Side::Prefill, Some((100, 20)));
    assert_eq!(credits(), [[1, 100, 80], [1, 80, 0]]);
    limits.sent_listed(listed, Side::Decode, None);
    assert_eq!(credits(), [[1, 100, 80], [0; 3]]);
    limits.sent_listed(listed, Side::Decode, Some((40, 0)));
    assert_eq!(credits(), [[1, 100, 80], [1, 40, 0]]);
}

/// A decode's credit is what a count of sends holds of it: under 2^31 tokens.
#[test]
fn a_decode_is_credited_no_more_than_its_count_holds() {
    let mut bed = Bed::new();
    bed.turn(
        Part {
            tokens: 80,
            uncached: 70,
        },
        true,
        -50,
    );
    bed.place(false, [0, 0]);
    let (limits, listed) = (&bed.load_limits, &bed.requests[0].listed);
    limits.sent_listed(listed, Side::Decode, Some((1 << 31, 0)));
    assert_eq!(limits.frees(listed, 1), [1, (1 << 31) - 1, 0]);
}
