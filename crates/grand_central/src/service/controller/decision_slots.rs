//! The decision slots: the threads the controller's decisions run on,
//! each behind one bounded queue.
//!
//! A model's decisions all run on one decider ([`DecisionSlots::of`]; a decode call's, on its
//! lease's file's), so what a model's decisions write has one writer and a stream's requests for
//! one model are decided in the order it sent them. No runtime thread decides or waits for a
//! decision: a stream's reader hands a request over ([`DecisionSlots::submit`]) or is told at once
//! that the queue is full, and the answer comes back on the stream's own queue. A gateway's reach,
//! wires and vetoes bound what a decision may pick before any stage runs
//! ([`super::gateway_places`]); a positive subset hint is read by no stage.
//!
//! Each decider issues into a file of leases of its own and, at work, applies what sessions hand to
//! it ([`MemoryStore::at_work`]): a decision reads its own file behind everything handed to it, and
//! a row another file books lags by that file's next take. A lease leaves its file where its answer
//! does not leave (its last read, or its stream's send, queue or end stops it), at its gateway's
//! word (`Completed`, `Released`, the gateway's end), or past its dispatch deadline at its file's
//! next issue or the gateways' sweep ([`MemoryStore::issue_decided`]). One whose answer was lost
//! after its stream's send, or whose decision panicked past its issue, stands until its gateway
//! asks the request again or its deadline passes. A stage is notified of the lease's issue,
//! dispatch and each of these ends; a lifecycle call that panics is held there ([`lifecycle`]).
//!
//! # Invariants
//!
//! - An answer leaves under the term it was made under, or it does not leave: the fence is
//!   read before anything is built and again at the hand-over ([`Deciding::decide`]).
//! - A lease whose answer fails the last read is given up at once ([`MemoryStore::give_up`]),
//!   or for a decode call its one issue is taken back ([`MemoryStore::unissue_decode`]).
//! - What this build has no decision for is `Busy` with no reason, counted by cause but for an
//!   unproven list ([`DecideStats`]), for its gateway to decide: no policy's word leaves here.
//! - A decision that panics costs its own request alone. A thread that unwinds elsewhere is
//!   reported ([`DecisionSlots::ended`]) for the controller to stop, leaving the lead.
//! - At the first answer at or past its term's mark ([`past_mark`]) a leader is told to hand the
//!   lease over, once a term and not under the last ([`Deciding::leave_at`]).

use std::{
    array, io, mem,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError},
        Arc, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::load::state::{LoadReceiver, LoadSnapshot};
use tokio::sync::{
    mpsc::{self, error::TrySendError as AnswerError},
    watch,
};
use tracing::{error, info, warn};

use super::{
    frame_decision::{
        self,
        filing::{self, DecodeUnissued},
        FrameBuffers,
    },
    frame_loads::FrameLoads,
    lifecycle,
    replication::election::Leadership,
    wire::{self, Checked},
};
use crate::{
    engine::{
        decision::{Decision, Overlap, OverlapSource, NO_STAGE},
        decision_engine::{DecisionRefused, DecodeRefused},
        decision_slot::DecisionSlot,
        explain::{DecisionRecord, SampleCount, Samples},
        framework::{release, Engine},
        in_process::{self, Asker},
        view::{fingerprint, Phase},
    },
    service::{
        elector::term_said,
        proto::{self, busy::Reason},
    },
    store::{
        AtWork, DecodeIssue, GatewayId, Hand, LeaseRefused, LookOutcome, MemoryStore, StoreSnapshot,
    },
    tracking::lease::{Lease, LeaseId, ReleaseReason, DISPATCH_TTL},
    worker_host::{Members, Objects},
};

/// Deciders count candidates excluded by gateway wires, requests with cut hashes and
/// the time of every answer, including a `Busy` after a panic. Each part has its own
/// cache lines so deciders with separate parts never write to the same line.
#[derive(Debug, Default)]
#[repr(align(128))]
pub(crate) struct Part {
    /// Candidates the wires of their decision's gateway took from its
    /// view, members that share no wire with it.
    pub(crate) undialed: AtomicU64,
    /// Requests that carried more block hashes than their generation
    /// reads of them.
    pub(crate) hashes_cut: AtomicU64,
    /// Answer times in the order of [`DecideStats::OUTCOMES`].
    answer_times: [AnswerTimes; 2],
    /// Chosen worker's cached prefix overlap ratio for decisions that state one.
    match_ratios: MatchRatios,
}

/// Inclusive upper bounds. The last bucket holds times beyond them all.
pub(crate) const ANSWER_TIME_BOUNDS: [Duration; 13] = [
    Duration::from_micros(10),
    Duration::from_micros(25),
    Duration::from_micros(50),
    Duration::from_micros(100),
    Duration::from_micros(250),
    Duration::from_micros(500),
    Duration::from_millis(1),
    Duration::from_micros(2_500),
    Duration::from_millis(5),
    Duration::from_millis(10),
    Duration::from_millis(25),
    Duration::from_millis(50),
    Duration::from_millis(100),
];
const ANSWER_BUCKETS: usize = ANSWER_TIME_BOUNDS.len() + 1;
/// Decile upper bounds (`0, 0.1, ..., 1`) plus `+Inf`, matching the gateway's histogram.
pub(crate) const MATCH_RATIO_BUCKETS: usize = 12;
/// Fixed-point denominator for `smg_cache_aware_match_ratio_sum` (`10^12`).
pub(crate) const MATCH_RATIO_SCALE: u64 = 1_000_000_000_000;
const MATCH_RATIO_STEP: u64 = MATCH_RATIO_SCALE / 10;

#[derive(Debug)]
struct Histogram<const BUCKETS: usize> {
    /// The low bit selects the batch. The other bits count reservations in it.
    active: AtomicU64,
    batches: [HistogramBatch<BUCKETS>; 2],
}

impl<const BUCKETS: usize> Default for Histogram<BUCKETS> {
    fn default() -> Self {
        Self {
            active: AtomicU64::new(0),
            batches: array::from_fn(|_| HistogramBatch::default()),
        }
    }
}

#[derive(Debug)]
struct HistogramBatch<const BUCKETS: usize> {
    buckets: [AtomicU64; BUCKETS],
    low: AtomicU64,
    high: AtomicU64,
}

impl<const BUCKETS: usize> Default for HistogramBatch<BUCKETS> {
    fn default() -> Self {
        Self {
            buckets: array::from_fn(|_| AtomicU64::new(0)),
            low: AtomicU64::new(0),
            high: AtomicU64::new(0),
        }
    }
}

impl<const BUCKETS: usize> Histogram<BUCKETS> {
    #[must_use = "increment the bucket with release ordering to publish the observation"]
    fn add(&self, bucket: usize, amount: u128) -> &AtomicU64 {
        let active = self.active.fetch_add(2, Ordering::Acquire);
        let batch = &self.batches[(active & 1) as usize];
        if amount != 0 {
            let before = batch.low.fetch_add(amount as u64, Ordering::Relaxed);
            let carries = (u128::from(before) + amount) >> u64::BITS;
            if carries != 0 {
                batch.high.fetch_add(carries as u64, Ordering::Relaxed);
            }
        }
        &batch.buckets[bucket]
    }
}

#[derive(Debug)]
struct HistogramTotals<const BUCKETS: usize> {
    pending: [u64; PARTS],
    buckets: [u64; BUCKETS],
    sum: u128,
}

impl<const BUCKETS: usize> Default for HistogramTotals<BUCKETS> {
    fn default() -> Self {
        Self {
            pending: [0; PARTS],
            buckets: [0; BUCKETS],
            sum: 0,
        }
    }
}

impl<const BUCKETS: usize> HistogramTotals<BUCKETS> {
    /// A scrape adds a closed batch only when every reservation has a bucket.
    /// Until then it leaves both batches in place and deciders keep writing to the active one.
    fn collect(&mut self, index: usize, histogram: &Histogram<BUCKETS>) {
        let state = histogram.active.load(Ordering::Relaxed);
        let active = (state & 1) as usize;
        let next = active ^ 1;
        let pending = self.pending[index];
        if pending != 0 && !self.drain(&histogram.batches[next], pending) {
            return;
        }
        self.pending[index] = 0;
        if state >> 1 == 0 {
            return;
        }
        // A decider reserving the next batch must see its counters cleared.
        let count = histogram.active.swap(next as u64, Ordering::Release) >> 1;
        if !self.drain(&histogram.batches[active], count) {
            self.pending[index] = count;
        }
    }

    fn drain(&mut self, batch: &HistogramBatch<BUCKETS>, count: u64) -> bool {
        let buckets = batch
            .buckets
            .each_ref()
            .map(|bucket| bucket.load(Ordering::Acquire));
        if buckets.iter().sum::<u64>() != count {
            return false;
        }
        for (index, observations) in buckets.into_iter().enumerate() {
            self.buckets[index] += observations;
            batch.buckets[index].store(0, Ordering::Relaxed);
        }
        let low = batch.low.swap(0, Ordering::Relaxed);
        let high = batch.high.swap(0, Ordering::Relaxed);
        self.sum += (u128::from(high) << u64::BITS) | u128::from(low);
        true
    }
}

#[derive(Debug, Default)]
struct AnswerTimes(Histogram<ANSWER_BUCKETS>);

impl AnswerTimes {
    /// The bucket publishes both words of the sum, even when deciders share this part.
    fn record(&self, took: Duration) {
        self.add_time(took).fetch_add(1, Ordering::Release);
    }

    #[must_use = "increment the bucket with release ordering to publish the answer"]
    fn add_time(&self, took: Duration) -> &AtomicU64 {
        let bucket = ANSWER_TIME_BOUNDS.partition_point(|bound| *bound < took);
        self.0.add(bucket, took.as_nanos())
    }
}

#[derive(Debug, Default)]
struct MatchRatios(Histogram<MATCH_RATIO_BUCKETS>);

impl MatchRatios {
    fn record(&self, blocks: u16, of: u16) {
        self.add_ratio(blocks, of).fetch_add(1, Ordering::Release);
    }

    #[must_use = "increment the bucket with release ordering to publish the observation"]
    fn add_ratio(&self, blocks: u16, of: u16) -> &AtomicU64 {
        let (bucket, scaled) = match_ratio_bin(blocks, of);
        self.0.add(bucket, u128::from(scaled))
    }
}

fn match_ratio_bin(blocks: u16, of: u16) -> (usize, u64) {
    if blocks == 0 {
        return (0, 0);
    }
    if blocks == of {
        return (MATCH_RATIO_BUCKETS - 2, MATCH_RATIO_SCALE);
    }
    let of = u64::from(of);
    let scaled = (u64::from(blocks) * MATCH_RATIO_SCALE + of / 2) / of;
    // Rounding error (<= 0.5e-12) is six orders of magnitude below the smallest gap
    // between any u16 fraction and a decile boundary (>= 1 / 655_350).
    let bucket = (scaled.saturating_add(MATCH_RATIO_STEP - 1) / MATCH_RATIO_STEP)
        .min((MATCH_RATIO_BUCKETS - 1) as u64);
    (bucket as usize, scaled)
}

/// One of the parts' counts, summed over `parts`.
pub(crate) fn summed(parts: &[Part], count: impl Fn(&Part) -> &AtomicU64) -> u64 {
    let parts = parts.iter();
    parts.map(|part| count(part).load(Ordering::Relaxed)).sum()
}

/// A request as its decision slot takes it.
#[derive(Clone, Copy)]
pub(crate) struct DecisionCall<'a, A> {
    pub(crate) request: &'a A,
    pub(crate) gateway: GatewayId,
    /// The decider's first read of its clock: the decision's instant.
    pub(crate) now: Instant,
    /// What is left of the request's budget at that instant.
    pub(crate) left: Duration,
    /// The decider's place at its file of leases: a decision whose profile may refuse by a
    /// report of leases applies what waits through it. `None` for a caller with no place.
    pub(crate) place: Option<&'a AtWork>,
    /// The term the request was judged under: a ticket its decision
    /// issues bears it ([`DecisionCall::asker`]).
    pub(crate) term: u64,
}

impl<'a, A> DecisionCall<'a, A> {
    /// When the dispatch span of a lease filed for the request ends: the
    /// span counts from the read the request was taken at.
    pub(crate) fn due(&self) -> Instant {
        self.now + DISPATCH_TTL
    }
}

/// The counter at which a term's leader is told to leave: three quarters of the ids a term
/// mints, so a term whose leader leaves there never reaches the counter's end.
pub(crate) const TERM_MARK: u32 = 3 << 30;

/// Whether `id` is at or past its term's mark ([`TERM_MARK`]): the counter
/// is the id's low half, as the contract lays an id out. At or past, and
/// not the mark's own id alone: the mint steps over an id on file, and a
/// term's ids need not all pass through one decider.
pub(crate) fn past_mark(id: LeaseId) -> bool {
    (id.0 & u64::from(u32::MAX)) >= u64::from(TERM_MARK)
}

/// The decider a model's decisions run on among `deciders` of them: the
/// model is the key, so what a model's decisions write has one writer.
pub(crate) fn decider_of(model: &str, deciders: usize) -> usize {
    let deciders = u64::try_from(deciders.max(1)).unwrap_or(1);
    usize::try_from(fingerprint(model.as_bytes()) % deciders).unwrap_or(0)
}

/// What the deciders and the streams count on the controller's own side,
/// for its scrape to render: each `Busy` by its reason, the requests this
/// build has no decision for by cause, the requests whose block hashes
/// were cut, the answers no stream took, the candidates a gateway's wires
/// took from its decisions, and the decisions cut at their last read with
/// their budget or their lease's dispatch span all but gone. Each decider
/// also counts the time of every answer ([`DecideStats::answer_times`]).
#[derive(Debug, Default)]
pub(crate) struct DecideStats {
    busy: [AtomicU64; 9],
    /// Decisions that panicked.
    faults: AtomicU64,
    /// Requests with no decision over worker lists: an encode-phase frame that states no
    /// `DecideRequest.encode`, and a decode frame naming no lease under a plan that pairs it.
    pair_sides: AtomicU64,
    /// Requests that carried their prompt as text.
    texts: AtomicU64,
    /// Requests whose decider's thread had ended.
    gone: AtomicU64,
    /// Answers a stream's queue had no place for. A stream's window rules
    /// it out: its requests in flight are at most its queue's places.
    dropped_full: AtomicU64,
    /// Answers whose stream had ended: at their decider's send, or with
    /// them still in its queue.
    dropped_gone: AtomicU64,
    /// [`Self::undialed`], [`Self::hashes_cut`], [`Self::answer_times`] and
    /// [`Self::match_ratios`] sum these parts.
    parts: [Part; PARTS],
    /// Only scrapes take these locks.
    totals: [Mutex<HistogramTotals<ANSWER_BUCKETS>>; 2],
    /// Only scrapes take this lock.
    match_ratio_totals: Mutex<HistogramTotals<MATCH_RATIO_BUCKETS>>,
    /// Decisions cut at their last read, with under 1 µs of budget or 1 ms of dispatch span
    /// left: `Busy` under the reason a late arrival is told, and this count is of them alone.
    outlasted: AtomicU64,
    /// Picks the store minted no lease for, its term's ids spent or the term past an id's
    /// width: `Busy` with no reason, since a pick with no lease is no answer.
    unleased: AtomicU64,
    /// Picks of a worker the store's lookup does not list ([`LeaseRefused::NoMember`]): no lease,
    /// `Busy` with no reason. One that lost its term or budget by the last read is not counted.
    no_member: AtomicU64,
    /// Requests with no pick under the unbound start (no document, or the start's document
    /// waits for the replica's first lead): `Busy` with no reason.
    awaited: AtomicU64,
    again: [AtomicU64; 2],
}

/// Decision counts and answer times have multiple writers when deciders outnumber parts.
const PARTS: usize = 16;

/// Identifies the metric series for a count reported by [`DecideStats::observe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecideCounter {
    /// The reason's wire number indexes [`DecideStats::BUSY`].
    Busy(usize),
    Fault,
    PairSide,
    PromptText,
    DeciderGone,
    LeaseIdsSpent,
    DocumentAwaited,
    NoMember,
    HashesCut,
    QueueFull,
    StreamGone,
    /// A gateway retry ended no lease (0, `none`) or one awaiting dispatch (1, `ended`).
    AskedAgain(usize),
    Undialed,
    BudgetOutlasted,
}

impl DecideStats {
    /// The reasons of a `Busy`, in the order of their numbers on the wire.
    pub(crate) const BUSY: [&'static str; 9] = [
        "unspecified",
        "queue_depth",
        "no_credit",
        "budget_gone_on_arrival",
        "not_leader",
        "decode_no_lease",
        "decode_not_chosen",
        "decode_prefill_not_held",
        "decode_stands",
    ];

    fn record_busy(&self, reason: Reason) {
        if let Some(count) = self.busy.get(reason as usize) {
            count.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_fault(&self) {
        self.faults.fetch_add(1, Ordering::Relaxed);
    }

    fn record_unsent(&self, refused: &AnswerError<wire::Decided>) {
        match refused {
            AnswerError::Full(_) => {
                self.dropped_full.fetch_add(1, Ordering::Relaxed);
            }
            AnswerError::Closed(_) => self.record_stream_drops(1),
        }
    }

    pub(super) fn record_decider_gone(&self) {
        self.gone.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_stream_drops(&self, dropped: u64) {
        self.dropped_gone.fetch_add(dropped, Ordering::Relaxed);
    }

    /// Reports each counter once. Writers can advance between reads.
    pub(super) fn observe(&self, mut record: impl FnMut(DecideCounter, u64)) {
        let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
        for (reason, count) in self.busy.iter().enumerate() {
            record(DecideCounter::Busy(reason), read(count));
        }
        record(DecideCounter::Fault, read(&self.faults));
        record(DecideCounter::PairSide, read(&self.pair_sides));
        record(DecideCounter::PromptText, read(&self.texts));
        record(DecideCounter::DeciderGone, read(&self.gone));
        record(DecideCounter::LeaseIdsSpent, read(&self.unleased));
        record(DecideCounter::DocumentAwaited, read(&self.awaited));
        record(DecideCounter::NoMember, read(&self.no_member));
        record(DecideCounter::HashesCut, self.hashes_cut());
        record(DecideCounter::QueueFull, read(&self.dropped_full));
        record(DecideCounter::StreamGone, read(&self.dropped_gone));
        for (lease, count) in self.again.iter().enumerate() {
            record(DecideCounter::AskedAgain(lease), read(count));
        }
        record(DecideCounter::Undialed, self.undialed());
        record(DecideCounter::BudgetOutlasted, read(&self.outlasted));
    }

    /// The part decider `index` counts in.
    fn part(&self, index: usize) -> &Part {
        &self.parts[index % PARTS]
    }

    /// Candidates the wires took, over every decider.
    fn undialed(&self) -> u64 {
        self.whole(|part| &part.undialed)
    }

    /// Requests whose block hashes were cut, over every decider.
    fn hashes_cut(&self) -> u64 {
        self.whole(|part| &part.hashes_cut)
    }

    /// One of a part's counts, summed over the parts.
    fn whole(&self, count: impl Fn(&Part) -> &AtomicU64) -> u64 {
        summed(&self.parts, count)
    }

    /// The decider's answer, before the stream checks the term and dispatch span again.
    pub(crate) const OUTCOMES: [&'static str; 2] = ["decision", "busy"];

    /// Each bucket's own count and the total nanoseconds of those same answers.
    pub(crate) fn answer_times(&self, outcome: usize) -> ([u64; ANSWER_BUCKETS], u128) {
        let mut totals = self.totals[outcome].lock();
        for (index, part) in self.parts.iter().enumerate() {
            totals.collect(index, &part.answer_times[outcome].0);
        }
        (totals.buckets, totals.sum)
    }

    /// Each decile bucket's own count and the scaled sum (`* MATCH_RATIO_SCALE`).
    pub(crate) fn match_ratios(&self) -> ([u64; MATCH_RATIO_BUCKETS], u128) {
        let mut totals = self.match_ratio_totals.lock();
        for (index, part) in self.parts.iter().enumerate() {
            totals.collect(index, &part.match_ratios.0);
        }
        (totals.buckets, totals.sum)
    }
}

/// The requests one decider's queue holds: one stream's window, and at the design's cost of a
/// decision one cross-node budget of waiting; a request behind it is told to decide locally.
pub(crate) const QUEUE_DEPTH: usize = 128;

/// The shortest wait between looks at a decider's file while a lease is on it and no job is at
/// hand ([`Deciding::wait`]): the lag, plus a wake, of a frame handed while frames flow.
const LOOK_FLOOR: Duration = Duration::from_millis(1);

/// The longest such wait, reached by doubling behind each look that applied no frame: the lag of
/// a quiet file's first frame, for some sixty wakes a second where the floor would cost a thousand.
const LOOK_CAP: Duration = Duration::from_millis(16);

/// The clock a decider reads, twice a decision.
pub(crate) type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// What a decider calls once it handed over a term's first answer at or
/// past the mark: the election's planned hand-over, handed that term.
pub(crate) type Leave = Box<dyn Fn(u64) + Send + Sync>;

/// What the deciders share of a term's mark: the word, and the highest term
/// it was said under, so one decider says it and once.
#[derive(Default)]
struct Mark {
    /// The word ([`DecisionSlots::leave_through`]): none until the election
    /// runs.
    leave: OnceLock<Leave>,
    /// The highest term whose word was said, or was found to have none to
    /// say: the last term a replica can take.
    said: AtomicU64,
}

#[derive(Default)]
struct Shared {
    mark: Mark,
    /// One lock per decider, laid out on the first kept sample.
    samples: OnceLock<Box<[Mutex<Samples>]>>,
}

type Answered = Result<(u64, Decision, Option<wire::Leased>), Reason>;

impl Shared {
    /// Runs `order` and, where `count` keeps it, samples its answer for Explain (a pick or shed
    /// past the last read). The decider's seat is locked only to keep a sample.
    #[cold]
    #[inline(never)]
    fn sampled(
        &self,
        (index, deciders): (usize, usize),
        count: &mut SampleCount,
        engine: &Engine,
        taken: &DecisionCall<'_, Checked>,
        order: impl FnOnce() -> Answered,
    ) -> Answered {
        // Under a document that matches by a request's estimated uncached
        // tokens a decision leaves what it took of its frame with this
        // thread. Nothing of an earlier frame waits behind this take.
        let estimates = engine.matches_by_estimate();
        if estimates {
            frame_decision::estimate_taken();
        }
        let answer = order()?;
        if count.keeps(answer.0, engine, &answer.1) {
            let seats = self
                .samples
                .get_or_init(|| (0..deciders).map(|_| Mutex::default()).collect());
            let mut samples = seats[index].lock();
            // The record names the binding its request resolved to by its frame's facts, read
            // again here; a decode call's is its pair's binding at the prefill, whatever phase
            // its frame states.
            let request = &taken.request;
            let mut lists = wire::Lists::default();
            let read = lists.of(request);
            let mut facts = request.facts(&read, 0, 0);
            // No frame carries an estimate. Where the decision took one,
            // the facts state it as the request made of the frame did: the
            // record names the binding that the estimate found.
            if estimates {
                let (held, block) = frame_decision::estimate_taken();
                if held != 0 {
                    facts.held_blocks = held;
                    facts.block_size = block;
                }
            }
            let binding = match request.decode_of() {
                Some(_) => engine.pair_position_of(&facts),
                None => engine.binding_position_of(&facts, request.phase()),
            };
            let asked = (taken.now, taken.gateway, request.id());
            samples.push(answer.0, binding, asked, &answer.1, None, [None; 2]);
        }
        Ok(answer)
    }
}

/// What every decider reads.
#[derive(Clone)]
pub(crate) struct Reads {
    pub(crate) store: Arc<MemoryStore>,
    /// The replica's worker objects: a decision is made over the list
    /// their registry holds for its model.
    pub(crate) objects: Arc<Objects<Members>>,
    /// The channel of the replica's load monitor: a decision reads the
    /// reports of the snapshot that stands on it.
    pub(crate) loads: LoadReceiver,
    /// The replica's reader of who leads: a decision reads the fence through it twice, and a
    /// `Busy` and a `Credit` carry the highest term it knows.
    pub(crate) lead: Leadership,
    pub(crate) clock: Clock,
    pub(crate) counts: Arc<DecideStats>,
}

impl Reads {
    /// The `Busy` that answers the request `id` for `reason`, under the
    /// highest term this replica knows, counted at its reason.
    pub(crate) fn busy(&self, id: Vec<u8>, reason: Reason) -> proto::DecideAnswer {
        self.counts.record_busy(reason);
        wire::busy(id, self.lead.known_term(), reason)
    }
}

/// One request on its way to its decider. The job is a few words: its
/// frame's record goes by its pointer, so a queue's slot holds no frame and
/// no hand on the way copies one.
pub(crate) struct Job {
    pub(crate) request: Box<Checked>,
    /// The gateway the request's stream is: the view is built as that
    /// gateway reaches the pool, under its own vetoes.
    pub(crate) gateway: GatewayId,
    /// When the stream's reader took the frame: the budget counts from it.
    pub(crate) received: Instant,
    /// The stream's own queue of answers. A decider never waits on it: an answer a full or a
    /// closed queue does not take is dropped, and counted.
    pub(crate) answers: mpsc::Sender<wire::Decided>,
}

/// Why a request took no place in its decider's queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// The queue holds its depth.
    Full,
    /// The decider's thread is gone.
    Gone,
}

/// The decision slots. Their drop ends each thread, after the requests its
/// queue still holds.
pub(crate) struct DecisionSlots {
    /// Each decider's queue, at its index.
    queues: Box<[SyncSender<Job>]>,
    /// Shows `true` once a decider's thread unwound.
    told: Arc<watch::Sender<bool>>,
    /// What a stream's reader reads beside its deciders: the clock that stamps a frame's
    /// receipt and the term its own answers carry.
    reads: Reads,
    shared: Arc<Shared>,
}

/// A decider's thread holds one: it tells when the thread unwinds. A thread
/// that returns, at the queue's end, tells nothing.
struct Unwound(Arc<watch::Sender<bool>>);

impl Drop for Unwound {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.send_replace(true);
        }
    }
}

impl DecisionSlots {
    /// Starts `deciders` threads, each behind a queue of `depth` requests:
    /// at least one thread and at most `DecisionSlot::COUNT`, and a queue of at
    /// least one. Refused over a store whose files were laid for another
    /// count of deciders.
    pub(crate) fn start(deciders: usize, depth: usize, reads: &Reads) -> io::Result<Self> {
        // A decider issues into a file of its own: the store was made for
        // this count of deciders, or its one file would have two writers.
        let deciders = deciders.clamp(1, DecisionSlot::COUNT);
        if reads.store.decision_slots() != deciders {
            let files = "the store's files of leases are not one a decider";
            return Err(io::Error::new(io::ErrorKind::InvalidInput, files));
        }
        // A replica's shared state gave the store its word already, and the
        // first stays: this gives it for deciders started with no such state.
        lifecycle::tells(&reads.store, &reads.objects);
        let told = Arc::new(watch::Sender::new(false));
        let shared = Arc::new(Shared::default());
        let queues = (0..deciders)
            .map(|index| {
                let (queue, jobs) = sync_channel(depth.max(1));
                let decider = Deciding {
                    reads: reads.clone(),
                    frames: FrameBuffers::default(),
                    loads: FrameLoads::of(reads.loads.clone()),
                    sample_count: SampleCount::default(),
                    faulted: false,
                    caught: false,
                    index,
                    marked: None,
                    shared: Arc::clone(&shared),
                    working: None,
                    name: u8::try_from(index).ok().map(DecisionSlot::new),
                };
                watched(index, &told, move || decider.run(&jobs)).map(|_running| queue)
            })
            .collect::<io::Result<_>>()?;
        Ok(Self {
            queues,
            told,
            reads: reads.clone(),
            shared,
        })
    }

    /// Shows `true` once a decider's thread unwound outside a decision: its
    /// models have no decider from then on. The word is awaited by its
    /// value (`wait_for`), never by a change: a receiver made after the
    /// unwind has seen it.
    pub(crate) fn ended(&self) -> watch::Receiver<bool> {
        self.told.subscribe()
    }

    /// Hands the deciders the word a term's mark says: the decider that
    /// hands over a term's first answer at or past the mark ([`past_mark`])
    /// calls `leave` with that term once that answer is handed over. Set
    /// once, when the election runs: a second call changes nothing.
    pub(crate) fn leave_through(&self, leave: impl Fn(u64) + Send + Sync + 'static) {
        let _ = self.shared.mark.leave.set(Box::new(leave));
    }

    /// Scans one seat at a time for a record kept under the term read.
    pub(crate) fn explain(
        &self,
        term: u64,
        gateway: GatewayId,
        request_id: &[u8],
    ) -> Option<DecisionRecord> {
        let seats = self.shared.samples.get()?;
        let key = fingerprint(request_id);
        seats
            .iter()
            .filter_map(|seat| seat.lock().find(term, gateway, key))
            .max_by_key(|record| record.at)
    }

    /// The decider `model`'s decisions run on: every request for a model
    /// goes to one, whichever stream carries it.
    pub(crate) fn of(&self, model: &str) -> usize {
        decider_of(model, self.queues.len())
    }

    /// The deciders' clock. A stream's reader stamps a frame's receipt by
    /// it, so a budget is counted on one clock.
    pub(crate) fn now(&self) -> Instant {
        (self.reads.clock)()
    }

    /// The highest term this replica knows ([`Leadership::known_term`]),
    /// which a `Credit` carries.
    pub(crate) fn known_term(&self) -> u64 {
        self.reads.lead.known_term()
    }

    /// A `Busy` of a stream's reader ([`Reads::busy`]).
    pub(crate) fn busy(&self, id: Vec<u8>, reason: Reason) -> proto::DecideAnswer {
        self.reads.busy(id, reason)
    }

    /// What the deciders and their streams count.
    pub(crate) fn counts(&self) -> &Arc<DecideStats> {
        &self.reads.counts
    }

    /// Hands `job` to its decider, without waiting: its model's, or for a
    /// decode call the one whose file holds the call's lease
    /// ([`MemoryStore::file_of`]). A file is its decider's own, so a
    /// decode call is decided, and its issue taken back, by the thread at
    /// work at its lease's file, whatever model the call names and
    /// whichever term minted the lease. A file past the queues, which a
    /// store built with a file a decider never names, falls to the
    /// model's decider. `Some` is the request back with why it took no
    /// place: its submitter answers it.
    pub(crate) fn submit(&self, job: Job) -> Option<(Refused, Job)> {
        let home = job.request.decode_of().and_then(|lease| {
            let file = self.reads.store.file_of(lease);
            self.queues.get(file)
        });
        let queue = home.unwrap_or_else(|| &self.queues[self.of(job.request.model())]);
        match queue.try_send(job) {
            Ok(()) => None,
            Err(TrySendError::Full(job)) => Some((Refused::Full, job)),
            Err(TrySendError::Disconnected(job)) => Some((Refused::Gone, job)),
        }
    }
}

/// Starts decider `index`'s thread. The thread holds the guard that tells
/// its unwind, whatever it runs.
fn watched(
    index: usize,
    told: &Arc<watch::Sender<bool>>,
    run: impl FnOnce() + Send + 'static,
) -> io::Result<thread::JoinHandle<()>> {
    let unwound = Unwound(Arc::clone(told));
    thread::Builder::new()
        .name(format!("decide-{index}"))
        .spawn(move || {
            let _unwound = unwound;
            run();
        })
}

/// One deciding thread.
struct Deciding {
    reads: Reads,
    frames: FrameBuffers,
    /// The newest snapshot of the load monitor, held between frames.
    loads: FrameLoads,
    sample_count: SampleCount,
    /// The last decision panicked: a streak of them writes one line.
    faulted: bool,
    /// The engine caught a panic of the decision in hand ([`frame_decision::decide`]): the
    /// decider counts it as one it caught itself.
    caught: bool,
    /// Its place among the deciders, which names its part of a count.
    index: usize,
    /// The term of the answer in hand where its lease's id is at or past
    /// the term's mark: the word follows the answer's hand-over.
    marked: Option<u64>,
    shared: Arc<Shared>,
    /// Its seat at its own file of leases, taken at its first job ([`MemoryStore::at_work`]):
    /// at work while it has a job at hand, on its watch while a lease stands on the file.
    working: Option<AtWork>,
    /// Its name among the host's deciders, which its thread acts as while
    /// it decides ([`DecisionSlot::enter`]): none past the names a host gives.
    name: Option<DecisionSlot>,
}

impl Deciding {
    /// Decides until the queue's last handle is dropped. With a job at hand the decider is at
    /// work at its own file of leases and applies what the sessions hand to it ([`AtWork`]);
    /// it leaves that work before it waits on an empty queue ([`Self::wait`]).
    fn run(mut self, jobs: &Receiver<Job>) {
        loop {
            let job = match jobs.try_recv() {
                Ok(job) => job,
                Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => {
                    let Some(job) = self.wait(jobs) else { break };
                    job
                }
            };
            // The thread acts as its decider for this job: a local, so the
            // name is let go where the job ends.
            let _acting = self.name.map(DecisionSlot::enter);
            // Its seat is at the file its name finds. It says it works and
            // takes its turn before its first decision.
            match &mut self.working {
                Some(seat) => seat.work(),
                None => self.working = Some(self.reads.store.at_work()),
            }
            let Job {
                request,
                gateway,
                received,
                answers,
            } = job;
            let answer = self.answer(request, gateway, received);
            // An answer its stream does not take is counted, and the lease
            // it carries is given up: no gateway will name a dispatch for
            // it. The word of the answer's term's mark follows either way.
            if let Err(refused) = answers.try_send(answer) {
                self.reads.counts.record_unsent(&refused);
                self.unsent(gateway, refused.into_inner());
            }
            if let Some(term) = self.marked.take() {
                self.leave_at(term);
            }
        }
        // The queue's last handle is gone: the work drops here too.
        self.rest();
    }

    /// Waits for the next job on an empty queue; `None` once the queue's last handle is dropped.
    /// While a lease stands on its file the decider keeps its watch: it looks again within
    /// [`LOOK_FLOOR`] behind a job or a look that applied a frame, twice the last period behind
    /// one that applied none, up to [`LOOK_CAP`]. With no lease it waits with no bound. A
    /// controller's only decider rests: its watch would move no apply off a thread with work.
    fn wait(&mut self, jobs: &Receiver<Job>) -> Option<Job> {
        // A store's files are laid where it is built, so this count never changes under a decider.
        if self.reads.store.decision_slots() == 1 {
            self.rest();
            return jobs.recv().ok();
        }
        self.wait_by(|within| match within {
            Some(period) => jobs.recv_timeout(period),
            None => jobs.recv().map_err(RecvTimeoutError::from),
        })
    }

    /// [`Self::wait`] over `receive`, its queue's receive: within the
    /// period it is handed, and with no bound where it is handed none.
    fn wait_by(
        &mut self,
        mut receive: impl FnMut(Option<Duration>) -> Result<Job, RecvTimeoutError>,
    ) -> Option<Job> {
        let mut found = self.look();
        let mut period = LOOK_FLOOR;
        loop {
            let within = (found != LookOutcome::Ended).then_some(period);
            match receive(within) {
                Ok(job) => return Some(job),
                Err(RecvTimeoutError::Disconnected) => return None,
                Err(RecvTimeoutError::Timeout) => {
                    found = self.look();
                    period = match found {
                        LookOutcome::Fed => LOOK_FLOOR,
                        LookOutcome::Quiet | LookOutcome::Ended => (2 * period).min(LOOK_CAP),
                    };
                }
            }
        }
    }

    /// A look at the decider's file with no job at hand ([`AtWork::look`]): it leaves its work,
    /// applies what was handed since its last take, outside any decision, and says what stands
    /// of its watch (`Ended` before its first job). A lifecycle call that panics there is held
    /// ([`lifecycle::tells`]): it costs no request and ends no decider.
    fn look(&mut self) -> LookOutcome {
        self.working
            .as_mut()
            .map_or(LookOutcome::Ended, AtWork::look)
    }

    /// Leaves the decider's work at the leases' file and ends its watch:
    /// the thread owes the file no further look. What was handed behind
    /// its last take is applied here, as at a look.
    fn rest(&mut self) {
        if let Some(seat) = &mut self.working {
            seat.rest();
        }
    }

    /// Gives up the lease of an answer its stream did not take (a full queue, or an ended
    /// stream): no gateway will name a dispatch for it. The release goes to the decider's own
    /// file as abandoned ([`wire::Leased::given_up`]) and is applied before this returns
    /// ([`MemoryStore::hand_back`]): a decision's look passes a held turn ([`AtWork::apply`]),
    /// and a release left to it could book the worker through the next pick.
    #[cold]
    fn unsent(&self, gateway: GatewayId, answer: wire::Decided) {
        let wire::Decided::Decision { lease, minted, .. } = answer else {
            return;
        };
        let abandoned = ReleaseReason::Abandoned;
        // A ticket the answer minted goes too: no gateway heard its number.
        if let Some(ticket) = minted {
            lifecycle::ticket_given_up(&self.reads.store, gateway, ticket, abandoned);
        }
        let Some(leased) = lease else {
            return;
        };
        let hand = Hand::new(gateway);
        leased.given_up(&self.reads.store, &hand, abandoned);
        // The decider is at work at that file, so the hand left the frame
        // to it: it takes the turn here.
        self.reads.store.hand_back(hand);
    }

    /// The word of `term`'s mark: the planned hand-over, so the next take brings a term whose
    /// ids start again. Once a term: every answer past the mark comes here, and the first alone
    /// goes on. Under the last term below the ceiling no word is said, since a hand-over leaves no
    /// term to take; a pick is answered `Busy` once the counter ends ([`DecideStats::unleased`]).
    #[cold]
    fn leave_at(&self, term: u64) {
        // A read first: past the mark every answer comes here until the
        // hand-over lands, and a write each time would pass the line from
        // decider to decider.
        let mark = &self.shared.mark;
        if mark.said.load(Ordering::Relaxed) >= term
            || mark.said.fetch_max(term, Ordering::Relaxed) >= term
        {
            return;
        }
        if term_said(Some(term)).is_err() {
            warn!(
                term,
                "the last term a replica can take passed the mark of its lease ids: no hand-over is said, and picks are answered Busy once the ids end"
            );
            return;
        }
        let Some(leave) = mark.leave.get() else {
            warn!(
                term,
                "a term's lease ids passed their mark and no election listens: no hand-over is said, and picks are answered Busy once the ids end"
            );
            return;
        };
        info!(
            term,
            "the term's lease ids passed their mark: this leader hands the lease over, and the next take mints under a new term"
        );
        leave(term);
    }

    /// One request's answer: its decision, or `Busy`. The frame's record
    /// is freed here, where its id leaves for the answer.
    fn answer(
        &mut self,
        request: Box<Checked>,
        gateway: GatewayId,
        received: Instant,
    ) -> wire::Decided {
        // A panic leaves the last completed clock read, or zero elapsed time before the first.
        let mut last_read = received;
        // `AssertUnwindSafe` holds: a decision writes no fence; it writes the store at its lease's
        // issue and, at a failed last read, its release, each whole or not at all under a lock no
        // panic poisons; the engine closes an open scope as it unwinds; faults' buffers drop below.
        let decided = catch_unwind(AssertUnwindSafe(|| {
            self.decide(&request, gateway, received, &mut last_read)
        }));
        // The amount a `count-only` rate limit had no room for, left with this thread by the
        // request's charge: taken behind every frame, so the next frame finds none. A decision
        // that leaves states it; for a `Busy` or a panic it ends here.
        let would_refuse = in_process::take_would_refuse();
        let caught = mem::take(&mut self.caught);
        let faulted = decided.is_err() || caught;
        let mut overlap = Overlap::NONE;
        let answer = match decided {
            Ok(Ok((term, decision, lease))) => {
                if let Decision::Pick(pick) = &decision {
                    overlap = pick.overlap();
                }
                // An id at or past the term's mark: the word follows this answer, where the term
                // has not said it. A decode call's answer minted no id: its lease is its pair's.
                if lease.is_some_and(|leased| past_mark(leased.lease.id) && leased.minted()) {
                    self.marked = Some(term);
                }
                // A ticket the decision minted, read ahead of the id's
                // move: it is given up where the answer does not leave.
                let minted = wire::minted(&decision, request.ticket());
                // An encode request's pick leaves with where its items go,
                // as its decision left it on this thread.
                let (id, encode) = if request.carries_items() {
                    self.frames.answered(request, &decision)
                } else {
                    (request.into_id(), None)
                };
                // The decision leaves as it was made: its stream builds
                // the frame where it sends it.
                wire::Decided::Decision {
                    id,
                    term,
                    decision,
                    lease,
                    encode,
                    minted,
                    would_refuse,
                }
            }
            Ok(Err(reason)) => {
                if caught {
                    self.fault_said();
                }
                wire::Decided::Frame(self.reads.busy(request.into_id(), reason))
            }
            Err(payload) => {
                // A payload's own drop can panic and would unwind this thread with the request
                // unanswered: the engine's helper frees it under a catch of its own.
                release(payload);
                // The next decision reads nothing of this one: the lists
                // and the places stay where the fault found them, and are
                // dropped whole.
                self.frames = FrameBuffers::default();
                self.fault_said();
                wire::Decided::Frame(self.reads.busy(request.into_id(), Reason::Unspecified))
            }
        };
        self.faulted = faulted;
        let outcome = match &answer {
            wire::Decided::Decision { .. } => 0,
            wire::Decided::Frame(_) => 1,
        };
        let took = last_read.saturating_duration_since(received);
        let part = self.reads.counts.part(self.index);
        part.answer_times[outcome].record(took);
        if overlap.of != 0 && overlap.source != OverlapSource::Map {
            part.match_ratios.record(overlap.blocks, overlap.of);
        }
        answer
    }

    /// Counts a decision that panicked, the decider's own catch and the engine's alike, and
    /// writes one line for a streak of them. The frame's filing may not have run, so the word of
    /// a charge the decision left with this thread ends here, untrued
    /// ([`filing::faulted`]): no filing of a later frame finds it.
    fn fault_said(&self) {
        self.reads.counts.record_fault();
        filing::faulted();
        if !self.faulted {
            error!(
                decider = thread::current().name().unwrap_or_default(),
                "a decision panicked: its request is answered Busy with no reason, and so is each one that panics after it until one does not"
            );
        }
    }

    /// What a request is refused for before anything is built, or the term the fence shows at
    /// `now` with the request taken. In order: the fence, so a replica that does not lead says so
    /// first; a text, then a repeat's end of its earlier lease, so both counts hold every request
    /// a leader took; a watch held for an unproven list ([`MemoryStore::decides_nothing`]), whose
    /// host decides over the list it kept, `Busy` with no reason; last, the budget.
    fn judged<'a>(
        &self,
        request: &'a Checked,
        gateway: GatewayId,
        received: Instant,
        now: Instant,
    ) -> Result<(u64, DecisionCall<'a, Checked>), Reason> {
        let Reads {
            store,
            lead,
            counts,
            ..
        } = &self.reads;
        let term = lead.leading(now).ok_or(Reason::NotLeader)?;
        if request.says_more() {
            if request.has_text() {
                counts.texts.fetch_add(1, Ordering::Relaxed);
                return Err(Reason::Unspecified);
            }
            if request.again() {
                // Beside a lease's decode side the word reaches that side
                // alone: no search by the id's fingerprint, which could
                // end another request's lease.
                match request.decode_of() {
                    Some(lease) => self.decode_asked_again(gateway, lease),
                    None => self.asked_again(request, gateway),
                }
            }
        }
        if store.decides_nothing(now) {
            return Err(Reason::Unspecified);
        }
        let taken = DecisionCall::at(request, gateway, term, received, now);
        Ok((term, taken.ok_or(Reason::BudgetGoneOnArrival)?))
    }

    /// A request its gateway asks again, holding no answer to the first ask: that ask's lease ends
    /// here where it still waits for a dispatch ([`MemoryStore::asked_again`]), whatever this
    /// request's own answer. Without the flag a request sent twice is two requests with two
    /// leases. A repeat answered `Busy` before a decider takes it ends nothing, and an earlier
    /// answer still in an open stream's queue leaves with the lease this ended.
    #[cold]
    fn asked_again(&self, request: &Checked, gateway: GatewayId) {
        let Reads { store, counts, .. } = &self.reads;
        let ended = store.asked_again(gateway, fingerprint(request.id()));
        counts.again[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
    }

    /// A decode call its gateway asks again, holding no answer to the first: the side that call
    /// issued returns to chosen where no dispatch named it ([`MemoryStore::take_back_decode`]),
    /// ahead of the repeat's own decision, so the first pick's dispatch books the side whatever
    /// the repeat answers, and a pick of the repeat issues it anew. Counted with repeat asks.
    #[cold]
    fn decode_asked_again(&self, gateway: GatewayId, lease: LeaseId) {
        let Reads { store, counts, .. } = &self.reads;
        let ended = store.take_back_decode(gateway, lease, ReleaseReason::Abandoned);
        counts.again[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
    }

    /// One request's decision, under the term both reads of the fence showed, with a pick's lease
    /// and what is left of its dispatch span; or the reason its answer is `Busy`. A shed that
    /// leaves is counted on the engine's page by its reason and the name it was shed under; a
    /// decode call's shed is not, as it refuses no request.
    fn decide(
        &mut self,
        request: &Checked,
        gateway: GatewayId,
        received: Instant,
        last_read: &mut Instant,
    ) -> Answered {
        let Reads {
            store,
            objects,
            lead,
            clock: read,
            counts,
            ..
        } = &self.reads;
        let mut clock = || {
            *last_read = read();
            *last_read
        };
        let now = clock();
        let judged = self.judged(request, gateway, received, now);
        // What the sessions handed is applied where the turn is free, whatever was judged: before
        // the counts are read, and for a refused request too, so a hand at a full ring waits for
        // the first request of this decider that finds the turn free.
        if let Some(at_work) = &self.working {
            at_work.apply();
        }
        let (term, taken) = judged?;
        // An encode request that carries its items reads as a prefill. Any other encode-phase
        // frame has no decision: `Busy` with no reason before anything is read. A frame that
        // names a lease is read at the decode phase, so a single or a prefill is asked for none.
        let entry = match request.phase() {
            Phase::Single => Entry::Single,
            Phase::Prefill => Entry::Prefill,
            Phase::Decode => match request.decode_of() {
                Some(lease) => Entry::Decode(lease),
                None => Entry::DecodeAlone,
            },
            Phase::Encode => {
                counts.pair_sides.fetch_add(1, Ordering::Relaxed);
                return Err(Reason::Unspecified);
            }
        };
        let taken = taken.placed(self.working.as_ref());
        let (frames, own) = (&mut self.frames, counts.part(self.index));
        let caught = &mut self.caught;
        // The load reports the decision reads: the monitor's newest, taken
        // once a frame.
        let loads = self.loads.newest();
        // One load of the world for the decision and for its lease: the
        // engine that decides is the one whose stages the store tells of
        // the lease.
        let mut order = |world: &StoreSnapshot| {
            // The lease, for a pick: filed under the first read's term and at its instant, and the
            // stages notified, before the read that lets the answer leave, so it judges both.
            // A pair's decode side is filed beside it; a decode call's pick under the pair's lease.
            let engine = match entry {
                Entry::Single => {
                    let decided =
                        frame_decision::decide(store, world, objects, &taken, frames, loads, own);
                    made(decided, caught).map(|(decision, booked)| {
                        let filed =
                            filing::issue(store, world, objects, &taken, term, &decision, booked);
                        (decision, filed, FiledBeside::Alone)
                    })
                }
                Entry::Prefill => {
                    let theirs = (&mut *frames, loads, own);
                    prefill(store, world, objects, &taken, term, theirs, caught)
                }
                Entry::Decode(lease) => {
                    let theirs = (&mut *frames, loads, own);
                    decode_call(store, world, objects, &taken, lease, theirs, caught)
                }
                Entry::DecodeAlone => {
                    let theirs = (&mut *frames, loads, own, counts.as_ref());
                    decode_alone(store, world, objects, &taken, term, theirs, caught)
                }
            };
            // The fence and the budget again, at one clock read with only the sample and the
            // hand-over behind it: the answer leaves under the term it was made under, or `Busy`
            // does. A decision late by this clock is late at its gateway, whose clock ran first.
            // Read before propagating an engine refusal so its time includes the engine.
            let handed = clock();
            let (decision, filed, beside) = engine?;
            // No pick where the store's generation holds no document (no spec source, an empty
            // spec store, or a start that waits for the first lead): a shed would say a document
            // refused the request. Its gateway decides it. Read behind no booking, and there alone.
            if matches!(filed, Ok(None)) && world.spec().digest().is_none() {
                counts.awaited.fetch_add(1, Ordering::Relaxed);
                return Err(Reason::Unspecified);
            }
            // One difference of the two reads judges the budget and the lease's dispatch span. The
            // span counts from the first read; the answer tells the gateway what is left of it, and
            // under a millisecond left is none to hand over.
            let since = taken.since(handed);
            let left = DISPATCH_TTL.saturating_sub(since);
            let spent = matches!(filed, Ok(Some(_))) && left < wire::Leased::LEAST;
            let failed = if lead.leading(handed) != Some(term) {
                Some((Reason::NotLeader, ReleaseReason::Abandoned))
            } else if taken.outlasted(since) || spent {
                counts.outlasted.fetch_add(1, Ordering::Relaxed);
                Some((Reason::BudgetGoneOnArrival, ReleaseReason::LateDecision))
            } else {
                None
            };
            let Some((busy, ended)) = failed else {
                return match filed {
                    // No lease: a shed or a ticket; a shed is counted here as it leaves. A decode
                    // call counts nothing (its pair stands as it stood), nor does a shed for want
                    // of a worker held back under an unproven list (`over_no_worker`).
                    Ok(None) => {
                        if !matches!(entry, Entry::Decode(_)) {
                            if over_no_worker(&decision) && store.list_unproven(now) {
                                return Err(Reason::Unspecified);
                            }
                            world.front().count_answered(&decision);
                        }
                        Ok((term, decision, None))
                    }
                    Ok(Some(lease)) => Ok((
                        term,
                        decision,
                        Some(wire::Leased {
                            lease,
                            beside: match beside {
                                FiledBeside::Alone => wire::Beside::Alone,
                                // On the wire a pair's decode side differs
                                // from its prefill's by the side and the
                                // key, at its issue.
                                FiledBeside::Decode(decode) => wire::Beside::Decode(decode.session),
                                FiledBeside::Issue(issue) => wire::Beside::Issue(issue),
                            },
                            left,
                            due: taken.due(),
                        }),
                    )),
                    // The term mints no more ids. A pick with no lease is
                    // no answer: its gateway decides it locally.
                    Err(LeaseRefused::Unminted { lease, store }) if lease == store => {
                        counts.unleased.fetch_add(1, Ordering::Relaxed);
                        Err(Reason::Unspecified)
                    }
                    // The pick is no member of the store and nothing was filed for it (a single's,
                    // a pair's or a decode call's): no answer either; its gateway decides it.
                    Err(LeaseRefused::NoMember) => {
                        counts.no_member.fetch_add(1, Ordering::Relaxed);
                        Err(Reason::Unspecified)
                    }
                    // The store stands under another term than the fence
                    // showed: a take or a loss this decision straddled.
                    Err(_) => Err(Reason::NotLeader),
                };
            };
            // An unsent answer gives up its lease or just the decode it issued.
            if let Ok(Some(lease)) = filed {
                let gateway = taken.gateway;
                match beside {
                    // A decode filed chosen leaves with its prefill.
                    FiledBeside::Alone | FiledBeside::Decode(_) => {
                        store.give_up(world, gateway, lease.id, ended);
                    }
                    FiledBeside::Issue(issue) => {
                        store.unissue_decode(gateway, lease.id, issue, ended);
                    }
                }
            }
            // The gateway never hears the number of a ticket minted here.
            if let Some(ticket) = wire::minted(&decision, taken.request.ticket()) {
                world.front().given_up_by(taken.gateway, ticket, ended);
            }
            Err(busy)
        };
        store.deciding(|world| {
            if world.samples_decisions() {
                self.shared.sampled(
                    (self.index, store.decision_slots()),
                    &mut self.sample_count,
                    world.spec().engine(),
                    &taken,
                    || order(world),
                )
            } else {
                order(world)
            }
        })
    }
}

impl<'a> DecisionCall<'a, Checked> {
    /// `request` as its decider takes it at `now`, under the `term` the
    /// fence showed then; `None` when its budget is gone. The budget
    /// counts from the frame's receipt: what the queue used of it is not
    /// the decision's. Under one microsecond left is gone: the engine is
    /// told what is left in whole microseconds, and reads 0 as none.
    fn at(
        request: &'a Checked,
        gateway: GatewayId,
        term: u64,
        received: Instant,
        now: Instant,
    ) -> Option<Self> {
        let left = request
            .budget()
            .saturating_sub(now.saturating_duration_since(received));
        (left.as_micros() > 0).then_some(Self {
            request,
            gateway,
            now,
            left,
            place: None,
            term,
        })
    }

    /// What the admission step reads of the request's asker: its gateway,
    /// the ticket its frame states and the word of its term. It says too
    /// whether the gateway takes a ticket: its frame says that its host
    /// holds requests, over a session that takes tickets. And it states
    /// the size its frame states of the request's body, which a limit of
    /// tokens charges the request (`DecideRequest.body_tokens`).
    ///
    /// The term is the one the request was judged under, and stands where
    /// a lease's id bears it ([`LeaseId::MINTED_UNDER`]). It is under the
    /// elector's ceiling, so the word never reaches the bit of a gateway's
    /// own ids. A controller states no wait left: its file keeps each
    /// ticket's own deadline, and the gateway its request's.
    pub(crate) fn asker(&self) -> Asker {
        Asker {
            ticket: self.request.ticket(),
            wait_left: None,
            minted_under: self.term << LeaseId::MINTED_UNDER,
            holds: self.request.takes_tickets(),
            gateway: self.gateway,
            body_tokens: self.request.body_tokens(),
        }
    }

    /// The request with its decider's place at the leases' files.
    fn placed(self, place: Option<&'a AtWork>) -> Self {
        Self { place, ..self }
    }

    /// The time since the request was taken at `later`, a read of the
    /// clock after that one. One difference of two instants judges the
    /// budget and a lease's dispatch span, where taking the request again
    /// would read its budget and build it whole.
    fn since(&self, later: Instant) -> Duration {
        later.saturating_duration_since(self.now)
    }

    /// Whether the budget is gone `since` the request was taken: what was
    /// left then, less that time, under the same rule.
    fn outlasted(&self, since: Duration) -> bool {
        self.left.saturating_sub(since) < Duration::from_micros(1)
    }
}

/// A decision as its deciding thread takes it from the engine, or the reason its request is
/// answered `Busy`. A panic the engine caught is written into `caught`, and the request is
/// answered as one the decider caught. No other refusal reaches a single request or a pair at
/// its prefill: one that did would be no panic, and is counted as none. Inline in each caller, so
/// a single request's decision stays the code it was before a pair's took the same step.
#[inline(always)]
fn made<T>(decided: Result<T, DecisionRefused>, caught: &mut bool) -> Result<T, Reason> {
    match decided {
        Ok(decided) => Ok(decided),
        Err(DecisionRefused::Faulted) => {
            *caught = true;
            Err(Reason::Unspecified)
        }
        Err(refused @ (DecisionRefused::PairSide | DecisionRefused::Decode(_))) => {
            debug_assert!(false, "a decision over worker lists refused: {refused:?}");
            Err(Reason::Unspecified)
        }
    }
}

/// Whether `decision` is a shed under no stage's name ([`NO_STAGE`]): no worker of the list for
/// the request (none for its model, in its role, or that its gateway dials; for a pair, on either
/// side). While the list is unproven ([`MemoryStore::list_unproven`]) such a shed does not leave,
/// as the worker may still register: `Busy` with no reason and no cause counted, until the
/// proof or its bound. A shed that names a stage leaves, and so does a decode call's.
fn over_no_worker(decision: &Decision) -> bool {
    matches!(decision, Decision::Shed(shed) if shed.emptied_by == NO_STAGE)
}

/// The path a request takes to its decision.
#[derive(Clone, Copy)]
enum Entry {
    /// A single request.
    Single,
    /// A prefill frame: its pair's one request where its plan pairs, else one that stands alone.
    /// An encode request that carries its items reads as one, and as its pair's under any plan.
    Prefill,
    /// The decode call that names this lease.
    Decode(LeaseId),
    /// A decode frame that names no lease: one that stands alone where
    /// its plan pairs no side, and one with no decision where it does.
    DecodeAlone,
}

/// What a deciding thread files for a pick: the store's answer for the
/// lease its answer carries first.
type Filed = Result<Option<Lease>, LeaseRefused>;

/// What a decision's lease was filed with, beside it: the thread's form of
/// [`wire::Beside`], with a pair's decode side's whole lease. A give-up
/// reads none of it: the leases' file tells of the sides it held.
#[derive(Clone, Copy)]
enum FiledBeside {
    /// A single's lease, a pair's prefill side's whose decode comes later,
    /// and no lease at all: nothing.
    Alone,
    /// The decode side's lease of a pair's pick, issued with its prefill.
    Decode(Lease),
    /// The issue of a decode call's pick: an answer that does not leave
    /// takes this one issue back.
    Issue(DecodeIssue),
}

/// A prefill frame's decision and leases. Under a plan that pairs it, the frame is its pair's one
/// request ([`frame_decision::decide_pair`]), its pick issued a lease a side; a decode side its
/// frame asks for later is chosen, not issued. An encode request with items is decided so under any
/// plan ([`frame_decision::decide_encode`]), with no lease for an encoder. Any other prefill stands
/// alone ([`stands_alone`]). Out of line: no single's decision has a pair's part.
#[inline(never)]
fn prefill(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    term: u64,
    (frames, loads, own): (&mut FrameBuffers, &Arc<LoadSnapshot>, &Part),
    caught: &mut bool,
) -> Result<(Decision, Filed, FiledBeside), Reason> {
    let encode = taken.request.carries_items();
    if !encode
        && !world
            .spec()
            .engine()
            .pairs(taken.request.model(), Phase::Prefill)
    {
        return stands_alone(
            store,
            world,
            objects,
            taken,
            term,
            (frames, loads, own),
            caught,
        );
    }
    let decided = if encode {
        frame_decision::decide_encode(store, world, objects, taken, frames, loads, own)
    } else {
        frame_decision::decide_pair(store, world, objects, taken, frames, loads, own)
    };
    let (decision, booked) = made(decided, caught)?;
    let (filed, beside) =
        match filing::issue_pair(store, world, objects, taken, term, &decision, booked) {
            Ok(Some((prefill, Some(decode)))) => (Ok(Some(prefill)), FiledBeside::Decode(decode)),
            Ok(Some((prefill, None))) => (Ok(Some(prefill)), FiledBeside::Alone),
            Ok(None) => (Ok(None), FiledBeside::Alone),
            Err(refused) => (Err(refused), FiledBeside::Alone),
        };
    Ok((decision, filed, beside))
}

/// The decision and lease of a frame that stands alone at a side's phase (a prefill frame, or a
/// decode frame that names no lease, under a plan that pairs no side of its phase): decided by
/// its own phase's binding over that phase's list ([`frame_decision::decide_alone`]) and filed
/// one lease, as a single request is ([`filing::issue`]).
fn stands_alone(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    term: u64,
    (frames, loads, own): (&mut FrameBuffers, &Arc<LoadSnapshot>, &Part),
    caught: &mut bool,
) -> Result<(Decision, Filed, FiledBeside), Reason> {
    let decided = frame_decision::decide_alone(store, world, objects, taken, frames, loads, own);
    let (decision, booked) = made(decided, caught)?;
    let filed = filing::issue(store, world, objects, taken, term, &decision, booked);
    Ok((decision, filed, FiledBeside::Alone))
}

/// The decision of a decode frame that names no lease. Where the decode phase's own lookup
/// resolves to a plan that pairs it, the frame is a pair's side with no lease to decide behind:
/// no decision, `Busy` with no reason, counted with the sides, and its gateway decides it
/// locally. Under any other plan it stands alone ([`stands_alone`]). Out of line: no other
/// request carries a part of it.
#[inline(never)]
fn decode_alone(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    term: u64,
    (frames, loads, own, counts): (&mut FrameBuffers, &Arc<LoadSnapshot>, &Part, &DecideStats),
    caught: &mut bool,
) -> Result<(Decision, Filed, FiledBeside), Reason> {
    if world
        .spec()
        .engine()
        .pairs(taken.request.model(), Phase::Decode)
    {
        counts.pair_sides.fetch_add(1, Ordering::Relaxed);
        return Err(Reason::Unspecified);
    }
    stands_alone(
        store,
        world,
        objects,
        taken,
        term,
        (frames, loads, own),
        caught,
    )
}

/// A decode call's decision and its side's issue under `lease` (`DecideRequest.decode_of`). The
/// store tests the lease first ([`MemoryStore::held_pair`]), and a call that names its worker where
/// the decode side reads the number is refused next ([`frame_decision::names_decode`]), both before
/// any stage; the issue tests the lease again behind the stages. A pick of no member goes on with
/// no lease, judged at the last read as a single's is. Out of line: only a decode call takes it.
/// # Errors
///
/// The reason the call's answer is `Busy` under: one of its own for each
/// refusal of the store ([`busy_of`]), at either test, and the one of a
/// decode never chosen for a call that names its decode.
#[inline(never)]
fn decode_call(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    lease: LeaseId,
    (frames, loads, own): (&mut FrameBuffers, &Arc<LoadSnapshot>, &Part),
    caught: &mut bool,
) -> Result<(Decision, Filed, FiledBeside), Reason> {
    let held = store.held_pair(taken.gateway, lease).map_err(busy_of)?;
    if frame_decision::names_decode(world, objects, taken, frames) {
        return Err(busy_of(DecodeRefused::NotChosen));
    }
    let decided =
        frame_decision::decide_decode(store, world, objects, taken, held, frames, loads, own);
    let (decision, booked) = made(decided, caught)?;
    let issued = filing::issue_decode(store, world, objects, taken, lease, &decision, booked);
    Ok(match issued {
        Ok(Some((side, issue))) => (decision, Ok(Some(side)), FiledBeside::Issue(issue)),
        Ok(None) => (decision, Ok(None), FiledBeside::Alone),
        Err(DecodeUnissued::Lease(refused)) => return Err(busy_of(refused)),
        // A pick of no member, with no lease: judged where a single's is.
        Err(DecodeUnissued::NoMember) => {
            (decision, Err(LeaseRefused::NoMember), FiledBeside::Alone)
        }
    })
}

/// The `Busy` a refused decode call leaves under: a reason of its own for each refusal of the
/// store, never a shed, since no policy spoke. A call that names its decode leaves as a side never
/// chosen ([`decode_call`]); behind either its gateway sends the decode the first pick named.
const fn busy_of(refused: DecodeRefused) -> Reason {
    match refused {
        DecodeRefused::NoLease => Reason::DecodeNoLease,
        DecodeRefused::NotChosen => Reason::DecodeNotChosen,
        DecodeRefused::PrefillNotHeld => Reason::DecodePrefillNotHeld,
        DecodeRefused::DecodeStands => Reason::DecodeStands,
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/decision_slots/tests/mod.rs"]
pub(crate) mod tests;
