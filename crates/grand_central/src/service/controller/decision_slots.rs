//! The decision slots: the threads the controller's decisions run on, each behind one bounded
//! queue; requests shard by gateway and request ID, or by model under a report-sensitive stage
//! or lease-dependent admission, and decode calls follow their lease's file.

use std::{
    array,
    cell::RefCell,
    io, mem,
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
    frame_block_sizes::{FrameBlockSizes, SharedSaid},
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
        memory::AskedAgain, AtWork, DecodeIssue, GatewayId, Hand, LeaseRefused, LookOutcome,
        MemoryStore, StoreSnapshot,
    },
    tracking::lease::{Lease, LeaseId, ReleaseReason, Said, DISPATCH_TTL},
    worker_host::{Members, Objects},
    Draw,
};

#[derive(Debug, Default)]
#[repr(align(128))]
pub(crate) struct Part {
    pub(crate) undialed: AtomicU64,
    pub(crate) hashes_cut: AtomicU64,
    answer_times: [AnswerTimes; 2],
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

pub(crate) fn summed(parts: &[Part], count: impl Fn(&Part) -> &AtomicU64) -> u64 {
    let parts = parts.iter();
    parts.map(|part| count(part).load(Ordering::Relaxed)).sum()
}

#[derive(Clone, Copy)]
pub(crate) struct DecisionCall<'a, A> {
    pub(crate) request: &'a A,
    pub(crate) gateway: GatewayId,
    pub(crate) now: Instant,
    pub(crate) left: Duration,
    pub(crate) place: Option<&'a AtWork>,
    pub(crate) term: u64,
}

impl<'a, A> DecisionCall<'a, A> {
    pub(crate) fn due(&self) -> Instant {
        self.now + DISPATCH_TTL
    }
}

/// The counter at which a term's leader is told to leave: three quarters of the ids a term
/// mints, so a term whose leader leaves there never reaches the counter's end.
pub(crate) const TERM_MARK: u32 = 3 << 30;

/// At or past, not the mark's own id alone: the mint steps over an id on file, and a term's ids
/// need not all pass through one decider.
pub(crate) fn past_mark(id: LeaseId) -> bool {
    (id.0 & u64::from(u32::MAX)) >= u64::from(TERM_MARK)
}

pub(crate) fn decider_of(model: &str, deciders: usize) -> usize {
    let deciders = u64::try_from(deciders.max(1)).unwrap_or(1);
    usize::try_from(fingerprint(model.as_bytes()) % deciders).unwrap_or(0)
}

pub(crate) fn shard_of(gateway: GatewayId, request_id: &[u8], deciders: usize) -> usize {
    Draw::new(fingerprint(request_id) ^ gateway.0).below(deciders)
}

fn affinity(engine: &Engine, request: &Checked) -> (bool, bool) {
    let model = request.model();
    let admitted = engine.admitted();
    let cap = engine.needs().session_in_flight;
    let check = |phase| {
        let admits = admitted.is_some_and(|on| {
            (on.has_load_limits() && engine.admission_for(model, phase).is_some())
                || (on.trues_up() && engine.admits_for(model, phase))
        }) || (cap && engine.needs_for(model, phase).session_in_flight);
        (engine.refuses_by_reports(model, phase), admits)
    };
    let (mut r, mut a) = check(request.phase());
    if request.phase() == Phase::Prefill {
        for phase in [Phase::Decode, Phase::Encode] {
            if phase == Phase::Encode && !request.carries_items() {
                continue;
            }
            let (pr, pa) = check(phase);
            (r, a) = (r || pr, a || pa);
        }
    }
    (r, a)
}

#[derive(Debug, Default)]
pub(crate) struct DecideStats {
    busy: [AtomicU64; 9],
    faults: AtomicU64,
    pair_sides: AtomicU64,
    texts: AtomicU64,
    gone: AtomicU64,
    dropped_full: AtomicU64,
    dropped_gone: AtomicU64,
    parts: [Part; PARTS],
    totals: [Mutex<HistogramTotals<ANSWER_BUCKETS>>; 2],
    match_ratio_totals: Mutex<HistogramTotals<MATCH_RATIO_BUCKETS>>,
    outlasted: AtomicU64,
    unleased: AtomicU64,
    no_member: AtomicU64,
    awaited: AtomicU64,
    again: [AtomicU64; 2],
}

const PARTS: usize = 16;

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

    fn part(&self, index: usize) -> &Part {
        &self.parts[index % PARTS]
    }

    fn undialed(&self) -> u64 {
        self.whole(|part| &part.undialed)
    }

    fn hashes_cut(&self) -> u64 {
        self.whole(|part| &part.hashes_cut)
    }

    fn whole(&self, count: impl Fn(&Part) -> &AtomicU64) -> u64 {
        summed(&self.parts, count)
    }

    pub(crate) const OUTCOMES: [&'static str; 2] = ["decision", "busy"];

    pub(crate) fn answer_times(&self, outcome: usize) -> ([u64; ANSWER_BUCKETS], u128) {
        let mut totals = self.totals[outcome].lock();
        for (index, part) in self.parts.iter().enumerate() {
            totals.collect(index, &part.answer_times[outcome].0);
        }
        (totals.buckets, totals.sum)
    }

    pub(crate) fn match_ratios(&self) -> ([u64; MATCH_RATIO_BUCKETS], u128) {
        let mut totals = self.match_ratio_totals.lock();
        for (index, part) in self.parts.iter().enumerate() {
            totals.collect(index, &part.match_ratios.0);
        }
        (totals.buckets, totals.sum)
    }
}

pub(crate) const QUEUE_DEPTH: usize = 128;

const LOOK_FLOOR: Duration = Duration::from_millis(1);

const LOOK_CAP: Duration = Duration::from_millis(16);

pub(crate) type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

pub(crate) type Leave = Box<dyn Fn(u64) + Send + Sync>;

#[derive(Default)]
struct Mark {
    leave: OnceLock<Leave>,
    said: AtomicU64,
}

thread_local! {
    static INLINE_FRAMES: RefCell<FrameBuffers> = RefCell::new(FrameBuffers::default());
}

#[derive(Default)]
struct SlotState {
    sample_count: SampleCount,
    faulted: bool,
    inline: Option<(FrameLoads, FrameBlockSizes)>,
}

#[repr(align(128))]
#[derive(Default)]
struct SlotLock(Mutex<SlotState>);

#[derive(Default)]
struct Shared {
    mark: Mark,
    samples: OnceLock<Box<[Mutex<Samples>]>>,
    block_sizes: SharedSaid,
    slots: Box<[SlotLock]>,
}

type Answered = Result<(u64, Decision, Option<wire::Leased>), Reason>;

impl Shared {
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
        // Under a document that matches by estimated uncached tokens, a decision leaves its
        // estimate with this thread; this take ensures nothing of an earlier frame waits behind it.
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
            let request = &taken.request;
            let mut lists = wire::Lists::default();
            let read = lists.of(request);
            let mut facts = request.facts(&read, 0, 0);
            if estimates {
                facts.held_tokens = frame_decision::estimate_taken();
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

#[derive(Clone)]
pub(crate) struct Reads {
    pub(crate) store: Arc<MemoryStore>,
    pub(crate) objects: Arc<Objects<Members>>,
    pub(crate) loads: LoadReceiver,
    pub(crate) lead: Leadership,
    pub(crate) clock: Clock,
    pub(crate) counts: Arc<DecideStats>,
}

impl Reads {
    pub(crate) fn busy(&self, id: Vec<u8>, reason: Reason) -> proto::DecideAnswer {
        self.counts.record_busy(reason);
        wire::busy(id, self.lead.known_term(), reason)
    }
}

pub(crate) struct Job {
    pub(crate) request: Box<Checked>,
    pub(crate) gateway: GatewayId,
    pub(crate) received: Instant,
    pub(crate) answers: mpsc::Sender<wire::Decided>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    Full,
    Gone,
}

pub(crate) struct DecisionSlots {
    queues: Box<[SyncSender<Job>]>,
    told: Arc<watch::Sender<bool>>,
    reads: Reads,
    shared: Arc<Shared>,
}

struct Unwound(Arc<watch::Sender<bool>>);

impl Drop for Unwound {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.send_replace(true);
        }
    }
}

impl DecisionSlots {
    pub(crate) fn start(deciders: usize, depth: usize, reads: &Reads) -> io::Result<Self> {
        // Each logical slot maps 1:1 to a store lease file; queued deciders and
        // inline Tokio workers serialize per slot through `Shared::slots`.
        let deciders = deciders.clamp(1, DecisionSlot::COUNT);
        if reads.store.decision_slots() != deciders {
            let files = "the store's files of leases are not one a decider";
            return Err(io::Error::new(io::ErrorKind::InvalidInput, files));
        }
        // A replica's shared state gave the store its word already, and the
        // first stays: this gives it for deciders started with no such state.
        lifecycle::tells(&reads.store, &reads.objects);
        let told = Arc::new(watch::Sender::new(false));
        let slots = (0..deciders).map(|_| SlotLock::default()).collect();
        let shared = Arc::new(Shared {
            slots,
            ..Shared::default()
        });
        let queues = (0..deciders)
            .map(|index| {
                let (queue, jobs) = sync_channel(depth.max(1));
                let decider = Deciding {
                    reads: reads.clone(),
                    frames: FrameBuffers::default(),
                    loads: FrameLoads::of(reads.loads.clone()),
                    block_sizes: FrameBlockSizes::of(reads.objects.kv_tables()),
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

    /// The word is awaited by its value (`wait_for`), never by a change: a receiver made after the
    /// unwind has seen it.
    pub(crate) fn ended(&self) -> watch::Receiver<bool> {
        self.told.subscribe()
    }

    pub(crate) fn leave_through(&self, leave: impl Fn(u64) + Send + Sync + 'static) {
        let _ = self.shared.mark.leave.set(Box::new(leave));
    }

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

    pub(crate) fn of(&self, model: &str) -> usize {
        decider_of(model, self.queues.len())
    }

    pub(crate) fn shard_of(&self, gateway: GatewayId, request_id: &[u8]) -> usize {
        shard_of(gateway, request_id, self.queues.len())
    }

    pub(crate) fn now(&self) -> Instant {
        (self.reads.clock)()
    }

    pub(crate) fn known_term(&self) -> u64 {
        self.reads.lead.known_term()
    }

    pub(crate) fn busy(&self, id: Vec<u8>, reason: Reason) -> proto::DecideAnswer {
        self.reads.busy(id, reason)
    }

    pub(crate) fn counts(&self) -> &Arc<DecideStats> {
        &self.reads.counts
    }

    #[inline]
    pub(crate) fn slots(&self) -> u32 {
        u32::try_from(self.queues.len()).unwrap_or(u32::MAX)
    }

    #[inline]
    pub(crate) fn has_plugins(&self) -> bool {
        self.reads
            .store
            .deciding(|world| world.spec().has_plugins())
    }

    pub(crate) fn try_decide_inline(
        &self,
        request: Box<Checked>,
        gateway: GatewayId,
        received: Instant,
    ) -> Result<wire::Decided, Box<Checked>> {
        if request.decode_of().is_some() || request.again() {
            return Err(request);
        }
        self.reads.store.deciding(|world| {
            if world.spec().has_plugins()
                || affinity(world.spec().engine(), &request) != (false, false)
            {
                return Err(request);
            }
            // Shard by `(gateway, request_id)` so an `again` retry routes to this slot's decider,
            // where `asked_again` blocks on its own file and `slots[slot]` orders it after filing.
            let slot = self.shard_of(gateway, request.id());
            let Some(mut state) = self.shared.slots[slot].0.try_lock() else {
                return Err(request);
            };
            let mut slot_request = Some(request);
            let answered = INLINE_FRAMES.try_with(|cell| {
                let mut frames = cell.try_borrow_mut().ok()?;
                let request = slot_request.take()?;
                let _acting = u8::try_from(slot)
                    .ok()
                    .map(|n| DecisionSlot::new(n).enter());
                let SlotState {
                    sample_count,
                    faulted,
                    inline,
                } = &mut *state;
                let (loads, block_sizes) = inline.get_or_insert_with(|| {
                    (
                        FrameLoads::of(self.reads.loads.clone()),
                        FrameBlockSizes::of(self.reads.objects.kv_tables()),
                    )
                });
                let mut run = DecideRun {
                    reads: &self.reads,
                    shared: &self.shared,
                    frames: &mut frames,
                    loads: loads.newest(),
                    block_sizes,
                    sample_count,
                    faulted,
                    caught: false,
                    slot,
                    working: None,
                };
                Some(run.answer(request, gateway, received, Some(world)))
            });
            drop(state);
            match answered {
                Ok(Some((answer, marked))) => {
                    if let Some(term) = marked {
                        Deciding::leave_at(&self.shared, term);
                    }
                    Ok(answer)
                }
                _ => slot_request.map_or_else(
                    || {
                        Ok(wire::Decided::Frame(
                            self.reads.busy(Vec::new(), Reason::Unspecified),
                        ))
                    },
                    Err,
                ),
            }
        })
    }

    /// A decode call goes to its lease's file, a report-sensitive stage or lease-dependent admission
    /// to its model's decider, else the `(gateway, request_id)` shard; `Some` is the request back.
    pub(crate) fn submit(&self, job: Job) -> Option<(Refused, Job)> {
        let home = job.request.decode_of().and_then(|lease| {
            let file = self.reads.store.file_of(lease);
            self.queues.get(file)
        });
        let queue = home.unwrap_or_else(|| {
            let pinned = self.queues.len() > 1
                && self.reads.store.deciding(|world| {
                    affinity(world.spec().engine(), &job.request) != (false, false)
                });
            let slot = if pinned {
                self.of(job.request.model())
            } else {
                self.shard_of(job.gateway, job.request.id())
            };
            &self.queues[slot]
        });
        match queue.try_send(job) {
            Ok(()) => None,
            Err(TrySendError::Full(job)) => Some((Refused::Full, job)),
            Err(TrySendError::Disconnected(job)) => Some((Refused::Gone, job)),
        }
    }
}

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

struct Deciding {
    reads: Reads,
    frames: FrameBuffers,
    loads: FrameLoads,
    block_sizes: FrameBlockSizes,
    sample_count: SampleCount,
    faulted: bool,
    caught: bool,
    index: usize,
    marked: Option<u64>,
    shared: Arc<Shared>,
    working: Option<AtWork>,
    name: Option<DecisionSlot>,
}

impl Deciding {
    fn run(mut self, jobs: &Receiver<Job>) {
        let shared = Arc::clone(&self.shared);
        loop {
            let job = match jobs.try_recv() {
                Ok(job) => job,
                Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => {
                    let Some(job) = self.wait(jobs) else { break };
                    job
                }
            };
            let mut slot = match shared.slots[self.index].0.try_lock() {
                Some(slot) => slot,
                None => {
                    // Clear at_work and settle before blocking so inline rollback cannot spin on a full ring.
                    self.rest();
                    shared.slots[self.index].0.lock()
                }
            };
            // The thread acts as its decider for this job: a local, so the
            // name is let go where the job ends.
            let _acting = self.name.map(DecisionSlot::enter);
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
            let answer = self.answer_in(Some(&mut slot), request, gateway, received);
            if let Err(refused) = answers.try_send(answer) {
                self.reads.counts.record_unsent(&refused);
                self.unsent(gateway, refused.into_inner());
            }
            drop(_acting);
            drop(slot);
            if let Some(term) = self.marked.take() {
                Self::leave_at(&self.shared, term);
            }
        }
        self.rest();
    }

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

    fn look(&mut self) -> LookOutcome {
        self.working
            .as_mut()
            .map_or(LookOutcome::Ended, AtWork::look)
    }

    fn rest(&mut self) {
        if let Some(seat) = &mut self.working {
            seat.rest();
        }
    }

    /// The release is applied before this returns: a decision's look passes a held turn, and a
    /// release left to it could book the worker through the next pick.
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

    #[cold]
    fn leave_at(shared: &Shared, term: u64) {
        // A read first: past the mark every answer comes here until the hand-over lands, and a
        // write each time would pass the cache line between deciders.
        let mark = &shared.mark;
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

    #[cfg(test)]
    fn answer(
        &mut self,
        request: Box<Checked>,
        gateway: GatewayId,
        received: Instant,
    ) -> wire::Decided {
        self.answer_in(None, request, gateway, received)
    }

    fn answer_in(
        &mut self,
        slot: Option<&mut SlotState>,
        request: Box<Checked>,
        gateway: GatewayId,
        received: Instant,
    ) -> wire::Decided {
        let (sample_count, faulted) = match slot {
            Some(slot) => (&mut slot.sample_count, &mut slot.faulted),
            None => (&mut self.sample_count, &mut self.faulted),
        };
        let mut run = DecideRun {
            reads: &self.reads,
            shared: &self.shared,
            frames: &mut self.frames,
            loads: self.loads.newest(),
            block_sizes: &mut self.block_sizes,
            sample_count,
            faulted,
            caught: mem::take(&mut self.caught),
            slot: self.index,
            working: self.working.as_ref(),
        };
        let (answer, marked) = run.answer(request, gateway, received, None);
        if marked.is_some() {
            self.marked = marked;
        }
        answer
    }
}

struct DecideRun<'a> {
    reads: &'a Reads,
    shared: &'a Shared,
    frames: &'a mut FrameBuffers,
    loads: &'a Arc<LoadSnapshot>,
    block_sizes: &'a mut FrameBlockSizes,
    sample_count: &'a mut SampleCount,
    faulted: &'a mut bool,
    caught: bool,
    slot: usize,
    working: Option<&'a AtWork>,
}

impl DecideRun<'_> {
    fn answer(
        &mut self,
        request: Box<Checked>,
        gateway: GatewayId,
        received: Instant,
        world: Option<&StoreSnapshot>,
    ) -> (wire::Decided, Option<u64>) {
        let mut last_read = received;
        let mut marked = None;
        // `AssertUnwindSafe` holds: a decision writes no fence, its store writes are whole or not
        // at all under a lock no panic poisons, and the engine closes an open scope as it unwinds.
        let decided = catch_unwind(AssertUnwindSafe(|| {
            self.decide(&request, gateway, received, &mut last_read, world)
        }));
        // Taken behind every frame, so the next frame finds none; for a `Busy` or a panic it ends
        // here.
        let would_refuse = in_process::take_would_refuse();
        let caught = mem::take(&mut self.caught);
        let faulted = decided.is_err() || caught;
        let mut overlap = Overlap::NONE;
        let answer = match decided {
            Ok(Ok((term, decision, lease))) => {
                if let Decision::Pick(pick) = &decision {
                    overlap = pick.overlap();
                }
                if lease.is_some_and(|leased| past_mark(leased.lease.id) && leased.minted()) {
                    marked = Some(term);
                }
                let minted = wire::minted(&decision, request.ticket());
                let (id, encode) = if request.carries_items() {
                    self.frames.answered(request, &decision)
                } else {
                    (request.into_id(), None)
                };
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
                // The next decision reads nothing of this one: the lists and places stay where the
                // fault found them, and are dropped whole.
                *self.frames = FrameBuffers::default();
                self.fault_said();
                wire::Decided::Frame(self.reads.busy(request.into_id(), Reason::Unspecified))
            }
        };
        *self.faulted = faulted;
        let outcome = match &answer {
            wire::Decided::Decision { .. } => 0,
            wire::Decided::Frame(_) => 1,
        };
        let took = last_read.saturating_duration_since(received);
        let part = self.reads.counts.part(self.slot);
        part.answer_times[outcome].record(took);
        if overlap.of != 0 && overlap.source != OverlapSource::Map {
            part.match_ratios.record(overlap.blocks, overlap.of);
        }
        (answer, marked)
    }

    fn fault_said(&self) {
        self.reads.counts.record_fault();
        filing::faulted();
        if !*self.faulted {
            error!(
                decider = thread::current().name().unwrap_or_default(),
                "a decision panicked: its request is answered Busy with no reason, and so is each one that panics after it until one does not"
            );
        }
    }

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
                // Beside a lease's decode side the word reaches that side alone: a search by the
                // id's fingerprint could end another request's lease.
                match request.decode_of() {
                    Some(lease) => self.decode_asked_again(gateway, lease),
                    None => self.asked_again(request, gateway)?,
                }
            }
        }
        if store.decides_nothing(now) {
            return Err(Reason::Unspecified);
        }
        let taken = DecisionCall::at(request, gateway, term, received, now);
        Ok((term, taken.ok_or(Reason::BudgetGoneOnArrival)?))
    }

    #[cold]
    fn asked_again(&self, request: &Checked, gateway: GatewayId) -> Result<(), Reason> {
        let Reads { store, counts, .. } = &self.reads;
        let ended = match store.asked_again(gateway, fingerprint(request.id())) {
            AskedAgain::Ended => 1,
            AskedAgain::Missing => 0,
            AskedAgain::Pending => return Err(Reason::Unspecified),
        };
        counts.again[ended].fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    #[cold]
    fn decode_asked_again(&self, gateway: GatewayId, lease: LeaseId) {
        let Reads { store, counts, .. } = &self.reads;
        let ended = store.take_back_decode(gateway, lease, ReleaseReason::Abandoned);
        counts.again[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
    }

    fn decide(
        &mut self,
        request: &Checked,
        gateway: GatewayId,
        received: Instant,
        last_read: &mut Instant,
        world: Option<&StoreSnapshot>,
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
        // Applied whatever was judged, before the counts are read, so a hand at a full ring waits
        // only for this decider's first request that finds the turn free.
        if let Some(at_work) = self.working {
            at_work.apply();
        }
        let (term, taken) = judged?;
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
        let taken = taken.placed(self.working);
        let (frames, own) = (&mut *self.frames, counts.part(self.slot));
        let caught = &mut self.caught;
        let loads = self.loads;
        let slot = self.slot;
        let working = self.working.is_some();
        let mut order = |world: &StoreSnapshot| {
            let stages = world.spec().engine();
            let (reports, admits) = affinity(stages, request);
            let deciders = store.decision_slots();
            if deciders > 1
                && request.decode_of().is_none()
                && (reports || admits)
                && decider_of(request.model(), deciders) != slot
            {
                return Err(Reason::Unspecified);
            }
            if let Some(at_work) = taken.place.filter(|_| !reports && admits) {
                at_work.apply_waiting();
            }
            let _pending = (!matches!(entry, Entry::Decode(_)))
                .then(|| stages.admitted())
                .flatten()
                .map(|admitted| admitted.pending_booking());
            // The lease is filed and the stages notified before the read that lets the answer
            // leave, so that read judges both.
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
            drop(_pending);
            // The answer leaves under the term it was made under, or `Busy` does. Read before
            // propagating an engine refusal so its time includes the engine.
            let handed = clock();
            let (decision, filed, beside) = engine?;
            if matches!(filed, Ok(None)) && world.spec().digest().is_none() {
                counts.awaited.fetch_add(1, Ordering::Relaxed);
                return Err(Reason::Unspecified);
            }
            // The dispatch span counts from the first read, and under a millisecond left is none to
            // hand over.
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
                                FiledBeside::Decode(decode) => wire::Beside::Decode(decode.session),
                                FiledBeside::Issue(issue) => wire::Beside::Issue(issue),
                            },
                            left,
                            due: taken.due(),
                        }),
                    )),
                    Err(LeaseRefused::Unminted { lease, store }) if lease == store => {
                        counts.unleased.fetch_add(1, Ordering::Relaxed);
                        Err(Reason::Unspecified)
                    }
                    Err(LeaseRefused::NoMember) => {
                        counts.no_member.fetch_add(1, Ordering::Relaxed);
                        Err(Reason::Unspecified)
                    }
                    Err(_) => Err(Reason::NotLeader),
                };
            };
            if let Ok(Some(lease)) = filed {
                let gateway = taken.gateway;
                let hand = (!working).then(|| Hand::new(gateway));
                match beside {
                    FiledBeside::Alone | FiledBeside::Decode(_) => match &hand {
                        Some(h) => store.hand(h, lease.id, Said::Released(None, ended)),
                        None => store.give_up(world, gateway, lease.id, ended),
                    },
                    FiledBeside::Issue(issue) => match &hand {
                        Some(h) => store.hand_taken_back(h, lease.id, issue, ended),
                        None => {
                            store.unissue_decode(gateway, lease.id, issue, ended);
                        }
                    },
                }
                if let Some(hand) = hand {
                    store.hand_back(hand);
                }
            }
            // The gateway never hears the number of a ticket minted here.
            if let Some(ticket) = wire::minted(&decision, taken.request.ticket()) {
                world.front().given_up_by(taken.gateway, ticket, ended);
            }
            Err(busy)
        };
        let mut run_world = |world: &StoreSnapshot| {
            if world.samples_decisions() {
                self.shared.sampled(
                    (self.slot, store.decision_slots()),
                    self.sample_count,
                    world.spec().engine(),
                    &taken,
                    || order(world),
                )
            } else {
                order(world)
            }
        };
        let answered = match world {
            Some(world) => run_world(world),
            None => store.deciding(run_world),
        }?;
        let stated = request.token_block_size();
        if stated != 0 {
            let (first, second) = self.frames.index_models(request.model());
            self.block_sizes
                .check(first, stated, &self.shared.block_sizes);
            if let Some(second) = second {
                self.block_sizes
                    .check(second, stated, &self.shared.block_sizes);
            }
        }
        Ok(answered)
    }
}

impl<'a> DecisionCall<'a, Checked> {
    /// Under one microsecond left the budget is gone: the engine is told what is left in whole
    /// microseconds, and reads 0 as none.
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

    fn placed(self, place: Option<&'a AtWork>) -> Self {
        Self { place, ..self }
    }

    fn since(&self, later: Instant) -> Duration {
        later.saturating_duration_since(self.now)
    }

    fn outlasted(&self, since: Duration) -> bool {
        self.left.saturating_sub(since) < Duration::from_micros(1)
    }
}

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

/// Whether `decision` is a shed under no stage's name ([`NO_STAGE`]).
/// While the list is unproven such a shed does not leave, as the worker may still register: `Busy`
/// with no reason and no cause counted.
fn over_no_worker(decision: &Decision) -> bool {
    matches!(decision, Decision::Shed(shed) if shed.emptied_by == NO_STAGE)
}

#[derive(Clone, Copy)]
enum Entry {
    Single,
    Prefill,
    Decode(LeaseId),
    DecodeAlone,
}

type Filed = Result<Option<Lease>, LeaseRefused>;

#[derive(Clone, Copy)]
enum FiledBeside {
    Alone,
    Decode(Lease),
    Issue(DecodeIssue),
}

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
        Err(DecodeUnissued::NoMember) => {
            (decision, Err(LeaseRefused::NoMember), FiledBeside::Alone)
        }
    })
}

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
