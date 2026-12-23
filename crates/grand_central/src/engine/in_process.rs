//! Placement and whole decisions in the host process.

mod admitted;
mod binding_labels;
mod budget;
mod by_canary;
mod call;
mod document;
pub(super) mod encode;
mod first_ask;
mod hold;
pub(crate) use hold::Asker;
#[cfg(feature = "controller")]
pub(crate) use hold::{take_unfiled, take_would_refuse};
#[cfg(feature = "controller")]
pub(crate) use refusal::take_asked_refusal;
#[cfg(feature = "follower")]
pub use series::{ByHost, WithoutController};
#[cfg(feature = "controller")]
pub(crate) use tickets::Turned;
#[cfg(feature = "follower")]
pub(crate) use tickets::Waiter;
mod keys;
mod labels;
pub(super) mod lent_trees;
pub(crate) mod lists;
mod loaded;
mod made;
pub(super) mod membership;
pub mod overlap;
pub(super) mod pair;
pub(super) mod place;
pub(super) mod policy_labels;
pub(super) mod put_out;
#[cfg(feature = "controller")]
pub(crate) use put_out::{consenting, sent_no_byte, take_offered, Consenting};
pub(crate) use put_out::{GuardHold, InFlightDrop};
pub(super) mod refusal;
pub(super) mod request;
pub(super) mod request_hold;
mod sample;
mod series;
mod sheds;
mod short_eq;
mod signals;
mod single;
mod stands_alone;
pub(super) mod start;
mod task;
mod tenant_cut;
mod tickets;
mod told_loads;
#[cfg(feature = "controller")]
pub(crate) use told_loads::RevisionChange;
pub(super) mod unplaced;
mod with_shadow;

use std::{
    cell::{Cell, RefCell},
    fmt,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot, runtime::RoutingState};
#[cfg(feature = "controller")]
use tokio::sync::watch;

pub use self::document::SpecHandle;
#[cfg(test)]
use self::handed::Handed;
#[cfg(all(test, feature = "controller"))]
pub(crate) use self::loaded::take_made_of_calls;
pub(crate) use self::loaded::Loaded;
#[cfg(feature = "controller")]
pub(crate) use self::place::target as named_worker;
use self::{
    document::{InForce, PairBeside},
    encode::EncodeLists,
    hold::NoAsker,
    lists::{HandedLists, LentList},
    made::Made,
    overlap::{Affinity, PoolAffinity},
    short_eq::eq as str_eq,
    with_shadow::Beside,
};
use super::{
    decision::{LiftedVeto, Target},
    decision_engine::{
        AlonePick, DecideOutcome, Decided, Decides, DecisionEngine, DecisionRefused, HeldDecision,
        Leased, Plain, Request, RequestMaker,
    },
    explain::shadow::Shadowed,
    framework::{
        admission::{booked, AheadState, FirstPass},
        limits::Charged,
        release, AloneAsks, AloneProfile, Apart, Canary, Engine, Issuing, ModelTakers, NotAlone,
        OwnPicker, Picker, Place, PoolWord, ShadowRows, SingleTakers,
    },
    lease_events,
    prompt_hashes::{HashSeeds, PromptHashes},
    records::{DecisionClock, PoolRecords},
    sticky_sessions::{shards_for_this_host, SessionTable, SessionVerdict},
    view::{session_of_key, Candidate, FixedFacts, ModelFingerprint, Phase, WireModes, WorkerId},
};
#[cfg(feature = "follower")]
use crate::document::spec::Digest;
#[cfg(feature = "controller")]
use crate::stages::Lifecycle;
use crate::{
    document::spec::{AppliedSpec, Pairing},
    fresh_seed,
    policies::{
        passthrough::pick_in_order_by,
        round_robin::{turn_alone_by, RoundRobin},
    },
    stages::pickers::draw_alone_by,
    store::GatewayId,
    tracking::{
        lease::{
            EventKind, LeaseId, Membership, Outcome, Said, Side, TransportClass, DISPATCH_TTL,
        },
        placement::Followed,
        rank_credit::RankSend,
    },
};

static APPLIED: AtomicU64 = AtomicU64::new(0);

fn next_applied() -> u64 {
    APPLIED.fetch_add(1, Ordering::Relaxed) + 1
}

#[derive(Debug, Default)]
pub(crate) struct HeldFaults {
    decisions: AtomicU64,
    words: AtomicU64,
    upkeep: AtomicU64,
}

impl HeldFaults {
    pub(crate) fn read(&self) -> [u64; 3] {
        [&self.decisions, &self.words, &self.upkeep].map(|count| count.load(Ordering::Relaxed))
    }
}

/// Gateway and controller publish the same family, one series per [`POLICY_FAULT_KINDS`] entry.
pub const POLICY_FAULTS_TOTAL: &str = "smg_policy_faults_total";

/// The help text of [`POLICY_FAULTS_TOTAL`]: what each fault kind counts.
pub const POLICY_FAULTS_HELP: &str = "Panics Grand Central held under its own catches, by kind: \
    decision (a decision that panicked, a shadow's beside a live decision among them), event (a \
    stage at a word Grand Central told it), upkeep (a step of Grand Central's upkeep)";

/// Must match the order of [`DecisionEngine::faults`], [`InProcess::unheard`] and
/// [`InProcess::upkeep_faults`] in the engine's counts.
pub const POLICY_FAULT_KINDS: [&str; 3] = ["decision", "event", "upkeep"];

#[inline(always)]
pub(crate) fn clock_now() -> Instant {
    tokio::time::Instant::now().into_std()
}

/// Byte limit shared by `DecideRequest.named_profile` and [`InProcess::named_profile`]. The spec
/// itself sets no profile name limit.
pub(crate) const MAX_NAMED_PROFILE: usize = 256;

#[cfg(feature = "follower")]
#[derive(Debug)]
pub(crate) struct DigestInForce(Mutex<Option<Digest>>);

#[cfg(feature = "follower")]
impl DigestInForce {
    pub(crate) fn get(&self) -> Option<Digest> {
        *self.0.lock()
    }
}

struct InFlightWakeFn(Arc<dyn Fn() + Send + Sync>);

impl fmt::Debug for InFlightWakeFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("InFlightWakeFn")
    }
}

/// Built once at gateway startup. The engine keeps stage state such as rotations and sent
/// prefixes. Worker lists stay with the host. Health, vetoes and live in-flight counts stay on
/// workers.
#[derive(Debug)]
pub struct InProcess {
    document: Arc<ArcSwap<InForce>>,
    /// Usually published after the spec; see `number_first` in Self::apply for the lease exception.
    applied: AtomicU64,
    /// [`Self::apply`] enables `candidate.in_flight` with Release before publishing the spec. Guard
    /// paths that test this flag need just one Acquire load to see it's disabled.
    reads_in_flight: AtomicBool,
    words: AtomicU8,
    /// Serializes membership notifications with [`Self::apply`] and the first `asks_a_controller`
    /// call so stages hear changes outside replacement. Decisions take no such lock.
    telling: Mutex<()>,
    #[cfg(feature = "controller")]
    keeper_dispatch: told_loads::KeeperDispatch,
    epochs: AtomicU64,
    clock: DecisionClock,
    held: HeldFaults,
    band_cuts: AtomicU64,
    spec_applies: series::SpecApplies,
    /// Set permanently under `telling` after notifying the current spec. A controller client hears
    /// no load reports, so [`Self::apply`] must notify each new spec before publication.
    asks: AtomicBool,
    /// The count and the single pass before it survive changes of document.
    hosts: AtomicU32,
    #[cfg(feature = "follower")]
    hosts_generation: Mutex<u64>,
    first: FirstPass,
    /// Shared booking tables across documents; set when a document with an admission is installed.
    bookings: OnceLock<Arc<booked::ActiveBookings>>,
    /// Pairs reserve one ID each. Threads reserve 64 at a time for singles. The gateway bit
    /// [`LeaseId::OWN`] lasts until the counter advances by 2^63 (at least 2^57 runs of 64).
    leases: OwnWord,
    /// Each spec shares the same table so pins survive reloads.
    sessions: Arc<SessionTable>,
    affinity: Affinity,
    loads: task::Loads,
    members: membership::Handed,
    lists: HandedLists,
    tickets: Arc<tickets::Tickets>,
    /// Weak references to `document` and `tickets` avoid a cycle.
    in_flight_wake: InFlightWakeFn,
    listings: put_out::Listings,
    #[cfg(feature = "follower")]
    placed_by_host: series::PlacedByHost,
    #[cfg(feature = "follower")]
    followed: Mutex<series::Followed>,
    #[cfg(feature = "follower")]
    digest: Arc<DigestInForce>,
    sheds: Box<sheds::Sheds>,
}

/// `repr(u8)` keeps the tag out of the niche of [`EncodeLists::prepared_input`], which every match
/// on a single or pair list would otherwise decode.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
#[repr(u8)]
pub enum WorkerLists<'a> {
    #[default]
    None,
    Single(LentList<'a>),
    Pair(pair::PairLists<'a>),
    Encode(EncodeLists<'a>),
}

/// A maker that supplies the host lists required by [`Decides`].
pub trait LendsLists: RequestMaker {
    /// The host's worker lists for this request; the default lends none, which the engine refuses.
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::None
    }
}

impl LendsLists for Request<'_> {}

type ShadowWord = (u32, ShadowRows);

type AloneWord = (AloneProfile, AloneAsks);

const fn picks_alone(word: Option<AloneWord>) -> bool {
    matches!(word, Some((_, AloneAsks::Nothing)))
}

type AloneKept = (
    Box<str>,
    Option<AloneWord>,
    Option<u32>,
    ModelFingerprint,
    Option<ModelTakers>,
    Option<SingleTakers>,
);

type AheadKept = (Box<str>, Phase, (bool, bool, bool));

/// The mask position must index the same cut in [`PoolRecords::cut_at`].
type LabelledWord = (AloneProfile, u8, OwnPicker);

#[derive(Clone, Copy, Debug)]
enum Second<'a> {
    Shadow(Option<ShadowWord>),
    Canary(&'a Canary, Option<ShadowWord>),
}

fn bare_stands(spec: &AppliedSpec, model: &str) -> bool {
    spec.key_sources_by_lookup(model, Phase::Single).is_none() && !singles_read_holders(spec)
}

fn singles_read_holders(spec: &AppliedSpec) -> bool {
    spec.engine().needs_for_phase(Phase::Single).affinity
}

#[derive(Debug)]
pub(crate) struct PoolMembers {
    pub(super) live: OnceLock<Arc<()>>,
    workers: Arc<[Arc<dyn Worker>]>,
    rotation: OwnWord,
    ruled_draws: OwnWord,
    records: OnceLock<PoolRecords>,
    ahead: OnceLock<AheadKept>,
    wires: OnceLock<WireModes>,
    alone: OnceLock<AloneKept>,
    labelled: OnceLock<(Box<str>, [Option<LabelledWord>; 2])>,
    drawn_charged: OnceLock<(Box<str>, Option<AloneProfile>)>,
    shadow: OnceLock<(Box<str>, Option<ShadowWord>)>,
    affinity: PoolAffinity,
    load_limits:
        [OnceLock<(Box<str>, admitted::LoadLimitsWord)>; super::framework::admission::POOLS],
    encoders_load_limit: AtomicU8,
    unlabelled: AtomicU8,
    remembered: RememberedSlots,
    listed: AtomicU64,
}

#[derive(Debug, Default)]
struct RememberedWord {
    epoch: AtomicU64,
    bits: AtomicU64,
}

impl RememberedWord {
    #[inline(always)]
    fn contains(&self, epoch: u64, bit: u64) -> bool {
        if epoch == 0 || self.epoch.load(Ordering::Acquire) != epoch {
            return false;
        }
        if (self.bits.load(Ordering::Acquire) & bit) == 0 {
            return false;
        }
        self.epoch.load(Ordering::Relaxed) == epoch
    }

    fn mark_locked(&self, epoch: u64, bit: u64) {
        let cur = self.epoch.load(Ordering::Relaxed);
        if epoch < cur {
            return;
        }
        if epoch > cur {
            self.epoch.store(0, Ordering::Relaxed);
            self.bits.store(bit, Ordering::Release);
            self.epoch.store(epoch, Ordering::Release);
        } else {
            self.bits.fetch_or(bit, Ordering::Release);
        }
    }
}

#[derive(Debug, Default)]
struct RememberedSlots {
    first: RememberedWord,
    rest: OnceLock<Box<[RememberedWord]>>,
    lock: Mutex<()>,
}

impl RememberedSlots {
    #[inline(always)]
    fn contains(&self, epoch: u64, pos: usize) -> bool {
        if pos < 64 {
            return self.first.contains(epoch, 1u64 << pos);
        }
        let Some(rest) = self.rest.get() else {
            return false;
        };
        rest.get((pos - 64) >> 6)
            .is_some_and(|word| word.contains(epoch, 1u64 << (pos & 63)))
    }

    fn mark(&self, epoch: u64, pos: usize, len: usize) {
        if epoch == 0 {
            return;
        }
        let word = if pos < 64 {
            &self.first
        } else if pos < len {
            let rest = self.rest.get_or_init(|| {
                (0..(len - 64).div_ceil(64))
                    .map(|_| RememberedWord::default())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            &rest[(pos - 64) >> 6]
        } else {
            return;
        };
        let _held = self.lock.lock();
        word.mark_locked(epoch, 1u64 << (pos & 63));
    }
}

const LABELLED_UNSAID: u8 = 0;
const LABELLED_SKIPPED: u8 = 1;
const LABELLED_ASKED: u8 = 2;

/// Isolate frequent writes from the read-mostly fields alongside this word in the gateway snapshot.
#[derive(Debug)]
#[repr(align(128))]
struct OwnWord(AtomicU64);

const RULED_LEFT: u64 = (1 << RULED_OUTS_AT) - 1;
const RULED_OUTS_AT: u32 = 32;
const RULED_OUTS: u64 = 0xFF;
const RULED_OUTS_MOST: u64 = 4;
const RULED_SHORTEST: u32 = super::framework::DRAW_FROM.ilog2();
const RULED_WARY_AT: u32 = 40;
const RULED_WARY_MOST: u64 = 15;
const RULED_WARY_STEP: u64 = 0xFF;
const RULED_FEW: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuledBehind {
    Draw,
    Whole,
    TurnedAway,
}

impl PoolMembers {
    #[must_use]
    pub fn workers(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.workers
    }

    pub(super) fn live(&self) -> &Arc<()> {
        self.live.get_or_init(|| Arc::new(()))
    }

    fn ruled_draw_word(&self) -> u64 {
        self.ruled_draws.0.load(Ordering::Relaxed)
    }

    #[inline(never)]
    fn ruled_draw_behind(&self, word: u64, most_take: impl FnOnce() -> bool) -> RuledBehind {
        if word & RULED_LEFT != 0 {
            self.ruled_draws.0.store(word - 1, Ordering::Relaxed);
            return RuledBehind::Whole;
        }
        if word >> RULED_WARY_AT != 0 && !most_take() {
            return RuledBehind::TurnedAway;
        }
        RuledBehind::Draw
    }

    fn ruled_draw_answered(&self, word: u64, seed: u64) {
        let wary = word >> RULED_WARY_AT;
        let wary = wary.saturating_sub(u64::from(seed & RULED_WARY_STEP == 0));
        let ended = wary << RULED_WARY_AT;
        if ended != word {
            self.ruled_draws.0.store(ended, Ordering::Relaxed);
        }
    }

    fn ruled_draw_out(&self, asked_first: bool, taken: Option<usize>) {
        let word = self.ruled_draws.0.load(Ordering::Relaxed);
        let workers = self.workers.len();
        let size = workers.checked_ilog2().unwrap_or(0);
        let borne = size.saturating_sub(RULED_SHORTEST) / 2;
        let few = taken.is_some_and(|taken| taken << (RULED_FEW + borne) <= workers);
        if asked_first && !few {
            return;
        }
        let outs = (((word >> RULED_OUTS_AT) & RULED_OUTS) + 1).min(RULED_OUTS_MOST);
        let borne = u64::from(borne) + u64::from(asked_first);
        let whole = (1 << outs.saturating_sub(borne)) - 1;
        let wary = if few {
            RULED_WARY_MOST
        } else {
            word >> RULED_WARY_AT
        };
        let ended = wary << RULED_WARY_AT | outs << RULED_OUTS_AT | whole;
        if ended != word {
            self.ruled_draws.0.store(ended, Ordering::Relaxed);
        }
    }

    /// Fixed worker facts, pool engines and pool number for the life of the list.
    #[must_use]
    pub fn records(&self, spec: &AppliedSpec, clock: &DecisionClock) -> &PoolRecords {
        self.records
            .get_or_init(|| PoolRecords::new(&self.workers, spec, clock))
    }

    /// How many times the list's reports were converted, or zero before its records exist.
    #[must_use]
    pub fn conversions(&self) -> u64 {
        self.records.get().map_or(0, PoolRecords::conversions)
    }

    /// Every wire mode the list's workers registered with, gathered on first use.
    #[must_use]
    pub fn wires(&self) -> WireModes {
        *self.wires.get_or_init(|| {
            self.workers.iter().fold(WireModes::NONE, |wires, worker| {
                wires.union(WireModes::from(*worker.connection_mode()))
            })
        })
    }

    /// The list's affinity state, which refreshes cache-index worker numbers and warming rows once
    /// a second and on number reassignment.
    #[must_use]
    pub fn affinity(&self) -> &PoolAffinity {
        &self.affinity
    }

    fn alone(&self, spec: &AppliedSpec, model: &str) -> Option<AloneWord> {
        self.alone_at(spec, model).0
    }

    #[inline]
    fn alone_at(&self, spec: &AppliedSpec, model: &str) -> (Option<AloneWord>, Option<u32>) {
        let (alone, at, _) = self.alone_for_key(spec, model);
        (alone, at)
    }

    /// On [`ModelFingerprint::NONE`] the caller must fingerprint the other model.
    #[inline]
    fn alone_for_key(
        &self,
        spec: &AppliedSpec,
        model: &str,
    ) -> (Option<AloneWord>, Option<u32>, ModelFingerprint) {
        let (named, alone, at, fingerprint, _, _) = match self.alone.get() {
            Some(kept) => kept,
            None => self.alone_keep(spec, model),
        };
        if str_eq(named, model) {
            (*alone, *at, *fingerprint)
        } else {
            (self.alone_other(spec, model), None, ModelFingerprint::NONE)
        }
    }

    #[inline]
    fn single_takers(&self, spec: &AppliedSpec, model: &str) -> Option<&SingleTakers> {
        let kept = self
            .alone
            .get()
            .unwrap_or_else(|| self.alone_keep(spec, model));
        str_eq(&kept.0, model).then_some(kept.5.as_ref()).flatten()
    }

    #[inline]
    fn alone_and_kept(
        &self,
        spec: &AppliedSpec,
        model: &str,
    ) -> (Option<AloneWord>, Option<&AloneKept>) {
        let kept = match self.alone.get() {
            Some(kept) => kept,
            None => self.alone_keep(spec, model),
        };
        if str_eq(&kept.0, model) {
            (kept.1, Some(kept))
        } else {
            (self.alone_other(spec, model), None)
        }
    }

    #[inline]
    fn skips_labelled(&self) -> bool {
        self.unlabelled.load(Ordering::Relaxed) == LABELLED_SKIPPED
    }

    /// Outer `None` means uninitialized or another model. [`Self::alone`] handles both.
    #[inline]
    fn alone_kept(&self, model: &str) -> Option<Option<AloneWord>> {
        let (named, alone, ..) = self.alone.get()?;
        str_eq(named, model).then_some(*alone)
    }

    #[inline]
    fn alone_of_first(&self) -> Option<Option<AloneWord>> {
        self.alone.get().map(|(_, alone, ..)| *alone)
    }

    #[inline]
    fn keeps_no_pick(&self) -> bool {
        self.alone
            .get()
            .is_some_and(|(_, alone, ..)| !picks_alone(*alone))
    }

    #[cold]
    #[inline(never)]
    fn alone_found(spec: &AppliedSpec, model: &str) -> Option<AloneWord> {
        let word = spec.engine().alone_for(model, Phase::Single)?;
        (word.1 != AloneAsks::Bare || bare_stands(spec, model)).then_some(word)
    }

    #[cold]
    #[inline(never)]
    fn alone_other(&self, spec: &AppliedSpec, model: &str) -> Option<AloneWord> {
        if self.unlabelled.load(Ordering::Relaxed) != LABELLED_ASKED {
            self.unlabelled.store(LABELLED_ASKED, Ordering::Relaxed);
        }
        Self::alone_found(spec, model)
    }

    #[cold]
    #[inline(never)]
    fn alone_keep(&self, spec: &AppliedSpec, model: &str) -> &AloneKept {
        self.alone.get_or_init(|| {
            let engine = spec.engine();
            let at = engine.binding_position(model, Phase::Single);
            let word = Self::alone_found(spec, model);
            let takers = engine.takers_of(model, Phase::Single);
            let direct = at
                .is_none()
                .then(|| engine.single_takers_of(model, |b| spec.key_sources_at(b).is_some()))
                .flatten();
            let fp = ModelFingerprint::of(model);
            (model.into(), word, at, fp, takers, direct)
        })
    }

    fn labelled(&self, spec: &AppliedSpec, model: &str) -> Option<LabelledWord> {
        let find = || Self::labelled_found(spec, model);
        let (named, [free, _]) = self
            .labelled
            .get_or_init(|| self.labelled_first(spec, model));
        if str_eq(named, model) {
            *free
        } else {
            find()[0]
        }
    }

    fn labelled_charged(&self, spec: &AppliedSpec, model: &str) -> Option<LabelledWord> {
        let find = || Self::labelled_found(spec, model);
        let (named, [_, charged]) = self
            .labelled
            .get_or_init(|| self.labelled_first(spec, model));
        if str_eq(named, model) {
            *charged
        } else {
            find()[1]
        }
    }

    #[cold]
    #[inline(never)]
    fn labelled_first(
        &self,
        spec: &AppliedSpec,
        model: &str,
    ) -> (Box<str>, [Option<LabelledWord>; 2]) {
        let found = Self::labelled_found(spec, model);
        let first = self.alone.get();
        let first = first.is_some_and(|(named, ..)| **named == *model);
        if first && found.iter().all(Option::is_none) {
            let (unsaid, skipped) = (LABELLED_UNSAID, LABELLED_SKIPPED);
            let relaxed = Ordering::Relaxed;
            let _ = self
                .unlabelled
                .compare_exchange(unsaid, skipped, relaxed, relaxed);
        }
        (model.into(), found)
    }

    fn labelled_found(spec: &AppliedSpec, model: &str) -> [Option<LabelledWord>; 2] {
        let word = spec.engine().labelled_for(model, Phase::Single);
        let kept = |charged: bool| {
            let (profile, at, by, _) = word.filter(|word| word.3 == charged)?;
            Some((profile, at, by))
        };
        [kept(false), kept(true)]
    }

    fn drawn_charged(&self, spec: &AppliedSpec, model: &str) -> Option<AloneProfile> {
        let find = || {
            let profile = spec.engine().drawn_charged_for(model, Phase::Single)?;
            bare_stands(spec, model).then_some(profile)
        };
        let (named, drawn) = self.drawn_charged.get_or_init(|| (model.into(), find()));
        if str_eq(named, model) {
            *drawn
        } else {
            find()
        }
    }

    fn second<'a>(&self, spec: &'a AppliedSpec, model: &str, phase: Phase) -> Second<'a> {
        let find = || {
            let engine = spec.engine();
            let at = engine.binding_position(model, phase);
            match at.and_then(|at| engine.canary_at(at)) {
                Some(canary) => {
                    Second::Canary(canary, at.and_then(|at| engine.left_by(canary, at)))
                }
                None => Second::Shadow(engine.list_word_at(at, model, phase)),
            }
        };
        if phase != Phase::Single {
            return find();
        }
        match self.shadow.get() {
            Some((named, shadow)) if str_eq(named, model) => Second::Shadow(*shadow),
            Some(_) => find(),
            None => {
                let found = find();
                if let Second::Shadow(shadow) = found {
                    // Another thread's word of the same list is the same.
                    let _ = self.shadow.set((model.into(), shadow));
                }
                found
            }
        }
    }
}

impl InProcess {
    /// An engine under `spec` with no host data; [`Self::start`] makes one with it.
    #[must_use]
    pub fn new(mut spec: AppliedSpec) -> Self {
        // Sharing sets both session times from the spec.
        let sessions = Arc::new(SessionTable::new(0).with_shards(shards_for_this_host()));
        spec.share_sessions(Arc::clone(&sessions));
        let document = InForce::of(spec).behind(None);
        Self::warn_of_start(&document.spec);
        let tickets = Arc::new(tickets::Tickets::under(&document));
        let first = tickets.first_pass();
        let reads_in_flight = document
            .spec
            .engine()
            .admitted()
            .is_some_and(|admitted| admitted.reads_in_flight());
        let document = Arc::new(ArcSwap::from_pointee(document));
        let document_w = Arc::downgrade(&document);
        let tickets_w = Arc::downgrade(&tickets);
        let in_flight_wake = InFlightWakeFn(Arc::new(move || {
            let (Some(document), Some(tickets)) = (document_w.upgrade(), tickets_w.upgrade())
            else {
                return;
            };
            let in_force = document.load();
            if in_force
                .spec
                .engine()
                .admitted()
                .is_some_and(|admitted| admitted.takes_owed())
            {
                let now = clock_now();
                tickets.reported(&**in_force, now);
            }
        }));
        let wake_id = Arc::as_ptr(&tickets).addr();
        let bookings = OnceLock::new();
        if let Some(admitted) = document.load().spec.engine().admitted() {
            admitted.share_first(&first);
            admitted.share_active(Arc::clone(bookings.get_or_init(Arc::default)));
            if admitted.reads_in_flight() {
                admitted.share_in_flight_wake(wake_id, Arc::clone(&in_flight_wake.0));
            }
        }
        #[cfg(feature = "follower")]
        let digest = Arc::new(DigestInForce(Mutex::new(document.load().spec.digest())));
        let applied = document.load().applied;
        let words = document.load().words();
        let now = clock_now();
        let history = Duration::from_millis(u64::from(super::view::LOAD_REPORT_CLOCK_HISTORY_MS));
        let origin = now
            .checked_sub(history)
            .or_else(|| now.checked_sub(Duration::from_secs(1)))
            .unwrap_or(now);
        let engine = Self {
            applied: AtomicU64::new(applied),
            reads_in_flight: AtomicBool::new(reads_in_flight),
            words: AtomicU8::new(words),
            tickets,
            in_flight_wake,
            listings: put_out::Listings::default(),
            document,
            telling: Mutex::new(()),
            #[cfg(feature = "controller")]
            keeper_dispatch: told_loads::KeeperDispatch::default(),
            epochs: AtomicU64::new(0),
            clock: DecisionClock::from_origin(origin),
            held: HeldFaults::default(),
            band_cuts: AtomicU64::new(0),
            spec_applies: series::SpecApplies::at_start(),
            asks: AtomicBool::new(false),
            hosts: AtomicU32::new(0),
            #[cfg(feature = "follower")]
            hosts_generation: Mutex::new(0),
            first,
            bookings,
            leases: OwnWord(AtomicU64::new(LeaseId::OWN)),
            sessions,
            affinity: Affinity::default(),
            loads: task::Loads::default(),
            members: membership::Handed::default(),
            lists: HandedLists::default(),
            #[cfg(feature = "follower")]
            placed_by_host: series::PlacedByHost::default(),
            #[cfg(feature = "follower")]
            followed: Mutex::default(),
            #[cfg(feature = "follower")]
            digest,
            sheds: sheds::Sheds::new(),
        };
        engine.keep_bookings(&engine.document.load());
        engine
    }

    /// Keeps `document`'s booking table while it lives or still holds a booking; drops empty
    /// tables of gone documents. Single writer: startup, then each apply under `telling`.
    fn keep_bookings(&self, document: &InForce) {
        let admitted = document.spec.engine().admitted().filter(|on| on.holds());
        let Some(active) = self.bookings.get() else {
            return;
        };
        let kept = active.load();
        if admitted.is_none() && kept.is_none() {
            return;
        }
        #[cfg(test)]
        tests::run_keeping_admitted();
        let live = kept.as_deref().into_iter().flatten();
        let live = live
            .filter(|(g, table)| {
                // Count > 1 means Admitted still owns its clone (or a reader holds one briefly).
                let alive = Arc::strong_count(table) > 1;
                let survives = !alive && table.has_bookings();
                if survives {
                    tracing::debug!(generation = *g, "orphaned booking table kept");
                }
                alive || survives
            })
            .cloned();
        let added = admitted.map(|on| (document.spec.generation(), on.shared_bookings()));
        let next: Vec<_> = live.chain(added).collect();
        drop(kept);
        active.keep(next);
    }

    /// The booking table of `generation` while its document lives or still holds a booking.
    fn bookings_of(&self, generation: u64) -> Option<Arc<booked::Bookings>> {
        self.bookings.get()?.of(generation)
    }

    /// Use the host's origin so stages read host-dated leases on the clock that wrote them.
    #[must_use]
    pub(crate) fn with_origin(spec: AppliedSpec, origin: Instant) -> Self {
        Self {
            clock: DecisionClock::from_origin(origin),
            ..Self::new(spec)
        }
    }

    #[must_use]
    pub(crate) fn held_faults(&self) -> [u64; 3] {
        self.held.read()
    }

    /// The engine's affinity state; supply the gateway's cache-event indexes once at startup via
    /// [`Affinity::set_indexes`].
    #[must_use]
    pub fn affinity(&self) -> &Affinity {
        &self.affinity
    }

    /// Clears sent-prefix records for `addresses` (keyed by [`WorkerId::from_address`]) without
    /// altering membership; use [`Affinity::forget_prefixes`] for custom worker IDs.
    pub fn forget_prefixes<S: AsRef<str>>(&self, addresses: &[S]) {
        let ids: Vec<WorkerId> = addresses
            .iter()
            .map(|address| WorkerId::from_address(address.as_ref()))
            .collect();
        self.affinity.forget_prefixes(&ids);
    }

    /// At a reused address call this before [`Self::joined`] or the serving worker will appear
    /// gone.
    pub fn forget(&self, address: &str) {
        let id = WorkerId::from_address(address);
        self.members.remove_object(id);
        self.left(id);
    }

    /// Call at registration alongside classic policies, subject to the registry and ordering rules
    /// of [`Self::forget`].
    pub fn joined(&self, address: &str) {
        self.came(WorkerId::from_address(address));
    }

    fn left(&self, id: WorkerId) {
        self.tell(&Membership::Removed(id));
    }

    fn came(&self, id: WorkerId) {
        self.tell(&Membership::Added(id));
    }

    fn tell(&self, change: &Membership<'_>) {
        let _held = self.telling.lock();
        self.told(self.document.load().spec.engine(), change);
    }

    /// Caller holds `telling`. Unlike `Self::on_membership` and `Self::on_membership_revised`,
    /// this skips the session table.
    fn told(&self, engine: &Engine, change: &Membership<'_>) {
        self.hears(engine, change, |engine, now| {
            self.word_caught(|| engine.membership_stages_at(change, now));
        });
    }

    /// A panic skips the remaining stages in `tell` and counts toward [`Self::unheard`]. Return
    /// `None` so the request, registration, removal or apply can continue.
    #[inline]
    pub(super) fn word_caught<R>(&self, tell: impl FnOnce() -> R) -> Option<R> {
        match catch_unwind(AssertUnwindSafe(tell)) {
            Ok(answered) => Some(answered),
            Err(payload) => {
                release(payload);
                self.held.words.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    #[inline(always)]
    fn told_of<I: Issuing>(&self, issuing: I, sends: &Engine, held: &HeldDecision<'_>, said: Said) {
        let micros = |at| self.clock.micros(at);
        let tell = || match held.lease.side {
            Side::Single => {
                lease_events::single(&lease_events::of_host(issuing, sends), held, said);
            }
            Side::Prefill => {
                lease_events::pair(&lease_events::of_host(issuing, sends), held, said, micros);
            }
            Side::Decode | Side::Encode => {}
        };
        self.word_caught(tell);
    }

    #[cold]
    #[inline(never)]
    fn wake_owed_caught(&self, document: &InForce) {
        self.word_caught(|| self.wake_owed(document));
    }

    #[inline(always)]
    fn tell_and_wake(&self, document: &InForce, tell: impl FnOnce()) {
        if self
            .word_caught(|| {
                tell();
                if document.admits {
                    self.wake_owed(document);
                }
            })
            .is_none()
            && document.admits
        {
            self.wake_owed_caught(document);
        }
    }

    /// `send` must keep the `ends` it is given for [`Self::sent_ended`]. Zero means no end.
    /// `before_wake` runs after telling the engine and before waking queued waiters.
    pub(crate) fn sent(
        &self,
        send: impl FnOnce(u32) -> RankSend,
        before_wake: impl FnOnce(bool),
    ) -> bool {
        let document = self.in_force();
        let sent = send(document.ends_unleased);
        let _ = self.word_caught(|| {
            lease_events::sent_of_host(document.spec.engine(), sent);
        });
        before_wake(document.counts_ended);
        if document.admits {
            self.wake_owed_in_word(&document);
        }
        self.reads_in_flight.load(Ordering::Acquire)
    }

    pub(crate) fn say_completed_on(
        &self,
        w: Option<&Arc<dyn Worker>>,
        _: GatewayId,
        h: &HeldDecision<'_>,
        o: Outcome,
        (sent, now): (Instant, Instant),
    ) {
        let document = self.in_force();
        let retained = if w.is_none() && ends_direct_lease(h, Said::Completed(o)) {
            self.members
                .take_lease_worker(h.lease.id, h.index, credit_target_id(h, &o))
        } else {
            membership::LeaseWorker::Unknown
        };
        if document.counts_ended && o.class == TransportClass::Ok {
            let sent = self.clock.micros(sent);
            if self.may_count_ended(sent) {
                let (worker, fallback) = match &retained {
                    membership::LeaseWorker::Unknown => (w, true),
                    membership::LeaseWorker::Bound(arc) => (arc.as_ref(), false),
                };
                self.leased_completed(&document, worker, fallback, h, &o, (sent, now));
            }
        }
        self.say_under(&document, h, Said::Completed(o));
    }

    #[inline(always)]
    pub(crate) fn clock_micros(&self, at: Instant) -> u64 {
        self.clock.micros(at)
    }

    #[inline(always)]
    pub(crate) fn counts_ended(&self) -> bool {
        self.in_force().counts_ended
    }

    #[inline(always)]
    pub(crate) fn may_count_ended(&self, sent: u64) -> bool {
        self.loads.may_count_ended(sent)
    }

    #[inline]
    pub(crate) fn reads_in_flight(&self) -> bool {
        self.reads_in_flight.load(Ordering::Acquire)
    }

    pub(crate) fn sent_ended(&self, sent: RankSend, ends: u32) {
        let document = self.in_force();
        if document.ends_unleased == ends {
            self.tell_and_wake(&document, || {
                lease_events::sent_ended_of_host(document.spec.engine(), sent);
            });
        }
        if self.reads_in_flight.load(Ordering::Acquire) {
            let ((worker, rank), _) = sent.counted();
            self.in_flight_released_at(&document, worker, rank);
        }
    }

    pub(crate) fn pin_sent(&self, sent: Followed) {
        let table = &self.sessions;
        self.word_caught(|| table.followed_sent(sent.key, sent.worker, sent.at_micros));
    }

    /// No live count read may see a partial transfer.
    pub(crate) fn pair_primary_guard<R>(
        &self,
        key: Option<booked::Key>,
        target: Option<(WorkerId, u16)>,
        is_ahead: bool,
        make_guard: impl FnOnce() -> R,
    ) -> (R, Option<AheadState>) {
        if !self.reads_in_flight.load(Ordering::Acquire) {
            return (make_guard(), None);
        }
        let document = self.in_force();
        let Some(admitted) = document
            .spec
            .engine()
            .admitted()
            .filter(|admitted| admitted.reads_in_flight())
        else {
            return (make_guard(), None);
        };
        let (guard, state, reopened) =
            admitted.pair_primary_guard(key, target, is_ahead, make_guard);
        if reopened {
            self.word_caught(|| self.wake_owed(&document));
        }
        (guard, state)
    }

    /// Call before dispatch notification for a single or prefill placement, or from
    /// [`Self::replica_guard_added`] for a live replica.
    pub(crate) fn primary_guard_added(
        door: &'static Self,
        worker: WorkerId,
        rank: u16,
        lease: Option<u64>,
    ) -> Option<GuardHold> {
        let lease = lease?;
        let (room, listed) = door.listings.guard_added(lease)?;
        Some(GuardHold::new(door, room, listed, worker, rank, lease))
    }

    /// For a guard that has already raised `worker.load()` (a replica of a live primary guard, or
    /// an unleased prefill's own guard): judges the worker's `candidate.in_flight` members, then takes
    /// the lease's guard credit.
    pub(crate) fn replica_guard_added(
        door: &'static Self,
        worker: WorkerId,
        rank: u16,
        lease: Option<u64>,
    ) -> Option<GuardHold> {
        if door.reads_in_flight.load(Ordering::Acquire) {
            let document = door.in_force();
            if let Some(admitted) = document
                .spec
                .engine()
                .admitted()
                .filter(|admitted| admitted.reads_in_flight())
            {
                door.word_caught(|| {
                    if admitted.judge_in_flight_for((worker, rank)) {
                        door.wake_owed(&document);
                    }
                });
            }
        }
        Self::primary_guard_added(door, worker, rank, lease)
    }

    pub(crate) fn in_flight_guard_added(
        door: &'static Self,
        worker: WorkerId,
        rank: u16,
        lease: Option<u64>,
    ) -> Option<GuardHold> {
        let document = door.in_force();
        if let Some(admitted) = document.spec.engine().admitted() {
            if admitted.reads_in_flight() {
                let target = Target {
                    id: worker,
                    dp_rank: rank,
                    ..Target::default()
                };
                let now = clock_now();
                door.word_caught(|| {
                    let (reopened, faults) = admitted.restated_of_added(&target, &door.clock, now);
                    door.note_upkeep(faults);
                    if reopened {
                        door.tickets.reported(&*document, now);
                    }
                });
            }
        }
        let lease = lease?;
        let (room, listed) = door.listings.guard_added(lease)?;
        Some(GuardHold::new(door, room, listed, worker, rank, lease))
    }

    pub(crate) fn in_flight_wake_id(&self) -> usize {
        Arc::as_ptr(&self.tickets).addr()
    }

    pub(crate) fn in_flight_guard_dropped(door: &'static Self, worker: WorkerId, rank: u16) {
        if !door.reads_in_flight.load(Ordering::Acquire) {
            return;
        }
        door.in_flight_released_at(&door.in_force(), worker, rank);
    }

    fn in_flight_released_at(&self, document: &InForce, worker: WorkerId, rank: u16) {
        let Some(admitted) = document
            .spec
            .engine()
            .admitted()
            .filter(|admitted| admitted.reads_in_flight())
        else {
            return;
        };
        self.word_caught(|| {
            admitted.rejudge_in_flight((worker, rank));
            self.wake_owed(document);
        });
    }
}

impl InProcess {
    #[cold]
    #[inline(never)]
    fn told_older(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        if held.lease.generation > document.spec.generation() {
            return self.told_apart(&self.document.load_full(), held, said);
        }
        self.told_apart(document, held, said);
    }

    fn told_apart(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        if held.lease.generation != document.spec.generation() {
            if let Said::Dispatched(dispatch, _) = said {
                if document
                    .spec
                    .engine()
                    .admitted()
                    .is_some_and(|admitted| admitted.reads_in_flight())
                {
                    self.listings.mark_sent(held.lease.id.0, dispatch.side);
                }
            }
            let sends = document.spec.engine();
            // Under a send-reading document the counts' `sent_booked` ends the earlier booking
            // through `ActiveBookings`; the fallback ends it only where no count asks.
            let converts = matches!(said, Said::Dispatched(..))
                && sends.admitted().is_some_and(|a| a.reads_sends());
            if let Some(end) = lease_events::ends_behind(held, said).filter(|_| !converts) {
                if let Some(table) = self.bookings_of(held.lease.generation) {
                    self.word_caught(|| lease_events::unbooked_behind(&table, held, said, end));
                }
            }
            let stood = document.stood_at(held.lease.generation);
            self.told_of(stood, sends, held, said);
            // The old engine took its charge with it. Don't consult the listing for that charge.
            self.lease_said(held, said, None);
            self.wake_owed_in_word(document);
            return;
        }
        if document.settles_alone {
            return self.told_settling(document, held, said);
        }
        if document.lists {
            return self.told_listed(document, held, said);
        }
        self.told_own(document, held, said);
    }

    #[inline(never)]
    fn told_listed(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        if let Said::Dispatched(dispatch, _) = said {
            if document
                .spec
                .engine()
                .admitted()
                .is_some_and(|admitted| admitted.reads_in_flight())
            {
                self.listings.mark_sent(held.lease.id.0, dispatch.side);
            }
        }
        self.told_taken(document, held, said);
        if !document.settles {
            self.lease_said(held, said, None);
            self.wake_owed_in_word(document);
            return;
        }
        let admitted = document.spec.engine().admitted();
        let untrued = self.lease_said(held, said, admitted.map(|admitted| &**admitted));
        self.wake_owed_in_word(document);
        self.settling(document, held, said, untrued);
    }

    #[inline(always)]
    fn told_own(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        self.told_taken(document, held, said);
        self.wake_owed_in_word(document);
    }

    #[inline(always)]
    fn told_taken(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        let kind = match said {
            Said::Dispatched(..) => EventKind::Dispatched,
            Said::Completed(_) => EventKind::Completed,
            Said::Released(..) => EventKind::Released,
        };
        let taken = match held.lease.side {
            Side::Single => document.takes(kind),
            _ => document.hears_leases(),
        };
        if taken {
            self.told_held(document, held, said);
        }
    }

    #[inline(never)]
    fn told_held(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        let sends = document.spec.engine();
        self.told_of(Apart(sends), sends, held, said);
    }

    #[inline(never)]
    fn told_settling(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        self.told_own(document, held, said);
        self.settling(document, held, said, false);
    }

    /// `untrued` ends the charge without a refund; only the second run reconciles it, or the unused
    /// estimate would be refunded twice.
    #[inline(always)]
    fn settling(&self, document: &InForce, held: &HeldDecision<'_>, said: Said, untrued: bool) {
        let Some(admitted) = document.spec.engine().admitted() else {
            return;
        };
        let pair = held.lease.side != Side::Single;
        self.word_caught(|| match said {
            Said::Dispatched(dispatch, _) => {
                if pair && dispatch.side == Side::Decode && held.decode.chosen {
                    if let Some(key) = lease_events::key(held.decision, held.lease) {
                        admitted.went(key);
                    }
                }
            }
            Said::Completed(_) | Said::Released(..) if untrued => {
                admitted.given_up(held, || self.clock.micros(clock_now()));
            }
            Said::Completed(outcome) if pair && outcome.side == Side::Prefill => {
                admitted.never_went(held);
            }
            Said::Completed(outcome) => {
                admitted.settled(held, &outcome, || self.clock.micros(clock_now()));
            }
            Said::Released(Some(Side::Prefill), _) if pair => admitted.never_went(held),
            Said::Released(Some(Side::Decode), _) if pair => admitted.decode_given_up(held),
            Said::Released(Some(Side::Single | Side::Encode), _) if pair => {}
            Said::Released(..) => {
                admitted.given_up(held, || self.clock.micros(clock_now()));
            }
        });
    }

    /// The store holds its worker lock. Acquire `telling` next, then the sent-prefix record locks;
    /// decisions can take a record lock but neither outer lock.
    #[cfg(any(test, not(feature = "controller")))]
    pub(crate) fn on_membership(&self, word: &Membership<'_>) {
        let _held = self.telling.lock();
        let document = self.document.load();
        self.hears(document.spec.engine(), word, |engine, now| {
            self.word_caught(|| engine.membership_heard_at(word, now));
        });
    }

    #[cfg(feature = "controller")]
    pub(crate) fn on_membership_revised(&self, word: &Membership<'_>, rev: RevisionChange) {
        let _held = self.telling.lock();
        let document = self.document.load_full();
        if document.spec.engine().keeps_loads() {
            self.hears(document.spec.engine(), word, |engine, now| {
                self.word_caught(|| engine.membership_non_keepers_heard_at(word, now));
            });
            self.keeper_dispatch.enqueue_membership(document, word, rev);
        } else {
            self.hears(document.spec.engine(), word, |engine, now| {
                self.word_caught(|| engine.membership_heard_at(word, now));
            });
        }
    }

    #[cfg(not(feature = "controller"))]
    pub(crate) fn on_membership_built_new(&self, word: &Membership<'_>) {
        let _held = self.telling.lock();
        let document = self.document.load();
        let own = document.spec.generation();
        let new = document.spec.engine().hearing(|made| made == own);
        self.hears(&new, word, |new, now| {
            self.word_caught(|| new.membership_heard_at(word, now));
        });
    }

    #[cfg(feature = "controller")]
    pub(crate) fn on_membership_built_new_controller(
        &self,
        word: &Membership<'_>,
        revisions: Vec<(WorkerId, u64)>,
        generation: u64,
        notify: Arc<watch::Sender<u64>>,
    ) {
        let _held = self.telling.lock();
        let document = self.document.load_full();
        let own = document.spec.generation();
        let new = document.spec.engine().hearing(|made| made == own);
        if document.spec.engine().keeps_loads() {
            self.hears(&new, word, |new, now| {
                self.word_caught(|| new.membership_non_keepers_heard_at(word, now));
            });
            let members = match *word {
                Membership::Snapshot(ids) => ids.to_vec(),
                _ => Vec::new(),
            };
            self.keeper_dispatch
                .enqueue_built_new(document, members, revisions, generation, notify);
        } else {
            self.hears(&new, word, |new, now| {
                self.word_caught(|| new.membership_heard_at(word, now));
            });
            self.keeper_dispatch.clear_revisions();
            notify.send_if_modified(|cur| {
                if generation > *cur {
                    *cur = generation;
                    true
                } else {
                    false
                }
            });
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn drain_keepers(&self) {
        self.keeper_dispatch.drain(self);
    }

    /// Caller holds `telling`. Update sent prefixes before notifying the selected engine or stages.
    fn hears(
        &self,
        engine: &Engine,
        change: &Membership<'_>,
        core: impl FnOnce(&Engine, &dyn Fn() -> u64),
    ) {
        match *change {
            Membership::Removed(id)
            | Membership::Replaced { old: id, .. }
            | Membership::Left { id, .. } => self.affinity.forget(id),
            Membership::Snapshot(standing) => self.affinity.keep(standing),
            Membership::Added(_) | Membership::Relabelled(_) | Membership::Resized(_) => {}
        }
        core(engine, &|| self.clock.micros(clock_now()));
    }

    /// The engine's decision clock, on which list records must be built.
    #[must_use]
    pub fn clock(&self) -> &DecisionClock {
        &self.clock
    }

    /// How many stage panics were caught during lease issue, dispatch, completion, release or
    /// membership changes.
    #[must_use]
    pub fn unheard(&self) -> u64 {
        self.held.words.load(Ordering::Relaxed)
    }

    /// A handle to the spec in force now, which keeps showing this version across reloads.
    #[must_use]
    pub fn spec(&self) -> SpecHandle {
        SpecHandle(self.document.load_full())
    }

    #[cfg(feature = "follower")]
    pub(crate) fn digest_in_force(&self) -> Arc<DigestInForce> {
        Arc::clone(&self.digest)
    }

    /// [`Self::apply`] publishes these flags after the spec and its number, so a decision in
    /// progress may see new flags alongside its old spec.
    #[must_use]
    pub fn pairing(&self) -> Pairing {
        document::pairing_of(self.words.load(Ordering::Acquire))
    }

    /// True for nonzero `explain.sample`.
    #[must_use]
    pub fn keeps_sample(&self) -> bool {
        document::samples_of(self.words.load(Ordering::Acquire))
    }

    /// Whether some binding issues session IDs; check before generating an ID solely for
    /// `PlaceRequest::issued_session`.
    #[must_use]
    pub fn issues_session_ids(&self) -> bool {
        document::issues_of(self.words.load(Ordering::Acquire))
    }

    /// Whether some binding says `override: allowed`; read a client profile name only if so.
    #[must_use]
    pub fn takes_profile_names(&self) -> bool {
        document::names_of(self.words.load(Ordering::Acquire))
    }

    /// True if a scheduler queue allows preemption under `enforce`.
    #[must_use]
    pub fn can_preempt(&self) -> bool {
        document::puts_out_of(self.words.load(Ordering::Acquire))
    }

    #[cfg(feature = "follower")]
    fn holds_own(&self) -> bool {
        document::holds_of(self.words.load(Ordering::Acquire))
    }

    /// Call without engine locks. Notify the current spec under `telling` before setting the flag
    /// so [`Self::apply`] cannot publish an uninformed successor.
    #[cfg(feature = "follower")]
    pub(crate) fn asks_a_controller(&self) {
        if self.asks.load(Ordering::Acquire) {
            return;
        }
        let _held = self.telling.lock();
        Self::hear_no_report(self.document.load().spec.engine());
        self.affinity.set_asks_controller();
        self.asks.store(true, Ordering::Release);
    }

    fn hear_no_report(engine: &Engine) {
        if let Some(admitted) = engine.admitted() {
            admitted.hear_no_report();
        }
    }

    /// The client profile name in `headers` under `header`: empty if names are not taken or it is
    /// absent, and a name no profile has if longer than 256 bytes.
    #[must_use]
    pub fn named_profile<'a>(
        &self,
        headers: &'a dyn request::HeaderRead,
        header: &http::HeaderName,
    ) -> &'a [u8] {
        // Spec names are text, so this byte cannot name one.
        const NO_PROFILES_NAME: &[u8] = &[0xFF];
        if !self.takes_profile_names() {
            return &[];
        }
        match headers.header_by(header) {
            None => &[],
            Some(name) if name.len() > MAX_NAMED_PROFILE => NO_PROFILES_NAME,
            Some(name) => name,
        }
    }

    /// Lend a ring only if a decision in the request's phases might use one.
    #[must_use]
    pub fn needs_ring(&self, phases: &[Phase]) -> bool {
        if !document::rings_of(self.words.load(Ordering::Acquire)) {
            return false;
        }
        self.with_spec(|spec| {
            let engine = spec.engine();
            spec.needs().ring
                && phases
                    .iter()
                    .any(|&phase| engine.needs_for_phase(phase).ring)
        })
    }

    /// List values are valid only under the applied number that built them.
    pub(super) fn applied(&self) -> u64 {
        self.document.load().applied
    }

    #[must_use]
    pub(crate) fn pool_members(&self, pool: &Arc<[Arc<dyn Worker>]>) -> PoolMembers {
        let epoch = self.epochs.fetch_add(1, Ordering::Relaxed) + 1;
        PoolMembers {
            live: OnceLock::new(),
            workers: Arc::clone(pool),
            rotation: OwnWord(AtomicU64::new(mixed(epoch) >> 32)),
            ruled_draws: OwnWord(AtomicU64::new(0)),
            records: OnceLock::new(),
            ahead: OnceLock::new(),
            wires: OnceLock::new(),
            alone: OnceLock::new(),
            labelled: OnceLock::new(),
            drawn_charged: OnceLock::new(),
            shadow: OnceLock::new(),
            affinity: PoolAffinity::default(),
            load_limits: Default::default(),
            encoders_load_limit: AtomicU8::new(admitted::UNASKED),
            unlabelled: AtomicU8::new(LABELLED_UNSAID),
            remembered: RememberedSlots::default(),
            listed: AtomicU64::new(PoolMembers::LISTED_UNASKED),
        }
    }
}

impl InProcess {
    #[must_use]
    pub(crate) fn pool_members_with_fixed_facts(
        &self,
        spec: &AppliedSpec,
        pool: &Arc<[Arc<dyn Worker>]>,
        facts_of: impl FnMut(&Arc<dyn Worker>) -> FixedFacts,
    ) -> PoolMembers {
        let records = PoolRecords::with_fixed_facts(pool, spec, &self.clock, facts_of);
        PoolMembers {
            records: OnceLock::from(records),
            ..self.pool_members(pool)
        }
    }
}

impl SpecHandle {
    /// At policy construction, look up the first binding matching model and phase.
    #[must_use]
    pub fn place_for(&self, model: &str, phase: Phase) -> Place<'_> {
        self.0.spec.engine().place_for(model, phase)
    }

    /// First bound place a picker alone can't decide, or `None` if it can decide every place.
    #[must_use]
    pub fn not_alone(&self) -> Option<NotAlone<'_>> {
        self.0.spec.engine().not_alone()
    }
}

impl InProcess {
    /// Keep `profile` with the `document` that supplied it and refresh both after [`Self::apply`].
    /// Even if nobody passes, the turn stays taken.
    #[must_use]
    pub fn pick(
        &self,
        document: &SpecHandle,
        profile: AloneProfile,
        list: LentList<'_>,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        let own = self.under(&document.0);
        own.pick_over(profile, own.members_of(list), admits)
    }
}

impl Loaded<'_, '_> {
    #[inline]
    pub(super) fn pick_over(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        self.pick_for::<false, false>(profile, members, admits)
    }

    /// Every miss must lead to a whole decision under the same rule; a stale miss costs a full
    /// decision without losing a placement.
    #[inline]
    pub(super) fn pick_ahead(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        self.pick_for::<true, false>(profile, members, admits)
    }

    #[inline]
    pub(super) fn pick_ahead_bounded(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        self.pick_for::<true, true>(profile, members, admits)
    }

    #[inline]
    pub(super) fn pick_direct(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        let engine = self.document.spec.engine();
        let workers = &members.workers;
        let admit = |at: usize| workers.get(at).is_some_and(|w| admits(w.routing_state()));
        match engine.own_picker(profile.0)? {
            OwnPicker::InOrder => pick_in_order_by(
                workers.len().min(super::framework::DRAW_BOUND as usize),
                admit,
            ),
            OwnPicker::Draws => draw_alone_by(workers.len(), admit),
            OwnPicker::Turns if !engine.draws_turn(profile) => {
                let pool = PoolWord {
                    rows: workers.len(),
                    word: &members.rotation.0,
                };
                turn_alone_by(&pool, admit)
            }
            OwnPicker::Turns => {
                let word = &members.rotation.0;
                let cur = (!workers.is_empty()).then(|| word.load(Ordering::Relaxed))?;
                let (turn, next) = (cur as usize % workers.len(), cur.wrapping_add(1));
                let cas = || word.compare_exchange(cur, next, Ordering::Relaxed, Ordering::Relaxed);
                admit(turn).then(cas)?.ok().map(|_| turn)
            }
        }
    }

    #[inline(always)]
    fn pick_for<const AHEAD: bool, const BOUNDED_IN_ORDER: bool>(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        let engine = self.document.spec.engine();
        let workers: &[Arc<dyn Worker>] = &members.workers;
        let admit = |at: usize| {
            workers
                .get(at)
                .is_some_and(|worker| admits(worker.routing_state()))
        };
        match engine.own_picker(profile.0) {
            Some(OwnPicker::InOrder) if BOUNDED_IN_ORDER => {
                let rows = workers.len().min(super::framework::DRAW_BOUND as usize);
                pick_in_order_by(rows, admit)
            }
            Some(OwnPicker::InOrder) => pick_in_order_by(workers.len(), admit),
            Some(OwnPicker::Turns) => {
                let pool = PoolWord {
                    rows: workers.len(),
                    word: &members.rotation.0,
                };
                turn_alone_by(&pool, admit)
                    .or_else(|| self.pick_missed::<AHEAD>(profile, members, admits))
            }
            Some(OwnPicker::Draws) => draw_alone_by(workers.len(), admit)
                .or_else(|| self.pick_missed::<AHEAD>(profile, members, admits)),
            None => self.pick_other::<AHEAD>(profile, members, admits),
        }
    }

    #[cold]
    #[inline(never)]
    fn pick_missed<const AHEAD: bool>(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        let picker = self.picker_of(profile)?;
        let picked = among_recorded::<AHEAD>(picker, members, admits);
        if AHEAD && picked.is_none() {
            let pool = PoolWord {
                rows: members.workers.len(),
                word: &members.rotation.0,
            };
            hand_turn_back(self.document.spec.engine(), profile, &pool);
        }
        picked
    }

    #[inline(never)]
    fn pick_other<const AHEAD: bool>(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        let picker = self.picker_of(profile)?;
        let engine = self.document.spec.engine();
        pick_by::<AHEAD>(picker, members, admits, |pool| {
            if AHEAD {
                hand_turn_back(engine, profile, pool);
            }
        })
    }

    #[inline]
    pub(super) fn pick_held(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        places: &[u32],
        admits: impl Fn(RoutingState) -> bool,
    ) -> Option<usize> {
        let picker = self.picker_of(profile)?;
        let workers = &members.workers;
        let rows = rows_of(members)?;
        let listed = places.iter().filter_map(|&at| {
            let place = at as usize;
            Some((workers.get(place)?, at, rows.get(place)?))
        });
        among_listed(picker, listed, RoundRobin::name_of, admits)
    }

    #[inline]
    pub(super) fn pick_eligible(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        places: &[u32],
    ) -> Option<usize> {
        let Some(set) = set_at_rest(members, places) else {
            let eligible = |state: RoutingState| state.eligible();
            return self.pick_held(profile, members, places, eligible);
        };
        let picker = self.picker_of(profile)?;
        let turn = picker.pick_among(set, places.len());
        places.get(turn).map(|&place| place as usize)
    }

    #[inline]
    pub(super) fn pick_cut(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        places: &[u32],
        key: u64,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        let picker = self.picker_of(profile)?;
        if places.is_empty() {
            return None;
        }
        let turn = picker.pick_among(key, places.len());
        let place = *places.get(turn)? as usize;
        let worker = members.workers.get(place)?;
        if admits(worker.routing_state()) {
            return Some(place);
        }
        self.pick_held(profile, members, places, admits)
    }

    #[inline]
    pub(super) fn pick_cut_alone(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        places: &[u32],
        admits: impl Fn(RoutingState) -> bool,
    ) -> Option<usize> {
        let picker = self.picker_of(profile)?;
        let workers = &members.workers;
        let pool = PoolWord {
            rows: places.len(),
            word: &members.rotation.0,
        };
        let at = picker.pick_alone(&pool, &mut |at| {
            let place = places.get(at).map(|&place| place as usize);
            let worker = place.and_then(|place| workers.get(place));
            worker.is_some_and(|worker| admits(worker.routing_state()))
        })?;
        places.get(at).map(|&place| place as usize)
    }

    #[inline]
    pub(super) fn pick_assigned(
        self,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool,
    ) -> Option<usize> {
        let workers = &members.workers;
        let picker = self.document.spec.engine().random_assignment();
        let pool = PoolWord {
            rows: workers.len(),
            word: &members.rotation.0,
        };
        pick_alone_by(picker, &pool, workers, admits)
    }

    #[inline(never)]
    fn follow_ahead(
        self,
        model: &str,
        key: super::view::Identity<'_>,
        members: &PoolMembers,
    ) -> Option<(AlonePick, Followed)> {
        let document = self.document;
        debug_assert!(
            document.first_ask.follows_settled,
            "a document that follows a pin"
        );
        let spec = &document.spec;
        let (word, at, kept) = members.alone_for_key(spec, model);
        let (profile, AloneAsks::SessionKey) = word? else {
            return None;
        };
        if key.is_none() {
            return None;
        }
        let engine = spec.engine();
        debug_assert!(
            !engine.needs_for(model, Phase::Single).affinity,
            "a picker that leaves the placement to a rule runs no scorer"
        );
        let at = at.or_else(|| engine.binding_position(model, Phase::Single))?;
        let named = if kept == ModelFingerprint::NONE {
            ModelFingerprint::of(model)
        } else {
            kept
        };
        let key = session_of_key(key.hash, named.get(), Phase::Single);
        let fit = |pin: WorkerId| {
            let place = members.records(spec, &self.clock).place_of(pin)?;
            let worker = members.workers().get(place as usize)?;
            worker.routing_state().eligible().then_some(place)
        };
        let now_micros = || self.clock.micros(clock_now());
        let (place, worker, at_micros) = engine.follow_settled(at, key, now_micros, fit)?;
        let pick = AlonePick {
            place,
            profile: profile.0,
            generation: spec.generation(),
        };
        let sent = Followed {
            key,
            worker,
            at_micros,
        };
        Some((pick, sent))
    }
}

#[cold]
#[inline(never)]
fn hand_turn_back(engine: &Engine, profile: AloneProfile, pool: &PoolWord<'_>) {
    if pool.rows != 0 && engine.draws_turn(profile) {
        pool.word.fetch_sub(1, Ordering::Relaxed);
    }
}

impl InProcess {
    /// The position in `workers` of one that `admits` passes, chosen by the picker of `profile`
    /// (which must come from `document`), or `None` if nobody passes.
    #[must_use]
    pub fn pick_among(
        &self,
        document: &SpecHandle,
        profile: AloneProfile,
        workers: &[Arc<dyn Worker>],
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        among(self.under(&document.0).picker_of(profile)?, workers, admits)
    }
}

impl<'d> Loaded<'_, 'd> {
    #[inline]
    fn picker_of(self, profile: AloneProfile) -> Option<&'d dyn Picker> {
        self.document.spec.engine().alone_picker(profile)
    }

    /// Show the widest budget when none was supplied because stages read it as remaining time.
    #[inline(always)]
    fn made<'w>(&'w self, maker: &'w impl RequestMaker, cut: bool, first: bool) -> Request<'w> {
        let mut request = maker.make(&self.document.spec);
        request.facts.budget_micros = budget::shown(request.facts.budget_micros);
        if !cut && self.document.cuts_bands {
            self.cut_made(&mut request, first);
        }
        request
    }
}

impl InProcess {
    #[inline(always)]
    fn caught<R>(
        &self,
        decide: impl FnOnce() -> Result<R, DecisionRefused>,
    ) -> Result<R, DecisionRefused> {
        match catch_unwind(AssertUnwindSafe(decide)) {
            Ok(decided) => decided,
            Err(payload) => {
                release(payload);
                self.held.decisions.fetch_add(1, Ordering::Relaxed);
                Err(DecisionRefused::Faulted)
            }
        }
    }

    /// Set `asking` only during a host rule call. As in [`Made::asks`], its panic must reach the
    /// caller with its payload and count no engine fault. Other panics follow [`Self::caught`].
    #[inline(always)]
    fn caught_asking<R>(
        &self,
        asking: &Cell<bool>,
        decide: impl FnOnce() -> Result<R, DecisionRefused>,
    ) -> Result<R, DecisionRefused> {
        match catch_unwind(AssertUnwindSafe(decide)) {
            Ok(decided) => decided,
            Err(payload) if asking.get() => resume_unwind(payload),
            Err(payload) => {
                release(payload);
                self.held.decisions.fetch_add(1, Ordering::Relaxed);
                Err(DecisionRefused::Faulted)
            }
        }
    }

    /// Like [`Decides::decide_under`] with a clock read once to date a decision.
    pub fn decide_at(
        &self,
        #[cfg(not(test))] maker: &impl LendsLists,
        #[cfg(test)] maker: &dyn LendsLists,
        clock: impl FnOnce() -> Instant,
    ) -> Result<Decided, DecisionRefused> {
        #[cfg(test)]
        let maker = &Handed(maker);
        let mut whole = None;
        let document = self.in_force();
        let alone =
            self.under(&document)
                .decide_into(maker, None, || maker.plain(), clock, &mut whole);
        drop(document);
        match alone? {
            Some(pick) => Ok(Decided::Alone(pick)),
            None => {
                let Some((outcome, _)) = &whole else {
                    return Err(DecisionRefused::Faulted);
                };
                if let super::decision::Decision::Shed(shed) = &outcome.decision {
                    self.count_shed(shed.reason, shed.emptied_by);
                }
                match whole {
                    Some((decided, later)) => Ok(Decided::Whole(decided, later)),
                    None => Err(DecisionRefused::Faulted),
                }
            }
        }
    }
}

const fn ends_direct_lease(h: &HeldDecision<'_>, said: Said) -> bool {
    match (h.lease.side, said) {
        (Side::Single, Said::Completed(_) | Said::Released(..)) => true,
        (Side::Prefill, Said::Completed(o)) => matches!(o.side, Side::Decode) || h.decode.chosen,
        (Side::Prefill, Said::Released(None | Some(Side::Decode), _)) => true,
        (Side::Prefill, Said::Released(Some(Side::Prefill), _)) => h.decode.chosen,
        _ => false,
    }
}

const fn credit_target_id(h: &HeldDecision<'_>, o: &Outcome) -> Option<WorkerId> {
    match (h.lease.side, o.side, h.target.pair) {
        (Side::Single, Side::Single | Side::Decode, _) => Some(h.target.id),
        (Side::Prefill, Side::Decode, Some(p)) => Some(p.decode_id),
        _ => None,
    }
}

impl Loaded<'_, '_> {
    #[inline]
    fn remember_single(self, members: &PoolMembers, decided: &DecideOutcome) {
        if !self.document.counts_ended {
            return;
        }
        let Some(leased) = decided.lease else {
            return;
        };
        let Some(pick) = decided.decision.pick() else {
            return;
        };
        let workers = members.workers();
        let epoch = self.members.epoch();
        for target in pick.targets.as_slice() {
            let pos = target.position as usize;
            if !members.remembered.contains(epoch, pos) {
                self.remember_target(Some(members), workers, epoch, pos, target.id);
            }
        }
        self.remember_lease_workers(leased, workers, pick.targets.as_slice(), false);
    }

    #[inline]
    pub(super) fn remember_decode(self, lent: LentList<'_>, decided: &DecideOutcome) {
        if !self.document.counts_ended {
            return;
        }
        let Some(leased) = decided.lease else {
            return;
        };
        let Some(pick) = decided.decision.pick() else {
            return;
        };
        let cached = lent.cell.first_under(self.document.applied);
        let epoch = self.members.epoch();
        for target in pick.targets.as_slice() {
            let Some(pair) = target.pair else {
                continue;
            };
            let pos = pair.decode_position as usize;
            if cached.is_none_or(|m| !m.remembered.contains(epoch, pos)) {
                self.remember_target(cached, lent.workers, epoch, pos, pair.decode_id);
            }
        }
        self.remember_lease_workers(leased, lent.workers, pick.targets.as_slice(), true);
    }

    fn remember_lease_workers(
        self,
        leased: Leased,
        workers: &[Arc<dyn Worker>],
        targets: &[Target],
        decode: bool,
    ) {
        let mut kept = membership::LeaseWorkers::default();
        for target in targets {
            let (id, pos) = if decode {
                let Some(pair) = target.pair else {
                    continue;
                };
                (pair.decode_id, pair.decode_position as usize)
            } else {
                (target.id, target.position as usize)
            };
            kept.push(id, workers.get(pos).map(Arc::downgrade));
        }
        if kept.is_empty() {
            return;
        }
        let due = leased.due.max(clock_now() + DISPATCH_TTL);
        self.members.remember_lease(leased.lease.id, due, kept);
    }

    #[cold]
    #[inline(never)]
    fn remember_target(
        self,
        cached: Option<&PoolMembers>,
        workers: &[Arc<dyn Worker>],
        epoch: u64,
        pos: usize,
        id: WorkerId,
    ) {
        self.word_caught(|| {
            if let Some(worker) = workers.get(pos) {
                let marked = self.members.remember(id, worker, epoch);
                if let Some(members) = cached {
                    members.remembered.mark(marked, pos, workers.len());
                }
            }
        });
    }
}

impl Loaded<'_, '_> {
    fn decide_into(
        self,
        maker: &impl LendsLists,
        late: Option<&Made<'_, '_>>,
        plain: impl FnOnce() -> Option<Plain>,
        clock: impl FnOnce() -> Instant,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Result<Option<AlonePick>, DecisionRefused> {
        #[cfg(test)]
        let (mut plain, mut clock) = (Some(plain), Some(clock));
        #[cfg(test)]
        let plain: &mut dyn FnMut() -> Option<Plain> = &mut || plain.take().and_then(|asks| asks());
        #[cfg(test)]
        let clock: &mut dyn FnMut() -> Instant =
            &mut || clock.take().map_or_else(clock_now, |reads| reads());
        self.caught(|| self.placed_or(maker, late, plain, clock, whole))
    }
}

impl Loaded<'_, '_> {
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread calls it")
    )]
    pub(crate) fn decide_without_lease(
        self,
        maker: &impl LendsLists,
        now: Instant,
    ) -> Result<(super::decision::Decision, Option<Shadowed>), DecisionRefused> {
        self.decide_without_lease_beside(maker, None, now, None)
    }

    #[cfg(feature = "controller")]
    #[inline(never)]
    pub(crate) fn decide_without_lease_asked(
        self,
        maker: &impl LendsLists,
        asker: &Asker,
        now: Instant,
    ) -> Result<(super::decision::Decision, Option<Shadowed>), DecisionRefused> {
        self.decide_without_lease_beside(maker, Some(asker), now, None)
    }

    #[cfg_attr(not(test), inline(always))]
    pub(crate) fn decide_without_lease_beside(
        self,
        #[cfg(not(test))] maker: &impl LendsLists,
        #[cfg(test)] maker: &dyn LendsLists,
        asker: Option<&Asker>,
        now: Instant,
        sides: Option<&mut [Option<Shadowed>; 2]>,
    ) -> Result<(super::decision::Decision, Option<Shadowed>), DecisionRefused> {
        #[cfg(test)]
        let maker = &Handed(maker);
        let own = self;
        self.caught(|| {
            let mut request = own.made(maker, true, false);
            own.cut_asked(&mut request, asker);
            let mut said = None;
            let decision = match (request.facts.phase, maker.workers()) {
                (phase, WorkerLists::Single(lent))
                    if own.stands_alone(request.facts.model, phase) =>
                {
                    let members = own.members_of(lent);
                    let decided = own.decide_made(
                        maker,
                        None,
                        asker,
                        &mut request,
                        members,
                        now,
                        &mut said,
                        None,
                    );
                    Ok(decided)
                }
                (
                    Phase::Prefill,
                    workers @ (WorkerLists::Pair(lists)
                    | WorkerLists::Encode(EncodeLists { pair: lists, .. })),
                ) => {
                    let read = own.loads_read(maker);
                    let loads = read.snapshot();
                    // When enabled, admission must run first because the pair decision here has no
                    // judge.
                    let admits = matches!(
                        own.document.pair_beside,
                        PairBeside::Judges | PairBeside::Holds
                    );
                    let pairs = matches!(workers, WorkerLists::Pair(_));
                    let (pair_sides, word) = match admits
                        .then(|| admitted::pair_sides(own, &lists, request.constraints.wire_modes))
                        .flatten()
                    {
                        Some(s) => {
                            match admitted::charge_unleased(own, &request.facts, pairs, asker, now)
                            {
                                Ok(word) => (Some(s), word),
                                Err(answer) => return Ok((answer, None)),
                            }
                        }
                        None => (None, None),
                    };
                    if let Some(limits) = pair_sides.filter(|_| own.document.sizes).and_then(|s| {
                        let enc = own.pair_encoders(&workers);
                        hold::pair_inside(own, &request.facts, (&s[..], enc), None, loads, now)
                    }) {
                        let at = (pairs, asker, word);
                        let by = (own, limits, hold::PAIR, now);
                        let d = hold::sized_unleased(by, &mut request, at, |o, r, f| {
                            let l: super::records::with_shadow::Lends<'_> =
                                &|s| maker.shadow_ring(&o.document.spec, s);
                            let room = sides.filter(|_| o.document.any_shadow).map(|s| (s, l));
                            let (mut d, no) = (pair::undecided(), overlap::no_list);
                            let (send, held) = (|t: &_| maker.sends_to(t), (None, None));
                            let tok = overlap::MakerKeys(maker);
                            let cnt = || maker.session_counted_under();
                            let (none, step) = (made::AskFlags::NONE, pair::StepBy(f));
                            pair::decide_with(
                                o, &lists, r, held, loads, now, tok, no, send, cnt, room, false,
                                none, step, &mut d,
                            );
                            d
                        });
                        return Ok((d, None));
                    }
                    let unfiled = if admits {
                        let facts = &request.facts;
                        let lent = (&lists, pair_sides, own.pair_encoders(&workers), pairs);
                        match own.pair_asked_first(facts, lent, asker, word, loads, now) {
                            Ok(unfiled) => unfiled,
                            Err(answer) => return Ok((answer, None)),
                        }
                    } else {
                        None
                    };
                    let own = unfiled.as_ref().map_or(own, |unfiled| unfiled.loaded(own));
                    let sends_to = |target: &_| maker.sends_to(target);
                    let counted = || maker.session_counted_under();
                    let spec = &own.document.spec;
                    let lends: super::records::with_shadow::Lends<'_> =
                        &|shadow| maker.shadow_ring(spec, shadow);
                    let room = sides
                        .filter(|_| own.document.any_shadow)
                        .map(|said| (said, lends));
                    let mut decision = pair::decide(
                        own,
                        &lists,
                        &mut request,
                        None,
                        loads,
                        now,
                        overlap::MakerKeys(maker),
                        sends_to,
                        counted,
                        room,
                    );
                    if let Some(unfiled) = unfiled {
                        unfiled.keep(own, &mut decision);
                    }
                    Ok(decision)
                }
                (Phase::Single | Phase::Prefill, _) => Ok(single::over_none(own, &request)),
                (phase, WorkerLists::None) if own.stands_alone(request.facts.model, phase) => {
                    Ok(single::over_none(own, &request))
                }
                (Phase::Decode | Phase::Encode, _) => Err(DecisionRefused::PairSide),
            };
            decision.map(|decision| (decision, said.and_then(Beside::shadow)))
        })
    }

    fn pair_encoders<'m>(self, lists: &WorkerLists<'m>) -> Option<LentList<'m>> {
        let (WorkerLists::Encode(e), true) = (lists, self.document.load_limits_encoders) else {
            return None;
        };
        Some(e.encoders)
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::result_large_err,
        reason = "matched where it is returned: the answer is the pair's decision, and a boxed one would allocate at each pair that is answered here"
    )]
    fn pair_asked_first<'m>(
        self,
        facts: &super::view::RequestFacts<'_>,
        (lists, sides, encoders, pairs): (
            &pair::PairLists<'m>,
            Option<[&'m PoolMembers; 2]>,
            Option<LentList<'m>>,
            bool,
        ),
        asker: Option<&Asker>,
        word: Option<Charged>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
    ) -> Result<Option<hold::Unfiled<'m>>, super::decision::Decision> {
        if let Some(sides) = sides {
            let road = ((&sides[..], encoders), hold::PAIR);
            let _ = admitted::unleased(self, facts, road, (None, true), asker, loads, now);
        }
        let holds = pairs && self.document.pair_beside == PairBeside::Holds;
        let booking = match asker.filter(|_| holds && self.document.holds_band(facts.priority)) {
            Some(asker) => {
                let sides = sides.unwrap_or_else(|| {
                    [
                        self.members_of(lists.prefill),
                        self.members_of(lists.decode),
                    ]
                });
                match hold::pair(self, facts, sides, None, Some(asker), loads, now) {
                    hold::Step::Go => None,
                    hold::Step::Answer(decision) => return Err(decision),
                    hold::Step::Booked(booking) => Some(booking),
                }
            }
            None => None,
        };
        Ok(hold::Unfiled::of(booking, word))
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread calls it")
    )]
    pub(crate) fn decide_decode_without_lease(
        self,
        maker: &impl LendsLists,
        held: &Target,
        claimed: (super::view::Session, WorkerId),
        issued_micros: u64,
        now: Instant,
    ) -> Result<super::decision::Decision, DecisionRefused> {
        self.decide_decode_without_lease_beside(maker, held, claimed, issued_micros, now, None)
    }

    #[inline(never)]
    pub(crate) fn decide_decode_without_lease_beside(
        self,
        #[cfg(not(test))] maker: &impl LendsLists,
        #[cfg(test)] maker: &dyn LendsLists,
        held: &Target,
        claimed: (super::view::Session, WorkerId),
        issued_micros: u64,
        now: Instant,
        sides: Option<&mut [Option<Shadowed>; 2]>,
    ) -> Result<super::decision::Decision, DecisionRefused> {
        #[cfg(test)]
        let maker = &Handed(maker);
        let own = self;
        self.caught(|| {
            let mut request = own.made(maker, false, false);
            let decided = Ok(match maker.workers() {
                WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                    let read = own.loads_read(maker);
                    let loads = read.snapshot();
                    let sends_to = |target: &_| maker.sends_to(target);
                    let counted = || maker.session_counted_under();
                    let spec = &own.document.spec;
                    let lends: super::records::with_shadow::Lends<'_> =
                        &|shadow| maker.shadow_ring(spec, shadow);
                    let room = sides
                        .filter(|_| own.document.any_shadow)
                        .map(|said| (said, lends));
                    pair::decide(
                        own,
                        &lists,
                        &mut request,
                        Some(held),
                        loads,
                        now,
                        |page| maker.token_key(page),
                        sends_to,
                        counted,
                        room,
                    )
                }
                _ => single::over_none(own, &request),
            });
            if let Ok(decision) = &decided {
                let facts = &request.facts;
                let key = || pair::decode_session(facts);
                let at = facts.now_micros;
                pair::date_decode_claim(own, decision, key, at, || claimed, issued_micros);
            }
            decided
        })
    }
}

impl Loaded<'_, '_> {
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "a made request, its list, its maker and the request its call made, its asker, the instant, the shadow's word and what its caller lends"
    )]
    fn decide_made<'a, 'k>(
        self,
        maker: &impl RequestMaker,
        late: Option<&Made<'_, '_>>,
        asker: impl Into<Option<&'k Asker>>,
        request: &mut Request<'a>,
        members: &'a PoolMembers,
        now: Instant,
        said: &mut Option<Beside>,
        lent: Option<single::Lent<'_>>,
    ) -> super::decision::Decision {
        let read = self.loads_read(maker);
        let loads = read.snapshot();
        let spec = &self.document.spec;
        let (model, phase) = (request.facts.model, request.facts.phase);
        if self.document.asks_ahead && members.asks_ahead(spec, model, phase) {
            return signals::decide(self, request, members, maker, late, asker, loads, now, said);
        }
        let unstepped = single::Unstepped;
        self.decide_with_loads_lent(
            request, members, maker, late, loads, now, said, unstepped, lent,
        )
    }

    #[cold]
    #[inline(never)]
    #[must_use = "the word stands until this ends"]
    fn lend_made(self, at: usize, request: &Request<'_>) -> impl Drop {
        self.document.spec.engine().lend_binding(&request.facts, at)
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "a made request, its list, its maker and the request its call made, the loads, the instant, the shadow's word and the road's word of a step"
    )]
    fn decide_with_loads<S: single::Stepped>(
        self,
        request: &mut Request<'_>,
        members: &PoolMembers,
        maker: &(impl RequestMaker + ?Sized),
        late: Option<&Made<'_, '_>>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        said: &mut Option<Beside>,
        stepped: S,
    ) -> super::decision::Decision {
        self.decide_with_loads_lent(
            request, members, maker, late, loads, now, said, stepped, None,
        )
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "a made request, its list, its maker and the request its call made, the loads, the instant, the shadow's word, the road's word of a step and what its caller lends"
    )]
    fn decide_with_loads_lent<S: single::Stepped>(
        self,
        request: &mut Request<'_>,
        members: &PoolMembers,
        maker: &(impl RequestMaker + ?Sized),
        late: Option<&Made<'_, '_>>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        said: &mut Option<Beside>,
        stepped: S,
        lent: Option<single::Lent<'_>>,
    ) -> super::decision::Decision {
        if self.document.any_second {
            let (model, phase) = (request.facts.model, request.facts.phase);
            match members.second(&self.document.spec, model, phase) {
                Second::Canary(canary, _) if canary.takes(&request.facts) => {
                    return match canary.ring_of_its_own().zip(late) {
                        None => by_canary::decide(
                            self, request, members, maker, late, loads, now, stepped,
                        ),
                        Some((profile, made)) => by_canary::decide_apart(
                            self, profile, made, request, members, maker, loads, now, stepped,
                        ),
                    };
                }
                Second::Shadow(Some(binding)) | Second::Canary(_, Some(binding)) => {
                    let (decision, shadow) = with_shadow::decide(
                        self, request, members, maker, late, loads, now, binding, stepped,
                    );
                    *said = shadow.map(Beside::Shadow);
                    return decision;
                }
                Second::Shadow(None) | Second::Canary(_, None) => {}
            }
        }
        single::decide_lent(
            self,
            request,
            members,
            maker,
            late,
            loads,
            now,
            stepped.whole(single::WithoutShadow),
            lent,
        )
    }

    #[inline(never)]
    fn decide_bare(
        self,
        made: &Made<'_, '_>,
        plain: Plain,
        members: &PoolMembers,
        clock: impl FnOnce() -> Instant,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) {
        self.decide_bare_at(made, plain, members, fresh_seed(), clock(), whole);
    }

    #[inline]
    fn decide_bare_at(
        self,
        made: &Made<'_, '_>,
        plain: Plain,
        members: &PoolMembers,
        seed: u64,
        now: Instant,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) {
        let mut request = made.bare(plain, seed);
        request.facts.budget_micros = budget::shown(request.facts.budget_micros);
        let engine = self.document.spec.engine();
        debug_assert!(
            !engine
                .needs_for(request.facts.model, plain.phase)
                .signal_cells,
            "a profile that keeps a signal's column reads more than load reports"
        );
        debug_assert!(
            engine
                .shadow_for(request.facts.model, plain.phase)
                .is_none(),
            "a shadow decides behind a request made"
        );
        debug_assert!(
            engine.labels_of(&request.facts, plain.phase) == 0,
            "a labelled binding's request is held to its workers as a request made"
        );
        let read = self.loads_read(made);
        let (loads, late) = (read.snapshot(), Some(made));
        let unmade = single::Unmade;
        let decision = single::decide(self, &mut request, members, made, late, loads, now, unmade);
        single::issued_bare(self, decision, &request, made, now, whole);
        sample::whole(self, made, &request, now, whole.as_ref(), None);
    }

    pub(super) fn place_drawn(
        self,
        members: &PoolMembers,
        profile: AloneProfile,
        facts: &mut super::view::RequestFacts<'_>,
        now: Instant,
    ) -> Result<(Target, LiftedVeto), unplaced::Unplaced> {
        let spec = &self.document.spec;
        let engine = spec.engine();
        let records = members.records(spec, &self.clock);
        let (workers, rows) = (members.workers(), records.len());
        let kept = self.loads.newest_if(self.document.reads_loads);
        #[cfg(feature = "controller")]
        let list_revision = self.list_revision;
        #[cfg(not(feature = "controller"))]
        let list_revision = None;
        let loads = kept
            .as_ref()
            .and_then(|g| g.as_deref())
            .and_then(|k| k.snapshot_for(spec.generation(), list_revision));
        let live = super::records::Live::of_front(engine, &self.clock, now, loads, None)
            .turning(&members.rotation.0);
        facts.now_micros = live.now_micros();
        let drawn = rows >= 2 && !records.has_ranks() && records.stands();
        if drawn {
            let target =
                super::records::pick_drawn(engine, records, profile, workers, &live, facts);
            if let Some(target) = target {
                return Ok((target, LiftedVeto::None));
            }
        }
        self.first_decided(records, workers, live, facts)
    }

    /// On `None`, the caller must apply the rule to the list and decide among workers it accepts.
    pub(super) fn place_drawn_ruled(
        self,
        members: &PoolMembers,
        profile: AloneProfile,
        facts: &mut super::view::RequestFacts<'_>,
        now: Instant,
        takes: &impl Fn(&dyn Worker) -> bool,
    ) -> Option<Target> {
        let spec = &self.document.spec;
        let engine = spec.engine();
        let records = members.records(spec, &self.clock);
        if records.len() < super::framework::DRAW_FROM || records.has_ranks() {
            return None;
        }
        let kept = self.loads.newest_if(self.document.reads_loads);
        #[cfg(feature = "controller")]
        let list_revision = self.list_revision;
        #[cfg(not(feature = "controller"))]
        let list_revision = None;
        let loads = kept
            .as_ref()
            .and_then(|g| g.as_deref())
            .and_then(|k| k.snapshot_for(spec.generation(), list_revision));
        let live = super::records::Live::of_front(engine, &self.clock, now, loads, None)
            .turning(&members.rotation.0);
        facts.now_micros = live.now_micros();
        let workers = members.workers();
        super::records::pick_drawn_ruled(engine, records, profile, workers, &live, facts, takes)
    }

    #[inline(never)]
    fn first_decided(
        self,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: super::records::Live<'_>,
        facts: &mut super::view::RequestFacts<'_>,
    ) -> Result<(Target, LiftedVeto), unplaced::Unplaced> {
        let document = self.document;
        let live = live
            .unread(!document.reads_best_rows())
            .first_alone(document.fronts_first_asks);
        let cx = super::view::Constraints::default();
        let engine = document.spec.engine();
        let decision = super::records::decide(engine, records, workers, &live, facts, &cx);
        let pick = place::picked_local(self, &decision)?;
        let target = pick.targets.first().ok_or(unplaced::Unplaced::NoWorkers)?;
        Ok((*target, pick.trace.lifted))
    }

    #[cfg_attr(not(test), inline(always))]
    fn placed_or(
        self,
        maker: &impl LendsLists,
        late: Option<&Made<'_, '_>>,
        plain: impl FnOnce() -> Option<Plain>,
        clock: impl FnOnce() -> Instant,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Result<Option<AlonePick>, DecisionRefused> {
        let mut picked = None;
        let mut asked = None;
        let mut lent_at = None;
        let single = move || match late {
            Some(made) => match made.lists() {
                &WorkerLists::Single(lent) => Some(lent),
                _ => None,
            },
            None => match maker.workers() {
                WorkerLists::Single(lent) => Some(lent),
                _ => None,
            },
        };
        let cuts = late.is_none() && self.document.cuts_bands;
        let found = match (plain().filter(|_| !cuts), single()) {
            (Some(plain), Some(lent)) if plain.phase == Phase::Single => {
                let members = self.members_of(lent);
                asked = Some((lent.cell, members));
                match single::alone(self, maker, plain, members) {
                    single::Ahead::Place(pick) => Some((pick, members, plain)),
                    single::Ahead::Bare => {
                        if let Some(made) = late {
                            self.decide_bare(made, plain, members, clock, whole);
                            return Ok(None);
                        }
                        None
                    }
                    single::Ahead::Charged => {
                        if let Some(made) = late.filter(|_| self.document.first_ask.picks_charged) {
                            let charged = place::charged_made(self, made, members, whole);
                            if let Some(answer) = charged {
                                return Ok(answer);
                            }
                        }
                        match late.filter(|_| self.document.first_ask.notes_charged) {
                            Some(made) => match place::charged_made(self, made, members, whole) {
                                Some(Some(pick)) => Some((pick, members, plain)),
                                Some(None) => return Ok(None),
                                None => None,
                            },
                            None => None,
                        }
                    }
                    single::Ahead::Made if late.is_some() && self.document.picks_labelled => {
                        let model = maker.model();
                        let pick = single::labelled(self, model, plain, members);
                        if let Some(pick) = pick {
                            return Ok(Some(pick));
                        }
                        if let Some(made) =
                            late.filter(|_| self.document.first_ask.charges_labelled)
                        {
                            let charged = place::labelled_made(self, made, plain, members, whole);
                            if let Some(answer) = charged {
                                return Ok(answer);
                            }
                        }
                        if let Some(made) = late.filter(|_| self.document.matches_requests) {
                            let (pick, matched) =
                                single::alone_by_request(self, made, plain, members);
                            lent_at = matched;
                            if let Some(pick) = pick {
                                return Ok(Some(pick));
                            }
                        }
                        None
                    }
                    single::Ahead::Made if self.document.matches_requests => {
                        late.and_then(|made| {
                            let (pick, matched) =
                                single::alone_by_request(self, made, plain, members);
                            lent_at = matched;
                            pick.map(|pick| (pick, members, plain))
                        })
                    }
                    single::Ahead::Made => None,
                }
            }
            (None, Some(lent)) => {
                lent_at = late.and_then(Made::lent);
                match late.and_then(Made::held) {
                    Some((plain, places)) if plain.phase == Phase::Single => {
                        let members = self.members_of(lent);
                        asked = Some((lent.cell, members));
                        let model = maker.model();
                        let pick = single::alone_among(self, model, plain, members, places);
                        pick.map(|pick| (pick, members, plain))
                    }
                    _ if self.document.picks_retries => {
                        match late.and_then(|made| Some((made, made.retried()?))) {
                            Some((made, (plain, retried))) if plain.phase == Phase::Single => {
                                let members = self.members_of(lent);
                                asked = Some((lent.cell, members));
                                let pick = members.pick_retry(
                                    &self.document.spec,
                                    &self.clock,
                                    maker.model(),
                                    plain,
                                    retried,
                                    |rule, worker| made.asked_at_a_pick(rule, worker),
                                );
                                if pick.is_none() && made.panicked.get().is_some() {
                                    return Ok(None);
                                }
                                pick.map(|pick| (pick, members, plain))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some((pick, members, plain)) = found {
            let document = self.document;
            if !document.leases_or_samples {
                return Ok(Some(pick));
            }
            if !document.hears_leases() {
                sample::place(self, maker, pick, members, clock, lent_at);
                return Ok(Some(pick));
            }
            if !document.hears_leases_of(SessionVerdict::None) {
                if document.samples {
                    sample::place(self, maker, pick, members, clock, lent_at);
                }
                return Ok(Some(pick));
            }
            if document.first_ask.owes_sends_unadmitted && late.is_some() {
                return Ok(Some(pick));
            }
            picked = Some((pick, members, plain));
        }
        let now = clock();
        if let Some((pick, members, plain)) = picked {
            let text = (maker.prompt_chars(), maker.prompt_bytes());
            if single::noted(self, pick, members, plain, text, now, whole) {
                if let Some(made) = late {
                    made.pick_read(pick.place);
                } else if let Some((decided, _)) = whole.as_ref() {
                    self.remember_single(members, decided);
                }
                sample::noted(self, maker, now, whole.as_ref(), lent_at);
                return Ok(None);
            }
            if let Some(made) = late {
                place::unnoted(self, made, members);
            }
        }
        let mut request = self.made(maker, late.is_some(), true);
        let later = request.constraints.decode_later;
        if let Some(lent) = single() {
            if self.stands_alone(request.facts.model, request.facts.phase) {
                // The maker may have selected a different list during construction.
                let members = match asked {
                    Some((cell, members)) if ptr::eq(cell, lent.cell) => members,
                    _ => self.members_of(lent),
                };
                let mut said = None;
                let lending = lent_at.map(|at| self.lend_made(at, &request));
                let mut in_room = false;
                let decision = self.decide_made(
                    maker,
                    late,
                    NoAsker,
                    &mut request,
                    members,
                    now,
                    &mut said,
                    Some(single::Lent {
                        room: &mut *whole,
                        kept: &mut in_room,
                    }),
                );
                drop(lending);
                if let Some(said) = said {
                    debug_assert!(
                        !in_room,
                        "a road that leaves a word beside its decision is lent no room"
                    );
                    let decided = with_shadow::issued(self, decision, &request, now, said);
                    if late.is_none() {
                        self.remember_single(members, &decided);
                    }
                    *whole = Some((decided, later));
                    sample::whole(self, maker, &request, now, whole.as_ref(), Some(said));
                    return Ok(None);
                }
                let kept = if in_room {
                    single::kept_by_walk(later, whole)
                } else {
                    single::kept_in(decision, later, whole)
                };
                single::issued_where_kept(self, &request, now, late, kept);
                if late.is_none() {
                    self.remember_single(members, &kept.0);
                }
                sample::whole(self, maker, &request, now, whole.as_ref(), None);
                return Ok(None);
            }
        }
        let own;
        let lists = match late {
            Some(made) => made.lists(),
            None => {
                own = maker.workers();
                &own
            }
        };
        let encoders = self.pair_encoders(lists);
        let decided = match (request.facts.phase, lists) {
            (
                Phase::Prefill,
                WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }),
            ) => {
                let read = self.loads_read(maker);
                let loads = read.snapshot();
                let sends_to = |target: &_| maker.sends_to(target);
                let counted = || maker.session_counted_under();
                let spec = &self.document.spec;
                let lends = |shadow| maker.shadow_ring(spec, shadow);
                let unread = late.is_some() && !self.document.reads_best_rows();
                let answer = &mut whole.insert((pair::unanswered(), later)).0;
                pair::decided(
                    self,
                    lists,
                    encoders,
                    &mut request,
                    loads,
                    now,
                    overlap::MakerKeys(maker),
                    move || late?.hashed_whole(spec),
                    sends_to,
                    counted,
                    &lends,
                    unread,
                    late,
                    answer,
                );
                if let Some(made) = late {
                    made.note_shed_over(&answer.decision, pair::shed_over);
                } else {
                    self.remember_decode(lists.decode, answer);
                }
                sample::whole(self, maker, &request, now, whole.as_ref(), None);
                return Ok(None);
            }
            (Phase::Single | Phase::Prefill, _) => single::over_none(self, &request),
            (phase, WorkerLists::None) if self.stands_alone(request.facts.model, phase) => {
                single::over_none(self, &request)
            }
            (Phase::Decode | Phase::Encode, _) => return Err(DecisionRefused::PairSide),
        };
        let decided = single::issued(self, decided, &request, now);
        *whole = Some((decided, later));
        sample::whole(self, maker, &request, now, whole.as_ref(), None);
        Ok(None)
    }

    fn decide_pin_into(
        self,
        made: &Made<'_, '_>,
        list: LentList<'_>,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Result<Option<Instant>, DecisionRefused> {
        self.caught(|| Ok(self.placed_pin(made, list, whole)))
    }

    #[inline(never)]
    fn placed_pin(
        self,
        made: &Made<'_, '_>,
        list: LentList<'_>,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Option<Instant> {
        let members = self.members_of(list);
        let spec = &self.document.spec;
        let (model, phase) = (made.request.model, made.request.phase());
        // Admissions mutate rate/load state before `follow_pin`; keep `hold_ahead` first there.
        if (self.document.admits && members.admits_ahead(spec, model, phase))
            || !self.stands_alone(model, phase)
        {
            return None;
        }
        if !made.states_pin_key(spec) {
            return None;
        }
        let held;
        let mut request = self.made(made, true, true);
        debug_assert!(!request.facts.session_key.is_none());
        let mut lending = None;
        if self.document.holds_labels && members.asks_ahead(spec, model, phase) {
            let (mask, at) = spec.engine().labels_lent(&request.facts);
            if mask != 0 {
                return None;
            }
            lending = at.map(|at| self.lend_made(at, &request));
        }
        let rows = if self.document.any_second {
            match members.second(spec, model, phase) {
                Second::Canary(canary, _) if canary.takes(&request.facts) => return None,
                Second::Shadow(Some(b)) | Second::Canary(_, Some(b))
                    if b.0 == Engine::BY_REQUEST.0 =>
                {
                    spec.engine().reads_holders_itself(&request.facts)
                }
                Second::Shadow(Some(_)) | Second::Canary(_, Some(_)) => return None,
                Second::Shadow(None) | Second::Canary(_, None) => 1,
            }
        } else {
            1
        };
        let read = self.loads_read(made);
        let loads = read.snapshot();
        let now = clock_now();
        held = (self.document.signals && members.reads_signal(spec, model, phase))
            .then(|| {
                let live =
                    super::records::Live::of_front(spec.engine(), &self.clock, now, loads, None);
                members
                    .records(spec, &self.clock)
                    .cells(members.workers(), &live)
            })
            .flatten();
        request.facts.signal_cells = held.as_ref().and_then(super::records::HeldCells::cells);
        let decision = single::decide_pin(
            self,
            &mut request,
            members,
            made,
            Some(made),
            loads,
            now,
            rows,
        );
        request.facts.signal_cells = None;
        drop(lending);
        let decision = decision?;
        let kept = single::kept_in(decision, request.constraints.decode_later, whole);
        single::issued_where_kept(self, &request, now, Some(made), kept);
        sample::whole(self, made, &request, now, whole.as_ref(), None);
        Some(now)
    }
}

impl<M: LendsLists> Decides<M> for InProcess {
    fn decide_under(
        &self,
        _: GatewayId,
        maker: &M,
        now: Instant,
    ) -> Result<Decided, DecisionRefused> {
        self.decide_at(maker, move || now)
    }

    fn decide_decode_under(
        &self,
        _: GatewayId,
        maker: &M,
        held: &HeldDecision<'_>,
        now: Instant,
    ) -> Result<DecideOutcome, DecisionRefused> {
        let doc = self.in_force_for(held.lease.generation);
        self.decode_decided::<false>(&doc, maker, (held, None), now)
    }
}

impl InProcess {
    #[cfg_attr(not(test), inline(always))]
    fn decode_decided<const DEFER: bool>(
        &self,
        document: &InForce,
        #[cfg(not(test))] maker: &impl LendsLists,
        #[cfg(test)] maker: &dyn LendsLists,
        held: (&HeldDecision<'_>, Option<u64>),
        now: Instant,
    ) -> Result<DecideOutcome, DecisionRefused> {
        #[cfg(test)]
        let maker = &Handed(maker);
        let own = self.under(document);
        let answer = self.caught(|| {
            let mut request = own.made(maker, false, false);
            Ok(match maker.workers() {
                WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                    let read = own.loads_read(maker);
                    let loads = read.snapshot();
                    let sends_to = |target: &_| maker.sends_to(target);
                    let counted = || maker.session_counted_under();
                    let spec = &own.document.spec;
                    let lends = |shadow| maker.shadow_ring(spec, shadow);
                    let (first, key) = held;
                    let keyed;
                    let lent = match key {
                        Some(hash) => {
                            keyed = pair::counted_as(first, &request.facts, hash);
                            &keyed
                        }
                        None => first,
                    };
                    let answer = pair::decided_again::<DEFER>(
                        own,
                        &lists,
                        &mut request,
                        (first, lent),
                        loads,
                        now,
                        |page| maker.token_key(page),
                        overlap::no_list,
                        sends_to,
                        counted,
                        &lends,
                        false,
                    );
                    if !DEFER {
                        own.remember_decode(lists.decode, &answer);
                    }
                    answer
                }
                _ => single::issued(own, single::over_none(own, &request), &request, now),
            })
        })?;
        Ok(answer)
    }

    #[inline(always)]
    fn say_under(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        // Pair dispatch may carry decode issue, so pass every pair event to lease handling if any
        // lease event is heard.
        let kind = match said {
            Said::Dispatched(..) => EventKind::Dispatched,
            Said::Completed(_) => EventKind::Completed,
            Said::Released(..) => EventKind::Released,
        };
        if held.lease.generation != document.tells_own() {
            self.told_older(document, held, said);
        } else if match held.lease.side {
            Side::Single => document.takes(kind),
            _ => document.hears_leases(),
        } {
            self.told_in_line(document, held, said);
        }
        if matches!(held.lease.side, Side::Single | Side::Prefill)
            && !matches!(said, Said::Dispatched(..))
            && self.reads_in_flight.load(Ordering::Acquire)
        {
            self.in_flight_released_at(document, held.target.id, held.target.dp_rank);
        }
    }
}

impl DecisionEngine for InProcess {
    fn say(&self, _: GatewayId, held: &HeldDecision<'_>, said: Said, _: Instant) {
        if self.members.has_leased_workers() {
            if matches!(said, Said::Dispatched(..)) {
                self.members.mark_lease_dispatched(held.lease.id);
            } else if ends_direct_lease(held, said) {
                self.members.release_lease(held.lease.id);
            }
        }
        let document = self.in_force();
        self.say_under(&document, held, said);
    }

    fn say_completed(
        &self,
        gateway: GatewayId,
        held: &HeldDecision<'_>,
        outcome: Outcome,
        sent: Instant,
        now: Instant,
    ) {
        self.say_completed_on(None, gateway, held, outcome, (sent, now));
    }

    // Wake each order because time alone sends no load event. Offer room before removing listings
    // that still owe it.
    fn sweep(&self, now: Instant) {
        self.sessions.sweep_due(self.clock.micros(now));
        self.affinity.sweep();
        let _deferred = self.admitted_swept(now);
        self.tickets.sweep(&*self.in_force(), now);
        self.listings.swept();
        self.members.sweep_leases(now);
        #[cfg(feature = "follower")]
        self.asked_swept(now);
        #[cfg(feature = "controller")]
        self.say_tries(now);
    }

    fn with_spec<R>(&self, read: impl FnOnce(&AppliedSpec) -> R) -> R {
        read(&self.in_force().spec)
    }

    fn prompt_hashes(
        &self,
        model: &str,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        seeds: HashSeeds,
    ) -> PromptHashes {
        let in_force = self.in_force();
        let size = self.affinity.block_size_under(&in_force.spec, model);
        PromptHashes::under_document(&in_force.spec, size, tokens, text, seeds)
    }

    fn faults(&self) -> u64 {
        self.held.decisions.load(Ordering::Relaxed)
    }
}

#[inline(always)]
fn pick_alone_by(
    picker: &dyn Picker,
    pool: &PoolWord<'_>,
    workers: &[Arc<dyn Worker>],
    admits: impl Fn(RoutingState) -> bool,
) -> Option<usize> {
    picker.pick_alone(pool, &mut |at| {
        workers
            .get(at)
            .is_some_and(|worker| admits(worker.routing_state()))
    })
}

#[inline(always)]
fn pick_by<const AHEAD: bool>(
    picker: &dyn Picker,
    members: &PoolMembers,
    admits: impl Fn(RoutingState) -> bool + Copy,
    kept_nobody: impl FnOnce(&PoolWord<'_>),
) -> Option<usize> {
    let workers: &[Arc<dyn Worker>] = &members.workers;
    let pool = PoolWord {
        rows: workers.len(),
        word: &members.rotation.0,
    };
    let picked = pick_alone_by(picker, &pool, workers, admits);
    if picked.is_some() {
        return picked;
    }
    let picked = if picker.asks_every_worker() {
        None
    } else {
        among_recorded::<AHEAD>(picker, members, admits)
    };
    if picked.is_none() {
        kept_nobody(&pool);
    }
    picked
}

/// Rows must match list order, IDs and DP ranks so [`among_listed`] names the same set as a whole
/// decision.
#[inline(always)]
fn rows_of(members: &PoolMembers) -> Option<&[Candidate]> {
    let rows = members.records.get()?.fixed();
    debug_assert_eq!(rows.len(), members.workers.len(), "one row a worker");
    Some(rows)
}

#[inline]
fn resting(members: &PoolMembers) -> Option<&PoolRecords> {
    let records = members.records.get()?;
    if records.fixed().len() != members.workers.len() {
        return None;
    }
    records.stands().then_some(records)
}

const FOLDS_ITS_KEY: usize = 4;

#[inline]
fn set_at_rest(members: &PoolMembers, places: &[u32]) -> Option<u64> {
    if places.is_empty() {
        return None;
    }
    let records = resting(members)?;
    if places.len() > FOLDS_ITS_KEY {
        if let Some(kept) = records.key_at(places) {
            return Some(kept);
        }
    }
    let rows = records.fixed();
    places.iter().try_fold(RoundRobin::KEY_OF_NONE, |key, &at| {
        let row = rows.get(at as usize)?;
        Some(RoundRobin::key_with(key, RoundRobin::name_of(row)))
    })
}

/// Read the publication word before scanning so a concurrent change cannot make a miss look newer
/// than it is.
#[cold]
#[inline(never)]
fn among_recorded<const AHEAD: bool>(
    picker: &dyn Picker,
    members: &PoolMembers,
    admits: impl Fn(RoutingState) -> bool,
) -> Option<usize> {
    if !AHEAD {
        return among_rows(picker, members, rows_of(members)?, admits);
    }
    let records = members.records.get()?;
    let word = smg_worker::runtime::published_word();
    if records.lost_under(word) {
        return None;
    }
    let rows = records.fixed();
    debug_assert_eq!(rows.len(), members.workers.len(), "one row a worker");
    let picked = among_rows(picker, members, rows, admits);
    if picked.is_none() {
        records.lose(word);
    }
    picked
}

#[inline(always)]
fn among_rows(
    picker: &dyn Picker,
    members: &PoolMembers,
    rows: &[Candidate],
    admits: impl Fn(RoutingState) -> bool,
) -> Option<usize> {
    let listed = members.workers.iter().zip(rows).zip(0u32..);
    let listed = listed.map(|((worker, row), at)| (worker, at, row));
    among_listed(picker, listed, RoundRobin::name_of, admits)
}

#[inline(always)]
fn among(
    picker: &dyn Picker,
    workers: &[Arc<dyn Worker>],
    admits: impl Fn(RoutingState) -> bool,
) -> Option<usize> {
    let listed = workers.iter().zip(0u32..);
    let listed = listed.map(|(worker, at)| (worker, at, worker));
    let named = |worker: &Arc<dyn Worker>| Arc::as_ptr(worker).addr() as u64;
    among_listed(picker, listed, named, admits)
}

#[inline(always)]
fn among_listed<'w, N>(
    picker: &dyn Picker,
    listed: impl Iterator<Item = (&'w Arc<dyn Worker>, u32, N)>,
    named: impl Fn(N) -> u64,
    admits: impl Fn(RoutingState) -> bool,
) -> Option<usize> {
    PASSED.with(|passed| match passed.try_borrow_mut() {
        Ok(mut passed) => pass_listed(&mut passed, picker, listed, named, admits),
        // A reentrant pick needs separate scratch space.
        Err(_) => pass_listed(&mut Vec::new(), picker, listed, named, admits),
    })
}

#[inline(always)]
fn pass_listed<'w, N>(
    passed: &mut Vec<u32>,
    picker: &dyn Picker,
    listed: impl Iterator<Item = (&'w Arc<dyn Worker>, u32, N)>,
    named: impl Fn(N) -> u64,
    admits: impl Fn(RoutingState) -> bool,
) -> Option<usize> {
    passed.clear();
    let mut set = RoundRobin::KEY_OF_NONE;
    for (worker, at, name) in listed {
        if admits(worker.routing_state()) {
            passed.push(at);
            set = RoundRobin::key_with(set, named(name));
        }
    }
    if passed.is_empty() {
        return None;
    }
    let at = picker.pick_among(set, passed.len());
    passed.get(at).map(|&position| position as usize)
}

thread_local! {
    static PASSED: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

const fn finalized(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const fn mixed(count: u64) -> u64 {
    finalized(count.wrapping_mul(GOLDEN))
}

#[cfg(test)]
#[path = "../../tests/unit/engine/in_process/handed.rs"]
mod handed;

#[cfg(test)]
#[path = "../../tests/unit/engine/in_process/tests.rs"]
mod tests;
