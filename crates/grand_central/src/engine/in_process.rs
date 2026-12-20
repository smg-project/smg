//! Placement and whole decisions in the host process.
//!
//! The gateway's classic pass owns eligibility, retry exclusions and the outcome when nobody
//! passes.
//!
//! - Per membership, the registry publishes a shared list per model with an empty cell. The host
//!   lends both together. The cell retains a value per applied spec for the list's lifetime.
//! - Per model and phase, [`SpecHandle::place_for`] resolves the binding when the gateway builds
//!   the policy.
//! - Per request, [`InProcess::pick`] serves [`Place::Alone`]. Use [`InProcess::pick_among`] for a
//!   narrowed list with no retained state.
//!
//! For a whole decision, [`Decides`] takes lists from [`LendsLists::workers`]. When issued, the
//! lease stays with the request guard to completion. The guard lends back a [`HeldDecision`] for
//! later events. The engine files no lease here. A pair may ask for decode again after prefill.
//! For three lists and items, see [`InProcess::decide_encode_at`].
//!
//! [`InProcess::apply`] publishes the spec and its stages together. A decision loads one version
//! at entry and finishes under it.

mod admitted;
mod binding_labels;
mod budget;
mod by_canary;
mod call;
mod document;
pub(super) mod encode;
mod first_ask;
mod hold;
// The deciding thread keeps the charge for filing and fault accounting, and the `count-only`
// shortfall for the controller's reply.
pub(crate) use hold::Asker;
#[cfg(feature = "controller")]
pub(crate) use hold::{take_unfiled, take_would_refuse};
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
// The controller consents for the host and holds the offered request for lease filing on the
// deciding thread. Pair events share the test for an end with no byte sent.
#[cfg(feature = "controller")]
pub(crate) use put_out::{consenting, sent_no_byte, take_offered, Consenting};
pub(crate) use put_out::{GuardHold, InFlightDrop};
pub(super) mod refusal;
pub(super) mod request;
pub(super) mod request_hold;
mod sample;
mod series;
mod sheds;
mod signals;
mod single;
mod stands_alone;
pub(super) mod start;
mod task;
mod tenant_cut;
mod tickets;
mod told_loads;
pub(super) mod unplaced;
mod with_shadow;

use std::{
    cell::{Cell, RefCell},
    fmt,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering},
        Arc, OnceLock, Weak,
    },
    time::Instant,
};

use arc_swap::{ArcSwap, ArcSwapOption};
use parking_lot::Mutex;
use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot, runtime::RoutingState};

pub use self::document::SpecHandle;
#[cfg(test)]
use self::handed::Handed;
pub(crate) use self::loaded::Loaded;
// The controller and the placing call use the same count for a named worker.
#[cfg(feature = "controller")]
pub(crate) use self::place::target as named_worker;
use self::{
    document::{InForce, PairBeside},
    encode::EncodeLists,
    hold::NoAsker,
    lists::{HandedLists, LentList},
    made::Made,
    overlap::{Affinity, PoolAffinity},
    with_shadow::Beside,
};
use super::{
    decision::{LiftedVeto, Target},
    decision_engine::{
        AlonePick, DecideOutcome, Decided, Decides, DecisionEngine, DecisionRefused, HeldDecision,
        Plain, Request, RequestMaker,
    },
    explain::shadow::Shadowed,
    framework::{
        admission::{booked, Admitted, AheadState, FirstPass},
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
// `Lifecycle` is named only by doc links of this module.
#[cfg(doc)]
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
        lease::{EventKind, LeaseId, Membership, Said, Side},
        placement::Followed,
        rank_credit::RankSend,
    },
};

static APPLIED: AtomicU64 = AtomicU64::new(0);

/// All engines in this process share one sequence so applied numbers are unique.
fn next_applied() -> u64 {
    APPLIED.fetch_add(1, Ordering::Relaxed) + 1
}

/// Panic counts last for the engine's lifetime, even for panics under a superseded spec. Decision
/// faults include shadow panics. Events cover lease and membership calls to stages. Upkeep
/// includes registry follow and load notifications.
#[derive(Debug, Default)]
pub(crate) struct HeldFaults {
    decisions: AtomicU64,
    words: AtomicU64,
    upkeep: AtomicU64,
}

impl HeldFaults {
    /// In [`POLICY_FAULT_KINDS`] order.
    pub(crate) fn read(&self) -> [u64; 3] {
        [&self.decisions, &self.words, &self.upkeep].map(|count| count.load(Ordering::Relaxed))
    }
}

/// Gateway and controller publish the same family, one series per [`POLICY_FAULT_KINDS`] entry.
pub const POLICY_FAULTS_TOTAL: &str = "smg_policy_faults_total";

/// Shared help names the engine's catches. Each host defines which events and steps reach them.
pub const POLICY_FAULTS_HELP: &str = "Panics Grand Central held under its own catches, by kind: \
    decision (a decision that panicked, a shadow's beside a live decision among them), event (a \
    stage at a word Grand Central told it), upkeep (a step of Grand Central's upkeep)";

/// Must match the order of [`DecisionEngine::faults`], [`InProcess::unheard`] and
/// [`InProcess::upkeep_faults`] in the engine's counts.
pub const POLICY_FAULT_KINDS: [&str; 3] = ["decision", "event", "upkeep"];

/// Byte limit shared by `DecideRequest.named_profile` and [`InProcess::named_profile`]. The spec
/// itself sets no profile name limit.
pub(crate) const MAX_NAMED_PROFILE: usize = 256;

/// The digest of the document an engine has in force, kept current by the engine.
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

/// A document's generation beside its admissions, which the engine keeps no document alive by.
type KeptAdmitted = (u64, Weak<Admitted>);

/// Built once at gateway startup. The engine keeps stage state such as rotations and sent
/// prefixes. Worker lists stay with the host. Health, vetoes and live in-flight counts stay on
/// workers.
#[derive(Debug)]
pub struct InProcess {
    /// [`Self::in_force`] consults this cell when the thread has no matching version cached.
    document: Arc<ArcSwap<InForce>>,
    /// Usually published after the spec. See `number_first` in [`Self::apply`] for the lease
    /// exception.
    applied: AtomicU64,
    /// [`Self::apply`] enables `sent.in_flight` with Release before publishing the spec. Guard
    /// paths that test this flag need just one Acquire load to see it's disabled.
    reads_in_flight: AtomicBool,
    /// [`InForce::words`] packs host flags, preemption and (with `follower`) local tickets.
    /// Only [`Self::apply`] updates them, after the spec and its number.
    words: AtomicU8,
    /// Serializes membership notifications with [`Self::apply`] and the first `asks_a_controller`
    /// call so stages hear changes outside replacement. Decisions take no such lock.
    telling: Mutex<()>,
    /// The pool number seeds its starting turn.
    epochs: AtomicU64,
    /// Decision and load sample times share this origin.
    clock: DecisionClock,
    held: HeldFaults,
    /// Lifetime count of requests above their tenant's priority cap, once at the first decision.
    band_cuts: AtomicU64,
    /// Lifetime counts include the startup spec and refusals that left the current spec in force.
    spec_applies: series::SpecApplies,
    /// Set permanently under `telling` after notifying the current spec. A controller client hears
    /// no load reports, so [`Self::apply`] must notify each new spec before publication.
    asks: AtomicBool,
    /// The count and the single pass before it survive changes of document.
    hosts: AtomicU32,
    first: FirstPass,
    /// What [`Self::keep_admitted`] keeps, each value published whole: a word reads it with no
    /// lock. Unset until a document keeps a booking, and again behind an apply that finds none.
    admitted_under: ArcSwapOption<Vec<KeptAdmitted>>,
    /// Pairs reserve one ID each. Threads reserve 64 at a time for singles. The gateway bit
    /// [`LeaseId::OWN`] lasts until the counter advances by 2^63 (at least 2^57 runs of 64).
    leases: OwnWord,
    /// Each spec shares the same table so pins survive reloads. Host sharding applies regardless
    /// of the initial spec.
    sessions: Arc<SessionTable>,
    /// Host cache-event indexes when supplied, plus sent prefixes per model.
    affinity: Affinity,
    /// Host load channel when supplied and the latest snapshot kept by the engine task.
    loads: task::Loads,
    /// The host's worker registry, once it handed it
    /// ([`Self::set_registry`]): the engine's own task follows its events.
    members: membership::Handed,
    /// The host's worker lists, once it handed them ([`Self::set_lists`]):
    /// the engine's own task fills their cells ahead of their requests.
    lists: HandedLists,
    /// Tickets stay with the admission of the same name across reloads.
    tickets: Arc<tickets::Tickets>,
    /// Worker runtime observers share this wakeup. Weak references to `document` and `tickets`
    /// avoid a cycle.
    in_flight_wake: InFlightWakeFn,
    /// Requests listed for possible preemption by lease ID until placement ends.
    listings: put_out::Listings,
    /// The requests placed in the controller's stead, for the engine's life.
    #[cfg(feature = "follower")]
    placed_by_host: series::PlacedByHost,
    /// What the host's link keeper told last of its controller, for the engine's page.
    #[cfg(feature = "follower")]
    followed: Mutex<series::Followed>,
    /// The digest of the document in force, for a link that states it in each hello.
    #[cfg(feature = "follower")]
    digest: Arc<DigestInForce>,
    /// Lifetime counts by reason and name. Placed requests skip this table.
    sheds: Box<sheds::Sheds>,
}

/// Lend each list with its cell. The engine retrieves the value for its spec. The host resolves
/// targets by position in the same list, without an ID lookup.
/// A plain single may name its list during construction. Lend again after making it if one pick
/// didn't decide it. The engine reuses the pick's cell value if the cell matches.
/// Entries without items use only the pair from `Encode`, including for decode retries. They skip
/// the decode image check. [`InProcess::decide_encode_at`] therefore declines a request for later
/// decode restricted to image-capable workers by demand or a preference for references alongside
/// image or video.
///
/// `repr(u8)` gives the tag a byte of its own. Left to rustc, the tag could sit in the niche
/// of [`EncodeLists::prepared_input`], and every match on a single or pair list would decode it.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
#[repr(u8)]
pub enum WorkerLists<'a> {
    #[default]
    None,
    /// Also covers another phase standing alone.
    Single(LentList<'a>),
    /// Prefills and decodes with worker pair classes and the host's admission reads.
    Pair(pair::PairLists<'a>),
    /// The pair plus encoders and worker facts used alongside their records.
    Encode(EncodeLists<'a>),
}

/// A maker that supplies the host lists required by [`Decides`].
pub trait LendsLists: RequestMaker {
    /// Defaults to no lists, which the engine refuses. Resolve [`Target::position`] and
    /// [`Pair::decode_position`](super::decision::Pair::decode_position) in the lists lent here.
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::None
    }
}

/// A request its host stated ahead lends no list.
impl LendsLists for Request<'_> {}

/// Binding position and how its shadow reads the live decision's affinity rows.
type ShadowWord = (u32, ShadowRows);

/// [`Engine::alone_for`] supplies the profile and what to ask before deciding. A bare decision
/// skips request construction. See [`PoolMembers::alone`].
type AloneWord = (AloneProfile, AloneAsks);

const fn picks_alone(word: Option<AloneWord>) -> bool {
    matches!(word, Some((_, AloneAsks::Nothing)))
}

/// First single model, its word and binding position in spec order, then its fingerprint for
/// [`session_of_key`]. With request fields, the last slot can restrict matching to bindings that
/// model's singles can take.
type AloneKept = (
    Box<str>,
    Option<AloneWord>,
    Option<u32>,
    ModelFingerprint,
    Option<ModelTakers>,
    Option<SingleTakers>,
);

/// First model and phase queried, then [`PoolMembers::reads_signal`], [`PoolMembers::asks_ahead`]
/// and [`PoolMembers::admits_ahead`]. Use each list's phase. Encode reads admission from prefills.
type AheadKept = (Box<str>, Phase, (bool, bool, bool));

/// Profile, mask position and picker kind. The mask position must index the same cut in
/// [`PoolRecords::cut_at`].
type LabelledWord = (AloneProfile, u8, OwnPicker);

/// The document's word of the second profile a binding names.
#[derive(Clone, Copy, Debug)]
enum Second<'a> {
    /// The binding names no canary: its shadow's word, where it names one.
    Shadow(Option<ShadowWord>),
    /// An optional shadow covers requests the canary leaves. If only the canary reads holders,
    /// [`Engine::left_by`] uses the per-request word so those requests get no holders.
    Canary(&'a Canary, Option<ShadowWord>),
}

/// Beyond [`AloneAsks::Bare`], [`Made::bare`] must omit nothing the spec uses. No key source means
/// no key to count, lease or name in placement. The holder lookup would need prompt blocks, so no
/// single decision may need it.
fn bare_stands(spec: &AppliedSpec, model: &str) -> bool {
    spec.key_sources_by_lookup(model, Phase::Single).is_none() && !singles_read_holders(spec)
}

/// With `override: allowed`, count every profile. A request may choose one outside the single
/// bindings. The draw by request uses the same test at apply time.
fn singles_read_holders(spec: &AppliedSpec) -> bool {
    spec.engine().needs_for_phase(Phase::Single).affinity
}

/// A list cell keeps the registry's shared list for one membership. Read live facts on the worker
/// objects themselves.
#[derive(Debug)]
pub(crate) struct PoolMembers {
    workers: Arc<[Arc<dyn Worker>]>,
    /// [`InProcess::pick`] and draws for whole single decisions share one rotation.
    rotation: OwnWord,
    /// Shared draw history for route rules. See [`Self::ruled_draw_word`].
    ruled_draws: OwnWord,
    records: OnceLock<PoolRecords>,
    ahead: OnceLock<AheadKept>,
    wires: OnceLock<WireModes>,
    alone: OnceLock<AloneKept>,
    /// First single model to ask. Separate free and charged slots spare free picks a charge test.
    labelled: OnceLock<(Box<str>, [Option<LabelledWord>; 2])>,
    /// First single model to ask and its charged draw profile, if any.
    drawn_charged: OnceLock<(Box<str>, Option<AloneProfile>)>,
    /// See [`Self::second`] for the conditions on caching a shadow word.
    shadow: OnceLock<(Box<str>, Option<ShadowWord>)>,
    /// Only decisions that read affinity need this state.
    affinity: PoolAffinity,
    /// With admission enabled, cache the first model's limits per plan pool. A list can serve both
    /// sides of a pair. Slot three covers `epd` encoders.
    load_limits:
        [OnceLock<(Box<str>, admitted::LoadLimitsWord)>; super::framework::admission::POOLS],
    /// Unknown until first asked, then whether the first model's limits read the encoder pool.
    /// Encode reads this on the prefill list.
    encoders_load_limit: AtomicU8,
    /// See [`Self::labelled_first`] and [`Self::alone_other`] for transitions.
    unlabelled: AtomicU8,
    /// [`Self::listed`] sets the low bit for the list's life on a match. A miss holds only for the
    /// set numbered above it. `LISTED_UNASKED` uses an unreachable number.
    listed: AtomicU64,
}

/// Ask by default, including after a first lookup that found a labelled place.
const LABELLED_UNSAID: u8 = 0;
/// Skip the labelled lookup under the conditions in [`PoolMembers::labelled_first`].
const LABELLED_SKIPPED: u8 = 1;
/// A second model forces labelled checks permanently via `PoolMembers::alone_other`.
const LABELLED_ASKED: u8 = 2;

/// Isolate frequent writes from the read-mostly fields alongside this word in the gateway
/// snapshot.
#[derive(Debug)]
#[repr(align(128))]
struct OwnWord(AtomicU64);

/// Low half counts ruled requests left to ask whole. Above it sit consecutive misses and wariness.
const RULED_LEFT: u64 = (1 << RULED_OUTS_AT) - 1;
/// First of eight bits counting consecutive draws that named no place.
const RULED_OUTS_AT: u32 = 32;
const RULED_OUTS: u64 = 0xFF;
/// At the cap, repeated misses on the shortest list cost one draw per sixteen ruled requests.
const RULED_OUTS_MOST: u64 = 4;
/// Base-two log of the minimum ruled draw size, the baseline for [`PoolMembers::ruled_draw_out`].
const RULED_SHORTEST: u32 = super::framework::DRAW_FROM.ilog2();
/// Wariness starts at this bit. Zero means no preliminary test.
const RULED_WARY_AT: u32 = 40;
/// Reset wariness when a rule accepting few workers sends a request to the list.
const RULED_WARY_MOST: u64 = 15;
/// Decrement on clear seed bits (one answer in 256) to limit writes. Wariness lasts about 3,800
/// answered draws after the last rule that took few workers.
const RULED_WARY_STEP: u64 = 0xFF;
/// At most one in eight on the shortest list. See [`PoolMembers::ruled_draw_out`] for scaling.
const RULED_FEW: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuledBehind {
    Draw,
    /// Counted against the wait. Skip the draw.
    Whole,
    /// Skip the draw after a wary list's preliminary rejection. Report the outcome to
    /// [`PoolMembers::ruled_draw_out`].
    TurnedAway,
}

impl PoolMembers {
    #[must_use]
    pub fn workers(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.workers
    }

    /// History belongs to the list across rules. It changes cost alone. Both paths place among the
    /// rule's workers. Requests don't wait for updates, so two may draw when one was due.
    /// Zero bypasses [`Self::ruled_draw_behind`] and a successful draw leaves it untouched.
    fn ruled_draw_word(&self) -> u64 {
        self.ruled_draws.0.load(Ordering::Relaxed)
    }

    /// For nonzero history, skip draws during the wait to avoid paying for both a miss and a full
    /// pass. Any rule's successful draw ends the wait, so a permissive rule can mask repeated
    /// misses by a selective one. On a wary list, `most_take` tests a majority of three random
    /// workers before drawing, stopping if the first two agree.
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

    /// A hit with nonzero history ends the streak and wait. Wariness decays separately by
    /// [`RULED_WARY_STEP`].
    fn ruled_draw_answered(&self, word: u64, seed: u64) {
        let wary = word >> RULED_WARY_AT;
        let wary = wary.saturating_sub(u64::from(seed & RULED_WARY_STEP == 0));
        let ended = wary << RULED_WARY_AT;
        if ended != word {
            self.ruled_draws.0.store(ended, Ordering::Relaxed);
        }
    }

    /// Re-read history after fallback. `taken` counts allowed places, zero for a rule's shed,
    /// `None` if unknown. Ranks preventing a draw count as a miss. A full pass grows with list
    /// size but a failed draw costs the same. Each fourfold increase halves the "few" share and
    /// lowers the wait exponent by one (no wait from 4,096 workers). A preliminary rejection paid
    /// no draw. Discount one more and ignore it unless few qualified.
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

    /// Fixed worker facts, pool engines and pool number for the life of the list. Cell fill
    /// normally builds them. Otherwise the first call does. Live worker values stay on the
    /// workers.
    #[must_use]
    pub fn records(&self, spec: &AppliedSpec, clock: &DecisionClock) -> &PoolRecords {
        self.records
            .get_or_init(|| PoolRecords::new(&self.workers, spec, clock))
    }

    /// Count report conversions for comparison with published snapshots. A read before records
    /// exist returns zero without creating them.
    #[must_use]
    pub fn conversions(&self) -> u64 {
        self.records.get().map_or(0, PoolRecords::conversions)
    }

    /// The list's wire modes come from registrations on first use. A request supporting them all
    /// can be sent to any worker in the list. Lend the route pool or a separate list for a request
    /// held to one wire.
    #[must_use]
    pub fn wires(&self) -> WireModes {
        *self.wires.get_or_init(|| {
            self.workers.iter().fold(WireModes::NONE, |wires, worker| {
                wires.union(WireModes::from(*worker.connection_mode()))
            })
        })
    }

    /// On affinity reads, refresh model cache-index worker numbers and warming rows once a second
    /// and on number reassignment. For a whole decision over these records, pass this to
    /// [`overlap::decide`].
    #[must_use]
    pub fn affinity(&self) -> &PoolAffinity {
        &self.affinity
    }

    /// Cache [`Engine::alone_for`] for the first single model. Look up others each time. Of these
    /// results only `Bare` requires [`bare_stands`]. The word can require a key check or charge.
    /// When the first binding needs request facts there's no common profile. After `None`, specs
    /// that draw or pick every single place apart from matching can still resolve a plain request
    /// by its facts.
    fn alone(&self, spec: &AppliedSpec, model: &str) -> Option<AloneWord> {
        self.alone_at(spec, model).0
    }

    /// [`Self::alone`] plus the cached binding position for key sources without a maker. If absent
    /// (different model or no binding), look up the binding by model.
    #[inline]
    fn alone_at(&self, spec: &AppliedSpec, model: &str) -> (Option<AloneWord>, Option<u32>) {
        let (alone, at, _) = self.alone_for_key(spec, model);
        (alone, at)
    }

    /// [`Self::alone_at`] with the fingerprint for [`session_of_key`]. On
    /// [`ModelFingerprint::NONE`] the caller must fingerprint the other model.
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
        if **named == *model {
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
        (*kept.0 == *model).then_some(kept.5.as_ref()).flatten()
    }

    /// When request facts select the binding after a miss, use only the matching model's cached
    /// takers if present. Other models get no [`AloneKept`].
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
        if *kept.0 == *model {
            (kept.1, Some(kept))
        } else {
            (self.alone_other(spec, model), None)
        }
    }

    /// When true, skip the free labelled lookup without comparing names. The charged pick still
    /// checks its own word. See [`Self::labelled_first`].
    #[inline]
    fn skips_labelled(&self) -> bool {
        self.unlabelled.load(Ordering::Relaxed) == LABELLED_SKIPPED
    }

    /// Outer `None` means uninitialized or another model. [`Self::alone`] handles both.
    #[inline]
    fn alone_kept(&self, model: &str) -> Option<Option<AloneWord>> {
        let (named, alone, ..) = self.alone.get()?;
        (**named == *model).then_some(*alone)
    }

    /// Ignores the request's model. Gateway lists serve one model, so this can rule out a rotation
    /// pick after a demand restricts the workers. Other models still go to their decision.
    #[inline]
    fn alone_of_first(&self) -> Option<Option<AloneWord>> {
        self.alone.get().map(|(_, alone, ..)| *alone)
    }

    /// For `place::owing_ahead`, any cached word without an unconditional pick qualifies,
    /// including a cached `None`. An empty cell doesn't. Check the model later in
    /// `place::behind_word`.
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

    /// A different model may have a labelled place. Permanently disable skipping, avoiding
    /// repeated writes once [`LABELLED_ASKED`] is visible.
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

    /// After the short path misses, try an uncharged labelled pick if the spec has one. Charged
    /// places return `None` here. See [`Self::labelled_charged`].
    fn labelled(&self, spec: &AppliedSpec, model: &str) -> Option<LabelledWord> {
        let find = || Self::labelled_found(spec, model);
        let (named, [free, _]) = self
            .labelled
            .get_or_init(|| self.labelled_first(spec, model));
        if **named == *model {
            *free
        } else {
            find()[0]
        }
    }

    /// For specs with a labelled place charged against admission limits before picking. Used after
    /// the free pick finds nobody.
    fn labelled_charged(&self, spec: &AppliedSpec, model: &str) -> Option<LabelledWord> {
        let find = || Self::labelled_found(spec, model);
        let (named, [_, charged]) = self
            .labelled
            .get_or_init(|| self.labelled_first(spec, model));
        if **named == *model {
            *charged
        } else {
            find()[1]
        }
    }

    /// Skip future free labelled lookups only if the first model asked first, neither kind of
    /// labelled place exists for it and no other model intervened. [`Self::alone_other`]
    /// permanently prevents skipping, even if it runs first.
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

    /// At most one slot can name a place.
    fn labelled_found(spec: &AppliedSpec, model: &str) -> [Option<LabelledWord>; 2] {
        let word = spec.engine().labelled_for(model, Phase::Single);
        let kept = |charged: bool| {
            let (profile, at, by, _) = word.filter(|word| word.3 == charged)?;
            Some((profile, at, by))
        };
        [kept(false), kept(true)]
    }

    /// For a spec with charged draws after the bare word names no profile. [`bare_stands`] must
    /// still hold.
    fn drawn_charged(&self, spec: &AppliedSpec, model: &str) -> Option<AloneProfile> {
        let find = || {
            let profile = spec.engine().drawn_charged_for(model, Phase::Single)?;
            bare_stands(spec, model).then_some(profile)
        };
        let (named, drawn) = self.drawn_charged.get_or_init(|| (model.into(), find()));
        if **named == *model {
            *drawn
        } else {
            find()
        }
    }

    /// Bindings depend on phase. Cache only the first single model that yields [`Second::Shadow`].
    /// A fixed canary requires lookup each time. [`Engine::list_word_at`] can instead encode a
    /// per-request lookup for holders, a canary, or a shadow with its possible canary. In the last
    /// case both use the same binding lookup (see [`with_shadow::decide`]).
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
            Some((named, shadow)) if **named == *model => Second::Shadow(*shadow),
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
    /// Starts without host data. Use [`Self::start`] to supply it.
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
                let now = tokio::time::Instant::now().into_std();
                tickets.reported(&**in_force, now);
            }
        }));
        let wake_id = Arc::as_ptr(&tickets).addr();
        if let Some(admitted) = document.load().spec.engine().admitted() {
            admitted.share_first(&first);
            if admitted.reads_in_flight() {
                admitted.share_in_flight_wake(wake_id, Arc::clone(&in_flight_wake.0));
            }
        }
        #[cfg(feature = "follower")]
        let digest = Arc::new(DigestInForce(Mutex::new(document.load().spec.digest())));
        let applied = document.load().applied;
        let words = document.load().words();
        let engine = Self {
            applied: AtomicU64::new(applied),
            reads_in_flight: AtomicBool::new(reads_in_flight),
            words: AtomicU8::new(words),
            tickets,
            in_flight_wake,
            listings: put_out::Listings::default(),
            document,
            telling: Mutex::new(()),
            epochs: AtomicU64::new(0),
            clock: DecisionClock::new(),
            held: HeldFaults::default(),
            band_cuts: AtomicU64::new(0),
            spec_applies: series::SpecApplies::at_start(),
            asks: AtomicBool::new(false),
            hosts: AtomicU32::new(0),
            first,
            admitted_under: ArcSwapOption::empty(),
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
        engine.keep_admitted(&engine.document.load());
        engine
    }

    /// Keeps `document`'s admissions, where they keep a booking, for the words of its leases
    /// told behind a later document, and lets go of each document that is gone. One writer at a
    /// time reads the value it replaces: the engine's start, then each apply under `telling`.
    fn keep_admitted(&self, document: &InForce) {
        let admitted = document.spec.engine().admitted().filter(|on| on.holds());
        let kept = self.admitted_under.load();
        if admitted.is_none() && kept.is_none() {
            return;
        }
        #[cfg(test)]
        tests::run_keeping_admitted();
        let live = kept.as_deref().into_iter().flatten();
        let live = live.filter(|(_, of)| of.strong_count() != 0).cloned();
        let added = admitted.map(|on| (document.spec.generation(), Arc::downgrade(on)));
        let next: Vec<_> = live.chain(added).collect();
        drop(kept);
        self.admitted_under
            .store((!next.is_empty()).then(|| Arc::new(next)));
    }

    /// The admissions of the document of `generation` while that document lives: `None` where
    /// it kept no booking, and where it is gone and its bookings with it.
    fn admitted_of(&self, generation: u64) -> Option<Arc<Admitted>> {
        #[cfg(test)]
        tests::looked_up();
        let kept = self.admitted_under.load();
        let found = kept.as_deref()?.iter().find(|(of, _)| *of == generation)?;
        found.1.upgrade()
    }

    /// Use the host's origin so stages read host-dated leases on the clock that wrote them.
    #[must_use]
    pub(crate) fn with_origin(spec: AppliedSpec, origin: Instant) -> Self {
        Self {
            clock: DecisionClock::from_origin(origin),
            ..Self::new(spec)
        }
    }

    /// The store reads its engine's counts in [`POLICY_FAULT_KINDS`] order.
    #[must_use]
    pub(crate) fn held_faults(&self) -> [u64; 3] {
        self.held.read()
    }

    /// Supply gateway cache-event indexes once at startup via [`Affinity::set_indexes`]. Read
    /// omissions with [`Affinity::left_out`].
    #[must_use]
    pub fn affinity(&self) -> &Affinity {
        &self.affinity
    }

    /// Call alongside classic policies when a worker leaves the registry entirely. Leaving one
    /// model or replacing the object at the same address doesn't qualify. At a reused address call
    /// this before [`Self::joined`] or the serving worker will appear gone.
    /// With [`Self::set_registry`], omit both calls. Hosts with custom IDs must supply the
    /// registry because these calls fingerprint the address.
    ///
    /// Sent prefixes forget the worker. Notify stages of [`Membership::Removed`] even on a miss to
    /// drop worker ranges, counts or credits. Keep this off the request path. A miss costs a
    /// lookup per model and stages may lock or copy tables.
    /// Removal leaves session pins intact. Unless idle expiry or two other workers end a pin, it
    /// becomes routable again when the worker returns.
    pub fn forget(&self, address: &str) {
        self.left(WorkerId::from_address(address));
    }

    /// Call at registration alongside classic policies, subject to the registry and ordering rules
    /// of [`Self::forget`]. [`Membership::Added`] lets stages immediately reinstate a pruned
    /// worker.
    /// Dispatch after removal can recreate a rank's send count. Registration clears counts for the
    /// ID, including any sends to the returning worker reported before this call.
    pub fn joined(&self, address: &str) {
        self.came(WorkerId::from_address(address));
    }

    fn left(&self, id: WorkerId) {
        self.tell(&Membership::Removed(id));
    }

    fn came(&self, id: WorkerId) {
        self.tell(&Membership::Added(id));
    }

    /// Hold `telling` across the synchronous notification so [`Self::apply`] can run only between
    /// changes.
    fn tell(&self, change: &Membership<'_>) {
        let _held = self.telling.lock();
        self.told(self.document.load().spec.engine(), change);
    }

    /// Caller holds `telling`. Unlike [`Self::on_membership`], this skips the session table.
    fn told(&self, engine: &Engine, change: &Membership<'_>) {
        self.hears(engine, change, |engine, now| {
            self.word_caught(|| engine.membership_stages_at(change, now));
        });
    }

    /// A panic skips the remaining stages in `tell` and counts toward [`Self::unheard`]. Return
    /// `None` so the request, registration, removal or apply can continue.
    #[inline]
    fn word_caught<R>(&self, tell: impl FnOnce() -> R) -> Option<R> {
        match catch_unwind(AssertUnwindSafe(tell)) {
            Ok(answered) => Some(answered),
            Err(payload) => {
                release(payload);
                self.held.words.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// `issuing` represents the lease's generation, including retained stages for older leases
    /// ([`InForce::stood_at`]). Dispatch also reaches the send counts of `sends`, the current
    /// engine.
    #[inline(always)]
    fn told_of<I: Issuing>(&self, issuing: I, sends: &Engine, held: &HeldDecision<'_>, said: Said) {
        let micros = |at| self.clock.micros(at);
        let tell = || match held.lease.side {
            Side::Single => {
                lease_events::single(&lease_events::of_host(issuing, sends), held, said);
            }
            // A pair's guard holds its prefill side's lease.
            Side::Prefill => {
                lease_events::pair(&lease_events::of_host(issuing, sends), held, said, micros);
            }
            // No lease is issued for a side on its own.
            Side::Decode | Side::Encode => {}
        };
        self.word_caught(tell);
    }

    /// For a placement owing a send without a lease (see `Engine::owes_sends_unadmitted`). All
    /// current send counts take the dispatch regardless of the deciding spec, without checking
    /// stage subscriptions. Have `send` keep `ends_unleased` from that same read for
    /// [`Self::sent_ended`]. Zero means no end.
    pub(crate) fn sent(&self, send: impl FnOnce(u32) -> RankSend) -> bool {
        let document = self.in_force();
        let sent = send(document.ends_unleased);
        let mut reads_in_flight = false;
        if self
            .word_caught(|| {
                lease_events::sent_of_host(document.spec.engine(), sent);
                reads_in_flight = self.reads_in_flight.load(Ordering::Acquire);
                if reads_in_flight {
                    self.wake_owed(&document);
                }
            })
            .is_none()
        {
            return self.reads_in_flight.load(Ordering::Acquire);
        }
        reads_in_flight
    }

    #[inline]
    pub(crate) fn reads_in_flight(&self) -> bool {
        self.reads_in_flight.load(Ordering::Acquire)
    }

    /// On explicit end or placement drop, pass the saved nonzero `ends` from [`Self::sent`].
    /// Notify send counts only if the counting spec still stands. An unleased placement has no
    /// generation to reconcile earlier counts, so those last until the worker's next report.
    /// Even on mismatch, active `sent.in_flight` limits still require
    /// [`Self::in_flight_released_at`].
    pub(crate) fn sent_ended(&self, sent: RankSend, ends: u32) {
        let document = self.in_force();
        if document.ends_unleased == ends {
            self.word_caught(|| lease_events::sent_ended_of_host(document.spec.engine(), sent));
        }
        if self.reads_in_flight.load(Ordering::Acquire) {
            let ((worker, rank), _) = sent.counted();
            self.in_flight_released_at(&document, worker, rank);
        }
    }

    /// An unleased follow of a settled pin makes no request. Record service on the pinned worker
    /// as for a lease dispatch, using the follow's instant and the shared table even after reload.
    pub(crate) fn pin_sent(&self, sent: Followed) {
        let table = &self.sessions;
        self.word_caught(|| table.followed_sent(sent.key, sent.worker, sent.at_micros));
    }

    /// When admission reads `sent.in_flight`, transfer a single booking's unsent unit under `key`
    /// to the primary `WorkerLoadGuard` if paired. No live count read may see a partial transfer.
    /// Rejudge other members on `target` immediately. With `is_ahead`, return the pairing for
    /// [`Placed::ahead`](crate::tracking::Placed::ahead).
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

    /// Call before dispatch notification for a single placement. Track the primary guard on a
    /// listing whose room reads `sent.in_flight`. Lookahead and eviction handoff follow the guard
    /// lifetime even if `RequestEnd` survives it. Check the lease and listing count before
    /// locking.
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

    /// For additional guards on an already sent single (e.g. later gRPC batch requests). When
    /// admission reads `sent.in_flight`, reread live load so repeats or intervening reports cannot
    /// double-count. Use the same listing rules as [`Self::primary_guard_added`].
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
                let now = Instant::now();
                door.word_caught(|| {
                    if admitted.restated_of_added(&target, &door.clock, now) {
                        door.tickets.reported(&*document, now);
                    }
                });
            }
        }
        let lease = lease?;
        let (room, listed) = door.listings.guard_added(lease)?;
        Some(GuardHold::new(door, room, listed, worker, rank, lease))
    }

    /// Stable callback ID so `GuardHold::release_with` can suppress early wakes during eviction
    /// handoff.
    pub(crate) fn in_flight_wake_id(&self) -> usize {
        Arc::as_ptr(&self.tickets).addr()
    }

    /// Dropping a [`Placed::ahead`](crate::tracking::Placed::ahead) guard may reduce live load
    /// even if the booking ended or was sent first, the unit returned to an unsent booking, guards
    /// merged, no booking paired or the spec changed. A sibling admission may see the drop too.
    pub(crate) fn in_flight_guard_dropped(door: &'static Self, worker: WorkerId, rank: u16) {
        if !door.reads_in_flight.load(Ordering::Acquire) {
            return;
        }
        door.in_flight_released_at(&door.in_force(), worker, rank);
    }

    /// On a guard drop or unsent unit ending, rejudge all active `sent.in_flight` members of the
    /// worker without locking or waiting for a report or restatement. Wake owed tickets
    /// immediately.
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
    /// A thread may retain the prior spec for one more entry after apply. For a newer lease,
    /// reload so the issuing stages hear it and its booking can end. Older leases and events
    /// excluded from inline handling by [`InForce::tells_own`] also come here.
    #[cold]
    #[inline(never)]
    fn told_older(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        if held.lease.generation > document.spec.generation() {
            return self.told_apart(&self.document.load_full(), held, said);
        }
        self.told_apart(document, held, said);
    }

    /// Token limits or preemption route the current spec's own lease events here too.
    /// Older requests may still be listed. Mark dispatch first for `sent.in_flight`, then process
    /// the listing after notifying the issuing stages. The old charge can't be settled here.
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
            // The lease's own document keeps its booking: it ends there, ahead of the stages.
            if let Some(end) = lease_events::ends_behind(held, said) {
                if let Some(admitted) = self.admitted_of(held.lease.generation) {
                    self.word_caught(|| lease_events::unbooked_behind(&admitted, held, said, end));
                }
            }
            let stood = document.stood_at(held.lease.generation);
            self.told_of(stood, document.spec.engine(), held, said);
            // The old engine took its charge with it. Don't consult the listing for that charge.
            self.lease_said(held, said, None);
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

    /// After stage notification, process the listing even without token limits. The last event
    /// ends placement, preventing later eviction. Hand off a preempted request's room after that
    /// end.
    /// With token limits, consult retained charges only for preemption before the first byte.
    /// Settle last using the listing's `untrued` result (see [`Self::settling`]).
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
        self.told_own(document, held, said);
        if !document.settles {
            self.lease_said(held, said, None);
            return;
        }
        let admitted = document.spec.engine().admitted();
        let untrued = self.lease_said(held, said, admitted.map(|admitted| &**admitted));
        self.settling(document, held, said, untrued);
    }

    /// Keep the same event test as the inline path in `DecisionEngine::say`.
    #[inline(always)]
    fn told_own(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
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
            self.wake_owed(document);
        }
    }

    /// [`Apart`] includes booking ends while keeping the inline path separate.
    #[inline(never)]
    fn told_held(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        let sends = document.spec.engine();
        self.told_of(Apart(sends), sends, held, said);
    }

    /// Apply token limits after the stages even for events no stage takes. See [`Self::settling`]
    /// for the shared rules with preemption.
    #[inline(never)]
    fn told_settling(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        self.told_own(document, held, said);
        self.settling(document, held, said, false);
    }

    /// `untrued` ends the charge without a refund after preemption before the first byte. Only the
    /// second run reconciles it, or the unused estimate would be refunded twice.
    ///
    /// # Invariants
    /// - Settle a successful single or decode by its reported token counts unless `untrued`
    ///   applies.
    /// - A failed single or decode, or release of a single or both sides, moves any estimated
    ///   cached share to the uncached budget. Retries get no credit for it.
    /// - Prefill completion or release ends the charge only if decode never went. Events on sides
    ///   the pair doesn't hold end no charge.
    /// - Releasing decode alone ends the charge unadjusted unless a decode call may have taken no
    ///   side. Then `decode_given_up` restores the chosen decode and its charge.
    #[inline(always)]
    fn settling(&self, document: &InForce, held: &HeldDecision<'_>, said: Said, untrued: bool) {
        let Some(admitted) = document.spec.engine().admitted() else {
            return;
        };
        let pair = held.lease.side != Side::Single;
        self.word_caught(|| match said {
            Said::Dispatched(dispatch, _) => {
                // Only a chosen decode's dispatch needs the key here. No call issued that side.
                if pair && dispatch.side == Side::Decode && held.decode.chosen {
                    if let Some(key) = lease_events::key(held.decision, held.lease) {
                        admitted.went(key);
                    }
                }
            }
            Said::Completed(_) | Said::Released(..) if untrued => {
                admitted.given_up(held, || self.clock.micros(Instant::now()));
            }
            Said::Completed(outcome) if pair && outcome.side == Side::Prefill => {
                admitted.never_went(held);
            }
            Said::Completed(outcome) => {
                // Read the clock after taking the charge, only for settlement.
                admitted.settled(held, &outcome, || self.clock.micros(Instant::now()));
            }
            Said::Released(Some(Side::Prefill), _) if pair => admitted.never_went(held),
            Said::Released(Some(Side::Decode), _) if pair => admitted.decode_given_up(held),
            Said::Released(Some(Side::Single | Side::Encode), _) if pair => {}
            Said::Released(..) => {
                // The clock is read for an estimate's part that moves.
                admitted.given_up(held, || self.clock.micros(Instant::now()));
            }
        });
    }

    /// The store holds its worker lock. Acquire `telling` next, then the sent-prefix record locks
    /// in [`Self::hears`]. Decisions can take a record lock but neither outer lock.
    /// Notify the session table before stages ([`Lifecycle::on_membership`]). A stage panic leaves
    /// that update intact and the store write continues (see [`Self::word_caught`]).
    pub(crate) fn on_membership(&self, word: &Membership<'_>) {
        let _held = self.telling.lock();
        let document = self.document.load();
        self.hears(document.spec.engine(), word, |engine, now| {
            self.word_caught(|| engine.membership_heard_at(word, now));
        });
    }

    /// At apply, replay membership to the session table and newly built stages and send counts.
    /// Retained stages and counts already heard each arrival. Same locks and panic handling as
    /// [`Self::on_membership`].
    pub(crate) fn on_membership_built_new(&self, word: &Membership<'_>) {
        let _held = self.telling.lock();
        let document = self.document.load();
        let own = document.spec.generation();
        let new = document.spec.engine().hearing(|made| made == own);
        self.hears(&new, word, |new, now| {
            self.word_caught(|| new.membership_heard_at(word, now));
        });
    }

    /// Caller holds `telling`. Update sent prefixes before notifying the selected engine or
    /// stages. Even a single-model departure invalidates predictions for every model. The next
    /// request can rewrite them.
    /// Send counts timestamp the change on the decision clock after removing rows, so ends of
    /// sends decided earlier cannot debit the worker's next row.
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
        core(engine, &|| self.clock.micros(Instant::now()));
    }

    /// Build list records on this clock.
    #[must_use]
    pub fn clock(&self) -> &DecisionClock {
        &self.clock
    }

    /// Counts stage panics during lease issue, dispatch, completion, release or membership
    /// changes. Later stages miss the event but the operation continues. Even an issue panic
    /// leaves the pick and lease intact for both initial decisions and decode calls.
    #[must_use]
    pub fn unheard(&self) -> u64 {
        self.held.words.load(Ordering::Relaxed)
    }

    /// The handle keeps showing this version across reloads.
    #[must_use]
    pub fn spec(&self) -> SpecHandle {
        SpecHandle(self.document.load_full())
    }

    /// The digest of the document in force, kept current by each [`Self::apply`].
    #[cfg(feature = "follower")]
    pub(crate) fn digest_in_force(&self) -> Arc<DigestInForce> {
        Arc::clone(&self.digest)
    }

    /// Use `plans.pd-pair.pairing` to derive a model's pair classes. This and the other host flags
    /// read one byte without retaining the spec. [`Self::apply`] publishes them after the spec and
    /// its number. A decision in progress may see new flags alongside its old spec.
    #[must_use]
    pub fn pairing(&self) -> Pairing {
        document::pairing_of(self.words.load(Ordering::Acquire))
    }

    /// True for nonzero `explain.sample`. See [`Self::pairing`] for reload timing.
    #[must_use]
    pub fn keeps_sample(&self) -> bool {
        document::samples_of(self.words.load(Ordering::Acquire))
    }

    /// Check before generating an ID solely for `PlaceRequest::issued_session`. The engine ignores
    /// it unless some binding sets `issue_session_id`. See [`Self::pairing`] for reload timing.
    #[must_use]
    pub fn issues_session_ids(&self) -> bool {
        document::issues_of(self.words.load(Ordering::Acquire))
    }

    /// Read a client profile name only if some binding says `override: allowed`. Otherwise
    /// [`Self::place_overriding`] ignores all names. See [`Self::pairing`] for reload timing.
    #[must_use]
    pub fn takes_profile_names(&self) -> bool {
        document::names_of(self.words.load(Ordering::Acquire))
    }

    /// True if a scheduler queue allows preemption under `enforce`. Otherwise
    /// [`Self::preemptible`] takes no host wait, so skip setting up a watch. See [`Self::pairing`]
    /// for reload timing.
    #[must_use]
    pub fn can_preempt(&self) -> bool {
        document::puts_out_of(self.words.load(Ordering::Acquire))
    }

    /// An unanswered first ask may use a local ticket when the host holds requests and an
    /// admission holds them under `enforce`. See [`Self::pairing`] for reload timing.
    #[cfg(feature = "follower")]
    fn holds_own(&self) -> bool {
        document::holds_of(self.words.load(Ordering::Acquire))
    }

    /// Call without engine locks on an unanswered ask or when starting to read pushed specs. Only
    /// the controller hears load reports. Under `telling`, notify the current spec before setting
    /// the permanent flag so [`Self::apply`] cannot publish an uninformed successor.
    #[cfg(feature = "follower")]
    pub(crate) fn asks_a_controller(&self) {
        if self.asks.load(Ordering::Acquire) {
            return;
        }
        let _held = self.telling.lock();
        Self::hear_no_report(self.document.load().spec.engine());
        self.asks.store(true, Ordering::Release);
    }

    /// Report-based load limits count nothing on a host that asks a controller.
    fn hear_no_report(engine: &Engine) {
        if let Some(admitted) = engine.admitted() {
            admitted.hear_no_report();
        }
    }

    /// Pass the host's header name. Forward the returned bytes to [`Self::place_overriding`] or
    /// `InProcess::place_asked_overriding`. Return empty bytes if [`Self::takes_profile_names`] is
    /// false or the header is absent.
    /// When read, values up to the frame limit (256 bytes) pass through unchanged. Longer values
    /// become an impossible name that fits the frame. Both local and controller decisions then
    /// decline under `override: allowed` and use the binding's own profile otherwise.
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

    /// Lend a ring only if a decision in the request's phases might use one. Omit unrelated
    /// phases, such as encode for a pair. The shared flag (see [`Self::pairing`]) can rule rings
    /// out without loading the spec. Otherwise check phases under the thread's spec. Placement may
    /// use a newer one.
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

    /// List values are valid only under the applied number that built them. Outside request entry
    /// read the cell directly without caching a spec on this thread.
    pub(super) fn applied(&self) -> u64 {
        self.document.load().applied
    }

    /// Shares the registry list in constant time without building records. Default fixed facts
    /// impose no size limit and satisfy no demand for runtime, images or media by reference.
    #[must_use]
    pub(crate) fn pool_members(&self, pool: &Arc<[Arc<dyn Worker>]>) -> PoolMembers {
        let epoch = self.epochs.fetch_add(1, Ordering::Relaxed) + 1;
        PoolMembers {
            workers: Arc::clone(pool),
            // Vary the starting turn so membership churn doesn't favor the first worker.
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
            listed: AtomicU64::new(PoolMembers::LISTED_UNASKED),
        }
    }
}

impl InProcess {
    /// Build records during cell fill, even for a noted pick or background fill before any whole
    /// decision. Call `facts_of` exactly once per worker in list order. Each answer supplies all
    /// fixed facts, including any host ID, image support and facts for hard demands
    /// ([`PoolRecords::meeting`]). Cost is linear per value built.
    /// A maker estimating uncached tokens can fill the cell early via [`Self::members_under`],
    /// using the spec's applied number.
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
    /// At policy construction, look up the first binding matching model and phase. A policy name
    /// isn't a lookup key. For an all-model policy pass the empty model ID, which matches only
    /// all-model bindings.
    /// [`Place::Alone`] needs one pick. [`Place::NotAlone`] names what else is needed, such as
    /// request matching, sessions or a shadow. [`Place::Unbound`] means no match. Use a returned
    /// profile only with this handle.
    #[must_use]
    pub fn place_for(&self, model: &str, phase: Phase) -> Place<'_> {
        self.0.spec.engine().place_for(model, phase)
    }

    /// First bound place a picker alone can't decide, or `None` if it can decide every place. A
    /// gateway relying on picks alone refuses an operator-supplied spec at startup if it requires
    /// such a decision.
    #[must_use]
    pub fn not_alone(&self) -> Option<NotAlone<'_>> {
        self.0.spec.engine().not_alone()
    }
}

impl InProcess {
    /// Returns a position in `list`, or `None` if nobody passes. Keep `profile` with the
    /// `document` that supplied it ([`SpecHandle::place_for`]). The pick uses that version even
    /// after reload. Refresh both after [`Self::apply`].
    /// The caller owns eligibility (including lifted vetoes), retry exclusions and the empty
    /// result. Apply its usual `admits` test to one routing-state read per probe. Building the
    /// cell value for this spec costs a pass over the list. Subsequent direct hits need no rows,
    /// table lookup, request facts, lock or allocation.
    /// A refused rotation turn falls back to one pass. An exhaustive picker needs no second pass.
    /// Even if nobody passes, the turn stays taken because no whole decision follows.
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
    /// [`InProcess::pick`] with the cell value already in hand.
    #[inline]
    pub(super) fn pick_over(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        self.pick_for::<false, false>(profile, members, admits)
    }

    /// Every miss must lead to a whole decision under the same rule. [`among_recorded`] may skip a
    /// previously unsuccessful pass while the publication word stands. Even if a worker would pass
    /// by now, a stale miss costs a full decision without losing a placement.
    /// [`InProcess::pick`] lacks that fallback. Only this path can return a turn via
    /// [`hand_turn_back`].
    #[inline]
    pub(super) fn pick_ahead(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        self.pick_for::<true, false>(profile, members, admits)
    }

    /// Like [`Self::pick_ahead`], for a request-matched binding: [`OwnPicker::InOrder`] probes up
    /// to [`super::framework::DRAW_BOUND`] workers so a routine worker-0 miss stays off the whole
    /// decision while all-miss probes remain O(1).
    #[inline]
    pub(super) fn pick_ahead_bounded(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        self.pick_for::<true, true>(profile, members, admits)
    }

    /// Strictly O(1) pick for [`single::alone_by_request`]: catalog pickers probe at most
    /// [`super::framework::DRAW_BOUND`] workers or one turn (CAS-committed when the fallback draws
    /// a list turn, fetched directly otherwise); misses, a lost CAS and custom pickers defer to
    /// the whole decision.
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

    /// Catalog-built pickers run inline to avoid double dynamic dispatch; others fall back to [`pick_by`].
    /// Under `BOUNDED_IN_ORDER`, [`OwnPicker::InOrder`] probes at most
    /// [`super::framework::DRAW_BOUND`] workers.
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

    /// The pass behind a refused rotation turn or draws in [`Self::pick_for`], which has already
    /// asked the picker's own rule and taken any turn. Neither picker asks every worker, so the
    /// `asks_every_worker` test that [`pick_by`] makes is left out. Under `AHEAD` a miss hands
    /// the turn back ([`hand_turn_back`]).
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

    /// Out of line for pickers outside [`OwnPicker`] so [`Self::pick_for`]'s hot frame stays small.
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

    /// Supply ascending positions allowed by the route or hard demand. Out-of-range positions name
    /// no worker. Read each listed worker once. Passing workers rotate in strict order as a set
    /// ([`among_listed`]). Neither this pick nor the subsequent decision restricted to these
    /// places takes a list turn, so there's none to return on a miss.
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

    /// [`Self::pick_held`] for eligibility alone. When [`set_at_rest`] supplies the set key, every
    /// listed worker would pass, so one turn gives the same pick. Otherwise take no turn before
    /// the pass.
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

    /// For a labels-only binding with the built-in rotation. `key` must name every row of the cut
    /// in order. A refused turn falls back to [`Self::pick_held`] over that cut.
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

    /// On a labels-only cut use this for the built-in ordered and drawing pickers. Use
    /// [`Self::pick_cut`] for rotation. Neither picker here advances the list word. Test one
    /// worker read per probe. Ordered picks stop at the first worker that passes. Draws have the
    /// usual pool attempt limit.
    /// On `None`, make the request without another pass. An exhaustive miss leaves the shed to
    /// that decision. After failed draws the whole decision draws among filtered rows, preserving
    /// uniform choice over those rows.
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

    /// For keyless requests when random session assignment decides or the ring ranks no row. Use
    /// the calling thread's random picker sequence and usual pool draw limit. A miss reads only
    /// the workers drawn because the whole decision will read the list. Its draw among filtered
    /// rows preserves uniform choice over those rows.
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

    /// For a plain request with a key derived before construction, once the pick defers to
    /// sessions. Requires `follows_settled` (key first, no sample, only sessions need lease
    /// events). Follow the same first eligible pin in the list as `keys::decide`. On a miss leave
    /// the session unchanged and decide the made request at its own instant.
    ///
    /// # Invariants
    /// - [`Engine::follow_settled`] reads the renewal clock only after finding a fit pin. No
    ///   decision timestamp, pick record or lease is needed.
    /// - Still report dispatch via [`InProcess::pin_sent`] with the session, worker and follow
    ///   instant.
    /// - Dispatch leaves a settled key unchanged but restores the pin if a claim replaced it
    ///   meanwhile.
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
        // Match the made request's session even for a model outside the list's cache.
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
        let now_micros = || self.clock.micros(Instant::now());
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

/// Return a missed pick's turn on a nonempty pool if the profile draws a list turn first, avoiding
/// a double step. Other rotations keep it. The decision may decline before drawing or switch
/// lists, taking no turn here.
/// Another request can take the intervening turn. The next draw can repeat it, sending both
/// requests to a newly eligible worker and skipping a turn.
#[cold]
#[inline(never)]
fn hand_turn_back(engine: &Engine, profile: AloneProfile, pool: &PoolWord<'_>) {
    if pool.rows != 0 && engine.draws_turn(profile) {
        pool.word.fetch_sub(1, Ordering::Relaxed);
    }
}

impl InProcess {
    /// Use the `document` that supplied `profile`, as for [`Self::pick`]. Returns a position in
    /// the narrowed list or `None` if nobody passes. Test each worker once. Rotation uses the
    /// passing workers' handles to identify the set. The thread reuses its scratch list across
    /// picks.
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
    /// For specs stating or reading priority, `cut` leaves tenant capping to the caller. Placement
    /// uses a capped copy. Controller and encode entries can cap after making. `first` permits
    /// counting a reduction on the initial decision only, never on a decode retry.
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
    /// A decision panic costs only this request. Each pair side shadow has its own catch so its
    /// panic counts without losing the live decision. Inline here to avoid duplicating the placing
    /// call's entry at each ask.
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
    /// [`Decided::Alone`] skips the clock unless sampled.
    /// When the spec states or reads priority, make even a plain request to apply tenant caps and
    /// count reductions. `Plain` omits tenant and priority.
    /// Count a whole decision's shed by reason and name because it is the final answer here.
    ///
    /// # Errors
    ///
    /// [`DecisionRefused`]: the engine made no decision for the request.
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
        // Drop before building the answer to avoid another move.
        drop(document);
        match alone? {
            Some(pick) => Ok(Decided::Alone(pick)),
            None => {
                let Some((outcome, _)) = &whole else {
                    return Err(DecisionRefused::Faulted);
                };
                // Inspect the decision in place before moving it to avoid a second copy.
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

impl Loaded<'_, '_> {
    /// Supply an empty `whole`. A whole decision fills it with the outcome and later-decode flag
    /// and returns `None`. Ask `plain` once under the catch. It can name a plain request still
    /// awaiting a pick.
    /// `late` supplies deferred block hashes and any restriction to route workers for the placing
    /// call. External makers hash their own requests and supply no such restriction.
    fn decide_into(
        self,
        maker: &impl LendsLists,
        late: Option<&Made<'_, '_>>,
        plain: impl FnOnce() -> Option<Plain>,
        clock: impl FnOnce() -> Instant,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Result<Option<AlonePick>, DecisionRefused> {
        // Erase test closure types so callers share the decision body.
        #[cfg(test)]
        let (mut plain, mut clock) = (Some(plain), Some(clock));
        #[cfg(test)]
        let plain: &mut dyn FnMut() -> Option<Plain> = &mut || plain.take().and_then(|asks| asks());
        #[cfg(test)]
        let clock: &mut dyn FnMut() -> Instant =
            &mut || clock.take().map_or_else(Instant::now, |reads| reads());
        self.caught(|| self.placed_or(maker, late, plain, clock, whole))
    }
}

impl Loaded<'_, '_> {
    /// Make the request once and decide it whole at `now` without testing `plain`. Include any
    /// alternates drawn to spare the remote host another call. Standalone requests use one list,
    /// pairs use two at prefill with a wire check. Missing lists give no workers except for the
    /// side errors below. See [`WorkerLists`] for encode.
    ///
    /// The host must use the spec its state came from ([`SpecHandle::under`]) to decide, file the
    /// pick's lease and notify stages ([`Lifecycle::on_decision_issued`]). This entry takes no
    /// lease ID and sends no issue event.
    /// Count the returned shadow after successful filing or on a shed ([`Self::count_shadow`]). A
    /// failed issue counts none. This entry skips pair side shadows. For those use
    /// [`Self::decide_without_lease_beside`].
    ///
    /// # Errors
    ///
    /// [`DecisionRefused::PairSide`] for a decode or an encode request
    /// that is a side of its plan's pair, or that hands more than one
    /// list. A decode behind its pair's prefill has an entry of its own
    /// ([`Self::decide_decode_without_lease`]).
    /// [`DecisionRefused::Faulted`] where the decision panicked.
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

    /// Controller variant for a single list with an explicit [`Asker`].
    ///
    /// # Errors
    ///
    /// Those of [`Self::decide_without_lease`].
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

    /// [`Self::decide_without_lease`] with optional pair shadow slots, prefill then decode. Check
    /// eligible shadows after the live pair when given `sides`. Leave slots untouched outside pair
    /// prefill, with no shadows in the spec, or when admission answers early. The caller counts
    /// via [`Self::count_sides`] after filing succeeds or on a shed.
    ///
    /// `asker` supplies controller admission context for singles and pairs. Holds use the ticket,
    /// ticket ID source and whether the gateway holds requests. Limits use body size, ticket and
    /// gateway. A request presenting its own ticket avoids a second charge. Without `asker` the
    /// local host carries no ticket here.
    /// For a pair with a retained token charge, file on the deciding thread to collect it for
    /// settlement at decode end. See [`Self::pair_asked_first`].
    ///
    /// # Errors
    ///
    /// Those of [`Self::decide_without_lease`].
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
                    WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }),
                ) => {
                    let read = own.loads_read(maker);
                    let loads = read.snapshot();
                    // When enabled, admission must run first because the pair decision here has no
                    // judge.
                    let admits = matches!(
                        own.document.pair_beside,
                        PairBeside::Judges | PairBeside::Holds
                    );
                    let unfiled = if admits {
                        let (facts, wires) = (&request.facts, request.constraints.wire_modes);
                        let pairs = matches!(maker.workers(), WorkerLists::Pair(_));
                        let lent = (&lists, pairs);
                        match own.pair_asked_first(facts, lent, wires, asker, loads, now) {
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
                        |page| maker.token_key(page),
                        sends_to,
                        counted,
                        room,
                    );
                    if let Some(unfiled) = unfiled {
                        // Filing moves any booking from seed to lease and takes any unkeyed charge
                        // from this thread.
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

    /// Check limits before holding. Wire mismatches skip charging and judgment. Only a pair with
    /// its own lists (`pairs`) and an explicit asker can retain a token charge or enter a hold
    /// covering its priority here. [`Loaded::decide_encode_without_lease`] handles both for
    /// encode. See [`hold::Unfiled`].
    ///
    /// # Errors
    ///
    /// The answer that stands in the place of the pair's decision: the
    /// shed of a pair that a limit in `enforce` refuses, which is neither
    /// held nor decided, and the hold's ticket or refusal. A pair that the
    /// hold answers was charged as one that passes it.
    ///
    /// Out of line and cold: a pair under a document that turns no
    /// admission on pays one test of the document's byte for it.
    #[cold]
    #[inline(never)]
    #[expect(
        clippy::result_large_err,
        reason = "matched where it is returned: the answer is the pair's decision, and a boxed one would allocate at each pair that is answered here"
    )]
    fn pair_asked_first<'m>(
        self,
        facts: &super::view::RequestFacts<'_>,
        (lists, pairs): (&pair::PairLists<'m>, bool),
        wires: WireModes,
        asker: Option<&Asker>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
    ) -> Result<Option<hold::Unfiled<'m>>, super::decision::Decision> {
        let keeps = pairs && self.document.settles;
        let word = match asker.filter(|_| keeps) {
            Some(asker) => Some(admitted::pair_unleased_keeping(
                self, facts, lists, wires, asker, loads, now,
            )?),
            None => {
                let refused = admitted::pair_unleased(self, facts, lists, wires, asker, loads, now);
                if let Some(refused) = refused {
                    return Err(refused);
                }
                None
            }
        };
        let holds = pairs && self.document.pair_beside == PairBeside::Holds;
        let booking = match asker.filter(|_| holds && self.document.holds_band(facts.priority)) {
            Some(asker) => {
                let sides = [
                    self.members_of(lists.prefill),
                    self.members_of(lists.decode),
                ];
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

    /// Decide decode again with the first decision's prefill target `held`, as in
    /// [`Decides::decide_decode_under`]. The host files the issue and notifies stages. Without
    /// pair lists the decision has no workers.
    /// Supply the pair lease's issue time in microseconds (zero if absent). A new claim must use
    /// that date to match later events. `claimed` gives the first decode claim's key and worker,
    /// `WorkerId(0)` for no claim. Carry a replacement worker under that key with its date.
    ///
    /// # Errors
    ///
    /// [`DecisionRefused::Faulted`] where the decision panicked.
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

    /// [`Self::decide_decode_without_lease`] with optional shadow results. Only the decode shadow
    /// is considered after live decode. Without pair lists or any shadow in the spec leave `sides`
    /// untouched. The caller counts the decode result via [`Self::count_sides`] after filing the
    /// side's issue or on a shed.
    ///
    /// # Errors
    ///
    /// Those of [`Self::decide_decode_without_lease`].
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
            // No side is issued here, so derive the session key from the request.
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
    /// Prefer the request's snapshot. Otherwise use the task's latest if the spec reads loads.
    /// Build named signal cells from the same snapshot. Enforce binding labels before every
    /// decision path.
    /// `said` can report a token charge, a shadow to count after issue, or both. Controller limits
    /// and holds read `asker`. Local placement uses [`NoAsker`].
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
        // The list's flag includes labels. Test them inside the shared signal path.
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

    /// Lend a binding found before construction against the made facts on this thread. Keep the
    /// guard through the next decision so it uses that binding without repeating the lookup. The
    /// label path lends its own result.
    #[cold]
    #[inline(never)]
    #[must_use = "the word stands until this ends"]
    fn lend_made(self, at: usize, request: &Request<'_>) -> impl Drop {
        self.document.spec.engine().lend_binding(&request.facts, at)
    }

    /// Even a copy carrying signal cells must use the original maker to enter a lent token tree or
    /// placement map. Pass `late` as in [`Self::decide_into`]. Only the hold path supplies a
    /// completed step in `stepped`.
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

    /// Only the plain path takes `lent` into the holder lookup. With that space, a decision inside
    /// a lent tree walk fills the caller's slot and sets its flag. Ignore the returned value then.
    /// Otherwise use the decision returned by value.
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
        // See `PoolMembers::second` for bindings resolved per request.
        if self.document.any_second {
            let (model, phase) = (request.facts.model, request.facts.phase);
            match members.second(&self.document.spec, model, phase) {
                // Compare shadows only with the binding's own profile. Skip them on canary hits.
                Second::Canary(canary, _) if canary.takes(&request.facts) => {
                    // A locally made request must use the canary's own ring positions when
                    // specified.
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

    /// Only for plain singles whose decision needs just a seed and instant from the request. Draw
    /// the seed as request construction would.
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

    /// At equal seed and time, match a made request's snapshot, pick, lease and stage events with
    /// one exception. Under `owes_sends_unadmitted` (send counts, possibly another binding's load
    /// limits, no sampling), [`single::issued_bare`] omits the lease and the placement owes its
    /// send. Apply normal whole-decision sampling. A single over one list has no later decode.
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

    /// For a plain single whose profile decides by drawing two rows, keep only the first target
    /// and any lifted veto. Use the seed in the bare `facts` and write the decision time there. If
    /// request facts select the binding, include all match inputs and supply the resulting
    /// `profile` so fallback finds the same binding.
    /// With every row retained, the seeded pick agrees with a full pass at any size. Even below
    /// the usual draw threshold we can avoid a whole decision if two rows are available and the
    /// list stands without engine ranks. Otherwise, or on a miss, use the same facts for
    /// [`Self::first_decided`]. Use the task's newest snapshot when the spec reads loads.
    ///
    /// # Errors
    ///
    /// What the decision says where it names no worker
    /// ([`Self::first_decided`]).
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
        let loads = kept.as_ref().and_then(|newest| newest.as_ref());
        let live = super::records::Live::of_front(engine, &self.clock, now, loads, None)
            .turning(&members.rotation.0);
        facts.now_micros = live.now_micros();
        let drawn = rows >= 2
            && !records.has_ranks()
            && records.stands(workers, smg_worker::runtime::published_word());
        if drawn {
            let target =
                super::records::pick_drawn(engine, records, profile, workers, &live, facts);
            if let Some(target) = target {
                return Ok((target, LiftedVeto::None));
            }
        }
        self.first_decided(records, workers, live, facts)
    }

    /// Like [`Self::place_drawn`] for a plain request with a route rule. Test `takes` only on
    /// workers drawn. Two suffice if both pass all tests. From sixteen rows on, bounded retries
    /// skip unready workers as well as rule rejections, so the list needn't stand.
    /// On `None` (including smaller lists, engine ranks or exhausted retries), the caller must
    /// apply the rule to the list and decide among workers it accepts.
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
        let loads = kept.as_ref().and_then(|newest| newest.as_ref());
        let live = super::records::Live::of_front(engine, &self.clock, now, loads, None)
            .turning(&members.rotation.0);
        facts.now_micros = live.now_micros();
        let workers = members.workers();
        super::records::pick_drawn_ruled(engine, records, profile, workers, &live, facts, takes)
    }

    /// Keep any lifted veto. Skip top scores when neither stages nor sampling need them.
    ///
    /// # Errors
    ///
    /// The decision's shed or its queue ([`place::picked`]), and
    /// [`unplaced::Unplaced::NoWorkers`] for a pick that names no target.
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
        let pick = place::picked(&decision)?;
        let target = pick.targets.first().ok_or(unplaced::Unplaced::NoWorkers)?;
        Ok((*target, pick.trace.lifted))
    }

    /// `plain` can return `None` after a prior miss. On a retry's first ask, `late` may allow
    /// [`PoolMembers::pick_retry`] among workers the route accepts, excluding those already tried.
    /// Under `owes_sends_alone`, local placement owes an unleased send for a made single. Keep the
    /// decision instant, clock count and worker share for remainder credit. A host maker has no
    /// placement to carry these, so its pick keeps the lease in that case.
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
        // Borrow local lists in place to avoid copying them at every ask. Capture `late` by value
        // so host entries can eliminate the absent case.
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
        // When priority matters, local placement has already applied the tenant cap.
        let cuts = late.is_none() && self.document.cuts_bands;
        let found = match (plain().filter(|_| !cuts), single()) {
            (Some(plain), Some(lent)) if plain.phase == Phase::Single => {
                let members = self.members_of(lent);
                asked = Some((lent.cell, members));
                match single::alone(self, maker, plain, members) {
                    single::Ahead::Place(pick) => Some((pick, members, plain)),
                    // A host maker supplies its seed only at construction.
                    single::Ahead::Bare => {
                        if let Some(made) = late {
                            self.decide_bare(made, plain, members, clock, whole);
                            return Ok(None);
                        }
                        None
                    }
                    // Only local placement can charge here before construction. With lease
                    // listeners and no sample, handle the pick like an uncharged one, noting it if
                    // needed.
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
                                // The limit's shed, written into `whole`.
                                Some(None) => return Ok(None),
                                None => None,
                            },
                            None => None,
                        }
                    }
                    // This path requires no lease listeners or sampling, so a labelled pick
                    // suffices.
                    single::Ahead::Made if late.is_some() && self.document.picks_labelled => {
                        let model = maker.model();
                        let pick = single::labelled(self, model, plain, members);
                        if let Some(pick) = pick {
                            return Ok(Some(pick));
                        }
                        // A labelled place under a limit needs its charge before the pick.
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
            // A route rule or hard demand can restrict an otherwise plain first ask to specific
            // places.
            (None, Some(lent)) => {
                // Only an earlier lookup by the caller can lend a binding.
                lent_at = late.and_then(Made::lent);
                match late.and_then(Made::held) {
                    Some((plain, places)) if plain.phase == Phase::Single => {
                        let members = self.members_of(lent);
                        asked = Some((lent.cell, members));
                        let model = maker.model();
                        let pick = single::alone_among(self, model, plain, members, places);
                        pick.map(|pick| (pick, members, plain))
                    }
                    // The document keeps no sample and takes no word on a lease.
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
                                // Stop asking a panicked rule. The placing call resumes the panic.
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
            // Count the place toward the thread's next sample even without a lease.
            if !document.hears_leases() {
                sample::place(self, maker, pick, members, clock, lent_at);
                return Ok(Some(pick));
            }
            // When only sessions listen, this pick has no rule or no key for it. No worker reread
            // is needed, even for a held pick that needed no live read at rest.
            if !document.hears_leases_of(SessionVerdict::None) {
                if document.samples {
                    sample::place(self, maker, pick, members, clock, lent_at);
                }
                return Ok(Some(pick));
            }
            // Under `owes_sends_unadmitted` only send counts and possibly load limits listen.
            // These picks have no load booking (rate charges only). Local placement can owe the
            // send. Host makers lack a placement, so their picks need noting.
            if document.first_ask.owes_sends_unadmitted && late.is_some() {
                return Ok(Some(pick));
            }
            picked = Some((pick, members, plain));
        }
        let now = clock();
        if let Some((pick, members, plain)) = picked {
            // The lease needs both lengths. Counting characters scans the plain request's text.
            let text = (maker.prompt_chars(), maker.prompt_bytes());
            if single::noted(self, pick, members, plain, text, now, whole) {
                // Reuse eligibility in the placement walk unless the request has a route rule.
                if let Some(made) = late {
                    made.pick_read(pick.place);
                }
                sample::noted(self, maker, now, whole.as_ref(), lent_at);
                return Ok(None);
            }
            // Missing worker or ID. Tell the call about a charged pick before construction.
            if let Some(made) = late {
                place::unnoted(self, made, members);
            }
        }
        let mut request = self.made(maker, late.is_some(), true);
        let later = request.constraints.decode_later;
        // Ask separately to avoid copying all lists for one standalone request.
        if let Some(lent) = single() {
            if self.stands_alone(request.facts.model, request.facts.phase) {
                // The maker may have selected a different list during construction.
                let members = match asked {
                    Some((cell, members)) if ptr::eq(cell, lent.cell) => members,
                    _ => self.members_of(lent),
                };
                let mut said = None;
                let lending = lent_at.map(|at| self.lend_made(at, &request));
                // See `Self::decide_with_loads_lent` for the result of a lent tree walk.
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
                // Count a shadow after issue. A token-charged pick needs a lease even without
                // listeners so its end can settle the charge.
                if let Some(said) = said {
                    debug_assert!(
                        !in_room,
                        "a road that leaves a word beside its decision is lent no room"
                    );
                    let decided = with_shadow::issued(self, decision, &request, now, said);
                    *whole = Some((decided, later));
                    sample::whole(self, maker, &request, now, whole.as_ref(), Some(said));
                    return Ok(None);
                }
                // Issue in place. A tree walk already filled the slot except for the later-decode
                // flag. Ignore its return value.
                let kept = if in_room {
                    single::kept_by_walk(later, whole)
                } else {
                    single::kept_in(decision, later, whole)
                };
                single::issued_where_kept(self, &request, now, late, kept);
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
        let decided = match (request.facts.phase, lists) {
            // Borrow the lists in place to avoid copying both into this arm.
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
                // Only sampling or issue needs the best rows behind a local placement.
                let unread = late.is_some() && !self.document.reads_best_rows();
                // Both admission paths write and issue in the same slot.
                let answer = &mut whole.insert((pair::unanswered(), later)).0;
                pair::decided(
                    self,
                    lists,
                    &mut request,
                    loads,
                    now,
                    |page| maker.token_key(page),
                    move || late?.hashed_whole(spec),
                    sends_to,
                    counted,
                    &lends,
                    unread,
                    // `late` carries the controller verdict, first-ask status and any returned
                    // ticket.
                    late,
                    answer,
                );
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

    /// Try only the indexed sticky-pin path ahead of `hold_ahead` for a ruled single request.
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
        // Check for a sticky-session binding and key before building `Request` so keyless
        // requests and non-session bindings skip an extra making on fallback.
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
        let now = Instant::now();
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

/// Issue on the calling thread. The guard ends even an undispatched lease on drop. Decisions don't
/// wait on engine locks, though they can wait for one-time list initialization and stages can
/// lock.
/// Decision and shadow panics count toward [`DecisionEngine::faults`]. Only the former loses the
/// live decision. See [`InProcess::unheard`] for event panics.
/// Only subscribed stages hear lease events, including retained issuing stages after reload.
/// Shadow counts belong to the spec in force.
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
        self.decode_decided(&self.in_force(), maker, (held, None), now)
    }
}

impl InProcess {
    /// Use the current spec or the one it holds for a named profile. A guard asks only with
    /// prefill held and decode chosen. Without pair lists decide over no workers. The guard keeps
    /// the original decode in that case.
    /// Placement can supply the first decode's load accounting key alongside the original
    /// decision. A guard call supplies no key.
    #[cfg_attr(not(test), inline(always))]
    fn decode_decided(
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
        self.caught(|| {
            let mut request = own.made(maker, false, false);
            Ok(match maker.workers() {
                WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                    let read = own.loads_read(maker);
                    let loads = read.snapshot();
                    let sends_to = |target: &_| maker.sends_to(target);
                    let counted = || maker.session_counted_under();
                    let spec = &own.document.spec;
                    let lends = |shadow| maker.shadow_ring(spec, shadow);
                    // Only copy the first decision when overriding its key for load accounting.
                    let (first, key) = held;
                    let keyed;
                    let lent = match key {
                        Some(hash) => {
                            keyed = pair::counted_as(first, &request.facts, hash);
                            &keyed
                        }
                        None => first,
                    };
                    pair::decided_again(
                        own,
                        &lists,
                        &mut request,
                        (first, lent),
                        loads,
                        now,
                        |page| maker.token_key(page),
                        // The decode asked again is hashed at its making.
                        overlap::no_list,
                        sends_to,
                        counted,
                        &lends,
                        // Its trace is its guard's, which may hand it out.
                        false,
                    )
                }
                _ => single::issued(own, single::over_none(own, &request), &request, now),
            })
        })
    }
}

impl DecisionEngine for InProcess {
    fn say(&self, _: GatewayId, held: &HeldDecision<'_>, said: Said, _: Instant) {
        // For leases issued under this spec, filter singles by event. Pair dispatch may carry
        // decode issue, so pass every pair event to lease handling if any lease event is heard.
        // Otherwise the lease can still serve deferred decode or encode.
        let kind = match said {
            Said::Dispatched(..) => EventKind::Dispatched,
            Said::Completed(_) => EventKind::Completed,
            Said::Released(..) => EventKind::Released,
        };
        let document = self.in_force();
        if held.lease.generation != document.tells_own() {
            self.told_older(&document, held, said);
        } else if match held.lease.side {
            Side::Single => document.takes(kind),
            _ => document.hears_leases(),
        } {
            self.told_in_line(&document, held, said);
        }
        // A single ends after guard drop and releases after its unsent unit ends, so live load may
        // have fallen.
        if held.lease.side == Side::Single
            && !matches!(said, Said::Dispatched(..))
            && self.reads_in_flight.load(Ordering::Acquire)
        {
            self.in_flight_released_at(&document, held.target.id, held.target.dp_rank);
        }
    }

    // The guard ends leases. After the first sweep, key reads skip table sweeps. Bound sent-prefix
    // cleanup and expire unused ticket turns. Wake each order because time alone sends no load
    // event. Offer room before removing listings that still owe it.
    fn sweep(&self, now: Instant) {
        self.sessions.sweep_due(self.clock.micros(now));
        self.affinity.sweep();
        self.admitted_swept(now);
        self.tickets.sweep(&*self.in_force(), now);
        self.listings.swept();
        #[cfg(feature = "follower")]
        self.asked_swept(now);
        // The controller reports these preemption counts only in its log.
        #[cfg(feature = "controller")]
        self.say_tries(now);
    }

    fn with_spec<R>(&self, read: impl FnOnce(&AppliedSpec) -> R) -> R {
        read(&self.in_force().spec)
    }

    // Match the index's block size learned from cache events. Fall back to the spec's size.
    fn prompt_hashes(
        &self,
        model: &str,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        seeds: HashSeeds,
    ) -> PromptHashes {
        let size = self.affinity.block_size(model);
        PromptHashes::under_document(&self.in_force().spec, size, tokens, text, seeds)
    }

    fn faults(&self) -> u64 {
        self.held.decisions.load(Ordering::Relaxed)
    }
}

/// Profile picks and random assignment must apply the same worker test.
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

/// `kept_nobody` receives the original pool only after a miss including any fallback.
/// `AHEAD` permits skipping that pass under [`Loaded::pick_ahead`]'s contract.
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
    // An exhaustive miss already rules out the whole pool.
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
/// decision. Hosts lend recorded lists. A pass returns no pick without records, leaving creation
/// to any whole decision that follows.
#[inline(always)]
fn rows_of(members: &PoolMembers) -> Option<&[Candidate]> {
    let rows = members.records.get()?.fixed();
    debug_assert_eq!(rows.len(), members.workers.len(), "one row a worker");
    Some(rows)
}

/// Check at one third of the list or more. After a publication change each worker check costs
/// about a quarter of a pass read, so checking the whole list pays off at that share.
const ASKS_ITS_LIST: usize = 3;

/// All workers must publish availability. A veto or absent state prevents assuming every subset
/// would pass eligibility. Below [`ASKS_ITS_LIST`]'s threshold, skip even the record lookup.
/// [`PoolRecords::stands`] can use a single load until a publication changes.
#[inline]
fn resting(members: &PoolMembers, places: usize) -> Option<&PoolRecords> {
    let workers = &members.workers;
    if places.saturating_mul(ASKS_ITS_LIST) < workers.len() {
        return None;
    }
    let records = members.records.get()?;
    if records.fixed().len() != workers.len() {
        return None;
    }
    records
        .stands(workers, smg_worker::runtime::published_word())
        .then_some(records)
}

/// Comparing positions for a cached key costs about four row folds. Fold small sets even for
/// positions borrowed from the list, which are cheaper to recognize.
const FOLDS_ITS_KEY: usize = 4;

/// At rest the key must match [`among_listed`]'s fold in position order without live worker reads
/// for the fold. [`PoolRecords::key_at`] can reuse it for all rows of one kind, as when only one
/// kind meets a demand. Fall back to the pass for empty or invalid sets, fewer than a third of the
/// list or a list that isn't at rest.
#[inline]
fn set_at_rest(members: &PoolMembers, places: &[u32]) -> Option<u64> {
    if places.is_empty() {
        return None;
    }
    let records = resting(members, places.len())?;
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

/// Only [`Loaded::pick_ahead`] can reuse a failed pass while the process publication word stands.
/// Read it before scanning so a concurrent change cannot make a miss look newer than it is. A
/// direct hit needn't read any rows.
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

/// Caller-owned lists have no records here. Use handle addresses as worker names.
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

/// Supply workers in list order. Fold only passing workers' names. For recorded rows use
/// [`RoundRobin::name_of`] so the same set shares one rotation across a refused turn's fallback, a
/// rule's subset and a whole decision.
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
    /// Reuse capacity across picks on this thread.
    static PASSED: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// The SplitMix64 finalizer: every bit of `z` moves every bit of the word.
const fn finalized(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A word drawn from a count: counts one apart give words far apart.
const fn mixed(count: u64) -> u64 {
    finalized(count.wrapping_mul(GOLDEN))
}

#[cfg(test)]
#[path = "../../tests/unit/engine/in_process/handed.rs"]
mod handed;

#[cfg(test)]
#[path = "../../tests/unit/engine/in_process/tests.rs"]
mod tests;
