//! The engine in its host's own process.
//!
//! The gateway keeps its workers where it keeps them with the classic
//! policies: its registry publishes one shared list of worker objects a
//! model at each membership change, and a worker's health and its vetoes
//! live on the worker object. The gateway's classic placement pass holds
//! the rules of a placement: which workers a request may take, what a retry
//! skips and what becomes of a pool no worker of which passes. This front
//! gives that pass its pick:
//!
//! - **Once a membership.** The gateway publishes each list with an empty
//!   cell beside it ([`ListCell`](lists::ListCell)) and lends
//!   the two together ([`LentList`]). The engine makes its value of the
//!   list into the cell at the list's first ask: the list's handle, the
//!   pool's own word and the list's records. The value stands for as long
//!   as that list does. Nothing of a worker's live state is copied.
//! - **Once a place.** The gateway builds one policy for each place it
//!   places for: a model and a phase. [`SpecHandle::place_for`] finds the
//!   place's profile by the bindings of the document the handle shows,
//!   there and at no request.
//! - **Once a request.** [`InProcess::pick`] asks for one pick over the
//!   pool, under that handle and a profile the engine picks by its picker
//!   alone ([`Place::Alone`]). The pick is the picker's own rule: a rotation
//!   turns the pool's own word and reads the worker the turn lands on, a
//!   scan reads the pool's workers in order up to the first that passes.
//!   Each read is the pass's own test of a worker: no row, no table, no
//!   request fact, no lock, and nothing allocated. A list nothing is kept
//!   of (a part of a pool, as the pass narrowed it) is passed over once
//!   ([`InProcess::pick_among`]).
//!
//! **A whole decision.** A gateway whose routers ask the engine for the
//! whole decision asks through [`Decides`], as it asks a controller's
//! engine: the binding, its rules and the profile, over the list its
//! request's maker hands ([`LendsLists::workers`]), with a lease the
//! request's guard holds to its end. The engine files no lease and keeps no
//! note of a request: the guard lends back what a later word needs
//! ([`HeldDecision`]). A single request is decided in [`single`], and a pair
//! in [`pair`], with its decode asked again behind its prefill. Where a
//! single's binding names a shadow, that profile decides after the whole
//! decision and its decision is counted ([`with_shadow`]). An encode
//! request is decided with its pair in [`encode`], over three lists
//! ([`InProcess::decide_encode_at`]).
//!
//! **A new document.** The engine takes a new document while it runs
//! ([`InProcess::apply`]). It holds the document in force as one value
//! and replaces it whole ([`document`]). A decision loads that value once,
//! at its entry, and ends under the document it began under.
//!
//! The engine keeps no worker list, no health and no count of requests in
//! flight. What it keeps is its stages' own: a rotation, and for the stages
//! that read who holds a prompt, the record of the prefixes it sent
//! ([`overlap`]).

mod admitted;
mod binding_labels;
mod budget;
mod by_canary;
mod call;
mod document;
pub(super) mod encode;
mod first_ask;
mod hold;
// The words that wait with a deciding thread: that of a charge, for a
// controller's filing and its count of a fault, and the amount that a
// limit under `count-only` lacked, for a controller's answer.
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
pub(crate) use put_out::GuardHold;
// The word of a host's wait that a controller's deciding thread says in its
// place, and the request that waits with that thread for its lease's filing.
// The test of an end with no byte sent is lent to the teller of a pair's
// words.
#[cfg(feature = "controller")]
pub(crate) use put_out::{consenting, sent_no_byte, take_offered, Consenting};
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
    any::Any,
    cell::{Cell, RefCell},
    fmt,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering},
        Arc, OnceLock,
    },
    time::Instant,
};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use smg_worker::{
    identity::basic::{GuardKept, Worker},
    load::state::LoadSnapshot,
    runtime::RoutingState,
};

pub use self::document::SpecHandle;
// The one type the crate's own cases hand their makers through.
#[cfg(test)]
use self::handed::Handed;
pub(crate) use self::loaded::Loaded;
// The count of a request that names its worker, for a controller's served
// decision: the one the one call counts by.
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
        admission::{booked, AheadState, FirstPass},
        release, AloneAsks, AloneProfile, Apart, Canary, Engine, Issuing, ModelTakers, NotAlone,
        OwnPicker, Picker, Place, PoolWord, ShadowRows,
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
    policies::round_robin::RoundRobin,
    store::GatewayId,
    tracking::{
        lease::{EventKind, LeaseId, Membership, Said, Side},
        placement::Followed,
        rank_credit::RankSend,
    },
};

/// How many documents the engines of this process took so far.
static APPLIED: AtomicU64 = AtomicU64::new(0);

/// The number of the next document an engine of this process takes: each
/// is drawn here, so no two applied documents share one.
fn next_applied() -> u64 {
    APPLIED.fetch_add(1, Ordering::Relaxed) + 1
}

/// The panics an engine's own catches held, one count a catch: a whole
/// decision's ([`DecisionEngine::faults`]), a word's to the stages
/// ([`InProcess::unheard`]) and a step's of the engine's own task
/// ([`InProcess::upkeep_faults`]).
///
/// An engine counts into counts of its own, for its life: a count
/// outlasts the document it rose under, and a decision still running
/// under a document that was replaced counts where the engine's host
/// reads.
#[derive(Debug, Default)]
pub(crate) struct HeldFaults {
    decisions: AtomicU64,
    words: AtomicU64,
    upkeep: AtomicU64,
}

impl HeldFaults {
    /// The three counts as one read answers them: the decisions', the
    /// words' and the task's steps'.
    pub(crate) fn read(&self) -> [u64; 3] {
        [&self.decisions, &self.words, &self.upkeep].map(|count| count.load(Ordering::Relaxed))
    }
}

/// The counter family a host publishes an engine's held panics under, one
/// series a kind ([`POLICY_FAULT_KINDS`]). A gateway's metrics endpoint and
/// a controller's publish this one family, so its name, its kinds and its
/// description ([`POLICY_FAULTS_HELP`]) are said here once.
pub const POLICY_FAULTS_TOTAL: &str = "smg_policy_faults_total";

/// The description of [`POLICY_FAULTS_TOTAL`], the same on every page that
/// publishes the family. It names the engine's own catches and no host's
/// detail: which words and which steps pass those catches is each host's
/// to say.
pub const POLICY_FAULTS_HELP: &str = "Panics Grand Central held under its own catches, by kind: \
    decision (a decision that panicked, a shadow's beside a live decision among them), event (a \
    stage at a word Grand Central told it), upkeep (a step of Grand Central's upkeep)";

/// The kinds of [`POLICY_FAULTS_TOTAL`], in the order of an engine's three
/// counts: the decisions that panicked ([`DecisionEngine::faults`]), the
/// words a stage did not hear ([`InProcess::unheard`]) and the steps of
/// the upkeep that panicked ([`InProcess::upkeep_faults`]).
pub const POLICY_FAULT_KINDS: [&str; 3] = ["decision", "event", "upkeep"];

/// The longest name of a profile that a request names, in bytes: what a
/// frame states of it (`DecideRequest.named_profile`). A document bounds
/// no profile's name, so the contract does. The frame's range reads the
/// bound here, and so does the read of the name a host's header states
/// ([`InProcess::named_profile`]).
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

/// The engine that decides in its host's own process.
///
/// Built once, at the gateway's start, from the document in force then. It
/// holds that document's stages and their state, and no worker. A later
/// document is put in force on the same engine ([`Self::apply`]).
#[derive(Debug)]
pub struct InProcess {
    /// What the engine holds of the document in force ([`InForce`]): the
    /// document, its number, what the engine reads of the document once,
    /// and the shadow decisions counted under it. Replaced whole where a
    /// new document is put in force ([`Self::apply`]). A decision reads it
    /// once, at its entry, through the reference its thread keeps
    /// ([`Self::in_force`]): the cell itself is read where a thread kept
    /// another document or none.
    document: Arc<ArcSwap<InForce>>,
    /// The number of the document in force ([`InForce::applied`]): what an
    /// entry compares with the number of the document its thread read
    /// last ([`Self::in_force`]). Written behind the document where a new
    /// one is put in force ([`Self::apply`]).
    applied: AtomicU64,
    /// Whether the document in force reads `sent.in_flight` in any admission
    /// load limit. Updated with `Ordering::Release` on [`Self::apply`] and
    /// read with `Ordering::Acquire` on guard paths so a reload enabling
    /// `sent.in_flight` is observed before its document and inactive policies
    /// pay one `Acquire` load.
    reads_in_flight: AtomicBool,
    /// Five words of the document in force, in one byte
    /// ([`InForce::words`]): its pairing ([`Self::pairing`]), whether it
    /// keeps a sample ([`Self::keeps_sample`]), whether a binding of it
    /// issues a session id ([`Self::issues_session_ids`]), whether one
    /// lets a request name its profile ([`Self::takes_profile_names`]) and
    /// whether a profile of it places by a ring ([`Self::needs_ring`]).
    /// Under the feature `follower` it holds a sixth, which the engine
    /// reads itself: whether the document may keep a request on a ticket
    /// of the host's own. Written behind the number where a document is
    /// put in force ([`Self::apply`]), and nowhere else: a host reads each
    /// word by one load.
    words: AtomicU8,
    /// Held while a change of membership is told and while a new document
    /// is put in force ([`Self::apply`]), so no word is told to a document
    /// that a new one is replacing. A host's word that it asks a controller
    /// is first said under it too (`Self::asks_a_controller`). No decision
    /// takes it. The asking call that says that word first waits for it,
    /// once in the engine's life.
    telling: Mutex<()>,
    /// The pools made so far: each draws the place its turns start at from
    /// its number.
    epochs: AtomicU64,
    /// The one clock of the engine's decisions: a decision's instant and a
    /// load report's sample instant are counted from its origin.
    clock: DecisionClock,
    /// The panics the engine's catches held ([`HeldFaults`]). Its
    /// decisions: how many whole decisions panicked, and how many shadow
    /// profiles did after a live decision that stood
    /// ([`DecisionEngine::faults`]). Its words: how many words of a lease
    /// and changes of membership panicked in a stage that heard them
    /// ([`Self::unheard`]). Its task's steps: a run of the upkeep, a step
    /// of the registry's follow, or a telling of load reports
    /// ([`Self::upkeep_faults`]). The engine's own, for its life.
    held: HeldFaults,
    /// The requests whose asked priority band stood over their tenant's
    /// cap (`tenants`), each counted once, at its first decision
    /// (`tenant_cut`). The engine's own, for its life: the count goes on
    /// across the documents put in force.
    band_cuts: AtomicU64,
    /// The documents the engine was handed, by what became of each
    /// ([`series::SpecApplies`]): put in force, its start's among them, or
    /// refused with the standing one kept. The engine's own, for its life:
    /// a scrape reads the two counts ([`Self::render_series`]).
    spec_applies: series::SpecApplies,
    /// Whether the engine's host asks a controller
    /// (`Self::asks_a_controller`, under the feature `follower`). Such a
    /// host hears no load report, and each document put in force is told
    /// so ahead of its store ([`Self::apply`]). Written under the
    /// telling's lock, behind the telling of the document in force. The
    /// engine's own, for its life: the word is never taken back.
    asks: AtomicBool,
    /// The count and the single pass before it survive changes of document.
    hosts: AtomicU32,
    first: FirstPass,
    /// The last lease id reserved. A pair's lease writes it, and a thread
    /// once for a run of its single requests' ids (`single::lease_id`):
    /// one atomic step, on cache lines of its own. It starts at the bit of
    /// a gateway's own ids ([`LeaseId::OWN`]), so an id the engine mints
    /// carries that bit until the word has stepped 2^63 past it: 2^57 runs
    /// of a thread's 64 ids at the least.
    leases: OwnWord,
    /// The session table, one for the engine's life: the pins of every key
    /// a sessions rule placed. The document's engine reads and writes it
    /// through a pointer ([`AppliedSpec::share_sessions`]), so a pin
    /// outlives the document it was made under. It has the host's shards
    /// whatever the first document rules: no table ever takes its place.
    sessions: Arc<SessionTable>,
    /// What the affinity stages read across decisions: the host's indexes
    /// of cache events, once it handed them, and the engine's record of the
    /// prefixes it sent, one a model ([`Self::affinity`]).
    affinity: Affinity,
    /// The host's load channel, once it handed it ([`Self::set_loads`]),
    /// and the newest snapshot the engine's own task keeps at hand
    /// ([`Self::run`]).
    loads: task::Loads,
    /// The host's worker registry, once it handed it
    /// ([`Self::set_registry`]): the engine's own task follows its events.
    members: membership::Handed,
    /// The host's worker lists, once it handed them ([`Self::set_lists`]):
    /// the engine's own task fills their cells ahead of their requests.
    lists: HandedLists,
    /// The tickets the document's admissions hold ([`tickets::Tickets`]):
    /// who waits, in what order, and whose turn has come. The engine's
    /// own, for its life: a ticket stays with the admission of its name
    /// across the documents put in force.
    tickets: Arc<tickets::Tickets>,
    /// Shared wakeup callback installed on `sent.in_flight` member observers
    /// registered with worker runtimes (holds weak refs to `document` and
    /// `tickets`, so no reference cycle exists).
    in_flight_wake: InFlightWakeFn,
    /// What the engine keeps of the requests it listed for an arrival to
    /// put out, by the number of each one's lease ([`put_out::Listings`]):
    /// a listing ends where its request's placement ends.
    listings: put_out::Listings,
    /// The requests placed in the controller's stead, for the engine's life.
    #[cfg(feature = "follower")]
    placed_by_host: series::PlacedByHost,
    /// The digest of the document in force, for a link that states it in each hello.
    #[cfg(feature = "follower")]
    digest: Arc<DigestInForce>,
    /// The sheds the engine answered, by reason and by name
    /// ([`sheds::Sheds`]). The engine's own, for its life: the counts go on
    /// across the documents put in force. One pointer, behind every other
    /// field: a request that is placed reads none of the table.
    sheds: Box<sheds::Sheds>,
}

/// The workers a request may be sent to, as its host lends them for one
/// decision: each list with the cell the host keeps beside it
/// ([`LentList`]). The engine asks a cell for
/// its own value of the list inside the decision, where it decides over
/// the list, under the document it decides under: a host holds no value of
/// a list and asks the engine for none. A plain single request that one
/// pick does not decide lends its list again behind its making, since a
/// maker may name its list while it makes the request: a cell the pick
/// asked is not asked again.
/// A list is the host's own: the host finds a target's worker at the
/// target's position in the list it lent, with no lookup by id.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub enum WorkerLists<'a> {
    /// The host hands no list.
    #[default]
    None,
    /// A single request's list, and the one list of a request of another
    /// phase that stands alone.
    Single(LentList<'a>),
    /// A pair's two lists, its prefills and its decodes, with the pair
    /// classes of their workers and the host's reads of its admission.
    Pair(pair::PairLists<'a>),
    /// An encode request's three lists: its pair's two and its encoders,
    /// with what the encode side reads of the workers beside their records
    /// ([`InProcess::decide_encode_at`]).
    /// The engine's other entries take no items: through them the three
    /// are the pair's two, for a request with no item and for a decode
    /// asked again. Such a decision does not read whether a decode takes
    /// images, so the encode entry declines a request that states the
    /// later decode where its decode is held to the ones that take images:
    /// by its demand, or by the preference of references beside an image
    /// or a video.
    Encode(EncodeLists<'a>),
}

/// A request's maker that lends the engine its host's lists. The crate
/// implements [`Decides`] on the engine for such a maker.
pub trait LendsLists: RequestMaker {
    /// The workers the request may be sent to, where its host holds them:
    /// the lists the decision's targets name by position
    /// ([`Target::position`](Target::position),
    /// [`Pair::decode_position`](super::decision::Pair::decode_position)).
    /// The engine decides over these and refuses a request that hands
    /// none.
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::None
    }
}

/// A request its host stated ahead lends no list.
impl LendsLists for Request<'_> {}

/// The document's word of a binding's shadow: the binding's position, and
/// how its shadow profile reads the live decision's affinity rows.
type ShadowWord = (u32, ShadowRows);

/// The document's word of the single place of a list's model
/// ([`Engine::alone_for`]): the profile one pick decides it by, or the one
/// whose decision reads no request made, and what the short path asks
/// ahead of that decision ([`AloneAsks`]).
type AloneWord = (AloneProfile, AloneAsks);

/// Whether a list's word says that one pick, which asks nothing of a
/// request, decides its model's single place ([`AloneAsks::Nothing`]).
/// Every other word, and none, leaves the request to a decision or to a
/// word asked ahead of one.
const fn picks_alone(word: Option<AloneWord>) -> bool {
    matches!(word, Some((_, AloneAsks::Nothing)))
}

/// What a list keeps of its first single request's model
/// ([`PoolMembers::alone_at`]): the model, the document's word of its
/// single place, the place of its binding in the document's order, and the
/// fingerprint of the model's name, which a key's session is made from
/// ([`PoolMembers::alone_for_key`]). Last, under a document that states a
/// request field, the bindings that model's single requests can take
/// ([`PoolMembers::alone_and_kept`]).
type AloneKept = (
    Box<str>,
    Option<AloneWord>,
    Option<u32>,
    ModelFingerprint,
    Option<ModelTakers>,
);

/// What a list keeps of its first asking under a document that asks a word
/// ahead of a decision ([`PoolMembers::reads_signal`]): the model and the
/// phase it was asked for, and the list's three words for a decision of
/// that model at that phase.
type AheadKept = (Box<str>, Phase, (bool, bool, bool));

/// A labelled place as a list keeps it ([`PoolMembers::labelled`]): its
/// profile, the place of the list's cut for its binding's mask, and the
/// kind of its profile's picker, which says how one pick is made among
/// the cut's workers.
type LabelledWord = (AloneProfile, u8, OwnPicker);

/// The document's word of the second profile a binding names.
#[derive(Clone, Copy, Debug)]
enum Second<'a> {
    /// The binding names no canary: its shadow's word, where it names one.
    Shadow(Option<ShadowWord>),
    /// The binding's canary as the document's engine holds it, and its
    /// shadow's word where it names one beside it: the shadow of the
    /// requests the canary leaves. Under a canary whose profile alone
    /// reads who holds a prompt it is the word of a request that is named
    /// its holders by the request ([`Engine::left_by`]).
    Canary(&'a Canary, Option<ShadowWord>),
}

/// Whether a single request of `model` made under `spec` states nothing
/// its whole decision reads beside its bare facts ([`Made::bare`]), at a
/// place whose stages and binding read no other
/// ([`AloneAsks::Bare`]). The stages' word and the binding's are the
/// engine's. Two things more are the document's. The binding reads no
/// source of a routing value, so a request made states no key: none is
/// counted, leased or named by its placement. And no single decision of
/// the document reads who holds a prompt, so the lookup that names a
/// request's holders, which reads the prompt's blocks, is asked of none
/// ([`single::decide`]).
fn bare_stands(spec: &AppliedSpec, model: &str) -> bool {
    spec.key_sources_by_lookup(model, Phase::Single).is_none() && !singles_read_holders(spec)
}

/// Whether a single decision of `spec` reads who holds a prompt: the
/// second thing a list's bare word asks of its document ([`bare_stands`]).
/// The draw of a request under the binding its own facts find asks the
/// same, once, where the document is put in force
/// ([`first_ask::FirstAsk::drawn_by_request`]). Under a binding that says
/// `override: allowed` the answer counts every profile of the document:
/// a request may name one that no single place names
/// (`Engine::allow_override`).
fn singles_read_holders(spec: &AppliedSpec) -> bool {
    spec.engine().needs_for_phase(Phase::Single).affinity
}

/// One pool of one model as the engine keeps it: the gateway's shared list
/// of worker objects and the pool's own word.
///
/// Made where a list's cell is filled ([`InProcess::members_of`]), from
/// a list the gateway's registry published, and kept in that cell beside
/// the list. It holds the list itself, not a copy: a worker's live facts
/// are read on the list's objects.
#[derive(Debug)]
pub(crate) struct PoolMembers {
    workers: Arc<[Arc<dyn Worker>]>,
    /// The pool's own word, for the picker that places over the pool by
    /// itself ([`InProcess::pick`]): a rotation counts its turns here.
    /// A single request's whole decision over the list lends it to its
    /// draw ([`PoolFacts::word`](super::view::PoolFacts::word)), so the
    /// pick and that draw turn the one rotation.
    rotation: OwnWord,
    /// How the list's last draws under a route's rule ended
    /// ([`Self::ruled_draw_behind`]): how many named no place in a row,
    /// how many of its next ruled requests are asked whole, and whether a
    /// rule that takes few of its workers sent a request to the list not
    /// long ago. A word of its own, as the rotation is: a request asked
    /// whole behind such a draw writes it.
    ruled_draws: OwnWord,
    /// What a whole decision reads of the list beside its workers' live
    /// state ([`Self::records`]): made with the value where a list's cell
    /// is filled ([`InProcess::pool_members_with_fixed_facts`]). A value
    /// a case makes without them ([`InProcess::pool_members`]) makes
    /// them at its first whole decision.
    records: OnceLock<PoolRecords>,
    /// The model and the phase the list was first asked for under a
    /// document that asks a word ahead of a decision, and the list's three
    /// words for a decision of that model at that phase. The first says
    /// whether it reads a named signal ([`Self::reads_signal`]): such a
    /// decision reads the list's signal cells beside its records. The
    /// second says whether a made single request is asked a word ahead
    /// ([`Self::asks_ahead`]). The third says whether a binding the
    /// model's requests can take names an admission that is on
    /// ([`Self::admits_ahead`]): an encode request reads it off its
    /// prefills' list. A single request's list is asked for the single
    /// phase, a pair's prefills for the prefill phase and its decodes for
    /// the decode phase.
    ahead: OnceLock<AheadKept>,
    /// The wires the list's workers are dialed on ([`Self::wires`]): read
    /// of their registrations at the first whole decision over the list.
    wires: OnceLock<WireModes>,
    /// The model of the list's first single request and what one pick
    /// decides of that model's single place ([`Self::alone`]). Beside
    /// them, the place of that model's binding in the document's order
    /// ([`Self::alone_at`]), and the bindings its requests can take where
    /// their own facts find them ([`Self::alone_and_kept`]).
    alone: OnceLock<AloneKept>,
    /// The model of the list's first single request that asked it, and
    /// that model's labelled place where it has one: the word of a place
    /// that is charged nothing ([`Self::labelled`]), then the word of one
    /// whose request is charged ahead of its pick
    /// ([`Self::labelled_charged`]).
    labelled: OnceLock<(Box<str>, [Option<LabelledWord>; 2])>,
    /// The model of the list's first single request that asked it, and
    /// the profile of that model's place whose draw is charged where it
    /// has one ([`Self::drawn_charged`]).
    drawn_charged: OnceLock<(Box<str>, Option<AloneProfile>)>,
    /// The model of the list's first whole decision under a document that
    /// names a shadow or a canary, whose binding names no canary, and the
    /// document's word of that model's shadow ([`Self::second`]). The word
    /// of a model whose requests are named their holders by the request
    /// stands in its place, and so does the word of a model one of whose
    /// bindings names a canary beside a request field
    /// ([`Engine::SECOND_BY_REQUEST`]), or a shadow there
    /// ([`Engine::SHADOW_BY_REQUEST`]).
    shadow: OnceLock<(Box<str>, Option<ShadowWord>)>,
    /// What a decision whose stages read affinity keeps of the list
    /// ([`Self::affinity`]): read at the list's first such decision, and by
    /// no other.
    affinity: PoolAffinity,
    /// The model of the list's first request under a document that turns
    /// an admission on, and that model's load limits where a binding of
    /// it names one ([`Self::load_limits`]): a word for each pool of a plan the
    /// list may stand in, since one list may be both of a pair's. The
    /// third is the word of a list that stands as the encoders of the plan
    /// `epd`.
    load_limits:
        [OnceLock<(Box<str>, admitted::LoadLimitsWord)>; super::framework::admission::POOLS],
    /// Whether the load limits of the list's first model read the encoders'
    /// pool, as the list's first ask found them ([`Self::load_limits`]): not
    /// asked yet, yes or no. An encode request reads it off its prefills'
    /// list ([`Self::may_gate_encoders`]).
    encoders_load_limit: AtomicU8,
    /// What the list says of the labelled pick of its single requests
    /// ([`Self::skips_labelled`]): nothing ([`LABELLED_UNSAID`]), that no
    /// request over it is asked one ([`LABELLED_SKIPPED`]), or that every
    /// request is asked ([`LABELLED_ASKED`]). The fill of the list's
    /// labelled word says the second ([`Self::labelled_first`]), and a
    /// request of another model than the list's first says the third
    /// ([`Self::alone_other`]).
    unlabelled: AtomicU8,
    /// Whether a pool that a load limit counts ever took one of this list's
    /// workers ([`Self::listed`]), in the lowest bit: a yes stands for as
    /// long as the list does. The bits above it hold the number of the
    /// admissions' set that a no was read under. Until the list is first
    /// asked the word is a no under a number that no set reaches
    /// ([`Self::LISTED_UNASKED`]).
    listed: AtomicU64,
}

/// A list's word of the labelled pick that says nothing: a single request
/// over it is asked, as before. It stands until a request asks, and behind
/// a first ask whose word names a labelled place.
const LABELLED_UNSAID: u8 = 0;
/// A list's word that no single request over it is asked a labelled pick:
/// the model of its first single request asked first, that model's single
/// place is no labelled one, and no request of another model came.
const LABELLED_SKIPPED: u8 = 1;
/// A list's word that every single request over it is asked: a request of
/// another model than the list's first came over it. It never turns back.
const LABELLED_ASKED: u8 = 2;

/// A word every pick over a pool writes, on cache lines of its own: what
/// stands beside it, in this value and in the gateway's snapshot that keeps
/// the value, is read by every request and written by none.
#[derive(Debug)]
#[repr(align(128))]
struct OwnWord(AtomicU64);

/// The half of a list's word of its ruled draws that counts the ruled
/// requests still asked whole ([`PoolMembers::ruled_draw_behind`]): the
/// low one. The high half counts the draws that named no place in a row
/// ([`RULED_OUTS_AT`]), and says above that count whether the list is
/// wary ([`RULED_WARY_AT`]).
const RULED_LEFT: u64 = (1 << RULED_OUTS_AT) - 1;
/// Where the count of ruled draws that named no place in a row stands in
/// that word: the eight bits from here ([`RULED_OUTS`]).
const RULED_OUTS_AT: u32 = 32;
/// That count's bits, once it is moved down.
const RULED_OUTS: u64 = 0xFF;
/// The most ruled draws a list counts as run out in a row. Behind so many
/// the shortest list a draw is asked of is asked whole for fifteen ruled
/// requests, so a rule whose draws all run out pays one draw in sixteen
/// requests there.
const RULED_OUTS_MOST: u64 = 4;
/// The size of the shortest list a draw is asked of under a route's rule,
/// as a power of two ([`super::framework::DRAW_FROM`]): what a longer
/// list's wait is counted from ([`PoolMembers::ruled_draw_out`]).
const RULED_SHORTEST: u32 = super::framework::DRAW_FROM.ilog2();
/// Where a list's wariness stands in its word of ruled draws, above the
/// count of draws: zero where the list is not wary
/// ([`PoolMembers::ruled_draw_behind`]).
const RULED_WARY_AT: u32 = 40;
/// What a list's wariness is set to where a rule that takes few of its
/// workers sent a request to the list ([`PoolMembers::ruled_draw_out`]).
const RULED_WARY_MOST: u64 = 15;
/// The bits of a draw's seed that say whether its answer counts a wary
/// list's wariness one down: all clear, at one answer in 256
/// ([`PoolMembers::ruled_draw_answered`]). So a list stays wary for about
/// 3,800 answered draws behind the last request of such a rule, and its
/// word is written at one of them in 256.
const RULED_WARY_STEP: u64 = 0xFF;
/// The share of the shortest list's workers under which a rule takes few
/// of them, as a power of two: one in eight
/// ([`PoolMembers::ruled_draw_out`]).
const RULED_FEW: u32 = 3;

/// What a ruled request does ahead of its draw, under a list's word that
/// keeps something of its last ruled draws
/// ([`PoolMembers::ruled_draw_behind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuledBehind {
    /// The draw is made.
    Draw,
    /// The request is one of those the list is asked whole for: no draw
    /// is tried.
    Whole,
    /// The list is wary, and the workers asked first turned the request
    /// away: no draw is tried, and the request's end is told the list
    /// ([`PoolMembers::ruled_draw_out`]).
    TurnedAway,
}

impl PoolMembers {
    /// The workers of the pool: the list the value was made from.
    #[must_use]
    pub fn workers(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.workers
    }

    /// The list's word of how its last draws under a route's rule ended,
    /// as it reads (`place::single::drawn_under_rule`). Zero where it
    /// keeps nothing of them: the request's draw is made at once, and a
    /// draw that answers then writes nothing. Under any other word the
    /// request asks what it does ahead of its draw
    /// ([`Self::ruled_draw_behind`]).
    ///
    /// The word is the list's and no rule's: two rules over one list
    /// share it. It steers what a request costs and nothing of its
    /// answer: by either road the request is placed among its rule's
    /// workers, by one rule. No request waits for another's word: two
    /// requests may both draw where one draw was due.
    fn ruled_draw_word(&self) -> u64 {
        self.ruled_draws.0.load(Ordering::Relaxed)
    }

    /// What a ruled request does ahead of its draw under `word`, the
    /// list's word where it keeps something of its last ruled draws
    /// ([`Self::ruled_draw_word`]).
    ///
    /// A draw that runs out is paid beside the list its request then
    /// asks, so a rule that takes few workers would pay both at every
    /// request. Behind one such draw the list's next ruled request is
    /// asked whole. Behind two in a row its next three are, then seven,
    /// then fifteen ([`RULED_OUTS_MOST`]), and a draw that answers ends
    /// it. A rule whose draws all run out so pays one draw in sixteen
    /// requests. A longer list waits later and less
    /// ([`Self::ruled_draw_out`]). A request the list is asked whole for
    /// is counted here, by one store.
    ///
    /// That wait is ended by any rule's draw that answers. So on a list
    /// whose requests state two rules, one that takes most workers would
    /// keep ending it, and each request of one that takes few would draw
    /// and run out. A list such a rule sent a request to is therefore
    /// wary for a while ([`RULED_WARY_AT`]). Its ruled requests are asked
    /// `most_take` ahead of a draw: whether the rule takes most of three
    /// workers drawn at random, by the two asked first where they agree.
    /// A request they turn away tries no draw. One they pass draws as
    /// before, so a rule that takes most workers pays two calls of its
    /// rule more on such a list, and one that takes few pays those calls
    /// in place of a draw that runs out.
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

    /// The end of a draw under a route's rule that named a place, under
    /// a `word` that kept something ([`Self::ruled_draw_word`]): it ends
    /// the list's count of draws that named no place, and its wait. A
    /// wary list stays wary. One answer in 256 counts its wariness one
    /// down, by the bits of the draw's `seed` ([`RULED_WARY_STEP`]): so
    /// the word of a list that stays wary is written at few of its
    /// requests, and the list forgets a rule that comes no more.
    fn ruled_draw_answered(&self, word: u64, seed: u64) {
        let wary = word >> RULED_WARY_AT;
        let wary = wary.saturating_sub(u64::from(seed & RULED_WARY_STEP == 0));
        let ended = wary << RULED_WARY_AT;
        if ended != word {
            self.ruled_draws.0.store(ended, Ordering::Relaxed);
        }
    }

    /// The end of a ruled request that was sent to the list behind a
    /// draw that named no place, or behind the workers a wary list asked
    /// first (`asked_first`, [`Self::ruled_draw_behind`]). `taken` is how
    /// many workers of the list its rule takes, where the list's answer
    /// says it: the places the call was held to, and none for a rule
    /// that shed its request. The word is read again here: the request
    /// that was sent to the list wrote nothing of it.
    ///
    /// A draw that names no place counts one more, to
    /// [`RULED_OUTS_MOST`] at the most, and the list is asked whole for
    /// one ruled request less than two to that power: one, three, seven,
    /// fifteen.
    ///
    /// A longer list waits later and less. What a draw that runs out
    /// costs does not grow with the list, and what asking the list costs
    /// does, so the same draws weigh less on a longer list. For each four
    /// times the workers of the shortest list a draw is asked of
    /// ([`RULED_SHORTEST`]), the count stands one lower in that power. So
    /// a list of 64 workers bears one draw run out before it waits, and
    /// is asked whole for seven requests at the most. One of 256 bears
    /// two and waits three, and from 4,096 workers on no list waits.
    ///
    /// A request the workers asked first turned away paid no draw, so it
    /// counts one lower again: the shortest list waits behind the second
    /// such request in a row, and for seven requests at the most.
    ///
    /// A rule that takes few workers makes the list wary
    /// ([`RULED_WARY_MOST`]): one worker in eight of the shortest list or
    /// fewer ([`RULED_FEW`]), and half that share for each four times its
    /// workers. Under such a rule a draw costs more than it saves. A rule
    /// that takes more leaves the list as wary as it stood: its draw ran
    /// out by chance. Where the workers asked first turned its request
    /// away, nothing is counted of it.
    ///
    /// A list the draw is not asked of, one that holds an engine's ranks,
    /// reads as one whose draws run out.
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

    /// The list's records under the document `spec`, on `clock`: the half
    /// of each worker's record that no request changes, the pool's engines
    /// and its number ([`PoolRecords`]). Made with the value where a cell's
    /// fill makes it
    /// ([`InProcess::pool_members_with_fixed_facts`]), and else at the
    /// first call; kept for as long as the list stands, and every later
    /// call is one read. No live value of a worker is kept in them.
    #[must_use]
    pub fn records(&self, spec: &AppliedSpec, clock: &DecisionClock) -> &PoolRecords {
        self.records
            .get_or_init(|| PoolRecords::new(&self.workers, spec, clock))
    }

    /// How many times the list's reports were converted so far
    /// ([`PoolRecords::conversions`]): zero for a list no decision made
    /// records of. It makes none: what a bench counts against the snapshots
    /// published, over a list its engine decides.
    #[must_use]
    pub fn conversions(&self) -> u64 {
        self.records.get().map_or(0, PoolRecords::conversions)
    }

    /// Every wire a worker of the list is dialed on, as the workers'
    /// registrations state it: read once a list, at the first call. A
    /// request that dials each of them may be sent to any worker of the
    /// list. A host hands a whole decision such a list
    /// ([`LendsLists::workers`]): the pool of its request's route, or a
    /// list of its own for a request held to one wire.
    #[must_use]
    pub fn wires(&self) -> WireModes {
        *self.wires.get_or_init(|| {
            self.workers.iter().fold(WireModes::NONE, |wires, worker| {
                wires.union(WireModes::from(*worker.connection_mode()))
            })
        })
    }

    /// What a decision whose stages read affinity keeps of the list: each
    /// worker's number in its model's index of cache events and the list's
    /// warming rows, as a ruling read again once a second, and once the
    /// index handed a number on to another worker ([`PoolAffinity`]). A
    /// caller that asks a whole decision of its own
    /// over the list's records hands it to [`overlap::decide`], as a single
    /// request's decision here does.
    #[must_use]
    pub fn affinity(&self) -> &PoolAffinity {
        &self.affinity
    }

    /// The profile one pick decides a single request of `model` by over
    /// this list, and what the short path asks the request's maker ahead
    /// of that pick ([`Engine::alone_for`]). The pick is every such
    /// request's under a binding that names no sessions rule, no shadow and
    /// no canary ([`Place::Alone`]). It is a request's with no key under a
    /// sessions rule whose assignment makes that pick or that places no
    /// request without a key, and under a hash
    /// ring keyed by a key's own text, which ranks no row for it. `None`
    /// where the place's decision asks more than one pick and reads a
    /// request made: at a place whose decision reads of a request its seed
    /// and the instant alone the word is that no pick decides and no
    /// request is made ([`AloneAsks::Bare`]), under a document that leaves
    /// a request made of such a place nothing more to state
    /// ([`bare_stands`]). At a place that one pick decides but for the
    /// charge of its binding's admission the word names the profile and
    /// that charge ([`AloneAsks::Charged`]): the list keeps no second word
    /// for it. Found once a list, for the model of its first
    /// request: a gateway's list is one model's. Another model's request is
    /// answered by the document at its call.
    ///
    /// A model whose first binding asks a fact of the request has no word
    /// here: its requests have no one profile. Under a document that draws
    /// each single place but for its match, the placing call finds a plain
    /// request's profile by the request's own facts, behind this word's
    /// `None` (`place::drawn_ahead`). So it does under a document that
    /// picks each single place but for its match
    /// (`place::picked_by_request`).
    fn alone(&self, spec: &AppliedSpec, model: &str) -> Option<AloneWord> {
        self.alone_at(spec, model).0
    }

    /// [`Self::alone`], and beside it the place of the model's binding in
    /// the document's order, where the list keeps it: `None` where the
    /// list's word is of another model, and where the model has no
    /// binding. The short path asks a request's key by that place where it
    /// holds no maker of the request ([`single::alone_by`]): the sources
    /// are the binding's, and a request of the list's model finds its
    /// binding no second time. A caller that is handed no place finds the
    /// binding by the model.
    ///
    /// A request of the list's model reads what the list keeps, and
    /// nothing is built for the two roads beside that read: the list's
    /// first request ([`Self::alone_keep`]) and a request of another model
    /// ([`Self::alone_found`]) each stand out of line.
    #[inline]
    fn alone_at(&self, spec: &AppliedSpec, model: &str) -> (Option<AloneWord>, Option<u32>) {
        let (alone, at, _) = self.alone_for_key(spec, model);
        (alone, at)
    }

    /// [`Self::alone_at`] for a request that states a key, and beside its
    /// two answers the fingerprint of the model's name, which the list
    /// keeps with its word: a key's session is made from it
    /// ([`session_of_key`]), so the follow of a pin hashes no name for a
    /// request of the list's model. [`ModelFingerprint::NONE`] for a
    /// request of another model: its caller fingerprints that name.
    #[inline]
    fn alone_for_key(
        &self,
        spec: &AppliedSpec,
        model: &str,
    ) -> (Option<AloneWord>, Option<u32>, ModelFingerprint) {
        let (named, alone, at, fingerprint, _) = match self.alone.get() {
            Some(kept) => kept,
            None => self.alone_keep(spec, model),
        };
        if **named == *model {
            (*alone, *at, *fingerprint)
        } else {
            (self.alone_other(spec, model), None, ModelFingerprint::NONE)
        }
    }

    /// [`Self::alone`], and beside it what the list keeps of its first
    /// model where `model` is that model: one read of what the list keeps
    /// and one compare of the model's name answer both. `None` beside
    /// the word of another model.
    ///
    /// The placing call asks it where a plain request's binding is found
    /// by the request's own facts, behind a word that names no profile
    /// (`place::found_by_request`). What the list keeps then holds the
    /// bindings its model's single requests can take
    /// ([`Engine::takers_of`]), and a request of the list's model is
    /// asked by those and by no other.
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

    /// Whether a single request over the list is asked no labelled pick:
    /// the list's first model asked first and its single place is no
    /// labelled one, charged or not ([`Self::labelled_first`]), and every
    /// single request over the list so far was of that model. One read of
    /// what stands: no name is compared. The labelled pick asks it ahead
    /// of its word ([`single::labelled`]), so behind the list's first
    /// request that asked, a request made for another cause reads no word
    /// of that pick and compares no name for it. That first request reads
    /// the word and the list keeps it, as it always did. The charged pick
    /// behind it reads its own word, as before
    /// ([`place::labelled_made`]).
    #[inline]
    fn skips_labelled(&self) -> bool {
        self.unlabelled.load(Ordering::Relaxed) == LABELLED_SKIPPED
    }

    /// [`Self::alone`] as the list keeps it, where it keeps the word of
    /// `model`: a read of what stands, which asks the document nothing and
    /// keeps nothing. `None` where the list keeps no word yet, and where
    /// its word is another model's: [`Self::alone`] answers both.
    #[inline]
    fn alone_kept(&self, model: &str) -> Option<Option<AloneWord>> {
        let (named, alone, ..) = self.alone.get()?;
        (**named == *model).then_some(*alone)
    }

    /// The word the list keeps of its first model's single place
    /// ([`Self::alone`]), whatever model a request is of: one read of what
    /// stands. No name is compared, the document is asked nothing and
    /// nothing is kept. `None` where the list keeps no word yet.
    ///
    /// The placing call asks it ahead of a hold to the workers that meet a
    /// demand (`place::single::demand::unmet`).
    /// A gateway's list is one model's, so
    /// a word that names no place the rotation picks at alone says there
    /// that no pick would follow such a hold. A request of another model
    /// than the list's reads the same word, and is handed to its decision,
    /// as it was.
    #[inline]
    fn alone_of_first(&self) -> Option<Option<AloneWord>> {
        self.alone.get().map(|(_, alone, ..)| *alone)
    }

    /// Whether the list keeps a word, of whatever model, that names no
    /// pick which decides that model's single place by itself
    /// ([`picks_alone`]). One read of what stands: no name is compared and
    /// nothing is called. The placing call asks it ahead of everything
    /// else under a document that asks first for a place that owes its
    /// send (`place::owing_ahead`), and the request's model is compared
    /// behind it (`place::behind_word`). False where the list keeps no
    /// word yet.
    #[inline]
    fn keeps_no_pick(&self) -> bool {
        self.alone
            .get()
            .is_some_and(|(_, alone, ..)| !picks_alone(*alone))
    }

    /// The document's word of the single place of `model`, asked of the
    /// document: what [`Self::alone`] answers where the list keeps no word
    /// of that model. Out of line: a gateway's list is one model's.
    #[cold]
    #[inline(never)]
    fn alone_found(spec: &AppliedSpec, model: &str) -> Option<AloneWord> {
        let word = spec.engine().alone_for(model, Phase::Single)?;
        (word.1 != AloneAsks::Bare || bare_stands(spec, model)).then_some(word)
    }

    /// [`Self::alone_found`] for a request of another model than the
    /// list's first. Its place may be a labelled one, so the list's word
    /// that no request over it is asked a labelled pick ends here, for
    /// good ([`LABELLED_ASKED`]). A request that reads the word said
    /// already writes nothing: the first such requests alone write the
    /// list's line, and every later one reads it. Out of line, as that
    /// lookup is.
    #[cold]
    #[inline(never)]
    fn alone_other(&self, spec: &AppliedSpec, model: &str) -> Option<AloneWord> {
        if self.unlabelled.load(Ordering::Relaxed) != LABELLED_ASKED {
            self.unlabelled.store(LABELLED_ASKED, Ordering::Relaxed);
        }
        Self::alone_found(spec, model)
    }

    /// Keeps the word of `model` for the list, with the place of the
    /// model's binding and the fingerprint of the model's name: asked once
    /// a list, at its first single request ([`Self::alone_at`]).
    #[cold]
    #[inline(never)]
    fn alone_keep(&self, spec: &AppliedSpec, model: &str) -> &AloneKept {
        self.alone.get_or_init(|| {
            let at = spec.engine().binding_position(model, Phase::Single);
            let word = Self::alone_found(spec, model);
            let takers = spec.engine().takers_of(model, Phase::Single);
            (model.into(), word, at, ModelFingerprint::of(model), takers)
        })
    }

    /// The labelled place of a single request of `model` over this list
    /// ([`Engine::labelled_for`]): its profile, the place of its
    /// binding's mask among the document's masks, which is the place of
    /// the list's cut for it ([`PoolRecords::cut_at`]), and the kind of
    /// its profile's picker. `None` at a place whose request is charged
    /// ahead of its pick: that word is kept apart
    /// ([`Self::labelled_charged`]), so this one's reader tests nothing
    /// more. Found once a list,
    /// for the model of the first request that asks, as [`Self::alone`]
    /// is. Asked under a document that names such a place alone
    /// ([`InForce::picks_labelled`]), behind a short path that named no
    /// pick ([`single::labelled`]).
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

    /// [`Self::labelled`] for a labelled place whose request is charged
    /// ahead of its pick, in the limits of its binding's admission. Asked
    /// under a document that names such a place
    /// ([`first_ask::FirstAsk::charges_labelled`]), behind a labelled pick that named
    /// nobody ([`place::labelled_made`]).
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

    /// The labelled word that the list keeps, found at the first request
    /// that asks it, for that request's `model`: what [`Self::labelled`]
    /// and [`Self::labelled_charged`] keep, as they always did.
    ///
    /// It says one thing more. Where that model is the list's first, its
    /// place is no labelled one, charged or not, and no request of another
    /// model came over the list, no request over the list is asked a
    /// labelled pick from here ([`Self::skips_labelled`]): each would be
    /// answered this word, which names nobody. A request of another model
    /// ends that for good ([`Self::alone_other`]), and one that came
    /// already keeps it from being said at all.
    ///
    /// Out of line and cold: asked once a list.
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
            // Said only where nothing was said yet: a request of another
            // model that came first has ended it, and it stays ended.
            let (unsaid, skipped) = (LABELLED_UNSAID, LABELLED_SKIPPED);
            let relaxed = Ordering::Relaxed;
            let _ = self
                .unlabelled
                .compare_exchange(unsaid, skipped, relaxed, relaxed);
        }
        (model.into(), found)
    }

    /// The document's word of the labelled place of `model`
    /// ([`Engine::labelled_for`]) as a list keeps it: first where the
    /// request is charged nothing, second where it is charged ahead of
    /// its pick. One of the two is `None`.
    fn labelled_found(spec: &AppliedSpec, model: &str) -> [Option<LabelledWord>; 2] {
        let word = spec.engine().labelled_for(model, Phase::Single);
        let kept = |charged: bool| {
            let (profile, at, by, _) = word.filter(|word| word.3 == charged)?;
            Some((profile, at, by))
        };
        [kept(false), kept(true)]
    }

    /// The profile of the place of a single request of `model` over this
    /// list whose draw is charged ([`Engine::drawn_charged_for`]), under a
    /// document that leaves a request made of such a place nothing more
    /// to state, as the list's bare word asks ([`bare_stands`]). Found
    /// once a list, for the model of the first request that asks, as
    /// [`Self::alone`] is. Asked under a document that names such a place
    /// ([`first_ask::FirstAsk::draws_charged`]), behind a bare word that named no
    /// profile (`place::drawn_ahead`).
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

    /// What the document says of the second profile of a request of
    /// `model` that stands alone at `phase` ([`Second`]): its binding's
    /// shadow word, or its canary with the shadow's word where the binding
    /// names both. A single request's word is found once a list where its
    /// binding names no canary, as [`Self::alone`] is: a request of the
    /// list's model pays no second read of its binding. A binding matches
    /// by phase, so a request of another phase asks the document each
    /// time.
    ///
    /// The list keeps no word of the one binding that takes a model whole
    /// and names a canary: such a request asks the document each time. So
    /// a binding's word that stands says "no canary" by standing, and a
    /// request under a document that names none runs what it ran before a
    /// binding could name one. The one word a list keeps of a canary is a
    /// model's, the second one below.
    ///
    /// Under a document a binding of which matches by a fact of the
    /// request, the word of a model whose requests are named their holders
    /// by the request stands in a shadow's place
    /// ([`Engine::list_word_at`]): each request of it then asks its own
    /// word where a shadowed one is decided ([`with_shadow::decide`]). So
    /// does the word of a model one of whose bindings names a canary
    /// there ([`Engine::SECOND_BY_REQUEST`]): each request of it asks the
    /// canary of its own binding. And so does the word of a model one of
    /// whose bindings names a shadow there ([`Engine::SHADOW_BY_REQUEST`]):
    /// each request of it asks the canary and the shadow of its own
    /// binding, found once.
    ///
    /// Under a binding whose canary profile alone reads who holds a
    /// prompt, the first of those words stands in the place of the
    /// canary's shadow ([`Engine::left_by`]). A request the canary leaves
    /// is so decided by its own word, where a shadowed one is: the
    /// binding's own profile reads no holder, and the request is named
    /// none.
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
    /// The engine of `spec`, the document in force, handed nothing of its
    /// caller's data. A program has its engine by [`Self::start`], which
    /// builds it here and makes every hand-over.
    #[must_use]
    pub fn new(mut spec: AppliedSpec) -> Self {
        // The table takes the document's two times where the document's
        // engine takes the pointer.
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
        Self {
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
            leases: OwnWord(AtomicU64::new(LeaseId::OWN)),
            sessions,
            affinity: Affinity::default(),
            loads: task::Loads::default(),
            members: membership::Handed::default(),
            lists: HandedLists::default(),
            #[cfg(feature = "follower")]
            placed_by_host: series::PlacedByHost::default(),
            #[cfg(feature = "follower")]
            digest,
            sheds: sheds::Sheds::new(),
        }
    }

    /// [`Self::new`] on the clock of a host that reads one of its own, as
    /// a store does: the engine's clock starts at `origin`, the host's. An
    /// instant then reads alike on the engine's clock and on the host's,
    /// so a lease the host dates is read by a stage on the clock it was
    /// written on.
    #[must_use]
    pub(crate) fn with_origin(spec: AppliedSpec, origin: Instant) -> Self {
        Self {
            clock: DecisionClock::from_origin(origin),
            ..Self::new(spec)
        }
    }

    /// The three counts of the panics the engine held, as one read answers
    /// them ([`HeldFaults::read`]): the decisions', the words' and the
    /// task's steps'. A store reads them of its one engine.
    #[must_use]
    pub(crate) fn held_faults(&self) -> [u64; 3] {
        self.held.read()
    }

    /// What the engine keeps for its affinity stages: the gateway hands its
    /// indexes of cache events here, once, at its start
    /// ([`Affinity::set_indexes`]), and reads the record's own count
    /// ([`Affinity::left_out`]).
    #[must_use]
    pub fn affinity(&self) -> &Affinity {
        &self.affinity
    }

    /// The worker at `address` was removed from its host's registry, and so
    /// from every pool: the records of sent prefixes forget it, so no later
    /// request is named a worker that is gone, and the document's stages
    /// are told ([`Membership::Removed`]). Both name the worker by the
    /// fingerprint of its address: the id every decision knew it by, where
    /// its program states none ([`FixedFacts::id`]). A stage that keeps a
    /// range, a count or a credit of the worker drops it. A dispatch said
    /// behind the leave enters its rank in a count of sends again, until a
    /// join of the id drops it ([`Self::joined`]). The
    /// session table is not told: a leave takes no pin away, so a
    /// session's pin stands on a worker that is gone until the session's
    /// idle time or two other workers end it, and is a routable pin again
    /// once the worker is back.
    ///
    /// A host says it at a removal, where it tells its classic policies,
    /// and not where a worker leaves one model's pool or its object is
    /// replaced at its address: both leave the worker standing. A host
    /// that hands its registry says it nowhere ([`Self::set_registry`]),
    /// and a program that states ids of its own hands it: this call names
    /// a worker by its address alone.
    ///
    /// In the records a worker none of them holds costs one lookup a model.
    /// Every stage is told whatever the records hold, and one that keeps a
    /// state of workers takes its lock or copies its table for it: the call
    /// belongs at a change of membership, off a request's path.
    ///
    /// A worker and one registered at its address behind its removal share
    /// one id. A host says this first and [`Self::joined`] behind it: said
    /// the other way round, the worker that serves is left told gone.
    pub fn forget(&self, address: &str) {
        self.left(WorkerId::from_address(address));
    }

    /// The worker at `address` joined: the document's stages are told
    /// ([`Membership::Added`]) under the fingerprint of its address, the id
    /// every decision names the worker by where its program states none
    /// ([`FixedFacts::id`]). A stage that keeps a pruned worker out for a
    /// while lists a worker back at the address it left at once. A host
    /// says it at a registration, where it tells its classic policies. A
    /// host that hands its registry says it nowhere
    /// ([`Self::set_registry`]).
    ///
    /// A count of sends drops what it holds under the id: a dispatch said
    /// behind the id's removal, and with it a send to this worker said
    /// ahead of this word.
    pub fn joined(&self, address: &str) {
        self.came(WorkerId::from_address(address));
    }

    /// A removal by the worker's id: what [`Self::forget`] says.
    fn left(&self, id: WorkerId) {
        self.tell(&Membership::Removed(id));
    }

    /// A join by the worker's id: what [`Self::joined`] says.
    fn came(&self, id: WorkerId) {
        self.tell(&Membership::Added(id));
    }

    /// Tells the stages of the document in force one change of membership,
    /// on the calling thread ([`Self::told`]). It holds the telling's lock
    /// for the word: a new document is put in force between two words and
    /// never during one ([`Self::apply`]).
    fn tell(&self, change: &Membership<'_>) {
        let _held = self.telling.lock();
        self.told(self.document.load().spec.engine(), change);
    }

    /// Tells the stages of `engine` one change of membership, and not
    /// the session table. The records of sent prefixes hear it first
    /// ([`Self::hears`]). A stage that panics at it is held and counted
    /// ([`Self::word_caught`]): the registration or the removal goes on.
    /// Its caller holds the telling's lock. A decision takes that lock
    /// nowhere.
    fn told(&self, engine: &Engine, change: &Membership<'_>) {
        self.hears(engine, change, |engine, now| {
            self.word_caught(|| engine.membership_stages_at(change, now));
        });
    }

    /// One word to the document's stages, `tell`, under a catch of its own:
    /// what the word answers, and `None` where a stage panicked at it. The
    /// panic is held here and counted ([`Self::unheard`]). The stages behind
    /// the one that panicked do not hear the word, and what the word is of
    /// goes on: a request, a registration, a removal or an apply.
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

    /// One word of a lease, `said` of the decision `held`, told to those
    /// who hear it under a catch of its own ([`Self::word_caught`]).
    /// `issuing` is what hears at the engine that issued the lease: the
    /// engine in force for a lease of its own generation, and for an older
    /// one what the document kept of the stages that stood by then
    /// ([`InForce::stood_at`]). `sends` is the engine in force, whose
    /// counts of sends take a dispatch.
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

    /// A send that no lease states: the send of a placement that owes it
    /// under no lease ([`Placement::sent`](crate::tracking::Placement::sent)).
    /// Every count of sends of the document in force takes it, as each
    /// takes a lease's dispatch whatever document decided the request
    /// ([`DecisionEngine::say`]), under the catch of a word
    /// ([`Self::word_caught`]). No lease is lent back and no stage is
    /// asked what it takes: the placement owes its send so only where a
    /// count alone took a lease's word when it was decided
    /// ([`lease_events::sent_of_host`]).
    ///
    /// `send` states the send. It is handed first what the send's end
    /// states of that document ([`InForce::ends_unleased`]), which the
    /// placement keeps for its end ([`Self::sent_ended`]): the document is
    /// read once for both words.
    pub(crate) fn sent(&self, send: impl FnOnce(u32) -> RankSend) {
        let document = self.in_force();
        let sent = send(document.ends_unleased);
        self.word_caught(|| {
            lease_events::sent_of_host(document.spec.engine(), sent);
            if self.reads_in_flight.load(Ordering::Acquire) {
                self.wake_owed(&document);
            }
        });
    }

    /// The end of a send that no lease states: the request of a placement
    /// that owed its send ended, by its end's word or with its placement
    /// ([`Placement::ended`](crate::tracking::Placement::ended)). `ends` is
    /// what the placement's send took of the document that counted it
    /// ([`Self::sent`]). Where that document still stands, each of its
    /// counts of sends is told the end, as each is told the end of a
    /// lease's send ([`lease_events::sent_ended_of_host`]), under the
    /// catch of a word ([`Self::word_caught`]). A send that an earlier
    /// document counted ends no count of sends, and counts to its worker's
    /// next report: a count reckons an end by a generation, and such a
    /// placement keeps none. Where the document in force reads
    /// `sent.in_flight`, every end still rejudges the worker's live
    /// `sent.in_flight` members and wakes owed tickets.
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

    /// A dispatch that no lease states: the send of a placement that
    /// followed its key's settled pin with no request made
    /// ([`Placement::sent`](crate::tracking::Placement::sent)). The session
    /// table hears what a lease's dispatch tells it
    /// ([`Engine::dispatched_table`]): the key was served on the pin's
    /// worker, under a decision of the follow's instant that took the pin
    /// ([`SessionTable::followed_sent`]). It hears it under the catch of a
    /// word ([`Self::word_caught`]), from the table every engine of this
    /// door shares, whatever document is in force by then.
    pub(crate) fn pin_sent(&self, sent: Followed) {
        let table = &self.sessions;
        self.word_caught(|| table.followed_sent(sent.key, sent.worker, sent.at_micros));
    }

    /// Moves a single booking's unsent `sent.in_flight` unit under `key` into
    /// the primary `WorkerLoadGuard` that `make_guard` makes, in one transfer
    /// that no `sent.in_flight` read sees half of, where an admission in force
    /// reads `sent.in_flight`. The other members of the guard's worker
    /// (`target`) are judged by the guard at once. One `Acquire` load (paired
    /// with the `Release` stores in [`Self::apply`]) where no admission reads
    /// `sent.in_flight`.
    ///
    /// With `is_ahead`, answers the pairing that a
    /// [`Placed::ahead`](crate::tracking::Placed::ahead) guard keeps.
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

    /// The primary worker load guard was acquired on `(worker, rank)` for a
    /// single placement ahead of telling the dispatch. Tracks the guard on any
    /// active preemption listing whose room reads `sent.in_flight` so lookahead
    /// and eviction handoff follow the guard's real lifetime independently of
    /// any retained `RequestEnd`.
    ///
    /// Fast path: checks `lease` and `Listings::kept` (one relaxed load) before
    /// touching any lock or `in_force()`, adding zero overhead on documents
    /// without active preemption listings.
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

    /// An additional worker load guard was acquired on `(worker, rank)` for an
    /// already-sent single placement (such as sub-requests 2..N of a gRPC
    /// batch). Restates the worker's live `sent.in_flight` load in force
    /// (idempotently reading `worker.load()` so an intervening load report or
    /// repeated call never double-counts), and tracks live guards on any active
    /// preemption listing whose room reads `sent.in_flight`.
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

    /// Stable identifier of this engine's `sent.in_flight` wakeup callback,
    /// used by `GuardHold::release_with` to suppress premature observer
    /// wakeups during eviction handoff.
    pub(crate) fn in_flight_wake_id(&self) -> usize {
        Arc::as_ptr(&self.tickets).addr()
    }

    /// A [`Placed::ahead`](crate::tracking::Placed::ahead) guard of `(worker,
    /// rank)` dropped: the booking it carried was sent or ended first, it
    /// moved its unit back to its unsent booking, it joined another guard of
    /// the booking, it paired with no booking, or a reload put the worker under
    /// another document. Each of those may lower what the worker's
    /// `sent.in_flight` members read, its booked one or a sibling admission's:
    /// they are judged again at once and the tickets that reopens are woken,
    /// with no load report or restate ([`Self::in_flight_released_at`]).
    pub(crate) fn in_flight_guard_dropped(door: &'static Self, worker: WorkerId, rank: u16) {
        if !door.reads_in_flight.load(Ordering::Acquire) {
            return;
        }
        door.in_flight_released_at(&door.in_force(), worker, rank);
    }

    /// The live `sent.in_flight` of `(worker, rank)` fell, behind a guard's
    /// drop or an unsent unit's end: each `sent.in_flight` member of the
    /// worker under `document` is judged again with no lock
    /// ([`Admitted::rejudge_in_flight`]), and the orders of tickets that owe a
    /// wake are woken ([`Self::wake_owed`]).
    ///
    /// [`Admitted::rejudge_in_flight`]: crate::engine::framework::admission::Admitted::rejudge_in_flight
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

/// Drop-side release hook for an unlisted `WorkerLoadGuard` whose lifetime is
/// tracked independently of its placement's end (standalone `Placement::guard`
/// / `Placement::guard_ahead` guards, unpaired `Placed::ahead` guards, and
/// extra guards 2..N on an unlisted placement): rejudges the worker's live
/// `sent.in_flight` members and wakes owed tickets behind
/// `worker.decrement_load()`. Where the placement's end also runs, the second
/// rejudge is an idempotent no-op.
pub(crate) struct InFlightDrop {
    door: &'static InProcess,
    worker: WorkerId,
    rank: u16,
}

impl InFlightDrop {
    pub(crate) fn new(door: &'static InProcess, worker: WorkerId, rank: u16) -> Self {
        Self { door, worker, rank }
    }

    pub(crate) fn matches(&self, door: &'static InProcess, worker: WorkerId, rank: u16) -> bool {
        ptr::eq(self.door, door) && self.worker == worker && self.rank == rank
    }
}

impl GuardKept for InFlightDrop {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }
}

impl Drop for InFlightDrop {
    fn drop(&mut self) {
        InProcess::in_flight_guard_dropped(self.door, self.worker, self.rank);
    }
}

impl InProcess {
    /// [`Self::told_of`] for a lease that `document` does not tell in
    /// line ([`InForce::tells_own`]): one an earlier document issued,
    /// any lease under a document that states a limit of tokens, and one
    /// a later document issued. Out of line: a word of a document that
    /// states no such limit keeps one telling in its caller, and such a
    /// word is told here for the requests an apply finds in flight.
    ///
    /// A lease of the document's own is told in line, under a document
    /// that holds requests too. Under a document that states a limit of
    /// tokens no lease bears the number told in line, and a lease of the
    /// document's own comes here with every word ([`Self::told_apart`]),
    /// where it is told with the limits' part.
    ///
    /// A lease of a later document than `document` is told by the
    /// document in force, read anew. A thread may keep a document for one
    /// entry more behind an apply ([`Self::in_force`]), and a request
    /// decided on another thread in that moment bears the next document's
    /// number. That document issued the lease: its stages hear the word,
    /// and a booking its request keeps ends by it.
    #[cold]
    #[inline(never)]
    fn told_older(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        if held.lease.generation > document.spec.generation() {
            return self.told_apart(&self.document.load_full(), held, said);
        }
        self.told_apart(document, held, said);
    }

    /// One word of a lease told by `document` out of line
    /// ([`Self::told_older`]). The stages that stood by an earlier
    /// lease's generation hear its word ([`InForce::stood_at`]). A lease
    /// of the document's own comes here where the document was read
    /// anew ([`Self::told_own`]), and with every word under a document
    /// that states a limit of tokens ([`Self::told_older`]): there it is
    /// told with the limits' part ([`Self::told_settling`]). The test of
    /// that stands here, behind the compare that tells another
    /// document's lease: under a document that states no limit of tokens
    /// it is paid by a word of a later document's lease alone.
    ///
    /// A document one of whose admissions may put a placed request out
    /// tells every word of its leases here too, on a road of its own
    /// ([`Self::told_listed`]). And a request of an earlier document may
    /// stand listed still: its lease's word is read for its listing behind
    /// the telling, as its own document's would be ([`Self::lease_said`]).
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
            let stood = document.stood_at(held.lease.generation);
            self.told_of(stood, document.spec.engine(), held, said);
            // What was kept of this lease's charge went with its own
            // document's engine: nobody reads the listing for it.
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

    /// [`Self::told_own`] under a document one of whose admissions may put
    /// a placed request out ([`InForce::lists`]). The word is told as
    /// there. Behind it the engine reads the word for the request it may
    /// have listed ([`Self::lease_said`]): a request's placement ends with
    /// its lease's last word, and no arrival puts out a request whose
    /// placement is gone. The room of a request put out goes on there,
    /// behind the end that the word told.
    ///
    /// Under a document that states a limit of tokens too, the limits
    /// take their part of the word last ([`Self::settling`]): the read of
    /// the listing says whether the word ends the charge untrued, since
    /// the charge of a request that stands put out ahead of its first
    /// byte is trued up once. It is lent the charges that the document
    /// keeps, and reads them for such a request alone. A document that
    /// states no such limit reads no word of a charge there.
    ///
    /// A function of its own, out of line: a document whose admissions
    /// state no such right runs none of it.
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

    /// One word of a lease of `document`'s own, out of line: it is told
    /// as in line, to the engine whole under the same test of what the
    /// document takes, and with the ends of its request's booking
    /// ([`Self::told_held`]). The test stands in its caller, which hands
    /// the word on as it took it.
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

    /// One word that `document` takes, of a lease of its own, told to the
    /// engine itself as in line, with the ends of its request's booking
    /// ([`Issuing::BOOKS`]). Out of line, and one body for its callers
    /// ([`Self::told_own`]). The engine is named here by this road's own
    /// type ([`Apart`]): the telling in line keeps its one caller.
    #[inline(never)]
    fn told_held(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        let sends = document.spec.engine();
        self.told_of(Apart(sends), sends, held, said);
    }

    /// [`Self::told_own`] under a document that states a limit of tokens
    /// ([`Self::told_apart`]). The word is told as there, and the limits
    /// take their part of it behind the stages', under the catch of a
    /// word ([`Self::word_caught`]), whatever the document's stages take
    /// of it.
    ///
    /// The end of the side that states the request's tokens is the
    /// limits' too, a single's one side and a pair's decode: what they
    /// charged the request is trued up by the counts the end states
    /// ([`Admitted::settled`]), at the instant the clock reads here. A
    /// single's release ends the charge untrued, and so does a pair's
    /// release of both sides ([`Admitted::given_up`]). There and at an end
    /// that failed, a part that an estimate charged as cached moves to the
    /// uncached budget: a retry is handed no word of it. A prefill's last
    /// word, its end or its release, ends the charge of a pair whose
    /// decode never went ([`Admitted::never_went`]). The dispatch of a
    /// decode that stood chosen says that the side went
    /// ([`Admitted::went`]). The release of a decode alone ends the
    /// charge untrued too, unless it may be the release of a decode call
    /// that took no decode: the pair's decode then stands chosen again,
    /// and its word with it ([`Admitted::decode_given_up`]). A word on a
    /// side a pair's lease does not hold ends nothing.
    ///
    /// A lease of an earlier document is told as ever
    /// ([`Self::told_apart`]) and is not trued up: what was kept of its
    /// charge went with that document's engine.
    ///
    /// A function of its own, out of line: a document that states no
    /// limit of tokens runs none of it.
    ///
    /// [`Admitted::settled`]: crate::engine::framework::admission::Admitted::settled
    /// [`Admitted::given_up`]: crate::engine::framework::admission::Admitted::given_up
    /// [`Admitted::never_went`]: crate::engine::framework::admission::Admitted::never_went
    /// [`Admitted::went`]: crate::engine::framework::admission::Admitted::went
    /// [`Admitted::decode_given_up`]: crate::engine::framework::admission::Admitted::decode_given_up
    #[inline(never)]
    fn told_settling(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        self.told_own(document, held, said);
        self.settling(document, held, said, false);
    }

    /// The limits' part of a word, behind its telling
    /// ([`Self::told_settling`]). `untrued` says that the word ends the
    /// charge untrued, as a give-up's does ([`Admitted::given_up`]): the
    /// word ended the placement of a request that stands put out ahead of
    /// its first byte, and that request's charge is trued up once
    /// ([`Self::lease_said`]). Its second run trues it up, by the word
    /// made again. Trued up at both ends, that request was given the rest
    /// of its estimate back twice.
    ///
    /// In line at its two callers: a document that lists no placed request
    /// tells the word as it did, with no listing known.
    ///
    /// [`Admitted::given_up`]: crate::engine::framework::admission::Admitted::given_up
    #[inline(always)]
    fn settling(&self, document: &InForce, held: &HeldDecision<'_>, said: Said, untrued: bool) {
        let Some(admitted) = document.spec.engine().admitted() else {
            return;
        };
        let pair = held.lease.side != Side::Single;
        self.word_caught(|| match said {
            Said::Dispatched(dispatch, _) => {
                // A decode that stood chosen goes with this word: no call
                // issued the side. No other dispatch reads its key.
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
                // The clock is read behind the take, for a charge that is
                // trued up.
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

    /// One word of a store's membership, said under the store's lock of its
    /// workers ([`Self::hears`]): the document's engine hears it whole, its
    /// session table and then its stages ([`Lifecycle::on_membership`]). A
    /// stage that panics at it is held and counted, as at a gateway's word
    /// ([`Self::word_caught`]): the session table, told ahead of the
    /// stages, stays told, the stages behind the one that panicked do not
    /// hear the word, and the store's write goes on with what it still
    /// owes.
    ///
    /// It holds the telling's lock for the word, as a gateway's word does
    /// ([`Self::tell`]). The locks are taken in one order: the store's, the
    /// telling's, then the records' own ([`Affinity::forget`]). A decision
    /// takes a record's lock and neither of the other two.
    ///
    /// The word states its instant on the decision clock, as a gateway's
    /// word does ([`Self::hears`]).
    pub(crate) fn on_membership(&self, word: &Membership<'_>) {
        let _held = self.telling.lock();
        let document = self.document.load();
        self.hears(document.spec.engine(), word, |engine, now| {
            self.word_caught(|| engine.membership_heard_at(word, now));
        });
    }

    /// [`Self::on_membership`] for what the document in force built new:
    /// the stages and the counts of sends made under its own generation,
    /// and its session table ([`Engine::hearing`]). A store says the list
    /// of its members through this at the document's apply: what the
    /// document kept of the standing one heard each member as it came, and
    /// is told nothing again. The word passes the same locks and the same
    /// catch: a stage that panics at the list is held and counted.
    pub(crate) fn on_membership_built_new(&self, word: &Membership<'_>) {
        let _held = self.telling.lock();
        let document = self.document.load();
        let own = document.spec.generation();
        let new = document.spec.engine().hearing(|made| made == own);
        self.hears(&new, word, |new, now| {
            self.word_caught(|| new.membership_heard_at(word, now));
        });
    }

    /// One change of membership as the engine hears it under either host,
    /// the one place a word of membership passes: the records of sent
    /// prefixes first, then `engine` by `core`, the host's own way of
    /// telling it. The engine is the document's, or the part of it a word
    /// is told to ([`Engine::hearing`]). Its caller holds the telling's
    /// lock.
    ///
    /// `core` is handed the decision clock, for every host: a count of
    /// sends reads the change's instant on it behind its removal of the
    /// worker's rows and notes it beside the worker the change names.
    /// The end of a send decided ahead of that instant takes nothing of
    /// the worker's next row.
    ///
    /// | The word | The records of sent prefixes |
    /// |---|---|
    /// | `Added` | Nothing. |
    /// | `Removed` | Each forgets the worker. |
    /// | `Replaced` | Each forgets the old id. |
    /// | `Relabelled` | Nothing. |
    /// | `Resized` | Nothing. |
    /// | `Snapshot` | Each forgets every worker that is not among the ids. |
    /// | `Left` | Each forgets the worker. |
    ///
    /// A worker that stands under its id and serves a model no more is
    /// forgotten whole, in every model's record: an entry is a prediction,
    /// and the next request of a prefix writes it again.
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

    /// The clock of the engine's decisions: a list's records are made on
    /// it.
    #[must_use]
    pub fn clock(&self) -> &DecisionClock {
        &self.clock
    }

    /// How many words of a lease (its issue, its dispatch, its end, its
    /// release) and changes of membership panicked in a stage that heard
    /// them. The word stands as said: the request, the registration, the
    /// removal or the apply it is of goes on, and the stages after the one
    /// that panicked did not hear it.
    ///
    /// A lease's issue is such a word at a first decision and at a decode's
    /// own call alike: the call answers its pick and the lease all the same
    /// ([`Decides::decide_under`],
    /// [`Decides::decide_decode_under`]).
    #[must_use]
    pub fn unheard(&self) -> u64 {
        self.held.words.load(Ordering::Relaxed)
    }

    /// The document in force, in a handle that keeps showing it whatever
    /// document is put in force behind the call ([`SpecHandle`]): one
    /// counted reference of the document.
    #[must_use]
    pub fn spec(&self) -> SpecHandle {
        SpecHandle(self.document.load_full())
    }

    /// The digest of the document in force, kept current by each [`Self::apply`].
    #[cfg(feature = "follower")]
    pub(crate) fn digest_in_force(&self) -> Arc<DigestInForce> {
        Arc::clone(&self.digest)
    }

    /// The pairing of the document in force, its `plans.pd-pair.pairing`
    /// ([`AppliedSpec::pairing`]): the mode a host derives a model's pair
    /// classes under. One load, and no reference of the document is
    /// counted: for a host that asks at each request.
    ///
    /// The word turns where a document is put in force ([`Self::apply`]),
    /// behind the document and its number. So a decision that began ahead
    /// of an apply can read the next word beside the document before.
    #[must_use]
    pub fn pairing(&self) -> Pairing {
        document::pairing_of(self.words.load(Ordering::Acquire))
    }

    /// Whether the document in force keeps a sample of its decisions: its
    /// `explain.sample` is not zero. One load, and the word turns where
    /// [`Self::pairing`] turns.
    #[must_use]
    pub fn keeps_sample(&self) -> bool {
        document::samples_of(self.words.load(Ordering::Acquire))
    }

    /// Whether a binding of the document in force issues a session id: its
    /// sessions rule says `issue_session_id`. One load, and the word turns
    /// where [`Self::pairing`] turns. Under any other document no request
    /// is asked an id: the value a host lends a request
    /// ([`PlaceRequest::issued_session`](crate::engine::PlaceRequest::issued_session))
    /// is read nowhere. A host that writes its own id onto a request for
    /// the word alone asks it here first.
    #[must_use]
    pub fn issues_session_ids(&self) -> bool {
        document::issues_of(self.words.load(Ordering::Acquire))
    }

    /// Whether a binding of the document in force lets a request name the
    /// profile that decides it: it says `override: allowed`. A host reads
    /// the name its client states for a request under such a document, and
    /// under no other: where no binding says the word,
    /// [`Self::place_overriding`] ignores every name. One load, and the
    /// word turns where [`Self::pairing`] turns. One call reads the name
    /// so, by the header a host names ([`Self::named_profile`]).
    #[must_use]
    pub fn takes_profile_names(&self) -> bool {
        document::names_of(self.words.load(Ordering::Acquire))
    }

    /// Whether an admission of the document in force may put a placed
    /// request out: a queue of its scheduler says `can_preempt`, under
    /// `enforce`. One load, and the word turns where [`Self::pairing`]
    /// turns. Under any other document the call that takes a host's wait
    /// hands none and is the plain call ([`Self::preemptible`]). A host
    /// that keeps a watch of its own for that wait asks here first, and
    /// sets none up where the answer is `false`.
    #[must_use]
    pub fn can_preempt(&self) -> bool {
        document::puts_out_of(self.words.load(Ordering::Acquire))
    }

    /// Whether the document in force may keep a request on a ticket of
    /// the host's own, where its first ask got no answer
    /// ([`Self::asked_own`]): its host holds requests, and an admission
    /// of it holds requests under `enforce`. One load, and the word turns
    /// where [`Self::pairing`] turns. Under any other document a request
    /// with no answer pays this one test for that ticket.
    #[cfg(feature = "follower")]
    fn holds_own(&self) -> bool {
        document::holds_of(self.words.load(Ordering::Acquire))
    }

    /// Says that the engine's host asks a controller. The asking call says
    /// it where an ask had no answer, and the reader of a controller's
    /// pushed specs says it at its start
    /// ([`apply_pushes`](crate::service::client::apply_pushes)). Such a
    /// host hears no load report: its controller alone hears them. So the
    /// document in force is told ([`Self::hear_no_report`]), and each
    /// document put in force behind the word is told ahead of its store
    /// ([`Self::apply`]). The word is the engine's own, for its life. A
    /// call behind the first reads one byte.
    ///
    /// The first saying holds the telling's lock, as an apply does. It
    /// tells the document of the cell and then stores the word. So an
    /// apply reads the word as it stood at the apply's start, and no
    /// document is stored untold behind the word. The caller holds no
    /// lock of the engine's.
    #[cfg(feature = "follower")]
    pub(crate) fn asks_a_controller(&self) {
        if self.asks.load(Ordering::Acquire) {
            return;
        }
        let _held = self.telling.lock();
        Self::hear_no_report(self.document.load().spec.engine());
        self.asks.store(true, Ordering::Release);
    }

    /// Tells `engine`, a document's, that its host hears no load report
    /// ([`Admitted::hear_no_report`](crate::engine::framework::admission::Admitted::hear_no_report)):
    /// a load limit of it that reads a report counts nothing here. A
    /// document that turns no admission on holds nothing to tell.
    fn hear_no_report(engine: &Engine) {
        if let Some(admitted) = engine.admitted() {
            admitted.hear_no_report();
        }
    }

    /// The profile a request names in the header its host names: the bytes
    /// of that header's value, whole, as its client wrote them, and no
    /// bytes where the request states none. `header` is the host's own
    /// word: the engine names no header. A host hands the answer to the
    /// call that places the request ([`Self::place_overriding`], or
    /// `InProcess::place_asked_overriding` where it asks a controller).
    ///
    /// The header is read under a document in force that lets a request
    /// name its profile, and under no other
    /// ([`Self::takes_profile_names`]): a request pays one test of that
    /// word there, and names nothing.
    ///
    /// A value longer than a frame carries, 256 bytes, is the name of no
    /// profile: it is handed on as one byte that no profile's name holds.
    /// So such a request is answered alike by this engine and by a
    /// controller its host asks: declined under a binding that says
    /// `override: allowed`, and placed by its binding's own profile under
    /// one that does not. A host that reads the name here never reaches
    /// the asked call's rule for a longer name.
    #[must_use]
    pub fn named_profile<'a>(
        &self,
        headers: &'a dyn request::HeaderRead,
        header: &http::HeaderName,
    ) -> &'a [u8] {
        // A document writes a profile's name as text: no name holds this
        // byte.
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

    /// Whether some decision of one of `phases` places by a ring under the
    /// document in force
    /// ([`needs_for_phase`](crate::engine::Engine::needs_for_phase)): for a
    /// host that lends a model's ring with a request, and reads none where
    /// no decision of the request needs one. A request names the phases it
    /// is decided in: a ring that another phase's profile alone needs is
    /// not read for it, as the encode side's is not for a pair.
    ///
    /// The whole document's word is read first, by one load, and it turns
    /// where [`Self::pairing`] turns. Where no profile places by a ring it
    /// is the one read: no phase is asked, and the calling thread reads no
    /// document. Under a document with such a profile the phases are asked
    /// of the document the calling thread keeps.
    ///
    /// The answer is of the document in force when it is read. A placement
    /// that follows can run under a newer one.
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

    /// The number of the document in force, which no other applied
    /// document of the process has. A list's value is made under it
    /// and read under it alone ([`Self::members_of`]). Read of the
    /// engine's cell, as [`Self::spec`] is: no request's entry asks it, so
    /// the calling thread keeps no document for it.
    pub(super) fn applied(&self) -> u64 {
        self.document.load().applied
    }

    /// The engine's value of one pool with no records made: `pool` is the
    /// shared list the gateway's registry published for it.
    ///
    /// What [`InProcess::pool_members_with_fixed_facts`] builds on, and what a
    /// case holds for a decision's inner functions. It reads no worker, so
    /// its cost does not grow with the list. Under this value every worker
    /// states nothing: none takes images, none meets a demand for a runtime
    /// or for media by reference, and each holds a request of any size.
    #[must_use]
    pub(crate) fn pool_members(&self, pool: &Arc<[Arc<dyn Worker>]>) -> PoolMembers {
        let epoch = self.epochs.fetch_add(1, Ordering::Relaxed) + 1;
        PoolMembers {
            workers: Arc::clone(pool),
            // A pool starts its turns at a drawn worker, so a fleet whose
            // membership keeps changing does not lean on its first one.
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
    /// [`Self::pool_members`] with the list's records made, under the
    /// document `spec`, of what its program states of its workers beside
    /// their objects ([`FixedFacts`]): the id it names a worker by where it
    /// keeps ids of its own, whether a worker takes images, or what it
    /// states for a request's hard demands.
    /// The fill of a list's cell calls it ([`Loaded::members_of`]): inside
    /// the first decision that asks the cell, or by the engine's own task
    /// ahead of it ([`InProcess::set_lists`]). `facts_of` is asked once a
    /// worker, in the list's order, here: every fact a program says of a
    /// worker is a field of that one answer. A request that states a demand
    /// is then held to the workers of the list that meet it
    /// ([`PoolRecords::meeting`]).
    ///
    /// The list's records are made of the answers at this call, and not at
    /// the list's first whole decision: a list's records are also made
    /// with no request at hand, by a pick that is noted. So the cost grows
    /// with the list, once for each value made of it.
    ///
    /// The document is handed as its generation: a request's maker holds
    /// no more of its decision's document, and fills a cell where it takes
    /// the estimate of a request's uncached tokens ahead of the decision's
    /// own ask of the list ([`Self::members_under`]).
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
    /// What the document holds for one place the gateway builds a policy
    /// for, `model` at `phase` ([`Engine::place_for`]). The first binding that
    /// matches names the place's profile. The answer is that profile where
    /// one pick of its picker is its whole decision ([`Place::Alone`]),
    /// what asks more where it is not, a stage, a sessions rule or a shadow
    /// ([`Place::NotAlone`]), and [`Place::Unbound`] where no binding
    /// takes a request of the model at the phase. A policy that serves
    /// every model is asked for with the empty model id, which the
    /// bindings of every model alone match.
    ///
    /// Asked where the gateway builds the place's policy, and at no
    /// request: a policy's name finds nothing here. A profile it answers
    /// is picked under this handle alone ([`InProcess::pick`]).
    ///
    /// [`Engine::place_for`]: super::framework::Engine::place_for
    #[must_use]
    pub fn place_for(&self, model: &str, phase: Phase) -> Place<'_> {
        self.0.spec.engine().place_for(model, phase)
    }

    /// The first place a binding of the document names that the engine
    /// does not decide by one pick ([`Engine::not_alone`]). `None`
    /// where it decides every place of the document so. A gateway that
    /// starts under a document its operator supplied refuses the start by
    /// what this names: nothing else would decide that place.
    ///
    /// [`Engine::not_alone`]: super::framework::Engine::not_alone
    #[must_use]
    pub fn not_alone(&self) -> Option<NotAlone<'_>> {
        self.0.spec.engine().not_alone()
    }
}

impl InProcess {
    /// One pick under `profile` over `list`, a pool its caller lends with
    /// its cell: the place in the pool's list of the worker picked. `None`
    /// where no worker of the pool passes. The engine's value of the pool
    /// is asked of the cell: a read once the cell holds it, and the value's
    /// making at the list's first ask under `document`, whose cost grows
    /// with the list.
    ///
    /// `document` is the handle `profile` was asked of
    /// ([`SpecHandle::place_for`]): the pick runs under that document,
    /// whatever document the engine holds in force by then. A caller that
    /// keeps a place's profile keeps its handle beside it, and asks both
    /// again behind a new document it puts in force ([`Self::apply`]).
    ///
    /// The entry for a caller that holds every other rule of a placement
    /// itself, as a gateway's classic placement pass does: which workers a
    /// request may take, what a retry skips, and what becomes of a pool no
    /// worker of which passes. The picker's rule runs over the pool, whose
    /// own word is kept in that value, and each worker the rule asks is read
    /// once and tested by `admits`, the caller's own test of a worker's
    /// read: the one its pass asks of every candidate, so the rule of a
    /// lifted veto has one home. Behind the list's first ask no row is
    /// read, no table looked up, no lock taken and nothing allocated. Where
    /// a rotation's turn lands on a refused worker the pool is passed over
    /// once, as [`Self::pick_among`] passes over a list. A rule that asked
    /// every worker and kept none is not followed by that pass. A turn
    /// that a rotation took of a pool no worker of which passes stays
    /// taken: this caller holds its own rule for such a pool, and no whole
    /// decision of the engine draws the pool's turn behind it.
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
    /// [`InProcess::pick`] over `members`, the engine's value of the pool, which
    /// its caller asked of the pool's cell.
    #[inline]
    pub(super) fn pick_over(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        let picker = self.picker_of(profile)?;
        pick_by::<false>(picker, members, admits, |_| ())
    }

    /// [`Self::pick_over`] ahead of a whole decision over `members`: a
    /// single request's short path asks it ([`single::alone`]). Where the
    /// pick keeps nobody, the turn it took of the list is handed back
    /// under a profile whose whole decision draws the list's turn
    /// ([`hand_turn_back`]).
    ///
    /// A list whose pass kept nobody is remembered. Where the pass behind
    /// this pick's refused turn keeps nobody of a list, the list keeps
    /// the process's word of published states ([`PoolRecords::lose`]).
    /// While that word stands, a pick whose turn finds its worker refused
    /// runs no pass ([`among_recorded`]): it keeps nobody, and the whole
    /// decision behind it reads the list once, not twice.
    ///
    /// A pick that finds its worker runs none of this: the list's word is
    /// read where the pass stood, out of line. A rule that asks every
    /// worker runs no pass and keeps no word: its own pick reads them, as
    /// it did.
    ///
    /// No answer turns by it. A whole decision stands behind every pick
    /// of this road that keeps nobody: it reads every worker and places
    /// by the same rule. So a pass left out that would find a worker by
    /// now costs its request that decision's road, and never a place.
    /// [`InProcess::pick`] keeps none of it: no decision stands behind
    /// that call's pick, and a pass left out could turn its answer.
    #[inline]
    pub(super) fn pick_ahead(
        self,
        profile: AloneProfile,
        members: &PoolMembers,
        admits: impl Fn(RoutingState) -> bool + Copy,
    ) -> Option<usize> {
        let picker = self.picker_of(profile)?;
        let engine = self.document.spec.engine();
        pick_by::<true>(picker, members, admits, |pool| {
            hand_turn_back(engine, profile, pool);
        })
    }

    /// One pick under `profile` among the workers of `members` at
    /// `places`, ahead of a whole decision held to those places: the short
    /// path of a call whose request was held ahead of its first ask to
    /// the workers its route's rule takes, or to the ones that meet its
    /// hard demand ([`single::alone_among`]). The places stand ascending,
    /// and one past the list's end names no worker.
    ///
    /// It is the pass a plain request's refused turn takes, over those
    /// places alone ([`among_listed`]): each worker there is read once, and the
    /// workers that pass `admits` take turns by the rotation of their own
    /// set, in strict order. No turn of the list is taken, so none is
    /// handed back where nobody passes: the whole decision behind it draws
    /// no turn of a list whose places are stated.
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

    /// [`Self::pick_held`] among the workers at `places` whose read says
    /// eligible, for a call's held request ([`single::alone_among`]), with
    /// no worker read where the list rests and the places are a third of
    /// it or more ([`set_at_rest`]).
    ///
    /// Every worker of a list at rest would answer its read eligible, so
    /// the pass would keep every place and name their set by their rows'
    /// names, folded in the list's order. That key is folded here from the
    /// rows alone, and the pick is one step of the set's rotation: the turn
    /// the pass would take. Where the list does not rest, and for fewer
    /// places than that share, the pass over the places decides, as
    /// before, and no turn is taken ahead of it.
    ///
    /// Where the places are every worker of one kind of the list's, as
    /// the workers that meet a held request's demand are where one kind
    /// alone meets it, the list keeps the key of that set
    /// ([`PoolRecords::key_at`]): the set's turn is taken by it, and no
    /// row is folded. A few places are folded all the same
    /// ([`FOLDS_ITS_KEY`]).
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

    /// One pick under `profile` among the workers of `members` at `places`,
    /// a cut of the list, by the cut's own turn: the short path of a place
    /// whose binding asks nothing but its labels, under the crate's own
    /// rotation ([`single::labelled`], [`PoolMembers::labelled`]).
    /// `key` names the set of the cut's every row, as the list made it
    /// once.
    ///
    /// The turn is one step of that set's rotation and one read of the
    /// worker it lands on, which is the pick where the worker passes
    /// `admits`. No other worker of the cut is read. A turn that lands on
    /// a worker that does not pass is left to the pass over the cut
    /// ([`Self::pick_held`]), as a pool's own turn that lands on a refused
    /// worker is left to the pass over the pool.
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

    /// One pick under `profile` among the workers of `members` at `places`,
    /// a cut of the list, by the picker's own pick over the cut
    /// ([`Picker::pick_alone`]): the short path of a place whose binding
    /// asks nothing but its labels, under the crate's own picker that
    /// picks in a list's order and under one that draws
    /// ([`single::labelled`], [`OwnPicker`]). The rotation's pick of a cut
    /// is its turn ([`Self::pick_cut`]), and no other picker is asked
    /// over a cut.
    ///
    /// The picker is handed the cut's size, and each place it asks of is
    /// read as the worker at that place of the cut: one read, tested by
    /// `admits`. The picker that picks in order reads the cut in its order
    /// to the first worker that passes. One that draws reads the workers
    /// its draws land on, as many draws as it makes of a pool. Neither
    /// steps a word: the list's own is handed, and stands as it stood.
    ///
    /// No pass follows, and `None` leaves the request to be made. Where
    /// the picker asked every worker of the cut, none of them passes, and
    /// the made road names the shed. Where its draws all landed on workers
    /// that do not pass, the whole decision draws among the rows its
    /// filters keep: the two together are a uniform draw over those
    /// workers.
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

    /// The draws of the assignment `random` over `members`, ahead of a
    /// whole decision: the short path of a request with no key, at a place
    /// whose sessions rule's assignment decides it and at a place whose
    /// hash ring ranks no row for it ([`single::alone`]). The
    /// draws are the `random` picker's own, of the calling thread's
    /// sequence ([`Picker::pick_alone`]): a place of the list, drawn again
    /// while its worker's read does not pass `admits`, as many draws as the
    /// picker makes of a pool. `None` where none of them passes: the whole
    /// decision behind them draws among the workers its filters keep, so
    /// the two together are a uniform draw over those workers.
    ///
    /// The list is not read behind the draws, as the picker's rule for a
    /// pool reads it ([`Self::pick_ahead`]): over a list no worker of which
    /// passes, that read would stand ahead of a whole decision that reads
    /// the list again. A miss costs the reads its draws landed on, whatever
    /// the list's size.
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

    /// The place of a plain keyed request that follows its key's pin with
    /// no request made: `key` is the routing key the call derived of the
    /// request ahead of its maker (`place::key_ahead`), and `members` the
    /// engine's value of its list. The short path left the request to its
    /// rule ([`single::alone_by`]), and this is asked behind that answer.
    ///
    /// The follow is for a place where the rule's assignment decides a
    /// request with no key ([`AloneAsks::SessionKey`]), by the list's word
    /// of the request's model ([`PoolMembers::alone_for_key`]): a second
    /// read of what the list keeps, which asks no pick. The key's session
    /// is made from the fingerprint the list keeps of that model's name,
    /// and the name is hashed for no request of the list's model. The pin
    /// is the first of the key's pins whose worker stands in the list and
    /// reads eligible ([`Engine::follow_settled`]): the worker the keyed
    /// entry follows for the request made ([`keys::decide`]). A request of
    /// another model than the list's finds its binding by its model and
    /// has its name hashed, as a making does.
    ///
    /// The place is answered as the short path's every place is: on the
    /// follow's one read of its worker, with no request made, no pick
    /// written and no lease issued. The table is owed the request's
    /// dispatch all the same, as under a lease: the answer states what
    /// that word names ([`Followed`]), the key's session, the pin and the
    /// follow's instant, and the placement owes its send by it
    /// ([`InProcess::pin_sent`]). The dispatch writes nothing while the key
    /// stands settled, and puts the pin back where a claim took its place
    /// between the follow and the send. The follow reads the clock itself,
    /// for the key's renewal, once a pin reads fit: a place dates no
    /// decision, and a key that holds no pin costs no clock read.
    ///
    /// It is asked under a document that names such a place and asks a key
    /// first, and under no other ([`first_ask::FirstAsk::follows_settled`]): such a
    /// document keeps no sample, and nothing of it beside its session
    /// table takes a word of a lease. `None` where the key's pin does not
    /// stand so, and at any other place. Nothing is written then, and the
    /// request is made and decided whole at an instant of its own.
    ///
    /// Out of line: a request that states no key runs none of it.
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
        // The key's session, as the request made would state it: by the
        // fingerprint the list keeps of its model's name, and by the name
        // for a request of another model.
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

/// Hands a pool's rotation back the turn that a pick alone took and kept
/// nobody by ([`Loaded::pick_ahead`]): one step back of the pool's own
/// word, where a whole decision under `profile` draws the pool's turn
/// first ([`Engine::draws_turn`]) and the pool holds a worker, and nowhere
/// else. A request that the whole pass behind the pick draws the list's
/// turn for ([`Picker::draw_first`]) takes one turn of its list and not
/// two. A picker that takes turns and does not draw keeps the turn of its
/// pick.
///
/// The mark says what the profile's decisions draw, and not what the one
/// decision behind this pick will: no fact of the request is made yet.
/// Where that decision steps no word of this pool, the request takes no
/// turn of it. Such are one the decision declines ahead of its draw, and
/// one whose maker names another list while it makes the request.
///
/// The step back is a second write of a word that every deciding thread
/// shares. Between the two writes another request can take the next turn,
/// and the draw behind this pick then lands on that turn too: one turn is
/// handed twice. Where a worker of the list turns eligible in between,
/// both requests can be sent to that one worker, and one turn of the list
/// is passed over.
///
/// Out of line: a pick that finds its worker runs none of it. The short
/// path's pick that keeps nobody runs it under every picker, and it
/// writes nothing under a profile with no such mark. It reads the pool as
/// the pick was handed it, and one word of the profile's marks where the
/// pool holds a worker.
#[cold]
#[inline(never)]
fn hand_turn_back(engine: &Engine, profile: AloneProfile, pool: &PoolWord<'_>) {
    if pool.rows != 0 && engine.draws_turn(profile) {
        pool.word.fetch_sub(1, Ordering::Relaxed);
    }
}

impl InProcess {
    /// One pick under `profile` among `workers`, a list this engine keeps
    /// nothing of (a part of a pool, as a caller narrowed it): the place in
    /// `workers` of the worker picked. `None` where no worker passes.
    /// `document` is the handle `profile` was asked of, as at
    /// [`Self::pick`].
    ///
    /// The list is passed over once, a read and the caller's test
    /// (`admits`) each, and the picker picks among the workers that pass: a
    /// rotation turns
    /// the one their set keeps, named by the workers' handles. The list of
    /// them is the calling thread's own: nothing is allocated after a
    /// thread's first picks.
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
    /// The picker of `profile`.
    #[inline]
    fn picker_of(self, profile: AloneProfile) -> Option<&'d dyn Picker> {
        self.document.spec.engine().alone_picker(profile)
    }

    /// The request `maker` makes, as this engine decides it. A request that
    /// states no budget is made with the widest one: a stage reads the
    /// number as the time left ([`budget::shown`]).
    ///
    /// Under a document that states a priority or reads one the request's
    /// band is cut to its tenant's cap here (`tenant_cut`). `cut` says that the request
    /// is cut elsewhere. The engine's own placing call makes it of a cut
    /// copy, whose tenant is looked up no second time. A controller's
    /// entries and an encode request's cut it themselves, behind its
    /// making. `first` says that the call may be the request's first
    /// decision, where a band the cut lowers is counted: a pair's decode
    /// that is decided again counts nothing.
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
    /// A whole decision under the engine's catch: a panic in it costs its
    /// request alone and is counted ([`DecisionEngine::faults`]). A side's
    /// shadow of a pair runs under a catch of its own here too
    /// (`pair::side_shadows`): its panic is counted the same and costs
    /// its request nothing.
    ///
    /// The catch is built into its caller, whatever the size of the
    /// decision it guards. Left to the compiler's own count of that size
    /// it stood out of line under the engine's own call
    /// ([`place::decide`]), and that call's entry was then built into each
    /// of its asks: about 30 instructions more on every decision the call
    /// placed.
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

    /// A draw that asks a host's rule, under the engine's catch
    /// ([`Self::caught`]): `asking` is set while the rule is asked. A panic
    /// raised then is the rule's own, so it is raised again here with its
    /// payload. It passes to the caller and counts no fault of the engine,
    /// as a rule's panic inside a decision does ([`Made::asks`]). Any
    /// other panic costs its request alone and is counted, as under that
    /// catch.
    ///
    /// The rule is so asked under no catch of its own: a draw pays two
    /// writes of the flag for each worker it asks the rule of.
    ///
    /// Built into its caller, as that catch is.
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

    /// The one entry ([`Decides::decide_under`]) for a host that
    /// hands a clock and no instant: `clock` is read once, where the
    /// decision is dated. A place ([`Decided::Alone`]) dates nothing, so it
    /// is answered with no read of a clock, and with no copy of a decision:
    /// the catch hands the place back, and a whole decision is written
    /// beside it. A place that is kept as a sample ([`Self::explained`])
    /// reads the clock for its record.
    ///
    /// Under a document that states a priority or reads one the maker's
    /// word that its request is plain is not taken: every request is
    /// made, so its band is cut to its tenant's cap and the cut is
    /// counted. A plain request states neither its tenant nor its band.
    ///
    /// A whole decision that sheds its request is counted by its reason
    /// and by the name it was shed under ([`Self::render_series`]): the
    /// decision is the request's answer here.
    ///
    /// In the crate's own test program the maker comes in behind `dyn` and
    /// goes on as one type. The cases' many maker types then share one copy
    /// of the decision, where each compiled a copy of its own.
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
        // The document is let go ahead of the answer's making: an answer
        // made while it is held is moved once more behind its release.
        drop(document);
        match alone? {
            Some(pick) => Ok(Decided::Alone(pick)),
            None => {
                // The pass writes its decision ahead of every answer but a
                // place.
                let Some((outcome, _)) = &whole else {
                    return Err(DecisionRefused::Faulted);
                };
                // The decision is the request's answer here: its shed is
                // counted where it is handed over. The test reads the room
                // the pass wrote, behind the empty room's leaving and ahead
                // of the answer's making: one test of a whole decision, none
                // of a place, and the decision is copied once, as it was. A
                // test of the decision once it is moved, or one handed its
                // address, had the decision copied a second time.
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
    /// The decision of [`InProcess::decide_at`] under the document this
    /// value holds, for a caller that keeps the room of a whole decision
    /// itself, as the call that places a request does, and that reads the
    /// document further behind it: the place it answers, or `None` with the
    /// decision written into `whole` beside whether the request stated the
    /// later decode. Its caller hands `whole` empty, and only a whole
    /// decision fills it.
    ///
    /// `late` is the request as the engine's own call made it, where that
    /// call asks ([`place::decide`]): the lookup that names a request's
    /// holders asks it for the block hashes its making left to the road
    /// that reads them ([`Made::hashed_whole`]), and the pass asks it
    /// whether its call held it, ahead of its first ask, to the workers
    /// its route's rule takes ([`Made::held`]). A host's own maker hashes
    /// its request itself, holds no request so, and hands none.
    ///
    /// `plain` says what the request states where it is plain and its
    /// place is still to be asked ([`Self::placed_or`]). It is asked under
    /// the catch, once: a host's maker answers it
    /// ([`RequestMaker::plain`]), and the engine's own call says what its
    /// ask found ([`place::decide`]).
    ///
    /// In the crate's own test program `plain` and `clock` go on behind
    /// `dyn`. A closure bears the types of the function that wrote it, so
    /// each caller's closure would compile the decision behind this entry
    /// once more.
    fn decide_into(
        self,
        maker: &impl LendsLists,
        late: Option<&Made<'_, '_>>,
        plain: impl FnOnce() -> Option<Plain>,
        clock: impl FnOnce() -> Instant,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Result<Option<AlonePick>, DecisionRefused> {
        // Each is asked once at the most, as its type above says: a second
        // ask of `plain` would say nothing, and of `clock` read the clock.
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
    /// One request's decision and nothing its host hears of later: no lease
    /// is issued, no id is taken and no stage is told. For a host that
    /// files a pick's lease itself and tells the stages of the issue under
    /// that lease
    /// ([`Lifecycle::on_decision_issued`]
    /// of the document's engine), as a controller's service does in its
    /// store.
    ///
    /// The decision runs under the document this value holds, at each of
    /// its steps. Such a host hands the document of the state its request
    /// read ([`SpecHandle::under`]), so the decision, the lease it files
    /// and the stages it tells are one document's, whatever document is
    /// put in force meanwhile.
    ///
    /// The request is made once and decided whole, at `now`, as
    /// [`InProcess::decide_at`] decides a request that is not plain
    /// ([`RequestMaker::plain`]): a request that stands alone
    /// ([`Loaded::stands_alone`]) over its host's one list, a pair at
    /// its prefill over its host's two lists ([`pair::decide`], the test
    /// of the request's wires in it), and a request that hands no such
    /// list over no worker. This entry never asks whether a request is
    /// plain, so it answers no place: a pick names the alternates its
    /// whole decision drew, for a host that hands a decision's targets to
    /// another process and cannot ask again cheaply.
    ///
    /// A request at its prefill that hands an encode request's three lists
    /// ([`WorkerLists::Encode`]) is decided as its pair, over the pair's
    /// two of the three.
    ///
    /// A binding's shadow decides behind the live decision, as under the
    /// leasing entry. What it said is answered beside the decision and
    /// counted nowhere here: the caller counts it once its own filing of
    /// the lease stands, and a shed's, which files none, all the same
    /// ([`Self::count_shadow`]). So a decision whose issue fails counts
    /// none under either entry. A pair's prefill answers no word, and no
    /// side's shadow runs here: a pair's sides are asked where the caller
    /// lends room for what they say
    /// ([`Self::decide_without_lease_beside`]).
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

    /// [`Self::decide_without_lease`] for a host that states who asks
    /// ([`Asker`]): a controller, of a frame it decides over one list.
    ///
    /// Out of line, unlike [`Self::decide_without_lease_beside`]: laid in
    /// each call of a frame's decision, the entry's body cost a served
    /// request more than a call to it.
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

    /// [`Self::decide_without_lease`], lent `sides` for what a pair's
    /// sides' shadows say beside its first decision, the prefill's word
    /// then the decode's: under a document that names a shadow, each side
    /// whose binding names one is decided once more by it, behind the live
    /// pair ([`pair::decide`]), and its word is left there. It is counted
    /// nowhere here, as a single's is not: the caller counts each once its
    /// own filing of the pick's leases stands, and a shed's all the same
    /// ([`Self::count_sides`]). A request that is no pair at its prefill
    /// leaves the room as it found it, and so does every request under a
    /// document that names no shadow, which pays one test of that word.
    /// An entry lent no room is [`Self::decide_without_lease`], or the
    /// entry a controller calls for a stated asker.
    ///
    /// The entry is stated `asker` too, by a host that states what the
    /// admission step reads of the request's asker ([`Asker`]): a
    /// controller, of each ask of a gateway. The step of a made single
    /// request reads it, and so does a pair's
    /// ([`Self::pair_asked_first`]). It
    /// reads the ticket the ask states, the word a new ticket's number is
    /// minted under, and whether the gateway holds requests. The limits'
    /// step reads the ticket the ask states too, and its gateway: an ask
    /// that states its request's own ticket charges no limit again
    /// ([`admitted::charge`]). It reads the size the ask states of the
    /// request's body there too. With none the asker is a host's own
    /// process, which carries no ticket through this entry. A pair that
    /// the hold's step answers leaves the room as it found it: its sides'
    /// shadows are asked where the pair is decided.
    ///
    /// A pair's first decision is judged here, ahead of the hold's step
    /// and of the pair's decision, under a document that turns an
    /// admission on ([`Self::pair_asked_first`]). The judge charges the
    /// pair's limits, so a pair the hold's step answers is charged as one
    /// that passes it. A pair that a limit in `enforce` refuses is
    /// answered its shed, ahead of that step.
    ///
    /// Under a document that states a limit of tokens, a pair that a
    /// stated asker's host decides leaves the word of its charge with the
    /// calling thread, behind its decision and under no seed
    /// ([`hold::Unfiled`]). That host files the pair's lease on the same
    /// thread, and its filing takes the word. A pair of any other document
    /// leaves none, and pays no test for it: the word and the hold's
    /// booking are one value behind the decision.
    ///
    /// In line in its callers: [`Self::decide_without_lease`] keeps the
    /// code it had. In the crate's own test program the entry stands out of
    /// line and takes its maker behind `dyn`, as [`InProcess::decide_at`]
    /// does and for its reason.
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
            // A controller's frame is cut here, where its request is made.
            let mut request = own.made(maker, true, false);
            own.cut_asked(&mut request, asker);
            let mut said = None;
            let decision = match (request.facts.phase, maker.workers()) {
                // A single, and a request of a phase its plan pairs no side
                // of: one profile over its host's one list.
                (phase, WorkerLists::Single(lent))
                    if own.stands_alone(request.facts.model, phase) =>
                {
                    // The engine's own value of the list, asked of its
                    // cell.
                    let members = own.members_of(lent);
                    // This entry answers a value: it lends no room.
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
                // A pair is decided at its prefill, over its host's two
                // lists, and so is a request that hands an encode
                // request's three.
                (
                    Phase::Prefill,
                    WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }),
                ) => {
                    let read = own.loads_read(maker);
                    let loads = read.snapshot();
                    // A first decision is its admission's to ask first,
                    // where its document turns one on: the pair's decision
                    // holds no judge. One byte of the document says so, and
                    // a pair of any other document pays this one test of
                    // it. The asks stand out of line
                    // ([`Self::pair_asked_first`]): the judge, which
                    // charges the pair its limits, ahead of the hold, as
                    // at the engine's own call ([`pair::decided`]). A pair
                    // that either answers is not decided: the shed of a
                    // limit, or the hold's ticket or refusal, is its
                    // answer. What the two leave for behind the decision
                    // comes back as one value: the part that the hold
                    // booked, and the word of a charge that its host's
                    // filing keeps.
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
                    let sends_to = |target: &_| maker.sends_to(target);
                    let counted = || maker.session_counted_under();
                    // The room for the sides' shadows is the caller's,
                    // lent on under a document that names a shadow, with
                    // what the request lends a side's shadow profile.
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
                        // The booking is kept under the request's seed,
                        // and the word of a charge waits with this thread
                        // under no seed: the host moves the one and takes
                        // the other under the lease that it files.
                        unfiled.keep(own, &mut decision);
                    }
                    Ok(decision)
                }
                (Phase::Single | Phase::Prefill, _) => Ok(single::over_none(own, &request)),
                // A request that stands alone and hands no list.
                (phase, WorkerLists::None) if own.stands_alone(request.facts.model, phase) => {
                    Ok(single::over_none(own, &request))
                }
                (Phase::Decode | Phase::Encode, _) => Err(DecisionRefused::PairSide),
            };
            // The entry answers what the shadow said, and nothing of a
            // charge that is kept: it issues no lease.
            decision.map(|decision| (decision, said.and_then(Beside::shadow)))
        })
    }

    /// What a pair's admission asks ahead of the pair's decision, at the
    /// entry that issues no lease ([`Self::decide_without_lease_beside`]),
    /// under a document that turns an admission on: the judge of a first
    /// decision, then the hold's step. `lent` are the pair's two lists as
    /// the host lends them, and whether they are a pair's own: a request
    /// may hand an encode request's three, and is decided over the pair's
    /// two of them.
    ///
    /// **The judge.** The pair is charged its limits and judged, as at
    /// each entry that issues no lease ([`admitted::pair_unleased`]): one
    /// that the decision declines for its `wires` is not judged. Under a
    /// document that states a limit of tokens, a pair whose host states
    /// who asks ([`Asker`]) is judged by the step that keeps the word of
    /// its charge ([`admitted::pair_unleased_keeping`]). That host, a
    /// controller, files the pair's lease behind this entry, and the end
    /// of the pair's decode trues the limits up by the word. A request
    /// that hands an encode request's three lists keeps no word here: its
    /// own entry keeps it ([`Loaded::decide_encode_without_lease`]).
    ///
    /// **The hold.** The admission step of a pair whose host states who
    /// asks: [`hold::pair`] over the two lists, under a document one of
    /// whose admissions keeps a booking. It answers for a band one of them
    /// may hold. Every other request goes on, and so does one that hands
    /// an encode request's three lists: its own entry asks it of its
    /// admission, and takes the pair's step for it beside the asker's word
    /// ([`Loaded::decide_encode_without_lease`]).
    ///
    /// The answer is what the two leave for behind the pair's decision
    /// ([`hold::Unfiled`]): the part that the hold booked, and the word of
    /// a charge. None for a pair that booked no part and that no limit of
    /// tokens charged.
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
        // A pair of a band that an admission holds is that admission's to
        // answer next: a ticket or a refusal is the answer.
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

    /// A pair's decode decided again behind the prefill of `held`, the
    /// target its host holds of the pair's first decision, and nothing its
    /// host hears of later ([`Self::decide_without_lease`]). The decision
    /// is the one the leasing entry makes for a guard's decode call
    /// ([`Decides::decide_decode_under`]). The host files the decode
    /// side's issue and tells the stages of it.
    ///
    /// `issued_micros` is the instant the pair's lease was issued at, as
    /// the host's record of that lease states it, `0` where it states none.
    /// A claim the call makes for its key takes that date
    /// ([`pair::date_decode_claim`]): the host tells each word of the side
    /// under that lease's date.
    ///
    /// `claimed` is the claim the lease's first decision made for its
    /// decode side, as the host's record states it: the key, and the
    /// worker, `WorkerId(0)` where it claimed none. A call that claims
    /// another worker under that key hands it on with its date.
    ///
    /// A call that hands no pair's lists is decided over no worker.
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

    /// [`Self::decide_decode_without_lease`], lent `sides` for what the
    /// decode side's shadow says beside the decode decided again: under a
    /// document that names a shadow, a decode side whose binding names one
    /// is decided once more by it, behind the live decode
    /// ([`pair::decide`]), and its word is left in the decode's place. It
    /// is counted nowhere here: the caller counts it once its own filing of
    /// the decode side's issue stands, and a shed's all the same
    /// ([`Self::count_sides`]). A call that hands no pair's lists leaves
    /// the room as it found it, and so does every call under a document
    /// that names no shadow, which pays one test of that word. An entry
    /// lent no room is the entry above.
    ///
    /// Out of line, unlike [`Self::decide_without_lease_beside`]: laid in a
    /// decode call's function, it cost that call more than a call to it.
    ///
    /// In the crate's own test program the entry takes its maker behind
    /// `dyn`, as [`InProcess::decide_at`] does and for its reason.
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
                    // The decode asked again is asked which decode it is sent to.
                    let sends_to = |target: &_| maker.sends_to(target);
                    let counted = || maker.session_counted_under();
                    // The room for the decode side's shadow is the caller's,
                    // lent on under a document that names a shadow, with
                    // what the request lends a side's shadow profile.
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
            // A claim the call made takes the date of the pair's lease. The
            // decision is read where the answer stands, as a guard's call
            // reads it ([`pair::issued`]).
            // No side is issued here, so the key is made from the request.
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
    /// The whole decision of a made request that stands alone
    /// ([`Self::stands_alone`]) over its host's list, for every entry that
    /// decides one. It reads the snapshot the request
    /// gives where it gives one, and the newest the engine's own task
    /// keeps at hand otherwise ([`Self::loads_read`]).
    ///
    /// Under a binding that names a shadow, the shadow profile decides
    /// behind the live one ([`with_shadow::decide`]). What it said is
    /// written into `said`, for the caller to count behind its issue. A
    /// request that a limit of tokens charged says so there too
    /// ([`Beside::Kept`]).
    /// Under a binding that names a canary, the canary's profile decides
    /// the requests it takes ([`by_canary::decide`]). Under one that
    /// names both, the shadow decides behind the requests the canary
    /// leaves and behind none the canary decides. Where the canary's
    /// profile alone reads who holds a prompt, a request the canary leaves
    /// is named no holder: the list's word says so in the shadow's place
    /// ([`PoolMembers::second`]), and the shadow's road decides it. A
    /// document that names neither pays one test: its path holds nothing
    /// else of a shadow or a canary.
    ///
    /// A request whose profile reads a named signal is decided with its
    /// list's signal cells in its facts, made of that one snapshot
    /// ([`signals::decide`]). A request whose binding holds its workers to
    /// labels is held to the workers that carry them, ahead of every way
    /// its decision can run ([`binding_labels::decide`]). One word of the
    /// document and one of the list stand ahead of both
    /// ([`PoolMembers::asks_ahead`]), and one call out of line, which
    /// takes either road. A document none of whose stages reads a signal
    /// and none of whose bindings lists a label pays one test.
    ///
    /// `asker` is a controller's word of the ask, which the limits' step
    /// and the hold of an admission read on that call's road and no other
    /// decision does ([`Self::decide_without_lease_beside`]). A host's own
    /// call hands a value of no size for it ([`NoAsker`]), and so no word.
    ///
    /// `lent` is what the pass that places the request lends
    /// ([`Self::placed_or`], [`single::Lent`]): the room of the request's
    /// answer, and the place of the pass's own word of it. Both go down
    /// the plain road to the lookup that names a request's holders. A
    /// decision made inside a lent tree's walk is written into the room,
    /// and the word says so: the value answered then states none. Every
    /// other decision is answered as its value, and an entry that answers
    /// values lends nothing.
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
        // Under a document that asks a word ahead the list's word says
        // whether this request is asked one, at the request's own phase.
        // The labels' word is folded into the list's and tested behind the
        // call, not here: a test of it here, a second way to the call, cost
        // a request that is asked no word four instructions, counted with
        // Callgrind.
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

    /// States the place `at` as the calling thread's word over the facts
    /// of `request`, a made request whose call found its binding ahead of
    /// the making ([`Made::lent`]): the decision made next takes its
    /// binding by that word
    /// ([`Engine::lend_binding`](crate::engine::Engine::lend_binding)).
    /// The word ends where what this answers is dropped, behind that
    /// decision ([`Self::placed_or`]). So the labels' road lends the place
    /// its own lookup found ([`binding_labels::decide`]).
    ///
    /// Cold and out of line: a request that is lent no place runs none of
    /// it. The decision itself keeps its one caller, whether a word is
    /// stated or not: called from a second place, a build left a part of
    /// it out of line under every request the call makes, 27 instructions
    /// on each, counted with Callgrind.
    #[cold]
    #[inline(never)]
    #[must_use = "the word stands until this ends"]
    fn lend_made(self, at: usize, request: &Request<'_>) -> impl Drop {
        self.document.spec.engine().lend_binding(&request.facts, at)
    }

    /// [`Self::decide_made`] behind its choice of the snapshot: the
    /// decision of a made request that stands alone over `loads`, by the
    /// live profile of its phase's binding and, where the binding names
    /// one, its shadow behind
    /// it. A request that is lent its list's signal cells is decided here
    /// too, as the copy that carries them ([`signals::lend`]), and so is
    /// one held to the workers that carry its binding's labels
    /// ([`binding_labels::decide`]).
    ///
    /// `maker` is the request's own, handed on for its entry in a token
    /// tree or a placement map its host lends. A copy that carries signal
    /// cells is decided inside that tree or map like the request it was
    /// made of, and hands its maker as a trait object
    /// ([`signals::decide`]). `late` is handed on with it
    /// ([`Self::decide_into`]).
    ///
    /// `stepped` is the road's word of a step taken inside the decision
    /// ([`single::Stepped`]): the form stated here runs behind it. Every
    /// caller but the hold's states none, and its copy of this function is
    /// the code it was.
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

    /// [`Self::decide_with_loads`] for a caller that lends the room of the
    /// request's answer and the place of its own word of it (`lent`,
    /// [`Self::decide_made`]). Both go on to the plain road, the binding's
    /// own profile with no canary and no shadow ([`single::decide_lent`]),
    /// and to no other. A caller that lends nothing is
    /// [`Self::decide_with_loads`], which is this function behind no call.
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
        // Under a document that names a shadow or a canary the list's word
        // says whether this binding does. So it says which model's requests
        // are named their holders by the request, under a document that
        // matches by one.
        if self.document.any_second {
            let (model, phase) = (request.facts.model, request.facts.phase);
            match members.second(&self.document.spec, model, phase) {
                // The canary decides the requests it takes, and the
                // binding's own profile every other, as under no canary. A
                // request the canary decides asks no shadow: a shadow's
                // answer is held against the binding's own profile's.
                Second::Canary(canary, _) if canary.takes(&request.facts) => {
                    // A canary profile that reads a ring by a place of
                    // its own is stated that profile's places, where this
                    // engine's call made the request: one test here, and
                    // the statement stands out of line.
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
        // The plain road alone is lent the room and the place of the word:
        // each road above has answered its value by here.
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

    /// The whole decision of the plain single request `made` states, with
    /// no request made: over its bare facts ([`Self::decide_bare_at`]),
    /// under a seed drawn as a making draws one ([`fresh_seed`]) and at
    /// the instant `clock` reads. For a place whose decision reads of a
    /// request its seed and the instant alone ([`single::Ahead::Bare`]).
    ///
    /// Out of line, with the seed's draw and the clock's read in it: a
    /// request that is made pays nothing for it.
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

    /// [`Self::decide_bare`] under `seed` and at `now`: the decision over
    /// the bare facts of the request ([`Made::bare`]), written into
    /// `whole`. It is the decision the request made is given at that seed
    /// and instant ([`Self::decide_made`]): the same pick, the same lease,
    /// and the same word to each stage that takes one. Under a document
    /// where the counts of sends, with the load limits of an admission another
    /// binding names, are all that take a word of a lease, the pick is the
    /// same and no lease is issued: the placement owes its send
    /// ([`single::issued_bare`]). It states no later
    /// decode, as a single request over one list states none, and it steps
    /// toward a sample as every whole decision does ([`sample::whole`]).
    ///
    /// The place's profile keeps no signal's column and its binding names
    /// no shadow, so the decision is the live profile's alone
    /// ([`single::Unmade`]), over the snapshot a made request's reads.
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

    /// The first target of the decision the bare facts `facts` are given
    /// over `members` at `now` ([`Self::decide_bare_at`]), with no request
    /// made and nothing else of that decision kept: the seed is the one
    /// `facts` state, and the instant is written into them. For a place
    /// under `profile`, whose decision of such a request is its picker's
    /// draw of two rows, as every single place is under the document that
    /// asks it ([`document::SingleFirst::Drawn`]).
    ///
    /// Under a document that matches by a fact of the request, `facts`
    /// state what a match reads of the request beside the bare facts
    /// ([`first_ask::FirstAsk::drawn_by_request`]), and `profile` is the one
    /// of the binding they find. The decision that answers where the draw
    /// is not asked finds the same binding by them.
    ///
    /// Over a list of two workers or more that stands and states no
    /// engine's ranks, the draw alone is asked
    /// ([`records::pick_drawn`](super::records::pick_drawn)):
    /// its two rows are written, scored and ordered, and no decision is
    /// made. With every row kept the draw's pick of a seed is the whole
    /// pass's at any size, so it is asked under the size a decision asks
    /// its own draw from too ([`Engine::drawn_for`]): that size weighs a
    /// draw against a pass, and here the draw stands against a whole
    /// decision. A list of one worker has no second row to draw. Over
    /// every other list, and where the draw names no worker, the decision
    /// itself answers by the same facts ([`Self::first_decided`]).
    ///
    /// The loads are the ones a request that gives none is decided by: the
    /// newest the task keeps, under a document that reads them.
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
        let kept = self.document.reads_loads.then(|| self.loads.newest());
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

    /// [`Self::place_drawn`] for a plain request that states a rule of
    /// its route (`takes`, the rule as its caller asks it): the first
    /// target of the profile's draw of two, made among the workers the
    /// rule takes
    /// ([`records::pick_drawn_ruled`](super::records::pick_drawn_ruled)).
    /// The rule is asked of the workers the draws land on and of no
    /// other: of two, where it takes both and every test keeps both.
    ///
    /// `None` where that draw is not asked of the list or holds no two
    /// rows: a list under sixteen workers, where a refused row ends a
    /// draw; a list that holds an engine's ranks; and a draw whose bound
    /// of refused rows ran out, as under a rule that takes few workers.
    /// The call then asks the rule of the list and decides among the
    /// workers it takes, as it does for every other request so held.
    ///
    /// The draw is asked whether the list stands or not. From sixteen
    /// rows on a draw is made again behind a row a test refuses, so a
    /// worker that is not ready is drawn past, as one the rule refuses
    /// is.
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
        let kept = self.document.reads_loads.then(|| self.loads.newest());
        let loads = kept.as_ref().and_then(|newest| newest.as_ref());
        let live = super::records::Live::of_front(engine, &self.clock, now, loads, None)
            .turning(&members.rotation.0);
        facts.now_micros = live.now_micros();
        let workers = members.workers();
        super::records::pick_drawn_ruled(engine, records, profile, workers, &live, facts, takes)
    }

    /// The first target and any veto lifted by the full pass. As on a first
    /// attempt without a route rule, skip the top scores when no stage or
    /// sample reads them.
    ///
    /// Out of line: a draw that names its worker runs none of it.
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

    /// The decision's pass: the place it answers, or its whole decision
    /// written into `whole` with whether the request made stated the later
    /// decode.
    ///
    /// `plain` is asked once, ahead of the request's making: what the
    /// request states where it is plain ([`Plain`]). `None` asks no pick
    /// over the request's list: the request is not plain, or its caller
    /// asked that pick itself ahead of this pass and it kept nobody. A
    /// request its call held to the workers its route's rule takes, or to
    /// the ones that meet its hard demand, is not plain: `late` says so,
    /// and its one pick is among those workers ([`Made::held`]). A retry
    /// that call made is not plain either: on the call's first ask `late`
    /// says what it states, and its one pick is among the workers its
    /// route's rule takes, off the workers it tried ([`Made::retried`],
    /// [`PoolMembers::pick_retry`]), where the document allows it
    /// ([`InForce::picks_retries`]).
    ///
    /// A request whose caller asked its pick ahead may be lent the place
    /// that ask's lookup found for its binding ([`Made::lent`]). The word
    /// is read where no pick is asked here, stated behind the request's
    /// making ([`Self::lend_made`]) and ended behind its decision, which
    /// runs no lookup of its own.
    ///
    /// A plain request the engine's own call states (`late`) is not made
    /// where its place's whole decision reads no fact of it beside its
    /// seed and the instant ([`Self::decide_bare`]). Nor is it made where
    /// its place is a labelled one that one pick decides among the workers
    /// that carry the labels ([`single::labelled`]). Nor is it made where
    /// its place is a charged one: it is charged, and one pick answers
    /// ([`place::charged_made`]; [`place::labelled_made`] at a labelled
    /// place). Under a document that takes a word on a lease and keeps no
    /// sample, that pick is answered as a pick of no limit is there: its
    /// place, or the pick noted with its lease ([`single::noted`]).
    ///
    /// A pick noted for a request the engine's own call states keeps the
    /// answer of its one read of its worker ([`Made::pick_read`]): the
    /// call's walk reads that worker no second time.
    ///
    /// A single request that call made holds no lease
    /// ([`single::issued_where_kept`]) under a document where a count of
    /// sends is all that takes a word of a lease: its placement owes its
    /// send.
    ///
    /// A made single request that a limit of tokens charged keeps its
    /// lease, whatever the document hears of one: the end of that lease
    /// trues the limit up. The request says so itself, in the word its
    /// decision leaves beside itself ([`Beside::Kept`]), which the pass
    /// tests where it tested for a shadow's word. Every other request of
    /// such a document is placed and leased as under no limit of tokens,
    /// and the pass of a document that states none runs what it ran.
    // In line in each entry's pass: as a call of its own under the engine's
    // own call it cost a request 10 instructions, counted with Callgrind.
    // The crate's own test program calls it: there each caller's closure
    // makes an entry's pass of its own (`decide_into`), and a body in line
    // would be laid in every one of them.
    #[cfg_attr(not(test), inline(always))]
    fn placed_or(
        self,
        maker: &impl LendsLists,
        late: Option<&Made<'_, '_>>,
        plain: impl FnOnce() -> Option<Plain>,
        clock: impl FnOnce() -> Instant,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Result<Option<AlonePick>, DecisionRefused> {
        // A plain single request of a place one pick decides is decided
        // ahead of its making: the pick reads no fact of it. A request of
        // another phase asks no cell here.
        let mut picked = None;
        // The cell the pick asked, with the value it gave.
        let mut asked = None;
        // The place the call's ask ahead of the request lent its decision:
        // read where the request asks no pick here.
        let mut lent_at = None;
        // The one list of a request whose maker lends one. A request the
        // engine's own call made (`late`) is the maker itself, and lends
        // its lists where they stand ([`Made::lists`]): asked for by
        // value, it copied them whole at each ask. A host's own maker
        // hands its lists by value, and is asked as before. The closure
        // takes `late` by value, as the one of a pair's hashes below
        // does: a word that a closure borrows may stay in memory, where
        // a host's own entry, which hands none, tests it at each read.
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
        // The place one pick decides, with the list's value it was picked
        // over and what its request states. Under a document that states
        // a priority or reads one a host's own maker is not taken at its
        // word that its request is plain: the request is made, and its
        // band cut. The engine's own call states the band that it made,
        // cut already.
        let cuts = late.is_none() && self.document.cuts_bands;
        let found = match (plain().filter(|_| !cuts), single()) {
            (Some(plain), Some(lent)) if plain.phase == Phase::Single => {
                // The engine's own value of the list, asked of its cell.
                let members = self.members_of(lent);
                asked = Some((lent.cell, members));
                match single::alone(self, maker, plain, members) {
                    single::Ahead::Place(pick) => Some((pick, members, plain)),
                    // No pick decides the place, and its whole decision
                    // reads of a request its seed and the instant alone. A
                    // request the engine's own call states is decided over
                    // its bare facts, under a seed drawn as its making
                    // draws one: none is made. A host's own maker states
                    // its request's seed at the making, so it makes it.
                    single::Ahead::Bare => {
                        if let Some(made) = late {
                            self.decide_bare(made, plain, members, clock, whole);
                            return Ok(None);
                        }
                        None
                    }
                    // The place is a charged one. A request the engine's
                    // own call states is charged and picked with none
                    // made, where the document's word says that a pick
                    // leaves nothing unsaid: one call, out of line. A
                    // host's own maker makes its request, as before.
                    //
                    // Under a document that takes a word on a lease and
                    // keeps no sample the same call charges and picks,
                    // behind one test more. The pick then goes on as a
                    // pick of no limit does: the place where nobody
                    // takes a word of it, and else noted, below.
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
                    // The short path names no pick, and the place may be
                    // a labelled one, one pick's among the workers that
                    // carry the labels: one call, out of line, for a
                    // request the engine's own call states. Its pick is
                    // the whole answer: the document's word says that it
                    // takes no word on a lease and keeps no sample. Under
                    // a document that names no such place a request made
                    // pays this one test. A host's own maker makes its
                    // request, as before: its entry holds none of this
                    // arm.
                    single::Ahead::Made if late.is_some() && self.document.picks_labelled => {
                        let model = maker.model();
                        let pick = single::labelled(self, model, plain, members);
                        if let Some(pick) = pick {
                            return Ok(Some(pick));
                        }
                        // No labelled pick. A labelled place under a limit
                        // is charged ahead of its pick, out of line: one
                        // test more, under a document that names one.
                        if let Some(made) =
                            late.filter(|_| self.document.first_ask.charges_labelled)
                        {
                            let charged = place::labelled_made(self, made, plain, members, whole);
                            if let Some(answer) = charged {
                                return Ok(answer);
                            }
                        }
                        None
                    }
                    single::Ahead::Made => None,
                }
            }
            // A call's request that was held ahead of its first ask to the
            // workers its route's rule takes, or to the ones that meet its
            // hard demand, and is plain but for their places
            // ([`Made::held`]): its pick is among those workers. A host's
            // own maker hands no such request.
            (None, Some(lent)) => {
                // A request whose pick its caller asked ahead of this pass
                // comes here, and it alone is lent a place.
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
                                // A rule that panicked at the pick is asked
                                // no more, and the pass ends here: the call
                                // raises the panic behind it.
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
            // No stage takes a word of the request and the document keeps
            // no sample: the place is the whole answer.
            let document = self.document;
            if !document.leases_or_samples {
                return Ok(Some(pick));
            }
            // A document that keeps a sample and takes no word: the place
            // is the whole answer all the same, counted toward the thread's
            // next sample behind the pick.
            if !document.hears_leases() {
                sample::place(self, maker, pick, members, clock);
                return Ok(Some(pick));
            }
            // The session table alone takes a word, and it has none for the
            // pick, made under a binding that names no rule or for a
            // request that states no key of its rule: the place is the
            // whole answer with no second read of its worker, as under a
            // document that takes no word. A held request's pick over a
            // list at rest read none, there and here.
            if !document.hears_leases_of(SessionVerdict::None) {
                if document.samples {
                    sample::place(self, maker, pick, members, clock);
                }
                return Ok(Some(pick));
            }
            // The counts of sends, with the load limits of an admission where
            // one is on, are all that take a word, and one pick decides no
            // place of a binding whose admission states a load limit: a charged
            // pick's states rate limits alone, and books nothing. The place is
            // the whole answer of a request the engine's own call states,
            // on the pick's one read of its worker as above: that call's
            // placement owes its send. A host's own maker holds no
            // placement, and its pick is noted.
            if document.first_ask.owes_sends_unadmitted && late.is_some() {
                return Ok(Some(pick));
            }
            picked = Some((pick, members, plain));
        }
        let now = clock();
        if let Some((pick, members, plain)) = picked {
            // The lease states the text's two lengths: the one place a
            // plain request's text is passed over, for its characters.
            let text = (maker.prompt_chars(), maker.prompt_bytes());
            if single::noted(self, pick, members, plain, text, now, whole) {
                // The pick read its worker eligible. The walk of the call
                // that states the request takes that answer, and reads the
                // worker no second time.
                if let Some(made) = late {
                    made.pick_read(pick.place);
                }
                sample::noted(self, maker, now, whole.as_ref());
                return Ok(None);
            }
            // The list holds no worker at the place, and the request is
            // made. Where its pick was a charged one, it was charged
            // ahead of the pick: its call is told so, out of line.
            if let Some(made) = late {
                place::unnoted(self, made, members);
            }
        }
        // The engine's own call makes its request in the band that it
        // made, cut already.
        let mut request = self.made(maker, late.is_some(), true);
        let later = request.constraints.decode_later;
        // A single, and a request of a phase its plan pairs no side of: one
        // profile over its host's one list. The list is asked for by
        // itself, ahead of a pair's two: matched beside them, a single
        // request copied its maker's lists whole to read its one.
        if let Some(lent) = single() {
            if self.stands_alone(request.facts.model, request.facts.phase) {
                // The engine's own value of the list the request was made
                // for: a maker may name its list while it makes the
                // request. The cell the pick asked is not asked again.
                let members = match asked {
                    Some((cell, members)) if ptr::eq(cell, lent.cell) => members,
                    _ => self.members_of(lent),
                };
                let mut said = None;
                // A request whose call ran the engine's lookup ahead of the
                // making is lent what that lookup answered: the word is
                // stated over the facts made, and ends behind the decision.
                let lending = lent_at.map(|at| self.lend_made(at, &request));
                // The caller's room is lent down the plain road, with the
                // place of this pass's own word of it: a decision made
                // inside a lent tree's walk is written into the room, and
                // the word says so. The word is written in line behind the
                // lookup that walk runs in, so its place goes into no call
                // and the pass tests it as a value it holds.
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
                // What the decision left beside itself is settled behind
                // the lease's issue: what a shadow said is counted there,
                // and a request that a limit of tokens charged keeps its
                // lease.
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
                // A decision that left nothing is written into its caller's
                // room once and issued where it stands: as this arm's
                // value the decision was copied out of the arm, into its
                // outcome and into that room. One made inside a lent
                // tree's walk stands in that room already: the value its
                // road handed back is not read, and the pass states the
                // later decode beside it, which the walk does not. The two
                // are issued by one body.
                //
                // The decision of a request the engine's own call made
                // (`late`) goes into a placement and nowhere else, as the
                // decision over its bare facts does. Where a count of
                // sends is all that takes a word of a lease, it is issued
                // no lease: the placement owes its send, and states what
                // the decision says its worker holds to a count that
                // credits a send's remainder. A host's own maker holds the
                // decision and no placement: its pick keeps its lease.
                //
                // The request made keeps the decision's instant with the
                // count its facts state of it, the two a lease would carry
                // ([`made::Dated`]): the placement's send reads them there.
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
        // A request the engine's own call made (`late`) is the maker
        // itself, and lends its lists where they stand
        // ([`Made::lists`]). A maker asked for them hands them by value:
        // the whole record of its lists, written once more a pair.
        let own;
        let lists = match late {
            Some(made) => made.lists(),
            None => {
                own = maker.workers();
                &own
            }
        };
        let decided = match (request.facts.phase, lists) {
            // A pair is decided at its prefill, over its host's two
            // lists. An encode request's three hand its pair's two: a
            // request that states no item here is its pair's alone. The
            // two lists are read where the maker's answer stands: bound
            // by value, they were copied into the arm once more.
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
                // The engine's own call made the request (`late`): its
                // decision is kept behind a placement, so the best rows of
                // its trace are read under a document that keeps a sample
                // or takes the issue, and under no other.
                let unread = late.is_some() && !self.document.reads_best_rows();
                // The pair's answer is built in the caller's room, around
                // the room of its decision: the decision is written there
                // once, where the sides are decided, and its issue reads
                // it there. An admission's two roads write the same room.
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
                    // An admission's road reads off the call's request
                    // whether the decision is its first ask, and the
                    // ticket its host hands back.
                    late,
                    answer,
                );
                sample::whole(self, maker, &request, now, whole.as_ref(), None);
                return Ok(None);
            }
            // A request that hands no list of its own is decided over
            // no worker.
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
}

/// The engine of a gateway's own process, asked for whole decisions.
///
/// It decides over the lists the request's maker hands and reads a worker
/// where the gateway keeps it. It files no lease: an id is taken of a
/// counter, the stages hear the issue inside the decision, on the calling
/// thread, and each later word is told from what the request's guard lends
/// back ([`HeldDecision`]). A lease whose dispatch is never named ends at
/// its guard's drop: no table holds it, and no pass looks for it.
///
/// What every pick shares is the id counter alone, one atomic step on cache
/// lines of its own, which a thread takes once for a run of its single
/// requests' ids. No lock of the engine is waited for, only the one build
/// of a list's records, wires or one-pick profile: a stage's lock is its own.
///
/// A panic in a decision costs that request its decision and is counted
/// ([`DecisionEngine::faults`]). A shadow's panic costs its request nothing
/// and is counted with them. A panic in a stage that hears a word is held
/// here too and counted ([`InProcess::unheard`]): the request goes on.
///
/// The engine tells a word of a lease to stages that take it and to no
/// other. Such a stage is the document in force's where that document
/// issued the lease. For a lease an earlier document issued it is one the
/// document in force kept that stood then ([`InProcess::apply`]). The
/// shadow counts are those of the document in force.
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
    /// The engine's decode entry ([`Decides::decide_decode_under`]) under
    /// `document`: the one in force, or the one that document holds for
    /// the profile a pair named (`InProcess::decode_named`).
    ///
    /// The guard asks only where the pair's prefill is held and its decode
    /// stands chosen. A call that hands no pair's lists is decided over no
    /// worker, and its guard keeps the decode the first pick named.
    ///
    /// `held` is the pair's first decision, beside the key the host's load
    /// guard counts the request under on its first decode, as a
    /// placement's call hands it (`InProcess::decode_placed`): the pair's
    /// decision reads that decode by it ([`pair::decided_again`]). The
    /// entry a guard asks states no key.
    ///
    /// In the crate's own test program the entry stands out of line and
    /// takes its maker behind `dyn`, as [`Self::decide_at`] does and for
    /// its reason.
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
                // An encode request's decode is asked again over its
                // pair's two lists.
                WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                    let read = own.loads_read(maker);
                    let loads = read.snapshot();
                    // The decode asked again is asked which decode it is sent to.
                    let sends_to = |target: &_| maker.sends_to(target);
                    let counted = || maker.session_counted_under();
                    let spec = &own.document.spec;
                    let lends = |shadow| maker.shadow_ring(spec, shadow);
                    // The first decision as the pair's decision reads it:
                    // itself, or a copy that states the key the holder of
                    // the host's guard says ([`pair::counted_as`]). The
                    // copy is made here, where a key is said: a pair's
                    // first decision shares the body behind the call below
                    // and pays for none.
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

/// What the engine hears of a lease, its upkeep and its reads of the
/// document in force.
impl DecisionEngine for InProcess {
    fn say(&self, _: GatewayId, held: &HeldDecision<'_>, said: Said, _: Instant) {
        // A single's word no stage takes is told to nobody. A pair's
        // dispatch may carry its decode's issue: where the document hears
        // any word of a lease, every word of a pair goes to the rule of a
        // lease's words, which says what its stages hear. Where it hears
        // none of them, a pair's word is told to nobody either: such a pair
        // holds its lease for a decode decided later, or is an encode
        // request's. Both rules are of a lease the document in force issued.
        let kind = match said {
            Said::Dispatched(..) => EventKind::Dispatched,
            Said::Completed(_) => EventKind::Completed,
            Said::Released(..) => EventKind::Released,
        };
        // Older leases still tell the issuing stages. Each dispatch also
        // reaches the current counts. A token limit settles out of line.
        let document = self.in_force();
        if held.lease.generation != document.tells_own() {
            self.told_older(&document, held, said);
        } else if match held.lease.side {
            Side::Single => document.takes(kind),
            _ => document.hears_leases(),
        } {
            self.told_in_line(&document, held, said);
        }
        // `sent.in_flight` reads the worker's live guards: a single's end
        // comes behind its guard's drop, and a release behind its unsent
        // unit's end, so the worker's members read less from here.
        if held.lease.side == Side::Single
            && !matches!(said, Said::Dispatched(..))
            && self.reads_in_flight.load(Ordering::Acquire)
        {
            self.in_flight_released_at(&document, held.target.id, held.target.dp_rank);
        }
    }

    // No lease is filed, so no pass ends one: a lease ends at its guard's
    // word or drop. The session keys past their end leave the engine's
    // table here, off the path of a request: from this pass's first run no
    // read of a key sweeps the table. The records of sent prefixes take a
    // bounded step of the work they left waiting. A ticket's turn that no
    // ask followed ends here, and each order of tickets is woken: time is
    // no event of an admission's load limits. A listing that still owes its
    // room leaves the engine behind that: the pass offered the room.
    fn sweep(&self, now: Instant) {
        self.sessions.sweep_due(self.clock.micros(now));
        self.affinity.sweep();
        self.admitted_swept(now);
        self.tickets.sweep(&*self.in_force(), now);
        self.listings.swept();
        #[cfg(feature = "follower")]
        self.asked_swept(now);
        // A controller's engine says what it counted of the leases it
        // named to be put out, in its log alone.
        #[cfg(feature = "controller")]
        self.say_tries(now);
    }

    fn with_spec<R>(&self, read: impl FnOnce(&AppliedSpec) -> R) -> R {
        read(&self.in_force().spec)
    }

    // By the block size the model's cache events taught the host's index,
    // so the index finds the blocks, and by the document's where the index
    // knows none.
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

/// A picker's own pick over `pool`'s word, by one test of a worker's read:
/// a place it picked whose worker's read passes `admits`, or `None` where
/// its pick kept nobody. The test of a place stands here once, for a
/// profile's pick ([`pick_by`]) and for the draws ahead of a whole decision
/// ([`Loaded::pick_assigned`]): the two keep the same workers.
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

/// [`InProcess::pick`] over `members` by one test of a worker's read,
/// compiled once a test: the picker's own pick over the pool's word, then
/// the pass where that pick left the pool open ([`among_recorded`]).
/// Where neither keeps a worker, `kept_nobody` is handed the pool as the
/// pick was handed it.
///
/// `AHEAD` is the pick ahead of a whole decision ([`Loaded::pick_ahead`]):
/// its pass is left out while the list's kept word stands. The pass alone
/// reads it, so the two picks are one text up to the pass.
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
    // A rule that asked every worker and kept none has the pool's answer:
    // the pass would read them all again to name nobody.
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

/// The rows of `members` as the list's records keep them, one a worker
/// in the list's order, each with the id and the DP rank a whole decision
/// reads of its worker: what a pass over the list names a set of its
/// workers by ([`among_listed`]). `None` for a list made with no records
/// ([`InProcess::pool_members`]), which no host lends: a pass makes none,
/// so it keeps nobody of such a list, and the whole decision behind it
/// makes them and picks.
#[inline(always)]
fn rows_of(members: &PoolMembers) -> Option<&[Candidate]> {
    let rows = members.records.get()?.fixed();
    debug_assert_eq!(rows.len(), members.workers.len(), "one row a worker");
    Some(rows)
}

/// How many times over the places a request is held to must hold their
/// list's workers for the request to ask the list whether it rests
/// ([`resting`]): three, so places that are a third of the list or
/// more ask. Behind a published state that moved the question asks every
/// worker of the list once, each at about a quarter of what a pass's read
/// of a worker costs. From that share on it costs a request less than the
/// reads its answer saves the same request.
const ASKS_ITS_LIST: usize = 3;

/// The records of `members` where the list rests, for a request held to
/// `places` of its workers: they are made, with one row a worker
/// ([`rows_of`]), and every worker of the list publishes its routing state
/// available. Such a worker answers its read eligible with no read of its
/// facts, so a pass over any places of the list would keep them all.
///
/// Places that are a third of the list or more ask it
/// ([`PoolRecords::stands`], [`ASKS_ITS_LIST`]): one load where no
/// published state moved, and one question of every worker behind a state
/// that did. Fewer places ask nothing, and read no record of the list: a
/// rule that takes one worker of many reads that worker, as it did.
///
/// `None` for fewer places than that share, for a list no decision made
/// records of, and for one that does not rest: a worker that publishes a
/// veto, or one that publishes no state.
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

/// The most places whose key a request folds with no question to their
/// list of a key it keeps ([`set_at_rest`]): four. The question costs a
/// request what the fold of four rows costs it where the list compares
/// the places, counted with Callgrind, so that few places gain nothing by
/// it. Places the list lent are known by where they stand and cost less
/// to ask of: four or fewer of them are folded all the same.
const FOLDS_ITS_KEY: usize = 4;

/// The key of the set of the workers of `members` at `places`, where the
/// list rests ([`resting`]): the names of their rows, folded in the order
/// of the places ([`RoundRobin::key_with`]). It is the key a pass over
/// those places folds where every worker there passes ([`among_listed`]),
/// and no worker is read for it.
///
/// Where the places are every row of one kind of the list's workers, the
/// list keeps that key, folded once with its records
/// ([`PoolRecords::key_at`]): it is answered as it stands, and no row is
/// folded. The workers that meet a held request's demand are such places
/// where one kind alone meets it, and so are a rule's workers where the
/// rule takes one kind. More places than [`FOLDS_ITS_KEY`] ask the list,
/// and a build with debug assertions holds the kept key to the fold.
///
/// `None` for a list that does not rest, for no place, and where a place
/// names no row: the pass decides those. So it does for places that are
/// under a third of their list ([`ASKS_ITS_LIST`]).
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

/// The pass behind a pick that left its pool open ([`pick_by`]): over
/// every worker of `members`, each named by its row of the list's records
/// ([`among_listed`], [`rows_of`]). The rows are read here and nowhere
/// ahead: a pick that finds its worker reads no record.
///
/// Behind a pick ahead of a whole decision (`AHEAD`,
/// [`Loaded::pick_ahead`]) the pass is left out while the list's kept
/// word stands ([`PoolRecords::lost_under`]): a pass under that word kept
/// nobody, and no published state of the process moved since. A pass
/// that runs and keeps nobody keeps the word ([`PoolRecords::lose`]). The
/// word is read ahead of the pass: what the pass leaves under it is never
/// newer than it says. It is read here, in the pass's own frame: a
/// refused turn whose pass keeps a worker pays the read and no call for
/// it, and the pick calls one pass, as it did.
///
/// Out of line: a pick that finds its worker runs none of it, and pays
/// for none of its room.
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

/// The pass of [`among_recorded`] over `rows`, the rows of `members`.
/// Compiled into the pass of each pick.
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

/// [`InProcess::pick_among`] by one test of a worker's read: the workers
/// of `workers` that pass, listed in the thread's list, and the picker's
/// pick among them. The engine keeps no record of a caller's own list, so
/// each worker is named by its handle's address: one word a worker, and
/// nothing of a worker read for it.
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

/// The pass over the workers `listed` hands, in their list's order, each
/// with its place in the list and with what `named` reads its name of:
/// every worker of a list, or the workers at the places a call is held to
/// ([`Loaded::pick_held`]). The workers that pass `admits` are listed in
/// the thread's list, and the picker picks among them.
///
/// Their set is named by the names of the workers that pass, folded in
/// the list's order ([`RoundRobin::key_with`]), and by nothing of how
/// they were listed. A worker of a list the engine keeps records of is
/// named as a whole decision names its row ([`RoundRobin::name_of`]). So
/// one set of such workers turns one rotation, whichever road reaches it:
/// this pass behind a plain request's refused turn or over a rule's
/// workers, or a whole decision that kept the same rows. A worker that
/// does not pass is named by nothing: `named` is asked of the others
/// alone.
#[inline(always)]
fn among_listed<'w, N>(
    picker: &dyn Picker,
    listed: impl Iterator<Item = (&'w Arc<dyn Worker>, u32, N)>,
    named: impl Fn(N) -> u64,
    admits: impl Fn(RoutingState) -> bool,
) -> Option<usize> {
    PASSED.with(|passed| match passed.try_borrow_mut() {
        Ok(mut passed) => pass_listed(&mut passed, picker, listed, named, admits),
        // A picker asked for a pick from inside its own, on this thread:
        // that pick takes a list of its own.
        Err(_) => pass_listed(&mut Vec::new(), picker, listed, named, admits),
    })
}

/// [`among_listed`] with the list its pass writes: `passed` is emptied,
/// takes the place of each worker that passes, and is what the picker's
/// pick is read in. Compiled into each of the two places that hand a
/// list: a pass builds no value to call it by.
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
    /// The workers of a list that passed a pass, by their place in it: the
    /// calling thread's own list, so a pass allocates nothing after a
    /// thread's first picks.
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

// The one type the crate's own cases hand their makers through: its
// module's doc says why.
#[cfg(test)]
#[path = "../../tests/unit/engine/in_process/handed.rs"]
mod handed;

#[cfg(test)]
#[path = "../../tests/unit/engine/in_process/tests.rs"]
mod tests;
