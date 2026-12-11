//! A loaded plugin and how the host runs it: one compiled component, one
//! kept instance per decider, one `decision` resource per decision
//! per profile that binds the plugin, every call under fuel, and the rules
//! for what a trap, an exhausted budget, an invalid answer or a decline does.

mod bound;
mod clock;
mod runtime;

use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, OnceLock,
    },
    thread::ThreadId,
    time::Instant,
};

use parking_lot::Mutex;
use thread_local::ThreadLocal;
use wasmtime::{component::Component, Store, StoreLimitsBuilder, Trap};

pub use self::{
    bound::{Binder, PluginBinding},
    runtime::Runtime,
};
use self::{
    clock::{
        deadline_ticks, first_deadline, judge, thread_cpu_micros, tick, End, OwnTime, ThreadRing,
        Verdict,
    },
    runtime::Running,
};
use super::{
    bindings::{packed, record, wit, HostState, LogGate, Watch},
    config::{Abi, EventKind, EventSet, Exposure, Failure, FrameBudget, PluginSpec},
    view::{self as marshal, Packed, Records},
};
// The digest is an operator's to read, through the controller's snapshot.
#[cfg(feature = "controller")]
use crate::document::spec::Digest;
// The open decisions are named only by a doc link of this module.
#[cfg(doc)]
use crate::plugins::shared::OpenDecisions;
use crate::{
    document::spec::Needs,
    engine::{decision_slot::DecisionSlot, view::WorkerId},
    plugins::shared::{breaker::Breaker, intern, Budget, Counters, Part},
    tracking::lease::Membership,
    Draw,
};

const MIB: usize = 1 << 20;

/// The frame of an `init` call: instantiation is an apply-time action, so
/// it gets a long one.
const INIT_FRAME_MICROS: u32 = 100_000;

/// The frame of an `observe` call for a plugin whose own budget is unset
/// (there is no request budget to take).
const OBSERVE_FRAME_MICROS: u32 = 1_000;
/// The most elements one table of an instance may hold: a policy's tables
/// are its indirect calls and its handles, hundreds at most.
const TABLE_ELEMENTS: usize = 1 << 16;

/// Tables one store may hold: a component built from one module has the
/// module's and the shim's.
const TABLES: usize = 4;
/// Core instances one store may hold: a component's module, shim and fixup.
const INSTANCES: usize = 8;
/// The fuel frame of a decision resource's destructor, in microseconds at
/// the plugin's calibration. It is guest code run for the host's cleanup,
/// so it has a frame of its own outside the decision's remainder: a spent
/// budget drops no healthy instance.
const DESTRUCTOR_FRAME_MICROS: u32 = 100;
/// A destructor's own bound on the clock, in milliseconds, so one the
/// calibration underprices, or one long on the CPU in its host calls,
/// cannot stretch a decision by a frame. Like every call's bound it counts
/// CPU time of the thread: a destructor the host held is not ended.
const DESTRUCTOR_BOUND_MILLIS: u32 = 2;
const DESTRUCTOR_BOUND_MICROS: u32 = DESTRUCTOR_BOUND_MILLIS * 1_000;

/// Why a component is refused at load.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    #[error("the WebAssembly runtime failed: {0}")]
    Runtime(String),
    #[error("plugin {name}: the component does not compile: {reason}")]
    Compile { name: String, reason: String },
    #[error("plugin {name}: imports {import}; no WASI interface is lent to a policy plugin")]
    Wasi { name: String, import: String },
    #[error("plugin {name}: imports {import}; a policy plugin imports smg:policy/host and the package's own smg:policy/types, nothing else")]
    ForeignImport { name: String, import: String },
    #[error(
        "plugin {name}: does not link against the host's imports or the world's shape: {reason}"
    )]
    Link { name: String, reason: String },
    #[error("plugin {name}: exports neither smg:policy/plugin nor smg:policy/plugin-packed")]
    NoWorld { name: String },
    #[error("plugin {name}: targets smg:policy@{found}; this host accepts {accepted}")]
    Abi {
        name: String,
        found: String,
        accepted: String,
    },
    #[error("plugin {name}: targets smg:policy@{found}; the spec pins abi {pinned}")]
    AbiPin {
        name: String,
        found: Abi,
        pinned: Abi,
    },
    #[error("plugin {name}: memory_mib must be at least 1")]
    Memory { name: String },
    #[error("plugin {name}: fuel_per_micro must be at least 1")]
    Fuel { name: String },
    #[error("the plugins ask {asked} MiB of memory per decider; the budget is {budget} MiB")]
    MemoryBudget { asked: u64, budget: u64 },
    #[error("plugin {name}: init failed: {reason}")]
    Init { name: String, reason: String },
    #[error("plugin {name}: trapped at instantiation: {reason}")]
    Trap { name: String, reason: String },
}

/// Which world a module exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum World {
    /// `smg:policy/policy`: the view as records.
    Record,
    /// `smg:policy/policy-packed`: the view as bytes.
    Packed,
}

enum Pre {
    Record(record::PolicyPre<HostState>),
    Packed(packed::PolicyPackedPre<HostState>),
}

enum Exports {
    Record(record::Policy),
    Packed(packed::PolicyPacked),
}

/// One kept instance: its store, its exports and its marshalling buffers.
struct Instance {
    store: Store<HostState>,
    exports: Exports,
    records: Records,
    packed: Packed,
    snapshot: Vec<u64>,
    /// The position in its plugin's membership feed this instance has heard
    /// up to; zero: it is new to the feed.
    heard: u64,
    /// The feed's list and changes, copied out for one catch-up.
    members: Vec<WorkerId>,
    changes: Vec<Kept>,
    /// The instance's number on its plugin: a resource is live only on the
    /// store that made it.
    generation: u64,
    /// Its share of its plugin's count of live instances.
    #[cfg(feature = "controller")]
    _stands: Stands,
}

/// One live instance in its plugin's count ([`Plugin::shown`]): counted
/// when the instance is made, uncounted when it is dropped, wherever that
/// is.
#[cfg(feature = "controller")]
struct Stands(Arc<AtomicU64>);

#[cfg(feature = "controller")]
impl Stands {
    fn among(standing: &Arc<AtomicU64>) -> Self {
        standing.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(standing))
    }
}

#[cfg(feature = "controller")]
impl Drop for Stands {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// What one guest call runs under: the fuel cap of its frame and the
/// decision's remaining fuel (the grant is the smaller), the frame's latency
/// bound, the decision's clock (`None` reads the live one) and its draw
/// sequence (`None` leaves the instance's own).
struct Frame<'a> {
    cap: u64,
    /// The decision's budget, or a call's own outside every decision
    /// ([`Budget::alone`]); a grant draws it down by the call's fuel at the
    /// plugin's calibration.
    budget: &'a mut Budget,
    fuel_per_micro: u64,
    frame_micros: u32,
    now: Option<u64>,
    draw: Option<&'a mut Draw>,
    /// A call whose answer is nobody's (the destructor): its answers and
    /// declines are not counted; its faults are.
    quiet: bool,
    /// The decision's number on this thread, zero outside one: the key of
    /// the plugin's own spend in the decision.
    decision: u64,
}

/// What became of one guest call.
enum Call<T> {
    Answered(T),
    /// The guest declined the stage; the instance stands.
    Declined,
    /// A trap, an exhausted budget or an invalid answer; the instance is
    /// gone and the breaker counted it.
    Failed,
    /// The decision's budget has no fuel left for this call: the rest of
    /// the decision falls back.
    BudgetGone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    Trap,
    /// The frame ran out, on fuel or on the clock. Under a grant the
    /// decision's remainder clamped, it is the plugin's fault too: its calls
    /// together exceeded the decision's budget.
    Fuel,
    Invalid,
}

/// The counters of one plugin, read through [`Plugin::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Stats {
    /// Stage calls the guest answered.
    pub answered: u64,
    /// Stage calls the guest declined.
    pub declined: u64,
    /// Calls that trapped.
    pub traps: u64,
    /// Calls that ran past the plugin's own frame: out of fuel under a grant
    /// its own spend bounded, or past their bound on the thread's CPU clock
    /// (the wall clock where a host has no thread clock).
    pub fuel_exhausted: u64,
    /// Decisions whose frame budget was gone on arrival: no call, the stages
    /// fell back, the breaker counted a budget hit.
    pub budget_gone: u64,
    /// Opens and calls the decision's remainder ended short of the plugin's
    /// own bounds (granted less than their frame, by a plugin that did not
    /// consume the budget alone): no call, a call out of fuel (its instance
    /// is dropped mid-call), or a cold slot's `init` clamped below its cost.
    /// The stage fell back; the breaker, which judges a plugin against its
    /// own frames, counted nothing. On a host with a thread clock, a call no
    /// clock reading covered spends only its fuel, so a call starved by a
    /// host hold before it is counted here (and in `unread`, where the time the earlier calls
    /// took would have made it the plugin's own).
    pub budget_spent: u64,
    /// Calls whose answer broke a validity rule.
    pub invalid: u64,
    /// Decisions bypassed by the open breaker.
    pub bypassed: u64,
    /// Decisions a packed plugin skipped for a request its form cannot carry.
    pub too_long: u64,
    /// Instances created, in all.
    pub instantiations: u64,
    /// Instances made outside the apply's warm-up: a cold slot's next
    /// decision or event, or the rebuild at a decision's close after a fault.
    pub lazy_instantiations: u64,
    /// Fuel the answered, declined and failed calls consumed, in all.
    pub fuel_used: u64,
    /// `observe` calls made.
    pub observed: u64,
    /// A lease's events and signals dropped: notified on a thread that names
    /// no decider and is not a decider of its own (no instance of the plugin
    /// came to stand in its slot), so no instance was theirs to reach and
    /// none was made. The first writes the plugin's one warning. Membership
    /// changes go through the feed and are never dropped.
    pub events_dropped: u64,
    /// Late calls the host held that answered or declined, by a reading: the
    /// wall clock put the call at or past its bound in whole ticks, and the
    /// thread's CPU clock, read at the call's start and end, says the thread
    /// had less than the bound. A signal of the host (a starved or throttled
    /// thread), never a failure of the call: the hold drops no instance and
    /// moves no breaker. A hold excuses lateness, never a fault: a held call
    /// that failed by itself (a trap, its fuel) is that failure alone, and an
    /// answer the stage then refuses is counted in `invalid` as well as
    /// here. A thread reads its clock at a call's start only while armed
    /// (`unread`), so a quiet thread's first hold is not counted here.
    pub stalls: u64,
    /// Events no clock reading covers; each arms its thread:
    /// - a late call: the wall clock put it at or past its bound in whole
    ///   ticks, the bound did not end it, and its thread had not read its
    ///   clock at the call's start. The host held it or it overran a bound
    ///   its fuel did not price; nothing says which, so the call is sampled
    ///   at the time it took;
    /// - a call that ran out under a remainder where the plugin's unread
    ///   calls decide whose it was: by their fuel the budget's, by their
    ///   time the plugin's. It is the budget's, and `budget_spent` counts it
    ///   too. One call can be both kinds, and counts twice;
    /// - a decision's sample slow by unread time alone, on a thread nothing
    ///   armed: past half of its frames, or past them, by the time its calls
    ///   and a cold slot's `init` took, and short of that mark by their fuel.
    ///
    /// For the next 128 decisions the plugin samples on an armed thread,
    /// each of its calls and a cold slot's `init` reads the clock at its
    /// start, and at its end unless it is a call that is not late and whose
    /// fuel covers its time. That window is short on a busy thread (128 ms
    /// at a thousand decisions a second), so a host that holds a thread less
    /// often leaves every hold here and none in `stalls`: read the two
    /// together. A decision's sample where the bound ended one of the
    /// plugin's calls under the plugin's own bound arms its thread too but
    /// is never counted here: at its bound a call is the plugin's.
    pub unread: u64,
    /// Times the breaker opened.
    pub breaker_opens: u64,
}

#[derive(Default)]
struct Tally {
    answered: AtomicU64,
    declined: AtomicU64,
    traps: AtomicU64,
    fuel_exhausted: AtomicU64,
    budget_gone: AtomicU64,
    budget_spent: AtomicU64,
    invalid: AtomicU64,
    bypassed: AtomicU64,
    too_long: AtomicU64,
    instantiations: AtomicU64,
    lazy_instantiations: AtomicU64,
    fuel_used: AtomicU64,
    observed: AtomicU64,
    events_dropped: AtomicU64,
    stalls: AtomicU64,
    unread: AtomicU64,
}

fn bump(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
}

/// How many membership changes a plugin's feed keeps for instances behind
/// it. An instance further behind hears the current list, ids and no pool,
/// so a `Left` among the changes it missed is not delivered.
const FEED_CHANGES: usize = 64;

/// The membership feed of a plugin that observes membership: the one
/// hand-over to every instance of the plugin. The host hands a change once,
/// on any thread, with no guest call there ([`Plugin::hand`]); each
/// instance hears what is past its own position before its decider's next
/// decision or notified event, one call per change ([`Plugin::catch_up`]).
struct Feed {
    /// The position of the last change, zero before the first: what an
    /// instance compares its own with, without the lock.
    place: AtomicU64,
    told: Mutex<Told>,
}

/// What the host handed of the membership.
struct Told {
    /// The current membership: the last snapshot, with each later change
    /// folded in.
    members: Vec<WorkerId>,
    /// The last changes, newest last, at most [`FEED_CHANGES`]. A snapshot
    /// is `None`: `members` holds it.
    changes: VecDeque<Option<Kept>>,
}

/// A membership change as the feed keeps it: the host's change case for
/// case, with a `Left`'s model names owned once for every instance that
/// hears it. A snapshot is not kept here: the feed's list holds it.
#[derive(Clone)]
enum Kept {
    Added(WorkerId),
    Removed(WorkerId),
    Replaced { old: WorkerId, new: WorkerId },
    Relabelled(WorkerId),
    Resized(WorkerId),
    Left { id: WorkerId, models: Arc<[String]> },
}

impl Kept {
    /// The change as the host handed it.
    fn word(&self) -> Membership<'_> {
        match *self {
            Self::Added(worker) => Membership::Added(worker),
            Self::Removed(worker) => Membership::Removed(worker),
            Self::Replaced { old, new } => Membership::Replaced { old, new },
            Self::Relabelled(worker) => Membership::Relabelled(worker),
            Self::Resized(worker) => Membership::Resized(worker),
            Self::Left { id, ref models } => Membership::Left { id, models },
        }
    }
}

impl Feed {
    fn new() -> Self {
        Self {
            place: AtomicU64::new(0),
            told: Mutex::new(Told {
                members: Vec::new(),
                changes: VecDeque::with_capacity(FEED_CHANGES),
            }),
        }
    }
}

/// What a named decider keeps of a plugin between its decisions: its
/// instance and its latency ring.
struct Rest {
    instance: Option<Instance>,
    ring: ThreadRing,
    /// The address of the working place the state was last brought to,
    /// zero before the first: a give-back from any other place is late.
    at: usize,
}

impl Rest {
    fn new() -> Box<Self> {
        Box::new(Self {
            instance: None,
            ring: ThreadRing::new(),
            at: 0,
        })
    }
}

/// One named decider's place of rest: empty until the decider first acts.
type Resting = Mutex<Option<Box<Rest>>>;

/// What a thread is to a plugin, beside what is in its working slot.
#[derive(Clone, Copy, Default)]
struct Standing {
    /// An instance came to stand in the thread's slot under no name (the
    /// thread decided, warmed or took the apply's own): it is a decider of
    /// its own, and the events it notifies reach its instance.
    own: bool,
    /// The named decider whose kept state the thread holds (its instance in
    /// the working place), from when it is brought until it is given back.
    lent: Option<DecisionSlot>,
}

/// A thread's working place for a plugin: its slot and what the thread is
/// to the plugin, under one key. The mark of a lent state sits beside the
/// slot it marks, so whoever reads the slot reads the mark, including a
/// thread that takes the place of one that exited and left both.
#[derive(Default)]
struct Working {
    standing: Cell<Standing>,
    /// The number on this thread of the decision whose open brought the
    /// hold in this place or last checked it, zero where none did: its later
    /// opens take the hold as theirs. No later decision gets that number
    /// here: the thread's count rises by one per decision, and a thread that
    /// takes an exited thread's place takes its count too
    /// ([`OpenDecisions`]). A field of its own keeps the copied `Standing`
    /// small: a bring stores this and does not read it.
    checked: Cell<u64>,
    slot: RefCell<Option<Instance>>,
}

/// The apply's own instance (`init` ran at the load, and its failure was the
/// apply's), kept apart until a decider needs one. The loading thread takes
/// it at its first need, as if it had stood in its slot since the load; a
/// named decider that needs an instance takes it if it asks first. So a
/// host that names its deciders makes as many instances as it has
/// deciders, whichever thread loads, if it warms them before the loading
/// thread notifies anything ([`Plugin::warm`]).
struct Spare {
    instance: Mutex<Option<Instance>>,
    /// Whether the instance still waits: read before the lock.
    left: AtomicBool,
    /// The thread that loaded.
    by: ThreadId,
}

/// A named decider's kept state on a thread for one call outside a
/// decision: given back at the drop, where this hold brought it.
struct Lent<'a> {
    plugin: &'a Plugin,
    /// The thread's working place; the call reads its slot.
    working: &'a Working,
    brought: bool,
}

impl Drop for Lent<'_> {
    fn drop(&mut self) {
        if self.brought {
            self.plugin.rest(self.working);
        }
    }
}

/// A loaded plugin, shared by every profile that binds it and every thread
/// that decides.
pub struct Plugin {
    runtime: Arc<Runtime>,
    name: &'static str,
    abi: Abi,
    world: World,
    pre: Pre,
    config: Vec<u8>,
    memory_mib: u32,
    frame: FrameBudget,
    exposure: Exposure,
    needs: Needs,
    observes: EventSet,
    failure: Failure,
    log: super::config::LogLimit,
    counters: Counters,
    breaker: Breaker,
    tally: Tally,
    /// A thread's working place, by `thread_local`'s thread id. Its slot
    /// holds the kept instance of a thread that names no decider, and is
    /// where a named decider's instance is brought for a decision or a
    /// notified event. `thread_local` recycles an exited thread's id, so a
    /// later thread may adopt the instance a dead one left: an instance is
    /// `Send`, one live thread holds an id at a time, and the adopter keeps
    /// it warm. An adopter also reads a state the dead thread left lent
    /// there, and gives it back before it acts under another name or none.
    /// Under that decider's own name it checks the hold at its first act:
    /// the state is kept if the rest still names this place, and replaced by
    /// the state at rest if not.
    places: ThreadLocal<Working>,
    /// Where each named decider's kept state rests between its decisions,
    /// one place per name ([`DecisionSlot`]), made at the first named use.
    /// A place's lock is taken where a decision brings the state and where
    /// it gives it back, never by a stage call. It is uncontended unless a
    /// host lets two threads act as one decider at once: the second then
    /// finds no instance and makes one, and the state of the later bring is
    /// kept, whichever of the two gives back last.
    rests: OnceLock<Box<[Resting]>>,
    /// Per thread: the thread's own instance (it also decides under no
    /// name) while a named decider's stands in its working slot.
    aside: ThreadLocal<RefCell<Option<Instance>>>,
    /// The apply's own instance, until a decider needs one.
    spare: Spare,
    /// Whether the plugin's one warning of a dropped event is written.
    drop_said: AtomicBool,
    /// The membership feed, for a plugin that observes membership.
    feed: Option<Feed>,
    /// Instances made so far; numbers each.
    generations: AtomicU64,
    /// Per thread: this decision emptied the slot (dropped its instance), so
    /// its later opens make no instance and its close rebuilds it.
    emptied: ThreadLocal<Cell<bool>>,
    /// Per thread, in order:
    /// - the decision's number;
    /// - the plugin's own time in it (constructor and stage calls): its
    ///   spend. A call the budget ends is charged to the plugin only once
    ///   that spend reached the decision's budget, and it is the plugin's
    ///   part of the decision's latency sample;
    /// - the frames of those calls, in microseconds: what the sample is
    ///   taken over where they are less than the budget;
    /// - whether the bound ended one of them under the plugin's own bound.
    spent: ThreadLocal<Cell<(u64, OwnTime, u64, bool)>>,
    /// Per thread: the latency ring and its arm. One sample per decision:
    /// the plugin's own charged time in it and a lazy `init` the decision
    /// paid, over the decision's frame ([`Budget::sample_frame`]). Kept
    /// across rebuilds, so a plugin dropped every decision still completes
    /// a window.
    latency: ThreadLocal<RefCell<ThreadRing>>,
    /// Per thread, in order:
    /// - this plugin's part in the open decision: its number, the plugin's
    ///   opens of it still to close (each side of a pair and each binding),
    ///   so the sample is taken at the plugin's last close, and whether the
    ///   plugin already failed it. The decision is the breaker's unit, so it
    ///   counts one failure however many opens fail;
    /// - the time of a lazy `init` the decision paid, at its two ends: part
    ///   of its sample, not of its spend;
    /// - the sum of those inits' frames.
    decision_opens: ThreadLocal<Cell<(Part, OwnTime, u64)>>,
    /// Per thread: the number of the decision whose open caught the thread's
    /// instance up with the membership feed, once per decision, at the
    /// plugin's first open of it that reaches the instance. Zero: none yet.
    heard_in: ThreadLocal<Cell<u64>>,
    /// The digest of the component's bytes as the host passed them, hashed
    /// once at load, for operators ([`Self::shown`]).
    #[cfg(feature = "controller")]
    digest: Digest,
    /// The count of live instances ([`Stands`]).
    #[cfg(feature = "controller")]
    standing: Arc<AtomicU64>,
}

impl fmt::Debug for Plugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plugin")
            .field("name", &self.name)
            .field("abi", &self.abi)
            .field("world", &self.world)
            .finish_non_exhaustive()
    }
}

impl Plugin {
    /// Compiles and checks `spec`'s component, instantiates it once on this
    /// thread and runs `init`; an `init` failure fails the load, so a spec
    /// apply that loads its plugins fails whole.
    pub fn load(runtime: &Arc<Runtime>, spec: PluginSpec) -> Result<Arc<Self>, LoadError> {
        let name = spec.name.clone();
        if spec.memory_mib == 0 {
            return Err(LoadError::Memory { name });
        }
        if spec.fuel_per_micro == 0 {
            return Err(LoadError::Fuel { name });
        }
        let component =
            Component::new(&runtime.engine, &spec.component).map_err(|e| LoadError::Compile {
                name: name.clone(),
                reason: format!("{e:#}"),
            })?;
        let ty = component.component_type();
        for (import, _) in ty.imports(&runtime.engine) {
            if import.starts_with("wasi:") {
                return Err(LoadError::Wasi {
                    name,
                    import: import.to_string(),
                });
            }
            // A component of the world imports the package's `types` for its
            // definitions and `host` for its functions; nothing else.
            if import_version(import, "smg:policy/host").is_none()
                && import_version(import, "smg:policy/types").is_none()
            {
                return Err(LoadError::ForeignImport {
                    name,
                    import: import.to_string(),
                });
            }
        }
        let mut found = None;
        for (export, _) in ty.exports(&runtime.engine) {
            if let Some(version) = import_version(export, "smg:policy/plugin-packed") {
                found = Some((World::Packed, version));
            } else if let Some(version) = import_version(export, "smg:policy/plugin") {
                found = Some((World::Record, version));
            }
        }
        let Some((world, version)) = found else {
            return Err(LoadError::NoWorld { name });
        };
        let abi = Abi::parse(version)
            .filter(|a| a.accepted())
            .ok_or_else(|| LoadError::Abi {
                name: name.clone(),
                found: version.to_string(),
                accepted: Abi::accepted_range(),
            })?;
        if let Some(pinned) = spec.abi {
            if pinned != abi {
                return Err(LoadError::AbiPin {
                    name,
                    found: abi,
                    pinned,
                });
            }
        }
        let link = |e: wasmtime::Error| LoadError::Link {
            name: name.clone(),
            reason: format!("{e:#}"),
        };
        let pre = runtime.linker.instantiate_pre(&component).map_err(link)?;
        let pre = match world {
            World::Record => Pre::Record(record::PolicyPre::new(pre).map_err(link)?),
            World::Packed => Pre::Packed(packed::PolicyPackedPre::new(pre).map_err(link)?),
        };
        let frame = spec.frame();
        let plugin = Arc::new(Self {
            runtime: Arc::clone(runtime),
            name: intern(&spec.name),
            abi,
            world,
            pre,
            config: spec.config,
            memory_mib: spec.memory_mib,
            frame,
            exposure: spec.view,
            needs: spec.needs,
            observes: spec.observes,
            failure: spec.failure,
            log: spec.log,
            counters: Counters::new(spec.metrics),
            breaker: Breaker::new(spec.breaker),
            tally: Tally::default(),
            places: ThreadLocal::new(),
            rests: OnceLock::new(),
            aside: ThreadLocal::new(),
            spare: Spare {
                instance: Mutex::new(None),
                left: AtomicBool::new(false),
                by: std::thread::current().id(),
            },
            drop_said: AtomicBool::new(false),
            feed: spec
                .observes
                .contains(EventKind::Membership)
                .then(Feed::new),
            generations: AtomicU64::new(0),
            emptied: ThreadLocal::new(),
            spent: ThreadLocal::new(),
            latency: ThreadLocal::new(),
            decision_opens: ThreadLocal::new(),
            heard_in: ThreadLocal::new(),
            #[cfg(feature = "controller")]
            digest: Digest::of(&spec.component),
            #[cfg(feature = "controller")]
            standing: Arc::default(),
        });
        // The apply's own instance: `init` runs here, and its failure is the
        // apply's. It waits apart for the first decider that needs one.
        let instance = plugin.instantiate(plugin.init_fuel())?;
        *plugin.spare.instance.lock() = Some(instance);
        plugin.spare.left.store(true, Ordering::Relaxed);
        Ok(plugin)
    }

    /// The total of `memory_mib` over `specs` against the budget, per
    /// decider: what the spec's `plugins.memory_budget_mib` checks at
    /// validation.
    pub fn check_memory_budget(specs: &[PluginSpec], budget_mib: u32) -> Result<(), LoadError> {
        let asked: u64 = specs.iter().map(|s| u64::from(s.memory_mib)).sum();
        if asked > u64::from(budget_mib) {
            return Err(LoadError::MemoryBudget {
                asked,
                budget: u64::from(budget_mib),
            });
        }
        Ok(())
    }

    /// Creates the kept instance of the decider the calling thread acts as
    /// (the thread's own where it names none) if it has none, so no decision
    /// pays the instantiation; the apply calls it as every decider. The
    /// first to ask takes the apply's own instance where it may. A host that
    /// names its deciders warms as each before it notifies anything on the
    /// loading thread: an event notified there first takes the apply's own
    /// instance for that thread, one more than the host has deciders, and no
    /// decision reads what that instance hears.
    pub fn warm(&self) -> Result<(), LoadError> {
        let lent = self.lent_here();
        let slot = &lent.working.slot;
        if slot.borrow().is_none() {
            let instance = match self.adopt() {
                Some(instance) => instance,
                None => self.instantiate(self.init_fuel())?,
            };
            self.seat(&mut slot.borrow_mut(), instance);
        }
        // A plugin fed the membership hears it here, not at the decider's
        // first decision. A catch-up that faults the instance leaves the
        // slot cold for the next decision to fill, and the fault is the
        // breaker's. Its mark is cleared as a notified event clears it: the
        // warm-up is no decision's.
        self.catch_up(&mut slot.borrow_mut());
        self.emptied.get_or_default().set(false);
        Ok(())
    }

    /// Whether the decider the calling thread acts as (the thread itself
    /// where it names none) holds a kept instance, so its next decision
    /// makes none. Under no name the loading thread is also warm by the
    /// apply's own instance, which only it takes there. Under a name that
    /// instance counts for no decider: the first to warm or decide takes it,
    /// so a warm-up that asks here first still warms every decider.
    pub fn is_warm(&self) -> bool {
        let lent = self.lent_here();
        let kept = lent.working.slot.borrow().is_some();
        kept || (DecisionSlot::acting().is_none() && self.spare_is_mine())
    }

    /// Forgets the kept instance of the decider the calling thread acts as
    /// (the thread's own where it names none), so the next decision or
    /// `observe` on it instantiates again: for measuring what a host without
    /// a kept instance would pay per decision.
    #[doc(hidden)]
    pub fn forget_instance(&self) {
        let lent = self.lent_here();
        if self.adopt().is_some() {
            // The load's instance was this thread's to take: forget it as
            // one that stood here.
            self.stand();
        }
        *lent.working.slot.borrow_mut() = None;
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn abi(&self) -> Abi {
        self.abi
    }

    pub fn world(&self) -> World {
        self.world
    }

    pub fn failure(&self) -> Failure {
        self.failure
    }

    /// What the host must feed the plugin's stages, as declared. Each stage
    /// the plugin is bound as carries these into its profile's needs
    /// ([`crate::engine::Profile::needs`]).
    pub fn needs(&self) -> Needs {
        self.needs
    }

    /// The kinds of lifecycle event the plugin observes, as its spec lists.
    pub fn observes(&self) -> EventSet {
        self.observes
    }

    /// The counters the plugin adds to.
    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    pub fn stats(&self) -> Stats {
        let t = &self.tally;
        Stats {
            answered: t.answered.load(Ordering::Relaxed),
            declined: t.declined.load(Ordering::Relaxed),
            traps: t.traps.load(Ordering::Relaxed),
            fuel_exhausted: t.fuel_exhausted.load(Ordering::Relaxed),
            budget_gone: t.budget_gone.load(Ordering::Relaxed),
            budget_spent: t.budget_spent.load(Ordering::Relaxed),
            invalid: t.invalid.load(Ordering::Relaxed),
            bypassed: t.bypassed.load(Ordering::Relaxed),
            too_long: t.too_long.load(Ordering::Relaxed),
            instantiations: t.instantiations.load(Ordering::Relaxed),
            lazy_instantiations: t.lazy_instantiations.load(Ordering::Relaxed),
            fuel_used: t.fuel_used.load(Ordering::Relaxed),
            observed: t.observed.load(Ordering::Relaxed),
            events_dropped: t.events_dropped.load(Ordering::Relaxed),
            stalls: t.stalls.load(Ordering::Relaxed),
            unread: t.unread.load(Ordering::Relaxed),
            breaker_opens: self.breaker.opens(),
        }
    }

    /// One engine build's hold on the plugin: every profile of the build
    /// that binds the plugin takes its bound set from this one binder; a
    /// later build takes its own.
    pub fn binder(self: &Arc<Self>) -> Binder {
        Binder {
            plugin: Arc::clone(self),
            observer_taken: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Binds the plugin for a build that binds it to one profile: the stage
    /// set that shares one `decision` resource per decision. A build that
    /// binds it to several profiles takes each set from one
    /// [`Plugin::binder`]; taken here, each set would forward the lifecycle.
    pub fn bind(self: &Arc<Self>) -> Arc<PluginBinding> {
        self.binder().bind()
    }

    fn working(&self) -> &Working {
        self.places.get_or_default()
    }

    fn slot(&self) -> &RefCell<Option<Instance>> {
        &self.working().slot
    }

    fn ring(&self) -> &RefCell<ThreadRing> {
        self.latency.get_or(|| RefCell::new(ThreadRing::new()))
    }

    /// Whether the apply's own instance still waits and the caller may take
    /// it: the thread that loaded, or a thread acting as a named decider.
    fn spare_is_mine(&self) -> bool {
        self.spare.left.load(Ordering::Relaxed)
            && (DecisionSlot::acting().is_some() || std::thread::current().id() == self.spare.by)
    }

    /// The apply's own instance, where it still waits for the caller: no
    /// `init` runs and nothing is charged.
    fn adopt(&self) -> Option<Instance> {
        if !self.spare_is_mine() {
            return None;
        }
        let taken = self.spare.instance.lock().take();
        if taken.is_some() {
            self.spare.left.store(false, Ordering::Relaxed);
        }
        taken
    }

    /// Puts `instance` in the thread's working slot: the one way an instance
    /// gets there, whoever made it (the load, a warm-up, a cold open, a
    /// notified event, a close's rebuild).
    fn seat(&self, slot: &mut Option<Instance>, instance: Instance) {
        *slot = Some(instance);
        self.stand();
    }

    /// An instance came to stand in this thread's working slot. Under no
    /// name the thread is a decider of its own from here on: the events it
    /// notifies reach its instance.
    fn stand(&self) {
        if DecisionSlot::acting().is_none() {
            let standing = &self.working().standing;
            standing.set(Standing {
                own: true,
                ..standing.get()
            });
        }
    }

    /// Where `decider`'s kept state rests.
    fn rest_of(&self, decider: DecisionSlot) -> &Resting {
        let rests = self
            .rests
            .get_or_init(|| (0..DecisionSlot::COUNT).map(|_| Mutex::new(None)).collect());
        &rests[usize::from(decider.number())]
    }

    /// Brings the kept state of the decider the calling thread acts as to
    /// the thread (its instance into the working place), where the thread
    /// names one and does not hold it already; says whether it did. The
    /// decider's rest then names this place as its last bring. A decision's
    /// first open brings it and the plugin's last close of the decision
    /// gives it back; a notified event holds it for its one call. What the
    /// place never gave back (after a close that did not return, on this
    /// thread or on an exited one whose place it took) goes back first,
    /// under another name or none: a thread decides only on the instance of
    /// the decider it acts as. `decision` numbers the calling open, zero
    /// outside a decision: later opens of the decision that brought or last
    /// checked a hold of the same decider take it as it is; every other
    /// call checks it.
    fn lend(&self, working: &Working, decision: u64) -> bool {
        let mut now = working.standing.get();
        let Some(decider) = DecisionSlot::acting() else {
            // Under no name the thread acts as itself. The mark is read in
            // the place the slot is read in, so a host that names none pays
            // one load here.
            if now.lent.is_some() {
                self.rest(working);
            }
            return false;
        };
        match now.lent {
            // An open of the decision that brought or last checked the hold
            // takes it as it is, so a decision of two opens decides both on
            // one instance. Any other call takes it only if the rest still
            // names this place: a close that did not return can have left
            // the hold, and the decider been brought elsewhere since. Such a
            // hold is stale: its instance is dropped and the state at rest
            // is brought.
            Some(held) if held == decider => {
                if decision != 0 && working.checked.get() == decision {
                    return false;
                }
                if self.brought_here(working, decider) {
                    if decision != 0 {
                        working.checked.set(decision);
                    }
                    return false;
                }
                *working.slot.borrow_mut() = None;
            }
            Some(held) => self.give_back(working, held),
            None => {}
        }
        // The bring. Its decision need not check the hold it brings. The
        // number is stored before the lock, while at hand: nothing below
        // returns early.
        working.checked.set(decision);
        let mut rest = self.rest_of(decider).lock();
        let rest = rest.get_or_insert_with(Rest::new);
        let mut slot = working.slot.borrow_mut();
        if slot.is_some() {
            // The thread's own instance (it also decides under no name)
            // stands aside while the thread acts as the decider.
            *self.aside.get_or_default().borrow_mut() = slot.take();
        }
        *slot = rest.instance.take();
        std::mem::swap(&mut rest.ring, &mut *self.ring().borrow_mut());
        rest.at = std::ptr::from_ref(working).addr();
        now.lent = Some(decider);
        working.standing.set(now);
        true
    }

    /// Whether `decider`'s rest names `working` as the place of its last
    /// bring: the state in the place is the one that bring left there.
    fn brought_here(&self, working: &Working, decider: DecisionSlot) -> bool {
        self.rest_of(decider)
            .lock()
            .as_ref()
            .is_some_and(|rest| rest.at == std::ptr::from_ref(working).addr())
    }

    /// Gives the working place back to the named decider whose kept state
    /// stands in it, where one does.
    fn rest(&self, working: &Working) {
        let mut now = working.standing.get();
        if let Some(held) = now.lent.take() {
            working.standing.set(now);
            self.give_back(working, held);
        }
    }

    /// [`Plugin::rest`] where the calling thread has a working place.
    fn rest_here(&self) {
        if let Some(working) = self.places.get() {
            self.rest(working);
        }
    }

    /// Gives `decider`'s state back from this working place: the thread's own
    /// instance, set aside, returns to the slot. Where the rest names this
    /// place as its last bring, the slot's instance and the thread's ring go
    /// to the rest and the thread's own ring comes back. Where it names
    /// another, the state is late: the decider was brought elsewhere since.
    /// That is within the turn rule ([`DecisionSlot`]) after a close that did
    /// not return left the state here, and against it where a second thread
    /// acts as the decider at the same time. What rests is not touched: the
    /// late instance is dropped, and the ring, which was that state's, stays
    /// the thread's.
    fn give_back(&self, working: &Working, decider: DecisionSlot) {
        let mut rest = self.rest_of(decider).lock();
        let rest = rest.get_or_insert_with(Rest::new);
        let mut slot = working.slot.borrow_mut();
        let back = slot.take();
        if let Some(aside) = self.aside.get() {
            *slot = aside.borrow_mut().take();
        }
        if rest.at == std::ptr::from_ref(working).addr() {
            rest.instance = back;
            std::mem::swap(&mut rest.ring, &mut *self.ring().borrow_mut());
        }
    }

    /// The acting decider's kept state in this thread's working place until
    /// the guard drops.
    fn lent_here(&self) -> Lent<'_> {
        self.lent_at(self.working())
    }

    /// [`Plugin::lent_here`], for a caller that has the place.
    fn lent_at<'a>(&'a self, working: &'a Working) -> Lent<'a> {
        Lent {
            plugin: self,
            working,
            // No decision's open: a hold found is checked.
            brought: self.lend(working, 0),
        }
    }

    /// The start of a notified event: the kept state of the decider the
    /// calling thread acts as is this thread's until the guard drops. `None`
    /// where the event has no instance to reach: the thread names no decider
    /// and is not one of its own (no instance came to stand in its slot, and
    /// the apply's is not its to take), so an instance made for it would
    /// hear what no decision reads. Such an event is dropped and counted;
    /// the first writes the plugin's one warning.
    fn telling(&self) -> Option<Lent<'_>> {
        let working = self.places.get();
        if DecisionSlot::acting().is_none()
            && !working.is_some_and(|working| working.standing.get().own)
            && !self.spare_is_mine()
        {
            bump(&self.tally.events_dropped);
            if !self.drop_said.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    plugin = self.name,
                    "a lifecycle event was told on a thread that names no decider and holds no \
                     instance of the plugin: it is dropped and counted, as each such event is; a \
                     host tells a lease's events as the decider whose file holds the lease"
                );
            }
            return None;
        }
        Some(self.lent_at(working.unwrap_or_else(|| self.working())))
    }

    /// The fuel of `init` when nothing clamps it.
    fn init_fuel(&self) -> u64 {
        self.frame.fuel_of(INIT_FRAME_MICROS)
    }

    /// A new instance, its `init` run under `init_cap` fuel.
    fn instantiate(&self, init_cap: u64) -> Result<Instance, LoadError> {
        self.instantiate_metered(init_cap).0
    }

    /// The same, with the fuel `init` used however it ended, which a
    /// decision that instantiates lazily is charged.
    fn instantiate_metered(&self, init_cap: u64) -> (Result<Instance, LoadError>, u64) {
        bump(&self.tally.instantiations);
        let limits = StoreLimitsBuilder::new()
            .memory_size(
                usize::try_from(self.memory_mib)
                    .unwrap_or(usize::MAX)
                    .saturating_mul(MIB),
            )
            // One linear memory per instance, so the cap is the instance's;
            // tables stop at a size no policy needs, so `table.grow` is bounded.
            .memories(1)
            .tables(TABLES)
            .instances(INSTANCES)
            .table_elements(TABLE_ELEMENTS)
            .trap_on_grow_failure(true)
            .build();
        let now = Instant::now();
        let mut store = Store::new(
            &self.runtime.engine,
            HostState {
                limits,
                name: self.name,
                decision_micros: None,
                draw: Draw::new(0),
                counters: self.counters.clone(),
                log: LogGate::new(self.log, now),
                clock: Arc::clone(&self.runtime.clock),
                watch: Watch::default(),
            },
        );
        store.limiter(|state| &mut state.limits);
        store.epoch_deadline_callback(|mut context| tick(&mut context.data_mut().watch));
        let fuel = init_cap;
        if let Err(e) = store.set_fuel(fuel) {
            return (Err(LoadError::Runtime(e.to_string())), 0);
        }
        let init_micros =
            u32::try_from(init_cap / self.frame.fuel_per_micro.max(1)).unwrap_or(u32::MAX);
        store.set_epoch_deadline(deadline_ticks(init_micros));
        let _running = Running::start(&self.runtime);
        let made = self.init_in(&mut store);
        let used = fuel.saturating_sub(store.get_fuel().unwrap_or(0));
        self.tally.fuel_used.fetch_add(used, Ordering::Relaxed);
        let instance = made.map(|exports| Instance {
            store,
            exports,
            records: Records::default(),
            packed: Packed::default(),
            snapshot: Vec::new(),
            heard: 0,
            members: Vec::new(),
            changes: Vec::new(),
            generation: self.generations.fetch_add(1, Ordering::Relaxed) + 1,
            #[cfg(feature = "controller")]
            _stands: Stands::among(&self.standing),
        });
        (instance, used)
    }

    /// Instantiates the component in `store` and runs its `init`.
    fn init_in(&self, store: &mut Store<HostState>) -> Result<Exports, LoadError> {
        let trap = |e: wasmtime::Error| LoadError::Trap {
            name: self.name.to_string(),
            reason: format!("{e:#}"),
        };
        match &self.pre {
            Pre::Record(pre) => {
                let bindings = pre.instantiate(&mut *store).map_err(trap)?;
                let init = bindings
                    .smg_policy_plugin()
                    .call_init(&mut *store, &self.config)
                    .map_err(trap)?;
                if let Err(reason) = init {
                    return Err(LoadError::Init {
                        name: self.name.to_string(),
                        reason,
                    });
                }
                Ok(Exports::Record(bindings))
            }
            Pre::Packed(pre) => {
                let bindings = pre.instantiate(&mut *store).map_err(trap)?;
                let init = bindings
                    .smg_policy_plugin_packed()
                    .call_init(&mut *store, &self.config)
                    .map_err(trap)?;
                if let Err(reason) = init {
                    return Err(LoadError::Init {
                        name: self.name.to_string(),
                        reason,
                    });
                }
                Ok(Exports::Packed(bindings))
            }
        }
    }

    /// Runs one guest call on this thread's instance under `frame`: the
    /// grant is the lesser of the frame's fuel and the decision's
    /// remainder; the latency counts against the frame, the fuel against the
    /// decision; the failure rules apply.
    fn call<T>(
        &self,
        instance: &mut Option<Instance>,
        mut frame: Frame<'_>,
        f: impl FnOnce(&mut Instance) -> wasmtime::Result<Result<T, wit::Decline>>,
    ) -> Call<T> {
        let Some(inst) = instance.as_mut() else {
            return Call::Failed;
        };
        let fuel_per_micro = frame.fuel_per_micro.max(1);
        let (grant, bound) = frame
            .budget
            .grant_call(frame.cap, frame.frame_micros, fuel_per_micro);
        if grant == 0 {
            // The decision's earlier calls spent its remainder: no call, the
            // stage falls back, the instance stays, and nothing counts on the
            // breaker, which judged the calls that spent it.
            bump(&self.tally.budget_spent);
            return Call::BudgetGone;
        }
        if inst.store.set_fuel(grant).is_err() {
            return Call::Failed;
        }
        // The bound on the clock is what the decision has left, at most the
        // frame. With a thread clock it counts this thread's CPU time since
        // a reading (`tick`): the call's start on a thread whose ring is
        // armed, which the call's end is judged on, else the first tick the
        // call meets. Without one the call ends at its wall-clock deadline.
        let watched = self.runtime.thread_clock;
        let start = if watched && self.armed() {
            thread_cpu_micros()
        } else {
            None
        };
        inst.store
            .set_epoch_deadline(first_deadline(watched, start.is_some(), bound));
        let state = inst.store.data_mut();
        state.decision_micros = frame.now;
        if let Some(draw) = frame.draw.as_deref_mut() {
            std::mem::swap(&mut state.draw, draw);
        }
        state.watch = Watch {
            bound_micros: u64::from(bound),
            watched,
            start,
            first_tick: None,
        };
        let started = Instant::now();
        let answer = {
            let _running = Running::start(&self.runtime);
            f(inst)
        };
        let elapsed = u32::try_from(started.elapsed().as_micros()).unwrap_or(u32::MAX);
        let used = grant.saturating_sub(inst.store.get_fuel().unwrap_or(0));
        // The decision's deadline is on the wall clock: the call draws the
        // remainder by the larger of its fuel at the calibration and its
        // elapsed time, so underpriced calls, long host calls and held calls
        // all draw it down.
        let fuel_micros = used.div_ceil(fuel_per_micro);
        let charged = fuel_micros.max(u64::from(elapsed));
        frame.budget.draw(charged);
        let state = inst.store.data_mut();
        state.decision_micros = None;
        let watch = std::mem::take(&mut state.watch);
        if let Some(draw) = frame.draw {
            std::mem::swap(&mut state.draw, draw);
        }
        let end = match &answer {
            Ok(_) => End::Answered,
            Err(error) if error.downcast_ref::<Trap>() == Some(&Trap::Interrupt) => End::OnTheClock,
            Err(_) => End::Failed,
        };
        // A late call is judged once, here, with its answer read. One a
        // reading says the host held, and that answered, is the host's
        // signal, not the plugin's failure; one that failed by itself is
        // that failure alone. One no reading covers is counted as unread and
        // arms the thread, so the next calls there have a reading.
        let (own, verdict) = judge(
            &watch,
            u64::from(elapsed),
            fuel_micros,
            end,
            thread_cpu_micros,
        );
        match verdict {
            Verdict::Own => {}
            Verdict::Held => bump(&self.tally.stalls),
            Verdict::Unread => {
                bump(&self.tally.unread);
                self.arm();
            }
        }
        // The plugin's two sums of own time in the decision before this
        // call. The call's frame joins the decision's frames whole, whatever
        // the remainder left of its grant: a call others' draws starved is
        // not read against the little it was left.
        let before = if frame.decision == 0 {
            OwnTime::default()
        } else {
            self.spend(frame.decision, own, u64::from(frame.frame_micros))
        };
        self.tally.fuel_used.fetch_add(used, Ordering::Relaxed);
        match answer {
            Ok(Ok(value)) => {
                if !frame.quiet {
                    bump(&self.tally.answered);
                }
                Call::Answered(value)
            }
            Ok(Err(_decline)) => {
                if !frame.quiet {
                    bump(&self.tally.declined);
                }
                Call::Declined
            }
            Err(error) => {
                let frame_ran_out = matches!(
                    error.downcast_ref::<Trap>(),
                    Some(Trap::OutOfFuel | Trap::Interrupt)
                );
                // A call the budget ended is charged to the plugin only when
                // the bound it ran out under was its own: it was granted its
                // whole frame and burned it, or the plugin's own spend in the
                // decision (constructor, earlier calls and this grant in
                // full) reaches the budget. Otherwise the remainder clamped
                // the call (other plugins drew it, or the host held a call of
                // this one) and it is the decision's budget spent, whichever
                // bound ran first: the instance is dropped (its memory is
                // mid-call), the breaker is untouched, and chronic slowness
                // opens it through the latency sample instead. Judged on the
                // grant, not the clock, so a stalled call is not charged for
                // the stall; and against the spend, the low end of the
                // earlier calls' time (`OwnTime`), so a call a hold starved is
                // not charged for that hold. Without a thread clock there is
                // no low end: the spend is the time they took.
                let granted = grant.div_ceil(fuel_per_micro);
                let whole = grant == frame.cap;
                let under_its_own = frame.budget.own_bound(whole, before.spend, granted);
                if frame_ran_out && frame.decision != 0 && !under_its_own {
                    tracing::debug!(
                        plugin = self.name,
                        "a call ran out under the decision's remainder"
                    );
                    bump(&self.tally.budget_spent);
                    if frame.budget.own_bound(whole, before.sample, granted) {
                        // The two ends disagree: the unread calls' time
                        // reaches the budget, their fuel does not, and
                        // nothing says whether a hold or their own time is
                        // the difference. The run-out is the budget's, is
                        // also counted unread, and arms the thread so a
                        // later run-out there has one answer.
                        bump(&self.tally.unread);
                        self.arm();
                    }
                    self.drop_instance(instance);
                    return Call::Failed;
                }
                let fault = if frame_ran_out {
                    Fault::Fuel
                } else {
                    Fault::Trap
                };
                if end == End::OnTheClock {
                    // The bound ended the call under the plugin's own bound:
                    // the call is the plugin's, and its decision's sample is
                    // never counted unread. (A clamped call returned above.)
                    self.note_ended(frame.decision);
                }
                tracing::debug!(plugin = self.name, error = %format!("{error:#}"), "a guest call failed");
                self.fault(instance, fault);
                Call::Failed
            }
        }
    }

    /// A trap, an exhausted budget or an invalid answer: the instance is
    /// dropped (the decision's close rebuilds the slot), the breaker counts it.
    fn fault(&self, instance: &mut Option<Instance>, fault: Fault) {
        match fault {
            Fault::Trap => bump(&self.tally.traps),
            Fault::Fuel => bump(&self.tally.fuel_exhausted),
            Fault::Invalid => bump(&self.tally.invalid),
        }
        self.drop_instance(instance);
        self.fail(self.runtime.now_micros());
    }

    /// One failure on the breaker, marked on the decision it fell in. The
    /// decision is the breaker's unit: once a plugin failed one, its later
    /// opens of it bypass and its close counts no second failure, so N
    /// failures are N decisions on a pair as on a single placement.
    /// Outside a decision (a lifecycle event) nothing is marked.
    fn fail(&self, now: u64) {
        let opens = self.decision_opens.get_or_default();
        let (mut part, init, frames) = opens.get();
        part.fail();
        opens.set((part, init, frames));
        self.report(now);
    }

    /// One failure reported to the breaker; an opening writes its line.
    fn report(&self, now: u64) {
        if self.breaker.failure(now) {
            self.opened("failures");
        }
    }

    /// The breaker opened under `rule`: the one log line of an opening.
    /// Every stage of the plugin takes its fallback for the cool-down with no
    /// other log. A report while the breaker is open opens nothing, so an
    /// incident logs at most one line per cool-down.
    fn opened(&self, rule: &'static str) {
        tracing::warn!(
            plugin = self.name,
            rule,
            cooldown_micros = self.breaker.cooldown_micros(),
            "the plugin's breaker opened: its stages take their fallback for the cool-down"
        );
    }

    /// Whether this plugin already failed decision `decision` on this
    /// thread; true until the thread's next decision opens it. Read at the
    /// close, and only when a rebuild failed.
    fn failed_in(&self, decision: u64) -> bool {
        let (part, _, _) = self.decision_opens.get_or_default().get();
        part.failed_in(decision)
    }

    /// One of this plugin's opens of decision `decision` on this thread;
    /// says whether the plugin already failed that decision (the one read
    /// of the cell an open makes).
    fn note_open(&self, decision: u64) -> bool {
        let opens = self.decision_opens.get_or_default();
        let (mut part, init, frames) = opens.get();
        let (init, frames) = if part.is_of(decision) {
            (init, frames)
        } else {
            (OwnTime::default(), 0)
        };
        let failed = part.open(decision);
        opens.set((part, init, frames));
        failed
    }

    /// The time of a lazy `init` decision `decision` paid on this thread:
    /// judged under the init frame, never the plugin's own spend, but part of
    /// what the decision cost it, at its two ends like a call's. The init
    /// frame joins the frames the decision's sample is taken over.
    fn note_init(&self, decision: u64, own: OwnTime) {
        let opens = self.decision_opens.get_or_default();
        let (part, init, frames) = opens.get();
        if part.is_of(decision) {
            let frames = frames.saturating_add(u64::from(INIT_FRAME_MICROS));
            opens.set((part, init.plus(own), frames));
        }
    }

    /// One of this plugin's closes of decision `decision`; says whether it
    /// was the last. The last takes the decision's latency sample: the
    /// plugin's own charged time in it (constructor and stage calls, however
    /// they ended) plus a lazy `init` it paid, over the decision's `budget`
    /// or over those calls' frames where less ([`Budget::sample_frame`]). A
    /// decision that charged the plugin nothing records nothing.
    fn note_close(&self, decision: u64, budget: &Budget) -> bool {
        let opens = self.decision_opens.get_or_default();
        let (mut part, init, init_frames) = opens.get();
        let last = part.close(decision);
        opens.set((part, init, init_frames));
        if !last {
            return false;
        }
        let (spent_stamp, spent, frames, ended) = self.spent.get_or_default().get();
        let (own, frames, ended) = if spent_stamp == decision {
            (spent.plus(init), frames.saturating_add(init_frames), ended)
        } else {
            (init, init_frames, false)
        };
        if own.sample > 0 {
            self.sample(own, budget.sample_frame(frames), ended);
        }
        true
    }

    /// One latency sample into the thread's ring: a decision's time as a
    /// share of its frame, with unread time at its high end; a window that
    /// reads slow opens the breaker. A sample slow at that end alone (past a
    /// ring mark its low end is short of) is slow by unread time, a host
    /// hold or the guest's own, and nothing says which. It is recorded as
    /// is, counted unread, and arms the thread, so the decisions sharing its
    /// window are read and no window holds two such samples. That bounds the
    /// unread samples, not what one completes: the ring's allowance of one
    /// outlier is per window, and a host hold spends it. Where the bound
    /// `ended` a call of the decision as the plugin's own, such a sample
    /// arms the thread and is not counted ([`ThreadRing::take`]).
    fn sample(&self, own: OwnTime, frame_micros: u32, ended: bool) {
        let micros = |micros: u64| u32::try_from(micros).unwrap_or(u32::MAX);
        let (sample, low) = (micros(own.sample), micros(own.spend));
        let (unread, slow) = self
            .latency
            .get_or(|| RefCell::new(ThreadRing::new()))
            .borrow_mut()
            .take(sample, low, frame_micros, ended);
        if unread {
            bump(&self.tally.unread);
        }
        if slow && self.breaker.slow(self.runtime.now_micros()) {
            self.opened("latency");
        }
    }

    /// Whether this thread reads its CPU clock at the start and the end of
    /// the plugin's calls: its ring is armed.
    fn armed(&self) -> bool {
        self.latency.get().is_some_and(|ring| ring.borrow().armed())
    }

    /// Arms this thread's ring: a late call here had no reading of its
    /// start, or a call here ran out under a remainder that the unread
    /// calls' time makes the plugin's and their fuel does not. (A sample
    /// slow by unread time arms the ring where it is taken.)
    fn arm(&self) {
        self.latency
            .get_or(|| RefCell::new(ThreadRing::new()))
            .borrow_mut()
            .arm();
    }

    /// Drops this thread's instance and its store; this decision's close
    /// rebuilds the slot.
    fn drop_instance(&self, instance: &mut Option<Instance>) {
        *instance = None;
        self.emptied.get_or_default().set(true);
    }

    /// Adds a call's own time to this plugin's two sums of decision
    /// `decision` on this thread, and the call's frame of `frame_micros` to
    /// the decision's frames. Returns the two sums before it.
    fn spend(&self, decision: u64, own: OwnTime, frame_micros: u64) -> OwnTime {
        let spent = self.spent.get_or_default();
        let (stamp, before, frames, ended) = spent.get();
        let (before, frames, ended) = if stamp == decision {
            (before, frames, ended)
        } else {
            (OwnTime::default(), 0, false)
        };
        let frames = frames.saturating_add(frame_micros);
        spent.set((decision, before.plus(own), frames, ended));
        before
    }

    /// The bound ended a call of decision `decision` under the plugin's own
    /// bound, on this thread: marked beside the decision's sums, for its
    /// sample ([`ThreadRing::take`]). Outside a decision nothing is marked.
    fn note_ended(&self, decision: u64) {
        let spent = self.spent.get_or_default();
        let (stamp, own, frames, _) = spent.get();
        if decision != 0 && stamp == decision {
            spent.set((stamp, own, frames, true));
        }
    }

    /// One membership change from the host, on any thread: folded into the
    /// feed's list and kept among its last changes. No guest call and no
    /// instance is made here; each instance hears it before its decider's
    /// next decision or notified event ([`Plugin::catch_up`]).
    fn hand(&self, change: &Membership<'_>) {
        let Some(feed) = &self.feed else {
            return;
        };
        let mut told = feed.told.lock();
        let kept = match *change {
            Membership::Snapshot(members) => {
                told.members.clear();
                told.members.extend_from_slice(members);
                None
            }
            Membership::Added(worker) => {
                if !told.members.contains(&worker) {
                    told.members.push(worker);
                }
                Some(Kept::Added(worker))
            }
            Membership::Removed(worker) => {
                told.members.retain(|member| *member != worker);
                Some(Kept::Removed(worker))
            }
            Membership::Replaced { old, new } => {
                if let Some(member) = told.members.iter_mut().find(|member| **member == old) {
                    *member = new;
                } else if !told.members.contains(&new) {
                    told.members.push(new);
                }
                Some(Kept::Replaced { old, new })
            }
            Membership::Relabelled(worker) => Some(Kept::Relabelled(worker)),
            Membership::Resized(worker) => Some(Kept::Resized(worker)),
            // The list holds ids and no pool, so the worker stays in it. Its
            // names are owned here, once for every instance that hears them.
            Membership::Left { id, models } => Some(Kept::Left {
                id,
                models: models.into(),
            }),
        };
        if told.changes.len() == FEED_CHANGES {
            told.changes.pop_front();
        }
        told.changes.push_back(kept);
        // Under the lock, so the changes a position names are the ones the
        // lock shows whoever read that position.
        feed.place.fetch_add(1, Ordering::Release);
    }

    /// Delivers to the instance in `slot` what the feed holds past its
    /// position, before its decider reads it:
    /// - nothing where it is level (one load and one compare);
    /// - each change, in the host's order, where the feed still keeps them all;
    /// - the current list as one snapshot where the instance is new to the
    ///   feed (made at the warm-up, lazily or after a fault), further behind
    ///   than the changes kept, or behind a snapshot.
    ///
    /// So an instance hears each change once, or a snapshot that holds it.
    /// A change that faults the instance ends the delivery: the instance
    /// made after it is new to the feed. Each call is an event's
    /// ([`Plugin::tell`]), also from a decision's open: a frame of its own,
    /// outside the decision's sums.
    fn catch_up(&self, slot: &mut Option<Instance>) {
        let (Some(feed), Some(instance)) = (&self.feed, slot.as_mut()) else {
            return;
        };
        if instance.heard == feed.place.load(Ordering::Acquire) {
            return;
        }
        let mut ids = std::mem::take(&mut instance.snapshot);
        let mut members = std::mem::take(&mut instance.members);
        let mut changes = std::mem::take(&mut instance.changes);
        members.clear();
        changes.clear();
        // Copy under the lock, call after it: no thread handing a change
        // waits on a guest.
        let whole = {
            let told = feed.told.lock();
            let place = feed.place.load(Ordering::Relaxed);
            let behind = usize::try_from(place - instance.heard).unwrap_or(usize::MAX);
            let whole = instance.heard == 0
                || behind > told.changes.len()
                || told.changes.iter().rev().take(behind).any(Option::is_none);
            if whole {
                members.extend_from_slice(&told.members);
            } else {
                let level = told.changes.len() - behind;
                changes.extend(told.changes.iter().skip(level).flatten().cloned());
            }
            instance.heard = place;
            whole
        };
        if whole {
            let (word, mut names) = (Membership::Snapshot(&members), Vec::new());
            let event = marshal::membership(&word, &mut ids, &mut names);
            self.tell(slot, wit::LifecycleEvent::Membership(event));
        } else {
            // Each change is delivered and dropped: a `Left` lends its names
            // to its one call, and only the buffer stays with the instance.
            // A fault ends the delivery, and the changes after it go too.
            for change in changes.drain(..) {
                if slot.is_none() {
                    break;
                }
                let (word, mut names) = (change.word(), Vec::new());
                let event = marshal::membership(&word, &mut ids, &mut names);
                self.tell(slot, wit::LifecycleEvent::Membership(event));
            }
        }
        if let Some(instance) = slot.as_mut() {
            instance.snapshot = ids;
            instance.members = members;
            instance.changes = changes;
        }
    }

    /// Delivers one lifecycle event to the kept instance of the decider the
    /// calling thread acts as: the thread's own where it names none and is
    /// one. Otherwise nothing is delivered ([`Plugin::telling`]).
    fn observe(&self, event: wit::LifecycleEvent<'_>) {
        let Some(lent) = self.telling() else {
            return;
        };
        let mut guard = lent.working.slot.borrow_mut();
        let now = self.runtime.now_micros();
        if self.breaker.is_open(now) {
            return;
        }
        if guard.is_none() {
            if let Some(instance) = self.adopt() {
                self.seat(&mut guard, instance);
            }
        }
        if guard.is_none() {
            match self.instantiate(self.init_fuel()) {
                Ok(instance) => {
                    bump(&self.tally.lazy_instantiations);
                    self.seat(&mut guard, instance);
                }
                Err(_) => {
                    self.report(now);
                    return;
                }
            }
        }
        // The feed's pending changes come first: the instance hears in the
        // host's order.
        self.catch_up(&mut guard);
        if guard.is_some() {
            self.tell(&mut guard, event);
        }
        // Outside a decision: a dropped instance is made again lazily by the
        // next event or open. The mark is a decision's, for its close; a
        // decision never rebuilds a slot it did not touch.
        self.emptied.get_or_default().set(false);
    }

    /// One `observe` call on the instance in `slot`, outside every
    /// decision's sums: the live clock, the instance's own draw, and the
    /// plugin's frame (the event frame where its budget is unset).
    fn tell(&self, slot: &mut Option<Instance>, event: wit::LifecycleEvent<'_>) {
        let frame = if self.frame.micros == 0 {
            OBSERVE_FRAME_MICROS
        } else {
            self.frame.micros
        };
        let fuel = self.frame.fuel_of(frame);
        bump(&self.tally.observed);
        let mut alone = Budget::alone(frame);
        let lifecycle = Frame {
            cap: fuel,
            budget: &mut alone,
            fuel_per_micro: self.frame.fuel_per_micro,
            frame_micros: frame,
            now: None,
            draw: None,
            quiet: false,
            decision: 0,
        };
        let _ = self.call(slot, lifecycle, |inst| {
            let result = match &inst.exports {
                Exports::Record(b) => b.smg_policy_plugin().call_observe(&mut inst.store, event),
                Exports::Packed(b) => b
                    .smg_policy_plugin_packed()
                    .call_observe(&mut inst.store, event),
            };
            result.map(Ok)
        });
    }
}

/// The version of `name@major.minor.patch` when `name` is the interface
/// asked for.
fn import_version<'a>(full: &'a str, name: &str) -> Option<&'a str> {
    let rest = full.strip_prefix(name)?;
    rest.strip_prefix('@')
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/wasm/plugin/tests.rs"]
mod tests;
