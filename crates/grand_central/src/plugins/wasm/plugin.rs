//! A loaded plugin and how the host runs it: one compiled component, one kept instance per decider,
//! every call under fuel, and the rules for a trap, an exhausted budget, an invalid answer or a
//! decline.

mod bound;
mod clock;
mod runtime;

use std::{
    borrow::Cow,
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
#[cfg(feature = "controller")]
use crate::document::spec::Digest;
#[cfg(doc)]
use crate::plugins::shared::OpenDecisions;
use crate::{
    document::spec::Needs,
    engine::{decision_slot::DecisionSlot, view::WorkerId},
    plugins::shared::{breaker::Breaker, check_plugin_name, intern_plugin, Budget, Counters, Part},
    tracking::lease::Membership,
    Draw,
};

const MIB: usize = 1 << 20;

/// The frame of an `init` call: a long one, as instantiation is an apply-time action.
const INIT_FRAME_MICROS: u32 = 100_000;

const OBSERVE_FRAME_MICROS: u32 = 1_000;
const TABLE_ELEMENTS: usize = 1 << 16;

const TABLES: usize = 4;
const INSTANCES: usize = 8;
/// A decision resource's destructor's own fuel frame, in microseconds at the plugin's calibration,
/// outside the decision's remainder: a spent budget drops no healthy instance.
const DESTRUCTOR_FRAME_MICROS: u32 = 100;
/// In ms; like every bound it counts thread CPU time, so a held destructor is not ended.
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
    #[error("plugin {name}: {reason}")]
    Name { name: String, reason: String },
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
    Record,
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

struct Instance {
    store: Store<HostState>,
    exports: Exports,
    records: Records,
    packed: Packed,
    snapshot: Vec<u64>,
    /// Position in its plugin's membership feed heard up to; zero: new to the feed.
    heard: u64,
    members: Vec<WorkerId>,
    changes: Vec<Kept>,
    /// Its number on the plugin: a resource is live only on the store that made it.
    generation: u64,
    #[cfg(feature = "controller")]
    _stands: Stands,
}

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

struct Frame<'a> {
    cap: u64,
    budget: &'a mut Budget,
    fuel_per_micro: u64,
    frame_micros: u32,
    now: Option<u64>,
    draw: Option<&'a mut Draw>,
    /// Its answers and declines are not counted; its faults are.
    quiet: bool,
    /// The decision's number on this thread, zero outside one: the key of the plugin's own spend.
    decision: u64,
}

enum Call<T> {
    Answered(T),
    Declined,
    /// A trap, an exhausted budget or an invalid answer: instance gone, breaker counted it.
    Failed,
    BudgetGone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    Trap,
    Fuel,
    Invalid,
}

/// The counters of one plugin, read through [`Plugin::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Stats {
    pub answered: u64,
    pub declined: u64,
    pub traps: u64,
    pub fuel_exhausted: u64,
    pub budget_gone: u64,
    pub budget_spent: u64,
    pub invalid: u64,
    pub bypassed: u64,
    pub too_long: u64,
    pub instantiations: u64,
    pub lazy_instantiations: u64,
    pub fuel_used: u64,
    pub observed: u64,
    pub events_dropped: u64,
    /// Late calls the host held that answered or declined; a host signal, never a failure, and it
    /// drops no instance and moves no breaker.
    pub stalls: u64,
    pub unread: u64,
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

/// How many membership changes a feed keeps for instances behind it. One further behind hears the
/// current list (ids, no pool), so a `Left` among the changes it missed is not delivered.
const FEED_CHANGES: usize = 64;

struct Feed {
    place: AtomicU64,
    told: Mutex<Told>,
}

struct Told {
    members: Vec<WorkerId>,
    /// A snapshot is `None`: `members` holds it.
    changes: VecDeque<Option<Kept>>,
}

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

struct Rest {
    instance: Option<Instance>,
    ring: ThreadRing,
    /// Zero before the first bring; a give-back from any other place is late.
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

type Resting = Mutex<Option<Box<Rest>>>;

#[derive(Clone, Copy, Default)]
struct Standing {
    own: bool,
    lent: Option<DecisionSlot>,
}

#[derive(Default)]
struct Working {
    standing: Cell<Standing>,
    /// The decision that brought or last checked the hold here (0: none); its later opens take it.
    /// Never reused: a thread's count only rises and passes on with its place ([`OpenDecisions`]).
    checked: Cell<u64>,
    slot: RefCell<Option<Instance>>,
}

/// The apply's own instance, kept until a decider needs one: the loading thread takes it at its
/// first need, and a named decider takes it if it asks first.
struct Spare {
    instance: Mutex<Option<Instance>>,
    left: AtomicBool,
    by: ThreadId,
}

struct Lent<'a> {
    plugin: &'a Plugin,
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

/// A loaded plugin, shared by every profile that binds it and every thread that decides.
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
    /// Each thread's working place. `thread_local` recycles an exited thread's id (one live thread
    /// at a time): a later thread may adopt the instance and lent state it left ([`Plugin::lend`]).
    places: ThreadLocal<Working>,
    /// Locked to bring or give back a state, never by a stage call.
    rests: OnceLock<Box<[Resting]>>,
    aside: ThreadLocal<RefCell<Option<Instance>>>,
    spare: Spare,
    drop_said: AtomicBool,
    feed: Option<Feed>,
    generations: AtomicU64,
    emptied: ThreadLocal<Cell<bool>>,
    spent: ThreadLocal<Cell<(u64, OwnTime, u64, bool)>>,
    latency: ThreadLocal<RefCell<ThreadRing>>,
    decision_opens: ThreadLocal<Cell<(Part, OwnTime, u64)>>,
    heard_in: ThreadLocal<Cell<u64>>,
    #[cfg(feature = "controller")]
    digest: Digest,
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
    /// An `init` failure fails the load.
    pub fn load(runtime: &Arc<Runtime>, spec: PluginSpec) -> Result<Arc<Self>, LoadError> {
        let name = spec.name.clone();
        if spec.memory_mib == 0 {
            return Err(LoadError::Memory { name });
        }
        if spec.fuel_per_micro == 0 {
            return Err(LoadError::Fuel { name });
        }
        if let Err(reason) = check_plugin_name(&spec.name) {
            return Err(LoadError::Name { name, reason });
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
        let mut plugin = Self {
            runtime: Arc::clone(runtime),
            name: "",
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
        };
        let mut instance = plugin.make(plugin.init_fuel(), name.clone().into()).0?;
        let interned = intern_plugin(&name).map_err(|reason| LoadError::Name { name, reason })?;
        plugin.name = interned;
        instance.store.data_mut().name = Cow::Borrowed(interned);
        *plugin.spare.instance.lock() = Some(instance);
        plugin.spare.left.store(true, Ordering::Relaxed);
        Ok(Arc::new(plugin))
    }

    /// Refuses `specs` whose `memory_mib` add up to more than `budget_mib`: the check behind the
    /// spec's `plugins.memory_budget_mib`.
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

    /// A host that names its deciders warms as each before it notifies anything on the loading
    /// thread; an event notified there first takes the apply's own instance for that thread.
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
        // A catch-up fault leaves the slot cold for the next decision to fill. The emptied mark is
        // cleared because the warm-up is no decision's.
        self.catch_up(&mut slot.borrow_mut());
        self.emptied.get_or_default().set(false);
        Ok(())
    }

    /// Whether the decider the calling thread acts as (the thread itself where it names none) holds
    /// a kept instance, so its next decision makes none.
    pub fn is_warm(&self) -> bool {
        let lent = self.lent_here();
        let kept = lent.working.slot.borrow().is_some();
        kept || (DecisionSlot::acting().is_none() && self.spare_is_mine())
    }

    /// Forgets the kept instance of the decider the calling thread acts as, so its next decision or
    /// `observe` instantiates again.
    #[doc(hidden)]
    pub fn forget_instance(&self) {
        let lent = self.lent_here();
        if self.adopt().is_some() {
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

    /// What the host must feed the plugin's stages, as declared.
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

    /// One engine build's hold on the plugin: every profile of the build that binds the plugin
    /// takes its bound set from this one binder; a later build takes its own.
    pub fn binder(self: &Arc<Self>) -> Binder {
        Binder {
            plugin: Arc::clone(self),
            observer_taken: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Binds the plugin for a build that binds it to one profile: the stage set that shares one
    /// `decision` resource per decision.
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

    fn spare_is_mine(&self) -> bool {
        self.spare.left.load(Ordering::Relaxed)
            && (DecisionSlot::acting().is_some() || std::thread::current().id() == self.spare.by)
    }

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

    /// Puts `instance` in the thread's working slot: the one way an instance gets there.
    fn seat(&self, slot: &mut Option<Instance>, instance: Instance) {
        *slot = Some(instance);
        self.stand();
    }

    /// An instance came to stand in this thread's working slot. Under no name the thread becomes a
    /// decider of its own: the events it notifies reach its instance.
    fn stand(&self) {
        if DecisionSlot::acting().is_none() {
            let standing = &self.working().standing;
            standing.set(Standing {
                own: true,
                ..standing.get()
            });
        }
    }

    fn rest_of(&self, decider: DecisionSlot) -> &Resting {
        let rests = self
            .rests
            .get_or_init(|| (0..DecisionSlot::COUNT).map(|_| Mutex::new(None)).collect());
        &rests[usize::from(decider.number())]
    }

    /// Returns whether it brought the state; `decision` numbers the calling open, zero outside one.
    fn lend(&self, working: &Working, decision: u64) -> bool {
        let mut now = working.standing.get();
        let Some(decider) = DecisionSlot::acting() else {
            if now.lent.is_some() {
                self.rest(working);
            }
            return false;
        };
        match now.lent {
            // The decision that brought or last checked the hold takes it as is; other calls keep
            // it only if the rest still names this place, else it is stale (a close that did not
            // return can leave one) and the rest's state replaces it.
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
        // The bring: its decision need not check the hold it brings. The number is stored before
        // the lock: nothing below returns early.
        working.checked.set(decision);
        let mut rest = self.rest_of(decider).lock();
        let rest = rest.get_or_insert_with(Rest::new);
        let mut slot = working.slot.borrow_mut();
        if slot.is_some() {
            *self.aside.get_or_default().borrow_mut() = slot.take();
        }
        *slot = rest.instance.take();
        std::mem::swap(&mut rest.ring, &mut *self.ring().borrow_mut());
        rest.at = std::ptr::from_ref(working).addr();
        now.lent = Some(decider);
        working.standing.set(now);
        true
    }

    fn brought_here(&self, working: &Working, decider: DecisionSlot) -> bool {
        self.rest_of(decider)
            .lock()
            .as_ref()
            .is_some_and(|rest| rest.at == std::ptr::from_ref(working).addr())
    }

    fn rest(&self, working: &Working) {
        let mut now = working.standing.get();
        if let Some(held) = now.lent.take() {
            working.standing.set(now);
            self.give_back(working, held);
        }
    }

    fn rest_here(&self) {
        if let Some(working) = self.places.get() {
            self.rest(working);
        }
    }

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

    fn lent_here(&self) -> Lent<'_> {
        self.lent_at(self.working())
    }

    fn lent_at<'a>(&'a self, working: &'a Working) -> Lent<'a> {
        Lent {
            plugin: self,
            working,
            brought: self.lend(working, 0),
        }
    }

    /// `None`, with the event dropped and counted, where the thread names no decider, is not one of
    /// its own and may not take the apply's instance.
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

    fn init_fuel(&self) -> u64 {
        self.frame.fuel_of(INIT_FRAME_MICROS)
    }

    fn instantiate(&self, init_cap: u64) -> Result<Instance, LoadError> {
        self.instantiate_metered(init_cap).0
    }

    /// The same, with the fuel `init` used however it ended, which a decision that instantiates
    /// lazily is charged.
    fn instantiate_metered(&self, init_cap: u64) -> (Result<Instance, LoadError>, u64) {
        self.make(init_cap, Cow::Borrowed(self.name))
    }

    fn make(&self, init_cap: u64, name: Cow<'static, str>) -> (Result<Instance, LoadError>, u64) {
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
                name: name.clone(),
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
        let made = self.init_in(&mut store, &name);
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

    fn init_in(&self, store: &mut Store<HostState>, name: &str) -> Result<Exports, LoadError> {
        let trap = |e: wasmtime::Error| LoadError::Trap {
            name: name.to_owned(),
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
                        name: name.to_owned(),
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
                        name: name.to_owned(),
                        reason,
                    });
                }
                Ok(Exports::Packed(bindings))
            }
        }
    }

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
            // The decision's earlier calls spent its remainder: no call, the stage falls back, the
            // instance stays, and the breaker is untouched (it judged the calls that spent it).
            bump(&self.tally.budget_spent);
            return Call::BudgetGone;
        }
        if inst.store.set_fuel(grant).is_err() {
            return Call::Failed;
        }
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
        // The decision's deadline is on the wall clock: the call draws the remainder by the larger
        // of its fuel time and its elapsed time (underpriced, long host and held calls draw it).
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
                    self.note_ended(frame.decision);
                }
                tracing::debug!(plugin = self.name, error = %format!("{error:#}"), "a guest call failed");
                self.fault(instance, fault);
                Call::Failed
            }
        }
    }

    fn fault(&self, instance: &mut Option<Instance>, fault: Fault) {
        match fault {
            Fault::Trap => bump(&self.tally.traps),
            Fault::Fuel => bump(&self.tally.fuel_exhausted),
            Fault::Invalid => bump(&self.tally.invalid),
        }
        self.drop_instance(instance);
        self.fail(self.runtime.now_micros());
    }

    /// The decision is the breaker's unit: once a plugin failed one, its later opens of it bypass
    /// and its close counts no second failure.
    fn fail(&self, now: u64) {
        let opens = self.decision_opens.get_or_default();
        let (mut part, init, frames) = opens.get();
        part.fail();
        opens.set((part, init, frames));
        self.report(now);
    }

    fn report(&self, now: u64) {
        if self.breaker.failure(now) {
            self.opened("failures");
        }
    }

    fn opened(&self, rule: &'static str) {
        tracing::warn!(
            plugin = self.name,
            rule,
            cooldown_micros = self.breaker.cooldown_micros(),
            "the plugin's breaker opened: its stages take their fallback for the cool-down"
        );
    }

    fn failed_in(&self, decision: u64) -> bool {
        let (part, _, _) = self.decision_opens.get_or_default().get();
        part.failed_in(decision)
    }

    /// Says whether the plugin already failed that decision.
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

    fn note_init(&self, decision: u64, own: OwnTime) {
        let opens = self.decision_opens.get_or_default();
        let (part, init, frames) = opens.get();
        if part.is_of(decision) {
            let frames = frames.saturating_add(u64::from(INIT_FRAME_MICROS));
            opens.set((part, init.plus(own), frames));
        }
    }

    /// Returns whether it was the last close, which takes the decision's latency sample.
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

    fn armed(&self) -> bool {
        self.latency.get().is_some_and(|ring| ring.borrow().armed())
    }

    fn arm(&self) {
        self.latency
            .get_or(|| RefCell::new(ThreadRing::new()))
            .borrow_mut()
            .arm();
    }

    fn drop_instance(&self, instance: &mut Option<Instance>) {
        *instance = None;
        self.emptied.get_or_default().set(true);
    }

    /// Returns the two sums before the call's time is added.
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

    fn note_ended(&self, decision: u64) {
        let spent = self.spent.get_or_default();
        let (stamp, own, frames, _) = spent.get();
        if decision != 0 && stamp == decision {
            spent.set((stamp, own, frames, true));
        }
    }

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
            // The list holds ids and no pool, so the worker stays in it.
            Membership::Left { id, models } => Some(Kept::Left {
                id,
                models: models.into(),
            }),
        };
        if told.changes.len() == FEED_CHANGES {
            told.changes.pop_front();
        }
        told.changes.push_back(kept);
        // Under the lock, so the changes a position names are the ones the lock shows.
        feed.place.fetch_add(1, Ordering::Release);
    }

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
        // Copy under the lock, call after it: no thread handing a change waits on a guest.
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
        // The feed's pending changes come first: the instance hears in the host's order.
        self.catch_up(&mut guard);
        if guard.is_some() {
            self.tell(&mut guard, event);
        }
        // Outside a decision: a dropped instance is made again lazily by the next event or open.
        // The mark is a decision's, for its close; a decision never rebuilds a slot it left alone.
        self.emptied.get_or_default().set(false);
    }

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

fn import_version<'a>(full: &'a str, name: &str) -> Option<&'a str> {
    let rest = full.strip_prefix(name)?;
    rest.strip_prefix('@')
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/wasm/plugin/tests.rs"]
mod tests;
