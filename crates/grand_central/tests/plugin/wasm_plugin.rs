//! Each decider keeps its own WebAssembly instances. Stages in one binding share a resource per
//! decision and per pair side. Profiles using one binder share one lifecycle observer per build.
//! A decline keeps the instance. Traps and invalid answers drop it and count against the breaker.
//! A run-out also drops it, but counts only if the call got a full frame or the plugin's own
//! prior spend plus the call's grant reaches the decision budget.
#![cfg(feature = "wasm")]
#![expect(
    clippy::expect_used,
    reason = "the guests' assembly and the loads run inside the tests; a failure there is the test's failure"
)]

#[path = "../support"]
mod support {
    pub mod wasm_guest;
}

use std::sync::{
    atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering},
    Arc,
};

use smg_grand_central::{
    document::Needs,
    engine::{
        Binding, Candidate, Constraints, Decision, DecisionSlot, Engine, PairPools, Plan,
        PoolFacts, Profile, RequestFacts, Scratch, Target, WeightedScorer, WorkerId,
    },
    plugins::{
        shared::OpenDecisions,
        wasm::{
            LoadError, Plugin, PluginBinding, PluginSpec, Runtime, WasmFilter, WasmPicker,
            WasmScorer,
        },
    },
    policies::power_of_two::PowerOfTwo,
    stages::Lifecycle,
    tracking::{EventSet, Lease, Side},
};
use support::wasm_guest::{self as guest, mode};

#[path = "wasm_plugin_cases/budgets.rs"]
mod budgets;
#[path = "wasm_plugin_cases/init.rs"]
mod init;
#[path = "wasm_plugin_cases/instances.rs"]
mod instances;
#[path = "wasm_plugin_cases/kept_scores.rs"]
mod kept_scores;
#[path = "wasm_plugin_cases/lifecycle.rs"]
mod lifecycle;
#[path = "wasm_plugin_cases/loading.rs"]
mod loading;
#[path = "wasm_plugin_cases/measurement.rs"]
mod measurement;
#[path = "wasm_plugin_cases/named.rs"]
mod named;
#[path = "wasm_plugin_cases/samples.rs"]
mod samples;
#[path = "wasm_plugin_cases/stages.rs"]
mod stages;
#[path = "wasm_plugin_cases/timing.rs"]
mod timing;
#[path = "wasm_plugin_cases/tries.rs"]
mod tries;
#[path = "wasm_plugin_cases/unwinding.rs"]
mod unwinding;

const FRAME_MICROS: u32 = 10_000;
/// Untimed cases allow a minute because elapsed time counts against the decision.
/// With just one frame, a 10 ms delay in one call could force all later stages to fall back.
const UNTIMED_BUDGET_MICROS: u32 = 60_000_000;
/// At roughly a thousandth of this host's speed, one burn costs about 118 ms of fuel
/// time. Fuel sets the charge unless the call takes longer on the wall clock.
const SLOW_CALIBRATION: u64 = 1;
/// One second of fuel time leaves ample room for a single burn.
const SLOW_FRAME_MICROS: u32 = 1_000_000;
/// At slow calibration, six burns exceed half the pair budget and leave about 600 ms.
/// The decode case halves the budget and uses three burns, leaving about 300 ms.
const PAIR_BUDGET_MICROS: u32 = 1_300_000;
const COUNTERS: [&str; 6] = [
    "observed",
    "now",
    "random",
    "observe-now",
    "observe-session",
    "pick-random",
];

fn runtime() -> Arc<Runtime> {
    Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"))
}

fn spec(name: &str, component: Vec<u8>, mode: u8) -> PluginSpec {
    let mut spec = PluginSpec::new(name, component);
    spec.config = vec![mode];
    spec.budget_micros = FRAME_MICROS;
    spec.metrics = COUNTERS.iter().map(|s| s.to_string()).collect();
    // Lifecycle tests send these events. Decisions read none of them.
    spec.observes = EventSet::ALL;
    spec
}

/// Match the host's wall-clock deadline for `init`, which includes time off CPU.
const INIT_FRAME: std::time::Duration = std::time::Duration::from_millis(100);

/// Attempt limit for cases sensitive to runner delays. The last try must assert even after a delay.
/// `loaded` and `warmed` use `LOADS`. Windows of repeated short holds use `WINDOWS`.
const TRIES: u32 = 3;

const LOADS: u32 = 10;

/// Use when the load must succeed and the case makes no claim about `init` time.
/// Retry an interrupted `init` up to [`LOADS`] attempts in all, even without evidence
/// of time off CPU. A thread can also slow down on CPU. The last attempt must succeed.
fn loaded(runtime: &Arc<Runtime>, spec: PluginSpec) -> Arc<Plugin> {
    loaded_by(|| Plugin::load(runtime, spec.clone()))
}

fn loaded_by(mut load: impl FnMut() -> Result<Arc<Plugin>, LoadError>) -> Arc<Plugin> {
    // Capture rebuild warnings from the first load onward.
    said();
    let mut loads = 0;
    loop {
        let made = load();
        loads += 1;
        if !the_frame_ended_the_init(&made) || loads == LOADS {
            return made.expect("the guest loads");
        }
        made_again("a load", "the host ended its init at the frame's deadline");
    }
}

fn the_frame_ended_the_init<T>(made: &Result<T, LoadError>) -> bool {
    matches!(
        made,
        Err(LoadError::Trap { reason, .. }) if reason.ends_with("wasm trap: interrupt")
    )
}

thread_local! {
    /// Each retry in `warmed` adds an instantiation to this thread's count.
    static WARMED_AGAIN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Like [`loaded`], require success without testing `init` time. See [`the_last_warm_up`]
/// for the extra deadline check.
fn warmed(plugin: &Plugin) {
    let (made, again) = the_last_warm_up(plugin);
    WARMED_AGAIN.set(WARMED_AGAIN.get() + again);
    warm_ups_made_again(again);
    made.expect("it warms");
}

/// Retry only an interrupt after at least [`INIT_FRAME`] of wall time. An earlier
/// interrupt cannot be the host's deadline. Return the last result and retry count
/// so the caller can release waiting threads before reporting retries or asserting.
fn the_last_warm_up(plugin: &Plugin) -> (Result<(), LoadError>, u64) {
    let mut again = 0;
    loop {
        let began = std::time::Instant::now();
        let made = plugin.warm();
        let took = began.elapsed();
        let ended_at_the_deadline = the_frame_ended_the_init(&made) && took >= INIT_FRAME;
        if !ended_at_the_deadline || again + 1 == u64::from(LOADS) {
            return (made, again);
        }
        again += 1;
    }
}

fn warm_ups_made_again(again: u64) {
    for _ in 0..again {
        made_again(
            "a warm-up",
            "the host ended its init at the frame's deadline",
        );
    }
}

fn load(runtime: &Arc<Runtime>, name: &str, component: Vec<u8>, mode: u8) -> Arc<Plugin> {
    loaded(runtime, spec(name, component, mode))
}

fn load_slow(runtime: &Arc<Runtime>, name: &str, component: Vec<u8>, mode: u8) -> Arc<Plugin> {
    let mut spec = spec(name, component, mode);
    spec.fuel_per_micro = SLOW_CALIBRATION;
    spec.budget_micros = SLOW_FRAME_MICROS;
    loaded(runtime, spec)
}

/// Each call creates a separate binder. To share one across profiles, use [`bound_profile`].
fn plugin_profile(
    plugin: &Arc<Plugin>,
    filter_fallback: Option<Box<dyn smg_grand_central::engine::Filter>>,
    scorer_fallback: Option<Box<dyn smg_grand_central::engine::Scorer>>,
    picker_fallback: Option<Box<dyn smg_grand_central::engine::Picker>>,
) -> Profile {
    bound_profile(
        plugin.bind(),
        filter_fallback,
        scorer_fallback,
        picker_fallback,
    )
}

fn bound_profile(
    bound: Arc<PluginBinding>,
    filter_fallback: Option<Box<dyn smg_grand_central::engine::Filter>>,
    scorer_fallback: Option<Box<dyn smg_grand_central::engine::Scorer>>,
    picker_fallback: Option<Box<dyn smg_grand_central::engine::Picker>>,
) -> Profile {
    let filters: Vec<Box<dyn smg_grand_central::engine::Filter>> = vec![Box::new(WasmFilter::new(
        Arc::clone(&bound),
        filter_fallback,
    ))];
    let scorers = vec![WeightedScorer::of(
        Box::new(WasmScorer::new(Arc::clone(&bound), scorer_fallback)),
        1.0,
    )];
    let mut profile = Profile::of(
        "plugin".into(),
        Box::new(WasmPicker::new(bound, picker_fallback)),
    );
    profile.filters = filters;
    profile.scorers = scorers;
    profile
}

fn single_engine(profile: Profile) -> Engine {
    let mut binding = Binding::of("*".into(), 0);
    binding.plan = Plan::Single;
    binding.decode_profile = None;
    binding.shadow = None;
    binding.decode_shadow = None;
    binding.sessions = None;
    Engine::new(vec![profile], vec![binding], 1, Needs::default())
}

fn shadowed_engine(live: Profile, shadow: Profile) -> Engine {
    let mut binding = Binding::of("*".into(), 0);
    binding.plan = Plan::Single;
    binding.decode_profile = None;
    binding.shadow = Some(1);
    binding.decode_shadow = None;
    binding.sessions = None;
    Engine::new(vec![live, shadow], vec![binding], 1, Needs::default())
}

fn plugin_engine(plugin: &Arc<Plugin>) -> Engine {
    single_engine(plugin_profile(plugin, None, None, None))
}

fn pool(n: u32) -> Vec<Candidate> {
    (0..n)
        .map(|i| {
            let mut row = Candidate::default();
            row.position = i;
            row.id = WorkerId(u64::from(i) + 100);
            row.health.healthy = true;
            row.in_flight = n - i;
            row
        })
        .collect()
}

/// To test the decision budget, override the untimed default with `timed` or set the field.
fn facts(seed: u64) -> RequestFacts<'static> {
    let mut facts = RequestFacts::default();
    facts.model = "m";
    facts.budget_micros = UNTIMED_BUDGET_MICROS;
    facts.seed = seed;
    facts.now_micros = 777_000;
    facts
}

fn timed(seed: u64) -> RequestFacts<'static> {
    let mut facts = facts(seed);
    facts.budget_micros = FRAME_MICROS;
    facts
}

fn decide(engine: &Engine, candidates: &[Candidate], seed: u64) -> Decision {
    decide_with(engine, candidates, &facts(seed))
}

fn decide_with(engine: &Engine, candidates: &[Candidate], facts: &RequestFacts<'_>) -> Decision {
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = candidates.len() as u32;
    pool_facts.generation = 1;
    engine.decide(
        facts,
        &pool_facts,
        candidates,
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

/// The targets' ids; a shed or a queue has none, so an assert reads `[]`.
fn pick_ids(decision: &Decision) -> Vec<u64> {
    decision
        .pick()
        .map(|pick| pick.targets.iter().map(|t| t.id.0).collect())
        .unwrap_or_default()
}

fn counter_value(plugin: &Plugin, id: u32) -> u64 {
    plugin
        .counters()
        .read()
        .nth(id as usize)
        .map(|(_, v)| v)
        .expect("a declared counter")
}

/// The guest scores all candidates once. The host reads the two scores in picker order.
#[test]
fn a_plugin_scorer_under_a_two_draw_picker_scores_the_two_drawn() {
    let runtime = runtime();
    for (name, component) in [
        ("record", guest::record_guest()),
        ("packed", guest::packed_guest()),
    ] {
        let plugin = load(&runtime, name, component, mode::LEAST_IN_FLIGHT);
        let mut profile = Profile::of("two-draw".into(), Box::new(PowerOfTwo));
        profile.filters = vec![];
        profile.scorers = vec![WeightedScorer::of(
            Box::new(WasmScorer::new(plugin.bind(), None)),
            1.0,
        )];
        let engine = single_engine(profile);
        // Later rows have fewer requests in flight and score higher.
        let candidates = pool(8);
        let score = |id: u64| 1.0 - (108 - id) as f32 / 100.0;
        let mut leads = std::collections::BTreeSet::new();
        for seed in 1..=64 {
            let decision = decide(&engine, &candidates, seed);
            let ids = pick_ids(&decision);
            assert_eq!(ids.len(), 2, "{name}, seed {seed}: the two drawn");
            assert!(
                ids[0] > ids[1],
                "{name}, seed {seed}: the fewer in flight leads, {ids:?}"
            );
            let Some(pick) = decision.pick() else {
                panic!("a pick, not {decision:?}")
            };
            assert_eq!(
                pick.trace.survivors.get(),
                Some(8),
                "{name}: the filters' count"
            );
            let top = &pick.trace.top[..usize::from(pick.trace.top_len)];
            assert_eq!(
                top.iter().map(|(id, _)| id.0).collect::<Vec<_>>(),
                ids,
                "{name}, seed {seed}: the trace's top rows are the two"
            );
            assert!(
                top.iter().all(|(id, got)| (got - score(id.0)).abs() < 1e-6),
                "{name}, seed {seed}: each row's own score, {top:?}"
            );
            leads.insert(ids[0]);
        }
        assert!(
            leads.len() > 2,
            "{name}: the draw moves the pair, {leads:?}"
        );
        let stats = plugin.stats();
        assert_eq!(
            stats.answered, 128,
            "{name}: the constructor and one score a decision"
        );
        assert_eq!(
            (
                stats.declined,
                stats.traps,
                stats.fuel_exhausted,
                stats.invalid
            ),
            (0, 0, 0, 0),
            "{name}"
        );
    }
}

/// Keep crate warnings with their level and fields. Guest INFO lines can trigger
/// a hold or panic on the logging thread without entering the warning buffer.
struct Said(Arc<std::sync::Mutex<Vec<String>>>);

/// The holds the cases asked: a plugin's name, how long, how many lines.
static HOLDS: std::sync::Mutex<Vec<(String, std::time::Duration, u32)>> =
    std::sync::Mutex::new(Vec::new());

/// Each of `plugin`'s next `lines` INFO messages holds the thread for `nap` inside
/// a guest call because logging calls the host. These tests need a thread clock.
/// Without one, the wall-clock deadline includes the sleep.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn hold(plugin: &str, nap: std::time::Duration, lines: u32) {
    said();
    HOLDS
        .lock()
        .expect("the holds")
        .push((format!("plugin=\"{plugin}\""), nap, lines));
}

static PANICS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

impl tracing::Subscriber for Said {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        (*metadata.level() <= tracing::Level::WARN
            && metadata.target().starts_with("smg_grand_central"))
            || (*metadata.level() == tracing::Level::INFO
                && metadata.target() == "smg_grand_central::plugins::wasm::bindings")
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct Fields(String);
        impl tracing::field::Visit for Fields {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                use std::fmt::Write;
                let _ = write!(self.0, " {}={value:?}", field.name());
            }
        }
        let mut fields = Fields(event.metadata().level().to_string());
        event.record(&mut fields);
        if *event.metadata().level() <= tracing::Level::WARN {
            self.0.lock().expect("the kept lines").push(fields.0);
            return;
        }
        // Release the PANICS lock before unwinding.
        let panics = {
            let mut asked = PANICS.lock().expect("the panics");
            asked
                .iter()
                .position(|named| fields.0.contains(named.as_str()))
                .map(|at| asked.swap_remove(at))
        };
        if panics.is_some() {
            // A panic with a payload of the case's own; the hook stays quiet.
            std::panic::resume_unwind(Box::new("the host panics inside a guest's log line"));
        }
        let nap = HOLDS
            .lock()
            .expect("the holds")
            .iter_mut()
            .find(|(named, _, lines)| *lines > 0 && fields.0.contains(named.as_str()))
            .map(|(_, nap, lines)| {
                *lines -= 1;
                *nap
            });
        if let Some(nap) = nap {
            std::thread::sleep(nap);
        }
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Install one subscriber on first use. The callsite cache is process-wide, so a
/// thread-local subscriber could miss a site another test thread reached first.
/// Cases must select their plugin's lines from the shared buffer.
fn said() -> Arc<std::sync::Mutex<Vec<String>>> {
    static SAID: std::sync::OnceLock<Arc<std::sync::Mutex<Vec<String>>>> =
        std::sync::OnceLock::new();
    Arc::clone(SAID.get_or_init(|| {
        let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
        tracing::subscriber::set_global_default(Said(Arc::clone(&lines)))
            .expect("no other subscriber is the process's");
        lines
    }))
}

fn openings(plugin: &str) -> Vec<String> {
    let named = format!("plugin=\"{plugin}\"");
    said()
        .lock()
        .expect("the kept lines")
        .iter()
        .filter(|line| line.contains("breaker opened") && line.contains(&named))
        .cloned()
        .collect()
}

fn pair_engine(profiles: Vec<Profile>, decode_profile: u16) -> Engine {
    let mut binding = Binding::of("*".into(), 0);
    binding.plan = Plan::PdPair;
    binding.decode_profile = Some(decode_profile);
    binding.shadow = None;
    binding.decode_shadow = None;
    binding.sessions = None;
    Engine::new(profiles, vec![binding], 1, Needs::default())
}

fn pair_decide(engine: &Engine) -> Decision {
    pair_decide_under(engine, UNTIMED_BUDGET_MICROS)
}

fn pair_decide_under(engine: &Engine, budget_micros: u32) -> Decision {
    let mut prefills = pool(3);
    let mut decodes = pool(4);
    for c in prefills.iter_mut().chain(decodes.iter_mut()) {
        c.pair_class = 7;
    }
    for (i, c) in decodes.iter_mut().enumerate() {
        c.id = WorkerId(200 + i as u64);
    }
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 7;
    pool_facts.generation = 1;
    let mut request_facts = facts(9);
    request_facts.budget_micros = budget_micros;
    let mut pools = PairPools::default();
    pools.prefills = &prefills;
    pools.decodes = &decodes;
    engine.decide_pair(
        &request_facts,
        &pool_facts,
        pools,
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

/// At slow calibration, the estimate in microseconds includes one third of the
/// decision's other fuel costs per stage burn.
fn one_burn_micros(runtime: &Arc<Runtime>) -> u32 {
    let mut gauge = spec("burn-gauge", guest::record_guest(), mode::BURN_IN_STAGES);
    gauge.fuel_per_micro = SLOW_CALIBRATION;
    gauge.budget_micros = SLOW_FRAME_MICROS;
    let gauge = loaded(runtime, gauge);
    let before = gauge.stats().fuel_used;
    let mut request_facts = facts(1);
    request_facts.budget_micros = SLOW_FRAME_MICROS;
    let decision = plugin_engine(&gauge).decide(
        &request_facts,
        &four(),
        &pool(4),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    let fuel = gauge.stats().fuel_used - before;
    u32::try_from((fuel / 3).div_ceil(SLOW_CALIBRATION)).expect("fits")
}

fn four() -> PoolFacts<'static> {
    let mut pool = PoolFacts::default();
    pool.pool_size = 4;
    pool.generation = 1;
    pool
}

/// Take `wall` and `cpu` together on the calling thread, using [`bound_clock`] for `cpu`.
fn off_cpu_since(wall: std::time::Instant, cpu: std::time::Duration) -> std::time::Duration {
    wall.elapsed()
        .saturating_sub(bound_clock().saturating_sub(cpu))
}

/// Roughly a quarter of a burn fits within each case's slack. A delay can raise
/// a cheap call's charge sooner than a full burn's at [`SLOW_CALIBRATION`].
const A_HOLD_THAT_MOVES_A_CHARGE: std::time::Duration = std::time::Duration::from_millis(25);

/// `worst` is the longest time off CPU in any one decision of the try.
fn held_counts_are_made_again(
    case: &str,
    stood: bool,
    worst: std::time::Duration,
    made: u32,
) -> bool {
    if stood || worst < A_HOLD_THAT_MOVES_A_CHARGE || made >= TRIES {
        return false;
    }
    made_again(
        case,
        "a decision's thread was off the CPU a quarter of a burn, which moves a charge at the slow calibration",
    );
    true
}

/// Retry before the last try if `paid < begun` (fewer instances than attempts) and
/// `took >= INIT_FRAME`. Lazy `init` timeouts go unreported, so a slow failure can look like one.
/// For a try or search pair, `took` is the shortest wall time among decisions missing an
/// instance, or the longest timed decision if they cannot be distinguished. If an event
/// failed to create an instance, pass the combined time of the events timed together.
fn a_slow_try_an_instance_short_is_made_again(
    case: &str,
    (begun, paid): (u64, u64),
    took: std::time::Duration,
    last: bool,
) -> bool {
    if paid >= begun || took < INIT_FRAME || last {
        return false;
    }
    made_again(
        case,
        &format!(
            "instantiations begun {begun}, instances made {paid}, and {took:?} on the wall clock, the frame of an init or more"
        ),
    );
    true
}

/// User and kernel CPU time in /proc clock ticks, if available for this thread.
fn thread_ticks_outside_and_inside_the_kernel() -> Option<(u64, u64)> {
    let stat = std::fs::read_to_string("/proc/thread-self/stat").ok()?;
    // Names may contain spaces. User and kernel times are words 12 and 13 after the name.
    let mut words = stat.rsplit(") ").next()?.split_whitespace().skip(11);
    let outside = words.next()?.parse().ok()?;
    let inside = words.next()?.parse().ok()?;
    Some((outside, inside))
}

/// `once` gets a one-based try number. Report suspected delays with [`made_again`] and
/// return false to retry within the limit set by [`TRIES`]. See [`warnings`].
fn tried(once: impl Fn(u32) -> bool) {
    assert!(
        (1..=TRIES).any(|made| {
            TRY_BEGAN.set(said().lock().expect("the kept lines").len());
            once(made)
        }),
        "the last try asserts, so one try stands"
    );
}

thread_local! {
    static TRY_BEGAN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The load succeeded under the same `init` deadline. Retry a failed close rebuild
/// only on deadline evidence from [`the_frame_ended_the_rebuild`] and before the last try.
/// As in [`loaded`], a slowdown on CPU can spend the frame, so `held` is diagnostic only.
fn the_close_rebuilt(case: &str, plugin: &Plugin, held: std::time::Duration, made: u32) -> bool {
    if !plugin.is_warm() && the_frame_ended_the_rebuild(plugin.name()) && made < TRIES {
        made_again(
            case,
            "the host ended the rebuild's init at the init frame's deadline, on the wall clock",
        );
        return false;
    }
    assert!(
        plugin.is_warm(),
        "{case}: the instance is dropped and the close rebuilds the slot (try {made}, the thread off the CPU {held:?}); \
         the plugin read {:?}; the host said {:?}",
        plugin.stats(),
        warnings(plugin.name())
    );
    true
}

/// At least one rebuild failure must appear, and all such warnings for this plugin
/// must report interrupts. Tries reuse names, so [`warnings`] must exclude earlier tries.
fn the_frame_ended_the_rebuild(plugin: &str) -> bool {
    let rebuilds: Vec<String> = warnings(plugin)
        .into_iter()
        .filter(|line| line.contains("the rebuild of a dropped instance failed"))
        .collect();
    !rebuilds.is_empty()
        && rebuilds
            .iter()
            .all(|line| line.contains("wasm trap: interrupt"))
}

/// Only warnings captured after [`said`] installed the subscriber are available.
/// Read this plugin's lines since the thread's try began, or all its lines without a try.
fn warnings(plugin: &str) -> Vec<String> {
    let named = format!("plugin=\"{plugin}\"");
    said()
        .lock()
        .expect("the kept lines")
        .iter()
        .skip(TRY_BEGAN.get())
        .filter(|line| line.contains(&named))
        .cloned()
        .collect()
}

/// Allow less than a quarter frame off CPU. Without a thread clock, both readings
/// use wall time and cannot detect a hold.
fn decide_on_the_cpu(decide: impl FnOnce() -> Decision) -> (Decision, bool) {
    let hold = std::time::Duration::from_micros(u64::from(FRAME_MICROS) / 4);
    let (wall, cpu) = (std::time::Instant::now(), bound_clock());
    let decision = decide();
    (decision, off_cpu_since(wall, cpu) < hold)
}

/// The window counts 64 samples. A decision that charges the plugin nothing adds none.
/// A delay in an earlier call can spend the 10 ms budget before the plugin runs.
/// In these cases a hold under a quarter frame leaves room for the plugin's call and
/// a sample above half the budget. Check [`no_hold`] before asserting timing-sensitive counts.
fn decide_until_open(plugin: &Plugin, decide: impl Fn(u64) -> Decision) -> (u64, bool) {
    let (mut decisions, mut on_the_cpu) = (0, true);
    while plugin.stats().breaker_opens == 0 {
        decisions += 1;
        assert!(
            decisions <= 256,
            "no opening in 256 decisions: {:?}",
            plugin.stats()
        );
        let (decision, kept) = decide_on_the_cpu(|| decide(decisions));
        on_the_cpu &= kept;
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the fallbacks decide"
        );
    }
    (decisions, on_the_cpu)
}

/// Report skipped count assertions so affected runs can be counted with `--nocapture`.
#[expect(
    clippy::print_stdout,
    reason = "a run that excuses a count reports it on stdout under --nocapture"
)]
fn excused(case: &str, why: &str) {
    println!("{case}: a count is not asserted in this run: {why}");
}

/// Report each retry separately from skipped counts.
#[expect(
    clippy::print_stdout,
    reason = "a try that is made again reports it on stdout under --nocapture"
)]
fn made_again(case: &str, why: &str) {
    println!("{case}: made again in this run: {why}");
}

/// Without a thread clock, holds count as plugin time. A window of holds within
/// the neighbour's calls can open its breaker even when the calls finish on time.
const A_HOLD_OPENED_THE_NEIGHBOUR: &str =
    "on a host with no thread clock a hold opened the honest neighbour's breaker";

/// With a thread clock, the first sample slow from unread time alone arms the thread
/// to measure later holds. Assert the neighbour stays closed even under delays.
/// Without that clock, assert only on quiet runs and report openings on the others.
fn the_neighbour_stays(case: &str, quiet: bool, neighbour: &Plugin) {
    let stats = neighbour.stats();
    if quiet || cfg!(any(target_os = "linux", target_os = "macos")) {
        assert_eq!(
            stats.breaker_opens, 0,
            "{case}: the honest neighbour stays: {stats:?}"
        );
    } else if stats.breaker_opens != 0 {
        excused(case, A_HOLD_OPENED_THE_NEIGHBOUR);
    }
}

/// Require every decision to pass [`decide_on_the_cpu`] and no stalls on these plugins.
/// Counters can miss a hold during an unmeasured call that finishes on time but spends
/// a later call's budget. A spinner's first slow sample can itself count as `unread`
/// and arm the thread, as a late call would. That count alone cannot identify a hold.
fn no_hold(case: &str, on_the_cpu: bool, plugins: &[&Plugin]) -> bool {
    let held: u64 = plugins.iter().map(|plugin| plugin.stats().stalls).sum();
    if !on_the_cpu {
        excused(
            case,
            "a decision's thread was off the CPU a quarter of the budget",
        );
    } else if held != 0 {
        excused(case, &format!("{held} held call(s) counted"));
    }
    on_the_cpu && held == 0
}

/// Match the host's call clock, using thread CPU time where available and wall time
/// elsewhere. The origin is local to this clock.
fn bound_clock() -> std::time::Duration {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let now = rustix::time::clock_gettime(rustix::time::ClockId::ThreadCPUTime);
        std::time::Duration::new(
            u64::try_from(now.tv_sec).unwrap_or(0),
            u32::try_from(now.tv_nsec).unwrap_or(0),
        )
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        ORIGIN.get_or_init(std::time::Instant::now).elapsed()
    }
}

fn steered_runtime(steer: &Arc<AtomicU8>, nap: std::time::Duration) -> Arc<Runtime> {
    steered_runtime_counting(steer, nap).0
}

/// A zero setting returns zero immediately. Otherwise the clock sleeps and returns
/// the setting minus one. The sleep costs the guest no fuel. Subtract the counted
/// naps from time off CPU to isolate runner delays.
fn steered_runtime_counting(
    steer: &Arc<AtomicU8>,
    nap: std::time::Duration,
) -> (Arc<Runtime>, Arc<AtomicU32>) {
    let steer = Arc::clone(steer);
    let naps = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&naps);
    let runtime = Runtime::with_clock(&OpenDecisions::new(), move || {
        match steer.load(Ordering::Relaxed) {
            0 => 0,
            value => {
                std::thread::sleep(nap);
                counted.fetch_add(1, Ordering::Relaxed);
                u64::from(value - 1)
            }
        }
    })
    .expect("a runtime");
    (Arc::new(runtime), naps)
}

/// Load while the guest's single `init` clock query still returns immediately.
fn plugin_whose_init_asks(
    nap_millis: u64,
    tweak: impl FnOnce(&mut PluginSpec),
) -> (Arc<AtomicU8>, Arc<Runtime>, Arc<Plugin>) {
    let clock = Arc::new(AtomicU8::new(0));
    let runtime = steered_runtime(&clock, std::time::Duration::from_millis(nap_millis));
    let mut asks = spec("init-asks", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    asks.config.push(mode::INIT_ASKS_THE_CLOCK);
    tweak(&mut asks);
    let plugin = loaded(&runtime, asks);
    (clock, runtime, plugin)
}

#[derive(Clone, Copy, Debug)]
enum Inside {
    WarmsAs(DecisionSlot),
    TellsUnderNoName,
    HandsAMember(WorkerId),
    /// Moves the case's own clock to a time, in microseconds.
    MovesTheClock(&'static AtomicU64, u64),
    TurnsElsewhereAs(DecisionSlot),
}

thread_local! {
    static HELD_NAME: std::cell::RefCell<Option<smg_grand_central::engine::DecisionSlotGuard>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs on the deciding thread even when the open breaker bypasses the plugin.
struct ActsInside {
    plugin: Arc<Plugin>,
    tells: Arc<Engine>,
    does: Inside,
}

impl std::fmt::Debug for ActsInside {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActsInside")
            .field("does", &self.does)
            .finish_non_exhaustive()
    }
}

impl smg_grand_central::engine::Filter for ActsInside {
    fn name(&self) -> &'static str {
        "acts-inside"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn smg_grand_central::engine::DecisionScope> {
        Some(self)
    }
}

impl smg_grand_central::engine::DecisionScope for ActsInside {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        match self.does {
            Inside::WarmsAs(other) => {
                let _turn = other.enter();
                warmed(&self.plugin);
            }
            Inside::TellsUnderNoName => {
                drop(HELD_NAME.take());
                self.tells
                    .on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
            }
            Inside::HandsAMember(worker) => {
                self.tells
                    .on_membership(&smg_grand_central::tracking::Membership::Added(worker));
            }
            Inside::MovesTheClock(clock, to) => clock.store(to, Ordering::Relaxed),
            Inside::TurnsElsewhereAs(other) => {
                let tells = &self.tells;
                std::thread::scope(|scope| {
                    scope
                        .spawn(|| {
                            let _turn = other.enter();
                            let _ = decide(tells, &pool(4), 1);
                        })
                        .join()
                        .expect("the thread that takes its turn elsewhere");
                });
            }
        }
    }

    fn close(&self) {}
}

/// The plugin's profile with a scope of the host opened after the plugin's.
fn profile_that(plugin: &Arc<Plugin>, tells: &Arc<Engine>, does: Inside) -> Profile {
    let mut profile = plugin_profile(plugin, None, None, None);
    profile.filters.push(Box::new(ActsInside {
        plugin: Arc::clone(plugin),
        tells: Arc::clone(tells),
        does,
    }));
    profile
}
