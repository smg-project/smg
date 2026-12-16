//! One thread per runtime advances the engine's epoch while guest calls are in flight
//! and parks when idle. Dropping the runtime wakes a parked ticker so it can exit.

use std::{
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc,
    },
    time::Instant,
};

use thread_local::ThreadLocal;
use wasmtime::{
    component::{HasSelf, Linker},
    Config, Engine, OptLevel,
};

use super::{
    super::bindings::{record, HostState},
    clock::{thread_cpu_micros, EPOCH_TICK_MICROS},
    LoadError,
};
use crate::plugins::shared::OpenDecisions;

/// Per-thread counts keep guest calls from contending on a single counter.
#[derive(Default)]
struct Ticking {
    stop: AtomicBool,
    parked: AtomicBool,
    busy: ThreadLocal<AtomicU32>,
}

impl Ticking {
    fn any_busy(&self) -> bool {
        self.busy.iter().any(|b| b.load(Ordering::SeqCst) != 0)
    }
}

pub(super) struct Running<'a>(&'a AtomicU32);

impl<'a> Running<'a> {
    pub(super) fn start(runtime: &'a Runtime) -> Self {
        let busy = runtime.ticking.busy.get_or_default();
        busy.fetch_add(1, Ordering::SeqCst);
        // Publish the count before reading `parked`. The ticker sets it before rechecking
        // for work, so it stays awake or we wake it. An early unpark saves a token for park.
        if runtime.ticking.parked.load(Ordering::SeqCst) {
            runtime.ticker.unpark();
        }
        Self(busy)
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Plugins in a process can share a runtime's compiler, linker with four host imports and clock.
/// Runtimes sharing [`OpenDecisions`] share one open decision and remaining budget per thread.
pub struct Runtime {
    pub(super) engine: Engine,
    pub(super) linker: Linker<HostState>,
    pub(super) clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    ticking: Arc<Ticking>,
    ticker: std::thread::Thread,
    pub(super) decisions: Arc<OpenDecisions>,
    pub(super) thread_clock: bool,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.ticking.stop.store(true, Ordering::Relaxed);
        self.ticker.unpark();
    }
}

impl fmt::Debug for Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runtime").finish_non_exhaustive()
    }
}

impl Runtime {
    /// The live clock counts microseconds from runtime creation. If the view uses another
    /// origin, use [`Runtime::with_clock`] so `now-micros` in `observe` and the remaining
    /// veto time use the decision clock.
    pub fn new(decisions: &Arc<OpenDecisions>) -> Result<Self, LoadError> {
        let origin = Instant::now();
        Self::with_clock(decisions, move || {
            u64::try_from(origin.elapsed().as_micros()).unwrap_or(u64::MAX)
        })
    }

    /// Use the clock behind [`RequestFacts::now_micros`](crate::engine::RequestFacts::now_micros).
    /// It must return microseconds since the host's origin.
    pub fn with_clock(
        decisions: &Arc<OpenDecisions>,
        clock: impl Fn() -> u64 + Send + Sync + 'static,
    ) -> Result<Self, LoadError> {
        let mut config = Config::new();
        configure(&mut config);
        let engine = Engine::new(&config).map_err(|e| LoadError::Runtime(e.to_string()))?;
        let mut linker = Linker::<HostState>::new(&engine);
        record::smg::policy::host::add_to_linker::<_, HasSelf<_>>(&mut linker, |state| state)
            .map_err(|e| LoadError::Runtime(e.to_string()))?;
        let ticking = Arc::new(Ticking::default());
        let shared = (Arc::clone(&ticking), engine.clone());
        // Keep the name within the kernel's 15 characters so `/proc` shows it whole.
        let handle = std::thread::Builder::new()
            .name("wasm-epoch".into())
            .spawn(move || {
                let (ticking, engine) = shared;
                while !ticking.stop.load(Ordering::Relaxed) {
                    if ticking.any_busy() {
                        std::thread::sleep(std::time::Duration::from_micros(EPOCH_TICK_MICROS));
                        engine.increment_epoch();
                        continue;
                    }
                    // See `Running::start` for the order of the flag and count checks.
                    ticking.parked.store(true, Ordering::SeqCst);
                    if !ticking.any_busy() {
                        std::thread::park();
                    }
                    ticking.parked.store(false, Ordering::SeqCst);
                }
            })
            .map_err(|e| LoadError::Runtime(e.to_string()))?;
        Ok(Self {
            engine,
            linker,
            clock: Arc::new(clock),
            ticking,
            ticker: handle.thread().clone(),
            decisions: Arc::clone(decisions),
            thread_clock: thread_cpu_micros().is_some(),
        })
    }

    pub fn now_micros(&self) -> u64 {
        (self.clock)()
    }
}

/// The host calls each instance serially and supplies no async imports. Any crate can
/// enable Wasmtime's async component support. In those builds Wasmtime enables concurrency
/// by default and checks it on each call. Disabling it keeps allocator calls consistent
/// across builds and rejects components that require concurrency.
pub(super) fn configure(config: &mut Config) {
    config.wasm_component_model(true);
    config.concurrency_support(false);
    config.consume_fuel(true);
    config.epoch_interruption(true);
    config.cranelift_opt_level(OptLevel::Speed);
}
