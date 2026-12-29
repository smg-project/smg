//! Preprocessing never uses rayon's global pool: it wakes workers per the machine's size, which
//! costs more than sub-millisecond work. A split is bounded by the pool's free share.

use std::{
    cell::Cell,
    marker::PhantomData,
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
};

/// Measured split crossover across image resizes and wire writers: below 2 MiB a pool wake-up
/// costs more than serial work on one or two concurrent requests.
pub(super) const PARALLEL_MIN_BYTES: usize = 2 << 20;
const MAX_TASKS_PER_OPERATION: usize = 8;
const DEFAULT_POOL_THREADS: usize = 8;
/// Overrides the dedicated pool's size (a positive thread count): threads one image may use.
/// Not a CPU cap under load: an operation that finds the pool busy runs on its caller's thread.
pub const POOL_THREADS_ENV: &str = "SMG_MM_THREADS";
/// Prefix of the dedicated pool's thread names.
pub const POOL_THREAD_NAME_PREFIX: &str = "smg-mm-";

/// Where preprocessing tasks run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parallelism {
    Pool(NonZeroUsize),
    Inline,
}

impl Parallelism {
    /// The pool the crate uses when the host names none: `SMG_MM_THREADS` when set to a positive
    /// count, else the smaller of the machine's parallelism and eight.
    pub fn default_pool() -> Self {
        let from_env = std::env::var(POOL_THREADS_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .and_then(NonZeroUsize::new);
        let threads = from_env.unwrap_or_else(|| {
            let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
            NonZeroUsize::new(cores.clamp(1, DEFAULT_POOL_THREADS)).unwrap_or(NonZeroUsize::MIN)
        });
        Self::Pool(threads)
    }
}

static PARALLELISM: OnceLock<Parallelism> = OnceLock::new();
static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
static BUSY_TASKS: AtomicUsize = AtomicUsize::new(0);

struct BusyTask;

impl BusyTask {
    fn begin() -> Self {
        BUSY_TASKS.fetch_add(1, Ordering::Relaxed);
        BusyTask
    }
}

impl Drop for BusyTask {
    fn drop(&mut self) {
        BUSY_TASKS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Choose once per process, before the first preprocessing call; returns the mode already in force
/// when it differs from the one asked for.
pub fn configure_parallelism(mode: Parallelism) -> Result<(), Parallelism> {
    match PARALLELISM.set(mode) {
        Ok(()) => Ok(()),
        Err(_) => {
            let current = parallelism();
            if current == mode {
                Ok(())
            } else {
                Err(current)
            }
        }
    }
}

/// The mode in force (the default pool when the host chose none).
pub fn parallelism() -> Parallelism {
    *PARALLELISM.get_or_init(Parallelism::default_pool)
}

/// The pool, built on first use; `None` when its threads could not be
/// created, in which case tasks run inline on the calling thread.
fn pool(threads: NonZeroUsize) -> Option<&'static rayon::ThreadPool> {
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .thread_name(|index| format!("{POOL_THREAD_NAME_PREFIX}{index}"))
            .build()
            .map_err(|error| {
                tracing::warn!(%error, "could not build the preprocessing pool; running inline");
            })
            .ok()
    })
    .as_ref()
}

pub(crate) struct Spawner<'a, 'scope> {
    inner: SpawnerInner<'a, 'scope>,
}

enum SpawnerInner<'a, 'scope> {
    Pool(&'a rayon::Scope<'scope>),
    Inline(PhantomData<&'scope ()>),
}

impl<'scope> Spawner<'_, 'scope> {
    pub(crate) fn spawn<F>(&self, task: F)
    where
        F: FnOnce(&Spawner<'_, 'scope>) + Send + 'scope,
    {
        match self.inner {
            SpawnerInner::Pool(scope) => {
                let busy = BusyTask::begin();
                scope.spawn(move |scope| {
                    let _busy = busy;
                    task(&Spawner {
                        inner: SpawnerInner::Pool(scope),
                    });
                });
            }
            SpawnerInner::Inline(_) => task(&Spawner {
                inner: SpawnerInner::Inline(PhantomData),
            }),
        }
    }
}

pub(crate) fn scope<'scope, OP, R>(operation: OP) -> R
where
    OP: FnOnce(&Spawner<'_, 'scope>) -> R + Send,
    R: Send,
{
    #[cfg(test)]
    SCOPES_ENTERED.set(SCOPES_ENTERED.get() + 1);
    let pool = match parallelism() {
        Parallelism::Inline => None,
        Parallelism::Pool(threads) => pool(threads),
    };
    match pool {
        Some(pool) => {
            debug_assert!(
                !ON_CALLER.get(),
                "an operation run by `on_caller` entered a scope on the pool"
            );
            pool.scope(|scope| {
                operation(&Spawner {
                    inner: SpawnerInner::Pool(scope),
                })
            })
        }
        None => operation(&Spawner {
            inner: SpawnerInner::Inline(PhantomData),
        }),
    }
}

thread_local! {
    static ON_CALLER: Cell<bool> = const { Cell::new(false) };
}

/// Every [`task_count`] inside `operation` reads one task. The flag is thread-local: a task spawned
/// elsewhere does not carry it, and `operation` enters no [`scope`] on the pool, where a waiting
/// worker would run other operations' tasks under it.
pub(crate) fn on_caller<R>(operation: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ON_CALLER.set(self.0);
        }
    }
    let _restore = Restore(ON_CALLER.replace(true));
    operation()
}

/// Pure split decision: tasks to spawn for a site's byte gate, output bytes, work items, per-task
/// grain, and currently free pool workers.
#[inline]
pub(super) fn split_task_count(
    min_bytes: usize,
    output_bytes: usize,
    work_items: usize,
    min_items_per_task: usize,
    free_workers: usize,
) -> usize {
    debug_assert!(min_items_per_task > 0);
    let floor = min_bytes.max(PARALLEL_MIN_BYTES);
    if free_workers <= 1
        || output_bytes < floor
        || work_items < min_items_per_task.saturating_mul(2)
    {
        return 1;
    }
    (work_items / min_items_per_task)
        .min(free_workers)
        .clamp(1, MAX_TASKS_PER_OPERATION)
}

#[inline]
fn task_count_for(
    mode: Parallelism,
    min_bytes: usize,
    output_bytes: usize,
    work_items: usize,
    min_items_per_task: usize,
) -> usize {
    if ON_CALLER.get() {
        return 1;
    }
    let threads = match mode {
        Parallelism::Inline => return 1,
        Parallelism::Pool(threads) => threads.get(),
    };
    let free = if threads <= 1 {
        0
    } else {
        threads.saturating_sub(BUSY_TASKS.load(Ordering::Relaxed))
    };
    split_task_count(
        min_bytes,
        output_bytes,
        work_items,
        min_items_per_task,
        free,
    )
}

pub(crate) fn task_count(
    output_bytes: usize,
    work_items: usize,
    min_items_per_task: usize,
) -> usize {
    task_count_above(
        PARALLEL_MIN_BYTES,
        output_bytes,
        work_items,
        min_items_per_task,
    )
}

/// Like [`task_count`], with a per-site byte gate independent of `min_items_per_task`.
pub(super) fn task_count_above(
    min_bytes: usize,
    output_bytes: usize,
    work_items: usize,
    min_items_per_task: usize,
) -> usize {
    task_count_for(
        parallelism(),
        min_bytes,
        output_bytes,
        work_items,
        min_items_per_task,
    )
}

pub(crate) fn for_each_row_band(
    out: &mut [u8],
    scratch: &mut [u8],
    rows: usize,
    row_bytes: usize,
    tasks: usize,
    work: impl Fn(usize, &mut [u8], &mut [u8]) + Sync,
) {
    assert_eq!(
        out.len(),
        rows.saturating_mul(row_bytes),
        "for_each_row_band output length must equal rows * row_bytes"
    );
    let tasks = tasks.max(1);
    assert_eq!(scratch.len() % tasks, 0, "scratch not a multiple of tasks");
    if tasks <= 1 {
        work(0, out, scratch);
        return;
    }
    let band_rows = rows.div_ceil(tasks);
    let scratch_stride = scratch.len() / tasks;
    scope(|spawner| {
        let work = &work;
        let (mut out_rest, mut scratch_rest, mut first_row) = (out, scratch, 0usize);
        while first_row < rows {
            let n = band_rows.min(rows - first_row);
            let (band, tail) = out_rest.split_at_mut(n * row_bytes);
            out_rest = tail;
            let (buf, buf_tail) = scratch_rest.split_at_mut(scratch_stride);
            scratch_rest = buf_tail;
            let start = first_row;
            first_row += n;
            spawner.spawn(move |_| work(start, band, buf));
        }
    });
}

/// Whole tasks asked of the pool and not yet ended: the queue ahead of the next one, which
/// [`BUSY_TASKS`] does not see (it counts at spawn, and a spawn itself waits for a pool thread).
static WHOLE_TASKS: AtomicUsize = AtomicUsize::new(0);

pub(crate) struct WholeTasks(usize);

impl WholeTasks {
    fn begin(tasks: usize) -> (usize, Self) {
        let ahead = WHOLE_TASKS.fetch_add(tasks, Ordering::Relaxed);
        (ahead, WholeTasks(tasks))
    }
}

impl Drop for WholeTasks {
    fn drop(&mut self) {
        WHOLE_TASKS.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// Whether the pool takes `tasks` whole tasks of one operation, which then count as asked of it
/// until the guard drops.
pub(crate) fn pool_takes(tasks: usize) -> Option<WholeTasks> {
    if ON_CALLER.get() {
        return None;
    }
    let threads = match parallelism() {
        Parallelism::Inline => return None,
        Parallelism::Pool(threads) => threads.get(),
    };
    let (ahead, asked) = WholeTasks::begin(tasks);
    (ahead < threads.saturating_mul(tasks)).then_some(asked)
}

#[cfg(test)]
pub(crate) fn whole_tasks_ahead(tasks: usize) -> WholeTasks {
    WholeTasks::begin(tasks).1
}

#[cfg(test)]
pub(crate) fn whole_tasks_counted() -> usize {
    WHOLE_TASKS.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static SCOPES_ENTERED: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn scopes_entered() -> usize {
    SCOPES_ENTERED.get()
}

/// Taken by the tests that hold the shared pool; tests elsewhere spawn on it too, so counts are
/// read with slack.
#[cfg(test)]
pub(crate) static POOL_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn free_workers() -> usize {
    match parallelism() {
        Parallelism::Inline => 0,
        Parallelism::Pool(threads) => threads
            .get()
            .saturating_sub(BUSY_TASKS.load(Ordering::Relaxed)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_operations_stay_serial() {
        assert_eq!(task_count(PARALLEL_MIN_BYTES - 1, 1_024, 1), 1);
        assert_eq!(task_count(PARALLEL_MIN_BYTES, 63, 32), 1);
    }

    #[test]
    fn split_task_count_pins_gates_grain_cap_and_caller_rules() {
        use crate::vision::{
            processors::{
                glm53_flash::{WIRE_PATCHES_GRAIN as GG, WIRE_PATCHES_SPLIT_MIN_BYTES as GB},
                muse_spark::{WIRE_PATCHES_GRAIN as MG, WIRE_PATCHES_SPLIT_MIN_BYTES as MB},
                qwen_vl_base::{PATCH_BLOCKS_GRAIN as QG, PATCH_BLOCKS_SPLIT_MIN_BYTES as QB},
            },
            transforms::{
                pil_both_work_bytes, DEINTERLEAVE_GRAIN as DG, DEINTERLEAVE_SPLIT_MIN_BYTES as DB,
            },
        };

        const MIB2: usize = 2 << 20;
        const MIB4: usize = 4 << 20;
        const MIB5: usize = 5 << 20;
        const MIB12: usize = 12 << 20;
        const P: usize = PARALLEL_MIN_BYTES;

        assert_eq!((QG, GG, DG, MG), (32, 32, 32, 32));
        let cases = [
            ("global_below", P, MIB2 - 1, usize::MAX, 1, 8, 1),
            ("global_at", P, MIB2, usize::MAX, 1, 8, 8),
            ("clamp_below", 1, MIB2 - 1, 1024, 32, 8, 1),
            ("clamp_at", 1, MIB2, 64, 32, 8, 2),
            ("grain_below", MIB5, MIB5, 63, 32, 8, 1),
            ("grain_at", MIB5, MIB5, 64, 32, 8, 2),
            ("grain_three", MIB5, MIB5, 96, 32, 8, 3),
            ("cap_max", P, P, usize::MAX, 1, 12, 8),
            ("cap_free", P, P, 1024, 32, 3, 3),
            ("free_zero", P, usize::MAX, usize::MAX, 1, 0, 1),
            ("free_one", P, usize::MAX, usize::MAX, 1, 1, 1),
            ("free_two", P, usize::MAX, usize::MAX, 1, 2, 2),
            ("grain_overflow", MIB5, MIB5, 1024, usize::MAX, 8, 1),
            ("qwen_below", QB, MIB5 - 1, 576, QG, 8, 1),
            ("qwen_at", QB, MIB5, 576, QG, 8, 8),
            ("glm_below", GB, MIB4 - 1, 3136, GG, 8, 1),
            ("glm_at", GB, MIB4, 3136, GG, 8, 8),
            ("muse_below", MB, MIB4 - 1, 1780, MG, 8, 1),
            ("muse_at", MB, MIB4, 1784, MG, 8, 8),
            ("deint_below", DB, MIB12 - 1, (1 << 20) - 1, DG, 8, 1),
            ("deint_at", DB, MIB12, 1 << 20, DG, 8, 8),
            ("deint_1344", DB, 1344 * 1344 * 12, 1344 * 1344, DG, 8, 8),
            (
                "pil_below",
                P,
                pil_both_work_bytes(MIB2 - 2, MIB2, 4),
                756,
                32,
                8,
                1,
            ),
            (
                "pil_at",
                P,
                pil_both_work_bytes(MIB2, MIB2, 4),
                756,
                32,
                8,
                8,
            ),
        ];
        for (name, min_bytes, output_bytes, work_items, grain, free, want) in cases {
            assert_eq!(
                split_task_count(min_bytes, output_bytes, work_items, grain, free),
                want,
                "{name}"
            );
        }

        on_caller(|| assert_eq!(task_count_above(QB, usize::MAX, usize::MAX, 1), 1));
        assert_eq!(
            task_count_for(Parallelism::Inline, QB, usize::MAX, usize::MAX, 1),
            1
        );
        assert_eq!(task_count_above(QB, MIB5 - 1, 576, QG), 1);
    }

    #[test]
    fn task_count_respects_operation_and_pool_limits() {
        let tasks = task_count(PARALLEL_MIN_BYTES, usize::MAX, 1);
        assert!(tasks <= MAX_TASKS_PER_OPERATION);
        if let Parallelism::Pool(threads) = parallelism() {
            assert!(tasks <= threads.get());
        } else {
            assert_eq!(tasks, 1);
        }
    }

    #[test]
    fn an_operation_on_its_caller_is_one_task() {
        let largest = || task_count(usize::MAX, usize::MAX, 1);
        on_caller(|| {
            assert!(ON_CALLER.get(), "the flag is set inside the operation");
            assert_eq!(largest(), 1);
            assert_eq!(on_caller(largest), 1);
            assert_eq!(largest(), 1, "a nested call ends the outer one");
            let elsewhere = std::thread::scope(|scope| {
                scope
                    .spawn(|| ON_CALLER.get())
                    .join()
                    .expect("the thread returns")
            });
            assert!(!elsewhere, "another thread took the flag");
        });
        assert!(!ON_CALLER.get(), "the flag outlived its operation");
    }

    #[test]
    fn a_panic_on_its_caller_restores_the_word() {
        let unwound = std::panic::catch_unwind(|| {
            on_caller(|| {
                if ON_CALLER.get() {
                    std::panic::panic_any("the operation fails");
                }
            });
        });
        assert!(unwound.is_err(), "the flag was not set");
        assert!(!ON_CALLER.get(), "the flag outlived the panic");
    }

    #[test]
    fn the_default_pool_is_small() {
        let Parallelism::Pool(threads) = Parallelism::default_pool() else {
            panic!("the default is a pool");
        };
        assert!(threads.get() <= DEFAULT_POOL_THREADS);
    }

    #[test]
    fn a_busy_pool_keeps_a_new_operation_whole() {
        use std::{
            sync::{mpsc, Mutex},
            time::{Duration, Instant},
        };
        let _serial = POOL_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Parallelism::Pool(threads) = parallelism() else {
            return;
        };
        let threads = threads.get();
        let before = BUSY_TASKS.load(Ordering::Relaxed);
        let (release, held) = mpsc::channel::<()>();
        let held = Mutex::new(held);
        let split = std::thread::scope(|threads_scope| {
            threads_scope.spawn(|| {
                scope(|spawner| {
                    for _ in 0..threads {
                        spawner.spawn(|_| {
                            let _ = held
                                .lock()
                                .expect("receiver")
                                .recv_timeout(Duration::from_secs(10));
                        });
                    }
                });
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while BUSY_TASKS.load(Ordering::Relaxed) < before + threads && Instant::now() < deadline
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            let split = task_count(PARALLEL_MIN_BYTES, usize::MAX, 1);
            // Released before any assertion, so a failure cannot wait out the holds.
            for _ in 0..threads {
                let _ = release.send(());
            }
            drop(release);
            split
        });
        assert_eq!(
            split, 1,
            "a pool held by {threads} tasks splits a new operation no further"
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while BUSY_TASKS.load(Ordering::Relaxed) > before && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            BUSY_TASKS.load(Ordering::Relaxed) <= before,
            "the count did not return once the held tasks did"
        );
    }

    #[test]
    fn a_scope_runs_every_task_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let _serial = POOL_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let count = AtomicUsize::new(0);
        scope(|spawner| {
            for _ in 0..16 {
                spawner.spawn(|_| {
                    count.fetch_add(1, Ordering::SeqCst);
                });
            }
        });
        assert_eq!(count.load(Ordering::SeqCst), 16);
    }

    #[test]
    #[should_panic(expected = "for_each_row_band output length must equal rows * row_bytes")]
    fn for_each_row_band_panics_on_mismatched_output_length() {
        let mut out = [0u8; 5];
        for_each_row_band(&mut out, &mut [], 2, 2, 2, |_, _, _| {});
    }

    #[test]
    #[should_panic(expected = "scratch not a multiple of tasks")]
    fn for_each_row_band_panics_on_non_multiple_scratch_length() {
        let (mut out, mut scratch) = ([0u8; 4], [0u8; 3]);
        for_each_row_band(&mut out, &mut scratch, 2, 2, 2, |_, _, _| {});
    }
}
