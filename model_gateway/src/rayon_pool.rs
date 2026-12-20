//! Rayon's global pool, settled ahead of its first use: built by the gateway, or the host's.

use std::{env, error::Error, io, num::NonZeroUsize, panic, sync::mpsc, thread};

use parking_lot::Mutex;
use rayon::{ThreadBuilder, ThreadPoolBuilder};
use tokio::runtime::Handle;
use tracing::{info, warn};

static SETTLED: Mutex<bool> = Mutex::new(false);

type Wait = Box<dyn FnOnce() + Send>;

/// For a host that built rayon's global pool itself: the gateway keeps that pool and starts no
/// thread for it. Call it once that pool stands and ahead of the gateway's first context: where
/// rayon holds no pool yet, the job that this runs is rayon's first use.
pub fn adopt() -> Result<(), String> {
    let mut settled = SETTLED.lock();
    if !*settled {
        runs_a_job()?;
        info!(threads = rayon::current_num_threads(), "Rayon pool adopted");
        *settled = true;
    }
    Ok(())
}

/// Builds the pool once a process: as many threads as `RAYON_NUM_THREADS` states, else one for each
/// worker of the runtime entered here and no more than one a CPU, which is rayon's own count.
/// Outside a runtime, and where rayon holds a pool, it builds none.
pub(crate) fn build() -> Result<(), String> {
    let Ok(runtime) = Handle::try_current() else {
        return Ok(());
    };
    let stated = env::var("RAYON_NUM_THREADS").ok();
    let cpus = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let threads = threads_of(stated.as_deref(), runtime.metrics().num_workers(), cpus);
    let named = |index: usize, wait: Wait| {
        let builder = thread::Builder::new().name(format!("smg-rayon-{index}"));
        builder.spawn(wait).map(drop)
    };
    if build_on(threads, named)? {
        info!(threads = rayon::current_num_threads(), "Rayon pool sized");
    }
    Ok(())
}

fn threads_of(stated: Option<&str>, workers: usize, cpus: usize) -> NonZeroUsize {
    let limit = workers.min(cpus).min(rayon::max_num_threads());
    let ours = NonZeroUsize::new(limit).unwrap_or(NonZeroUsize::MIN);
    let stated = stated.and_then(|stated| stated.parse().ok());
    stated.unwrap_or(ours)
}

/// A pool whose build failed panics at every use, for the life of the process.
fn runs_a_job() -> Result<(), &'static str> {
    panic::catch_unwind(|| rayon::scope(|_| ())).map_err(|_| {
        "rayon's global pool runs no job: rayon builds it once a process, and that build failed"
    })
}

/// Starts every thread before rayon hears of the pool: rayon keeps a thread's refusal for the life
/// of the process, and one that `start` refuses fails this call alone. `false`: the pool is not
/// this call's: it was settled before, or rayon held one, which stays once it ran a job.
fn build_on(
    threads: NonZeroUsize,
    mut start: impl FnMut(usize, Wait) -> io::Result<()>,
) -> Result<bool, String> {
    let mut settled = SETTLED.lock();
    if *settled {
        return Ok(false);
    }
    let most = rayon::max_num_threads();
    if threads.get() > most {
        return Err(format!(
            "rayon's pool takes at most {most} threads, not {threads}: set RAYON_NUM_THREADS lower"
        ));
    }
    let mut waiting = Vec::new();
    for index in 0..threads.get() {
        let (hand, handed) = mpsc::sync_channel::<ThreadBuilder>(1);
        let wait = move || {
            if let Ok(worker) = handed.recv() {
                worker.run();
            }
        };
        start(index, Box::new(wait)).map_err(|refused| {
            format!(
                "the host refused thread {} of the {threads} that rayon's pool takes: {refused}; \
                 set a lower --runtime-worker-threads or RAYON_NUM_THREADS, or raise the host's \
                 thread limit",
                index + 1
            )
        })?;
        waiting.push(hand);
    }
    let mut waiting = waiting.into_iter();
    let taken = ThreadPoolBuilder::new()
        .num_threads(threads.get())
        .spawn_handler(|worker| {
            let handed = waiting.next().and_then(|hand| hand.send(worker).ok());
            handed.ok_or_else(|| io::ErrorKind::BrokenPipe.into())
        })
        .build_global();
    if let Err(error) = &taken {
        if error.source().is_some() {
            return Err(format!("rayon's pool handoff failed: {error}"));
        }
        // Rayon answers so behind a pool and behind a build that failed: a job tells them apart.
        runs_a_job().map_err(|failed| format!("{failed} ({error})"))?;
        warn!(%error, "Rayon pool not built by the gateway: its size is not the gateway's");
    }
    *settled = true;
    Ok(taken.is_ok())
}

#[cfg(test)]
#[path = "../tests/unit/rayon_pool/tests.rs"]
mod tests;
