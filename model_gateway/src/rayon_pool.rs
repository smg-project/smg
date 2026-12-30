//! Rayon's global pool, settled ahead of its first use: built by the gateway, or the host's.

use std::{env, error::Error, io, num::NonZeroUsize, panic, sync::mpsc, thread};

use parking_lot::Mutex;
use rayon::{ThreadBuilder, ThreadPoolBuilder};
use tokio::runtime::Handle;
use tracing::{info, warn};

static SETTLED: Mutex<bool> = Mutex::new(false);

type Wait = Box<dyn FnOnce() + Send>;

/// For a host that built rayon's global pool itself: the gateway keeps that pool and starts no
/// thread for it. Call it from outside rayon, once that pool stands and before the gateway's
/// first context; where rayon holds no pool yet, the job this runs is rayon's first use.
pub fn adopt() -> Result<(), String> {
    if *SETTLED.lock() {
        return Ok(());
    }
    let threads = runs_a_job()?;
    let mut settled = SETTLED.lock();
    if !*settled {
        info!(threads, "Rayon pool adopted");
        *settled = true;
    }
    Ok(())
}

/// Builds the global pool once: `RAYON_NUM_THREADS` if set, else runtime workers capped at CPUs.
/// No-op outside a runtime or once settled.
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

/// Must run outside rayon: inside a worker, `rayon::scope` probes that worker's pool.
fn runs_a_job() -> Result<usize, &'static str> {
    if rayon::current_thread_index().is_some() {
        return Err(
            "rayon's global pool cannot be verified from inside a rayon worker thread: call from \
             outside rayon",
        );
    }
    panic::catch_unwind(|| {
        rayon::scope(|_| ());
        rayon::current_num_threads()
    })
    .map_err(|_| {
        "rayon's global pool runs no job: rayon builds it once a process, and that build failed"
    })
}

/// Starts waiters before rayon sees the pool so spawn refusals stay retryable. Returns `false` if
/// settled earlier or an existing global pool was verified and kept.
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
        .spawn_handler(move |worker| {
            let handed = waiting.next().and_then(|hand| hand.send(worker).ok());
            handed.ok_or_else(|| io::ErrorKind::BrokenPipe.into())
        })
        .build_global();
    if let Err(error) = &taken {
        if error.source().is_some() {
            return Err(format!("rayon's pool handoff failed: {error}"));
        }
        // Release SETTLED before probing so a global worker waiting on it can run the job.
        drop(settled);
        runs_a_job().map_err(|failed| format!("{failed} ({error})"))?;
        let mut settled = SETTLED.lock();
        if !*settled {
            warn!(%error, "Rayon pool not built by the gateway: its size is not the gateway's");
            *settled = true;
        }
        return Ok(false);
    }
    *settled = true;
    Ok(true)
}

#[cfg(test)]
#[path = "../tests/unit/rayon_pool/tests.rs"]
mod tests;
