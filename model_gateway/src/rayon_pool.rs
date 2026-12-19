//! Rayon's global pool, built by the gateway ahead of its first use.

use std::{env, io, num::NonZeroUsize, sync::mpsc, thread};

use parking_lot::Mutex;
use rayon::{ThreadBuilder, ThreadPoolBuilder};
use tokio::runtime::Handle;
use tracing::info;

static BUILT: Mutex<bool> = Mutex::new(false);

type Wait = Box<dyn FnOnce() + Send>;

/// Builds the pool once a process: as many threads as `RAYON_NUM_THREADS` states, else one for each
/// worker of the runtime entered here and no more than one a CPU, which is rayon's own count.
/// Outside a runtime, and where rayon holds a pool, it builds none.
pub(crate) fn build() -> Result<(), String> {
    let Ok(runtime) = Handle::try_current() else {
        return Ok(());
    };
    let mut built = BUILT.lock();
    if *built {
        return Ok(());
    }
    let stated = env::var("RAYON_NUM_THREADS").ok();
    let cpus = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let threads = threads_of(stated.as_deref(), runtime.metrics().num_workers(), cpus);
    let named = |index: usize, wait: Wait| {
        let builder = thread::Builder::new().name(format!("smg-rayon-{index}"));
        builder.spawn(wait).map(drop)
    };
    let ours = build_on(threads, named).map_err(|(started, refused)| {
        format!(
            "the host refused thread {} of the {threads} that rayon's pool takes: {refused}; set a \
             lower --runtime-worker-threads or RAYON_NUM_THREADS, or raise the host's thread limit",
            started + 1
        )
    })?;
    *built = true;
    if ours {
        info!(threads = rayon::current_num_threads(), "Rayon pool sized");
    }
    Ok(())
}

fn threads_of(stated: Option<&str>, workers: usize, cpus: usize) -> NonZeroUsize {
    let ours = NonZeroUsize::new(workers.min(cpus)).unwrap_or(NonZeroUsize::MIN);
    let stated = stated.and_then(|stated| stated.parse().ok());
    stated.unwrap_or(ours)
}

/// Starts every thread before rayon hears of the pool: rayon keeps a thread's refusal for the life
/// of the process, and one that `start` refuses fails this call alone. `false`: rayon held a pool.
fn build_on(
    threads: NonZeroUsize,
    mut start: impl FnMut(usize, Wait) -> io::Result<()>,
) -> Result<bool, (usize, io::Error)> {
    let mut waiting = Vec::new();
    for index in 0..threads.get() {
        let (hand, handed) = mpsc::sync_channel::<ThreadBuilder>(1);
        let wait = move || {
            if let Ok(worker) = handed.recv() {
                worker.run();
            }
        };
        start(index, Box::new(wait)).map_err(|refused| (index, refused))?;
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
    Ok(taken.is_ok())
}

#[cfg(test)]
#[path = "../tests/unit/rayon_pool/tests.rs"]
mod tests;
