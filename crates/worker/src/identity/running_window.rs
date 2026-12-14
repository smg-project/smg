//! A worker's running window, the most requests it runs at once, as its
//! labels name it and as its load records state it.

use std::{
    collections::HashMap,
    num::NonZeroU16,
    sync::atomic::{AtomicU16, Ordering},
};

use crate::worker::WorkerLoadResponse;

/// The labels that name a worker's running window, the two spellings engines
/// use for one count, in the order [`running_window`] prefers them: the order
/// the servicer's load report reads them in, so the label and `GetLoads` agree.
pub const WINDOW_LABELS: [&str; 2] = ["max_num_seqs", "max_running_requests"];

/// The running window `labels` name: the first label of [`WINDOW_LABELS`]
/// that holds a count above zero. Whoever builds a worker's metadata reads
/// it here once, into `WorkerMetadata::running_window`.
pub fn running_window(labels: &HashMap<String, String>, worker: &str) -> Option<u16> {
    let window = WINDOW_LABELS.iter().find_map(|label| {
        let value = labels.get(*label)?;
        let window = value.parse::<u64>().ok().filter(|n| *n > 0);
        if window.is_none() {
            tracing::warn!(
                %worker,
                %label,
                value = %value.chars().take(32).collect::<String>(),
                bytes = value.len(),
                "skipped a running-window label with no count"
            );
        }
        window
    })?;
    Some(saturated(window))
}

/// The running window a worker's newest complete load record states. Each
/// worker holds its own: a replacement at the same URL starts with none.
#[derive(Debug, Default)]
pub(crate) struct ReportedWindow(AtomicU16);

impl ReportedWindow {
    pub(crate) fn get(&self) -> Option<u16> {
        NonZeroU16::new(self.0.load(Ordering::Relaxed)).map(NonZeroU16::get)
    }

    /// Keep the sum of the ranks' windows `load` states, when it lists every
    /// rank and the sum is above zero.
    pub(crate) fn record(&self, load: &WorkerLoadResponse) {
        if !load.lists_every_rank() {
            return;
        }
        let window: i64 = load
            .loads
            .iter()
            .map(|rank| i64::from(rank.max_running_requests))
            .sum();
        if let Ok(window @ 1..) = u64::try_from(window) {
            self.0.store(saturated(window), Ordering::Relaxed);
        }
    }
}

impl Clone for ReportedWindow {
    fn clone(&self) -> Self {
        Self(AtomicU16::new(self.0.load(Ordering::Relaxed)))
    }
}

/// A window wider than the count (an explicit flag above 65535 on a large
/// engine) saturates: a window that wide is the widest the gate and the
/// capacity sum can use, not no window at all.
fn saturated(window: u64) -> u16 {
    u16::try_from(window).unwrap_or(u16::MAX)
}
