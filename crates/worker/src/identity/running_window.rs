//! A worker's running window, the most requests it runs at once, as its
//! labels name it and as its load records state it.

use std::{
    collections::HashMap,
    num::NonZeroU16,
    str::FromStr,
    sync::atomic::{AtomicU16, Ordering},
};

use tokio::sync::watch;

use crate::worker::WorkerLoadResponse;

/// The labels that name a worker's running window, the two spellings engines
/// use for one count, in the order [`running_window`] prefers them: the order
/// the servicer's load report reads them in, so the label and `GetLoads` agree.
pub const WINDOW_LABELS: [&str; 2] = ["max_num_seqs", "max_running_requests"];

/// The running window `labels` name: the first label of [`WINDOW_LABELS`]
/// that holds a count above zero. Whoever builds a worker's metadata reads
/// it here once, into `WorkerMetadata::running_window`.
pub fn running_window(labels: &HashMap<String, String>, worker: &str) -> Option<u16> {
    first_count(labels, &WINDOW_LABELS, Some(worker)).map(saturated)
}

/// The first count above zero among `family`'s labels; with a `worker` to name, warns of each skip.
pub(crate) fn first_count<N: FromStr + PartialOrd + From<u8>>(
    labels: &HashMap<String, String>,
    family: &[&str],
    worker: Option<&str>,
) -> Option<N> {
    family.iter().find_map(|label| {
        let value = labels.get(*label)?;
        let window = value.parse::<N>().ok().filter(|n| *n > N::from(0));
        if let (None, Some(worker)) = (&window, worker) {
            tracing::warn!(
                %worker,
                %label,
                value = %value.chars().take(32).collect::<String>(),
                bytes = value.len(),
                "skipped a window label with no count"
            );
        }
        window
    })
}

/// The running window a worker's newest complete load record states. Each
/// worker holds its own: a replacement at the same URL starts with none.
///
/// A record moves the window with no registry event, so each move is also
/// sent on a watch for whoever derived a value from the window before it.
/// Requests read the atomic, which takes no lock.
#[derive(Debug)]
pub(crate) struct ReportedWindow {
    window: AtomicU16,
    moves: watch::Sender<u16>,
}

impl ReportedWindow {
    fn new(window: u16) -> Self {
        Self {
            window: AtomicU16::new(window),
            moves: watch::Sender::new(window),
        }
    }

    pub(crate) fn get(&self) -> Option<u16> {
        NonZeroU16::new(self.window.load(Ordering::Relaxed)).map(NonZeroU16::get)
    }

    /// Keep the window `load` states; a record that states none leaves the
    /// window kept before.
    pub(crate) fn record(&self, load: &WorkerLoadResponse) {
        if let Some(window) = stated_window(load) {
            if self.window.swap(window, Ordering::Relaxed) != window {
                self.moves.send_replace(window);
            }
        }
    }

    /// A receiver told of each later move, with the window it moved to.
    pub(crate) fn moves(&self) -> watch::Receiver<u16> {
        self.moves.subscribe()
    }
}

impl Default for ReportedWindow {
    fn default() -> Self {
        Self::new(0)
    }
}

/// The sum of the ranks' windows, when `load` lists every rank and each rank
/// states one: a zero is a rank whose window is unknown, so no sum is whole.
fn stated_window(load: &WorkerLoadResponse) -> Option<u16> {
    if !load.lists_every_rank() {
        return None;
    }
    let mut window = 0;
    for rank in &load.loads {
        window += u64::try_from(rank.max_running_requests)
            .ok()
            .filter(|&n| n > 0)?;
    }
    Some(saturated(window))
}

impl Clone for ReportedWindow {
    fn clone(&self) -> Self {
        Self::new(self.window.load(Ordering::Relaxed))
    }
}

/// A window wider than the count (an explicit flag above 65535 on a large
/// engine) saturates: a window that wide is the widest the gate and the
/// capacity sum can use, not no window at all.
fn saturated(window: u64) -> u16 {
    u16::try_from(window).unwrap_or(u16::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::SchedulerLoadSnapshot;

    fn record(windows: &[i32], ranks: i32) -> WorkerLoadResponse {
        WorkerLoadResponse {
            dp_rank_count: ranks,
            loads: windows
                .iter()
                .map(|&max_running_requests| SchedulerLoadSnapshot {
                    max_running_requests,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn a_record_states_a_window_only_when_every_rank_states_one() {
        for (windows, ranks, stated) in [
            (&[4, 4][..], 2, Some(8)),
            (&[4], 1, Some(4)),
            (&[], 0, None),
            (&[4], 2, None),
            (&[4, 0], 2, None),
            (&[0, 0], 2, None),
            (&[4, -1], 2, None),
            (&[70_000], 1, Some(u16::MAX)),
        ] {
            assert_eq!(
                stated_window(&record(windows, ranks)),
                stated,
                "{windows:?} of {ranks} ranks"
            );
        }
    }

    #[test]
    fn only_a_record_that_moves_the_window_tells_its_receivers() {
        let window = ReportedWindow::default();
        let mut moves = window.moves();
        for (windows, moved) in [
            (&[4, 4][..], Some(8)),
            (&[4, 4][..], None),
            (&[4, 0][..], None),
            (&[2, 2][..], Some(4)),
        ] {
            window.record(&record(windows, 2));
            let told = moves.has_changed().expect("the window is alive");
            assert_eq!(
                told.then(|| *moves.borrow_and_update()),
                moved,
                "{windows:?}"
            );
        }
    }

    #[test]
    fn a_record_that_states_no_window_keeps_the_window_kept_before() {
        let window = ReportedWindow::default();
        window.record(&record(&[4, 4], 2));
        window.record(&record(&[4, 0], 2));
        assert_eq!(window.get(), Some(8));
    }
}
