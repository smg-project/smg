use std::{
    collections::HashMap,
    num::NonZeroU16,
    str::FromStr,
    sync::atomic::{AtomicU16, Ordering},
};

use tokio::sync::watch;

use crate::worker::WorkerLoadResponse;

/// The order matches the servicer's load report, so the label and `GetLoads` agree.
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

/// What a load report states about a worker's running window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatedWindow {
    /// Every rank is present and current, and every rank states a positive window.
    Known(u32),
    /// Every rank is present and current, and no rank states a positive window.
    None,
    /// Ranks are missing or excluded, or positive and non-positive windows are mixed.
    Incomplete,
}

/// Incremental folder for [`stated_running_window`] so callers that already
/// walk a report's ranks do not make a second pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct WindowAccumulator {
    sum: u64,
    any_positive: bool,
    any_unknown: bool,
}

impl WindowAccumulator {
    /// Fold one non-excluded rank's `max_running_requests` field.
    #[inline]
    pub fn push(&mut self, max_running_requests: i32) {
        if let Some(window) = u64::try_from(max_running_requests).ok().filter(|&n| n > 0) {
            self.any_positive = true;
            self.sum = self.sum.saturating_add(window);
        } else {
            self.any_unknown = true;
        }
    }

    /// Finish classifying the window after folding every rank of a complete report.
    #[inline]
    pub fn finish(self) -> StatedWindow {
        match (self.any_positive, self.any_unknown) {
            (true, false) => StatedWindow::Known(u32::try_from(self.sum).unwrap_or(u32::MAX)),
            (false, true) => StatedWindow::None,
            _ => StatedWindow::Incomplete,
        }
    }
}

/// Classify the running window `load` states across its ranks.
pub fn stated_running_window(load: &WorkerLoadResponse) -> StatedWindow {
    if !load.lists_every_rank() {
        return StatedWindow::Incomplete;
    }
    let mut acc = WindowAccumulator::default();
    for rank in &load.loads {
        if rank.verdict_excluded {
            return StatedWindow::Incomplete;
        }
        acc.push(rank.max_running_requests);
    }
    acc.finish()
}

/// The sum of the ranks' windows, when `load` lists every rank and each rank
/// is current and states one: a zero or excluded rank means no sum is whole.
fn stated_window(load: &WorkerLoadResponse) -> Option<u16> {
    match stated_running_window(load) {
        StatedWindow::Known(window) => Some(saturated(u64::from(window))),
        StatedWindow::None | StatedWindow::Incomplete => None,
    }
}

impl Clone for ReportedWindow {
    fn clone(&self) -> Self {
        Self::new(self.window.load(Ordering::Relaxed))
    }
}

/// A window wider than a u16 saturates: it is the widest the gate and the capacity sum can use, not
/// no window at all.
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
        let mut excluded = record(&[4, 4], 2);
        excluded.loads[1].verdict_excluded = true;
        assert_eq!(stated_window(&excluded), None);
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

    #[test]
    fn a_verdict_excluded_rank_states_no_window() {
        let mut excluded = record(&[4, 4], 2);
        excluded.loads[0].verdict_excluded = true;
        assert_eq!(stated_window(&excluded), None);
        assert_eq!(stated_running_window(&excluded), StatedWindow::Incomplete);

        let mut excluded_zero = record(&[0, 0], 2);
        excluded_zero.loads[0].verdict_excluded = true;
        assert_eq!(
            stated_running_window(&excluded_zero),
            StatedWindow::Incomplete
        );
    }

    #[test]
    fn stated_running_window_distinguishes_known_none_and_incomplete() {
        for (windows, ranks, expected) in [
            (&[4, 4][..], 2, StatedWindow::Known(8)),
            (&[70_000], 1, StatedWindow::Known(70_000)),
            (&[0, 0], 2, StatedWindow::None),
            (&[0], 1, StatedWindow::None),
            (&[-1, 0], 2, StatedWindow::None),
            (&[4, 0], 2, StatedWindow::Incomplete),
            (&[4, -1], 2, StatedWindow::Incomplete),
            (&[4], 2, StatedWindow::Incomplete),
            (&[], 0, StatedWindow::Incomplete),
        ] {
            assert_eq!(
                stated_running_window(&record(windows, ranks)),
                expected,
                "{windows:?} of {ranks} ranks"
            );
        }
    }
}
