use std::{
    collections::{btree_map::Entry, BTreeMap, HashMap},
    num::NonZeroU16,
    str::FromStr,
    sync::{
        atomic::{AtomicU16, AtomicU32, Ordering},
        Arc, Weak,
    },
};

use parking_lot::Mutex;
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

/// Running-window capacity bound across paired decode workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeWindowBound {
    /// At least one paired decode reports no running window yet.
    Unbounded,
    /// Every paired decode reports a running window; this is the widest.
    Bounded(u16),
}

impl DecodeWindowBound {
    /// Widest reported running window, or `None` when any paired decode is unbounded.
    pub const fn bounded(self) -> Option<u16> {
        match self {
            Self::Unbounded => None,
            Self::Bounded(window) => Some(window),
        }
    }
}

/// Subscription handle for [`crate::identity::basic::Worker::subscribe_running_window`].
#[derive(Debug)]
pub struct RunningWindowObserver(pub(crate) Arc<DecodeWindowBucket>);

const UNBOUNDED_PACKED: u32 = u32::MAX;

#[derive(Debug, Default)]
struct WindowCounts {
    fixed_max: u16,
    unreported: usize,
    dynamic: BTreeMap<u16, usize>,
}

#[derive(Debug)]
pub(crate) struct DecodeWindowBucket {
    packed: AtomicU32,
    state: Mutex<WindowCounts>,
}

impl DecodeWindowBucket {
    pub(crate) fn new(fixed_max: Option<u16>) -> Arc<Self> {
        let packed = fixed_max.map_or(UNBOUNDED_PACKED, u32::from);
        Arc::new(Self {
            packed: AtomicU32::new(packed),
            state: Mutex::new(WindowCounts {
                fixed_max: fixed_max.unwrap_or(0),
                ..Default::default()
            }),
        })
    }

    pub(crate) fn record_move(&self, prev: Option<u16>, next: u16) {
        let mut state = self.state.lock();
        if let Some(prev) = prev {
            if prev == 0 {
                state.unreported = state.unreported.saturating_sub(1);
            } else if let Entry::Occupied(mut entry) = state.dynamic.entry(prev) {
                *entry.get_mut() -= 1;
                if *entry.get() == 0 {
                    entry.remove();
                }
            }
        }
        if next == 0 {
            state.unreported += 1;
        } else {
            *state.dynamic.entry(next).or_insert(0) += 1;
        }
        let packed = if state.unreported > 0 {
            UNBOUNDED_PACKED
        } else {
            let dyn_max = state.dynamic.last_key_value().map_or(0, |(&w, _)| w);
            u32::from(state.fixed_max.max(dyn_max))
        };
        self.packed.store(packed, Ordering::Release);
    }

    pub(crate) fn bound(&self) -> DecodeWindowBound {
        match self.packed.load(Ordering::Acquire) {
            UNBOUNDED_PACKED => DecodeWindowBound::Unbounded,
            window => DecodeWindowBound::Bounded(window as u16),
        }
    }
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
    // Lock order: `observers` before any `DecodeWindowBucket::state`.
    observers: Mutex<Vec<Weak<DecodeWindowBucket>>>,
}

impl ReportedWindow {
    fn new(window: u16) -> Self {
        Self {
            window: AtomicU16::new(window),
            moves: watch::Sender::new(window),
            observers: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn get(&self) -> Option<u16> {
        NonZeroU16::new(self.window.load(Ordering::Relaxed)).map(NonZeroU16::get)
    }

    pub(crate) fn attach(&self, bucket: &Arc<DecodeWindowBucket>) {
        let mut observers = self.observers.lock();
        bucket.record_move(None, self.window.load(Ordering::Relaxed));
        observers.retain(|weak| weak.strong_count() > 0);
        observers.push(Arc::downgrade(bucket));
    }

    /// Keep the window `load` states; a record that states none leaves the
    /// window kept before.
    pub(crate) fn record(&self, load: &WorkerLoadResponse) {
        let Some(window) = stated_window(load) else {
            return;
        };
        if self.window.load(Ordering::Acquire) == window {
            return;
        }
        let mut observers = self.observers.lock();
        let prev = self.window.swap(window, Ordering::AcqRel);
        if prev == window {
            return;
        }
        self.moves.send_replace(window);
        observers.retain(|weak| {
            let Some(bucket) = weak.upgrade() else {
                return false;
            };
            bucket.record_move(Some(prev), window);
            true
        });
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
    fn decode_window_bucket_tracks_unreported_counts_and_max_across_moves() {
        let a = ReportedWindow::default();
        let b = ReportedWindow::default();
        let bucket = DecodeWindowBucket::new(Some(4));
        a.attach(&bucket);
        b.attach(&bucket);
        assert_eq!(bucket.bound(), DecodeWindowBound::Unbounded);

        a.record(&record(&[8], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Unbounded);

        b.record(&record(&[8], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(8));

        a.record(&record(&[2], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(8));

        b.record(&record(&[6], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(6));

        b.record(&record(&[2], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(4));

        drop(bucket);
        a.record(&record(&[12], 1));
        assert!(a.observers.lock().is_empty());
    }
}
