//! The scheduler's running window belongs to the runtime that owns the claims.

#[cfg(feature = "workflow")]
use std::time::Duration;
use std::{collections::HashMap, num::NonZeroU32, sync::atomic::Ordering};

#[cfg(feature = "workflow")]
use tokio::time::Instant;

use super::WorkerRuntime;

/// The two labels for the scheduler's limit, in load report order.
pub const WINDOW_LABELS: [&str; 2] = ["max_num_seqs", "max_running_requests"];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunningWindow {
    /// The scheduler has stated no limit. A request has room.
    Unreported,
    /// A later rank can still correct this count.
    Provisional(NonZeroU32),
    Reported(NonZeroU32),
}

impl RunningWindow {
    const PROVISIONAL: u64 = 1 << 32;

    /// A positive registration label takes precedence over the controller's count.
    pub fn from_registration(label: Option<u16>, reported: Option<u32>) -> Self {
        label
            .map(u32::from)
            .and_then(NonZeroU32::new)
            .or_else(|| reported.and_then(NonZeroU32::new))
            .map_or(Self::Unreported, Self::Reported)
    }

    pub fn count(self) -> Option<u32> {
        match self {
            Self::Unreported => None,
            Self::Provisional(n) | Self::Reported(n) => Some(n.get()),
        }
    }

    pub fn slots(self) -> Option<u16> {
        self.count().map(|n| u16::try_from(n).unwrap_or(u16::MAX))
    }

    fn encoded(self) -> u64 {
        match self {
            Self::Unreported => 0,
            Self::Provisional(n) => Self::PROVISIONAL | u64::from(n.get()),
            Self::Reported(n) => u64::from(n.get()),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WindowLabels {
    total: u64,
    width: u64,
}

impl WindowLabels {
    #[cfg(feature = "workflow")]
    pub(crate) const EMPTY: Self = Self { total: 0, width: 1 };

    /// A resolved width excludes replicas. Older engines set a flag and
    /// split across all ranks. A partial reply can omit both.
    #[cfg(feature = "workflow")]
    pub(crate) fn attention_width(self, labels: &HashMap<String, String>, size: usize) -> u64 {
        let width = labels.get("attn_dp_size");
        let enabled = labels.get("enable_dp_attention");
        if width.is_none() && enabled.is_none() {
            return self.width;
        }
        match width.and_then(|value| value.parse::<u64>().ok()) {
            Some(n) if n > 1 => n,
            _ if enabled.is_some_and(|value| value == "true") => {
                if size == 0 {
                    self.width
                } else {
                    size as u64
                }
            }
            _ => 1,
        }
    }

    pub(crate) fn rank_share(count: u64, width: u64) -> u64 {
        if count == 0 {
            return 0;
        }
        (count / width).max(1)
    }

    pub(crate) fn read(
        labels: &HashMap<String, String>,
        width: u64,
        worker: Option<&str>,
    ) -> Result<Self, &'static str> {
        let mut missing = Ok(Self { total: 0, width });
        for label in WINDOW_LABELS {
            let Some(value) = labels.get(label) else {
                continue;
            };
            match value.parse::<u64>() {
                Ok(0) => {}
                Ok(total) => return Ok(Self { total, width }),
                Err(_) => missing = Err(label),
            }
            if let Some(worker) = worker {
                tracing::warn!(
                    %worker,
                    %label,
                    value = %value.chars().take(32).collect::<String>(),
                    bytes = value.len(),
                    "skipped a running-window label with no count"
                );
            }
        }
        missing
    }

    pub(crate) fn for_worker(self, ranked: bool) -> RunningWindow {
        let count = if ranked {
            Self::rank_share(self.total, self.width)
        } else {
            self.total
        };
        NonZeroU32::new(u32::try_from(count).unwrap_or(u32::MAX))
            .map_or(RunningWindow::Unreported, RunningWindow::Reported)
    }

    #[cfg(feature = "workflow")]
    pub(crate) fn for_loads(self, previous: Self) -> Self {
        if self.total == 0 && self.width == previous.width {
            previous
        } else {
            self
        }
    }
}

#[cfg(feature = "workflow")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LoadCount {
    Rank { count: NonZeroU32, width: u64 },
    Minimum(NonZeroU32),
    Total(NonZeroU32),
}

#[cfg(feature = "workflow")]
impl LoadCount {
    // The Rust servicer repeats the handshake total on every rank.
    // SGLang's Python servicer reports each rank's own share.
    pub(crate) fn window(self, labels: Option<WindowLabels>, complete: bool) -> RunningWindow {
        let count = match self {
            Self::Rank { count, width } => {
                let value = u64::from(count.get());
                match labels {
                    Some(info) if value != info.total => count,
                    _ => {
                        let width = labels.map_or(width, |info| info.width);
                        let share = WindowLabels::rank_share(value, width);
                        NonZeroU32::new(share as u32).unwrap_or(NonZeroU32::MIN)
                    }
                }
            }
            Self::Minimum(count) => match labels {
                Some(info) if u64::from(count.get()) != info.total => count.saturating_mul(
                    NonZeroU32::new(u32::try_from(info.width).unwrap_or(u32::MAX))
                        .unwrap_or(NonZeroU32::MIN),
                ),
                _ => count,
            },
            Self::Total(count) => count,
        };
        if complete && labels.is_some() {
            RunningWindow::Reported(count)
        } else {
            RunningWindow::Provisional(count)
        }
    }
}

impl From<Option<u16>> for RunningWindow {
    fn from(slots: Option<u16>) -> Self {
        Self::from_registration(slots, None)
    }
}

impl WorkerRuntime {
    pub(crate) fn with_running_window(self, window: RunningWindow) -> Self {
        self.window.store(window.encoded(), Ordering::Relaxed);
        self
    }

    pub(crate) fn running_window(&self) -> RunningWindow {
        let value = self.window.load(Ordering::Acquire);
        match NonZeroU32::new(value as u32) {
            None => RunningWindow::Unreported,
            Some(n) if value & RunningWindow::PROVISIONAL != 0 => RunningWindow::Provisional(n),
            Some(n) => RunningWindow::Reported(n),
        }
    }

    fn set_window(&self, window: RunningWindow) {
        let value = window.encoded();
        if self.window.swap(value, Ordering::AcqRel) != value {
            self.wake_waiters(Some(window));
        }
    }

    /// A count that a later rank can still correct, as a multi-rank engine's
    /// first answer leaves it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn report_provisional_window_for_test(&self, count: NonZeroU32) {
        self.set_window(RunningWindow::Provisional(count));
    }

    pub(crate) fn replace_worker(&self, next: &Self) {
        let window = next.running_window();
        #[cfg(not(feature = "workflow"))]
        self.bump_revision();
        #[cfg(feature = "workflow")]
        {
            let fresh = !std::ptr::eq(self, next) && next.engine_window.lock().is_some();
            let mut reader = self.engine_window.lock();
            let revision = self.bump_revision();
            if fresh {
                *reader = Some(Read::new(revision));
            } else if let Some(read) = reader.as_mut() {
                // A patch can publish a partial count after a later load has
                // settled it. Keep the live observation across that patch.
                if read.observed && read.revision.wrapping_add(1) == revision {
                    read.revision = revision;
                    if read.probe != Probe::Unsupported {
                        read.probe = Probe::Idle;
                    }
                    return;
                }
                *read = Read::new(revision);
            }
        }
        self.set_window(window);
    }
}

#[cfg(feature = "workflow")]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RankCount {
    declared: usize,
    seen: usize,
}

#[cfg(feature = "workflow")]
impl RankCount {
    pub(crate) fn new(declared: usize, seen: usize) -> Self {
        Self { declared, seen }
    }

    pub(crate) fn include(&mut self, other: Self) {
        self.declared = self.declared.max(other.declared);
        self.seen = self.seen.max(other.seen);
    }

    pub(crate) fn confirmed(self) -> Option<usize> {
        (self.declared > 0 && self.declared >= self.seen).then_some(self.declared)
    }
}

#[cfg(feature = "workflow")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Probe {
    Idle,
    Reading,
    NewerLoad,
    Unsupported,
}

#[cfg(feature = "workflow")]
#[derive(Debug)]
pub(super) struct Read {
    revision: u64,
    probe: Probe,
    observed: bool,
    notice_pending: bool,
    ranks: RankCount,
    labels: Option<WindowLabels>,
    latest_load: Option<(LoadCount, Option<usize>)>,
    retry: Option<(Instant, Duration)>,
}

#[cfg(feature = "workflow")]
impl Read {
    fn new(revision: u64) -> Self {
        Self {
            revision,
            probe: Probe::Idle,
            observed: false,
            notice_pending: false,
            ranks: RankCount::default(),
            labels: None,
            latest_load: None,
            retry: None,
        }
    }

    fn complete(&self, window: RunningWindow) -> bool {
        self.observed
            && self.probe != Probe::NewerLoad
            && matches!(window, RunningWindow::Reported(_))
    }
}

#[cfg(feature = "workflow")]
impl WorkerRuntime {
    pub fn request_engine_window(&self) {
        let mut reader = self.engine_window.lock();
        *reader = Some(Read::new(self.revision()));
    }

    pub fn reads_engine_window(&self) -> bool {
        self.engine_window.lock().is_some()
    }

    /// A follower uses the published number, even if a local read finished later.
    pub fn follow_window(&self, window: RunningWindow) {
        let mut reader = self.engine_window.lock();
        if reader.take().is_some() {
            self.set_window(window);
        }
    }

    pub(crate) fn invalidate_engine_window(&self, revision: u64) {
        let mut reader = self.engine_window.lock();
        if self.revision() == revision && reader.is_some() {
            *reader = Some(Read::new(revision));
        }
    }

    /// The manager runs at most one probe per worker. Loads can arrive
    /// while that probe waits for server info.
    pub(crate) fn begin_window_read(&self, revision: u64) -> Option<WindowLabels> {
        let mut reader = self.engine_window.lock();
        let read = reader.as_mut()?;
        if self.revision() != revision {
            return None;
        }
        if read.revision != revision {
            *read = Read::new(revision);
        }
        if read.probe == Probe::Unsupported
            || read.complete(self.running_window())
            || read.retry.is_some_and(|(at, _)| Instant::now() < at)
        {
            return None;
        }
        read.probe = Probe::Reading;
        Some(read.labels.unwrap_or(WindowLabels::EMPTY))
    }

    pub(crate) fn awaiting_window(&self) -> bool {
        self.engine_window.lock().as_ref().is_some_and(|read| {
            read.probe != Probe::Unsupported && !read.complete(self.running_window())
        })
    }

    /// A read whose load fallback failed still learns the engine's rank width.
    pub(crate) fn record_window_shape(
        &self,
        revision: u64,
        ranks: RankCount,
        labels: WindowLabels,
    ) {
        let mut reader = self.engine_window.lock();
        let Some(read) = reader.as_mut() else {
            return;
        };
        if self.revision() == revision && read.revision == revision {
            read.ranks.include(ranks);
            read.labels = Some(labels);
            self.restate_latest_load(read);
        }
    }

    /// The latest load, in the units the read knows now.
    fn restate_latest_load(&self, read: &Read) -> bool {
        let Some((count, covered)) = read.latest_load else {
            return false;
        };
        let complete = covered.is_some() && covered == read.ranks.confirmed();
        self.set_window(count.window(read.labels, complete));
        true
    }

    pub(crate) fn retry_engine_window(&self, revision: u64) -> bool {
        let mut reader = self.engine_window.lock();
        let Some(read) = reader.as_mut() else {
            return false;
        };
        // A failed read can settle the window from an earlier load
        // (`record_window_shape`). It still ends the probe and warns:
        // a probe left `Reading` would hold back later load reports.
        if self.revision() != revision {
            return false;
        }
        read.probe = Probe::Idle;
        let delay = read.retry.map_or(Duration::ZERO, |(_, last)| {
            (last * 2).clamp(Duration::from_secs(1), Duration::from_secs(60))
        });
        read.retry = Some((Instant::now() + delay, delay));
        delay.is_zero()
    }

    /// Only an unsupported endpoint answers `None`. An engine that responds
    /// without a count can still report one later. Warn on the first omission.
    pub(crate) fn record_engine_window(
        &self,
        revision: u64,
        answer: Option<RunningWindow>,
        load: Option<(LoadCount, Option<usize>)>,
        ranks: RankCount,
        labels: WindowLabels,
    ) -> bool {
        let mut reader = self.engine_window.lock();
        let Some(read) = reader.as_mut() else {
            return false;
        };
        let current = self.running_window();
        if self.revision() != revision || (read.revision == revision && read.complete(current)) {
            return false;
        }
        let first = !read.observed;
        read.revision = revision;
        read.observed = true;
        let newer_load = read.probe == Probe::NewerLoad;
        read.probe = if answer.is_some() {
            Probe::Idle
        } else {
            Probe::Unsupported
        };
        read.ranks.include(ranks);
        read.labels = Some(labels);
        read.retry = None;
        let window = answer.unwrap_or(RunningWindow::Unreported);
        // A probe can supply the units of an earlier load. Only its own load
        // or final count supersedes that load, and never one received during the probe.
        if !newer_load && load.is_some() {
            read.latest_load = load;
        } else if !newer_load && matches!(window, RunningWindow::Reported(_)) {
            read.latest_load = None;
        }
        if self.restate_latest_load(read) {
            return false;
        }
        let partial = ranks.declared.max(1) < read.ranks.declared.max(read.ranks.seen);
        match (window, current) {
            (RunningWindow::Unreported, RunningWindow::Reported(n)) => {
                self.set_window(RunningWindow::Provisional(n));
            }
            (RunningWindow::Unreported, _) => {}
            (RunningWindow::Reported(n), _) if partial => {
                self.set_window(RunningWindow::Provisional(n));
            }
            (window, _) => self.set_window(window),
        }
        first && self.running_window() == RunningWindow::Unreported
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn report_window_for_test(&self, count: NonZeroU32) {
        self.request_engine_window();
        self.record_engine_window(
            self.revision(),
            Some(RunningWindow::Reported(count)),
            None,
            RankCount::new(1, 0),
            WindowLabels::EMPTY,
        );
    }

    #[cfg(test)]
    pub(crate) fn window_settled(&self) -> bool {
        let reader = self.engine_window.lock();
        reader
            .as_ref()
            .is_some_and(|read| read.complete(self.running_window()))
    }

    /// Loads follow the engine even after its window settles: a restart at
    /// the same address can state another one.
    pub(crate) fn load_window_revision(&self) -> Option<u64> {
        Some(self.engine_window.lock().as_ref()?.revision)
    }

    pub(crate) fn observe_load_window(
        &self,
        revision: u64,
        ranks: RankCount,
        sample: impl FnOnce(Option<usize>) -> Option<(LoadCount, bool)>,
    ) -> bool {
        let mut reader = self.engine_window.lock();
        let Some(read) = reader.as_mut() else {
            return false;
        };
        let current = self.running_window();
        if self.revision() != revision || read.revision != revision {
            return false;
        }
        let settled = read.complete(current);
        read.ranks.include(ranks);
        let ranks = read.ranks.confirmed();
        let Some((count, complete)) = sample(ranks) else {
            return false;
        };
        // Only a complete report replaces a settled window.
        if settled && !complete {
            return false;
        }
        let window = count.window(read.labels, complete);
        read.observed = true;
        self.set_window(window);
        read.latest_load = Some((count, ranks.filter(|_| complete)));
        if matches!(read.probe, Probe::Reading | Probe::NewerLoad) {
            read.probe = Probe::NewerLoad;
            return false;
        }
        if read.notice_pending || current.count() == window.count() {
            return false;
        }
        read.notice_pending = true;
        true
    }

    pub(crate) fn window_signal_taken(&self) {
        if let Some(read) = self.engine_window.lock().as_mut() {
            read.notice_pending = false;
        }
    }

    pub fn engine_window(&self, revision: u64) -> Option<RunningWindow> {
        let reader = self.engine_window.lock();
        let read = reader.as_ref()?;
        (read.observed && read.revision == revision && self.revision() == revision)
            .then(|| self.running_window())
    }
}
