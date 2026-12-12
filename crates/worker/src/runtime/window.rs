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

#[derive(Clone, Copy, Debug)]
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
            _ if enabled.is_some_and(|value| value == "true") => size.max(1) as u64,
            _ => 1,
        }
    }

    pub(crate) fn rank_share(count: u64, width: u64) -> u64 {
        if count == 0 {
            return 0;
        }
        (count / width).max(1)
    }

    pub(crate) fn read(labels: &HashMap<String, String>, width: u64) -> Result<Self, &'static str> {
        let mut missing = Ok(Self { total: 0, width });
        for key in WINDOW_LABELS {
            let Some(value) = labels.get(key) else {
                continue;
            };
            match value.parse::<u64>() {
                Ok(0) => {}
                Ok(total) => return Ok(Self { total, width }),
                Err(_) => missing = Err(key),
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

    #[cfg(feature = "workflow")]
    pub(crate) fn rank_limit(count: NonZeroU32, width: u64) -> NonZeroU32 {
        let share = Self::rank_share(u64::from(count.get()), width);
        NonZeroU32::new(share as u32).unwrap_or(NonZeroU32::MIN)
    }

    // The Rust servicer repeats the handshake total on every rank.
    // The Python servicer reports each rank's own share.
    #[cfg(feature = "workflow")]
    pub(crate) fn load_count(self, count: NonZeroU32, ranked: bool) -> NonZeroU32 {
        let value = u64::from(count.get());
        match (value == self.total, ranked) {
            (true, true) => Self::rank_limit(count, self.width),
            (false, false) => count.saturating_mul(
                NonZeroU32::new(u32::try_from(self.width).unwrap_or(u32::MAX))
                    .unwrap_or(NonZeroU32::MIN),
            ),
            _ => count,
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
            self.wake_claimable();
        }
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
                    return;
                }
                *read = Read::new(revision);
            }
        }
        self.set_window(window);
    }
}

#[cfg(feature = "workflow")]
#[derive(Debug)]
pub(super) struct Read {
    revision: u64,
    observed: bool,
    notice_pending: bool,
    ranks: usize,
    labels: Option<WindowLabels>,
    unsupported: bool,
    retry: Option<(Instant, Duration)>,
}

#[cfg(feature = "workflow")]
impl Read {
    fn new(revision: u64) -> Self {
        Self {
            revision,
            observed: false,
            notice_pending: false,
            ranks: 0,
            labels: None,
            unsupported: false,
            retry: None,
        }
    }

    fn complete(&self, window: RunningWindow) -> bool {
        self.observed && matches!(window, RunningWindow::Reported(_))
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

    /// A missing count must not erase the units of the last engine report.
    pub(crate) fn window_read_due(&self, revision: u64) -> Option<WindowLabels> {
        let reader = self.engine_window.lock();
        let read = reader.as_ref()?;
        if self.revision() != revision {
            return None;
        }
        if read.revision != revision {
            return Some(WindowLabels::EMPTY);
        }
        if read.unsupported
            || read.complete(self.running_window())
            || read.retry.is_some_and(|(at, _)| Instant::now() < at)
        {
            return None;
        }
        Some(read.labels.unwrap_or(WindowLabels::EMPTY))
    }

    pub(crate) fn awaiting_window(&self) -> bool {
        self.engine_window
            .lock()
            .as_ref()
            .is_some_and(|read| !read.unsupported && !read.complete(self.running_window()))
    }

    pub(crate) fn retry_engine_window(&self, revision: u64) -> bool {
        let mut reader = self.engine_window.lock();
        let Some(read) = reader.as_mut() else {
            return false;
        };
        if self.revision() != revision || read.complete(self.running_window()) {
            return false;
        }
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
        ranks: usize,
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
        read.unsupported = answer.is_none();
        read.ranks = read.ranks.max(ranks);
        read.labels = Some(labels);
        read.retry = None;
        match (answer.unwrap_or(RunningWindow::Unreported), current) {
            (RunningWindow::Unreported, RunningWindow::Reported(n)) => {
                self.set_window(RunningWindow::Provisional(n));
            }
            (RunningWindow::Unreported, _) => {}
            (RunningWindow::Reported(n), _) if ranks < read.ranks => {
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
            1,
            WindowLabels::EMPTY,
        );
    }

    pub(crate) fn awaiting_load_window(&self) -> Option<u64> {
        let reader = self.engine_window.lock();
        let read = reader.as_ref()?;
        (!read.complete(self.running_window())).then_some(read.revision)
    }

    pub(crate) fn observe_load_window(
        &self,
        revision: u64,
        ranks: usize,
        sample: impl FnOnce(usize, Option<WindowLabels>) -> Option<RunningWindow>,
    ) -> bool {
        let mut reader = self.engine_window.lock();
        let Some(read) = reader.as_mut() else {
            return false;
        };
        let current = self.running_window();
        if self.revision() != revision || read.revision != revision || read.complete(current) {
            return false;
        }
        // A push lists only the ranks heard from so far. A poll may
        // already have named a larger set, even before the handshake.
        read.ranks = read.ranks.max(ranks);
        let Some(window) = sample(read.ranks, read.labels) else {
            return false;
        };
        read.observed = true;
        self.set_window(window);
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
