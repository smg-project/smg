//! All instances of a plugin share one breaker under the rules in [`BreakerSpec`].
//! To avoid a shared write per call, keep the latency ring per thread or with the named
//! decider's instance for kinds that keep one. Preserve the ring across rebuilds.

use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use super::config::BreakerSpec;

/// The earliest and latest counted failures bound the window on the runtime clock.
/// When the count is zero, the next counted failure sets both timestamps.
#[derive(Debug, Default)]
struct Window {
    start_micros: u64,
    end_micros: u64,
    failures: u32,
}

#[derive(Debug)]
pub(crate) struct Breaker {
    spec: BreakerSpec,
    /// Lock rollover and counting together so starting a window cannot erase a racing count.
    /// Failures are rare compared with calls, which check only `open_until`.
    window: Mutex<Window>,
    /// Cool-down end in runtime microseconds, initially zero. Keep it after expiry to reject
    /// late reports stamped before it, even from calls already in flight at the opening.
    open_until: AtomicU64,
    opens: AtomicU64,
}

impl Breaker {
    pub(crate) fn new(spec: BreakerSpec) -> Self {
        Self {
            spec,
            window: Mutex::new(Window::default()),
            open_until: AtomicU64::new(0),
            opens: AtomicU64::new(0),
        }
    }

    pub(crate) fn is_open(&self, now_micros: u64) -> bool {
        now_micros < self.open_until.load(Ordering::Relaxed)
    }

    /// Returns true if this failure opened the breaker. Besides the `open_until` cutoff, ignore
    /// failures stamped more than one window length before the latest one counted in this window.
    pub(crate) fn failure(&self, now_micros: u64) -> bool {
        let mut window = self.window.lock();
        if now_micros < self.open_until.load(Ordering::Relaxed) {
            return false;
        }
        if window.failures == 0
            || (now_micros > window.end_micros
                && now_micros - window.start_micros > self.spec.window_micros)
        {
            window.start_micros = now_micros;
            window.end_micros = now_micros;
            window.failures = 0;
        } else if now_micros < window.start_micros {
            if window.end_micros - now_micros > self.spec.window_micros {
                return false;
            }
            window.start_micros = now_micros;
        } else {
            window.end_micros = window.end_micros.max(now_micros);
        }
        window.failures = window.failures.saturating_add(1);
        let opened = window.failures >= self.spec.failures;
        if opened {
            self.open(&mut window, now_micros);
        }
        opened
    }

    /// Open immediately and return true unless the report is stamped before `open_until`.
    pub(crate) fn slow(&self, now_micros: u64) -> bool {
        let mut window = self.window.lock();
        if now_micros < self.open_until.load(Ordering::Relaxed) {
            return false;
        }
        self.open(&mut window, now_micros);
        true
    }

    /// Hold the window lock until the cool-down is set and the count reset so a threshold
    /// crossing opens the breaker only once.
    fn open(&self, window: &mut Window, now_micros: u64) {
        self.open_until.store(
            now_micros.saturating_add(self.spec.cooldown_micros),
            Ordering::Relaxed,
        );
        window.failures = 0;
        self.opens.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn opens(&self) -> u64 {
        self.opens.load(Ordering::Relaxed)
    }

    pub(crate) fn cooldown_micros(&self) -> u64 {
        self.spec.cooldown_micros
    }
}

/// Take one sample per decision that charged this plugin and has a nonzero frame.
/// Measure its total charge in thousandths of [`Latency::frame`].
/// Check the last [`Latency::SAMPLES`] samples (or fewer while filling the ring)
/// against [`BreakerSpec`] every [`Latency::EVERY`] samples.
#[derive(Debug)]
pub(crate) struct Latency {
    ring: [u32; Self::SAMPLES],
    next: usize,
    filled: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Recorded {
    /// A zero frame leaves the ring unchanged.
    Nothing,
    Sample,
    /// The ring took the sample and cleared the slow window so it cannot trip twice.
    SlowWindow,
}

impl Latency {
    pub(crate) const SAMPLES: usize = 128;
    pub(crate) const EVERY: usize = 64;
    const FRAME: u32 = 1_000;

    pub(crate) const fn new() -> Self {
        Self {
            ring: [0; Self::SAMPLES],
            next: 0,
            filled: 0,
        }
    }

    /// Each kind must sum the full frames of all charged calls in microseconds, however they
    /// ended. Include any lazy `init` the decision paid for. A guest constructor and one stage
    /// call add two frames. Cap the sum only here, at the decision's initial budget.
    /// Using the remainder would penalize the plugin for other draws. Using the budget alone
    /// could hide slow calls limited by their frames, especially when an in-process request
    /// omits the budget and the stage sees the widest possible value.
    pub(crate) fn frame(seed_micros: u64, frames_micros: u64) -> u32 {
        u32::try_from(seed_micros.min(frames_micros)).unwrap_or(u32::MAX)
    }

    fn share(micros: u32, frame_micros: u32) -> Option<u32> {
        if frame_micros == 0 {
            return None;
        }
        let share = u64::from(micros) * u64::from(Self::FRAME) / u64::from(frame_micros);
        Some(u32::try_from(share).unwrap_or(u32::MAX))
    }

    fn marks(share: u32) -> u8 {
        u8::from(share > Self::FRAME / 2) + u8::from(share > Self::FRAME)
    }

    /// Only WebAssembly arms a thread. For unmeasured time, check whether the high charge
    /// exceeds a latency mark that the low charge for the same decision does not.
    /// With a zero frame neither charge is a sample and no mark separates them.
    #[cfg(feature = "wasm")]
    pub(crate) fn mark_between(micros: u32, other_micros: u32, frame_micros: u32) -> bool {
        Self::share(micros, frame_micros).map(Self::marks)
            != Self::share(other_micros, frame_micros).map(Self::marks)
    }

    /// Use the returned [`Recorded`] to tell whether the ring took a sample.
    pub(crate) fn record(&mut self, micros: u32, frame_micros: u32) -> Recorded {
        let Some(share) = Self::share(micros, frame_micros) else {
            return Recorded::Nothing;
        };
        self.ring[self.next] = share;
        self.next = (self.next + 1) % Self::SAMPLES;
        self.filled = (self.filled + 1).min(Self::SAMPLES);
        if !self.next.is_multiple_of(Self::EVERY) || self.filled < 2 {
            return Recorded::Sample;
        }
        let mut sorted = [0u32; Self::SAMPLES];
        sorted[..self.filled].copy_from_slice(&self.ring[..self.filled]);
        let window = &mut sorted[..self.filled];
        window.sort_unstable();
        // Use the nearest-rank median and ignore a single outlier in the tail.
        let p50 = window[(self.filled.div_ceil(2)).saturating_sub(1)];
        let p99 = window[self.filled - 2];
        let slow = Self::marks(p50) >= 1 || Self::marks(p99) == 2;
        if !slow {
            return Recorded::Sample;
        }
        self.next = 0;
        self.filled = 0;
        Recorded::SlowWindow
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/shared/breaker/tests.rs"]
mod tests;
