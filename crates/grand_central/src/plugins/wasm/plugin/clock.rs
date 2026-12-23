use wasmtime::{Trap, UpdateDeadline};

use super::super::bindings::Watch;
use crate::plugins::shared::breaker::{Latency, Recorded};

pub(super) const EPOCH_TICK_MICROS: u64 = 1_000;

fn whole_ticks(bound_micros: u64) -> u64 {
    bound_micros.div_ceil(EPOCH_TICK_MICROS)
}

/// Round up and allow for the tick in flight so the wall deadline cannot fire early.
pub(super) fn deadline_ticks(frame_micros: u32) -> u64 {
    whole_ticks(u64::from(frame_micros)) + 1
}

/// A watched call without a start reading needs the next tick as its CPU baseline; otherwise the
/// wall deadline governs the first check.
pub(super) fn first_deadline(watched: bool, start_read: bool, bound_micros: u32) -> u64 {
    if watched && !start_read {
        1
    } else {
        deadline_ticks(bound_micros)
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(super) fn thread_cpu_micros() -> Option<u64> {
    let now = rustix::time::clock_gettime(rustix::time::ClockId::ThreadCPUTime);
    let secs = u64::try_from(now.tv_sec).ok()?;
    let nanos = u64::try_from(now.tv_nsec).ok()?;
    Some(secs.saturating_mul(1_000_000).saturating_add(nanos / 1_000))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn thread_cpu_micros() -> Option<u64> {
    None
}

pub(super) fn tick(watch: &mut Watch) -> wasmtime::Result<UpdateDeadline> {
    let (true, Some(cpu)) = (watch.watched, thread_cpu_micros()) else {
        return Err(Trap::Interrupt.into());
    };
    let since = match watch.start {
        Some(start) => start,
        None => *watch.first_tick.get_or_insert(cpu),
    };
    if cpu.saturating_sub(since) >= watch.bound_micros {
        return Err(Trap::Interrupt.into());
    }
    Ok(UpdateDeadline::Continue(1))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum End {
    Answered,
    Failed,
    OnTheClock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    Own,
    Held,
    Unread,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct OwnTime {
    pub(super) sample: u64,
    pub(super) spend: u64,
}

impl OwnTime {
    pub(super) fn read(fuel_micros: u64, had: u64, charged: u64) -> Self {
        let read = fuel_micros.max(had).min(charged);
        Self {
            sample: read,
            spend: read,
        }
    }

    pub(super) fn unread(watched: bool, fuel_micros: u64, charged: u64) -> Self {
        Self {
            sample: charged,
            spend: if watched { fuel_micros } else { charged },
        }
    }

    pub(super) fn plus(self, more: Self) -> Self {
        Self {
            sample: self.sample.saturating_add(more.sample),
            spend: self.spend.saturating_add(more.spend),
        }
    }
}

#[derive(Debug)]
pub(super) struct ThreadRing {
    ring: Latency,
    armed: usize,
}

impl ThreadRing {
    pub(super) const fn new() -> Self {
        Self {
            ring: Latency::new(),
            armed: 0,
        }
    }

    pub(super) fn arm(&mut self) {
        self.armed = Latency::SAMPLES;
    }

    pub(super) fn armed(&self) -> bool {
        self.armed != 0
    }

    pub(super) fn uncovered(micros: u32, low_micros: u32, frame_micros: u32) -> bool {
        Latency::mark_between(micros, low_micros, frame_micros)
    }

    /// Returns the unread flag and the result of `record`; set `ended` only for a clock interrupt
    /// at the plugin's own bound in this decision.
    pub(super) fn take(
        &mut self,
        micros: u32,
        low_micros: u32,
        frame_micros: u32,
        ended: bool,
    ) -> (bool, bool) {
        let parted = !self.armed() && Self::uncovered(micros, low_micros, frame_micros);
        if parted {
            self.arm();
        }
        (parted && !ended, self.record(micros, frame_micros))
    }

    /// Returns true if the sample completed a slow window.
    pub(super) fn record(&mut self, micros: u32, frame_micros: u32) -> bool {
        let recorded = self.ring.record(micros, frame_micros);
        if recorded != Recorded::Nothing {
            self.armed = self.armed.saturating_sub(1);
        }
        recorded == Recorded::SlowWindow
    }
}

/// Late means at or past the bound rounded up to whole ticks; adding the tick in flight could hide
/// a host delay, the raw bound could flag a sub-tick frame. `cpu` must read the same thread clock
/// as `watch.start`: only that pair can show a host delay.
#[inline]
pub(super) fn judge(
    watch: &Watch,
    elapsed_micros: u64,
    fuel_micros: u64,
    end: End,
    cpu: impl FnOnce() -> Option<u64>,
) -> (OwnTime, Verdict) {
    let charged = fuel_micros.max(elapsed_micros);
    let late = watch.watched
        && elapsed_micros >= whole_ticks(watch.bound_micros).saturating_mul(EPOCH_TICK_MICROS);
    // For an on-time call covered by fuel, a second reading cannot change either sum.
    let Some(had) = watch
        .start
        .filter(|_| watch.watched && (late || fuel_micros < elapsed_micros))
        .and_then(|start| Some(cpu()?.saturating_sub(start)))
    else {
        let verdict = if late && end != End::OnTheClock {
            Verdict::Unread
        } else {
            Verdict::Own
        };
        return (
            OwnTime::unread(watch.watched, fuel_micros, charged),
            verdict,
        );
    };
    let verdict = if late && had < watch.bound_micros && end == End::Answered {
        Verdict::Held
    } else {
        Verdict::Own
    };
    (OwnTime::read(fuel_micros, had, charged), verdict)
}
