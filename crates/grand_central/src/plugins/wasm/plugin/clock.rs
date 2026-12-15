//! Epoch deadlines for guest calls and when [`judge`] can attribute delays to the host.

use wasmtime::{Trap, UpdateDeadline};

use super::super::bindings::Watch;
use crate::plugins::shared::breaker::{Latency, Recorded};

/// Most operators cost one fuel unit. Bulk memory copies, fills and initializations also cost
/// fuel per byte. Ticks catch work that fuel underprices and CPU time spent in host calls.
pub(super) const EPOCH_TICK_MICROS: u64 = 1_000;

fn whole_ticks(bound_micros: u64) -> u64 {
    bound_micros.div_ceil(EPOCH_TICK_MICROS)
}

/// Round up and allow for the tick in flight so the wall deadline cannot fire early.
pub(super) fn deadline_ticks(frame_micros: u32) -> u64 {
    whole_ticks(u64::from(frame_micros)) + 1
}

/// A watched call without a start reading needs the next tick as its CPU baseline.
/// Otherwise use the wall deadline for the first check so arming a thread cannot
/// cut short a call the wall clock would let run.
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

/// Runs on the call's thread at the guest's next epoch check. Interrupt an unwatched
/// call or one without a CPU reading at this check. Otherwise interrupt at the first
/// tick that finds the CPU bound reached, regardless of wall time. A first tick alone
/// cannot establish a host delay (see [`judge`]).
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
    /// It answered or declined.
    Answered,
    /// A failure other than a clock interrupt, including traps and fuel exhaustion.
    Failed,
    OnTheClock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// Unwatched, on time, interrupted by the clock, or measured and either failed or reached
    /// the CPU bound. A host delay can excuse lateness alone.
    Own,
    /// Entry and exit readings put a late answer or decline below its CPU bound. The host held it.
    Held,
    /// Late with neither a full CPU reading nor a clock interrupt, even on failure.
    /// The host may have delayed the call, or fuel may have underpriced its work.
    Unread,
}

/// A call draws the larger of fuel time and elapsed time in µs from its budget. With entry
/// and exit readings, both estimates use the larger of fuel and CPU time, capped at that charge.
/// Without a thread clock, both use the charge because no later call can supply a reading.
/// A cold slot's `init` contributes both estimates to the decision's latency sample and
/// neither to the plugin's own spend when judging a later run-out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct OwnTime {
    /// Without a full reading, sample the charge to catch work that fuel underprices.
    /// The latency ring needs more than one slow sample.
    pub(super) sample: u64,
    /// A single later run-out can count as a failure. With a thread clock but no full
    /// reading, use fuel alone so a host delay cannot inflate the plugin's own spend.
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

/// Arming the ring enables CPU readings on this thread for the plugin's calls and
/// any cold `init` charged to a decision.
/// If those readings succeed, at most one sample per window is slow from unread time alone.
/// Arm on [`Verdict::Unread`] or when a call runs out under the decision's remainder
/// and only the high estimate of the plugin's earlier spend makes it responsible.
/// [`Self::take`] also checks samples even if no call was late.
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

    /// Stay armed for [`Latency::SAMPLES`] samples including the current decision's if
    /// recorded. The next sample can then overwrite the first.
    pub(super) fn arm(&mut self) {
        self.armed = Latency::SAMPLES;
    }

    pub(super) fn armed(&self) -> bool {
        self.armed != 0
    }

    /// Pass one decision's high (`micros`) and low (`low_micros`) estimates under the same frame.
    /// The sample is uncovered if only the high estimate passes a given mark
    /// ([`Latency::mark_between`]). A zero frame gives no sample.
    pub(super) fn uncovered(micros: u32, low_micros: u32, frame_micros: u32) -> bool {
        Latency::mark_between(micros, low_micros, frame_micros)
    }

    /// Returns the unread flag and the result of [`Self::record`]. Only an unarmed ring counts
    /// an [uncovered](Self::uncovered) sample as unread. It arms even when `ended` suppresses
    /// that count. Set `ended` only for a clock interrupt at the plugin's own bound in this
    /// decision. Exhausting only the shared budget is no plugin fault.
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

    /// Returns true if the sample completed a slow window. Only recorded samples count
    /// toward the armed window.
    pub(super) fn record(&mut self, micros: u32, frame_micros: u32) -> bool {
        let recorded = self.ring.record(micros, frame_micros);
        if recorded != Recorded::Nothing {
            self.armed = self.armed.saturating_sub(1);
        }
        recorded == Recorded::SlowWindow
    }
}

/// Judge once at call end. A watched call is late at or past its bound rounded up to
/// whole ticks on the wall clock, the earliest possible wall deadline. Adding the tick
/// in flight could hide a host delay and let two such samples make the window slow.
/// The raw bound could flag a call within fuel whose frame is shorter than a tick.
///
/// `cpu` must read the same thread clock as the start reading. Only that pair can
/// establish a host delay. See [`OwnTime`] for the plugin's share of the charge.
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
