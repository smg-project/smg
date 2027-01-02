//! Self-found `share: auto` estimator for standalone gateways without a host count.

use std::{
    any::Any,
    sync::{
        atomic::Ordering::{Relaxed, Release},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::{load::inflight::GuardKept, worker::LoadReportSource};
use tracing::warn;

use super::{document::InForce, InProcess};

const MAX_FAN_OUT_INTERVALS: usize = 64;
const FAN_OUT_RETAIN: Duration = Duration::from_secs(120);

#[derive(Debug, Default)]
struct FanOutIntervals {
    active: usize,
    seq: u64,
    open_since: Option<Instant>,
    closed: Vec<(Instant, Instant)>,
}

#[derive(Debug, Default)]
pub(super) struct FanOutState(Mutex<FanOutIntervals>);

/// Fan-out marker held for multi-sequence requests and unread streamed bodies (unknown width).
#[derive(Debug)]
pub struct FanOutGuard(Arc<FanOutState>);

impl Drop for FanOutGuard {
    fn drop(&mut self) {
        let mut g = self.0 .0.lock();
        g.seq = g.seq.wrapping_add(1);
        g.active = g.active.saturating_sub(1);
        let Some(start) = (g.active == 0).then(|| g.open_since.take()).flatten() else {
            return;
        };
        let now = tokio::time::Instant::now().into_std();
        g.closed
            .retain(|&(_, e)| now.saturating_duration_since(e) <= FAN_OUT_RETAIN);
        g.closed.push((start, now.max(start)));
        if g.closed.len() > MAX_FAN_OUT_INTERVALS {
            let i = (0..g.closed.len() - 1)
                .min_by_key(|&i| g.closed[i + 1].0.saturating_duration_since(g.closed[i].1))
                .unwrap_or(0);
            g.closed[i].1 = g.closed[i].1.max(g.closed[i + 1].1);
            g.closed.remove(i + 1);
        }
    }
}

impl GuardKept for FanOutGuard {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }
}

const WINDOW: Duration = Duration::from_secs(5);
// Consecutive publication gaps over 25 s count as stalls and reset the 30 s idle/warning timers.
const MAX_POLL_GAP: Duration = Duration::from_secs(25);
const LEAST_REPORTED: u64 = 16;
const IDLE_FOR: Duration = Duration::from_secs(30);
const IDLE_CAP: f64 = 0.5;
const SHARED_UNDER: f64 = 0.6;
const SHARED_FOR: Duration = Duration::from_secs(30);

#[derive(Debug)]
struct Window {
    from: Instant,
    reads: u64,
    own: u64,
    reported: u64,
    enter_gap: Duration,
    inner_gap: Duration,
    partial: bool,
}

#[derive(Debug, Default)]
pub(super) struct FoundShare {
    window: Option<Window>,
    prev_at: Option<Instant>,
    last_pub: u64,
    fan_out_seq: u64,
    fanned_out: bool,
    last: Option<f64>,
    idle: Option<Instant>,
    low: Option<Instant>,
    said: bool,
}

impl FoundShare {
    pub(super) fn read(
        &mut self,
        own: u64,
        reported: u64,
        partial: bool,
        now: Instant,
    ) -> Option<f64> {
        let gap = self
            .prev_at
            .replace(now)
            .map_or(Duration::ZERO, |at| now.saturating_duration_since(at));
        let w = match self.window.take() {
            Some(mut w) => {
                w.reads += 1;
                w.own = w.own.saturating_add(own);
                w.reported = w.reported.saturating_add(reported);
                w.inner_gap = w.inner_gap.max(gap);
                w.partial |= partial;
                w
            }
            None => Window {
                from: now,
                reads: 1,
                own,
                reported,
                enter_gap: gap,
                inner_gap: Duration::ZERO,
                partial,
            },
        };
        if w.reads < 2 || now.saturating_duration_since(w.from) < WINDOW {
            self.window = Some(w);
            return None;
        }
        let ratio = || (w.own as f64 / w.reported as f64).clamp(1.0 / 64.0, 1.0);
        if std::mem::take(&mut self.fanned_out)
            || w.reported < LEAST_REPORTED.saturating_mul(w.reads)
        {
            (self.idle, self.low) = (None, None);
            if !w.partial && w.own > 0 && w.reported > 0 {
                let share = ratio();
                if share > self.last.unwrap_or(1.0) {
                    self.last = Some(share);
                    self.said &= share < SHARED_UNDER;
                    return Some(share);
                }
            }
            return None;
        }
        let stalled = w.enter_gap > MAX_POLL_GAP || w.inner_gap > MAX_POLL_GAP;
        let step = |prev: Option<Instant>| match prev {
            Some(since) if !stalled => (since, true),
            _ if w.inner_gap > MAX_POLL_GAP => (now, false),
            _ => (w.from, false),
        };
        if w.own == 0 {
            self.low = None;
            let (since, ran) = step(self.idle);
            self.idle = Some(since);
            let cap = ran
                && now.saturating_duration_since(since) >= IDLE_FOR
                && self.last.unwrap_or(1.0) > IDLE_CAP;
            return cap.then(|| {
                self.last = Some(IDLE_CAP);
                IDLE_CAP
            });
        }
        self.idle = None;
        let cur = self.last.unwrap_or(1.0);
        let raw = ratio();
        let (share, out) = if w.partial && raw > cur {
            (cur, None)
        } else {
            self.last = Some(raw);
            (raw, Some(raw))
        };
        if raw >= SHARED_UNDER {
            (self.low, self.said) = (None, self.said && w.partial);
        } else {
            let (since, ran) = step(self.low);
            self.low = Some(since);
            if !self.said && ran && now.saturating_duration_since(since) >= SHARED_FOR {
                self.said = true;
                let gateways = (1.0 / share).round() as u32;
                warn!(share, gateways, "this gateway's own requests in flight have stayed under 60% of the running and waiting requests its workers report for 30 s: about {gateways} gateways send to the same workers, and each places without seeing the others' requests. A Grand Central controller (smg-grand-central, named on each gateway by --grand-central-address) places for all of them");
            }
        }
        out
    }
}

impl InProcess {
    /// Hold for multi-sequence requests or unread streamed bodies (unknown width) to skip lowering.
    #[must_use]
    pub fn hold_fan_out(&self) -> FanOutGuard {
        let state = Arc::clone(self.found_fan_out.get_or_init(Arc::default));
        let mut g = state.0.lock();
        if g.active == 0 {
            g.open_since = Some(tokio::time::Instant::now().into_std());
        }
        g.active += 1;
        g.seq = g.seq.wrapping_add(1);
        drop(g);
        FanOutGuard(state)
    }

    /// Whether the active spec enforces an inferred standalone `share: auto`.
    #[must_use]
    pub fn enforces_found_share(&self) -> bool {
        let doc = self.document.load();
        doc.spec.engine().admitted().is_some_and(|a| a.finds)
    }

    pub(super) fn find_hosts(&self, document: &InForce, now: Instant) {
        let seen = self.loads.seen_published();
        if !document.spec.engine().finds_share || seen == super::task::UNSEEN {
            return;
        }
        let kept = self.loads.newest();
        let (Some(registry), Some(kept)) = (self.members.get(), kept.as_deref()) else {
            return;
        };
        if self.found_seen.load(Relaxed) == seen {
            return;
        }
        let fan_out = self.found_fan_out.get().map(|s| {
            let g = s.0.lock();
            let mut closed = [(now, now); MAX_FAN_OUT_INTERVALS];
            let len = if g.active == 0 { g.closed.len() } else { 0 };
            closed[..len].copy_from_slice(&g.closed[..len]);
            (g.active > 0, g.seq, closed, len)
        });
        let (mut own, mut reported, mut latest_pub, mut partial) = (0_u64, 0_u64, 0_u64, false);
        let mut overlapped = false;
        for (id, worker) in registry.standing() {
            let src = registry.load_source(&id, &worker);
            let Some(src) = src.as_ref().map_or(Some(&worker), Option::as_ref) else {
                continue;
            };
            let Some((report, sampled_at, local)) = kept.1.report_for_worker(src) else {
                continue;
            };
            let (mut count, mut in_flight, mut has_placeholder) = (0_usize, 0_u64, false);
            for r in report.current_ranks() {
                if r.is_placeholder {
                    has_placeholder = true;
                } else {
                    count += 1;
                    let reqs = r.num_running_reqs.max(0) as u64 + r.num_waiting_reqs.max(0) as u64;
                    if let (Some((false, _, closed, len)), true) = (&fan_out, reqs > 0) {
                        let lo = r.sampled_at.unwrap_or(sampled_at);
                        let mut hi = lo;
                        if r.sampled_at.is_none() && report.source != LoadReportSource::Events {
                            let cov = kept.1.scored_coverage_for(src.as_ref());
                            hi = cov.map_or(lo, |(_, at, _)| at.max(lo));
                        }
                        overlapped |= closed[..*len].iter().any(|&(s, e)| lo <= e && hi >= s);
                    }
                    in_flight = in_flight.saturating_add(reqs);
                }
            }
            let expected = usize::try_from(report.dp_rank_count).unwrap_or(0).max(1);
            partial |= has_placeholder || count < expected;
            if count == 0 {
                continue;
            }
            latest_pub =
                latest_pub.max(kept.1.publication_at(src.url(), src.as_ref()).unwrap_or(0));
            own = own.saturating_add(local.unwrap_or_else(|| src.load()) as u64);
            reported = reported.saturating_add(in_flight);
        }
        self.found_seen.store(seen, Relaxed);
        let mut found = self.found.lock();
        if latest_pub <= found.last_pub {
            return;
        }
        found.last_pub = latest_pub;
        if let Some((active, seq, ..)) = fan_out {
            let moved = seq != found.fan_out_seq;
            found.fan_out_seq = seq;
            found.fanned_out |= active || moved || overlapped;
        }
        if let Some(share) = found.read(own, reported, partial, now) {
            self.found_share.store(share.to_bits(), Release);
        }
    }

    #[cfg(test)]
    pub(super) fn found_share_for_test(&self) -> f64 {
        self.found.lock().last.unwrap_or(1.0)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/found_share/tests.rs"]
mod tests;
