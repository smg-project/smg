//! Self-found `share: auto` estimator for standalone gateways without a host count.

use std::{
    any::Any,
    sync::{
        atomic::{
            AtomicU64, AtomicUsize,
            Ordering::{AcqRel, Acquire, Relaxed, Release},
        },
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::load::inflight::GuardKept;
use tracing::warn;

use super::{document::InForce, InProcess};

#[derive(Debug)]
pub(super) struct FanOutState {
    origin: Instant,
    active: AtomicUsize,
    seq: AtomicU64,
    ended_us: AtomicU64,
}

fn micros_from(origin: Instant, at: Instant) -> u64 {
    u64::try_from(at.saturating_duration_since(origin).as_micros()).unwrap_or(u64::MAX)
}

/// Active fan-out marker held while one gateway request expands into multiple worker sequences.
#[derive(Debug)]
pub struct FanOutGuard(Arc<FanOutState>);

impl Drop for FanOutGuard {
    fn drop(&mut self) {
        let now = tokio::time::Instant::now().into_std();
        let ended = micros_from(self.0.origin, now).saturating_add(1);
        self.0.ended_us.fetch_max(ended, Release);
        self.0.seq.fetch_add(1, Release);
        self.0.active.fetch_sub(1, AcqRel);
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
        if std::mem::take(&mut self.fanned_out) {
            (self.idle, self.low) = (None, None);
            return None;
        }
        let ratio = || (w.own as f64 / w.reported as f64).clamp(1.0 / 64.0, 1.0);
        if w.reported < LEAST_REPORTED.saturating_mul(w.reads) {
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
    /// Hold while a single-guard request expands into multiple worker sequences (`n > 1`,
    /// `best_of > 1`, or a batched prompt/input) so standalone `share: auto` skips incomparable
    /// load windows.
    #[must_use]
    pub fn hold_fan_out(&self) -> FanOutGuard {
        let state = Arc::clone(self.found_fan_out.get_or_init(|| {
            Arc::new(FanOutState {
                origin: tokio::time::Instant::now().into_std(),
                active: AtomicUsize::new(0),
                seq: AtomicU64::new(0),
                ended_us: AtomicU64::new(0),
            })
        }));
        state.active.fetch_add(1, AcqRel);
        state.seq.fetch_add(1, Release);
        FanOutGuard(state)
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
        let (mut own, mut reported, mut latest_pub, mut partial) = (0_u64, 0_u64, 0_u64, false);
        let mut oldest_sample: Option<Instant> = None;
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
                    let at = r.sampled_at.unwrap_or(sampled_at);
                    oldest_sample = Some(oldest_sample.map_or(at, |old| old.min(at)));
                    let reqs = r.num_running_reqs.max(0) as u64 + r.num_waiting_reqs.max(0) as u64;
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
        found.fanned_out |= self.found_fan_out.get().is_some_and(|s| {
            let (active, seq, ended) = (
                s.active.load(Acquire),
                s.seq.load(Acquire),
                s.ended_us.load(Acquire),
            );
            let moved = seq != found.fan_out_seq;
            found.fan_out_seq = seq;
            let overlap =
                ended != 0 && oldest_sample.is_some_and(|at| micros_from(s.origin, at) < ended);
            active > 0 || moved || overlap
        });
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
