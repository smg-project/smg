//! Self-found `share: auto` estimator for standalone gateways without a host count.

use std::{
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};

use tracing::warn;

use super::{document::InForce, InProcess};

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
    bound: bool,
}

#[derive(Debug, Default)]
pub(super) struct FoundShare {
    window: Option<Window>,
    prev_at: Option<Instant>,
    last_pub: u64,
    last_binding: Option<(u64, u64, u64)>,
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
        bound: bool,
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
                w.bound |= bound;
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
                bound,
            },
        };
        if w.reads < 2 || now.saturating_duration_since(w.from) < WINDOW {
            self.window = Some(w);
            return None;
        }
        let ratio = || (w.own as f64 / w.reported as f64).clamp(1.0 / 64.0, 1.0);
        if w.reported < LEAST_REPORTED.saturating_mul(w.reads) {
            (self.idle, self.low) = (None, None);
            if w.bound && !w.partial && w.own > 0 && w.reported > 0 {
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
        for (id, worker) in registry.standing() {
            let src = registry.load_source(&id, &worker);
            let Some(src) = src.as_ref().map_or(Some(&worker), Option::as_ref) else {
                continue;
            };
            let Some((report, _, local)) = kept.1.report_for_worker(src) else {
                continue;
            };
            let (mut count, mut in_flight, mut has_placeholder) = (0_usize, 0_u64, false);
            for r in report.current_ranks() {
                if r.is_placeholder {
                    has_placeholder = true;
                } else {
                    count += 1;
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
        if latest_pub == 0 {
            return;
        }
        // Read admission counters before taking `self.found` so the two locks never nest.
        let binding = document
            .spec
            .engine()
            .admitted()
            .map_or((0, 0, false), |admitted| admitted.following_binding());
        let generation = document.spec.generation();
        let mut found = self.found.lock();
        if latest_pub <= found.last_pub {
            return;
        }
        found.last_pub = latest_pub;
        let (bound, next_carried, next_hits) = match found.last_binding {
            Some((prev_gen, prev_carried, prev_hits)) if prev_gen == generation => (
                binding.2 || binding.0 > prev_carried || binding.1 > prev_hits,
                prev_carried.max(binding.0),
                prev_hits.max(binding.1),
            ),
            _ => (binding.2 || binding.1 > 0, binding.0, binding.1),
        };
        found.last_binding = Some((generation, next_carried, next_hits));
        let _ = found.read(own, reported, partial, bound, now);
    }

    #[cfg(test)]
    pub(super) fn found_share_for_test(&self) -> f64 {
        self.found.lock().last.unwrap_or(1.0)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/found_share/tests.rs"]
mod tests;
