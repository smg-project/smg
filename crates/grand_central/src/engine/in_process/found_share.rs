//! Self-found `share: auto` estimator for standalone gateways without a host count.

use std::{
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};

use tracing::warn;

use super::{document::InForce, InProcess};

const WINDOW: Duration = Duration::from_secs(5);
const LEAST_REPORTED: u64 = 16;
const IDLE_FOR: Duration = Duration::from_secs(30);
const IDLE_CAP: f64 = 0.5;
const SHARED_UNDER: f64 = 0.6;
const SHARED_FOR: Duration = Duration::from_secs(30);

type WindowAcc = (Instant, u64, u64, u64, Duration, Duration, bool);

#[derive(Debug, Default)]
pub(super) struct FoundShare {
    window: Option<WindowAcc>,
    prev_at: Option<Instant>,
    cadence: Option<Duration>,
    slower: Option<Duration>,
    last_pub: u64,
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
        let (from, reads, own, reported, enter_gap, inner_gap, partial) = match self.window.take() {
            Some((from, r, o, n, eg, ig, p)) => (
                from,
                r + 1,
                o.saturating_add(own),
                n.saturating_add(reported),
                eg,
                ig.max(gap),
                p || partial,
            ),
            None => (now, 1, own, reported, gap, Duration::ZERO, partial),
        };
        let span = now.saturating_duration_since(from);
        if reads < 2 || span < WINDOW {
            self.window = Some((from, reads, own, reported, enter_gap, inner_gap, partial));
            return None;
        }
        let ratio = || (own as f64 / reported as f64).clamp(1.0 / 64.0, 1.0);
        if reported < LEAST_REPORTED.saturating_mul(reads) {
            (self.idle, self.low) = (None, None);
            if !partial && own > 0 && reported > 0 {
                let share = ratio();
                if share > self.last.unwrap_or(1.0) {
                    self.last = Some(share);
                    self.said &= share < SHARED_UNDER;
                    return Some(share);
                }
            }
            return None;
        }
        let max_gap = enter_gap.max(inner_gap);
        let observed = span.max(max_gap);
        let bound = self
            .cadence
            .unwrap_or(observed)
            .max(WINDOW)
            .saturating_mul(2);
        let healthy = self.cadence.is_none() || max_gap <= bound;
        let slower = !healthy
            && self
                .slower
                .is_some_and(|k| max_gap <= k.max(WINDOW).saturating_mul(2));
        if healthy || slower {
            (self.cadence, self.slower) = (Some(observed), None);
        } else {
            self.slower = Some(observed);
        }
        let step = |prev: Option<Instant>| match prev {
            Some(s) if healthy => (s, true),
            _ if !healthy && inner_gap > bound => (now, false),
            None if inner_gap > WINDOW * 2 => (now, false),
            _ => (from, false),
        };
        if own == 0 {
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
        let (share, out) = if partial && raw > cur {
            (cur, None)
        } else {
            self.last = Some(raw);
            (raw, Some(raw))
        };
        if share >= SHARED_UNDER {
            (self.low, self.said) = (None, false);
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
        if self.found_seen.swap(seen, Relaxed) == seen {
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
            if count == 0 {
                continue;
            }
            let expected = usize::try_from(report.dp_rank_count).unwrap_or(0).max(1);
            partial |= has_placeholder || count < expected;
            latest_pub =
                latest_pub.max(kept.1.publication_at(src.url(), src.as_ref()).unwrap_or(0));
            own = own.saturating_add(local.unwrap_or_else(|| worker.load()) as u64);
            reported = reported.saturating_add(in_flight);
        }
        let mut found = self.found.lock();
        if latest_pub <= found.last_pub {
            return;
        }
        found.last_pub = latest_pub;
        let _ = found.read(own, reported, partial, now);
    }

    #[cfg(test)]
    pub(super) fn found_share_for_test(&self) -> f64 {
        self.found.lock().last.unwrap_or(1.0)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/found_share/tests.rs"]
mod tests;
