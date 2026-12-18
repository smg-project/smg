//! Order gRPC running limits by sample time. The rest of each load row
//! stays in receipt order, including the timestamps used for dispatch credit.

use std::time::Instant;

use super::{PolledWidth, PushedFile, RankCoverage, RankSample};
use crate::{
    value_bounds,
    worker::{ConnectionMode, SchedulerLoadSnapshot, WorkerLoadResponse},
};

#[derive(Clone, Copy)]
struct Limit {
    at: Instant,
    width: usize,
    value: i32,
}

/// Each rank retains one smaller group while a wider one awaits coverage.
/// The last published share can differ from either observed limit.
#[derive(Clone, Copy)]
pub(super) struct RankLimit {
    latest: Limit,
    narrower: Option<Limit>,
    /// Width and contribution selected for the last complete window.
    published: Option<(usize, i32)>,
    /// The wider sample seen in a partial publication.
    pending: Option<Limit>,
    /// The latest sample has yet to contribute to a complete window.
    fresh: bool,
}

impl RankLimit {
    /// Start a rank with no published share.
    fn new(latest: Limit) -> Self {
        Self {
            latest,
            narrower: None,
            published: None,
            pending: None,
            fresh: true,
        }
    }

    /// A stale advertisement can still be the newest sample for the
    /// smaller set of ranks currently present.
    fn observe(&mut self, new: Limit) {
        if new.at > self.latest.at {
            if new.width > self.latest.width {
                self.narrower = Some(self.latest);
            } else if new.width < self.latest.width {
                self.narrower = None;
            }
            self.latest = new;
            self.fresh = true;
        } else if new.width < self.latest.width && self.narrower.is_none_or(|old| new.at > old.at) {
            self.narrower = Some(new);
        }
    }

    /// The advertised width still names the larger, incomplete set.
    fn partial(&self, advertised: usize, width: usize) -> bool {
        advertised > width && self.latest.width == advertised
    }

    /// An uncovered increase cannot supply the limit of a smaller group.
    fn covered(&self, width: usize) -> Option<Limit> {
        if self.latest.width <= width {
            Some(self.latest)
        } else {
            self.narrower.filter(|s| s.width <= width)
        }
    }

    /// Only a new observation can update a rank's share of the window.
    fn bound(&self, width: usize) -> Option<i32> {
        let (published, value) = self.published?;
        if width != published {
            return None;
        }
        if self.fresh {
            if let Some(s) = self.covered(width).filter(|s| s.width == width) {
                return Some(s.value);
            }
        }
        Some(value)
    }
}

impl RankSample {
    /// A delayed width belongs to its own report. It cannot replace the
    /// width a later legacy record inherits from a newer advertisement.
    pub(super) fn grpc_width(&mut self, at: Instant, width: Option<u32>) -> usize {
        if let Some(width) = width {
            if self.legacy_width.is_none_or(|(last, _)| at > last) {
                self.legacy_width = Some((at, width as usize));
            }
            return width as usize;
        }
        if let Some((_, width)) = self.legacy_width {
            self.pushed_width = width;
        }
        self.pushed_width.max(1)
    }

    /// A real zero is a dated observation of an unknown limit.
    pub(super) fn note_limit(&mut self, at: Instant, width: usize, value: i32) {
        let new = Limit { at, width, value };
        match &mut self.pushed_limit {
            Some(limit) => limit.observe(new),
            None => self.pushed_limit = Some(RankLimit::new(new)),
        }
    }

    /// A poll that omits a queued rank cannot confirm a new increase.
    /// Preserve the watermark so replaying the discarded push is harmless.
    pub(super) fn discard_increase(&mut self) {
        if let Some(limit) = &mut self.pushed_limit {
            limit.fresh = false;
            if let Some(previous) = limit.pending.filter(|s| s.width == limit.latest.width) {
                limit.latest.value = previous.value;
            }
        }
    }
}

impl RankCoverage {
    /// Save real poll rows without giving a quiet rank a push receipt.
    /// Only managed IDs (or the worker's pinned rank) may enter the map.
    pub(super) fn remember_limits(
        &mut self,
        pinned: Option<usize>,
        width: &PolledWidth,
        load: &WorkerLoadResponse,
        asked: Instant,
        pushed: &[SchedulerLoadSnapshot],
    ) {
        if width.complete && !load.loads.iter().any(|row| row.is_placeholder) {
            self.polled_limits.clear();
        }
        for row in &load.loads {
            let rank = row.dp_rank;
            if row.is_placeholder
                || !value_bounds::considers(pinned, rank)
                || pinned.is_some_and(|id| usize::try_from(rank) != Ok(id))
                || pushed.binary_search_by_key(&rank, |r| r.dp_rank).is_ok()
            {
                continue;
            }
            let latest = Limit {
                at: asked,
                width: width.polled,
                value: row.max_running_requests,
            };
            self.polled_limits
                .entry(rank)
                .and_modify(|limit| limit.observe(latest))
                .or_insert_with(|| RankLimit::new(latest));
        }
    }
}

impl PushedFile {
    /// A real sample taken during the poll can fill a placeholder.
    pub(super) fn placeholders_confirmed(&self, load: &WorkerLoadResponse, asked: Instant) -> bool {
        load.loads
            .iter()
            .filter(|row| row.is_placeholder)
            .all(|row| {
                let Ok(i) = self
                    .report
                    .loads
                    .binary_search_by_key(&row.dp_rank, |r| r.dp_rank)
                else {
                    return false;
                };
                let pushed = &self.report.loads[i];
                !pushed.is_placeholder
                    && self.samples[i].received.is_some_and(|at| at >= asked)
                    && pushed.sampled_at.is_some_and(|at| {
                        asked.saturating_duration_since(at) <= super::PUSHED_ONE_WAY_MARGIN
                    })
            })
    }

    /// Compare distributions as a unit. Taking each rank's smaller value
    /// independently would turn a move from [16, 4] to [4, 16] into eight.
    pub(super) fn order_running_limits(&mut self, load: &mut WorkerLoadResponse, from_poll: bool) {
        if *self.pusher.connection_mode() != ConnectionMode::Grpc {
            return;
        }
        let width = load.loads.len();
        let pinned = self.pusher.dp_rank().is_some();
        let rows = &self.report.loads;
        // Pushes follow file order. Polls can list the same IDs in any order.
        let index = |i: usize, rank| {
            if rows.get(i).is_some_and(|r| r.dp_rank == rank) {
                Some(i)
            } else {
                rows.binary_search_by_key(&rank, |r| r.dp_rank).ok()
            }
        };
        let mut complete = load.lists_every_rank() && rows.len() == width;
        let mut excluded = false;
        let mut expanded = false;
        let mut established = true;
        let mut matching = true;
        let mut incoming = 0_i64;
        let mut newest = 0_i64;
        let mut bound = Some(0_i64);
        for (i, row) in load.loads.iter_mut().enumerate() {
            let Some(j) = index(i, row.dp_rank) else {
                complete = false;
                continue;
            };
            let sample = &mut self.samples[j];
            let Some(limit) = sample.pushed_limit.as_mut().filter(|_| !row.is_placeholder) else {
                complete = false;
                continue;
            };
            let value = &mut row.max_running_requests;
            let advertised = sample.pushed_width;
            if limit.partial(advertised, width) {
                if !row.verdict_excluded {
                    limit.pending = Some(limit.latest);
                }
                *value = limit.latest.value.min(*value);
                complete = false;
                continue;
            }
            let joined = limit
                .pending
                .is_some_and(|s| s.width == width && s.at == limit.latest.at);
            expanded |= joined;
            excluded |= row.verdict_excluded;
            let covered = limit.covered(width);
            if let Some(s) = covered.filter(|s| s.width == width && (s.value == 0 || *value == 0)) {
                *value = s.value;
            }
            if *value == 0 {
                complete = false;
                continue;
            }
            matching &=
                limit.latest.width == width && (pinned || advertised == 0 || advertised == width);
            let ordered = covered.map_or(*value, |s| s.value);
            established &=
                ordered <= *value || joined || limit.published.is_some_and(|(_, n)| n >= ordered);
            newest += i64::from(ordered);
            incoming += i64::from(*value);
            bound = bound
                .zip(limit.bound(width))
                .map(|(sum, n)| sum + i64::from(n));
        }
        // A mixed or narrower report can reduce a window. Only matching
        // pushes may restore more than the incoming total from a prior one.
        let ceiling = bound
            .filter(|&total| (matching && complete && !from_poll && !excluded) || total < incoming);
        // On expansion a larger share needs its own evidence, either a
        // previously published contribution or the newly covered sample.
        let use_newest = newest <= ceiling.unwrap_or(incoming)
            || (complete && bound.is_none() && expanded && established);
        let publish = complete && !excluded && (matching || bound.is_some() || use_newest);
        for (i, row) in load.loads.iter_mut().enumerate() {
            let Some(j) = index(i, row.dp_rank) else {
                continue;
            };
            let sample = &mut self.samples[j];
            let Some(limit) = &mut sample.pushed_limit else {
                continue;
            };
            if row.is_placeholder || limit.partial(sample.pushed_width, width) {
                continue;
            }
            let value = &mut row.max_running_requests;
            if *value != 0 {
                if use_newest {
                    if let Some(s) = limit.covered(width) {
                        *value = s.value;
                    }
                } else if ceiling.is_some() {
                    if let Some(cap) = limit.bound(width) {
                        *value = if excluded { cap.min(*value) } else { cap };
                    }
                }
            }
            if publish {
                limit.published = Some((width, *value));
                limit.fresh = false;
                if limit.latest.width <= width {
                    limit.pending = None;
                }
            }
        }
    }
}
