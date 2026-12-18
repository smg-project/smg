//! Order gRPC running limits by sample time. The rest of each load row
//! stays in receipt order, including the timestamps used for dispatch credit.

use std::time::Instant;

use super::{PolledWidth, PushedFile, RankCoverage, RankSample};
use crate::{
    value_bounds,
    worker::{ConnectionMode, SchedulerLoadSnapshot, WorkerLoadResponse},
};

#[derive(Clone, Copy, PartialEq, Eq)]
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
    /// Last complete contribution, dated by the observation it covered.
    published: Option<Limit>,
    /// Last visible contribution while the wider group was incomplete.
    pending: Option<Limit>,
    /// The latest sample has yet to contribute to a complete window.
    fresh: bool,
    /// A poll agreed with the latest sample while an older push won by receipt.
    confirmed: bool,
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
            confirmed: false,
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
            self.confirmed = false;
        } else if self.confirmed && new == self.latest {
            self.fresh = true;
            self.confirmed = false;
        } else if new.width < self.latest.width && self.narrower.is_none_or(|old| new.at > old.at) {
            self.narrower = Some(new);
        }
    }

    /// Keep the watermark of an omitted push and report its change to the
    /// pending distribution. A real zero always invalidates its own limit.
    pub(super) fn discard(&mut self) -> i64 {
        self.fresh = false;
        self.confirmed = false;
        self.previous_pending()
            .map_or(0, |old| i64::from(self.latest.value) - i64::from(old))
    }

    /// Only compare pending samples from the same group.
    fn previous_pending(&self) -> Option<i32> {
        self.pending
            .filter(|old| old.width == self.latest.width && self.latest.value > 0)
            .map(|old| old.value)
    }

    /// A partial contribution becomes eligible when the missing ranks arrive.
    fn joining(&self, width: usize) -> Option<Limit> {
        self.pending
            .filter(|s| s.width == width && s.at == self.latest.at)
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

    /// Include the visible part of a wider report in its subtotal.
    fn visible(&self, advertised: usize, width: usize) -> Option<Limit> {
        if self.partial(advertised, width) {
            Some(self.latest)
        } else {
            self.covered(width)
        }
    }

    /// Only a new observation can update a rank's share of the window.
    fn bound(&self, advertised: usize, width: usize) -> Option<i32> {
        if self.partial(advertised, width) {
            let prior = self.pending.filter(|s| s.width == advertised)?;
            return Some(if self.latest.at > prior.at {
                self.latest.value
            } else {
                prior.value
            });
        }
        let published = self.published?;
        if width != published.width {
            return None;
        }
        if self.fresh {
            // A wider observation can be new while the smaller one it
            // retained has already been capped at the last publication.
            if let Some(s) = self
                .covered(width)
                .filter(|s| s.width == width && (self.latest.width == width || s.at > published.at))
            {
                return Some(s.value);
            }
        }
        Some(published.value)
    }
}

impl RankSample {
    /// A delayed width belongs to its own report. It cannot replace the
    /// width a later legacy record inherits from a newer advertisement.
    pub(super) fn grpc_width(&mut self, at: Instant, width: Option<u32>, rows: usize) -> usize {
        if let Some(width) = width {
            if self.legacy_width.is_none_or(|(last, _)| at > last) {
                self.legacy_width = Some((at, width as usize));
            }
            return width as usize;
        }
        if let Some((_, width)) = self.legacy_width {
            self.pushed_width = width;
        }
        // A legacy servicer may never advertise a width. Its observed
        // ranks still form one group, including the rank just inserted.
        self.pushed_width.max(rows)
    }

    /// A real zero is a dated observation of an unknown limit.
    pub(super) fn note_limit(&mut self, at: Instant, width: usize, value: i32) {
        let new = Limit { at, width, value };
        match &mut self.pushed_limit {
            Some(limit) => limit.observe(new),
            None => self.pushed_limit = Some(RankLimit::new(new)),
        }
    }

    /// A real poll can corroborate a sample even when its routing row loses
    /// to a replay. Only a resend of that exact sample may use the confirmation.
    pub(super) fn poll_limit(&mut self, asked: Instant, width: usize, value: i32) {
        self.note_limit(asked, width, value);
        if let Some(limit) = &mut self.pushed_limit {
            limit.confirmed = limit.latest.at > asked
                && limit.latest.width == width
                && limit.latest.value == value;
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
    /// Revert a net increase as a unit. Keep the sample times so the
    /// discarded batch cannot qualify as a new observation on replay.
    pub(super) fn restore_pending(&mut self, discarded: u64) {
        for (row, sample) in self.report.loads.iter().zip(&mut self.samples) {
            if discarded & super::rank_bit(row.dp_rank) == 0 {
                continue;
            }
            if let Some(limit) = &mut sample.pushed_limit {
                if let Some(old) = limit.previous_pending() {
                    limit.latest.value = old;
                }
            }
        }
    }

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
        let expected = usize::try_from(load.dp_rank_count).unwrap_or(0).max(width);
        let mut comparable = rows.len() == width;
        let mut excluded = false;
        let mut expansion = None;
        let mut established = true;
        let mut matching = true;
        let mut incoming = 0_i64;
        let mut newest = 0_i64;
        let mut bound = Some(0_i64);
        for (i, row) in load.loads.iter_mut().enumerate() {
            let Some(j) = index(i, row.dp_rank) else {
                comparable = false;
                continue;
            };
            let sample = &self.samples[j];
            let Some(limit) = sample.pushed_limit.as_ref().filter(|_| !row.is_placeholder) else {
                comparable = false;
                continue;
            };
            let value = &mut row.max_running_requests;
            let advertised = sample.pushed_width;
            let joined = limit.joining(width);
            excluded |= row.verdict_excluded;
            let covered = limit.visible(advertised, width);
            if let Some(s) = covered.filter(|s| s.width >= width && (s.value == 0 || *value == 0)) {
                *value = s.value;
            }
            if *value == 0 {
                comparable = false;
                continue;
            }
            matching &= limit.latest.width == expected
                && (pinned || advertised == 0 || advertised == expected);
            let ordered = covered.map_or(*value, |s| s.value);
            if let Some(prior) = joined {
                *expansion.get_or_insert(0_i64) += i64::from(prior.value) - i64::from(ordered);
            } else {
                established &=
                    ordered <= *value || limit.published.is_some_and(|s| s.value >= ordered);
            }
            newest += i64::from(ordered);
            incoming += i64::from(*value);
            bound = bound
                .zip(limit.bound(sample.pushed_width, width))
                .map(|(sum, n)| sum + i64::from(n));
        }
        // A mixed or narrower report can reduce a window. Only matching
        // pushes may restore more than the incoming total from a prior one.
        let ceiling = bound.filter(|&total| {
            (matching && comparable && !from_poll && !excluded) || total < incoming
        });
        let complete = comparable && load.lists_every_rank();
        // On expansion a larger share needs its own evidence, either a
        // previously published contribution or the newly covered sample.
        let expansion = expansion.filter(|_| complete && bound.is_none() && established);
        let use_newest = newest <= ceiling.unwrap_or(incoming) || expansion.is_some();
        // Preserve a lower subtotal as a unit when the group fills in.
        let keep_pending = expansion.is_some_and(|delta| delta < 0);
        let publish = complete && !excluded && (matching || bound.is_some() || use_newest);
        for (i, row) in load.loads.iter_mut().enumerate() {
            let Some(j) = index(i, row.dp_rank) else {
                continue;
            };
            let sample = &mut self.samples[j];
            let Some(limit) = &mut sample.pushed_limit else {
                continue;
            };
            if row.is_placeholder {
                continue;
            }
            let value = &mut row.max_running_requests;
            if *value != 0 {
                if use_newest {
                    if let Some(s) = limit.visible(sample.pushed_width, width) {
                        *value = if keep_pending {
                            limit.joining(width).unwrap_or(s)
                        } else {
                            s
                        }
                        .value;
                    }
                } else if ceiling.is_some() {
                    if let Some(cap) = limit.bound(sample.pushed_width, width) {
                        *value = if excluded { cap.min(*value) } else { cap };
                    }
                }
            }
            if limit.partial(sample.pushed_width, width) && !row.verdict_excluded {
                limit.pending = Some(Limit {
                    value: *value,
                    ..limit.latest
                });
            } else if publish {
                limit.published = Some(Limit {
                    at: limit.covered(width).unwrap_or(limit.latest).at,
                    width,
                    value: *value,
                });
                limit.fresh = false;
                if limit.latest.width <= width {
                    limit.pending = None;
                }
            }
        }
    }
}
