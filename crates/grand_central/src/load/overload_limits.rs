//! A worker's overload limits as its load monitor judges them, at each of
//! its load reports: the limits a document's `overload_limits` lists for
//! the worker's role ([`PolicySpec::role_overload_limits`]).
//!
//! A report is read as every reader of this crate reads one: its row by
//! [`load_row`] and its named values by [`signal_values`], so a limit's
//! `load.queued` is the row `has-room` and an admission's load limit read,
//! and a signal's value is the one the engine's own stages read.
//!
//! [`PolicySpec::role_overload_limits`]: crate::document::PolicySpec::role_overload_limits

use std::{ptr, time::Instant};

use smg_worker::{health::overload::OverloadLimits, worker::WorkerLoadResponse};

use crate::{
    document::spec::MAX_SIGNALS,
    engine::view::{LoadRow, Role, SignalSource},
    load::{
        load_report::{load_row, signal_values},
        signals::SignalColumn,
    },
    stages::cost_terms::{Coefficients, CostTerm},
};

/// One limit as the document's check resolved it: the report's fields and
/// the declared signals it sums with their coefficients, its line under a
/// capacity of one where a signal holds the capacity, that signal, and
/// its reopen share.
pub(crate) struct LimitRule {
    pub(crate) terms: Vec<(CostTerm, f64)>,
    pub(crate) signals: Vec<(SignalColumn, f64)>,
    pub(crate) line: f64,
    pub(crate) capacity: Option<SignalColumn>,
    pub(crate) reopen: f64,
}

/// One limit, built for its role's judge: each signal it reads named by
/// its slot among the judge's columns.
#[derive(Debug)]
struct Limit {
    terms: Coefficients,
    signals: Box<[(usize, f64)]>,
    line: f64,
    capacity: Option<usize>,
    reopen: f64,
}

impl Limit {
    /// Whether the limit holds a worker whose report reads `row` and the
    /// signal values `values` (`NaN`: none): its sum is at or above its
    /// line, or, for a vetoed worker, at or above its reopen mark. A sum
    /// or a capacity the report lacks a value of holds no worker, and
    /// neither does a capacity of zero or less.
    #[inline]
    fn holds(&self, row: &LoadRow, values: &[f64], vetoed: bool) -> bool {
        let Some(mut sum) = self.terms.report_sum(row) else {
            return false;
        };
        for &(slot, coefficient) in &*self.signals {
            let value = values.get(slot).copied().unwrap_or(f64::NAN);
            if value.is_nan() {
                return false;
            }
            sum += value * coefficient;
        }
        let mut line = self.line;
        if let Some(slot) = self.capacity {
            let capacity = values.get(slot).copied().unwrap_or(f64::NAN);
            if capacity.is_nan() || capacity <= 0.0 {
                return false;
            }
            line *= capacity;
        }
        if vetoed {
            line *= self.reopen;
        }
        sum >= line
    }
}

/// The overload limits of one role, judged at a worker's load report.
#[derive(Debug)]
pub(crate) struct ReportLimits {
    /// The role a report's row is read under.
    role: Role,
    /// The declared signals the limits read, each once, in name order: the
    /// order [`signal_values`] looks a name up in.
    columns: Box<[SignalColumn]>,
    limits: Box<[Limit]>,
    /// Whether a column has a maximum age: a report's values are then
    /// aged at its judgment, as a decision ages them
    /// ([`SignalColumn::read`]).
    aged: bool,
    /// The instant a report with no sample instant of its own is read at
    /// where no value is aged: no limit reads a row's age.
    built: Instant,
}

impl ReportLimits {
    /// The limits `rules` of a worker of `role`, in the document's order.
    /// The rules read at most [`MAX_SIGNALS`] signals between them, as a
    /// document declares at most that many.
    pub(crate) fn new(role: Role, rules: Vec<LimitRule>) -> Self {
        let mut columns: Vec<SignalColumn> = rules
            .iter()
            .flat_map(|rule| {
                rule.signals
                    .iter()
                    .map(|(column, _)| column)
                    .chain(&rule.capacity)
            })
            .cloned()
            .collect();
        columns.sort_by(|a, b| a.name().cmp(b.name()));
        columns.dedup_by(|a, b| a.name() == b.name());
        debug_assert!(
            columns.len() <= MAX_SIGNALS,
            "a document declares at most 64 signals"
        );
        // Every column a rule reads is among `columns`: its place is the
        // first at or past its name.
        let slot =
            |column: &SignalColumn| columns.partition_point(|held| held.name() < column.name());
        let limits = rules
            .iter()
            .map(|rule| Limit {
                terms: Coefficients::of(&rule.terms),
                signals: rule
                    .signals
                    .iter()
                    .map(|(column, coefficient)| (slot(column), *coefficient))
                    .collect(),
                line: rule.line,
                capacity: rule.capacity.as_ref().map(slot),
                reopen: rule.reopen,
            })
            .collect();
        let aged = columns
            .iter()
            .any(|column| column.max_age_micros().is_some());
        Self {
            role,
            columns: columns.into(),
            limits,
            aged,
            built: Instant::now(),
        }
    }
}

impl OverloadLimits for ReportLimits {
    fn crossed(&self, load: &WorkerLoadResponse, vetoed: bool) -> Option<usize> {
        // The judgment's instant, read only where a value is aged.
        let now = self.aged.then(Instant::now);
        let at = load.sampled_at.or(now).unwrap_or(self.built);
        let row = load_row(load, self.role, at, at, SignalSource::None);
        let mut values = [f64::NAN; MAX_SIGNALS];
        if !self.columns.is_empty() {
            signal_values(load, &self.columns, at, |column, unit, value, sampled| {
                if !column.takes(unit, value) {
                    return;
                }
                // A value older than its signal's maximum age is no value,
                // as at a decision; one at exactly that age is read.
                let stale = now.zip(column.max_age_micros()).is_some_and(|(now, max)| {
                    now.saturating_duration_since(sampled).as_micros() > u128::from(max)
                });
                if stale {
                    return;
                }
                let slot = self.columns.iter().position(|held| ptr::eq(held, column));
                if let Some(cell) = slot.and_then(|slot| values.get_mut(slot)) {
                    *cell = value;
                }
            });
        }
        self.limits
            .iter()
            .position(|limit| limit.holds(&row, &values, vetoed))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/load/overload_limits/tests.rs"]
mod tests;
