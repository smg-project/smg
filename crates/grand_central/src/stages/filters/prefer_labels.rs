//! Soft worker-label preference (`prefer-labels`) with optional load-bounded
//! spillover (`cap`) or bounded idle borrowing (`borrow`). None of these
//! filters allocates per decision.

use crate::{
    document::spec::Needs,
    engine::{
        framework::Filter,
        view::{Candidate, Constraints, LoadReportCutoff, LoadRow, RequestFacts},
    },
    load::signals::{SignalColumn, SignalSums, SignalTerm},
    stages::filters::{by_names, HasRoomRule},
    tracking::rank_credit::DispatchCounts,
};

/// Compacts `kept` in place starting at `first` (already known to satisfy
/// `keep`), preserving ascending order without allocating.
#[inline(always)]
fn compact_from(kept: &mut Vec<u32>, first: usize, mut keep: impl FnMut(u32) -> bool) {
    kept[0] = kept[first];
    let mut held = 1;
    for at in (first + 1)..kept.len() {
        let i = kept[at];
        let stay = keep(i);
        kept[held] = i;
        held += usize::from(stay);
    }
    kept.truncate(held);
}

/// Whether `used` stands strictly below a signal-backed or fixed upper bound.
/// A signal bound must be present and strictly positive.
#[inline(always)]
fn is_under(
    used: f64,
    fixed: f64,
    under_signal: Option<&SignalColumn>,
    limit: impl FnOnce(&SignalColumn) -> Option<f64>,
) -> bool {
    match under_signal {
        Some(signal) => limit(signal).is_some_and(|cap| cap > 0.0 && used < cap),
        None => used < fixed,
    }
}

/// Soft worker-label preference: keeps candidates whose label bitmask carries
/// every bit in `with_mask` and lacks every bit in `without_mask`.
///
/// Soft and pool-wide (`row_wise() == false`): when no kept candidate matches,
/// `kept` stands untouched so the profile falls back to the remaining workers
/// without shedding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreferLabels {
    mask: u64,
    wanted: u64,
}

impl PreferLabels {
    pub const NAME: &'static str = "prefer-labels";

    /// Unbounded soft label preference: keeps rows where
    /// `(row.labels & mask) == wanted`.
    ///
    /// # Panics
    ///
    /// Panics if `with_mask` and `without_mask` share any bit
    /// (`with_mask & without_mask != 0`).
    #[must_use]
    pub const fn new(with_mask: u64, without_mask: u64) -> Self {
        assert!(
            with_mask & without_mask == 0,
            "with_mask and without_mask must be disjoint"
        );
        Self {
            mask: with_mask | without_mask,
            wanted: with_mask,
        }
    }

    #[inline(always)]
    const fn prefers(&self, row: &Candidate) -> bool {
        (row.labels & self.mask) == self.wanted
    }
}

impl Filter for PreferLabels {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn soft(&self) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        false
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    /// Conservative one-row answer: any row `keep` accepts survives
    /// [`Filter::retain`], while fallback when no preferred row stands depends
    /// on the whole pool.
    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        self.prefers(c)
    }

    fn retain(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        let Some(first) = kept
            .iter()
            .position(|&i| self.prefers(&candidates[i as usize]))
        else {
            return;
        };
        compact_from(kept, first, |i| self.prefers(&candidates[i as usize]));
    }
}

/// `prefer-labels` with a `cap` rule (`used < under`): prefers matching rows
/// whose load stands strictly under the cap, spills over to non-matching rows
/// when none does, and leaves `kept` untouched when no non-matching row exists.
#[derive(Debug)]
struct PreferLabelsCap {
    labels: PreferLabels,
    rule: HasRoomRule,
}

impl PreferLabelsCap {
    fn keep_with(&self, facts: &RequestFacts<'_>, row: &Candidate, load: Option<&LoadRow>) -> bool {
        self.labels.prefers(row)
            && by_names!(
                self.rule,
                keep_row(facts, row, load, |used| used < self.rule.bound)
            )
    }

    fn retain_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) {
        self.retain_by(facts, candidates, kept, load, |_, used| {
            used < self.rule.bound
        });
    }

    /// One pass over `kept`: loads dispatch credits once per pass and
    /// dispatches the report-field flags once per pass.
    fn retain_by(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        within: impl Fn(&Candidate, f64) -> bool,
    ) {
        let sends = self
            .rule
            .sent
            .as_ref()
            .map(|sent| sent.pass(facts))
            .filter(|sends| sends.holds_any());
        match &sends {
            Some(sends) => by_names!(
                self,
                self.rule,
                retain_rows_by(
                    facts,
                    candidates,
                    kept,
                    load,
                    |row| Some(sends.counts(row)),
                    within
                )
            ),
            None => by_names!(
                self,
                self.rule,
                retain_rows_by(facts, candidates, kept, load, |_| None, within)
            ),
        }
    }

    /// In-place zero-allocation pass over `kept` preserving ascending order:
    /// - retains preferred rows that satisfy `within` if at least one does;
    /// - otherwise retains non-preferred rows if both groups are present;
    /// - otherwise leaves `kept` untouched.
    #[inline(always)]
    fn retain_rows_by<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        sent: impl Fn(&Candidate) -> Option<DispatchCounts>,
        within: impl Fn(&Candidate, f64) -> bool,
    ) {
        let asked = self.rule.asked(facts);
        let mut saw_preferred = false;
        let mut saw_other = false;
        for at in 0..kept.len() {
            let i = kept[at];
            let row = &candidates[i as usize];
            if !self.labels.prefers(row) {
                saw_other = true;
                continue;
            }
            saw_preferred = true;
            let fits = self.rule.fits_with::<RESIDENT, WAITING, KV_OR_RUNNING>(
                asked,
                facts,
                row,
                load(row),
                || sent(row),
                |used| within(row, used),
            );
            if fits {
                compact_from(kept, at, |j| {
                    let next = &candidates[j as usize];
                    self.labels.prefers(next)
                        && self.rule.fits_with::<RESIDENT, WAITING, KV_OR_RUNNING>(
                            asked,
                            facts,
                            next,
                            load(next),
                            || sent(next),
                            |used| within(next, used),
                        )
                });
                return;
            }
        }
        if saw_preferred && saw_other {
            kept.retain(|&i| !self.labels.prefers(&candidates[i as usize]));
        }
    }
}

impl Filter for PreferLabelsCap {
    fn name(&self) -> &'static str {
        PreferLabels::NAME
    }

    fn soft(&self) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        false
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn needs(&self) -> Needs {
        self.rule.needs()
    }

    /// Conservative one-row answer: any row `keep` accepts survives
    /// [`Filter::retain`], while a spilled non-preferred row's fate depends on
    /// the whole pool.
    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        self.keep_with(facts, c, c.load.as_ref())
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        self.retain_with(facts, candidates, kept, |row| row.load.as_ref());
    }
}

/// [`PreferLabelsCap`] under the view's report age limit: reports older than
/// `max_age_ms` read as absent.
#[derive(Debug)]
struct PreferLabelsCapWithin {
    inner: PreferLabelsCap,
    max_age_ms: u64,
}

impl Filter for PreferLabelsCapWithin {
    fn name(&self) -> &'static str {
        PreferLabels::NAME
    }

    fn soft(&self) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        false
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn needs(&self) -> Needs {
        self.inner.rule.needs()
    }

    /// Conservative one-row answer: any row `keep` accepts survives
    /// [`Filter::retain`], while a spilled non-preferred row's fate depends on
    /// the whole pool.
    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        let cutoff = LoadReportCutoff::new(facts.now_micros, self.max_age_ms);
        self.inner.keep_with(facts, c, cutoff.load(c))
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        let cutoff = LoadReportCutoff::new(facts.now_micros, self.max_age_ms);
        self.inner
            .retain_with(facts, candidates, kept, |row| cutoff.load(row));
    }
}

/// [`PreferLabelsCap`] where the cap rule names at least one signal in `used`,
/// as `under`, or both.
#[derive(Debug)]
struct PreferLabelsCapSignals {
    inner: PreferLabelsCap,
    signals: Box<[SignalTerm]>,
    under_signal: Option<SignalColumn>,
    max_age_ms: Option<u64>,
}

impl PreferLabelsCapSignals {
    fn new(
        labels: PreferLabels,
        rule: HasRoomRule,
        signals: Box<[SignalTerm]>,
        under_signal: Option<SignalColumn>,
        max_age_ms: Option<u64>,
    ) -> Self {
        let max_age_ms = max_age_ms.filter(|_| rule.loads);
        Self {
            inner: PreferLabelsCap { labels, rule },
            signals,
            under_signal,
            max_age_ms,
        }
    }

    fn keep_with(&self, facts: &RequestFacts<'_>, row: &Candidate, load: Option<&LoadRow>) -> bool {
        if !self.inner.labels.prefers(row) {
            return false;
        }
        by_names!(
            self.inner.rule,
            keep_row(facts, row, load, |mut used| {
                for (signal, coefficient) in &self.signals {
                    let Some(value) = signal.read(facts, row) else {
                        return false;
                    };
                    used += value * coefficient;
                }
                is_under(
                    used,
                    self.inner.rule.bound,
                    self.under_signal.as_ref(),
                    |under| under.read(facts, row),
                )
            })
        )
    }

    fn retain_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) {
        let sums = SignalSums::new(facts, &self.signals);
        let under_oldest = self
            .under_signal
            .as_ref()
            .map_or(0, |under| under.oldest(facts));
        self.inner
            .retain_by(facts, candidates, kept, load, |row, used| {
                let cells = sums.row(row);
                let (used, whole) = sums.add(used, cells);
                whole
                    && is_under(
                        used,
                        self.inner.rule.bound,
                        self.under_signal.as_ref(),
                        |under| under.among(cells?, under_oldest),
                    )
            });
    }
}

impl Filter for PreferLabelsCapSignals {
    fn name(&self) -> &'static str {
        PreferLabels::NAME
    }

    fn soft(&self) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        false
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..self.inner.rule.needs()
        }
    }

    /// Conservative one-row answer: any row `keep` accepts survives
    /// [`Filter::retain`], while a spilled non-preferred row's fate depends on
    /// the whole pool.
    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        match self.max_age_ms {
            Some(max_age_ms) => {
                let cutoff = LoadReportCutoff::new(facts.now_micros, max_age_ms);
                self.keep_with(facts, c, cutoff.load(c))
            }
            None => self.keep_with(facts, c, c.load.as_ref()),
        }
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        match self.max_age_ms {
            Some(max_age_ms) => {
                let cutoff = LoadReportCutoff::new(facts.now_micros, max_age_ms);
                self.retain_with(facts, candidates, kept, |row| cutoff.load(row));
            }
            None => self.retain_with(facts, candidates, kept, |row| row.load.as_ref()),
        }
    }
}

/// `prefer-labels` with a `borrow` rule (`busy` when `used >= at_least`,
/// `idle` when `used < under`): keeps preferred rows alone while any preferred
/// row is not confirmed busy; once every preferred row reports `used >= at_least`,
/// keeps preferred rows together with idle non-preferred rows in ascending order;
/// when no preferred row is present, keeps idle non-preferred rows or falls back
/// softly to all remaining rows.
#[derive(Debug)]
struct PreferLabelsBorrow {
    labels: PreferLabels,
    rule: HasRoomRule,
    at_least: f64,
}

impl PreferLabelsBorrow {
    fn retain_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) {
        self.retain_by(
            facts,
            candidates,
            kept,
            load,
            |_, used| used >= self.at_least,
            |_, used| used < self.rule.bound,
        );
    }

    fn retain_by(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        busy: impl Fn(&Candidate, f64) -> bool,
        idle: impl Fn(&Candidate, f64) -> bool,
    ) {
        let sends = self
            .rule
            .sent
            .as_ref()
            .map(|sent| sent.pass(facts))
            .filter(|sends| sends.holds_any());
        match &sends {
            Some(sends) => by_names!(
                self,
                self.rule,
                retain_rows_by(
                    facts,
                    candidates,
                    kept,
                    load,
                    |row| Some(sends.counts(row)),
                    busy,
                    idle
                )
            ),
            None => by_names!(
                self,
                self.rule,
                retain_rows_by(facts, candidates, kept, load, |_| None, busy, idle)
            ),
        }
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-path closure parameters mirror HasRoomRule::rows_by without boxing"
    )]
    fn retain_rows_by<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        sent: impl Fn(&Candidate) -> Option<DispatchCounts>,
        busy: impl Fn(&Candidate, f64) -> bool,
        idle: impl Fn(&Candidate, f64) -> bool,
    ) {
        let asked = self.rule.asked(facts);
        let mut saw_preferred = false;
        let mut saw_other = false;
        let mut all_preferred_busy = true;
        for &i in kept.iter() {
            let row = &candidates[i as usize];
            if !self.labels.prefers(row) {
                saw_other = true;
                if saw_preferred && !all_preferred_busy {
                    break;
                }
                continue;
            }
            saw_preferred = true;
            if all_preferred_busy {
                let is_busy = self.rule.fits_with::<RESIDENT, WAITING, KV_OR_RUNNING>(
                    asked,
                    facts,
                    row,
                    load(row),
                    || sent(row),
                    |used| busy(row, used),
                );
                if !is_busy {
                    all_preferred_busy = false;
                    if saw_other {
                        break;
                    }
                }
            }
        }
        if !saw_other {
            return;
        }
        if saw_preferred {
            if all_preferred_busy {
                kept.retain(|&i| {
                    let row = &candidates[i as usize];
                    self.labels.prefers(row)
                        || self.rule.fits_with::<RESIDENT, WAITING, KV_OR_RUNNING>(
                            asked,
                            facts,
                            row,
                            load(row),
                            || sent(row),
                            |used| idle(row, used),
                        )
                });
            } else {
                kept.retain(|&i| self.labels.prefers(&candidates[i as usize]));
            }
            return;
        }
        // Degraded: no preferred row remains. Keep idle non-preferred rows if
        // any exist, otherwise leave `kept` untouched (soft fallback).
        for at in 0..kept.len() {
            let i = kept[at];
            let row = &candidates[i as usize];
            let is_idle = self.rule.fits_with::<RESIDENT, WAITING, KV_OR_RUNNING>(
                asked,
                facts,
                row,
                load(row),
                || sent(row),
                |used| idle(row, used),
            );
            if is_idle {
                compact_from(kept, at, |j| {
                    let next = &candidates[j as usize];
                    self.rule.fits_with::<RESIDENT, WAITING, KV_OR_RUNNING>(
                        asked,
                        facts,
                        next,
                        load(next),
                        || sent(next),
                        |used| idle(next, used),
                    )
                });
                return;
            }
        }
    }
}

impl Filter for PreferLabelsBorrow {
    fn name(&self) -> &'static str {
        PreferLabels::NAME
    }

    fn soft(&self) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        false
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn needs(&self) -> Needs {
        self.rule.needs()
    }

    /// Conservative one-row answer: any row `keep` accepts survives
    /// [`Filter::retain`], while a borrowed non-preferred row's fate depends on
    /// the whole pool.
    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        self.labels.prefers(c)
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        self.retain_with(facts, candidates, kept, |row| row.load.as_ref());
    }
}

/// [`PreferLabelsBorrow`] under the view's report age limit: reports older than
/// `max_age_ms` read as absent.
#[derive(Debug)]
struct PreferLabelsBorrowWithin {
    inner: PreferLabelsBorrow,
    max_age_ms: u64,
}

impl Filter for PreferLabelsBorrowWithin {
    fn name(&self) -> &'static str {
        PreferLabels::NAME
    }

    fn soft(&self) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        false
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn needs(&self) -> Needs {
        self.inner.rule.needs()
    }

    /// Conservative one-row answer: any row `keep` accepts survives
    /// [`Filter::retain`], while a borrowed non-preferred row's fate depends on
    /// the whole pool.
    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        self.inner.labels.prefers(c)
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        let cutoff = LoadReportCutoff::new(facts.now_micros, self.max_age_ms);
        self.inner
            .retain_with(facts, candidates, kept, |row| cutoff.load(row));
    }
}

/// [`PreferLabelsBorrow`] where the borrow rule names at least one signal in
/// `used`, as `under`, or both.
#[derive(Debug)]
struct PreferLabelsBorrowSignals {
    inner: PreferLabelsBorrow,
    signals: Box<[SignalTerm]>,
    under_signal: Option<SignalColumn>,
    max_age_ms: Option<u64>,
}

impl PreferLabelsBorrowSignals {
    fn new(
        labels: PreferLabels,
        rule: HasRoomRule,
        at_least: f64,
        signals: Box<[SignalTerm]>,
        under_signal: Option<SignalColumn>,
        max_age_ms: Option<u64>,
    ) -> Self {
        let max_age_ms = max_age_ms.filter(|_| rule.loads);
        Self {
            inner: PreferLabelsBorrow {
                labels,
                rule,
                at_least,
            },
            signals,
            under_signal,
            max_age_ms,
        }
    }

    fn retain_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) {
        let sums = SignalSums::new(facts, &self.signals);
        let under_oldest = self
            .under_signal
            .as_ref()
            .map_or(0, |under| under.oldest(facts));
        self.inner.retain_by(
            facts,
            candidates,
            kept,
            load,
            |row, used| {
                let cells = sums.row(row);
                let (used, whole) = sums.add(used, cells);
                whole && used >= self.inner.at_least
            },
            |row, used| {
                let cells = sums.row(row);
                let (used, whole) = sums.add(used, cells);
                whole
                    && is_under(
                        used,
                        self.inner.rule.bound,
                        self.under_signal.as_ref(),
                        |under| under.among(cells?, under_oldest),
                    )
            },
        );
    }
}

impl Filter for PreferLabelsBorrowSignals {
    fn name(&self) -> &'static str {
        PreferLabels::NAME
    }

    fn soft(&self) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        false
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..self.inner.rule.needs()
        }
    }

    /// Conservative one-row answer: any row `keep` accepts survives
    /// [`Filter::retain`], while a borrowed non-preferred row's fate depends on
    /// the whole pool.
    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        self.inner.labels.prefers(c)
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        match self.max_age_ms {
            Some(max_age_ms) => {
                let cutoff = LoadReportCutoff::new(facts.now_micros, max_age_ms);
                self.retain_with(facts, candidates, kept, |row| cutoff.load(row));
            }
            None => self.retain_with(facts, candidates, kept, |row| row.load.as_ref()),
        }
    }
}

/// Builds an unbounded `prefer-labels` filter.
pub(crate) fn prefer_labels(with_mask: u64, without_mask: u64) -> Box<dyn Filter> {
    Box::new(PreferLabels::new(with_mask, without_mask))
}

/// Builds a `prefer-labels` filter with a `cap` rule (`used < under`),
/// choosing the plain, report-age-limited, or signal-backed runtime type
/// at validation time so non-signal rules pay zero signal overhead.
pub(crate) fn prefer_labels_capped(
    with_mask: u64,
    without_mask: u64,
    rule: HasRoomRule,
    signals: Box<[SignalTerm]>,
    under_signal: Option<SignalColumn>,
    max_age_ms: Option<u64>,
) -> Box<dyn Filter> {
    let labels = PreferLabels::new(with_mask, without_mask);
    if !signals.is_empty() || under_signal.is_some() {
        return Box::new(PreferLabelsCapSignals::new(
            labels,
            rule,
            signals,
            under_signal,
            max_age_ms,
        ));
    }
    match max_age_ms.filter(|_| rule.loads) {
        Some(max_age_ms) => Box::new(PreferLabelsCapWithin {
            inner: PreferLabelsCap { labels, rule },
            max_age_ms,
        }),
        None => Box::new(PreferLabelsCap { labels, rule }),
    }
}

/// Builds a `prefer-labels` filter with a `borrow` rule
/// (`busy` when `used >= at_least`, `idle` when `used < under`).
pub(crate) fn prefer_labels_borrowing(
    with_mask: u64,
    without_mask: u64,
    rule: HasRoomRule,
    at_least: f64,
    signals: Box<[SignalTerm]>,
    under_signal: Option<SignalColumn>,
    max_age_ms: Option<u64>,
) -> Box<dyn Filter> {
    let labels = PreferLabels::new(with_mask, without_mask);
    if !signals.is_empty() || under_signal.is_some() {
        return Box::new(PreferLabelsBorrowSignals::new(
            labels,
            rule,
            at_least,
            signals,
            under_signal,
            max_age_ms,
        ));
    }
    match max_age_ms.filter(|_| rule.loads) {
        Some(max_age_ms) => Box::new(PreferLabelsBorrowWithin {
            inner: PreferLabelsBorrow {
                labels,
                rule,
                at_least,
            },
            max_age_ms,
        }),
        None => Box::new(PreferLabelsBorrow {
            labels,
            rule,
            at_least,
        }),
    }
}
