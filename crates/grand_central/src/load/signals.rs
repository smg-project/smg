use crate::{
    document::spec::{AcrossRanks, MAX_SIGNALS},
    engine::view::{Candidate, RequestFacts},
};

/// The largest magnitude of a signal's value, the bound of a cost rule's parameters, so a sum of
/// values times coefficients stays finite: a non-finite cost would level every other row's score.
#[cfg(feature = "in-process")]
const VALUE_MAGNITUDE_LIMIT: f64 = {
    use crate::document::spec::COST_PARAMETER_LIMIT;
    COST_PARAMETER_LIMIT
};

#[cfg(feature = "in-process")]
pub(crate) fn in_range(value: f64) -> bool {
    value.is_finite() && value.abs() <= VALUE_MAGNITUDE_LIMIT
}

/// Cells a host builds are not checked; the host holds them to finite values of magnitude at most
/// 1e15.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SignalCell {
    pub value: f64,
    pub sampled_at_micros: u64,
}

impl SignalCell {
    /// No value. The engine over worker lists and a host must write only finite values or this
    /// cell, so a read tests for this cell alone; a debug build asserts the rule on the read.
    pub const NONE: Self = Self {
        value: f64::NAN,
        sampled_at_micros: 0,
    };

    /// A cell of `value`, sampled at `sampled_at_micros`; `value` must be finite, since only
    /// [`Self::NONE`] stands for no value.
    #[inline]
    #[must_use]
    pub const fn of(value: f64, sampled_at_micros: u64) -> Self {
        Self {
            value,
            sampled_at_micros,
        }
    }

    pub fn is_none(&self) -> bool {
        self.value.is_nan()
    }
}

/// The signal cells of one decision's rows: for each row in order, one cell per signal the spec
/// declares.
#[derive(Clone, Debug, Default)]
pub struct SignalCells {
    cells: Vec<SignalCell>,
    signals: u32,
}

/// A count past [`MAX_SIGNALS`] is taken as no signal: past a `u32` a place could wrap onto another
/// row's cell.
fn counted(signals: usize) -> u32 {
    match u32::try_from(signals) {
        Ok(count) if signals <= MAX_SIGNALS => count,
        _ => 0,
    }
}

impl SignalCells {
    /// Cells a host builds itself: `cells` holds `signals` cells per row, rows in order, and each
    /// row's cells in the order of the spec's names.
    pub fn new(cells: Vec<SignalCell>, signals: usize) -> Self {
        Self {
            cells,
            signals: counted(signals),
        }
    }

    /// The count a row stays as built: a host whose new spec declares another count builds a new
    /// `SignalCells`.
    pub fn cells_mut(&mut self) -> &mut Vec<SignalCell> {
        &mut self.cells
    }

    pub(crate) fn refill(&mut self, signals: usize) -> &mut Vec<SignalCell> {
        self.cells.clear();
        self.signals = counted(signals);
        &mut self.cells
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn blank(&mut self, rows: usize, signals: usize) {
        let signals = counted(signals) as usize;
        self.refill(signals)
            .resize(rows.saturating_mul(signals), SignalCell::NONE);
    }

    /// A column past a row's cells is outside them (it would land on the next row's cell).
    #[cfg(feature = "in-process")]
    fn set(&mut self, position: u32, column: u16, cell: SignalCell) -> bool {
        let place = u64::from(position) * u64::from(self.signals) + u64::from(column);
        let held = usize::try_from(place)
            .ok()
            .filter(|_| u32::from(column) < self.signals)
            .and_then(|place| self.cells.get_mut(place));
        let Some(held) = held else {
            return false;
        };
        *held = cell;
        true
    }

    #[inline]
    fn cell(&self, position: u32, column: u16) -> Option<&SignalCell> {
        if u32::from(column) >= self.signals {
            return None;
        }
        let place = u64::from(position) * u64::from(self.signals) + u64::from(column);
        self.cells.get(usize::try_from(place).ok()?)
    }

    pub(crate) fn signals(&self) -> usize {
        self.signals as usize
    }

    pub(crate) fn row(&self, position: u32) -> Option<&[SignalCell]> {
        let start = usize::try_from(u64::from(position) * u64::from(self.signals)).ok()?;
        self.cells.get(start..start.checked_add(self.signals())?)
    }

    pub(crate) fn fits(&self, rows: usize) -> bool {
        rows.checked_mul(self.signals()) == Some(self.cells.len())
    }
}

/// The named values one load report states: one cell per signal the spec declares, in the order of
/// the spec's names, with [`SignalCell::NONE`] for a name the report does not state.
#[derive(Clone, Copy, Debug)]
pub struct ReportSignals<'a>(&'a [SignalCell]);

impl<'a> ReportSignals<'a> {
    /// No named value.
    pub const NONE: Self = Self(&[]);

    /// The values in `cells`, as one row of [`SignalCells`] stands, in the order of
    /// [`AppliedSpec::signal_columns`](crate::document::AppliedSpec::signal_columns).
    #[must_use]
    pub const fn new(cells: &'a [SignalCell]) -> Self {
        Self(cells)
    }
}

impl PartialEq for ReportSignals<'_> {
    fn eq(&self, other: &Self) -> bool {
        let same = |(ours, theirs): (&SignalCell, &SignalCell)| {
            ours.value.to_bits() == theirs.value.to_bits()
                && ours.sampled_at_micros == theirs.sampled_at_micros
        };
        self.0.len() == other.0.len() && self.0.iter().zip(other.0).all(same)
    }
}

impl Eq for ReportSignals<'_> {}

/// One declared signal, resolved: its column's number, unit, maximum age and how a report of
/// several ranks makes one row's value.
#[derive(Clone, Debug)]
pub struct SignalColumn {
    name: Box<str>,
    unit: Box<str>,
    column: u16,
    max_age_micros: u64,
    across_ranks: AcrossRanks,
}

impl SignalColumn {
    pub(crate) fn new(name: &str, unit: &str, column: u16, max_age_ms: Option<u32>) -> Self {
        Self {
            name: name.into(),
            unit: unit.into(),
            column,
            max_age_micros: max_age_ms.map_or(u64::MAX, |ms| u64::from(ms) * 1000),
            across_ranks: AcrossRanks::default(),
        }
    }

    pub(crate) fn across(mut self, across_ranks: AcrossRanks) -> Self {
        self.across_ranks = across_ranks;
        self
    }

    /// The signal's name, as the spec declares it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The unit the spec declares for the signal's values.
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// How one row's value is made where its report holds several ranks, as declared.
    pub fn across_ranks(&self) -> AcrossRanks {
        self.across_ranks
    }

    /// The signal's maximum age in microseconds, as the spec declares it (`max_age_ms`); `None`
    /// where it declares none, so a value never ages out.
    #[must_use]
    pub fn max_age_micros(&self) -> Option<u64> {
        (self.max_age_micros != u64::MAX).then_some(self.max_age_micros)
    }

    /// A value at exactly the maximum age is read, and so is a value sampled after the facts'
    /// instant.
    #[inline]
    pub fn read(&self, facts: &RequestFacts<'_>, row: &Candidate) -> Option<f64> {
        let cell = facts.signal_cells?.cell(row.position, self.column)?;
        fresh(cell, self.oldest(facts)).map(|cell| cell.value)
    }

    /// No age is tested, since a telling has no request's clock: a stage that keeps the value ages
    /// it at its decisions.
    #[inline]
    #[must_use]
    pub fn told(&self, signals: ReportSignals<'_>) -> Option<SignalCell> {
        self.held(signals.0, 0).copied()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn write(
        &self,
        cells: &mut SignalCells,
        position: u32,
        unit: &str,
        value: f64,
        sampled_at_micros: u64,
    ) -> bool {
        if self.unit() != unit || !in_range(value) {
            return false;
        }
        let cell = SignalCell {
            value,
            sampled_at_micros,
        };
        cells.set(position, self.column, cell)
    }

    #[inline]
    pub(crate) fn oldest(&self, facts: &RequestFacts<'_>) -> u64 {
        facts.now_micros.saturating_sub(self.max_age_micros)
    }

    #[inline]
    pub(crate) fn among(&self, cells: &[SignalCell], oldest: u64) -> Option<f64> {
        self.held(cells, oldest).map(|cell| cell.value)
    }

    #[inline]
    fn held<'c>(&self, cells: &'c [SignalCell], oldest: u64) -> Option<&'c SignalCell> {
        fresh(cells.get(usize::from(self.column))?, oldest)
    }
}

#[inline]
fn fresh(cell: &SignalCell, oldest: u64) -> Option<&SignalCell> {
    debug_assert!(
        cell.is_none() || cell.value.is_finite(),
        "a signal's value is finite: no source states another"
    );
    (!cell.is_none() && cell.sampled_at_micros >= oldest).then_some(cell)
}

pub(crate) fn column_named<'a>(
    signals: &'a [SignalColumn],
    name: &str,
) -> Option<&'a SignalColumn> {
    let at = signals
        .binary_search_by(|column| column.name().cmp(name))
        .ok()?;
    signals.get(at)
}

pub(crate) type SignalTerm = (SignalColumn, f64);

const SHORT_SUM: usize = 8;

#[expect(
    clippy::large_enum_variant,
    reason = "a short sum leaves the long one's room unwritten, and a box would allocate in a decision"
)]
enum OldestInstants {
    Short([u64; SHORT_SUM]),
    Long([u64; MAX_SIGNALS]),
}

impl OldestInstants {
    #[inline(always)]
    fn places<const N: usize>(facts: &RequestFacts<'_>, terms: &[SignalTerm]) -> [u64; N] {
        let mut oldest = [0; N];
        for (oldest, (signal, _)) in oldest.iter_mut().zip(terms) {
            *oldest = signal.oldest(facts);
        }
        oldest
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Short(oldest) => oldest,
            Self::Long(oldest) => oldest,
        }
    }
}

pub(crate) struct SignalSums<'a> {
    cells: Option<&'a SignalCells>,
    terms: &'a [SignalTerm],
    oldest: OldestInstants,
}

impl<'a> SignalSums<'a> {
    #[inline(always)]
    pub(crate) fn new(facts: &RequestFacts<'a>, terms: &'a [SignalTerm]) -> Self {
        debug_assert!(
            terms.len() <= MAX_SIGNALS,
            "a sum names a declared signal once"
        );
        let cells = facts.signal_cells;
        // Each size builds the whole value in its own branch: one built in either size and
        // moved behind that would copy the long sum's room for a short sum too.
        if terms.len() <= SHORT_SUM {
            let oldest = OldestInstants::Short(OldestInstants::places(facts, terms));
            Self {
                cells,
                terms,
                oldest,
            }
        } else {
            let oldest = OldestInstants::Long(OldestInstants::places(facts, terms));
            Self {
                cells,
                terms,
                oldest,
            }
        }
    }

    #[inline(always)]
    pub(crate) fn row(&self, row: &Candidate) -> Option<&'a [SignalCell]> {
        self.cells?.row(row.position)
    }

    #[inline(always)]
    pub(crate) fn add(&self, mut sum: f64, cells: Option<&[SignalCell]>) -> (f64, bool) {
        let Some(cells) = cells else {
            return (sum, self.terms.is_empty());
        };
        let mut whole = true;
        for ((signal, coefficient), &oldest) in self.terms.iter().zip(self.oldest.as_slice()) {
            match signal.among(cells, oldest) {
                Some(value) => sum += value * coefficient,
                None => whole = false,
            }
        }
        (sum, whole)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/load/signals/tests.rs"]
mod tests;
