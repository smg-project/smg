//! Registered stages can use the view's own cutoff through [`LoadReportReader`].

use crate::engine::{
    view::{Candidate, LoadReportCutoff, LoadRow},
    RequestFacts,
};

/// A spec wraps built-in stages that read reports to apply `view.max_report_age_ms`.
/// A registered stage sees raw `row.load` at any age. To share the cutoff, use the reader
/// from [`StageBuild::load_report_reader`](crate::stages::StageBuild::load_report_reader).
/// At decision time, age is `now_micros` minus `load_sampled_at_micros`. A report at the limit
/// is still visible. One microsecond older reads as absent. Without a limit all ages qualify.
///
/// ```
/// use smg_grand_central::{
///     engine::{Candidate, RequestFacts, Scorer, TieBand},
///     load::LoadReportReader,
///     stages::{StageRegistry, Lifecycle},
/// };
///
/// /// Favors the rows whose report the view still reads.
/// #[derive(Debug)]
/// struct Reported(LoadReportReader);
///
/// impl Lifecycle for Reported {}
///
/// impl Scorer for Reported {
///     fn name(&self) -> &'static str {
///         "reported"
///     }
///
///     fn score(
///         &self,
///         facts: &RequestFacts<'_>,
///         candidates: &[Candidate],
///         kept: &[u32],
///         out: &mut [f32],
///     ) -> TieBand {
///         // One pass a decision: the cutoff is worked out here, once.
///         let reports = self.0.pass(facts);
///         for (&row, score) in kept.iter().zip(out) {
///             let report = reports.of(&candidates[row as usize]);
///             *score = if report.is_some() { 1.0 } else { 0.0 };
///         }
///         TieBand::NORMALIZED
///     }
/// }
///
/// let mut stages = StageRegistry::builtin();
/// stages.scorer_with("reported", |build| Ok(Box::new(Reported(build.load_report_reader()))))?;
/// # Ok::<(), smg_grand_central::stages::StageRegistryError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct LoadReportReader {
    max_age_ms: Option<u64>,
}

impl LoadReportReader {
    pub(crate) fn new(max_age_ms: Option<u64>) -> Self {
        Self { max_age_ms }
    }

    pub(crate) fn max_age_ms(&self) -> Option<u64> {
        self.max_age_ms
    }

    /// Reuse one pass across all rows of a decision to compute the cutoff once.
    #[inline]
    pub fn pass(&self, facts: &RequestFacts<'_>) -> LoadReportPass {
        LoadReportPass {
            cutoff: self
                .max_age_ms
                .map_or(LoadReportCutoff::ANY_AGE, |max_age_ms| {
                    LoadReportCutoff::new(facts.now_micros, max_age_ms)
                }),
        }
    }

    /// For one row at a time, as in a filter. For many rows use [`Self::pass`].
    #[inline]
    pub fn read<'r>(&self, facts: &RequestFacts<'_>, row: &'r Candidate) -> Option<&'r LoadRow> {
        self.pass(facts).of(row)
    }
}

/// The shared report cutoff for one request, from [`LoadReportReader::pass`].
#[derive(Clone, Copy, Debug)]
pub struct LoadReportPass {
    cutoff: LoadReportCutoff,
}

impl LoadReportPass {
    /// Returns `None` for a missing report or one past the [`LoadReportReader`] limit.
    #[inline]
    pub fn of(self, row: &Candidate) -> Option<&LoadRow> {
        self.cutoff.load(row)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/load/load_report_reader/tests.rs"]
mod tests;
