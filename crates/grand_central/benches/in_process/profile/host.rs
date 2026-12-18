//! The `_hinted` cells in `host_` and `pair_host_` use stages from "A stage with parameters"
//! in `docs/extending.md`. Compare each cell and its unsuffixed twin against the preset alone.
//!
//! - The hinted scorer and filter read each row independently (`row_wise`). The hinted
//!   picker takes the best of all supplied rows in order (`takes_best`).
//! - The twin uses [`Silent`]. Both hints default to false. One missing hint makes the
//!   profile read every worker's row.
//! - The example scorer and picker also declare that late reports cannot make them refuse
//!   a request. The controller reads `refuses_by_reports`, but these benchmarks do not.
//!
//! [`OwnsHead`] separately measures keyed placement by a host scorer in place of the ring scorer.

use serde::Deserialize;
use serde_json::json;
use smg_grand_central::{
    document::{FilterSpec, Needs, PickSpec, PolicySpec, ProfileSpec, ScoreSpec, ScoreStage},
    engine::{
        Candidate, Constraints, Filter, Picker, RequestFacts, Scorer, Targets, TieBand, WorkerId,
        MAX_TARGETS,
    },
    stages::{Best, Lifecycle, StageRegistry},
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreferWorker {
    preferred: u64,
}

impl Lifecycle for PreferWorker {}

impl Scorer for PreferWorker {
    fn name(&self) -> &'static str {
        "prefer-worker"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (&row, score) in kept.iter().zip(out) {
            *score = if candidates[row as usize].id.0 == self.preferred {
                1.0
            } else {
                0.0
            };
        }
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }
}

/// The example filter assumes eight request slots per worker.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MinFree {
    slots: u32,
}

impl Filter for MinFree {
    fn name(&self) -> &'static str {
        "min-free"
    }

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        facts.in_flight(candidate).saturating_add(self.slots) <= 8
    }

    fn row_wise(&self) -> bool {
        true
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PastFirst {
    rows: u32,
}

impl Lifecycle for PastFirst {}

impl Picker for PastFirst {
    fn name(&self) -> &'static str {
        "past-first"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let from = (self.rows as usize).min(kept.len());
        Best.pick(facts, candidates, &kept[from..], &scores[from..], band, out);
    }

    fn takes_best(&self) -> bool {
        self.rows == 0
    }

    /// It declines only where it passes over every row, and reads no report.
    fn refuses_by_reports(&self) -> bool {
        false
    }
}

/// Leave [`Scorer::own_by_place_most`] at its default to measure how the engine reaches
/// a host's [`Scorer::own_by_place`] implementation without passing it the caller's bound.
#[derive(Debug)]
struct OwnsHead;

impl Lifecycle for OwnsHead {}

impl Scorer for OwnsHead {
    fn name(&self) -> &'static str {
        OWNER
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (&row, score) in kept.iter().zip(out) {
            *score = 1.0 / (1.0 + candidates[row as usize].position as f32);
        }
        TieBand::NORMALIZED
    }

    fn owns(&self) -> bool {
        true
    }

    /// The keyed entry consults the owning scorer when its profile needs the host's ring.
    fn needs(&self) -> Needs {
        Needs::NONE.with_ring()
    }

    fn own_by_place(
        &self,
        _: &RequestFacts<'_>,
        rows: usize,
        _: &dyn Fn(WorkerId) -> Option<u32>,
        keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        let mut kept = 0;
        for place in 0..rows as u32 {
            kept += usize::from(keep(place));
            if kept == MAX_TARGETS {
                break;
            }
        }
        kept
    }
}

/// Delegate the stage's work under a second name but keep the trait defaults for its hints.
#[derive(Debug)]
struct Silent<S>(&'static str, S);

impl Lifecycle for Silent<PreferWorker> {}

impl Scorer for Silent<PreferWorker> {
    fn name(&self) -> &'static str {
        self.0
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.1.score(facts, candidates, kept, out)
    }
}

impl Filter for Silent<MinFree> {
    fn name(&self) -> &'static str {
        self.0
    }

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, cx: &Constraints<'_>) -> bool {
        self.1.keep(facts, candidate, cx)
    }
}

impl Lifecycle for Silent<PastFirst> {}

impl Picker for Silent<PastFirst> {
    fn name(&self) -> &'static str {
        self.0
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        self.1.pick(facts, candidates, kept, scores, band, out);
    }
}

pub(super) const SCORER: &str = "prefer-worker";
pub(super) const SILENT_SCORER: &str = "prefer-worker-silent";
pub(super) const FILTER: &str = "min-free";
pub(super) const SILENT_FILTER: &str = "min-free-silent";
pub(super) const PICKER: &str = "past-first";
pub(super) const SILENT_PICKER: &str = "past-first-silent";
const OWNER: &str = "owns-head";

/// The host can still match labels and honor a pair's first canary decision.
pub(super) fn catalog() -> StageRegistry {
    let mut stages = super::labelled::catalog();
    let added = stages
        .scorer_with(SCORER, |build| {
            Ok(Box::new(build.params::<PreferWorker>()?))
        })
        .and_then(|stages| {
            stages.scorer_with(SILENT_SCORER, |build| {
                Ok(Box::new(Silent(
                    SILENT_SCORER,
                    build.params::<PreferWorker>()?,
                )))
            })
        })
        .and_then(|stages| {
            stages.filter_with(FILTER, |build| Ok(Box::new(build.params::<MinFree>()?)))
        })
        .and_then(|stages| {
            stages.filter_with(SILENT_FILTER, |build| {
                Ok(Box::new(Silent(SILENT_FILTER, build.params::<MinFree>()?)))
            })
        })
        .and_then(|stages| {
            stages.picker_with(PICKER, |build| Ok(Box::new(build.params::<PastFirst>()?)))
        })
        .and_then(|stages| {
            stages.picker_with(SILENT_PICKER, |build| {
                Ok(Box::new(Silent(
                    SILENT_PICKER,
                    build.params::<PastFirst>()?,
                )))
            })
        })
        .and_then(|stages| stages.scorer(OWNER, || Box::new(OwnsHead)));
    added.expect("seven free names");
    stages
}

/// A host scorer or picker means the ring no longer decides the pick alone.
fn drop_session_exception(profile: &mut ProfileSpec) {
    if let [ScoreSpec::Params(ScoreStage::ConsistentHash(ring))] = &mut profile.score[..] {
        ring.session_key_keeps_overloaded_owner = None;
    }
}

/// Omitting the weight gives this benchmark's scorer the default weight of one.
pub(super) fn scorer(mut document: PolicySpec, name: &str) -> PolicySpec {
    for profile in document.profiles.values_mut() {
        drop_session_exception(profile);
        profile.score.push(ScoreSpec::Added {
            name: name.to_owned(),
            written: json!({ "preferred": 89 }),
        });
    }
    document
}

pub(super) fn filter(mut document: PolicySpec, name: &str) -> PolicySpec {
    for profile in document.profiles.values_mut() {
        profile.filter.push(FilterSpec::Added {
            name: name.to_owned(),
            written: json!({ "slots": 2 }),
        });
    }
    document
}

/// Skipping zero rows gives the same picks as `best`.
pub(super) fn picker(mut document: PolicySpec, name: &str) -> PolicySpec {
    for profile in document.profiles.values_mut() {
        drop_session_exception(profile);
        profile.pick = PickSpec::Added {
            name: name.to_owned(),
            written: json!({ "rows": 0 }),
        };
    }
    document
}

pub(super) fn owner(mut document: PolicySpec) -> PolicySpec {
    for profile in document.profiles.values_mut() {
        profile.score = vec![ScoreSpec::Name(OWNER.to_owned())];
    }
    document
}
