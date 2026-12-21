use std::cell::RefCell;

use smg_grand_central::{
    document::{PickSpec, PolicySpec, ScoreSpec},
    engine::{Candidate, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry, StageRegistryError},
};

pub const ENGINE_LOAD: &str = "engine-load";

/// Filtered ranks still load their engine, so in-flight requests are summed per
/// [`Candidate::engine`]; idle engines score `1`, the busiest kept one `0` unless all are idle.
#[derive(Debug)]
pub struct EngineLoad;

thread_local! {
    static HELD: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

impl Lifecycle for EngineLoad {}

impl Scorer for EngineLoad {
    fn name(&self) -> &'static str {
        ENGINE_LOAD
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let engine_of = |row: u32| candidates[row as usize].engine as usize;
        HELD.with_borrow_mut(|held| {
            // Every engine index is below the list's worker count, bounding the sums needed.
            let engines = candidates.iter().map(|row| row.engine as usize + 1);
            held.clear();
            held.resize(engines.max().unwrap_or(0), 0);
            for row in candidates {
                held[row.engine as usize] += facts.in_flight(row);
            }
            let most = kept.iter().map(|&row| held[engine_of(row)]).max();
            let most = most.unwrap_or(0).max(1);
            for (&row, score) in kept.iter().zip(out) {
                *score = 1.0 - held[engine_of(row)] as f32 / most as f32;
            }
        });
        TieBand::NORMALIZED
    }
}

/// The built-in stages plus [`EngineLoad`].
pub fn stages() -> Result<StageRegistry, StageRegistryError> {
    let mut stages = StageRegistry::builtin();
    stages.scorer(ENGINE_LOAD, || Box::new(EngineLoad))?;
    Ok(stages)
}

/// Appends the [`EngineLoad`] scorer to every profile of `document` and picks `best`; filters stay.
pub fn decided_by_engine_load(document: &mut PolicySpec) {
    for profile in document.profiles.values_mut() {
        profile.score.push(ScoreSpec::from(ENGINE_LOAD));
        profile.pick = PickSpec::from("best");
    }
}
