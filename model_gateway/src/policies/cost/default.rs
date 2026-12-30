use super::{
    inputs::{CandidateInputs, RequestInputs},
    policy::{Needs, Pick, WorkerFilter, WorkerPicker, WorkerScorer, WorkerSelectionPolicy},
    softmax::sample_by_score_temperature,
};

pub const POLICY_NAME: &str = "cache-aware-default";

#[derive(Debug)]
struct PositiveOverlap;

impl WorkerFilter for PositiveOverlap {
    fn keep(&self, _request: &RequestInputs<'_>, candidate: &CandidateInputs<'_>) -> bool {
        candidate.effective_score > 0.0
    }
}

/// Cost is the negated affinity, so the generic "lowest cost" reading of the costs agrees with
/// the picker below (which ranks on the score directly to keep the draw byte-identical).
#[derive(Debug)]
struct NegatedAffinity;

impl WorkerScorer for NegatedAffinity {
    fn score(
        &self,
        _request: &RequestInputs<'_>,
        candidates: &[CandidateInputs<'_>],
        costs: &mut [f64],
    ) {
        for (candidate, cost) in candidates.iter().zip(costs) {
            *cost += -candidate.effective_score;
        }
    }
}

#[derive(Debug)]
struct AffinityGroupPicker {
    temperature: f32,
}

impl WorkerPicker for AffinityGroupPicker {
    fn pick(
        &self,
        _request: &RequestInputs<'_>,
        candidates: &[CandidateInputs<'_>],
        _costs: &[f64],
    ) -> Pick {
        if candidates.is_empty() {
            return Pick::None;
        }
        let scores: Vec<f64> = candidates.iter().map(|c| c.effective_score).collect();
        let selected = if self.temperature > 0.0 {
            sample_by_score_temperature(&scores, self.temperature)
        } else {
            scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
        };
        let Some(selected) = selected else {
            return Pick::None;
        };
        let selected_score = scores[selected];
        Pick::Group(
            (0..scores.len())
                .filter(|&i| scores[i] == selected_score)
                .collect(),
        )
    }
}

pub(super) fn policy(temperature: f32) -> WorkerSelectionPolicy {
    WorkerSelectionPolicy::new(
        POLICY_NAME,
        Needs::default(),
        vec![Box::new(PositiveOverlap)],
        vec![Box::new(NegatedAffinity)],
        Box::new(AffinityGroupPicker { temperature }),
    )
    // `AffinityGroupPicker` books nothing: its `on_request_complete` is the trait's empty default.
    .picker_ignores_request_complete()
}
