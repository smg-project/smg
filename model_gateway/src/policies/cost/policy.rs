//! The filter / score / pick pipeline and its result.

use std::fmt::Debug;

use super::inputs::{CandidateInputs, RequestInputs};

/// Drops candidates before scoring. Every filter must keep a candidate for it to be scored.
pub trait WorkerFilter: Send + Sync + Debug {
    fn keep(&self, request: &RequestInputs<'_>, candidate: &CandidateInputs<'_>) -> bool;
}

/// Costs start at zero and each scorer adds its term. Lower is better. Scorers see
/// all surviving candidates together so they can normalize against the fleet.
pub trait WorkerScorer: Send + Sync + Debug {
    fn score(
        &self,
        request: &RequestInputs<'_>,
        candidates: &[CandidateInputs<'_>],
        costs: &mut [f64],
    );
}

/// Pick from scored candidates. Pickers may track size-weighted reservations until
/// completion. The notification hooks default to no-ops.
pub trait WorkerPicker: Send + Sync + Debug {
    fn pick(
        &self,
        request: &RequestInputs<'_>,
        candidates: &[CandidateInputs<'_>],
        costs: &[f64],
    ) -> Pick;

    /// A pick may never become a dispatch. Reserve here after the host's gate and credit.
    fn on_dispatch(&self, _request: &RequestInputs<'_>, _candidate: &CandidateInputs<'_>) {}

    /// A request on `url` finished, successfully or not.
    fn on_request_complete(&self, _url: &str) {}

    /// If tracking dispatches, release reservations beyond the router's `in_flight` count
    /// on `url` (see `LoadBalancingPolicy::reconcile_in_flight`).
    fn reconcile_in_flight(&self, _url: &str, _in_flight: usize) {}

    /// `url` left the fleet.
    fn on_worker_removed(&self, _url: &str) {}
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pick {
    /// No candidate qualifies; the host runs its miss path (expected-wait over the fleet).
    None,
    /// One worker. The host credits it and dispatches.
    Final(usize),
    /// The host resolves this affinity group with its pressure gate and expected-wait selector.
    Group(Vec<usize>),
}

/// Inputs the host must gather before selection. The default policy needs neither.
#[derive(Debug, Clone, Copy, Default)]
pub struct Needs {
    /// Chain hashes of the prompt's blocks (`RequestInputs::prefix_hashes`).
    pub prefix_hashes: bool,
    /// Every eligible worker, not only those with a positive overlap.
    pub all_workers: bool,
}

#[derive(Debug)]
pub struct WorkerSelectionPolicy {
    name: &'static str,
    needs: Needs,
    filters: Vec<Box<dyn WorkerFilter>>,
    scorers: Vec<Box<dyn WorkerScorer>>,
    picker: Box<dyn WorkerPicker>,
    picker_hears_request_complete: bool,
}

impl WorkerSelectionPolicy {
    pub fn new(
        name: &'static str,
        needs: Needs,
        filters: Vec<Box<dyn WorkerFilter>>,
        scorers: Vec<Box<dyn WorkerScorer>>,
        picker: Box<dyn WorkerPicker>,
    ) -> Self {
        Self {
            name,
            needs,
            filters,
            scorers,
            picker,
            picker_hears_request_complete: true,
        }
    }

    /// Use only for an empty [`WorkerPicker::on_request_complete`] hook. A host with no
    /// bookings of its own then needs no completion notifications.
    pub(super) fn picker_ignores_request_complete(mut self) -> Self {
        self.picker_hears_request_complete = false;
        self
    }

    /// True for the policy's lifetime unless built with `picker_ignores_request_complete`.
    pub(crate) fn hears_request_complete(&self) -> bool {
        self.picker_hears_request_complete
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn needs(&self) -> Needs {
        self.needs
    }

    pub fn on_dispatch(&self, request: &RequestInputs<'_>, candidate: &CandidateInputs<'_>) {
        self.picker.on_dispatch(request, candidate);
    }

    pub fn on_request_complete(&self, url: &str) {
        self.picker.on_request_complete(url);
    }

    pub fn reconcile_in_flight(&self, url: &str, in_flight: usize) {
        self.picker.reconcile_in_flight(url, in_flight);
    }

    pub fn on_worker_removed(&self, url: &str) {
        self.picker.on_worker_removed(url);
    }

    /// [`Pick`] indices refer to the caller's original slice even after filtering.
    pub fn select(&self, request: &RequestInputs<'_>, candidates: &[CandidateInputs<'_>]) -> Pick {
        if candidates.is_empty() {
            return Pick::None;
        }
        let kept: Vec<usize> = (0..candidates.len())
            .filter(|&i| {
                self.filters
                    .iter()
                    .all(|filter| filter.keep(request, &candidates[i]))
            })
            .collect();
        if kept.is_empty() {
            return Pick::None;
        }
        let compact: Vec<CandidateInputs<'_>>;
        let view: &[CandidateInputs<'_>] = if kept.len() == candidates.len() {
            candidates
        } else {
            compact = kept.iter().map(|&i| candidates[i].clone()).collect();
            &compact
        };
        let mut costs = vec![0.0f64; view.len()];
        for scorer in &self.scorers {
            scorer.score(request, view, &mut costs);
        }
        match self.picker.pick(request, view, &costs) {
            Pick::None => Pick::None,
            Pick::Final(i) => Pick::Final(kept[i]),
            Pick::Group(group) => Pick::Group(group.into_iter().map(|i| kept[i]).collect()),
        }
    }
}
