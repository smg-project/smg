use std::{
    cell::{RefCell, RefMut},
    fmt::Debug,
};

use super::inputs::{CandidateInputs, RequestInputs};

const MAX_REUSED_COSTS_CAP: usize = 4096;

thread_local! {
    static COSTS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

struct CostsGuard<'a>(RefMut<'a, Vec<f64>>);

impl Drop for CostsGuard<'_> {
    fn drop(&mut self) {
        self.0.clear();
        if self.0.capacity() > MAX_REUSED_COSTS_CAP {
            self.0.shrink_to_fit();
        }
    }
}

fn with_costs_buffer<R>(len: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    COSTS.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.resize(len, 0.0);
            let mut guard = CostsGuard(buf);
            f(&mut guard.0)
        } else {
            let mut buf = vec![0.0; len];
            f(&mut buf)
        }
    })
}

/// Drops candidates before scoring.
pub trait WorkerFilter: Send + Sync + Debug {
    fn keep(&self, request: &RequestInputs<'_>, candidate: &CandidateInputs<'_>) -> bool;
}

/// Costs start at zero and each scorer adds its term; lower is better.
pub trait WorkerScorer: Send + Sync + Debug {
    fn score(
        &self,
        request: &RequestInputs<'_>,
        candidates: &[CandidateInputs<'_>],
        costs: &mut [f64],
    );
}

/// Pick from scored candidates.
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

    /// If tracking dispatches, release reservations beyond the router's `in_flight` count on `url`
    /// (see `LoadBalancingPolicy::reconcile_in_flight`).
    fn reconcile_in_flight(&self, _url: &str, _in_flight: usize) {}

    /// `url` left the fleet.
    fn on_worker_removed(&self, _url: &str) {}
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pick {
    /// No candidate qualifies; the host runs its miss path (expected-wait over the fleet).
    None,
    Final(usize),
    Group(Vec<usize>),
}

/// Inputs the host must gather before selection.
#[derive(Debug, Clone, Copy, Default)]
pub struct Needs {
    pub prefix_hashes: bool,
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

    /// Use only for an empty [`WorkerPicker::on_request_complete`] hook.
    pub(super) fn picker_ignores_request_complete(mut self) -> Self {
        self.picker_hears_request_complete = false;
        self
    }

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
        let mut kept: Option<Vec<usize>> = None;
        if !self.filters.is_empty() {
            for (i, candidate) in candidates.iter().enumerate() {
                let keep = self
                    .filters
                    .iter()
                    .all(|filter| filter.keep(request, candidate));
                match (&mut kept, keep) {
                    (None, true) => {}
                    (None, false) => kept = Some((0..i).collect()),
                    (Some(indices), true) => indices.push(i),
                    (Some(_), false) => {}
                }
            }
        }
        let compact: Vec<CandidateInputs<'_>>;
        let view: &[CandidateInputs<'_>] = match &kept {
            None => candidates,
            Some(indices) if indices.is_empty() => return Pick::None,
            Some(indices) => {
                compact = indices.iter().map(|&i| candidates[i].clone()).collect();
                &compact
            }
        };
        let picked = with_costs_buffer(view.len(), |costs| {
            for scorer in &self.scorers {
                scorer.score(request, view, costs);
            }
            self.picker.pick(request, view, costs)
        });
        match (kept, picked) {
            (_, Pick::None) => Pick::None,
            (None, pick) => pick,
            (Some(indices), Pick::Final(i)) => Pick::Final(indices[i]),
            (Some(indices), Pick::Group(mut group)) => {
                for slot in &mut group {
                    *slot = indices[*slot];
                }
                Pick::Group(group)
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/policies/cost/policy/tests.rs"]
mod tests;
