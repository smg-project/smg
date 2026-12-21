//! Cost-function worker selection: a pipeline of filters, additive cost scorers and one picker,
//! registered by name.

pub mod accounting;
pub mod catalog;
pub mod inputs;
pub mod policy;
pub mod softmax;

mod default;

#[cfg(test)]
#[path = "../../../tests/unit/policies/cost/sim_tests.rs"]
mod sim_tests;

pub use accounting::OptimisticAccounting;
pub use catalog::{build, default_policy, CatalogError, DEFAULT_POLICY, POLICY_NAMES};
pub use inputs::{CandidateInputs, RequestInputs};
pub use policy::{Needs, Pick, WorkerFilter, WorkerPicker, WorkerScorer, WorkerSelectionPolicy};
