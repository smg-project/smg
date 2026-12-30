//! In-process calls over the policy document and the store it runs on; without a spec store, an
//! enforce, an audit and a rollback are refused.

mod answers;
pub(crate) mod audit;
mod document_manager;
pub(crate) mod reader;
#[cfg(feature = "controller")]
pub(crate) mod snapshot;
#[cfg(feature = "in-process")]
pub(crate) mod spec_file;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) mod spec_store;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
#[path = "no_spec_store.rs"]
pub(crate) mod spec_store;
#[cfg(test)]
#[path = "../../../tests/unit/document/operator/test_support.rs"]
pub(crate) mod test_support;
mod turn;

#[cfg(all(test, feature = "controller"))]
pub(crate) use answers::Stored;
pub use answers::{
    ApplyCounts, ApplyOutcome, Document, DryRun, EnforceOutcome, EnforceRefused, NeedsRow, NotHeld,
    OnFile, SpecRejected, Status,
};
#[cfg(feature = "follower")]
pub(crate) use document_manager::pushed_against;
#[cfg(feature = "controller")]
pub(crate) use document_manager::{above, Checked, Entered, FollowerTurn, Held, Line, Preparing};
pub use document_manager::{dry_run_against, DocumentManager};
#[cfg(feature = "controller")]
pub(crate) use reader::over_bound;
pub use reader::{Format, MAX_DOCUMENT_BYTES};
#[cfg(feature = "in-process")]
pub use spec_file::SpecFileWatch;
pub use turn::SerialTurn;
