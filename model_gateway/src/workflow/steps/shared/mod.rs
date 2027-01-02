mod activate;
mod register;
mod update_policies;

use std::sync::Arc;

pub use activate::ActivateWorkersStep;
pub(crate) use activate::ACTIVATE_WORKERS_STEP;
#[cfg(test)]
pub(crate) use register::registration_hold;
pub(crate) use register::{between_batches, let_go_unserved, REGISTER_WORKERS_STEP};
pub use register::{registered_entries, registered_in, RegisterWorkersStep};
use smg_worker::identity::basic::Worker;
pub use update_policies::UpdatePoliciesStep;
pub(crate) use update_policies::{
    follow_spec, retire_unstarted_stalls, start_kv_stream, sync_pd_runtime, RetireUnstartedStalls,
};

pub type WorkerList = Vec<Arc<dyn Worker>>;
