use engine_zmq_adapter::{
    admin::{flush_reply_wait, PROFILE_WAIT},
    SglangProfileStart,
};
use smg_grpc_client::common_proto as common;
use tonic::{Code, Request, Status};
use tracing::warn;

use crate::servicer::Shared;

/// Finite and non-negative as the Python servicer accepts it; a zero flushes at once or refuses.
pub(crate) fn flush_timeout(timeout_s: f32) -> Result<f32, Status> {
    if !timeout_s.is_finite() || timeout_s < 0.0 {
        return Err(Status::invalid_argument(
            "timeout_s must be finite and non-negative",
        ));
    }
    Ok(timeout_s)
}

pub(crate) async fn flush_cache(
    shared: &Shared,
    request: Request<common::FlushCacheRequest>,
) -> Result<common::FlushCacheResponse, Status> {
    let timeout_s = flush_timeout(request.get_ref().timeout_s)?;
    let engine = shared.engine()?;
    let wait = flush_reply_wait(timeout_s);
    match engine.flush_cache_control(timeout_s, wait).await {
        Ok((success, message)) => Ok(common::FlushCacheResponse { success, message }),
        Err(status) if status.code() == Code::Unimplemented => Err(status),
        Err(status) if status.code() == Code::DeadlineExceeded => {
            Err(Status::deadline_exceeded(format!(
                "Flush cache timed out after {}s. The scheduler may be unresponsive or under \
                 heavy load.",
                wait.as_secs()
            )))
        }
        Err(status) => {
            warn!(error = status.message(), "FlushCache failed");
            Err(Status::internal(format!(
                "Flush cache failed: {}",
                status.message()
            )))
        }
    }
}

pub(crate) async fn start_profile(
    shared: &Shared,
    request: common::StartProfileRequest,
) -> Result<common::ProfileResponse, Status> {
    let engine = shared.engine()?;
    profile(
        engine
            .profile_control(
                Some(SglangProfileStart::from_request(request)),
                PROFILE_WAIT,
            )
            .await,
        "Start profiling",
    )
}

pub(crate) async fn stop_profile(shared: &Shared) -> Result<common::ProfileResponse, Status> {
    let engine = shared.engine()?;
    profile(
        engine.profile_control(None, PROFILE_WAIT).await,
        "Stop profiling",
    )
}

fn profile(
    result: Result<(bool, String), Status>,
    op_name: &str,
) -> Result<common::ProfileResponse, Status> {
    match result {
        Ok((success, message)) => Ok(common::ProfileResponse { success, message }),
        Err(status) if status.code() == Code::Unimplemented => Err(status),
        Err(status) if status.code() == Code::DeadlineExceeded => Err(Status::deadline_exceeded(
            format!("{op_name} timed out after {}s", PROFILE_WAIT.as_secs()),
        )),
        Err(status) => {
            warn!(error = status.message(), "{op_name} failed");
            Err(Status::internal(format!(
                "{op_name} failed: {}",
                status.message()
            )))
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/admin/tests.rs"]
mod tests;
