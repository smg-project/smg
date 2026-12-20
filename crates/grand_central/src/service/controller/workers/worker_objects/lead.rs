use std::{sync::Arc, time::Instant};

use tokio::sync::watch;

use crate::{service::elector::Fence, worker_host::Lead};

/// The fence is read by the clock: past its renew deadline it admits nothing, told or not. A term
/// the fence took that the word has not told yet is no lead's.
pub(crate) struct ElectedLead {
    fence: Arc<Fence>,
    led: watch::Receiver<Option<u64>>,
}

impl ElectedLead {
    pub(crate) fn new(fence: Arc<Fence>, led: watch::Receiver<Option<u64>>) -> Self {
        Self { fence, led }
    }
}

impl Lead for ElectedLead {
    fn term(&self) -> Option<u64> {
        let told = (*self.led.borrow())?;
        (self.fence.leader_term(Instant::now()) == Some(told)).then_some(told)
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/worker_objects/lead/tests.rs"]
pub(super) mod tests;
