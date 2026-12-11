//! Why the host's own engine placed a request its controller did not: the
//! reason an asked call gives, which the count of such requests is kept
//! under (`smg_policy_placed_without_controller_total`).

use smg_worker::registry::Generation;

use super::{Asked, ByHost};

impl<G: Generation> Asked<'_, G> {
    /// Why the host's engine places the request: `None` where an answer came.
    #[must_use]
    pub fn by_host(&self) -> Option<ByHost> {
        let (cause, _) = self.answer.as_ref().err()?;
        Some(ByHost::of(cause.as_ref()))
    }
}
