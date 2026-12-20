use super::Loaded;
use crate::engine::view::Phase;

impl Loaded<'_, '_> {
    /// A request that no binding matches stands alone too: over a list it is declined by name, over
    /// none it is decided over no worker.
    #[inline]
    pub(super) fn stands_alone(self, model: &str, phase: Phase) -> bool {
        phase == Phase::Single || !self.pairs(model, phase)
    }

    #[cold]
    fn pairs(self, model: &str, phase: Phase) -> bool {
        self.document.spec.engine().pairs(model, phase)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/stands_alone/tests.rs"]
mod tests;
