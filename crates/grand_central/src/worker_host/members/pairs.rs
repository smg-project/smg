use std::sync::OnceLock;

use super::Cut;
use crate::{
    document::spec::Pairing,
    engine::{PairAdmission, PartnerClasses},
};

#[derive(Debug, Default)]
pub(super) struct PairSets([OnceLock<PartnerClasses>; 3]);

const fn place(mode: Pairing) -> usize {
    match mode {
        Pairing::Off => 0,
        Pairing::Lenient => 1,
        Pairing::Strict => 2,
    }
}

impl Cut {
    pub(in crate::worker_host) fn pair_classes(
        &self,
        mode: Pairing,
        derive: impl FnOnce() -> PartnerClasses,
    ) -> &PartnerClasses {
        self.pairs.0[place(mode)].get_or_init(derive)
    }
}

/// A controller knows no gateway admission window, so it reads both bits open; the asking gateway
/// gates capacity at its own commit.
#[derive(Clone, Copy, Debug, Default)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct OpenAdmission;

impl PairAdmission for OpenAdmission {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }

    fn open_sides(&self) -> (bool, bool) {
        (true, true)
    }
}
