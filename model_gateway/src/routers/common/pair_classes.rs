use smg_grand_central::engine::PartnerClasses;
use tracing::warn;

use super::pair_index::PdPairIndex;

pub(super) fn of(index: &PdPairIndex) -> PartnerClasses {
    let classes = PartnerClasses::of_worker_lists(
        &index.prefill_pool,
        &index.decode_pool,
        index.prefill.iter().zip(&index.partners),
        index.wire.runtime_specific(),
    );
    // Validated here in every build: a decision of a release build checks none.
    if let Err(clause) = classes.table().validate() {
        warn!(
            %clause,
            "The pair classes' table is not one Grand Central honours whole"
        );
    }
    if let Err(clause) = classes.first().within(&classes.table()) {
        warn!(
            %clause,
            "The pair classes' first partners do not stand within their table"
        );
    }
    classes
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/pair_classes/tests.rs"]
mod tests;
