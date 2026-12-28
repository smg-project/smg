use std::collections::BTreeSet;

use smg_grand_central::engine::WorkerId;

pub fn filled(ids: &[WorkerId], model: &str) {
    let distinct: BTreeSet<WorkerId> = ids.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        ids.len(),
        "the fill of {model} names a member twice"
    );
}
