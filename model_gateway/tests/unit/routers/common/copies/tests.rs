use super::{Arc, Copies};

/// The places and the bytes that no copy to the set that a `shadow` names by `labels` holds.
pub(crate) fn free(copies: &Copies) -> (usize, usize) {
    free_of(copies, "")
}

pub(crate) fn free_of(copies: &Copies, set: &str) -> (usize, usize) {
    let set = copies.set(&Arc::from(set)).expect("a set");
    (
        set.places.available_permits(),
        set.bytes.available_permits(),
    )
}

/// Takes `places` and `bytes` as copies in flight do.
pub(crate) fn hold(copies: &Copies, places: u32, bytes: u32) -> impl Sized {
    hold_in(copies, "", places, bytes)
}

pub(crate) fn hold_in(copies: &Copies, set: &str, places: u32, bytes: u32) -> impl Sized {
    let set = copies.set(&Arc::from(set)).expect("a set");
    let held = set.places.try_acquire_many(places).expect("places");
    (held, set.bytes.try_acquire_many(bytes).expect("bytes"))
}
