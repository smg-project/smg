use super::Copies;

/// The places and the bytes that no copy holds.
pub(crate) fn free(copies: &Copies) -> (usize, usize) {
    let (places, bytes) = (&copies.places, &copies.bytes);
    (places.available_permits(), bytes.available_permits())
}

/// Takes `places` and `bytes` as copies in flight do.
pub(crate) fn hold(copies: &'static Copies, places: u32, bytes: u32) -> impl Sized {
    let held = copies.places.try_acquire_many(places).expect("places");
    (held, copies.bytes.try_acquire_many(bytes).expect("bytes"))
}
