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

pub(crate) fn copy_tree_chars(copies: &Copies, model: &str) -> usize {
    copies.trees.get().map_or(0, |trees| {
        trees
            .string_tree(model)
            .get_tenant_char_count()
            .values()
            .sum()
    })
}
