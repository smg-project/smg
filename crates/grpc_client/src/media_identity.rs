//! The identity of a multimodal batch without its pixels, for the side of a disaggregated request
//! that did not run the preprocessing.

use std::collections::HashMap;

pub mod sglang;
mod vllm;

/// The Python servicer's `GRID_KEYS` mirrors this list.
pub const GRID_KEYS: [&str; 4] = [
    "image_grid_thw",
    "video_grid_thw",
    "second_per_grid_ts",
    "video_second_per_grid",
];

const _: () = assert!(GRID_KEYS.len() <= u8::BITS as usize);

fn grid_index(key: &str) -> Option<usize> {
    GRID_KEYS.iter().position(|&grid| grid == key)
}

/// A wire's multimodal batch message, which [`identity`] reads and writes the identity back into.
pub trait Batch: Sized {
    /// Whether the batch carries the hashes an identity is keyed by.
    fn hashed(&self) -> bool;

    /// Whether the tensor under `key` has a payload a side without the pixels' storage can read.
    fn readable(&self, key: &str) -> bool;

    /// The key of the sizes tensor that slices the flat tensor under `key` per item; `None` when
    /// that tensor is not flat.
    fn sizes_key(&self, key: &str) -> Option<&str>;

    /// The batch without its pixels: its hashes, placeholders, token id and modality as they are,
    /// its tensors and key lists cut to `kept`.
    fn without_pixels(&self, kept: &Kept) -> Self;
}

/// The tensors an identity keeps: their keys, and the flat keys among them with their sizes keys.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Kept {
    grid_mask: u8,
    flat_keys: HashMap<String, String>,
}

impl Kept {
    /// Whether the tensor under `key` rides with the identity.
    pub fn has(&self, key: &str) -> bool {
        if let Some(i) = grid_index(key) {
            return self.grid_mask & (1 << i) != 0;
        }
        self.flat_keys.values().any(|sizes| sizes == key)
    }

    /// The flat keys that ride, each with its sizes key.
    pub fn flat_keys(&self) -> &HashMap<String, String> {
        &self.flat_keys
    }
}

/// The batch without its pixels, keeping the M-RoPE grid tensors readable without them; `None` when
/// the batch carries no hashes.
pub fn identity<B: Batch>(batch: &B) -> Option<B> {
    if !batch.hashed() {
        return None;
    }
    let mut kept = Kept::default();
    for (i, key) in GRID_KEYS.into_iter().enumerate() {
        if !batch.readable(key) {
            continue;
        }
        match batch.sizes_key(key) {
            None => {
                kept.grid_mask |= 1 << i;
            }
            Some(sizes_key) if batch.readable(sizes_key) => {
                kept.grid_mask |= 1 << i;
                if let Some(sizes_idx) = grid_index(sizes_key) {
                    kept.grid_mask |= 1 << sizes_idx;
                }
                kept.flat_keys
                    .insert(key.to_string(), sizes_key.to_string());
            }
            Some(sizes_key) => tracing::warn!(
                grid_key = key,
                sizes_key,
                "dropping a grid tensor from the media identity: its sizes tensor is not readable without the pixels"
            ),
        }
    }
    Some(batch.without_pixels(&kept))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default, Clone)]
    struct View {
        hashed: bool,
        tensors: HashMap<&'static str, bool>,
        flat_keys: HashMap<&'static str, &'static str>,
        kept: Option<Kept>,
    }

    impl Batch for View {
        fn hashed(&self) -> bool {
            self.hashed
        }

        fn readable(&self, key: &str) -> bool {
            self.tensors.get(key).copied().unwrap_or(false)
        }

        fn sizes_key(&self, key: &str) -> Option<&str> {
            self.flat_keys.get(key).copied()
        }

        fn without_pixels(&self, kept: &Kept) -> Self {
            View {
                kept: Some(kept.clone()),
                ..Default::default()
            }
        }
    }

    fn view(tensors: &[(&'static str, bool)], flat_keys: &[(&'static str, &'static str)]) -> View {
        View {
            hashed: true,
            tensors: tensors.iter().copied().collect(),
            flat_keys: flat_keys.iter().copied().collect(),
            kept: None,
        }
    }

    fn kept_of(view: &View) -> Kept {
        identity(view)
            .expect("an identity")
            .kept
            .expect("the kept tensors")
    }

    fn keys(kept: &Kept) -> Vec<&str> {
        let mut keys: Vec<&str> = GRID_KEYS
            .into_iter()
            .filter(|key| kept.has(key))
            .chain(
                kept.flat_keys()
                    .values()
                    .map(String::as_str)
                    .filter(|key| grid_index(key).is_none()),
            )
            .collect();
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    #[test]
    fn the_readable_grids_ride_alone() {
        let kept = kept_of(&view(
            &[
                ("image_grid_thw", true),
                ("video_grid_thw", false),
                ("patches_per_image", true),
            ],
            &[],
        ));
        assert_eq!(keys(&kept), ["image_grid_thw"]);
        assert!(kept.flat_keys().is_empty());
    }

    #[test]
    fn a_flat_grid_rides_with_its_readable_sizes() {
        let flat = [("image_grid_thw", "grid_sizes")];
        let kept = kept_of(&view(
            &[("image_grid_thw", true), ("grid_sizes", true)],
            &flat,
        ));
        assert_eq!(keys(&kept), ["grid_sizes", "image_grid_thw"]);
        assert_eq!(
            kept.flat_keys().get("image_grid_thw").map(String::as_str),
            Some("grid_sizes")
        );

        let kept = kept_of(&view(
            &[("image_grid_thw", true), ("grid_sizes", false)],
            &flat,
        ));
        assert!(keys(&kept).is_empty());
        assert!(kept.flat_keys().is_empty());
    }

    #[test]
    fn a_hash_less_batch_has_no_identity() {
        let mut hash_less = view(&[("image_grid_thw", true)], &[]);
        hash_less.hashed = false;
        assert!(identity(&hash_less).is_none());
    }

    #[test]
    fn all_non_flat_grid_subsets_preserve_has_and_equality() {
        let mut built = Vec::with_capacity(16);
        for mask in 0u8..16 {
            let mut tensors: Vec<(&'static str, bool)> = GRID_KEYS
                .into_iter()
                .enumerate()
                .map(|(i, key)| (key, mask & (1 << i) != 0))
                .collect();
            tensors.push(("pixel_values", true));
            tensors.push(("patches_per_image", false));

            let kept = kept_of(&view(&tensors, &[]));
            let mut expected: Vec<&str> = GRID_KEYS
                .into_iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, key)| key)
                .collect();
            expected.sort_unstable();

            assert_eq!(keys(&kept), expected, "mask={mask:#06b}");
            for (i, key) in GRID_KEYS.into_iter().enumerate() {
                assert_eq!(
                    kept.has(key),
                    mask & (1 << i) != 0,
                    "mask={mask:#06b} {key}"
                );
            }
            for unknown in [
                "pixel_values",
                "patches_per_image",
                "",
                "image_grid_thw_extra",
            ] {
                assert!(!kept.has(unknown), "mask={mask:#06b} {unknown}");
            }
            assert!(kept.flat_keys().is_empty());
            assert_eq!(kept, kept.clone());
            if mask == 0 {
                assert_eq!(kept, Kept::default());
            }
            built.push(kept);
        }
        for (a, ka) in built.iter().enumerate() {
            for (b, kb) in built.iter().enumerate() {
                assert_eq!(ka == kb, a == b);
            }
        }
    }

    #[test]
    fn flat_grids_preserve_distinct_shared_mixed_and_unreadable_sizes() {
        let size_names = ["s0", "s1", "s2", "s3"];
        for (i, key) in GRID_KEYS.into_iter().enumerate() {
            let sizes = size_names[i];
            let kept = kept_of(&view(&[(key, true), (sizes, true)], &[(key, sizes)]));
            assert!(kept.has(key));
            assert!(kept.has(sizes));
            assert!(!kept.has("unrelated"));
            for (j, other) in GRID_KEYS.into_iter().enumerate() {
                assert_eq!(kept.has(other), i == j);
            }
            assert_eq!(kept.flat_keys().get(key).map(String::as_str), Some(sizes));
            assert_eq!(kept.flat_keys().len(), 1);
        }

        let shared = kept_of(&view(
            &[
                (GRID_KEYS[0], true),
                (GRID_KEYS[1], true),
                ("shared_sizes", true),
            ],
            &[
                (GRID_KEYS[0], "shared_sizes"),
                (GRID_KEYS[1], "shared_sizes"),
            ],
        ));
        assert_eq!(
            keys(&shared),
            ["image_grid_thw", "shared_sizes", "video_grid_thw"]
        );
        assert!(shared.has("shared_sizes"));
        assert!(!shared.has("other"));
        assert_eq!(shared.flat_keys().len(), 2);

        let mixed = kept_of(&view(
            &[
                (GRID_KEYS[0], true),
                (GRID_KEYS[1], true),
                ("v_sizes", true),
                (GRID_KEYS[2], true),
                ("missing_sizes", false),
                (GRID_KEYS[3], false),
            ],
            &[(GRID_KEYS[1], "v_sizes"), (GRID_KEYS[2], "missing_sizes")],
        ));
        assert_eq!(
            keys(&mixed),
            ["image_grid_thw", "v_sizes", "video_grid_thw"]
        );
        assert!(!mixed.has(GRID_KEYS[2]));
        assert!(!mixed.has("missing_sizes"));
        assert!(!mixed.has(GRID_KEYS[3]));
        assert_eq!(
            mixed.flat_keys().get(GRID_KEYS[1]).map(String::as_str),
            Some("v_sizes")
        );
        assert_eq!(mixed.flat_keys().len(), 1);
    }

    #[test]
    fn sizes_key_colliding_with_grid_key_preserves_set_and_equality_parity() {
        let dropped_second = kept_of(&view(
            &[
                (GRID_KEYS[0], true),
                (GRID_KEYS[1], true),
                ("missing", false),
            ],
            &[(GRID_KEYS[0], GRID_KEYS[1]), (GRID_KEYS[1], "missing")],
        ));
        let non_flat_second = kept_of(&view(
            &[(GRID_KEYS[0], true), (GRID_KEYS[1], true)],
            &[(GRID_KEYS[0], GRID_KEYS[1])],
        ));
        assert_eq!(dropped_second, non_flat_second);
        for kept in [&dropped_second, &non_flat_second] {
            assert!(kept.has(GRID_KEYS[0]));
            assert!(kept.has(GRID_KEYS[1]));
            assert!(!kept.has("missing"));
            assert!(!kept.has(GRID_KEYS[2]));
            assert_eq!(keys(kept), [GRID_KEYS[0], GRID_KEYS[1]]);
        }

        let chained_flat = kept_of(&view(
            &[
                (GRID_KEYS[0], true),
                (GRID_KEYS[1], true),
                ("other_sizes", true),
            ],
            &[(GRID_KEYS[0], GRID_KEYS[1]), (GRID_KEYS[1], "other_sizes")],
        ));
        assert!(chained_flat.has(GRID_KEYS[0]));
        assert!(chained_flat.has(GRID_KEYS[1]));
        assert!(chained_flat.has("other_sizes"));
        assert_eq!(
            keys(&chained_flat),
            ["image_grid_thw", "other_sizes", "video_grid_thw"]
        );

        let reverse_collision = kept_of(&view(
            &[(GRID_KEYS[0], true), (GRID_KEYS[1], true)],
            &[(GRID_KEYS[1], GRID_KEYS[0])],
        ));
        assert!(reverse_collision.has(GRID_KEYS[0]));
        assert!(reverse_collision.has(GRID_KEYS[1]));
        assert_eq!(keys(&reverse_collision), [GRID_KEYS[0], GRID_KEYS[1]]);
    }
}
