//! The identity of a multimodal batch without its pixels, for the side of a disaggregated request
//! that did not run the preprocessing.

use std::collections::{HashMap, HashSet};

pub mod sglang;
mod vllm;

/// The Python servicer's `GRID_KEYS` mirrors this list.
pub const GRID_KEYS: [&str; 4] = [
    "image_grid_thw",
    "video_grid_thw",
    "second_per_grid_ts",
    "video_second_per_grid",
];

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
    tensors: HashSet<String>,
    flat_keys: HashMap<String, String>,
}

impl Kept {
    /// Whether the tensor under `key` rides with the identity.
    pub fn has(&self, key: &str) -> bool {
        self.tensors.contains(key)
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
    for key in GRID_KEYS {
        if !batch.readable(key) {
            continue;
        }
        match batch.sizes_key(key) {
            None => {
                kept.tensors.insert(key.to_string());
            }
            Some(sizes_key) if batch.readable(sizes_key) => {
                kept.tensors.insert(key.to_string());
                kept.tensors.insert(sizes_key.to_string());
                kept.flat_keys.insert(key.to_string(), sizes_key.to_string());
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
        let mut keys: Vec<&str> = kept.tensors.iter().map(String::as_str).collect();
        keys.sort_unstable();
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
}
