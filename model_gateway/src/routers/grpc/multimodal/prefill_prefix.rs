//! Content identity for the classic gRPC Prefill token tree.

use super::{MediaBatch, MultimodalIntermediate, PlaceholderRange};
use crate::policies::PrefillImagePrefix;

// Bit 31 is reserved for cache namespaces. Real ids must stay below bit 30
// before synthetic ids can use it without aliasing the model vocabulary.
const IMAGE_BIT: u32 = 1 << 30;
const MARKER_WORDS: usize = 4;

pub(crate) fn prefill_image_prefix(
    tokens: &[u32],
    media: &MultimodalIntermediate,
) -> Option<PrefillImagePrefix> {
    let [batch] = media.batches() else {
        return None;
    };
    let MediaBatch::Images(images) = &batch.media else {
        return None;
    };
    if batch.bindings.len() != images.len() {
        return None;
    }
    image_markers(
        tokens,
        batch.bindings.iter().map(|binding| {
            Some((
                images.get(binding.item_index)?.hash.as_str(),
                &binding.structural,
            ))
        }),
    )
}

fn image_markers<'a>(
    tokens: &[u32],
    bindings: impl IntoIterator<Item = Option<(&'a str, &'a PlaceholderRange)>>,
) -> Option<PrefillImagePrefix> {
    if tokens.iter().any(|&id| id >= IMAGE_BIT) {
        return None;
    }
    let mut markers = Vec::new();
    for binding in bindings {
        let (image_hash, span) = binding?;
        let span_tokens = tokens.get(span.offset..span.offset.checked_add(span.length)?)?;
        let anchors = span_tokens.get(..MARKER_WORDS)?;
        let mut digest = blake3::Hasher::new();
        digest.update(image_hash.as_bytes());
        digest.update(&(span.length as u64).to_le_bytes());
        for anchor in anchors {
            digest.update(&anchor.to_le_bytes());
        }
        let hash = digest.finalize();
        let (digest_words, _) = hash.as_bytes().as_chunks::<4>();
        let mut marker = [0; MARKER_WORDS];
        for (word, bytes) in marker.iter_mut().zip(digest_words) {
            *word = IMAGE_BIT | (u32::from_le_bytes(*bytes) & (IMAGE_BIT - 1));
        }
        markers.push((span.offset, marker));
    }
    markers.sort_unstable_by_key(|(offset, _)| *offset);
    if markers.is_empty()
        || markers
            .windows(2)
            .any(|pair| pair[0].0 + MARKER_WORDS > pair[1].0)
    {
        return None;
    }
    Some(markers.into())
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/prefill_prefix/tests.rs"]
mod tests;
