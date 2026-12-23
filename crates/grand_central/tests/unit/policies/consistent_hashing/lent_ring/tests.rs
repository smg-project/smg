use super::{Head, LentRing};

#[derive(Debug)]
pub(crate) struct InOrder(pub(crate) Vec<String>);

impl LentRing for InOrder {
    fn position(&self, key: &str) -> u64 {
        crate::engine::fingerprint(key.as_bytes())
    }

    // The head position uses another recipe than a key's: the fingerprint of the head's bytes
    // rotated by 32 bits, so a case that mixes the two reads a different number.
    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        let bytes = match head {
            Head::Tokens(ids) => ids.iter().flat_map(|id| id.to_ne_bytes()).collect(),
            Head::Text(text) => text.as_bytes().to_vec(),
        };
        Some(crate::engine::fingerprint(&bytes).rotate_left(32))
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        let (before, behind) = self.0.split_at(position as usize % self.0.len().max(1));
        let _ = behind.iter().chain(before).any(|address| take(address));
    }
}
