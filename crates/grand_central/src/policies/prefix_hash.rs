use std::fmt;

#[cfg(any(feature = "controller", test))]
use crate::engine::view::{HashKind, TEXT_BYTES_PER_TOKEN};
use crate::{
    document::spec::{
        BoundedLoadParams, ConsistentHashParams, KeySourceSpec, ProfileSpec, ScoreStage,
        MANUAL_SESSION_HEADER,
    },
    engine::view::{fold_block, RequestFacts},
    policies::{cache_aware::Gates, standard_filters},
};

/// A session key takes precedence unless derived from the request ID. Without a leading
/// key, try prompt boundaries deepest first, or up to 256 tokens if none is reached.
/// Skip owners over the load bound. With no eligible owner, prefer the fewest requests in flight.
/// Score the whole pool to include the owner. Its quarter-point lead over the next
/// member outweighs the full one-point count range at any ring weight above four.
pub(crate) fn profile() -> ProfileSpec {
    ProfileSpec {
        filter: standard_filters(),
        score: vec![
            ScoreStage::ConsistentHash(ConsistentHashParams {
                weight: 8.0,
                prefix_tokens: Some(256),
                bounded_load: Some(BoundedLoadParams {
                    factor: Some(1.25),
                    abs_margin: Some(10),
                }),
                ..ConsistentHashParams::default()
            })
            .into(),
            "least-requests".into(),
        ],
        pick: "best".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

pub(crate) fn key_sources(header: impl Fn(&str, bool) -> KeySourceSpec) -> Vec<KeySourceSpec> {
    vec![header(MANUAL_SESSION_HEADER, false)]
}

/// Fold through the last whole block available within `tokens`, or return `0` for none.
pub(crate) fn prefix_key(tokens: u32, gates: Gates, facts: &RequestFacts<'_>) -> u64 {
    let depth = gates.whole_blocks(tokens, facts) as usize;
    match depth.min(facts.block_hashes.len()) {
        0 => 0,
        blocks => folded(facts, blocks),
    }
}

/// `blocks` must be positive and available.
#[inline(never)]
fn folded(facts: &RequestFacts<'_>, blocks: usize) -> u64 {
    let hashes = facts.block_hashes[..blocks].iter();
    hashes.fold(facts.namespace_seed, |key, &hash| fold_block(key, hash))
}

/// Match the gateway's `prefix_hash` when cutting text heads.
const CHARS_PER_TOKEN: usize = 4;

/// A prompt prefix or routing value borrowed for
/// [`LentRing::head_position`](crate::policies::consistent_hashing::LentRing::head_position).
#[derive(Clone, Copy, PartialEq, Eq)]
#[expect(clippy::exhaustive_enums, reason = "a caller answers every case")]
pub enum Head<'a> {
    /// Leading token IDs. Read each as four native-endian bytes in sequence, as the gateway does.
    Tokens(&'a [u32]),
    Text(&'a str),
}

/// Sizes alone: a client's tokens and text reach no log line.
impl fmt::Debug for Head<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tokens(ids) => write!(f, "Tokens({})", ids.len()),
            Self::Text(text) => write!(f, "Text({})", text.len()),
        }
    }
}

/// Prompt heads for [`Scorer::places_by_heads`](crate::engine::Scorer::places_by_heads) on a
/// lent ring. Fields may be added. Outside this crate, use [`HeadRule::new`] and match with `..`.
///
/// ```
/// use smg_grand_central::policies::prefix_hash::HeadRule;
/// let rule = HeadRule::new(256, &[64, 128]);
/// assert_eq!((rule.depth, rule.boundaries), (256, &[64, 128][..]));
/// ```
///
/// ```compile_fail
/// use smg_grand_central::policies::prefix_hash::HeadRule;
/// let _ = HeadRule { depth: 256, boundaries: &[64, 128] };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HeadRule<'a> {
    pub depth: u32,
    pub boundaries: &'a [u32],
}

impl<'a> HeadRule<'a> {
    /// Supply `boundaries` in ascending order.
    #[must_use]
    pub const fn new(depth: u32, boundaries: &'a [u32]) -> Self {
        Self { depth, boundaries }
    }
}

impl HeadRule<'_> {
    /// Hosts building request facts must use this cut and reverse the positions to match the
    /// gateway's deepest-first lookup.
    pub fn heads<'a>(
        self,
        tokens: Option<&'a [u32]>,
        text: Option<&'a str>,
        mut state: impl FnMut(Head<'a>),
    ) {
        let mut stated = false;
        match (tokens, text) {
            (Some(ids), _) if !ids.is_empty() => {
                let reached = |&&at: &&u32| at as usize <= ids.len();
                for &at in self.boundaries.iter().filter(reached) {
                    stated = true;
                    state(Head::Tokens(&ids[..at as usize]));
                }
                if !stated {
                    let depth = ids.len().min(self.depth as usize);
                    state(Head::Tokens(&ids[..depth]));
                }
            }
            (_, Some(text)) if !text.is_empty() => {
                let mut chars = text.char_indices();
                let mut read = 0usize;
                for &at in self.boundaries {
                    let budget = (at as usize).saturating_mul(CHARS_PER_TOKEN);
                    if budget > read && chars.nth(budget - read - 1).is_none() {
                        break;
                    }
                    // Like the gateway, never rewind text for a nonascending boundary.
                    read = read.max(budget);
                    stated = true;
                    let behind = chars.clone().next();
                    let end = behind.map_or(text.len(), |(offset, _)| offset);
                    state(Head::Text(&text[..end]));
                }
                if !stated {
                    let budget = (self.depth as usize).saturating_mul(CHARS_PER_TOKEN);
                    let behind = text.char_indices().nth(budget);
                    let end = behind.map_or(text.len(), |(offset, _)| offset);
                    state(Head::Text(&text[..end]));
                }
            }
            _ => {}
        }
    }

    /// Whether `self` and `other` (ascending `boundaries`) emit the same [`Self::heads`] for an
    /// unkeyed prompt of wire size `size` (`kind`) that stated `positions` ring places.
    #[cfg(any(feature = "controller", test))]
    pub(crate) fn cuts_alike(
        self,
        other: Self,
        size: u32,
        kind: HashKind,
        positions: usize,
    ) -> bool {
        if self == other {
            return true;
        }
        let (text, size) = (kind == HashKind::Text, u64::from(size));
        let (chars, bytes) = (CHARS_PER_TOKEN as u64, u64::from(TEXT_BYTES_PER_TOKEN));
        let max_chars = (size + 1) * bytes - 1;
        let cap = if text { max_chars / chars } else { size };
        let end = |list: &[u32]| list.partition_point(|&at| u64::from(at) <= cap);
        let self_b = &self.boundaries[..end(self.boundaries)];
        let other_b = &other.boundaries[..end(other.boundaries)];
        if positions == 0 || (!text && size == 0) || self_b != other_b {
            return false;
        }
        let shallow = u64::from(self.depth.min(other.depth));
        // UTF-8 chars are at most 4 bytes, so text holds at least `size * bytes / 4` chars.
        let min_tokens = size * bytes / (4 * chars);
        let same = match self_b.first() {
            Some(&first) => {
                !text
                    || (positions > 1 && self_b.len() > 1)
                    || u64::from(first) <= shallow.max(min_tokens)
            }
            None if text => max_chars <= shallow * chars,
            None => size <= shallow,
        };
        self.depth == other.depth || same
    }
}

#[derive(Debug)]
pub(crate) struct Prefix {
    pub(crate) tokens: u32,
    pub(crate) gates: Gates,
    pub(crate) boundaries: Box<[u32]>,
}

impl Prefix {
    pub(crate) fn at(&self, boundary: u32, facts: &RequestFacts<'_>) -> Option<u64> {
        let blocks = self.gates.whole_blocks(boundary, facts) as usize;
        let reached = blocks != 0 && blocks <= facts.block_hashes.len();
        reached.then(|| folded(facts, blocks))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/prefix_hash/tests.rs"]
mod tests;
