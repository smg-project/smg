use std::{borrow::Cow, sync::Arc};

use kv_index::salt::namespace_seed;
use openai_protocol::common::CachePartition;
use xxhash_rust::xxh3::Xxh3;

const DOMAIN: &[u8] = b"smg/cache-namespace/v1";

/// Distinct token ids in a namespace marker ([`CacheNamespace::token_marker`]); the token-tree
/// marker is padded to the page size ([`CacheNamespace::token_marker_len`]).
pub const TOKEN_MARKER_LEN: usize = 2;

/// Width in chars of the string-tree marker ([`CacheNamespace::text_marker`]).
pub const TEXT_MARKER_LEN: usize = 18;

/// Vocabularies are far smaller than 2^31, so a marker can never collide with a prompt token.
const MARKER_TOKEN_BIT: u32 = 1 << 31;

const MARKER_PAD_TOKEN: u32 = MARKER_TOKEN_BIT;

const TEXT_MARKER_DELIM: char = '\u{1}';

/// A request's cache partition: its routing-key marker, and the XXH3 seed the engines hash its
/// KV events under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheNamespace {
    marker: u64,
    event_seed: u64,
}

impl CacheNamespace {
    /// An empty string counts as unset, as on the engine; each field carries a presence byte and
    /// its length so shifted field boundaries hash differently.
    pub fn derive(partition: &CachePartition<'_>) -> Option<Self> {
        if partition.is_empty() {
            return None;
        }
        let mut hasher = Xxh3::new();
        hasher.update(DOMAIN);
        for field in [
            partition.cache_salt,
            partition.extra_key,
            partition.lora_path,
        ] {
            match field.filter(|value| !value.is_empty()) {
                Some(value) => {
                    hasher.update(&[1u8]);
                    hasher.update(&(value.len() as u64).to_le_bytes());
                    hasher.update(value.as_bytes());
                }
                None => hasher.update(&[0u8]),
            }
        }
        Some(Self {
            marker: hasher.digest(),
            event_seed: namespace_seed(partition.lora_path, partition.cache_salt),
        })
    }

    /// The seed the engines hash this partition's blocks under; the plain seed when neither a LoRA
    /// name nor a cache salt is set.
    pub fn event_seed(self) -> u64 {
        self.event_seed
    }

    /// The partition's whole identity as an XXH3 seed, including the `extra_key` that
    /// [`Self::event_seed`] leaves out.
    pub fn partition_seed(self) -> u64 {
        self.marker
    }

    /// The namespace as token ids for the token tree and hash mode: two ids with the reserved high
    /// bit set, so they never match prompt tokens.
    pub fn token_marker(self) -> [u32; TOKEN_MARKER_LEN] {
        [
            (self.marker >> 32) as u32 | MARKER_TOKEN_BIT,
            self.marker as u32 | MARKER_TOKEN_BIT,
        ]
    }

    /// The namespace as a fixed-width text prefix for the string tree.
    pub fn text_marker(self) -> String {
        format!("{d}{:016x}{d}", self.marker, d = TEXT_MARKER_DELIM)
    }

    /// Length of the token-tree marker for `page_size`-token pages: the marker fills whole pages,
    /// so the prompt's page grid, and its match count, are unchanged.
    pub fn token_marker_len(page_size: usize) -> usize {
        let page_size = page_size.max(1);
        TOKEN_MARKER_LEN.div_ceil(page_size) * page_size
    }

    /// `tokens` behind the marker, the marker padded to whole `page_size` pages.
    pub fn prefixed_tokens(self, tokens: &[u32], page_size: usize) -> Vec<u32> {
        let marker_len = Self::token_marker_len(page_size);
        let mut keyed = Vec::with_capacity(marker_len + tokens.len());
        keyed.extend_from_slice(&self.token_marker());
        keyed.resize(marker_len, MARKER_PAD_TOKEN);
        keyed.extend_from_slice(tokens);
        keyed
    }

    /// `text` with the marker at its head.
    pub fn prefixed_text(self, text: &str) -> String {
        let mut keyed = String::with_capacity(TEXT_MARKER_LEN + text.len());
        keyed.push_str(&self.text_marker());
        keyed.push_str(text);
        keyed
    }

    /// The routing key of an unpartitioned request: leading ids that carry the marker bit are
    /// dropped so the key can never enter a namespace's subtree.
    pub fn unpartitioned_tokens(tokens: &[u32]) -> &[u32] {
        let start = tokens
            .iter()
            .position(|&id| id & MARKER_TOKEN_BIT == 0)
            .unwrap_or(tokens.len());
        &tokens[start..]
    }

    /// The marker never counts toward the match ratio, so subtract the marker length from a match
    /// count read from the tree.
    #[inline]
    pub fn keyed_tokens(
        namespace: Option<Self>,
        tokens: &[u32],
        page_size: usize,
    ) -> (Cow<'_, [u32]>, usize) {
        match namespace {
            Some(namespace) => (
                Cow::Owned(namespace.prefixed_tokens(tokens, page_size)),
                Self::token_marker_len(page_size),
            ),
            None => (Cow::Borrowed(Self::unpartitioned_tokens(tokens)), 0),
        }
    }

    /// The routing key of an unpartitioned request: leading marker delimiters are dropped so the
    /// key can never enter a namespace's subtree.
    pub fn unpartitioned_text(text: &str) -> &str {
        text.trim_start_matches(TEXT_MARKER_DELIM)
    }

    /// The string tree's key for `text` under `namespace`, and the length in chars of the marker at
    /// its head, to subtract from a match count read from the tree.
    #[inline]
    pub fn keyed_text(namespace: Option<Self>, text: &str) -> (Cow<'_, str>, usize) {
        match namespace {
            Some(namespace) => (Cow::Owned(namespace.prefixed_text(text)), TEXT_MARKER_LEN),
            None => (Cow::Borrowed(Self::unpartitioned_text(text)), 0),
        }
    }
}

impl From<CacheNamespace> for [u32; 2] {
    fn from(namespace: CacheNamespace) -> Self {
        namespace.token_marker()
    }
}

pub(crate) type PrefillImagePrefix = Arc<[(usize, [u32; 4])]>;

pub(crate) fn keyed_prefill_tokens(
    namespace: Option<CacheNamespace>,
    tokens: &[u32],
    prefix: &PrefillImagePrefix,
    page_size: usize,
) -> Option<(Vec<u32>, usize)> {
    if prefix.is_empty() {
        return None;
    }
    for (offset, marker) in prefix.iter() {
        tokens.get(*offset..offset.checked_add(marker.len())?)?;
    }
    let (mut keyed, marker_len) = match namespace {
        Some(namespace) => (
            namespace.prefixed_tokens(tokens, page_size),
            CacheNamespace::token_marker_len(page_size),
        ),
        None => (tokens.to_vec(), 0),
    };
    for (offset, marker) in prefix.iter() {
        keyed[marker_len + *offset..marker_len + *offset + marker.len()].copy_from_slice(marker);
    }
    Some((keyed, marker_len))
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/cache_namespace/tests.rs"]
mod tests;
