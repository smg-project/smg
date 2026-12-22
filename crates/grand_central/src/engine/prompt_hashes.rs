#[cfg(feature = "in-process")]
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use kv_index::{
    salt::{request_content_hashes_with_media, request_text_hashes_with_seed, MediaSpan},
    XXH3_SEED,
};

use crate::{
    document::spec::AppliedSpec,
    engine::view::{HashKind, RequestFacts, TEXT_BYTES_PER_TOKEN},
};

/// The two seeds of a prompt's hashes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HashSeeds {
    /// The seed the token blocks are hashed under; it must be the seed the workers hash this
    /// partition's blocks under, so the index of their cache events finds the request's blocks.
    pub event: u64,
    /// No worker hashes text, so this need match no other seed.
    pub partition: u64,
}

impl HashSeeds {
    /// The seeds of a request with no cache partition. Code outside this crate starts here and
    /// assigns a partition's two (`#[non_exhaustive]` bars a struct literal).
    pub const PLAIN: Self = Self {
        event: XXH3_SEED,
        partition: XXH3_SEED,
    };
}

/// The block hashes of one request's prompt, with what a decision reads beside them.
#[derive(Debug, Default)]
pub struct PromptHashes {
    blocks: Vec<u64>,
    kind: HashKind,
    /// The size of one block: in tokens, or in bytes for a window.
    block_size: u32,
    namespace_seed: u64,
    prompt_tokens: u32,
    /// In characters where the spec reads a request's size; `0` otherwise, and for token ids.
    prompt_chars: u32,
    prompt_bytes: u32,
    /// The count [`Self::held_tokens`] reads, present when `held_set` is true.
    #[cfg(feature = "in-process")]
    held: AtomicU32,
    #[cfg(feature = "in-process")]
    held_set: AtomicBool,
}

impl PromptHashes {
    /// A prompt with no whole block is one block, as the classic's prefix policy keys a short
    /// prompt too.
    fn of_tokens(
        tokens: &[u32],
        block_size: u32,
        depth: usize,
        media: &[MediaSpan<'_>],
        seeds: HashSeeds,
    ) -> Self {
        let size = block_size as usize;
        let end = tokens.len().min(depth.saturating_mul(size));
        let blocks =
            request_content_hashes_with_media(&tokens[..end], size.min(end), seeds.event, media)
                .into_iter()
                .map(|hash| hash.0)
                .collect();
        Self {
            blocks,
            kind: HashKind::Token,
            block_size,
            namespace_seed: seeds.partition,
            prompt_tokens: prompt_tokens_of(Some(tokens)),
            prompt_chars: 0,
            prompt_bytes: 0,
            #[cfg(feature = "in-process")]
            held: AtomicU32::new(0),
            #[cfg(feature = "in-process")]
            held_set: AtomicBool::new(false),
        }
    }

    #[inline]
    fn of_text(text: &str, window: u32, depth: usize, sized: bool, seeds: HashSeeds) -> Self {
        let bytes = text.as_bytes();
        let size = window as usize;
        let end = bytes.len().min(depth.saturating_mul(size));
        let blocks = request_text_hashes_with_seed(&bytes[..end], size.min(end), seeds.partition)
            .into_iter()
            .map(|hash| hash.0)
            .collect();
        Self {
            blocks,
            kind: HashKind::Text,
            block_size: window,
            namespace_seed: seeds.partition,
            prompt_tokens: 0,
            prompt_chars: prompt_chars_of(None, Some(text), sized),
            prompt_bytes: prompt_bytes_of(None, Some(text)),
            #[cfg(feature = "in-process")]
            held: AtomicU32::new(0),
            #[cfg(feature = "in-process")]
            held_set: AtomicBool::new(false),
        }
    }

    /// The hashes of a prompt under the policy `spec`: those of its token ids where the caller
    /// holds them, else those of its text, else none.
    pub fn under_document(
        spec: &AppliedSpec,
        block_size_of_record: Option<u32>,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        seeds: HashSeeds,
    ) -> Self {
        Self::of_prompt(tokens, text, &[], seeds, |kind| {
            block_size_and_depth(spec, block_size_of_record, kind)
        })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn under_document_with_media(
        spec: &AppliedSpec,
        block_size_of_record: Option<u32>,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        media: &[MediaSpan<'_>],
        seeds: HashSeeds,
    ) -> Self {
        Self::of_prompt(tokens, text, media, seeds, |kind| {
            block_size_and_depth(spec, block_size_of_record, kind)
        })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn unhashed(
        spec: &AppliedSpec,
        block_size_of_record: Option<u32>,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        seeds: HashSeeds,
    ) -> Self {
        Self::of_prompt(tokens, text, &[], seeds, |kind| {
            let (size, _, sized) = block_size_and_depth(spec, block_size_of_record, kind);
            (size, 0, sized)
        })
    }

    /// `None` where `spec` reads no block.
    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn whole(
        &self,
        spec: &AppliedSpec,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        seeds: HashSeeds,
    ) -> Option<Self> {
        self.whole_with_media(spec, tokens, text, &[], seeds)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn whole_with_media(
        &self,
        spec: &AppliedSpec,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        media: &[MediaSpan<'_>],
        seeds: HashSeeds,
    ) -> Option<Self> {
        let depth = spec.block_hashes_read(self.kind, self.block_size);
        (depth > 0).then(|| {
            Self::of_prompt(tokens, text, media, seeds, |_| {
                (self.block_size, depth, false)
            })
        })
    }

    fn of_prompt(
        tokens: Option<&[u32]>,
        text: Option<&str>,
        media: &[MediaSpan<'_>],
        seeds: HashSeeds,
        read: impl FnOnce(HashKind) -> (u32, usize, bool),
    ) -> Self {
        match (tokens, text) {
            (Some(tokens), _) => {
                let (block_size, depth, _) = read(HashKind::Token);
                Self::of_tokens(tokens, block_size, depth, media, seeds)
            }
            (None, Some(text)) => {
                let (window, depth, sized) = read(HashKind::Text);
                Self::of_text(text, window, depth, sized, seeds)
            }
            (None, None) => Self {
                namespace_seed: seeds.partition,
                ..Self::default()
            },
        }
    }

    /// Writes the hashes into a request's facts: the blocks (borrowed), what they hash, the size of
    /// one and the partition's seed.
    #[inline]
    pub fn write_to<'a>(&'a self, facts: &mut RequestFacts<'a>) {
        facts.block_hashes = &self.blocks;
        facts.hash_kind = self.kind;
        facts.block_size = self.block_size;
        facts.namespace_seed = self.namespace_seed;
        facts.prompt_tokens = self.prompt_tokens_or(facts.prompt_tokens);
        if facts.prompt_chars == 0 {
            facts.prompt_chars = self.prompt_chars;
        }
        if facts.prompt_bytes == 0 {
            facts.prompt_bytes = self.prompt_bytes;
        }
    }

    /// The block size stays `0`, which reads the view's ([`RequestFacts::block_size`]), so no size
    /// of record is looked up.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn sizes_into(
        facts: &mut RequestFacts<'_>,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        sized: bool,
        seeds: HashSeeds,
    ) {
        facts.hash_kind = match (tokens, text) {
            (Some(_), _) => HashKind::Token,
            (None, Some(_)) => HashKind::Text,
            (None, None) => return,
        };
        facts.namespace_seed = seeds.partition;
        if facts.prompt_tokens == 0 {
            facts.prompt_tokens = prompt_tokens_of(tokens);
        }
        if facts.prompt_chars == 0 {
            facts.prompt_chars = prompt_chars_of(tokens, text, sized);
        }
        if facts.prompt_bytes == 0 {
            facts.prompt_bytes = prompt_bytes_of(tokens, text);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn over<'a>(&'a self, facts: &RequestFacts<'a>) -> RequestFacts<'a> {
        // Copied as one block: a field-by-field copy costs more with every field the record gains.
        let mut whole = *facts;
        self.write_to(&mut whole);
        whole
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn held_tokens(&self) -> Option<u32> {
        self.held_set
            .load(Ordering::Acquire)
            .then(|| self.held.load(Ordering::Relaxed))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn keep_held_tokens(&self, tokens: u32) {
        self.held.store(tokens, Ordering::Relaxed);
        self.held_set.store(true, Ordering::Release);
    }

    /// The prompt's size in tokens: `stated`, or the hashing's own count where `stated` is `0`, as
    /// [`Self::write_to`] leaves it in the facts.
    #[inline]
    #[must_use]
    pub fn prompt_tokens_or(&self, stated: u32) -> u32 {
        if stated == 0 {
            self.prompt_tokens
        } else {
            stated
        }
    }
}

fn block_size_and_depth(
    spec: &AppliedSpec,
    block_size_of_record: Option<u32>,
    kind: HashKind,
) -> (u32, usize, bool) {
    let block_size = block_size_of_record.unwrap_or_else(|| spec.block_size());
    let size = match kind {
        HashKind::Token => block_size,
        HashKind::Text => block_size.saturating_mul(TEXT_BYTES_PER_TOKEN),
    };
    let sized = spec.needs().prompt_size;
    (size, spec.block_hashes_read(kind, size), sized)
}

fn prompt_token_count(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

pub(crate) fn prompt_tokens_of(tokens: Option<&[u32]>) -> u32 {
    tokens.map_or(0, |tokens| prompt_token_count(tokens.len()))
}

pub(crate) fn prompt_chars_of(tokens: Option<&[u32]>, text: Option<&str>, sized: bool) -> u32 {
    match (tokens, text) {
        (None, Some(text)) if sized => prompt_token_count(text.chars().count()),
        _ => 0,
    }
}

pub(crate) fn prompt_bytes_of(tokens: Option<&[u32]>, text: Option<&str>) -> u32 {
    match (tokens, text) {
        (None, Some(text)) => prompt_token_count(text.len()),
        _ => 0,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/prompt_hashes/tests.rs"]
mod tests;
