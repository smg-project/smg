//! The engines' own KV block hashes, reproduced for verification only: the gateway indexes SMG
//! content hashes, never these.

use sha2::{Digest, Sha256};

/// A full SHA-256 digest, what the engines chain on.
pub type Digest32 = [u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineHash {
    Sglang,
    VllmSha256Cbor,
}

impl EngineHash {
    /// The setting's spelling: `sglang` or `vllm-sha256-cbor` (underscores accepted),
    /// case-insensitive; `None` for anything else.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "sglang" => Some(Self::Sglang),
            "vllm-sha256-cbor" => Some(Self::VllmSha256Cbor),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sglang => "sglang",
            Self::VllmSha256Cbor => "vllm-sha256-cbor",
        }
    }
}

pub fn sglang_salt_seed(cache_salt: &str) -> Digest32 {
    let mut hasher = Sha256::new();
    hasher.update(b"sglang-cache-salt-v1\0");
    hasher.update(cache_salt.as_bytes());
    hasher.finalize().into()
}

/// Under bigram hashing pass `t, t+1` per position.
pub fn sglang_page(prior: Option<&Digest32>, words: &[u32]) -> Digest32 {
    let mut hasher = Sha256::new();
    if let Some(prior) = prior {
        hasher.update(prior);
    }
    for word in words {
        hasher.update(word.to_le_bytes());
    }
    hasher.finalize().into()
}

/// The integer SGLang publishes for a digest.
pub fn sglang_event_int(digest: &Digest32) -> i64 {
    let mut top = [0u8; 8];
    top.copy_from_slice(&digest[..8]);
    i64::from_be_bytes(top)
}

/// The `(digest, published integer)` of each full page of `tokens`, chained from `prior`.
pub fn sglang_chain(
    tokens: &[u32],
    page_size: usize,
    prior: Option<&Digest32>,
) -> Vec<(Digest32, i64)> {
    if page_size == 0 {
        return Vec::new();
    }
    let mut prior = prior.copied();
    tokens
        .chunks_exact(page_size)
        .map(|page| {
            let digest = sglang_page(prior.as_ref(), page);
            prior = Some(digest);
            (digest, sglang_event_int(&digest))
        })
        .collect()
}

/// An extra key of a vLLM block hash. Pass them in vLLM's order: LoRA, multimodal, cache salt
/// (block 0 only), prompt embeds. The LoRA path is hashed but not in events, so a LoRA block cannot
/// be verified from its event alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VllmExtraKey {
    Lora { name: String, path: String },
    Mm { identifier: String, offset: i128 },
    CacheSalt(String),
    PromptEmbeds(Vec<u8>),
}

const VLLM_NONE_HASH_SEED: &str = "vllm-none-hash";

/// `NONE_HASH`: the parent of a chain's first block.
pub fn vllm_none_hash() -> Digest32 {
    let mut hasher = Sha256::new();
    cbor::text(&mut hasher, VLLM_NONE_HASH_SEED);
    hasher.finalize().into()
}

/// One block's digest, `sha256(cbor([parent, tokens, extra_keys]))`, with [`vllm_none_hash`] as
/// the parent when `parent` is `None`.
pub fn vllm_block(
    parent: Option<&Digest32>,
    tokens: &[u32],
    extra_keys: Option<&[VllmExtraKey]>,
) -> Digest32 {
    let mut hasher = Sha256::new();
    cbor::array(&mut hasher, 3);
    match parent {
        Some(parent) => cbor::bytes(&mut hasher, parent),
        None => cbor::bytes(&mut hasher, &vllm_none_hash()),
    }
    cbor::array(&mut hasher, tokens.len());
    for &token in tokens {
        cbor::uint(&mut hasher, u64::from(token));
    }
    match extra_keys {
        None => cbor::null(&mut hasher),
        Some(keys) => {
            cbor::array(&mut hasher, keys.len());
            for key in keys {
                match key {
                    VllmExtraKey::Lora { name, path } => {
                        cbor::array(&mut hasher, 3);
                        cbor::text(&mut hasher, "lora");
                        cbor::text(&mut hasher, name);
                        cbor::text(&mut hasher, path);
                    }
                    VllmExtraKey::Mm { identifier, offset } => {
                        cbor::array(&mut hasher, 3);
                        cbor::text(&mut hasher, "mm");
                        cbor::text(&mut hasher, identifier);
                        cbor::int(&mut hasher, *offset);
                    }
                    VllmExtraKey::CacheSalt(salt) => {
                        cbor::array(&mut hasher, 2);
                        cbor::text(&mut hasher, "cache_salt");
                        cbor::text(&mut hasher, salt);
                    }
                    VllmExtraKey::PromptEmbeds(digest) => {
                        cbor::array(&mut hasher, 2);
                        cbor::text(&mut hasher, "prompt_embeds");
                        cbor::bytes(&mut hasher, digest);
                    }
                }
            }
        }
    }
    hasher.finalize().into()
}

/// vLLM publishes the low 64 bits, carried as the same bit pattern in an i64.
pub fn vllm_event_int(digest: &Digest32) -> i64 {
    let mut low = [0u8; 8];
    low.copy_from_slice(&digest[24..]);
    i64::from_be_bytes(low)
}

/// Every full block of `tokens` chained from `parent` with no extra keys.
pub fn vllm_chain(
    tokens: &[u32],
    block_size: usize,
    parent: Option<&Digest32>,
) -> Vec<(Digest32, i64)> {
    if block_size == 0 {
        return Vec::new();
    }
    let mut parent = parent.copied();
    tokens
        .chunks_exact(block_size)
        .map(|block| {
            let digest = vllm_block(parent.as_ref(), block, None);
            parent = Some(digest);
            (digest, vllm_event_int(&digest))
        })
        .collect()
}

/// Matches `cbor2` with `canonical=True` (RFC 8949).
pub(crate) mod cbor {
    use sha2::{Digest, Sha256};

    pub(crate) trait Sink {
        fn put(&mut self, bytes: &[u8]);
    }

    impl Sink for Vec<u8> {
        fn put(&mut self, bytes: &[u8]) {
            self.extend_from_slice(bytes);
        }
    }

    impl Sink for Sha256 {
        fn put(&mut self, bytes: &[u8]) {
            self.update(bytes);
        }
    }

    fn head(out: &mut impl Sink, major: u8, value: u64) {
        let major = major << 5;
        let mut bytes = [0u8; 9];
        let len = if value < 24 {
            bytes[0] = major | value as u8;
            1
        } else if value <= u64::from(u8::MAX) {
            bytes[0] = major | 24;
            bytes[1] = value as u8;
            2
        } else if value <= u64::from(u16::MAX) {
            bytes[0] = major | 25;
            bytes[1..3].copy_from_slice(&(value as u16).to_be_bytes());
            3
        } else if value <= u64::from(u32::MAX) {
            bytes[0] = major | 26;
            bytes[1..5].copy_from_slice(&(value as u32).to_be_bytes());
            5
        } else {
            bytes[0] = major | 27;
            bytes[1..9].copy_from_slice(&value.to_be_bytes());
            9
        };
        out.put(&bytes[..len]);
    }

    pub(crate) fn uint(out: &mut impl Sink, value: u64) {
        head(out, 0, value);
    }

    fn bignum(out: &mut impl Sink, tag: u64, value: u128) {
        head(out, 6, tag);
        let raw = value.to_be_bytes();
        let first = raw.iter().position(|&b| b != 0).unwrap_or(raw.len());
        bytes(out, &raw[first..]);
    }

    pub(crate) fn int(out: &mut impl Sink, value: impl Into<i128>) {
        let value = value.into();
        let (major, tag, mag) = if value >= 0 {
            (0, 2, value.unsigned_abs())
        } else {
            (1, 3, value.unsigned_abs() - 1)
        };
        match u64::try_from(mag) {
            Ok(n) => head(out, major, n),
            Err(_) => bignum(out, tag, mag),
        }
    }

    pub(crate) fn bytes(out: &mut impl Sink, value: &[u8]) {
        head(out, 2, value.len() as u64);
        out.put(value);
    }

    pub(crate) fn text(out: &mut impl Sink, value: &str) {
        head(out, 3, value.len() as u64);
        out.put(value.as_bytes());
    }

    pub(crate) fn array(out: &mut impl Sink, len: usize) {
        head(out, 4, len as u64);
    }

    pub(crate) fn null(out: &mut impl Sink) {
        out.put(&[0xf6]);
    }
}

#[cfg(test)]
#[path = "../tests/unit/engine_hash/tests.rs"]
mod tests;
