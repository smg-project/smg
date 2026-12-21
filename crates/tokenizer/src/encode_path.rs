//! Which encoder serves a Hugging Face tokenizer's encodes, chosen once per load in order of
//! preference: `tokenizers` v1, a direct encoder, then `tokenizers` 0.23.

use std::{
    borrow::Cow,
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};

/// The path a Hugging Face tokenizer's encodes take, chosen at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodePath {
    V1,
    Native,
    Tokenizers,
}

impl EncodePath {
    /// Every path, in order of preference.
    pub const ALL: [Self; 3] = [Self::V1, Self::Native, Self::Tokenizers];

    /// The path's name as the metrics and the log write it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::Native => "native",
            Self::Tokenizers => "tokenizers",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::V1 => 0,
            Self::Native => 1,
            Self::Tokenizers => 2,
        }
    }
}

impl fmt::Display for EncodePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Declined(Cow<'static, str>);

impl From<&'static str> for Declined {
    fn from(reason: &'static str) -> Self {
        Self(Cow::Borrowed(reason))
    }
}

impl From<String> for Declined {
    fn from(reason: String) -> Self {
        Self(Cow::Owned(reason))
    }
}

impl fmt::Display for Declined {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// Found after the pieces before it were tokenized, so that the error surfaces from the
    /// `tokenizers` encode.
    PieceDeclined,
}

impl Fallback {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::PieceDeclined => "piece_declined",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::PieceDeclined => 0,
        }
    }
}

static LOADS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static FALLBACKS: [AtomicU64; 1] = [AtomicU64::new(0)];

pub(crate) fn note_load(path: EncodePath) {
    LOADS[path.index()].fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_fallback(fallback: Fallback) {
    FALLBACKS[fallback.index()].fetch_add(1, Ordering::Relaxed);
}

/// Cumulative loads of one path across all tokenizer instances.
#[derive(Debug, Clone, Copy)]
pub struct EncodePathLoads {
    pub path: EncodePath,
    /// A tokenizer loaded twice counts twice; tiktoken vocabularies that take the direct encoder
    /// count under it.
    pub loads: u64,
}

/// Cumulative inputs that left the direct encoder for one reason across all tokenizer instances.
#[derive(Debug, Clone, Copy)]
pub struct EncodeFallbacks {
    pub reason: &'static str,
    /// One per input; a batch counts each of its inputs.
    pub encodes: u64,
}

/// Process-lifetime loads of each path in [`EncodePath::ALL`] order, counting loads from before a
/// metrics recorder exists.
pub fn encode_path_loads() -> [EncodePathLoads; 3] {
    EncodePath::ALL.map(|path| EncodePathLoads {
        path,
        loads: LOADS[path.index()].load(Ordering::Relaxed),
    })
}

/// Process-lifetime fallbacks from the direct encoder by reason, counting those from before a
/// metrics recorder exists.
pub fn encode_fallbacks() -> [EncodeFallbacks; 1] {
    [Fallback::PieceDeclined].map(|fallback| EncodeFallbacks {
        reason: fallback.as_str(),
        encodes: FALLBACKS[fallback.index()].load(Ordering::Relaxed),
    })
}
