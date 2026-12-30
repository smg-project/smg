use std::{fmt, time::SystemTime};

use super::{
    reader::{over_bound, Refused},
    Format, MAX_DOCUMENT_BYTES,
};
use crate::{
    document::spec::{Digest, Needs, PolicySpec, SpecError},
    engine::view::Phase,
    store::StaleGeneration,
};

/// Result of `DocumentManager::apply`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ApplyOutcome {
    Generation(u64),
    /// The same document already runs under this number. Nothing was applied.
    Unchanged(u64),
    /// The host deferred publication. Nothing was applied and this generation still stands.
    Waits(u64),
}

/// A rejected document leaves the running generation in place.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SpecRejected {
    #[error("not read: {0}")]
    Unreadable(String),
    #[error("the document is {0} bytes; at most {MAX_DOCUMENT_BYTES}")]
    TooLarge(u64),
    #[error("not a policy spec in {format}: {}", located(path, message))]
    Unparsed {
        format: &'static str,
        path: String,
        message: String,
    },
    #[error(transparent)]
    Invalid(#[from] SpecError),
    #[error("{0}")]
    Refused(String),
    #[error(
        "generation {generation}: the document changed under the standing line (digest {offered}, standing {standing}); write a higher number, or none"
    )]
    ChangedUnderItsLine {
        generation: u64,
        offered: Digest,
        standing: Digest,
    },
    #[error("generation: {0}")]
    Stale(#[from] StaleGeneration),
    #[error(
        "generation {offered}: an apply writes generation {next}, and the standing generation is {standing}; write that number, or none"
    )]
    NotTheNext {
        offered: u64,
        standing: u64,
        next: u64,
    },
    #[error("generation: no number is left above generation {taken}")]
    NoNumberLeft {
        /// The highest number taken.
        taken: u64,
    },
    #[error("not persisted: {0}")]
    Unpersisted(String),
    #[error("the controller has a spec source already")]
    SecondSource,
    #[error("the document's own pass faulted: {0}")]
    Faulted(String),
    #[error("{path}: {reason}")]
    Audit {
        /// First incompatible field, in the standing document if the reason names it.
        path: String,
        reason: &'static str,
    },
    #[error("the audit's composed document is {0} bytes; at most {MAX_DOCUMENT_BYTES}")]
    AuditTooLarge(u64),
}

/// Why a generation has no document to read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct NotHeld {
    pub asked: u64,
    pub held: Option<u64>,
    pub standing: u64,
    /// `None` without a spec store. In that case only the standing document is retained.
    pub on_file: Option<OnFile>,
}

/// The generations on file under a spec store, as a refusal names them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct OnFile {
    pub count: usize,
    /// The oldest one's number and the newest one's: zero where none is.
    pub span: (u64, u64),
}

impl fmt::Display for NotHeld {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "no document is held for generation {}: ", self.asked)?;
        if let Some(OnFile { count, span }) = self.on_file {
            let (oldest, newest) = span;
            return match count {
                0 => f.write_str("the spec store has no generation on file"),
                _ => write!(
                    f,
                    "the spec store has {count} on file, from generation {oldest} to generation {newest}"
                ),
            };
        }
        match self.held {
            Some(held) => write!(f, "the spec source's document is generation {held}")?,
            None => f.write_str("no spec source has applied one")?,
        }
        write!(
            f,
            ", generation {} stands, and the standing generation's document alone is retained",
            self.standing
        )
    }
}

impl std::error::Error for NotHeld {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ApplyCounts {
    pub applied: u64,
    /// Refusals from applies, writes and sources that keep running. Dry runs count nothing.
    pub rejected: u64,
}

fn located<'a>(path: &'a str, message: &'a str) -> impl fmt::Display + 'a {
    struct Located<'a>(&'a str, &'a str);
    impl fmt::Display for Located<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            if self.0.is_empty() {
                f.write_str(self.1)
            } else {
                write!(f, "{}: {}", self.0, self.1)
            }
        }
    }
    Located(path, message)
}

impl SpecRejected {
    /// The `SpecIssue` path ([`SpecError::field_path`]), empty for a document-wide refusal.
    pub fn field_path(&self) -> String {
        match self {
            Self::Unreadable(_)
            | Self::TooLarge(_)
            | Self::Refused(_)
            | Self::Faulted(_)
            | Self::Unpersisted(_)
            | Self::SecondSource
            | Self::AuditTooLarge(_) => String::new(),
            Self::Unparsed { path, .. } | Self::Audit { path, .. } => path.clone(),
            Self::Invalid(invalid) => invalid.field_path(),
            Self::ChangedUnderItsLine { .. }
            | Self::Stale(_)
            | Self::NotTheNext { .. }
            | Self::NoNumberLeft { .. } => "generation".to_owned(),
        }
    }

    /// The `SpecIssue` plugin ([`SpecError::plugin`]), empty if none is involved.
    pub fn plugin(&self) -> &str {
        match self {
            Self::Invalid(invalid) => invalid.plugin().unwrap_or_default(),
            _ => "",
        }
    }
}

impl Format {
    /// Reads `document` in this format, refusing one over the size bound; every source reads so.
    pub fn read(self, document: &[u8]) -> Result<PolicySpec, SpecRejected> {
        if let Some(len) = over_bound(document) {
            return Err(SpecRejected::TooLarge(len));
        }
        self.parse(document)
            .map_err(|Refused { path, message, .. }| SpecRejected::Unparsed {
                format: self.as_str(),
                path,
                message,
            })
    }
}

/// The standing generation as an operator reads it.
#[derive(Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Status {
    pub generation: u64,
    pub digest: Option<Digest>,
    pub applied: Option<SystemTime>,
    pub retained: Vec<u64>,
    pub writable: bool,
    pub audit: bool,
}

#[cfg(all(test, feature = "controller"))]
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum Stored {
    Read(Document),
    Unread {
        generation: u64,
        document: Vec<u8>,
        format: Format,
        applied: SystemTime,
    },
}

/// A generation's document as its source wrote it.
#[derive(Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Document {
    pub generation: u64,
    pub digest: Digest,
    pub document: Vec<u8>,
    pub format: Format,
    pub applied: SystemTime,
    pub audit: bool,
}

/// What a host must feed for a model and phase under one generation.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct NeedsRow {
    pub model: String,
    pub phase: Phase,
    pub needs: Needs,
}

#[derive(Debug)]
#[non_exhaustive]
pub struct DryRun {
    pub standing: (u64, Option<Digest>),
    pub would_run: Result<(u64, Digest), SpecRejected>,
    pub needs: Option<(Vec<NeedsRow>, Vec<NeedsRow>)>,
}

/// Result of `DocumentManager::enforce`, `audit` or `roll_back`.
#[derive(Debug)]
#[non_exhaustive]
pub struct EnforceOutcome {
    pub standing: (u64, Option<Digest>),
    /// Generation and digest after the write (the standing pair for no change), or the rejection.
    pub ran: Result<(u64, Digest), SpecRejected>,
    pub needs: Option<(Vec<NeedsRow>, Vec<NeedsRow>)>,
}

/// Why a dry run or write gave no verdict.
#[derive(Debug)]
#[non_exhaustive]
pub enum EnforceRefused {
    Guarded(u64, Option<Digest>),
    NotHeld(NotHeld),
}

impl fmt::Display for EnforceRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Guarded(standing, Some(digest)) => write!(
                f,
                "expected_digest: generation {standing} stands with digest {digest}"
            ),
            Self::Guarded(..) => f.write_str("expected_digest: no generation stands"),
            Self::NotHeld(not_held) => not_held.fmt(f),
        }
    }
}

impl std::error::Error for EnforceRefused {}
