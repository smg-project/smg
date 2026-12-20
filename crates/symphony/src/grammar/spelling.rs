//! The grammar spelled for the grammar backend a worker's engine runs: the one place a [`Grammar`]
//! becomes the text a request carries.

use std::fmt;

use openai_protocol::worker::TagVocabulary;

use super::Grammar;

mod lark;

pub use self::lark::{AddedTokens, Inexpressible, Lark};

/// The grammar backend a worker's engine compiles constraints on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GrammarBackend {
    #[default]
    Xgrammar,
    Llguidance,
    Outlines,
}

impl GrammarBackend {
    /// The backend's name, as the engines spell it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Xgrammar => "xgrammar",
            Self::Llguidance => "llguidance",
            Self::Outlines => "outlines",
        }
    }
}

impl fmt::Display for GrammarBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A grammar spelled for one backend: the constraint the request carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Spelling {
    StructuralTag(String),
    JsonSchema(String),
}

/// A grammar the backend has no spelling for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unspelled {
    pub backend: GrammarBackend,
}

impl fmt::Display for Unspelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the {} grammar backend has no spelling of the grammar",
            self.backend
        )
    }
}

impl std::error::Error for Unspelled {}

impl Grammar {
    /// The grammar spelled for `backend`: a structural tag in `vocabulary` for xgrammar, a JSON
    /// schema alone for outlines; `Unspelled` where the backend has no spelling for it.
    pub fn spelled(
        self,
        backend: GrammarBackend,
        vocabulary: TagVocabulary,
    ) -> Result<Spelling, Unspelled> {
        match backend {
            GrammarBackend::Xgrammar => Ok(Spelling::StructuralTag(match vocabulary {
                TagVocabulary::Current => self.payload_text(),
                TagVocabulary::Older => self.in_older_vocabulary().payload_text(),
            })),
            GrammarBackend::Outlines => self
                .json_schema_alone()
                .map(Spelling::JsonSchema)
                .ok_or(Unspelled { backend }),
            GrammarBackend::Llguidance => Err(Unspelled { backend }),
        }
    }

    /// Outlines builds a regular expression from a schema and nothing wider; the whitespace bound
    /// is not written, since that backend keeps its own whitespace pattern.
    pub fn json_schema_alone(&self) -> Option<String> {
        match self {
            Self::JsonSchema {
                schema,
                style,
                excludes,
                ..
            } if style.as_deref().is_none_or(|style| style == "json") && excludes.is_empty() => {
                Some(schema.to_string())
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
