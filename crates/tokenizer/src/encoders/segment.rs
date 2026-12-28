//! Prompt segments pairing piece text with special-token and seam metadata.

use std::{borrow::Cow, fmt, ops::Deref};

use super::k3_tags;

/// Owned or `'static` text payload of a [`PromptSegment`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SegmentText(Cow<'static, str>);

impl SegmentText {
    #[inline]
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    #[cfg(test)]
    pub(crate) fn is_borrowed(&self) -> bool {
        matches!(self.0, Cow::Borrowed(_))
    }
}

impl Deref for SegmentText {
    type Target = str;

    #[inline]
    fn deref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SegmentText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.0)
    }
}

impl PartialEq<&str> for SegmentText {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl From<String> for SegmentText {
    #[inline]
    fn from(s: String) -> Self {
        Self(Cow::Owned(s))
    }
}

/// One piece of a rendered prompt, tagged with how special-token strings in
/// it must be encoded (the Kimi reference's `EncodeSegment { text,
/// allow_special }`; the DeepSeek reference's special ranges). Each backend
/// encodes a list of these: the tiktoken backend for the K3 renderer, the
/// Hugging Face backend for the DeepSeek renderers (see `marks`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PromptSegment {
    text: SegmentText,
    /// `true`: special-token strings map to their control ids (structural
    /// markers emitted by the renderer). `false`: ordinary BPE, so a literal
    /// marker string inside message text stays text.
    allow_special: bool,
    /// `0` when encoded whole; `1..` indexes [`k3_tags::STATIC_SEAM_TABLES`] so
    /// coalesced static tags encode piece by piece under any pretokenize pattern.
    seams: u8,
}

const _: () = assert!(size_of::<PromptSegment>() == 32);

impl PromptSegment {
    pub(crate) fn control(text: impl Into<String>) -> Self {
        Self {
            text: SegmentText(Cow::Owned(text.into())),
            allow_special: true,
            seams: 0,
        }
    }

    pub(crate) fn text(text: impl Into<String>) -> Self {
        Self {
            text: SegmentText(Cow::Owned(text.into())),
            allow_special: false,
            seams: 0,
        }
    }

    #[inline]
    pub(crate) fn static_control(text: &'static str) -> Self {
        Self {
            text: SegmentText(Cow::Borrowed(text)),
            allow_special: true,
            seams: 0,
        }
    }

    #[inline]
    pub(crate) fn static_text(text: &'static str) -> Self {
        Self {
            text: SegmentText(Cow::Borrowed(text)),
            allow_special: false,
            seams: 0,
        }
    }

    #[inline(always)]
    pub(crate) const fn from_static_tag(tag: k3_tags::StaticTag) -> Self {
        let (text, seams) = tag.parts();
        Self {
            text: SegmentText(Cow::Borrowed(text)),
            allow_special: false,
            seams,
        }
    }

    #[inline(always)]
    pub(crate) fn text_ref(&self) -> &SegmentText {
        &self.text
    }

    #[inline(always)]
    pub(crate) fn into_text(self) -> SegmentText {
        self.text
    }

    #[inline(always)]
    pub(crate) fn allow_special(&self) -> bool {
        self.allow_special
    }

    #[inline(always)]
    pub(crate) fn has_seams(&self) -> bool {
        self.seams != 0
    }

    #[inline]
    pub(crate) fn seam_offsets(&self) -> &'static [u8] {
        match self.seams {
            0 => &[],
            i => k3_tags::STATIC_SEAM_TABLES[usize::from(i) - 1],
        }
    }

    #[inline]
    pub(crate) fn cow_text(text: Cow<'static, str>) -> Self {
        Self {
            text: SegmentText(text),
            allow_special: false,
            seams: 0,
        }
    }
}

/// The flat prompt string: segment texts concatenated in order.
pub(crate) fn join_segments(segments: &[PromptSegment]) -> String {
    let total: usize = segments.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total);
    for segment in segments {
        out.push_str(segment.text.as_str());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seam_offsets_panics_on_out_of_range_index() {
        let broken = PromptSegment {
            text: SegmentText(Cow::Borrowed("broken")),
            allow_special: false,
            seams: (k3_tags::STATIC_SEAM_TABLES.len() + 1) as u8,
        };
        assert!(broken.has_seams());
        let err = std::panic::catch_unwind(|| broken.seam_offsets())
            .expect_err("out-of-range seam index must panic in seam_offsets");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            msg.contains("index out of bounds"),
            "unexpected panic payload: {msg:?}"
        );
    }
}
