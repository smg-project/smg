//! Prompt segments pairing piece text with special-token and seam metadata.

use std::{borrow::Cow, fmt, ops::Deref};

use super::{k3_tags, SEAM_TAG_COUNT, STATIC_TAG_COUNT};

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

impl PartialEq<str> for SegmentText {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

/// One piece of a rendered prompt, tagged with how special-token strings in
/// it must be encoded (the Kimi reference's `EncodeSegment { text,
/// allow_special }`; the DeepSeek reference's special ranges). Each backend
/// encodes a list of these: the tiktoken backend for the K3 renderer, the
/// Hugging Face backend for the DeepSeek renderers (see `marks`).
#[derive(Debug, Clone)]
pub(crate) struct PromptSegment {
    text: SegmentText,
    /// `true` allows special tokens (plain control spelling or pieced tag via
    /// [`PromptSegment::piece_allow_special`]); `false` forces ordinary BPE.
    allow_special: bool,
    /// 1-based sealed static tag ID (`0` when uncached; `1..=SEAM_TAG_COUNT` pieced
    /// via [`k3_tags::STATIC_SEAM_TABLES`]; `48..=STATIC_TAG_COUNT` unsplit cached).
    tag_id: u8,
}

/// Compares encoding behavior: text, special-token permission, and piecewise seam offsets
/// (ignoring tag IDs on unsplit tags).
impl PartialEq for PromptSegment {
    fn eq(&self, other: &Self) -> bool {
        self.allow_special == other.allow_special
            && self.text == other.text
            && self.seam_offsets() == other.seam_offsets()
    }
}

impl Eq for PromptSegment {}

const _: () = assert!(size_of::<PromptSegment>() == 32);

impl PromptSegment {
    pub(crate) fn control(text: impl Into<String>) -> Self {
        Self {
            text: SegmentText(Cow::Owned(text.into())),
            allow_special: true,
            tag_id: 0,
        }
    }

    pub(crate) fn text(text: impl Into<String>) -> Self {
        Self {
            text: SegmentText(Cow::Owned(text.into())),
            allow_special: false,
            tag_id: 0,
        }
    }

    #[inline]
    pub(crate) fn static_text(text: &'static str) -> Self {
        Self {
            text: SegmentText(Cow::Borrowed(text)),
            allow_special: false,
            tag_id: 0,
        }
    }

    #[inline(always)]
    pub(crate) const fn from_static_tag<const CTRL: bool>(tag: k3_tags::SealedTag<CTRL>) -> Self {
        let (text, tag_id) = tag.parts();
        Self {
            text: SegmentText(Cow::Borrowed(text)),
            allow_special: CTRL,
            tag_id,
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

    /// 0-based index into [`super::kimi_k3_xtml::StaticTagIdCache`] for sealed tags (`tag_id - 1`).
    #[inline(always)]
    pub(crate) fn tag_index(&self) -> Option<usize> {
        self.tag_id
            .checked_sub(1)
            .filter(|&i| usize::from(i) < STATIC_TAG_COUNT)
            .map(usize::from)
    }

    #[cfg(test)]
    #[inline(always)]
    pub(super) fn has_seams(&self) -> bool {
        self.tag_id != 0 && usize::from(self.tag_id) <= SEAM_TAG_COUNT
    }

    #[inline]
    pub(crate) fn seam_offsets(&self) -> &'static [u8] {
        match usize::from(self.tag_id) {
            0 => &[],
            i if i > SEAM_TAG_COUNT && i <= STATIC_TAG_COUNT => &[],
            i => k3_tags::STATIC_SEAM_TABLES[i - 1],
        }
    }

    /// Whether `piece` may resolve as a special token. Pieced control tags
    /// (`!seam_offsets().is_empty()`) mix structural `<|...|>` markers with plain
    /// words and must be encoded piece by piece through this method, never as one
    /// control spelling; unsplit segments defer directly to `allow_special`.
    #[inline(always)]
    pub(crate) fn piece_allow_special(&self, piece: &str) -> bool {
        self.allow_special
            && (self.seam_offsets().is_empty()
                || (piece.starts_with("<|") && piece.ends_with("|>")))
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
            tag_id: (STATIC_TAG_COUNT + 1) as u8,
        };
        assert!(broken.tag_index().is_none());
        assert!(!broken.has_seams());
        let cache = super::super::kimi_k3_xtml::StaticTagIdCache::default();
        assert!(cache.get(&broken).is_none());
        assert!(cache.fill(&broken, |_| Ok(vec![1])).is_err());
        let err = std::panic::catch_unwind(|| broken.seam_offsets())
            .expect_err("out-of-range tag_id must panic in seam_offsets");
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

    #[test]
    fn prompt_segment_tag_index_and_equality() {
        for (label, seg) in [
            ("control", PromptSegment::control("c")),
            ("text", PromptSegment::text("t")),
            ("static_text", PromptSegment::static_text("s")),
        ] {
            assert_eq!(seg.tag_index(), None, "{label}: tag_index");
            assert!(seg.seam_offsets().is_empty(), "{label}: seams");
        }
        let all = super::super::tests::all_static_tag_segments();
        assert_eq!(SEAM_TAG_COUNT, 47);
        assert_eq!(STATIC_TAG_COUNT, 54);
        for (idx, seg) in all.iter().enumerate() {
            let tag_id = idx + 1;
            assert_eq!(
                seg.tag_index(),
                Some(idx),
                "0-based idx={idx} (tag_id={tag_id})"
            );
            assert_eq!(
                seg.seam_offsets().is_empty(),
                tag_id > SEAM_TAG_COUNT,
                "tag_id={tag_id} seams"
            );
            let want_ctrl = matches!(tag_id, 1..=3 | 7..=10 | 37..=47 | 52..=54);
            assert_eq!(
                seg.allow_special(),
                want_ctrl,
                "tag_id={tag_id} (idx={idx}) allow_special"
            );
        }
        let user = PromptSegment::from_static_tag(k3_tags::ROLE_USER_PLAIN);
        assert_eq!(user.tag_index(), Some(0));
        assert_ne!(
            user,
            PromptSegment::static_text("<|open|>message role=\"user\"<|sep|>")
        );
        assert_ne!(
            PromptSegment::control("think"),
            PromptSegment::text("think")
        );
        assert_ne!(
            PromptSegment::text("think"),
            PromptSegment::text("response")
        );
        assert_eq!(
            PromptSegment::from_static_tag(k3_tags::TRUE_VAL),
            PromptSegment::static_text("true")
        );
        assert_eq!(
            PromptSegment::from_static_tag(k3_tags::OPEN),
            PromptSegment::control(super::super::kimi_k3_xtml::OPEN_TOKEN)
        );
        assert!(format!(
            "{:?}",
            PromptSegment::from_static_tag(k3_tags::CLOSE_MESSAGE_EOM)
        )
        .contains("tag_id: 47"));
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "slot 0")]
    fn static_tag_cache_debug_check_panics_on_forged_pair() {
        let cache = super::super::kimi_k3_xtml::StaticTagIdCache::default();
        let canonical = PromptSegment::from_static_tag(k3_tags::ROLE_USER_PLAIN);
        let filled = cache.fill(&canonical, |_| Ok(vec![1, 2])).unwrap();
        assert_eq!(filled, &[1, 2]);
        let forged = PromptSegment {
            text: SegmentText(Cow::Borrowed("forged")),
            allow_special: false,
            tag_id: 1,
        };
        let _ = cache.get(&forged);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "slot 0")]
    fn static_tag_cache_debug_check_panics_on_lost_race_forged_pair() {
        let cache = super::super::kimi_k3_xtml::StaticTagIdCache::default();
        let canonical = PromptSegment::from_static_tag(k3_tags::ROLE_USER_PLAIN);
        let _ = cache.fill(&canonical, |_| Ok(vec![1, 2])).unwrap();
        let forged = PromptSegment {
            text: SegmentText(Cow::Borrowed("forged")),
            allow_special: false,
            tag_id: 1,
        };
        let _ = cache.fill(&forged, |_| Ok(vec![9]));
    }

    #[test]
    fn piece_allow_special_is_false_for_every_unsealed_text_constructor_and_marker() {
        let markers = ["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"];
        type Ctor = (&'static str, fn(&'static str) -> PromptSegment);
        let constructors: [Ctor; 2] = [
            ("text", |s| PromptSegment::text(s)),
            ("static_text", PromptSegment::static_text),
        ];
        for (ctor, build) in constructors {
            for marker in markers {
                let exact = build(marker);
                assert!(
                    !exact.piece_allow_special(marker),
                    "{ctor} exact {marker:?} must never allow_special"
                );
                let wrapped = format!("x{marker}y");
                let sub = build(marker);
                assert!(
                    !sub.piece_allow_special(&wrapped),
                    "{ctor} substring {wrapped:?} must never allow_special"
                );
                let text_wrapped = PromptSegment::text(wrapped.clone());
                assert!(
                    !text_wrapped.piece_allow_special(&wrapped),
                    "text substring {wrapped:?} must never allow_special"
                );
                assert!(
                    !text_wrapped.piece_allow_special(marker),
                    "text segment given marker piece {marker:?} must never allow_special"
                );
            }
        }
        for marker in markers {
            assert!(
                !PromptSegment::from_static_tag(k3_tags::TRUE_VAL).piece_allow_special(marker),
                "non-control StaticTag must never allow_special on {marker:?}"
            );
            let wrapped = format!("x{marker}y");
            assert!(
                !PromptSegment::from_static_tag(k3_tags::ROLE_USER_PLAIN)
                    .piece_allow_special(&wrapped),
                "pieced control tag substring {wrapped:?} must not allow_special"
            );
        }
        assert!(
            !PromptSegment::from_static_tag(k3_tags::ROLE_USER_PLAIN)
                .piece_allow_special("message"),
            "pieced control tag inner word must stay plain text"
        );
        for unsplit in ["[EOS]", "</think>", "x<|open|>y"] {
            assert!(
                PromptSegment::control(unsplit).piece_allow_special(unsplit),
                "unsplit control segment {unsplit:?} must preserve allow_special"
            );
        }
    }
}
