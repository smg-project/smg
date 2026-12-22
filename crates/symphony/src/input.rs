/// Byte offsets into the delta's text (`end` exclusive); each listed token has exactly one span
/// with `continued == false`, possibly zero-width, and only that one is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenSpan {
    pub token_id: u32,
    pub start: usize,
    pub end: usize,
    pub continued: bool,
}

impl TokenSpan {
    /// This checks the layout, not the `continued` flags.
    pub fn partitions(text: &str, spans: &[TokenSpan]) -> bool {
        let mut at = 0;
        for span in spans {
            if span.start != at || span.end < span.start || !text.is_char_boundary(span.end) {
                return false;
            }
            at = span.end;
        }
        at == text.len()
    }
}

/// How the engine said the stream ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineFinish {
    /// A driver that knows a request's stop sequence matched hands that end over as `Other`, since
    /// a stop sequence never completes a call; one that cannot tell gives `Stop`.
    Stop,
    Length,
    Abort,
    Other(String),
}

/// One step of a parser's lifecycle. Fed in order: one `Prompt`, any number of `Delta`s, one `End`.
#[derive(Clone, Debug)]
pub enum Input<'a> {
    Prompt {
        token_ids: &'a [u32],
        /// The same prompt decoded with special tokens kept.
        text: &'a str,
    },
    Delta {
        token_ids: &'a [u32],
        text: &'a str,
        spans: &'a [TokenSpan],
    },
    End {
        finish: EngineFinish,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(token_id: u32, start: usize, end: usize) -> TokenSpan {
        TokenSpan {
            token_id,
            start,
            end,
            continued: false,
        }
    }

    fn continued(token_id: u32, start: usize, end: usize) -> TokenSpan {
        TokenSpan {
            continued: true,
            ..span(token_id, start, end)
        }
    }

    #[test]
    fn spans_that_partition_the_text_are_accepted() {
        assert!(TokenSpan::partitions(
            "héllo",
            &[span(1, 0, 3), span(2, 3, 6)]
        ));
        assert!(TokenSpan::partitions("", &[]));
        assert!(TokenSpan::partitions("", &[span(9, 0, 0)]));
    }

    #[test]
    fn zero_width_spans_for_hidden_or_held_tokens_are_allowed() {
        assert!(TokenSpan::partitions(
            "ab",
            &[span(7, 0, 0), span(1, 0, 1), span(2, 1, 2), span(8, 2, 2)]
        ));
    }

    #[test]
    fn bytes_released_late_are_continued_spans_of_the_earlier_token() {
        assert!(TokenSpan::partitions("ab", &[span(4, 0, 2), span(5, 2, 2)]));
        assert!(TokenSpan::partitions(
            "<c",
            &[continued(5, 0, 1), span(6, 1, 2)]
        ));
    }

    #[test]
    fn gaps_overlaps_short_coverage_and_split_characters_are_rejected() {
        assert!(!TokenSpan::partitions(
            "abc",
            &[span(1, 0, 1), span(2, 2, 3)]
        ));
        assert!(!TokenSpan::partitions(
            "abc",
            &[span(1, 0, 2), span(2, 1, 3)]
        ));
        assert!(!TokenSpan::partitions("abc", &[span(1, 0, 2)]));
        assert!(!TokenSpan::partitions("é", &[span(1, 0, 1), span(2, 1, 2)]));
    }
}
