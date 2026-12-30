//! What the tag-based call syntaxes share: the calls in the table's block or as tags of their
//! own, and the arguments a tool's schema asks for as pairs of the syntax's own tags.

use serde_json::Value;

use super::{
    block_of,
    schema::{self, shape, string_const},
    CallMarkers, Count, Grammar, Tag, WayIn,
};

pub(super) fn in_block(
    markers: &CallMarkers<'_>,
    ways_in: &[WayIn<'_>],
    calls: Vec<(String, Grammar, String)>,
    count: Count<'_>,
    inside: impl FnOnce(Grammar) -> Grammar,
) -> Grammar {
    match markers.block.as_ref() {
        Some(block) => {
            let one_call = Grammar::Or(
                calls
                    .into_iter()
                    .map(|(begin, content, end)| {
                        Grammar::Sequence(vec![
                            Grammar::ConstString(begin),
                            content,
                            Grammar::ConstString(end),
                        ])
                    })
                    .collect(),
            );
            block_of(ways_in, inside(one_call), block.close, count)
        }
        None => count.triggered(
            vec![markers.call_open.to_string()],
            calls
                .into_iter()
                .map(|(begin, content, end)| Tag::new(begin, content, end))
                .collect(),
        ),
    }
}

/// Bytes of string `const` literals one call may spell before falling back to value text.
pub(super) const LITERAL_BYTES: usize = 256 * 1024;
const CDATA_OPEN: &str = "<![CDATA[";
const CDATA_CLOSE: &str = "]]>";

fn needs_cdata(value: &str) -> bool {
    !value.is_empty() && (CDATA_OPEN.starts_with(value) || value.starts_with(CDATA_OPEN))
}

pub(super) fn arguments(
    parameters: &Value,
    ends: &Ends<'_>,
    argument: impl Fn(Grammar, Grammar) -> Grammar,
    any: impl FnOnce() -> Grammar,
) -> Grammar {
    let text = || ends.text();
    let mut budget = LITERAL_BYTES;
    schema::arguments(
        parameters,
        |key, property, definitions| {
            let value = string_const(property, definitions)
                .and_then(|value| ends.literal(value, &mut budget))
                .map(Grammar::ConstString)
                .unwrap_or_else(|| {
                    shape(property, definitions, text).map_or_else(text, |(_, value)| value)
                });
            argument(Grammar::ConstString(key.to_string()), value)
        },
        || Grammar::Star(Box::new(any())),
    )
}

/// What a value or a free argument's key cannot hold: its closing tag, the next parameter's
/// opening word (`next_open`, value text to the reader, held out so a model that leaves out the
/// close stops before it), and the table's terminals out of the arguments state.
pub(super) struct Ends<'a> {
    pub(super) close: &'a str,
    pub(super) next_open: &'a str,
    pub(super) call_exits: &'a [&'a str],
    pub(super) cdata: bool,
}

impl Ends<'_> {
    pub(super) fn text(&self) -> Grammar {
        self.until(&[self.close, self.next_open])
    }

    pub(super) fn takes_literal(&self, value: &str) -> bool {
        !value.contains(self.close) && !self.call_exits.iter().any(|exit| value.contains(exit))
    }

    /// `value` as the literal the reader reads back verbatim, within `budget`; `None` when it
    /// holds a delimiter, needs CDATA while holding `]]>`, or exceeds `budget`.
    pub(super) fn literal(&self, value: &str, budget: &mut usize) -> Option<String> {
        if !self.takes_literal(value) {
            return None;
        }
        let wrap = self.cdata && needs_cdata(value);
        if wrap && value.contains(CDATA_CLOSE) {
            return None;
        }
        let cost = value.len()
            + if wrap {
                CDATA_OPEN.len() + CDATA_CLOSE.len()
            } else {
                0
            };
        if cost > *budget {
            return None;
        }
        *budget -= cost;
        Some(if wrap {
            format!("{CDATA_OPEN}{value}{CDATA_CLOSE}")
        } else {
            value.to_string()
        })
    }

    pub(super) fn until(&self, tags: &[&str]) -> Grammar {
        self.excluding(tags, |word| word)
    }

    /// Text before a fixed `end` character that completes none of `tags` and no call exit.
    pub(super) fn until_before(&self, end: char, tags: &[&str]) -> Grammar {
        self.excluding(tags, |word| {
            word.strip_suffix(end)
                .filter(|rest| !rest.is_empty())
                .unwrap_or(word)
        })
    }

    fn excluding<'a>(&'a self, tags: &[&'a str], each: impl Fn(&'a str) -> &'a str) -> Grammar {
        let excludes = tags
            .iter()
            .chain(self.call_exits.iter())
            .map(|word| each(word).to_string())
            .collect();
        Grammar::AnyText { excludes }
    }
}
