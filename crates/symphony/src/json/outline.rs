//! The outline of a tool-call object as it arrives: its name, and where its arguments are as a byte
//! span into the model's own text.

use std::{borrow::Cow, ops::Range};

use super::prefix::Prefix;

/// What the object so far reveals about the call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outline {
    pub name: Option<String>,
    pub name_end: usize,
    pub arguments: Option<Span>,
    /// An arguments member's key has arrived, whether or not its value began: an object whose
    /// outline stops at a delimiter where the value should start has the key and no span.
    pub arguments_named: bool,
    /// One past the object's closing brace, once it has arrived.
    pub close: Option<usize>,
}

impl Outline {
    #[cfg(test)]
    pub fn complete(&self) -> bool {
        self.close.is_some()
    }

    fn member_named(&self, key: &str, keys: Option<[u8; 2]>) -> Member {
        let (name, arguments) = match keys {
            Some([name, arguments]) => (
                NAME_KEYS.get(usize::from(name)) == Some(&key),
                ARGUMENTS_KEYS.get(usize::from(arguments)) == Some(&key),
            ),
            None => (NAME_KEYS.contains(&key), ARGUMENTS_KEYS.contains(&key)),
        };
        if name && self.name.is_none() {
            Member::Name
        } else if arguments && self.arguments.is_none() {
            Member::Arguments
        } else {
            Member::Other
        }
    }
}

/// A value's place in the text the outline was taken from: byte offsets, the end exclusive and
/// known only once the value is complete. `text` and `range` take that same text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: Option<usize>,
}

impl Span {
    /// The value's bytes so far: up to its end when it is complete, else to the end of `text`.
    pub fn text<'a>(&self, text: &'a str) -> &'a str {
        &text[self.range(text)]
    }

    /// The bytes of the value as a range, for callers that index the text themselves.
    pub fn range(&self, text: &str) -> Range<usize> {
        self.start..self.end.unwrap_or(text.len())
    }
}

const NAME_KEYS: [&str; 2] = ["name", "tool_name"];
const ARGUMENTS_KEYS: [&str; 3] = ["arguments", "parameters", "args"];

#[cfg(test)]
pub fn outline(text: &str) -> Outline {
    let mut scanner = Scanner::default();
    scanner.advance(text);
    scanner.found().clone()
}

/// Keeps its place and state between pieces: `advance` takes the whole text so far, which must grow
/// only by appending, and reads only what came after the last call.
#[derive(Clone, Debug, Default)]
pub struct Scanner {
    found: Outline,
    at: usize,
    stage: Stage,
    judging: bool,
    judge: Option<Box<Prefix>>,
    keys: Option<[u8; 2]>,
}

#[derive(Clone, Debug, Default)]
enum Stage {
    #[default]
    Start,
    /// After the brace or a comma, before a key.
    Member,
    /// Inside the key's string, which opened at `start`.
    Key { start: usize, escaped: bool },
    /// After the key, before the colon.
    Colon { key: Member },
    /// After the colon, before the value.
    ValueStart { key: Member },
    Value {
        key: Member,
        start: usize,
        shape: Shape,
    },
    /// Nothing more is read: the object closed, or the outline stopped where it could say nothing
    /// it would have to take back.
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Member {
    Name,
    Arguments,
    Other,
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    String {
        escaped: bool,
    },
    Container {
        depth: usize,
        in_string: bool,
        escaped: bool,
    },
    Scalar,
}

enum Read {
    Inside,
    Last,
    Past,
}

impl Shape {
    fn opened_by(c: char) -> Self {
        match c {
            '"' => Self::String { escaped: false },
            '{' | '[' => Self::Container {
                depth: 1,
                in_string: false,
                escaped: false,
            },
            _ => Self::Scalar,
        }
    }

    fn read(&mut self, c: char) -> Read {
        match self {
            Self::String { escaped } => match (*escaped, c) {
                (true, _) => {
                    *escaped = false;
                    Read::Inside
                }
                (false, '\\') => {
                    *escaped = true;
                    Read::Inside
                }
                (false, '"') => Read::Last,
                _ => Read::Inside,
            },
            Self::Container {
                depth,
                in_string,
                escaped,
            } => match (*in_string, *escaped, c) {
                (true, true, _) => {
                    *escaped = false;
                    Read::Inside
                }
                (true, false, '\\') => {
                    *escaped = true;
                    Read::Inside
                }
                (true, false, '"') => {
                    *in_string = false;
                    Read::Inside
                }
                (true, false, _) => Read::Inside,
                (false, _, '"') => {
                    *in_string = true;
                    Read::Inside
                }
                (false, _, '{' | '[') => {
                    *depth += 1;
                    Read::Inside
                }
                (false, _, '}' | ']') => {
                    *depth -= 1;
                    if *depth == 0 {
                        Read::Last
                    } else {
                        Read::Inside
                    }
                }
                _ => Read::Inside,
            },
            Self::Scalar => {
                if matches!(c, ',' | '}' | ']') || c.is_whitespace() {
                    Read::Past
                } else {
                    Read::Inside
                }
            }
        }
    }
}

impl Scanner {
    /// What the text so far reveals.
    pub fn found(&self) -> &Outline {
        &self.found
    }

    /// `None` while the object is being read, and once it has closed.
    pub fn stopped_at(&self) -> Option<usize> {
        (matches!(self.stage, Stage::Done) && self.found.close.is_none()).then_some(self.at)
    }

    pub(crate) fn in_string(&self) -> bool {
        match &self.stage {
            Stage::Key { .. } => true,
            Stage::Value { shape, .. } => matches!(
                shape,
                Shape::String { .. }
                    | Shape::Container {
                        in_string: true,
                        ..
                    }
            ),
            _ => false,
        }
    }

    /// The outline also stops where a member's value other than the arguments stops being a JSON
    /// prefix (`true</f>`), at the byte that broke it or at the first letter of a word no literal.
    #[must_use]
    pub fn judging_values(mut self) -> Self {
        self.judging = true;
        self
    }

    /// A key that is not one of the keys a call's name or arguments can stand at leaves every one
    /// of them read.
    #[must_use]
    pub fn keyed(mut self, name: &str, arguments: &str) -> Self {
        let place = |keys: &[&str], key: &str| {
            let at = keys.iter().position(|k| *k == key)?;
            u8::try_from(at).ok()
        };
        self.keys = place(&NAME_KEYS, name)
            .zip(place(&ARGUMENTS_KEYS, arguments))
            .map(|(name, arguments)| [name, arguments]);
        self
    }

    fn judged(&mut self, text: &str, at: usize, c: char) -> Option<usize> {
        self.judge
            .as_mut()
            .and_then(|judge| judge.feed(&text[at..at + c.len_utf8()]))
    }

    /// Read the bytes of `text` that came after the last call; `text` holds every byte fed so far,
    /// in order.
    pub fn advance(&mut self, text: &str) {
        while self.at < text.len() {
            if matches!(self.stage, Stage::Done) {
                return;
            }
            self.at += self.quiet_run(&text.as_bytes()[self.at..]);
            let Some(c) = text[self.at..].chars().next() else {
                return;
            };
            let consumed = self.step(text, c);
            if consumed {
                self.at += c.len_utf8();
            }
        }
    }

    /// Every byte that ends a run is ASCII, so the run ends on a character boundary.
    fn quiet_run(&self, rest: &[u8]) -> usize {
        let string_body = |b: u8| b == b'"' || b == b'\\';
        match &self.stage {
            Stage::Start | Stage::Colon { .. } | Stage::ValueStart { .. } => {
                bytes_before(rest, |b| !b.is_ascii_whitespace())
            }
            Stage::Member => bytes_before(rest, |b| !b.is_ascii_whitespace() && b != b','),
            Stage::Key { escaped: false, .. } => bytes_before(rest, string_body),
            Stage::Value { shape, .. } if self.judge.is_none() => match shape {
                Shape::String { escaped: false }
                | Shape::Container {
                    in_string: true,
                    escaped: false,
                    ..
                } => bytes_before(rest, string_body),
                Shape::Container {
                    in_string: false, ..
                } => bytes_before(rest, |b| matches!(b, b'"' | b'{' | b'[' | b'}' | b']')),
                _ => 0,
            },
            _ => 0,
        }
    }

    /// One character; whether it was consumed, or is to be read again in the next stage.
    fn step(&mut self, text: &str, c: char) -> bool {
        let at = self.at;
        match &mut self.stage {
            Stage::Start => {
                if c.is_whitespace() {
                    return true;
                }
                self.stage = if c == '{' { Stage::Member } else { Stage::Done };
                c == '{'
            }
            Stage::Member => match c {
                _ if c.is_whitespace() || c == ',' => true,
                '}' => {
                    self.found.close = Some(at + 1);
                    self.stage = Stage::Done;
                    true
                }
                '"' => {
                    self.stage = Stage::Key {
                        start: at,
                        escaped: false,
                    };
                    true
                }
                _ => {
                    self.stage = Stage::Done;
                    false
                }
            },
            Stage::Key { start, escaped } => {
                match (*escaped, c) {
                    (true, _) => *escaped = false,
                    (false, '\\') => *escaped = true,
                    (false, '"') => {
                        let key = decode_string(&text[*start..=at]).map_or(Member::Other, |key| {
                            self.found.member_named(&key, self.keys)
                        });
                        if key == Member::Arguments {
                            self.found.arguments_named = true;
                        }
                        self.stage = Stage::Colon { key };
                    }
                    _ => {}
                }
                true
            }
            Stage::Colon { key } => {
                if c.is_whitespace() {
                    return true;
                }
                self.stage = if c == ':' {
                    Stage::ValueStart { key: *key }
                } else {
                    Stage::Done
                };
                c == ':'
            }
            Stage::ValueStart { key } => {
                if c.is_whitespace() {
                    return true;
                }
                if matches!(c, ',' | '}' | ']' | ':') {
                    // A delimiter where a value should start: the object is malformed from
                    // here, and the outline says nothing it would have to take back.
                    self.stage = Stage::Done;
                    return false;
                }
                let key = *key;
                if key == Member::Arguments {
                    self.found.arguments = Some(Span {
                        start: at,
                        end: None,
                    });
                }
                self.judge = (self.judging && key != Member::Arguments).then(Box::default);
                if self.judged(text, at, c).is_some() {
                    self.stage = Stage::Done;
                    return false;
                }
                self.stage = Stage::Value {
                    key,
                    start: at,
                    shape: Shape::opened_by(c),
                };
                true
            }
            Stage::Value { key, start, shape } => {
                let (key, start) = (*key, *start);
                let end = match shape.read(c) {
                    Read::Inside => None,
                    Read::Last => Some(at + c.len_utf8()),
                    Read::Past => {
                        self.value_ends(text, key, start, at);
                        return false;
                    }
                };
                if let Some(from) = self.judged(text, at, c) {
                    self.at = start + from;
                    self.stage = Stage::Done;
                    return false;
                }
                if let Some(end) = end {
                    self.value_ends(text, key, start, end);
                }
                true
            }
            Stage::Done => false,
        }
    }

    fn value_ends(&mut self, text: &str, key: Member, start: usize, end: usize) {
        match key {
            Member::Name => {
                self.found.name = decode_string(&text[start..end]).map(Cow::into_owned);
                self.found.name_end = end;
            }
            Member::Arguments => {
                if let Some(span) = &mut self.found.arguments {
                    span.end = Some(end);
                }
            }
            Member::Other => {}
        }
        self.judge = None;
        self.stage = Stage::Member;
    }
}

fn decode_string(quoted: &str) -> Option<Cow<'_, str>> {
    let plain = quoted
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .filter(|inner| !inner.bytes().any(|b| matches!(b, b'"' | b'\\' | 0..=0x1f)));
    match plain {
        Some(inner) => Some(Cow::Borrowed(inner)),
        None => serde_json::from_str(quoted).ok().map(Cow::Owned),
    }
}

fn bytes_before(rest: &[u8], stop: impl Fn(u8) -> bool) -> usize {
    rest.iter().position(|&b| stop(b)).unwrap_or(rest.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL: &str = r#"{"name": "get_weather", "arguments": {"city": "Paris", "days": [1, 2]}}"#;

    #[test]
    fn a_complete_call_gives_its_name_its_arguments_bytes_and_the_close() {
        let found = outline(CALL);
        assert_eq!(found.name.as_deref(), Some("get_weather"));
        let arguments = found.arguments.expect("arguments");
        assert_eq!(
            arguments.text(CALL),
            r#"{"city": "Paris", "days": [1, 2]}"#,
            "the model's own bytes, spacing included"
        );
        assert_eq!(arguments.end, Some(CALL.len() - 1));
        assert_eq!(found.close, Some(CALL.len()));
    }

    #[test]
    fn whitespace_of_every_kind_and_brackets_inside_strings_leave_the_outline_as_written() {
        let text = "{ \t\u{b}\u{a0}\"name\" \u{c}: \"f\" , \"arguments\" :\r\n\
                    {\"a\": [1, \"\\\"]}\"], \"b\": \"\u{e9}\"}}  after";
        let found = outline(text);
        assert_eq!(found.name.as_deref(), Some("f"));
        let arguments = found.arguments.clone().expect("arguments");
        assert_eq!(
            arguments.text(text),
            "{\"a\": [1, \"\\\"]}\"], \"b\": \"\u{e9}\"}"
        );
        assert_eq!(found.close, Some(text.len() - "  after".len()));
        for cut in (0..=text.len()).filter(|&cut| text.is_char_boundary(cut)) {
            let mut pieces = Scanner::default();
            pieces.advance(&text[..cut]);
            pieces.advance(text);
            assert_eq!(pieces.found(), &found, "cut at {cut}");
        }
    }

    #[test]
    fn every_cut_of_a_call_is_a_prefix_of_the_outline_of_the_whole() {
        let whole = outline(CALL);
        let whole_arguments = whole.arguments.clone().expect("arguments");
        for cut in 0..=CALL.len() {
            if !CALL.is_char_boundary(cut) {
                continue;
            }
            let found = outline(&CALL[..cut]);
            assert!(
                found.name.is_none() || found.name == whole.name,
                "cut at {cut}: a name, once seen, is the final name"
            );
            if let Some(arguments) = &found.arguments {
                assert_eq!(arguments.start, whole_arguments.start, "cut at {cut}");
                assert!(
                    arguments.end.is_none() || arguments.end == whole_arguments.end,
                    "cut at {cut}: an end, once seen, is the final end"
                );
                assert!(
                    whole_arguments
                        .text(CALL)
                        .starts_with(arguments.text(&CALL[..cut])),
                    "cut at {cut}: the bytes so far are a prefix of the final bytes"
                );
            }
            assert_eq!(found.complete(), cut == CALL.len(), "cut at {cut}");
        }
    }

    #[test]
    fn a_scanner_fed_piece_by_piece_finds_what_the_whole_texts_outline_finds() {
        let texts = [
            CALL,
            r#"{"name": "f", "arguments": "{\"a\": 1}", "n": 42, "x": [1, {"y": "]"}]}"#,
            r#"{"name": "f", "arguments": {"a": 1}, "strict": true</f>"#,
            r#"{"name": "f", "arguments": {"a": 1}, "meta": {"x": 1</f>"#,
            r#"{"name": "f", "arguments": {"a": 1}, "flag": nux}"#,
            r#"{"arguments": {"a": [1, 2]}, "name": "f", junk}"#,
            r#"{"name": "météo", "arguments": {"ville": "Zürich 🌍"}}  after"#,
        ];
        for text in texts {
            for judging in [false, true] {
                let scanner = || {
                    let scanner = Scanner::default();
                    if judging {
                        scanner.judging_values()
                    } else {
                        scanner
                    }
                };
                let mut whole = scanner();
                whole.advance(text);
                for cut in (0..=text.len()).filter(|&cut| text.is_char_boundary(cut)) {
                    let mut pieces = scanner();
                    pieces.advance(&text[..cut]);
                    pieces.advance(text);
                    let place = format!("{text:?} cut at {cut}, judging {judging}");
                    assert_eq!(pieces.found(), whole.found(), "{place}");
                    assert_eq!(pieces.stopped_at(), whole.stopped_at(), "{place}");
                }
            }
        }
    }

    #[test]
    fn the_arguments_span_opens_with_the_first_byte_of_the_value() {
        let text = r#"{"name": "f", "arguments": "#;
        assert_eq!(outline(text).arguments, None, "the value has not started");
        let text = r#"{"name": "f", "arguments": {"#;
        assert_eq!(
            outline(text).arguments,
            Some(Span {
                start: 27,
                end: None
            })
        );
        let text = r#"{"name": "f", "arguments": {"a": "#;
        assert_eq!(
            outline(text).arguments.map(|s| s.text(text).to_string()),
            Some(r#"{"a": "#.into())
        );
    }

    #[test]
    fn the_name_appears_only_when_its_string_is_whole() {
        assert_eq!(outline(r#"{"name": "get_wea"#).name, None);
        assert_eq!(outline(r#"{"name": "get_weather"#).name, None);
        assert_eq!(
            outline(r#"{"name": "get_weather""#).name.as_deref(),
            Some("get_weather")
        );
        assert_eq!(
            outline(r#"{"name": "café \"x\""}"#).name.as_deref(),
            Some("café \"x\""),
            "the name is the decoded string"
        );
    }

    #[test]
    fn a_key_with_no_escape_is_read_where_it_stands() {
        let quoted = r#""arguments""#;
        let key = decode_string(quoted).expect("a whole string");
        assert_eq!(&*key, "arguments");
        assert_eq!(key.as_ptr(), quoted[1..].as_ptr(), "the key was copied");
        assert_eq!(decode_string(r#""n\u0061me""#).as_deref(), Some("name"));
        assert_eq!(decode_string(" \"name\" ").as_deref(), Some("name"));
        assert_eq!(decode_string("\"na\u{1}me\"").as_deref(), None);
        assert_eq!(decode_string(r#""na"me""#).as_deref(), None);
    }

    #[test]
    fn arguments_may_come_before_the_name() {
        let text = r#"{"arguments": {"city": "Paris"}, "name": "get_weather"}"#;
        let found = outline(text);
        assert_eq!(found.name.as_deref(), Some("get_weather"));
        assert_eq!(
            found.arguments.expect("arguments").text(text),
            r#"{"city": "Paris"}"#
        );
        assert_eq!(found.close, Some(text.len()));
        let cut = &text[..r#"{"arguments": {"city": "Paris"}, "na"#.len()];
        let found = outline(cut);
        assert_eq!(found.name, None);
        assert_eq!(found.arguments.expect("arguments").end, Some(31));
    }

    #[test]
    fn the_old_crates_other_member_names_count_too() {
        let text = r#"{"tool_name": "f", "parameters": {"a": 1}}"#;
        let found = outline(text);
        assert_eq!(found.name.as_deref(), Some("f"));
        assert_eq!(
            found.arguments.expect("arguments").text(text),
            r#"{"a": 1}"#
        );
    }

    #[test]
    fn inklings_args_names_the_arguments_for_every_syntax_that_reads_the_outline() {
        let text = r#"{"name": "f", "args": {"a": 1}}"#;
        let found = outline(text);
        assert_eq!(found.name.as_deref(), Some("f"));
        assert_eq!(
            found.arguments.expect("arguments").text(text),
            r#"{"a": 1}"#
        );
        let text = r#"{"name": "f", "arguments": {"a": 1}, "args": {"b": 2}}"#;
        assert_eq!(
            outline(text).arguments.expect("arguments").text(text),
            r#"{"a": 1}"#
        );
    }

    #[test]
    fn a_keyed_scanner_reads_the_name_and_the_arguments_at_the_shapes_keys_alone() {
        let text = r#"{"name": "g", "args": {"b": 2}, "tool_name": "f", "parameters": {"a": 1}}"#;
        let mut scanner = Scanner::default().keyed("tool_name", "parameters");
        scanner.advance(text);
        let found = scanner.found();
        assert_eq!(found.name.as_deref(), Some("f"));
        assert_eq!(
            found.arguments.as_ref().expect("arguments").text(text),
            r#"{"a": 1}"#
        );
        let mut scanner = Scanner::default().keyed("tool", "parameters");
        scanner.advance(text);
        assert_eq!(scanner.found().name.as_deref(), Some("g"));
    }

    #[test]
    fn string_number_and_literal_arguments_end_where_json_says() {
        let text = r#"{"name": "f", "arguments": "{\"a\": 1}"}"#;
        assert_eq!(
            outline(text).arguments.expect("arguments").text(text),
            r#""{\"a\": 1}""#,
            "a string value is reported quoted, as written; decoding it is the format's call"
        );
        let text = r#"{"name": "f", "arguments": 42}"#;
        assert_eq!(outline(text).arguments.expect("arguments").text(text), "42");
        let text = r#"{"name": "f", "arguments": 42"#;
        assert_eq!(
            outline(text).arguments.expect("arguments").end,
            None,
            "a number at the end of the text may still grow"
        );
        let text = r#"{"name": "f", "arguments": null, "x": 1}"#;
        assert_eq!(
            outline(text).arguments.expect("arguments").text(text),
            "null"
        );
    }

    #[test]
    fn brackets_and_quotes_inside_strings_do_not_count() {
        let text = r#"{"name": "f", "arguments": {"q": "a } ] \" {", "n": [1, "]"]}}"#;
        let found = outline(text);
        assert_eq!(
            found.arguments.expect("arguments").text(text),
            r#"{"q": "a } ] \" {", "n": [1, "]"]}"#
        );
        assert_eq!(found.close, Some(text.len()));
    }

    #[test]
    fn a_delimiter_where_a_value_should_start_ends_the_outline_without_a_span() {
        for text in [
            r#"{"arguments": }"#,
            r#"{"arguments": ,}"#,
            r#"{"arguments": ]"#,
            r#"{"arguments": :"#,
        ] {
            let found = outline(text);
            assert_eq!(found.arguments, None, "{text:?}: no value, so no span");
            assert!(
                !found.complete(),
                "{text:?}: a malformed object does not close"
            );
        }
        assert_eq!(outline(r#"{"name": }"#).name, None);
    }

    #[test]
    fn the_outline_says_where_it_stopped_short_of_the_close() {
        let stopped = |text: &str| {
            let mut scanner = Scanner::default();
            scanner.advance(text);
            scanner.stopped_at()
        };
        let text = r#"{"name": "f", "arguments": {"a": 1}</f>"#;
        assert_eq!(stopped(text), text.find("</f>"), "a brace left off");
        assert_eq!(
            stopped(r#"{"name": "f", "arguments": {"a": 1}, junk}"#),
            Some(r#"{"name": "f", "arguments": {"a": 1}, "#.len()),
            "text where a member should be"
        );
        assert_eq!(
            stopped(r#"{"name": "f", "arguments": }"#),
            Some(r#"{"name": "f", "arguments": "#.len()),
            "a delimiter where a value should start"
        );
        assert_eq!(stopped("  x"), Some(2), "no object at all");
        assert_eq!(stopped(r#"{"name": "f"}"#), None, "closed, not stopped");
        assert_eq!(stopped(r#"{"name": "f", "arg"#), None, "still reading");
        assert_eq!(stopped(""), None);
    }

    #[test]
    fn a_judged_value_stops_the_outline_where_it_stops_being_json() {
        let stopped = |text: &str| {
            let mut scanner = Scanner::default().judging_values();
            scanner.advance(text);
            scanner.stopped_at()
        };
        let text = r#"{"name": "f", "arguments": {"a": 1}, "strict": true</f>"#;
        assert_eq!(
            stopped(text),
            text.find("</f>"),
            "a literal runs into the trailer"
        );
        let text = r#"{"name": "f", "arguments": {"a": 1}, "meta": {"x": 1</f>"#;
        assert_eq!(
            stopped(text),
            text.find("</f>"),
            "a container the text cuts"
        );
        let text = r#"{"name": "f", "arguments": {"a": 1}, "flag": nux}"#;
        assert_eq!(
            stopped(text),
            text.find("nux"),
            "a word that is no literal, from its first letter"
        );
        assert_eq!(
            stopped(r#"{"name": "f", "arguments": {"a": 1}, "strict": true}"#),
            None,
            "a whole object closes"
        );
        assert_eq!(
            stopped(r#"{"name": "f", "arguments": 12abc}"#),
            None,
            "the arguments are the caller's to judge"
        );
        let mut scanner = Scanner::default();
        scanner.advance(r#"{"name": "f", "arguments": {"a": 1}, "strict": true</f>"#);
        assert_eq!(
            scanner.stopped_at(),
            None,
            "unjudged, the literal runs on, as the JSON syntax reads it"
        );
    }

    #[test]
    fn the_close_offset_says_how_many_bytes_the_object_took() {
        let text = r#"{"name": "f", "arguments": {}}  </tool_call> more"#;
        let found = outline(text);
        assert_eq!(found.close, Some(r#"{"name": "f", "arguments": {}}"#.len()));
        assert_eq!(&text[found.close.expect("closed")..], "  </tool_call> more");
    }

    #[test]
    fn text_that_is_not_an_object_gives_an_empty_outline() {
        for text in ["", "   ", "[1, 2]", "hello {", r#""name""#] {
            assert_eq!(outline(text), Outline::default(), "{text:?}");
        }
        assert_eq!(
            outline("  \n{"),
            Outline::default(),
            "an open brace alone reveals nothing yet"
        );
    }

    #[test]
    fn multibyte_text_keeps_offsets_on_character_boundaries() {
        let text = r#"{"name": "météo", "arguments": {"ville": "Zürich 🌍"}}"#;
        let found = outline(text);
        assert_eq!(found.name.as_deref(), Some("météo"));
        let arguments = found.arguments.expect("arguments");
        assert!(text.is_char_boundary(arguments.start));
        assert_eq!(arguments.text(text), r#"{"ville": "Zürich 🌍"}"#);
        for cut in 0..=text.len() {
            if text.is_char_boundary(cut) {
                let _ = outline(&text[..cut]);
            }
        }
    }
}
