//! Says where argument bytes stop being a prefix of JSON a strict reader accepts, and stops earlier
//! than [`PartialJson`](super::PartialJson), at the first byte of what that parser tolerates and
//! JSON lacks.

use std::{borrow::Cow, cmp::Ordering};

/// Must match [`PartialJson::DEFAULT_MAX_DEPTH`](crate::json::PartialJson::DEFAULT_MAX_DEPTH).
const DEEPEST: usize = 32;

pub(crate) fn json_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

/// A JSON prefix being judged as its bytes arrive.
#[derive(Clone, Debug)]
pub struct Prefix {
    open: Vec<Container>,
    expect: Expect,
    token: Token,
    at: usize,
    invalid: Option<usize>,
    ended: Option<usize>,
    controls: Vec<Control>,
}

#[derive(Clone, Copy, Debug)]
struct Control {
    at: usize,
    /// Whether a backslash stood right before it, which then opens the escape written for it.
    escaped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expect {
    Value,
    ValueOrClose,
    Key,
    KeyOrClose,
    Colon,
    CommaOrClose,
    End,
}

#[derive(Clone, Copy, Debug)]
enum Token {
    None,
    Str {
        state: Str,
        key: bool,
    },
    Lit {
        start: usize,
        expected: &'static str,
        len: usize,
    },
    Num(Num),
}

#[derive(Clone, Copy, Debug)]
enum Str {
    Text,
    Escape,
    Unicode {
        digits: u8,
        value: u32,
    },
    AfterHigh,
    AfterHighBackslash {
        at: usize,
    },
    /// Inside the low surrogate's `\u`.
    Low {
        digits: u8,
        value: u32,
    },
}

#[derive(Clone, Copy, Debug)]
enum Num {
    Sign,
    Zero,
    Integer,
    Dot,
    Fraction,
    Exponent,
    ExponentSign,
    ExponentDigits,
}

impl Num {
    fn whole(self) -> bool {
        matches!(
            self,
            Num::Zero | Num::Integer | Num::Fraction | Num::ExponentDigits
        )
    }
}

impl Default for Prefix {
    fn default() -> Self {
        Self {
            open: Vec::new(),
            expect: Expect::Value,
            token: Token::None,
            at: 0,
            invalid: None,
            ended: None,
            controls: Vec::new(),
        }
    }
}

impl Prefix {
    /// Returns where the bytes stopped being a prefix, possibly before bytes judged sound earlier
    /// (a word's first letter, an escape's backslash, a top-level value's start); a caller clamps
    /// it to what it passed on.
    pub fn feed(&mut self, bytes: &str) -> Option<usize> {
        let mut offset = 0;
        while let Some(c) = bytes[offset..].chars().next() {
            if self.invalid.is_some() {
                break;
            }
            if let Token::Str {
                state: Str::Text, ..
            } = self.token
            {
                // Plain text inside a string changes nothing the judge holds: pass over it in one
                // scan, up to the next quote, backslash or control character.
                let plain = bytes.as_bytes()[offset..]
                    .iter()
                    .position(|&b| matches!(b, b'"' | b'\\') || b < b' ')
                    .unwrap_or(bytes.len() - offset);
                if plain > 0 {
                    offset += plain;
                    continue;
                }
            }
            let at = self.at + offset;
            self.step(at, c);
            if self.ended.is_none() && self.expect == Expect::End {
                self.ended = Some(if self.invalid == Some(at) {
                    at
                } else {
                    at + c.len_utf8()
                });
            }
            offset += c.len_utf8();
        }
        if self.invalid.is_none() {
            self.at += bytes.len();
        }
        self.invalid
    }

    /// Where the top-level value ended, once something ended it: just past its closing quote or
    /// bracket, or before the character that ended a number or a word.
    pub fn ended(&self) -> Option<usize> {
        self.ended
    }

    /// The bytes read so far, short of a refusal; the next bytes to feed start here.
    pub(crate) fn judged(&self) -> usize {
        self.at
    }

    /// Whether everything read is strictly valid JSON with no raw control character in a string,
    /// and stands in a string's plain text, not inside an escape a marker's `<` would refuse. No
    /// refusal stops in `Str::Text`, so a refused prefix answers no.
    pub(crate) fn in_strict_string(&self) -> bool {
        self.controls.is_empty()
            && matches!(
                self.token,
                Token::Str {
                    state: Str::Text,
                    ..
                }
            )
    }

    /// True also for a number or a literal whole at the end of the bytes (`12`, `null`), which more
    /// bytes could still extend or refuse.
    pub fn whole(&self) -> bool {
        if self.invalid.is_some() || !self.open.is_empty() {
            return false;
        }
        match self.token {
            Token::None => self.expect == Expect::End,
            Token::Lit { expected, len, .. } => len == expected.len(),
            Token::Num(state) => state.whole(),
            Token::Str { .. } => false,
        }
    }

    /// Where the literal being spelled (`nu`) starts, `0` when it is the top-level value; `None`
    /// while no literal is under way.
    pub fn word_start(&self) -> Option<usize> {
        match self.token {
            Token::Lit { start, .. } if self.invalid.is_none() => {
                Some(if self.open.is_empty() { 0 } else { start })
            }
            _ => None,
        }
    }

    /// The backslash of the string escape under way, while it is not yet whole (a `\u` escape until
    /// its four hex digits, a high surrogate until its low half); `None` otherwise.
    pub fn escape_start(&self) -> Option<usize> {
        if self.invalid.is_some() {
            return None;
        }
        match self.token {
            Token::Str {
                state: Str::Escape, ..
            } => Some(self.at - 1),
            Token::Str {
                state: Str::Unicode { digits, .. } | Str::Low { digits, .. },
                ..
            } => Some(self.at - 2 - usize::from(digits)),
            Token::Str {
                state: Str::AfterHighBackslash { at },
                ..
            } => Some(at),
            _ => None,
        }
    }

    /// Where the judge may still go back to; an assembler holds bytes from there, since a fragment
    /// passed on cannot be taken back.
    pub fn held_from(&self) -> Option<usize> {
        let before_the_value = self.open.is_empty()
            && self.expect == Expect::Value
            && matches!(self.token, Token::None)
            && self.invalid.is_none();
        [
            self.word_start(),
            self.escape_start(),
            if before_the_value { Some(0) } else { None },
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// `fragment`, the judged bytes from offset `from` of the whole text, with each raw control
    /// character in a string written as its escape. An assembler sends the result as the
    /// fragment's `json` and keeps the model's bytes as its `source`, so what a client assembles is
    /// JSON a strict reader accepts.
    pub fn escaped<'a>(&self, from: usize, fragment: &'a str) -> Cow<'a, str> {
        let end = from + fragment.len();
        let first = self.controls.partition_point(|control| control.at < from);
        if self
            .controls
            .get(first)
            .is_none_or(|control| control.at >= end)
        {
            return Cow::Borrowed(fragment);
        }
        let mut out = String::with_capacity(fragment.len() + 8);
        let mut copied = 0;
        for control in self.controls[first..]
            .iter()
            .take_while(|control| control.at < end)
        {
            let at = control.at - from;
            out.push_str(&fragment[copied..at]);
            if !control.escaped {
                out.push('\\');
            }
            match fragment.as_bytes()[at] {
                b'\n' => out.push('n'),
                b'\t' => out.push('t'),
                b'\r' => out.push('r'),
                0x08 => out.push('b'),
                0x0c => out.push('f'),
                byte => {
                    out.push_str("u00");
                    out.push(char::from_digit(u32::from(byte >> 4), 16).unwrap_or('0'));
                    out.push(char::from_digit(u32::from(byte & 0xf), 16).unwrap_or('0'));
                }
            }
            copied = at + 1;
        }
        out.push_str(&fragment[copied..]);
        Cow::Owned(out)
    }

    /// `text` cut back to its last complete member and closed into a whole JSON value; `None` when
    /// nothing complete stands in `text`.
    pub fn closed(text: &str) -> Option<String> {
        let mut judge = Prefix::default();
        let mut done = vec![0usize];
        for (at, c) in text.char_indices() {
            let depth = judge.open.len();
            let token = judge.token;
            judge.step(at, c);
            let end = match (token, judge.token) {
                (Token::Num(_) | Token::Lit { .. }, Token::None) => Some(at),
                (Token::Str { key: false, .. }, Token::None) => Some(at + c.len_utf8()),
                _ => None,
            };
            if let (Some(end), Some(level)) = (end, done.get_mut(depth)) {
                *level = end;
            }
            if judge.invalid.is_some() {
                break;
            }
            match judge.open.len().cmp(&depth) {
                Ordering::Greater => done.push(at + c.len_utf8()),
                Ordering::Less => {
                    done.pop();
                    if let Some(parent) = done.last_mut() {
                        *parent = at + c.len_utf8();
                    }
                }
                Ordering::Equal => {}
            }
        }
        let complete = judge.invalid.is_none()
            && match judge.token {
                Token::None => matches!(judge.expect, Expect::CommaOrClose | Expect::End),
                Token::Num(state) => state.whole(),
                Token::Lit { expected, len, .. } => len == expected.len(),
                Token::Str { .. } => false,
            };
        let cut = if complete { text.len() } else { *done.last()? };
        if cut == 0 {
            return None;
        }
        let mut out = String::with_capacity(cut + judge.open.len());
        out.push_str(&text[..cut]);
        for container in judge.open.iter().rev() {
            out.push(match container {
                Container::Object => '}',
                Container::Array => ']',
            });
        }
        Some(out)
    }

    fn step(&mut self, at: usize, c: char) {
        match self.token {
            Token::Str { state, key } => self.in_string(state, key, at, c),
            Token::Lit {
                start,
                expected,
                len,
            } => self.in_literal(start, expected, len, at, c),
            Token::Num(state) => self.in_number(state, at, c),
            Token::None => self.between(at, c),
        }
    }

    fn between(&mut self, at: usize, c: char) {
        // Between tokens JSON allows four whitespace characters and no other: a no-break space or
        // an ideographic space, which the partial parser skipped, is refused.
        if self.expect != Expect::End && json_space(c) {
            return;
        }
        match self.expect {
            Expect::Value | Expect::ValueOrClose => self.value(at, c),
            Expect::Key | Expect::KeyOrClose => match c {
                '}' if self.expect == Expect::KeyOrClose => self.close(Container::Object),
                '"' => {
                    self.token = Token::Str {
                        state: Str::Text,
                        key: true,
                    };
                }
                _ => self.refuse(at),
            },
            Expect::Colon => {
                if c == ':' {
                    self.expect = Expect::Value;
                } else {
                    self.refuse(at);
                }
            }
            Expect::CommaOrClose => match (self.open.last(), c) {
                (Some(Container::Object), ',') => self.expect = Expect::Key,
                (Some(Container::Array), ',') => self.expect = Expect::Value,
                (Some(Container::Object), '}') => self.close(Container::Object),
                (Some(Container::Array), ']') => self.close(Container::Array),
                // The partial parser let the parent judge the character, which made `{"a": [1}` a
                // whole object; a strict reader refuses it.
                _ => self.refuse(at),
            },
            Expect::End => self.refuse(at),
        }
    }

    fn value(&mut self, at: usize, c: char) {
        match c {
            '{' => self.open(at, Container::Object),
            '[' => self.open(at, Container::Array),
            '"' => {
                self.token = Token::Str {
                    state: Str::Text,
                    key: false,
                };
            }
            't' | 'f' | 'n' => {
                let expected = match c {
                    't' => "true",
                    'f' => "false",
                    _ => "null",
                };
                self.token = Token::Lit {
                    start: at,
                    expected,
                    len: 1,
                };
            }
            '-' => self.token = Token::Num(Num::Sign),
            '0' => self.token = Token::Num(Num::Zero),
            '1'..='9' => self.token = Token::Num(Num::Integer),
            ']' if self.expect == Expect::ValueOrClose => self.close(Container::Array),
            _ => self.refuse(at),
        }
    }

    fn open(&mut self, at: usize, container: Container) {
        if self.open.len() >= DEEPEST {
            self.refuse(at);
            return;
        }
        self.open.push(container);
        self.expect = match container {
            Container::Object => Expect::KeyOrClose,
            Container::Array => Expect::ValueOrClose,
        };
    }

    fn close(&mut self, container: Container) {
        debug_assert_eq!(self.open.last(), Some(&container));
        self.open.pop();
        self.value_done();
    }

    fn value_done(&mut self) {
        self.token = Token::None;
        self.expect = if self.open.is_empty() {
            Expect::End
        } else {
            Expect::CommaOrClose
        };
    }

    fn in_string(&mut self, state: Str, key: bool, at: usize, c: char) {
        let next = match state {
            Str::Text => match c {
                '\\' => Str::Escape,
                '"' => {
                    if key {
                        self.token = Token::None;
                        self.expect = Expect::Colon;
                    } else {
                        self.value_done();
                    }
                    return;
                }
                c if c < ' ' => {
                    self.controls.push(Control { at, escaped: false });
                    Str::Text
                }
                _ => Str::Text,
            },
            Str::Escape => match c {
                'u' => Str::Unicode {
                    digits: 0,
                    value: 0,
                },
                '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => Str::Text,
                c if c < ' ' => {
                    self.controls.push(Control { at, escaped: true });
                    Str::Text
                }
                _ => {
                    self.refuse(at - 1);
                    return;
                }
            },
            Str::Unicode { digits, value } => match c.to_digit(16) {
                Some(digit) => {
                    let value = (value << 4) | digit;
                    if digits + 1 < 4 {
                        Str::Unicode {
                            digits: digits + 1,
                            value,
                        }
                    } else if (0xD800..0xDC00).contains(&value) {
                        Str::AfterHigh
                    } else if (0xDC00..0xE000).contains(&value) {
                        self.string_broken(at - 2 - usize::from(digits));
                        return;
                    } else {
                        Str::Text
                    }
                }
                None => {
                    self.refuse(at - 2 - usize::from(digits));
                    return;
                }
            },
            Str::AfterHigh => match c {
                '\\' => Str::AfterHighBackslash { at },
                _ => {
                    self.string_broken(at);
                    return;
                }
            },
            Str::AfterHighBackslash { at: backslash } => match c {
                'u' => Str::Low {
                    digits: 0,
                    value: 0,
                },
                _ => {
                    self.string_broken(backslash);
                    return;
                }
            },
            Str::Low { digits, value } => match c.to_digit(16) {
                Some(digit) => {
                    let value = (value << 4) | digit;
                    if digits + 1 < 4 {
                        Str::Low {
                            digits: digits + 1,
                            value,
                        }
                    } else if (0xDC00..0xE000).contains(&value) {
                        Str::Text
                    } else {
                        self.string_broken(at - 2 - usize::from(digits));
                        return;
                    }
                }
                None => {
                    self.refuse(at - 2 - usize::from(digits));
                    return;
                }
            },
        };
        self.token = Token::Str { state: next, key };
    }

    fn in_literal(&mut self, start: usize, expected: &'static str, len: usize, at: usize, c: char) {
        if c.is_alphabetic() {
            if expected.as_bytes().get(len).copied() == Some(c as u8) && c.is_ascii() {
                self.token = Token::Lit {
                    start,
                    expected,
                    len: len + 1,
                };
            } else {
                self.refuse_word(start);
            }
            return;
        }
        if len < expected.len() {
            self.refuse_word(start);
            return;
        }
        self.value_done();
        self.step(at, c);
    }

    fn in_number(&mut self, state: Num, at: usize, c: char) {
        let next = match (state, c) {
            (Num::Sign, '0') => Some(Num::Zero),
            (Num::Sign | Num::Integer, '1'..='9') | (Num::Integer, '0') => Some(Num::Integer),
            (Num::Zero | Num::Integer, '.') => Some(Num::Dot),
            (Num::Dot | Num::Fraction, '0'..='9') => Some(Num::Fraction),
            (Num::Zero | Num::Integer | Num::Fraction, 'e' | 'E') => Some(Num::Exponent),
            (Num::Exponent, '+' | '-') => Some(Num::ExponentSign),
            (Num::Exponent | Num::ExponentSign | Num::ExponentDigits, '0'..='9') => {
                Some(Num::ExponentDigits)
            }
            _ => None,
        };
        match next {
            Some(state) => self.token = Token::Num(state),
            // The number ends before this character, which the container judges.
            None if state.whole() => {
                self.value_done();
                self.step(at, c);
            }
            None => self.refuse(at),
        }
    }

    fn refuse(&mut self, at: usize) {
        if self.invalid.is_none() {
            self.invalid = Some(at);
        }
    }

    /// At the top the error is the value's own, and nothing of the value counts.
    fn string_broken(&mut self, at: usize) {
        self.refuse(if self.open.is_empty() { 0 } else { at });
    }

    /// At the top the error is the value's, and nothing of the value counts.
    fn refuse_word(&mut self, start: usize) {
        self.refuse(if self.open.is_empty() { 0 } else { start });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::PartialJson;

    fn parser_says(text: &str) -> usize {
        match PartialJson::default().parse(text, true) {
            Ok((_, consumed)) => consumed,
            Err(_) => 0,
        }
    }

    fn prefix_says(text: &str) -> usize {
        Prefix::default().feed(text).unwrap_or(text.len())
    }

    const CORPUS: &[&str] = &[
        r#"{"city": "Paris", "days": [1, 2]}"#,
        r#"{"name": "test", "value": 42, "flags": [true, false, null], "ratio": -1.5e2}"#,
        r#"{"a": {"b": {"c": [[], {}, [{}]]}}, "d": ""}"#,
        r#""a string value""#,
        "[1, 2, 3]",
        "[-0, 0.5, 1e5, 1E+5, 2e-3, -12.25E-1]",
        "-0.5e-3",
        "true",
        r#"{"q": "say \"hi\"\n\t\\ done", "u": "\u00e9\u00E9", "s": "a\/b\b\f\r"}"#,
        r#"{"pair": "\ud83d\ude00", "high": "\ud83d"}"#,
        r#"{"half": "\ud83dx"}"#,
        r#"{"half": "\ud83d\n"}"#,
        r#"{"half": "\ud83dA"}"#,
        r#""\udc00""#,
        "[1, truex]",
        "[1, falsey, 2]",
        "[1, nullx",
        "[nu",
        "truex",
        "trueé",
        "[1, 2}",
        r#"{"a" 1}"#,
        "{a: 1}",
        r#"{"a": 1 "b": 2}"#,
        "[1 2]",
        "[01]",
        "[1.5.5]",
        "[1x]",
        "[-x]",
        r#"{"a":1} "#,
        r#"{"a":1}x"#,
        r#"{"a": [1, {"b": [2, {"c": 3}]}]}"#,
        r#"{"name": "f", "arguments": {"k": "v"}}"#,
    ];

    const TOLERATED: &[(&str, usize)] = &[
        (r#"{"a": }"#, 6),
        (r#"{"a": , "b": 1}"#, 6),
        (r#"{"city": "Paris", "days": ,}"#, 26),
        ("[,,]", 1),
        ("[1,,2]", 3),
        (r#"{"a": 1, }"#, 9),
        (r#"{"a": 1,}"#, 8),
        ("[1, 2, ]", 7),
        ("[1,]", 3),
        (r#"{"odd": "\q\/"}"#, 9),
        (r#"{"a": "it\'s"}"#, 9),
        (r#"{"short": "\u00"}"#, 11),
        (r#"{"short": "\uZZZZ"}"#, 11),
        (r#"{"a": "x\u12G4"}"#, 8),
        (r#"{"pair": "\ud83d\ude00", "lone": "\udc00"}"#, 34),
        (r#"{"a": "\ud83d\u0041"}"#, 13),
        (r#"{"a": [1}"#, 8),
        (r#"{"a": [1, 2}"#, 11),
        (r#"[{"a": 1]"#, 8),
        ("\u{a0}[1,\u{a0}2]\u{2003}", 0),
        ("[1,\u{a0}2]", 3),
        ("{\"a\":\u{3000}1}", 5),
        ("[-]", 2),
        ("[1.]", 3),
        ("[1e]", 3),
        ("[1e+]", 4),
        (r#"{"a": 1.}"#, 8),
        (r#"{"a": -}"#, 7),
        ("[nu]", 1),
        (r#"{"a": nu}"#, 6),
        (r#"{"a": tr, "b": 1}"#, 6),
    ];

    fn every_text() -> Vec<String> {
        CORPUS
            .iter()
            .copied()
            .chain(TOLERATED.iter().map(|(text, _)| *text))
            .map(str::to_string)
            .collect()
    }

    fn strict_prefix(text: &str) -> bool {
        match serde_json::from_str::<serde_json::Value>(text) {
            Ok(_) => true,
            Err(error) => error.is_eof(),
        }
    }

    /// The reader's column is one-based and counts bytes; the corpus has no newlines.
    fn strict_refusal(text: &str) -> Option<usize> {
        match serde_json::from_str::<serde_json::Value>(text) {
            Err(error) if !error.is_eof() => {
                assert_eq!(error.line(), 1, "{text:?}");
                Some(error.column() - 1)
            }
            _ => None,
        }
    }

    fn deep(levels: usize) -> String {
        let mut text = "[".repeat(levels);
        text.push('1');
        text.push_str(&"]".repeat(levels));
        text
    }

    #[test]
    fn it_stops_exactly_where_the_prefix_parser_stops_at_every_cut() {
        let mut corpus: Vec<String> = CORPUS.iter().map(|s| s.to_string()).collect();
        corpus.push(deep(32));
        corpus.push(deep(33));
        corpus.push(deep(40));
        let mut cuts = 0;
        for text in &corpus {
            for cut in 0..=text.len() {
                if !text.is_char_boundary(cut) {
                    continue;
                }
                let prefix = &text[..cut];
                assert_eq!(prefix_says(prefix), parser_says(prefix), "{prefix:?}");
                cuts += 1;
            }
        }
        assert!(cuts > 700, "{cuts} cuts");
    }

    #[test]
    fn it_refuses_what_the_partial_parser_tolerates_where_a_strict_reader_does() {
        for &(text, at) in TOLERATED {
            assert_eq!(prefix_says(text), at, "{text:?}");
            assert!(
                strict_prefix(&text[..at]),
                "{text:?}: the bytes before {at}"
            );
            assert!(!strict_prefix(text), "{text:?}: whole");
            if let Some(refused) = strict_refusal(text) {
                assert!(
                    at <= refused,
                    "{text:?}: the judge at {at}, the reader at {refused}"
                );
            }
            assert!(parser_says(text) > at, "{text:?}: the parser tolerated it");
            for cut in (1..text.len()).filter(|&cut| text.is_char_boundary(cut)) {
                let mut judge = Prefix::default();
                let first = judge.feed(&text[..cut]);
                assert_eq!(
                    first.or_else(|| judge.feed(&text[cut..])),
                    Some(at),
                    "{text:?} cut at {cut}"
                );
            }
        }
    }

    #[test]
    fn whole_says_whether_the_bytes_are_one_value_a_strict_reader_takes() {
        for (text, expected) in [
            ("12", true),
            ("-0", true),
            ("1.5", true),
            ("1e5", true),
            ("1E+5", true),
            ("null", true),
            ("true", true),
            (r#"{"a": 1}"#, true),
            ("[]", true),
            ("{}", true),
            (r#""ab""#, true),
            ("-", false),
            ("1.", false),
            ("1e", false),
            ("1e+", false),
            ("nu", false),
            (r#"{"a": 1"#, false),
            ("[1,", false),
            (r#""ab"#, false),
            ("", false),
            ("  ", false),
            ("[1}", false),
            (r#"{"a": 1, }"#, false),
            (r#"{"a": nu}"#, false),
        ] {
            let mut judge = Prefix::default();
            judge.feed(text);
            assert_eq!(judge.whole(), expected, "{text:?}");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(text).is_ok(),
                expected,
                "{text:?} by the strict reader"
            );
        }
    }

    #[test]
    fn the_judge_says_where_it_may_still_go_back_to() {
        let after = |text: &str| {
            let mut prefix = Prefix::default();
            assert_eq!(prefix.feed(text), None, "{text:?}");
            prefix
        };
        assert_eq!(after(r#"{"a": nu"#).held_from(), Some(6));
        assert_eq!(after("  nu").held_from(), Some(0));
        assert_eq!(after("  ").held_from(), Some(0));
        assert_eq!(after("").held_from(), Some(0));
        assert_eq!(after("  {").held_from(), None);
        assert_eq!(after("  1").held_from(), None);
        assert_eq!(after("null").held_from(), Some(0));
        assert_eq!(after("[null, ").held_from(), None);
        assert_eq!(after(r#"{"e": "\"#).held_from(), Some(7));
        assert_eq!(after(r#"{"e": "\u"#).held_from(), Some(7));
        assert_eq!(after(r#"{"e": "\u12"#).held_from(), Some(7));
        assert_eq!(after(r#"{"e": "\u1234"#).held_from(), None);
        assert_eq!(after(r#"{"e": "\n"#).held_from(), None);
        assert_eq!(after(r#"{"e": "\ud83c\"#).held_from(), Some(13));
        assert_eq!(after(r#"{"e": "\ud83c\u"#).held_from(), Some(13));
        assert_eq!(after(r#"{"e": "\ud83c\ude0"#).held_from(), Some(13));
        assert_eq!(after(r#"{"e": "\ud83c"#).held_from(), None);
        assert_eq!(after(r#""ab\ud83c"#).held_from(), None);
        assert_eq!(after(r#""ab"#).held_from(), None);
        assert_eq!(after("12.").held_from(), None);
        assert_eq!(after(r#"{"a": [1, "#).held_from(), None);
    }

    #[test]
    fn feeding_a_text_in_pieces_judges_it_as_feeding_it_whole_does() {
        let mut corpus = every_text();
        corpus.push(deep(33));
        for text in &corpus {
            let whole = Prefix::default().feed(text);
            let mut by_char = Prefix::default();
            let mut answer = None;
            for (i, c) in text.char_indices() {
                answer = by_char.feed(&text[i..i + c.len_utf8()]);
                if answer.is_some() {
                    break;
                }
            }
            assert_eq!(answer, whole, "{text:?} character by character");
            for cut in 0..=text.len() {
                if !text.is_char_boundary(cut) {
                    continue;
                }
                let mut split = Prefix::default();
                let first = split.feed(&text[..cut]);
                let answer = first.or_else(|| split.feed(&text[cut..]));
                assert_eq!(answer, whole, "{text:?} split at {cut}");
            }
        }
    }

    #[test]
    fn plain_text_passed_over_leaves_the_state_every_step_leaves() {
        let state = |judge: &Prefix| {
            format!(
                "{:?}",
                (&judge.open, &judge.expect, &judge.token, &judge.controls)
            )
        };
        let texts = [
            "{\"k\u{e9}\ny\": \"x\u{1}\u{e9}\\\"\u{1f600} \\u00e9 plain\\\\\", \"b\": [\"\", \"\\n\"]}",
            "\"plain text, \u{e9}t\u{e9} and \u{1f600},\tthen the end\"",
            "{\"open\": \"no close yet \u{e9}",
            "{\"a\": \"\\u12",
        ];
        for text in texts {
            let mut stepped = Prefix::default();
            for (at, c) in text.char_indices() {
                stepped.step(at, c);
            }
            let stepped = state(&stepped);
            let mut whole = Prefix::default();
            assert_eq!(whole.feed(text), None, "{text:?}");
            assert_eq!(state(&whole), stepped, "{text:?} whole");
            let mut by_char = Prefix::default();
            for (at, c) in text.char_indices() {
                let piece = &text[at..at + c.len_utf8()];
                assert_eq!(by_char.feed(piece), None, "{text:?} at {at}");
            }
            assert_eq!(state(&by_char), stepped, "{text:?} character by character");
            for cut in (0..=text.len()).filter(|&cut| text.is_char_boundary(cut)) {
                let mut split = Prefix::default();
                assert_eq!(split.feed(&text[..cut]), None, "{text:?} split at {cut}");
                assert_eq!(split.feed(&text[cut..]), None, "{text:?} split at {cut}");
                assert_eq!(state(&split), stepped, "{text:?} split at {cut}");
            }
        }
    }

    #[test]
    fn a_raw_control_character_inside_a_string_is_written_as_its_escape() {
        let text = "{\"a\nb\": \"x\ty\u{12}\u{7f}\", \"c\": [1,\n2], \"d\": \"\\\n\"}";
        let expected = "{\"a\\nb\": \"x\\ty\\u0012\u{7f}\", \"c\": [1,\n2], \"d\": \"\\n\"}";
        let mut whole = Prefix::default();
        assert_eq!(whole.feed(text), None);
        let escaped = whole.escaped(0, text);
        assert_eq!(escaped, expected);
        assert!(serde_json::from_str::<serde_json::Value>(&escaped).is_ok());
        assert!(matches!(
            Prefix::default().escaped(0, "{\"a\": 1}"),
            Cow::Borrowed(_)
        ));
        assert!(matches!(whole.escaped(0, "{\"a"), Cow::Borrowed(_)));
        let mut by_char = Prefix::default();
        let mut joined = String::new();
        for (at, c) in text.char_indices() {
            let piece = &text[at..at + c.len_utf8()];
            assert_eq!(by_char.feed(piece), None);
            joined.push_str(&by_char.escaped(at, piece));
        }
        assert_eq!(joined, expected);
        let mut halves = Prefix::default();
        let cut = text.find('y').map_or(0, |at| at + 1);
        assert_eq!(halves.feed(&text[..cut]), None);
        assert_eq!(halves.feed(&text[cut..]), None);
        let mut joined = halves.escaped(0, &text[..cut]).into_owned();
        joined.push_str(&halves.escaped(cut, &text[cut..]));
        assert_eq!(joined, expected);
    }

    #[test]
    fn once_refused_it_stays_refused_where_it_was() {
        let mut prefix = Prefix::default();
        assert_eq!(prefix.feed(r#"{"a": 1 "#), None);
        assert_eq!(prefix.feed(r#""b""#), Some(8));
        assert_eq!(prefix.feed(": 2}"), Some(8));
    }

    #[test]
    fn closed_is_the_prefixs_complete_members_in_their_containers() {
        for (text, expected) in [
            // The number ends before the space it refused after.
            (
                r#"{"start_range": 0, "end_range": 2.0 * Math.PI, "frequency": 5}"#,
                Some(r#"{"start_range": 0, "end_range": 2.0}"#),
            ),
            (
                r#"{"start_range": 0, "end_range": 2.0 "#,
                Some(r#"{"start_range": 0, "end_range": 2.0 }"#),
            ),
            (r#"{"drink_id": "lat"#, Some("{}")),
            (
                r#"{"city": "Paris", "drink_id": "lat"#,
                Some(r#"{"city": "Paris"}"#),
            ),
            (r#"{"q": "say \"hi\" and"#, Some("{}")),
            (
                r#"{"q": "say \"hi\"", "n": 1"#,
                Some(r#"{"q": "say \"hi\"", "n": 1}"#),
            ),
            (r#"{"a": "é", "b": "ü"#, Some(r#"{"a": "é"}"#)),
            (r#"{"city": "Paris", "zip"#, Some(r#"{"city": "Paris"}"#)),
            (r#"{"city": "Paris", "zip""#, Some(r#"{"city": "Paris"}"#)),
            (r#"{"city": "Paris", "zip":"#, Some(r#"{"city": "Paris"}"#)),
            (r#"{"city": "Paris", "zip": "#, Some(r#"{"city": "Paris"}"#)),
            (r#"{"city": "Paris","#, Some(r#"{"city": "Paris"}"#)),
            (r#"{"city": "Paris", "#, Some(r#"{"city": "Paris"}"#)),
            (r#"{"a": 1, "b\u00"#, Some(r#"{"a": 1}"#)),
            ("[1, 2,", Some("[1, 2]")),
            ("[1, 2, ", Some("[1, 2]")),
            (
                r#"{"city": "Paris", "zip": 7"#,
                Some(r#"{"city": "Paris", "zip": 7}"#),
            ),
            (
                r#"{"city": "Paris", "zip": 7."#,
                Some(r#"{"city": "Paris"}"#),
            ),
            (r#"{"zip": 1e5"#, Some(r#"{"zip": 1e5}"#)),
            (r#"{"zip": 1e"#, Some("{}")),
            (r#"{"zip": -"#, Some("{}")),
            (r#"{"ok": true"#, Some(r#"{"ok": true}"#)),
            (r#"{"ok": t"#, Some("{}")),
            (r#"{"ok": null"#, Some(r#"{"ok": null}"#)),
            (r#"{"ok": nul"#, Some("{}")),
            ("[1, 2", Some("[1, 2]")),
            (
                r#"{"a": {"b": 1, "c": [1, 2"#,
                Some(r#"{"a": {"b": 1, "c": [1, 2]}}"#),
            ),
            (
                r#"{"a": {"b": 1, "c": [1, "x"#,
                Some(r#"{"a": {"b": 1, "c": [1]}}"#),
            ),
            (
                r#"{"a": {"b": 1, "c": {"#,
                Some(r#"{"a": {"b": 1, "c": {}}}"#),
            ),
            (r#"{"a": ["#, Some(r#"{"a": []}"#)),
            (
                r#"{"a": [1, [2, 3], [4"#,
                Some(r#"{"a": [1, [2, 3], [4]]}"#),
            ),
            ("[", Some("[]")),
            ("{", Some("{}")),
            (" {", Some(" {}")),
            ("[1, 2}", Some("[1, 2]")),
            (r#"{"a": [1}"#, Some(r#"{"a": [1]}"#)),
            (r#"{"a": 1, "b": nulx}"#, Some(r#"{"a": 1}"#)),
            (r#"{"a": 1, "b": "x\ud800y"}"#, Some(r#"{"a": 1}"#)),
            (r#"{"a": "x\ud800y"}"#, Some("{}")),
            (r#"{"a": 1} "#, Some(r#"{"a": 1}"#)),
            (r#"{"a": 1}x"#, Some(r#"{"a": 1}"#)),
            (r#"{"a": 1}"#, Some(r#"{"a": 1}"#)),
            (
                r#" {"a": [1, {"b": null}]}"#,
                Some(r#" {"a": [1, {"b": null}]}"#),
            ),
            ("12", Some("12")),
            (r#""abc""#, Some(r#""abc""#)),
            ("true", Some("true")),
            ("", None),
            ("  ", None),
            (r#""ab"#, None),
            ("t", None),
            ("1.", None),
            ("-", None),
            ("not json", None),
            ("x", None),
            (r#""x\ud800y""#, None),
        ] {
            let closed = Prefix::closed(text);
            assert_eq!(closed.as_deref(), expected, "{text:?}");
            if let Some(closed) = closed {
                assert!(
                    serde_json::from_str::<serde_json::Value>(&closed).is_ok(),
                    "{text:?}: {closed:?} is no JSON"
                );
            }
        }
    }

    #[test]
    fn closed_at_every_cut_is_one_whole_value_made_of_the_cuts_bytes() {
        let mut cuts = 0;
        let mut closures = 0;
        for text in every_text() {
            for cut in 0..=text.len() {
                if !text.is_char_boundary(cut) {
                    continue;
                }
                let prefix = &text[..cut];
                cuts += 1;
                let Some(closed) = Prefix::closed(prefix) else {
                    continue;
                };
                closures += 1;
                assert!(
                    serde_json::from_str::<serde_json::Value>(&closed).is_ok(),
                    "{prefix:?}: {closed:?} is no JSON"
                );
                let head = closed.trim_end_matches(['}', ']']);
                assert!(
                    prefix.starts_with(head),
                    "{prefix:?}: {closed:?} is not the cut's bytes closed"
                );
                assert_eq!(Prefix::closed(&closed).as_deref(), Some(closed.as_str()));
                if cut == text.len() && serde_json::from_str::<serde_json::Value>(&text).is_ok() {
                    assert_eq!(closed, text.trim_end(), "a whole value is itself");
                }
            }
        }
        assert!(cuts > 700, "{cuts} cuts");
        assert!(closures > 500, "{closures} closures");
    }
}
