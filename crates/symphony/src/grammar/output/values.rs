//! What a call's parameter value may be, read from the tool's parameters schema: the JSON types it
//! takes, each under the part of the schema that types it, or a constant.
//!
//! A value takes one option per alternative the schema spells: each `const` and `enum` value, each
//! branch of an `anyOf` or `oneOf`, each name of a type array. `$ref`s resolve inside the tool's
//! schema, each target expanded once per value (an alternative repeated adds nothing, and a
//! definition many branches share would otherwise expand once per path to it); an `allOf` of one
//! schema is that schema, and of several any value. An object or array schema without `type` is
//! typed by `properties`, `additionalProperties` or `items`, and `"nullable": true`, OpenAPI's
//! optional value, adds `null`. Type names take the aliases tool schemas use (`int`, `dict`,
//! `list`, ...). A schema that constrains nothing, a type name none of those is, or references
//! that only lead back into the value, take any value; [`Root::options_loosely`] tells which of
//! those take a value the schema refuses.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use serde_json::{json, Map, Value};

use crate::grammar::schema::NAMED_SCHEMAS;

/// How deep `$ref`s and combinators are followed within one value.
const MAX_DEPTH: usize = 32;

/// The schema that takes any value.
pub(super) static ANY: Value = Value::Bool(true);

/// The type of a value option.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Kind {
    String,
    Integer,
    Number,
    Boolean,
    Null,
    Object,
    Array,
}

impl Kind {
    /// The types of JSON values; an integer is a number.
    const ALL: [Self; 6] = [
        Self::String,
        Self::Number,
        Self::Boolean,
        Self::Null,
        Self::Object,
        Self::Array,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::String => "string",
            Self::Integer => "integer",
            Self::Number => "number",
            Self::Boolean => "boolean",
            Self::Null => "null",
            Self::Object => "object",
            Self::Array => "array",
        }
    }

    /// The schema of every value of this type.
    pub(super) fn any_schema(self) -> Value {
        match self {
            Self::Object => json!({"type": "object", "additionalProperties": true}),
            Self::Array => json!({"type": "array", "items": true}),
            kind => json!({"type": kind.name()}),
        }
    }

    /// A type name as tool schemas write it, aliases included.
    pub(super) fn parse(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        let starts = |prefixes: &[&str]| prefixes.iter().any(|prefix| name.starts_with(prefix));
        Some(match name.as_str() {
            "string" | "str" | "text" | "varchar" | "char" | "enum" => Self::String,
            "integer" | "int" => Self::Integer,
            "number" | "float" | "double" => Self::Number,
            "boolean" | "bool" | "binary" => Self::Boolean,
            "object" | "dict" | "map" => Self::Object,
            "array" | "arr" | "list" | "sequence" => Self::Array,
            "null" => Self::Null,
            _ if starts(&["int", "uint", "long", "short", "unsigned"]) => Self::Integer,
            _ if starts(&["num", "float"]) => Self::Number,
            _ if starts(&["dict"]) => Self::Object,
            _ if starts(&["list"]) => Self::Array,
            _ => return None,
        })
    }

    fn of(value: &Value) -> Self {
        match value {
            Value::String(_) => Self::String,
            Value::Number(number) if number.is_f64() => Self::Number,
            Value::Number(_) => Self::Integer,
            Value::Bool(_) => Self::Boolean,
            Value::Null => Self::Null,
            Value::Object(_) => Self::Object,
            Value::Array(_) => Self::Array,
        }
    }
}

/// One option of a value.
#[derive(Clone, Debug)]
pub(super) struct ValueOption<'a> {
    pub(super) kind: Kind,
    pub(super) source: Source<'a>,
}

/// Where a [`ValueOption`] comes from.
#[derive(Clone, Debug)]
pub(super) enum Source<'a> {
    /// The values of the option's type under this schema ([`narrowed`] sets the type on it).
    Schema(&'a Map<String, Value>),
    /// A `const` or `enum` value.
    Literal(&'a Value),
    /// Every value of the option's type.
    Any,
}

impl<'a> ValueOption<'a> {
    fn typed(schema: &'a Map<String, Value>, kind: Kind) -> Self {
        Self {
            kind,
            source: Source::Schema(schema),
        }
    }

    fn literal(value: &'a Value) -> Self {
        Self {
            kind: Kind::of(value),
            source: Source::Literal(value),
        }
    }

    fn any() -> Vec<Self> {
        Kind::ALL
            .into_iter()
            .map(|kind| Self {
                kind,
                source: Source::Any,
            })
            .collect()
    }
}

/// `schema` with its `type` the option's, copied only when that changes it.
pub(super) fn narrowed(schema: &Map<String, Value>, kind: Kind) -> Cow<'_, Map<String, Value>> {
    if schema.get("type").and_then(Value::as_str) == Some(kind.name()) {
        Cow::Borrowed(schema)
    } else {
        let mut schema = schema.clone();
        schema.insert("type".to_string(), Value::String(kind.name().to_string()));
        Cow::Owned(schema)
    }
}

/// A tool's parameters schema, which local `$ref`s point into.
#[derive(Clone, Copy, Debug)]
pub(super) struct Root<'a>(pub(super) &'a Value);

/// The reference targets one value's options expanded, whether one was skipped as expanded, and
/// the first part of the schema the options take more loosely than it does.
#[derive(Default)]
struct Expanded {
    targets: HashSet<*const Value>,
    skipped: bool,
    loose: Option<&'static str>,
}

impl Expanded {
    /// Every value, for a part of the schema that constrains it otherwise (`why`).
    fn loosely<'a>(&mut self, why: &'static str) -> Vec<ValueOption<'a>> {
        self.loose.get_or_insert(why);
        ValueOption::any()
    }
}

/// The keys of a schema that constrain no value.
const DESCRIBING: [&str; 13] = [
    "title",
    "description",
    "examples",
    "default",
    "$comment",
    "deprecated",
    "readOnly",
    "writeOnly",
    "$schema",
    "$id",
    "$anchor",
    "$defs",
    "definitions",
];

impl<'a> Root<'a> {
    /// The parameters schema past its `$ref`s and one-schema `allOf`s; one that does not resolve,
    /// or resolves too deep, takes any value.
    pub(super) fn resolved(self) -> &'a Value {
        let mut schema = self.0;
        for _ in 0..=MAX_DEPTH {
            if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
                match self.target(reference) {
                    Some(target) => schema = target,
                    None => return &ANY,
                }
                continue;
            }
            match schema
                .get("allOf")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
            {
                Some([only]) => schema = only,
                _ => return schema,
            }
        }
        &ANY
    }

    fn target(self, reference: &str) -> Option<&'a Value> {
        self.0.pointer(reference.strip_prefix('#')?)
    }

    /// Every option of a value under `schema`.
    pub(super) fn options(self, schema: &'a Value) -> Vec<ValueOption<'a>> {
        self.options_loosely(schema).0
    }

    /// Every option of a value under `schema`, and the first part of it that the options take as
    /// any value though it constrains the value, if one does: a `$ref` that does not resolve, an
    /// `allOf` of several schemas, a type name no JSON type is (`any` names every one), keywords
    /// without a type, references nested too deep or leading only back into the value.
    pub(super) fn options_loosely(
        self,
        schema: &'a Value,
    ) -> (Vec<ValueOption<'a>>, Option<&'static str>) {
        let mut expanded = Expanded::default();
        let mut options = self.options_at(schema, 0, &mut expanded);
        if options.is_empty() && expanded.skipped {
            options = expanded.loosely("references that lead only back into the value");
        }
        let nullable = schema.get("nullable").and_then(Value::as_bool) == Some(true);
        if nullable && !options.iter().any(|option| option.kind == Kind::Null) {
            options.push(ValueOption {
                kind: Kind::Null,
                source: Source::Any,
            });
        }
        (options, expanded.loose)
    }

    fn options_at(
        self,
        schema: &'a Value,
        depth: usize,
        expanded: &mut Expanded,
    ) -> Vec<ValueOption<'a>> {
        let schema = match schema {
            _ if depth > MAX_DEPTH => return expanded.loosely("references nested too deep"),
            Value::Bool(false) => return Vec::new(),
            Value::Object(schema) => schema,
            Value::Bool(true) => return ValueOption::any(),
            _ => return expanded.loosely("a schema that is not an object"),
        };
        if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
            let Some(target) = self.target(reference) else {
                return expanded.loosely("a $ref that does not resolve");
            };
            if !expanded.targets.insert(std::ptr::from_ref(target)) {
                expanded.skipped = true;
                return Vec::new();
            }
            return self.options_at(target, depth + 1, expanded);
        }
        if let Some(value) = schema.get("const") {
            return vec![ValueOption::literal(value)];
        }
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            return values.iter().map(ValueOption::literal).collect();
        }
        if let Some(branches) = schema
            .get("anyOf")
            .or_else(|| schema.get("oneOf"))
            .and_then(Value::as_array)
        {
            return branches
                .iter()
                .flat_map(|branch| self.options_at(branch, depth + 1, expanded))
                .collect();
        }
        if let Some(all) = schema.get("allOf").and_then(Value::as_array) {
            return match all.as_slice() {
                [only] => self.options_at(only, depth + 1, expanded),
                _ => expanded.loosely("an allOf of several schemas"),
            };
        }
        // A type name that names no JSON type takes any value: the call stays writable, a
        // required parameter of it included. `any` says just that.
        let every = |name: &str| name.trim().eq_ignore_ascii_case("any");
        match schema.get("type") {
            Some(Value::String(name)) => match Kind::parse(name) {
                Some(kind) => vec![ValueOption::typed(schema, kind)],
                None if every(name) => ValueOption::any(),
                None => expanded.loosely("a type name that names no JSON type"),
            },
            Some(Value::Array(names)) => {
                let kinds: Option<Vec<Kind>> = names
                    .iter()
                    .map(|name| name.as_str().and_then(Kind::parse))
                    .collect();
                match kinds {
                    Some(kinds) => kinds
                        .into_iter()
                        .map(|kind| ValueOption::typed(schema, kind))
                        .collect(),
                    None if names.iter().filter_map(Value::as_str).any(every) => ValueOption::any(),
                    None => expanded.loosely("a type name that names no JSON type"),
                }
            }
            Some(_) => expanded.loosely("a type that is not a name"),
            None if schema.contains_key("properties")
                || schema.contains_key("additionalProperties") =>
            {
                vec![ValueOption::typed(schema, Kind::Object)]
            }
            None if schema.contains_key("items") => vec![ValueOption::typed(schema, Kind::Array)],
            None if schema
                .keys()
                .all(|key| DESCRIBING.contains(&key.as_str()) || key == "nullable") =>
            {
                ValueOption::any()
            }
            None => expanded.loosely("keywords without a type"),
        }
    }
}

/// Whether xgrammar's regex-to-EBNF converter and EBNF parser compile `pattern` without the
/// known syntax errors or silent rewrites listed below (verified against xgrammar 0.2.9).
/// Patterns rejected here are left out on non-strict paths (falling back to free text) and
/// refused up front on strict tools.
///
/// Rejects NUL bytes, standalone escaped NUL or NUL-only non-negated character classes (which
/// xgrammar lowers to `""`), unescaped newlines (`\n`/`\r`) inside `[...]`, lookaround and any
/// `(?...)` group modifier other than `(?:`, backreferences and numeric escapes (`\1`–`\9`, `\0`
/// followed by a digit, `\k`, inside and outside `[...]`), Unicode properties (`\p`/`\P`), word
/// boundaries (`\b`/`\B`, inside and outside `[...]`), interior or quantified `^`/`$` anchors
/// (outside whole-string boundaries through unquantified enclosing groups, since xgrammar drops
/// anchors at every position), unfinished or invalid escapes, surrogate or out-of-range Unicode
/// escapes (`\uD800`–`\uDFFF`, `\u{...}` past `U+10FFFF`), non-ASCII escapes (which xgrammar
/// narrows to `unsigned char`), non-ECMA-262 escapes (`\a`, `\e`, `\U`, and `\x` with 1 or 3+ hex
/// digits), empty/unclosed `[...]`, inverted character-class ranges, shorthand escapes adjacent
/// to an unescaped `-` that xgrammar turns into a range (`[\w-z]`, `[0-\w]`, `[0-\d]`, etc.), an
/// escaped `^` first in a non-negated `[...]` (which xgrammar writes unescaped as a negation
/// marker), escapes rendered as `\xHH` immediately followed by a hex-starting item inside `[...]`
/// (which xgrammar's greedy EBNF `\x` lexer merges into a wider codepoint), unbalanced or
/// over-deep parentheses, malformed/inverted `{m,n}` counts or counts past `i32::MAX` (which
/// xgrammar narrows with `static_cast<int32_t>`), dangling quantifiers, and stacked quantifiers.
///
/// An empty pattern `""` returns `true` because it constrains nothing (xgrammar's JSON-schema
/// path compiles it directly). xgrammar's structural-tag `regex` leaf refuses an empty pattern,
/// so a caller emitting `Grammar::Regex` must skip `""` itself (as `OutputSpelling::value` does).
pub(super) fn compiles(pattern: &str) -> bool {
    const GROUP_OPENED_AT_START: u8 = 1 << 0;
    const GROUP_USED_START: u8 = 1 << 1;
    const GROUP_USED_END: u8 = 1 << 2;

    if pattern.contains('\0') {
        return false;
    }
    let mut s = pattern;
    let mut groups = [0u8; MAX_REGEX_NESTING];
    let mut paren_depth: usize = 0;
    let mut can_quantify = false;
    let mut can_start = true;
    let mut must_end = false;

    while let Some(c) = next_char(s) {
        let rest = &s[c.len_utf8()..];
        match c {
            // xgrammar's RegexConverter skips `^` and `$` at every position. Only accept them at
            // whole-string boundaries (including through unquantified enclosing groups) so
            // dropping them under full-string matching does not silently widen the matched
            // language.
            '^' => {
                if !can_start || must_end {
                    return false;
                }
                if paren_depth > 0 {
                    groups[paren_depth - 1] |= GROUP_USED_START;
                }
                s = rest;
                can_quantify = false;
            }
            '$' => {
                if paren_depth > 0 {
                    groups[paren_depth - 1] |= GROUP_USED_END;
                }
                s = rest;
                can_quantify = false;
                can_start = false;
                must_end = true;
            }
            '[' => {
                if must_end {
                    return false;
                }
                let Some(next) = parse_char_class(s) else {
                    return false;
                };
                s = next;
                can_quantify = true;
                can_start = false;
            }
            '(' => {
                if must_end || paren_depth >= MAX_REGEX_NESTING {
                    return false;
                }
                groups[paren_depth] = if can_start { GROUP_OPENED_AT_START } else { 0 };
                paren_depth += 1;
                s = if let Some(after_q) = rest.strip_prefix('?') {
                    let Some(next) = after_q.strip_prefix(':') else {
                        return false;
                    };
                    next
                } else {
                    rest
                };
                can_quantify = false;
            }
            ')' => {
                if paren_depth == 0 {
                    return false;
                }
                paren_depth -= 1;
                let flags = groups[paren_depth];
                let used_start = flags & GROUP_USED_START != 0;
                let used_end = flags & GROUP_USED_END != 0;
                if paren_depth > 0 {
                    groups[paren_depth - 1] |= flags & (GROUP_USED_START | GROUP_USED_END);
                }
                s = rest;
                can_quantify = !used_start && !used_end;
                can_start = false;
                must_end = used_end;
            }
            '|' => {
                s = rest;
                can_quantify = false;
                must_end = false;
                can_start =
                    paren_depth == 0 || (groups[paren_depth - 1] & GROUP_OPENED_AT_START != 0);
            }
            '*' | '+' | '?' | '{' => {
                if !can_quantify || must_end {
                    return false;
                }
                let after_quant = if c == '{' {
                    let Some(end) = parse_repetition(s) else {
                        return false;
                    };
                    end
                } else {
                    rest
                };
                let after_lazy = after_quant.strip_prefix('?').unwrap_or(after_quant);
                if matches!(
                    after_lazy.as_bytes().first(),
                    Some(b'*' | b'+' | b'?' | b'{')
                ) {
                    return false;
                }
                s = after_lazy;
                can_quantify = false;
                can_start = false;
            }
            '\\' => {
                if must_end {
                    return false;
                }
                match next_char(rest) {
                    None | Some('1'..='9' | 'k' | 'p' | 'P' | 'b' | 'B') => return false,
                    Some('d' | 'D' | 'w' | 'W' | 's' | 'S') => s = &rest[1..],
                    Some(_) => {
                        let Some((cp, next)) = parse_char_escape(s) else {
                            return false;
                        };
                        // xgrammar lowers a standalone escaped NUL (`\0`, `\x00`, `\u0000`) to an
                        // empty string literal `""`.
                        if cp == 0 {
                            return false;
                        }
                        s = next;
                    }
                }
                can_quantify = true;
                can_start = false;
            }
            _ => {
                if must_end {
                    return false;
                }
                s = rest;
                can_quantify = true;
                can_start = false;
            }
        }
    }
    paren_depth == 0
}

fn next_char(s: &str) -> Option<char> {
    s.chars().next()
}

fn has_at_least_chars(s: &str, count: usize) -> bool {
    s.chars().take(count).count() == count
}

/// xgrammar's EBNF parser nesting limit (`max_nest_layer_` in `grammar_parser.cc`).
const MAX_REGEX_NESTING: usize = 1000;

/// The largest repetition count that keeps its value in xgrammar: the EBNF lexer reads integers up
/// to `1e15` (`kMaxIntegerInGrammar`), and `grammar_parser.cc` then narrows both bounds via
/// `static_cast<int32_t>`, refusing a range whose narrowed lower bound is negative and truncating
/// larger values.
const MAX_EBNF_INTEGER: u64 = i32::MAX as u64;

/// Whether xgrammar's `EscapeString` renders `cp` as `\xHH`: up to `0xFF`, neither printable ASCII
/// nor one of its named escapes (`\0`, `\a`..`\r`, `\e`). xgrammar's EBNF lexer reads `\x` with
/// unbounded hex digits, so a following ASCII hex digit in `[...]` merges into this codepoint.
fn written_as_hex(cp: u32) -> bool {
    cp <= 0xFF && !matches!(cp, 0x00 | 0x07..=0x0D | 0x1B | 0x20..=0x7E)
}

/// Online validator for EBNF character-class ranges (`EBNFParser::ParseCharClass`), equivalent to
/// scanning a buffered token list in O(1) memory.
enum RangeState {
    /// Ready for the start of a standalone character or `lo-hi` range.
    Start,
    /// Saw a character (or leading `-`) with codepoint `lo`.
    HaveLo(u32),
    /// Saw `lo` followed by `-`; the next token completes `lo..=hi`.
    HaveDash(u32),
}

impl RangeState {
    fn push_char(&mut self, cp: u32) -> Option<()> {
        match *self {
            Self::Start | Self::HaveLo(_) => *self = Self::HaveLo(cp),
            Self::HaveDash(lo) => {
                if lo > cp {
                    return None;
                }
                *self = Self::Start;
            }
        }
        Some(())
    }

    fn push_dash(&mut self) -> Option<()> {
        match *self {
            Self::Start => *self = Self::HaveLo('-' as u32),
            Self::HaveLo(lo) => *self = Self::HaveDash(lo),
            Self::HaveDash(lo) => {
                if lo > '-' as u32 {
                    return None;
                }
                *self = Self::Start;
            }
        }
        Some(())
    }

    fn push_range(&mut self, lo: u32, hi: u32) -> Option<()> {
        self.push_char(lo)?;
        self.push_dash()?;
        self.push_char(hi)
    }
}

/// Parses an escape starting at `s` beginning with `'\\'` as xgrammar's `HandleCharEscape` does,
/// returning `(codepoint, remaining_slice)` or `None` when xgrammar rejects the escape or decodes
/// it differently from ECMA-262 (non-ASCII escapes narrowed to `unsigned char`, `\a`/`\e`/`\U`,
/// `\0` followed by a digit, or `\x` with 1 or 3+ hex digits).
fn parse_char_escape(s: &str) -> Option<(u32, &str)> {
    let after_bs = s.strip_prefix('\\')?;
    let esc = next_char(after_bs)?;
    let rest = &after_bs[esc.len_utf8()..];
    match esc {
        // xgrammar interprets `\a`, `\e`, and `\UHHHHHHHH` as BEL, ESC, and a codepoint, whereas
        // ECMA-262 has no such escapes (identity escapes without `u`, syntax errors with `u`);
        // `\b` is rejected by both callers (word boundary outside `[...]`, kept rejected inside).
        'a' | 'b' | 'e' | 'U' => None,
        'f' => Some((0x0C, rest)),
        'n' => Some((0x0A, rest)),
        'r' => Some((0x0D, rest)),
        't' => Some((0x09, rest)),
        'v' => Some((0x0B, rest)),
        '0' => {
            // `\0` followed by a digit is a legacy octal escape in ECMA-262 Annex B (and an error
            // under `u`), whereas xgrammar reads NUL followed by literal digits.
            if next_char(rest).is_some_and(|c| c.is_ascii_digit()) {
                return None;
            }
            Some((0x00, rest))
        }
        'x' => {
            if !has_at_least_chars(s, 4) {
                return None;
            }
            let mut len = 0usize;
            let mut cp = 0u32;
            let mut cur = rest;
            while let Some(d) = next_char(cur).and_then(|c| c.to_digit(16)) {
                cp = cp.wrapping_mul(16).wrapping_add(d);
                cur = &cur[1..];
                len += 1;
                if len > 2 {
                    return None;
                }
            }
            match len {
                0 => Some(('x' as u32, rest)),
                2 => Some((cp, cur)),
                _ => None,
            }
        }
        'u' => {
            if !has_at_least_chars(s, 5) {
                return None;
            }
            if let Some((cp, after)) = parse_fixed_hex(rest, 4) {
                // Reject surrogate code points (0xD800..=0xDFFF): xgrammar encodes each surrogate
                // separately instead of pairing them into one Unicode scalar value.
                char::from_u32(cp).map(|_| (cp, after))
            } else if let Some(mut cur) = rest.strip_prefix('{') {
                let mut len = 0usize;
                let mut cp = 0u32;
                while len <= 6 {
                    let Some(d) = next_char(cur).and_then(|c| c.to_digit(16)) else {
                        break;
                    };
                    cp = cp.wrapping_mul(16).wrapping_add(d);
                    cur = &cur[1..];
                    len += 1;
                }
                if len > 0 && len <= 6 && char::from_u32(cp).is_some() {
                    cur.strip_prefix('}').map(|after| (cp, after))
                } else {
                    None
                }
            } else {
                Some(('u' as u32, rest))
            }
        }
        'c' => {
            let ctrl = next_char(rest)?;
            ctrl.is_ascii_alphabetic()
                .then(|| ((ctrl as u32) % 32, &rest[1..]))
        }
        // xgrammar's `ParseNextEscaped` casts escaped characters to `unsigned char` before table
        // lookup, so escaping a non-ASCII char can map to an ASCII escape or invert a class range.
        other if !other.is_ascii() => None,
        other => Some((other as u32, rest)),
    }
}

/// Parses `digits` ASCII hex digits (`\uHHHH`) at the start of `s`.
fn parse_fixed_hex(s: &str, digits: usize) -> Option<(u32, &str)> {
    let mut cur = s;
    let mut cp: u32 = 0;
    for _ in 0..digits {
        let d = next_char(cur)?.to_digit(16)?;
        cp = cp.wrapping_mul(16).wrapping_add(d);
        cur = &cur[1..];
    }
    Some((cp, cur))
}

/// Parses a `[...]` character class starting at `s` beginning with `'['`, expanding shorthands and
/// validating ranges online as xgrammar's `HandleCharacterClass` and `EBNFParser::ParseCharClass`
/// do.
fn parse_char_class(s: &str) -> Option<&str> {
    let mut cur = s.strip_prefix('[')?;
    if cur.starts_with(']') {
        return None;
    }
    let negated = if let Some(rest) = cur.strip_prefix('^') {
        cur = rest;
        true
    } else {
        false
    };
    let mut ranges = RangeState::Start;
    let mut first_item = true;
    let mut hex_open = false;
    let mut after_shorthand_lo = false;
    let mut has_non_nul = false;
    while let Some(c) = next_char(cur) {
        if c == ']' {
            // xgrammar lowers a non-negated class holding only NUL (`[\0]`, `[\0-\0]`) to `""`.
            if !negated && !has_non_nul && !matches!(ranges, RangeState::HaveDash(_)) {
                return None;
            }
            return Some(&cur[1..]);
        }
        let was_open = std::mem::take(&mut hex_open);
        let was_shorthand_lo = std::mem::take(&mut after_shorthand_lo);
        match c {
            '\n' | '\r' => return None,
            '-' => {
                // Shorthands ending in a standalone char (`\w` -> `_`, `\s` -> `\ufeff`) turn a
                // following non-trailing unescaped `-` into an EBNF range (e.g. `[\w-z]` -> `_-z`).
                if was_shorthand_lo && !cur[1..].starts_with(']') {
                    return None;
                }
                if !matches!(ranges, RangeState::HaveLo(_)) {
                    has_non_nul = true;
                }
                ranges.push_dash()?;
                cur = &cur[1..];
            }
            '\\' => {
                let after_bs = &cur[1..];
                match next_char(after_bs) {
                    None | Some('1'..='9' | 'b' | 'B' | 'k' | 'p' | 'P') => return None,
                    Some('d' | 'D' | 'w' | 'W' | 's' | 'S')
                        if matches!(ranges, RangeState::HaveDash(_)) =>
                    {
                        // Expanding a shorthand after an open `lo-` turns `lo` and the shorthand's
                        // first character into a bogus range (e.g. `[0-\w]` -> `0-a`, `-`, `z`).
                        return None;
                    }
                    Some('d' | 'w') if was_open => return None,
                    Some('d') => {
                        ranges.push_range(u32::from(b'0'), u32::from(b'9'))?;
                        has_non_nul = true;
                        cur = &after_bs[1..];
                    }
                    Some('D' | 'W' | 'S') => {
                        // Leading and trailing ranges of `\D`, `\W`, `\S` (all start at `0x00` and
                        // end in a range through `0x10_FFFF`).
                        ranges.push_range(0x00, 0x08)?;
                        ranges.push_range(0xFF00, 0x10_FFFF)?;
                        has_non_nul = true;
                        cur = &after_bs[1..];
                    }
                    Some('w') => {
                        ranges.push_range(u32::from(b'a'), u32::from(b'z'))?;
                        ranges.push_char(u32::from(b'_'))?;
                        after_shorthand_lo = true;
                        has_non_nul = true;
                        cur = &after_bs[1..];
                    }
                    Some('s') => {
                        // First and last tokens of xgrammar's `kWhitespaceClassBody` (`\f...\ufeff`).
                        ranges.push_char(0x0C)?;
                        ranges.push_char(0xFEFF)?;
                        after_shorthand_lo = true;
                        has_non_nul = true;
                        cur = &after_bs[1..];
                    }
                    Some(_) => {
                        let (cp, next) = parse_char_escape(cur)?;
                        // `EscapeString('^')` writes an unescaped `^`, which first in a non-negated
                        // class turns `[...]` into a negated EBNF character class.
                        if !negated && first_item && cp == '^' as u32 {
                            return None;
                        }
                        if was_open && u8::try_from(cp).is_ok_and(|b| b.is_ascii_hexdigit()) {
                            return None;
                        }
                        hex_open = written_as_hex(cp);
                        if cp != 0 {
                            has_non_nul = true;
                        }
                        ranges.push_char(cp)?;
                        cur = next;
                    }
                }
            }
            c => {
                // Keep `compiles` a strict subset of the prior `(?`-only rule so patterns
                // previously refused on `main` (such as `^[(?]$`) are never newly admitted.
                if c == '(' && cur[1..].starts_with('?') && !cur[2..].starts_with(':') {
                    return None;
                }
                if was_open && c.is_ascii_hexdigit() {
                    return None;
                }
                has_non_nul = true;
                ranges.push_char(c as u32)?;
                cur = &cur[c.len_utf8()..];
            }
        }
        first_item = false;
    }
    None
}

/// Parses `{m}`, `{m,}`, or `{m,n}` starting at `s` beginning with `'{'`, checking syntax,
/// ordering, and xgrammar's EBNF integer limit.
fn parse_repetition(s: &str) -> Option<&str> {
    let rest = s.strip_prefix('{')?;
    let (lower, after_lower) = parse_ebnf_uint(rest)?;
    if let Some(after_close) = after_lower.strip_prefix('}') {
        return Some(after_close);
    }
    let after_comma = after_lower.strip_prefix(',')?;
    if let Some(after_close) = after_comma.strip_prefix('}') {
        return Some(after_close);
    }
    let (upper, after_upper) = parse_ebnf_uint(after_comma)?;
    if lower > upper {
        return None;
    }
    after_upper.strip_prefix('}')
}

/// Parses one or more ASCII digits capped at [`MAX_EBNF_INTEGER`].
fn parse_ebnf_uint(s: &str) -> Option<(u64, &str)> {
    let mut cur = s;
    let mut value: u64 = 0;
    while let Some(digit) = next_char(cur).and_then(|c| c.to_digit(10)) {
        value = value.checked_mul(10)?.checked_add(u64::from(digit))?;
        if value > MAX_EBNF_INTEGER {
            return None;
        }
        cur = &cur[1..];
    }
    (cur.len() != s.len()).then_some((value, cur))
}

/// Decodes `%HH` percent-escapes in a URI fragment before JSON Pointer lookup (RFC 6901 §6),
/// matching xgrammar's fragment decoding in `json_schema_converter.cc`.
fn percent_decode(s: &str) -> Option<Cow<'_, str>> {
    if !s.contains('%') {
        return Some(Cow::Borrowed(s));
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((hi << 4) | lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).ok().map(Cow::Owned)
}

/// Resolves a local JSON Pointer fragment (without the leading `#`) according to `scope`:
/// - At `Scope::Root` or `Scope::Param`, mirrors `Root::target` (raw JSON Pointer lookup on the
///   tool `root`, without URI percent-decoding; keeping the target as its own parameter document
///   when expanding a parameter).
/// - At `Scope::Inside` (within an emitted JSON Schema leaf), percent-decodes URI fragments first
///   (matching xgrammar's `json_schema_converter.cc`), resolves shadowed `$defs`/`definitions`
///   within `doc`, and preserves `doc` across carried root definitions so sibling references
///   inside carried definitions resolve against the emitted document.
fn resolve_ref<'a>(
    scope: Scope,
    doc: &'a Value,
    root: &'a Value,
    fragment: &str,
) -> Option<(&'a Value, &'a Value)> {
    if scope != Scope::Inside {
        let target = root.pointer(fragment)?;
        let target_doc = if scope == Scope::Param { target } else { root };
        return Some((target_doc, target));
    }
    let decoded = percent_decode(fragment)?;
    let pointer = decoded.as_ref();
    if pointer.is_empty() {
        return Some((doc, doc));
    }
    let top = pointer.strip_prefix('/')?.split('/').next()?;
    if matches!(top, "$defs" | "definitions") {
        if doc.as_object().is_some_and(|map| map.contains_key(top)) {
            doc.pointer(pointer).map(|target| (doc, target))
        } else {
            root.pointer(pointer).map(|target| (doc, target))
        }
    } else if let Some(target) = doc.pointer(pointer) {
        Some((doc, target))
    } else {
        root.pointer(pointer).map(|target| (root, target))
    }
}

type KindMemo = HashMap<(*const Value, *const Map<String, Value>, Scope), Option<bool>>;

/// Whether `map` rules out JSON values of `target` kind, memoized per `(doc, node, scope)` so
/// both wide unions (e.g. 256+ branches) and shared/recursive `$defs` stay linear.
///
/// At `Scope::Param`, follows `Root::options_at`'s exact precedence (`$ref` -> `const` -> `enum`
/// -> `anyOf`/`oneOf` -> single-element `allOf` -> `type`), so combinators or literals are never
/// masked by a conflicting `type`.
fn rules_out_kind(
    map: &Map<String, Value>,
    target: Kind,
    scope: Scope,
    doc: &Value,
    root: &Value,
) -> bool {
    let mut memo = KindMemo::new();
    rules_out_kind_memo(map, target, scope, doc, root, &mut memo)
}

fn rules_out_kind_memo(
    map: &Map<String, Value>,
    target: Kind,
    scope: Scope,
    doc: &Value,
    root: &Value,
    memo: &mut KindMemo,
) -> bool {
    let key = (std::ptr::from_ref(doc), std::ptr::from_ref(map), scope);
    if let Some(cached) = memo.get(&key) {
        return cached.unwrap_or(false);
    }
    memo.insert(key, None);
    let result = rules_out_kind_inner(map, target, scope, doc, root, memo);
    memo.insert(key, Some(result));
    result
}

fn rules_out_kind_inner(
    map: &Map<String, Value>,
    target: Kind,
    scope: Scope,
    doc: &Value,
    root: &Value,
    memo: &mut KindMemo,
) -> bool {
    if scope == Scope::Param {
        if let Some(fragment) = map
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| reference.strip_prefix('#'))
        {
            return resolve_ref(scope, doc, root, fragment).is_some_and(|(next_doc, resolved)| {
                match resolved {
                    Value::Bool(false) => true,
                    Value::Object(next) => {
                        rules_out_kind_memo(next, target, scope, next_doc, root, memo)
                    }
                    _ => false,
                }
            });
        }
        if let Some(value) = map.get("const") {
            return Kind::of(value) != target;
        }
        if let Some(values) = map.get("enum").and_then(Value::as_array) {
            return !values.iter().any(|value| Kind::of(value) == target);
        }
        if let Some(branches) = map
            .get("anyOf")
            .or_else(|| map.get("oneOf"))
            .and_then(Value::as_array)
        {
            return !branches.is_empty()
                && branches.iter().all(|branch| match branch {
                    Value::Bool(false) => true,
                    Value::Object(next) => {
                        rules_out_kind_memo(next, target, scope, branch, root, memo)
                    }
                    _ => false,
                });
        }
        if let Some(all) = map.get("allOf").and_then(Value::as_array) {
            return match all.as_slice() {
                [only] => match only {
                    Value::Bool(false) => true,
                    Value::Object(next) => {
                        rules_out_kind_memo(next, target, scope, only, root, memo)
                    }
                    _ => false,
                },
                _ => false,
            };
        }
    }
    let has_target_literal = map
        .get("const")
        .is_some_and(|value| Kind::of(value) == target)
        || map
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|values| values.iter().any(|value| Kind::of(value) == target));
    let type_rules_out = !has_target_literal
        && match map.get("type") {
            Some(Value::String(name)) => Kind::parse(name).is_some_and(|kind| kind != target),
            Some(Value::Array(names)) => {
                !names.is_empty()
                    && names.iter().all(|name| {
                        name.as_str()
                            .and_then(Kind::parse)
                            .is_some_and(|kind| kind != target)
                    })
            }
            _ => false,
        };
    let const_rules_out = map
        .get("const")
        .is_some_and(|value| Kind::of(value) != target);
    let enum_rules_out = map
        .get("enum")
        .and_then(Value::as_array)
        .is_some_and(|values| !values.iter().any(|value| Kind::of(value) == target));
    if type_rules_out || const_rules_out || enum_rules_out {
        return true;
    }
    if let Some(fragment) = map
        .get("$ref")
        .and_then(Value::as_str)
        .and_then(|reference| reference.strip_prefix('#'))
    {
        if resolve_ref(scope, doc, root, fragment).is_some_and(
            |(next_doc, resolved)| match resolved {
                Value::Bool(false) => true,
                Value::Object(next) => {
                    rules_out_kind_memo(next, target, scope, next_doc, root, memo)
                }
                _ => false,
            },
        ) {
            return true;
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = map.get(key).and_then(Value::as_array) {
            if !branches.is_empty()
                && branches.iter().all(|branch| match branch {
                    Value::Bool(false) => true,
                    Value::Object(next) => {
                        let next_doc = if scope == Scope::Param { branch } else { doc };
                        rules_out_kind_memo(next, target, scope, next_doc, root, memo)
                    }
                    _ => false,
                })
            {
                return true;
            }
        }
    }
    if let Some(branches) = map.get("allOf").and_then(Value::as_array) {
        if branches.iter().any(|branch| match branch {
            Value::Bool(false) => true,
            Value::Object(next) => {
                let next_doc = if scope == Scope::Param { branch } else { doc };
                rules_out_kind_memo(next, target, scope, next_doc, root, memo)
            }
            _ => false,
        }) {
            return true;
        }
    }
    false
}

/// Position of a node during [`has_uncompiled_pattern`]: at the tool's parameters schema (`Root`),
/// at a top-level parameter or union branch (`Param`, which becomes its own emitted JSON Schema
/// document root in `build.rs`), or nested inside an emitted schema (`Inside`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Scope {
    Root,
    Param,
    Inside,
}

/// Whether any schema reachable from `root` (following active schema-valued keywords and local
/// `$ref` pointers, while skipping unreferenced `$defs`/`definitions` and unreferenced extension
/// metadata) holds an uncompilable `pattern` that can apply to a string value.
///
/// Visits each `(document, node, scope)` triple at most once, expands each dynamic definition
/// group at most once, and caches `compiles(pattern)` per schema node so shared or recursive
/// `$defs` stay linear.
pub(super) fn has_uncompiled_pattern(root: &Value) -> bool {
    let mut visited: HashSet<(*const Value, *const Value, Scope)> = HashSet::new();
    let mut expanded_groups: HashSet<(*const Value, *const Value, &'static str)> = HashSet::new();
    let mut pattern_ok: HashMap<*const Value, bool> = HashMap::new();
    let mut stack: Vec<(&Value, &Value, Scope)> = vec![(root, root, Scope::Root)];
    while let Some((doc, node, scope)) = stack.pop() {
        let Value::Object(map) = node else {
            continue;
        };
        if !visited.insert((std::ptr::from_ref(doc), std::ptr::from_ref(node), scope)) {
            continue;
        }
        // A tool's arguments are always an object (`strict.rs` rejects non-object parameter roots),
        // so a direct `pattern` on `Scope::Root` cannot apply to any string value.
        if scope != Scope::Root {
            if let Some(pattern) = map.get("pattern").and_then(Value::as_str) {
                if !pattern.is_empty() {
                    let ok = *pattern_ok
                        .entry(std::ptr::from_ref(node))
                        .or_insert_with(|| compiles(pattern));
                    if !ok && !rules_out_kind(map, Kind::String, scope, doc, root) {
                        return true;
                    }
                }
            }
        }
        if let Some(fragment) = map
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| reference.strip_prefix('#'))
        {
            if let Some((target_doc, target)) = resolve_ref(scope, doc, root, fragment) {
                stack.push((target_doc, target, scope));
            }
        }
        if map.contains_key("$dynamicRef") || map.contains_key("$recursiveRef") {
            for group_key in ["$defs", "definitions"] {
                let holder = if scope != Scope::Root
                    && doc.as_object().is_some_and(|m| m.contains_key(group_key))
                {
                    doc
                } else {
                    root
                };
                let expand_doc = if scope == Scope::Root { root } else { doc };
                if expanded_groups.insert((
                    std::ptr::from_ref(expand_doc),
                    std::ptr::from_ref(holder),
                    group_key,
                )) {
                    if let Some(Value::Object(named)) = holder.get(group_key) {
                        for sub in named.values() {
                            stack.push((expand_doc, sub, Scope::Inside));
                        }
                    }
                }
            }
        }
        let mut no_object: Option<bool> = None;
        let mut no_array: Option<bool> = None;
        for (key, member) in map {
            match key.as_str() {
                // Definitions and `contentSchema` annotations are visited only when targeted by `$ref`.
                "$defs" | "definitions" | "contentSchema" => {}
                "properties" | "patternProperties" | "dependentSchemas" | "dependencies" => {
                    let excluded = *no_object
                        .get_or_insert_with(|| rules_out_kind(map, Kind::Object, scope, doc, root));
                    if !excluded {
                        if let Value::Object(named) = member {
                            let is_param_map = scope == Scope::Root && key == "properties";
                            for sub in named.values() {
                                if is_param_map {
                                    stack.push((sub, sub, Scope::Param));
                                } else {
                                    stack.push((doc, sub, Scope::Inside));
                                }
                            }
                        }
                    }
                }
                "additionalProperties" | "unevaluatedProperties" | "propertyNames" => {
                    let excluded = *no_object
                        .get_or_insert_with(|| rules_out_kind(map, Kind::Object, scope, doc, root));
                    if !excluded {
                        if scope == Scope::Root && key == "additionalProperties" {
                            stack.push((member, member, Scope::Param));
                        } else {
                            stack.push((doc, member, Scope::Inside));
                        }
                    }
                }
                "items" | "additionalItems" | "unevaluatedItems" | "contains" => {
                    let excluded = *no_array
                        .get_or_insert_with(|| rules_out_kind(map, Kind::Array, scope, doc, root));
                    if !excluded {
                        match member {
                            Value::Array(items) => {
                                stack.extend(items.iter().map(|sub| (doc, sub, Scope::Inside)));
                            }
                            one => stack.push((doc, one, Scope::Inside)),
                        }
                    }
                }
                "prefixItems" => {
                    let excluded = *no_array
                        .get_or_insert_with(|| rules_out_kind(map, Kind::Array, scope, doc, root));
                    if !excluded {
                        if let Value::Array(items) = member {
                            stack.extend(items.iter().map(|sub| (doc, sub, Scope::Inside)));
                        }
                    }
                }
                "not" | "if" => {
                    stack.push((doc, member, Scope::Inside));
                }
                "then" | "else" if map.contains_key("if") => {
                    stack.push((doc, member, Scope::Inside));
                }
                "anyOf" | "oneOf" | "allOf" => {
                    if let Value::Array(items) = member {
                        for sub in items {
                            let branch_doc = if scope == Scope::Param { sub } else { doc };
                            stack.push((branch_doc, sub, scope));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Literal-value schema keywords whose contents must never be mutated in place.
const LITERAL_VALUES: [&str; 4] = ["const", "enum", "default", "examples"];

/// Strips `pattern`s xgrammar does not compile ([`compiles`]), and empty `pattern: ""` (which
/// constrains nothing in JSON Schema but matches only `""` on xgrammar's JSON-schema path), at
/// every position in `schema` outside literal-value keywords (`const`, `enum`, `default`,
/// `examples`). Named schema maps ([`NAMED_SCHEMAS`]) are traversed by value so user properties
/// or definitions named `default`/`const`/`enum`/`examples` are still cleaned without mutating
/// declared literal values.
///
/// If a local `$ref` points inside a literal-value keyword (such as `#/properties/raw/const`)
/// whose target holds an empty or uncompilable `pattern`, the literal is preserved verbatim and
/// the `$ref` is redirected to a cleaned copy stored under a fresh non-`$defs` key at the
/// document root.
pub(super) fn drop_uncompiled_patterns(schema: &mut Value) {
    let mut literal_refs = Vec::new();
    strip_patterns_in_place(schema, &mut literal_refs);
    if literal_refs.is_empty() || !schema.is_object() {
        return;
    }
    let mut redirects: HashMap<String, String> = HashMap::new();
    let mut extra_copies: Vec<(String, Value)> = Vec::new();
    let mut next_id: usize = 0;
    let mut queue = literal_refs;
    while let Some(raw_ref) = queue.pop() {
        let Some(fragment) = raw_ref.strip_prefix('#') else {
            continue;
        };
        let Some(decoded) = percent_decode(fragment) else {
            continue;
        };
        if redirects.contains_key(&raw_ref) {
            continue;
        }
        let Some(target) = schema.pointer(&decoded) else {
            continue;
        };
        let mut cleaned = target.clone();
        let mut nested_refs = Vec::new();
        strip_patterns_in_place(&mut cleaned, &mut nested_refs);
        if cleaned == *target && nested_refs.is_empty() {
            continue;
        }
        let Some(root_map) = schema.as_object() else {
            return;
        };
        let key = loop {
            let candidate = format!("__symphony_cleaned_ref_{next_id}");
            next_id += 1;
            if !root_map.contains_key(&candidate)
                && !extra_copies.iter().any(|(used, _)| used == &candidate)
            {
                break candidate;
            }
        };
        redirects.insert(raw_ref, format!("#/{key}"));
        extra_copies.push((key, cleaned));
        queue.extend(nested_refs);
    }
    if redirects.is_empty() {
        return;
    }
    rewrite_refs_in_place(schema, &redirects);
    for (_, copy) in &mut extra_copies {
        rewrite_refs_in_place(copy, &redirects);
    }
    if let Some(root_map) = schema.as_object_mut() {
        for (key, copy) in extra_copies {
            root_map.insert(key, copy);
        }
    }
}

fn pointer_enters_literal_value(fragment: &str) -> bool {
    let Some(decoded) = percent_decode(fragment) else {
        return false;
    };
    let mut prev_was_named_map = false;
    for segment in decoded.strip_prefix('/').unwrap_or(&decoded).split('/') {
        let token = segment.replace("~1", "/").replace("~0", "~");
        if !prev_was_named_map && LITERAL_VALUES.contains(&token.as_str()) {
            return true;
        }
        prev_was_named_map = NAMED_SCHEMAS.contains(&token.as_str());
    }
    false
}

fn strip_patterns_in_place(schema: &mut Value, literal_refs: &mut Vec<String>) {
    match schema {
        Value::Object(map) => {
            if map
                .get("pattern")
                .and_then(Value::as_str)
                .is_some_and(|pattern| pattern.is_empty() || !compiles(pattern))
            {
                map.remove("pattern");
            }
            if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
                if let Some(fragment) = reference.strip_prefix('#') {
                    if pointer_enters_literal_value(fragment) {
                        literal_refs.push(reference.to_string());
                    }
                }
            }
            for (key, member) in map.iter_mut() {
                if LITERAL_VALUES.contains(&key.as_str()) {
                    continue;
                }
                if NAMED_SCHEMAS.contains(&key.as_str()) {
                    if let Value::Object(named) = member {
                        for subschema in named.values_mut() {
                            strip_patterns_in_place(subschema, literal_refs);
                        }
                    }
                } else {
                    strip_patterns_in_place(member, literal_refs);
                }
            }
        }
        Value::Array(members) => {
            for member in members {
                strip_patterns_in_place(member, literal_refs);
            }
        }
        _ => {}
    }
}

fn rewrite_refs_in_place(schema: &mut Value, redirects: &HashMap<String, String>) {
    match schema {
        Value::Object(map) => {
            if let Some(Value::String(reference)) = map.get_mut("$ref") {
                if let Some(replacement) = redirects.get(reference.as_str()) {
                    *reference = replacement.clone();
                }
            }
            for (key, member) in map.iter_mut() {
                if LITERAL_VALUES.contains(&key.as_str()) {
                    continue;
                }
                if NAMED_SCHEMAS.contains(&key.as_str()) {
                    if let Value::Object(named) = member {
                        for subschema in named.values_mut() {
                            rewrite_refs_in_place(subschema, redirects);
                        }
                    }
                } else {
                    rewrite_refs_in_place(member, redirects);
                }
            }
        }
        Value::Array(members) => {
            for member in members {
                rewrite_refs_in_place(member, redirects);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn kinds(schema: &Value) -> Vec<Kind> {
        Root(schema)
            .options(schema)
            .into_iter()
            .map(|option| option.kind)
            .collect()
    }

    #[test]
    fn unknown_types_widen_while_known_types_stay_narrow() {
        let all = Kind::ALL.to_vec();
        assert_eq!(kinds(&json!({"type": "tuple"})), all);
        assert_eq!(kinds(&json!({"type": ["string", "tuple"]})), all);
        assert_eq!(
            kinds(&json!({"type": ["string", "null"]})),
            [Kind::String, Kind::Null]
        );
        assert_eq!(kinds(&json!({"type": "int64"})), [Kind::Integer]);
        assert_eq!(kinds(&json!({"type": "Dict[str, int]"})), [Kind::Object]);
    }

    #[test]
    fn references_expand_once_and_unions_split() {
        let schema = json!({"$defs": {"Unit": {"enum": ["c", "f"]}},
            "properties": {"u": {"anyOf": [
                {"$ref": "#/$defs/Unit"}, {"$ref": "#/$defs/Unit"}]}}});
        let options = Root(&schema).options(&schema["properties"]["u"]);
        assert_eq!(options.len(), 2);
        assert!(matches!(options[0].source, Source::Literal(_)));
        let cyclic = json!({"$defs": {"A": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"});
        assert_eq!(kinds(&cyclic), Kind::ALL.to_vec());
    }

    #[test]
    fn patterns_xgrammar_refuses_are_told_apart() {
        for pattern in [
            "",
            r"^$",
            r"^[A-Z]{3}$",
            r"^a$|^b$",
            r"(?:^red$|^blue$)",
            r"(^\d{5}$)|(^\d{5}-\d{4}$)",
            r"((?:^a$|^b$))",
            r"^(?:^a$|^b$)$",
            r"(?:^a)b$",
            r"^a(?:b$)",
            r"(?:^a|b)(?:c|d)",
            r"(?:a|b)(?:c|d$)",
            r"(a$|b)|c",
            r"(a|(^b))c",
            r"(?:ab)+\d",
            r"a*?b+?c??d{1,3}?",
            r"[^]",
            r"[^]]",
            r"[\wz]",
            r"[\w\-z]",
            r"[\w-]",
            r"[-\w]",
            r"[\s-]",
            r"[\d-z]",
            r"[\d-\w]",
            r"[\S-z]",
            r"[\cA-\cZ]",
            r"\u{1F600}",
            "^😀$",
            r"a{2147483647}",
            r"[^\n]+",
            r"[\x00-\x1f]",
            r"[^\0]+",
            r"[\0a]",
            r"[\0-]",
            r"(|a)(b|)",
            // A hex digit does not follow an escape xgrammar renders as `\xHH`.
            r"[A-Z\u00e9]",
            r"[\u00e9-\u00ff]",
            r"[\u00e9g-z]",
            r"[\tA]",
            r"[a\^]",
            r"[^\^a]",
            r"^\x41g$",
        ] {
            assert!(compiles(pattern), "expected compiles: {pattern:?}");
        }
        for pattern in [
            r"^(?!\s*$).+$",
            r"(?<=a)b",
            r"(?i)abc",
            r"^(?<year>\d{4})-(?<month>\d{2})$",
            r"(?<>a)",
            r"(?<n1>a)",
            r"^\p{L}+$",
            r"[\p{L}]+",
            r"(a)\1",
            r"^[\123]$",
            r"\012",
            r"[\012]",
            r"\k<x>",
            r"[\k]",
            r"\bword\b",
            r"[\b]",
            r"[\B]",
            "a\0b",
            r"a\0b",
            r"a\x00g",
            r"a\u0000b",
            r"a\u{0}b",
            r"[\0]",
            r"[\x00]",
            r"[\u0000]",
            r"[\0-\0]",
            "[^\n]+",
            "[\r]",
            r"[]",
            r"[unclosed",
            r"[z-a]",
            r"[a-\d]",
            r"[0-\d]",
            r"[0-\w]",
            r"[a-\w]",
            r"[0-\s]",
            r"[\0-\D]",
            r"[\w-z]",
            r"[\w-a]",
            r"[\w--]",
            r"[\w-\d]",
            r"[\s-z]",
            r"[\s-\u{10000}]",
            r"\a",
            r"\e",
            r"\U0001F600",
            r"[a-\a]",
            r"[a-\e]",
            r"[\U0001F600-z]",
            r"[\cZ-\cA]",
            r"\x4",
            r"\x4g",
            r"^\x41B$",
            r"^[\x1f41]$",
            r"\u41",
            r"\uD800",
            r"\uDFFF",
            r"^\uD83D\uDE00$",
            r"\u{}",
            r"\u{D800}",
            r"\u{110000}",
            r"^[\u{110000}]+$",
            r"\u{1234567}",
            r"\c",
            r"\c+",
            r"\cé",
            // Non-ASCII escapes are narrowed to `unsigned char` by xgrammar.
            r"[a-\Ş]",
            r"[\Şa]",
            r"(",
            r"a)",
            r"(?",
            r"*a",
            r"^$?",
            r"a$?",
            r"a+$?",
            r"$^",
            r"^(?:yes|no|maybe)$?",
            r"^(?:root$|user)[0-9]*$",
            r"(?:^a)+",
            r"(?:^a)?",
            r"((?:^a)b)+",
            r"(?:a$)+",
            r"(?:a$)?",
            r"(?:a$|b)c",
            r"(?:a|b$)c",
            r"((a$|b)|c)d",
            r"a(?:^b)",
            r"a(?:b|^c)",
            r"(a|(^b))+",
            r"^a$b",
            r"a^b",
            r"a**",
            r"a{2,}+",
            r"a???",
            r"a{,3}",
            r"a{3,2}",
            r"a{1000000000000001}",
            // xgrammar narrows `{m,n}` counts to `int32_t`, refusing negative narrowed bounds.
            r"a{2147483648}",
            r"a{1000000000000000}",
            // xgrammar renders these escapes as `\xHH` and merges a following hex digit.
            r"[\u00e9A-Z]",
            r"[\x80\d]",
            r"[\cZ0-9]",
            r"[\x1f\x41]",
            // Escaped `^` first in a non-negated class is emitted unescaped and negates the class.
            r"[\^a]",
            r"[\u005ea]",
            // Keep `(?` (non-`:`) inside `[...]` rejected to remain a strict subset of `main`.
            r"^[(?]$",
            r"[(?!]",
        ] {
            assert!(!compiles(pattern), "expected rejected: {pattern:?}");
        }
        assert!(compiles(&format!(
            "{}a{}",
            "(".repeat(1000),
            ")".repeat(1000)
        )));
        assert!(!compiles(&format!(
            "{}a{}",
            "(".repeat(1001),
            ")".repeat(1001)
        )));

        let mut schema = json!({
            "type": "object",
            "default": {"pattern": r"^(?!ignored)"},
            "const": {"type": "string", "pattern": ""},
            "x-ui": {"pattern": "*.csv"},
            "properties": {
                "a": {"type": "string", "pattern": r"^(?!x)"},
                "b": {"type": "string", "pattern": "^b$"},
                "c": {"type": "string", "pattern": "[^\n]+"},
                "default": {"type": "string", "pattern": "[^\n]+"},
                "const": {"type": "string", "pattern": r"^(?!x)"},
                "n": {"type": "integer", "pattern": "a^b"},
            }
        });
        assert!(has_uncompiled_pattern(&schema));
        drop_uncompiled_patterns(&mut schema);
        assert_eq!(schema["default"]["pattern"], r"^(?!ignored)");
        assert_eq!(schema["const"]["pattern"], "");
        assert!(schema["properties"]["a"].get("pattern").is_none());
        assert_eq!(schema["properties"]["b"]["pattern"], "^b$");
        assert!(schema["properties"]["c"].get("pattern").is_none());
        assert!(schema["properties"]["default"].get("pattern").is_none());
        assert!(schema["properties"]["const"].get("pattern").is_none());
        assert!(schema["properties"]["n"].get("pattern").is_none());

        // Non-string schemas, inactive keywords, and unreferenced extension metadata do not
        // report an uncompilable pattern in `has_uncompiled_pattern`.
        let non_string = json!({
            "type": "object",
            "x-ui": {"pattern": "*.csv"},
            "properties": {
                "n": {"type": "integer", "pattern": "a^b"},
                "c": {"const": 42, "pattern": "a^b"},
                "e": {"enum": [1, 2], "pattern": "a^b"},
                "u": {"anyOf": [{"type": "integer"}, {"type": "null"}], "pattern": "a^b"},
                "p": {"type": "integer", "properties": {"v": {"type": "string", "pattern": "a^b"}}},
                "r": {"$ref": "#/$defs/Int", "pattern": "a^b"},
                "t": {"type": "string", "then": {"pattern": "a^b"}},
                "cs": {"type": "string", "contentSchema": {"type": "string", "pattern": "a^b"}},
            },
            "$defs": {
                "Int": {"type": "integer"},
                "default": {"type": "string", "pattern": "(?=x)x"},
            }
        });
        assert!(!has_uncompiled_pattern(&non_string));

        // Nested local `$ref` targets (including percent-encoded pointers) are detected by
        // `has_uncompiled_pattern` and cleaned by `drop_uncompiled_patterns`, while `const`
        // values are never mutated in place and `$ref`s into `const` redirect to a cleaned copy.
        let mut ref_target = json!({
            "type": "object",
            "properties": {
                "o": {
                    "type": "object",
                    "properties": {
                        "v": {"$ref": "#/x%2Dshared"},
                        "raw": {"const": {"type": "string", "pattern": ""}},
                        "ref_const": {"$ref": "#/properties/raw/const"},
                    },
                    "x-shared": {"type": "string", "pattern": "(?=x)x"},
                }
            }
        });
        assert!(has_uncompiled_pattern(&ref_target));
        let inner = &mut ref_target["properties"]["o"];
        drop_uncompiled_patterns(inner);
        assert!(inner["x-shared"].get("pattern").is_none());
        assert_eq!(inner["properties"]["raw"]["const"]["pattern"], "");
        assert_eq!(
            inner["properties"]["ref_const"]["$ref"],
            "#/__symphony_cleaned_ref_0"
        );
        assert!(inner["__symphony_cleaned_ref_0"].get("pattern").is_none());

        // `items` does not exclude strings in JSON Schema when `type` is absent.
        let union_with_items = json!({
            "type": "object",
            "properties": {
                "v": {
                    "anyOf": [{"type": "string"}, {"type": "array"}],
                    "items": {"type": "integer"},
                    "pattern": "a^b"
                }
            }
        });
        assert!(has_uncompiled_pattern(&union_with_items));
    }
}
