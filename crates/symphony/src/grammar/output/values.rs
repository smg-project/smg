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

use std::{borrow::Cow, collections::HashSet};

use serde_json::{json, Map, Value};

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

/// Whether xgrammar's regex-to-EBNF converter and EBNF parser compile `pattern`.
///
/// Mirrors xgrammar's `RegexConverter` and EBNF character-class / repetition rules: rejects NUL
/// bytes, unescaped newlines (`\n`/`\r`) inside `[...]`, lookaround, group modifier flags,
/// non-ASCII-alphabetic named groups, backreferences, Unicode properties, word boundaries,
/// unfinished or invalid escapes, empty/unclosed `[...]`, inverted character-class ranges (after
/// shorthand expansion), unbalanced or over-deep parentheses, malformed/inverted or over-`1e15`
/// `{m,n}` counts, dangling quantifiers (with `^`/`$` ignored), and stacked quantifiers.
pub(super) fn compiles(pattern: &str) -> bool {
    if pattern.contains('\0') {
        return false;
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    let mut paren_depth: usize = 0;
    let mut can_quantify = false;

    while i < chars.len() {
        match chars[i] {
            // xgrammar's RegexConverter skips `^` and `$` without emitting an EBNF element.
            '^' | '$' => i += 1,
            '[' => {
                let Some(next) = parse_char_class(&chars, i) else {
                    return false;
                };
                i = next;
                can_quantify = true;
            }
            '(' => {
                paren_depth += 1;
                if paren_depth > MAX_REGEX_NESTING {
                    return false;
                }
                i += 1;
                if chars.get(i) == Some(&'?') {
                    let Some(next) = parse_group_modifier(&chars, i + 1) else {
                        return false;
                    };
                    i = next;
                }
                can_quantify = false;
            }
            ')' => {
                if paren_depth == 0 {
                    return false;
                }
                paren_depth -= 1;
                i += 1;
                can_quantify = true;
            }
            '|' => {
                i += 1;
                can_quantify = false;
            }
            '*' | '+' | '?' | '{' => {
                if !can_quantify {
                    return false;
                }
                let next = if chars[i] == '{' {
                    let Some(end) = parse_repetition(&chars, i) else {
                        return false;
                    };
                    end
                } else {
                    i + 1
                };
                i = next + usize::from(chars.get(next) == Some(&'?'));
                if matches!(chars.get(i), Some('*' | '+' | '?' | '{')) {
                    return false;
                }
                can_quantify = false;
            }
            '\\' => {
                match chars.get(i + 1) {
                    None | Some('1'..='9' | 'k' | 'p' | 'P' | 'b' | 'B') => return false,
                    Some('d' | 'D' | 'w' | 'W' | 's' | 'S') => i += 2,
                    Some(_) => {
                        let Some((_, consumed)) = parse_char_escape(&chars[i..]) else {
                            return false;
                        };
                        i += consumed;
                    }
                }
                can_quantify = true;
            }
            _ => {
                i += 1;
                can_quantify = true;
            }
        }
    }
    paren_depth == 0
}

/// Parses a `(?...)` group modifier starting right after `(?`: allows `(?:` and ASCII-alphabetic
/// named groups `(?<name>`, rejecting lookaround, modifier flags, and invalid names.
fn parse_group_modifier(chars: &[char], mut i: usize) -> Option<usize> {
    match chars.get(i)? {
        ':' => Some(i + 1),
        '<' => {
            i += 1;
            if matches!(chars.get(i), Some('=' | '!')) {
                return None;
            }
            while chars.get(i).is_some_and(char::is_ascii_alphabetic) {
                i += 1;
            }
            (chars.get(i) == Some(&'>')).then_some(i + 1)
        }
        _ => None,
    }
}

/// xgrammar's EBNF parser nesting limit (`max_nest_layer_` in `grammar_parser.cc`).
const MAX_REGEX_NESTING: usize = 1000;

/// xgrammar's EBNF integer literal limit (`kMaxIntegerInGrammar` in `grammar_parser.cc`).
const MAX_EBNF_INTEGER: u64 = 1_000_000_000_000_000;

/// A token inside an EBNF character class (`EBNFLexer::ParseCharClassToken`).
#[derive(Clone, Copy)]
enum ClassToken {
    Char(u32),
    Dash,
}

impl ClassToken {
    fn codepoint(self) -> u32 {
        match self {
            Self::Char(cp) => cp,
            Self::Dash => '-' as u32,
        }
    }
}

/// Parses an escape starting at `rem[0] == '\\'` as xgrammar's `HandleCharEscape` does, returning
/// `(codepoint, chars_consumed)` or `None` when xgrammar rejects the escape.
fn parse_char_escape(rem: &[char]) -> Option<(u32, usize)> {
    if rem.len() < 2
        || (rem[1] == 'u' && rem.len() < 5)
        || (rem[1] == 'x' && rem.len() < 4)
        || (rem[1] == 'c' && rem.len() < 3)
    {
        return None;
    }
    match rem[1] {
        'a' => Some((0x07, 2)),
        'b' => Some((0x08, 2)),
        'f' => Some((0x0C, 2)),
        'n' => Some((0x0A, 2)),
        'r' => Some((0x0D, 2)),
        't' => Some((0x09, 2)),
        'v' => Some((0x0B, 2)),
        '0' => Some((0x00, 2)),
        'e' => Some((0x1B, 2)),
        'x' => {
            let (mut len, mut cp) = (0, 0u32);
            while let Some(d) = rem.get(2 + len).and_then(|c| c.to_digit(16)) {
                cp = cp.wrapping_mul(16).wrapping_add(d);
                len += 1;
            }
            Some(if len > 0 {
                (cp, 2 + len)
            } else {
                ('x' as u32, 2)
            })
        }
        'u' => {
            if let Some(hit) = parse_fixed_hex(rem, 4) {
                Some(hit)
            } else if rem[2] == '{' {
                let (mut len, mut cp) = (0, 0u32);
                while len <= 6 {
                    let Some(d) = rem.get(3 + len).and_then(|c| c.to_digit(16)) else {
                        break;
                    };
                    cp = cp.wrapping_mul(16).wrapping_add(d);
                    len += 1;
                }
                (len > 0 && len <= 6 && rem.get(3 + len) == Some(&'}')).then_some((cp, 4 + len))
            } else {
                Some(('u' as u32, 2))
            }
        }
        'U' => Some(parse_fixed_hex(rem, 8).unwrap_or(('U' as u32, 2))),
        'c' => rem[2]
            .is_ascii_alphabetic()
            .then_some(((rem[2] as u32) % 32, 3)),
        other => Some((other as u32, 2)),
    }
}

/// Parses `\uHHHH` (4 hex digits) or `\UHHHHHHHH` (8 hex digits) starting at `rem[0] == '\\'`.
fn parse_fixed_hex(rem: &[char], digits: usize) -> Option<(u32, usize)> {
    let slice = rem.get(2..2 + digits)?;
    let mut cp: u32 = 0;
    for &c in slice {
        cp = cp.wrapping_mul(16).wrapping_add(c.to_digit(16)?);
    }
    Some((cp, 2 + digits))
}

/// Appends a `lo..=hi` range as `[Char(lo), Dash, Char(hi)]` for EBNF character-class validation.
fn push_range(tokens: &mut Vec<ClassToken>, lo: u32, hi: u32) {
    tokens.extend([ClassToken::Char(lo), ClassToken::Dash, ClassToken::Char(hi)]);
}

/// Parses a `[...]` character class starting at `chars[start] == '['`, expanding shorthands and
/// validating ranges as xgrammar's `HandleCharacterClass` and `EBNFParser::ParseCharClass` do.
fn parse_char_class(chars: &[char], start: usize) -> Option<usize> {
    let mut i = start + 1;
    if chars.get(i) == Some(&']') {
        return None;
    }
    if chars.get(i) == Some(&'^') {
        i += 1;
    }
    let mut tokens = Vec::new();
    while i < chars.len() && chars[i] != ']' {
        match chars[i] {
            '\n' | '\r' => return None,
            '-' => {
                tokens.push(ClassToken::Dash);
                i += 1;
            }
            '\\' => match chars.get(i + 1) {
                None | Some('p' | 'P') => return None,
                Some('d') => {
                    push_range(&mut tokens, b'0'.into(), b'9'.into());
                    i += 2;
                }
                Some('D' | 'W' | 'S') => {
                    // Leading and trailing ranges of `\D`, `\W`, `\S` (all start at `0x00` and
                    // end in a range through `0x10_FFFF`).
                    push_range(&mut tokens, 0x00, 0x08);
                    push_range(&mut tokens, 0xFF00, 0x10_FFFF);
                    i += 2;
                }
                Some('w') => {
                    push_range(&mut tokens, b'a'.into(), b'z'.into());
                    tokens.push(ClassToken::Char(b'_'.into()));
                    i += 2;
                }
                Some('s') => {
                    // First and last tokens of xgrammar's `kWhitespaceClassBody` (`\f...\ufeff`).
                    tokens.extend([ClassToken::Char(0x0C), ClassToken::Char(0xFEFF)]);
                    i += 2;
                }
                Some(_) => {
                    let (cp, consumed) = parse_char_escape(&chars[i..])?;
                    tokens.push(ClassToken::Char(cp));
                    i += consumed;
                }
            },
            c => {
                tokens.push(ClassToken::Char(c as u32));
                i += 1;
            }
        }
    }
    if i >= chars.len() {
        return None;
    }

    let mut t = 0;
    while t < tokens.len() {
        let lo = tokens[t].codepoint();
        t += 1;
        if t + 1 < tokens.len() && matches!(tokens[t], ClassToken::Dash) {
            if lo > tokens[t + 1].codepoint() {
                return None;
            }
            t += 2;
        }
    }
    Some(i + 1)
}

/// Parses `{m}`, `{m,}`, or `{m,n}` starting at `chars[start] == '{'`, checking syntax, ordering,
/// and xgrammar's EBNF integer limit.
fn parse_repetition(chars: &[char], start: usize) -> Option<usize> {
    let (lower, mut i) = parse_ebnf_uint(chars, start + 1)?;
    match chars.get(i) {
        Some('}') => Some(i + 1),
        Some(',') => {
            i += 1;
            if chars.get(i) == Some(&'}') {
                return Some(i + 1);
            }
            let (upper, end) = parse_ebnf_uint(chars, i)?;
            if lower > upper || chars.get(end) != Some(&'}') {
                return None;
            }
            Some(end + 1)
        }
        _ => None,
    }
}

/// Parses one or more ASCII digits capped at [`MAX_EBNF_INTEGER`].
fn parse_ebnf_uint(chars: &[char], start: usize) -> Option<(u64, usize)> {
    let mut i = start;
    let mut value: u64 = 0;
    while let Some(digit) = chars.get(i).and_then(|c| c.to_digit(10)) {
        value = value.checked_mul(10)?.checked_add(u64::from(digit))?;
        if value > MAX_EBNF_INTEGER {
            return None;
        }
        i += 1;
    }
    (i > start).then_some((value, i))
}

/// `schema` without the `pattern`s xgrammar does not compile ([`compiles`]), at every depth;
/// whether it held one.
pub(super) fn drop_uncompiled_patterns(schema: &mut Value) -> bool {
    const VALUES: [&str; 4] = ["const", "enum", "default", "examples"];
    let mut changed = false;
    match schema {
        Value::Object(map) => {
            if map
                .get("pattern")
                .and_then(Value::as_str)
                .is_some_and(|pattern| !compiles(pattern))
            {
                map.remove("pattern");
                changed = true;
            }
            for (key, member) in map.iter_mut() {
                if !VALUES.contains(&key.as_str()) {
                    changed |= drop_uncompiled_patterns(member);
                }
            }
        }
        Value::Array(members) => {
            for member in members {
                changed |= drop_uncompiled_patterns(member);
            }
        }
        _ => {}
    }
    changed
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
            r"^[A-Z]{3}$",
            r"(?:ab)+\d",
            r"^(?<year>\d{4})-(?<month>\d{2})$",
            r"^(?:yes|no|maybe)$?",
            r"a*?b+?c??d{1,3}?",
            r"[^]",
            r"[^]]",
            r"[\d-z]",
            r"[\d-\w]",
            r"[\S-z]",
            r"[\cA-\cZ]",
            r"[\b]",
            r"\u{1F600}",
            r"a{1000000000000000}",
            r"[^\n]+",
            r"(|a)(b|)",
        ] {
            assert!(compiles(pattern), "expected compiles: {pattern:?}");
        }
        for pattern in [
            r"^(?!\s*$).+$",
            r"(?<=a)b",
            r"(?i)abc",
            r"(?<n1>a)",
            r"^\p{L}+$",
            r"[\p{L}]+",
            r"(a)\1",
            r"\k<x>",
            r"\bword\b",
            "a\0b",
            "[^\n]+",
            "[\r]",
            r"[]",
            r"[unclosed",
            r"[z-a]",
            r"[a-\d]",
            r"[\w-\d]",
            r"[\s-z]",
            r"[a-\a]",
            r"[a-\e]",
            r"[\U0001F600-z]",
            r"[\cZ-\cA]",
            r"\x4",
            r"\u41",
            r"\u{}",
            r"\u{1234567}",
            r"\c",
            r"\c+",
            r"(",
            r"a)",
            r"(?",
            r"*a",
            r"^$?",
            r"a+$?",
            r"a**",
            r"a{2,}+",
            r"a???",
            r"a{,3}",
            r"a{3,2}",
            r"a{1000000000000001}",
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

        let mut schema = json!({"type": "object", "properties": {
            "a": {"type": "string", "pattern": r"^(?!x)"},
            "b": {"type": "string", "pattern": "^b$"},
            "c": {"type": "string", "pattern": "[^\n]+"}
        }});
        assert!(drop_uncompiled_patterns(&mut schema));
        assert!(schema["properties"]["a"].get("pattern").is_none());
        assert_eq!(schema["properties"]["b"]["pattern"], "^b$");
        assert!(schema["properties"]["c"].get("pattern").is_none());
    }
}
