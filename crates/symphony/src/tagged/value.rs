//! What the text of a tagged parameter means as JSON. Where the template writes a newline after
//! the opening tag and one before the closing tag, the caller removes exactly those two; every
//! other byte is the value's.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::{
    json::{PartialJson, Prefix},
    tagged::assembler::push_escaped,
};

/// `None` is what a template writes for a null argument.
pub(crate) const NULL_WORDS: [&str; 2] = ["null", "None"];

/// The tag MiniMax M3 writes around each element of a list.
pub(crate) const ITEM: &str = "item";

/// The type a tool declares for one parameter, of the types that change how its text is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    String,
    NullableString,
    Integer,
    /// A schema that admits `array` and nothing else. [`json`] infers such a value as it does an
    /// undeclared one; the kind is for an XML element with no child, which is `[]` under it.
    Array,
    Object,
}

impl Kind {
    pub(crate) fn of(root: &Value, schema: &Value) -> Option<Self> {
        let admitted = Types::admitted(root, schema);
        if admitted.has(Types::STRING) {
            Some(if admitted.has(Types::NULL) {
                Self::NullableString
            } else {
                Self::String
            })
        } else if admitted == Types::INTEGER {
            Some(Self::Integer)
        } else if admitted == Types::ARRAY {
            Some(Self::Array)
        } else if admitted == Types::OBJECT {
            Some(Self::Object)
        } else {
            None
        }
    }
}

/// The bit every non-JSON-Schema name shares keeps a schema that admits one from reading as
/// admitting a single type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Types(u8);

impl Types {
    const NONE: Self = Self(0);
    const STRING: Self = Self(1);
    const NULL: Self = Self(1 << 1);
    const INTEGER: Self = Self(1 << 2);
    const ARRAY: Self = Self(1 << 3);
    const OBJECT: Self = Self(1 << 4);
    const NUMBER: Self = Self(1 << 5);
    const BOOLEAN: Self = Self(1 << 6);
    const OTHER: Self = Self(1 << 7);

    fn named(name: &str) -> Self {
        match name {
            "string" => Self::STRING,
            "null" => Self::NULL,
            "integer" => Self::INTEGER,
            "array" => Self::ARRAY,
            "object" => Self::OBJECT,
            "number" => Self::NUMBER,
            "boolean" => Self::BOOLEAN,
            _ => Self::OTHER,
        }
    }

    fn has(self, types: Self) -> bool {
        self.0 & types.0 != 0
    }

    fn join(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The types both sets admit. JSON Schema's `number` admits every integer, so where one set
    /// admits `number` and the other `integer`, both admit `integer`.
    fn meet(self, other: Self) -> Self {
        let both = Self(self.0 & other.0);
        let integers = (self.has(Self::NUMBER) && other.has(Self::INTEGER))
            || (self.has(Self::INTEGER) && other.has(Self::NUMBER));
        if integers {
            both.join(Self::INTEGER)
        } else {
            both
        }
    }

    fn admitted(root: &Value, schema: &Value) -> Self {
        Lookup {
            root,
            read: HashMap::new(),
        }
        .admitted(schema)
    }
}

/// Each node is read once, so a self-referring definition does not cost the power of the fan-out. A
/// node met again while still being read admits nothing at that point.
struct Lookup<'a> {
    root: &'a Value,
    /// What each node read admits, by address; `None` while the node is being read.
    read: HashMap<*const Value, Option<Types>>,
}

impl<'a> Lookup<'a> {
    /// Members are read in the order a recursive reading reads them, so a node met while it is
    /// still being read is the same node.
    fn admitted(&mut self, schema: &'a Value) -> Types {
        let mut node = match self.begin(schema) {
            Begun::Known(types) => return types,
            Begun::Reading(node) => node,
        };
        let mut askers = Vec::new();
        loop {
            if let Some(member) = node.member() {
                node.next += 1;
                match self.begin(member) {
                    Begun::Known(types) => node.take(types),
                    Begun::Reading(member) => askers.push(std::mem::replace(&mut node, member)),
                }
                continue;
            }
            let types = node.finished();
            self.read
                .insert(std::ptr::from_ref(node.schema), Some(types));
            let Some(asker) = askers.pop() else {
                return types;
            };
            node = asker;
            node.take(types);
        }
    }

    fn begin(&mut self, schema: &'a Value) -> Begun<'a> {
        let Some(schema) = resolve(self.root, schema) else {
            return Begun::Known(Types::NONE);
        };
        let node = std::ptr::from_ref(schema);
        match self.read.get(&node) {
            Some(Some(types)) => return Begun::Known(*types),
            Some(None) => return Begun::Known(Types::NONE),
            None => {}
        }
        let reading = Reading::of(schema);
        if reading.member().is_some() {
            self.read.insert(node, None);
            return Begun::Reading(reading);
        }
        let types = reading.finished();
        self.read.insert(node, Some(types));
        Begun::Known(types)
    }
}

enum Begun<'a> {
    Known(Types),
    Reading(Reading<'a>),
}

struct Reading<'a> {
    schema: &'a Value,
    types: Types,
    typed: bool,
    lists: [&'a [Value]; 3],
    wrapped: usize,
    next: usize,
    narrowed: bool,
    all: Option<Types>,
}

impl<'a> Reading<'a> {
    fn of(schema: &'a Value) -> Self {
        let (types, typed) = match schema.get("type") {
            Some(Value::String(name)) => (Types::named(name), true),
            Some(Value::Array(names)) => (
                names
                    .iter()
                    .filter_map(Value::as_str)
                    .map(Types::named)
                    .fold(Types::NONE, Types::join),
                true,
            ),
            _ => (Types::NONE, false),
        };
        let listed = |key: &str| {
            schema
                .get(key)
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default()
        };
        let [any, one, all] = [listed("anyOf"), listed("oneOf"), listed("allOf")];
        let narrowed = all.len() > 1;
        Self {
            schema,
            types,
            typed,
            lists: [any, one, all],
            wrapped: any.len() + one.len() + if narrowed { 0 } else { all.len() },
            next: 0,
            narrowed,
            all: None,
        }
    }

    fn member(&self) -> Option<&'a Value> {
        let mut at = self.next;
        for list in self.lists {
            match list.get(at) {
                Some(member) => return Some(member),
                None => at -= list.len(),
            }
        }
        None
    }

    fn take(&mut self, types: Types) {
        if self.next <= self.wrapped {
            self.types = self.types.join(types);
        } else if types != Types::NONE {
            self.all = Some(self.all.map_or(types, |all| all.meet(types)));
        }
    }

    fn finished(&self) -> Types {
        let schema = self.schema;
        let mut types = self.types;
        let constant = schema.get("const").map(std::slice::from_ref);
        if let Some(values) = schema
            .get("enum")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .or(constant)
            .filter(|_| !self.typed)
        {
            let strings_or_null = values
                .iter()
                .all(|value| value.is_string() || value.is_null());
            if strings_or_null && values.iter().any(Value::is_string) {
                types = types.join(Types::STRING);
                if values.iter().any(Value::is_null) {
                    types = types.join(Types::NULL);
                }
            }
        }
        // An `allOf` of several members narrows the rest to the types every member admits, since
        // every keyword holds of the same value; a member that admits no type narrows nothing.
        if self.narrowed {
            let own = Some(types).filter(|own| *own != Types::NONE);
            types = match (self.all, own) {
                (Some(all), Some(own)) => all.meet(own),
                (Some(all), None) => all,
                (None, Some(own)) => own,
                (None, None) => Types::NONE,
            };
        }
        if schema.get("nullable") == Some(&Value::Bool(true)) {
            types = types.join(Types::NULL);
        }
        types
    }
}

const HOPS: usize = 16;

/// A reference that leads nowhere, or past the hop limit, admits no type and has no members,
/// whatever else stands beside it.
fn resolve<'a>(root: &'a Value, schema: &'a Value) -> Option<&'a Value> {
    let mut schema = schema;
    for _ in 0..HOPS {
        let Some(pointer) = schema.get("$ref").and_then(Value::as_str) else {
            return Some(schema);
        };
        schema = root.pointer(pointer.strip_prefix('#')?)?;
    }
    schema.get("$ref").is_none().then_some(schema)
}

/// A root declared as a list declares no parameter by name.
pub(crate) fn parameter_below<'a>(root: &'a Value, segment: &str) -> Option<&'a Value> {
    let admitted = Types::admitted(root, root);
    if admitted.has(Types::ARRAY) {
        return None;
    }
    below_admitting(root, root, segment, admitted)
}

pub(crate) fn below<'a>(root: &'a Value, schema: &'a Value, segment: &str) -> Option<&'a Value> {
    below_admitting(root, schema, segment, Types::admitted(root, schema))
}

fn below_admitting<'a>(
    root: &'a Value,
    schema: &'a Value,
    segment: &str,
    admitted: Types,
) -> Option<&'a Value> {
    let (array, object) = (admitted.has(Types::ARRAY), admitted.has(Types::OBJECT));
    if array && object {
        // A schema that admits an array and an object alike says nothing about what is below:
        // the segment could be a list's `item` or a property, so the value is inferred.
        return None;
    }
    let mut shapes = Vec::new();
    with_members(root, schema, &mut shapes, &mut HashSet::new());
    if array {
        shapes
            .iter()
            .filter(|shape| may_be(shape, "array"))
            .find_map(|shape| shape.get("items"))
    } else {
        shapes
            .iter()
            .filter(|shape| may_be(shape, "object"))
            .find_map(|shape| shape.get("properties")?.get(segment))
    }
}

fn may_be(shape: &Value, name: &str) -> bool {
    match shape.get("type") {
        None => true,
        Some(Value::String(typed)) => typed == name,
        Some(Value::Array(typed)) => typed.iter().any(|typed| typed.as_str() == Some(name)),
        Some(_) => false,
    }
}

fn with_members<'a>(
    root: &'a Value,
    schema: &'a Value,
    into: &mut Vec<&'a Value>,
    seen: &mut HashSet<*const Value>,
) {
    let mut read = |schema: &'a Value| {
        let schema = resolve(root, schema)?;
        seen.insert(std::ptr::from_ref(schema)).then(|| {
            into.push(schema);
            schema
        })
    };
    let Some(schema) = read(schema) else {
        return;
    };
    let mut left = members(schema);
    let mut above = Vec::new();
    loop {
        let Some(member) = left.next() else {
            let Some(rest) = above.pop() else {
                return;
            };
            left = rest;
            continue;
        };
        let Some(member) = read(member) else {
            continue;
        };
        if members(member).next().is_some() {
            above.push(std::mem::replace(&mut left, members(member)));
        }
    }
}

/// The members a wrapper has: those of its `anyOf` and `oneOf`, and the one of an `allOf` with a
/// single member, which Pydantic v1 writes around a reference to carry a description beside it.
fn members(schema: &Value) -> impl Iterator<Item = &Value> {
    let listed = |key: &str| schema.get(key).and_then(Value::as_array);
    let any = listed("anyOf").into_iter().flatten();
    let one = listed("oneOf").into_iter().flatten();
    let all = listed("allOf")
        .filter(|members| members.len() == 1)
        .into_iter()
        .flatten();
    any.chain(one).chain(all)
}

pub(crate) fn kind_of(root: &Value, schema: &Value) -> Option<Kind> {
    Kind::of(root, schema)
}

/// The JSON for one parameter's `text`, read as `kind` when the tool declares one.
pub fn json(text: &str, kind: Option<Kind>) -> String {
    match kind {
        Some(Kind::String) => string(text),
        Some(Kind::NullableString) if NULL_WORDS.contains(&text) => "null".to_string(),
        Some(Kind::NullableString) => string(text),
        Some(Kind::Integer) => integer(text.trim())
            .filter(|integer| reads_back_as_an_argument(integer))
            .unwrap_or_else(|| inferred(text)),
        Some(Kind::Array | Kind::Object) | None => inferred(text),
    }
}

/// The digits are copied, not read as a number; whether `serde_json` can read that many is for the
/// caller to check.
fn integer(text: &str) -> Option<String> {
    let (minus, digits) = match text.strip_prefix('-') {
        Some(digits) => ("-", digits),
        None => ("", text.strip_prefix('+').unwrap_or(text)),
    };
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let significant = digits.trim_start_matches('0');
    Some(if significant.is_empty() {
        "0".to_string()
    } else {
        format!("{minus}{significant}")
    })
}

fn inferred(text: &str) -> String {
    let trimmed = text.trim();
    if reads_back_as_an_argument(trimmed) {
        return trimmed.to_string();
    }
    match python_literal(trimmed) {
        Some(json) if reads_back_as_an_argument(&json) => json,
        _ => string(text),
    }
}

pub(crate) fn python_literal(text: &str) -> Option<String> {
    literal(text, DoubleQuoted::Python)
}

pub(crate) fn literal_with_json_strings(text: &str) -> Option<String> {
    literal(text, DoubleQuoted::JsonBytes)
}

pub(crate) fn literal_with_json_slashes(text: &str) -> Option<String> {
    literal(text, DoubleQuoted::JsonSlash)
}

fn literal(text: &str, double_quoted: DoubleQuoted) -> Option<String> {
    let mut reader = Literal {
        bytes: text.as_bytes(),
        text,
        at: 0,
        out: String::with_capacity(text.len()),
        depth: 0,
        double_quoted,
    };
    reader.value()?;
    reader.skip_space();
    (reader.at == text.len()).then_some(reader.out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DoubleQuoted {
    Python,
    JsonSlash,
    JsonBytes,
}

struct Literal<'a> {
    bytes: &'a [u8],
    text: &'a str,
    at: usize,
    out: String,
    depth: usize,
    double_quoted: DoubleQuoted,
}

fn parse_hex_escape(hex: &str) -> Option<u32> {
    hex.bytes()
        .all(|b| b.is_ascii_hexdigit())
        .then(|| u32::from_str_radix(hex, 16).ok())
        .flatten()
}

/// The deepest nesting the reader follows: `serde_json`'s own limit, which the result has to pass
/// anyway. The text is the model's, so a run of ten thousand `[` must not run the stack out.
const DEEPEST: usize = 128;

impl Literal<'_> {
    fn skip_space(&mut self) {
        while self.bytes.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> bool {
        if self.bytes.get(self.at) == Some(&byte) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn word(&mut self, word: &str, json: &str) -> bool {
        if self.text[self.at..].starts_with(word)
            && !self
                .bytes
                .get(self.at + word.len())
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            self.at += word.len();
            self.out.push_str(json);
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Option<()> {
        self.skip_space();
        // JSON's atoms are accepted inside a literal too: a template that writes a nested value
        // with `tojson` inside a call it writes as Python puts `null` in a Python list.
        if self.word("None", "null")
            || self.word("True", "true")
            || self.word("False", "false")
            || self.word("null", "null")
            || self.word("true", "true")
            || self.word("false", "false")
        {
            return Some(());
        }
        match *self.bytes.get(self.at)? {
            b'\'' | b'"' => self.string(),
            b'[' | b'(' | b'{' => {
                if self.depth >= DEEPEST {
                    return None;
                }
                self.depth += 1;
                let read = match self.bytes[self.at] {
                    b'[' => self.sequence(b'[', b']'),
                    b'(' => self.sequence(b'(', b')'),
                    _ => self.dict(),
                };
                self.depth -= 1;
                read
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }

    fn string(&mut self) -> Option<()> {
        let quote = *self.bytes.get(self.at)?;
        if self.double_quoted == DoubleQuoted::JsonBytes && quote == b'"' {
            let mut strings =
                serde_json::Deserializer::from_str(&self.text[self.at..]).into_iter::<String>();
            if let Some(Ok(_)) = strings.next() {
                let end = self.at + strings.byte_offset();
                self.out.push_str(&self.text[self.at..end]);
                self.at = end;
                return Some(());
            }
        }
        self.at += 1;
        let mut value = String::new();
        loop {
            let rest = &self.text[self.at..];
            let mut chars = rest.char_indices();
            let (_, c) = chars.next()?;
            self.at += c.len_utf8();
            if c == char::from(quote) {
                break;
            }
            if c != '\\' {
                value.push(c);
                continue;
            }
            let (_, escaped) = chars.next()?;
            self.at += escaped.len_utf8();
            match escaped {
                'n' => value.push('\n'),
                't' => value.push('\t'),
                'r' => value.push('\r'),
                'a' => value.push('\u{7}'),
                'b' => value.push('\u{8}'),
                'f' => value.push('\u{c}'),
                'v' => value.push('\u{b}'),
                '0'..='7' => {
                    let mut code = escaped.to_digit(8)?;
                    for _ in 0..2 {
                        let Some(digit) = self
                            .bytes
                            .get(self.at)
                            .and_then(|b| char::from(*b).to_digit(8))
                        else {
                            break;
                        };
                        code = code * 8 + digit;
                        self.at += 1;
                    }
                    value.push(char::from_u32(code)?);
                }
                'x' | 'u' | 'U' => {
                    let digits = match escaped {
                        'x' => 2,
                        'u' => 4,
                        _ => 8,
                    };
                    let hex = self.text.get(self.at..self.at + digits)?;
                    let mut code = parse_hex_escape(hex)?;
                    self.at += digits;
                    // JSON's spelling of a character past the basic plane: two `\u` halves. A
                    // half without the other right behind it is refused below.
                    if escaped == 'u' && (0xd800..=0xdbff).contains(&code) {
                        let low = self
                            .text
                            .get(self.at..self.at + 6)
                            .and_then(|next| next.strip_prefix("\\u"))
                            .and_then(parse_hex_escape)
                            .filter(|low| (0xdc00..=0xdfff).contains(low))?;
                        self.at += 6;
                        code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                    }
                    value.push(char::from_u32(code)?);
                }
                '\\' | '\'' | '"' => value.push(escaped),
                '/' if self.double_quoted == DoubleQuoted::JsonSlash && quote == b'"' => {
                    value.push('/');
                }
                // A backslash and the line ending after it (`\n`, `\r\n` or a lone `\r`) are
                // dropped together: Python's line continuation.
                '\n' => {}
                '\r' => {
                    if self.bytes.get(self.at) == Some(&b'\n') {
                        self.at += 1;
                    }
                }
                // Python keeps the backslash on an escape it does not have: `'\d+'` is three
                // characters.
                other => {
                    value.push('\\');
                    value.push(other);
                }
            }
        }
        self.out.push_str(&string(&value));
        Some(())
    }

    fn number(&mut self) -> Option<()> {
        let start = self.at;
        if self.eat(b'-') {
            self.skip_space();
        }
        let digits = self.at;
        while self
            .bytes
            .get(self.at)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'.' || *b == b'_')
        {
            self.at += 1;
        }
        // An exponent's sign: `1e-05` is how repr writes 0.00001.
        if self.at > digits
            && matches!(self.bytes.get(self.at - 1), Some(b'e' | b'E'))
            && matches!(self.bytes.get(self.at), Some(b'+' | b'-'))
        {
            self.at += 1;
            while self.bytes.get(self.at).is_some_and(u8::is_ascii_digit) {
                self.at += 1;
            }
        }
        if self.at == digits {
            return None;
        }
        // Python allows `_` between digits; JSON does not, and `repr` writes no leading `+` or
        // zeros, so the digits are checked as JSON.
        let text: String = self.text[digits..self.at].replace('_', "");
        let json = if self.text[start..].starts_with('-') {
            format!("-{text}")
        } else {
            text
        };
        serde_json::from_str::<serde_json::Number>(&json).ok()?;
        self.out.push_str(&json);
        Some(())
    }

    /// A list or a tuple. A parenthesis around one item with no comma is grouping, as Python
    /// reads it: `(1)` is `1`, and only `(1,)` is a tuple.
    fn sequence(&mut self, open: u8, close: u8) -> Option<()> {
        self.eat(open).then_some(())?;
        let bracket = self.out.len();
        self.out.push('[');
        let mut items = 0;
        let mut comma = false;
        loop {
            self.skip_space();
            if self.eat(close) {
                break;
            }
            if items > 0 {
                self.out.push_str(", ");
            }
            items += 1;
            self.value()?;
            self.skip_space();
            if !self.eat(b',') {
                self.skip_space();
                self.eat(close).then_some(())?;
                break;
            }
            comma = true;
        }
        if open == b'(' && items == 1 && !comma {
            self.out.remove(bracket);
        } else {
            self.out.push(']');
        }
        Some(())
    }

    fn dict(&mut self) -> Option<()> {
        self.eat(b'{').then_some(())?;
        self.out.push('{');
        let mut first = true;
        loop {
            self.skip_space();
            if self.eat(b'}') {
                break;
            }
            if !first {
                self.out.push_str(", ");
            }
            first = false;
            // A key is written as a JSON string, as `json.dumps` writes a non-string key.
            let key_start = self.out.len();
            self.value()?;
            if !self.out[key_start..].starts_with('"') {
                let key = self.out.split_off(key_start);
                self.out.push_str(&string(&key));
            }
            self.skip_space();
            self.eat(b':').then_some(())?;
            self.out.push_str(": ");
            self.value()?;
            self.skip_space();
            if !self.eat(b',') {
                self.skip_space();
                self.eat(b'}').then_some(())?;
                break;
            }
        }
        self.out.push('}');
        Some(())
    }
}

/// The crate's JSON reader's bound counts the arguments object, so a value inside it gets one level
/// less.
const DEEPEST_IN_THE_OBJECT: usize = PartialJson::DEFAULT_MAX_DEPTH - 1;

/// The judge refuses nesting past the bound and a `\u` escape closed short (`"\u1"`), which
/// `serde_json` reads on; whitespace or a comma after the value passes it.
fn the_json_judge_takes(text: &str) -> bool {
    let mut judge = Prefix::default();
    judge.feed("[").is_none() && judge.feed(text).is_none()
}

pub(crate) fn reads_back_as_an_argument(text: &str) -> bool {
    serde_json::from_str::<Value>(text).is_ok()
        && (text.bytes().filter(|b| matches!(b, b'[' | b'{')).count() <= DEEPEST_IN_THE_OBJECT
            || the_json_judge_takes(text))
}

fn string(text: &str) -> String {
    Value::String(text.to_string()).to_string()
}

/// The result is always a strict prefix of a JSON value, so a client reading the arguments as they
/// arrive is never handed bytes no JSON value begins with.
pub(crate) fn cut(text: &str) -> String {
    if json_prefix(text) {
        return text.to_owned();
    }
    if let Some(json) = cut_literal(text) {
        return json;
    }
    let mut json = String::with_capacity(text.len() + 1);
    json.push('"');
    push_escaped(&mut json, text);
    json
}

fn cut_literal(text: &str) -> Option<String> {
    python_literal(text.trim()).filter(|json| reads_back_as_an_argument(json))
}

/// Bytes held behind such a text (a start of a tag the cut left short) belong in that string.
pub(crate) fn cut_opens_a_string(text: &str) -> bool {
    !json_prefix(text) && cut_literal(text).is_none()
}

pub(crate) fn json_prefix(text: &str) -> bool {
    let strict = match serde_json::from_str::<Value>(text) {
        Ok(_) => true,
        Err(error) => error.is_eof(),
    };
    strict && the_json_judge_takes(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::Engine,
        formats::olmo3,
        json::PartialJsonError,
        testing::{arguments, drive, weather_declared},
    };

    #[test]
    fn a_declared_string_is_its_text_exactly() {
        for (text, expected) in [
            ("Paris", r#""Paris""#),
            ("4", r#""4""#),
            ("true", r#""true""#),
            ("[60,30]", r#""[60,30]""#),
            (r#"{"a": 1}"#, r#""{\"a\": 1}""#),
            ("", r#""""#),
            (r#""exact phrase""#, r#""\"exact phrase\"""#),
            ("    indented\n", r#""    indented\n""#),
            (
                "Line one\nLine two with \"quotes\" and a backslash \\",
                r#""Line one\nLine two with \"quotes\" and a backslash \\""#,
            ),
            // No entity is decoded: Qwen's own API returns them as written.
            (
                "<a>Tom &amp; Jerry</a> &lt;x&gt; it&#39;s",
                r#""<a>Tom &amp; Jerry</a> &lt;x&gt; it&#39;s""#,
            ),
            ("चाय कैसे बनाएं?", r#""चाय कैसे बनाएं?""#),
            ("tab\there", r#""tab\there""#),
            ("bell\u{7}", r#""bell\u0007""#),
        ] {
            assert_eq!(json(text, Some(Kind::String)), expected, "{text:?}");
        }
    }

    #[test]
    fn a_nullable_string_is_null_for_null_or_none_and_otherwise_its_text() {
        for (text, expected) in [
            ("null", "null"),
            ("None", "null"),
            ("Paris", r#""Paris""#),
            ("12345", r#""12345""#),
            ("true", r#""true""#),
            ("", r#""""#),
            (" null", r#"" null""#),
            ("NULL", r#""NULL""#),
            ("none", r#""none""#),
            (r#""null""#, r#""\"null\"""#),
        ] {
            assert_eq!(json(text, Some(Kind::NullableString)), expected, "{text:?}");
        }
    }

    #[test]
    fn a_declared_integer_is_a_number_when_its_text_is_one() {
        for (text, expected) in [
            ("5", "5"),
            ("-3", "-3"),
            (" 150 ", "150"),
            ("+5", "5"),
            ("007", "7"),
            ("-007", "-7"),
            ("0", "0"),
            ("-0", "0"),
            ("000", "0"),
            ("+9223372036854775808", "9223372036854775808"),
            (
                "-00123456789012345678901234567890",
                "-123456789012345678901234567890",
            ),
            ("5.5", "5.5"),
            ("12345678901234567890", "12345678901234567890"),
            ("five", r#""five""#),
            ("", r#""""#),
            ("+", r#""+""#),
            ("-", r#""-""#),
            ("1_000", "1000"),
            ("٣", r#""٣""#),
        ] {
            assert_eq!(json(text, Some(Kind::Integer)), expected, "{text:?}");
        }
    }

    #[test]
    fn any_other_value_is_inferred() {
        for (text, expected) in [
            ("42", "42"),
            ("1.5", "1.5"),
            ("true", "true"),
            ("false", "false"),
            ("null", "null"),
            (r#"{"key": "value"}"#, r#"{"key": "value"}"#),
            ("[1, 2, 3]", "[1, 2, 3]"),
            (r#""quoted""#, r#""quoted""#),
            ("True", "true"),
            ("False", "false"),
            ("None", "null"),
            ("hello world", r#""hello world""#),
            ("yes", r#""yes""#),
            ("&lt;div&gt;", r#""&lt;div&gt;""#),
            ("it&#39;s", r#""it&#39;s""#),
            ("&#x3C;", r#""&#x3C;""#),
            (
                "<a>Tom &amp; Jerry</a> &lt;x&gt; it&#39;s",
                r#""<a>Tom &amp; Jerry</a> &lt;x&gt; it&#39;s""#,
            ),
            ("  spaces  ", r#""  spaces  ""#),
            (" 42 ", "42"),
            (" [60,30] ", "[60,30]"),
            ("", r#""""#),
            ("[1, 2", r#""[1, 2""#),
            ("{'a': 1}", r#"{"a": 1}"#),
            ("1 2", r#""1 2""#),
        ] {
            assert_eq!(json(text, None), expected, "{text:?}");
        }
    }

    #[test]
    fn json_keeps_the_bytes_the_model_wrote() {
        for text in [
            "0.5",
            "-1e-5",
            "1.50",
            "9007199254740993",
            r#"["a", "b"]"#,
            r#"{"a":1}"#,
            r#"{"nested": {"deep": [1, 2.5, true, null]}}"#,
        ] {
            assert_eq!(json(text, None), text, "{text:?}");
        }
    }

    #[test]
    fn a_declared_integer_with_more_digits_than_can_be_read_back_is_a_string() {
        let mut longest_kept = 0;
        let mut refused = false;
        for digits in [1, 19, 20, 21, 39, 100, 300, 308, 309, 310, 400, 5000] {
            let text = "9".repeat(digits);
            let written = json(&text, Some(Kind::Integer));
            assert!(
                read_back(&written).is_some(),
                "{digits} digits cost the call its arguments"
            );
            if written == text {
                assert!(
                    !refused,
                    "{digits} digits kept after a shorter count was refused"
                );
                longest_kept = digits;
            } else {
                refused = true;
                assert_eq!(written, format!("\"{text}\""), "{digits} digits");
            }
        }
        assert!((100..400).contains(&longest_kept), "{longest_kept}");
    }

    fn read_back(value: &str) -> Option<Value> {
        serde_json::from_str(&format!(r#"{{"p": {value}, "q": 1}}"#)).ok()
    }

    #[test]
    fn text_the_adapters_could_not_read_back_is_a_string() {
        let surrogate = r#"["\ud83d"]"#;
        assert_eq!(json(surrogate, None), r#""[\"\\ud83d\"]""#);
        assert!(read_back(&json(surrogate, None)).is_some());
        assert_eq!(json("1, 2", None), r#""1, 2""#);
        // It stays a string, and would stop being one if `arbitrary_precision` were on.
        assert_eq!(json("1e400", None), r#""1e400""#);
        assert!(read_back(&json("1e400", None)).is_some());
    }

    #[test]
    fn nesting_is_json_only_as_deep_as_the_arguments_object_can_hold_it() {
        let nested = |levels: usize| format!("{}{}", "[".repeat(levels), "]".repeat(levels));
        let mut deepest_kept = 0;
        for levels in 1..=40 {
            let text = nested(levels);
            let written = json(&text, None);
            assert!(
                read_back(&written).is_some(),
                "{levels} levels cost the call its arguments"
            );
            if written == text {
                assert_eq!(
                    deepest_kept,
                    levels - 1,
                    "{levels} kept after a shallower refusal"
                );
                deepest_kept = levels;
            } else {
                assert_eq!(written, format!("\"{text}\""), "{levels} levels");
            }
        }
        assert_eq!(deepest_kept, DEEPEST_IN_THE_OBJECT);
        let one_deeper = nested(deepest_kept + 1);
        assert!(serde_json::from_str::<Value>(&one_deeper).is_ok());
        let strict = PartialJson::new(PartialJson::DEFAULT_MAX_DEPTH, false);
        assert!(matches!(
            strict.parse(&format!("{{\"k\": {one_deeper}}}"), false),
            Err(PartialJsonError::TooDeep(_))
        ));
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as usize
        }
    }

    #[test]
    fn a_python_literal_is_the_json_it_stands_for_with_json_dumps_separators() {
        for (text, expected) in [
            (
                "{'size': 'large', 'milk_type': 'coconut'}",
                r#"{"size": "large", "milk_type": "coconut"}"#,
            ),
            ("['n1', 'n2']", r#"["n1", "n2"]"#),
            ("[]", "[]"),
            ("{}", "{}"),
            ("(1, 2)", "[1, 2]"),
            ("()", "[]"),
            ("(1)", "1"),
            ("('a')", "\"a\""),
            ("((1))", "1"),
            ("{'x': (1), 'y': (1,)}", "{\"x\": 1, \"y\": [1]}"),
            ("('solo',)", r#"["solo"]"#),
            (
                "{'a': None, 'b': True, 'c': False}",
                r#"{"a": null, "b": true, "c": false}"#,
            ),
            (
                "{'n': -3, 'x': 2.5, 'big': 1_000}",
                r#"{"n": -3, "x": 2.5, "big": 1000}"#,
            ),
            (
                "{'q': \"it's\", 'e': 'a\\'b\\n'}",
                r#"{"q": "it's", "e": "a'b\n"}"#,
            ),
            ("{'u': '\\u00e9\\x41'}", r#"{"u": "éA"}"#),
            (
                "[{'k': [1, {'d': 'e'}]}, 'tail',]",
                r#"[{"k": [1, {"d": "e"}]}, "tail"]"#,
            ),
            ("{1: 'one'}", r#"{"1": "one"}"#),
            ("None", "null"),
            ("{'x': 1e-05}", r#"{"x": 1e-05}"#),
            ("{'x': 1.5e-07, 'n': 'a'}", r#"{"x": 1.5e-07, "n": "a"}"#),
            ("[-2.5e-05, 1e+16, 2E3]", "[-2.5e-05, 1e+16, 2E3]"),
        ] {
            assert_eq!(json(text, None), expected, "{text:?}");
        }
    }

    #[test]
    fn nesting_past_the_json_readers_bound_is_a_string_and_never_runs_the_stack_out() {
        let past = DEEPEST_IN_THE_OBJECT + 1;
        for text in [
            "[".repeat(100_000),
            "{'a': ".repeat(50_000),
            "(".repeat(200) + &")".repeat(200),
            "[".repeat(past) + "None" + &"]".repeat(past),
        ] {
            assert_eq!(json(&text, None), string(&text), "{} bytes", text.len());
        }
        let at = DEEPEST_IN_THE_OBJECT;
        let nested = "[".repeat(at) + "None" + &"]".repeat(at);
        assert_eq!(
            json(&nested, None),
            "[".repeat(at) + "null" + &"]".repeat(at)
        );
    }

    #[test]
    fn a_cut_value_stands_as_written_only_where_the_crates_own_judge_takes_it() {
        for text in [
            "[".repeat(DEEPEST_IN_THE_OBJECT),
            "\"\\u12".to_string(),
            "[\"\\u1".to_string(),
        ] {
            assert_eq!(cut(&text), text);
        }
        for text in [
            "[".repeat(DEEPEST_IN_THE_OBJECT + 1),
            format!("{{\"nested\": {}", "[".repeat(DEEPEST_IN_THE_OBJECT)),
            "{\"\\u1\"=".to_string(),
            "{\"\\u1\"".to_string(),
            "{\"\\u1\":".to_string(),
            "[\"\\u1\"]".to_string(),
            "\"\\u12\"".to_string(),
        ] {
            let written = cut(&text);
            let mut judge = Prefix::default();
            assert!(
                written.starts_with('"') && judge.feed(&written).is_none() && !judge.whole(),
                "{text:?}: {written:?} is not the opening of a string"
            );
            let so_far = format!("{{\"k\": {written}");
            assert!(
                serde_json::from_str::<Value>(&so_far).is_err_and(|error| error.is_eof()),
                "{text:?}: {so_far:?}"
            );
            assert!(
                Prefix::default().feed(&so_far).is_none(),
                "{text:?}: {so_far:?}"
            );
        }
    }

    #[test]
    fn an_escape_python_does_not_have_keeps_its_backslash() {
        let written = json(
            concat!(
                r"{'pattern': '\d+', 'path': 'C:\path', 'cut': 'a\",
                "\n",
                r"b', 'crlf': 'a\",
                "\r\n",
                r"b', 'cr': 'a\",
                "\r",
                r"b'}"
            ),
            None,
        );
        let read: Value = serde_json::from_str(&written).expect("an object");
        assert_eq!(read["pattern"], "\\d+");
        assert_eq!(read["path"], "C:\\path");
        assert_eq!(read["cut"], "ab");
        assert_eq!(read["crlf"], "ab");
        assert_eq!(read["cr"], "ab");
    }

    #[test]
    fn pythons_other_escapes_are_read_though_repr_never_writes_them() {
        // The text holds backslashes, written here as escapes so that no tool turns them into
        // the control characters themselves.
        let text = concat!("{'e': '", "\\a\\b\\f\\v\\101\\7\\0z", "'}");
        let written = json(text, None);
        let read: Value = serde_json::from_str(&written).expect("an object");
        assert_eq!(read["e"], "\u{7}\u{8}\u{c}\u{b}A\u{7}\0z");
        assert_eq!(
            json(r"1e-", None),
            string("1e-"),
            "an exponent with no digits"
        );
        assert_eq!(json(r"1e", None), string("1e"));
    }

    #[test]
    fn signed_hex_escapes_are_rejected_and_stay_plain_strings() {
        for text in [
            r"'\x+A'",
            r"'\x+a'",
            r"'\u+041'",
            r"'\U+0000041'",
            r#""\x+A""#,
            r#""\u+041""#,
            r#""\U+0000041""#,
            r"'\ud83d\u+e00'",
        ] {
            assert_eq!(python_literal(text), None, "python_literal({text})");
            assert_eq!(
                literal_with_json_slashes(text),
                None,
                "literal_with_json_slashes({text})"
            );
            assert_eq!(
                literal_with_json_strings(text),
                None,
                "literal_with_json_strings({text})"
            );
            assert_eq!(json(text, None), string(text), "json({text})");
        }

        assert_eq!(
            python_literal(r"'\x41\u0042\U00000043'"),
            Some("\"ABC\"".to_string())
        );
    }

    #[test]
    fn a_surrogate_pair_written_as_two_escapes_is_the_one_character() {
        let pairs = [
            (r"'\ud83d\ude00'", "\"\u{1f600}\""),
            (
                r"{'emoji': '\ud83d\ude00', 'ok': True}",
                "{\"emoji\": \"\u{1f600}\", \"ok\": true}",
            ),
            (r#"["\uD83D\uDE00", 'a']"#, "[\"\u{1f600}\", \"a\"]"),
            (r"'\ud800\udc00'", "\"\u{10000}\""),
            (r"'\udbff\udfff'", "\"\u{10ffff}\""),
            (r#""\ud83d\ude00""#, r#""\ud83d\ude00""#),
        ];
        let halves = [
            r"'\ud83d'",
            r"'\ude00'",
            r"'\ud83d\u0041'",
            r"'\ud83d \ude00'",
            r"'\ude00\ud83d'",
            r"'\ud83d\U0000de00'",
        ];
        let calls = [
            r"get_weather(city='\ud83d\ude00')",
            r#"get_weather(city="\ud83d\ude00")"#,
        ];
        let through_a_table = calls.map(|call| {
            let output = format!("<function_calls>\n{call}\n</function_calls>");
            arguments(&drive(
                &mut Engine::new(olmo3(), weather_declared()),
                "<|im_start|>assistant\n",
                &[output.as_str()],
            ))
        });
        let decoded = "{\"city\": \"\u{1f600}\"}".to_string();
        assert_eq!(
            (
                pairs.map(|(text, _)| json(text, None)),
                halves.map(|text| json(text, None)),
                through_a_table,
            ),
            (
                pairs.map(|(_, expected)| expected.to_string()),
                halves.map(string),
                [decoded.clone(), decoded],
            ),
        );
    }

    #[test]
    fn text_that_is_not_a_literal_stays_a_string() {
        for text in [
            "it's",
            "don't do that",
            "{'a': 1",
            "['a' 'b']",
            "{'a' 1}",
            "Nones",
            "1 2",
            "[1,, 2]",
            "{'a': }",
            "'unterminated",
            "x = {'a': 1}",
            "{'a': 1} and more",
            "- 5 apples",
        ] {
            assert_eq!(json(text, None), string(text), "{text:?}");
        }
        assert_eq!(json("[1,2]", None), "[1,2]");
        assert_eq!(json("9007199254740993", None), "9007199254740993");
    }

    #[test]
    fn whatever_the_text_and_the_kind_the_result_reads_back_as_one_json_value() {
        const SURROGATE: &str = r#""\ud800""#;
        const PIECES: [&str; 26] = [
            "", " ", "\n", "0", "-", "+", "1.5", "e9", "true", "True", "None", "null", "\"", "\\",
            "{", "}", "[", "]", ":", ",", "a", "é", "\u{1}", "<", "&amp;", SURROGATE,
        ];
        const KINDS: [Option<Kind>; 4] = [
            None,
            Some(Kind::String),
            Some(Kind::NullableString),
            Some(Kind::Integer),
        ];
        let digits = "9".repeat(400);
        let pieces = [PIECES.as_slice(), &[digits.as_str()]].concat();
        let mut random = Lcg(7);
        let mut json_but_for_a_surrogate = 0;
        for _ in 0..40_000 {
            let text: String = (0..random.next() % 8)
                .map(|_| pieces[random.next() % pieces.len()])
                .collect();
            let trimmed = text.trim();
            json_but_for_a_surrogate +=
                usize::from(trimmed == SURROGATE || trimmed == format!("[{SURROGATE}]"));
            for kind in KINDS {
                let written = json(&text, kind);
                let parsed: Result<Value, _> = serde_json::from_str(&written);
                assert!(parsed.is_ok(), "{kind:?} {text:?} gave {written:?}");
                if kind == Some(Kind::String)
                    || (kind == Some(Kind::NullableString) && text != "null" && text != "None")
                {
                    assert_eq!(parsed.ok(), Some(Value::String(text.clone())), "{text:?}");
                }
            }
        }
        assert!(
            json_but_for_a_surrogate > 0,
            "the generator never wrote text that only a surrogate escape keeps from being JSON"
        );
    }
}
