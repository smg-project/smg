//! Pythonic calls: the events of the calls a model writes as Python, `name(key=value, ...)`.

pub(crate) mod dicts;

use crate::{
    event::{CallEnd, DropReason, Event, Events, MalformedReason, Text},
    ids::CallIds,
    tagged::{
        assembler::push_escaped,
        end_cut_call,
        value::{
            cut as cut_json, json, literal_with_json_slashes, python_literal,
            reads_back_as_an_argument, Kind,
        },
    },
    Declared,
};

/// How a template frames the calls of one turn, which the grammar derived from the table writes
/// and the assembler, which reads either, does not need: Olmo 3 writes them one per line between
/// its markers, LFM2.5 and Llama 4 as a Python list, `[` and `]` around calls joined by `, `.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Framing {
    OnePerLine,
    List,
}

/// How a template writes a value: LFM2.5 as Python, Olmo 3 through `tojson`, Llama 4 between
/// double quotes whatever its type. The grammar writes the dialect's spelling; the assembler reads
/// every spelling, and a value in Llama 4's quotes by the type the request's tool declares for the
/// parameter ([`Declared`]), since those quotes carry no type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Values {
    Python,
    Json,
    /// Llama 4 writes every value as `"%s"` with no escapes: the next `"` ends it, unless a `"`
    /// follows a backslash and the value's end does not follow, which is the model's escaped quote.
    Quoted,
    QuotedStrings {
        quote: char,
    },
}

impl Values {
    fn verbatim_quote(self) -> Option<char> {
        match self {
            Self::Quoted => Some('"'),
            Self::QuotedStrings { quote } => Some(quote),
            Self::Python | Self::Json => None,
        }
    }
}

/// How a template spells its pythonic calls: how it frames them and how it writes a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dialect {
    pub framing: Framing,
    pub values: Values,
}

impl Dialect {
    /// Olmo 3: one call per line, each value as `tojson` writes it.
    pub const OLMO3: Self = Self {
        framing: Framing::OnePerLine,
        values: Values::Json,
    };
    /// LFM2.5: a Python list of calls with Python values.
    pub const LFM2_5: Self = Self {
        framing: Framing::List,
        values: Values::Python,
    };
    /// Llama 4: a Python list of calls, every value between double quotes.
    pub const LLAMA4: Self = Self {
        framing: Framing::List,
        values: Values::Quoted,
    };
    /// LFM2.5-VL: a Python list of calls with Python values, every string between double quotes
    /// with no escapes.
    pub const LFM2_5_QUOTED: Self = Self {
        framing: Framing::List,
        values: Values::QuotedStrings { quote: '"' },
    };
    /// LFM2.5 base and small: a Python list of calls with Python values, every string between
    /// single quotes with no escapes.
    pub const LFM2_5_SINGLE_QUOTED: Self = Self {
        framing: Framing::List,
        values: Values::QuotedStrings { quote: '\'' },
    };
}

/// A backstop for a declared name followed by a stray quote; a hold whose first name no tool
/// declares is given back at its `(` already.
const HOLD_CAP_BYTES: usize = 256 * 1024;

/// The events of the pythonic calls in one region, each call with its own index from `first` and
/// its id from the engine's [`CallIds`].
#[derive(Clone, Debug)]
pub struct Assembler {
    next_index: u32,
    ids: CallIds,
    index: u32,
    name: String,
    /// Bytes no event has accounted for yet, in order; the next event takes them as its source.
    carried: String,
    stage: Stage,
    written: u32,
    values: Values,
    bare: bool,
    begun: bool,
    prose_after: bool,
    in_prose: bool,
}

#[derive(Clone, Debug)]
enum Stage {
    /// Under the bare list: the turn's content. `carried` holds the content not yet given back:
    /// whitespace alone until the turn has begun, which may still be a list's wrapping.
    Prose,
    /// Under the bare list: a `[` arrived; `carried` holds it with the whitespace and name after
    /// it, until a `(` says it opens a list of calls or any other character gives it back as
    /// content.
    Opening { named: bool, spaced: bool },
    /// Under the bare list, after content: a list opened, and `carried` holds it until its `]`
    /// closes it, when it reads as the calls it holds if it is well formed and as content if not.
    Holding(ListExtent),
    /// Before a call's name: the list's brackets, separators and whitespace pass as wrapping.
    Between,
    /// Inside a name: `carried` holds it so far; `spaced` once whitespace followed it, after which
    /// only `(` can continue the call.
    Name { spaced: bool },
    /// After `(` or an argument's `,`: a key or `)` comes next.
    Arguments,
    /// Inside a key: the key is `carried[start..]`, less whitespace before the `=`; `spaced` once
    /// whitespace followed it.
    Key { start: usize, spaced: bool },
    Value {
        key: String,
        start: usize,
        scan: Extent,
        kind: Option<Kind>,
    },
    /// Under the bare list: after the list's `]`.
    After,
}

#[derive(Clone, Copy, Debug)]
struct Extent {
    depth: u32,
    quote: Option<char>,
    escaped: bool,
    verbatim: Option<char>,
    escapes: bool,
    /// A quote right after a backslash ends the value if `,` or `)` follows (whitespace aside);
    /// otherwise it is the model's own escaped quote and the string goes on.
    tentative: bool,
    own_quote: bool,
}

impl Extent {
    fn new(values: Values) -> Self {
        Self {
            depth: 0,
            quote: None,
            escaped: false,
            verbatim: values.verbatim_quote(),
            escapes: true,
            tentative: false,
            own_quote: false,
        }
    }

    fn ends_at(&mut self, c: char) -> bool {
        if let Some(quote) = self.quote {
            if self.tentative {
                if c.is_whitespace() {
                    return false;
                }
                self.tentative = false;
                if c == ',' || c == ')' {
                    self.quote = None;
                    return true;
                }
                self.own_quote = true;
                self.escaped = c == '\\';
                if c == quote {
                    self.quote = None;
                }
            } else if self.escaped {
                self.escaped = false;
                if !self.escapes {
                    if c == quote {
                        self.tentative = true;
                    } else if c == '\\' {
                        self.escaped = true;
                    }
                }
            } else if c == '\\' {
                self.escaped = true;
            } else if c == quote {
                self.quote = None;
            }
            return false;
        }
        match c {
            '\'' | '"' => {
                self.quote = Some(c);
                self.escapes = !(self.verbatim == Some(c) && self.depth == 0);
            }
            '(' | '[' | '{' => self.depth += 1,
            ')' | ']' | '}' if self.depth > 0 => self.depth -= 1,
            ',' | ')' if self.depth == 0 => return true,
            _ => {}
        }
        false
    }
}

#[derive(Clone, Copy, Debug)]
struct ListExtent {
    depth: u32,
    quote: Option<char>,
    escaped: bool,
    verbatim: Option<char>,
    escapes: bool,
    tentative: bool,
}

impl ListExtent {
    fn opened(values: Values) -> Self {
        Self {
            depth: 1,
            quote: None,
            escaped: false,
            verbatim: values.verbatim_quote(),
            escapes: true,
            tentative: false,
        }
    }

    fn read(&mut self, c: char) -> ListEnd {
        if let Some(quote) = self.quote {
            if self.tentative {
                if c.is_whitespace() {
                    return ListEnd::Open;
                }
                self.tentative = false;
                if c == ',' || c == ')' {
                    self.quote = None;
                    return self.read(c);
                }
                self.escaped = c == '\\';
                if c == quote {
                    self.quote = None;
                }
            } else if self.escaped {
                self.escaped = false;
                if !self.escapes {
                    if c == quote {
                        self.tentative = true;
                    } else if c == '\\' {
                        self.escaped = true;
                    }
                }
            } else if c == '\\' {
                self.escaped = true;
            } else if c == quote {
                self.quote = None;
            }
            return ListEnd::Open;
        }
        match c {
            '\'' | '"' => {
                self.quote = Some(c);
                self.escapes = !(self.verbatim == Some(c) && self.depth == 2);
            }
            '(' | '[' | '{' => self.depth += 1,
            ')' | ']' | '}' => {
                self.depth -= 1;
                if self.depth == 0 {
                    return if c == ']' {
                        ListEnd::Closed
                    } else {
                        ListEnd::Mismatched
                    };
                }
            }
            _ => {}
        }
        ListEnd::Open
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ListEnd {
    Open,
    Closed,
    Mismatched,
}

fn starts_a_name(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn continues_a_name(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '.' || c == '-'
}

impl Assembler {
    /// An assembler for the calls of one region the table's markers frame, the first taking index
    /// `first`, their ids counting from `ids`.
    pub fn new(first: u32, ids: CallIds, dialect: Dialect) -> Self {
        Self {
            next_index: first,
            ids,
            index: first,
            name: String::new(),
            carried: String::new(),
            stage: Stage::Between,
            written: 0,
            values: dialect.values,
            bare: false,
            begun: false,
            prose_after: false,
            in_prose: false,
        }
    }

    /// A `[name(` after content is held until its `]` and read as calls only if well formed with
    /// declared tools, since code holds `[name(` of its own (`[f(a+h) - f(a)]/h`).
    pub fn bare(first: u32, ids: CallIds, dialect: Dialect) -> Self {
        Self {
            stage: Stage::Prose,
            bare: true,
            ..Self::new(first, ids, dialect)
        }
    }

    /// Append the next bytes of the region and push the events they complete.
    pub fn feed(&mut self, bytes: &str, declared: &Declared, out: &mut Events) {
        for c in bytes.chars() {
            self.take(c, declared, out);
        }
        match self.stage {
            Stage::Prose if self.begun => self.release_content(out),
            Stage::After if self.prose_after && !self.carried.ends_with(char::is_whitespace) => {
                self.release_after(out);
            }
            _ => {}
        }
    }

    /// The closing marker is not passed: it belongs to the region, and the engine drops it.
    pub fn close(mut self, out: &mut Events) {
        match std::mem::replace(&mut self.stage, Stage::Between) {
            Stage::Prose | Stage::Opening { .. } | Stage::Holding(_) => self.release_content(out),
            Stage::After => self.release_after(out),
            Stage::Between => self.drop_carried(out),
            Stage::Name { .. } => {
                let why = self.reason_of_a_name(false);
                self.report(why, out);
            }
            Stage::Arguments | Stage::Key { .. } | Stage::Value { .. } => {
                end_cut_call(self.index, std::mem::take(&mut self.carried), "", out);
            }
        }
    }

    /// The stream ended inside the region, cut or at the model's own stop: nothing is closed for
    /// the model, so arguments cut short never look complete to a client.
    pub fn finish(mut self, out: &mut Events) {
        match std::mem::replace(&mut self.stage, Stage::Between) {
            Stage::Prose | Stage::Opening { .. } | Stage::Holding(_) => self.release_content(out),
            Stage::After => self.release_after(out),
            Stage::Value {
                key,
                start,
                scan,
                kind,
            } => {
                self.cut_value(&key, start, scan, kind, out);
                end_cut_call(self.index, String::new(), "", out);
            }
            Stage::Arguments | Stage::Key { .. } => {
                self.drop_carried(out);
                end_cut_call(self.index, String::new(), "", out);
            }
            Stage::Between | Stage::Name { .. } => {
                if !self.carried.is_empty() {
                    out.push(Event::Malformed {
                        text: Text::uncounted(std::mem::take(&mut self.carried)),
                        why: MalformedReason::UnterminatedRegion,
                    });
                }
            }
        }
    }

    fn take(&mut self, c: char, declared: &Declared, out: &mut Events) {
        match &mut self.stage {
            Stage::Prose => {
                if c == '[' {
                    if self.begun {
                        self.release_content(out);
                    }
                    self.carried.push('[');
                    self.stage = Stage::Opening {
                        named: false,
                        spaced: false,
                    };
                } else {
                    self.begun |= !c.is_whitespace();
                    self.carried.push(c);
                }
            }
            Stage::Opening { named, spaced } => {
                let (named, spaced) = (*named, *spaced);
                let opens = match c {
                    c if c.is_whitespace() => {
                        self.stage = Stage::Opening {
                            named,
                            spaced: named,
                        };
                        self.carried.push(c);
                        return;
                    }
                    '(' => named,
                    c if !named && starts_a_name(c) => {
                        self.stage = Stage::Opening {
                            named: true,
                            spaced: false,
                        };
                        self.carried.push(c);
                        return;
                    }
                    c if named && !spaced && continues_a_name(c) => {
                        self.carried.push(c);
                        return;
                    }
                    _ => false,
                };
                if opens && self.begun {
                    let name = self.carried[1..].trim();
                    self.stage = if declared.declares(name) {
                        Stage::Holding(ListExtent::opened(self.values))
                    } else {
                        Stage::Prose
                    };
                } else if opens {
                    self.stage = Stage::Between;
                    let held = std::mem::take(&mut self.carried);
                    for held in held.chars() {
                        self.take(held, declared, out);
                    }
                } else {
                    self.begun = true;
                    self.stage = Stage::Prose;
                }
                self.take(c, declared, out);
            }
            Stage::Holding(extent) => {
                self.carried.push(c);
                match extent.read(c) {
                    ListEnd::Open if self.carried.len() > HOLD_CAP_BYTES => {
                        self.stage = Stage::Prose;
                    }
                    ListEnd::Open => {}
                    ListEnd::Closed => self.read_held_list(declared, out),
                    ListEnd::Mismatched => self.stage = Stage::Prose,
                }
            }
            Stage::Between => match c {
                ']' if self.bare => {
                    self.carried.push(c);
                    self.drop_carried(out);
                    self.stage = Stage::After;
                }
                c if c.is_whitespace() || c == '[' || c == ']' || c == ',' => self.carried.push(c),
                c if starts_a_name(c) => {
                    self.drop_carried(out);
                    self.carried.push(c);
                    self.stage = Stage::Name { spaced: false };
                }
                c => {
                    self.drop_carried(out);
                    out.push(Event::Malformed {
                        text: Text::uncounted(c.to_string()),
                        why: MalformedReason::TextBetweenCalls,
                    });
                }
            },
            Stage::Name { spaced } => match c {
                c if !*spaced && continues_a_name(c) => {
                    self.carried.push(c);
                }
                c if c.is_whitespace() => {
                    *spaced = true;
                    self.carried.push(c);
                }
                '(' => {
                    let source = std::mem::take(&mut self.carried);
                    let name = source.trim_end().to_string();
                    self.in_prose = false;
                    self.index = self.next_index;
                    self.next_index += 1;
                    self.written = 0;
                    self.name.clone_from(&name);
                    out.push(Event::ToolCallStart {
                        index: self.index,
                        id: self.ids.id(self.index),
                        name,
                        source: Text::uncounted(format!("{source}(")),
                    });
                    self.stage = Stage::Arguments;
                }
                c => {
                    let word_follows = *spaced && starts_a_name(c) && !self.carried.contains('\n');
                    let why = self.reason_of_a_name(word_follows);
                    self.report(why, out);
                    self.stage = Stage::Between;
                    self.take(c, declared, out);
                }
            },
            Stage::Arguments => match c {
                c if c.is_whitespace() => self.carried.push(c),
                ')' => {
                    let source = Text::uncounted(std::mem::take(&mut self.carried));
                    self.end_call(source, out);
                    self.stage = Stage::Between;
                }
                c if starts_a_name(c) => {
                    let start = self.carried.len();
                    self.carried.push(c);
                    self.stage = Stage::Key {
                        start,
                        spaced: false,
                    };
                }
                c => {
                    self.drop_carried(out);
                    out.push(Event::Malformed {
                        text: Text::uncounted(c.to_string()),
                        why: MalformedReason::TextWhereAnArgumentShouldBegin,
                    });
                }
            },
            Stage::Key { start, spaced } => match c {
                c if !*spaced && starts_a_name(c) => self.carried.push(c),
                c if c.is_whitespace() => {
                    *spaced = true;
                    self.carried.push(c);
                }
                '=' => {
                    let key = self.carried[*start..].trim_end().to_string();
                    let kind = match self.values {
                        Values::Quoted => declared.kind(&self.name, &key),
                        Values::QuotedStrings { .. } => Some(Kind::String),
                        Values::Python | Values::Json => None,
                    };
                    self.carried.push('=');
                    let start = self.carried.len();
                    self.stage = Stage::Value {
                        key,
                        start,
                        scan: Extent::new(self.values),
                        kind,
                    };
                }
                c => {
                    self.report(MalformedReason::KeyWithoutAValue, out);
                    self.stage = Stage::Arguments;
                    self.take(c, declared, out);
                }
            },
            Stage::Value {
                key,
                start,
                scan,
                kind,
            } => {
                if scan.ends_at(c) {
                    let (key, start, scan, kind) = (key.clone(), *start, *scan, *kind);
                    self.write_value(&key, start, scan, kind, out);
                    if c == ')' {
                        self.end_call(Text::uncounted(String::new()), out);
                        self.stage = Stage::Between;
                    } else {
                        self.carried.push(',');
                        self.stage = Stage::Arguments;
                    }
                } else {
                    self.carried.push(c);
                }
            }
            Stage::After => {
                if !c.is_whitespace() {
                    self.prose_after = true;
                } else if self.prose_after && !self.carried.ends_with(char::is_whitespace) {
                    self.release_after(out);
                }
                self.carried.push(c);
            }
        }
    }

    fn read_held_list(&mut self, declared: &Declared, out: &mut Events) {
        let held = std::mem::take(&mut self.carried);
        let mut list = Assembler::new(
            self.next_index,
            self.ids,
            Dialect {
                framing: Framing::List,
                values: self.values,
            },
        );
        let mut events = Events::new();
        list.feed(&held, declared, &mut events);
        let next_index = list.next_index;
        list.close(&mut events);
        let events = events.drain();
        let names: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        let well_formed = !names.is_empty()
            && names.iter().all(|name| declared.declares(name))
            && !events
                .iter()
                .any(|event| matches!(event, Event::Malformed { .. }));
        if well_formed {
            for event in events {
                out.push(event);
            }
            self.next_index = next_index;
            self.stage = Stage::After;
        } else {
            out.push(Event::Content(Text::uncounted(held)));
            self.stage = Stage::Prose;
        }
    }

    fn write_value(
        &mut self,
        key: &str,
        start: usize,
        scan: Extent,
        kind: Option<Kind>,
        out: &mut Events,
    ) {
        let text = self.carried[start..].trim().to_string();
        if text.is_empty() {
            return self.skip_member_without_a_value(out);
        }
        let value = match self.values {
            Values::Quoted => quoted_value(&text, kind, scan.own_quote),
            Values::QuotedStrings { .. } => self
                .whole_value(&text, kind, scan.own_quote)
                .unwrap_or_else(|| json(&text, None)),
            Values::Python | Values::Json => literal(self.values, &text)
                .filter(|json| reads_back_as_an_argument(json))
                .unwrap_or_else(|| json(&text, None)),
        };
        self.push_member(key, &value, out);
    }

    fn push_member(&mut self, key: &str, value: &str, out: &mut Events) {
        let mut fragment = String::with_capacity(key.len() + value.len() + 8);
        fragment.push_str(if self.written == 0 { "{" } else { ", " });
        fragment.push_str(&serde_json::Value::String(key.to_string()).to_string());
        fragment.push_str(": ");
        fragment.push_str(value);
        self.written += 1;
        out.push(Event::ToolCallArguments {
            index: self.index,
            json: fragment.into(),
            source: Text::uncounted(std::mem::take(&mut self.carried)),
        });
    }

    /// Nothing is made up (no closing quote, bracket or brace): every fragment keeps the arguments
    /// a strict prefix of a JSON value.
    fn cut_value(
        &mut self,
        key: &str,
        start: usize,
        scan: Extent,
        kind: Option<Kind>,
        out: &mut Events,
    ) {
        let raw = self.carried[start..].trim_start();
        let template_quoted = self
            .values
            .verbatim_quote()
            .is_some_and(|quote| raw.starts_with(quote));
        // A value that went on behind the quote that closed it is read again as an open string with
        // this scan: in the quote `raw` begins with, at depth 0, so one of the two `Some` arms
        // below takes it and it is never read a third time.
        let open = Extent {
            quote: self.values.verbatim_quote(),
            escapes: false,
            own_quote: scan.own_quote,
            ..Extent::new(self.values)
        };
        let value = match scan.quote {
            _ if raw.is_empty() => String::new(),
            // A model's escaped quote under a kind that is no string: the value may still read
            // as a list, an object or its decoded text, so nothing of it is written yet.
            Some(_)
                if scan.own_quote && !matches!(kind, Some(Kind::String | Kind::NullableString)) =>
            {
                String::new()
            }
            Some(quote) if scan.depth == 0 && raw.starts_with(quote) => {
                open_string(&raw[quote.len_utf8()..], quote, scan, self.values)
            }
            None if scan.depth == 0 => {
                let text = raw.trim_end();
                match self.whole_value(text, kind, scan.own_quote) {
                    Some(whole) => whole,
                    None if template_quoted => return self.cut_value(key, start, open, kind, out),
                    None => cut_word(text),
                }
            }
            _ if template_quoted => return self.cut_value(key, start, open, kind, out),
            _ => cut_json(raw),
        };
        self.push_member(key, &value, out);
    }

    fn whole_value(&self, text: &str, kind: Option<Kind>, own_quote: bool) -> Option<String> {
        if let Some(quote) = self.values.verbatim_quote() {
            if let Some(inner) = between_quotes(text, quote) {
                return Some(typed(inner, quote, kind, own_quote));
            }
        }
        literal(self.values, text).filter(|json| reads_back_as_an_argument(json))
    }

    /// The call's own `)` is the one end that closes its object; a region's marker or the stream's
    /// end never does.
    fn end_call<'d>(&mut self, source: Text<'d>, out: &mut Events<'d>) {
        out.push(Event::ToolCallArguments {
            index: self.index,
            json: if self.written == 0 { "{}" } else { "}" }.into(),
            source,
        });
        out.push(Event::ToolCallEnd {
            index: self.index,
            source: Text::uncounted(")"),
            ended: CallEnd::Closed,
        });
    }

    #[cold]
    #[inline(never)]
    fn skip_member_without_a_value(&mut self, out: &mut Events) {
        self.report(MalformedReason::KeyWithoutAValue, out);
    }

    fn reason_of_a_name(&mut self, word_follows: bool) -> MalformedReason {
        if std::mem::replace(&mut self.in_prose, word_follows) || word_follows {
            MalformedReason::TextBetweenCalls
        } else {
            MalformedReason::NameWithoutACall
        }
    }

    fn report(&mut self, why: MalformedReason, out: &mut Events) {
        if self.carried.is_empty() {
            return;
        }
        out.push(Event::Malformed {
            text: Text::uncounted(std::mem::take(&mut self.carried)),
            why,
        });
    }

    fn drop_carried(&mut self, out: &mut Events) {
        crate::event::drop_carried(std::mem::take(&mut self.carried), out);
    }

    fn release_content(&mut self, out: &mut Events) {
        if self.carried.is_empty() {
            return;
        }
        out.push(Event::Content(Text::uncounted(std::mem::take(
            &mut self.carried,
        ))));
    }

    fn release_after(&mut self, out: &mut Events) {
        if self.carried.is_empty() {
            return;
        }
        let text = Text::uncounted(std::mem::take(&mut self.carried));
        out.push(if self.prose_after {
            Event::Malformed {
                text,
                why: MalformedReason::TextAfterTheList,
            }
        } else {
            Event::Dropped {
                text,
                why: DropReason::Wrapper,
            }
        });
    }
}

fn quoted_value(text: &str, kind: Option<Kind>, own_quote: bool) -> String {
    if let Some(inner) = between_quotes(text, '"') {
        return typed(inner, '"', kind, own_quote);
    }
    python_literal(text)
        .filter(|json| reads_back_as_an_argument(json))
        .unwrap_or_else(|| json(text, kind))
}

fn typed(inner: &str, quote: char, kind: Option<Kind>, own_quote: bool) -> String {
    if own_quote && matches!(kind, Some(Kind::String | Kind::NullableString)) {
        return json(&without_the_models_escapes(inner, quote, true), kind);
    }
    let read = json(inner, kind);
    if own_quote && read == json(inner, Some(Kind::String)) {
        let plain = without_the_models_escapes(inner, quote, true);
        let decoded = json(&plain, kind);
        return if decoded.starts_with('"') {
            json(&plain, Some(Kind::String))
        } else {
            decoded
        };
    }
    read
}

fn without_the_models_escapes(inner: &str, quote: char, closed: bool) -> String {
    let mut scan = Extent::new(Values::QuotedStrings { quote });
    scan.ends_at(quote);
    let mut plain = String::with_capacity(inner.len());
    let mut escape = 0;
    for c in inner.chars().chain(closed.then_some(quote)) {
        let in_doubt = scan.tentative;
        scan.ends_at(c);
        if in_doubt && !scan.tentative {
            plain.remove(escape);
        } else if scan.tentative && !in_doubt {
            escape = plain.len() - 1;
        }
        plain.push(c);
    }
    if closed {
        plain.pop();
    }
    plain
}

fn between_quotes(text: &str, quote: char) -> Option<&str> {
    text.strip_prefix(quote)?.strip_suffix(quote)
}

/// The start of a Python word is the start of its JSON word (`Tr` is `tr`, `Non` is `nul`); the
/// words are the same length.
fn cut_word(text: &str) -> String {
    for (word, json) in [("True", "true"), ("False", "false"), ("None", "null")] {
        if !text.is_empty() && word.starts_with(text) {
            return json[..text.len()].to_owned();
        }
    }
    cut_json(text)
}

fn open_string(inner: &str, quote: char, scan: Extent, values: Values) -> String {
    if scan.escapes {
        let escape = last_escape_start(inner).filter(|&at| unfinished_escape(inner, at));
        let before_the_pair = escape.and_then(|at| {
            let start = preceding_high_surrogate(&inner[..at])?;
            let rest = &inner[at..];
            let low = u32::from_str_radix(
                format!("{rest}{}", "\\udc00".get(rest.len()..)?).strip_prefix("\\u")?,
                16,
            )
            .ok()?;
            (0xdc00..=0xdfff).contains(&low).then_some(start)
        });
        let decoded = [Some(inner.len()), escape, before_the_pair]
            .into_iter()
            .flatten()
            .find_map(|end| literal(values, &format!("{quote}{}{quote}", &inner[..end])));
        if let Some(mut json) = decoded.filter(|json| json.starts_with('"') && json.len() > 1) {
            json.pop();
            return json;
        }
    }
    let mut json = String::with_capacity(inner.len() + 1);
    json.push('"');
    if scan.escapes {
        push_escaped(&mut json, inner);
        return json;
    }
    let plain;
    let mut known = inner;
    if scan.own_quote {
        plain = without_the_models_escapes(inner, quote, false);
        known = &plain;
    }
    if scan.tentative {
        known = known
            .rfind(quote)
            .and_then(|at| known[..at].strip_suffix('\\'))
            .unwrap_or(known);
    } else if scan.escaped {
        known = &known[..known.len() - 1];
    }
    push_escaped(&mut json, known);
    json
}

/// Under [`Values::Json`] the template wrote each value with `tojson`, so in a double-quoted string
/// `\/` is the slash; under the other dialects every string is Python's.
fn literal(values: Values, text: &str) -> Option<String> {
    if values == Values::Json {
        literal_with_json_slashes(text)
    } else {
        python_literal(text)
    }
}

fn last_escape_start(text: &str) -> Option<usize> {
    let mut start = None;
    let mut bytes = text.bytes().enumerate();
    while let Some((at, byte)) = bytes.next() {
        if byte == b'\\' {
            start = Some(at);
            bytes.next();
        }
    }
    start
}

fn preceding_high_surrogate(prefix: &str) -> Option<usize> {
    let start = prefix.len().checked_sub(6)?;
    let hex = prefix.get(start..)?.strip_prefix("\\u")?;
    let high = u32::from_str_radix(hex, 16).ok()?;
    ((0xd800..=0xdbff).contains(&high) && last_escape_start(prefix) == Some(start)).then_some(start)
}

fn unfinished_escape(inner: &str, at: usize) -> bool {
    let rest = &inner[at..];
    if rest == "\\" {
        return true;
    }
    let (need, hex) = if let Some(hex) = rest.strip_prefix("\\x") {
        (2, hex)
    } else if let Some(hex) = rest.strip_prefix("\\u") {
        (4, hex)
    } else if let Some(hex) = rest.strip_prefix("\\U") {
        (8, hex)
    } else {
        return false;
    };
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    if hex.len() < need {
        if hex.is_empty() {
            return true;
        }
        let Ok(value) = u32::from_str_radix(hex, 16) else {
            return false;
        };
        let lo = value << (4 * (need - hex.len()));
        return match need {
            // A `\U` past U+10FFFF or inside the surrogate hole never decodes.
            8 => char::from_u32(lo).is_some(),
            4 if (0xdc00..=0xdfff).contains(&lo) => {
                preceding_high_surrogate(&inner[..at]).is_some()
            }
            _ => true,
        };
    }
    need == 4
        && hex.len() == 4
        && u32::from_str_radix(hex, 16).is_ok_and(|code| (0xd800..=0xdbff).contains(&code))
}

impl crate::engine::CallAssembler for Assembler {
    fn feed(&mut self, text: &str, declared: &Declared, out: &mut Events) -> usize {
        self.feed(text, declared, out);
        text.len()
    }

    /// The region's marker belongs to the region, not to its last call.
    fn close(self: Box<Self>, _terminal: &str, out: &mut Events) -> bool {
        (*self).close(out);
        false
    }

    fn finish(self: Box<Self>, out: &mut Events) {
        (*self).finish(out);
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use super::*;
    use crate::{
        json::PartialJson,
        testing::{arguments, bytes, content, indexed_calls as calls, malformed_texts, tool},
    };

    fn ids() -> CallIds {
        CallIds::from_nonce("0123456789abcdef00000000").expect("24 hex")
    }

    fn run(pieces: &[&str]) -> Vec<Event<'static>> {
        run_with(Dialect::OLMO3, &Declared::default(), pieces)
    }

    fn run_with(dialect: Dialect, declared: &Declared, pieces: &[&str]) -> Vec<Event<'static>> {
        let mut assembler = Assembler::new(0, ids(), dialect);
        let mut out = Events::new();
        for piece in pieces {
            assembler.feed(piece, declared, &mut out);
        }
        assembler.close(&mut out);
        out.drain()
    }

    #[derive(Clone, Copy, Debug)]
    enum Ending {
        Close,
        Stream,
    }

    impl Ending {
        fn run(self, pieces: &[&str]) -> Vec<Event<'static>> {
            let mut assembler = Assembler::new(0, ids(), Dialect::OLMO3);
            let mut out = Events::new();
            for piece in pieces {
                assembler.feed(piece, &Declared::default(), &mut out);
            }
            match self {
                Ending::Close => assembler.close(&mut out),
                Ending::Stream => assembler.finish(&mut out),
            }
            out.drain()
        }
    }

    fn dropped<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_value_nested_past_the_json_readers_bound_is_a_string_whole_and_cut() {
        let past = PartialJson::DEFAULT_MAX_DEPTH;
        let deep = format!("{}1{}", "[".repeat(past), "]".repeat(past));
        let within = format!("{}1{}", "[".repeat(past - 1), "]".repeat(past - 1));
        assert_eq!(
            arguments(&run(&[&format!("f(a={deep})")])),
            format!("{{\"a\": \"{deep}\"}}")
        );
        assert_eq!(
            arguments(&run(&[&format!("f(a={within})")])),
            format!("{{\"a\": {within}}}")
        );
        let open = "[".repeat(past);
        assert_eq!(
            arguments(&Ending::Stream.run(&[&format!("f(a={open}")])),
            format!("{{\"a\": \"{open}")
        );
        // A cut right after a `\u` short of its digits has no JSON prefix the crate's judge takes
        // (a strict reader reads four bytes past the end), so it is a string holding its text.
        let short = "[\"\\u1\"]";
        assert_eq!(
            arguments(&Ending::Stream.run(&[&format!("f(a={short}")])),
            "{\"a\": \"[\\\"\\\\u1\\\"]"
        );
    }

    #[test]
    fn a_hold_after_content_whose_name_no_tool_declares_is_content_at_once() {
        let text = "The product rule gives [f(x)g'(x) + ";
        let mut assembler = Assembler::bare(0, ids(), Dialect::LLAMA4);
        let mut out = Events::new();
        assembler.feed(text, &tools(), &mut out);
        let while_open = out.drain();
        assert_eq!(
            content(&while_open),
            text,
            "given back before the region ends"
        );
        assembler.finish(&mut out);
        let mut events = while_open;
        events.extend(out.drain());
        assert_eq!(bytes(&events), text);
        assert!(calls(&events).is_empty());
        assert_eq!(malformed(&events), "");
    }

    #[test]
    fn a_hold_after_content_is_given_back_once_it_passes_the_cap() {
        let text = format!(
            "Checking.[get_weather(city='Paris{}",
            "z".repeat(HOLD_CAP_BYTES)
        );
        let mut assembler = Assembler::bare(0, ids(), Dialect::LLAMA4);
        let mut out = Events::new();
        assembler.feed(&text, &tools(), &mut out);
        let while_open = out.drain();
        assert!(
            content(&while_open).len() > HOLD_CAP_BYTES,
            "given back before the region ends: {} bytes of content",
            content(&while_open).len()
        );
        assembler.finish(&mut out);
        let mut events = while_open;
        events.extend(out.drain());
        assert_eq!(bytes(&events), text);
        assert_eq!(content(&events), text);
        assert!(calls(&events).is_empty());
        assert_eq!(malformed(&events), "");
    }

    #[test]
    fn a_quoted_value_ending_in_a_backslash_closes_at_its_quote() {
        let output = "[get_weather(city=\"dir C:\\\", unit=\"N/A\")]";
        let expected = vec![(
            0,
            "get_weather".to_string(),
            "{\"city\": \"dir C:\\\\\", \"unit\": \"N/A\"}".to_string(),
        )];
        assert_eq!(calls(&run_bare(&tools(), &[output])), expected);
        for at in 1..output.len() {
            let events = run_bare(&tools(), &[&output[..at], &output[at..]]);
            assert_eq!(calls(&events), expected, "cut at {at}");
            assert_eq!(malformed(&events), "", "cut at {at}");
        }
        let held = format!("Let me check.{output}");
        let events = run_bare(&tools(), &[&held]);
        assert_eq!(content(&events), "Let me check.");
        assert_eq!(calls(&events), expected);
        let bare = "[get_weather(tags=[\"a\\\"b\", \"c\"], unit=\"N/A\")]";
        let expected = vec![(
            0,
            "get_weather".to_string(),
            "{\"tags\": [\"a\\\"b\", \"c\"], \"unit\": \"N/A\"}".to_string(),
        )];
        assert_eq!(calls(&run_bare(&tools(), &[bare])), expected);
        let held = format!("Let me check.{bare}");
        let events = run_bare(&tools(), &[&held]);
        assert_eq!(content(&events), "Let me check.");
        assert_eq!(calls(&events), expected);
        let events = run_bare(&tools(), &["[get_weather(city='it\\'s', unit=\"N/A\")]"]);
        assert_eq!(
            calls(&events),
            [(
                0,
                "get_weather".to_string(),
                "{\"city\": \"it's\", \"unit\": \"N/A\"}".to_string()
            )]
        );
        let events = run_with(
            Dialect::LFM2_5,
            &tools(),
            &["[get_weather(city=\"a\\\"b\", unit=\"N/A\")]"],
        );
        assert_eq!(
            calls(&events),
            [(
                0,
                "get_weather".to_string(),
                "{\"city\": \"a\\\"b\", \"unit\": \"N/A\"}".to_string()
            )]
        );
    }

    #[test]
    fn a_single_quoted_value_reads_the_models_own_escaped_quote_as_the_quote_alone() {
        let declared = Declared::of(&[tool(
            "f",
            value!({"type": "object", "properties": {"note": {"type": "string"}}}),
        )]);
        let shapes: &[(&str, &str)] = &[
            (
                r"[f(note='dir C:\', unit='N/A')]",
                r#"{"note": "dir C:\\", "unit": "N/A"}"#,
            ),
            (
                r"[f(note='it\'s', unit='N/A')]",
                r#"{"note": "it's", "unit": "N/A"}"#,
            ),
            (
                r#"[f(note='say \'hi\' to \"them\"', unit='N/A')]"#,
                r#"{"note": "say 'hi' to \\\"them\\\"", "unit": "N/A"}"#,
            ),
        ];
        let read = |pieces: &[&str]| run_with(Dialect::LFM2_5_SINGLE_QUOTED, &declared, pieces);
        for (output, arguments) in shapes {
            let expected: Vec<(u32, String, String)> =
                vec![(0, "f".to_string(), arguments.to_string())];
            let whole = read(&[output]);
            assert_eq!(calls(&whole), expected, "{output}");
            assert_eq!(malformed(&whole), "", "{output}");
            for at in 1..output.len() {
                let events = read(&[&output[..at], &output[at..]]);
                assert_eq!(calls(&events), expected, "{output} cut at {at}");
            }
        }
    }

    #[test]
    fn a_quoted_values_backslashes_are_its_characters_wherever_they_stand() {
        let declared = Declared::of(&[tool(
            "cmd_controller_execute",
            value!({"type": "object", "properties": {
                "command": {"type": "string"},
                "unit": {"type": "string"},
                "tags": {"type": "array"},
            }}),
        )]);
        let shapes: &[(&str, &str)] = &[
            (
                "[cmd_controller_execute(command=\"dir C:\\\", unit=\"N/A\")]",
                "{\"command\": \"dir C:\\\\\", \"unit\": \"N/A\"}",
            ),
            (
                "[cmd_controller_execute(command=\"dir C:\\\")]",
                "{\"command\": \"dir C:\\\\\"}",
            ),
            (
                "[cmd_controller_execute(command=\"dir C:\\\\\", unit=\"N/A\")]",
                "{\"command\": \"dir C:\\\\\\\\\", \"unit\": \"N/A\"}",
            ),
            (
                "[cmd_controller_execute(command=\"dir C:\\\\\\\")]",
                "{\"command\": \"dir C:\\\\\\\\\\\\\"}",
            ),
            (
                "[cmd_controller_execute(command=\"C:\\x\", unit=\"N/A\")]",
                "{\"command\": \"C:\\\\x\", \"unit\": \"N/A\"}",
            ),
            (
                "[cmd_controller_execute(command=\"a\\, b\\'c\", unit=\"N/A\")]",
                "{\"command\": \"a\\\\, b\\\\'c\", \"unit\": \"N/A\"}",
            ),
            (
                "[cmd_controller_execute(command=\"dir C:\\\"), cmd_controller_execute(unit=\"N/A\")]",
                "",
            ),
            (
                "[cmd_controller_execute(command=\"dir C:\\\" , unit=\"N/A\" )]",
                "{\"command\": \"dir C:\\\\\", \"unit\": \"N/A\"}",
            ),
            (
                "[cmd_controller_execute(command=\"5\\\" screen\", unit=\"N/A\")]",
                "{\"command\": \"5\\\" screen\", \"unit\": \"N/A\"}",
            ),
            (
                "[cmd_controller_execute(command=\"say \\\"hi\\\" now\", unit=\"N/A\")]",
                "{\"command\": \"say \\\"hi\\\" now\", \"unit\": \"N/A\"}",
            ),
            (
                "[cmd_controller_execute(command=\"say \\\"hi\\\"\", unit=\"N/A\")]",
                "{\"command\": \"say \\\"hi\\\"\", \"unit\": \"N/A\"}",
            ),
            (
                "[cmd_controller_execute(command=\"a\\\"b\", unit=\"N/A\")]",
                "{\"command\": \"a\\\"b\", \"unit\": \"N/A\"}",
            ),
            (
                "[cmd_controller_execute(command=\"a\\\\\"b\", unit=\"N/A\")]",
                "{\"command\": \"a\\\\\\\"b\", \"unit\": \"N/A\"}",
            ),
            (
                r#"[cmd_controller_execute(command="x\"y" \"z", unit="N/A")]"#,
                r#"{"command": "x\"y\" \\\"z", "unit": "N/A"}"#,
            ),
            (
                r#"[cmd_controller_execute(tags="['a\\"b', 'c']", unit="N/A")]"#,
                r#"{"tags": ["a\\\"b", "c"], "unit": "N/A"}"#,
            ),
            (
                r#"[cmd_controller_execute(tags="[\"a\"]", unit="N/A")]"#,
                r#"{"tags": ["a"], "unit": "N/A"}"#,
            ),
            (
                r#"[cmd_controller_execute(q="\"x\"", unit="N/A")]"#,
                r#"{"q": "\"x\"", "unit": "N/A"}"#,
            ),
        ];
        for (output, arguments) in shapes {
            let expected: Vec<(u32, String, String)> = if arguments.is_empty() {
                vec![
                    (
                        0,
                        "cmd_controller_execute".to_string(),
                        "{\"command\": \"dir C:\\\\\"}".to_string(),
                    ),
                    (
                        1,
                        "cmd_controller_execute".to_string(),
                        "{\"unit\": \"N/A\"}".to_string(),
                    ),
                ]
            } else {
                vec![(
                    0,
                    "cmd_controller_execute".to_string(),
                    arguments.to_string(),
                )]
            };
            let whole = run_bare(&declared, &[output]);
            assert_eq!(calls(&whole), expected, "{output}");
            assert_eq!(malformed(&whole), "", "{output}");
            assert_eq!(bytes(&whole), *output, "{output}");
            for at in 1..output.len() {
                let events = run_bare(&declared, &[&output[..at], &output[at..]]);
                assert_eq!(calls(&events), expected, "{output} cut at {at}");
                assert_eq!(malformed(&events), "", "{output} cut at {at}");
                assert_eq!(bytes(&events), *output, "{output} cut at {at}");
            }
            let held = format!("Listing the directory.{output}");
            let whole = run_bare(&declared, &[&held]);
            assert_eq!(content(&whole), "Listing the directory.", "{held}");
            assert_eq!(calls(&whole), expected, "{held}");
            assert_eq!(bytes(&whole), held, "{held}");
            for at in 1..held.len() {
                let events = run_bare(&declared, &[&held[..at], &held[at..]]);
                assert_eq!(
                    content(&events),
                    "Listing the directory.",
                    "{held} cut at {at}"
                );
                assert_eq!(calls(&events), expected, "{held} cut at {at}");
                assert_eq!(bytes(&events), held, "{held} cut at {at}");
            }
        }
        let output = "[cmd_controller_execute(command=\"say \\\"hi\\\", ok\", unit=\"N/A\")]";
        let events = run_bare(&declared, &[output]);
        let read = calls(&events);
        assert_eq!(read.len(), 1);
        assert!(
            read[0].2.starts_with("{\"command\": \"say \\\"hi\\\\\""),
            "{}",
            read[0].2
        );
        assert_ne!(malformed(&events), "");
        assert_eq!(bytes(&events), output);
        let held = format!("Listing the directory.{output}");
        let events = run_bare(&declared, &[&held]);
        assert_eq!(content(&events), held);
        assert!(calls(&events).is_empty());
        for (cut, arguments) in [
            (r#"command="5\"#, r#"{"command": "5"#),
            (r#"command="5\" "#, r#"{"command": "5"#),
            (r#"command="5\" s"#, r#"{"command": "5\" s"#),
            (r#"command="a\"\"#, r#"{"command": "a\""#),
            (r#"tags="['a\\"b', 'c']"#, r#"{"tags": "#),
            (r#"command="say "hi"#, r#"{"command": "say \"hi"#),
            (r#"command="x\"y" \"#, r#"{"command": "x\"y\" \\"#),
            (r#"command="x\"y" 'q' z"#, r#"{"command": "x\"y\" 'q' z"#),
            (r#"command="x\"y" [1"#, r#"{"command": "x\"y\" [1"#),
            (r#"command="x\"y" {a"#, r#"{"command": "x\"y\" {a"#),
            (r#"command="x\"y" (a"#, r#"{"command": "x\"y\" (a"#),
            (r#"command="x\"y" 'q"#, r#"{"command": "x\"y\" 'q"#),
            (r#"command="x\"y" ['q"#, r#"{"command": "x\"y\" ['q"#),
            (r#"tags="['a\"b']" x"#, r#"{"tags": "#),
            (r#"tags="['a\"b']" [x"#, r#"{"tags": "#),
            (r#"q="x\"y" z"#, r#"{"q": "#),
            (r#"tags="['a']" x"#, r#"{"tags": "['a']\" x"#),
            (r#"command="x" ["q"#, r#"{"command": "x\" [\"q"#),
            (r#"command="say "hi "#, r#"{"command": "say \"hi "#),
        ] {
            let output = format!("[cmd_controller_execute({cut}");
            let read = calls(&run_bare(&declared, &[&output]));
            assert_eq!(read[0].2, arguments, "{cut}");
        }
    }

    fn run_bare(declared: &Declared, pieces: &[&str]) -> Vec<Event<'static>> {
        let mut assembler = Assembler::bare(0, ids(), Dialect::LLAMA4);
        let mut out = Events::new();
        for piece in pieces {
            assembler.feed(piece, declared, &mut out);
        }
        assembler.finish(&mut out);
        out.drain()
    }

    fn malformed(events: &[Event]) -> String {
        malformed_texts(events).concat()
    }

    fn shown_after_the_start(events: &[Event]) -> String {
        events
            .iter()
            .skip_while(|event| !matches!(event, Event::ToolCallStart { .. }))
            .filter_map(|event| match event {
                Event::Content(text) | Event::Malformed { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    fn cut_with(dialect: Dialect, declared: &Declared, pieces: &[&str]) -> Vec<Event<'static>> {
        let mut assembler = Assembler::new(0, ids(), dialect);
        let mut out = Events::new();
        for piece in pieces {
            assembler.feed(piece, declared, &mut out);
        }
        assembler.finish(&mut out);
        out.drain()
    }

    fn tools() -> Declared {
        Declared::of(&[
            tool(
                "get_weather",
                value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "zip": {"type": "string"},
                    "days": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "detailed": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "prefs": {"type": "object"},
                    "note": {"type": ["string", "null"]},
                }}),
            ),
            tool(
                "get_stock_price",
                value!({"type": "object", "properties": {}}),
            ),
            tool(
                "save_note",
                value!({"type": "object", "properties": {
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                }}),
            ),
        ])
    }

    const OLMO: &str = concat!(
        "get_weather(city=\"Paris\", days=3, ",
        "prefs={\"size\": \"large\", \"deep\": [1, 2.5, true, null]})\n",
        "get_stock_price()"
    );
    const OLMO_ARGUMENTS: &str = concat!(
        r#"{"city": "Paris", "days": 3, "#,
        r#""prefs": {"size": "large", "deep": [1, 2.5, true, null]}}"#
    );
    const LFM: &str = "[get_weather(city='Paris', days=3, note='it\\'s fine'), get_stock_price()]";

    #[test]
    fn olmos_bare_calls_give_two_calls_with_their_values_and_every_byte() {
        let events = run(&[OLMO]);
        assert_eq!(bytes(&events), OLMO);
        assert_eq!(
            calls(&events),
            [
                (0, "get_weather".to_string(), OLMO_ARGUMENTS.to_string()),
                (1, "get_stock_price".to_string(), "{}".to_string()),
            ]
        );
        assert_eq!(
            events[0],
            Event::ToolCallStart {
                index: 0,
                id: ids().id(0),
                name: "get_weather".into(),
                source: Text::uncounted("get_weather("),
            }
        );
    }

    #[test]
    fn lfms_list_gives_the_same_calls_with_the_brackets_and_commas_dropped() {
        let events = run_with(Dialect::LFM2_5, &Declared::default(), &[LFM]);
        assert_eq!(bytes(&events), LFM);
        assert_eq!(
            calls(&events),
            [
                (
                    0,
                    "get_weather".to_string(),
                    r#"{"city": "Paris", "days": 3, "note": "it's fine"}"#.to_string()
                ),
                (1, "get_stock_price".to_string(), "{}".to_string()),
            ]
        );
        assert_eq!(dropped(&events), ["[", ", ", "]"]);
    }

    #[test]
    fn every_chunking_says_the_same_and_accounts_for_every_byte() {
        for text in [OLMO, LFM] {
            let whole = calls(&run(&[text]));
            for cut in 1..text.len() {
                if !text.is_char_boundary(cut) {
                    continue;
                }
                let events = run(&[&text[..cut], &text[cut..]]);
                assert_eq!(bytes(&events), text, "cut at {cut}");
                assert_eq!(calls(&events), whole, "cut at {cut}");
            }
        }
    }

    #[test]
    fn a_call_either_ending_cuts_inside_a_value_closes_nothing_and_says_so() {
        let events = Ending::Close.run(&["get_weather(city=\"Par"]);
        assert_eq!(bytes(&events), "get_weather(city=\"Par");
        assert!(
            matches!(
                &events[..],
                [
                    Event::ToolCallStart { index: 0, .. },
                    Event::Malformed { why: MalformedReason::UnterminatedRegion, .. },
                    Event::ToolCallEnd { index: 0, source, .. },
                ] if source.text.is_empty()
            ),
            "{events:?}"
        );
        assert_eq!(said(&events), ["city=\"Par"]);
        let events = Ending::Stream.run(&["get_weather(city=\"Par"]);
        assert_eq!(bytes(&events), "get_weather(city=\"Par");
        assert!(
            matches!(
                &events[..],
                [
                    Event::ToolCallStart { index: 0, .. },
                    Event::ToolCallArguments { json, source, .. },
                    Event::Malformed { text, why: MalformedReason::UnterminatedRegion },
                    Event::ToolCallEnd { index: 0, source: end, .. },
                ] if json == r#"{"city": "Par"#
                    && source.text == "city=\"Par"
                    && text.text.is_empty()
                    && end.text.is_empty()
            ),
            "{events:?}"
        );
        assert_eq!(said(&events), [""]);
    }

    #[test]
    fn a_member_the_stream_end_cuts_leaves_as_the_calls_own_fragment_and_nothing_as_content() {
        let cases: [(Dialect, &str, &str, &[&str]); 68] = [
            (
                Dialect::OLMO3,
                "get_weather(city=\"Par",
                r#"{"city": "Par"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=\"Pa\\\"r",
                r#"{"city": "Pa\"r"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=\"Pa\\",
                r#"{"city": "Pa"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=\"caf\\u00e9 au lait\\u00",
                r#"{"city": "café au lait"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=\"Paris\", days=1",
                r#"{"city": "Paris", "days": 1"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=\"Paris\", options={\"a\": \"b",
                r#"{"city": "Paris", "options": {"a": "b"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(detailed=tr",
                r#"{"detailed": tr"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=hel",
                r#"{"city": "hel"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(detailed=true",
                r#"{"detailed": true"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=\"Paris\"",
                r#"{"city": "Paris""#,
                &[],
            ),
            (Dialect::OLMO3, "get_weather(city=", r#"{"city": "#, &[]),
            (Dialect::OLMO3, "get_weather(city= ", r#"{"city": "#, &[]),
            (
                Dialect::OLMO3,
                "get_weather(city=\"Paris\", da",
                r#"{"city": "Paris""#,
                &[", da"],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=\"Paris\", ",
                r#"{"city": "Paris""#,
                &[", "],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=\"Paris\",",
                r#"{"city": "Paris""#,
                &[","],
            ),
            (Dialect::OLMO3, "get_weather(ci", "", &["ci"]),
            (Dialect::OLMO3, "get_weather(", "", &[]),
            (
                Dialect::LFM2_5,
                "[get_weather(city='Par",
                r#"{"city": "Par"#,
                &[],
            ),
            (
                Dialect::LFM2_5,
                "[get_weather(city='it\\'s fi",
                r#"{"city": "it's fi"#,
                &[],
            ),
            (
                Dialect::LFM2_5,
                "[get_weather(city='Pa\"r",
                r#"{"city": "Pa\"r"#,
                &[],
            ),
            (
                Dialect::LFM2_5,
                "[get_weather(detailed=True",
                r#"{"detailed": true"#,
                &[],
            ),
            (
                Dialect::LFM2_5,
                "[get_weather(detailed=Tr",
                r#"{"detailed": tr"#,
                &[],
            ),
            (
                Dialect::LFM2_5,
                "[get_weather(city=None",
                r#"{"city": null"#,
                &[],
            ),
            (
                Dialect::LFM2_5,
                "[get_weather(city=Non",
                r#"{"city": nul"#,
                &[],
            ),
            (
                Dialect::LFM2_5,
                "[get_weather(city='Paris', options={'a': 'b",
                r#"{"city": "Paris", "options": "{'a': 'b"#,
                &[],
            ),
            (
                Dialect::LFM2_5,
                "[get_weather(city=\"a\" b",
                r#"{"city": "\"a\" b"#,
                &[],
            ),
            (
                Dialect::LLAMA4,
                "[get_weather(city=\"Par",
                r#"{"city": "Par"#,
                &[],
            ),
            (
                Dialect::LLAMA4,
                "[get_weather(city=\"Paris\", days=\"3",
                r#"{"city": "Paris", "days": "3"#,
                &[],
            ),
            (
                Dialect::LLAMA4,
                "[get_weather(city=\"Paris\", days=\"3\"",
                r#"{"city": "Paris", "days": 3"#,
                &[],
            ),
            (
                Dialect::LLAMA4,
                "[get_weather(city=\"Paris\", options=\"{'a': 'b",
                r#"{"city": "Paris", "options": "{'a': 'b"#,
                &[],
            ),
            (Dialect::LLAMA4, "[get_weather(city=", r#"{"city": "#, &[]),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='it\\'s",
                r#"{"city": "it's"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\xZZtail",
                r#"{"city": "abc\\xZZtail"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\x4",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\xZ",
                r#"{"city": "abc\\xZ"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0001F6",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0010F",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U1",
                r#"{"city": "abc\\U1"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0011",
                r#"{"city": "abc\\U0011"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uDC00",
                r#"{"city": "abc\\uDC00"#,
                &[],
            ),
            (
                Dialect::OLMO3,
                "get_weather(city=\"abc\\xZZtail",
                r#"{"city": "abc\\xZZtail"#,
                &[],
            ),
            (
                Dialect::LFM2_5,
                "[get_weather(city='abc\\xZZtail",
                r#"{"city": "abc\\xZZtail"#,
                &[],
            ),
            (
                Dialect::LLAMA4,
                "[get_weather(city='it\\'s",
                r#"{"city": "it's"#,
                &[],
            ),
            (
                Dialect::LFM2_5_SINGLE_QUOTED,
                "[get_weather(city=\"it\\\"s",
                r#"{"city": "it\"s"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0010FFF",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0000D",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0000D7",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0000D8",
                r#"{"city": "abc\\U0000D8"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0000D80",
                r#"{"city": "abc\\U0000D80"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0000DF",
                r#"{"city": "abc\\U0000DF"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0000E0",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\U0000D800",
                r#"{"city": "abc\\U0000D800"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uD800",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uDBFF",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uDB",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uDC",
                r#"{"city": "abc\\uDC"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uDC0",
                r#"{"city": "abc\\uDC0"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uDFF",
                r#"{"city": "abc\\uDFF"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uE0",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uD83D\\uDC",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uD800\\uDC0",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uDBFF\\uDFF",
                r#"{"city": "abc"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\\\uD83D\\uDC",
                r#"{"city": "abc\\\\uD83D\\uDC"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uD83D\\uD8",
                r#"{"city": "abc\\uD83D\\uD8"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uD7FF\\uDC",
                r#"{"city": "abc\\uD7FF\\uDC"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\uDC00\\uDC",
                r#"{"city": "abc\\uDC00\\uDC"#,
                &[],
            ),
            (
                Dialect::LFM2_5_QUOTED,
                "[get_weather(city='abc\\u+4",
                r#"{"city": "abc\\u+4"#,
                &[],
            ),
        ];
        for (dialect, call, expected, wrapping) in cases {
            let characters = by_the_character(call);
            let characters: Vec<&str> = characters.iter().map(String::as_str).collect();
            for (how, pieces) in [("whole", vec![call]), ("by character", characters)] {
                let events = cut_with(dialect, &tools(), &pieces);
                let place = format!("{dialect:?} {call:?} {how}");
                assert_eq!(bytes(&events), call, "{place}");
                let calls = calls(&events);
                assert_eq!(calls.len(), 1, "{place}: {events:?}");
                assert_eq!(calls[0].2, expected, "{place}: {events:?}");
                let strict_prefix = match serde_json::from_str::<serde_json::Value>(&calls[0].2) {
                    Ok(_) => true,
                    Err(error) => error.is_eof(),
                };
                assert!(
                    strict_prefix,
                    "{place}: no JSON value begins with {:?}",
                    calls[0].2
                );
                assert!(
                    shown_after_the_start(&events).is_empty(),
                    "{place}: nothing of the call is content: {events:?}"
                );
                assert_eq!(malformed_texts(&events), [""], "{place}: {events:?}");
                assert!(
                    matches!(
                        &events[events.len() - 2..],
                        [
                            Event::Malformed { why: MalformedReason::UnterminatedRegion, .. },
                            Event::ToolCallEnd { source, .. }
                        ] if source.text.is_empty()
                    ),
                    "{place}: {events:?}"
                );
                let dropped_after_the_start: Vec<&str> = events
                    .iter()
                    .skip_while(|event| !matches!(event, Event::ToolCallStart { .. }))
                    .filter_map(|event| match event {
                        Event::Dropped { text, .. } => Some(&*text.text),
                        _ => None,
                    })
                    .collect();
                assert_eq!(dropped_after_the_start, wrapping, "{place}: {events:?}");
            }
        }
        let events = run_bare(
            &tools(),
            &["[get_weather(city=\"Paris\"), get_weather(city=\"Lon"],
        );
        assert_eq!(
            calls(&events),
            [
                (
                    0,
                    "get_weather".to_string(),
                    r#"{"city": "Paris"}"#.to_string()
                ),
                (1, "get_weather".to_string(), r#"{"city": "Lon"#.to_string()),
            ]
        );
        assert!(shown_after_the_start(&events).is_empty(), "{events:?}");
        assert_eq!(malformed_texts(&events), [""]);
    }

    #[test]
    fn prose_where_a_call_should_begin_is_malformed_and_the_calls_around_it_still_come() {
        let text = "I will call:\nget_weather(city=\"Paris\")";
        let events = run(&[text]);
        assert_eq!(bytes(&events), text);
        assert_eq!(calls(&events).len(), 1);
        assert!(events
            .iter()
            .any(|event| matches!(event, Event::Malformed { .. })));
    }

    #[test]
    fn pythons_whitespace_around_the_parenthesis_and_the_equals_sign_is_allowed() {
        let output = "get_weather (city = \"Paris\", days= 3 )";
        let events = run(&[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [(
                0,
                "get_weather".to_string(),
                r#"{"city": "Paris", "days": 3}"#.to_string()
            )]
        );
    }

    #[test]
    fn a_parameter_without_a_value_is_reported_and_skipped_and_the_object_closes_whole() {
        let cases: &[(&str, &str, &[&str])] = &[
            ("[get_weather(city=, days=3)]", r#"{"days": 3}"#, &["city="]),
            ("[get_weather(city=)]", "{}", &["city="]),
            (
                "[get_weather(city= , days=3)]",
                r#"{"days": 3}"#,
                &["city= "],
            ),
            (
                "[get_weather(city='Paris', days=)]",
                r#"{"city": "Paris"}"#,
                &[", days="],
            ),
            (
                "[get_weather(city='Paris', days= )]",
                r#"{"city": "Paris"}"#,
                &[", days= "],
            ),
            ("[get_weather(a=, b=)]", "{}", &["a=", ", b="]),
            ("get_weather(city=, days=3)\nget_stock_price(q=)", "", &[]),
        ];
        for (text, arguments, reported) in cases {
            let pieces: Vec<String> = text.chars().map(String::from).collect();
            let whole = run(&[text]);
            let by_char = run(&pieces.iter().map(String::as_str).collect::<Vec<_>>());
            for events in [whole, by_char] {
                assert_eq!(bytes(&events), *text);
                let words: Vec<&str> = events
                    .iter()
                    .filter_map(|event| match event {
                        Event::Malformed {
                            text,
                            why: MalformedReason::KeyWithoutAValue,
                        } => Some(&*text.text),
                        _ => None,
                    })
                    .collect();
                if arguments.is_empty() {
                    assert_eq!(
                        calls(&events),
                        [
                            (0, "get_weather".to_string(), r#"{"days": 3}"#.to_string()),
                            (1, "get_stock_price".to_string(), "{}".to_string()),
                        ],
                        "{text}"
                    );
                    assert_eq!(words, ["city=", "q="], "{text}");
                } else {
                    assert_eq!(
                        calls(&events),
                        [(0, "get_weather".to_string(), arguments.to_string())],
                        "{text}"
                    );
                    assert_eq!(words, *reported, "{text}");
                }
                for (_, _, arguments) in calls(&events) {
                    assert!(
                        serde_json::from_str::<serde_json::Value>(&arguments).is_ok(),
                        "{text}: {arguments} is whole"
                    );
                }
                assert!(
                    !events.iter().any(|event| matches!(
                        event,
                        Event::ToolCallArguments { json, .. } if json.contains("\"\"")
                    )),
                    "{text}: no empty string is written"
                );
            }
        }
    }

    #[test]
    fn a_positional_argument_is_reported_as_text_where_an_argument_should_begin() {
        let events = run(&["get_weather(\"Paris\", days=3)"]);
        assert_eq!(
            calls(&events),
            [(0, "get_weather".to_string(), r#"{"days": 3}"#.to_string())]
        );
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed {
                why: MalformedReason::TextWhereAnArgumentShouldBegin,
                ..
            }
        )));
    }

    const QUOTED: &str = concat!(
        "[get_weather(city=\"Paris\", zip=\"75001\", days=\"3\", ratio=\"2.5\", ",
        "detailed=\"True\", tags=\"['a', 'b']\", ",
        "prefs=\"{'size': 'large', 'deep': [1, 2.5, True, None]}\", note=\"None\")]"
    );
    const QUOTED_ARGUMENTS: &str = concat!(
        r#"{"city": "Paris", "zip": "75001", "days": 3, "ratio": 2.5, "detailed": true, "#,
        r#""tags": ["a", "b"], "prefs": {"size": "large", "deep": [1, 2.5, true, null]}, "#,
        r#""note": null}"#
    );

    #[test]
    fn a_quoted_value_reads_by_the_kind_its_tool_declares() {
        let events = run_bare(&tools(), &[QUOTED]);
        assert_eq!(bytes(&events), QUOTED);
        assert_eq!(
            calls(&events),
            [(0, "get_weather".to_string(), QUOTED_ARGUMENTS.to_string())]
        );
        assert_eq!(malformed(&events), "");
        let events = run_bare(
            &Declared::default(),
            &["[f(zip=\"75001\", city=\"Paris\", on=\"False\", tags=\"[1, 2]\")]"],
        );
        assert_eq!(
            calls(&events),
            [(
                0,
                "f".to_string(),
                r#"{"zip": 75001, "city": "Paris", "on": false, "tags": [1, 2]}"#.to_string()
            )]
        );
        let events = run_bare(
            &tools(),
            &["[get_weather(days=3, detailed=True, city='it\\'s', zip=\"a \\\"q\\\"\")]"],
        );
        assert_eq!(
            calls(&events),
            [(
                0,
                "get_weather".to_string(),
                r#"{"days": 3, "detailed": true, "city": "it's", "zip": "a \"q\""}"#.to_string()
            )]
        );
        let events = run_bare(
            &tools(),
            &["[get_weather(city=\"Line one\nLine two\", zip=\"C:\\Users\\x\\r\")]"],
        );
        assert_eq!(
            calls(&events),
            [(
                0,
                "get_weather".to_string(),
                r#"{"city": "Line one\nLine two", "zip": "C:\\Users\\x\\r"}"#.to_string()
            )]
        );
    }

    #[test]
    fn the_bare_list_opens_at_the_turns_start_alone_and_anything_else_is_content() {
        let text = "\n [get_weather(city=\"Paris\"), get_stock_price()]";
        let events = run_bare(&tools(), &[text]);
        assert_eq!(bytes(&events), text);
        assert_eq!(content(&events), "");
        assert_eq!(
            calls(&events),
            [
                (
                    0,
                    "get_weather".to_string(),
                    r#"{"city": "Paris"}"#.to_string()
                ),
                (1, "get_stock_price".to_string(), "{}".to_string()),
            ]
        );
        assert_eq!(malformed(&events), "");
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::Wrapper } if text.text == "\n ["
        )));
        let text = "Let me check.[get_weather(city=\"Paris\"), get_stock_price()]";
        let events = run_bare(&tools(), &[text]);
        assert_eq!(bytes(&events), text);
        assert_eq!(content(&events), "Let me check.");
        assert_eq!(calls(&events).len(), 2);
        assert_eq!(malformed(&events), "");
        for prose in [
            "f'(a) = lim(h→0)[f(a+h) - f(a)]/h",
            "const m = movies[Math.floor(Math.random() * movies.length)];",
            "model = Sequential([\n tf.keras.layers.Dense(64, activation='relu'),\n])",
            "json.dumps([float(num) for num in string_list])",
            "ingredients[exotic_ingredient.lower()] = {'amount': '8 ounces'}",
            "// managers only\n[Authorize(Roles = \"Manager\")]\npublic ActionResult Feedback()",
            "Let me check.[get_weather(city=\"Par",
            "Let me check.[get_weather(city=\"Paris\")",
            "a[get_weather(city=\"Paris\")} b",
            "[Note] see [1, 2] and [a link](https://example.com) or [x] [y z] [].",
            "The list [get_weather, get_stock_price] names two tools.",
            "[",
            "[get_weather",
            "  ",
            "",
        ] {
            let events = run_bare(&tools(), &[prose]);
            assert_eq!(bytes(&events), prose, "{prose:?}");
            assert_eq!(content(&events), prose, "{prose:?}");
            assert!(calls(&events).is_empty(), "{prose:?}");
            assert_eq!(malformed(&events), "", "{prose:?}");
        }
        let text = "[get_weather(city=, days=3)]";
        let events = run_bare(&tools(), &[text]);
        assert_eq!(bytes(&events), text);
        assert_eq!(content(&events), "");
        assert_eq!(
            calls(&events),
            [(0, "get_weather".to_string(), r#"{"days": 3}"#.to_string())]
        );
        assert_eq!(malformed(&events), "city=");
        let text = "Let me check.[get_weather(city=, days=3)]";
        let events = run_bare(&tools(), &[text]);
        assert_eq!(bytes(&events), text);
        assert_eq!(content(&events), text);
        assert!(calls(&events).is_empty());
        assert_eq!(malformed(&events), "");
        let events = run_bare(&tools(), &["[ get_weather (city=\"Paris\") ]"]);
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(content(&events), "");
    }

    #[test]
    fn text_after_the_bare_list_is_the_models_prose_or_wrapping_and_a_cut_list_stays_cut() {
        let text = "[get_weather(city=\"Paris\")]\n\nDone.\n";
        let events = run_bare(&tools(), &[text]);
        assert_eq!(bytes(&events), text);
        assert_eq!(content(&events), "");
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(malformed(&events), "\n\nDone.\n");
        assert!(events.iter().all(|event| !matches!(
            event,
            Event::Malformed { why, .. } if *why != MalformedReason::TextAfterTheList
        )));
        assert_eq!(dropped(&events), ["[", "]"]);
        for pieces in [
            &["[get_weather(city=\"Paris\")]\n\n"][..],
            &["[get_weather(city=\"Paris\")]", "\n", "\n"],
        ] {
            let events = run_bare(&tools(), pieces);
            assert_eq!(calls(&events).len(), 1);
            assert_eq!(malformed(&events), "");
            assert_eq!(dropped(&events), ["[", "]", "\n\n"]);
        }
        let events = run_bare(&tools(), &["[get_weather(city=\"Par"]);
        assert_eq!(content(&events), "");
        assert_eq!(
            calls(&events),
            [(0, "get_weather".to_string(), r#"{"city": "Par"#.to_string())]
        );
        assert_eq!(malformed_texts(&events), [""]);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed { text, why: MalformedReason::UnterminatedRegion }
                if text.text.is_empty()
        )));
    }

    #[test]
    fn prose_after_a_list_written_mid_sentence_keeps_its_whitespace_whole_and_in_pieces() {
        let text = "For example, [get_weather(city=\"Honolulu\")] would give you the answer.";
        let prose = " would give you the answer.";
        let whole = run_bare(&tools(), &[text]);
        assert_eq!(bytes(&whole), text);
        assert_eq!(content(&whole), "For example, ");
        assert_eq!(
            calls(&whole),
            [(
                0,
                "get_weather".to_string(),
                r#"{"city": "Honolulu"}"#.to_string()
            )]
        );
        assert_eq!(malformed(&whole), prose);
        assert_eq!(
            malformed_texts(&whole),
            [" would", " give", " you", " the", " answer."]
        );
        assert_eq!(dropped(&whole), ["[", "]"]);
        for cut in 1..text.len() {
            let events = run_bare(&tools(), &[&text[..cut], &text[cut..]]);
            assert_eq!(bytes(&events), text, "cut at {cut}");
            assert_eq!(calls(&events), calls(&whole), "cut at {cut}");
            assert_eq!(content(&events), "For example, ", "cut at {cut}");
            assert_eq!(malformed(&events), prose, "cut at {cut}");
            assert_eq!(dropped(&events), ["[", "]"], "cut at {cut}");
        }
        let events = run_bare(
            &tools(),
            &by_the_character(text)
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        );
        assert_eq!(bytes(&events), text);
        assert_eq!(calls(&events), calls(&whole));
        assert_eq!(content(&events), "For example, ");
        assert_eq!(malformed(&events), prose);
        assert_eq!(dropped(&events), ["[", "]"]);
        let text = "[get_weather(city=\"Paris\")]\n\nDone, see above.\n";
        let whole = run_bare(&tools(), &[text]);
        assert_eq!(malformed(&whole), "\n\nDone, see above.\n");
        assert_eq!(
            malformed_texts(&whole),
            ["\n\nDone,", " see", " above.", "\n"]
        );
        let events = run_bare(
            &tools(),
            &[
                "[get_weather(city=\"Paris\")]\n\nDo",
                "ne, see ",
                "above.\n",
            ],
        );
        assert_eq!(malformed(&events), malformed(&whole));
        assert_eq!(
            malformed_texts(&events),
            ["\n\nDo", "ne,", " see", " above.", "\n"]
        );
        assert_eq!(dropped(&events), ["[", "]"]);
    }

    #[test]
    fn the_bare_list_says_the_same_at_every_cut() {
        for text in [
            QUOTED,
            "Let me check.[get_weather(city=\"Paris\"), get_stock_price()]",
            "Sure.\n\n[save_note(title=\"a]b\", body=\"(x)\")]\n",
            "\n [get_weather(city=\"Paris\"), get_stock_price()]",
            "f'(a) = lim(h→0)[f(a+h) - f(a)]/h",
            "[Note] see [1, 2] and [a link](https://example.com).",
            "[get_weather(city=\"Paris\")]\n\nDone.",
            "[get_weather(city=, days=3)]",
            "Let me check.[get_weather(city=, days=3)]",
        ] {
            let whole = run_bare(&tools(), &[text]);
            for cut in 1..text.len() {
                if !text.is_char_boundary(cut) {
                    continue;
                }
                let events = run_bare(&tools(), &[&text[..cut], &text[cut..]]);
                assert_eq!(bytes(&events), text, "cut at {cut}");
                assert_eq!(calls(&events), calls(&whole), "cut at {cut}");
                assert_eq!(content(&events), content(&whole), "cut at {cut}");
                assert_eq!(malformed(&events), malformed(&whole), "cut at {cut}");
            }
            let pieces: Vec<&str> = text
                .char_indices()
                .map(|(at, c)| &text[at..at + c.len_utf8()])
                .collect();
            let events = run_bare(&tools(), &pieces);
            assert_eq!(bytes(&events), text, "character by character");
            assert_eq!(calls(&events), calls(&whole), "character by character");
            assert_eq!(content(&events), content(&whole), "character by character");
        }
    }

    fn by_the_character(text: &str) -> Vec<String> {
        text.chars().map(String::from).collect()
    }

    fn said<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed {
                    text,
                    why: MalformedReason::UnterminatedRegion,
                } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_call_either_ending_cuts_right_after_its_parenthesis_says_so_before_its_end() {
        let start = |index: u32, name: &str| Event::ToolCallStart {
            index,
            id: ids().id(index),
            name: name.to_string(),
            source: Text::uncounted(format!("{name}(")),
        };
        let word = Event::Malformed {
            text: Text::uncounted(""),
            why: MalformedReason::UnterminatedRegion,
        };
        let end = |index: u32| Event::ToolCallEnd {
            index,
            source: Text::uncounted(""),
            ended: CallEnd::Closed,
        };
        for ending in [Ending::Close, Ending::Stream] {
            assert_eq!(
                ending.run(&["[get_weather("]),
                [
                    Event::Dropped {
                        text: Text::uncounted("["),
                        why: DropReason::Wrapper,
                    },
                    start(0, "get_weather"),
                    word.clone(),
                    end(0),
                ],
                "{ending:?}"
            );
            let text = "[get_weather(city='Paris'), get_stock_price(";
            let pieces = by_the_character(text);
            let events = ending.run(&pieces.iter().map(String::as_str).collect::<Vec<_>>());
            assert_eq!(bytes(&events), text, "{ending:?}");
            assert_eq!(
                calls(&events),
                [
                    (
                        0,
                        "get_weather".to_string(),
                        r#"{"city": "Paris"}"#.to_string()
                    ),
                    (1, "get_stock_price".to_string(), String::new()),
                ],
                "{ending:?}"
            );
            assert_eq!(
                events[events.len() - 3..],
                [start(1, "get_stock_price"), word.clone(), end(1)],
                "{ending:?}"
            );
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Found {
        Open,
        Whole,
        Wrapping,
        Name,
    }

    #[test]
    fn either_ending_says_so_wherever_it_cuts_a_call_and_carries_what_was_held() {
        let cuts: &[(&str, &str, Found)] = &[
            ("[get_weather", "get_weather", Found::Name),
            ("[get_weather(", "", Found::Open),
            ("[get_weather( ", " ", Found::Open),
            ("[get_weather(ci", "ci", Found::Open),
            ("[get_weather(city ", "city ", Found::Open),
            ("[get_weather(city=", "city=", Found::Open),
            ("[get_weather(city='Par", "city='Par", Found::Open),
            ("[get_weather(city='Paris'", "city='Paris'", Found::Open),
            ("[get_weather(city='Paris',", ",", Found::Open),
            ("[get_weather(city='Paris', ", ", ", Found::Open),
            ("[get_weather(city='Paris', da", ", da", Found::Open),
            (
                "[get_weather(prefs={'a': [1, ",
                "prefs={'a': [1, ",
                Found::Open,
            ),
            ("[get_weather(city='Paris')", "", Found::Whole),
            ("[get_weather(city='Paris'), ", ", ", Found::Wrapping),
            (
                "[get_weather(city='Paris'), get_stock_price(",
                "",
                Found::Open,
            ),
            ("[get_weather()", "", Found::Whole),
            ("[get_weather()]", "]", Found::Wrapping),
            ("[get_weather(), get_stock_price(", "", Found::Open),
            (
                "[get_weather(city='Paris'), get_stock_price",
                "get_stock_price",
                Found::Name,
            ),
        ];
        for ending in [Ending::Close, Ending::Stream] {
            for (text, held, found) in cuts {
                let pieces = by_the_character(text);
                let whole = ending.run(&[text]);
                let by_the_character =
                    ending.run(&pieces.iter().map(String::as_str).collect::<Vec<_>>());
                for events in [whole, by_the_character] {
                    let place = format!("{ending:?} after {text:?}");
                    assert_eq!(bytes(&events), *text, "{place}");
                    let starts = events
                        .iter()
                        .filter(|event| matches!(event, Event::ToolCallStart { .. }))
                        .count();
                    let ends = events
                        .iter()
                        .filter(|event| matches!(event, Event::ToolCallEnd { .. }))
                        .count();
                    assert_eq!(starts, ends, "{place}: every call that started ends");
                    match (found, ending) {
                        (Found::Open, _) => {
                            match ending {
                                Ending::Close => {
                                    assert_eq!(said(&events), [*held], "{place}: what was held");
                                }
                                Ending::Stream => {
                                    assert_eq!(said(&events), [""], "{place}: a word of no bytes");
                                    assert!(
                                        shown_after_the_start(&events).is_empty(),
                                        "{place}: nothing of the call is shown: {events:?}"
                                    );
                                }
                            }
                            assert!(
                                matches!(
                                    &events[events.len() - 2..],
                                    [Event::Malformed { .. }, Event::ToolCallEnd { source, .. }]
                                        if source.text.is_empty()
                                ),
                                "{place}: the word comes right before an end of no bytes"
                            );
                            assert!(
                                calls(&events).last().is_some_and(|(_, _, arguments)| {
                                    serde_json::from_str::<serde_json::Value>(arguments).is_err()
                                }),
                                "{place}: the cut call's arguments stay open"
                            );
                        }
                        (Found::Whole, _) => {
                            assert!(malformed_texts(&events).is_empty(), "{place}: no word");
                        }
                        (Found::Wrapping, Ending::Close) => {
                            assert!(malformed_texts(&events).is_empty(), "{place}: no word");
                            assert!(dropped(&events).contains(held), "{place}: wrapping dropped");
                        }
                        (Found::Wrapping, Ending::Stream) => {
                            assert_eq!(said(&events), [*held], "{place}: the held wrapping");
                        }
                        (Found::Name, Ending::Close) => {
                            assert_eq!(malformed_texts(&events), [*held], "{place}: the name");
                            assert!(said(&events).is_empty(), "{place}: the close's own reason");
                        }
                        (Found::Name, Ending::Stream) => {
                            assert_eq!(said(&events), [*held], "{place}: the name");
                        }
                    }
                    let made = calls(&events);
                    let before_the_cut = match found {
                        Found::Open => &made[..made.len() - 1],
                        _ => &made[..],
                    };
                    assert!(
                        before_the_cut
                            .iter()
                            .all(|(_, _, arguments)| arguments.ends_with('}')),
                        "{place}: every call before the cut is whole"
                    );
                }
            }
        }
    }

    #[test]
    fn a_call_either_ending_cuts_anywhere_keeps_the_fragments_it_sent_and_nothing_more() {
        let whole = calls(&run(&[LFM]));
        for (ending, at) in [Ending::Close, Ending::Stream]
            .into_iter()
            .flat_map(|ending| (1..LFM.len()).map(move |at| (ending, at)))
        {
            if !LFM.is_char_boundary(at) {
                continue;
            }
            let text = &LFM[..at];
            let events = ending.run(&[text]);
            let place = format!("{ending:?} at {at}");
            assert_eq!(bytes(&events), text, "{place}");
            for (index, name, arguments) in calls(&events) {
                let (_, whole_name, whole_arguments) = &whole[index as usize];
                assert_eq!(&name, whole_name, "{place}");
                assert!(
                    whole_arguments.starts_with(&arguments),
                    "{place}: {arguments:?} is no prefix of {whole_arguments:?}"
                );
                let start = events
                    .iter()
                    .position(|event| matches!(event, Event::ToolCallStart { index: i, .. } if *i == index))
                    .unwrap_or_else(|| panic!("{place}: call {index} has no start"));
                let end = events
                    .iter()
                    .position(
                        |event| matches!(event, Event::ToolCallEnd { index: i, .. } if *i == index),
                    )
                    .unwrap_or_else(|| panic!("{place}: call {index} has no end"));
                assert_eq!(
                    said(&events[start..end]).len(),
                    usize::from(&arguments != whole_arguments),
                    "{place}: a cut call says so once, a whole one not at all"
                );
            }
        }
    }
}
