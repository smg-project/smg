//! With file and line numbers enabled in `tracing_subscriber`, [`JsonLine`] matches
//! `flatten_event` output byte for byte and [`TextLine`] matches the full format with ANSI on
//! or off except for escaping. When sanitizing, escape CR and LF in values to keep events
//! on one line and extend stock message and error escaping to other fields.
//!
//! Write span entries directly to avoid reparsing JSON on updates and events, and write text
//! styles directly to avoid formatting each styled fragment separately.

use std::{fmt, fmt::Write as _, io};

use chrono::{DateTime, Datelike, Timelike, Utc};
use serde::Serialize;
use tracing::{
    field::{Field, Visit},
    span::Record,
    Event, Level, Subscriber,
};
use tracing_log::NormalizeEvent;
use tracing_subscriber::{
    field::RecordFields,
    fmt::{
        format::Writer, time::FormatTime, FmtContext, FormatEvent, FormatFields, FormattedFields,
    },
    registry::{LookupSpan, SpanRef},
};

pub const TIME_FORMAT: &str = "%Y-%m-%d %H:%M:%S";

/// JSON escapes control characters, so this separator cannot occur inside a span entry.
const ENTRY_SEPARATOR: char = ENTRY_SEPARATOR_BYTE as char;

const ENTRY_SEPARATOR_BYTE: u8 = 0x1f;

/// Ordinary request spans record each field once or twice and stay below this byte threshold.
const COMPACTED_ABOVE: usize = 2048;

/// Initial capacity only. Spans may have more keys.
const MOST_KEYS: usize = 32;

/// Write UTC in [`TIME_FORMAT`] without parsing a pattern per line.
#[derive(Clone, Copy, Debug, Default)]
pub struct UtcSeconds;

impl FormatTime for UtcSeconds {
    fn format_time(&self, w: &mut Writer<'_>) -> fmt::Result {
        write_utc_seconds(w, Utc::now())
    }
}

/// For years 0 through 9999, match the fallback in one write without formatting six numbers.
fn write_utc_seconds(w: &mut impl fmt::Write, time: DateTime<Utc>) -> fmt::Result {
    let (month, day) = (time.month(), time.day());
    let (hour, minute, second) = (time.hour(), time.minute(), time.second());
    let Ok(year @ 0..=9999) = u32::try_from(time.year()) else {
        let year = time.year();
        return write!(
            w,
            "{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}"
        );
    };
    let [y3, y2] = two_digits(year / 100);
    let [y1, y0] = two_digits(year % 100);
    let [m1, m0] = two_digits(month);
    let [d1, d0] = two_digits(day);
    let [h1, h0] = two_digits(hour);
    let [n1, n0] = two_digits(minute);
    let [s1, s0] = two_digits(second);
    let text = [
        y3, y2, y1, y0, b'-', m1, m0, b'-', d1, d0, b' ', h1, h0, b':', n1, n0, b':', s1, s0,
    ];
    // Digits and punctuation are always UTF-8.
    str::from_utf8(&text).map_or(Err(fmt::Error), |text| w.write_str(text))
}

/// The two decimal digits of `value`, which is under 100.
fn two_digits(value: u32) -> [u8; 2] {
    [b'0' + (value / 10 % 10) as u8, b'0' + (value % 10) as u8]
}

/// Append serialized `"name":value` entries in recording order. [`JsonLine`] must match the
/// stock map's key order and keep the last value for each key.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpanFields;

impl<'writer> FormatFields<'writer> for SpanFields {
    fn format_fields<R: RecordFields>(
        &self,
        mut writer: Writer<'writer>,
        fields: R,
    ) -> fmt::Result {
        let mut visitor = SpanEntries::new(&mut writer, true);
        fields.record(&mut visitor);
        visitor.result
    }

    fn add_fields(
        &self,
        current: &'writer mut FormattedFields<Self>,
        fields: &Record<'_>,
    ) -> fmt::Result {
        let first = current.fields.is_empty();
        let room = current.fields.capacity();
        let mut writer = current.as_writer();
        let mut visitor = SpanEntries::new(&mut writer, first);
        fields.record(&mut visitor);
        visitor.result?;
        // Compact large spans only on allocation growth so each doubling pays for one scan.
        if current.fields.capacity() != room && current.fields.len() > COMPACTED_ABOVE {
            keep_last_entries(&mut current.fields);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct JsonLine<T = UtcSeconds> {
    timer: T,
}

impl JsonLine {
    /// The line format with the UTC timestamp.
    pub fn new() -> Self {
        Self { timer: UtcSeconds }
    }
}

impl<T> JsonLine<T> {
    pub fn with_timer(timer: T) -> Self {
        Self { timer }
    }
}

impl<S, T> FormatEvent<S, SpanFields> for JsonLine<T>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    T: FormatTime,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, SpanFields>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        // Use the bridged `log` record's own target, file and line when available.
        let normalized = event.normalized_metadata();
        let meta = normalized.as_ref().unwrap_or_else(|| event.metadata());

        let mut timestamp = String::with_capacity(32);
        self.timer.format_time(&mut Writer::new(&mut timestamp))?;
        writer.write_str("{\"timestamp\":")?;
        write_json(&mut writer, &timestamp)?;
        writer.write_str(",\"level\":")?;
        write_json(&mut writer, meta.level().as_str())?;

        let mut fields = EventEntries {
            out: &mut writer,
            result: Ok(()),
        };
        event.record(&mut fields);
        fields.result?;

        writer.write_str(",\"target\":")?;
        write_json(&mut writer, meta.target())?;
        if let Some(file) = meta.file() {
            writer.write_str(",\"filename\":")?;
            write_json(&mut writer, file)?;
        }
        if let Some(line) = meta.line() {
            write!(writer, ",\"line_number\":{line}")?;
        }

        // Stock `span` prefers a resolved explicit parent. `spans` still follows the current
        // span's scope from the root.
        let current = event
            .parent()
            .and_then(|id| ctx.span(id))
            .or_else(|| ctx.lookup_current());
        if let Some(span) = &current {
            writer.write_str(",\"span\":")?;
            write_span(&mut writer, span)?;
            writer.write_str(",\"spans\":[")?;
            if let Some(leaf) = ctx.lookup_current() {
                let mut first = true;
                for span in leaf.scope().from_root() {
                    if !first {
                        writer.write_char(',')?;
                    }
                    first = false;
                    write_span(&mut writer, &span)?;
                }
            }
            writer.write_char(']')?;
        }
        writer.write_str("}\n")
    }
}

fn write_span<S>(writer: &mut Writer<'_>, span: &SpanRef<'_, S>) -> fmt::Result
where
    S: for<'a> LookupSpan<'a>,
{
    let extensions = span.extensions();
    let stored = extensions
        .get::<FormattedFields<SpanFields>>()
        .map_or("", |fields| fields.fields.as_str());
    let mut entries: Vec<(&str, &str)> = Vec::with_capacity(MOST_KEYS);
    for entry in stored
        .split(ENTRY_SEPARATOR)
        .filter(|entry| !entry.is_empty())
    {
        let key = entry_key(entry);
        match entries.iter_mut().find(|(seen, _)| *seen == key) {
            Some(slot) => slot.1 = entry,
            None => entries.push((key, entry)),
        }
    }
    entries.sort_by_key(|(key, _)| *key);
    writer.write_char('{')?;
    for (_, entry) in &entries {
        writer.write_str(entry)?;
        writer.write_char(',')?;
    }
    writer.write_str("\"name\":")?;
    write_json(writer, span.metadata().name())?;
    writer.write_char('}')
}

/// Macro-generated identifiers need no unescaping, so the next quote ends the key.
fn entry_key(entry: &str) -> &str {
    entry[1..].split('"').next().unwrap_or("")
}

/// Preserve [`write_span`] output and recording order among surviving entries. Scanning
/// backwards lets repeated fields in the same order match the expected key in one comparison.
fn keep_last_entries(stored: &mut String) {
    let compact = {
        let text = stored.as_bytes();
        // Newest first. The key range includes the closing quote.
        let mut kept: Vec<(usize, usize, usize)> = Vec::with_capacity(MOST_KEYS);
        let key_of = |&(from, key_end, _): &(usize, usize, usize)| &text[from..key_end];
        let mut expected = 0;
        let mut end = text.len();
        loop {
            let start = last_separator(text, end).map_or(0, |at| at + 1);
            let entry = &text[start..end];
            if !entry.is_empty() {
                if kept
                    .get(expected)
                    .is_some_and(|slot| entry.starts_with(key_of(slot)))
                {
                    expected += 1;
                } else if let Some(at) = kept.iter().position(|slot| {
                    let key = key_of(slot);
                    // The byte before the closing quote tells most keys apart.
                    let last = key.len().saturating_sub(2);
                    entry.get(last) == key.get(last) && entry.starts_with(key)
                }) {
                    expected = at + 1;
                } else {
                    let key_end = entry[1..]
                        .iter()
                        .position(|&byte| byte == b'"')
                        .map_or(end, |at| start + at + 2);
                    kept.push((start, key_end, end));
                    expected = 0;
                }
                if expected == kept.len() {
                    expected = 0;
                }
            }
            let Some(before) = start.checked_sub(1) else {
                break;
            };
            end = before;
        }
        let bytes: usize = kept.iter().map(|&(from, _, to)| to - from + 1).sum();
        let mut compact = String::with_capacity(2 * bytes);
        for &(from, _, to) in kept.iter().rev() {
            if !compact.is_empty() {
                compact.push(ENTRY_SEPARATOR);
            }
            compact.push_str(&stored[from..to]);
        }
        compact
    };
    *stored = compact;
}

fn last_separator(text: &[u8], end: usize) -> Option<usize> {
    memchr::memrchr(ENTRY_SEPARATOR_BYTE, &text[..end])
}

fn write_json<T: Serialize + ?Sized>(writer: &mut impl fmt::Write, value: &T) -> fmt::Result {
    serde_json::to_writer(FmtWriter(writer), value).map_err(|_| fmt::Error)
}

/// `serde_json` writes whole UTF-8 sequences, so each chunk can be forwarded as `str`.
struct FmtWriter<'a, W: fmt::Write>(&'a mut W);

impl<W: fmt::Write> io::Write for FmtWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let text = std::str::from_utf8(buf)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        self.0.write_str(text).map_err(io::Error::other)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Like the stock span visitor, strip `r#` and skip bridged `log.*` fields in `record_debug`.
struct SpanEntries<'a, W: fmt::Write> {
    out: &'a mut W,
    first: bool,
    result: fmt::Result,
}

impl<'a, W: fmt::Write> SpanEntries<'a, W> {
    fn new(out: &'a mut W, first: bool) -> Self {
        Self {
            out,
            first,
            result: Ok(()),
        }
    }

    fn entry<T: Serialize + ?Sized>(&mut self, name: &str, value: &T) {
        if self.result.is_err() {
            return;
        }
        let first = std::mem::replace(&mut self.first, false);
        self.result = (|| {
            if !first {
                self.out.write_char(ENTRY_SEPARATOR)?;
            }
            write_json(self.out, name)?;
            self.out.write_char(':')?;
            write_json(self.out, value)
        })();
    }
}

impl<W: fmt::Write> Visit for SpanEntries<'_, W> {
    fn record_f64(&mut self, field: &Field, value: f64) {
        self.entry(field.name(), &value);
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.entry(field.name(), &value);
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.entry(field.name(), &value);
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.entry(field.name(), &value);
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.entry(field.name(), value);
    }

    fn record_bytes(&mut self, field: &Field, value: &[u8]) {
        self.entry(field.name(), value);
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        match field.name() {
            name if name.starts_with("log.") => {}
            name if name.starts_with("r#") => self.entry(&name[2..], &format_args!("{value:?}")),
            name => self.entry(name, &format_args!("{value:?}")),
        }
    }
}

/// Keep event field names as spelled, including for `Debug` values.
struct EventEntries<'a, W: fmt::Write> {
    out: &'a mut W,
    result: fmt::Result,
}

impl<W: fmt::Write> EventEntries<'_, W> {
    fn entry<T: Serialize + ?Sized>(&mut self, name: &str, value: &T) {
        if self.result.is_err() {
            return;
        }
        self.result = (|| {
            self.out.write_char(',')?;
            write_json(self.out, name)?;
            self.out.write_char(':')?;
            write_json(self.out, value)
        })();
    }
}

impl<W: fmt::Write> Visit for EventEntries<'_, W> {
    fn record_f64(&mut self, field: &Field, value: f64) {
        self.entry(field.name(), &value);
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.entry(field.name(), &value);
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.entry(field.name(), &value);
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.entry(field.name(), &value);
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.entry(field.name(), value);
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.entry(field.name(), &format_args!("{value:?}"));
    }
}

// Match the stock formatter's `nu_ansi_term` styles.
const BOLD: &str = "\x1b[1m";
const DIMMED: &str = "\x1b[2m";
const ITALIC: &str = "\x1b[3m";
const RESET: &str = "\x1b[0m";

fn level_column(level: Level) -> (&'static str, &'static str) {
    match level {
        Level::TRACE => ("\x1b[35m", "TRACE"),
        Level::DEBUG => ("\x1b[34m", "DEBUG"),
        Level::INFO => ("\x1b[32m", " INFO"),
        Level::WARN => ("\x1b[33m", " WARN"),
        Level::ERROR => ("\x1b[31m", "ERROR"),
    }
}

fn styled<W: fmt::Write + ?Sized>(out: &mut W, ansi: bool, style: &str, text: &str) -> fmt::Result {
    if ansi {
        out.write_str(style)?;
        out.write_str(text)?;
        out.write_str(RESET)
    } else {
        out.write_str(text)
    }
}

struct Styled<'a>(bool, &'static str, &'a str);

impl fmt::Display for Styled<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        styled(f, self.0, self.1, self.2)
    }
}

/// Match stock message and error escaping for ESC, BEL, BS, FF, DEL and C1 controls.
struct Sanitizing<'a, W: fmt::Write + ?Sized>(&'a mut W);

impl<W: fmt::Write + ?Sized> fmt::Write for Sanitizing<'_, W> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        // A C1 character is the bytes C2 80..C2 9F in UTF-8.
        if !s.bytes().any(|byte| {
            matches!(
                byte,
                0x1b | 0x07 | 0x08 | 0x0c | 0x7f | 0xc2 | b'\n' | b'\r'
            )
        }) {
            return self.0.write_str(s);
        }
        for ch in s.chars() {
            match ch {
                '\n' => self.0.write_str("\\n")?,
                '\r' => self.0.write_str("\\r")?,
                '\x1b' => self.0.write_str("\\x1b")?,
                '\x07' => self.0.write_str("\\x07")?,
                '\x08' => self.0.write_str("\\x08")?,
                '\x0c' => self.0.write_str("\\x0c")?,
                '\x7f' => self.0.write_str("\\x7f")?,
                ch if (0x80..=0x9f).contains(&(ch as u32)) => {
                    write!(self.0, "\\u{{{:x}}}", ch as u32)?;
                }
                ch => self.0.write_char(ch)?,
            }
        }
        Ok(())
    }
}

/// The stock error source list uses `Display` text even in `Debug`.
struct Sanitized<T> {
    value: T,
    sanitize: bool,
}

impl<T: fmt::Display> fmt::Display for Sanitized<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.sanitize {
            write!(Sanitizing(f), "{}", self.value)
        } else {
            write!(f, "{}", self.value)
        }
    }
}

impl<T: fmt::Display> fmt::Debug for Sanitized<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

struct Sources<'a> {
    error: &'a (dyn std::error::Error + 'static),
    sanitize: bool,
}

impl fmt::Display for Sources<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        let mut current = Some(self.error);
        while let Some(error) = current {
            list.entry(&Sanitized {
                value: error,
                sanitize: self.sanitize,
            });
            current = error.source();
        }
        list.finish()
    }
}

fn debug_is_quoted_verbatim(text: &str) -> bool {
    text.bytes()
        .all(|byte| (0x20..=0x7e).contains(&byte) && byte != b'"' && byte != b'\\')
}

/// Match the stock text visitor's field layout. Messages omit the key, other strings use `Debug`
/// and errors list any sources. See the module docs for escaping differences.
struct TextVisitor<'a, W: fmt::Write + ?Sized> {
    out: &'a mut W,
    ansi: bool,
    sanitize: bool,
    first: bool,
    result: fmt::Result,
}

impl<'a, W: fmt::Write + ?Sized> TextVisitor<'a, W> {
    fn new(out: &'a mut W, ansi: bool, sanitize: bool, first: bool) -> Self {
        Self {
            out,
            ansi,
            sanitize,
            first,
            result: Ok(()),
        }
    }

    fn entry(&mut self, write: impl FnOnce(&mut W, bool) -> fmt::Result) {
        if self.result.is_err() {
            return;
        }
        let first = std::mem::replace(&mut self.first, false);
        let ansi = self.ansi;
        self.result = (|| {
            if !first {
                self.out.write_char(' ')?;
            }
            write(self.out, ansi)
        })();
    }

    /// Messages follow the writer's setting. `sanitize_value` applies to other fields.
    fn debug_entry(&mut self, field: &Field, value: &dyn fmt::Debug, sanitize_value: bool) {
        let name = field.name();
        if name.starts_with("log.") {
            return;
        }
        let sanitize = self.sanitize;
        self.entry(|out, ansi| {
            if name == "message" {
                if sanitize {
                    write!(Sanitizing(out), "{value:?}")
                } else {
                    write!(out, "{value:?}")
                }
            } else {
                key(out, ansi, name)?;
                if sanitize_value {
                    write!(Sanitizing(out), "{value:?}")
                } else {
                    write!(out, "{value:?}")
                }
            }
        });
    }
}

fn key<W: fmt::Write + ?Sized>(out: &mut W, ansi: bool, name: &str) -> fmt::Result {
    let name = name.strip_prefix("r#").unwrap_or(name);
    styled(out, ansi, ITALIC, name)?;
    styled(out, ansi, DIMMED, "=")
}

impl<W: fmt::Write + ?Sized> Visit for TextVisitor<'_, W> {
    fn record_str(&mut self, field: &Field, value: &str) {
        let name = field.name();
        if name == "message" {
            return self.record_debug(field, &format_args!("{value}"));
        }
        if name.starts_with("log.") {
            return;
        }
        self.entry(|out, ansi| {
            key(out, ansi, name)?;
            if debug_is_quoted_verbatim(value) {
                out.write_char('"')?;
                out.write_str(value)?;
                out.write_char('"')
            } else {
                write!(out, "{value:?}")
            }
        });
    }

    fn record_error(&mut self, field: &Field, value: &(dyn std::error::Error + 'static)) {
        let (ansi, sanitize) = (self.ansi, self.sanitize);
        // When sanitizing, escape error text and sources separately to preserve ANSI styling.
        let text = Sanitized { value, sanitize };
        match value.source() {
            Some(source) => self.debug_entry(
                field,
                &format_args!(
                    "{} {}{}{}{}",
                    text,
                    Styled(ansi, ITALIC, field.name()),
                    Styled(ansi, ITALIC, ".sources"),
                    Styled(ansi, DIMMED, "="),
                    Sources {
                        error: source,
                        sanitize
                    }
                ),
                false,
            ),
            None => self.debug_entry(field, &format_args!("{text}"), false),
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.debug_entry(field, value, self.sanitize);
    }
}

const PIECE_BYTES: usize = 512;

/// Buffer a span's initial fields for one write so its field string allocates once.
/// Spill to the heap if the fields exceed the stack buffer.
struct Piece {
    stack: [u8; PIECE_BYTES],
    len: usize,
    heap: Option<String>,
}

impl Piece {
    fn new() -> Self {
        Self {
            stack: [0; PIECE_BYTES],
            len: 0,
            heap: None,
        }
    }

    fn as_str(&self) -> Result<&str, fmt::Error> {
        match &self.heap {
            Some(heap) => Ok(heap),
            // Whole `str`s were copied in, so the bytes are UTF-8.
            None => std::str::from_utf8(&self.stack[..self.len]).map_err(|_| fmt::Error),
        }
    }
}

impl fmt::Write for Piece {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if let Some(heap) = &mut self.heap {
            heap.push_str(s);
            return Ok(());
        }
        let end = self.len + s.len();
        if end <= PIECE_BYTES {
            self.stack[self.len..end].copy_from_slice(s.as_bytes());
            self.len = end;
            return Ok(());
        }
        let mut heap = String::with_capacity(end * 2);
        heap.push_str(self.as_str()?);
        heap.push_str(s);
        self.heap = Some(heap);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TextFields;

impl<'writer> FormatFields<'writer> for TextFields {
    fn format_fields<R: RecordFields>(
        &self,
        mut writer: Writer<'writer>,
        fields: R,
    ) -> fmt::Result {
        let mut piece = Piece::new();
        let mut visitor = TextVisitor::new(
            &mut piece,
            writer.has_ansi_escapes(),
            writer.sanitizes_ansi_escapes(),
            true,
        );
        fields.record(&mut visitor);
        visitor.result?;
        writer.write_str(piece.as_str()?)
    }

    fn add_fields(
        &self,
        current: &'writer mut FormattedFields<Self>,
        fields: &Record<'_>,
    ) -> fmt::Result {
        let first = current.fields.is_empty();
        let mut writer = current.as_writer();
        let (ansi, sanitize) = (writer.has_ansi_escapes(), writer.sanitizes_ansi_escapes());
        let mut visitor = TextVisitor::new(&mut writer, ansi, sanitize, first);
        fields.record(&mut visitor);
        visitor.result
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TextLine<T = UtcSeconds> {
    timer: T,
}

impl TextLine {
    /// The line format with the UTC timestamp.
    pub fn new() -> Self {
        Self { timer: UtcSeconds }
    }
}

impl<T> TextLine<T> {
    pub fn with_timer(timer: T) -> Self {
        Self { timer }
    }
}

impl<S, T> FormatEvent<S, TextFields> for TextLine<T>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    T: FormatTime,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, TextFields>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let normalized = event.normalized_metadata();
        let meta = normalized.as_ref().unwrap_or_else(|| event.metadata());
        let ansi = writer.has_ansi_escapes();

        if ansi {
            writer.write_str(DIMMED)?;
        }
        if self.timer.format_time(&mut writer).is_err() {
            writer.write_str("<unknown time>")?;
        }
        if ansi {
            writer.write_str(RESET)?;
        }
        writer.write_char(' ')?;

        let (colour, column) = level_column(*meta.level());
        styled(&mut writer, ansi, colour, column)?;
        writer.write_char(' ')?;

        if let Some(scope) = ctx.event_scope() {
            let mut seen = false;
            for span in scope.from_root() {
                styled(&mut writer, ansi, BOLD, span.metadata().name())?;
                seen = true;
                let extensions = span.extensions();
                if let Some(fields) = extensions.get::<FormattedFields<TextFields>>() {
                    if !fields.fields.is_empty() {
                        styled(&mut writer, ansi, BOLD, "{")?;
                        writer.write_str(&fields.fields)?;
                        styled(&mut writer, ansi, BOLD, "}")?;
                    }
                }
                styled(&mut writer, ansi, DIMMED, ":")?;
            }
            if seen {
                writer.write_char(' ')?;
            }
        }

        styled(&mut writer, ansi, DIMMED, meta.target())?;
        styled(&mut writer, ansi, DIMMED, ":")?;
        writer.write_char(' ')?;

        let line = meta.line();
        if let Some(file) = meta.file() {
            styled(&mut writer, ansi, DIMMED, file)?;
            styled(&mut writer, ansi, DIMMED, ":")?;
            if line.is_none() {
                writer.write_char(' ')?;
            }
        }
        if let Some(line) = line {
            if ansi {
                writer.write_str(DIMMED)?;
            }
            write!(writer, "{line}:")?;
            if ansi {
                writer.write_str(RESET)?;
            }
            writer.write_char(' ')?;
        }

        let sanitize = writer.sanitizes_ansi_escapes();
        let mut fields = TextVisitor::new(&mut writer, ansi, sanitize, true);
        event.record(&mut fields);
        fields.result?;
        writer.write_char('\n')
    }
}

#[cfg(test)]
#[path = "../../tests/unit/observability/log_format/tests.rs"]
mod tests;
