//! A call's arguments written as one JSON value, the call named elsewhere.

use std::borrow::Cow;

use crate::{
    event::{DropReason, Event, Events, MalformedReason, Text},
    json::{fragments::Arrived, prefix::json_space, Prefix},
};

/// What the reader does with a top-level member whose value is a string: sends its bytes as they
/// arrive, or holds them until the string closes and writes what [`typed`](Self::typed) gives.
pub trait Strings {
    /// Whether the string value of the member `key` is held until it closes.
    fn holds(&self, key: &str) -> bool;

    /// `raw` is the string's JSON text, quotes included; `None` writes the model's bytes.
    fn typed(&self, key: &str, raw: &str) -> Option<String>;
}

/// Every string sent as the model wrote it.
#[derive(Clone, Copy, Debug, Default)]
pub struct AsWritten;

impl Strings for AsWritten {
    fn holds(&self, _key: &str) -> bool {
        false
    }

    fn typed(&self, _key: &str, _raw: &str) -> Option<String> {
        None
    }
}

/// The argument events of one call, from the bytes of its arguments value.
#[derive(Clone, Debug)]
pub struct Arguments {
    index: u32,
    value: String,
    started: bool,
    emitted: usize,
    prefix: Prefix,
    invalid_from: Option<usize>,
    whole: Option<usize>,
    ends_where_refused: bool,
    led_by: Option<char>,
    members: Members,
}

#[derive(Clone, Debug, Default)]
struct Members {
    at: usize,
    /// Containers open around `at`: one inside the top-level object.
    depth: usize,
    object: bool,
    key_next: bool,
    string: Option<Quoted>,
    /// The last key read inside the top-level object, as it stands between its quotes.
    key: String,
    closed: Vec<(usize, usize, String)>,
    open: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct Quoted {
    start: usize,
    escaped: bool,
    role: Role,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Key,
    Held,
    Other,
}

impl Members {
    fn read(&mut self, value: &str, to: usize, strings: &dyn Strings) {
        if to <= self.at {
            return;
        }
        for (offset, c) in value[self.at..to].char_indices() {
            let at = self.at + offset;
            if let Some(quoted) = &mut self.string {
                match c {
                    _ if quoted.escaped => quoted.escaped = false,
                    '\\' => quoted.escaped = true,
                    '"' => {
                        let quoted = *quoted;
                        self.string = None;
                        match quoted.role {
                            Role::Key => {
                                self.key.clear();
                                self.key.push_str(&value[quoted.start + 1..at]);
                            }
                            Role::Held => {
                                self.closed.push((
                                    quoted.start,
                                    at + 1,
                                    decoded(&self.key).into_owned(),
                                ));
                                self.open = None;
                            }
                            Role::Other => {}
                        }
                    }
                    _ => {}
                }
                continue;
            }
            let top = self.object && self.depth == 1;
            match c {
                '{' | '[' => {
                    self.object |= self.depth == 0 && c == '{';
                    self.depth += 1;
                    self.key_next = self.object && self.depth == 1;
                }
                '}' | ']' => self.depth = self.depth.saturating_sub(1),
                ',' if top => self.key_next = true,
                ':' if top => self.key_next = false,
                '"' => {
                    let role = if !top {
                        Role::Other
                    } else if self.key_next {
                        Role::Key
                    } else if strings.holds(&decoded(&self.key)) {
                        Role::Held
                    } else {
                        Role::Other
                    };
                    if role == Role::Held {
                        self.open = Some(at);
                    }
                    self.string = Some(Quoted {
                        start: at,
                        escaped: false,
                        role,
                    });
                }
                _ => {}
            }
        }
        self.at = to;
    }

    /// The held strings that have closed by `by`, taken out of those not yet written.
    fn take_closed(&mut self, by: usize) -> Vec<(usize, usize, String)> {
        let ready = self
            .closed
            .iter()
            .take_while(|&&(_, close, _)| close <= by)
            .count();
        self.closed.drain(..ready).collect()
    }
}

/// A key as it stands between its quotes, decoded where it is a JSON string's text.
fn decoded(key: &str) -> Cow<'_, str> {
    if !key.as_bytes().contains(&b'\\') {
        return Cow::Borrowed(key);
    }
    match serde_json::from_str(&["\"", key, "\""].concat()) {
        Ok(decoded) => Cow::Owned(decoded),
        Err(_) => Cow::Borrowed(key),
    }
}

impl Arguments {
    /// A reader for the arguments of the call at `index`.
    pub fn new(index: u32) -> Self {
        Self {
            index,
            value: String::new(),
            started: false,
            emitted: 0,
            prefix: Prefix::default(),
            invalid_from: None,
            whole: None,
            ends_where_refused: false,
            led_by: None,
            members: Members::default(),
        }
    }

    /// The value ends where its bytes stop being a JSON prefix (see [`Self::refused_tail`]).
    pub fn ending_where_refused(mut self) -> Self {
        self.ends_where_refused = true;
        self
    }

    #[cfg(test)]
    pub fn refused(&self) -> bool {
        self.invalid_from.is_some()
    }

    /// Whether the value ended where its bytes stopped being a JSON prefix: it ends there
    /// ([`Self::ending_where_refused`]), and they did.
    pub fn ended_where_refused(&self) -> bool {
        self.ends_where_refused && self.invalid_from.is_some()
    }

    /// Whether the value takes no more bytes: it is whole, or it ended where refused.
    pub fn over(&self) -> bool {
        self.whole.is_some() || self.ended_where_refused()
    }

    /// For a value that ends where refused: the bytes from the refusal on, handed back once with
    /// the character before them; `None` if not refused or already taken. `feed` takes nothing
    /// after this.
    pub fn refused_tail(&mut self) -> Option<(String, Option<char>)> {
        let from = self.invalid_from.filter(|_| self.ends_where_refused)?;
        if from >= self.value.len() && self.emitted >= from {
            return None;
        }
        let tail = self.value.split_off(from);
        let before = self.value.chars().next_back().or(self.led_by);
        self.emitted = self.emitted.min(from);
        Some((tail, before))
    }

    pub fn whole(&self) -> bool {
        self.whole.is_some()
    }

    /// Whether the value is whole if its bytes end here: whole already, or a number or a literal
    /// the bytes end on.
    pub fn whole_at_the_end(&self) -> bool {
        self.whole.is_some() || (self.started && self.invalid_from.is_none() && self.prefix.whole())
    }

    /// A number is the one value more bytes can continue once it reads whole.
    pub fn is_a_number(&self) -> bool {
        self.value
            .starts_with(|c: char| c == '-' || c.is_ascii_digit())
    }

    /// Returns how many of the bytes the value took: all before its end, up to its end in the piece
    /// that carries it, and none once it is [`Self::over`].
    pub fn feed<'d>(
        &mut self,
        bytes: &'d str,
        strings: &dyn Strings,
        out: &mut Events<'d>,
    ) -> usize {
        if self.over() {
            return 0;
        }
        let mut taken = 0;
        let mut rest = bytes;
        if !self.started {
            let value = rest.trim_start_matches(json_space);
            let space = &rest[..rest.len() - value.len()];
            if let Some(last) = space.chars().next_back() {
                self.led_by = Some(last);
                out.push(Event::Dropped {
                    text: Text::uncounted(space.to_owned()),
                    why: DropReason::Whitespace,
                });
            }
            taken = space.len();
            if value.is_empty() {
                return taken;
            }
            self.started = true;
            rest = value;
        }
        let before = self.value.len();
        self.value.push_str(rest);
        let arrived = Some(Arrived {
            at: before,
            text: rest,
        });
        let sound_so_far = self.invalid_from.is_none();
        let refused = self.prefix.feed(rest);
        // The judge ends none but a value a strict reader takes whole, so the value is whole where
        // it ended.
        if self.invalid_from.is_none() {
            self.whole = self.prefix.ended();
        }
        let end = self.whole.unwrap_or(self.value.len());
        if self.invalid_from.is_none() {
            // A refusal at or after the value's end is the bytes that follow it, not the value's.
            if let Some(from) = refused.filter(|&from| from < end) {
                self.invalid_from = Some(from.max(self.emitted));
            }
            // The members are read as far as the bytes are a JSON prefix, in the piece that breaks
            // it too, so a held string that closed before the break is written as `strings` says.
            self.members
                .read(&self.value, self.invalid_from.unwrap_or(end), strings);
        }
        let mut upto = end;
        if self.invalid_from.is_none() && self.whole.is_none() {
            // A word being spelled, an escape being read (from its backslash) and a string that
            // `strings` holds are held; any other string streams on.
            let held = [self.prefix.held_from(), self.members.open];
            upto = held.into_iter().flatten().fold(end, usize::min);
        }
        let reported = match self.invalid_from {
            Some(from) if self.ends_where_refused => from.max(self.emitted).min(end),
            _ => end,
        };
        let breaks_here = sound_so_far && self.invalid_from.is_some();
        self.emit(
            upto.max(self.emitted).min(reported),
            reported,
            breaks_here,
            strings,
            arrived,
            out,
        );
        self.value.truncate(end);
        taken + end - before
    }

    /// No more bytes come: a number or literal the bytes end on is whole now; a value never whole
    /// and never broken gets one `Malformed` event of no bytes. Returns whether the value is whole.
    pub fn finish(&mut self, out: &mut Events) -> bool {
        if self.whole.is_none() && self.whole_at_the_end() {
            self.whole = Some(self.value.len());
        }
        let end = self.value.len();
        self.emit(end, end, false, &AsWritten, None, out);
        if self.whole.is_none() && self.invalid_from.is_none() {
            out.push(Event::Malformed {
                text: Text::default(),
                why: MalformedReason::UnterminatedRegion,
            });
        }
        self.whole.is_some()
    }

    fn emit<'d>(
        &mut self,
        upto: usize,
        end: usize,
        breaks_here: bool,
        strings: &dyn Strings,
        arrived: Option<Arrived<'d>>,
        out: &mut Events<'d>,
    ) {
        let valid_end = self.invalid_from.unwrap_or(upto).min(upto);
        let closed = self.members.take_closed(valid_end);
        for (start, close, key) in closed {
            self.fragment(start, arrived, out);
            let raw = Arrived::bytes(&self.value, start, close, arrived);
            let json = match strings.typed(&key, &raw) {
                Some(typed) => Cow::Owned(typed),
                None => Arrived::escaped(&self.prefix, start, &raw),
            };
            out.push(Event::ToolCallArguments {
                index: self.index,
                json,
                source: Text::uncounted(raw),
            });
            self.emitted = close;
        }
        self.fragment(valid_end, arrived, out);
        if breaks_here {
            out.push(Event::Malformed {
                text: Text::default(),
                why: MalformedReason::InvalidArguments,
            });
        }
        if self.invalid_from.is_some() && self.emitted < end {
            let rest = Arrived::bytes(&self.value, self.emitted, end, arrived);
            out.push(Event::ToolCallArguments {
                index: self.index,
                json: rest.clone(),
                source: Text::uncounted(rest),
            });
            self.emitted = end;
        }
    }

    fn fragment<'d>(&mut self, upto: usize, arrived: Option<Arrived<'d>>, out: &mut Events<'d>) {
        if self.emitted < upto {
            let fresh = Arrived::bytes(&self.value, self.emitted, upto, arrived);
            out.push(Event::ToolCallArguments {
                index: self.index,
                json: Arrived::escaped(&self.prefix, self.emitted, &fresh),
                source: Text::uncounted(fresh),
            });
            self.emitted = upto;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::arguments as fragments;

    fn run(pieces: &[&str]) -> (Vec<Event<'static>>, Vec<usize>, bool, bool) {
        let mut arguments = Arguments::new(0);
        let mut out = Events::new();
        let taken = pieces
            .iter()
            .map(|piece| arguments.feed(piece, &AsWritten, &mut out))
            .collect();
        let fed = arguments.whole();
        let finished = arguments.finish(&mut out);
        (out.into_owned().drain(), taken, fed, finished)
    }

    fn sources(events: &[Event]) -> String {
        events
            .iter()
            .map(|event| match event {
                Event::ToolCallArguments { source, .. } => &*source.text,
                Event::Dropped { text, .. } | Event::Malformed { text, .. } => &*text.text,
                _ => "",
            })
            .collect()
    }

    #[test]
    fn an_object_streams_as_its_bytes_and_ends_at_its_brace() {
        let (events, taken, whole, _) = run(&[" \n{\"city\": ", "\"Paris\"}", "\n</x>"]);
        assert_eq!(
            events[0],
            Event::Dropped {
                text: Text::uncounted(" \n"),
                why: DropReason::Whitespace,
            }
        );
        assert_eq!(fragments(&events), "{\"city\": \"Paris\"}");
        assert_eq!(taken, [11, 8, 0], "nothing after the brace is the value's");
        assert!(whole);
        assert_eq!(sources(&events), " \n{\"city\": \"Paris\"}");
    }

    #[test]
    fn every_cut_takes_the_same_bytes() {
        let text = " {\"a\": [1, 2.5, \"x\\\"y\"], \"b\": null}  tail";
        let value_end = text.find("  tail").expect("the value's end");
        for cut in (1..text.len()).filter(|&cut| text.is_char_boundary(cut)) {
            let (events, taken, whole, _) = run(&[&text[..cut], &text[cut..]]);
            assert!(whole, "cut at {cut}");
            assert_eq!(taken.iter().sum::<usize>(), value_end, "cut at {cut}");
            assert_eq!(
                fragments(&events),
                text[..value_end].trim_start(),
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn a_number_is_whole_at_the_byte_after_it_or_at_the_end() {
        let (events, taken, whole, finished) = run(&["12", "5 }"]);
        assert_eq!(fragments(&events), "125");
        assert_eq!(taken, [2, 1]);
        assert!(whole && finished);
        let (_, _, whole, finished) = run(&["12"]);
        assert!(!whole, "more digits may come");
        assert!(finished, "the end of the bytes ends the number");
        let (_, _, _, finished) = run(&["1."]);
        assert!(!finished, "a number cut short is not whole");
    }

    fn said_before(events: &[Event]) -> Option<String> {
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))?;
        Some(fragments(&events[..at]))
    }

    #[test]
    fn bytes_that_break_the_prefix_are_said_to_once_and_stay_the_values_own() {
        let broke = Event::Malformed {
            text: Text::default(),
            why: MalformedReason::InvalidArguments,
        };
        let (events, taken, whole, finished) = run(&["{\"a\": trux, \"b\": 1}"]);
        assert_eq!(fragments(&events), "{\"a\": trux, \"b\": 1}");
        assert_eq!(
            said_before(&events),
            Some("{\"a\": ".to_string()),
            "the word is refused from its first letter"
        );
        assert_eq!(
            events.iter().filter(|event| *event == &broke).count(),
            1,
            "the break is said once, with no bytes: {events:#?}"
        );
        assert_eq!(taken, [19], "a broken value takes every byte");
        assert!(!whole && !finished);
        let (events, _, _, _) = run(&["{\"a\": t", "rux, \"b\": 1}"]);
        assert_eq!(fragments(&events), "{\"a\": trux, \"b\": 1}");
        assert_eq!(
            said_before(&events),
            Some("{\"a\": ".to_string()),
            "a word is held until it is decided, so the cut changes nothing"
        );
        assert_eq!(sources(&events), "{\"a\": trux, \"b\": 1}");
        let (events, _, _, finished) = run(&["[nu", "ll, tr"]);
        assert_eq!(
            fragments(&events),
            "[null, tr",
            "a literal is sent once it ends, and a word the bytes end on as the prefix it is"
        );
        assert!(!finished);
        let (events, _, whole, _) = run(&["[1}", " more"]);
        assert_eq!(fragments(&events), "[1} more");
        assert_eq!(said_before(&events), Some("[1".to_string()));
        assert!(!whole, "an array a brace cut short is not whole");
        assert_eq!(sources(&events), "[1} more");
    }

    struct HoldsN;

    impl Strings for HoldsN {
        fn holds(&self, key: &str) -> bool {
            key == "n"
        }

        fn typed(&self, _key: &str, raw: &str) -> Option<String> {
            let text: String = serde_json::from_str(raw).ok()?;
            text.parse::<i64>().ok().map(|number| number.to_string())
        }
    }

    fn held(pieces: &[&str]) -> (String, usize) {
        let mut arguments = Arguments::new(0);
        let mut out = Events::new();
        for piece in pieces {
            arguments.feed(piece, &HoldsN, &mut out);
        }
        arguments.finish(&mut out);
        let events = out.drain();
        let malformed = events
            .iter()
            .filter(|event| matches!(event, Event::Malformed { .. }))
            .count();
        (fragments(&events), malformed)
    }

    #[test]
    fn a_raw_control_character_inside_a_string_is_written_as_its_escape() {
        let text = "{\"s\": \"a\nb\", \"n\": \"5\t\"}";
        let expected = ("{\"s\": \"a\\nb\", \"n\": \"5\\t\"}".to_string(), 0);
        assert_eq!(held(&[text]), expected);
        for cut in (1..text.len()).filter(|&cut| text.is_char_boundary(cut)) {
            assert_eq!(
                held(&[&text[..cut], &text[cut..]]),
                expected,
                "cut at {cut}"
            );
        }
        let mut arguments = Arguments::new(0);
        let mut out = Events::new();
        assert_eq!(
            arguments.feed("{\"s\": \"a\nb\"} rest", &AsWritten, &mut out),
            "{\"s\": \"a\nb\"}".len(),
            "the value is whole at its brace"
        );
        assert!(arguments.whole());
        assert_eq!(fragments(&out.drain()), "{\"s\": \"a\\nb\"}");
    }

    #[test]
    fn what_a_strict_reader_refuses_is_said_to_at_the_first_such_byte_and_kept_whole() {
        for (text, expected_fragments) in [
            (
                "{\"city\": \"Paris\", \"days\": ,}",
                "{\"city\": \"Paris\", \"days\": ",
            ),
            (
                "{\"city\": \"Paris\", \"days\": 3, }",
                "{\"city\": \"Paris\", \"days\": 3, ",
            ),
            ("{\"tags\": [,,]}", "{\"tags\": ["),
            ("{\"city\": \"Pa\\yris\"}", "{\"city\": \"Pa"),
            ("{\"city\": \"\\u12G4\"}", "{\"city\": \""),
            ("{\"a\": [1}", "{\"a\": [1"),
            ("{\"n\": 1.}", "{\"n\": 1."),
            ("{\"a\":\u{a0}1}", "{\"a\":"),
            ("{\"flag\": nu}", "{\"flag\": "),
        ] {
            let whole = run(&[text]);
            let pieces: Vec<&str> = text
                .char_indices()
                .map(|(i, c)| &text[i..i + c.len_utf8()])
                .collect();
            let by_char = run(&pieces);
            for ((events, taken, fed, finished), how) in
                [(whole, "whole"), (by_char, "by the character")]
            {
                assert_eq!(fragments(&events), text, "{text:?} {how}");
                assert_eq!(
                    said_before(&events),
                    Some(expected_fragments.to_string()),
                    "{text:?} {how}"
                );
                assert_eq!(sources(&events), text, "{text:?} {how}");
                assert_eq!(
                    taken.iter().sum::<usize>(),
                    text.len(),
                    "{text:?} {how}: a broken value takes every byte"
                );
                assert!(!fed && !finished, "{text:?} {how}");
                let said: Vec<&Event> = events
                    .iter()
                    .filter(|event| matches!(event, Event::Malformed { .. }))
                    .collect();
                assert_eq!(
                    said,
                    [&Event::Malformed {
                        text: Text::default(),
                        why: MalformedReason::InvalidArguments,
                    }],
                    "{text:?} {how}: the break is said once, with no bytes"
                );
            }
        }
    }

    #[test]
    fn a_held_string_is_written_the_same_whichever_piece_breaks_the_value() {
        let text = "{\"s\": \"a\", \"n\": \"5\", x}";
        let whole = held(&[text]);
        assert_eq!(whole, ("{\"s\": \"a\", \"n\": 5, x}".to_string(), 1));
        for cut in (1..text.len()).filter(|&cut| text.is_char_boundary(cut)) {
            assert_eq!(held(&[&text[..cut], &text[cut..]]), whole, "cut at {cut}");
        }
    }

    #[test]
    fn a_value_ending_where_refused_hands_its_tail_back_once() {
        let mut arguments = Arguments::new(0).ending_where_refused();
        let mut out = Events::new();
        assert_eq!(arguments.feed("{\"a\": 1</f>\n", &AsWritten, &mut out), 12);
        assert!(arguments.refused() && arguments.over() && !arguments.whole());
        let events = out.drain();
        assert_eq!(fragments(&events), "{\"a\": 1");
        assert_eq!(
            events.last(),
            Some(&Event::Malformed {
                text: Text::default(),
                why: MalformedReason::InvalidArguments,
            }),
            "the break is said where it stands: {events:#?}"
        );
        assert_eq!(
            arguments.refused_tail(),
            Some(("</f>\n".to_string(), Some('1')))
        );
        assert_eq!(arguments.refused_tail(), None);
        assert_eq!(arguments.feed("more", &AsWritten, &mut out), 0);
        assert!(!arguments.finish(&mut out));
        assert!(
            out.drain().is_empty(),
            "the break was said with the bytes; the end adds nothing"
        );

        let mut arguments = Arguments::new(0).ending_where_refused();
        let mut out = Events::new();
        assert_eq!(arguments.feed("{\"a\": tr", &AsWritten, &mut out), 8);
        assert!(!arguments.refused(), "a word being spelled is held");
        assert_eq!(arguments.feed("uex</f>", &AsWritten, &mut out), 7);
        assert!(arguments.refused());
        assert_eq!(fragments(&out.drain()), "{\"a\": ");
        assert_eq!(
            arguments.refused_tail(),
            Some(("truex</f>".to_string(), Some(' '))),
            "the held word comes back with the tail"
        );

        let mut arguments = Arguments::new(0).ending_where_refused();
        let mut out = Events::new();
        assert_eq!(arguments.feed(" \nEND", &AsWritten, &mut out), 5);
        assert!(arguments.ended_where_refused());
        assert_eq!(fragments(&out.drain()), "");
        assert_eq!(
            arguments.refused_tail(),
            Some(("END".to_string(), Some('\n')))
        );
        let mut arguments = Arguments::new(0).ending_where_refused();
        assert_eq!(arguments.feed(" ", &AsWritten, &mut out), 1);
        assert_eq!(arguments.feed("END", &AsWritten, &mut out), 3);
        assert_eq!(
            arguments.refused_tail(),
            Some(("END".to_string(), Some(' ')))
        );
        let mut arguments = Arguments::new(0).ending_where_refused();
        assert_eq!(arguments.feed("END", &AsWritten, &mut out), 3);
        assert_eq!(arguments.refused_tail(), Some(("END".to_string(), None)));

        let mut plain = Arguments::new(0);
        let mut out = Events::new();
        assert_eq!(plain.feed("{\"a\": 1</f>", &AsWritten, &mut out), 11);
        assert!(
            plain.refused() && !plain.over() && !plain.ended_where_refused(),
            "a plain value keeps the rest as its own"
        );
        assert_eq!(plain.refused_tail(), None);
    }

    #[test]
    fn whitespace_alone_is_no_value() {
        let none = Event::Malformed {
            text: Text::default(),
            why: MalformedReason::UnterminatedRegion,
        };
        let (events, taken, whole, finished) = run(&[" \t", "\r\n"]);
        assert_eq!(taken, [2, 2]);
        assert!(!whole && !finished);
        assert!(fragments(&events).is_empty());
        assert_eq!(sources(&events), " \t\r\n");
        assert_eq!(events.last(), Some(&none), "{events:#?}");
        let (events, taken, whole, finished) = run(&[]);
        assert!(taken.is_empty() && !whole && !finished);
        assert_eq!(
            events,
            [none],
            "no byte came, and the end still says the value is none"
        );
    }

    #[test]
    fn decoded_matches_serde_json_and_borrows_unescaped_keys() {
        let reference = |key: &str| -> String {
            serde_json::from_str(&format!("\"{key}\"")).unwrap_or_else(|_| key.to_string())
        };
        let borrowed_cases = [
            "",
            "city",
            "max_tokens",
            "café",
            "計画 🌍",
            "\u{2028}\u{2029}\x7f",
            "a\nb",
            "\x00\t\r",
            "a\"b",
            r"\y",
            r"\u12G4",
            r"\u12",
            r"\",
            r"abc\",
            r"\uD800",
            r"\uDC00",
            r"\uD83D\u0041",
            "a\nb\\n",
        ];
        for key in borrowed_cases {
            let got = decoded(key);
            assert_eq!(got.as_ref(), reference(key), "{key:?}");
            assert!(
                matches!(got, Cow::Borrowed(_)) && std::ptr::eq(got.as_ref(), key),
                "expected zero-alloc Cow::Borrowed for {key:?}"
            );
        }

        let escaped_cases = [
            (r#"a\"b"#, "a\"b"),
            (r"a\\b", "a\\b"),
            (r"a\/b", "a/b"),
            (r"a\b\f\n\r\tb", "a\u{0008}\u{000c}\n\r\tb"),
            (r"\u006e", "n"),
            (r"\u0041\u00e9\u00E9", "Aéé"),
            (r"\u0000\u001f", "\x00\x1f"),
            (r"\uD83D\uDE00", "😀"),
            (r"hi \uD83C\uDF0D!", "hi 🌍!"),
        ];
        for (key, expected) in escaped_cases {
            let got = decoded(key);
            assert_eq!(got.as_ref(), expected, "{key:?}");
            assert_eq!(got.as_ref(), reference(key), "{key:?}");
            assert!(matches!(got, Cow::Owned(_)), "expected Owned for {key:?}");
        }
    }

    #[test]
    fn members_reuses_key_buffer_and_decodes_escaped_held_keys() {
        let escaped = r#"{"\u006e": "42", "city": "Paris"}"#;
        let expected = (r#"{"\u006e": 42, "city": "Paris"}"#.to_string(), 0);
        assert_eq!(held(&[escaped]), expected);
        for cut in (1..escaped.len()).filter(|&cut| escaped.is_char_boundary(cut)) {
            assert_eq!(
                held(&[&escaped[..cut], &escaped[cut..]]),
                expected,
                "cut at {cut}"
            );
        }

        let mut members = Members::default();
        let text = r#"{"long_parameter_name": "alpha", "n": "7", "x": "beta"}"#;
        let first_end = text.find(", \"n\"").expect("after first member");
        members.read(text, first_end, &HoldsN);
        assert_eq!(members.key, "long_parameter_name");
        let ptr = members.key.as_ptr();
        let cap = members.key.capacity();
        members.read(text, text.len(), &HoldsN);
        assert_eq!(members.key, "x");
        assert_eq!(members.key.as_ptr(), ptr, "self.key reuses its buffer");
        assert_eq!(members.key.capacity(), cap);
        let closed = members.take_closed(text.len());
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].2, "n");
    }
}
