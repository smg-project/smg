//! The NFC quick check, answering per character from bitmaps over the Basic Multilingual Plane;
//! what the tables cannot settle (a Maybe, a character outside the plane) goes to the library.

use std::borrow::Cow;

use unicode_normalization_alignments::{
    char::canonical_combining_class, is_nfc_quick, IsNormalized,
};

use super::scan::char_beyond_ascii;

const PLANE: usize = 0x1_0000;
const WORDS: usize = PLANE / 64;
const NON_ASCII: u64 = 0x8080_8080_8080_8080;

pub(super) struct NfcQuick {
    plain: Box<[u64; WORDS]>,
    yes: Box<[u64; WORDS]>,
    marked: Box<[u64; WORDS]>,
}

/// `at` is the start of the character the tables could not place; `cut` is where the stretch
/// (`super::stretches`) holding it starts at the latest, or 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unplaced {
    pub(super) cut: usize,
    pub(super) at: usize,
}

#[derive(Clone, Copy, Debug)]
enum Stop {
    Unplaced(Unplaced),
    /// Both marks lie in the stretch that holds `at`: the order starts anew at every character of
    /// class 0.
    OutOfOrder(Unplaced),
}

fn ascii_end(bytes: &[u8], at: usize) -> usize {
    bytes
        .get(at..)
        .and_then(first_non_ascii_wide)
        .map_or(bytes.len(), |run| at + run)
}

/// Inlined into `check` to avoid call setup on short and 64-byte failing runs; `walk` calls
/// `first_non_ascii_wide` out of line.
#[inline(always)]
fn first_non_ascii_chunked(bytes: &[u8]) -> Option<usize> {
    let (chunks, mut rest) = bytes.as_chunks::<64>();
    let mut at = 0;
    for chunk in chunks {
        if !chunk.is_ascii() {
            rest = chunk;
            break;
        }
        at += 64;
    }
    let (words, tail) = rest.as_chunks::<8>();
    for word in words {
        let high = u64::from_le_bytes(*word) & NON_ASCII;
        if high != 0 {
            return Some(at + (high.trailing_zeros() as usize) / 8);
        }
        at += 8;
    }
    tail.iter()
        .position(|byte| !byte.is_ascii())
        .map(|i| at + i)
}

/// Out of line: inlined into the walk, the loop reloads its mask at every step.
#[inline(never)]
fn first_non_ascii_wide(bytes: &[u8]) -> Option<usize> {
    first_non_ascii_chunked(bytes)
}

struct Held {
    start: usize,
    end: usize,
    settled: bool,
}

/// A stretch starts at an ASCII character or an ideograph, where the library's walk starts afresh
/// too: no composition or mark order crosses such a boundary.
fn held(text: &str, from: usize, place: Unplaced) -> Option<Held> {
    let Unplaced { cut, at } = place;
    let base = from + cut;
    let bytes = text.as_bytes();
    debug_assert!(
        cut <= at && from + at < bytes.len() && text.is_char_boundary(base),
        "a stop is a character of the walked text, its cut a character before it"
    );
    let end = match bytes[base] {
        byte if byte.is_ascii() => base + 1 + super::checked_run(&bytes[base + 1..]),
        _ => base + super::checked_run(&bytes[base..]),
    };
    if end > from + at {
        return Some(Held {
            start: base,
            end,
            settled: false,
        });
    }
    super::stretches(&text[base..])
        .find(|(start, stretch, _)| start + stretch.len() > at - cut)
        .map(|(start, stretch, settled)| Held {
            start: base + start,
            end: base + start + stretch.len(),
            settled,
        })
}

impl Stop {
    /// Where the walk stopped, and whether the text is out of NFC there
    /// whatever the library would say of the stretch.
    fn place(self) -> (Unplaced, bool) {
        match self {
            Self::Unplaced(place) => (place, false),
            Self::OutOfOrder(place) => (place, true),
        }
    }
}

impl NfcQuick {
    pub(super) fn read() -> Self {
        let mut plain = Box::new([0u64; WORDS]);
        let mut yes = Box::new([0u64; WORDS]);
        let mut marked = Box::new([0u64; WORDS]);
        for code in 0..PLANE as u32 {
            let Some(ch) = char::from_u32(code) else {
                continue;
            };
            let (word, bit) = (code as usize / 64, 1u64 << (code % 64));
            let is_yes = is_nfc_quick(std::iter::once(ch)) == IsNormalized::Yes;
            let is_marked = canonical_combining_class(ch) != 0;
            if is_yes {
                yes[word] |= bit;
            }
            if is_marked {
                marked[word] |= bit;
            }
            if is_yes && !is_marked {
                plain[word] |= bit;
            }
        }
        Self { plain, yes, marked }
    }

    #[inline(never)]
    pub(super) fn is_nfc(&self, text: &str) -> bool {
        let mut from = 0;
        loop {
            match self.check(&text[from..]) {
                Ok(in_nfc) => return in_nfc,
                Err(Unplaced { cut, at }) => {
                    let rest = &text[from + cut..];
                    let held = at - cut;
                    let Some((start, stretch, settled)) = super::stretches(rest)
                        .find(|(start, stretch, _)| start + stretch.len() > held)
                    else {
                        return true;
                    };
                    if !settled && !unicode_normalization_alignments::is_nfc(stretch) {
                        return false;
                    }
                    from += cut + start + stretch.len();
                }
            }
        }
    }

    /// `Ok(true)` when `text` is in NFC, `Ok(false)` when not, `Err(Unplaced)` when it cannot tell,
    /// as the library's Yes, No and Maybe; the text is in NFC exactly when the text from the cut on
    /// is.
    pub(super) fn check(&self, text: &str) -> Result<bool, Unplaced> {
        let bytes = text.as_bytes();
        let mut at = 0;
        let mut cut = 0;
        let mut last = 0u8;
        while at < bytes.len() {
            if bytes[at].is_ascii() {
                at += 1;
                if let Some(first8) = bytes.get(at..).and_then(<[u8]>::first_chunk::<8>) {
                    if u64::from_le_bytes(*first8) & NON_ASCII == 0 {
                        at += 8;
                        at = bytes
                            .get(at..)
                            .and_then(first_non_ascii_chunked)
                            .map_or(bytes.len(), |run| at + run);
                    }
                }
                while bytes.get(at).is_some_and(u8::is_ascii) {
                    at += 1;
                }
                cut = at - 1;
                last = 0;
                if at == bytes.len() {
                    break;
                }
            } else {
                // `at` is on a lead byte right after another character beyond ASCII, or at the text
                // start; each arm's step is a constant so no character waits for a length lookup.
                let mut rest = &bytes[at..];
                loop {
                    match rest {
                        [lead @ 0xE0..=0xEF, second, third, tail @ ..] => {
                            let word = (usize::from(lead & 0x0F) << 6) | usize::from(second & 0x3F);
                            if !self.plain_bit(word, *third) {
                                break;
                            }
                            rest = tail;
                        }
                        [lead @ 0xC2..=0xDF, second, tail @ ..] => {
                            if !self.plain_bit(usize::from(lead & 0x1F), *second) {
                                break;
                            }
                            rest = tail;
                        }
                        _ => break,
                    }
                }
                let run = bytes.len() - rest.len();
                if run != at {
                    at = run;
                    last = 0;
                    continue;
                }
            }
            let lead = bytes[at];
            let (code, len) = char_beyond_ascii(bytes, at, lead);
            at += len;
            let code = code as usize;
            if code < PLANE && Self::bit(&self.plain, code) {
                last = 0;
                continue;
            }
            let ch = char::from_u32(code as u32).ok_or(Unplaced { cut, at: at - len })?;
            let (yes, marked) = if code < PLANE {
                (Self::bit(&self.yes, code), Self::bit(&self.marked, code))
            } else {
                (
                    is_nfc_quick(std::iter::once(ch)) == IsNormalized::Yes,
                    canonical_combining_class(ch) != 0,
                )
            };
            let class = if marked {
                canonical_combining_class(ch)
            } else {
                0
            };
            if last > class && class != 0 {
                return Ok(false);
            }
            if !yes {
                return Err(Unplaced { cut, at: at - len });
            }
            last = class;
        }
        Ok(true)
    }

    pub(super) fn normalize<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let mut owned: Option<String> = None;
        let mut copied = 0;
        let mut from = 0;
        while let Err(stop) = self.walk(&text[from..]) {
            let (place, out_of_order) = stop.place();
            let Some(Held {
                start,
                end,
                settled,
            }) = held(text, from, place)
            else {
                break;
            };
            let stretch = &text[start..end];
            if out_of_order || (!settled && !unicode_normalization_alignments::is_nfc(stretch)) {
                let out = owned
                    .get_or_insert_with(|| String::with_capacity(super::normalized_capacity(text)));
                out.push_str(&text[copied..start]);
                super::Normalizer::Nfc.normalize_into(stretch, out);
                copied = end;
            }
            if end == text.len() {
                break;
            }
            from = end;
        }
        match owned {
            Some(mut out) => {
                out.push_str(&text[copied..]);
                Cow::Owned(out)
            }
            None => Cow::Borrowed(text),
        }
    }

    /// `check` is not built on this walk: text in NFC reads more instructions under this walk's
    /// skips.
    #[inline(always)]
    fn walk(&self, text: &str) -> Result<(), Stop> {
        let bytes = text.as_bytes();
        let mut at = 0;
        let mut cut = 0;
        let mut last = 0u8;
        while at < bytes.len() {
            if bytes[at].is_ascii() {
                at += 1;
                let mut words = 0;
                while let Some(word) = bytes.get(at..at + 8) {
                    let word = word
                        .try_into()
                        .map_err(|_| Stop::Unplaced(Unplaced { cut, at }))?;
                    if u64::from_ne_bytes(word) & NON_ASCII != 0 {
                        break;
                    }
                    at += 8;
                    words += 1;
                    if words == 2 {
                        // Two words is a tuning value: no byte depends on it, and no test pins it.
                        at = ascii_end(bytes, at);
                        break;
                    }
                }
                while at < bytes.len() && bytes[at].is_ascii() {
                    at += 1;
                }
                cut = at - 1;
                last = 0;
                if at == bytes.len() {
                    break;
                }
            } else {
                let mut rest = &bytes[at..];
                loop {
                    match rest {
                        [0xE4..=0xE9, _, _, ..] => {
                            rest = &rest[super::ideograph_run(rest)..];
                            cut = bytes.len() - rest.len();
                        }
                        [lead @ 0xE0..=0xEF, second, third, tail @ ..] => {
                            let word = (usize::from(lead & 0x0F) << 6) | usize::from(second & 0x3F);
                            if !self.plain_bit(word, *third) {
                                break;
                            }
                            rest = tail;
                        }
                        [lead @ 0xC2..=0xDF, second, tail @ ..] => {
                            if !self.plain_bit(usize::from(lead & 0x1F), *second) {
                                break;
                            }
                            rest = tail;
                        }
                        _ => break,
                    }
                }
                let run = bytes.len() - rest.len();
                if run != at {
                    at = run;
                    last = 0;
                    continue;
                }
            }
            let lead = bytes[at];
            let (code, len) = char_beyond_ascii(bytes, at, lead);
            at += len;
            let code = code as usize;
            if code < PLANE && Self::bit(&self.plain, code) {
                last = 0;
                continue;
            }
            let ch = char::from_u32(code as u32)
                .ok_or(Stop::Unplaced(Unplaced { cut, at: at - len }))?;
            let (yes, marked) = if code < PLANE {
                (Self::bit(&self.yes, code), Self::bit(&self.marked, code))
            } else {
                (
                    is_nfc_quick(std::iter::once(ch)) == IsNormalized::Yes,
                    canonical_combining_class(ch) != 0,
                )
            };
            let class = if marked {
                canonical_combining_class(ch)
            } else {
                0
            };
            if last > class && class != 0 {
                return Err(Stop::OutOfOrder(Unplaced { cut, at: at - len }));
            }
            if !yes {
                return Err(Stop::Unplaced(Unplaced { cut, at: at - len }));
            }
            last = class;
        }
        Ok(())
    }

    #[inline(always)]
    fn plain_bit(&self, word: usize, last: u8) -> bool {
        (self.plain[word & (WORDS - 1)] >> (last & 0x3F)) & 1 != 0
    }

    #[inline(always)]
    fn bit(table: &[u64; WORDS], code: usize) -> bool {
        (table[(code / 64) & (WORDS - 1)] >> (code % 64)) & 1 != 0
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use unicode_normalization_alignments::{
        char::canonical_combining_class, is_nfc as library_is_nfc, is_nfc_quick, IsNormalized,
        UnicodeNormalization,
    };

    use super::{ascii_end, char_beyond_ascii, NfcQuick, Stop, Unplaced, PLANE};

    #[test]
    fn the_tables_are_the_librarys_answers_for_every_character_of_the_plane() {
        let quick = NfcQuick::read();
        let (mut yes, mut marked) = (0, 0);
        for code in 0..0x1_0000u32 {
            let Some(ch) = char::from_u32(code) else {
                continue;
            };
            let is_yes = is_nfc_quick(std::iter::once(ch)) == IsNormalized::Yes;
            let is_marked = canonical_combining_class(ch) != 0;
            assert_eq!(
                NfcQuick::bit(&quick.yes, code as usize),
                is_yes,
                "U+{code:04X}"
            );
            assert_eq!(
                NfcQuick::bit(&quick.marked, code as usize),
                is_marked,
                "U+{code:04X}"
            );
            assert_eq!(
                NfcQuick::bit(&quick.plain, code as usize),
                is_yes && !is_marked,
                "U+{code:04X}"
            );
            yes += usize::from(is_yes);
            marked += usize::from(is_marked);
        }
        // The plane less the surrogates is 63,488 characters; the marks are
        // a few hundred of them, the Maybes and Nos about a thousand.
        assert!((61_000..63_000).contains(&yes), "{yes}");
        assert!((500..1_000).contains(&marked), "{marked}");
    }

    #[test]
    fn the_walk_agrees_with_the_library_on_every_character_of_the_plane() {
        let quick = NfcQuick::read();
        for code in 0x80..0x1_0000u32 {
            let Some(ch) = char::from_u32(code) else {
                continue;
            };
            let alone = if is_nfc_quick(std::iter::once(ch)) == IsNormalized::Yes {
                Ok(true)
            } else {
                Err(Unplaced { cut: 0, at: 0 })
            };
            assert_eq!(
                quick.check(ch.encode_utf8(&mut [0; 4])),
                alone,
                "U+{code:04X}"
            );
            for text in [
                format!("{ch}"),
                format!("a{ch}"),
                format!("{ch}a"),
                format!("{ch}{ch}"),
                format!("a{ch}{ch}a"),
                format!("a\u{436}\u{436}{ch}\u{3042}"),
                format!("a\u{3042}\u{3042}{ch}\u{436}"),
                format!("\u{436}\u{3042}{ch}\u{436}\u{3042}a"),
            ] {
                assert_eq!(quick.is_nfc(&text), library_is_nfc(&text), "{text:?}");
            }
        }
    }

    #[test]
    fn the_walk_resumes_after_each_stretch_the_library_settles() {
        let quick = NfcQuick::read();
        let plain = "plain ascii, eight bytes and more of it ".repeat(40);
        for text in [
            format!("x\u{301}{plain}x\u{301}{plain}x\u{301}"),
            format!("x\u{301}{plain}e\u{301}{plain}"),
            format!("e\u{301}{plain}x\u{301}"),
            format!("{plain}x\u{301}{plain}"),
            "漢字x\u{301}漢字x\u{301}".to_string(),
            "\u{1100}\u{1161} abc \u{1100}\u{1161}".to_string(),
            format!("ก\u{E38}\u{E48}{plain}ก\u{E48}\u{E38}"),
            format!("{plain}x\u{301}"),
            format!("{}か\u{3099}", "漢字かな".repeat(300)),
            format!("{}\u{301}", "かな漢字".repeat(300)),
            format!(
                "{}\u{1100}\u{1161}{}",
                "漢字".repeat(200),
                "かな".repeat(200)
            ),
        ] {
            assert_eq!(quick.is_nfc(&text), library_is_nfc(&text), "{text:?}");
        }
    }

    #[test]
    fn the_walk_agrees_with_the_library_on_random_mixes_of_marks_and_starters() {
        const PIECES: [&str; 26] = [
            "a",
            " ",
            "x",
            "e",
            "\u{E9}",
            "\u{301}",
            "\u{300}",
            "\u{323}",
            "\u{338}",
            "\u{344}",
            "\u{E38}",
            "\u{E48}",
            "\u{E01}",
            "\u{1100}",
            "\u{1161}",
            "\u{11A8}",
            "\u{AC00}",
            "\u{F73}",
            "\u{41F}",
            "\u{6F22}",
            "\u{5B57}",
            "\u{4E2D}",
            "\u{1F642}",
            "\u{3B1}",
            "plain ascii, eight bytes and more of it ",
            "\u{6F22}\u{5B57}\u{6F22}",
        ];
        let quick = NfcQuick::read();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut text = String::new();
        for _ in 0..20_000 {
            text.clear();
            let pieces = 1 + (next() % 24) as usize;
            for _ in 0..pieces {
                text.push_str(PIECES[(next() % PIECES.len() as u64) as usize]);
            }
            assert_eq!(quick.is_nfc(&text), library_is_nfc(&text), "{text:?}");
        }
    }

    fn assert_normalizes_as_the_library(quick: &NfcQuick, text: &str) -> bool {
        let (check, walk) = (quick.check(text), quick.walk(text));
        let agree = match (check, walk) {
            (Ok(true), Ok(())) | (Ok(false), Err(Stop::OutOfOrder(_))) => true,
            (Err(check), Err(Stop::Unplaced(walk))) => check.at == walk.at,
            _ => false,
        };
        assert!(agree, "{text:?}: check {check:?}, walk {walk:?}");
        let expected: String = text.nfc().map(|(ch, _)| ch).collect();
        let normalized = quick.normalize(text);
        assert_eq!(normalized.as_ref(), expected, "{text:?}");
        assert_eq!(
            matches!(normalized, Cow::Borrowed(_)),
            text == expected,
            "{text:?}: borrowed only when nothing changed"
        );
        text != expected
    }

    #[test]
    fn the_ascii_end_is_the_first_byte_beyond_ascii_from_where_it_starts() {
        for len in (0..48usize).chain([63, 64, 65, 71, 72, 73, 127, 128, 129, 140]) {
            for stop in (0..len).map(Some).chain([None]) {
                let mut bytes = vec![b'a'; len];
                if let Some(stop) = stop {
                    bytes[stop] = 0xC3;
                }
                let starts: Vec<usize> = if len <= 48 {
                    (0..len).collect()
                } else {
                    [0, 1, 7, 8, 9, 63, 64, 65, 72, 127, 128]
                        .into_iter()
                        .filter(|&s| s < len)
                        .collect()
                };
                for start in starts {
                    let want = (start..len).find(|&i| !bytes[i].is_ascii()).unwrap_or(len);
                    assert_eq!(
                        ascii_end(&bytes, start),
                        want,
                        "{len} bytes, {stop:?}, from {start}"
                    );
                }
            }
        }
    }

    fn check_scalar_reference(quick: &NfcQuick, text: &str) -> Result<bool, Unplaced> {
        let bytes = text.as_bytes();
        let mut at = 0;
        let mut cut = 0;
        let mut last = 0u8;
        while at < bytes.len() {
            if bytes[at].is_ascii() {
                while at < bytes.len() && bytes[at].is_ascii() {
                    at += 1;
                }
                cut = at - 1;
                last = 0;
                if at == bytes.len() {
                    break;
                }
            }
            let lead = bytes[at];
            let (code, len) = char_beyond_ascii(bytes, at, lead);
            at += len;
            let code = code as usize;
            if code < PLANE && NfcQuick::bit(&quick.plain, code) {
                last = 0;
                continue;
            }
            let ch = char::from_u32(code as u32).ok_or(Unplaced { cut, at: at - len })?;
            let (yes, marked) = if code < PLANE {
                (
                    NfcQuick::bit(&quick.yes, code),
                    NfcQuick::bit(&quick.marked, code),
                )
            } else {
                (
                    is_nfc_quick(std::iter::once(ch)) == IsNormalized::Yes,
                    canonical_combining_class(ch) != 0,
                )
            };
            let class = if marked {
                canonical_combining_class(ch)
            } else {
                0
            };
            if last > class && class != 0 {
                return Ok(false);
            }
            if !yes {
                return Err(Unplaced { cut, at: at - len });
            }
            last = class;
        }
        Ok(true)
    }

    #[test]
    fn check_matches_scalar_reference_across_chunk_boundaries_and_word_lanes() {
        let quick = NfcQuick::read();
        for len in [0usize, 7, 8, 9, 63, 64, 65, 71, 72, 73, 127, 128, 129, 200] {
            let pure = "a".repeat(len);
            assert_eq!(quick.check(&pure), Ok(true), "pure ASCII len={len}");
            assert_eq!(
                quick.check(&pure),
                check_scalar_reference(&quick, &pure),
                "pure ASCII ref len={len}"
            );
        }
        for pos in [
            0usize, 1, 7, 8, 9, 16, 24, 32, 40, 48, 56, 63, 64, 65, 71, 72, 73, 80, 81, 82, 127,
            128, 129, 144, 145, 146,
        ] {
            let tail = 160usize.saturating_sub(pos);
            let combining = format!("{}\u{0301}{}", "a".repeat(pos), "b".repeat(tail));
            let expected = if pos == 0 {
                Err(Unplaced { cut: 0, at: 0 })
            } else {
                Err(Unplaced {
                    cut: pos - 1,
                    at: pos,
                })
            };
            assert_eq!(quick.check(&combining), expected, "combining at pos={pos}");
            assert_eq!(
                quick.check(&combining),
                check_scalar_reference(&quick, &combining),
                "combining ref pos={pos}"
            );
            assert_normalizes_as_the_library(&quick, &combining);
            let precomposed = format!("{}\u{00E9}{}", "a".repeat(pos), "b".repeat(tail));
            assert_eq!(
                quick.check(&precomposed),
                Ok(true),
                "precomposed at pos={pos}"
            );
            let out_of_order = format!(
                "{}\u{0E01}\u{0E48}\u{0E38}{}",
                "a".repeat(pos),
                "b".repeat(tail)
            );
            assert_eq!(
                quick.check(&out_of_order),
                Ok(false),
                "out-of-order at pos={pos}"
            );
        }
        for lane in 0..8usize {
            let pos = 9 + lane * 8 + 3;
            let s = format!("{}\u{0301}{}", "a".repeat(pos), "b".repeat(80));
            assert_eq!(
                quick.check(&s),
                Err(Unplaced {
                    cut: pos - 1,
                    at: pos
                }),
                "chunk word lane={lane} pos={pos}"
            );
        }
        let mut seed = 0x51A7_992B_3C4D_E801u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let marks = [
            "\u{0301}",
            "\u{00E9}",
            "\u{0E01}\u{0E48}\u{0E38}",
            "\u{1100}\u{1161}",
            "漢",
        ];
        let mut buf = String::with_capacity(256);
        for case in 0..10_000usize {
            buf.clear();
            let segs = 1 + (next() % 3) as usize;
            for _ in 0..segs {
                let run = match next() % 6 {
                    0 => (next() % 12) as usize,
                    1 => 60 + (next() % 16) as usize,
                    2 => 124 + (next() % 12) as usize,
                    _ => (next() % 80) as usize,
                };
                for _ in 0..run {
                    buf.push(b'a' as char);
                }
                if next() % 3 != 0 {
                    buf.push_str(marks[(next() as usize) % marks.len()]);
                }
            }
            assert_eq!(
                quick.check(&buf),
                check_scalar_reference(&quick, &buf),
                "case={case} len={}",
                buf.len()
            );
        }
    }

    #[test]
    fn the_normalizer_agrees_with_the_library_on_every_scalar_value() {
        let quick = NfcQuick::read();
        for code in 0x80..0x11_0000u32 {
            let Some(ch) = char::from_u32(code) else {
                continue;
            };
            for text in [
                format!("{ch}"),
                format!("a{ch}"),
                format!("a{ch}{ch}a"),
                format!("e{ch}\u{301}"),
                format!("a\u{323}{ch}\u{301}x"),
            ] {
                assert_normalizes_as_the_library(&quick, &text);
            }
            if code >= 0x1_0000 {
                continue;
            }
            for text in [
                format!("\u{915}\u{94D}{ch}\u{93C}"),
                format!("a\u{436}\u{436}{ch}\u{3042}"),
                format!("a\u{3042}\u{3042}{ch}\u{436}"),
                format!(
                    "{ch}{}{ch}\u{301}{}{ch}",
                    "plain ascii ".repeat(4),
                    "漢字".repeat(8)
                ),
            ] {
                assert_normalizes_as_the_library(&quick, &text);
            }
        }
    }

    #[test]
    fn the_normalizer_agrees_with_the_library_before_between_and_after_fixes() {
        let quick = NfcQuick::read();
        let plain = "plain ascii, eight bytes and more of it ".repeat(40);
        let after: Vec<String> = [
            plain.clone(),
            "漢字".repeat(300),
            format!("{}{plain}", "漢字".repeat(30)),
            "caf\u{E9} r\u{E9}sum\u{E9} ".repeat(60),
            "\u{436}\u{438}\u{437}\u{43D}\u{44C} ".repeat(60),
            "\u{D55C}\u{AD6D}\u{C5B4}".repeat(100),
            "\u{1F600}\u{1F680} ".repeat(100),
            "\u{6F22}a\u{436}\u{D55C}\u{1F600}\u{E9} ".repeat(60),
        ]
        .into_iter()
        .flat_map(|run| {
            [
                format!("e\u{301}{run}"),
                format!("e\u{301}{run}e\u{301}{run}"),
            ]
        })
        .collect();
        let fixed = [
            String::new(),
            plain.clone(),
            format!("{plain}x\u{301}{plain}"),
            format!("e\u{301}{plain}e\u{301}{plain}e\u{301}"),
            format!("\u{915}\u{94D}\u{93C} {plain}\u{95C}{plain}\u{646}\u{651}\u{64E}"),
            format!("ก\u{E48}\u{E38}{plain}ก\u{E38}\u{E48}{plain}ก\u{E48}\u{E38}"),
            format!("{}か\u{3099}{}", "漢字かな".repeat(300), "漢字".repeat(300)),
            format!("\u{1100}\u{1161}{}\u{1100}\u{1161}", "漢字".repeat(200)),
            format!("{}\u{E48}\u{E38}{plain}", "\u{436}".repeat(300)),
            format!("{plain}a\u{323}\u{301}"),
            "\u{301}\u{301}\u{323}".to_string(),
        ];
        for text in &after {
            assert!(
                assert_normalizes_as_the_library(&quick, text),
                "{text:?} holds a fix"
            );
        }
        for text in &fixed {
            assert_normalizes_as_the_library(&quick, text);
        }
    }

    #[test]
    fn the_normalizer_agrees_with_the_library_on_random_mixes_of_marks_and_starters() {
        const PIECES: [&str; 22] = [
            "a",
            " ",
            "e",
            "\u{E9}",
            "\u{301}",
            "\u{323}",
            "\u{338}",
            "\u{344}",
            "\u{E38}",
            "\u{E48}",
            "\u{E01}",
            "\u{915}",
            "\u{94D}",
            "\u{93C}",
            "\u{95C}",
            "\u{1100}",
            "\u{1161}",
            "\u{AC00}",
            "\u{F73}",
            "\u{6F22}\u{5B57}",
            "\u{3099}",
            "plain ascii, eight bytes and more of it ",
        ];
        let quick = NfcQuick::read();
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut text = String::new();
        let mut changed = 0;
        for _ in 0..20_000 {
            text.clear();
            let pieces = 1 + (next() % 32) as usize;
            for _ in 0..pieces {
                text.push_str(PIECES[(next() % PIECES.len() as u64) as usize]);
            }
            changed += usize::from(assert_normalizes_as_the_library(&quick, &text));
        }
        assert!(
            (2_000..18_000).contains(&changed),
            "{changed} of 20,000 changed"
        );
    }

    #[test]
    fn the_check_answers_what_the_library_answers_and_tells_when_it_cannot() {
        let quick = NfcQuick::read();
        for (text, expected) in [
            ("", Ok(true)),
            ("plain ascii, eight bytes and more of it", Ok(true)),
            ("привет мир", Ok(true)),
            ("中文 and 漢字", Ok(true)),
            ("が", Ok(true)),
            ("\u{AC00}\u{AC01}", Ok(true)),
            ("ก\u{E38}\u{E48}", Ok(true)),
            ("🙂 and 🇫🇷", Ok(true)),
            ("x\u{301}", Err(Unplaced { cut: 0, at: 1 })),
            ("e\u{301}", Err(Unplaced { cut: 0, at: 1 })),
            ("abc d\u{301}", Err(Unplaced { cut: 4, at: 5 })),
            ("漢字 e\u{301}", Err(Unplaced { cut: 7, at: 8 })),
            ("\u{1100}\u{1161}", Err(Unplaced { cut: 0, at: 3 })),
            ("中文\u{1100}\u{1161}", Err(Unplaced { cut: 0, at: 9 })),
            ("a\u{301}\u{323}", Err(Unplaced { cut: 0, at: 1 })),
            ("ก\u{E48}漢\u{E38}", Ok(true)),
            (
                "\u{633}\u{644}\u{627}\u{645} \u{639}\u{644}\u{64A}\u{643}\u{645}",
                Ok(true),
            ),
            ("\u{633}\u{644}\u{64E}\u{650}\u{627}\u{645}", Ok(true)),
            ("\u{633}\u{644}\u{650}\u{64E}\u{627}\u{645}", Ok(false)),
            ("\u{644}\u{627}\u{653}", Err(Unplaced { cut: 0, at: 4 })),
            ("ก\u{E48}\u{E38}", Ok(false)),
            ("1234567ก\u{E48}\u{E38}", Ok(false)),
            ("漢字ก\u{E48}\u{E38}", Ok(false)),
            ("caf\u{E9} \u{2014} na\u{EF}ve", Ok(true)),
            // A run that mixes two-byte and three-byte letters is one run; marks out of order
            // after it are the library's No, and a mark after an ASCII letter behind it is
            // reported from that letter.
            ("\u{436}\u{3042}\u{436}\u{3042}", Ok(true)),
            ("\u{436}\u{3042}\u{E48}\u{E38}", Ok(false)),
            ("a\u{436}\u{3042}x\u{301}", Err(Unplaced { cut: 6, at: 7 })),
        ] {
            assert_eq!(quick.check(text), expected, "{text:?}");
            assert_eq!(quick.is_nfc(text), library_is_nfc(text), "{text:?}");
        }
    }
}
