//! The NFC quick check with its two per-character questions answered from
//! bitmaps over the Basic Multilingual Plane: whether the character is the
//! check's Yes, and whether its canonical combining class is zero. The
//! library's check (`unicode_normalization_alignments::is_nfc_quick`) asks
//! its perfect-hash tables both questions for every character, 15-20 ns a
//! character on text that is not ASCII (a Cyrillic prompt spent half of its
//! encode there: measured); here each is one bit of an 8 KiB bitmap (24 KiB
//! for the three) that stays in the first cache levels, and ASCII is skipped
//! eight bytes at a time. Nearly every character is Yes with combining class
//! 0, so the third bitmap holds those and the walk reads that one bit per
//! such character (the two bitmaps and a character decode per character
//! were a third of a short Cyrillic encode: measured). Characters beyond
//! ASCII come in runs (a word of Cyrillic or Arabic letters, a line of
//! ideographs or syllables), and in a run the bit is found from the
//! character's bytes as they stand, the bitmap's word from the first two
//! and the bit from the last, with no code point put together (a decode
//! and the bit read were twenty to thirty instructions a character, and
//! the walk a sixth of a warm encode of a text whose bytes are half beyond
//! ASCII: counted). The run is one loop, and its step is a constant of the
//! character's length: a step whose length is looked up for each character
//! chains two reads into every step (a table by lead byte took fewer
//! instructions and more time: measured). A character that stands alone
//! between ASCII ones (an accented letter, a quotation mark, a dash) is
//! decoded and takes the same bit by its code point: a run's set-up and
//! end cost such a character more than the decode, and natural
//! Latin-script texts read more instructions when every character started
//! a run (counted). So the first character after an ASCII one is decoded,
//! and a run starts at a character that follows another beyond ASCII.
//! The answers are the library's own,
//! read from its functions once when the tables are built, and what the
//! tables cannot settle (a Maybe, a character outside the plane) is handed
//! back to the library.

use std::borrow::Cow;

use unicode_normalization_alignments::{
    char::canonical_combining_class, is_nfc_quick, IsNormalized,
};

use super::scan::char_beyond_ascii;

/// Code points of the plane.
const PLANE: usize = 0x1_0000;
/// Words of one bitmap over the plane.
const WORDS: usize = PLANE / 64;
/// The high bit of every byte: a word of ASCII has none set.
const NON_ASCII: u64 = 0x8080_8080_8080_8080;

/// The quick check's tables for the plane; see the module documentation.
pub(super) struct NfcQuick {
    /// Characters the quick check calls Yes whose canonical combining class
    /// is zero: the one bit the walk reads for nearly every character.
    plain: Box<[u64; WORDS]>,
    /// Characters the quick check calls Yes.
    yes: Box<[u64; WORDS]>,
    /// Characters whose canonical combining class is not zero.
    marked: Box<[u64; WORDS]>,
}

/// Where the quick check stopped: `at`, the start of the character its
/// tables could not place, and `cut`, where the stretch (`super::stretches`)
/// that holds it starts at the latest: the start of the last ASCII
/// character before it, the end of the last run of ideographs before it
/// where the walk skips them, or 0 (see [`NfcQuick::walk`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unplaced {
    pub(super) cut: usize,
    pub(super) at: usize,
}

/// Why [`NfcQuick::walk`] stopped short of the end of its text, and where.
#[derive(Clone, Copy, Debug)]
enum Stop {
    /// A character the tables cannot place: the library's Maybe.
    Unplaced(Unplaced),
    /// A mark below the class of the mark before it: the library's No.
    /// Both marks lie in the stretch (`super::stretches`) that holds
    /// `at`: the order starts anew at every character of class 0, and a
    /// stretch ends at one and starts at one or at the start of the
    /// walked text.
    OutOfOrder(Unplaced),
}

/// Where the run of ASCII at `at` in `bytes` ends: the first byte at or
/// after `at` outside ASCII, or the end, by [`first_non_ascii_wide`].
fn ascii_end(bytes: &[u8], at: usize) -> usize {
    first_non_ascii_wide(&bytes[at..]).map_or(bytes.len(), |run| at + run)
}

/// The offset of the first byte of `bytes` outside ASCII, read sixteen
/// bytes at a time, then eight, then one: `super::first_non_ascii`, which
/// `super::stretches` keeps, widened for the long runs [`NfcQuick::walk`]
/// skips. Out of line: inlined into the walk, with its many live values,
/// the loop reloads its mask at every step (counted: a sixth more
/// instructions a byte).
#[inline(never)]
fn first_non_ascii_wide(bytes: &[u8]) -> Option<usize> {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    const HIGH_BITS_16: u128 = 0x8080_8080_8080_8080_8080_8080_8080_8080;
    let (blocks, _) = bytes.as_chunks::<16>();
    let at = 16
        * blocks
            .iter()
            .position(|block| u128::from_ne_bytes(*block) & HIGH_BITS_16 != 0)
            .unwrap_or(blocks.len());
    let (words, _) = bytes[at..].as_chunks::<8>();
    let at = at
        + 8 * words
            .iter()
            .position(|word| u64::from_ne_bytes(*word) & HIGH_BITS != 0)
            .unwrap_or(words.len());
    bytes[at..]
        .iter()
        .position(|byte| !byte.is_ascii())
        .map(|i| at + i)
}

/// The stretch (`super::stretches`) that holds where a walk stopped, by
/// its offsets in the walked text: `start..end`, and whether it is settled.
struct Held {
    start: usize,
    end: usize,
    settled: bool,
}

/// The stretch of `text` that holds `place`, a stop of a walk of
/// `text[from..]`: `super::stretches` from the cut (the ASCII character
/// there with the run after it, or the run the walk started at; a stretch
/// before it, settled or walked by the quick check, is placed already).
/// The next stretch starts at an ASCII character or an ideograph, where the
/// library's own walk starts afresh too: no composition or mark order
/// crosses such a boundary.
fn held(text: &str, from: usize, place: Unplaced) -> Option<Held> {
    let Unplaced { cut, at } = place;
    let base = from + cut;
    let bytes = text.as_bytes();
    debug_assert!(
        cut <= at && from + at < bytes.len() && text.is_char_boundary(base),
        "a stop is a character of the walked text, its cut a character before it"
    );
    // The stretch as `super::stretches` cuts it from the cut, read at once:
    // from the last ASCII character before the run, that character and the
    // run; from where the walk started or a run of ideographs ended, the
    // run alone; either up to its first ASCII character or ideograph. Where
    // that does not reach `at` (a run of ideographs first), the stretches
    // from the cut are walked.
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
    /// The tables, read from the library's functions for every character of
    /// the plane.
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

    /// Whether `text` is in NFC: the quick check's walk, the library's
    /// check on the one stretch that holds a character the walk cannot
    /// place, and the walk again after that stretch. Out of line: the
    /// encoder, its one caller, asks it once a text, and inlined there its
    /// code would sit in the encoder's own function for that one call.
    #[inline(never)]
    pub(super) fn is_nfc(&self, text: &str) -> bool {
        let mut from = 0;
        loop {
            match self.check(&text[from..]) {
                Ok(in_nfc) => return in_nfc,
                Err(Unplaced { cut, at }) => {
                    // The library reads the stretch that holds the character
                    // (`super::stretches` from the cut: the ASCII character
                    // there with the run after it, or the run the text
                    // starts with; a stretch before it, settled or walked by
                    // the quick check, is placed already), then the walk
                    // resumes where the next stretch starts, an ASCII
                    // character or an ideograph, where the library's own
                    // walk starts afresh too: no composition or mark order
                    // crosses such a boundary. Each step walks the text once
                    // and the library reads each such stretch once.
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

    /// The quick check of `text`: `Ok(true)` when it is in NFC, `Ok(false)`
    /// when it is not, `Err(Unplaced)` when it cannot tell, as the library's
    /// answers Yes, No and Maybe. The walk is the library's: a character
    /// whose combining class is below the one before it and not zero makes
    /// the text not NFC; the first character that is not Yes stops the walk
    /// (a Maybe, which the library settles by normalizing; its No would be
    /// No here too) and is reported with its start, `at`, and `cut`, the
    /// start of the last ASCII character before it, or 0: the text before
    /// the cut is Yes with combining class 0 throughout, an ASCII character
    /// is the second element of no composition and reorders with nothing,
    /// so the text is in NFC exactly when the text from the cut on is.
    pub(super) fn check(&self, text: &str) -> Result<bool, Unplaced> {
        let bytes = text.as_bytes();
        let mut at = 0;
        let mut cut = 0;
        let mut last = 0u8;
        while at < bytes.len() {
            if bytes[at].is_ascii() {
                // ASCII is Yes with combining class 0, every character of
                // it: a byte, then whole words of it.
                at += 1;
                while let Some(word) = bytes.get(at..at + 8) {
                    let word = word.try_into().map_err(|_| Unplaced { cut, at })?;
                    if u64::from_ne_bytes(word) & NON_ASCII != 0 {
                        break;
                    }
                    at += 8;
                }
                while at < bytes.len() && bytes[at].is_ascii() {
                    at += 1;
                }
                cut = at - 1;
                last = 0;
                if at == bytes.len() {
                    break;
                }
                // The character after the ASCII ones is decoded below, in
                // this pass. In Latin-script text it stands alone between
                // ASCII characters (an accented letter, a quotation mark, a
                // dash), and a run's set-up and end cost such a character
                // more than its decode: natural texts read more
                // instructions when every character started a run
                // (counted). Taking it here adds no test: where the walk
                // stands in its own control flow says what came before.
            } else {
                // `at` is on the lead byte of a character right after
                // another character beyond ASCII, or at the start of the
                // text (a continuation byte follows a lead byte only, and
                // the steps here are whole characters): a run. A character
                // that is Yes with combining class 0, nearly every one, is
                // one bit read from its bytes as they stand, and the step
                // to the next is a constant of its arm: no length is looked
                // up, so no character waits for a read before it. The
                // three-byte arm is first, the long runs being ideographs
                // and syllables; a character of the other length does not
                // end the run, so a text that mixes the two stays in the
                // loop.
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
            // One character by its code point: the first after an ASCII
            // character, and one a run did not take. A plain one is one bit
            // of the same table; the others take both tables and the class.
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

    /// `text` in NFC, borrowed when it is in NFC already. The quick check
    /// walks the text (see [`Self::walk`]), and at each stop takes the
    /// stretch (`super::stretches`) that holds it: a stretch with a mark out
    /// of canonical order, or one the library finds not in NFC, is written
    /// normalized, after the text since the last such stretch as it stands.
    /// The stretches, and what each normalizes to, are those of
    /// `super::normalize`'s stretch-wise path. The encoder asks it for the
    /// gaps of a text [`Self::is_nfc`] refused.
    pub(super) fn normalize<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let mut owned: Option<String> = None;
        // The text before `copied` is in `owned`, when there is one.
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

    /// The quick check of `text` as [`Self::check`] walks it: `Ok(())` when
    /// it is in NFC, else a [`Stop`] at the first character the tables
    /// cannot place (the library's Maybe) or the first mark out of
    /// canonical order (its No), with the cut before it as `check` reports
    /// it. Unlike `check`, it reads ASCII past its first two words by
    /// [`first_non_ascii_wide`] (a call is worth it on a long run only) and
    /// a run of ideographs (lead bytes E4 to E9, each of them plain) by
    /// `super::ideograph_run` without reading the table, as
    /// `super::stretches` does; the end of such a run is a cut, so a stop
    /// after it reads no ideograph again. `check` is not built on it: the
    /// encoder asks `check` of every text, and text in NFC read more
    /// instructions under this walk's skips (counted).
    #[inline(always)]
    fn walk(&self, text: &str) -> Result<(), Stop> {
        let bytes = text.as_bytes();
        let mut at = 0;
        let mut cut = 0;
        let mut last = 0u8;
        while at < bytes.len() {
            if bytes[at].is_ascii() {
                // As in `check`: a byte, then whole words of ASCII.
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
                        // A long run: the shared scan, sixteen
                        // bytes a step; a short one (a space between
                        // words) stays in this loop, which costs it no call.
                        // Two words is a tuning value: no byte depends on
                        // it, and no test pins it.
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
                // The character after the ASCII ones is decoded below, as
                // in `check`.
            } else {
                // A run, as in `check`, with runs of ideographs skipped.
                let mut rest = &bytes[at..];
                loop {
                    match rest {
                        [0xE4..=0xE9, _, _, ..] => {
                            // A run of ideographs, as `super::stretches`
                            // reads it; a stretch starts where it ends.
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
            // One character by its code point, as in `check`.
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

    /// Whether the bit that the continuation byte `last` names in the word
    /// `word` of `plain` is set. A word of the bitmap holds 64 characters,
    /// the six bits of a continuation byte: the lead byte and the first
    /// continuation byte of three name the word (the lead byte alone of
    /// two) and the last byte names the bit, so no code point is put
    /// together.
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

    use super::{ascii_end, NfcQuick, Stop, Unplaced};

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
            // Alone, the character is placed when it is the check's Yes and
            // handed back at its start when it is not.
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
            // Alone, after a letter, before one, twice over, and twice over
            // between letters (the first is decoded, the second starts a
            // run); then inside a run, after a two-byte letter and after a
            // three-byte one (of two letters behind an ASCII one the first
            // is decoded and the second starts the run), and in the middle
            // of a run that mixes the two lengths.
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
            // No ASCII at all: ideographs and kana by turns (settled and
            // unsettled stretches), the one character the tables cannot
            // place at the end; the library reads that stretch alone.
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

    /// That the quick normalizer gives the library's NFC of `text`, borrowed
    /// exactly when nothing changed, and that its walk answers as the check
    /// does (Yes, No, or Maybe at the same character; the cuts may differ,
    /// the walk has more of them); returns whether the text changed.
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
        // A byte beyond ASCII at each place of three blocks of sixteen, or
        // none, read from each start: either side of every word and block
        // boundary.
        for len in 0..48usize {
            for stop in (0..len).map(Some).chain([None]) {
                let mut bytes = vec![b'a'; len];
                if let Some(stop) = stop {
                    bytes[stop] = 0xC3;
                }
                for start in 0..len {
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

    #[test]
    fn the_normalizer_agrees_with_the_library_on_every_scalar_value() {
        let quick = NfcQuick::read();
        for code in 0x80..0x11_0000u32 {
            let Some(ch) = char::from_u32(code) else {
                continue;
            };
            // Alone, after a letter, twice over between letters, after a
            // base letter and between marks out of order; within the plane
            // also in runs of both lengths, and twice with a long stretch
            // of ASCII and one of ideographs between (the stretches the
            // walk skips by its scans). Beyond the plane the first five,
            // where the walk asks the library of each character.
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
        // After a fix, a long run of each kind of text the walk skips or
        // reads: ASCII, ideographs, both, and runs that are neither.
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
        // Both kinds are read: texts the normalizer writes and texts it
        // borrows.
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
            // A mark after a letter: the library's Maybe, read from the last
            // ASCII character before it.
            ("x\u{301}", Err(Unplaced { cut: 0, at: 1 })),
            ("e\u{301}", Err(Unplaced { cut: 0, at: 1 })),
            ("abc d\u{301}", Err(Unplaced { cut: 4, at: 5 })),
            ("漢字 e\u{301}", Err(Unplaced { cut: 7, at: 8 })),
            ("\u{1100}\u{1161}", Err(Unplaced { cut: 0, at: 3 })),
            ("中文\u{1100}\u{1161}", Err(Unplaced { cut: 0, at: 9 })),
            ("a\u{301}\u{323}", Err(Unplaced { cut: 0, at: 1 })),
            // A mark, an ideograph placed by its bit, a mark of a lower
            // class: the ideograph starts the order anew.
            ("ก\u{E48}漢\u{E38}", Ok(true)),
            // A word of Arabic letters, two bytes each, is a run the walk
            // places a bit a letter: the run ends at a blank, at marks in
            // canonical order, at marks out of it (the library's No) and
            // at a mark the library calls Maybe.
            (
                "\u{633}\u{644}\u{627}\u{645} \u{639}\u{644}\u{64A}\u{643}\u{645}",
                Ok(true),
            ),
            ("\u{633}\u{644}\u{64E}\u{650}\u{627}\u{645}", Ok(true)),
            ("\u{633}\u{644}\u{650}\u{64E}\u{627}\u{645}", Ok(false)),
            ("\u{644}\u{627}\u{653}", Err(Unplaced { cut: 0, at: 4 })),
            // Marks out of canonical order: the library's No.
            ("ก\u{E48}\u{E38}", Ok(false)),
            ("1234567ก\u{E48}\u{E38}", Ok(false)),
            ("漢字ก\u{E48}\u{E38}", Ok(false)),
            // Single characters between ASCII ones, each decoded: an
            // accented letter, a dash.
            ("caf\u{E9} \u{2014} na\u{EF}ve", Ok(true)),
            // A run that mixes two-byte and three-byte letters is one run;
            // marks out of order after it are the library's No, and a mark
            // after an ASCII letter behind it is reported from that letter.
            ("\u{436}\u{3042}\u{436}\u{3042}", Ok(true)),
            ("\u{436}\u{3042}\u{E48}\u{E38}", Ok(false)),
            ("a\u{436}\u{3042}x\u{301}", Err(Unplaced { cut: 6, at: 7 })),
        ] {
            assert_eq!(quick.check(text), expected, "{text:?}");
            assert_eq!(quick.is_nfc(text), library_is_nfc(text), "{text:?}");
        }
    }
}
