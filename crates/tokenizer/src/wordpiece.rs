//! Direct encoder for WordPiece tokenizers of the common shape; it declines every other
//! configuration with a reason, and a declined tokenizer encodes in `tokenizers`.

mod classes;
mod known;

#[cfg(test)]
use std::cell::{Cell, RefCell};

use serde_json::Value;
use tokenizers::{
    models::{wordpiece::WordPiece, ModelWrapper},
    normalizers::NormalizerWrapper,
    pre_tokenizers::PreTokenizerWrapper,
    tokenizer::{Encoding, Model, Token},
};
use unicode_normalization_alignments::{char::decompose_canonical, UnicodeNormalization};

use crate::{
    encode_path::Declined,
    native::ShortVocab,
    word_cache::{ModelView, ReadBpe, TokenizerOf},
};

#[derive(Clone, Copy)]
struct Rules {
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ascii {
    Letter(u8),
    Space,
    Punctuation,
    Removed,
    Added,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Work {
    table_reads: usize,
    general_runs: usize,
}

#[cfg(test)]
thread_local! {
    static WORK: Cell<Work> = const { Cell::new(Work { table_reads: 0, general_runs: 0 }) };
}

#[cfg(test)]
thread_local! {
    static ENDED_WORDS: RefCell<Option<String>> = const { RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    static BUILT_UNICODE: Cell<Option<known::Unicode>> = const { Cell::new(None) };
}

#[cfg(test)]
fn record_ended_word(word: &str) -> bool {
    ENDED_WORDS
        .with_borrow_mut(|words| {
            words.as_mut().map(|words| {
                words.push('\n');
                words.push_str(word);
            })
        })
        .is_some()
}

fn built_unicode() -> known::Unicode {
    #[cfg(test)]
    if let Some(unicode) = BUILT_UNICODE.get() {
        return unicode;
    }
    known::BUILT
}

/// Another release of std's case and whitespace tables, or of the decomposition, may differ from
/// the table while the library follows the build, so such a load declines.
fn unicode_matches(built: known::Unicode, table: known::Unicode) -> Result<(), Declined> {
    if built == table {
        Ok(())
    } else {
        Err(Declined::from(format!(
            "the WordPiece table was read under Unicode {table:?}, this build has {built:?}"
        )))
    }
}

macro_rules! count {
    ($field:ident) => {
        #[cfg(test)]
        WORK.with(|work| {
            let mut counted = work.get();
            counted.$field += 1;
            work.set(counted);
        });
    };
}

#[cfg(test)]
fn count_table_read() {
    count!(table_reads);
}

fn is_cjk(c: char) -> bool {
    matches!(
        u32::from(c),
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

fn is_punctuation(c: char) -> bool {
    known::classes_of(c).is_some_and(|classes| classes & known::PUNCTUATION != 0)
}

fn is_mark(c: char) -> bool {
    known::classes_of(c).is_some_and(|classes| classes & known::MARK != 0)
}

fn ascii_class(rules: Rules, byte: u8) -> Ascii {
    let removed = known::entry(char::from(byte)).is_some_and(known::is_removed);
    if rules.clean_text && removed {
        Ascii::Removed
    } else {
        kept_class(rules, byte)
    }
}

fn kept_class(rules: Rules, byte: u8) -> Ascii {
    let c = char::from(byte);
    if c.is_whitespace() {
        Ascii::Space
    } else if c.is_ascii_punctuation() {
        Ascii::Punctuation
    } else if rules.lowercase {
        Ascii::Letter(byte.to_ascii_lowercase())
    } else {
        Ascii::Letter(byte)
    }
}

fn ascii_table(rules: Rules, added: &[(Box<str>, u32)]) -> [Ascii; 128] {
    let mut table = [Ascii::Removed; 128];
    for (byte, entry) in (0u8..).zip(table.iter_mut()) {
        *entry = ascii_class(rules, byte);
    }
    for (token, _) in added {
        let first = token.as_bytes().first().map(|&first| usize::from(first));
        if let Some(entry) = first.and_then(|first| table.get_mut(first)) {
            *entry = Ascii::Added;
        }
    }
    table
}

const HANGUL: std::ops::RangeInclusive<u32> = 0xAC00..=0xD7A3;

enum InRun {
    Removed,
    Ends,
    Joins,
}

/// Tokens are tried in turn at a byte that starts one, so a larger set stays with `tokenizers`.
const MAX_ADDED: usize = 32;

/// Past the model's bound only the count grows (such a word is the unknown token whatever it
/// holds), so the text stays bounded.
struct Word {
    text: String,
    chars: usize,
    bound: usize,
}

impl Word {
    fn new(bound: usize) -> Self {
        Self {
            text: String::with_capacity(bound.min(64) * 4),
            chars: 0,
            bound,
        }
    }

    #[inline(always)]
    fn push(&mut self, c: char) {
        self.chars += 1;
        if self.chars <= self.bound {
            self.text.push(c);
        }
    }

    #[inline(always)]
    fn push_ascii(&mut self, byte: u8) {
        debug_assert!(byte.is_ascii(), "push_ascii expects an ASCII byte");
        self.chars += 1;
        if self.chars <= self.bound {
            self.text.push(char::from(byte));
        }
    }

    #[inline(always)]
    fn push_ascii_str(&mut self, s: &str) {
        debug_assert!(s.is_ascii(), "push_ascii_str expects an ASCII slice");
        let len = s.len();
        if self.chars < self.bound {
            let take = (self.bound - self.chars).min(len);
            self.text.push_str(&s[..take]);
        }
        self.chars += len;
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.text.clear();
        self.chars = 0;
    }
}

struct Run<'a> {
    model: &'a WordPiece,
    word: Word,
    /// The model's continuation prefix, and behind it the rest of the word
    /// in hand: what a piece after the first is looked up in.
    probe: String,
    ids: Vec<u32>,
}

pub(crate) struct WordPieceEncoder {
    rules: Rules,
    ascii: [Ascii; 128],
    punct_ids: [u32; 128],
    marker: Box<str>,
    unknown: u32,
    max_chars: usize,
    /// Longest first: the first of them that stands at a place is the longest there.
    added: Vec<(Box<str>, u32)>,
    prefix: Vec<u32>,
    suffix: Vec<u32>,
    short: ShortVocab,
}

impl WordPieceEncoder {
    pub(crate) fn from_tokenizer<M: Model + ModelView>(
        tokenizer: &TokenizerOf<M>,
    ) -> Result<Self, Declined> {
        let ModelWrapper::WordPiece(model) = tokenizer.get_model().wrapper() else {
            return Err(Declined::from("the model is not WordPiece"));
        };
        unicode_matches(built_unicode(), known::UNICODE)?;
        if tokenizer.get_truncation().is_some() {
            return Err(Declined::from("truncation is configured"));
        }
        if tokenizer.get_padding().is_some() {
            return Err(Declined::from("padding is configured"));
        }
        let Some(NormalizerWrapper::BertNormalizer(normalizer)) = tokenizer.get_normalizer() else {
            return Err(Declined::from("the normalizer is not a BertNormalizer"));
        };
        let Some(PreTokenizerWrapper::BertPreTokenizer(_)) = tokenizer.get_pre_tokenizer() else {
            return Err(Declined::from(
                "the pre-tokenizer is not a BertPreTokenizer",
            ));
        };
        let rules = Rules {
            clean_text: normalizer.clean_text,
            handle_chinese_chars: normalizer.handle_chinese_chars,
            strip_accents: normalizer.strip_accents.unwrap_or(normalizer.lowercase),
            lowercase: normalizer.lowercase,
        };
        let (prefix, suffix) = Self::frame(tokenizer)?;
        let added = Self::added_tokens(tokenizer, rules)?;
        let Some(unknown) = model.token_to_id(&model.unk_token) else {
            return Err(Declined::from("the unknown token is not in the vocabulary"));
        };
        let ascii = ascii_table(rules, &added);
        let short = Self::short_vocab(tokenizer.get_model().read(), model);
        let max_chars = model.max_input_chars_per_word;
        let mut punct_ids = [unknown; 128];
        if max_chars >= 1 {
            for (byte, slot) in (0u8..128).zip(punct_ids.iter_mut()) {
                if matches!(kept_class(rules, byte), Ascii::Punctuation) {
                    let buf = [byte];
                    if let Ok(s) = std::str::from_utf8(&buf) {
                        *slot = short.id(s, |t| model.token_to_id(t)).unwrap_or(unknown);
                    }
                }
            }
        }
        Ok(Self {
            rules,
            ascii,
            punct_ids,
            marker: model.continuing_subword_prefix.as_str().into(),
            unknown,
            max_chars,
            added,
            prefix,
            suffix,
            short,
        })
    }

    fn short_vocab(read: Option<&ReadBpe>, model: &WordPiece) -> ShortVocab {
        let prefix = model.continuing_subword_prefix.as_str();
        match read.and_then(|read| read.tokens.as_deref()) {
            Some(tokens) => ShortVocab::of(tokens.entries(), prefix),
            None => ShortVocab::of(
                model
                    .get_vocab()
                    .iter()
                    .map(|(piece, &id)| (piece.as_str(), id)),
                prefix,
            ),
        }
    }

    /// The library frames one token no vocabulary holds, and what stands around it is the frame.
    pub(crate) fn frame<M: Model>(
        tokenizer: &TokenizerOf<M>,
    ) -> Result<(Vec<u32>, Vec<u32>), Declined> {
        const PROBE: u32 = u32::MAX;
        let Some(post_processor) = tokenizer.get_post_processor() else {
            return Ok((Vec::new(), Vec::new()));
        };
        let kind = serde_json::to_value(post_processor)
            .map_err(|e| Declined::from(format!("the post-processor does not serialize: {e}")))?;
        if !matches!(
            kind.get("type").and_then(Value::as_str),
            Some("TemplateProcessing" | "BertProcessing")
        ) {
            return Err(Declined::from(
                "the post-processor is neither a TemplateProcessing nor a BertProcessing",
            ));
        }
        let probe = Encoding::from_tokens(vec![Token::new(PROBE, String::new(), (0, 0))], 0);
        let framed = tokenizer
            .post_process(probe, None, true)
            .map_err(|e| Declined::from(format!("the post-processor frames no sequence: {e}")))?;
        let ids = framed.get_ids();
        let mut probes = ids.iter().enumerate().filter(|&(_, &id)| id == PROBE);
        match (probes.next(), probes.next()) {
            (Some((at, _)), None) => Ok((ids[..at].to_vec(), ids[at + 1..].to_vec())),
            _ => Err(Declined::from(
                "the post-processor does not frame one sequence exactly once",
            )),
        }
    }

    fn added_tokens<M: Model>(
        tokenizer: &TokenizerOf<M>,
        rules: Rules,
    ) -> Result<Vec<(Box<str>, u32)>, Declined> {
        let vocabulary = tokenizer.get_added_vocabulary();
        if vocabulary.get_encode_special_tokens() {
            return Err(Declined::from("encode_special_tokens is set"));
        }
        // The library builds its matcher over the tokens of this map, each with its key as the id.
        let tokens = vocabulary.get_added_tokens_decoder();
        if tokens.len() > MAX_ADDED {
            return Err(Declined::from(format!(
                "there are more than {MAX_ADDED} added tokens"
            )));
        }
        let mut added: Vec<(Box<str>, u32)> = Vec::with_capacity(tokens.len());
        for (&id, token) in tokens {
            if token.single_word || token.lstrip || token.rstrip || token.normalized {
                return Err(Declined::from(format!(
                    "added token {:?} is not cut from the raw text as it stands",
                    token.content
                )));
            }
            let kept = token.content.bytes().next().is_some_and(|first| {
                first.is_ascii() && ascii_class(rules, first) != Ascii::Removed
            });
            if !kept {
                return Err(Declined::from(format!(
                    "added token {:?} does not start with a byte of ASCII the normalizer keeps",
                    token.content
                )));
            }
            added.push((token.content.as_str().into(), id));
        }
        added.sort_unstable_by(|(a, _), (b, _)| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        Ok(added)
    }

    pub(crate) fn encode(
        &self,
        model: &WordPiece,
        text: &str,
        add_special_tokens: bool,
    ) -> Vec<u32> {
        let mut ids =
            Vec::with_capacity(self.prefix.len() + text.len() / 3 + self.suffix.len() + 4);
        if add_special_tokens {
            ids.extend_from_slice(&self.prefix);
        }
        let mut probe = String::with_capacity(self.marker.len() + 64);
        probe.push_str(&self.marker);
        let mut run = Run {
            model,
            word: Word::new(self.max_chars),
            probe,
            ids,
        };
        self.pass(text, &mut run);
        if add_special_tokens {
            run.ids.extend_from_slice(&self.suffix);
        }
        run.ids
    }

    /// A word ends at an added token: the library cuts the text at the tokens before it reads what
    /// stands between them.
    fn pass(&self, text: &str, run: &mut Run<'_>) {
        let mut segment = String::new();
        let bytes = text.as_bytes();
        let mut at = 0;
        while let Some(&byte) = bytes.get(at) {
            if byte >= 0x80 {
                at = self.beyond_ascii(text, at, &mut segment, run);
                continue;
            }
            match self.ascii[usize::from(byte)] {
                Ascii::Letter(letter) => {
                    if run.word.chars == 0 {
                        at = self.ascii_word(text, bytes, at, letter == byte, run);
                        continue;
                    }
                    run.word.push_ascii(letter);
                }
                Ascii::Space => {
                    if run.word.chars != 0 {
                        self.end_word(run);
                    }
                }
                Ascii::Punctuation => self.punctuation(byte, run),
                Ascii::Removed => {}
                Ascii::Added => {
                    at = self.added_or_byte(bytes, at, run);
                    continue;
                }
            }
            at += 1;
        }
        if run.word.chars != 0 {
            self.end_word(run);
        }
    }

    #[inline(always)]
    fn ascii_word(
        &self,
        text: &str,
        bytes: &[u8],
        at: usize,
        first_unchanged: bool,
        run: &mut Run<'_>,
    ) -> usize {
        debug_assert_eq!(run.word.chars, 0, "ascii_word expects an empty word buffer");
        let mut end = if first_unchanged { at + 1 } else { at };
        if first_unchanged {
            while let Some(&b) = bytes.get(end) {
                if b >= 0x80 || self.ascii[usize::from(b)] != Ascii::Letter(b) {
                    break;
                }
                end += 1;
            }
            match bytes.get(end).copied() {
                None => {
                    self.emit_ascii_word(&text[at..end], run);
                    return end;
                }
                Some(b) if b < 0x80 => match self.ascii[usize::from(b)] {
                    Ascii::Space => {
                        self.emit_ascii_word(&text[at..end], run);
                        return end + 1;
                    }
                    Ascii::Punctuation => {
                        self.emit_ascii_word(&text[at..end], run);
                        self.emit_punct(b, run);
                        return end + 1;
                    }
                    Ascii::Letter(_) if end - at < 32 => {}
                    _ => {
                        run.word.push_ascii_str(&text[at..end]);
                        return end;
                    }
                },
                Some(_) => {
                    run.word.push_ascii_str(&text[at..end]);
                    return end;
                }
            }
        }
        let mut buf = [0u8; 32];
        let mut n = end - at;
        buf[..n].copy_from_slice(&bytes[at..end]);
        // Every byte the buffer takes is an ASCII input byte or the lowered
        // form of one, so the conversions below cannot fail.
        debug_assert!(
            buf[..n].is_ascii(),
            "the scanned run of an ASCII word holds only ASCII bytes"
        );
        while n < buf.len() {
            let Some(&b) = bytes.get(end) else {
                break;
            };
            if b >= 0x80 {
                break;
            }
            match self.ascii[usize::from(b)] {
                Ascii::Letter(lower) => {
                    debug_assert!(lower.is_ascii(), "a lowered ASCII letter is ASCII");
                    buf[n] = lower;
                    n += 1;
                    end += 1;
                }
                Ascii::Space => {
                    if let Ok(word) = std::str::from_utf8(&buf[..n]) {
                        self.emit_ascii_word(word, run);
                    }
                    return end + 1;
                }
                Ascii::Punctuation => {
                    if let Ok(word) = std::str::from_utf8(&buf[..n]) {
                        self.emit_ascii_word(word, run);
                    }
                    self.emit_punct(b, run);
                    return end + 1;
                }
                _ => {
                    if let Ok(prefix) = std::str::from_utf8(&buf[..n]) {
                        run.word.push_ascii_str(prefix);
                    }
                    return end;
                }
            }
        }
        if end == bytes.len() {
            if let Ok(word) = std::str::from_utf8(&buf[..n]) {
                self.emit_ascii_word(word, run);
            }
            return end;
        }
        if let Ok(prefix) = std::str::from_utf8(&buf[..n]) {
            run.word.push_ascii_str(prefix);
        }
        end
    }

    #[inline(always)]
    fn emit_punct(&self, byte: u8, run: &mut Run<'_>) {
        debug_assert!(
            byte < 0x80 && matches!(kept_class(self.rules, byte), Ascii::Punctuation),
            "emit_punct expects an ASCII punctuation byte"
        );
        #[cfg(test)]
        {
            let buf = [byte];
            if let Ok(s) = std::str::from_utf8(&buf) {
                if record_ended_word(s) {
                    return;
                }
            }
        }
        run.ids.push(self.punct_ids[usize::from(byte)]);
    }

    #[inline(always)]
    fn punctuation(&self, byte: u8, run: &mut Run<'_>) {
        if run.word.chars != 0 {
            self.end_word(run);
        }
        self.emit_punct(byte, run);
    }

    #[cold]
    fn added_or_byte(&self, bytes: &[u8], at: usize, run: &mut Run<'_>) -> usize {
        let rest = bytes.get(at..).unwrap_or_default();
        if let Some((len, id)) = self.added_at(rest) {
            self.end_word(run);
            run.ids.push(id);
            return at + len;
        }
        if let Some(&byte) = rest.first() {
            // A byte that starts a token is one the normalizer keeps (the load declined any other).
            match kept_class(self.rules, byte) {
                Ascii::Letter(letter) => run.word.push(char::from(letter)),
                Ascii::Space => self.end_word(run),
                Ascii::Punctuation => self.punctuation(byte, run),
                Ascii::Removed | Ascii::Added => {}
            }
        }
        at + 1
    }

    /// The library matches the tokens leftmost first and longest first; the pass asks at every byte
    /// that starts one, from the left, and the list is longest first.
    fn added_at(&self, rest: &[u8]) -> Option<(usize, u32)> {
        // Compared byte by byte: a start that no token finishes differs at
        // its second byte, sooner than a call to compare would return.
        self.added.iter().find_map(|(token, id)| {
            let token = token.as_bytes();
            let stands = token.len() <= rest.len() && token.iter().zip(rest).all(|(a, b)| a == b);
            stands.then_some((token.len(), *id))
        })
    }

    /// The decomposition must see a run whole: it sorts the marks behind a letter, and a removed
    /// character between two marks does not part them, a kept ASCII byte does.
    fn beyond_ascii(
        &self,
        text: &str,
        at: usize,
        segment: &mut String,
        run: &mut Run<'_>,
    ) -> usize {
        let Some(c) = text[at..].chars().next() else {
            return text.len();
        };
        let next = at + c.len_utf8();
        let Some(entry) = known::entry(c) else {
            if is_cjk(c) || HANGUL.contains(&u32::from(c)) {
                self.by_rule(c, run);
            } else {
                run.word.push(c);
            }
            return next;
        };
        if known::is_removed(entry) {
            if !self.rules.clean_text {
                if c.is_whitespace() {
                    self.end_word(run);
                } else {
                    run.word.push(c);
                }
            }
            return next;
        }
        // These entries hold only when the strip and the lowercase both apply;
        // `every_entry_goes_to_one_place_in_the_pass` fails when a kind has no place.
        if entry != known::GENERAL
            && entry != known::ALONE_IN_RUN
            && entry != known::STARTERS
            && self.rules.strip_accents
            && self.rules.lowercase
        {
            self.leave(entry, run);
            return next;
        }
        if entry == known::SPACE {
            if run.word.chars != 0 {
                self.end_word(run);
            }
            return next;
        }
        if !self.rules.strip_accents {
            self.unstripped(c, run);
            return next;
        }
        self.general_path(text, at, c, entry, segment, run)
    }

    /// Kept out of line: inlined, the lowercase and the cut grow the pass, and a text of ASCII runs
    /// more instructions in it.
    #[inline(never)]
    fn unstripped(&self, c: char, run: &mut Run<'_>) {
        self.lowercased(c, run);
    }

    #[inline(never)]
    fn by_rule(&self, c: char, run: &mut Run<'_>) {
        if is_cjk(c) && self.rules.handle_chinese_chars {
            self.ideograph(c, run);
        } else if HANGUL.contains(&u32::from(c)) {
            self.syllable(c, run);
        } else if self.rules.strip_accents {
            decompose_canonical(c, |part| run.word.push(part));
        } else {
            run.word.push(c);
        }
    }

    fn decomposed(&self, c: char, run: &mut Run<'_>) {
        decompose_canonical(c, |part| {
            if !is_mark(part) {
                self.lowercased(part, run);
            }
        });
    }

    #[inline(never)]
    fn general_path(
        &self,
        text: &str,
        at: usize,
        c: char,
        entry: u32,
        segment: &mut String,
        run: &mut Run<'_>,
    ) -> usize {
        let next = at + c.len_utf8();
        match entry {
            known::ALONE_IN_RUN => {
                let alone = text.as_bytes().get(next).is_none_or(|&byte| {
                    byte < 0x80 && self.ascii[usize::from(byte)] != Ascii::Removed
                });
                if alone {
                    decompose_canonical(c, |part| run.word.push(part));
                    return next;
                }
            }
            known::GENERAL => {}
            _ => {
                debug_assert!(
                    entry == known::STARTERS || !self.rules.lowercase,
                    "U+{:04X}: an entry that says what the strip and the lowercase leave reached the general path",
                    u32::from(c)
                );
                self.decomposed(c, run);
                return next;
            }
        }
        segment.clear();
        segment.push(c);
        let bytes = text.as_bytes();
        let mut end = next;
        while let Some(&byte) = bytes.get(end) {
            if byte < 0x80 {
                if self.ascii[usize::from(byte)] == Ascii::Removed {
                    end += 1;
                    continue;
                }
                break;
            }
            let Some(c) = text[end..].chars().next() else {
                break;
            };
            match self.in_run(c) {
                InRun::Removed => {
                    end += c.len_utf8();
                    continue;
                }
                InRun::Ends => break,
                InRun::Joins => {}
            }
            segment.push(c);
            end += c.len_utf8();
        }
        self.normalized(segment, run);
        end
    }

    fn in_run(&self, c: char) -> InRun {
        if self.rules.clean_text {
            match known::entry(c) {
                Some(entry) if known::is_removed(entry) => return InRun::Removed,
                Some(known::SPACE) => return InRun::Ends,
                Some(_) => return InRun::Joins,
                None => {}
            }
        }
        if self.rules.handle_chinese_chars && is_cjk(c) {
            InRun::Ends
        } else {
            InRun::Joins
        }
    }

    fn leave(&self, entry: u32, run: &mut Run<'_>) {
        debug_assert!(
            matches!(entry & !known::CHAR_MASK, known::JOINS | known::ALONE),
            "entry {entry:#X} says nothing a character leaves"
        );
        let left = char::from_u32(entry & known::CHAR_MASK).filter(|&c| c != '\0');
        if entry & !known::CHAR_MASK == known::ALONE {
            self.end_word(run);
            if let Some(left) = left {
                run.word.push(left);
                self.end_word(run);
            }
        } else if let Some(left) = left {
            run.word.push(left);
        }
    }

    fn ideograph(&self, c: char, run: &mut Run<'_>) {
        if run.word.chars != 0 {
            self.end_word(run);
        }
        if self.rules.strip_accents && matches!(u32::from(c), 0xF900..=0xFAFF | 0x2F800..=0x2FA1F) {
            decompose_canonical(c, |part| run.word.push(part));
            self.end_word(run);
        } else {
            let mut utf8 = [0u8; 4];
            let s = c.encode_utf8(&mut utf8);
            #[cfg(test)]
            if record_ended_word(s) {
                return;
            }
            let id = if self.max_chars == 0 {
                self.unknown
            } else {
                self.short
                    .id(s, |text| run.model.token_to_id(text))
                    .unwrap_or(self.unknown)
            };
            run.ids.push(id);
        }
    }

    fn syllable(&self, c: char, run: &mut Run<'_>) {
        if !self.rules.strip_accents {
            run.word.push(c);
            return;
        }
        let index = u32::from(c) - HANGUL.start();
        let jamo = [
            0x1100 + index / (21 * 28),
            0x1161 + index % (21 * 28) / 28,
            0x11A7 + index % 28,
        ];
        let parts = if index.is_multiple_of(28) { 2 } else { 3 };
        for part in jamo.into_iter().take(parts).filter_map(char::from_u32) {
            run.word.push(part);
        }
    }

    fn normalized(&self, segment: &str, run: &mut Run<'_>) {
        count!(general_runs);
        if self.rules.strip_accents {
            for (c, _) in segment.nfd() {
                if !is_mark(c) {
                    self.lowercased(c, run);
                }
            }
        } else {
            for c in segment.chars() {
                self.lowercased(c, run);
            }
        }
    }

    fn lowercased(&self, c: char, run: &mut Run<'_>) {
        if self.rules.lowercase {
            for lower in c.to_lowercase() {
                self.cut(lower, run);
            }
        } else {
            self.cut(c, run);
        }
    }

    fn cut(&self, c: char, run: &mut Run<'_>) {
        if c.is_whitespace() {
            self.end_word(run);
        } else if is_punctuation(c) {
            self.end_word(run);
            run.word.push(c);
            self.end_word(run);
        } else {
            run.word.push(c);
        }
    }

    #[inline(always)]
    fn emit_ascii_word(&self, word: &str, run: &mut Run<'_>) {
        debug_assert!(
            word.is_ascii() && !word.is_empty(),
            "emit_ascii_word expects a non-empty ASCII word"
        );
        #[cfg(test)]
        if record_ended_word(word) {
            return;
        }
        if word.len() > self.max_chars {
            run.ids.push(self.unknown);
            return;
        }
        if let Some(id) = self
            .short
            .id_of_kind(word, false, |text| run.model.token_to_id(text))
        {
            run.ids.push(id);
        } else {
            self.pieces_after_miss(run.model, &mut run.probe, &mut run.ids, word);
        }
    }

    fn end_word(&self, run: &mut Run<'_>) {
        if run.word.chars == 0 {
            return;
        }
        #[cfg(test)]
        if record_ended_word(&run.word.text) {
            run.word.clear();
            return;
        }
        if run.word.chars > self.max_chars {
            run.ids.push(self.unknown);
        } else {
            let Run {
                model,
                word,
                probe,
                ids,
            } = run;
            self.pieces_str(model, probe, ids, word.text.as_str());
        }
        run.word.clear();
    }

    #[inline(never)]
    fn pieces_after_miss(
        &self,
        model: &WordPiece,
        probe: &mut String,
        ids: &mut Vec<u32>,
        word: &str,
    ) {
        debug_assert!(
            !word.is_empty(),
            "pieces_after_miss expects a non-empty word"
        );
        self.pieces_from(model, probe, ids, word, true);
    }

    #[inline(always)]
    fn pieces_str(&self, model: &WordPiece, probe: &mut String, ids: &mut Vec<u32>, word: &str) {
        self.pieces_from(model, probe, ids, word, false);
    }

    /// A rest no piece starts makes the whole word the unknown token; with `whole_missed` the
    /// caller already missed the whole word, so the full-length probe is skipped.
    #[inline(always)]
    fn pieces_from(
        &self,
        model: &WordPiece,
        probe: &mut String,
        ids: &mut Vec<u32>,
        word: &str,
        whole_missed: bool,
    ) {
        let whole = ids.len();
        let mut start = 0;
        while start < word.len() {
            let rest = &word[start..];
            let (text, lead) = if start == 0 {
                (rest, 0)
            } else {
                probe.truncate(self.marker.len());
                probe.push_str(rest);
                (probe.as_str(), self.marker.len())
            };
            debug_assert!(
                lead == 0 || text.starts_with(&*self.marker),
                "a continuation is bounded by the longest prefixed piece only if it starts with the prefix"
            );
            let mut len = if whole_missed && start == 0 {
                let mut l = rest.len() - 1;
                while !rest.is_char_boundary(l) {
                    l -= 1;
                }
                l
            } else {
                rest.len()
            };
            let found = if len == 0 {
                None
            } else {
                loop {
                    if let Some(id) = self
                        .short
                        .id_of_kind(&text[..lead + len], lead > 0, |text| {
                            model.token_to_id(text)
                        })
                    {
                        break Some(id);
                    }
                    len -= 1;
                    while !rest.is_char_boundary(len) {
                        len -= 1;
                    }
                    if len == 0 {
                        break None;
                    }
                }
            };
            let Some(id) = found else {
                ids.truncate(whole);
                ids.push(self.unknown);
                return;
            };
            ids.push(id);
            start += len;
        }
    }
}

#[cfg(test)]
mod tests;
