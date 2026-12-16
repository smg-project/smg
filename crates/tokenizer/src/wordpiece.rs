//! The crate's direct encoder for WordPiece tokenizers of the common shape.
//!
//! `tokenizers` encodes such a tokenizer in passes over owned strings: its
//! normalizer rewrites the whole text once per rule (clean, CJK spacing,
//! decomposition, mark strip, lowercase), each pass with an alignment per
//! byte; its pre-tokenizer cuts the result into words that own their text;
//! its model builds a `String` for every candidate piece it looks up. This
//! encoder reads the text once. A byte of ASCII is answered by one table; a
//! character beyond ASCII runs the same rules in the same order on its own
//! run of characters, unless the fixed table of `known` already says what
//! they make of it; a finished word is matched greedily, longest piece
//! first, in the model's own vocabulary. An added token is cut in the same
//! pass: a byte that starts one is a class of the table, and the tokens are
//! tried where it stands. The encoder builds no matcher; at load it copies
//! the pieces of up to 15 bytes into a packed table it asks before the
//! model's map (see `ShortVocab`), and no input leaves it for `tokenizers`.
//!
//! It takes the configuration it reproduces (a `BertNormalizer` with any
//! flags, a `BertPreTokenizer`, a `WordPiece` model, a template
//! post-processor or none, at most `MAX_ADDED` added tokens, each cut from
//! the raw text as it stands and starting with a byte of ASCII the
//! normalizer keeps) and declines every other with a reason; a declined
//! tokenizer encodes in `tokenizers` as before. The character classes are
//! the library's own (see `classes`), and the decomposition is the crate
//! the library calls.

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

/// The normalizer's rules, as `BertNormalizer` carries them.
#[derive(Clone, Copy)]
struct Rules {
    /// Control characters go and every whitespace is a space.
    clean_text: bool,
    /// A CJK ideograph is a word of its own.
    handle_chinese_chars: bool,
    /// The text is decomposed and its nonspacing marks go.
    strip_accents: bool,
    /// Every character is lowercased.
    lowercase: bool,
}

/// What a byte of ASCII does to the word under construction.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ascii {
    /// It joins the word as this byte (its lowercase where the rules say so).
    Letter(u8),
    /// It ends the word and leaves nothing.
    Space,
    /// It ends the word and is a word of its own.
    Punctuation,
    /// The normalizer removes it.
    Removed,
    /// An added token starts with it: the tokens are tried where it stands,
    /// and where none does the byte is what the rules alone make of it.
    Added,
}

/// The work of the encodes of one thread, counted in test builds: the
/// reads of the table of `known` and the runs the general path normalizes.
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
    /// While a test collects them, the words the encodes of this thread
    /// end, each behind a line feed: their normalized text, which decides
    /// their ids. The encodes then look up no pieces.
    static ENDED_WORDS: RefCell<Option<String>> = const { RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// The Unicode versions a test makes the loads of this thread see in
    /// place of the build's.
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

/// The Unicode versions of this build (in test builds, those a test set).
fn built_unicode() -> known::Unicode {
    #[cfg(test)]
    if let Some(unicode) = BUILT_UNICODE.get() {
        return unicode;
    }
    known::BUILT
}

/// Whether the table of `known`, read off the library under the Unicode
/// versions `table`, holds for a build under `built`. Another release of
/// the standard library's case and whitespace tables, or of the
/// decomposition, may make another character of some character than the
/// table says, while the library follows the build: such a load declines,
/// and the library's pipeline encodes, at its own speed, until the lists
/// of `known` are printed again.
fn unicode_matches(built: known::Unicode, table: known::Unicode) -> Result<(), Declined> {
    if built == table {
        Ok(())
    } else {
        Err(Declined::from(format!(
            "the WordPiece table was read under Unicode {table:?}, this build has {built:?}"
        )))
    }
}

/// Counts one piece of the work of `Work` in test builds; nothing in others.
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

/// Counts one read of the table of `known` (through either accessor), in
/// test builds.
#[cfg(test)]
fn count_table_read() {
    count!(table_reads);
}

/// The ideographs `handle_chinese_chars` sets apart (the library's ranges).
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

/// What the pre-tokenizer sets apart as a word of its own, as the table of
/// `known` holds it.
fn is_punctuation(c: char) -> bool {
    // A character the table does not hold is no punctuation.
    known::classes_of(c).is_some_and(|classes| classes & known::PUNCTUATION != 0)
}

/// What `strip_accents` drops after the decomposition, as the table of
/// `known` holds it.
fn is_mark(c: char) -> bool {
    // A character the table does not hold is no mark.
    known::classes_of(c).is_some_and(|classes| classes & known::MARK != 0)
}

/// What `rules` make of one byte of ASCII: the rules a character beyond
/// ASCII runs through.
fn ascii_class(rules: Rules, byte: u8) -> Ascii {
    let removed = known::entry(char::from(byte)).is_some_and(known::is_removed);
    if rules.clean_text && removed {
        Ascii::Removed
    } else {
        kept_class(rules, byte)
    }
}

/// What `rules` make of a byte of ASCII the normalizer keeps.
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

/// The table of the ASCII bytes under `rules`, made once, at load: each
/// byte by its class, and the bytes that start a token of `added` set
/// apart.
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

/// The Hangul syllables, which decompose by rule.
const HANGUL: std::ops::RangeInclusive<u32> = 0xAC00..=0xD7A3;

/// What a character beyond ASCII does to a run the general path reads.
enum InRun {
    /// `clean_text` removes it: the run goes on past it.
    Removed,
    /// It ends the run: a whitespace or an ideograph set apart.
    Ends,
    /// It joins the run.
    Joins,
}

/// The most added tokens the encoder takes. They are tried in turn where a
/// byte that starts one stands, so the set is kept to what a tokenizer of
/// this shape carries (its special tokens); a larger set stays with
/// `tokenizers`, whose matcher is built for any number.
const MAX_ADDED: usize = 32;

/// The word under construction: its normalized text and its length in
/// characters. Past the model's bound only the count grows (such a word is
/// the unknown token whatever it holds), so the text stays bounded.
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

    /// Appends one ASCII byte to the word in hand.
    #[inline(always)]
    fn push_ascii(&mut self, byte: u8) {
        debug_assert!(byte.is_ascii(), "push_ascii expects an ASCII byte");
        self.chars += 1;
        if self.chars <= self.bound {
            self.text.push(char::from(byte));
        }
    }

    /// Appends an ASCII slice to the word in hand, capping stored bytes at the
    /// character bound while counting every character.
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

/// What one encode works on: the model whose vocabulary answers the pieces,
/// the word in hand and the ids so far.
struct Run<'a> {
    model: &'a WordPiece,
    word: Word,
    /// The model's continuation prefix, and behind it the rest of the word
    /// in hand: what a piece after the first is looked up in.
    probe: String,
    ids: Vec<u32>,
}

/// The direct encoder of one WordPiece tokenizer.
pub(crate) struct WordPieceEncoder {
    rules: Rules,
    ascii: [Ascii; 128],
    /// Pre-resolved single-character token id for every ASCII punctuation byte.
    punct_ids: [u32; 128],
    /// The model's continuation prefix.
    marker: Box<str>,
    unknown: u32,
    max_chars: usize,
    /// The added tokens with their ids, longest first: the first of them
    /// that stands at a place is the longest there.
    added: Vec<(Box<str>, u32)>,
    /// The ids the post-processor puts before and after one sequence.
    prefix: Vec<u32>,
    suffix: Vec<u32>,
    /// The pieces of up to 15 bytes with their ids, asked before the
    /// model's map.
    short: ShortVocab,
}

impl WordPieceEncoder {
    /// The encoder of `tokenizer`, or why it is not one this path reproduces.
    pub(crate) fn from_tokenizer<M: Model + ModelView>(
        tokenizer: &TokenizerOf<M>,
    ) -> Result<Self, Declined> {
        let ModelWrapper::WordPiece(model) = tokenizer.get_model().wrapper() else {
            return Err(Declined::from("the model is not WordPiece"));
        };
        // Once a load; the versions are constants, so a build folds it away.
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

    /// The short pieces of `model`: borrowed from the read's listing of the
    /// vocabulary where the load made one, else from the copy of its map
    /// the model hands out.
    /// The longest piece of each kind is measured on the way, with the
    /// continuation prefix (see [`Self::pieces_from`]).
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

    /// The ids the post-processor puts before and after one sequence: the
    /// library frames one token no vocabulary holds, and what stands around
    /// it is the frame. The direct Unigram encoder reads its frame here
    /// too.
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

    /// The added tokens with their ids, longest first. A token the library
    /// does not cut from the raw text as it stands (one it matches after
    /// normalization, at word edges only, or with the whitespace beside it)
    /// declines. So does a set the pass does not cut: a token that starts
    /// beyond ASCII or with a byte the normalizer removes (the pass tries
    /// the tokens at the bytes of ASCII it keeps), or more than
    /// [`MAX_ADDED`] tokens.
    fn added_tokens<M: Model>(
        tokenizer: &TokenizerOf<M>,
        rules: Rules,
    ) -> Result<Vec<(Box<str>, u32)>, Declined> {
        let vocabulary = tokenizer.get_added_vocabulary();
        if vocabulary.get_encode_special_tokens() {
            return Err(Declined::from("encode_special_tokens is set"));
        }
        // The library builds its matcher over the tokens of this map, each
        // with its key as the id.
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
        // Longest first. At most one of two tokens of one length stands at
        // a place, so their order is free; their text makes it fixed.
        added.sort_unstable_by(|(a, _), (b, _)| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        Ok(added)
    }

    /// The ids of `text`, framed by the post-processor's tokens on request.
    /// `model` is the model of the tokenizer this encoder was made from: its
    /// vocabulary answers the pieces.
    pub(crate) fn encode(
        &self,
        model: &WordPiece,
        text: &str,
        add_special_tokens: bool,
    ) -> Vec<u32> {
        // A third of the bytes: text of words runs near one piece to four
        // bytes, and a list that grows once is copied and twice as large.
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

    /// The one pass over `text`: a byte of ASCII by its class, a run beyond
    /// ASCII by the rules, an added token as its id. A word ends at an added
    /// token and with the text: the library cuts the text at the tokens
    /// before it reads what stands between them.
    fn pass(&self, text: &str, run: &mut Run<'_>) {
        // A run of characters beyond ASCII, as the decomposition reads it.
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

    /// Scans an ASCII letter run starting at `at` with no word in hand:
    /// resolves unchanged runs directly from `text` without copying, lowercases
    /// short mixed-case runs on the stack, and flushes to `run.word` when a
    /// non-ASCII, removed, added, or longer uppercased byte continues the word.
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
        // Mixed-case or uppercase ASCII word on an uncased model: lowercase
        // into a 32-byte stack buffer while the word stays ASCII.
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

    /// Emits the pre-resolved token id of one ASCII punctuation byte.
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

    /// A punctuation character of ASCII: a word of its own.
    #[inline(always)]
    fn punctuation(&self, byte: u8, run: &mut Run<'_>) {
        if run.word.chars != 0 {
            self.end_word(run);
        }
        self.emit_punct(byte, run);
    }

    /// At `at`, a byte that starts an added token: the token that stands
    /// there as its id, a word ending before it, or else the byte as what
    /// the rules alone make of it. Returns where the next read starts. Kept
    /// out of the pass: such a byte is rare in text.
    #[cold]
    fn added_or_byte(&self, bytes: &[u8], at: usize, run: &mut Run<'_>) -> usize {
        let rest = bytes.get(at..).unwrap_or_default();
        if let Some((len, id)) = self.added_at(rest) {
            self.end_word(run);
            run.ids.push(id);
            return at + len;
        }
        if let Some(&byte) = rest.first() {
            // A byte that starts a token is one the normalizer keeps (the
            // load declined any other).
            match kept_class(self.rules, byte) {
                Ascii::Letter(letter) => run.word.push(char::from(letter)),
                Ascii::Space => self.end_word(run),
                Ascii::Punctuation => self.punctuation(byte, run),
                Ascii::Removed | Ascii::Added => {}
            }
        }
        at + 1
    }

    /// The added token that stands at the start of `rest`, the longest one:
    /// its length and its id. The library matches the tokens leftmost first
    /// and longest first; the pass asks at every byte that starts one, from
    /// the left, and the list is longest first.
    fn added_at(&self, rest: &[u8]) -> Option<(usize, u32)> {
        // Compared byte by byte: a start that no token finishes differs at
        // its second byte, sooner than a call to compare would return.
        self.added.iter().find_map(|(token, id)| {
            let token = token.as_bytes();
            let stands = token.len() <= rest.len() && token.iter().zip(rest).all(|(a, b)| a == b);
            stands.then_some((token.len(), *id))
        })
    }

    /// Reads from `at`, where a character beyond ASCII starts, what the
    /// rules read as one: a removed character, a whitespace, an ideograph,
    /// or a run of other characters, which the decomposition must see whole
    /// (it sorts the marks behind a letter; a removed character between two
    /// marks does not part them, a kept ASCII byte does). The table of
    /// `known` answers the first two under every rule set, a character it
    /// does not hold (itself, or by rule), and for the rules its entries are
    /// for, what the rules make of a character it holds; the rest goes to
    /// `general_path`. Returns where the next read starts.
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
            // Itself under every rule, but an ideograph or a syllable.
            if is_cjk(c) || HANGUL.contains(&u32::from(c)) {
                self.by_rule(c, run);
            } else {
                run.word.push(c);
            }
            return next;
        };
        if known::is_removed(entry) {
            if !self.rules.clean_text {
                // Kept: a starter with no decomposition and no case, and
                // no punctuation, which the cut takes as it stands.
                if c.is_whitespace() {
                    self.end_word(run);
                } else {
                    run.word.push(c);
                }
            }
            return next;
        }
        // The entries that say what a character leaves are for these rules
        // when the strip and the lowercase hold (`clean_text` changes only
        // the removed characters, read above). Every other kind is named
        // here, three compares where a test of the kinds `leave` takes
        // costs the pass more instructions; the test
        // `every_entry_goes_to_one_place_in_the_pass` fails when a kind is
        // added without a place.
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
            // Without the decomposition each character stands alone.
            self.unstripped(c, run);
            return next;
        }
        self.general_path(text, at, c, entry, segment, run)
    }

    /// A character beyond ASCII under rules without the strip, which the
    /// table did not answer: itself lowercased where the rules say so, and
    /// cut. No decomposition joins it to its neighbors. Kept out of line:
    /// inlined, the lowercase and the cut grow the pass, and a text of
    /// ASCII runs more instructions in it.
    #[inline(never)]
    fn unstripped(&self, c: char, run: &mut Run<'_>) {
        self.lowercased(c, run);
    }

    /// An ideograph or a Hangul syllable, which the table leaves out: an
    /// ideograph `handle_chinese_chars` sets apart; else under the strip
    /// the decomposition (a compatibility ideograph is one ideograph, a
    /// syllable its jamo, starters all); else itself. They have no case.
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

    /// The parts of the decomposition of `c` the strip keeps, each
    /// lowercased where the rules say so, and cut: what the rules make of a
    /// character whose decomposition holds starters alone, wherever it
    /// stands.
    fn decomposed(&self, c: char, run: &mut Run<'_>) {
        decompose_canonical(c, |part| {
            if !is_mark(part) {
                self.lowercased(part, run);
            }
        });
    }

    /// The general path, under the strip, for what the table of `known`
    /// does not answer of `c`, the character at `at`, of the entry `entry`:
    /// one of `known::ALONE_IN_RUN` alone in its run, one of
    /// `known::STARTERS`, one that leaves one character where the lowercase
    /// is off, or else the run from `c` on, normalized whole. Kept out of the
    /// pass, so that the pass reads ASCII as it does without the table.
    /// Returns where the next read starts.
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
                // Alone in its run (the text ends, or a byte of ASCII the
                // normalizer keeps stands next), it leaves its
                // decomposition; it has no case.
                let alone = text.as_bytes().get(next).is_none_or(|&byte| {
                    byte < 0x80 && self.ascii[usize::from(byte)] != Ascii::Removed
                });
                if alone {
                    decompose_canonical(c, |part| run.word.push(part));
                    return next;
                }
            }
            known::GENERAL => {}
            // `known::STARTERS`, or an entry that leaves one character under
            // the strip and the lowercase: here the lowercase is off.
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

    /// What a character beyond ASCII does to a run the general path reads:
    /// under `clean_text`, the table of `known` says whether it is removed
    /// or a whitespace, and that it is no ideograph.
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

    /// What an entry of the table of `known` says a character leaves.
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

    /// An ideograph `handle_chinese_chars` sets apart: a word of its own.
    /// It has no case and is no punctuation; under the strip a
    /// compatibility ideograph is its decomposition, one ideograph that
    /// does not decompose.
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

    /// A Hangul syllable: under the strip, its decomposition, the jamo of
    /// its parts (starters all, so their place holds whatever stands
    /// around them); else itself. It has no case and is no punctuation.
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

    /// The rest of the normalizer on a cleaned run (decomposition and mark
    /// strip, then lowercase), each character it leaves handed to the cut.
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

    /// The pre-tokenizer on one normalized character: whitespace ends the
    /// word, punctuation is a word of its own, anything else joins the word.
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

    /// Resolves one finished ASCII word directly: checks the character bound,
    /// tries the whole word once in `short`, and splits on a miss.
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

    /// Ends the word in hand: its pieces, or the unknown token for a word
    /// over the model's bound.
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

    /// Splits a word that is not a single vocabulary piece into its longest pieces.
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

    /// Splits a finished word into its longest pieces, trying the whole word first.
    #[inline(always)]
    fn pieces_str(&self, model: &WordPiece, probe: &mut String, ids: &mut Vec<u32>, word: &str) {
        self.pieces_from(model, probe, ids, word, false);
    }

    /// The model on `word`: the longest piece that starts the word, then the
    /// longest piece that continues it (looked up behind the continuation
    /// prefix), to the word's end; a rest no piece starts makes the whole
    /// word the unknown token. Each lookup goes through `short`; the model's
    /// map is asked only for a text no longer than the longest piece of its
    /// kind (a continuation is a text that starts with the prefix): a longer
    /// one is no piece, so a long word costs map asks only at lengths up to
    /// the longest piece of its kind. With `whole_missed` the caller has
    /// already looked the whole word up and missed, so the full-length probe
    /// at the word's start is skipped.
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
