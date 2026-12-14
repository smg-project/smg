//! A property test of the streaming decoders on `ByteFallback` tokenizers
//! built from a generated space rather than from named cases: decoder chains
//! (the marker `Replace` and other `Replace` stages ahead of `ByteFallback`,
//! `Fuse` ahead of it or behind it, a `Replace` on U+FFFD and `Strip` behind
//! it), normalizers (`Lowercase`, `Replace`), and added tokens (plain,
//! special, normalized, whose content is a byte spelling, whose normalized
//! spelling is one, on a low id and on an id past the byte table's dense
//! limit), streamed with id sequences whose byte runs are valid, cut short
//! and invalid, with and without a seed, special tokens kept and skipped.
//!
//! For the stop-sequence decoder, `DecodeStream` and `Sequence` (seeded and
//! not), it states: (a) the text emitted in all is the whole decode of the
//! ids, or the general form's text (the window decoded by the `tokenizers`
//! decoder from the stream's start, with the streams' two documented
//! departures: a trailing incomplete character is left out, and the
//! characters of a byte run that streamed before a later byte made the run
//! invalid stay); for a seeded stream, the whole decode less the seed's
//! decode, or the general form's text past the seed. (b) Nothing a step
//! emits is taken back: the text emitted up to every step is a prefix of the
//! text (a) accepts. Both references are computed from the `tokenizers`
//! decode alone, never from this crate.

#![expect(
    clippy::unwrap_used,
    reason = "a test over generated inputs, which stops on a broken one"
)]

use std::sync::Arc;

use llm_tokenizer::{
    stream::DecodeStream, SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    TokenizerTrait,
};
use tokenizers::{Decoder as _, DecoderWrapper};

/// Pending bytes from which a run is lost (the streams' own threshold).
const LOST_RUN: usize = 4;
/// An id past the byte table's dense limit for these small vocabularies.
const FAR: u32 = 100_000;
const X: u32 = 1;
const EOS: u32 = 258;
const Q: u32 = 259;
const AT: u32 = 260;
const MARKED: u32 = 261;
const REPLACEMENT: u32 = 262;
const FIRST_ADDED: u32 = 263;
/// An id the vocabulary has no token for.
const NO_TOKEN: u32 = 4_000;

const fn byte(value: u8) -> u32 {
    value as u32 + 2
}

/// A xorshift generator: a fixed seed list keeps the test deterministic.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 33) as usize % n
    }

    fn percent(&mut self, chance: usize) -> bool {
        self.below(100) < chance
    }

    fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())].clone()
    }
}

/// An added token of a generated file.
#[derive(Clone, Debug)]
struct Added {
    content: String,
    id: u32,
    special: bool,
    normalized: bool,
}

/// A generated tokenizer file.
#[derive(Clone, Debug)]
struct Case {
    decoder: serde_json::Value,
    normalizer: Option<serde_json::Value>,
    added: Vec<Added>,
}

fn replace(from: &str, to: &str) -> serde_json::Value {
    serde_json::json!({"type": "Replace", "pattern": {"String": from}, "content": to})
}

fn marker() -> serde_json::Value {
    replace("\u{2581}", " ")
}

/// `Strip("x", 0, 1)`: a stage with a stop, which the `tokenizers` crate
/// panics on for an empty token.
fn strip_stop() -> serde_json::Value {
    serde_json::json!({"type": "Strip", "content": "x", "start": 0, "stop": 1})
}

fn generate(rng: &mut Rng) -> Case {
    let byte_fallback = serde_json::json!({"type": "ByteFallback"});
    let fuse = serde_json::json!({"type": "Fuse"});
    let strip = serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
    let mut ahead = Vec::new();
    if rng.percent(50) {
        ahead.push(marker());
    }
    if rng.percent(40) {
        let other = rng.pick(&[
            replace("q", "Q"),
            replace("<0xc3>", "ok\u{FFFD}"),
            replace("@@", "<0xC3>"),
            fuse.clone(),
            strip_stop(),
        ]);
        if rng.percent(50) {
            ahead.push(other);
        } else {
            ahead.insert(0, other);
        }
    }
    let mut behind = Vec::new();
    if rng.percent(60) {
        behind.push(fuse);
    }
    if rng.percent(10) {
        let at = rng.below(behind.len() + 1);
        behind.insert(at, strip_stop());
    }
    if rng.percent(30) {
        let to = if rng.percent(70) { "ok\u{FFFD}" } else { "?" };
        let at = rng.below(behind.len() + 1);
        behind.insert(at, replace("\u{FFFD}", to));
    }
    if rng.percent(30) {
        let at = if rng.percent(70) {
            behind.len()
        } else {
            rng.below(behind.len() + 1)
        };
        behind.insert(at, strip);
    }
    let decoder = if ahead.is_empty() && behind.is_empty() && rng.percent(50) {
        byte_fallback
    } else {
        let mut decoders = ahead;
        decoders.push(byte_fallback);
        decoders.extend(behind);
        serde_json::json!({"type": "Sequence", "decoders": decoders})
    };
    let normalizer = match rng.below(4) {
        0 => None,
        1 => Some(serde_json::json!({"type": "Lowercase"})),
        2 => Some(serde_json::json!({"type": "Sequence", "normalizers": [
            replace("<0xC3>", "ok\u{FFFD}"), replace("N", "<0x82>")
        ]})),
        _ => Some(serde_json::json!({"type": "Sequence", "normalizers": [
            {"type": "Lowercase"}, replace("n", "<0x82>")
        ]})),
    };
    let mut added = vec![Added {
        content: "[EOS]".into(),
        id: EOS,
        special: true,
        normalized: false,
    }];
    let mut next = FIRST_ADDED;
    let mut new_id = |rng: &mut Rng, far: bool| {
        if far && rng.percent(50) {
            FAR + rng.below(3) as u32
        } else {
            next += 1;
            next - 1
        }
    };
    let templates: [(&str, Option<u32>, bool); 8] = [
        ("zz", None, false),
        ("<UP>", None, false),
        ("<0xC3>", Some(byte(0xC3)), false),
        ("<0xE2>", Some(byte(0xE2)), false),
        ("<0XC3>", None, true),
        ("N", None, true),
        ("<0xa9>", None, true),
        ("<0XFF>", None, true),
    ];
    for (content, id, may_be_far) in templates {
        if !rng.percent(45) {
            continue;
        }
        let id = id.unwrap_or_else(|| new_id(rng, may_be_far));
        if added.iter().any(|token| token.id == id) {
            continue;
        }
        added.push(Added {
            content: content.into(),
            id,
            special: rng.percent(50),
            normalized: rng.percent(60),
        });
    }
    Case {
        decoder,
        normalizer,
        added,
    }
}

impl Case {
    fn native(&self) -> tokenizers::Tokenizer {
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), serde_json::json!(0));
        vocab.insert("x".into(), serde_json::json!(X));
        for value in 0u8..=255 {
            vocab.insert(format!("<0x{value:02X}>"), serde_json::json!(byte(value)));
        }
        vocab.insert("[EOS]".into(), serde_json::json!(EOS));
        vocab.insert("q".into(), serde_json::json!(Q));
        vocab.insert("@@".into(), serde_json::json!(AT));
        vocab.insert("\u{2581}y".into(), serde_json::json!(MARKED));
        vocab.insert("\u{FFFD}".into(), serde_json::json!(REPLACEMENT));
        let added: Vec<serde_json::Value> = self
            .added
            .iter()
            .map(|token| {
                vocab.insert(token.content.clone(), serde_json::json!(token.id));
                serde_json::json!({
                    "id": token.id, "content": token.content, "special": token.special,
                    "single_word": false, "lstrip": false, "rstrip": false,
                    "normalized": token.normalized
                })
            })
            .collect();
        let definition = serde_json::json!({
            "version": "1.0",
            "added_tokens": added,
            "normalizer": self.normalizer,
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
            "decoder": self.decoder,
        });
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap()
    }

    fn describe(&self) -> String {
        let stage = |value: &serde_json::Value| match value["type"].as_str() {
            Some("Replace") => format!(
                "Replace({:?}->{:?})",
                value["pattern"]["String"].as_str().unwrap_or_default(),
                value["content"].as_str().unwrap_or_default()
            ),
            Some(kind) => kind.to_string(),
            None => value.to_string(),
        };
        let chain = match self.decoder["decoders"].as_array() {
            Some(decoders) => decoders.iter().map(stage).collect::<Vec<_>>().join(", "),
            None => format!("bare {}", stage(&self.decoder)),
        };
        let normalizer = self
            .normalizer
            .as_ref()
            .map_or_else(|| "none".to_string(), |value| value.to_string());
        let added: Vec<String> = self
            .added
            .iter()
            .map(|token| {
                format!(
                    "{:?}@{}{}{}",
                    token.content,
                    token.id,
                    if token.special { " special" } else { "" },
                    if token.normalized { " normalized" } else { "" }
                )
            })
            .collect();
        format!(
            "chain [{chain}]; normalizer {normalizer}; added [{}]",
            added.join(", ")
        )
    }

    /// The class of the chain, for the failure table.
    fn chain_class(&self) -> String {
        let Some(decoders) = self.decoder["decoders"].as_array() else {
            return "bare ByteFallback".into();
        };
        let at = decoders
            .iter()
            .position(|value| value["type"] == "ByteFallback")
            .unwrap();
        let ahead = if decoders[..at].iter().all(|value| *value == marker()) {
            "ahead modeled"
        } else if decoders[..at].iter().any(|value| value["type"] == "Fuse") {
            "Fuse ahead"
        } else {
            "Replace ahead"
        };
        let behind = &decoders[at + 1..];
        let fuse = serde_json::json!({"type": "Fuse"});
        let strip = serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
        let behind = if behind.is_empty()
            || *behind == [fuse.clone()]
            || *behind == [fuse.clone(), strip.clone()]
        {
            "behind modeled"
        } else if behind
            .iter()
            .any(|value| value["type"] == "Replace" && value["content"] == "?")
        {
            "Replace(U+FFFD->?) behind"
        } else if behind.iter().any(|value| value["type"] == "Replace") {
            "Replace(U+FFFD->ok U+FFFD) behind"
        } else {
            "Strip before Fuse or no Fuse behind"
        };
        format!("{ahead}, {behind}")
    }
}

/// An id sequence: segments of text, valid byte runs, runs cut short and
/// invalid runs, with some ids swapped for added tokens.
fn draw_ids(rng: &mut Rng, case: &Case) -> Vec<u32> {
    let text = [X, Q, AT, MARKED, REPLACEMENT, EOS, NO_TOKEN];
    let valid: [&[u8]; 5] = [
        &[0xC3, 0xA9],
        &[0xE6, 0x97, 0xA5],
        &[0xEF, 0xBF, 0xBD],
        &[0x41],
        &[0xE2, 0x82, 0xAC],
    ];
    let cut: [&[u8]; 3] = [&[0xC3], &[0xE6, 0x97], &[0xE2, 0x82]];
    let invalid: [&[u8]; 5] = [
        &[0xFF],
        &[0x80],
        &[0xA9],
        &[0xC3, 0x41],
        &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
    ];
    let mut ids = Vec::new();
    for _ in 0..1 + rng.below(6) {
        match rng.below(4) {
            0 => ids.push(rng.pick(&text)),
            1 => ids.extend(rng.pick(&valid).iter().map(|&value| byte(value))),
            2 => ids.extend(rng.pick(&cut).iter().map(|&value| byte(value))),
            _ => ids.extend(rng.pick(&invalid).iter().map(|&value| byte(value))),
        }
    }
    ids.truncate(14);
    for id in &mut ids {
        if rng.percent(15) {
            *id = rng.pick(&case.added).id;
        }
    }
    ids
}

/// The bytes `std::str::from_utf8` leaves as the valid start of a character
/// and nothing more at the end of `bytes`, past any invalid sequence: the
/// character a stream's end cuts short.
fn cut_short(bytes: &[u8]) -> usize {
    let mut index = 0;
    while index < bytes.len() {
        match std::str::from_utf8(&bytes[index..]) {
            Ok(_) => return 0,
            Err(error) => match error.error_len() {
                Some(invalid) => index += error.valid_up_to() + invalid,
                None => return bytes.len() - index - error.valid_up_to(),
            },
        }
    }
    0
}

/// The byte `ByteFallback` reads in `token`, by its own test.
fn byte_of(token: &str) -> Option<u8> {
    (token.len() == 6 && token.starts_with("<0x") && token.ends_with('>'))
        .then(|| u8::from_str_radix(&token[3..5], 16).ok())
        .flatten()
}

/// What each id is where `ByteFallback` reads it: `None` for an id the
/// decode drops (a skipped special token, an id with no token), else the
/// byte `ByteFallback` reads in it, if any. The decode's spellings run
/// through the decoder's own stages ahead of `ByteFallback`; `None` in all
/// where those stages do not keep one token per token (`Fuse`).
fn byte_view(
    native: &tokenizers::Tokenizer,
    ids: &[u32],
    skip: bool,
) -> Option<Vec<Option<Option<u8>>>> {
    byte_view_as(native, ids, skip, false)
}

/// [`byte_view`], or, `by_content`, the byte of each id's content as the
/// stream's table reads it where a stage ahead of `ByteFallback` is not the
/// marker alone (an added token's content, else its vocabulary spelling;
/// an id with no token is no byte, which splits a run, as in the table).
fn byte_view_as(
    native: &tokenizers::Tokenizer,
    ids: &[u32],
    skip: bool,
    by_content: bool,
) -> Option<Vec<Option<Option<u8>>>> {
    let added = native.get_added_vocabulary();
    if by_content {
        let decoder = added.get_added_tokens_decoder();
        return Some(
            ids.iter()
                .map(|&id| {
                    // The table splits a run at an id with no token.
                    let Some(spelling) = native.id_to_token(id) else {
                        return Some(None);
                    };
                    if skip && added.is_special_token(&spelling) {
                        return None;
                    }
                    let content = decoder
                        .get(&id)
                        .map_or(spelling, |token| token.content.clone());
                    Some(byte_of(&content))
                })
                .collect(),
        );
    }
    let mut kept = Vec::new();
    let mut spellings = Vec::new();
    for (index, &id) in ids.iter().enumerate() {
        let Some(spelling) = native.id_to_token(id) else {
            continue;
        };
        if skip && added.is_special_token(&spelling) {
            continue;
        }
        kept.push(index);
        spellings.push(spelling);
    }
    let value = serde_json::to_value(native.get_decoder().unwrap()).unwrap();
    let ahead: Vec<serde_json::Value> = match value["decoders"].as_array() {
        None => Vec::new(),
        Some(decoders) => decoders
            .iter()
            .take_while(|value| value["type"] != "ByteFallback")
            .cloned()
            .collect(),
    };
    let count = spellings.len();
    for stage in ahead {
        let stage: DecoderWrapper = serde_json::from_value(stage).unwrap();
        spellings = stage.decode_chain(spellings).unwrap();
    }
    if spellings.len() != count {
        return None;
    }
    let mut view = vec![None; ids.len()];
    for (index, spelling) in kept.into_iter().zip(&spellings) {
        view[index] = Some(byte_of(spelling));
    }
    Some(view)
}

/// How many ids at the end of `ids` (none before `held`) the end cuts as a
/// character cut short, by the bytes `ByteFallback` reads (`byte_view`).
fn end_cut(view: Option<&[Option<Option<u8>>]>, held: usize) -> usize {
    let Some(view) = view else {
        return 0;
    };
    let mut run = Vec::new();
    for (index, entry) in view.iter().enumerate().rev() {
        match entry {
            None => {}
            Some(Some(value)) => run.push((index, *value)),
            Some(None) => break,
        }
    }
    run.reverse();
    let bytes: Vec<u8> = run.iter().map(|&(_, value)| value).collect();
    let cut = cut_short(&bytes);
    if cut == 0 {
        return 0;
    }
    let first = run[run.len() - cut].0;
    if first < held {
        return 0;
    }
    view.len() - first
}

/// Where the text of the open byte run begins in `accepted`, the text of
/// `ids[..end]`: the length of the text of the ids before the run's first
/// byte, where `accepted` starts with it; else `accepted.len()`.
fn run_start(
    native: &tokenizers::Tokenizer,
    view: Option<&[Option<Option<u8>>]>,
    ids: &[u32],
    end: usize,
    accepted: &str,
    skip: bool,
) -> usize {
    let Some(view) = view else {
        return accepted.len();
    };
    let stable = view[..end]
        .iter()
        .rposition(|entry| matches!(entry, Some(None)))
        .map_or(0, |index| index + 1);
    if view[stable..end].iter().all(Option::is_none) {
        return accepted.len();
    }
    let text = native.decode(&ids[..stable], skip).unwrap();
    if accepted.starts_with(text.as_str()) {
        text.len()
    } else {
        accepted.len()
    }
}

/// The bytes of the run open at `end` (back to the last id before it that
/// renders text), up to `until` or the next id that renders text.
fn run_bytes(view: Option<&[Option<Option<u8>>]>, end: usize, until: usize) -> Option<Vec<u8>> {
    let view = view?;
    let start = view[..end]
        .iter()
        .rposition(|entry| matches!(entry, Some(None)))
        .map_or(0, |index| index + 1);
    Some(
        view[start..until]
            .iter()
            .map_while(|entry| match entry {
                Some(None) => None,
                Some(Some(byte)) => Some(Some(*byte)),
                None => Some(None),
            })
            .flatten()
            .collect(),
    )
}

/// The rest of `decoded` past what `emitted` covers, where the decode no
/// longer starts with it: past the common prefix (not past `run_start`),
/// one U+FFFD skipped for every byte of the emitted text past it where the
/// decode has that many.
fn remainder(decoded: &str, emitted: &str, run_start: usize) -> String {
    let common = decoded
        .char_indices()
        .zip(emitted.chars())
        .find(|((_, a), b)| a != b)
        .map_or_else(|| decoded.len().min(emitted.len()), |((index, _), _)| index)
        .min(run_start);
    let rewritten = emitted.len() - common;
    let rest = &decoded[common..];
    let replacements = rest.chars().take_while(|&c| c == '\u{FFFD}').count();
    if rewritten > 0 && replacements >= rewritten {
        rest['\u{FFFD}'.len_utf8() * rewritten..].to_string()
    } else {
        rest.to_string()
    }
}

/// The general form's text past the first `seed` ids (the seed's decode is
/// context, less a character it ends cut short where `seed_cut` says so):
/// each step decodes the ids from the stream's start with the `tokenizers`
/// decoder, holds while that ends in U+FFFD, and
/// emits what grew past the text it last emitted from, or, where the decode
/// no longer starts with that, the remainder; the end cuts a character cut
/// short where `cut` says so. Where a seed ends in a character cut short
/// and generated ids follow, either reading is the general form's.
fn general_form(
    native: &tokenizers::Tokenizer,
    ids: &[u32],
    seed: usize,
    skip: bool,
    seed_cut: bool,
    cut: bool,
) -> String {
    general_form_as(native, ids, seed, skip, seed_cut, cut, (false, false))
}

/// [`general_form`] with the steps' and the end's byte views read by content
/// where `by_content` says so (see [`byte_view_as`]).
fn general_form_as(
    native: &tokenizers::Tokenizer,
    ids: &[u32],
    seed: usize,
    skip: bool,
    seed_cut: bool,
    cut: bool,
    by_content: (bool, bool),
) -> String {
    let view = byte_view_as(native, ids, skip, by_content.0);
    let view = view.as_deref();
    let end_view = byte_view_as(native, ids, skip, by_content.1);
    // A seed that ends in a character cut short keeps those bytes as
    // context: the text the generated bytes complete is generated text.
    let open = if seed_cut && seed > 0 {
        end_cut(byte_view(native, &ids[..seed], skip).as_deref(), 0)
    } else {
        0
    };
    let mut accepted = native.decode(&ids[..seed - open], skip).unwrap();
    let mut emitted = String::new();
    let mut held = seed - open;
    let take = |decoded: String,
                accepted: &mut String,
                emitted: &mut String,
                end: usize,
                decoded_end: usize| {
        // Where the emitted text ends in an open byte run that the decode
        // now renders invalid, the decode rewrote it, even where its text
        // still starts with the emitted text (a literal U+FFFD in bytes).
        let start = run_start(native, view, ids, end, accepted, skip);
        let rewritten = start < accepted.len()
            && run_bytes(view, end, end).is_some_and(|bytes| std::str::from_utf8(&bytes).is_ok())
            && run_bytes(view, end, decoded_end)
                .is_some_and(|bytes| std::str::from_utf8(&bytes).is_err());
        match decoded.strip_prefix(accepted.as_str()) {
            Some(rest) if !rewritten => emitted.push_str(rest),
            _ => emitted.push_str(&remainder(&decoded, accepted, start)),
        }
        *accepted = decoded;
    };
    for end in seed + 1..=ids.len() {
        let decoded = native.decode(&ids[..end], skip).unwrap();
        if !decoded.ends_with('\u{FFFD}') {
            take(decoded, &mut accepted, &mut emitted, held, end);
            held = end;
        }
    }
    let cut = if cut {
        end_cut(end_view.as_deref(), held)
    } else {
        0
    };
    let decoded = native.decode(&ids[..ids.len() - cut], skip).unwrap();
    take(decoded, &mut accepted, &mut emitted, held, ids.len() - cut);
    emitted
}

/// The offset algorithm `DecodeStream` runs, over the `tokenizers` decode:
/// each step decodes the window from the prefix offset with and without the
/// new ids and emits the growth past the shorter text's length; the end
/// decodes the ids past the read offset on their own, less a character cut
/// short where `cut` says so.
fn offset_form(
    native: &tokenizers::Tokenizer,
    ids: &[u32],
    seed: usize,
    skip: bool,
    cut: bool,
) -> String {
    offset_form_as(native, ids, seed, skip, cut, false)
}

/// [`offset_form`] with the end's byte view read by content where
/// `by_content` says so (see [`byte_view_as`]).
fn offset_form_as(
    native: &tokenizers::Tokenizer,
    ids: &[u32],
    seed: usize,
    skip: bool,
    cut: bool,
    by_content: bool,
) -> String {
    let mut prefix_offset = seed.saturating_sub(5);
    let mut read_offset = seed;
    let mut emitted = String::new();
    for end in seed + 1..=ids.len() {
        let prefix = native
            .decode(&ids[prefix_offset..read_offset], skip)
            .unwrap();
        let text = native.decode(&ids[prefix_offset..end], skip).unwrap();
        if text.len() > prefix.len() && !text.ends_with('\u{FFFD}') {
            let mut split = prefix.len();
            while !text.is_char_boundary(split) {
                split -= 1;
            }
            emitted.push_str(&text[split..]);
            prefix_offset = read_offset;
            read_offset = end;
        }
    }
    if read_offset < ids.len() {
        let held = &ids[read_offset..];
        let cut = if cut {
            end_cut(byte_view_as(native, held, skip, by_content).as_deref(), 0)
        } else {
            0
        };
        emitted.push_str(&native.decode(&held[..held.len() - cut], skip).unwrap());
    }
    emitted
}

/// The steps of one stream path over `ids` (past `seed` of them), and its
/// end as the last step.
fn steps_of(
    path: Path,
    tokenizer: &Arc<dyn TokenizerTrait>,
    ids: &[u32],
    seed: usize,
    skip: bool,
) -> Vec<String> {
    // A panic is a fault: its steps are one text no reading holds.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        steps_unguarded(path, tokenizer, ids, seed, skip)
    }))
    .unwrap_or_else(|_| vec!["PANIC".to_string()])
}

fn steps_unguarded(
    path: Path,
    tokenizer: &Arc<dyn TokenizerTrait>,
    ids: &[u32],
    seed: usize,
    skip: bool,
) -> Vec<String> {
    let (prompt, generated) = ids.split_at(seed);
    match path {
        Path::StopDecoder => {
            let mut decoder =
                StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), skip);
            let text = |output| match output {
                SequenceDecoderOutput::Text(text) => text,
                _ => String::new(),
            };
            let mut steps: Vec<String> = generated
                .iter()
                .map(|&id| text(decoder.process_token(id).unwrap()))
                .collect();
            steps.push(text(decoder.finish().unwrap()));
            steps
        }
        Path::DecodeStream => {
            let mut stream = DecodeStream::new(tokenizer.clone(), prompt, skip);
            let mut steps: Vec<String> = generated
                .iter()
                .map(|&id| stream.step(id).unwrap().unwrap_or_default())
                .collect();
            steps.push(stream.flush().unwrap().unwrap_or_default());
            steps
        }
        Path::Sequence => {
            let mut sequence = if seed == 0 {
                llm_tokenizer::Sequence::new_with_options(tokenizer.clone(), skip)
            } else {
                llm_tokenizer::Sequence::with_tokens_and_options(
                    tokenizer.clone(),
                    prompt.to_vec(),
                    skip,
                )
            };
            let mut steps: Vec<String> = generated
                .iter()
                .map(|&id| sequence.append_token(id).unwrap())
                .collect();
            steps.push(sequence.finish().unwrap());
            steps
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    StopDecoder,
    DecodeStream,
    Sequence,
}

/// `text` less the seed's text `seed`, a replacement character the seed
/// ends in dropped where the text no longer starts with it (a character
/// the seed's end cut short, completed or made invalid by later ids).
fn less_seed(text: &str, seed: &str) -> Option<String> {
    let mut seed = seed;
    loop {
        if let Some(rest) = text.strip_prefix(seed) {
            return Some(rest.to_string());
        }
        seed = seed.strip_suffix('\u{FFFD}')?;
    }
}

/// The decode's two stream readings, rebuilt from the decoder's own
/// stages: the whole decode with a trailing character cut short left out,
/// and the same where each byte run streams a character as soon as it
/// completes (before a later byte makes the run invalid). `None` where the
/// bytes `ByteFallback` reads cannot be told (no top-level `ByteFallback`,
/// a stage ahead of it that changes the count of tokens) or the rebuild
/// does not give the decode.
fn readings(native: &tokenizers::Tokenizer, ids: &[u32], skip: bool) -> Option<(String, String)> {
    use tokenizers::decoders::byte_fallback::ByteFallback;
    let added = native.get_added_vocabulary();
    let tokens: Vec<String> = ids
        .iter()
        .filter_map(|&id| native.id_to_token(id))
        .filter(|token| !skip || !added.is_special_token(token))
        .collect();
    let (ahead, behind): (&[DecoderWrapper], &[DecoderWrapper]) = match native.get_decoder()? {
        DecoderWrapper::ByteFallback(_) => (&[], &[]),
        DecoderWrapper::Sequence(sequence) => {
            let decoders = sequence.get_decoders();
            let at = decoders
                .iter()
                .position(|decoder| matches!(decoder, DecoderWrapper::ByteFallback(_)))?;
            (&decoders[..at], &decoders[at + 1..])
        }
        _ => return None,
    };
    let count = tokens.len();
    let mut tokens = tokens;
    for stage in ahead {
        tokens = stage.decode_chain(tokens).ok()?;
    }
    if tokens.len() != count {
        return None;
    }
    let render = |list: Vec<String>, streamed: bool| -> Option<String> {
        let mut list = if streamed {
            split_byte_fallback(list)
        } else {
            ByteFallback::default().decode_chain(list).ok()?
        };
        for stage in behind {
            list = stage.decode_chain(list).ok()?;
        }
        Some(list.concat())
    };
    if render(tokens.clone(), false)? != native.decode(ids, skip).ok()? {
        return None;
    }
    let bytes: Vec<Option<u8>> = tokens.iter().map(|token| byte_of(token)).collect();
    let start = bytes
        .iter()
        .rposition(Option::is_none)
        .map_or(0, |index| index + 1);
    let run: Vec<u8> = bytes[start..].iter().flatten().copied().collect();
    let cut = cut_short(&run);
    let kept = tokens[..tokens.len() - cut].to_vec();
    Some((render(kept.clone(), false)?, render(kept, true)?))
}

/// `ByteFallback`, but a character streams as soon as its bytes complete
/// with nothing invalid pending; once a run turns invalid the rest of it is
/// one replacement character a byte.
fn split_byte_fallback(tokens: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut invalid = false;
    let flush = |pending: &mut Vec<u8>, out: &mut Vec<String>, invalid: bool| {
        if pending.is_empty() {
            return;
        }
        match (invalid, String::from_utf8(pending.clone())) {
            (false, Ok(text)) => out.push(text),
            _ => out.extend(std::iter::repeat_n("\u{FFFD}".to_string(), pending.len())),
        }
        pending.clear();
    };
    for token in tokens {
        match byte_of(&token) {
            Some(byte) => {
                if invalid {
                    out.push("\u{FFFD}".into());
                    continue;
                }
                pending.push(byte);
                match std::str::from_utf8(&pending) {
                    Ok(text) => {
                        out.push(text.to_string());
                        pending.clear();
                    }
                    Err(error) if error.error_len().is_some() => {
                        invalid = true;
                        flush(&mut pending, &mut out, true);
                    }
                    Err(_) => {}
                }
            }
            None => {
                flush(&mut pending, &mut out, invalid);
                invalid = false;
                out.push(token);
            }
        }
    }
    flush(&mut pending, &mut out, invalid);
    out
}

/// What a path got wrong on one sequence: `a` (the text in all is neither
/// reference) or `b` (a step emitted text the accepted text does not start
/// with), with what it gave and the references.
#[derive(Clone, Debug)]
struct Fault {
    property: char,
    steps: Vec<String>,
    whole: Option<String>,
    general: String,
}

/// [`check`], and no fault where a reference cannot be computed (the
/// `tokenizers` crate panics on a list it builds for one, as its `Strip`
/// with a stop does on an empty token).
fn checked(
    path: Path,
    native: &tokenizers::Tokenizer,
    tokenizer: &Arc<dyn TokenizerTrait>,
    modeled: bool,
    ids: &[u32],
    seed: usize,
    skip: bool,
) -> Option<Fault> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        check(path, native, tokenizer, modeled, ids, seed, skip)
    }))
    .unwrap_or(None)
}

/// The fault of `path` on `ids`, if any.
fn check(
    path: Path,
    native: &tokenizers::Tokenizer,
    tokenizer: &Arc<dyn TokenizerTrait>,
    modeled: bool,
    ids: &[u32],
    seed: usize,
    skip: bool,
) -> Option<Fault> {
    let steps = steps_of(path, tokenizer, ids, seed, skip);
    let all: String = steps.concat();
    let whole = native.decode(ids, skip).unwrap();
    let whole = if seed == 0 {
        Some(whole)
    } else {
        let prompt = native.decode(&ids[..seed], skip).unwrap();
        whole.strip_prefix(prompt.as_str()).map(str::to_string)
    };
    let mut accepted: Vec<String> = whole.iter().cloned().collect();
    // On a modeled chain the streams owe a stream reading of the decode
    // (`readings`), not the general form's text: the general form is the
    // algorithm under test.
    let read = readings(native, ids, skip);
    if let Some((dcut, rcut)) = &read {
        let seed_text = if seed == 0 {
            String::new()
        } else {
            readings(native, &ids[..seed], skip)
                .map_or_else(|| native.decode(&ids[..seed], skip).unwrap(), |r| r.0)
        };
        accepted.extend(
            [dcut, rcut]
                .into_iter()
                .filter_map(|t| less_seed(t, &seed_text)),
        );
    }
    let general_forms = !modeled || read.is_none();
    for cut in [true, false] {
        if !general_forms {
            break;
        }
        for seed_cut in [true, false] {
            accepted.push(general_form(native, ids, seed, skip, seed_cut, cut));
        }
        if path == Path::DecodeStream {
            accepted.push(offset_form(native, ids, seed, skip, cut));
        }
    }
    if path == Path::DecodeStream && !general_forms {
        for cut in [true, false] {
            accepted.push(offset_form(native, ids, seed, skip, cut));
        }
    }
    let general = accepted.last().cloned().unwrap_or_default();
    let fault = |property| {
        Some(Fault {
            property,
            steps: steps.clone(),
            whole: whole.clone(),
            general: general.clone(),
        })
    };
    let Some(matched) = accepted.iter().find(|text| **text == all) else {
        let mut so_far = String::new();
        for step in &steps {
            so_far.push_str(step);
            if !accepted
                .iter()
                .any(|text| text.starts_with(so_far.as_str()))
            {
                return fault('b');
            }
        }
        return fault('a');
    };
    let mut so_far = String::new();
    for step in &steps {
        so_far.push_str(step);
        if !matched.starts_with(so_far.as_str()) {
            return fault('b');
        }
    }
    None
}

/// Whether a text fault (never a panic) is outside what this test holds,
/// or is the exact text of one stated class. The test holds the streams
/// this change alters: unseeded streams on chains whose stages ahead of
/// `ByteFallback` are `Replace` or `Strip` stages other than the marker
/// alone, with none, `Fuse`, or `Fuse` then a trailing `Strip` behind it.
/// There the text must be the decode's reading, or exactly: a lost run's
/// text, the general form read by the steps' table with the end read by it
/// or through the decoder, `DecodeStream`'s offset form, or steps that the
/// table, not the decode, decides for an id before the trailing run.
fn stated_limit(
    path: Path,
    case: &Case,
    native: &tokenizers::Tokenizer,
    ids: &[u32],
    seed: usize,
    skip: bool,
    fault: &Fault,
) -> bool {
    let class = case.chain_class();
    // Outside the streams this change alters (unseeded streams on chains
    // whose stages ahead of `ByteFallback` are `Replace` and `Strip` stages
    // other than the marker alone, and whose stages behind are none, `Fuse`,
    // or `Fuse` then a trailing `Strip`: where the end reads a run through
    // those stages), the streams run the code they ran before it, held to
    // that code's text by the outside sweep: only a panic, which is never
    // stated, is a fault there.
    if seed > 0 || class != "Replace ahead, behind modeled" {
        return true;
    }
    let text = fault.steps.concat();
    let by_content = true;
    // An id whose content the steps' table reads as another byte (or none)
    // than the decode reads in its spelling, standing before the trailing
    // run the end reads: the steps hold, send and rewrite text by the table,
    // as before this change, held to that by the outside sweep.
    if let (Some(content), Some(spelling)) = (
        byte_view_as(native, ids, skip, true),
        byte_view(native, ids, skip),
    ) {
        let trailing = content
            .iter()
            .rposition(|entry| matches!(entry, Some(None)))
            .map_or(0, |index| index + 1);
        if (0..trailing).any(|index| content[index] != spelling[index]) {
            return true;
        }
    }
    // A lost run (four pending bytes, as the steps' table reads them, that
    // cannot become valid): the steps' lost-run code is the code they ran
    // before this change, held to it by the outside sweep. Its plain form,
    // one bare U+FFFD a byte, is checked here; a run whose window the end
    // decodes again is left to the sweep.
    if let Some(reading) = lost_run_reading(native, ids, skip, by_content) {
        return reading == text || fault.property == 'b' || ends_rereading_lost_run(&fault.steps);
    }
    // A stage ahead other than the marker: the steps read the byte table by
    // content, and the end reads it by content or through the decoder.
    // The steps read the byte table by content, and the end reads it by
    // content or through the decoder; `DecodeStream`'s own steps run their
    // offset form.
    let views = [(true, true), (true, false)];
    views.into_iter().any(|views| {
        [true, false]
            .into_iter()
            .any(|cut| general_form_as(native, ids, 0, skip, false, cut, views) == text)
    }) || (path == Path::DecodeStream
        && [(true, true), (true, false), (false, false)]
            .into_iter()
            .any(|(cut, by_content)| offset_form_as(native, ids, 0, skip, cut, by_content) == text))
}

/// Whether a stream's end sent text after a lost run's steps had sent its
/// replacement characters: the end decoded the run's window again.
fn ends_rereading_lost_run(steps: &[String]) -> bool {
    steps.last().is_some_and(|end| !end.is_empty())
        && steps
            .iter()
            .rev()
            .skip(1)
            .any(|step| step.contains('\u{FFFD}'))
}

/// The text a stream sends where a byte run is lost (four bytes held while
/// the window's text ends in U+FFFD that are no valid UTF-8): each byte of the run
/// from there on is one bare U+FFFD, sent past the stages behind
/// `ByteFallback`; every other stretch of ids is its decode, and a
/// character the end cuts short is left out. The bytes are read as the
/// steps' table reads them (`by_content`, see [`byte_view_as`]). `None`
/// where no run is lost.
fn lost_run_reading(
    native: &tokenizers::Tokenizer,
    ids: &[u32],
    skip: bool,
    by_content: bool,
) -> Option<String> {
    let view = byte_view_as(native, ids, skip, by_content)?;
    let mut out = String::new();
    let mut pending: Vec<usize> = Vec::new();
    let mut lost_any = false;
    let mut lost = false;
    let mut text_from = 0;
    let decode = |range: &[u32]| native.decode(range, skip).unwrap_or_default();
    for (index, entry) in view.iter().enumerate() {
        match entry {
            None => {}
            Some(Some(_)) if lost => {
                out.push_str(&decode(&ids[text_from..index]));
                out.push('\u{FFFD}');
                text_from = index + 1;
            }
            Some(Some(_)) => {
                pending.push(index);
                // Held while the window's text ends in U+FFFD, as the steps
                // hold it; four held bytes that are no valid UTF-8 are lost.
                if !decode(&ids[text_from..=index]).ends_with('\u{FFFD}') {
                    pending.clear();
                    continue;
                }
                let bytes: Vec<u8> = pending
                    .iter()
                    .filter_map(|&at| view[at].flatten())
                    .collect();
                match std::str::from_utf8(&bytes) {
                    Err(error) if bytes.len() >= LOST_RUN && error.error_len().is_some() => {
                        out.push_str(&decode(&ids[text_from..pending[0]]));
                        out.push_str(&"\u{FFFD}".repeat(pending.len()));
                        text_from = index + 1;
                        pending.clear();
                        lost = true;
                        lost_any = true;
                    }
                    _ => {}
                }
            }
            Some(None) => {
                lost = false;
                pending.clear();
            }
        }
    }
    if !lost_any {
        return None;
    }
    let bytes: Vec<u8> = pending
        .iter()
        .filter_map(|&at| view[at].flatten())
        .collect();
    let cut = if lost { 0 } else { cut_short(&bytes) };
    let end = if cut > 0 {
        pending[pending.len() - cut]
    } else {
        ids.len()
    };
    out.push_str(&decode(&ids[text_from..end.max(text_from)]));
    Some(out)
}

/// One class of the failure table, with its first example shrunk.
struct Class {
    count: usize,
    case: Case,
    ids: Vec<u32>,
    seed: usize,
    skip: bool,
    fault: Fault,
}

/// `ids` with ids dropped while `path` still fails with the same property.
#[expect(clippy::too_many_arguments)]
fn shrink(
    path: Path,
    property: char,
    native: &tokenizers::Tokenizer,
    tokenizer: &Arc<dyn TokenizerTrait>,
    modeled: bool,
    ids: &[u32],
    seed: usize,
    skip: bool,
) -> (Vec<u32>, usize, Fault) {
    let mut ids = ids.to_vec();
    let mut seed = seed;
    let mut fault = checked(path, native, tokenizer, modeled, &ids, seed, skip).unwrap();
    let mut index = 0;
    while index < ids.len() {
        let mut fewer = ids.clone();
        fewer.remove(index);
        let fewer_seed = if index < seed { seed - 1 } else { seed };
        let valid = fewer_seed < fewer.len() && (seed == 0 || fewer_seed > 0);
        match valid
            .then(|| checked(path, native, tokenizer, modeled, &fewer, fewer_seed, skip))
            .flatten()
        {
            Some(found) if found.property == property => {
                ids = fewer;
                seed = fewer_seed;
                fault = found;
            }
            _ => index += 1,
        }
    }
    (ids, seed, fault)
}

/// Runs the oracle over `files` generated files and `sequences` id sequences
/// each, and returns the failure table, one line a class.
fn failure_table(files: usize, sequences: usize) -> Vec<String> {
    let mut classes: std::collections::BTreeMap<String, Class> = Default::default();
    let mut rng = Rng(0x5DEE_CE66_D1CE_4E5B);
    for _ in 0..files {
        let case = generate(&mut rng);
        let native = case.native();
        let tokenizer: Arc<dyn TokenizerTrait> = Arc::new(
            llm_tokenizer::HuggingFaceTokenizer::from_tokenizer(native.clone()),
        );
        let modeled = matches!(
            case.chain_class().as_str(),
            "bare ByteFallback" | "ahead modeled, behind modeled"
        );
        for _ in 0..sequences {
            let ids = draw_ids(&mut rng, &case);
            // A sequence whose whole decode the `tokenizers` crate fails on
            // (its `Strip` with a stop on an empty token) owes nothing.
            let decodes = |ids: &[u32], skip| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    native.decode(ids, skip).is_ok()
                }))
                .unwrap_or(false)
            };
            if !(1..=ids.len()).all(|end| decodes(&ids[..end], false) && decodes(&ids[..end], true))
            {
                continue;
            }
            let seed = if ids.len() >= 2 && rng.percent(40) {
                1 + rng.below(ids.len() - 1)
            } else {
                0
            };
            for skip in [false, true] {
                let paths: &[Path] = if seed == 0 {
                    &[Path::StopDecoder, Path::DecodeStream, Path::Sequence]
                } else {
                    &[Path::DecodeStream, Path::Sequence]
                };
                for &path in paths {
                    let Some(fault) = checked(path, &native, &tokenizer, modeled, &ids, seed, skip)
                    else {
                        continue;
                    };
                    let key = format!(
                        "{}{path:?}{} ({}) on {}",
                        if !fault.steps.iter().any(|step| step == "PANIC")
                            && stated_limit(path, &case, &native, &ids, seed, skip, &fault)
                        {
                            "stated: "
                        } else {
                            ""
                        },
                        if seed > 0 { " seeded" } else { "" },
                        fault.property,
                        case.chain_class()
                    );
                    if let Some(class) = classes.get_mut(&key) {
                        class.count += 1;
                        continue;
                    }
                    let (ids, seed, fault) = shrink(
                        path,
                        fault.property,
                        &native,
                        &tokenizer,
                        modeled,
                        &ids,
                        seed,
                        skip,
                    );
                    classes.insert(
                        key,
                        Class {
                            count: 1,
                            case: case.clone(),
                            ids,
                            seed,
                            skip,
                            fault,
                        },
                    );
                }
            }
        }
    }
    classes
        .into_iter()
        .map(|(key, class)| {
            format!(
                "{key}: {} failing; shrunk: {}; ids {:?} seed {} skip {}; steps {:?}; whole {:?}; general {:?}",
                class.count,
                class.case.describe(),
                class.ids,
                class.seed,
                class.skip,
                class.fault.steps,
                class.fault.whole,
                class.fault.general,
            )
        })
        .collect()
}

/// Fails, with the whole table, where a class beyond the stated limits
/// has a failure.
fn assert_no_owed_class(table: &[String]) {
    let owed = table
        .iter()
        .filter(|line| !line.starts_with("stated: "))
        .count();
    assert_eq!(
        owed,
        0,
        "{owed} failure classes beyond the stated limits:\n{}",
        table.join("\n")
    );
}

#[test]
fn streams_give_the_decode_on_generated_byte_fallback_files() {
    assert_no_owed_class(&failure_table(160, 24));
}

#[test]
#[ignore = "a long sweep: run with --ignored"]
fn streams_give_the_decode_on_generated_byte_fallback_files_long() {
    assert_no_owed_class(&failure_table(2_000, 24));
}
