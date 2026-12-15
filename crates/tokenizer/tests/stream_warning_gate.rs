//! Invalid-UTF-8 warning gate on a byte-level `Sequence` stream, isolated in
//! its own test binary so no parallel test thread can race `tracing`'s global
//! callsite interest cache.

#![expect(
    clippy::expect_used,
    reason = "test setup and reference failures must fail the test"
)]

use std::sync::{Arc, Mutex};

use llm_tokenizer::{sequence::Sequence, traits::Tokenizer, HuggingFaceTokenizer};
use tokenizers::{
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{Merges, Vocab, BPE},
    pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer,
    Tokenizer as HfTokenizer,
};
use tracing::{span, subscriber, Event, Level, Metadata, Subscriber};

struct Warnings(Arc<Mutex<Vec<String>>>);

impl Subscriber for Warnings {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() == Level::WARN
    }

    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }

    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}

    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}

    fn enter(&self, _: &span::Id) {}

    fn exit(&self, _: &span::Id) {}

    fn event(&self, event: &Event<'_>) {
        if *event.metadata().level() == Level::WARN {
            self.0.lock().expect("warnings").push(format!("{event:?}"));
        }
    }
}

fn capture_warnings(run: impl FnOnce()) -> Vec<String> {
    let warnings = Arc::new(Mutex::new(Vec::new()));
    subscriber::with_default(Warnings(Arc::clone(&warnings)), run);
    let mut events = warnings.lock().expect("warnings");
    std::mem::take(&mut *events)
}

/// Minimal byte-level BPE tokenizer with all 256 byte tokens (same alphabet
/// order as `tokenizers::pre_tokenizers::byte_level::ByteLevel`).
fn byte_level_tokenizer() -> (Arc<dyn Tokenizer>, u32, u32) {
    let mut alphabet: Vec<char> = ByteLevelPreTokenizer::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let mut vocab = Vocab::default();
    for (id, ch) in alphabet.into_iter().enumerate() {
        vocab.insert(ch.to_string(), id as u32);
    }
    let model = BPE::builder()
        .vocab_and_merges(vocab, Merges::new())
        .build()
        .expect("bpe");
    let mut hf = HfTokenizer::new(model);
    hf.with_pre_tokenizer(Some(ByteLevelPreTokenizer::default()));
    hf.with_decoder(Some(ByteLevelDecoder::default()));
    // Byte 0x80 (stray continuation byte) maps to U+0144 ('ń') in GPT-2 byte-level alphabet;
    // look it up via encoding a raw byte token rather than hardcoding the code point.
    let h = hf.token_to_id("h").expect("h");
    // Find a lone invalid byte token through the library decoder, without
    // touching `ByteLevelIncremental` before the warning subscriber is active.
    let stray = (0..256u32)
        .find(|&id| hf.decode(&[id], false).ok().as_deref() == Some("\u{FFFD}"))
        .expect("an invalid byte token");
    let tok: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
    assert!(tok.token_to_id("h") == Some(h));
    (tok, stray, h)
}

/// One test function in this binary: captures warning events sequentially on
/// the sole thread through `Sequence::append_token_into` (`step_into`) and
/// `Sequence::append_token` (`step`), before and after `Sequence::clear`
/// (`reset`).
#[test]
fn byte_level_stream_warns_once_per_stream_and_again_after_clear() {
    let (tok, stray, h) = byte_level_tokenizer();
    for use_into in [true, false] {
        let mut seq = Sequence::new(Arc::clone(&tok));
        let feed = |seq: &mut Sequence, ids: &[u32]| {
            let mut out = String::new();
            let warnings = capture_warnings(|| {
                for &id in ids {
                    if use_into {
                        seq.append_token_into(id, &mut out)
                            .expect("append_token_into");
                    } else {
                        out.push_str(&seq.append_token(id).expect("append_token"));
                    }
                }
            });
            (out, warnings)
        };

        // Two invalid runs in one stream: exactly one warning, at index 2.
        let (first_out, first_warnings) = feed(&mut seq, &[h, stray, h, stray, h]);
        assert_eq!(first_out, "h\u{FFFD}h\u{FFFD}h", "use_into={use_into}");
        assert_eq!(
            first_warnings.len(),
            1,
            "use_into={use_into}: expected one warning, got {first_warnings:?}"
        );
        assert!(
            first_warnings[0].contains("invalid UTF-8 bytes in the token stream decoded to U+FFFD")
                && first_warnings[0].contains("token_index: 2"),
            "use_into={use_into}: {first_warnings:?}"
        );

        // `clear()` resets the decoder's warning gate and token counter.
        seq.clear();
        let (second_out, second_warnings) = feed(&mut seq, &[stray, h, stray, h]);
        assert_eq!(second_out, "\u{FFFD}h\u{FFFD}h", "use_into={use_into}");
        assert_eq!(
            second_warnings.len(),
            1,
            "use_into={use_into}: expected one warning after clear, got {second_warnings:?}"
        );
        assert!(
            second_warnings[0]
                .contains("invalid UTF-8 bytes in the token stream decoded to U+FFFD")
                && second_warnings[0].contains("token_index: 1"),
            "use_into={use_into}: {second_warnings:?}"
        );
    }
}
