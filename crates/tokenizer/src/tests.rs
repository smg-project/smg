use std::sync::Arc;

use tokenizers::{decoders::byte_level::ByteLevel, models::wordlevel::WordLevel};

use crate::{
    decode_activity::thread_decode_activity_stats,
    mock,
    traits::{Decoder, Encoder},
    Tokenizer,
};

fn byte_fallback_tokenizer() -> Arc<dyn crate::TokenizerTrait> {
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": [{
            "id": 7, "content": "[EOS]", "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false
        }],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "regular": 1, "<0x74>": 2, "<0xF2>": 3,
            " suffix": 4, "<0xC3>": 5, "<0xA9>": 6, "[EOS]": 7
        }},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "ByteFallback"}, {"type": "Fuse"}
        ]}
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native))
}

/// A ByteFallback vocabulary with every byte (`<0x00>`..`<0xFF>` = 2..=257),
/// one regular token `x` (1) and a special `[EOS]` (258).
fn byte_fallback_full_tokenizer(
    extra_decoders: Vec<serde_json::Value>,
) -> Arc<dyn crate::TokenizerTrait> {
    byte_fallback_full_with(extra_decoders, &[])
}

/// The full-byte fixture with `extra_tokens` (ids from 259) beside its own.
fn byte_fallback_full_with(
    extra_decoders: Vec<serde_json::Value>,
    extra_tokens: &[(&str, u32)],
) -> Arc<dyn crate::TokenizerTrait> {
    let definition = byte_fallback_full_definition(extra_decoders, extra_tokens);
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native))
}

/// The `tokenizer.json` of [`byte_fallback_full_with`].
fn byte_fallback_full_definition(
    extra_decoders: Vec<serde_json::Value>,
    extra_tokens: &[(&str, u32)],
) -> serde_json::Value {
    let mut vocab = serde_json::Map::new();
    vocab.insert("[UNK]".into(), serde_json::json!(0));
    vocab.insert("x".into(), serde_json::json!(1));
    for byte in 0u32..=255 {
        vocab.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 2));
    }
    vocab.insert("[EOS]".into(), serde_json::json!(258));
    for &(token, id) in extra_tokens {
        vocab.insert(token.into(), serde_json::json!(id));
    }
    let mut decoders = vec![
        serde_json::json!({"type": "ByteFallback"}),
        serde_json::json!({"type": "Fuse"}),
    ];
    decoders.extend(extra_decoders);
    serde_json::json!({
        "version": "1.0", "added_tokens": [{
            "id": 258, "content": "[EOS]", "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false
        }],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
        "decoder": {"type": "Sequence", "decoders": decoders}
    })
}

/// The byte tokens of `text` in the full-byte fixture.
fn byte_ids(text: &str) -> Vec<u32> {
    text.bytes().map(|byte| u32::from(byte) + 2).collect()
}

#[test]
fn byte_fallback_run_streams_each_complete_character() {
    let tokenizer = byte_fallback_full_tokenizer(Vec::new());
    // Nine byte tokens, three CJK characters: each streams as its last byte
    // arrives, nothing waits for the end of the run or of the input.
    let (deltas, batch, recoveries) = stream_all(
        &tokenizer,
        &byte_ids("日本語"),
        crate::StopSequenceConfig::default(),
        true,
    );
    assert_eq!(deltas, vec!["日", "本", "語"]);
    assert_eq!(deltas.concat(), batch);
    assert_eq!(recoveries, 0);
    // An emoji (four bytes) followed by a regular token and more bytes.
    let mut ids = byte_ids("😀");
    ids.push(1);
    ids.extend(byte_ids("é"));
    let (deltas, batch, recoveries) =
        stream_all(&tokenizer, &ids, crate::StopSequenceConfig::default(), true);
    assert_eq!(deltas, vec!["😀", "x", "é"]);
    assert_eq!(deltas.concat(), batch);
    assert_eq!(recoveries, 0);
    // An incomplete trailing sequence is the only thing held; the end of
    // input releases nothing for it (the model never finished the character),
    // so nothing already streamed is rewritten and no recovery is counted.
    // Batch decoding replaces the whole run, the streamed character included.
    let mut ids = byte_ids("日");
    ids.extend(byte_ids("本")[..2].iter());
    let (deltas, batch, recoveries) =
        stream_all(&tokenizer, &ids, crate::StopSequenceConfig::default(), true);
    assert_eq!(deltas, vec!["日"]);
    assert_eq!(batch, "\u{FFFD}".repeat(5));
    assert_eq!(recoveries, 0);
}

/// A ByteFallback vocabulary whose ids have a gap, the byte tokens past it
/// (more ids than entries): the byte table reaches them, so the stream holds
/// back a character its end cut short instead of rendering its bytes as
/// replacement characters.
#[test]
fn byte_fallback_byte_tokens_past_a_gap_in_the_ids_are_known_to_the_stream() {
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": [],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "x": 1, "<0xE2>": 70, "<0x82>": 71, "<0xAC>": 72
        }},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "ByteFallback"}, {"type": "Fuse"}
        ]}
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let (deltas, batch, recoveries) = stream_all(
        &tokenizer,
        &[1, 70, 71, 72],
        crate::StopSequenceConfig::default(),
        true,
    );
    assert_eq!(deltas, vec!["x", "€"]);
    assert_eq!(batch, "x€");
    assert_eq!(recoveries, 0);
    let (deltas, batch, recoveries) = stream_all(
        &tokenizer,
        &[1, 70, 71],
        crate::StopSequenceConfig::default(),
        true,
    );
    assert_eq!(deltas, vec!["x"]);
    assert_eq!(batch, format!("x{}", "\u{FFFD}".repeat(2)));
    assert_eq!(recoveries, 0);
}

#[test]
fn byte_fallback_invalid_byte_keeps_streamed_text_and_counts_the_recovery() {
    let tokenizer = byte_fallback_full_tokenizer(Vec::new());
    let before = crate::decode_activity_stats();
    let own_before = thread_decode_activity_stats();
    // "日本" streamed, then an invalid byte, then "語" and a regular token.
    // Batch decoding turns the whole run into ten replacement characters; the
    // stream keeps "日本" (six bytes) and sends the remaining four once
    // four bytes are pending (a run that cannot become valid), then "x".
    let mut ids = byte_ids("日本");
    ids.push(0xFF + 2);
    ids.extend(byte_ids("語"));
    ids.push(1);
    let (deltas, batch, recoveries) =
        stream_all(&tokenizer, &ids, crate::StopSequenceConfig::default(), true);
    assert_eq!(batch, format!("{}x", "\u{FFFD}".repeat(10)));
    assert_eq!(deltas, vec!["日", "本", "\u{FFFD}".repeat(4).as_str(), "x"]);
    assert_eq!(recoveries, 1);
    // The same run cut by the end of input instead of a regular token.
    let mut ids = byte_ids("日本");
    ids.push(0xFF + 2);
    ids.extend(byte_ids("語"));
    let (deltas, batch, recoveries) =
        stream_all(&tokenizer, &ids, crate::StopSequenceConfig::default(), true);
    assert_eq!(batch, "\u{FFFD}".repeat(10));
    assert_eq!(deltas, vec!["日", "本", "\u{FFFD}".repeat(4).as_str()]);
    assert_eq!(recoveries, 1);
    let after = crate::decode_activity_stats();
    let byte_run = |stats: &[crate::DecodeActivityStats; 2]| {
        stats
            .iter()
            .find(|s| s.kind == "byte_run")
            .map_or(0, |s| s.prefix_mismatches)
    };
    assert!(
        byte_run(&after) >= byte_run(&before) + 2,
        "{before:?} -> {after:?}"
    );
    // This thread's own view of the counters: exactly the two recoveries.
    let own_after = thread_decode_activity_stats();
    assert_eq!(
        byte_run(&own_after),
        byte_run(&own_before) + 2,
        "{own_before:?} -> {own_after:?}"
    );
}

#[test]
fn decoder_rewrite_of_streamed_text_emits_the_remainder_without_failing() {
    // A `Replace` step after ByteFallback rewrites "regular suffix" to "X"
    // once the second token arrives: "regular" was streamed, so the stream
    // sends "X" and reports the recovery instead of failing.
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": [],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "regular": 1, "<0x74>": 2, "<0xF2>": 3, " suffix": 4
        }},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Replace", "pattern": {"String": "regular suffix"}, "content": "X"},
            {"type": "Replace", "pattern": {"String": "regular\u{FFFD}"}, "content": "Y"}
        ]}
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let before = crate::decode_activity_stats();
    let own_before = thread_decode_activity_stats();
    let (deltas, batch, recoveries) = stream_all(
        &tokenizer,
        &[1, 4],
        crate::StopSequenceConfig::default(),
        true,
    );
    assert_eq!(batch, "X");
    assert_eq!(deltas, vec!["regular", "X"]);
    assert_eq!(recoveries, 1);
    // The rewrite only shows at the end of input: "regular" + an unfinished
    // byte decodes to "Y"; the end of input sends it rather than failing.
    let (deltas, batch, recoveries) = stream_all(
        &tokenizer,
        &[1, 3],
        crate::StopSequenceConfig::default(),
        true,
    );
    assert_eq!(batch, "Y");
    assert_eq!(deltas, vec!["regular", "Y"]);
    assert_eq!(recoveries, 1);
    let after = crate::decode_activity_stats();
    let decoder = |stats: &[crate::DecodeActivityStats; 2]| {
        stats
            .iter()
            .find(|s| s.kind == "decoder")
            .map_or(0, |s| s.prefix_mismatches)
    };
    assert!(
        decoder(&after) >= decoder(&before) + 2,
        "{before:?} -> {after:?}"
    );
    // This thread's own view of the counters: exactly the two recoveries.
    let own_after = thread_decode_activity_stats();
    assert_eq!(
        decoder(&own_after),
        decoder(&own_before) + 2,
        "{own_before:?} -> {own_after:?}"
    );
}

#[test]
fn byte_fallback_eager_stop_observation_survives_an_invalid_byte_after_a_character() {
    use crate::{SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder};
    // <0xC3> <0xA9> <0xF2> " suffix": "é" is observed, then batch decoding
    // rewrites the run as three replacement characters. The eager observer
    // keeps "é", goes on with "\u{FFFD} suffix", and never fails.
    let tokenizer = byte_fallback_tokenizer();
    let ids = [5, 6, 3, 4];
    for (stops, expected) in [
        (vec!["t"], None),
        (vec!["regular"], None),
        (vec!["suffix"], Some("suffix")),
        (vec!["é"], Some("é")),
        (vec!["\u{FFFD} suf"], Some("\u{FFFD} suf")),
    ] {
        let mut config = StopSequenceConfig::default();
        for stop in &stops {
            config = config.with_stop_sequence(*stop);
        }
        let mut decoder = StopSequenceDecoder::for_stop_matching(tokenizer.clone(), config, true);
        let mut text = String::new();
        let mut stopped = false;
        for &id in &ids {
            match decoder.process_token(id).unwrap() {
                SequenceDecoderOutput::Text(delta) => text.push_str(&delta),
                SequenceDecoderOutput::Held => {}
                SequenceDecoderOutput::StoppedWithText(delta) => {
                    text.push_str(&delta);
                    stopped = true;
                    break;
                }
                SequenceDecoderOutput::Stopped => {
                    stopped = true;
                    break;
                }
            }
        }
        if !stopped {
            if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
                text.push_str(&delta);
            }
        }
        assert_eq!(decoder.matched_stop(), expected, "{stops:?}");
        if expected.is_none() {
            assert_eq!(text, "é\u{FFFD} suffix", "{stops:?}");
            assert_eq!(decoder.prefix_mismatches(), 1, "{stops:?}");
        }
    }
}

#[test]
fn byte_fallback_capability_distinguishes_byte_level_and_survives_cache() {
    let mut byte_level = tokenizers::Tokenizer::new(WordLevel::default());
    byte_level.with_decoder(Some(ByteLevel::default()));
    let byte_level: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(byte_level));
    for (tokenizer, expected) in [(byte_fallback_tokenizer(), true), (byte_level, false)] {
        assert_eq!(tokenizer.uses_byte_fallback(), expected);
        let cached = crate::CachedTokenizer::new(tokenizer, crate::CacheConfig::default());
        assert_eq!(cached.uses_byte_fallback(), expected);
    }
    assert!(!mock::MockTokenizer::new().uses_byte_fallback());
}

/// Every byte-run fixture of this file at once: the streamed text, the batch
/// text, and how many steps streamed a remainder because batch decoding would
/// have rewritten characters already sent (an invalid byte after them).
fn stream_all(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    ids: &[u32],
    config: crate::StopSequenceConfig,
    skip_special_tokens: bool,
) -> (Vec<String>, String, u32) {
    use crate::{SequenceDecoderOutput, StopSequenceDecoder};
    let mut decoder = StopSequenceDecoder::new(tokenizer.clone(), config, skip_special_tokens);
    let mut deltas = Vec::new();
    for &id in ids {
        match decoder.process_token(id).unwrap() {
            SequenceDecoderOutput::Text(delta) => deltas.push(delta),
            SequenceDecoderOutput::Held => {}
            other => panic!("Unexpected stop: {other:?}"),
        }
    }
    if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
        deltas.push(delta);
    }
    let batch = tokenizer.decode(ids, skip_special_tokens).unwrap();
    (deltas, batch, decoder.prefix_mismatches())
}

/// Bytes of text accounted as the engine produced them: a replacement
/// character stands for one byte of a collapsed run, any other character for
/// its own UTF-8 bytes. Equal for the streamed and the batch text of one
/// sequence whatever the stream kept, unless the stream carried a literal
/// U+FFFD (three bytes, counted as one here) before the run collapsed.
fn run_bytes(text: &str) -> usize {
    text.chars()
        .map(|c| if c == '\u{FFFD}' { 1 } else { c.len_utf8() })
        .sum()
}

#[test]
fn byte_fallback_streaming_matches_batch_until_an_invalid_byte_follows_sent_text() {
    let tokenizer = byte_fallback_tokenizer();
    // (ids, the streamed deltas, recoveries): `t` (<0x74>) is a complete
    // character and streams at once; a <0xF2> after it makes batch decoding
    // rewrite the whole run as replacement characters, which the stream never
    // retracts: it keeps `t` and sends the rest of the run as batch would.
    for (ids, expected, recoveries) in [
        (vec![2, 3, 4], vec!["t", "\u{FFFD} suffix"], 1),
        (vec![1, 2, 3, 4], vec!["regular", "t", "\u{FFFD} suffix"], 1),
        (vec![2, 2, 4], vec!["t", "t", " suffix"], 0),
        (vec![5, 6, 4], vec!["é", " suffix"], 0),
        (vec![2, 7, 3, 4], vec!["t", "\u{FFFD} suffix"], 1),
        // A skipped special token before an open byte run: the run's own
        // replacement character is kept when the regular token closes it.
        (vec![7, 3, 1], vec!["\u{FFFD}regular"], 0),
    ] {
        let (deltas, batch, seen) =
            stream_all(&tokenizer, &ids, crate::StopSequenceConfig::default(), true);
        assert_eq!(deltas, expected, "{ids:?}");
        assert_eq!(seen, recoveries, "{ids:?}");
        if recoveries == 0 {
            assert_eq!(deltas.concat(), batch, "{ids:?}");
        } else {
            assert_ne!(deltas.concat(), batch, "{ids:?}");
            assert_eq!(run_bytes(&deltas.concat()), run_bytes(&batch), "{ids:?}");
        }
    }
}

#[test]
fn byte_fallback_remainder_after_a_literal_replacement_character_counts_its_bytes() {
    // "\u{FFFD}A" streamed as byte tokens (a literal replacement character is
    // a valid three-byte sequence), then invalid bytes, then a regular token:
    // the batch decode turns the whole run into one replacement character per
    // byte, and the stream, which keeps "\u{FFFD}A", sends one for every byte
    // it has not covered. The literal counts as its three bytes, not as one:
    // the tail is as long as the run of invalid bytes, whatever its length,
    // and on either path: up to three invalid bytes the run closes through
    // the remainder path, from four on through the lost-run path.
    let tokenizer = byte_fallback_full_tokenizer(vec![]);
    for invalid in [1, 3, 4, 8] {
        let mut ids = byte_ids("\u{FFFD}A");
        ids.extend(vec![0xFF + 2; invalid]);
        ids.push(1);
        let (deltas, batch, recoveries) =
            stream_all(&tokenizer, &ids, crate::StopSequenceConfig::default(), true);
        assert_eq!(batch, format!("{}x", "\u{FFFD}".repeat(4 + invalid)));
        assert_eq!(deltas[0], "\u{FFFD}A", "{invalid} invalid bytes");
        assert_eq!(
            deltas.concat(),
            format!("\u{FFFD}A{}x", "\u{FFFD}".repeat(invalid)),
            "{invalid} invalid bytes"
        );
        assert_eq!(recoveries, 1, "{invalid} invalid bytes");
    }
    // The same run cut by the end of input: the end-of-input path aligns the
    // same way.
    let mut ids = byte_ids("\u{FFFD}A");
    ids.extend(vec![0xFF + 2; 3]);
    let (deltas, batch, recoveries) =
        stream_all(&tokenizer, &ids, crate::StopSequenceConfig::default(), true);
    assert_eq!(batch, "\u{FFFD}".repeat(7));
    assert_eq!(
        deltas.concat(),
        format!("\u{FFFD}A{}", "\u{FFFD}".repeat(3))
    );
    assert_eq!(recoveries, 1);
}

#[test]
fn byte_fallback_eof_preserves_text_and_stops() {
    use crate::{SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder};

    for cached in [false, true] {
        let native = byte_fallback_tokenizer();
        let tokenizer: Arc<dyn crate::TokenizerTrait> = if cached {
            Arc::new(crate::CachedTokenizer::new(
                native,
                crate::CacheConfig::default(),
            ))
        } else {
            native
        };
        // An unfinished run at the end of input: batch decoding renders the
        // whole run as replacement characters; the stream keeps a `t` already
        // sent, releases a stray byte the model wrote (an F2 another F2
        // follows) as its replacement character, and nothing for a character
        // the end cut (a lone F2 or C3: the start of one the model never
        // finished), without rewriting anything sent (no recovery).
        for (ids, expected, batch_text, recoveries) in [
            (vec![2], "t", "t", 0),
            (vec![2, 3], "t", "\u{FFFD}\u{FFFD}", 0),
            (vec![5, 6], "é", "é", 0),
            (vec![1, 2], "regulart", "regulart", 0),
            (vec![1, 2, 3], "regulart", "regular\u{FFFD}\u{FFFD}", 0),
            (vec![2, 7, 3], "t", "\u{FFFD}\u{FFFD}", 0),
            (vec![3], "", "\u{FFFD}", 0),
            (vec![3, 3], "\u{FFFD}", "\u{FFFD}\u{FFFD}", 0),
            (vec![5], "", "\u{FFFD}", 0),
        ] {
            let (deltas, batch, seen) =
                stream_all(&tokenizer, &ids, StopSequenceConfig::default(), true);
            assert_eq!(deltas.concat(), expected, "{ids:?} cached={cached}");
            assert_eq!(batch, batch_text, "{ids:?} cached={cached}");
            assert_eq!(seen, recoveries, "{ids:?} cached={cached}");
            let mut decoder =
                StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), true);
            for &id in &ids {
                decoder.process_token(id).unwrap();
            }
            decoder.finish().unwrap();
            assert_eq!(decoder.finish().unwrap(), SequenceDecoderOutput::Held);
        }
        // A string stop inside a complete character stops at once.
        let mut decoder = StopSequenceDecoder::new(
            tokenizer.clone(),
            StopSequenceConfig::default().with_stop_sequence("t"),
            true,
        );
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Stopped
        );
        assert!(decoder.is_stopped());
        assert_eq!(decoder.finish().unwrap(), SequenceDecoderOutput::Held);
        // A string stop that needs the next byte waits for it, then matches.
        let mut decoder = StopSequenceDecoder::new(
            tokenizer.clone(),
            StopSequenceConfig::default().with_stop_sequence("t suffix"),
            true,
        );
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Held
        );
        assert_eq!(
            decoder.process_token(4).unwrap(),
            SequenceDecoderOutput::Stopped
        );
        assert_eq!(decoder.matched_stop(), Some("t suffix"));
    }
}

#[test]
fn byte_fallback_seeded_sequence_does_not_reemit_prompt() {
    let tokenizer = byte_fallback_tokenizer();
    for seed in [vec![1], vec![5]] {
        let mut unchanged = crate::Sequence::with_tokens_and_options(tokenizer.clone(), seed, true);
        assert_eq!(unchanged.finish().unwrap(), "");
    }
    let mut sequence = crate::Sequence::with_tokens_and_options(tokenizer.clone(), vec![1], true);
    assert_eq!(sequence.append_token(2).unwrap(), "t");
    assert_eq!(sequence.append_token(3).unwrap(), "");
    assert_eq!(sequence.append_token(4).unwrap(), "\u{FFFD} suffix");
    assert_eq!(sequence.finish().unwrap(), "");
    assert_eq!(sequence.prefix_mismatches(), 1);

    for seed in [vec![1, 5], vec![1, 5, 7]] {
        let mut sequence = crate::Sequence::with_tokens_and_options(tokenizer.clone(), seed, true);
        assert_eq!(sequence.append_token(4).unwrap(), "� suffix");
        assert_eq!(sequence.finish().unwrap(), "");
    }
    let mut sequence =
        crate::Sequence::with_tokens_and_options(tokenizer.clone(), vec![1, 5], true);
    assert_eq!(sequence.append_token(6).unwrap(), "é");
    assert_eq!(sequence.finish().unwrap(), "");

    // An incomplete prefill must not consume generated bytes when they become
    // a valid character; that character streams as soon as it is complete.
    let tokenizer = byte_fallback_tokenizer();
    let mut sequence = crate::Sequence::with_tokens_and_options(tokenizer.clone(), vec![5], true);
    assert_eq!(sequence.append_token(6).unwrap(), "é");
    assert_eq!(sequence.append_token(4).unwrap(), " suffix");
    assert_eq!(sequence.finish().unwrap(), "");
    let mut sequence = crate::Sequence::with_tokens_and_options(tokenizer, vec![5], true);
    assert_eq!(sequence.append_token(6).unwrap(), "é");
    assert_eq!(sequence.finish().unwrap(), "");
}

#[test]
fn byte_fallback_completed_seed_bytes_do_not_reemit_or_change_prefix() {
    let native = byte_fallback_tokenizer();
    for cached in [false, true] {
        let tokenizer: Arc<dyn crate::TokenizerTrait> = if cached {
            Arc::new(crate::CachedTokenizer::new(
                native.clone(),
                crate::CacheConfig::default(),
            ))
        } else {
            native.clone()
        };
        for seed in [vec![2], vec![1, 2], vec![1, 2, 7]] {
            let mut unchanged =
                crate::Sequence::with_tokens_and_options(tokenizer.clone(), seed.clone(), true);
            assert_eq!(unchanged.finish().unwrap(), "");
            // A generated F2 the end cuts: nothing is released for it.
            for (next, streamed, finished) in [(2, "t", ""), (3, "", "")] {
                let mut sequence =
                    crate::Sequence::with_tokens_and_options(tokenizer.clone(), seed.clone(), true);
                assert_eq!(
                    sequence.append_token(next).unwrap(),
                    streamed,
                    "{seed:?} cached={cached}"
                );
                assert_eq!(
                    sequence.finish().unwrap(),
                    finished,
                    "{seed:?} cached={cached}"
                );
                assert_eq!(sequence.prefix_mismatches(), 0, "{seed:?} cached={cached}");
            }
        }
    }
}

/// How many bytes at the end of `ids`, in `byte_fallback_tokenizer` (byte
/// tokens 2 = 74, 3 = F2, 5 = C3, 6 = A9; a skipped `[EOS]` renders nothing,
/// every other token closes a byte run), are a character the end cut: a
/// trailing sequence of the last run that is the start of a character and
/// nothing more, judged from the bytes independently of the decoder.
fn trailing_cut(ids: &[u32], skip_special: bool) -> usize {
    let byte = |id: u32| match id {
        2 => Some(0x74),
        3 => Some(0xF2),
        5 => Some(0xC3),
        6 => Some(0xA9),
        _ => None,
    };
    let mut run = Vec::new();
    for &id in ids.iter().rev() {
        match byte(id) {
            Some(byte) => run.push(byte),
            None if id == 7 && skip_special => {}
            None => break,
        }
    }
    run.reverse();
    run.utf8_chunks().last().map_or(0, |chunk| {
        let tail = chunk.invalid();
        if std::str::from_utf8(tail).is_err_and(|error| error.error_len().is_none()) {
            tail.len()
        } else {
            0
        }
    })
}

#[test]
fn byte_fallback_short_combinations_match_batch_decode() {
    use crate::StopSequenceConfig;
    let tokenizer = byte_fallback_tokenizer();
    for skip_special in [false, true] {
        for a in 1..=7 {
            for b in 1..=7 {
                for c in 1..=7 {
                    let ids = [a, b, c];
                    let (deltas, batch, recoveries) = stream_all(
                        &tokenizer,
                        &ids,
                        StopSequenceConfig::default(),
                        skip_special,
                    );
                    let text = deltas.concat();
                    // The stream releases nothing for a character the end cut;
                    // the batch decode renders one replacement character per
                    // byte of the run it ends. Byte for byte they agree on
                    // everything else.
                    let cut = trailing_cut(&ids, skip_special);
                    assert_eq!(
                        run_bytes(&text) + cut,
                        run_bytes(&batch),
                        "{ids:?} skip_special={skip_special}: {text:?} vs {batch:?}"
                    );
                    if recoveries == 0 && cut == 0 {
                        assert_eq!(text, batch, "{ids:?} skip_special={skip_special}");
                    } else {
                        // Batch decoding rewrote characters already streamed as
                        // replacement characters (one per byte) or rendered the
                        // cut character: the stream kept what it sent and
                        // released the rest of the run as batch ends it.
                        assert_ne!(text, batch, "{ids:?} skip_special={skip_special}");
                        assert!(
                            batch.contains('\u{FFFD}'),
                            "{ids:?} skip_special={skip_special}: {text:?} vs {batch:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn byte_fallback_token_stop_preserves_pending_text() {
    use crate::{SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder};
    let tokenizer = byte_fallback_tokenizer();
    for visible in [false, true] {
        let config = if visible {
            StopSequenceConfig::default().with_visible_stop_token(7)
        } else {
            StopSequenceConfig::default().with_stop_token(7)
        };
        let mut decoder = StopSequenceDecoder::new(tokenizer.clone(), config, false);
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Text("t".to_string())
        );
        // A stop token ends the stream: an unfinished character before it
        // (F2, the start of one the model never finished) is released as
        // nothing, as at a limit; a visible stop's own text still follows.
        assert_eq!(
            decoder.process_token(3).unwrap(),
            SequenceDecoderOutput::Held
        );
        assert_eq!(
            decoder.process_token(7).unwrap(),
            if visible {
                SequenceDecoderOutput::StoppedWithText("[EOS]".to_string())
            } else {
                SequenceDecoderOutput::Stopped
            }
        );
        assert_eq!(decoder.finish().unwrap(), SequenceDecoderOutput::Held);
    }
    let mut decoder = StopSequenceDecoder::new(
        tokenizer,
        StopSequenceConfig::default()
            .with_stop_token(7)
            .with_stop_sequence("t"),
        true,
    );
    assert_eq!(
        decoder.process_token(2).unwrap(),
        SequenceDecoderOutput::Stopped
    );
    assert_eq!(decoder.matched_stop(), Some("t"));
    assert_eq!(
        decoder.process_token(7).unwrap(),
        SequenceDecoderOutput::Stopped
    );
}

/// Every token through a stop decoder with no stops: the text of each step
/// (`None` where it held), the end-of-input text, the recovery count.
fn streamed_steps(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    ids: &[u32],
) -> (Vec<Option<String>>, String, u32) {
    use crate::{SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder};
    let mut decoder =
        StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), true);
    let steps = ids
        .iter()
        .map(|&id| match decoder.process_token(id).unwrap() {
            SequenceDecoderOutput::Text(delta) => Some(delta),
            SequenceDecoderOutput::Held => None,
            other => panic!("unexpected stop: {other:?}"),
        })
        .collect();
    let released = match decoder.finish().unwrap() {
        SequenceDecoderOutput::Text(delta) => delta,
        SequenceDecoderOutput::Held => String::new(),
        other => panic!("unexpected stop: {other:?}"),
    };
    (steps, released, decoder.prefix_mismatches())
}

#[test]
fn byte_fallback_invalid_run_streams_one_replacement_per_byte_as_it_comes() {
    let tokenizer = byte_fallback_full_tokenizer(vec![]);
    // "日本", an invalid byte, "語", a regular token: with four bytes pending
    // the run cannot become valid, so their replacement characters stream at
    // once and every further byte's as it comes, instead of waiting for the
    // regular token; the text at the end is the same as before (日本, four
    // replacement characters, x) and one recovery counts.
    let mut ids = byte_ids("日本");
    ids.push(0xFF + 2);
    ids.extend(byte_ids("語"));
    ids.push(1);
    let (steps, released, recoveries) = streamed_steps(&tokenizer, &ids);
    let r = "\u{FFFD}".to_string();
    assert_eq!(
        steps,
        vec![
            None,
            None,
            Some("日".into()),
            None,
            None,
            Some("本".into()),
            None,
            None,
            None,
            Some(r.repeat(4)),
            Some("x".into()),
        ]
    );
    assert_eq!(released, "");
    assert_eq!(recoveries, 1);
    // An incomplete sequence before the invalid byte belongs to the lost run:
    // its bytes stream as replacement characters with the invalid one and
    // the byte after it (four pending), then one per byte.
    let mut ids = byte_ids("日");
    ids.extend(byte_ids("本")[..2].iter());
    ids.push(0xFF + 2);
    ids.extend(byte_ids("語"));
    let (steps, released, recoveries) = streamed_steps(&tokenizer, &ids);
    assert_eq!(steps[..3], [None, None, Some("日".into())]);
    assert_eq!(steps[3..7], [None, None, None, Some(r.repeat(4))]);
    assert_eq!(steps[7..], [Some(r.clone()), Some(r.clone())]);
    assert_eq!(released, "");
    assert_eq!(recoveries, 1);
    // Runs without an invalid byte are unchanged: each character as it closes.
    let (steps, released, recoveries) = streamed_steps(&tokenizer, &byte_ids("日本語"));
    let texts: Vec<_> = steps.into_iter().flatten().collect();
    assert_eq!(texts, vec!["日", "本", "語"]);
    assert_eq!(released, "");
    assert_eq!(recoveries, 0);
}

#[test]
fn raw_decode_step_over_an_invalid_run_is_bounded_and_does_not_count() {
    // The raw step (what the gateway replays for token accounting) gets the
    // same bound as the client path over an invalid run, and the recovery
    // counters do not move for it. The process-wide counters are shared with
    // the other tests of this binary, so the check reads this thread's own.
    let tokenizer = byte_fallback_full_tokenizer(vec![]);
    let text: String = "日本語".chars().cycle().take(700).collect();
    let mut run: Vec<u32> = byte_ids(&text)[..2_000].to_vec();
    run[9] = 0xFF + 2;
    run.push(1);
    let before = thread_decode_activity_stats();
    let (mut ids, mut prefix, mut prefix_index) = (Vec::new(), String::new(), 0usize);
    let mut streamed = String::new();
    let mut max_window = 0;
    for &id in &run {
        let step = tokenizer
            .decode_step(id, &mut ids, &mut prefix, &mut prefix_index, true)
            .unwrap();
        if let Some(delta) = step {
            streamed.push_str(&delta);
        }
        max_window = max_window.max(ids.len());
    }
    assert!(max_window <= 16, "held window grew to {max_window} ids");
    assert_eq!(streamed.chars().count(), 3 + (2_000 - 9) + 1);
    assert!(streamed.starts_with("日本語\u{FFFD}") && streamed.ends_with("\u{FFFD}x"));
    let after = thread_decode_activity_stats();
    for (b, a) in before.iter().zip(after.iter()) {
        assert_eq!(
            a.prefix_mismatches, b.prefix_mismatches,
            "{}: the raw step counted a recovery",
            a.kind
        );
    }
}

#[test]
fn byte_fallback_literal_replacement_characters_are_not_a_lost_run() {
    // A literal U+FFFD (`EF BF BD`) is a valid character whose decode ends in
    // the replacement character, so the step holds it; the bytes after it are
    // not a lost run: the stream equals the batch decode and counts nothing.
    let tokenizer = byte_fallback_full_tokenizer(vec![]);
    for text in ["\u{FFFD}é", "\u{FFFD}\u{FFFD}", "\u{FFFD}😀", "é\u{FFFD}日"] {
        let mut ids = byte_ids(text);
        ids.push(1);
        let (deltas, batch, recoveries) =
            stream_all(&tokenizer, &ids, crate::StopSequenceConfig::default(), true);
        assert_eq!(batch, format!("{text}x"));
        assert_eq!(deltas.concat(), batch, "{text:?}");
        assert_eq!(recoveries, 0, "{text:?}");
    }
    // An invalid byte after a literal U+FFFD: the run is lost from that byte
    // on, and nothing streamed before it is rewritten.
    let mut ids = byte_ids("\u{FFFD}");
    ids.push(0xFF + 2);
    ids.extend(byte_ids("é"));
    ids.push(1);
    let (deltas, batch, recoveries) =
        stream_all(&tokenizer, &ids, crate::StopSequenceConfig::default(), true);
    assert_eq!(batch, format!("{}x", "\u{FFFD}".repeat(6)));
    assert_eq!(deltas.concat(), batch);
    assert_eq!(recoveries, 0);
}

#[test]
fn byte_fallback_invalid_run_keeps_the_decode_window_bounded() {
    // 2,000 byte tokens with an invalid byte at position 9: the held window
    // stays at a handful of tokens, so the whole run costs a bounded amount
    // of decoder work per token (the per-token work was proportional to the
    // position in the run before, quadratic over the run).
    use crate::{SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder};
    let tokenizer = byte_fallback_full_tokenizer(vec![]);
    let text: String = "日本語".chars().cycle().take(700).collect();
    let mut ids: Vec<u32> = byte_ids(&text)[..2_000].to_vec();
    ids[9] = 0xFF + 2;
    ids.push(1);
    let mut decoder =
        StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), true);
    let mut chars = 0;
    let mut max_window = 0;
    for &id in &ids {
        if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
            chars += delta.chars().count();
        }
        max_window = max_window.max(decoder.sequence_window_len());
    }
    if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
        chars += delta.chars().count();
    }
    // 日本語 (three characters) streamed before the invalid byte, then one
    // replacement character per remaining byte, then x.
    assert_eq!(chars, 3 + (2_000 - 9) + 1);
    assert!(max_window <= 16, "held window grew to {max_window} tokens");
}

#[test]
fn byte_fallback_held_literal_run_reads_the_last_ids_alone() {
    // A run of literal U+FFFD written as byte tokens stays held while it is
    // valid. Each held step reads the last ids of the window: it renders
    // nothing and asks nothing of the ids pending before it (both were
    // proportional to the run so far, quadratic over the run).
    use crate::{
        huggingface::{render_every_token, rendered_ids, skip_tests},
        sequence::Sequence,
        stream::DecodeStream,
        SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    };
    let tokenizer = byte_fallback_full_tokenizer(vec![]);
    let literal = byte_ids("\u{FFFD}");
    let run: Vec<u32> = literal.iter().copied().cycle().take(3_000).collect();
    let mut decoder =
        StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), true);
    let (rendered, asked) = (rendered_ids(), skip_tests());
    for &id in &run {
        assert_eq!(
            decoder.process_token(id).unwrap(),
            SequenceDecoderOutput::Held
        );
    }
    let (rendered, asked) = (rendered_ids() - rendered, skip_tests() - asked);
    assert!(rendered <= 3_000, "the held run rendered {rendered} ids");
    assert!(asked <= 4 * 3_000, "the held run asked {asked} skip tests");
    assert_eq!(
        decoder.process_token(1).unwrap(),
        SequenceDecoderOutput::Text(format!("{}x", "\u{FFFD}".repeat(1_000)))
    );

    // Every step equals the step that renders every token and reads every
    // pending id: the run cut at every byte, behind nothing, a piece, a
    // character of bytes, a skipped special token and an invalid byte, with
    // a piece, an invalid byte, a stray continuation, a special token, an id
    // with no token and a character behind it.
    let heads: [&[u32]; 5] = [&[], &[1], &[197, 171], &[258], &[257]];
    let tails: [&[u32]; 7] = [
        &[],
        &[1],
        &[257],
        &[130],
        &[258, 241],
        &[100_000, 193],
        &[197, 171, 1],
    ];
    let mut compared = 0;
    for head in heads {
        for len in 0..=14 {
            for tail in tails {
                let ids: Vec<u32> = head
                    .iter()
                    .chain(literal.iter().cycle().take(len))
                    .chain(tail)
                    .copied()
                    .collect();
                for skip in [true, false] {
                    for stop_matching in [false, true] {
                        let case = format!("ids={ids:?} skip={skip} matching={stop_matching}");
                        let build = || {
                            let config = StopSequenceConfig::default();
                            if stop_matching {
                                StopSequenceDecoder::for_stop_matching(
                                    tokenizer.clone(),
                                    config,
                                    skip,
                                )
                            } else {
                                StopSequenceDecoder::new(tokenizer.clone(), config, skip)
                            }
                        };
                        let (mut short, mut full) = (build(), build());
                        for &id in &ids {
                            render_every_token(true);
                            let want = full.process_token(id).unwrap();
                            render_every_token(false);
                            assert_eq!(short.process_token(id).unwrap(), want, "{case}");
                        }
                        render_every_token(true);
                        let want = full.finish().unwrap();
                        render_every_token(false);
                        assert_eq!(short.finish().unwrap(), want, "{case}");
                        assert_eq!(
                            short.prefix_mismatches(),
                            full.prefix_mismatches(),
                            "{case}"
                        );
                        compared += ids.len();
                    }
                }
            }
        }
    }

    // Behind a prompt whose last bytes are an open run, which no step has
    // read: a seeded sequence reads them whole at its first step; a stream
    // lays them pending and reads them whole at no step. Every step and
    // the end of both equal those of the step that renders every token.
    let prompts: [&[u32]; 6] = [
        &[1, 241],
        &[1, 241, 193],
        &[241, 193, 191, 241, 193],
        &[257, 34, 34, 34, 241],
        &[1, 241, 34, 34, 34, 34],
        &[241, 193, 191, 241, 193, 191],
    ];
    for prompt in prompts {
        for phase in 0..3 {
            for len in 0..=9 {
                for tail in tails {
                    let ids: Vec<u32> = literal
                        .iter()
                        .cycle()
                        .skip(phase)
                        .take(len)
                        .chain(tail)
                        .copied()
                        .collect();
                    for skip in [true, false] {
                        let case = format!("prompt={prompt:?} ids={ids:?} skip={skip}");
                        let build = || {
                            Sequence::with_tokens_and_options(
                                tokenizer.clone(),
                                prompt.to_vec(),
                                skip,
                            )
                        };
                        let (mut short, mut full) = (build(), build());
                        render_every_token(true);
                        let mut wide = DecodeStream::new(tokenizer.clone(), prompt, skip);
                        render_every_token(false);
                        let mut narrow = DecodeStream::new(tokenizer.clone(), prompt, skip);
                        for &id in &ids {
                            render_every_token(true);
                            let want = (full.append_token(id).unwrap(), wide.step(id).unwrap());
                            render_every_token(false);
                            let got = (short.append_token(id).unwrap(), narrow.step(id).unwrap());
                            assert_eq!(got, want, "{case}");
                        }
                        render_every_token(true);
                        let want = (full.finish().unwrap(), wide.flush().unwrap());
                        render_every_token(false);
                        let got = (short.finish().unwrap(), narrow.flush().unwrap());
                        assert_eq!(got, want, "{case}");
                        compared += ids.len();
                    }
                }
            }
        }
    }
    assert!(compared > 20_000, "{compared} steps compared");
}

/// One stream through the client stop decoder with special tokens skipped:
/// its whole text, the steps that gave text, the recoveries it counted and
/// the longest window it held.
fn client_stream_skipping_specials(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    ids: &[u32],
) -> (String, usize, u32, usize) {
    use crate::{SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder};
    let mut decoder =
        StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), true);
    let (mut text, mut steps_with_text, mut max_window) = (String::new(), 0, 0);
    for &id in ids {
        if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
            text.push_str(&delta);
            steps_with_text += 1;
        }
        max_window = max_window.max(decoder.sequence_window_len());
    }
    if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
        text.push_str(&delta);
    }
    (
        text,
        steps_with_text,
        decoder.prefix_mismatches(),
        max_window,
    )
}

#[test]
fn skipped_special_among_bytes_does_not_hide_a_lost_run() {
    // A word, then stray bytes with a skipped special token among them: one
    // behind the first byte, or one behind every eighth. The token renders
    // nothing and does not split the run, so the run is lost at its fourth
    // pending byte as it is without the token: the bytes stream their
    // replacement characters and the window stays a handful of ids. With
    // the token among the pending ids the run was never told lost before:
    // every byte rendered the window so far and the text was withheld to
    // the end of the stream.
    use crate::huggingface::rendered_ids;
    const RUN: usize = 4_096;
    let tokenizer = byte_fallback_full_tokenizer(vec![]);
    let (word, stray, special) = (1, 0x80 + 2, 258);
    let mut one = vec![word, stray, special];
    one.resize(3 + RUN, stray);
    let mut many = vec![word];
    for index in 0..RUN {
        many.push(stray);
        if index % 8 == 7 {
            many.push(special);
        }
    }
    for (name, ids) in [("one special", one), ("a special every eighth", many)] {
        let before = rendered_ids();
        let (text, steps_with_text, mismatches, max_window) =
            client_stream_skipping_specials(&tokenizer, &ids);
        let rendered = rendered_ids() - before;
        assert_eq!(text, tokenizer.decode(&ids, true).unwrap(), "{name}");
        assert_eq!(mismatches, 0, "{name}");
        assert!(
            max_window <= 16,
            "{name}: held window grew to {max_window} tokens"
        );
        assert!(
            rendered <= 8 * ids.len() as u64,
            "{name}: the renders read {rendered} ids for {} tokens",
            ids.len()
        );
        // The word, the fourth pending byte, then every byte behind it.
        if name == "one special" {
            assert_eq!(steps_with_text, 2 + (RUN - 3), "{name}");
        }
    }
}

#[test]
fn skipped_specials_among_bytes_leave_the_text_and_the_recoveries() {
    // Streams drawn from a word, a special token and bytes (the two of é, a
    // stray continuation, an invalid byte, a lead byte of three): with
    // special tokens skipped, the client stream gives the whole text and
    // counts the recoveries of the same stream without its special tokens.
    let tokenizer = byte_fallback_full_tokenizer(vec![]);
    let drawn_ids = [1u32, 258, 258, 258, 197, 171, 130, 257, 232];
    let mut state = 0x9E37_79B9u32;
    let mut draw = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut compared = 0;
    for round in 0..3_000usize {
        let mut ids: Vec<u32> = (0..1 + round % 48)
            .map(|_| drawn_ids[(draw() >> 8) as usize % drawn_ids.len()])
            .collect();
        // The word ends every stream, so no byte is left held for its end.
        ids.push(1);
        let plain: Vec<u32> = ids.iter().copied().filter(|&id| id != 258).collect();
        let (text, _, mismatches, _) = client_stream_skipping_specials(&tokenizer, &ids);
        let (plain_text, _, plain_mismatches, _) =
            client_stream_skipping_specials(&tokenizer, &plain);
        assert_eq!(text, plain_text, "ids={ids:?}");
        assert_eq!(mismatches, plain_mismatches, "ids={ids:?}");
        compared += ids.len();
    }
    assert!(compared > 50_000, "{compared} tokens compared");
}

/// A file with a bare ByteFallback decoder (no piece table) that marks one
/// byte token special: the word `x` (1), every byte (`<0x00>`..`<0xFF>` =
/// 2..=257) and `<0x81>` among the added tokens.
fn bare_byte_fallback_marking_a_byte_special() -> Arc<dyn crate::TokenizerTrait> {
    bare_byte_fallback(true)
}

/// The bare ByteFallback file with `<0x81>` among its added tokens, special
/// or not.
fn bare_byte_fallback(byte_is_special: bool) -> Arc<dyn crate::TokenizerTrait> {
    let mut vocab = serde_json::Map::new();
    vocab.insert("[UNK]".into(), serde_json::json!(0));
    vocab.insert("x".into(), serde_json::json!(1));
    for byte in 0u32..=255 {
        vocab.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 2));
    }
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": [{
            "id": 0x81 + 2, "content": "<0x81>", "special": byte_is_special, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false
        }],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
        "decoder": {"type": "ByteFallback"}
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native))
}

#[test]
fn skipped_byte_token_leaves_the_window_of_a_lost_run() {
    // The file marks one byte token (`<0x81>`) special: with special tokens
    // skipped the stream drops that id from the pending bytes, so the window
    // of a lost run drops it too. Kept there it stood where a byte of the
    // run belongs, and the stream gave more replacement characters than the
    // full decode.
    let tokenizer = bare_byte_fallback_marking_a_byte_special();
    let (word, stray, marked) = (1u32, 0x80 + 2, 0x81 + 2);
    let heads = [
        vec![word, stray, marked, stray, stray, stray],
        vec![word, stray, stray, marked, stray, stray],
        vec![word, stray, stray, stray, stray],
    ];
    let tails = [
        vec![word],
        vec![stray, word],
        vec![0xC3 + 2, 0xA9 + 2, word],
        vec![word, stray, word],
    ];
    let mut differing = Vec::new();
    for head in &heads {
        for tail in &tails {
            let ids = [head.as_slice(), tail.as_slice()].concat();
            let (text, ..) = client_stream_skipping_specials(&tokenizer, &ids);
            let full = tokenizer.decode(&ids, true).unwrap();
            if text != full {
                differing.push(format!("ids={ids:?}: stream {text:?}, full {full:?}"));
            }
        }
    }
    assert!(differing.is_empty(), "{differing:#?}");
}

/// A byte token the file marks special, behind a run the stream already
/// told lost. Skipped with the special tokens, it renders nothing and leaves
/// no id in the window; kept, it is one more byte of the run. Both ways the
/// stream gives the text of the full decode, whatever follows.
#[test]
fn marked_byte_token_behind_a_lost_run_streams_as_the_decode_reads_it() {
    use crate::{SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder};
    let tokenizer = bare_byte_fallback_marking_a_byte_special();
    let stream = |ids: &[u32], skip_special_tokens: bool| {
        let mut decoder = StopSequenceDecoder::new(
            tokenizer.clone(),
            StopSequenceConfig::default(),
            skip_special_tokens,
        );
        let mut text = String::new();
        for &id in ids {
            if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
                text.push_str(&delta);
            }
        }
        if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
            text.push_str(&delta);
        }
        text
    };
    let (word, stray, marked) = (1u32, 0x80 + 2, 0x81 + 2);
    // The word and four stray bytes, a run the stream tells lost.
    let lost = [word, stray, stray, stray, stray];
    let middles = [vec![marked], vec![marked; 8], vec![stray, marked, marked]];
    let tails = [
        vec![],
        vec![word],
        vec![stray, word],
        vec![stray, stray, word],
        vec![0xC3 + 2, 0xA9 + 2, word],
        vec![stray, stray, stray, stray, stray, stray, word],
    ];
    let replacements = |text: &str| text.matches('\u{FFFD}').count();
    let one = [lost.as_slice(), [marked, word].as_slice()].concat();
    assert_eq!(replacements(&stream(&one, true)), 4, "skipped");
    assert_eq!(replacements(&stream(&one, false)), 5, "kept");
    let mut differing = Vec::new();
    for skip_special_tokens in [true, false] {
        for middle in &middles {
            for tail in &tails {
                let ids = [lost.as_slice(), middle.as_slice(), tail.as_slice()].concat();
                let text = stream(&ids, skip_special_tokens);
                let full = tokenizer.decode(&ids, skip_special_tokens).unwrap();
                if text != full {
                    differing.push(format!(
                        "skip={skip_special_tokens} ids={ids:?}: stream {text:?}, full {full:?}"
                    ));
                }
            }
        }
    }
    assert!(differing.is_empty(), "{differing:#?}");
}

#[test]
fn raw_decode_step_recovers_but_does_not_count() {
    // <0xC3> <0xA9> <0xF2> " suffix" through the raw steps (what the gateway
    // replays for token accounting): the rewritten prefix is recovered, and
    // the recovery counters do not move for it. The process-wide counters are
    // shared with the other tests of this binary, so the check reads this
    // thread's own.
    let tokenizer = byte_fallback_tokenizer();
    let before = thread_decode_activity_stats();
    for eager in [false, true] {
        let (mut ids, mut prefix, mut prefix_index) = (Vec::new(), String::new(), 0usize);
        let mut text = String::new();
        for id in [5, 6, 3, 4] {
            let step = if eager {
                tokenizer.decode_step_eager(id, &mut ids, &mut prefix, &mut prefix_index, true)
            } else {
                tokenizer.decode_step(id, &mut ids, &mut prefix, &mut prefix_index, true)
            };
            if let Some(delta) = step.unwrap() {
                text.push_str(&delta);
            }
        }
        assert!(
            text.starts_with("é") && text.ends_with(" suffix"),
            "eager={eager}: {text:?}"
        );
    }
    let after = thread_decode_activity_stats();
    for (b, a) in before.iter().zip(after.iter()) {
        assert_eq!(
            a.prefix_mismatches, b.prefix_mismatches,
            "eager and raw steps: {} counted a recovery",
            a.kind
        );
    }
}

#[test]
fn test_mock_tokenizer_encode() {
    let tokenizer = mock::MockTokenizer::new();
    let encoding = tokenizer.encode("Hello world", false).unwrap();
    let token_ids = encoding.token_ids();
    assert_eq!(token_ids, &[1, 2]); // "Hello" -> 1, "world" -> 2
}

#[test]
fn test_mock_tokenizer_decode() {
    let tokenizer = mock::MockTokenizer::new();
    let text = tokenizer.decode(&[1, 2], false).unwrap();
    assert_eq!(text, "Hello world");
}

#[test]
fn test_mock_tokenizer_decode_skip_special() {
    let tokenizer = mock::MockTokenizer::new();

    // With special tokens
    let text = tokenizer.decode(&[1000, 1, 2, 999], false).unwrap();
    assert_eq!(text, "<bos> Hello world <eos>");

    // Without special tokens
    let text = tokenizer.decode(&[1000, 1, 2, 999], true).unwrap();
    assert_eq!(text, "Hello world");
}

#[test]
fn test_tokenizer_wrapper() {
    let mock_tokenizer = Arc::new(mock::MockTokenizer::new());
    let tokenizer = Tokenizer::from_arc(mock_tokenizer);

    let encoding = tokenizer.encode("Hello world", false).unwrap();
    assert_eq!(encoding.token_ids(), &[1, 2]);

    let text = tokenizer.decode(&[1, 2], false).unwrap();
    assert_eq!(text, "Hello world");

    assert_eq!(tokenizer.vocab_size(), 14);

    assert_eq!(tokenizer.token_to_id("Hello"), Some(1));
    assert_eq!(tokenizer.token_to_id("unknown"), None);

    assert_eq!(tokenizer.id_to_token(1), Some("Hello".to_string()));
    assert_eq!(tokenizer.id_to_token(9999), None);
}

#[test]
fn test_decode_stream_basic() {
    let mock_tokenizer = Arc::new(mock::MockTokenizer::new());
    let tokenizer = Tokenizer::from_arc(mock_tokenizer);

    // Create a decode stream with initial tokens [1, 2] = "Hello world"
    let initial_tokens = vec![1, 2];
    let mut stream = tokenizer.decode_stream(&initial_tokens, false);

    // Step with token 3 ("test").
    // DecodeStream computes:
    //   prefix_text = decode([1, 2]) = "Hello world"
    //   new_text    = decode([1, 2, 3]) = "Hello world test"
    // The incremental output is the suffix beyond prefix_text: " test"
    let result = stream.step(3).unwrap();
    assert_eq!(result, Some(" test".to_string()));

    // The stream should now track all three tokens
    assert_eq!(stream.tokens(), &[1, 2, 3]);
}

#[test]
fn test_decode_stream_multiple_steps() {
    let mock_tokenizer = Arc::new(mock::MockTokenizer::new());
    let tokenizer = Tokenizer::from_arc(mock_tokenizer);

    // Start with a single token [1] = "Hello"
    let initial_tokens = vec![1];
    let mut stream = tokenizer.decode_stream(&initial_tokens, false);

    // Step with token 2 ("world"):
    //   prefix_text = decode([1]) = "Hello"
    //   new_text    = decode([1, 2]) = "Hello world"
    //   incremental = " world"
    let result = stream.step(2).unwrap();
    assert_eq!(result, Some(" world".to_string()));

    // Step with token 3 ("test"):
    //   prefix_text = decode([2]) = "world"
    //   new_text    = decode([2, 3]) = "world test"
    //   incremental = " test"
    let result = stream.step(3).unwrap();
    assert_eq!(result, Some(" test".to_string()));

    assert_eq!(stream.tokens(), &[1, 2, 3]);
}

#[test]
fn test_decode_stream_flush() {
    let mock_tokenizer = Arc::new(mock::MockTokenizer::new());
    let tokenizer = Tokenizer::from_arc(mock_tokenizer);

    let initial_tokens = vec![1]; // "Hello"
    let mut stream = tokenizer.decode_stream(&initial_tokens, false);

    // Both steps produce text, advancing read_offset each time
    let step1 = stream.step(2).unwrap();
    assert_eq!(step1, Some(" world".to_string()));

    let step2 = stream.step(3).unwrap();
    assert_eq!(step2, Some(" test".to_string()));

    // After successful steps that consumed all tokens, read_offset == all_token_ids.len(),
    // so flush has nothing remaining and returns None.
    let flushed = stream.flush().unwrap();
    assert_eq!(flushed, None);
}

#[test]
fn test_special_tokens() {
    let mock_tokenizer = Arc::new(mock::MockTokenizer::new());
    let tokenizer = Tokenizer::from_arc(mock_tokenizer);

    let special_tokens = tokenizer.get_special_tokens();
    assert_eq!(special_tokens.bos_token, Some("<bos>".to_string()));
    assert_eq!(special_tokens.eos_token, Some("<eos>".to_string()));
    assert_eq!(special_tokens.unk_token, Some("<unk>".to_string()));
    assert!(special_tokens.sep_token.is_none());
    assert!(special_tokens.pad_token.is_none());
}

#[test]
fn test_batch_encode() {
    let tokenizer = mock::MockTokenizer::new();
    let inputs = vec!["Hello", "world", "test"];
    let encodings = tokenizer.encode_batch(&inputs, false).unwrap();

    assert_eq!(encodings.len(), 3);
    assert_eq!(encodings[0].token_ids(), &[1]); // "Hello" -> 1
    assert_eq!(encodings[1].token_ids(), &[2]); // "world" -> 2
    assert_eq!(encodings[2].token_ids(), &[3]); // "test" -> 3
}

#[test]
fn test_thread_safety() {
    use std::thread;

    let mock_tokenizer = Arc::new(mock::MockTokenizer::new());
    let tokenizer = Tokenizer::from_arc(mock_tokenizer);

    // Spawn multiple threads that use the same tokenizer
    let handles: Vec<_> = (0..10)
        .map(|i| {
            let tokenizer_clone = tokenizer.clone();
            thread::spawn(move || {
                let text = "Hello test".to_string();
                let encoding = tokenizer_clone.encode(&text, false).unwrap();
                let decoded = tokenizer_clone.decode(encoding.token_ids(), false).unwrap();
                assert!(decoded.contains("Hello") || decoded.contains("test"));
                i
            })
        })
        .collect();

    // Wait for all threads to complete
    for handle in handles {
        handle.join().unwrap();
    }
}

/// Regression test: DecodeStream must not panic when prefix_text.len()
/// falls mid-codepoint in new_text.  This happens with real tokenizers
/// that use byte-fallback — partial byte tokens merge into multi-byte
/// characters when more context arrives, changing the byte length of
/// the prefix portion.
#[test]
fn test_decode_stream_multibyte_char_boundary() {
    use anyhow::Result;

    use crate::{
        stream::DecodeStream,
        traits::{Decoder, Encoder, Encoding, SpecialTokens, Tokenizer as TokenizerTrait},
    };

    /// Mock tokenizer simulating byte-fallback context sensitivity.
    ///
    /// decode([1, 2])   → "abc"  (3 bytes — incomplete byte rendered as ASCII)
    /// decode([1, 2, 3]) → "ab🎉" (6 bytes — merged into 4-byte emoji)
    ///
    /// prefix_text.len() = 3 lands inside the emoji (bytes 2..6 in new_text).
    struct MultiByteTokenizer {
        special_tokens: SpecialTokens,
    }

    impl Encoder for MultiByteTokenizer {
        fn encode(&self, _input: &str, _add_special_tokens: bool) -> Result<Encoding> {
            Ok(Encoding::Plain(vec![]))
        }

        fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
            inputs
                .iter()
                .map(|s| self.encode(s, add_special_tokens))
                .collect()
        }
    }

    impl Decoder for MultiByteTokenizer {
        fn decode(&self, token_ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
            Ok(match token_ids {
                [1, 2] => "abc".into(),
                [1, 2, 3] => "ab\u{1F389}".into(), // "ab🎉"
                _ => String::new(),
            })
        }
    }

    impl TokenizerTrait for MultiByteTokenizer {
        fn vocab_size(&self) -> usize {
            10
        }
        fn get_special_tokens(&self) -> &SpecialTokens {
            &self.special_tokens
        }
        fn token_to_id(&self, _token: &str) -> Option<u32> {
            None
        }
        fn id_to_token(&self, _id: u32) -> Option<String> {
            None
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    let tokenizer: Arc<dyn TokenizerTrait> = Arc::new(MultiByteTokenizer {
        special_tokens: SpecialTokens::default(),
    });
    let prompt_tokens = vec![1, 2];
    let mut stream = DecodeStream::new(tokenizer, &prompt_tokens, false);

    // Without the char-boundary fix this panics:
    //   "byte index 3 is not a char boundary; it is inside '🎉' (bytes 2..6)"
    let result = stream.step(3).unwrap();
    assert_eq!(result, Some("\u{1F389}".to_string()));
}

/// A run of ids that add no text costs a `DecodeStream` each id its own
/// step. Special tokens the stream skips and bytes that never complete a
/// character once had the whole run decoded again at every id: 2,000 of them
/// read two million ids.
#[test]
fn decode_stream_steps_a_run_that_adds_no_text_without_reading_the_run_again() {
    use std::sync::atomic::{AtomicU64, Ordering};

    use anyhow::Result;

    use crate::{
        huggingface::rendered_ids,
        stream::DecodeStream,
        traits::{DecodeStep, Encoding, IncrementalDecoder, SpecialTokens},
        TokenizerTrait,
    };

    /// The fixture, counting the ids its whole decodes are handed. Every
    /// step is the fixture's own, whose window renders count themselves.
    struct Counted {
        inner: Arc<dyn TokenizerTrait>,
        decoded: AtomicU64,
    }

    impl Encoder for Counted {
        fn encode(&self, input: &str, add_special_tokens: bool) -> Result<Encoding> {
            self.inner.encode(input, add_special_tokens)
        }

        fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
            self.inner.encode_batch(inputs, add_special_tokens)
        }
    }

    impl Decoder for Counted {
        fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
            self.decoded
                .fetch_add(token_ids.len() as u64, Ordering::Relaxed);
            self.inner.decode(token_ids, skip_special_tokens)
        }

        fn finish_decode(
            &self,
            ids: &mut Vec<u32>,
            prefix: &mut String,
            prefix_index: &mut usize,
            skip_special_tokens: bool,
        ) -> Result<DecodeStep> {
            self.inner
                .finish_decode(ids, prefix, prefix_index, skip_special_tokens)
        }

        fn decode_step_reporting(
            &self,
            token_id: u32,
            ids: &mut Vec<u32>,
            prefix: &mut String,
            prefix_index: &mut usize,
            skip_special_tokens: bool,
            eager: bool,
        ) -> Result<DecodeStep> {
            self.inner.decode_step_reporting(
                token_id,
                ids,
                prefix,
                prefix_index,
                skip_special_tokens,
                eager,
            )
        }

        fn incremental_decoder(
            &self,
            skip_special_tokens: bool,
        ) -> Option<Box<dyn IncrementalDecoder>> {
            self.inner.incremental_decoder(skip_special_tokens)
        }
    }

    impl TokenizerTrait for Counted {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn get_special_tokens(&self) -> &SpecialTokens {
            self.inner.get_special_tokens()
        }
        fn token_to_id(&self, token: &str) -> Option<u32> {
            self.inner.token_to_id(token)
        }
        fn id_to_token(&self, id: u32) -> Option<String> {
            self.inner.id_to_token(id)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    let fixture = byte_fallback_full_tokenizer(Vec::new());
    let (word, invalid, special) = (1u32, 0xFF + 2, 258);
    for (held, what) in [
        (special, "skipped special tokens"),
        (invalid, "bytes of no character"),
    ] {
        let mut ids = vec![word];
        ids.resize(2001, held);
        ids.push(word);
        let counted = Arc::new(Counted {
            inner: fixture.clone(),
            decoded: AtomicU64::new(0),
        });
        let mut stream = DecodeStream::new(counted.clone(), &[], true);
        let mut text = String::new();
        let before = rendered_ids();
        for &id in &ids {
            text.extend(stream.step(id).unwrap());
        }
        let read = counted.decoded.load(Ordering::Relaxed) + rendered_ids() - before;
        text.extend(stream.flush().unwrap());
        assert_eq!(
            text,
            fixture.decode(&ids, true).unwrap(),
            "{what}: the whole text"
        );
        assert_eq!(stream.tokens(), ids, "{what}: every id is kept");
        assert!(
            read <= 4 * ids.len() as u64,
            "{what}: {read} ids read to step {} ids",
            ids.len()
        );
    }
}

/// A character of two byte tokens costs the window step two renders: its
/// lead byte, a byte no character ends with, is held with none. Each such
/// character once cost three renders, nine ids where six are read.
#[test]
fn lead_byte_token_is_held_with_no_window_render() {
    use crate::huggingface::rendered_ids;

    const CHARACTERS: u64 = 1000;
    let fixture = byte_fallback_full_tokenizer(Vec::new());
    let (word, lead, last) = (1u32, 0xC3 + 2, 0xA9 + 2);
    let mut ids = vec![word];
    for _ in 0..CHARACTERS {
        ids.extend([lead, last]);
    }
    let mut sequence = crate::sequence::Sequence::new_with_options(fixture.clone(), true);
    let mut text = String::new();
    let before = rendered_ids();
    for &id in &ids {
        text.push_str(&sequence.append_token(id).unwrap());
    }
    let rendered = rendered_ids() - before;
    text.push_str(&sequence.finish().unwrap());
    assert_eq!(text, fixture.decode(&ids, true).unwrap());
    assert_eq!(
        text.chars().filter(|&c| c == '\u{e9}').count() as u64,
        CHARACTERS
    );
    // The word renders alone and as the first prefix; a character renders
    // the window it completes (four ids at most) and its own two as the
    // next prefix.
    assert!(
        rendered <= 6 * CHARACTERS + 2,
        "{rendered} ids rendered to step {CHARACTERS} characters of two byte tokens"
    );
}

/// The deltas of a stream through the public `Sequence` API, then its finish:
/// what a client reads over a whole stream.
fn sequence_deltas(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    ids: &[u32],
    skip_special_tokens: bool,
) -> (Vec<String>, String) {
    let mut sequence = crate::Sequence::new_with_options(tokenizer.clone(), skip_special_tokens);
    let mut text = String::new();
    let deltas = ids
        .iter()
        .map(|&id| {
            let before = text.len();
            sequence.append_token_into(id, &mut text).unwrap();
            text[before..].to_string()
        })
        .collect();
    (deltas, sequence.finish().unwrap())
}

/// What the stop decoder appends into one buffer: every token, then the finish.
fn decoded_whole(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    ids: &[u32],
    skip_special_tokens: bool,
) -> String {
    let mut decoder = crate::StopSequenceDecoder::new(
        tokenizer.clone(),
        crate::StopSequenceConfig::default(),
        skip_special_tokens,
    );
    let mut text = String::new();
    for &id in ids {
        decoder.process_token_into(id, &mut text).unwrap();
    }
    decoder.finish_into(&mut text).unwrap();
    text
}

/// Every case read four ways: the full decode, `Sequence`'s deltas and
/// finish, and the stop decoder as deltas, a batch and one buffer, each
/// against the case's full or streamed text.
fn assert_decodes(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    cases: &[(&[u32], bool, &str, &str)],
) {
    for &(ids, skip, full, streamed) in cases {
        assert_eq!(
            tokenizer.decode(ids, skip).unwrap(),
            full,
            "ids={ids:?} skip={skip}"
        );
        let (deltas, finish) = sequence_deltas(tokenizer, ids, skip);
        assert_eq!(
            deltas.concat() + &finish,
            streamed,
            "ids={ids:?} skip={skip}: deltas {deltas:?}, finish {finish:?}"
        );
        let (deltas, batch, _) =
            stream_all(tokenizer, ids, crate::StopSequenceConfig::default(), skip);
        assert_eq!(
            deltas.concat(),
            streamed,
            "stop decoder: ids={ids:?} skip={skip}"
        );
        assert_eq!(batch, full, "stop decoder batch: ids={ids:?} skip={skip}");
        assert_eq!(
            decoded_whole(tokenizer, ids, skip),
            streamed,
            "whole: ids={ids:?} skip={skip}"
        );
    }
}

/// A byte-fallback stream that ends while its window holds a byte run: the
/// end releases what is text (a literal replacement character, a character
/// complete before the cut bytes, a stray byte as the full decode's
/// replacement character) and nothing for a character the end cut, through
/// `Sequence`, the stop decoder and the non-streaming path alike; the full
/// decode renders a run the cut leaves invalid as one replacement character
/// per byte.
#[test]
fn byte_fallback_stream_end_releases_held_text_but_not_a_cut_character() {
    let tokenizer = byte_fallback_full_tokenizer(Vec::new());
    let emoji = byte_ids("\u{1F600}");
    let mut x_then_half = vec![1];
    x_then_half.extend_from_slice(&emoji[..2]);
    let mut stray_then_lead = vec![0xFF + 2];
    stray_then_lead.push(emoji[0]);
    let mut e_then_lead = byte_ids("\u{E9}");
    e_then_lead.push(emoji[0]);
    let lead_then_special = vec![emoji[0], 258];
    // (ids, the full decode, what the stream reads); special tokens skipped.
    let cases: [(Vec<u32>, String, &str); 7] = [
        (byte_ids("\u{FFFD}"), "\u{FFFD}".into(), "\u{FFFD}"),
        (emoji.clone(), "\u{1F600}".into(), "\u{1F600}"),
        (emoji[..3].to_vec(), "\u{FFFD}".repeat(3), ""),
        (x_then_half, format!("x{}", "\u{FFFD}".repeat(2)), "x"),
        (e_then_lead, "\u{FFFD}".repeat(3), "\u{E9}"),
        (stray_then_lead, "\u{FFFD}".repeat(2), "\u{FFFD}"),
        (lead_then_special, "\u{FFFD}".into(), ""),
    ];
    let cases: Vec<(&[u32], bool, &str, &str)> = cases
        .iter()
        .map(|(ids, full, streamed)| (ids.as_slice(), true, full.as_str(), *streamed))
        .collect();
    assert_decodes(&tokenizer, &cases);
}

/// A byte behind a lost run stays on that run through a special token the
/// stream skips: the token renders nothing and does not split the run, so
/// the byte is one more replacement character, as it is in the same stream
/// without the token and in the full decode. It is not a character the end
/// of the stream cut short, also where it is a lead byte.
#[test]
fn byte_fallback_lost_run_goes_on_behind_a_skipped_special_token() {
    use crate::{SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder};
    let tokenizer = byte_fallback_full_tokenizer(Vec::new());
    let stream = |ids: &[u32]| {
        let mut decoder =
            StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), true);
        let mut text = String::new();
        for &id in ids {
            if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
                text.push_str(&delta);
            }
        }
        if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
            text.push_str(&delta);
        }
        text
    };
    // The word, three lead bytes and an invalid byte (the run is lost at its
    // fourth byte), then a lead byte, of two or of three, as the last token.
    let (word, lead_of_three, invalid, special) = (1, 0xE6 + 2, 0xFF + 2, 258);
    for last in [0xC3 + 2, lead_of_three] {
        let plain = [
            word,
            lead_of_three,
            lead_of_three,
            lead_of_three,
            invalid,
            last,
        ];
        let mut with_special = plain.to_vec();
        with_special.insert(5, special);
        let full = tokenizer.decode(&with_special, true).unwrap();
        assert_eq!(full.matches('\u{FFFD}').count(), 5, "the full decode");
        assert_eq!(stream(&plain), full, "without the special token");
        assert_eq!(stream(&with_special), full, "with the special token");
    }
}

/// A seed that ends in a lost run is context the stream keeps. A special
/// token the stream skips behind it renders nothing and does not split the
/// run: the bytes behind the token stream as they do without it, step by
/// step and at the end of the stream, a lead byte as the last token too.
#[test]
fn byte_fallback_seeded_lost_run_goes_on_behind_a_skipped_special_token() {
    let tokenizer = byte_fallback_full_tokenizer(Vec::new());
    let (word, lead_of_three, invalid, special) = (1, 0xE6 + 2, 0xFF + 2, 258);
    let lost = [lead_of_three, lead_of_three, lead_of_three, invalid];
    // The text of each generated byte, the end of the stream last, and what
    // the special tokens rendered.
    let steps = |seed: &[u32], generated: &[u32]| {
        let mut sequence =
            crate::Sequence::with_tokens_and_options(tokenizer.clone(), seed.to_vec(), true);
        let (mut texts, mut by_special) = (Vec::new(), String::new());
        for &id in generated {
            let text = sequence.append_token(id).unwrap();
            if id == special {
                by_special.push_str(&text);
            } else {
                texts.push(text);
            }
        }
        texts.push(sequence.finish().unwrap());
        (texts, by_special)
    };
    let mut differing = Vec::new();
    for seed in [[&[word][..], &lost[..]].concat(), lost.to_vec()] {
        for last in [0xC3 + 2, lead_of_three, invalid, u32::from(b'a') + 2] {
            for (plain, with_special) in [
                (vec![last], vec![special, last]),
                (vec![last, last], vec![special, last, last]),
                (vec![last, last], vec![last, special, last]),
            ] {
                let (want, got) = (steps(&seed, &plain), steps(&seed, &with_special));
                if want != got {
                    differing.push(format!(
                        "seed {seed:?} then {with_special:?}: {got:?}, without the token {want:?}"
                    ));
                }
            }
        }
    }
    assert!(differing.is_empty(), "{differing:#?}");
}

/// Bytes behind a lost run and a special token the stream skips cost what
/// they cost without the token: each streams its replacement character at
/// once, and the window stays the lost run instead of growing with them.
#[test]
fn byte_fallback_lost_run_stays_a_small_window_behind_a_skipped_special_token() {
    use crate::{
        huggingface::rendered_ids, SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    };
    let tokenizer = byte_fallback_full_tokenizer(Vec::new());
    let (word, invalid, special) = (1u32, 0xFF + 2, 258);
    // A lost run, then 1,024 two-byte characters: bytes of the same run, one
    // replacement character each in the full decode.
    let read = |with_special: bool| {
        let mut ids = vec![word, invalid, invalid, invalid, invalid];
        if with_special {
            ids.push(special);
        }
        for _ in 0..1024 {
            ids.extend([0xC3 + 2, 0xA9 + 2]);
        }
        let mut decoder =
            StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), true);
        let (mut text, mut steps_with_text, mut max_window) = (String::new(), 0, 0);
        let before = rendered_ids();
        for &id in &ids {
            if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
                text.push_str(&delta);
                steps_with_text += 1;
            }
            max_window = max_window.max(decoder.sequence_window_len());
        }
        let rendered = rendered_ids() - before;
        if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
            text.push_str(&delta);
        }
        let full = tokenizer.decode(&ids, true).unwrap();
        assert_eq!(text, full, "the whole text, special token: {with_special}");
        (steps_with_text, max_window, rendered)
    };
    let plain = read(false);
    assert!(
        plain.1 <= 8 && plain.2 <= 64,
        "the run without the token: {plain:?}"
    );
    assert_eq!(
        read(true),
        plain,
        "steps with text, largest window, ids rendered"
    );
}

/// A byte behind a lost run is asked the skip test only in a file that marks
/// a byte token special: only there can a byte be a token the stream skips.
/// In every other file the bytes of a lost run go on without the test.
#[test]
fn byte_fallback_lost_run_asks_the_skip_test_of_a_byte_only_where_one_is_marked_special() {
    use crate::{huggingface::skip_tests, StopSequenceConfig, StopSequenceDecoder};
    let (word, stray) = (1u32, 0x80 + 2);
    // The skip tests of 64 bytes behind a run the stream already told lost.
    let asked = |tokenizer: Arc<dyn crate::TokenizerTrait>| {
        let mut decoder = StopSequenceDecoder::new(tokenizer, StopSequenceConfig::default(), true);
        for id in [word, stray, stray, stray, stray, stray] {
            decoder.process_token(id).unwrap();
        }
        let before = skip_tests();
        for _ in 0..64 {
            decoder.process_token(stray).unwrap();
        }
        skip_tests() - before
    };
    assert_eq!(
        [
            asked(byte_fallback_full_tokenizer(Vec::new())),
            asked(bare_byte_fallback(false)),
            asked(bare_byte_fallback(true)),
        ],
        [0, 0, 64],
        "a piece table whose special token is no byte, no table and `<0x81>` \
         an added token that is not special, no table and `<0x81>` special"
    );
}

/// A byte-level stream keeps complete held text and invalid bytes, but drops
/// the bytes of a character the end cut short. A literal replacement
/// character remains text through `Sequence` and the stop decoder alike.
#[test]
fn byte_level_stream_end_drops_a_cut_character() {
    use crate::byte_level::tests::{byte_level_tokenizer, byte_token, SPECIAL};
    let hf = byte_level_tokenizer();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(hf.clone()));
    let id = |token: &str| hf.token_to_id(token).expect(token);
    let (hello, world) = (id("hello"), id("Ġworld"));
    // A lone continuation byte (A9); a lone lead byte (C3); a space and the
    // lead byte of a three-byte character (20 E0); the first two bytes of a
    // four-byte emoji (F0 9F) and its third and fourth (98 80); the three
    // bytes of a literal U+FFFD as one token.
    let (continuation, lead, space_lead) = (id("©"), id("Ã"), id("Ġà"));
    let (emoji_half, emoji_third, emoji_last) =
        (id("ðŁ"), id(&byte_token(0x98)), id(&byte_token(0x80)));
    let literal = id("ï¿½");
    let special = id(SPECIAL);
    // (ids, skip special tokens, the full decode, what the stream reads)
    let cases: [(&[u32], bool, &str, &str); 12] = [
        (&[literal], false, "\u{FFFD}", "\u{FFFD}"),
        (
            &[hello, world, continuation],
            false,
            "hello world\u{FFFD}",
            "hello world\u{FFFD}",
        ),
        (
            &[hello, continuation, continuation],
            false,
            "hello\u{FFFD}\u{FFFD}",
            "hello\u{FFFD}\u{FFFD}",
        ),
        (&[continuation, special], true, "\u{FFFD}", "\u{FFFD}"),
        (&[space_lead], false, " \u{FFFD}", " "),
        (&[lead], false, "\u{FFFD}", ""),
        (&[hello, emoji_half], false, "hello\u{FFFD}", "hello"),
        (
            &[hello, emoji_half, emoji_third],
            false,
            "hello\u{FFFD}",
            "hello",
        ),
        (
            &[hello, emoji_half, emoji_third, emoji_last],
            false,
            "hello\u{1F600}",
            "hello\u{1F600}",
        ),
        (
            &[hello, continuation, lead],
            false,
            "hello\u{FFFD}\u{FFFD}",
            "hello\u{FFFD}",
        ),
        (&[lead, special], true, "\u{FFFD}", ""),
        // A run the model itself closes (a special token after the two
        // bytes) is no cut: its step renders it as the full decode does.
        (
            &[hello, emoji_half, special],
            false,
            "hello\u{FFFD}<|im_end|>",
            "hello\u{FFFD}<|im_end|>",
        ),
    ];
    assert_decodes(&tokenizer, &cases);
    // The steps hold what the reference holds; the end drops only a cut
    // character and keeps complete or invalid text before it.
    let (deltas, finish) = sequence_deltas(&tokenizer, &[hello, world, continuation], false);
    assert_eq!(deltas, ["hello", " world", ""]);
    assert_eq!(finish, "\u{FFFD}");
    let (deltas, finish) = sequence_deltas(&tokenizer, &[space_lead], false);
    assert_eq!(deltas, [""]);
    assert_eq!(finish, " ");
    let (deltas, finish) = sequence_deltas(&tokenizer, &[hello, emoji_half, emoji_third], false);
    assert_eq!(deltas, ["hello", "", ""]);
    assert_eq!(finish, "");
    // A special token the stream skips after a held byte releases nothing at
    // its step; the end keeps a stray byte but drops a cut one.
    let (deltas, finish) = sequence_deltas(&tokenizer, &[continuation, special], true);
    assert_eq!(deltas, ["", ""]);
    assert_eq!(finish, "\u{FFFD}");
    let (deltas, finish) = sequence_deltas(&tokenizer, &[lead, special], true);
    assert_eq!(deltas, ["", ""]);
    assert_eq!(finish, "");
}

/// A vocabulary whose decoder is a sequence with a byte-level member gets no
/// per-id table and streams through the generic window, which holds bytes
/// too: its end keeps complete text and invalid bytes but drops a character
/// the end cut short, through `Sequence`, the stop decoder and the one-buffer
/// path alike.
#[test]
fn byte_level_in_a_sequence_decoder_drops_an_incomplete_tail() {
    use tokenizers::{
        decoders::{sequence::Sequence as SequenceDecoder, DecoderWrapper},
        normalizers::replace::Replace,
    };

    use crate::byte_level::tests::{byte_level_tokenizer, SPECIAL};
    let mut hf = byte_level_tokenizer();
    hf.with_decoder(Some(DecoderWrapper::Sequence(SequenceDecoder::new(vec![
        ByteLevel::default().into(),
        Replace::new("o", "0").expect("valid replacement").into(),
    ]))));
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(hf.clone()));
    assert!(tokenizer.incremental_decoder(false).is_none());
    assert!(!tokenizer.uses_byte_fallback());
    let id = |token: &str| hf.token_to_id(token).expect(token);
    let (hello, world) = (id("hello"), id("Ġworld"));
    let (continuation, lead, space_lead, emoji_half) = (id("©"), id("Ã"), id("Ġà"), id("ðŁ"));
    let (literal, special) = (id("ï¿½"), id(SPECIAL));
    let cases: [(&[u32], bool, &str, &str); 7] = [
        (&[literal], false, "\u{FFFD}", "\u{FFFD}"),
        (
            &[hello, world, continuation],
            false,
            "hell0 w0rld\u{FFFD}",
            "hell0 w0rld\u{FFFD}",
        ),
        (&[space_lead], false, " \u{FFFD}", " "),
        (&[lead], false, "\u{FFFD}", ""),
        (&[hello, emoji_half], false, "hell0\u{FFFD}", "hell0"),
        (
            &[hello, continuation, lead],
            false,
            "hell0\u{FFFD}\u{FFFD}",
            "hell0\u{FFFD}",
        ),
        (&[lead, special], true, "\u{FFFD}", ""),
    ];
    assert_decodes(&tokenizer, &cases);

    let (deltas, finish) = sequence_deltas(&tokenizer, &[space_lead], false);
    assert_eq!(deltas, [""]);
    assert_eq!(finish, " ");
    assert!(!finish.contains(char::REPLACEMENT_CHARACTER));

    let mut decoder = crate::StopSequenceDecoder::new(
        tokenizer,
        crate::StopSequenceConfig::default().with_stop_token(special),
        false,
    );
    assert_eq!(
        decoder.process_token(space_lead).unwrap(),
        crate::SequenceDecoderOutput::Held
    );
    assert_eq!(
        decoder.process_token(special).unwrap(),
        crate::SequenceDecoderOutput::StoppedWithText(" ".into())
    );
}

/// The two request paths end the same public token stream the same way: a
/// configured stop uses `StopSequenceDecoder`, while no stop uses
/// `DecodeStream::flush`.
#[test]
fn decode_stream_and_stop_decoder_drop_the_same_incomplete_tail() {
    use crate::byte_level::tests::byte_level_tokenizer;

    let hf = byte_level_tokenizer();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(hf.clone()));
    let id = |token: &str| hf.token_to_id(token).expect(token);
    let cases: [(&[u32], &str); 4] = [
        (&[id("hello"), id("ðŁ")], "hello"),
        (&[id("Ġà")], " "),
        (&[id("©")], "\u{FFFD}"),
        (&[id("ï¿½")], "\u{FFFD}"),
    ];

    for (ids, expected) in cases {
        let mut without_stop = crate::DecodeStream::new(tokenizer.clone(), &[], false);
        let mut without_stop_text = String::new();
        for &id in ids {
            without_stop_text.extend(without_stop.step(id).unwrap());
        }
        without_stop_text.extend(without_stop.flush().unwrap());

        let mut with_stop = crate::StopSequenceDecoder::new(
            tokenizer.clone(),
            crate::StopSequenceConfig::default().with_stop_sequence("never matches"),
            false,
        );
        let mut with_stop_text = String::new();
        for &id in ids {
            with_stop
                .process_token_into(id, &mut with_stop_text)
                .unwrap();
        }
        with_stop.finish_into(&mut with_stop_text).unwrap();

        assert_eq!(without_stop_text, with_stop_text, "ids={ids:?}");
        assert_eq!(without_stop_text, expected, "ids={ids:?}");
    }
}

/// A seeded byte-level sequence: the seed is prompt text, so a sequence that
/// generated nothing releases nothing at its end even when the seed ends
/// inside a character; a generated token that completes the seed's character
/// streams it, as before, and the end releases what the generated tokens
/// left held.
#[test]
fn byte_level_seeded_sequence_does_not_reemit_prompt() {
    use crate::byte_level::tests::byte_level_tokenizer;
    let hf = byte_level_tokenizer();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(hf.clone()));
    let id = |token: &str| hf.token_to_id(token).expect(token);
    let (hello, space_lead, c3, a9) = (id("hello"), id("Ġà"), id("Ã"), id("©"));
    for seed in [
        vec![hello],
        vec![hello, space_lead],
        vec![c3],
        vec![hello, c3],
    ] {
        for skip in [false, true] {
            let mut unchanged =
                crate::Sequence::with_tokens_and_options(tokenizer.clone(), seed.clone(), skip);
            assert_eq!(unchanged.finish().unwrap(), "", "seed {seed:?} skip={skip}");
        }
    }
    // The seed's lead byte and a generated continuation byte make one character.
    let mut sequence = crate::Sequence::with_tokens_and_options(tokenizer.clone(), vec![c3], false);
    assert_eq!(sequence.append_token(a9).unwrap(), "é");
    assert_eq!(sequence.finish().unwrap(), "");
    // A generated stray byte left held: the end releases its replacement
    // character, as the full decode renders it.
    let mut sequence =
        crate::Sequence::with_tokens_and_options(tokenizer.clone(), vec![hello], false);
    assert_eq!(sequence.append_token(hello).unwrap(), "hello");
    assert_eq!(sequence.append_token(a9).unwrap(), "");
    assert_eq!(sequence.finish().unwrap(), "\u{FFFD}");
    // A generated lead byte the end cuts is dropped.
    let mut sequence = crate::Sequence::with_tokens_and_options(tokenizer, vec![hello], false);
    assert_eq!(sequence.append_token(c3).unwrap(), "");
    assert_eq!(sequence.finish().unwrap(), "");
}

/// Random id lists through the public `Sequence` API with its finish: the
/// stream is the lossy decode through its last complete character, with an
/// incomplete trailing character dropped.
#[test]
fn byte_level_random_id_streams_drop_an_incomplete_tail() {
    use crate::byte_level::tests::{byte_level_tokenizer, bytes_of};
    let hf = byte_level_tokenizer();
    let vocab_len = hf.get_vocab_size(true) as u32;
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(hf.clone()));
    let mut state = 0x9E37_79B9u32;
    let (mut ended_held, mut ended_cut) = (0, 0);
    for round in 0..400 {
        let len = 1 + round % 40;
        let ids: Vec<u32> = (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state % vocab_len
            })
            .collect();
        for skip in [false, true] {
            let full = tokenizer.decode(&ids, skip).unwrap();
            // Judged from the bytes, independently of the decoder: the
            // stream ends inside a character when its last invalid chunk is
            // the start of one and nothing more.
            let bytes = bytes_of(&hf, &ids, skip);
            let cut = bytes.utf8_chunks().last().is_some_and(|chunk| {
                std::str::from_utf8(chunk.invalid()).is_err_and(|error| error.error_len().is_none())
            });
            if cut {
                assert!(
                    full.ends_with('\u{FFFD}'),
                    "the full decode of a cut ends in U+FFFD: {full:?}"
                );
            }
            let streamed = if cut {
                full.strip_suffix(char::REPLACEMENT_CHARACTER)
                    .expect("a cut ends in U+FFFD")
                    .to_owned()
            } else {
                full.clone()
            };
            let (deltas, finish) = sequence_deltas(&tokenizer, &ids, skip);
            ended_held += usize::from(!finish.is_empty());
            ended_cut += usize::from(cut);
            assert_eq!(
                deltas.concat() + &finish,
                streamed,
                "ids={ids:?} skip={skip}"
            );
        }
    }
    assert!(ended_held > 0, "no round ended with held text");
    assert!(ended_cut > 0, "no round ended inside a character");
}

/// A vocabulary with a literal replacement character as a token and neither a
/// byte-level nor a byte-fallback decoder streams through the generic step,
/// which holds the character back: the end releases it too.
#[test]
fn generic_stream_end_releases_a_held_replacement_character() {
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": [],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "x": 1, "\u{FFFD}": 2
        }}
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    assert!(tokenizer.incremental_decoder(false).is_none());
    let cases: [(&[u32], &str); 3] = [
        (&[1, 2], "x \u{FFFD}"),
        (&[2], "\u{FFFD}"),
        (&[1, 2, 2], "x \u{FFFD} \u{FFFD}"),
    ];
    for (ids, expected) in cases {
        assert_eq!(
            tokenizer.decode(ids, false).unwrap(),
            expected,
            "ids={ids:?}"
        );
        let (deltas, finish) = sequence_deltas(&tokenizer, ids, false);
        assert_eq!(
            deltas.concat() + &finish,
            expected,
            "ids={ids:?}: deltas {deltas:?}, finish {finish:?}"
        );
        assert!(
            !finish.is_empty(),
            "ids={ids:?}: the end releases the held character"
        );
    }
}

/// `max_token_id` counts the added tokens `vocab_size` leaves out: two
/// placeholders added past the model's last id, the larger is the largest;
/// without them the model's last id is, a sparse vocabulary's largest id
/// whatever its count, and the default reads it off `vocab_size`.
#[test]
fn max_token_id_counts_the_added_tokens() {
    let with_added = |added_tokens: serde_json::Value| {
        let definition = serde_json::json!({
            "version": "1.0", "added_tokens": added_tokens,
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
                "[UNK]": 0, "a": 1, "b": 2, "c": 3
            }}
        });
        let native =
            tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
        crate::HuggingFaceTokenizer::from_tokenizer(native)
    };
    let added = |id: u32, content: &str| {
        serde_json::json!({
            "id": id, "content": content, "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false
        })
    };
    let placeholders = with_added(serde_json::json!([
        added(4, "<image>"),
        added(5, "<video>")
    ]));
    assert_eq!(crate::TokenizerTrait::vocab_size(&placeholders), 4);
    assert_eq!(crate::TokenizerTrait::max_token_id(&placeholders), Some(5));
    let plain = with_added(serde_json::json!([]));
    assert_eq!(crate::TokenizerTrait::max_token_id(&plain), Some(3));

    // A sparse vocabulary: two entries, the placeholder at 1500.
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": [],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "<image>": 1500
        }}
    });
    let sparse = crate::HuggingFaceTokenizer::from_tokenizer(
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap(),
    );
    assert_eq!(crate::TokenizerTrait::vocab_size(&sparse), 2);
    assert_eq!(crate::TokenizerTrait::max_token_id(&sparse), Some(1500));

    let mock = mock::MockTokenizer::new();
    let size = crate::TokenizerTrait::vocab_size(&mock);
    assert_eq!(
        crate::TokenizerTrait::max_token_id(&mock),
        Some(size as u32 - 1)
    );
}

/// A word vocabulary under `decoder`, with `specials` as its special tokens:
/// the vocabulary as `tokenizers` reads it, and the crate's wrapper of it.
fn special_run_vocabulary(
    vocab: serde_json::Value,
    decoder: serde_json::Value,
    specials: &[(u32, &str)],
) -> (tokenizers::Tokenizer, Arc<dyn crate::TokenizerTrait>) {
    let added: Vec<serde_json::Value> = specials
        .iter()
        .map(|(id, content)| {
            serde_json::json!({
                "id": id, "content": content, "special": true, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false
            })
        })
        .collect();
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": added,
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
        "decoder": decoder
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    let wrapped: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    (native, wrapped)
}

/// Words a `Fuse` decoder joins as they are (`x` = 1, `y` = 4), a token of
/// U+FFFD (2) and two special tokens (3, 5): no table reads it, so its
/// windows go through the `tokenizers` decode.
fn fused_words() -> (tokenizers::Tokenizer, Arc<dyn crate::TokenizerTrait>) {
    special_run_vocabulary(
        serde_json::json!({
            "[UNK]": 0, "x": 1, "\u{FFFD}": 2, "[EOS]": 3, "y": 4, "[PAD]": 5
        }),
        serde_json::json!({"type": "Fuse"}),
        &[(3, "[EOS]"), (5, "[PAD]")],
    )
}

/// WordPiece, where a token's text depends on its place in the window (the
/// first has no space in front): two words (1, 3), a continuation (2), a
/// continuation of no text (7), a token of U+FFFD (6) and two special
/// tokens (4, 5).
fn word_pieces() -> (tokenizers::Tokenizer, Arc<dyn crate::TokenizerTrait>) {
    special_run_vocabulary(
        serde_json::json!({
            "[UNK]": 0, "hello": 1, "##ing": 2, "world": 3, "[SEP]": 4, "[PAD]": 5,
            "\u{FFFD}": 6, "##": 7
        }),
        serde_json::json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
        &[(4, "[SEP]"), (5, "[PAD]")],
    )
}

#[test]
fn skipped_special_run_costs_each_token_no_render() {
    // 4,096 special tokens the stream skips, behind one token of text and
    // as the first tokens of a stream: the window step takes each without a
    // render, so the ids the renders read stay a handful a token. They grew
    // with the square of the run before: every such token rendered the
    // window so far, twice.
    use crate::{
        huggingface::rendered_ids, SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    };
    const RUN: usize = 4_096;
    let vocabularies = [
        ("fuse", fused_words().1, 1u32, 3u32),
        ("wordpiece", word_pieces().1, 1, 4),
        (
            "byte fallback",
            byte_fallback_full_tokenizer(vec![]),
            1,
            258,
        ),
    ];
    for (name, tokenizer, text, special) in vocabularies {
        for text_first in [true, false] {
            for stop_matching in [false, true] {
                let mut ids = vec![special; RUN];
                if text_first {
                    ids.insert(0, text);
                }
                ids.push(text);
                let config = StopSequenceConfig::default();
                let mut decoder = if stop_matching {
                    StopSequenceDecoder::for_stop_matching(tokenizer.clone(), config, true)
                } else {
                    StopSequenceDecoder::new(tokenizer.clone(), config, true)
                };
                let before = rendered_ids();
                let mut emitted = String::new();
                for &id in &ids {
                    if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
                        emitted.push_str(&delta);
                    }
                }
                if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
                    emitted.push_str(&delta);
                }
                let rendered = rendered_ids() - before;
                let case = format!("{name} text_first={text_first} stop_matching={stop_matching}");
                assert_eq!(emitted, tokenizer.decode(&ids, true).unwrap(), "{case}");
                assert!(
                    rendered > 0 && rendered <= 8 * ids.len() as u64,
                    "{case}: the renders read {rendered} ids for {} tokens",
                    ids.len()
                );
            }
        }
    }
}

#[test]
fn skipped_specials_leave_every_step_as_it_was() {
    // Streams made mostly of special tokens, with text, bytes, a token of no
    // text and U+FFFD between: with special tokens skipped and kept, each
    // stop decoder gives at every token and at the end what it gives when
    // its window step renders for every token (the step as it was before a
    // skipped special token took the short way), counts the same
    // recoveries, and, where no byte run is in play, gives the client what
    // the `tokenizers` stream gives.
    use crate::{
        huggingface::render_every_token, SequenceDecoderOutput, StopSequenceConfig,
        StopSequenceDecoder,
    };
    let (fused, fused_wrapped) = fused_words();
    let (pieces, pieces_wrapped) = word_pieces();
    // The same decoders over ids with a gap; the `Fuse` one with an added
    // token the model does not hold (`[NEW]`, 4): kept, it renders its text.
    let (gapped, gapped_wrapped) = special_run_vocabulary(
        serde_json::json!({"[UNK]": 0, "x": 1, "[EOS]": 3, "far": 20}),
        serde_json::json!({"type": "Fuse"}),
        &[(3, "[EOS]"), (4, "[NEW]")],
    );
    assert_eq!(gapped.token_to_id("[NEW]"), Some(4));
    assert_eq!(tokenizers::Model::id_to_token(gapped.get_model(), 4), None);
    let (gapped_pieces, gapped_pieces_wrapped) = special_run_vocabulary(
        serde_json::json!({"[UNK]": 0, "hello": 1, "##ing": 2, "[SEP]": 4, "far": 20}),
        serde_json::json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
        &[(4, "[SEP]")],
    );
    // A vocabulary's special tokens and ids it has no token for (a gap in
    // its ids, an id beyond its last), then its other ids; the byte fallback
    // one: x, a space byte, the bytes of é and 日, a stray continuation, 0xFF.
    let vocabularies = [
        (
            "fuse",
            Some(fused),
            fused_wrapped,
            vec![3, 5, 9],
            vec![1, 2, 4],
        ),
        (
            "fuse, a gap",
            Some(gapped),
            gapped_wrapped,
            vec![3, 4, 12, 1_000],
            vec![1, 20],
        ),
        (
            "wordpiece",
            Some(pieces),
            pieces_wrapped,
            vec![4, 5, 9],
            vec![1, 2, 3, 6, 7],
        ),
        (
            "wordpiece, a gap",
            Some(gapped_pieces),
            gapped_pieces_wrapped,
            vec![4, 12, 1_000],
            vec![1, 2, 20],
        ),
        (
            "byte fallback",
            None,
            byte_fallback_full_tokenizer(vec![]),
            vec![258, 100_000],
            vec![1, 34, 197, 171, 232, 153, 167, 130, 257],
        ),
        (
            "byte fallback, a gap",
            None,
            byte_fallback_full_with(vec![], &[("far", 300)]),
            vec![258, 280, 100_000],
            vec![1, 34, 197, 171, 232, 153, 167, 130, 257, 300],
        ),
    ];
    let mut state = 0x2545_F491u32;
    let mut draw = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut compared = 0;
    for (name, reference, tokenizer, specials, others) in &vocabularies {
        for round in 0..1_500usize {
            let ids: Vec<u32> = (0..1 + round % 40)
                .map(|_| {
                    let drawn = draw();
                    let pick = (drawn >> 8) as usize;
                    if drawn % 8 < 5 {
                        specials[pick % specials.len()]
                    } else {
                        others[pick % others.len()]
                    }
                })
                .collect();
            for skip in [true, false] {
                for stop_matching in [false, true] {
                    let case = format!("{name} ids={ids:?} skip={skip} matching={stop_matching}");
                    let build = || {
                        let config = StopSequenceConfig::default();
                        if stop_matching {
                            StopSequenceDecoder::for_stop_matching(tokenizer.clone(), config, skip)
                        } else {
                            StopSequenceDecoder::new(tokenizer.clone(), config, skip)
                        }
                    };
                    let (mut short, mut full) = (build(), build());
                    let mut steps = Vec::with_capacity(ids.len());
                    for &id in &ids {
                        render_every_token(true);
                        let want = full.process_token(id).unwrap();
                        render_every_token(false);
                        let got = short.process_token(id).unwrap();
                        assert_eq!(got, want, "{case}");
                        steps.push(got);
                    }
                    render_every_token(true);
                    let want = full.finish().unwrap();
                    render_every_token(false);
                    assert_eq!(short.finish().unwrap(), want, "{case}");
                    assert_eq!(
                        short.prefix_mismatches(),
                        full.prefix_mismatches(),
                        "{case}"
                    );
                    compared += steps.len();
                    let Some(reference) = reference.as_ref().filter(|_| !stop_matching) else {
                        continue;
                    };
                    let (mut window, mut prefix, mut prefix_index) = (Vec::new(), String::new(), 0);
                    for (&id, step) in ids.iter().zip(&steps) {
                        let want = tokenizers::tokenizer::step_decode_stream(
                            reference,
                            vec![id],
                            skip,
                            &mut window,
                            &mut prefix,
                            &mut prefix_index,
                        )
                        .expect("the tokenizers step")
                        .unwrap_or_default();
                        let got = match step {
                            SequenceDecoderOutput::Text(text) => text.as_str(),
                            _ => "",
                        };
                        assert_eq!(got, want, "{case}");
                    }
                }
            }
        }
    }
    assert!(compared > 100_000, "{compared} steps compared");
}

#[test]
fn unknown_id_run_costs_each_token_no_render() {
    // 4,096 ids the vocabulary has no token for (a gap in its ids, an id
    // beyond its last), behind one token of text and as the first tokens of
    // a stream, special tokens skipped and kept: every decode drops such an
    // id, so the window step takes each without a render and the ids the
    // renders read stay a handful a token. They grew with the square of the
    // run before: every such id rendered the window so far.
    use crate::{
        huggingface::rendered_ids, SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    };
    const RUN: usize = 4_096;
    let fuse = special_run_vocabulary(
        serde_json::json!({"[UNK]": 0, "x": 1, "[EOS]": 3, "far": 20}),
        serde_json::json!({"type": "Fuse"}),
        &[(3, "[EOS]")],
    );
    let wordpiece = special_run_vocabulary(
        serde_json::json!({"[UNK]": 0, "hello": 1, "[SEP]": 4, "far": 20}),
        serde_json::json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
        &[(4, "[SEP]")],
    );
    // Each vocabulary with its token of text (1), a gap in its ids and an
    // id beyond its last; the one with no gap (the model is not asked
    // there) with two ids beyond its last.
    let vocabularies = [
        ("fuse", fuse.1, 12u32, 1_000u32),
        ("fuse, no gap", fused_words().1, 6, 1_000),
        ("wordpiece", wordpiece.1, 12, 1_000),
        (
            "byte fallback",
            byte_fallback_full_with(vec![], &[("far", 300)]),
            280,
            100_000,
        ),
    ];
    let mut roads = Vec::new();
    for text_first in [true, false] {
        for stop_matching in [false, true] {
            for skip in [true, false] {
                roads.push((text_first, stop_matching, skip));
            }
        }
    }
    for (name, tokenizer, gap, beyond) in vocabularies {
        for unknown in [gap, beyond] {
            for &(text_first, stop_matching, skip) in &roads {
                let mut ids = vec![unknown; RUN];
                if text_first {
                    ids.insert(0, 1);
                }
                ids.push(1);
                let config = StopSequenceConfig::default();
                let mut decoder = if stop_matching {
                    StopSequenceDecoder::for_stop_matching(tokenizer.clone(), config, skip)
                } else {
                    StopSequenceDecoder::new(tokenizer.clone(), config, skip)
                };
                let before = rendered_ids();
                let mut emitted = String::new();
                for &id in &ids {
                    if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
                        emitted.push_str(&delta);
                    }
                }
                if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
                    emitted.push_str(&delta);
                }
                let rendered = rendered_ids() - before;
                let case = format!(
                    "{name} id={unknown} first={text_first} matching={stop_matching} skip={skip}"
                );
                assert_eq!(emitted, tokenizer.decode(&ids, skip).unwrap(), "{case}");
                assert!(
                    rendered > 0 && rendered <= 8 * ids.len() as u64,
                    "{case}: the renders read {rendered} ids for {} tokens",
                    ids.len()
                );
            }
        }
    }
}

#[test]
fn id_without_a_token_asks_the_model_and_a_token_asks_it_once() {
    // 256 ids the vocabulary has no token for between two tokens of text,
    // special tokens skipped and kept. Each vocabulary is built in memory,
    // so the load read no largest id and nothing copies the vocabulary to
    // learn one: the model's own lookup answers for an id, which makes no
    // text for an id without a token, and a set remembers the ids it
    // answered for with a token. So every such id asks the model, and a
    // token met before asks it nothing. The stream's text is the decode's
    // on each.
    use crate::{
        huggingface::model_lookups, SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    };
    const RUN: usize = 256;
    // `[EOS]` (3) and `[NEW]` (4) follow the model's three tokens.
    let (outside_native, outside) = special_run_vocabulary(
        serde_json::json!({"[UNK]": 0, "x": 1, "y": 2}),
        serde_json::json!({"type": "Fuse"}),
        &[(3, "[EOS]"), (4, "[NEW]")],
    );
    assert_eq!(outside_native.token_to_id("[NEW]"), Some(4));
    assert_eq!(
        tokenizers::Model::id_to_token(outside_native.get_model(), 3),
        None
    );
    // The same two added tokens behind a model whose ids leave 2 out.
    let (_, gapped) = special_run_vocabulary(
        serde_json::json!({"[UNK]": 0, "x": 1, "far": 20}),
        serde_json::json!({"type": "Fuse"}),
        &[(3, "[EOS]"), (4, "[NEW]")],
    );
    // The same behind a model whose largest id lies far past the count of
    // its tokens, where the set of a tokenizer built in memory ends.
    let (_, sparse) = special_run_vocabulary(
        serde_json::json!({"[UNK]": 0, "x": 1, "far": 5_000}),
        serde_json::json!({"type": "Fuse"}),
        &[(3, "[EOS]"), (4, "[NEW]")],
    );
    // Two texts on one id (1) hide the gap at 2: four texts fill the count
    // up to the largest id (3), a token of the model. Built in memory, the
    // model itself answers for the hidden id: no token.
    let (hidden_native, hidden) = special_run_vocabulary(
        serde_json::json!({"[UNK]": 0, "x": 1, "twin": 1, "far": 3}),
        serde_json::json!({"type": "Fuse"}),
        &[],
    );
    let hidden_model = hidden_native.get_model();
    assert_eq!(tokenizers::Model::get_vocab_size(hidden_model), 4);
    assert_eq!(tokenizers::Model::id_to_token(hidden_model, 2), None);
    assert_eq!(
        tokenizers::Model::id_to_token(hidden_model, 3).as_deref(),
        Some("far")
    );
    // Each vocabulary with an id it has no token for (the first past its
    // last where it has no gap, else a gap) and the id that ends the stream:
    // the largest id where it is a token of the model, whose text comes at
    // its own step.
    let vocabularies = [
        ("added tokens outside the model", outside, 5u32, 1u32),
        ("added tokens inside the model", fused_words().1, 6, 1),
        ("a gap", gapped, 2, 1),
        ("a far id past a gap", sparse, 2, 1),
        ("two texts on one id hide a gap", hidden, 2, 3),
    ];
    for (name, tokenizer, absent, last) in vocabularies {
        for unknown in [absent, 1_000] {
            for skip in [true, false] {
                let mut ids = vec![unknown; RUN];
                ids.insert(0, 1);
                ids.push(last);
                let mut decoder = StopSequenceDecoder::new(
                    tokenizer.clone(),
                    StopSequenceConfig::default(),
                    skip,
                );
                let before = model_lookups();
                let mut emitted = String::new();
                let mut last_step = String::new();
                for (index, &id) in ids.iter().enumerate() {
                    if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
                        if index + 1 == ids.len() {
                            last_step.push_str(&delta);
                        }
                        emitted.push_str(&delta);
                    }
                }
                if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
                    emitted.push_str(&delta);
                }
                let asked = model_lookups() - before;
                let case = format!("{name} id={unknown} skip={skip}");
                let whole = tokenizer.decode(&ids, skip).unwrap();
                assert_eq!(emitted, whole, "{case}");
                // The id that ends the stream is a token: its text comes at
                // its own step. The end of the stream would give a held id
                // its text back, so the joined text alone does not tell.
                let before_last = tokenizer.decode(&ids[..ids.len() - 1], skip).unwrap();
                assert_eq!(last_step, whole[before_last.len()..], "{case}: the last id");
                assert!(
                    asked >= RUN as u64,
                    "{case}: the model was asked {asked} times"
                );
                // Both tokens of the stream were met: a second stream of
                // them asks the model nothing.
                let before = model_lookups();
                let mut again = StopSequenceDecoder::new(
                    tokenizer.clone(),
                    StopSequenceConfig::default(),
                    skip,
                );
                for id in [1, last] {
                    again.process_token(id).unwrap();
                }
                assert_eq!(
                    model_lookups() - before,
                    0,
                    "{case}: a token met before asked the model"
                );
            }
        }
    }
}

#[test]
fn lost_run_is_told_through_an_id_without_a_token() {
    // A byte run that cannot become valid any more, with an id the vocabulary
    // has no token for among its pending bytes (a gap in the ids, an id
    // beyond the last): every decode drops such an id, so the pending bytes
    // are read without it and the run is told lost as it is without the id.
    // Each later byte then streams its replacement character at once, also
    // where the stream ends in bytes that start a character. Before, the id
    // hid the run: every byte rendered the window so far and the text came
    // when the stream ended.
    use crate::{
        huggingface::rendered_ids, SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    };
    const RUN: usize = 512;
    // The same vocabulary under a bare `ByteFallback` decoder: no table
    // reads it, so the check asks the added vocabulary and the model.
    let mut vocab = serde_json::Map::new();
    vocab.insert("[UNK]".into(), serde_json::json!(0));
    vocab.insert("x".into(), serde_json::json!(1));
    for byte in 0u32..=255 {
        vocab.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 2));
    }
    vocab.insert("[EOS]".into(), serde_json::json!(258));
    vocab.insert("far".into(), serde_json::json!(300));
    let bare = special_run_vocabulary(
        vocab.into(),
        serde_json::json!({"type": "ByteFallback"}),
        &[(258, "[EOS]")],
    )
    .1;
    let fixtures = [
        (
            "piece table",
            byte_fallback_full_with(vec![], &[("far", 300)]),
        ),
        ("no table", bare),
    ];
    let (word, stray, start) = (1u32, 0x80 + 2, 0xE6 + 2);
    for (unknown, (name, tokenizer)) in [280u32, 100_000]
        .into_iter()
        .flat_map(|unknown| fixtures.iter().map(move |pair| (unknown, pair)))
    {
        for skip in [true, false] {
            for tail in [vec![start, start], vec![word]] {
                let mut ids = vec![word, stray, unknown];
                ids.extend(std::iter::repeat_n(stray, RUN));
                ids.extend(&tail);
                let config = StopSequenceConfig::default();
                let mut decoder = StopSequenceDecoder::new(tokenizer.clone(), config, skip);
                let before = rendered_ids();
                let mut emitted = String::new();
                let mut steps_with_text = 0usize;
                for &id in &ids {
                    if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
                        emitted.push_str(&delta);
                        steps_with_text += 1;
                    }
                }
                if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
                    emitted.push_str(&delta);
                }
                let rendered = rendered_ids() - before;
                let case = format!("{name} id={unknown} skip={skip} tail={tail:?}");
                assert_eq!(emitted, tokenizer.decode(&ids, skip).unwrap(), "{case}");
                assert!(
                    steps_with_text > RUN / 2,
                    "{case}: {steps_with_text} steps handed out text"
                );
                assert!(
                    rendered <= 8 * ids.len() as u64,
                    "{case}: the renders read {rendered} ids for {} tokens",
                    ids.len()
                );
            }
        }
    }
}

#[test]
fn replacement_token_run_costs_each_token_no_render() {
    // 4,096 tokens whose own text is U+FFFD behind one token of text: the
    // step holds each as a possibly incomplete character (the rule of the
    // `tokenizers` stream), so the run's text comes out with the token that
    // ends it. The window step takes each without a render, so the ids the
    // renders read stay a handful a token. They grew with the square of the
    // run before: every such token rendered the window so far.
    use crate::{
        huggingface::rendered_ids, SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    };
    const RUN: usize = 4_096;
    let vocabularies = [
        ("wordpiece", word_pieces().1, 1u32, 6u32),
        (
            "byte fallback",
            byte_fallback_full_with(vec![], &[("\u{FFFD}", 259)]),
            1,
            259,
        ),
    ];
    for (name, tokenizer, text, replacement) in vocabularies {
        for stop_matching in [false, true] {
            let mut ids = vec![replacement; RUN];
            ids.insert(0, text);
            ids.push(text);
            let config = StopSequenceConfig::default();
            let mut decoder = if stop_matching {
                StopSequenceDecoder::for_stop_matching(tokenizer.clone(), config, true)
            } else {
                StopSequenceDecoder::new(tokenizer.clone(), config, true)
            };
            let before = rendered_ids();
            let mut steps = Vec::with_capacity(ids.len() + 1);
            for &id in &ids {
                steps.push(decoder.process_token(id).unwrap());
            }
            steps.push(decoder.finish().unwrap());
            let rendered = rendered_ids() - before;
            let texts: Vec<&str> = steps
                .iter()
                .map(|step| match step {
                    SequenceDecoderOutput::Text(text) => text.as_str(),
                    _ => "",
                })
                .collect();
            let case = format!("{name} stop_matching={stop_matching}");
            assert!(texts[1..=RUN].iter().all(|text| text.is_empty()), "{case}");
            assert_eq!(
                texts.concat(),
                tokenizer.decode(&ids, true).unwrap(),
                "{case}"
            );
            assert!(
                rendered > 0 && rendered <= 8 * ids.len() as u64,
                "{case}: the renders read {rendered} ids for {} tokens",
                ids.len()
            );
        }
    }
}

#[test]
fn replacement_tokens_leave_every_step_as_it_was() {
    // Streams made mostly of U+FFFD tokens, with text, bytes, special tokens
    // and a token of no text between: with special tokens skipped and kept,
    // each stop decoder gives at every token and at the end what it gives
    // when its window step renders for every token (the step as it was
    // before such a token took the short way), counts the same recoveries,
    // and, where no byte run is in play, gives the client what the
    // `tokenizers` stream gives.
    use crate::{
        huggingface::render_every_token, SequenceDecoderOutput, StopSequenceConfig,
        StopSequenceDecoder,
    };
    let (pieces, pieces_wrapped) = word_pieces();
    // A vocabulary's U+FFFD token, then its other ids; the byte fallback
    // one: x, the bytes of é and of U+FFFD, a stray continuation, [EOS].
    let vocabularies = [
        (
            "wordpiece",
            Some(pieces),
            pieces_wrapped,
            6u32,
            vec![1, 2, 3, 4, 5, 7],
        ),
        (
            "byte fallback",
            None,
            byte_fallback_full_with(vec![], &[("\u{FFFD}", 259)]),
            259,
            vec![1, 197, 171, 241, 193, 191, 130, 258],
        ),
    ];
    let mut state = 0x9E37_79B9u32;
    let mut draw = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut compared = 0;
    for (name, reference, tokenizer, replacement, others) in &vocabularies {
        for round in 0..1_500usize {
            let ids: Vec<u32> = (0..1 + round % 40)
                .map(|_| {
                    let drawn = draw();
                    if drawn % 8 < 5 {
                        *replacement
                    } else {
                        others[(drawn >> 8) as usize % others.len()]
                    }
                })
                .collect();
            for skip in [true, false] {
                for stop_matching in [false, true] {
                    let case = format!("{name} ids={ids:?} skip={skip} matching={stop_matching}");
                    let build = || {
                        let config = StopSequenceConfig::default();
                        if stop_matching {
                            StopSequenceDecoder::for_stop_matching(tokenizer.clone(), config, skip)
                        } else {
                            StopSequenceDecoder::new(tokenizer.clone(), config, skip)
                        }
                    };
                    let (mut short, mut full) = (build(), build());
                    let mut steps = Vec::with_capacity(ids.len());
                    for &id in &ids {
                        render_every_token(true);
                        let want = full.process_token(id).unwrap();
                        render_every_token(false);
                        let got = short.process_token(id).unwrap();
                        assert_eq!(got, want, "{case}");
                        steps.push(got);
                    }
                    render_every_token(true);
                    let want = full.finish().unwrap();
                    render_every_token(false);
                    assert_eq!(short.finish().unwrap(), want, "{case}");
                    assert_eq!(
                        short.prefix_mismatches(),
                        full.prefix_mismatches(),
                        "{case}"
                    );
                    compared += steps.len();
                    let Some(reference) = reference.as_ref().filter(|_| !stop_matching) else {
                        continue;
                    };
                    let (mut window, mut prefix, mut prefix_index) = (Vec::new(), String::new(), 0);
                    for (&id, step) in ids.iter().zip(&steps) {
                        let want = tokenizers::tokenizer::step_decode_stream(
                            reference,
                            vec![id],
                            skip,
                            &mut window,
                            &mut prefix,
                            &mut prefix_index,
                        )
                        .expect("the tokenizers step")
                        .unwrap_or_default();
                        let got = match step {
                            SequenceDecoderOutput::Text(text) => text.as_str(),
                            _ => "",
                        };
                        assert_eq!(got, want, "{case}");
                    }
                }
            }
        }
    }
    assert!(compared > 100_000, "{compared} steps compared");
}

/// The chunks of a [`crate::DecodeStream`] behind `prompt`: one a step, then
/// the flush; a step that holds its token reads as the empty text.
fn decode_stream_chunks(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    prompt: &[u32],
    steps: &[u32],
    skip_special_tokens: bool,
) -> Vec<String> {
    let mut stream = crate::DecodeStream::new(tokenizer.clone(), prompt, skip_special_tokens);
    let mut chunks: Vec<String> = steps
        .iter()
        .map(|&id| stream.step(id).unwrap().unwrap_or_default())
        .collect();
    chunks.push(stream.flush().unwrap().unwrap_or_default());
    chunks
}

/// The piece-table fixture as a tokenizer: 1 `<s>`, 4 `▁hello`, 5 `▁world`,
/// 8 9 10 the bytes of one three-byte character, 14 a byte no character
/// holds, 15 the byte of `A`.
fn piece_table_tokenizer(strip: bool) -> Arc<dyn crate::TokenizerTrait> {
    use crate::byte_fallback::tests::synthetic;
    Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(synthetic(
        strip,
    )))
}

/// The text of the last five prompt ids is prompt text, whatever tokens
/// spell it: the first token behind it streams its own text, with the
/// leading space it has behind the prompt and no replacement character of a
/// prompt byte. A plain seeded `Sequence` keeps the bytes of such a prompt as
/// text still to come (five ids that begin inside a character, a prompt that
/// ends inside one) or starts behind whole byte-token characters as at the
/// start of a text; the stream does neither.
#[test]
fn decode_stream_first_token_behind_byte_tokens_of_the_prompt_is_its_own_text() {
    for strip in [true, false] {
        let table = piece_table_tokenizer(strip);
        // A chain the piece table does not render; 259 is ` w`.
        let extra = if strip {
            vec![serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0})]
        } else {
            vec![]
        };
        let full = byte_fallback_full_with(extra, &[(" w", 259)]);
        for skip in [true, false] {
            for prompt in [
                // The last five ids begin inside the first character.
                vec![8, 9, 10, 8, 9, 10],
                vec![4, 8, 9, 10, 8, 9, 10],
                // Five ids of whole characters; one character alone; a start
                // token and a character.
                vec![8, 9, 10, 15, 15],
                vec![8, 9, 10],
                vec![1, 8, 9, 10],
                // The prompt ends inside a character the stream does not
                // complete.
                vec![4, 8, 9],
            ] {
                assert_eq!(
                    decode_stream_chunks(&table, &prompt, &[5], skip),
                    [" world", ""],
                    "prompt {prompt:?} strip={strip} skip={skip}"
                );
            }
            for text in ["\u{65e5}\u{65e5}", "\u{e9}\u{65e5}", "\u{1f642}"] {
                assert_eq!(
                    decode_stream_chunks(&full, &byte_ids(text), &[259], skip),
                    [" w", ""],
                    "prompt {text:?} strip={strip} skip={skip}"
                );
            }
            // A context that renders nothing: the first token starts the text.
            let first = if strip && skip { "world" } else { " world" };
            assert_eq!(
                decode_stream_chunks(&table, &[1, 1, 1, 1, 1], &[5, 4], skip),
                [first, " hello", ""],
                "start tokens alone strip={strip} skip={skip}"
            );
        }
    }
}

/// Where generated bytes join the bytes of the prompt, the stream is the
/// window step and not the two decodes it once made. Behind five prompt ids
/// that begin inside a character the run is lost, and each byte is its
/// replacement character, kept back until text follows that is none. A
/// first id that completes the character a prompt ends in sends that
/// character, which once was dropped with part of the next text. A byte no
/// character holds behind whole byte-token characters of the prompt sends
/// its own replacement character, not those of the prompt's bytes.
/// The chunks of the first row are those the two decodes made.
#[test]
fn decode_stream_bytes_behind_prompt_bytes_stream_by_the_window_step() {
    for strip in [true, false] {
        let table = piece_table_tokenizer(strip);
        for skip in [true, false] {
            assert_eq!(
                decode_stream_chunks(&table, &[8, 9, 10, 8, 9, 10], &[8, 9, 10, 5], skip),
                ["", "", "", "\u{FFFD}\u{FFFD}\u{FFFD} world", ""],
                "strip={strip} skip={skip}"
            );
            assert_eq!(
                decode_stream_chunks(&table, &[4, 8, 9], &[10, 5], skip),
                ["\u{65e5}", " world", ""],
                "strip={strip} skip={skip}"
            );
            assert_eq!(
                decode_stream_chunks(&table, &[8, 9, 10, 15, 15], &[14, 5], skip),
                ["", "\u{FFFD} world", ""],
                "strip={strip} skip={skip}"
            );
        }
    }
}

/// A prompt of byte tokens alone that ends inside a character leaves that
/// character open, not lost: the ids that complete it send it, and the
/// characters behind it stream as they do behind any other text. A whole
/// character of the prompt ahead of the open one stays prompt text. Bytes
/// that fail to complete the open character send their own replacement
/// characters alone, with the next text, as behind a byte no character
/// holds at the end of the prompt.
#[test]
fn decode_stream_completes_the_character_a_prompt_of_bytes_alone_leaves_open() {
    for strip in [true, false] {
        let table = piece_table_tokenizer(strip);
        for skip in [true, false] {
            let rows: [(&[u32], &[u32], &[&str]); 6] = [
                (
                    &[8, 9],
                    &[10, 8, 9, 10, 8, 9, 10, 5],
                    &[
                        "\u{65e5}", "", "", "\u{65e5}", "", "", "\u{65e5}", " world", "",
                    ],
                ),
                (&[8], &[9, 10, 5], &["", "\u{65e5}", " world", ""]),
                (&[8, 9, 10, 8, 9], &[10, 5], &["\u{65e5}", " world", ""]),
                (&[8, 9], &[14, 5], &["", "\u{FFFD} world", ""]),
                (&[8, 9], &[5], &[" world", ""]),
                (
                    &[8, 9, 10, 15, 14],
                    &[15, 15, 5],
                    &["", "", "\u{FFFD}\u{FFFD} world", ""],
                ),
            ];
            for (prompt, steps, want) in rows {
                assert_eq!(
                    decode_stream_chunks(&table, prompt, steps, skip),
                    want,
                    "prompt {prompt:?} steps {steps:?} strip={strip} skip={skip}"
                );
            }
        }
    }
}

/// The ids that complete a character the prompt leaves open leave no byte of
/// it alone in the window: the byte-token characters behind it stream whole,
/// behind a text token of the prompt, behind a whole byte-token character of
/// it and behind a piece that ends in a literal replacement character.
#[test]
fn decode_stream_streams_byte_characters_behind_a_character_the_prompt_left_open() {
    for strip in [true, false] {
        let table = piece_table_tokenizer(strip);
        for skip in [true, false] {
            let rows: [(&[u32], &[u32], &[&str]); 3] = [
                (
                    &[4, 8, 9],
                    &[10, 8, 9, 10, 5],
                    &["\u{65e5}", "", "", "\u{65e5}", " world", ""],
                ),
                (
                    &[4, 8, 9, 10, 8],
                    &[9, 10, 5],
                    &["", "\u{65e5}", " world", ""],
                ),
                (
                    &[16, 8, 9],
                    &[10, 8, 9, 10, 5],
                    &["\u{65e5}", "", "", "\u{65e5}", " world", ""],
                ),
            ];
            for (prompt, steps, want) in rows {
                assert_eq!(
                    decode_stream_chunks(&table, prompt, steps, skip),
                    want,
                    "prompt {prompt:?} steps {steps:?} strip={strip} skip={skip}"
                );
            }
        }
    }
}

/// The open character of the prompt stands pending in the window of the
/// sequence itself, so a tokenizer that keeps the default step of the trait
/// completes it as well. Its ids are bytes here, and a text that is no UTF-8
/// renders one replacement character an id. A twin that renders a cut
/// sequence as one replacement character cannot tell by text a character
/// the stream completed from a cut one: there the replacement characters of
/// the prompt come off as text sent, and no more.
#[test]
fn decode_stream_completes_the_open_character_of_the_prompt_behind_the_default_step() {
    struct ByteIds(crate::traits::SpecialTokens, bool);

    impl Encoder for ByteIds {
        fn encode(&self, _input: &str, _add: bool) -> anyhow::Result<crate::traits::Encoding> {
            Ok(crate::traits::Encoding::Plain(vec![]))
        }
        fn encode_batch(
            &self,
            inputs: &[&str],
            add: bool,
        ) -> anyhow::Result<Vec<crate::traits::Encoding>> {
            inputs.iter().map(|text| self.encode(text, add)).collect()
        }
    }

    impl Decoder for ByteIds {
        fn decode(&self, ids: &[u32], _skip: bool) -> anyhow::Result<String> {
            let bytes: Vec<u8> = ids.iter().map(|&id| id as u8).collect();
            if self.1 {
                return Ok(String::from_utf8_lossy(&bytes).into_owned());
            }
            Ok(String::from_utf8(bytes).unwrap_or_else(|_| "\u{FFFD}".repeat(ids.len())))
        }
    }

    impl crate::traits::Tokenizer for ByteIds {
        fn vocab_size(&self) -> usize {
            256
        }
        fn get_special_tokens(&self) -> &crate::traits::SpecialTokens {
            &self.0
        }
        fn token_to_id(&self, _token: &str) -> Option<u32> {
            None
        }
        fn id_to_token(&self, _id: u32) -> Option<String> {
            None
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(ByteIds(crate::traits::SpecialTokens::default(), false));
    assert!(tokenizer.incremental_decoder(false).is_none());
    assert_eq!(
        decode_stream_chunks(&tokenizer, &[0x68, 0xe6, 0x97], &[0xa5, 0x21], false),
        ["\u{65e5}", "!", ""]
    );
    assert_eq!(
        decode_stream_chunks(
            &tokenizer,
            &[0xe6, 0x97],
            &[0xa5, 0xe6, 0x97, 0xa5, 0x21],
            false
        ),
        ["\u{65e5}", "", "", "\u{65e5}", "!", ""]
    );
    assert_eq!(
        decode_stream_chunks(
            &tokenizer,
            &[0xef, 0xbf],
            &[0xbd, 0xe6, 0x97, 0xa5, 0x21],
            false
        ),
        ["", "", "", "\u{FFFD}\u{65e5}", "!", ""]
    );
    let lossy: Arc<dyn crate::TokenizerTrait> =
        Arc::new(ByteIds(crate::traits::SpecialTokens::default(), true));
    assert_eq!(
        decode_stream_chunks(&lossy, &[0xe6, 0xe6], &[0x97, 0xa5, 0x21], false),
        ["", "\u{65e5}", "!", ""]
    );
    assert_eq!(
        decode_stream_chunks(&lossy, &[0xe6], &[0x97, 0x77], false),
        ["", "w", ""]
    );
    // A stream that ends before it sent any text reads its own ids alone.
    assert_eq!(
        decode_stream_chunks(&lossy, &[0x68, 0xef, 0xbf], &[0xbd], false),
        ["", "\u{FFFD}"]
    );
    assert_eq!(
        decode_stream_chunks(&lossy, &[0xef], &[0xbf, 0xbd], false),
        ["", "", "\u{FFFD}\u{FFFD}"]
    );
}

/// A stream that ends before it sent any text behind a prompt that ends
/// inside a character reads its own ids alone at the end, as it did before
/// a stream read the prompt's open bytes: the byte that completes a literal
/// replacement character sends it there, and so does a byte that leaves the
/// character open.
#[test]
fn decode_stream_that_sent_no_text_reads_its_own_ids_alone_at_the_end() {
    use crate::byte_level::tests::{byte_level_tokenizer, byte_token};
    let hf = byte_level_tokenizer();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(hf.clone()));
    let id = |token: &str| hf.token_to_id(token).expect(token);
    let byte = |value: u8| id(&byte_token(value));
    for skip in [true, false] {
        assert_eq!(
            decode_stream_chunks(
                &tokenizer,
                &[id("hello"), byte(0xef), byte(0xbf)],
                &[byte(0xbd)],
                skip
            ),
            ["", "\u{FFFD}"]
        );
        assert_eq!(
            decode_stream_chunks(&tokenizer, &[byte(0xe6)], &[byte(0xa5)], skip),
            ["", "\u{FFFD}"]
        );
        let table = piece_table_tokenizer(false);
        assert_eq!(
            decode_stream_chunks(&table, &[8], &[9], skip),
            ["", "\u{FFFD}"]
        );
    }
}

/// Behind a prompt that ends inside a character, a stream keeps back the
/// replacement characters it makes until text follows that is none: bytes
/// that begin a new character behind the open byte read as that character
/// where the stream ends there, as its end reads its own ids alone, and as
/// the replacement characters of one broken run where a word follows. The
/// step that appends its text keeps them back the same way.
#[test]
fn decode_stream_keeps_back_replacement_characters_until_other_text_follows() {
    let table = piece_table_tokenizer(false);
    for skip in [true, false] {
        assert_eq!(
            decode_stream_chunks(&table, &[8], &[8, 10, 9], skip),
            ["", "", "", "\u{6957}"],
            "skip={skip}"
        );
        assert_eq!(
            decode_stream_chunks(&table, &[8], &[8, 10, 9, 4], skip),
            ["", "", "", "\u{FFFD}\u{FFFD}\u{FFFD} hello", ""],
            "skip={skip}"
        );
        let mut sequence = crate::Sequence::behind_context(table.clone(), vec![8], skip);
        let mut text = String::new();
        for id in [8, 10, 9] {
            assert!(!sequence.append_token_into(id, &mut text).unwrap());
        }
        assert_eq!(text, "", "skip={skip}");
        assert_eq!(sequence.finish().unwrap(), "\u{6957}", "skip={skip}");
    }
}

/// A literal replacement character the generated bytes complete is a
/// character of the stream, not a replacement character the prompt text
/// held for its open bytes: the stream sends it with the next text, behind
/// one open byte and behind two. Open bytes that stay lost send nothing
/// again. The chunks of the last row are those the stream made before.
#[test]
fn decode_stream_completes_a_literal_replacement_character_the_prompt_left_open() {
    for strip in [true, false] {
        let table = piece_table_tokenizer(strip);
        for skip in [true, false] {
            let rows: [(&[u32], &[u32], &[&str]); 8] = [
                (&[4, 11, 12], &[13, 5], &["", "\u{FFFD} world", ""]),
                (&[4, 11], &[12, 13, 5], &["", "", "\u{FFFD} world", ""]),
                (&[11, 12], &[13, 5], &["", "\u{FFFD} world", ""]),
                (&[4, 11, 12], &[5], &[" world", ""]),
                (&[4, 11], &[5], &[" world", ""]),
                (
                    &[4, 11],
                    &[12, 13, 8, 9, 10, 5],
                    &["", "", "", "", "\u{FFFD}\u{65e5}", " world", ""],
                ),
                (
                    &[11, 12],
                    &[13, 11, 12, 13, 5],
                    &["", "", "", "", "\u{FFFD}\u{FFFD} world", ""],
                ),
                (
                    &[11, 12],
                    &[13, 14, 5],
                    &["", "", "\u{FFFD}\u{FFFD} world", ""],
                ),
            ];
            for (prompt, steps, want) in rows {
                assert_eq!(
                    decode_stream_chunks(&table, prompt, steps, skip),
                    want,
                    "prompt {prompt:?} steps {steps:?} strip={strip} skip={skip}"
                );
            }
        }
    }
}

/// A token of the prompt that is a replacement character of its own, ahead
/// of its open bytes, is text sent: where the stream completes the open
/// character, or a replacement character of its own, that token is not sent
/// again.
#[test]
fn decode_stream_sends_no_replacement_character_of_the_prompt_again() {
    let tokenizer = byte_fallback_full_with(vec![], &[("\u{FFFD}", 259)]);
    for skip in [true, false] {
        let rows: [(&[u32], &[u32], &[&str]); 3] = [
            (&[259, 232, 153], &[167], &["\u{65e5}", ""]),
            (&[259, 241], &[193, 191, 1], &["", "", "\u{FFFD}x", ""]),
            (&[259, 241, 193], &[191, 1], &["", "\u{FFFD}x", ""]),
        ];
        for (prompt, steps, want) in rows {
            assert_eq!(
                decode_stream_chunks(&tokenizer, prompt, steps, skip),
                want,
                "prompt {prompt:?} steps {steps:?} skip={skip}"
            );
        }
    }
}

/// A space byte that a strip of the first space, or of the first two, takes
/// off renders nothing alone and is still a byte of the run it stands in:
/// where the prompt ends in that space and the first bytes of a character,
/// the stream completes the character and streams every one behind it as
/// the whole decode reads them, with no replacement character. An id the
/// vocabulary lacks among those bytes renders nothing in any run, and
/// leaves the character whole.
#[test]
fn decode_stream_completes_an_open_character_behind_a_space_byte_the_strip_takes_off() {
    // A space and the first two bytes of `日` (300 is no id of the
    // vocabulary); its last byte, three more `日` and `x`.
    let prompts: [&[u32]; 2] = [&[34, 232, 153], &[34, 232, 300, 153]];
    let mut steps = vec![167];
    for _ in 0..3 {
        steps.extend([232, 153, 167]);
    }
    steps.push(1);
    let want = format!("{}x", "\u{65e5}".repeat(4));
    for start in [1, 2] {
        let strip = serde_json::json!({"type": "Strip", "content": " ", "start": start, "stop": 0});
        let tokenizer = byte_fallback_full_tokenizer(vec![strip]);
        for (prompt, skip) in prompts.into_iter().flat_map(|p| [(p, true), (p, false)]) {
            let case = format!("strip {start} prompt {prompt:?} skip={skip}");
            let whole = tokenizer.decode(&[prompt, &steps].concat(), skip);
            assert_eq!(whole.unwrap(), want, "{case}");
            let chunks = decode_stream_chunks(&tokenizer, prompt, &steps, skip);
            assert_eq!(chunks.concat(), want, "{case}: {chunks:?}");
        }
    }
}

/// A special token renders nothing in a window where the stream skips it
/// and where a step of the decoder takes its text away: skipped, it leaves
/// the prompt bytes around it to complete their literal replacement
/// character with the stream's byte, text of the stream; not skipped, it
/// ends their run, and the stream's byte renders a replacement character
/// of its own.
#[test]
fn decode_stream_skips_a_special_token_a_decoder_step_also_takes_away() {
    let replace =
        vec![serde_json::json!({"type": "Replace", "pattern": {"String": "[EOS]"}, "content": ""})];
    let tokenizer = byte_fallback_full_tokenizer(replace);
    let rows: [&[u32]; 2] = [&[241, 258, 193], &[257, 241, 258, 193]];
    for (prompt, skip) in rows.into_iter().flat_map(|p| [(p, true), (p, false)]) {
        assert_eq!(
            decode_stream_chunks(&tokenizer, prompt, &[191, 1], skip).concat(),
            "\u{FFFD}x",
            "prompt {prompt:?} skip={skip}"
        );
    }
}

/// The strip of the first space takes a space once, at the start of the
/// text: a space byte behind a prompt that ends with one, the leading space
/// of a piece behind a space byte, and a space behind a prompt of byte
/// tokens alone stream as the whole decode reads them.
#[test]
fn decode_stream_keeps_a_space_the_strip_takes_off_only_at_the_start() {
    let strip = vec![serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0})];
    let tokenizer = byte_fallback_full_with(strip, &[(" so", 260)]);
    // 34 is the space byte, 99 the byte of `a`, 1 is `x`.
    let rows: [(&[u32], &[u32], &str); 5] = [
        (&[34], &[34], " "),
        (&[], &[260, 34, 260], "so  so"),
        (&[34], &[260, 34, 260], " so  so"),
        (&[99], &[34, 1], " x"),
        (&[99], &[260], " so"),
    ];
    for skip in [true, false] {
        for (prompt, steps, want) in rows {
            let chunks = decode_stream_chunks(&tokenizer, prompt, steps, skip);
            assert_eq!(
                chunks.concat(),
                want,
                "prompt {prompt:?} steps {steps:?} skip={skip}: {chunks:?}"
            );
        }
    }
}

/// A space byte the strip takes off at the start of the text sends no text:
/// where later bytes make its run invalid, the whole decode renders it as a
/// replacement character, and so does the stream, with no prompt, behind a
/// prompt of that byte (alone or before an id that renders nothing) and
/// behind a special token the stream skips. A lone
/// space piece the strip takes off stands in no run: the run behind it is
/// lost at its fourth byte, as without it.
#[test]
fn decode_stream_sends_the_replacement_of_a_stripped_space_byte_its_run_loses() {
    let strip = vec![serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0})];
    let tokenizer = byte_fallback_full_with(strip, &[(" ", 261)]);
    // 34 is the space byte, 167, 197, 191 and 153 the bytes A5, C3, BD and
    // 97, 258 is `[EOS]`, 261 a lone space, 1 is `x` and 5000 no token.
    let run: &[u32] = &[167, 197, 191, 153, 1];
    let behind = |head: &[u32]| [head, run].concat();
    let lost = |n: usize| "\u{FFFD}".repeat(n) + "x";
    let rows: [(&[u32], Vec<u32>, bool); 9] = [
        (&[], behind(&[34]), false),
        (&[], behind(&[34]), true),
        (&[34], run.to_vec(), false),
        (&[34], run.to_vec(), true),
        (&[34, 5000], run.to_vec(), false),
        (&[34, 5000], run.to_vec(), true),
        (&[34, 258], run.to_vec(), true),
        (&[], behind(&[258, 34]), true),
        (&[258], behind(&[34]), true),
    ];
    for (prompt, steps, skip) in &rows {
        let chunks = decode_stream_chunks(&tokenizer, prompt, steps, *skip);
        assert_eq!(
            chunks.concat(),
            lost(5),
            "prompt {prompt:?} steps {steps:?} skip={skip}: {chunks:?}"
        );
    }
    for skip in [true, false] {
        let chunks = decode_stream_chunks(&tokenizer, &[], &behind(&[261]), skip);
        assert_eq!(
            chunks[..5].concat(),
            "\u{FFFD}".repeat(4),
            "skip={skip}: {chunks:?}"
        );
        assert_eq!(chunks.concat(), lost(4), "skip={skip}: {chunks:?}");
    }
}

/// A space byte the strip took off at the start of the text stays owed while
/// its run is open, also behind bytes that rendered text: an invalid byte
/// that collapses the run streams the replacement character of that space
/// too, one for each byte of the run past the text already sent.
#[test]
fn decode_stream_sends_the_replacement_of_a_stripped_space_byte_behind_sent_text() {
    let strip = vec![serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0})];
    let tokenizer = byte_fallback_full_with(strip, &[(" so", 260)]);
    // 34 is the space byte, 67 and 171 the bytes 41 (`A`) and A9, 260 is ` so`.
    let ids: &[u32] = &[34, 34, 67, 171, 260];
    let whole = "\u{FFFD}".repeat(4) + " so";
    assert_eq!(tokenizer.decode(ids, false).unwrap(), whole);
    // The second space and `A` were sent ahead of the invalid byte: each
    // stands for one of the four replacement characters.
    let sent = " A\u{FFFD}\u{FFFD} so";
    for skip in [true, false] {
        let chunks = decode_stream_chunks(&tokenizer, &[], ids, skip);
        assert_eq!(chunks.concat(), sent, "skip={skip}: {chunks:?}");
    }
    let (sequence, stream) = both_ways(&tokenizer, ids);
    assert_eq!((sequence.as_str(), stream.as_str()), (sent, sent));
}

/// The text of a sequence and of a stream over `ids` with no prompt: the two
/// ways must read the same.
fn both_ways(tokenizer: &Arc<dyn crate::TokenizerTrait>, ids: &[u32]) -> (String, String) {
    let (deltas, finish) = sequence_deltas(tokenizer, ids, false);
    let chunks = decode_stream_chunks(tokenizer, &[], ids, false);
    (deltas.concat() + &finish, chunks.concat())
}

/// A space byte the stream sent stays sent where the strip would take it off
/// at the start of a window: a run behind it that turns invalid streams one
/// replacement character for each byte past the sent one, as behind any
/// sent text, and the space is not sent again.
#[test]
fn a_sent_space_byte_the_strip_takes_off_at_a_window_start_stays_sent() {
    let strip = vec![serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0})];
    let tokenizer = byte_fallback_full_with(strip, &[]);
    // 1 is `x`, 34 the space byte, 167, 197, 191 and 153 the bytes A5, C3,
    // BD and 97.
    let want = "x \u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}x".to_string();
    let ids = [1, 34, 167, 197, 191, 153, 1];
    assert_eq!(both_ways(&tokenizer, &ids), (want.clone(), want));
}

/// The stream sends at each step the next characters of the whole decode and
/// takes no text back: two space bytes it sent stay spaces where a later
/// invalid byte makes their run three replacement characters in the whole
/// decode, and the run streams one, for the byte past them.
#[test]
fn spaces_sent_ahead_of_an_invalid_byte_stay_sent() {
    let strip = vec![serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0})];
    let tokenizer = byte_fallback_full_with(strip, &[]);
    // 1 is `x`, 34 the space byte and 191 the byte BD.
    let want = "x  \u{FFFD}x".to_string();
    assert_eq!(
        both_ways(&tokenizer, &[1, 34, 34, 191, 1]),
        (want.clone(), want)
    );
}

/// Every space byte a sequence reads between two texts reaches its text: the
/// strip of a leading space takes the first space of the whole text alone,
/// none at the start of a window.
#[test]
fn sequence_sends_every_space_a_window_start_strip_would_drop() {
    let strip = vec![serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0})];
    let tokenizer = byte_fallback_full_with(strip, &[(" so", 260)]);
    // 1 is `x`, 34 the space byte and 260 the piece ` so`.
    let (deltas, finish) = sequence_deltas(&tokenizer, &[1, 34, 34, 34, 260], false);
    assert_eq!(
        deltas.concat() + &finish,
        "x    so",
        "{deltas:?} {finish:?}"
    );
}

/// A run of space bytes the strip would take off at each window start costs
/// each step a bounded window on both ways, with and without a special token
/// between the bytes: the ids the renders read grow with the run, not with
/// its square, and every space reaches the text.
#[test]
fn a_run_of_space_bytes_renders_a_bounded_window_each_step() {
    use crate::huggingface::rendered_ids;
    let strip = vec![serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0})];
    let tokenizer = byte_fallback_full_with(strip, &[]);
    // 1 is `x`, 34 the space byte and 258 is `[EOS]`.
    for run in [500, 1_000] {
        for special in [false, true] {
            let mut ids = vec![1];
            for _ in 0..run {
                ids.extend_from_slice(if special { &[34, 258][..] } else { &[34][..] });
            }
            for skip in [true, false] {
                let whole = tokenizer.decode(&ids, skip).unwrap();
                let before = rendered_ids();
                let (deltas, finish) = sequence_deltas(&tokenizer, &ids, skip);
                let sequence = rendered_ids() - before;
                let before = rendered_ids();
                let chunks = decode_stream_chunks(&tokenizer, &[], &ids, skip);
                let stream = rendered_ids() - before;
                let case = format!("run={run} special={special} skip={skip}");
                assert_eq!(deltas.concat() + &finish, whole, "{case}");
                assert_eq!(chunks.concat(), whole, "{case}");
                for (way, rendered) in [("sequence", sequence), ("stream", stream)] {
                    assert!(
                        rendered <= 8 * ids.len() as u64,
                        "{case}: the {way} renders read {rendered} ids for {} tokens",
                        ids.len()
                    );
                }
            }
        }
    }
}

/// A space byte a strip takes off is no head of a literal: behind a prompt
/// whose bytes lost their run, the replacement characters of the prompt
/// stay text already sent, as in the whole decode.
#[test]
fn decode_stream_takes_no_stripped_space_byte_for_the_head_of_a_literal() {
    let strip = vec![serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0})];
    let tokenizer = byte_fallback_full_with(strip, &[("\u{FFFD}", 259)]);
    let rows: [(&[u32], &[u32], &str); 5] = [
        (&[232, 34, 241, 193], &[191, 1], "\u{FFFD}x"),
        (&[232, 34, 241, 193], &[191, 191, 1], "\u{FFFD}\u{FFFD}x"),
        (&[153, 34, 241, 193], &[191, 1], "\u{FFFD}x"),
        (&[259, 232, 34, 241, 193], &[191, 1], "\u{FFFD}x"),
        (&[258, 232, 34, 241, 193], &[191, 1], "\u{FFFD}x"),
    ];
    for skip in [true, false] {
        for (prompt, steps, want) in rows {
            let chunks = decode_stream_chunks(&tokenizer, prompt, steps, skip);
            assert_eq!(
                chunks.concat(),
                want,
                "prompt {prompt:?} steps {steps:?} skip={skip}: {chunks:?}"
            );
        }
    }
}

/// A configuration that names an ordinary token as a special token makes
/// the stream drop nothing the decode keeps: whether the decode skips an
/// id is asked of the tokenizer by the id.
#[test]
fn decode_stream_keeps_an_ordinary_token_a_configuration_names_special() {
    let dir = tempfile::tempdir().unwrap();
    let strip = serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
    let definition = byte_fallback_full_definition(vec![strip], &[]);
    std::fs::write(dir.path().join("tokenizer.json"), definition.to_string()).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"pad_token": "<0x20>"}"#,
    )
    .unwrap();
    let path = dir.path().join("tokenizer.json");
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap());
    assert_eq!(
        tokenizer.get_special_tokens().pad_token.as_deref(),
        Some("<0x20>")
    );
    let mut steps = vec![167];
    for _ in 0..3 {
        steps.extend([232, 153, 167]);
    }
    steps.push(1);
    let want = format!("{}x", "\u{65e5}".repeat(4));
    for skip in [true, false] {
        let chunks = decode_stream_chunks(&tokenizer, &[34, 232, 153], &steps, skip);
        assert_eq!(chunks.concat(), want, "skip={skip}: {chunks:?}");
    }
}

/// Every tokenizer of the crate, and the cache around it, says by the id
/// what the decode with the skip leaves out: an id between two others is
/// left out where the decode of the three reads as the decode of the two.
#[test]
fn every_tokenizer_says_which_ids_the_skip_leaves_out() {
    let replace =
        vec![serde_json::json!({"type": "Replace", "pattern": {"String": "[EOS]"}, "content": ""})];
    let tiktoken = tempfile::tempdir().unwrap();
    std::fs::write(tiktoken.path().join("tiktoken.model"), "YQ== 0\nYg== 1\n").unwrap();
    std::fs::write(
        tiktoken.path().join("tokenizer_config.json"),
        r#"{"added_tokens_decoder": {
            "2": {"content": "<|end|>", "special": true},
            "3": {"content": "<|sep|>", "special": false}
        }}"#,
    )
    .unwrap();

    let full = byte_fallback_full_tokenizer(Vec::new());
    assert_skips_as_decode("full-byte", full, &[232], &[153, 167]);
    let replaced = byte_fallback_full_tokenizer(replace);
    assert_skips_as_decode("full-byte, [EOS] replaced", replaced, &[232], &[153, 167]);
    let tiktoken = crate::tiktoken::TiktokenTokenizer::from_dir(tiktoken.path()).unwrap();
    assert_skips_as_decode("tiktoken", Arc::new(tiktoken), &[0], &[1]);
    assert_skips_as_decode("mock", Arc::new(mock::MockTokenizer::new()), &[1], &[2]);
}

/// Asserts, of every id below 1001 that `tokenizer` knows, bare and behind
/// the cache, that it is left out between `before` and `after` exactly where
/// the tokenizer says the skip leaves it out.
fn assert_skips_as_decode(
    name: &str,
    tokenizer: Arc<dyn crate::TokenizerTrait>,
    before: &[u32],
    after: &[u32],
) {
    let cached: Arc<dyn crate::TokenizerTrait> = Arc::new(crate::cache::CachedTokenizer::new(
        tokenizer.clone(),
        crate::cache::CacheConfig::default(),
    ));
    for (form, under) in [
        (name.to_string(), tokenizer),
        (format!("{name}, cached"), cached),
    ] {
        let around = |ids: &[u32]| under.decode(&[before, ids, after].concat(), true).unwrap();
        for id in (0..=1000).filter(|&id| under.id_to_token(id).is_some()) {
            let left_out = around(&[id]) == around(&[]);
            assert_eq!(under.skips_special_token(id), left_out, "{form}: id {id}");
        }
    }
}

/// Replacement characters a stream makes behind a literal one its bytes
/// completed are text of the stream: a prompt that ends inside that literal
/// takes none of them off, whether tokens or bytes spell them. Where a byte
/// behind the literal breaks its run, the bytes of the prompt stay lost and
/// their characters come off as text sent (the last row).
#[test]
fn decode_stream_keeps_replacement_characters_made_behind_a_completed_literal() {
    let tokenizer = byte_fallback_full_with(vec![], &[("\u{FFFD}", 259)]);
    for skip in [true, false] {
        let rows: [(&[u32], &[u32], &[&str]); 4] = [
            (
                &[241, 193],
                &[191, 259, 259, 1],
                &["", "", "", "\u{FFFD}\u{FFFD}\u{FFFD}x", ""],
            ),
            (
                &[241],
                &[193, 191, 259, 259, 259, 1],
                &["", "", "", "", "", "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}x", ""],
            ),
            (
                &[241, 193],
                &[191, 241, 193, 191, 259, 1],
                &["", "", "", "", "", "\u{FFFD}\u{FFFD}\u{FFFD}x", ""],
            ),
            (
                &[241, 193],
                &[191, 130, 259, 1],
                &["", "", "", "\u{FFFD}\u{FFFD}\u{FFFD}x", ""],
            ),
        ];
        for (prompt, steps, want) in rows {
            assert_eq!(
                decode_stream_chunks(&tokenizer, prompt, steps, skip),
                want,
                "prompt {prompt:?} steps {steps:?} skip={skip}"
            );
        }
    }
}

/// A run of ids that add no text costs each its push where no text was
/// emitted yet and the window holds an open character: behind a prompt that
/// ends inside a character, behind a first byte, and for tokens that end in
/// a replacement character from the first id on.
#[test]
fn decode_stream_steps_a_run_behind_an_open_character_without_reading_the_run_again() {
    use crate::huggingface::rendered_ids;
    let table = piece_table_tokenizer(false);
    let rows: [(&[u32], &[u32], &[u32]); 4] = [
        (&[8, 9], &[], &[1]),
        (&[], &[8], &[1]),
        (&[], &[], &[16]),
        (&[8, 9], &[], &[16, 1]),
    ];
    for (prompt, ahead, run) in rows {
        let mut stream = crate::DecodeStream::new(table.clone(), prompt, true);
        for &id in ahead {
            stream.step(id).expect("step");
        }
        let before = rendered_ids();
        for at in 0..2000 {
            stream.step(run[at % run.len()]).expect("step");
        }
        let rendered = rendered_ids() - before;
        assert!(
            rendered <= 16,
            "prompt {prompt:?} run {run:?}: {rendered} ids rendered"
        );
    }
}

/// The ids a stream lays pending behind its prompt were read by no step: the
/// first held steps behind them read them whole, so a run that is lost in
/// the prompt ends there and no step behind it reads a growing window. The
/// prompts begin inside a character (five and four ids pending) or hold a
/// literal replacement character behind the end of one; a special token the
/// stream skips stands ahead of the run in one row.
#[test]
fn decode_stream_reads_the_pending_ids_of_its_prompt_whole_before_their_last_ids_answer() {
    use crate::huggingface::rendered_ids;
    let table = piece_table_tokenizer(false);
    let rows: [(&[u32], &[u32]); 4] = [
        (&[8, 9, 10, 8, 9, 10], &[]),
        (&[8, 9, 10, 8, 9, 10], &[1]),
        (&[9, 10, 8, 9], &[]),
        (&[12, 13, 11, 12, 13], &[]),
    ];
    for (prompt, ahead) in rows {
        let read = [500, 1000, 2000].map(|steps| {
            let mut stream = crate::DecodeStream::new(table.clone(), prompt, true);
            for &id in ahead {
                stream.step(id).expect("step");
            }
            let before = rendered_ids();
            for _ in 0..steps {
                stream.step(15).expect("step");
            }
            rendered_ids() - before
        });
        assert!(
            read.iter().all(|&ids| ids <= 32),
            "prompt {prompt:?} ahead {ahead:?}: {read:?} ids rendered over 500, 1000 and 2000 steps"
        );
    }
}

/// A held run reads a bounded count of pending ids a step where special
/// tokens the stream skips stand among its byte tokens, and where a piece
/// that ends in a replacement character stands among them: the window
/// leaves such a token out behind pending ids, and a pending piece the
/// window reads answers for the run at once. The ids the window renders and
/// the pending ids the whole reads are handed stay as few at every length
/// of the run.
#[test]
fn decode_stream_reads_a_bounded_count_of_pending_ids_in_a_held_run_with_other_tokens() {
    use crate::huggingface::{rendered_ids, whole_read_ids};
    let table = piece_table_tokenizer(false);
    let rows: [(&[u32], &[u32], &[u32]); 4] = [
        (
            &[],
            &[],
            &[11, 12, 13, 11, 1, 12, 13, 11, 12, 1, 13, 11, 12, 13, 1],
        ),
        (&[4], &[], &[11, 1, 1, 12, 1, 1, 13, 1, 1]),
        (&[4], &[], &[11, 12, 13, 1, 1, 1, 1, 1]),
        (&[4], &[11, 12, 13], &[16, 11, 12, 13]),
    ];
    for (own, lead, run) in rows {
        let read = [500usize, 1000, 2000].map(|steps| {
            let mut stream = crate::DecodeStream::new(table.clone(), &[], true);
            for &id in own {
                stream.step(id).expect("step");
            }
            let before = (rendered_ids(), whole_read_ids());
            let half = if lead.is_empty() { 0 } else { steps / 2 };
            for at in 0..half {
                stream.step(lead[at % lead.len()]).expect("step");
            }
            for at in 0..steps - half {
                stream.step(run[at % run.len()]).expect("step");
            }
            (rendered_ids() - before.0, whole_read_ids() - before.1)
        });
        assert!(
            read.iter()
                .all(|&(rendered, whole)| rendered <= 32 && whole <= 32),
            "own {own:?} lead {lead:?} run {run:?}: {read:?} ids rendered and ids read whole over 500, 1000 and 2000 steps"
        );
    }
}

/// Behind a seed no step read, a special token the stream skips stays in
/// the window as the first step, and the steps behind it read a bounded
/// count of pending ids at every length of the run.
#[test]
fn sequence_keeps_a_skipped_token_behind_a_seed_and_reads_a_bounded_count_of_pending_ids() {
    use crate::huggingface::{rendered_ids, whole_read_ids};
    let table = piece_table_tokenizer(false);
    let read = [500usize, 1000, 2000].map(|steps| {
        let mut sequence = crate::Sequence::with_tokens_and_options(
            table.clone(),
            vec![12, 15, 15, 15, 15, 15],
            true,
        );
        sequence.append_token(1).expect("append");
        assert_eq!(sequence.token_ids().last(), Some(&1));
        let before = (rendered_ids(), whole_read_ids());
        for _ in 0..steps {
            sequence.append_token(15).expect("append");
        }
        (rendered_ids() - before.0, whole_read_ids() - before.1)
    });
    assert!(
        read.iter()
            .all(|&(rendered, whole)| rendered <= 32 && whole <= 32),
        "{read:?} ids rendered and ids read whole over 500, 1000 and 2000 steps"
    );
}

/// Behind held ids the window takes no special token the stream skips:
/// [`crate::Sequence::token_ids`] reads the held ids alone, and the text is
/// the text without the token.
#[test]
fn sequence_window_leaves_out_a_skipped_token_behind_held_ids() {
    let table = piece_table_tokenizer(false);
    let mut sequence = crate::Sequence::with_tokens_and_options(table, vec![], true);
    assert_eq!(sequence.append_token(8).expect("append"), "");
    assert_eq!(sequence.append_token(1).expect("append"), "");
    assert_eq!(sequence.token_ids(), [8]);
    assert_eq!(sequence.append_token(9).expect("append"), "");
    assert_eq!(sequence.append_token(10).expect("append"), "\u{65e5}");
}

/// A special token the stream skips renders nothing and is the head of no
/// literal replacement character: behind a lost byte and such a token, the
/// prompt bytes that begin a literal stay lost with the byte behind them,
/// and their characters come off as text sent, as without the token. Behind
/// a literal piece and such a token the bytes complete their literal, which
/// is text of the stream (the last row): the same text, one character each.
#[test]
fn decode_stream_takes_no_skipped_token_for_the_head_of_a_completed_literal() {
    let tokenizer = byte_fallback_full_with(vec![], &[("\u{FFFD}", 259)]);
    let rows: [&[u32]; 5] = [
        &[257, 241, 193],
        &[257, 258, 241, 193],
        &[257, 258, 258, 241, 193],
        &[257, 241, 258, 193],
        &[259, 258, 241, 193],
    ];
    for prompt in rows {
        assert_eq!(
            decode_stream_chunks(&tokenizer, prompt, &[191, 1], true).concat(),
            "\u{FFFD}x",
            "prompt {prompt:?}"
        );
    }
}

/// An id that renders nothing behind the open bytes of the prompt (a special
/// token the stream skips) leaves them pending all the same: the id that
/// completes the character sends it, and the characters behind it stream
/// whole.
#[test]
fn decode_stream_keeps_the_open_character_pending_behind_an_id_that_renders_nothing() {
    for strip in [true, false] {
        let table = piece_table_tokenizer(strip);
        assert_eq!(
            decode_stream_chunks(&table, &[8, 9, 1], &[10, 8, 9, 10, 8, 9, 10, 5], true),
            ["\u{65e5}", "", "", "\u{65e5}", "", "", "\u{65e5}", " world", ""],
            "strip={strip}"
        );
    }
}

/// The byte-level fixture as a tokenizer that decodes with a decoder of its
/// own, and the id of a token of it.
fn own_decoder_tokenizer() -> (Arc<dyn crate::TokenizerTrait>, impl Fn(&str) -> u32) {
    use crate::byte_level::tests::byte_level_tokenizer;
    let fixture = byte_level_tokenizer();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(fixture.clone()));
    assert!(tokenizer.incremental_decoder(false).is_some());
    (tokenizer, move |token: &str| {
        fixture.token_to_id(token).unwrap()
    })
}

/// A tokenizer's own decoder keeps back what the last prompt ids leave
/// unfinished: the bytes of an open character, a byte no character holds, a
/// literal replacement character. The decode of the prompt rendered them,
/// so the stream sends nothing of them: not ahead of the first token, not
/// behind bytes that fail to complete the character, not at a flush behind
/// a token it skips.
#[test]
fn decode_stream_sends_nothing_of_what_its_own_decoder_keeps_of_the_prompt() {
    use crate::byte_level::tests::{byte_token, SPECIAL};
    let (tokenizer, id) = own_decoder_tokenizer();
    let byte = |value: u8| id(&byte_token(value));
    let (hello, world, special) = (id("hello"), id("\u{120}world"), id(SPECIAL));
    // Two bytes of a three-byte character and of a four-byte one, a byte no
    // character holds, a literal replacement character.
    let open = [hello, byte(0xe6), byte(0x97)];
    let open_four = [hello, byte(0xf0), byte(0x9f)];
    let lost = [hello, byte(0xa5)];
    let literal = [hello, id("\u{ef}\u{bf}\u{bd}")];
    // A byte no character holds ahead of the bytes of an open character.
    let lost_open = [hello, byte(0xa5), byte(0xe6), byte(0x97)];
    for skip in [true, false] {
        for prompt in [&open[..], &lost[..], &literal[..]] {
            assert_eq!(
                decode_stream_chunks(&tokenizer, prompt, &[world], skip),
                [" world", ""],
                "prompt {prompt:?} skip={skip}"
            );
        }
        // Bytes that do not complete the open character.
        assert_eq!(
            decode_stream_chunks(&tokenizer, &open, &[byte(0xff), world], skip),
            ["", "\u{FFFD} world", ""],
            "skip={skip}"
        );
        assert_eq!(
            decode_stream_chunks(&tokenizer, &open_four, &[byte(0x99), world], skip),
            ["", " world", ""],
            "skip={skip}"
        );
    }
    for prompt in [&open[..], &lost[..], &literal[..], &lost_open[..]] {
        assert_eq!(
            decode_stream_chunks(&tokenizer, prompt, &[special], true),
            ["", ""],
            "prompt {prompt:?}"
        );
    }
}

/// A first token that completes the character the prompt ends in sends that
/// character behind a tokenizer's own decoder as well: once it was dropped.
/// A byte no character holds ahead of it in the prompt is not sent again.
#[test]
fn decode_stream_completes_the_open_character_of_the_prompt_behind_its_own_decoder() {
    use crate::byte_level::tests::byte_token;
    let (tokenizer, id) = own_decoder_tokenizer();
    let byte = |value: u8| id(&byte_token(value));
    let open = [id("hello"), byte(0xe6), byte(0x97)];
    let lost_open = [id("hello"), byte(0xa5), byte(0xe6), byte(0x97)];
    for skip in [true, false] {
        for prompt in [&open[..], &lost_open[..]] {
            assert_eq!(
                decode_stream_chunks(&tokenizer, prompt, &[byte(0xa5), id("\u{120}world")], skip),
                ["\u{65e5}", " world", ""],
                "prompt {prompt:?} skip={skip}"
            );
        }
        // A character that shares its first byte with the replacement
        // character: the sent text leaves by characters, not by bytes.
        assert_eq!(
            decode_stream_chunks(
                &tokenizer,
                &[id("hello"), byte(0xef), byte(0xbc)],
                &[byte(0x81), id("\u{120}world")],
                skip
            ),
            ["\u{ff01}", " world", ""],
            "skip={skip}"
        );
    }
}

/// Where the decoder strips the first space of a text, the end of a stream
/// that sent text sends the piece it held with its leading space: `▁hello`,
/// then `▁x�` held to the end.
#[test]
fn decode_stream_end_keeps_the_leading_space_of_a_held_piece() {
    let table = piece_table_tokenizer(true);
    for skip in [true, false] {
        assert_eq!(
            decode_stream_chunks(&table, &[], &[4, 16], skip),
            ["hello", "", " x\u{FFFD}"],
            "skip={skip}"
        );
    }
}

/// Bytes that complete no character read as one replacement character a
/// byte behind the text the stream sent: `A`, a lead byte and a space read
/// `A`, then `�` and the space. A run of such bytes streams while it runs:
/// its fourth byte sends the first four, every later byte its own.
#[test]
fn decode_stream_sends_a_byte_that_completes_no_character_as_one_replacement_character() {
    let table = piece_table_tokenizer(false);
    for skip in [true, false] {
        assert_eq!(
            decode_stream_chunks(&table, &[], &[15, 8, 3], skip),
            ["A", "", "\u{FFFD} ", ""],
            "skip={skip}"
        );
        assert_eq!(
            decode_stream_chunks(&table, &[], &[15, 8, 8, 8, 8, 8, 3], skip),
            [
                "A",
                "",
                "",
                "",
                "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}",
                "\u{FFFD}",
                " ",
                ""
            ],
            "skip={skip}"
        );
    }
}
