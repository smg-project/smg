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
    Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(
        byte_fallback_full_native(extra_decoders, extra_tokens, &[]),
    ))
}

/// The full-byte fixture as the `tokenizers` crate reads it, with
/// `extra_tokens` beside its own and the byte tokens of `special_bytes`
/// among its added tokens, special.
fn byte_fallback_full_native(
    extra_decoders: Vec<serde_json::Value>,
    extra_tokens: &[(&str, u32)],
    special_bytes: &[u8],
) -> tokenizers::Tokenizer {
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
    let special = |id: u32, content: String| {
        serde_json::json!({
            "id": id, "content": content, "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false
        })
    };
    let mut added = vec![special(258, "[EOS]".into())];
    for &byte in special_bytes {
        added.push(special(u32::from(byte) + 2, format!("<0x{byte:02X}>")));
    }
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": added,
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
        "decoder": {"type": "Sequence", "decoders": decoders}
    });
    tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap()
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

/// The vocabulary of [`word_pieces`] with one more token, unused, on id
/// 70,000: the token-text table is built for it, as on main.
fn word_pieces_with_an_id_at_70_000() -> Arc<dyn crate::TokenizerTrait> {
    let (native, wrapped) = special_run_vocabulary(
        serde_json::json!({
            "[UNK]": 0, "hello": 1, "##ing": 2, "world": 3, "[SEP]": 4, "[PAD]": 5,
            "\u{FFFD}": 6, "##": 7, "far": 70_000
        }),
        serde_json::json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
        &[(4, "[SEP]"), (5, "[PAD]")],
    );
    assert!(crate::token_text::TokenTextTable::build(&native).is_some());
    wrapped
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
    // 4,096 tokens whose own text is U+FFFD behind one token of text (in a
    // byte fallback vocabulary also where one byte token is special): the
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
            "wordpiece, an id at 70,000",
            word_pieces_with_an_id_at_70_000(),
            1,
            6,
        ),
        (
            "byte fallback",
            byte_fallback_full_with(vec![], &[("\u{FFFD}", 259)]),
            1,
            259,
        ),
        (
            "byte fallback, a byte token special",
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(
                byte_fallback_full_native(vec![], &[("\u{FFFD}", 259)], &[0x81]),
            )) as Arc<dyn crate::TokenizerTrait>,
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

/// A sentencepiece-style file whose chain (`Replace`, `ByteFallback`, `Fuse`,
/// `Strip`) builds the piece table, and whose added vocabulary marks byte
/// tokens special: `<0x41>` on the model's own id (3) and `<0x7A>` past the
/// model's ids (9), beside an ordinary special token `[EOS]` (10). The model:
/// `▁a` (1), `b` (2), the bytes of `é` (`<0xC3>` 4, `<0xA9>` 5) and of `日`
/// (`<0xE6>` 6, `<0x97>` 7, `<0xA5>` 8).
fn byte_fallback_marking_bytes_special() -> tokenizers::Tokenizer {
    let special = |id: u32, content: &str| {
        serde_json::json!({
            "id": id, "content": content, "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false
        })
    };
    let definition = serde_json::json!({
        "version": "1.0",
        "added_tokens": [special(3, "<0x41>"), special(9, "<0x7A>"), special(10, "[EOS]")],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "\u{2581}a": 1, "b": 2, "<0x41>": 3, "<0xC3>": 4, "<0xA9>": 5,
            "<0xE6>": 6, "<0x97>": 7, "<0xA5>": 8
        }},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]}
    });
    tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap()
}

/// A byte token the added vocabulary marks special, on a model piece's id
/// and past the model's ids, decodes as the `tokenizers` decode reads it:
/// alone, between two pieces of text, and inside a
/// run of byte tokens that spell one character (where the decode drops a
/// skipped special token before it fuses the bytes, so the bytes on its two
/// sides meet), with special tokens kept and skipped. So does an ordinary
/// special token inside such a run. The whole decode, the incremental
/// decoder and `DecodeStream` are each held to it, through the piece table.
#[test]
fn a_byte_token_marked_special_decodes_as_the_library_reads_it() {
    use crate::{
        byte_fallback::PieceTable, stream::DecodeStream, SequenceDecoderOutput, StopSequenceConfig,
        StopSequenceDecoder,
    };
    let native = byte_fallback_marking_bytes_special();
    assert!(PieceTable::build(&native).is_some(), "the piece table");
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let (a, b, low_a, z, eos) = (1u32, 2, 3, 9, 10);
    let (c3, a9, e6, x97, a5) = (4u32, 5, 6, 7, 8);
    let cases: [&[u32]; 12] = [
        &[low_a],
        &[z],
        &[a, low_a, b],
        &[a, z, b],
        &[a, c3, low_a, a9, b],
        &[a, e6, z, x97, a5, b],
        &[a, e6, x97, low_a, a5],
        &[a, c3, eos, a9, b],
        &[a, e6, x97, eos, a5],
        &[low_a, z, low_a],
        &[c3, low_a, a9],
        &[e6, eos, x97, a5],
    ];
    let mut differing = Vec::new();
    for skip in [false, true] {
        for ids in cases {
            let expected = native.decode(ids, skip).unwrap();
            let whole = tokenizer.decode(ids, skip).unwrap();
            let mut decoder =
                StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), skip);
            let mut incremental = String::new();
            for &id in ids {
                if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
                    incremental.push_str(&delta);
                }
            }
            if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
                incremental.push_str(&delta);
            }
            let mut stream = DecodeStream::new(tokenizer.clone(), &[], skip);
            let mut streamed = String::new();
            for &id in ids {
                streamed.extend(stream.step(id).unwrap());
            }
            streamed.extend(stream.flush().unwrap());
            for (path, text) in [
                ("decode", &whole),
                ("incremental", &incremental),
                ("DecodeStream", &streamed),
            ] {
                if *text != expected {
                    differing.push(format!(
                        "skip={skip} ids={ids:?} {path}: {text:?}, tokenizers {expected:?}"
                    ));
                }
            }
        }
    }
    assert!(differing.is_empty(), "{differing:#?}");
}

/// Each step's text of the stop-sequence decoder and of `DecodeStream`, and
/// the text each gives in all, for `ids` streamed from the start.
fn steps_of_both_streams(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    ids: &[u32],
    skip: bool,
) -> [(Vec<String>, String); 2] {
    use crate::{
        stream::DecodeStream, SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    };
    let mut decoder =
        StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), skip);
    let mut stop = (Vec::new(), String::new());
    for &id in ids {
        let text = match decoder.process_token(id).unwrap() {
            SequenceDecoderOutput::Text(text) => text,
            _ => String::new(),
        };
        stop.1.push_str(&text);
        stop.0.push(text);
    }
    if let SequenceDecoderOutput::Text(text) = decoder.finish().unwrap() {
        stop.1.push_str(&text);
    }
    let mut stream = DecodeStream::new(tokenizer.clone(), &[], skip);
    let mut streamed = (Vec::new(), String::new());
    for &id in ids {
        let text = stream.step(id).unwrap().unwrap_or_default();
        streamed.1.push_str(&text);
        streamed.0.push(text);
    }
    streamed.1.extend(stream.flush().unwrap());
    [stop, streamed]
}

/// Ordinary bytes after skipped special ones: `x`, `<0xE6>` twice (the
/// file marks it special), `<0xA9>`. Skipped, the two `<0xE6>` render
/// nothing and the lone continuation byte is one U+FFFD: through the piece
/// table, each step of the stop-sequence decoder and of `DecodeStream` gives
/// what the `tokenizers` stream gives at that step, and each gives the
/// `tokenizers` decode in all. Kept, the three bytes are bytes: each step is
/// the `tokenizers` stream's, and the end is what both decoders give on the
/// same file with no byte token special (they leave the trailing `E6 A9` out
/// as a character cut short, where the decode reads the whole run as lost).
#[test]
fn ordinary_bytes_after_skipped_special_bytes_stream_as_the_library_reads_them() {
    use crate::byte_fallback::PieceTable;
    let native = byte_fallback_full_native(vec![], &[], &[0xE6]);
    assert!(PieceTable::build(&native).is_some(), "the piece table");
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let ids = [1u32, 0xE6 + 2, 0xE6 + 2, 0xA9 + 2];
    assert_eq!(native.decode(&ids, true).unwrap(), "x\u{FFFD}");
    let plain = byte_fallback_full_tokenizer(vec![]);
    for skip in [true, false] {
        let mut library = native.decode_stream(skip);
        let expected: Vec<String> = ids
            .iter()
            .map(|&id| library.step(id).unwrap().unwrap_or_default())
            .collect();
        let end = if skip {
            native.decode(&ids, skip).unwrap()
        } else {
            "x\u{FFFD}".to_string()
        };
        let references = steps_of_both_streams(&plain, &ids, skip);
        for ((path, (steps, all)), reference) in ["stop decoder", "DecodeStream"]
            .into_iter()
            .zip(steps_of_both_streams(&tokenizer, &ids, skip))
            .zip(references)
        {
            assert_eq!(steps, expected, "skip={skip} {path}: steps");
            assert_eq!(all, end, "skip={skip} {path}: in all");
            if !skip {
                assert_eq!(reference.1, end, "{path}: no byte token special");
            }
        }
    }
}

/// A file that marks a byte token special and has a special token whose
/// normalized spelling (`<up>`, under a lowercasing normalizer) the added
/// vocabulary does not call special: the `tokenizers` decode keeps it.
/// Streamed from the start with special tokens skipped, through the piece
/// table, both streaming decoders keep it too.
#[test]
fn a_normalized_special_token_beside_a_special_byte_streams_as_the_library_reads_it() {
    use crate::byte_fallback::PieceTable;
    let mut native = byte_fallback_full_native(vec![], &[], &[0x81]);
    native
        .with_normalizer(Some(tokenizers::normalizers::Lowercase))
        .unwrap();
    native
        .add_special_tokens([tokenizers::AddedToken::from("<UP>", true).normalized(true)])
        .unwrap();
    assert!(PieceTable::build(&native).is_some(), "the piece table");
    let up = native.token_to_id("<UP>").unwrap();
    assert_eq!(native.id_to_token(up).as_deref(), Some("<up>"));
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let cases = [
        vec![up, 1],
        vec![up],
        vec![0x81 + 2, up, 1],
        vec![1, up, 0x81 + 2, 1],
    ];
    for ids in &cases {
        let whole = native.decode(ids, true).unwrap();
        assert!(whole.contains("<up>"), "{ids:?}: {whole:?}");
        for (path, (_, all)) in ["stop decoder", "DecodeStream"]
            .into_iter()
            .zip(steps_of_both_streams(&tokenizer, ids, true))
        {
            assert_eq!(all, whole, "{ids:?} {path}");
        }
    }
}

/// Random id sequences of a file that marks byte tokens special (`<0xE6>`,
/// on a model id, and `<0x81>`) and has a normalized special `<0xBD>` that
/// decodes as the byte token `<0xbd>`: text, the bytes of `é`, `日` and
/// U+FFFD, stray and special bytes, a U+FFFD token, `[EOS]` and an id with
/// no token. Kept and
/// skipped, the whole decode gives the `tokenizers` decode. The stop-sequence
/// decoder and `DecodeStream` give, step by step, what they give on the same
/// file with no byte token special: for the same ids when special tokens are
/// kept (a kept special byte is a byte), and for the ids without the skipped
/// ones when they are skipped (a skipped special token is dropped before the
/// bytes on its two sides meet). The streams are held to those of that file,
/// not to the `tokenizers` decode: at a stream's end they leave out a
/// character cut short, and a run they sent while it was valid is not taken
/// back when a later byte makes it invalid, on any byte fallback file.
fn sweep_special_byte_sequences(sequences: usize) {
    use crate::byte_fallback::PieceTable;
    let mut native = byte_fallback_full_native(vec![], &[("\u{FFFD}", 259)], &[0xE6, 0x81]);
    with_normalized_special_byte(&mut native, 0xBD);
    assert!(PieceTable::build(&native).is_some(), "the piece table");
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let plain = byte_fallback_full_with(vec![], &[("\u{FFFD}", 259)]);
    let skipped = [0xE6 + 2, 0x81 + 2, 258];
    let drawn = [
        1u32,
        1,
        0xC3 + 2,
        0xA9 + 2,
        0xE6 + 2,
        0x97 + 2,
        0xA5 + 2,
        0x81 + 2,
        0x80 + 2,
        0xFF + 2,
        0xEF + 2,
        0xBF + 2,
        0xBD + 2,
        259,
        258,
        4_000,
    ];
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut differing = Vec::new();
    for round in 0..sequences {
        let len = 1 + round % 24;
        let ids: Vec<u32> = (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                drawn[(state >> 33) as usize % drawn.len()]
            })
            .collect();
        for skip in [false, true] {
            let expected = native.decode(&ids, skip).unwrap();
            let whole = tokenizer.decode(&ids, skip).unwrap();
            if whole != expected {
                differing.push(format!(
                    "skip={skip} ids={ids:?} decode: {whole:?}, tokenizers {expected:?}"
                ));
            }
            let streams = steps_of_both_streams(&tokenizer, &ids, skip);
            let references = if skip {
                let kept: Vec<u32> = ids
                    .iter()
                    .copied()
                    .filter(|id| !skipped.contains(id))
                    .collect();
                steps_of_both_streams(&plain, &kept, skip)
            } else {
                steps_of_both_streams(&plain, &ids, skip)
            };
            for ((path, stream), reference) in ["stop decoder", "DecodeStream"]
                .into_iter()
                .zip(streams)
                .zip(references)
            {
                // A skipped id gives an empty step where it stands.
                let reference = if skip {
                    let mut steps = reference.0.into_iter();
                    let expanded: Vec<String> = ids
                        .iter()
                        .map(|id| {
                            if skipped.contains(id) {
                                String::new()
                            } else {
                                steps.next().unwrap()
                            }
                        })
                        .collect();
                    (expanded, reference.1)
                } else {
                    reference
                };
                let same = stream == reference;
                if !same {
                    differing.push(format!(
                        "skip={skip} ids={ids:?} {path}: {stream:?}, without special bytes {reference:?}"
                    ));
                }
            }
        }
        if differing.len() > 20 {
            break;
        }
    }
    assert!(differing.is_empty(), "{differing:#?}");
}

#[test]
fn special_byte_sequences_decode_as_the_library_reads_them() {
    sweep_special_byte_sequences(10_000);
}

#[test]
#[ignore = "a long sweep: run with --ignored"]
fn special_byte_sequences_decode_as_the_library_reads_them_long() {
    sweep_special_byte_sequences(400_000);
}

/// A lowercasing normalizer, and the byte token of `byte` (`<0xBD>` for
/// `BD`) added as a normalized special token on the model's id: its decode
/// spelling, `<0xbd>`, is no special token's, so every decode reads it as
/// the byte. For a byte with a letter in its hex spelling.
fn with_normalized_special_byte(native: &mut tokenizers::Tokenizer, byte: u8) {
    native
        .with_normalizer(Some(tokenizers::normalizers::Lowercase))
        .unwrap();
    let content = format!("<0x{byte:02X}>");
    native
        .add_special_tokens([tokenizers::AddedToken::from(content.clone(), true).normalized(true)])
        .unwrap();
    let id = native.token_to_id(&content).unwrap();
    assert_eq!(id, u32::from(byte) + 2);
    assert_ne!(content, content.to_lowercase());
    assert_eq!(native.id_to_token(id), Some(content.to_lowercase()));
}

/// `x <0xEF> <0xBF> <0xBD>`, a literal U+FFFD in bytes, where `<0xBD>` is a
/// normalized special token whose decode spelling is the byte token
/// `<0xbd>`: the decode reads its byte, with special tokens kept and
/// skipped. The whole decode gives the `tokenizers` decode; each step and
/// the end of the stop-sequence decoder and of `DecodeStream` give what they
/// give on the same file with no byte token special. Held through the piece
/// table and through a chain the table declines.
#[test]
fn a_normalized_special_byte_token_is_a_byte_at_the_stream_end() {
    use crate::byte_fallback::PieceTable;
    let ids = [1u32, 0xEF + 2, 0xBF + 2, 0xBD + 2];
    // `Fuse` twice: a chain the piece table declines.
    for (chain, extra, has_table) in [
        ("piece table", vec![], true),
        ("no table", vec![serde_json::json!({"type": "Fuse"})], false),
    ] {
        let mut native = byte_fallback_full_native(extra.clone(), &[], &[]);
        with_normalized_special_byte(&mut native, 0xBD);
        assert_eq!(PieceTable::build(&native).is_some(), has_table, "{chain}");
        let tokenizer: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
        let plain: Arc<dyn crate::TokenizerTrait> = Arc::new(
            crate::HuggingFaceTokenizer::from_tokenizer(byte_fallback_full_native(extra, &[], &[])),
        );
        for skip in [false, true] {
            let whole = native.decode(&ids, skip).unwrap();
            assert_eq!(whole, "x\u{FFFD}", "{chain} skip={skip}");
            assert_eq!(
                tokenizer.decode(&ids, skip).unwrap(),
                whole,
                "{chain} skip={skip}"
            );
            let references = steps_of_both_streams(&plain, &ids, skip);
            for ((path, stream), reference) in ["stop decoder", "DecodeStream"]
                .into_iter()
                .zip(steps_of_both_streams(&tokenizer, &ids, skip))
                .zip(references)
            {
                assert_eq!(stream, reference, "{chain} skip={skip} {path}");
                assert_eq!(stream.1, whole, "{chain} skip={skip} {path}: in all");
            }
        }
    }
}

/// `x <0xC3>`, a character the stream's end cuts short, where `<0xC3>` is a
/// normalized special token whose decode spelling is the byte token
/// `<0xc3>`: the decode reads its byte, with special tokens kept and
/// skipped. The whole decode gives the `tokenizers` decode; each step and
/// the end of the stop-sequence decoder and of `DecodeStream` give what they
/// give on the same file with no byte token special, where the end leaves
/// the cut character out. Held through the piece table and through a chain
/// the table declines.
#[test]
fn a_normalized_special_lead_byte_is_cut_at_the_stream_end() {
    use crate::byte_fallback::PieceTable;
    let ids = [1u32, 0xC3 + 2];
    // `Fuse` twice: a chain the piece table declines.
    for (chain, extra, has_table) in [
        ("piece table", vec![], true),
        ("no table", vec![serde_json::json!({"type": "Fuse"})], false),
    ] {
        let mut native = byte_fallback_full_native(extra.clone(), &[], &[]);
        with_normalized_special_byte(&mut native, 0xC3);
        assert_eq!(PieceTable::build(&native).is_some(), has_table, "{chain}");
        let tokenizer: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
        let plain: Arc<dyn crate::TokenizerTrait> = Arc::new(
            crate::HuggingFaceTokenizer::from_tokenizer(byte_fallback_full_native(extra, &[], &[])),
        );
        for skip in [false, true] {
            assert_eq!(
                tokenizer.decode(&ids, skip).unwrap(),
                native.decode(&ids, skip).unwrap(),
                "{chain} skip={skip}"
            );
            let references = steps_of_both_streams(&plain, &ids, skip);
            for ((path, stream), reference) in ["stop decoder", "DecodeStream"]
                .into_iter()
                .zip(steps_of_both_streams(&tokenizer, &ids, skip))
                .zip(references)
            {
                assert_eq!(stream, reference, "{chain} skip={skip} {path}");
                assert_eq!(stream.1, "x", "{chain} skip={skip} {path}: in all");
            }
        }
    }
}

/// The normalizers of the file sweep: none, `Lowercase`, and a `Replace`
/// pair that spells `<0xC3>` as the text `ok\u{FFFD}` and `<0xC5>` as the
/// byte token `<0xc4>`.
fn sweep_normalizers() -> [(&'static str, Option<serde_json::Value>); 3] {
    let replace = |from: &str, to: &str| serde_json::json!({"type": "Replace", "pattern": {"String": from}, "content": to});
    [
        ("no normalizer", None),
        ("lowercase", Some(serde_json::json!({"type": "Lowercase"}))),
        (
            "replace",
            Some(serde_json::json!({"type": "Sequence", "normalizers": [
                replace("<0xC3>", "ok\u{FFFD}"), replace("<0xC5>", "<0xc4>")
            ]})),
        ),
    ]
}

/// The chains of the file sweep: one the piece table reads, one it declines.
fn sweep_chains() -> [(&'static str, Vec<serde_json::Value>, bool); 2] {
    let byte_fallback = serde_json::json!({"type": "ByteFallback"});
    let fuse = serde_json::json!({"type": "Fuse"});
    [
        (
            "piece table",
            vec![byte_fallback.clone(), fuse.clone()],
            true,
        ),
        ("no table", vec![byte_fallback, fuse.clone(), fuse], false),
    ]
}

/// `native` with the decoder chain `decoders`.
fn with_chain(native: &mut tokenizers::Tokenizer, decoders: Vec<serde_json::Value>) {
    let chain: tokenizers::DecoderWrapper =
        serde_json::from_value(serde_json::json!({"type": "Sequence", "decoders": decoders}))
            .unwrap();
    native.with_decoder(Some(chain));
}

/// The full-byte file (with a U+FFFD token, 259) under `normalizer` and the
/// decoder chain `chain`, whose added tokens are `[EOS]`, `<0xE6>` special
/// and not normalized, `<0x81>`, `<0xBD>`, `<0xC3>` and `<0xC5>` special and
/// normalized, `<0xA9>` normalized and not special, and `<UP>` special and
/// normalized (260).
fn sweep_file(
    normalizer: Option<serde_json::Value>,
    chain: Vec<serde_json::Value>,
) -> tokenizers::Tokenizer {
    use tokenizers::AddedToken;
    let mut native = byte_fallback_full_native(vec![], &[("\u{FFFD}", 259)], &[0xE6]);
    with_chain(&mut native, chain);
    if let Some(normalizer) = normalizer {
        let normalizer: tokenizers::NormalizerWrapper = serde_json::from_value(normalizer).unwrap();
        native.with_normalizer(Some(normalizer)).unwrap();
    }
    let normalized_special = |content: &str| AddedToken::from(content, true).normalized(true);
    native
        .add_special_tokens([
            normalized_special("<0x81>"),
            normalized_special("<0xBD>"),
            normalized_special("<0xC3>"),
            normalized_special("<0xC5>"),
            normalized_special("<UP>"),
        ])
        .unwrap();
    native
        .add_tokens([AddedToken::from("<0xA9>", false).normalized(true)])
        .unwrap();
    assert_eq!(native.token_to_id("<UP>"), Some(260));
    native
}

/// The file `native` decodes as: every id under its decode spelling, the
/// same decoder chain, and special exactly the ids whose decode spelling
/// the added vocabulary calls special. No normalizer, no normalized token.
fn plain_file_of(native: &tokenizers::Tokenizer) -> tokenizers::Tokenizer {
    let added = native.get_added_vocabulary();
    let mut vocab = serde_json::Map::new();
    let mut specials = Vec::new();
    for id in 0..native.get_vocab_size(true) as u32 {
        let Some(spelling) = native.id_to_token(id) else {
            continue;
        };
        if added.is_special_token(&spelling) {
            specials.push(serde_json::json!({
                "id": id, "content": spelling, "special": true, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false
            }));
        }
        let previous = vocab.insert(spelling.clone(), serde_json::json!(id));
        assert!(previous.is_none(), "{spelling:?} spells two ids");
    }
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": specials,
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
        "decoder": serde_json::to_value(native.get_decoder().unwrap()).unwrap()
    });
    let plain =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    for id in 0..native.get_vocab_size(true) as u32 {
        assert_eq!(plain.id_to_token(id), native.id_to_token(id), "id {id}");
    }
    plain
}

/// Whether the decode of `native` drops `id` under `skip_special_tokens`:
/// its decode spelling is special.
fn spelled_special(native: &tokenizers::Tokenizer, id: u32) -> bool {
    native
        .id_to_token(id)
        .is_some_and(|spelling| native.get_added_vocabulary().is_special_token(&spelling))
}

/// Random id sequences over six files: three normalizers (none, `Lowercase`,
/// a `Replace` that spells one byte token as text ending in U+FFFD and
/// another as a different byte token) on a chain the piece table reads and
/// on one it declines, each with byte tokens special or not, normalized or
/// not, and a special `<UP>` whose normalized spelling is not special. For
/// each file and the plain file it decodes as (`plain_file_of`), kept and
/// skipped: the whole decode gives the `tokenizers` decode, and each step
/// and the end of the stop-sequence decoder and of `DecodeStream` give what
/// they give on the plain file, with an empty step at each skipped id.
fn sweep_spelled_files(sequences_per_file: usize) {
    use crate::byte_fallback::PieceTable;
    let drawn = [
        1u32,
        1,
        0xC3 + 2,
        0xA9 + 2,
        0xC5 + 2,
        0xE6 + 2,
        0x97 + 2,
        0xA5 + 2,
        0x81 + 2,
        0xBD + 2,
        0xEF + 2,
        0xBF + 2,
        0x80 + 2,
        0xFF + 2,
        259,
        258,
        260,
        4_000,
    ];
    let mut differing = Vec::new();
    for (chain, extra, has_table) in sweep_chains() {
        for (normalization, normalizer) in sweep_normalizers() {
            let file = format!("{normalization}, {chain}");
            let native = sweep_file(normalizer, extra.clone());
            let plain_native = plain_file_of(&native);
            assert_eq!(PieceTable::build(&native).is_some(), has_table, "{file}");
            assert_eq!(
                PieceTable::build(&plain_native).is_some(),
                has_table,
                "{file}"
            );
            let tokenizer: Arc<dyn crate::TokenizerTrait> =
                Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
            let plain: Arc<dyn crate::TokenizerTrait> =
                Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(plain_native));
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            for round in 0..sequences_per_file {
                let len = 1 + round % 24;
                let ids: Vec<u32> = (0..len)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        drawn[(state >> 33) as usize % drawn.len()]
                    })
                    .collect();
                for skip in [false, true] {
                    let expected = native.decode(&ids, skip).unwrap();
                    let whole = tokenizer.decode(&ids, skip).unwrap();
                    if whole != expected {
                        differing.push(format!(
                            "{file} skip={skip} ids={ids:?} decode: {whole:?}, tokenizers {expected:?}"
                        ));
                    }
                    let references = steps_of_both_streams(&plain, &ids, skip);
                    for ((path, stream), reference) in ["stop decoder", "DecodeStream"]
                        .into_iter()
                        .zip(steps_of_both_streams(&tokenizer, &ids, skip))
                        .zip(references)
                    {
                        let quiet = !skip
                            || ids.iter().zip(&stream.0).all(|(&id, step)| {
                                !spelled_special(&native, id) || step.is_empty()
                            });
                        if stream != reference || !quiet {
                            differing.push(format!(
                                "{file} skip={skip} ids={ids:?} {path}: {stream:?}, plain file {reference:?}"
                            ));
                        }
                    }
                }
                if differing.len() > 20 {
                    break;
                }
            }
        }
    }
    assert!(differing.is_empty(), "{differing:#?}");
}

#[test]
fn files_decode_and_stream_as_the_files_their_spellings_make() {
    sweep_spelled_files(2_000);
}

#[test]
#[ignore = "a long sweep: run with --ignored"]
fn files_decode_and_stream_as_the_files_their_spellings_make_long() {
    sweep_spelled_files(60_000);
}

/// `x` and a normalized special `<0xC3>` that a `Replace` normalizer spells
/// as the text `ok\u{FFFD}`: no byte, no special token. Both streams end in
/// `xok\u{FFFD}`, kept and skipped, through the piece table and without it.
#[test]
fn a_byte_token_spelled_as_text_streams_as_its_text() {
    let ids = [1u32, 0xC3 + 2];
    for (chain, extra, _) in sweep_chains() {
        let native = sweep_file(sweep_normalizers()[2].1.clone(), extra);
        assert_eq!(native.id_to_token(0xC3 + 2).as_deref(), Some("ok\u{FFFD}"));
        let tokenizer: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
        for skip in [false, true] {
            assert_eq!(
                native.decode(&ids, skip).unwrap(),
                "xok\u{FFFD}",
                "{chain} skip={skip}"
            );
            for (path, (_, all)) in ["stop decoder", "DecodeStream"]
                .into_iter()
                .zip(steps_of_both_streams(&tokenizer, &ids, skip))
            {
                assert_eq!(all, "xok\u{FFFD}", "{chain} skip={skip} {path}");
            }
        }
    }
}

/// On a chain the piece table declines, with `Lowercase` and normalized
/// special byte tokens whose spellings (`<0xbd>`, `<0xa9>`) are ordinary
/// byte tokens, skipping special tokens: `x`, four `<0xFF>` and `<0xBD>`
/// stream five U+FFFD as the decode gives them, and `x <0xC3> <0xA9>`
/// streams `é` at the `<0xA9>` step. Each step is held to the plain file.
#[test]
fn normalized_special_bytes_stream_as_bytes_without_a_table() {
    use crate::byte_fallback::PieceTable;
    let native = sweep_file(
        sweep_normalizers()[1].1.clone(),
        sweep_chains()[1].1.clone(),
    );
    assert!(PieceTable::build(&native).is_none(), "no table");
    let mut native_a9 = native.clone();
    native_a9
        .add_special_tokens([tokenizers::AddedToken::from("<0xA9>", true).normalized(true)])
        .unwrap();
    let ff = 0xFF + 2;
    for (native, ids, end) in [
        (
            &native,
            vec![1u32, ff, ff, ff, ff, 0xBD + 2],
            "x\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}",
        ),
        (&native_a9, vec![1u32, 0xC3 + 2, 0xA9 + 2], "x\u{e9}"),
    ] {
        assert_eq!(native.decode(&ids, true).unwrap(), end, "{ids:?}");
        let tokenizer: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
        let plain: Arc<dyn crate::TokenizerTrait> = Arc::new(
            crate::HuggingFaceTokenizer::from_tokenizer(plain_file_of(native)),
        );
        for ((path, stream), reference) in ["stop decoder", "DecodeStream"]
            .into_iter()
            .zip(steps_of_both_streams(&tokenizer, &ids, true))
            .zip(steps_of_both_streams(&plain, &ids, true))
        {
            assert_eq!(stream, reference, "{ids:?} {path}");
            assert_eq!(stream.1, end, "{ids:?} {path}");
        }
    }
}

/// A file read through the loader, so that the load settles added tokens
/// tied on one normalized spelling: the tie re-adds a member as not
/// normalized, and its decode spelling stays its normalized one. Under a
/// `Replace` normalizer spelling `<0xC3>` as `ok\u{FFFD}`, with added
/// normalized `<0xC3>` and `ok\u{FFFD}`, the load demotes `<0xC3>`, which
/// still decodes as `ok\u{FFFD}`; under one spelling `@@` as `<0xC3>`, with
/// added normalized `<0xC3>` and `@@`, it demotes `@@`, which still decodes
/// as the byte `C3`. Through the piece table, the whole decode gives the
/// `tokenizers` decode, and both streams, kept and skipped, give step by
/// step what they give on the same tokenizer taken in by `from_tokenizer`,
/// which settles nothing (the demoted `<0xC3>` ends `x <0xC3>` as
/// `xok\u{FFFD}`).
#[test]
fn tokens_the_load_re_adds_stream_by_their_decode_spelling() {
    use crate::byte_fallback::PieceTable;
    let dir = tempfile::TempDir::new().unwrap();
    for (case, from, to, added, ids_of) in [
        (
            "demoted byte token",
            "<0xC3>",
            "ok\u{FFFD}",
            ["<0xC3>", "ok\u{FFFD}"],
            "<0xC3>",
        ),
        ("demoted text", "@@", "<0xC3>", ["<0xC3>", "@@"], "@@"),
    ] {
        let mut native = byte_fallback_full_native(vec![], &[], &[]);
        let normalizer: tokenizers::NormalizerWrapper = serde_json::from_value(
            serde_json::json!({"type": "Replace", "pattern": {"String": from}, "content": to}),
        )
        .unwrap();
        native.with_normalizer(Some(normalizer)).unwrap();
        native
            .add_tokens(
                added.map(|content| tokenizers::AddedToken::from(content, false).normalized(true)),
            )
            .unwrap();
        let path = dir.path().join(format!("{}.json", case.replace(' ', "-")));
        native.save(&path, false).unwrap();
        let native = tokenizers::Tokenizer::from_file(&path).unwrap();
        assert!(PieceTable::build(&native).is_some(), "{case}");
        let tokenizer: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap());
        let plain: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
        if case == "demoted byte token" {
            let ids = [1, native.token_to_id(ids_of).unwrap()];
            for (path, (_, all)) in ["stop decoder", "DecodeStream"]
                .into_iter()
                .zip(steps_of_both_streams(&tokenizer, &ids, true))
            {
                assert_eq!(all, "xok\u{FFFD}", "{path}");
            }
        }
        let id = native.token_to_id(ids_of).unwrap();
        for ids in [
            vec![1, id],
            vec![1, id, 0xA9 + 2],
            vec![1, 0xFF + 2, 0xFF + 2, 0xFF + 2, 0xFF + 2, id],
        ] {
            for skip in [false, true] {
                assert_eq!(
                    tokenizer.decode(&ids, skip).unwrap(),
                    native.decode(&ids, skip).unwrap(),
                    "{case} {ids:?} skip={skip}"
                );
                for ((path, stream), reference) in ["stop decoder", "DecodeStream"]
                    .into_iter()
                    .zip(steps_of_both_streams(&tokenizer, &ids, skip))
                    .zip(steps_of_both_streams(&plain, &ids, skip))
                {
                    assert_eq!(stream, reference, "{case} {ids:?} skip={skip} {path}");
                }
            }
        }
    }
}

/// `x` and an added `<0XC3>` that `Lowercase` spells `<0xc3>`, which a
/// `Replace` decoder ahead of `ByteFallback` turns into `ok\u{FFFD}`: both
/// streams give `xok\u{FFFD}`, kept and skipped.
#[test]
fn a_byte_spelling_a_decoder_stage_rewrites_streams_as_its_text() {
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    native
        .with_normalizer(Some(tokenizers::normalizers::Lowercase))
        .unwrap();
    native
        .add_special_tokens([tokenizers::AddedToken::from("<0XC3>", true).normalized(true)])
        .unwrap();
    with_chain(
        &mut native,
        vec![
            serde_json::json!({"type": "Replace", "pattern": {"String": "<0xc3>"}, "content": "ok\u{FFFD}"}),
            serde_json::json!({"type": "ByteFallback"}),
        ],
    );
    let id = native.token_to_id("<0XC3>").unwrap();
    assert_eq!(native.id_to_token(id).as_deref(), Some("<0xc3>"));
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let ids = [1, id];
    for skip in [false, true] {
        assert_eq!(
            native.decode(&ids, skip).unwrap(),
            "xok\u{FFFD}",
            "skip={skip}"
        );
        for (path, (_, all)) in ["stop decoder", "DecodeStream"]
            .into_iter()
            .zip(steps_of_both_streams(&tokenizer, &ids, skip))
        {
            assert_eq!(all, "xok\u{FFFD}", "skip={skip} {path}");
        }
    }
}

/// An ordinary normalized added token `N` that the normalizer spells
/// `<0x41>`, under the decoder `[Replace(<0x41> -> ok), ByteFallback, Fuse]`,
/// built through `from_tokenizer`. `x`, four `<0xFF>` (a lost run), then
/// `N`, kept and skipped: the `N` step of both streams gives `ok`, no
/// replacement character stands for `N`, and the end is the `tokenizers`
/// decode.
#[test]
fn a_rewritten_token_after_a_lost_run_streams_as_the_library_reads_it() {
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    let normalizer: tokenizers::NormalizerWrapper = serde_json::from_value(
        serde_json::json!({"type": "Replace", "pattern": {"String": "N"}, "content": "<0x41>"}),
    )
    .unwrap();
    native.with_normalizer(Some(normalizer)).unwrap();
    native
        .add_tokens([tokenizers::AddedToken::from("N", false).normalized(true)])
        .unwrap();
    with_chain(
        &mut native,
        vec![
            serde_json::json!({"type": "Replace", "pattern": {"String": "<0x41>"}, "content": "ok"}),
            serde_json::json!({"type": "ByteFallback"}),
            serde_json::json!({"type": "Fuse"}),
        ],
    );
    let n = native.token_to_id("N").unwrap();
    assert_eq!(native.id_to_token(n).as_deref(), Some("<0x41>"));
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let ff = 0xFF + 2;
    let ids = [1, ff, ff, ff, ff, n];
    for skip in [false, true] {
        let whole = native.decode(&ids, skip).unwrap();
        assert_eq!(whole, "x\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}ok", "skip={skip}");
        let mut library = native.decode_stream(skip);
        let expected: Vec<String> = ids
            .iter()
            .map(|&id| library.step(id).unwrap().unwrap_or_default())
            .collect();
        for (path, (steps, all)) in ["stop decoder", "DecodeStream"]
            .into_iter()
            .zip(steps_of_both_streams(&tokenizer, &ids, skip))
        {
            // The run's four replacement characters may come at the fourth
            // byte or with `ok`, as the library's stream gives them; none
            // stands for `N`.
            let replacements = steps
                .iter()
                .flat_map(|step| step.chars())
                .filter(|&c| c == '\u{FFFD}');
            assert_eq!(replacements.count(), 4, "skip={skip} {path}: {steps:?}");
            assert!(steps[5].ends_with("ok"), "skip={skip} {path}: {steps:?}");
            assert_eq!(steps[..4], expected[..4], "skip={skip} {path}");
            assert_eq!(all, whole, "skip={skip} {path}");
        }
    }
}

/// The byte table at load: on a chain with a stage ahead of `ByteFallback`
/// it is the probe by content alone (an added `<0XC3>` spelled
/// `<0xc3>` has no entry, an added token whose content is `<0xC3>` has
/// `C3`); on the bare `ByteFallback` chain, where every token reaches it as
/// its spelling, the entry is the spelling's (`<0XC3>` has `C3`). Taken in
/// by `from_tokenizer` and by the file loader alike.
#[test]
fn the_byte_table_reads_spellings_only_where_they_reach_byte_fallback() {
    let dir = tempfile::TempDir::new().unwrap();
    let ahead = vec![
        serde_json::json!({"type": "Replace", "pattern": {"String": "<0xc3>"}, "content": "ok\u{FFFD}"}),
        serde_json::json!({"type": "ByteFallback"}),
    ];
    let bare = vec![serde_json::json!({"type": "ByteFallback"})];
    for (chain, decoders, spelled) in [("stage ahead", ahead, None), ("bare", bare, Some(0xC3))] {
        let mut native = byte_fallback_full_native(vec![], &[], &[]);
        native
            .with_normalizer(Some(tokenizers::normalizers::Lowercase))
            .unwrap();
        native
            .add_tokens([tokenizers::AddedToken::from("<0XC3>", false).normalized(true)])
            .unwrap();
        with_chain(&mut native, decoders);
        let upper = native.token_to_id("<0XC3>").unwrap();
        let content = native.token_to_id("<0xC3>").unwrap();
        let path = dir.path().join(format!("{}.json", chain.replace(' ', "-")));
        native.save(&path, false).unwrap();
        for (load, tokenizer) in [
            (
                "from_tokenizer",
                crate::HuggingFaceTokenizer::from_tokenizer(native.clone()),
            ),
            (
                "loader",
                crate::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap(),
            ),
        ] {
            let table = tokenizer.byte_table();
            let entry = |id: u32| table.get(id as usize).copied().flatten();
            assert_eq!(entry(upper), spelled, "{chain} {load}: <0XC3>");
            assert_eq!(entry(content), Some(0xC3), "{chain} {load}: <0xC3>");
        }
    }
}

/// On a chain with a stage ahead of `ByteFallback`, whether a token is
/// special is still read from its decode spelling: a normalized special
/// `<UP>` that `Lowercase` spells `<up>` is kept, a special `[EOS]` is
/// dropped, and both streams end, kept and skipped, with the text the
/// whole decode gives.
#[test]
fn special_is_read_from_the_spelling_on_a_chain_with_a_stage_ahead() {
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    native
        .with_normalizer(Some(tokenizers::normalizers::Lowercase))
        .unwrap();
    native
        .add_special_tokens([tokenizers::AddedToken::from("<UP>", true).normalized(true)])
        .unwrap();
    with_chain(
        &mut native,
        vec![
            serde_json::json!({"type": "Replace", "pattern": {"String": "q"}, "content": "Q"}),
            serde_json::json!({"type": "ByteFallback"}),
            serde_json::json!({"type": "Fuse"}),
        ],
    );
    let up = native.token_to_id("<UP>").unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    for ids in [vec![up, 1], vec![1, up, 258, 1], vec![1, 258, up]] {
        let whole = native.decode(&ids, true).unwrap();
        assert!(
            whole.contains("<up>") && !whole.contains("[EOS]"),
            "{ids:?}: {whole:?}"
        );
        for skip in [false, true] {
            let whole = native.decode(&ids, skip).unwrap();
            assert_eq!(
                tokenizer.decode(&ids, skip).unwrap(),
                whole,
                "{ids:?} skip={skip}"
            );
            for (path, (_, all)) in ["stop decoder", "DecodeStream"]
                .into_iter()
                .zip(steps_of_both_streams(&tokenizer, &ids, skip))
            {
                assert_eq!(all, whole, "{ids:?} skip={skip} {path}");
            }
        }
    }
}

/// Bare `ByteFallback` files with a byte token on id 1,000,000,000. A model
/// token `<0xC3>` there is found by the probe and kept in the table's side
/// list, which the dense part does not grow to reach: `x` and that token end
/// `x` in both streams (the cut lead byte comes off), as a dense entry
/// would. A normalized added `<0XC3>` there, spelled `<0xc3>` only by
/// `Lowercase`, has no entry, as on a table without the side list: `x` and
/// it end `x\u{FFFD}`, the decode. In both files `x` and the dense byte `E6`
/// end `x`. Special tokens kept and skipped.
#[test]
fn a_byte_token_past_the_dense_limit_is_kept_aside() {
    const FAR: u32 = 1_000_000_000;
    let model = serde_json::json!({
        "version": "1.0", "added_tokens": [], "normalizer": null,
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "x": 1, "<0xA9>": 2, "<0xE6>": 3, "<0xC3>": FAR
        }},
        "decoder": {"type": "ByteFallback"}
    });
    let spelled = serde_json::json!({
        "version": "1.0",
        "added_tokens": [{
            "id": FAR, "content": "<0XC3>", "special": false, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": true
        }],
        "normalizer": {"type": "Lowercase"},
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "x": 1, "<0xA9>": 2, "<0xE6>": 3, "<0XC3>": FAR
        }},
        "decoder": {"type": "ByteFallback"}
    });
    for (definition, far_entries, far_end) in [
        (model, vec![(FAR, 0xC3)], "x"),
        (spelled, vec![], "x\u{FFFD}"),
    ] {
        let native =
            tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
        let wrapped = crate::HuggingFaceTokenizer::from_tokenizer(native);
        assert_eq!(wrapped.byte_table(), &[None, None, Some(0xA9), Some(0xE6)]);
        let far: Vec<(u32, u8)> = wrapped
            .far_byte_entries()
            .iter()
            .map(|entry| (entry.id, entry.byte))
            .collect();
        assert_eq!(far, far_entries);
        let tokenizer: Arc<dyn crate::TokenizerTrait> = Arc::new(wrapped);
        for skip in [false, true] {
            for (ids, expected) in [([1, 3], "x"), ([1, FAR], far_end)] {
                let [stop, stream] =
                    steps_of_both_streams(&tokenizer, &ids, skip).map(|(_, all)| all);
                assert_eq!(stop, expected, "{ids:?} skip={skip}");
                assert_eq!(stream, expected, "{ids:?} skip={skip}");
            }
        }
    }
}

/// A small `ByteLevel` vocabulary with one unused token on id 70,000: the
/// byte-level table is built for it, as on main, and a sequence seeded with
/// `hello` and the byte `C3` gives `é` when `A9` comes, not the seed again.
#[test]
fn a_byte_level_vocabulary_with_an_outlying_id_keeps_its_table() {
    use crate::byte_level::ByteLevelTable;
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": [],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "hello": 1, "\u{C3}": 2, "\u{A9}": 3, "far": 70_000
        }},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    assert!(
        ByteLevelTable::build(&native).is_some(),
        "the byte-level table"
    );
    assert_eq!(native.decode(&[1, 2, 3], false).unwrap(), "hello\u{e9}");
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let mut sequence = crate::Sequence::with_tokens_and_options(tokenizer, vec![1, 2], true);
    assert_eq!(sequence.append_token(3).unwrap(), "\u{e9}");
    assert_eq!(sequence.finish().unwrap(), "");
}

/// Under `Lowercase` and the chain `[Replace(q -> Q), ByteFallback, Fuse]`
/// (a stage ahead of `ByteFallback`, so the byte table is the probe by
/// content), a normalized added `<0xC3>`, found by content and spelled
/// `<0xc3>`, is the byte `C3` at `ByteFallback`: `x <0xC3> <0xA9>` gives
/// `xé` from the decode and from both streams, kept and skipped (a rule
/// that cleared the table's entry where spelling and content differ fails
/// here), and `x <0xC3>` ends `x` in both (the cut lead byte comes off).
#[test]
fn a_byte_token_found_by_content_stays_a_byte_on_a_chain_with_a_stage_ahead() {
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    native
        .with_normalizer(Some(tokenizers::normalizers::Lowercase))
        .unwrap();
    native
        .add_tokens([tokenizers::AddedToken::from("<0xC3>", false).normalized(true)])
        .unwrap();
    with_chain(
        &mut native,
        vec![
            serde_json::json!({"type": "Replace", "pattern": {"String": "q"}, "content": "Q"}),
            serde_json::json!({"type": "ByteFallback"}),
            serde_json::json!({"type": "Fuse"}),
        ],
    );
    let c3 = native.token_to_id("<0xC3>").unwrap();
    assert_eq!(native.id_to_token(c3).as_deref(), Some("<0xc3>"));
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let ids = [1, c3, 0xA9 + 2];
    for skip in [false, true] {
        assert_eq!(native.decode(&ids, skip).unwrap(), "x\u{e9}", "skip={skip}");
        for (path, (_, all)) in ["stop decoder", "DecodeStream"]
            .into_iter()
            .zip(steps_of_both_streams(&tokenizer, &ids, skip))
        {
            assert_eq!(all, "x\u{e9}", "skip={skip} {path}");
        }
        for (path, (_, all)) in ["stop decoder", "DecodeStream"]
            .into_iter()
            .zip(steps_of_both_streams(&tokenizer, &[1, c3], skip))
        {
            assert_eq!(all, "x", "skip={skip} {path}: x <0xC3>");
        }
    }
}

/// The chain `[Replace(q -> Q), ByteFallback, Fuse]`: a stage ahead of
/// `ByteFallback` that the byte table does not model.
fn chain_with_a_stage_ahead() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({"type": "Replace", "pattern": {"String": "q"}, "content": "Q"}),
        serde_json::json!({"type": "ByteFallback"}),
        serde_json::json!({"type": "Fuse"}),
    ]
}

/// The text both streams give for `ids`, and that each step's text up to
/// there is a prefix of it, for `tokenizer` under `skip`.
fn streamed_without_take_back(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    ids: &[u32],
    skip: bool,
) -> [String; 2] {
    steps_of_both_streams(tokenizer, ids, skip).map(|(steps, all)| {
        let mut so_far = String::new();
        for step in &steps {
            so_far.push_str(step);
            assert!(all.starts_with(&so_far), "{ids:?} skip={skip}: {steps:?}");
        }
        all
    })
}

/// On `[Replace(q -> Q), ByteFallback, Fuse]`, under a `Replace` normalizer
/// that spells `<0xC3>` as `ok\u{FFFD}`, a normalized special `<0xC3>`
/// reaches `ByteFallback` as that text, no byte: `x <0xC3>` streams
/// `xok\u{FFFD}` as the decode gives it, kept and skipped: the end reads
/// the token through the chain's own stages, where the table by content
/// holds the byte `C3` for it.
#[test]
fn a_token_spelled_as_text_ahead_of_a_stage_streams_as_its_text() {
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    with_chain(&mut native, chain_with_a_stage_ahead());
    let normalizer: tokenizers::NormalizerWrapper = serde_json::from_value(
        serde_json::json!({"type": "Replace", "pattern": {"String": "<0xC3>"}, "content": "ok\u{FFFD}"}),
    )
    .unwrap();
    native.with_normalizer(Some(normalizer)).unwrap();
    native
        .add_special_tokens([tokenizers::AddedToken::from("<0xC3>", true).normalized(true)])
        .unwrap();
    let id = native.token_to_id("<0xC3>").unwrap();
    assert_eq!(native.id_to_token(id).as_deref(), Some("ok\u{FFFD}"));
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    for skip in [false, true] {
        assert_eq!(native.decode(&[1, id], skip).unwrap(), "xok\u{FFFD}");
        for all in streamed_without_take_back(&tokenizer, &[1, id], skip) {
            assert_eq!(all, "xok\u{FFFD}", "skip={skip}");
        }
    }
}

/// On `[Replace(q -> Q), ByteFallback, Fuse]`, a special `N` that a
/// `Replace` normalizer spells `<0x82>` is the byte `82` at `ByteFallback`
/// (its spelling is no special token's, so the decode keeps it): in
/// `x <0xE2> N` the last two are a character the stream's end cuts short,
/// which the end reads through the chain's own stages, and the
/// stop-sequence decoder ends `x`, kept and skipped. `DecodeStream`'s end
/// holds no id before its read offset, so it reads its tail by the table
/// (by content, no byte in `N`) and ends `x\u{FFFD}\u{FFFD}`, the whole
/// decode. The same ids with `N` ordinary end the same way.
#[test]
fn a_token_spelled_as_a_byte_ahead_of_a_stage_is_cut_at_the_end() {
    for special in [true, false] {
        let mut native = byte_fallback_full_native(vec![], &[], &[]);
        with_chain(&mut native, chain_with_a_stage_ahead());
        let normalizer: tokenizers::NormalizerWrapper = serde_json::from_value(
            serde_json::json!({"type": "Replace", "pattern": {"String": "N"}, "content": "<0x82>"}),
        )
        .unwrap();
        native.with_normalizer(Some(normalizer)).unwrap();
        native
            .add_tokens([tokenizers::AddedToken::from("N", special).normalized(true)])
            .unwrap();
        let n = native.token_to_id("N").unwrap();
        assert_eq!(native.id_to_token(n).as_deref(), Some("<0x82>"));
        let tokenizer: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
        let ids = [1, 0xE2 + 2, n];
        for skip in [false, true] {
            assert_eq!(native.decode(&ids, skip).unwrap(), "x\u{FFFD}\u{FFFD}");
            let [stop, stream] = streamed_without_take_back(&tokenizer, &ids, skip);
            assert_eq!(stop, "x", "special={special} skip={skip}");
            assert_eq!(stream, "x\u{FFFD}\u{FFFD}", "special={special} skip={skip}");
        }
    }
}

/// A seeded sequence on the piece-table chain, kept and skipped: a seed of
/// a byte run alone (`\u{65e5}` in bytes) then `\u{2581}a` generates `a`.
/// The seed's completed run leaves the window, so that later bytes cannot
/// rewrite it; the generated token is then the window's first, and the
/// trailing `Strip` takes its leading space (the decode of all the ids,
/// less the seed's, is ` a`). Keeping the run instead let a later invalid
/// byte join it (see `a_seed_run_of_spaces_is_not_rewritten_by_later_bytes`).
#[test]
fn a_seed_of_a_run_alone_leaves_the_window() {
    let mut native = byte_fallback_full_native(vec![], &[("\u{2581}a", 259)], &[]);
    let mut chain = vec![serde_json::json!(
        {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}
    )];
    chain.extend([
        serde_json::json!({"type": "ByteFallback"}),
        serde_json::json!({"type": "Fuse"}),
        serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}),
    ]);
    with_chain(&mut native, chain);
    assert!(crate::byte_fallback::PieceTable::build(&native).is_some());
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let b = |value: u8| u32::from(value) + 2;
    let seeded: [(&[u32], &[u32], &str); 1] = [(&[b(0xE6), b(0x97), b(0xA5)], &[259], "a")];
    for skip in [false, true] {
        for (seed, generated, expected) in seeded {
            let mut sequence =
                crate::Sequence::with_tokens_and_options(tokenizer.clone(), seed.to_vec(), skip);
            let mut text: String = generated
                .iter()
                .map(|&id| sequence.append_token(id).unwrap())
                .collect();
            text.push_str(&sequence.finish().unwrap());
            assert_eq!(text, expected, "{seed:?} then {generated:?} skip={skip}");
        }
    }
}

/// A `WordLevel` tokenizer from a vocabulary, added tokens and a decoder.
fn word_level_file(
    vocab: serde_json::Value,
    added: serde_json::Value,
    decoder: serde_json::Value,
) -> tokenizers::Tokenizer {
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": added, "normalizer": null,
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
        "decoder": decoder,
    });
    tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap()
}

/// The text a sequence seeded with `seed` generates for `then`, and its end.
fn seeded_text(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    seed: &[u32],
    then: &[u32],
    skip: bool,
) -> String {
    let mut sequence =
        crate::Sequence::with_tokens_and_options(tokenizer.clone(), seed.to_vec(), skip);
    let mut text: String = then
        .iter()
        .map(|&id| sequence.append_token(id).unwrap())
        .collect();
    text.push_str(&sequence.finish().unwrap());
    text
}

/// The chain llama-2 and gemma use (the marker `Replace`, `ByteFallback`,
/// `Fuse` and a trailing `Strip`): in `x <0x20> <0x97> x` the space streams once
/// it completes, the window then holds `<0x20>` alone, whose text the
/// trailing `Strip` empties, and `<0x97>` makes the run invalid. The space
/// already sent stays and the invalid byte is one `\u{FFFD}`: the
/// stop-sequence decoder and an unseeded `Sequence` give `x \u{FFFD}x`,
/// kept and skipped (the decode is `x\u{FFFD}\u{FFFD}x`). That state is
/// also the one a seeded sequence starts in, which must not keep the run as
/// a seed's. (`DecodeStream`'s own offset steps give `x \u{FFFD}\u{FFFD}x`.)
#[test]
fn a_space_the_strip_empties_is_not_sent_again_when_its_run_turns_invalid() {
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    with_chain(
        &mut native,
        vec![
            serde_json::json!({"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}),
            serde_json::json!({"type": "ByteFallback"}),
            serde_json::json!({"type": "Fuse"}),
            serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}),
        ],
    );
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let ids = [1, 0x20 + 2, 0x97 + 2, 1];
    for skip in [false, true] {
        assert_eq!(native.decode(&ids, skip).unwrap(), "x\u{FFFD}\u{FFFD}x");
        let [stop, _] = streamed_without_take_back(&tokenizer, &ids, skip);
        assert_eq!(stop, "x \u{FFFD}x", "skip={skip}");
        assert_eq!(seeded_text(&tokenizer, &[], &ids, skip), "x \u{FFFD}x");
    }
}

/// Bare `ByteFallback`, a `DecodeStream` with the prompt `<0xE2>`, then
/// `<0xF0>` and an id with no token: the id splits the run where the end
/// reads it, so the end gives `\u{FFFD}` for `<0xF0>`, kept and skipped.
#[test]
fn a_decode_stream_ending_on_an_id_with_no_token_keeps_its_last_byte() {
    let native = byte_fallback_full_native(vec![], &[], &[]);
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    for skip in [false, true] {
        let mut stream = crate::stream::DecodeStream::new(tokenizer.clone(), &[0xE2 + 2], skip);
        let mut text: String = [0xF0 + 2, 4_000]
            .iter()
            .map(|&id| stream.step(id).unwrap().unwrap_or_default())
            .collect();
        text.push_str(&stream.flush().unwrap().unwrap_or_default());
        assert_eq!(text, "\u{FFFD}", "skip={skip}");
    }
}

/// Decoders with a `Strip("x", 0, 1)`, which the `tokenizers` crate panics
/// on for an empty token, and a `Fuse` that turns an empty list into one
/// empty token. Behind a nested sequence of `Fuse` and `ByteFallback`, then
/// that `Strip` and `ByteFallback`, a sequence seeded with `<0x80>` and
/// given `<0x80>` renders a window of no ids, which runs no stage (decoding
/// it would panic in that `Strip`). Behind `Fuse`, that `Strip` and
/// `ByteFallback`, `ok <0Xa9>` streams as the decode gives it through the
/// stop-sequence decoder and an unseeded `Sequence`, and so does a stream
/// of skipped special tokens and ids with no token behind a chain of two
/// `Replace` stages, `ByteFallback`, `Fuse`, that `Strip` and a trailing
/// `Strip(" ", 1, 0)`.
#[test]
fn no_decoder_stage_runs_on_a_list_the_decode_does_not_build() {
    let vocab = serde_json::json!({"[UNK]": 0, "ok": 1, "<0Xa9>": 2, "<s>": 3});
    let added = serde_json::json!([{
        "id": 3, "content": "<s>", "special": true, "single_word": false,
        "lstrip": false, "rstrip": false, "normalized": false
    }]);
    let strip_stop = serde_json::json!({"type": "Strip", "content": "x", "start": 0, "stop": 1});
    let nested = word_level_file(
        serde_json::json!({"[UNK]": 0, "<0x80>": 1}),
        serde_json::json!([]),
        serde_json::json!({"type": "Sequence", "decoders": [
            {"type": "Sequence", "decoders": [{"type": "Fuse"}, {"type": "ByteFallback"}]},
            strip_stop.clone(), {"type": "ByteFallback"}
        ]}),
    );
    let nested_tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(nested.clone()));
    for skip in [false, true] {
        // The seed decodes to `\u{FFFD}` and both ids to `<0x80><0x80>`
        // (`Fuse` joins them ahead of the inner `ByteFallback`): the decode
        // no longer starts with the seed's text, and the sequence sends the
        // whole decode.
        let whole = nested.decode(&[1, 1], skip).unwrap();
        assert_eq!(nested.decode(&[1], skip).unwrap(), "\u{FFFD}");
        assert_eq!(
            seeded_text(&nested_tokenizer, &[1], &[1], skip),
            whole,
            "skip={skip}"
        );
    }
    let ahead = word_level_file(
        vocab.clone(),
        added.clone(),
        serde_json::json!({"type": "Sequence", "decoders": [
            {"type": "Fuse"}, strip_stop, {"type": "ByteFallback"}
        ]}),
    );
    let behind = word_level_file(
        vocab,
        added,
        serde_json::json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
            {"type": "Replace", "pattern": {"String": "q"}, "content": "Q"},
            {"type": "ByteFallback"}, {"type": "Fuse"}, strip_stop,
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]}),
    );
    for (native, ids) in [(ahead, vec![1, 2]), (behind, vec![1, 3, 4_000, 3, 1])] {
        let tokenizer: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
        for skip in [false, true] {
            let whole = native.decode(&ids, skip).unwrap();
            let mut decoder = crate::StopSequenceDecoder::new(
                tokenizer.clone(),
                crate::StopSequenceConfig::default(),
                skip,
            );
            let mut stop = String::new();
            for &id in &ids {
                if let crate::SequenceDecoderOutput::Text(text) = decoder.process_token(id).unwrap()
                {
                    stop.push_str(&text);
                }
            }
            if let crate::SequenceDecoderOutput::Text(text) = decoder.finish().unwrap() {
                stop.push_str(&text);
            }
            assert_eq!(stop, whole, "{ids:?} skip={skip}");
            assert_eq!(seeded_text(&tokenizer, &[], &ids, skip), whole);
        }
    }
}

/// `[Fuse, ByteFallback]`, where `Fuse` joins the tokens ahead of
/// `ByteFallback`, with `<0xbF>` added as a special token: a sequence seeded
/// with it twice, then `<0xE2> <0x82>` with special tokens kept, generates
/// `<0xE2><0x82>`, the whole decode less the seed's: the seed's run is read
/// by the byte table (by content) and cut off the window.
#[test]
fn a_seed_ahead_of_a_joining_stage_is_cut_off_by_the_table() {
    let mut vocab = serde_json::Map::new();
    vocab.insert("[UNK]".into(), serde_json::json!(0));
    for value in 0u8..=255 {
        vocab.insert(
            format!("<0x{value:02X}>"),
            serde_json::json!(u32::from(value) + 1),
        );
    }
    vocab.insert("<0xbF>".into(), serde_json::json!(300));
    let added = serde_json::json!([{
        "id": 300, "content": "<0xbF>", "special": true, "single_word": false,
        "lstrip": false, "rstrip": false, "normalized": false
    }]);
    let native = word_level_file(
        serde_json::Value::Object(vocab),
        added,
        serde_json::json!({"type": "Sequence", "decoders": [{"type": "Fuse"}, {"type": "ByteFallback"}]}),
    );
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let all = native
        .decode(&[300, 300, 0xE2 + 1, 0x82 + 1], false)
        .unwrap();
    let seed = native.decode(&[300, 300], false).unwrap();
    assert_eq!(&all[seed.len()..], "<0xE2><0x82>");
    assert_eq!(
        seeded_text(&tokenizer, &[300, 300], &[0xE2 + 1, 0x82 + 1], false),
        "<0xE2><0x82>"
    );
}

/// `[ByteFallback, Strip("x", 0, 1), Replace(U+FFFD -> ok U+FFFD)]`: a
/// sequence seeded with `<0xE6> <0xA9> <0xA9>`, then `<0xA9>`, generates
/// one `ok\u{FFFD}`, kept and skipped: the seed's run stays decode context
/// and its text the prefix, as the table reads it.
#[test]
fn a_seed_behind_a_stage_that_rewrites_its_run_generates_what_follows() {
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    with_chain(
        &mut native,
        vec![
            serde_json::json!({"type": "ByteFallback"}),
            serde_json::json!({"type": "Strip", "content": "x", "start": 0, "stop": 1}),
            serde_json::json!({"type": "Replace", "pattern": {"String": "\u{FFFD}"}, "content": "ok\u{FFFD}"}),
        ],
    );
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let b = |value: u8| u32::from(value) + 2;
    for skip in [false, true] {
        assert_eq!(
            seeded_text(&tokenizer, &[b(0xE6), b(0xA9), b(0xA9)], &[b(0xA9)], skip),
            "ok\u{FFFD}",
            "skip={skip}"
        );
    }
}

/// Bare `ByteFallback`: a sequence seeded with `x` and `é` in bytes
/// (`<0xC3> <0xA9>`), then `<0xFF> x`, generates `\u{FFFD}x`: the seed's
/// completed run leaves the window, so the invalid byte after it cannot
/// rewrite it into replacement characters.
#[test]
fn a_seed_s_completed_run_is_not_rewritten_by_a_later_byte() {
    let native = byte_fallback_full_native(vec![], &[], &[]);
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let b = |value: u8| u32::from(value) + 2;
    for skip in [false, true] {
        assert_eq!(
            seeded_text(&tokenizer, &[1, b(0xC3), b(0xA9)], &[b(0xFF), 1], skip),
            "\u{FFFD}x",
            "skip={skip}"
        );
    }
}

/// Seeded sequences whose seed's decode ends in U+FFFD (a trailing byte run
/// the decode renders as replacement characters) keep that run as decode
/// context, and what follows streams from the whole decode. On `[Replace(▁ -> " "), ByteFallback]`
/// a seed of `😀` and `<0xEF> <0xBF>`, then `<0xBD>`, generates `😀\u{FFFD}`; on the piece chain a
/// seed of `€` and `<0xE2> <0x82>`, then `<0xAC>`, generates `€€`; kept and skipped.
#[test]
fn a_seed_whose_decode_ends_in_a_replacement_character_keeps_its_run() {
    let b = |value: u8| u32::from(value) + 2;
    let marker =
        serde_json::json!({"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "});
    let chains = [
        vec![marker.clone(), serde_json::json!({"type": "ByteFallback"})],
        vec![
            marker,
            serde_json::json!({"type": "ByteFallback"}),
            serde_json::json!({"type": "Fuse"}),
            serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}),
        ],
    ];
    let cases: [(&[u32], &[u32], &str); 2] = [
        (
            &[b(0xF0), b(0x9F), b(0x98), b(0x80), b(0xEF), b(0xBF)],
            &[b(0xBD)],
            "\u{1F600}\u{FFFD}",
        ),
        (
            &[b(0xE2), b(0x82), b(0xAC), b(0xE2), b(0x82)],
            &[b(0xAC)],
            "\u{20AC}\u{20AC}",
        ),
    ];
    for (chain, (seed, then, expected)) in chains.into_iter().zip(cases) {
        let mut native = byte_fallback_full_native(vec![], &[], &[]);
        with_chain(&mut native, chain);
        let tokenizer: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
        for skip in [false, true] {
            assert_eq!(
                seeded_text(&tokenizer, seed, then, skip),
                expected,
                "skip={skip}"
            );
        }
    }
}

/// A chain of a leading `Strip(" ", 1, 0)`, `ByteFallback`, a `Replace` and a
/// `Strip("x", 0, 1)` under `Lowercase`, with `<0X9F>` added normalized
/// (spelled `<0x9f>`, a byte the decoder reads that the table by content
/// does not): a seed of eight bytes whose decode is eight U+FFFD, then
/// `<0x98>`, generates one `\u{FFFD}`, kept and skipped. The seed's run
/// stays decode context, its text the prefix: no tail read through the
/// decoder is kept, as the run ahead of it is not valid.
#[test]
fn a_seed_read_through_the_decoder_keeps_main_s_handling_when_it_ends_in_fffd() {
    let b = |value: u8| u32::from(value) + 2;
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    native
        .with_normalizer(Some(tokenizers::normalizers::Lowercase))
        .unwrap();
    native
        .add_tokens([tokenizers::AddedToken::from("<0X9F>", false).normalized(true)])
        .unwrap();
    let spelled = native.token_to_id("<0X9F>").unwrap();
    with_chain(
        &mut native,
        vec![
            serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}),
            serde_json::json!({"type": "ByteFallback"}),
            serde_json::json!({"type": "Replace", "pattern": {"String": "x"}, "content": "<0xC3>"}),
            serde_json::json!({"type": "Strip", "content": "x", "start": 0, "stop": 1}),
        ],
    );
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let seed = [
        b(0xBF),
        b(0xBD),
        b(0xE2),
        b(0x82),
        b(0xE6),
        b(0xA5),
        b(0xF0),
        spelled,
    ];
    for skip in [false, true] {
        assert_eq!(
            seeded_text(&tokenizer, &seed, &[b(0x98)], skip),
            "\u{FFFD}",
            "skip={skip}"
        );
    }
}

/// `[Replace(q -> Q), ByteFallback]` under `Lowercase`, with `<0XBF>` added
/// normalized (spelled `<0xbf>`: a byte the decoder reads, which the table
/// by content does not hold). A sequence seeded with an id that has no
/// token, `<0xEF>` and `<0XBF>`, then given an id with no token, generates
/// nothing, kept and skipped: the seed's decode is the whole decode. The
/// seed's set-up and the stream's end read the cut-short `EF BF` the same
/// way (the end falls back to the table at the id with no token after a
/// byte, and the set-up keeps a tail only where the table reads it too).
/// Without the leading id with no token the seed generates nothing as well.
#[test]
fn a_seed_and_its_end_read_a_cut_short_character_the_same_way() {
    let definition = serde_json::json!({
        "version": "1.0",
        "added_tokens": [{
            "id": 2, "content": "<0XBF>", "special": false, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": true
        }],
        "normalizer": {"type": "Lowercase"},
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "<0xEF>": 1, "<0XBF>": 2, "<0xBD>": 3
        }},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "q"}, "content": "Q"},
            {"type": "ByteFallback"}
        ]}
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let no_token = 9;
    for skip in [false, true] {
        for seed in [vec![no_token, 1, 2], vec![1, 2]] {
            let all: Vec<u32> = seed.iter().copied().chain([no_token]).collect();
            let whole = native.decode(&all, skip).unwrap();
            let seed_text = native.decode(&seed, skip).unwrap();
            assert_eq!(whole, seed_text);
            assert_eq!(
                seeded_text(&tokenizer, &seed, &[no_token], skip),
                "",
                "{seed:?} skip={skip}"
            );
        }
    }
}

/// A decoder whose first stage is a nested sequence (`ByteFallback`, then
/// the marker `Replace`), then `ByteFallback` and a `Replace`: no byte can
/// be read through the stages ahead of the top-level `ByteFallback`, which
/// decode tokens. A sequence seeded with `<0xE2>` and given a skipped
/// special `<0xAC>` generates nothing: the seed's decode is the whole
/// decode, and a reading through those stages would send `\u{FFFD}`.
#[test]
fn bytes_are_not_read_through_a_stage_ahead_that_decodes_tokens() {
    let native = word_level_file(
        serde_json::json!({"[UNK]": 0, "<0xAC>": 14, "<0xE2>": 15}),
        serde_json::json!([{
            "id": 14, "content": "<0xAC>", "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": true
        }]),
        serde_json::json!({"type": "Sequence", "decoders": [
            {"type": "Sequence", "decoders": [
                {"type": "ByteFallback"},
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}
            ]},
            {"type": "ByteFallback"},
            {"type": "Replace", "pattern": {"String": "x"}, "content": "<0xC3>"}
        ]}),
    );
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    assert_eq!(
        native.decode(&[15, 14], true).unwrap(),
        native.decode(&[15], true).unwrap()
    );
    assert_eq!(seeded_text(&tokenizer, &[15], &[14], true), "");
}

/// `[Replace(q -> Q), ByteFallback]` under `Lowercase`, with `<0XE6>` added
/// normalized (spelled `<0xe6>`: a byte the decoder reads, which the table
/// by content does not hold). A `DecodeStream` with the prompt `<0xE2>`,
/// then an id with no token, `<0x82>`, `<0xAC>` and `<0XE6>`: its end holds
/// the generated ids alone, which start with the id with no token, across
/// which the decode joins them to the prompt's byte. The end reads them by
/// the table, as the steps did (no cut, `\u{FFFD}` three times), not
/// through the decoder, kept and skipped.
#[test]
fn a_stream_end_that_starts_with_an_id_with_no_token_reads_by_the_table() {
    let definition = serde_json::json!({
        "version": "1.0",
        "added_tokens": [{
            "id": 4, "content": "<0XE6>", "special": false, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": true
        }],
        "normalizer": {"type": "Lowercase"},
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "<0xE2>": 1, "<0x82>": 2, "<0xAC>": 3, "<0XE6>": 4
        }},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "q"}, "content": "Q"},
            {"type": "ByteFallback"}
        ]}
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    for skip in [false, true] {
        let mut stream = crate::stream::DecodeStream::new(tokenizer.clone(), &[1], skip);
        let mut text: String = [9, 2, 3, 4]
            .iter()
            .map(|&id| stream.step(id).unwrap().unwrap_or_default())
            .collect();
        text.push_str(&stream.flush().unwrap().unwrap_or_default());
        assert_eq!(text, "\u{FFFD}\u{FFFD}\u{FFFD}", "skip={skip}");
    }
}

/// The whole decode of `ids` less the decode of the first `seed` of them,
/// where it starts with it.
fn decode_past_seed(
    native: &tokenizers::Tokenizer,
    ids: &[u32],
    seed: usize,
    skip: bool,
) -> String {
    let whole = native.decode(ids, skip).unwrap();
    let seed_text = native.decode(&ids[..seed], skip).unwrap();
    whole.strip_prefix(seed_text.as_str()).unwrap().to_string()
}

/// `[Replace(q -> Q), ByteFallback]`: a sequence seeded with `<0xF0>` and an
/// id with no token, then given `a`, `<0xC3>` and an id with no token. The
/// seed's text (`\u{FFFD}`) is the prefix, read by the table; the end reads
/// the same way, and sends the whole decode less the seed's (`a\u{FFFD}`),
/// kept and skipped. Reading the end through the decoder would cut `C3`
/// and send `a`, which neither reading of the stream gives.
#[test]
fn a_seeded_stream_ends_the_way_its_seed_was_read() {
    let native = word_level_file(
        serde_json::json!({"[UNK]": 0, "x": 1, "<0xF0>": 2, "<0xC3>": 3, "a": 4}),
        serde_json::json!([]),
        serde_json::json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "q"}, "content": "Q"},
            {"type": "ByteFallback"}
        ]}),
    );
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let ids = [2, 9, 4, 3, 9];
    for skip in [false, true] {
        let expected = decode_past_seed(&native, &ids, 2, skip);
        assert_eq!(expected, "a\u{FFFD}");
        assert_eq!(
            seeded_text(&tokenizer, &ids[..2], &ids[2..], skip),
            expected,
            "skip={skip}"
        );
    }
}

/// `[Replace(q -> Q), ByteFallback, ByteLevel]`: a stage behind
/// `ByteFallback` turns a run's text into other characters, so the end
/// reads the run by the table as the steps do. `<0xF0> x <0xC3> <0xA9>
/// <0xE2>` and an id with no token stream the whole decode through the
/// stop-sequence decoder and an unseeded `Sequence`, kept and skipped.
#[test]
fn a_stage_behind_that_reads_the_run_keeps_the_end_on_the_table() {
    let native = word_level_file(
        serde_json::json!({"[UNK]": 0, "x": 1, "<0xE2>": 2, "<0xC3>": 3, "<0xA9>": 4, "<0xF0>": 5}),
        serde_json::json!([]),
        serde_json::json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "q"}, "content": "Q"},
            {"type": "ByteFallback"},
            {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}
        ]}),
    );
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let ids = [5, 1, 3, 4, 2, 9];
    for skip in [false, true] {
        let whole = native.decode(&ids, skip).unwrap();
        let [stop, _] = steps_of_both_streams(&tokenizer, &ids, skip).map(|(_, all)| all);
        assert_eq!(stop, whole, "skip={skip}");
        assert_eq!(
            seeded_text(&tokenizer, &[], &ids, skip),
            whole,
            "skip={skip}"
        );
    }
}

/// Under `Lowercase` and a chain of three `Replace` stages ahead of
/// `ByteFallback`, a seed that ends in `<0xe6>` and an added `<0X97>` on a
/// far id (spelled `<0x97>`, a byte only the table's far side list holds):
/// a sequence seeded with those two, then given `<0xE2> <0x82> <0Xac> q
/// <0xe6> <0X97>`, sends what the table reads at the end, the seed's run
/// as decode context: `\u{FFFD}\u{FFFD}<0Xac>q\u{FFFD}\u{FFFD}`, kept and
/// skipped. The far byte is not read at a seeded stream's end.
#[test]
fn a_seeded_stream_does_not_read_a_far_byte_at_its_end() {
    let definition = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 11, "content": "<0xE2>", "special": true, "single_word": false,
             "lstrip": false, "rstrip": false, "normalized": true},
            {"id": 65671, "content": "<0X97>", "special": false, "single_word": false,
             "lstrip": false, "rstrip": false, "normalized": true},
            {"id": 200000, "content": "<0x82>", "special": false, "single_word": false,
             "lstrip": false, "rstrip": false, "normalized": false}
        ],
        "normalizer": {"type": "Lowercase"},
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "[UNK]": 0, "<0xe6>": 4, "<0xE2>": 11, "<0Xac>": 16, "q": 25,
            "<0X97>": 65671, "<0x82>": 200000
        }},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "<0xC3>"}, "content": "ok"},
            {"type": "Replace", "pattern": {"String": "\u{FFFD}"}, "content": "ok\u{FFFD}"},
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
            {"type": "ByteFallback"}
        ]}
    });
    let native =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap()).unwrap();
    let plain: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    // Through the cache too, which forwards the seeded end to the tokenizer.
    let cached: Arc<dyn crate::TokenizerTrait> = Arc::new(crate::cache::CachedTokenizer::new(
        plain.clone(),
        crate::cache::CacheConfig::default(),
    ));
    let ids = [4, 65671, 11, 200000, 16, 25, 4, 65671];
    for (skip, tokenizer) in [false, true]
        .into_iter()
        .flat_map(|skip| [(skip, &plain), (skip, &cached)])
    {
        assert_eq!(
            seeded_text(tokenizer, &ids[..2], &ids[2..], skip),
            "\u{FFFD}\u{FFFD}<0Xac>q\u{FFFD}\u{FFFD}",
            "skip={skip}"
        );
    }
    // With `q` ahead of the seed's run, ids stand before the run at the end:
    // the seeded end still reads no far byte, and sends the whole decode
    // less the seed's.
    let ids = [25, 4, 65671, 11, 200000, 16, 25, 4, 65671];
    for skip in [false, true] {
        let whole = native_text(&plain, &ids, skip);
        let seed = native_text(&plain, &ids[..3], skip);
        assert_eq!(
            seeded_text(&plain, &ids[..3], &ids[3..], skip),
            whole[seed.len()..],
            "skip={skip}"
        );
    }
}

/// `[Replace(x -> <0xC3>), ByteFallback, CTC, WordPiece]`: stages behind
/// `ByteFallback` that read a run's text, so the end reads the run by the
/// table, as the steps do. `##b`, `<0xe6>` twice (on a far id) and a
/// skipped special `<0x97>` stream the whole decode through `DecodeStream`
/// and the stop-sequence decoder.
#[test]
fn stages_behind_that_read_the_run_keep_every_end_on_the_table() {
    let native = word_level_file(
        serde_json::json!({"[UNK]": 0, "##b": 2, "<0x97>": 28, "<0xe6>": 65687}),
        serde_json::json!([{
            "id": 28, "content": "<0x97>", "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false
        }]),
        serde_json::json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "x"}, "content": "<0xC3>"},
            {"type": "ByteFallback"},
            {"type": "CTC", "pad_token": "<pad>", "word_delimiter_token": "|", "cleanup": true},
            {"type": "WordPiece", "prefix": "##", "cleanup": true}
        ]}),
    );
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let ids = [2, 65687, 65687, 28];
    let whole = native.decode(&ids, true).unwrap();
    for (path, (_, all)) in ["stop decoder", "DecodeStream"]
        .into_iter()
        .zip(steps_of_both_streams(&tokenizer, &ids, true))
    {
        assert_eq!(all, whole, "{path}");
    }
}

/// `[ByteFallback, Fuse, Strip(" ", 1, 0)]` and the llama chain (the marker
/// `Replace` ahead): a sequence seeded with two `<0x20>`, then given
/// `<0xE2> <0xF0>`, sends one `\u{FFFD}` (`<0xE2>` rendered invalid, the
/// cut-short `<0xF0>` left out), kept and skipped. The seed's run of spaces
/// leaves the window, so the invalid bytes after it do not rewrite it into
/// replacement characters.
#[test]
fn a_seed_run_of_spaces_is_not_rewritten_by_later_bytes() {
    let fuse_strip = [
        serde_json::json!({"type": "ByteFallback"}),
        serde_json::json!({"type": "Fuse"}),
        serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}),
    ];
    let marker =
        serde_json::json!({"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "});
    let b = |value: u8| u32::from(value) + 2;
    for chain in [
        fuse_strip.to_vec(),
        [vec![marker], fuse_strip.to_vec()].concat(),
    ] {
        let mut native = byte_fallback_full_native(vec![], &[], &[]);
        with_chain(&mut native, chain);
        let tokenizer: Arc<dyn crate::TokenizerTrait> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
        for skip in [false, true] {
            let seed = [b(0x20), b(0x20)];
            assert_eq!(
                seeded_text(&tokenizer, &seed, &[b(0xE2), b(0xF0)], skip),
                "\u{FFFD}",
                "skip={skip}"
            );
        }
    }
}

/// The decode of `ids` by `tokenizer`.
fn native_text(tokenizer: &Arc<dyn crate::TokenizerTrait>, ids: &[u32], skip: bool) -> String {
    tokenizer.decode(ids, skip).unwrap()
}

/// The marker `Replace`, `ByteFallback`, `ByteLevel` and `Fuse`, with
/// `<0Xf0>` added normalized on a far id (spelled `<0xf0>` under a `Replace`
/// normalizer: a byte only the end reads): a sequence seeded with an id with
/// no token and that token, then given `<0x9F> <0X98> <0x80>` and the far
/// token again, special tokens skipped, ends by the table as its seed was
/// read, and reads no far byte at the end, though ids stand before it.
#[test]
fn a_seeded_end_reads_no_far_byte_behind_a_stage_that_reads_the_run() {
    let definition = r###"
        {
         "version": "1.0",
         "added_tokens": [
          {
           "id": 200000,
           "content": "<0Xf0>",
           "special": false,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": true
          },
          {
           "id": 16,
           "content": "<0xFf>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": true
          },
          {
           "id": 21,
           "content": "<0xa5>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 23,
           "content": "<s>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 28,
           "content": "<0XE2>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          }
         ],
         "normalizer": {
          "type": "Replace",
          "pattern": {
           "String": "X"
          },
          "content": "x"
         },
         "model": {
          "type": "WordLevel",
          "unk_token": "[UNK]",
          "vocab": {
           "[UNK]": 0,
           "|": 1,
           "N": 2,
           "<0x9F>": 3,
           "<0xAC>": 65671,
           "日": 5,
           "<0x80>": 6,
           "▁": 7,
           "<0xc3>": 65662,
           "<0xBf>": 9,
           "<0xbd>": 10,
           "##b": 11,
           "<0xa9>": 12,
           "<0xBD>": 13,
           "<0Xf0>": 200000,
           "x": 15,
           "<0xFf>": 16,
           "<0xE2>": 18,
           "<0x82>": 19,
           "<pad>": 20,
           "<0xa5>": 21,
           "<0X80>": 22,
           "<s>": 23,
           "<0X20>": 25,
           "<0X98>": 26,
           "<0xEf>": 27,
           "<0XE2>": 28
          }
         },
         "decoder": {
          "type": "Sequence",
          "decoders": [
           {
            "type": "Replace",
            "pattern": {
             "String": "▁"
            },
            "content": " "
           },
           {
            "type": "ByteFallback"
           },
           {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
           },
           {
            "type": "Fuse"
           }
          ]
         }
        }
    "###;
    let native = tokenizers::Tokenizer::from_bytes(definition.as_bytes()).unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let ids: [u32; 6] = [24, 200000, 3, 26, 6, 200000];
    assert_eq!(
        seeded_text(&tokenizer, &ids[..2], &ids[2..], true),
        "�<0X98>��"
    );
}

/// The marker `Replace`, `ByteFallback` and `Replace(U+FFFD -> ?)`: one stage
/// behind `ByteFallback` that rewrites its replacement characters, so the
/// end reads every run by the table (the probe's entries on far ids
/// included) as the steps do. A sequence seeded with six ids, then given
/// six more, special tokens skipped, sends what the table reads.
#[test]
fn the_end_reads_by_the_table_behind_one_stage_that_rewrites_fffd() {
    let definition = r###"
        {
         "version": "1.0",
         "added_tokens": [
          {
           "id": 5,
           "content": "<0xA5>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 22,
           "content": "<0xEf>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 23,
           "content": "<0x97>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 26,
           "content": "ok",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          }
         ],
         "normalizer": {
          "type": "Replace",
          "pattern": {
           "String": "q"
          },
          "content": "Q"
         },
         "model": {
          "type": "WordLevel",
          "unk_token": "[UNK]",
          "vocab": {
           "[UNK]": 0,
           "<0x82>": 1,
           "<0x80>": 65663,
           "<0xC3>": 65654,
           "<0xBd>": 4,
           "<0xA5>": 5,
           "<0xBF>": 6,
           "<pad>": 7,
           "<0x41>": 8,
           "<0XF0>": 9,
           "x": 10,
           "q": 11,
           "<0XAc>": 65657,
           "日": 13,
           "|": 14,
           "Ġb": 15,
           "<0xa9>": 16,
           "<0xe2>": 65655,
           "##b": 18,
           "▁": 19,
           "é": 20,
           "<0xEf>": 22,
           "<0x97>": 23,
           "<0X41>": 24,
           " ": 25,
           "ok": 26
          }
         },
         "decoder": {
          "type": "Sequence",
          "decoders": [
           {
            "type": "Replace",
            "pattern": {
             "String": "▁"
            },
            "content": " "
           },
           {
            "type": "ByteFallback"
           },
           {
            "type": "Replace",
            "pattern": {
             "String": "�"
            },
            "content": "?"
           }
          ]
         }
        }
    "###;
    let native = tokenizers::Tokenizer::from_bytes(definition.as_bytes()).unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let ids: [u32; 12] = [30, 65655, 65663, 9, 65663, 65654, 16, 65655, 1, 21, 7, 23];
    assert_eq!(
        seeded_text(&tokenizer, &ids[..6], &ids[6..], true),
        "???<pad>"
    );
}

/// Stages ahead of `ByteFallback` that rewrite spellings (two `Replace`
/// stages and a `Strip`), with `<0Xbf>` added normalized (spelled `<0xbf>`,
/// a byte the decoder reads). A `DecodeStream` with a two-id prompt ends on
/// a run whose window starts just after an id with no token: the decode
/// joins the bytes across that id into ids the window no longer holds, so
/// the end reads the run by the table, as the steps did, and sends what it
/// sent without this change: seven `\u{FFFD}`, special tokens skipped.
#[test]
fn a_skipped_special_between_a_byte_and_an_id_with_no_token_reads_by_the_table() {
    let definition = r#"
        {
         "version": "1.0",
         "added_tokens": [
          {
           "id": 3,
           "content": "<0x80>",
           "special": false,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 7,
           "content": "<0x9f>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 11,
           "content": "<s>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 65672,
           "content": "<0Xc3>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 14,
           "content": "<0xff>",
           "special": false,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 16,
           "content": "<0xBd>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 18,
           "content": "<0Xbf>",
           "special": false,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": true
          },
          {
           "id": 19,
           "content": "<0x97>",
           "special": false,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": true
          },
          {
           "id": 20,
           "content": " ",
           "special": false,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          }
         ],
         "normalizer": {
          "type": "Replace",
          "pattern": {
           "String": "X"
          },
          "content": "x"
         },
         "model": {
          "type": "WordLevel",
          "unk_token": "[UNK]",
          "vocab": {
           "[UNK]": 0,
           "�": 1,
           "x": 2,
           "<0x80>": 3,
           "<0xaC>": 4,
           "é": 5,
           "a": 6,
           "<0x9f>": 7,
           "<0xef>": 8,
           "<0xF0>": 9,
           "<s>": 11,
           "<0xa9>": 12,
           "<0Xc3>": 65672,
           "<0xff>": 14,
           "Q": 15,
           "<0xBd>": 16,
           "<0x20>": 17,
           "<0Xbf>": 18,
           "<0x97>": 19,
           " ": 20,
           "<0xa5>": 21,
           " y": 22,
           "<0xe6>": 23,
           "<0xE2>": 24,
           "▁a": 25
          }
         },
         "decoder": {
          "type": "Sequence",
          "decoders": [
           {
            "type": "Replace",
            "pattern": {
             "String": "�"
            },
            "content": "ok�"
           },
           {
            "type": "Replace",
            "pattern": {
             "String": "▁"
            },
            "content": " "
           },
           {
            "type": "Strip",
            "content": " ",
            "start": 1,
            "stop": 0
           },
           {
            "type": "ByteFallback"
           }
          ]
         }
        }
    "#;
    let native = tokenizers::Tokenizer::from_bytes(definition.as_bytes()).unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let ids: [u32; 14] = [23, 19, 21, 8, 18, 16, 29, 8, 18, 16, 10, 8, 18, 16];
    let mut stream = crate::stream::DecodeStream::new(tokenizer, &ids[..2], true);
    let mut text: String = ids[2..]
        .iter()
        .map(|&id| stream.step(id).unwrap().unwrap_or_default())
        .collect();
    text.push_str(&stream.flush().unwrap().unwrap_or_default());
    assert_eq!(text, "\u{FFFD}".repeat(7));
}

/// `[Replace(q -> Q), ByteFallback, Fuse, Strip(" ", 1, 0)]` under
/// `Lowercase`: `<0x20> <0x80>`, an id with no token and `<0Xe2>` (spelled
/// `<0xe2>`), special tokens skipped, stream nothing through an unseeded
/// `Sequence`, as the decode reads them less the cut-short character. The
/// end reads the run through the decoder: an id with no token before the
/// held ids does not send it back to the table, which would read the run
/// apart and send `\u{FFFD}\u{FFFD}`.
#[test]
fn an_end_after_an_id_with_no_token_still_reads_through_the_decoder() {
    let definition = r###"
        {
         "version": "1.0",
         "added_tokens": [
          {
           "id": 200000,
           "content": "<0xa9>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": false
          },
          {
           "id": 16,
           "content": "<0x80>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": true
          },
          {
           "id": 17,
           "content": "<0Xe2>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": true
          },
          {
           "id": 20,
           "content": "<0xbF>",
           "special": true,
           "single_word": false,
           "lstrip": false,
           "rstrip": false,
           "normalized": true
          }
         ],
         "normalizer": {
          "type": "Lowercase"
         },
         "model": {
          "type": "BPE",
          "dropout": null,
          "unk_token": "[UNK]",
          "continuing_subword_prefix": null,
          "end_of_word_suffix": null,
          "fuse_unk": false,
          "byte_fallback": true,
          "vocab": {
           "[UNK]": 0,
           "<0xa5>": 1,
           "x": 2,
           "<0xa9>": 200000,
           "é": 5,
           "<0x9F>": 65663,
           "<0X98>": 7,
           "日": 8,
           "<0XeF>": 9,
           "<0x41>": 10,
           " ": 11,
           "<0XbF>": 12,
           "q": 13,
           "<0xf0>": 65654,
           "<0XaC>": 65657,
           "<0x80>": 16,
           "<0Xe2>": 17,
           "<0Xff>": 18,
           "<0x20>": 19,
           "<0xbF>": 20,
           "<0xC3>": 21,
           "##b": 22,
           "N": 23,
           "<0x82>": 24,
           "<pad>": 26,
           "<0xBD>": 27
          },
          "merges": []
         },
         "decoder": {
          "type": "Sequence",
          "decoders": [
           {
            "type": "Replace",
            "pattern": {
             "String": "q"
            },
            "content": "Q"
           },
           {
            "type": "ByteFallback"
           },
           {
            "type": "Fuse"
           },
           {
            "type": "Strip",
            "content": " ",
            "start": 1,
            "stop": 0
           }
          ]
         }
        }
    "###;
    let native = tokenizers::Tokenizer::from_bytes(definition.as_bytes()).unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    assert_eq!(seeded_text(&tokenizer, &[], &[19, 16, 31, 17], true), "");
}

/// The stop-sequence decoder's steps and end text over `ids`.
fn stop_steps_and_end(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    ids: &[u32],
    skip: bool,
) -> (String, String) {
    let mut decoder = crate::StopSequenceDecoder::new(
        tokenizer.clone(),
        crate::StopSequenceConfig::default(),
        skip,
    );
    let text = |output| match output {
        crate::SequenceDecoderOutput::Text(text) => text,
        _ => String::new(),
    };
    let steps = ids
        .iter()
        .map(|&id| text(decoder.process_token(id).unwrap()))
        .collect();
    (steps, text(decoder.finish().unwrap()))
}

/// The full-byte fixture under `decoder`.
fn byte_file(decoder: serde_json::Value) -> Arc<dyn crate::TokenizerTrait> {
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    let decoder: tokenizers::DecoderWrapper = serde_json::from_value(decoder).unwrap();
    native.with_decoder(Some(decoder));
    Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native))
}

/// `[ByteFallback, Replace("A" -> "x\u{FFFD}y")]`: a stage whose output holds
/// U+FFFD but which reads no U+FFFD keeps the lost-run shortcut on. `<0x41>`
/// and four `<0xFF>` stream `x\u{FFFD}y` and four `\u{FFFD}`, nothing held
/// back for the end.
#[test]
fn a_stage_whose_output_holds_fffd_keeps_the_lost_run_shortcut() {
    let tokenizer = byte_file(serde_json::json!({"type": "Sequence", "decoders": [
        {"type": "ByteFallback"},
        {"type": "Replace", "pattern": {"String": "A"}, "content": "x\u{FFFD}y"}
    ]}));
    let b = |value: u8| u32::from(value) + 2;
    let ids = [b(0x41), b(0xFF), b(0xFF), b(0xFF), b(0xFF)];
    let (steps, end) = stop_steps_and_end(&tokenizer, &ids, false);
    assert_eq!(
        (steps.as_str(), end.as_str()),
        ("x\u{FFFD}y\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}", "")
    );
}

/// `[ByteFallback, Replace(U+FFFD -> ok U+FFFD)]` with `x` and 2,000
/// `<0xFF>`: the lost-run shortcut runs, so the steps stream one
/// `\u{FFFD}` a byte past the fourth and the end holds only the last run's
/// few bytes; nothing waits for the end and no window grows with the run.
#[test]
fn a_long_invalid_run_behind_a_rewriting_stage_streams_as_it_goes() {
    let tokenizer = byte_file(serde_json::json!({"type": "Sequence", "decoders": [
        {"type": "ByteFallback"},
        {"type": "Replace", "pattern": {"String": "\u{FFFD}"}, "content": "ok\u{FFFD}"}
    ]}));
    let mut ids = vec![1];
    ids.extend(std::iter::repeat_n(0xFF + 2, 2_000));
    let (steps, end) = stop_steps_and_end(&tokenizer, &ids, false);
    assert_eq!(steps.chars().count(), 2_001);
    assert!(end.chars().count() <= 16, "{end:?}");
}

/// Two byte spellings on one id (`<0x41>` and `<0xC3>` on 300; the table
/// keeps `C3`, the decode spells the id by whichever the `tokenizers` crate
/// resolves, which varies between processes): a sequence seeded with `x`
/// and that id, then given `y`, sends `y` where the decode reads `A` (the
/// seed's completed run leaves the window), and `\u{FFFD}y` where it reads
/// `C3` (a seed whose decode ends in U+FFFD keeps its run, which is sent
/// again, as without this change).
#[test]
fn two_byte_spellings_on_one_id_send_what_the_seed_set_up_reads() {
    let native = word_level_file(
        serde_json::json!({"[UNK]": 0, "x": 1, "y": 2, "<0x41>": 300, "<0xC3>": 300}),
        serde_json::json!([]),
        serde_json::json!({"type": "ByteFallback"}),
    );
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
    let expected = if native.id_to_token(300).as_deref() == Some("<0x41>") {
        "y"
    } else {
        "\u{FFFD}y"
    };
    assert_eq!(seeded_text(&tokenizer, &[1, 300], &[2], false), expected);
}

/// A bare `ByteFallback` file under `Lowercase` with an added `<0XC3>` or
/// `<0X41>` on id 100,000, spelled a byte only by the normalizer: the far
/// spelled byte has no entry. Four `<0xA9>` and it stream five
/// `\u{FFFD}`, the decode, through the stop-sequence decoder; and on
/// `[ByteFallback, Fuse, Strip(" ", 1, 0)]` a sequence seeded with it, then
/// given ` y`, keeps the leading space, the decode less the seed's.
#[test]
fn a_far_byte_spelled_only_by_the_normalizer_reads_as_no_byte() {
    const FAR: u32 = 100_000;
    for content in ["<0XC3>", "<0X41>"] {
        let definition = |decoder: serde_json::Value| {
            serde_json::json!({
                "version": "1.0",
                "added_tokens": [{
                    "id": FAR, "content": content, "special": false, "single_word": false,
                    "lstrip": false, "rstrip": false, "normalized": true
                }],
                "normalizer": {"type": "Lowercase"},
                "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
                    "[UNK]": 0, "x": 1, "<0xA9>": 2, " y": 5, content: FAR
                }},
                "decoder": decoder
            })
        };
        let load = |definition: serde_json::Value| {
            let native =
                tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&definition).unwrap())
                    .unwrap();
            let tokenizer: Arc<dyn crate::TokenizerTrait> =
                Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native.clone()));
            (native, tokenizer)
        };
        let (native, tokenizer) = load(definition(serde_json::json!({"type": "ByteFallback"})));
        let ids = [2, 2, 2, 2, FAR];
        let (steps, end) = stop_steps_and_end(&tokenizer, &ids, false);
        assert_eq!(
            steps + &end,
            native.decode(&ids, false).unwrap(),
            "{content}"
        );
        let (native, tokenizer) = load(definition(
            serde_json::json!({"type": "Sequence", "decoders": [
                {"type": "ByteFallback"}, {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0}
            ]}),
        ));
        let whole = native.decode(&[FAR, 5], false).unwrap();
        let seed = native.decode(&[FAR], false).unwrap();
        assert_eq!(
            seeded_text(&tokenizer, &[FAR], &[5], false),
            whole[seed.len()..],
            "{content}"
        );
    }
}

/// `[Replace(q -> Q), ByteFallback, Fuse]` with a special `<0xC3>` that a
/// `Replace` normalizer spells `ok\u{FFFD}`: `x`, three `<0xFF>` and it
/// stream `x` and four `\u{FFFD}` (the steps read the table by content, so
/// the token counts as a fourth byte of a lost run), as before this change;
/// the decode is `x\u{FFFD}\u{FFFD}\u{FFFD}ok\u{FFFD}`. A named difference.
#[test]
fn a_spelling_rewritten_ahead_counts_as_a_byte_of_a_lost_run() {
    let mut native = byte_fallback_full_native(vec![], &[], &[]);
    with_chain(&mut native, chain_with_a_stage_ahead());
    let normalizer: tokenizers::NormalizerWrapper = serde_json::from_value(
        serde_json::json!({"type": "Replace", "pattern": {"String": "<0xC3>"}, "content": "ok\u{FFFD}"}),
    )
    .unwrap();
    native.with_normalizer(Some(normalizer)).unwrap();
    native
        .add_special_tokens([tokenizers::AddedToken::from("<0xC3>", true).normalized(true)])
        .unwrap();
    let id = native.token_to_id("<0xC3>").unwrap();
    let tokenizer: Arc<dyn crate::TokenizerTrait> =
        Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(native));
    let ids = [1, 0xFF + 2, 0xFF + 2, 0xFF + 2, id];
    for skip in [false, true] {
        let (steps, end) = stop_steps_and_end(&tokenizer, &ids, skip);
        assert_eq!(
            steps + &end,
            "x\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}",
            "skip={skip}"
        );
    }
}
