//! String stops that rest between a thought's opener and close.

use std::sync::Arc;

use serde_json::json;

use super::origin_decoder;
use crate::{
    HuggingFaceTokenizer, SequenceDecoderOutput, SequenceDecoderStep, StopSequenceConfig,
    StopSequenceDecoder,
};

/// String stops rest between the mock's `<|open|>` and `<|close|>`.
fn resting(config: StopSequenceConfig, inside: bool, min_tokens: u32) -> StopSequenceDecoder {
    let mut decoder = origin_decoder(config);
    let (open, close) = ("<|open|>".into(), "<|close|>".into());
    decoder.rest_string_stops_in(open, close, inside, min_tokens, None);
    decoder
}

/// Feeds `ids` and says where the stream stopped, if it did, with the text.
fn fed(decoder: &mut StopSequenceDecoder, ids: &[u32]) -> (Option<usize>, String) {
    let mut text = String::new();
    for (at, &id) in ids.iter().enumerate() {
        let step = decoder.process_token_into(id, &mut text).expect("token");
        if step.stopped() {
            return (Some(at), text);
        }
    }
    (None, text)
}

#[test]
fn string_stops_apply_only_outside_each_decoded_thought_and_reset_to_the_prompt() {
    for (inside, ids) in [
        (false, &[1][..]),
        (false, &[5004, 1, 5000, 2, 1]),
        (false, &[5, 5004, 1, 5000, 1]),
        (false, &[3, 5004, 1, 5000, 1]),
        (false, &[5006]),
        (true, &[1, 5000, 1]),
        (true, &[1, 5001, 1]),
        (true, &[1, 5007]),
        (false, &[5004, 1, 5000, 5004, 1, 5000, 1]),
        (true, &[2, 5000, 5, 5, 5004, 1, 5000, 1]),
    ] {
        let (_, plain) = fed(&mut origin_decoder(StopSequenceConfig::default()), ids);
        let (expected, _) = plain.rsplit_once("Hello").expect("last stop in the answer");
        let config = StopSequenceConfig::default().with_stop_sequence("Hello");
        let mut decoder = resting(config, inside, 0);
        let (at, text) = fed(&mut decoder, ids);
        assert_eq!(at, Some(ids.len() - 1), "{ids:?}");
        assert_eq!(text, expected, "{ids:?}");
        assert_eq!(decoder.matched_stop(), Some("Hello"));

        decoder.reset();
        assert_eq!(fed(&mut decoder, &[1, 2]).0, (!inside).then_some(0));
    }
}

#[test]
fn string_stops_match_before_the_opener_and_cannot_hold_any_of_it() {
    use SequenceDecoderStep::{Stopped, StoppedWithText, Text};

    for (stop, prefix, expected, released) in [
        ("<", &[][..], Text, "<|open|>"),
        ("<", &[5000], Text, " <|open|>"),
        ("open", &[5000], Text, " <|open|>"),
        (">END", &[5000], Text, " <|open|>"),
        ("  <", &[5], Text, "  <|open|>"),
        (" Hello", &[5], Text, "  <|open|>"),
        ("  ", &[5], Stopped, ""),
        ("�", &[5000, 5005], StoppedWithText, " "),
        ("� <", &[5000, 5005], Text, " � <|open|>"),
        ("<", &[3], Text, " <|open|>"),
    ] {
        let config = StopSequenceConfig::default()
            .with_stop_sequence(stop)
            .with_stop_sequence("Hello");
        let mut decoder = resting(config, prefix.first() == Some(&5000), 0);
        let (stopped, mut text) = fed(&mut decoder, prefix);
        assert_eq!(stopped, None, "{stop:?}");
        let before = text.len();
        let marker = "<|open|>";
        let (step, origin) = decoder
            .process_token_into_with_origin(5004, &mut text, Some(marker))
            .expect("opener");
        assert_eq!(
            (step, &text[before..]),
            (expected, released),
            "{stop:?} {prefix:?}"
        );
        if expected.stopped() {
            assert_eq!(decoder.matched_stop(), Some(stop));
        } else {
            assert_eq!(origin, Some(text.len() - marker.len()..text.len()));
            assert_eq!(fed(&mut decoder, &[1, 5000, 1]).0, Some(2), "{stop:?}");
        }
    }
}

#[test]
fn a_delayed_stop_belongs_to_the_token_that_wrote_it() {
    for (ids, stop_id) in [
        (&[5000, 5005, 5004][..], false),
        (&[5000, 5005, 5004], true),
        (&[5000, 5005, 2], false),
        (&[5000, 5005, 5005, 5004], false),
    ] {
        let mut config = StopSequenceConfig::default().with_visible_stop_sequence("�");
        if stop_id {
            config = config.with_stop_token(5004);
        }
        let mut decoder = resting(config, true, 0);
        let (stopped, text) = fed(&mut decoder, ids);
        assert_eq!(stopped, Some(ids.len() - 1));
        assert_eq!(text, "<|close|> �");
        assert_eq!(decoder.matched_stop(), Some("�"));
        assert_eq!(decoder.tokens_resolved(), 2);
    }
}

#[test]
fn a_possible_close_releases_its_bytes_on_their_own_steps() {
    for stop in ["<", "Hi", "Hello"] {
        let config = StopSequenceConfig::default().with_stop_sequence(stop);
        let mut decoder = resting(config, true, 0);
        assert_eq!(fed(&mut decoder, &[5009]), (None, "Hi<".into()), "{stop}");
        assert_eq!(fed(&mut decoder, &[5000]), (None, " <|close|>".into()));
        assert_eq!(decoder.finish().expect("end"), SequenceDecoderOutput::Held);
    }
}

#[test]
fn an_incomplete_opener_is_answer_text_at_the_end_of_the_stream() {
    for (stop, min_tokens, text, matched) in [
        ("<", 0, "Hi", Some("<")),
        ("<", 1, "Hi<", None),
        ("i<", 0, "H", Some("i<")),
        ("i<more", 0, "Hi<", None),
    ] {
        let config = StopSequenceConfig::default().with_stop_sequence(stop);
        let mut decoder = resting(config, false, min_tokens);
        let mut out = String::new();
        decoder.process_token_into(5009, &mut out).expect("token");
        let step = decoder.finish_into(&mut out).expect("end");
        assert_eq!(out, text, "{stop} at {min_tokens}");
        assert_eq!(step.stopped(), matched.is_some());
        assert_eq!(decoder.matched_stop(), matched);
        decoder.reset();
        let (_, mut flushed) = fed(&mut decoder, &[5009]);
        decoder.flush_into(&mut flushed);
        assert_eq!(flushed, "Hi<");
    }
}

#[test]
fn only_a_match_ending_past_the_minimum_can_stop_the_stream() {
    for (min_tokens, ids, expected, matched) in [
        (0, &[5008, 2][..], "", "<"),
        (1, &[5008, 2, 1], "< world ", "Hello"),
        (1, &[5005, 2, 1], "� world ", "Hello"),
        (1, &[5005, 5005, 2, 1], "� ", "�"),
        (1, &[1, 2, 1], "", "Hello world"),
        (2, &[1, 2, 1], "Hello world ", "Hello"),
    ] {
        let config = StopSequenceConfig::default()
            .with_stop_sequence("<")
            .with_stop_sequence("�")
            .with_stop_sequence("Hello")
            .with_stop_sequence("Hello world");
        let mut decoder = resting(config, false, min_tokens);
        for _ in 0..2 {
            let (at, text) = fed(&mut decoder, ids);
            assert!(at.is_some(), "no stop at {min_tokens} for {ids:?}");
            assert_eq!(text, expected);
            assert_eq!(decoder.matched_stop(), Some(matched));
            decoder.reset();
        }
    }
}

#[test]
fn a_character_held_across_byte_tokens_belongs_to_the_token_of_its_last_byte() {
    use crate::byte_level::tests::{byte_level_tokenizer, byte_token};

    let hf = byte_level_tokenizer();
    let id = |token: &str| hf.token_to_id(token).expect("vocabulary token");
    let byte = |byte| id(&byte_token(byte));
    // U+FFFD in three byte tokens, each of which alone also spells it.
    let fffd = [byte(0xEF), byte(0xBF), byte(0xBD), byte(b'x')];
    // A space whole in the token that starts the character after it.
    let space = [id("Ġà"), byte(0xA4), byte(0xBE), byte(b'x')];
    let tokenizer = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf.clone()));
    for (ids, stop, min_tokens, stopped, text, resolved) in [
        (fffd, "�", 0, Some(3), "", 3),
        (fffd, "�", 1, Some(3), "", 3),
        (fffd, "�", 2, Some(3), "", 3),
        (fffd, "�", 3, None, "�x", 4),
        (space, " ", 0, Some(2), "", 1),
        (space, " ", 1, None, " ाx", 4),
    ] {
        let config = StopSequenceConfig::default().with_stop_sequence(stop);
        let mut decoder = StopSequenceDecoder::new(tokenizer.clone(), config, false);
        let (open, close) = ("<think>".into(), "</think>".into());
        decoder.rest_string_stops_in(open, close, false, min_tokens, None);
        let fed = fed(&mut decoder, &ids);
        assert_eq!(fed, (stopped, text.into()), "{stop:?} after {min_tokens}");
        assert_eq!(decoder.tokens_resolved(), resolved, "{stop:?}");
    }
}

fn scoped_decoder(
    tokenizer: Arc<dyn crate::TokenizerTrait>,
    config: StopSequenceConfig,
    floor: u32,
) -> StopSequenceDecoder {
    let mut decoder = StopSequenceDecoder::new(tokenizer, config, true);
    decoder.rest_string_stops_in("<think>".into(), "</think>".into(), false, floor, None);
    decoder
}

#[test]
fn an_incomplete_suffix_cannot_move_a_stop_past_min_tokens() {
    use crate::byte_level::tests::{byte_level_tokenizer, byte_token, SPECIAL};

    let hf = byte_level_tokenizer();
    let id = |token: &str| hf.token_to_id(token).expect("vocabulary token");
    let byte = |byte| id(&byte_token(byte));
    let literal = id("ï¿½");
    let [lead, middle, last] = [0xEF, 0xBF, 0xBD].map(byte);
    let hidden = id(SPECIAL);
    let stop_id = byte(b'!');
    let cut = byte(0xC3);
    let tokenizer = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf.clone()));
    for (ids, floor, text, matched, resolved) in [
        (&[literal, cut][..], 1, "�", None, 2),
        (&[literal, cut], 0, "", Some("�"), 1),
        (&[literal, byte(0xE2), byte(0x82), stop_id], 1, "�", None, 4),
        (&[literal, literal, cut], 1, "�", Some("�"), 2),
        (&[lead, middle, last, cut], 2, "", Some("�"), 3),
        (&[lead, middle, last, cut], 3, "�", None, 4),
        (
            &[lead, hidden, middle, hidden, last, cut],
            4,
            "",
            Some("�"),
            5,
        ),
        (
            &[lead, middle, last, lead, middle, last, cut],
            5,
            "�",
            Some("�"),
            6,
        ),
    ] {
        let config = StopSequenceConfig::default()
            .with_stop_sequence("�")
            .with_stop_token(stop_id);
        let mut decoder = scoped_decoder(tokenizer.clone(), config, floor);
        for flush in [false, true] {
            decoder.reset();
            let (_, mut output) = fed(&mut decoder, ids);
            if flush {
                decoder.flush_into(&mut output);
            }
            decoder.finish_into(&mut output).expect("end");
            assert_eq!(output, text, "{ids:?} at {floor}");
            assert_eq!(decoder.matched_stop(), matched, "{ids:?} at {floor}");
            assert_eq!(decoder.tokens_resolved(), resolved, "{ids:?} at {floor}");
        }
    }
}

fn window_tokenizer(decoder: serde_json::Value) -> Arc<HuggingFaceTokenizer> {
    let definition = json!({
        "version": "1.0",
        "model": {"type":"WordLevel", "unk_token":"[UNK]", "vocab":{
            "[UNK]":0, "x":1, "�":2, "[EOS]":3, "<0xEF>":4, "<0xBF>":5, "<0xBD>":6,
            "<0xC3>":7, "<0xA9>":8, "<0x20>":9, " �":10
        }},
        "added_tokens": [{
            "id":3, "content":"[EOS]", "special":true, "single_word":false,
            "lstrip":false, "rstrip":false, "normalized":false
        }],
        "decoder": decoder
    });
    let native = tokenizers::Tokenizer::from_bytes(definition.to_string()).expect("vocabulary");
    Arc::new(HuggingFaceTokenizer::from_tokenizer(native))
}

#[test]
fn a_leading_space_is_stripped_only_at_the_start_of_the_decode_window() {
    let tokenizer = window_tokenizer(json!({
        "type": "Sequence", "decoders": [
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]
    }));
    for (ids, text) in [
        (&[9, 1][..], ""),
        (&[10, 1], "�"),
        (&[7, 8, 10, 1], "é �"),
        (&[7, 8, 8, 10, 1], "é� �"),
    ] {
        let config = StopSequenceConfig::default().with_stop_sequence("x");
        let mut decoder = scoped_decoder(tokenizer.clone(), config, (ids.len() - 1) as u32);
        assert_eq!(fed(&mut decoder, ids), (Some(ids.len() - 1), text.into()));
        assert_eq!(decoder.tokens_resolved(), ids.len(), "{ids:?}");
    }
}

#[test]
fn a_byte_fallback_rewrite_cannot_move_the_emitted_prefix_across_min_tokens() {
    use crate::decode_activity::thread_decode_activity_stats;

    let tokenizer = window_tokenizer(json!({
        "type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]
    }));
    for (ids, floor, stop, text, matched, through) in [
        (&[7, 8, 8, 1][..], 3, "x", "é�", true, 4),
        (&[7, 8, 8, 1], 3, "�x", "é", true, 4),
        (&[7, 8, 8, 1], 2, "�", "é", true, 3),
        (&[7, 8, 8, 1], 3, "�", "é�x", false, 4),
        (&[7, 8, 8, 3, 8, 1], 4, "�", "é�", true, 5),
        (&[7, 8, 3, 8, 3, 1], 5, "x", "é�", true, 6),
        (&[7, 8, 8, 8, 8, 1], 5, "x", "é���", true, 6),
        (&[7, 8, 8, 8, 8, 8, 1], 6, "x", "é����", true, 7),
        (&[4, 5, 6, 7, 8, 8, 1], 6, "x", "�é�", true, 7),
        (&[7, 7, 7, 7, 2, 1], 5, "x", "�����", true, 6),
        (&[2, 8, 7, 8, 8, 1], 5, "x", "�����", true, 6),
        (&[2, 7, 7, 7, 8, 1], 5, "�", "�����x", false, 6),
        (&[2, 8, 7, 8, 7, 8, 1], 6, "x", "������", true, 7),
        (&[7, 8, 8], 2, "�", "é", true, 3),
        (&[7, 8, 8, 7], 3, "�", "é�", false, 4),
    ] {
        let config = StopSequenceConfig::default().with_stop_sequence(stop);
        let mut decoder = scoped_decoder(tokenizer.clone(), config, floor);
        let before = thread_decode_activity_stats()[0].prefix_mismatches;
        let (_, mut output) = fed(&mut decoder, ids);
        decoder.finish_into(&mut output).expect("end");
        assert_eq!(output, text, "{ids:?} at {floor}");
        assert_eq!(decoder.matched_stop(), matched.then_some(stop), "{ids:?}");
        assert_eq!(decoder.tokens_resolved(), through, "{ids:?} at {floor}");
        assert_eq!(
            thread_decode_activity_stats()[0].prefix_mismatches - before,
            u64::from(decoder.prefix_mismatches()),
            "{ids:?}"
        );
    }
}

#[test]
fn held_windows_keep_the_token_floor_with_linear_decode_work() {
    use crate::huggingface::rendered_ids;

    const RUN: usize = 4096;
    for (decoder, gap) in [
        (
            json!({"type":"WordPiece", "prefix":"##", "cleanup":false}),
            " ",
        ),
        (
            json!({"type":"Sequence", "decoders":[{"type":"ByteFallback"}, {"type":"Fuse"}]}),
            "",
        ),
    ] {
        let tokenizer = window_tokenizer(decoder);
        if gap.is_empty() {
            let ids = [7, 8, 4, 5, 6, 4, 3, 5, 6, 4];
            for (floor, matched, text, through) in [
                (4, Some("�"), "é", 5),
                (5, Some("�"), "é�", 9),
                (8, Some("�"), "é�", 9),
                (9, None, "é��", 10),
            ] {
                let config = StopSequenceConfig::default().with_stop_sequence("�");
                let mut decoder = scoped_decoder(tokenizer.clone(), config, floor);
                let (_, mut output) = fed(&mut decoder, &ids);
                decoder.finish_into(&mut output).expect("end");
                assert_eq!(decoder.matched_stop(), matched, "floor {floor}");
                assert_eq!(output, text, "floor {floor}");
                assert_eq!(decoder.tokens_resolved(), through, "floor {floor}");
            }
        }
        for run in [&[2][..], &[3, 2], &[3]] {
            let mut ids = vec![1];
            ids.extend(run.iter().copied().cycle().take(RUN));
            ids.push(1);
            let config = StopSequenceConfig::default().with_stop_sequence("�");
            let mut decoder = scoped_decoder(tokenizer.clone(), config, RUN as u32);
            let before = rendered_ids();
            let (_, text) = fed(&mut decoder, &ids);
            let work = rendered_ids() - before;
            assert!(
                work > 0 && work <= 8 * ids.len() as u64,
                "{run:?} rendered {work} ids"
            );
            if run.contains(&2) {
                let earlier = format!("{gap}�").repeat(RUN / run.len() - 1);
                assert_eq!(text, format!("x{earlier}{gap}"));
                assert_eq!(decoder.tokens_resolved(), RUN + 1);
                assert_eq!(decoder.matched_stop(), Some("�"));
            } else {
                assert_eq!(text, format!("x{gap}x"));
                assert_eq!(decoder.tokens_resolved(), ids.len());
                assert_eq!(decoder.matched_stop(), None);
            }
        }
    }
}

#[test]
fn a_valid_split_character_does_not_warn_while_matching_stops() {
    use tracing::{span, subscriber, Event, Level, Metadata, Subscriber};

    struct NoWarnings;
    impl Subscriber for NoWarnings {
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
            assert_ne!(*event.metadata().level(), Level::WARN, "{event:?}");
        }
    }

    let dir = tempfile::tempdir().expect("vocabulary directory");
    let path = dir.path().join("tiktoken.model");
    std::fs::write(&path, "ww== 0\nqQ== 1\n77+9 2\n").expect("byte vocabulary");
    let tokenizer = Arc::new(crate::TiktokenTokenizer::from_file(&path).expect("tiktoken"));
    let _guard = subscriber::set_default(NoWarnings);
    for (ids, expected) in [(&[0, 1][..], ""), (&[2, 0, 1], "�")] {
        let config = StopSequenceConfig::default().with_stop_sequence("é");
        let mut decoder = scoped_decoder(tokenizer.clone(), config, 1);
        assert_eq!(
            fed(&mut decoder, ids),
            (Some(ids.len() - 1), expected.into())
        );
        assert_eq!(decoder.tokens_resolved(), ids.len());
    }
}

#[test]
fn a_stop_token_ends_the_stream_where_the_string_stops_rest() {
    for (stop_id, at, expected) in [
        (5004, 0, ""),
        (2, 2, "<|open|> Hello"),
        (5000, 3, "<|open|> Hello world"),
    ] {
        let config = StopSequenceConfig::default()
            .with_stop_sequence("Hello")
            .with_stop_token(stop_id);
        let mut decoder = resting(config, false, 0);
        let (stopped, text) = fed(&mut decoder, &[5004, 1, 2, 5000]);
        assert_eq!(stopped, Some(at));
        assert_eq!(decoder.tokens_read(), at + 1);
        assert_eq!(text, expected);
        assert_eq!(decoder.matched_stop(), None);
    }
}
