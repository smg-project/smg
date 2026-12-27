use std::sync::Arc;

use serde_json::json;

use super::origin_decoder;
use crate::{
    stop::StopContext, HuggingFaceTokenizer, SequenceDecoderOutput, SequenceDecoderStep,
    StopSequenceConfig, StopSequenceDecoder,
};

fn resting(config: StopSequenceConfig, inside: bool, min_tokens: u32) -> StopSequenceDecoder {
    let mut decoder = origin_decoder(config);
    let (open, close) = ("<|open|>".into(), "<|close|>".into());
    decoder.rest_string_stops_in(open, close, inside, min_tokens, None);
    decoder
}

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
fn a_delayed_stop_counts_at_the_token_that_released_it() {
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
        // A stop ID's finish releases the held text at the last decoded token.
        let released_at = if stop_id { 2 } else { ids.len() };
        assert_eq!(decoder.tokens_resolved(), released_at, "{ids:?}");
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

/// A parser whose thought ends at `o Hi`, as another format's may end at a tool call.
struct EndsAtHi([Arc<str>; 1]);

impl StopContext for EndsAtHi {
    fn advance(&mut self, text: &str) -> anyhow::Result<Option<bool>> {
        let ended = text.ends_with(&*self.0[0]).then_some(false);
        Ok(text.ends_with("<|open|>").then_some(true).or(ended))
    }

    fn reset(&mut self) {}

    fn ends(&self) -> &[Arc<str>] {
        &self.0
    }
}

#[test]
fn a_thought_ends_at_a_marker_its_parser_names_and_text_after_it_can_stop() {
    // The marker spans two tokens. The second stop begins in the token that completes it, the
    // third in a close after it. The last two follow an opener, in that token or its own.
    for (stop, ids, stopped) in [
        ("Hello", &[1, 5009, 2, 1][..], (Some(3), "Hello Hi< world ")),
        ("! world", &[1, 5010, 2], (Some(2), "Hello Hi")),
        ("<|c", &[1, 5012], (Some(1), "Hello Hi")),
        ("Hello", &[1, 5011], (None, "Hello Hi<|open|>Hello")),
        (
            "Hello",
            &[1, 5009, 5004, 1],
            (None, "Hello Hi< <|open|> Hello"),
        ),
    ] {
        let config = StopSequenceConfig::default().with_stop_sequence(stop);
        let mut decoder = origin_decoder(config);
        let (open, close) = ("<|open|>".into(), "<|close|>".into());
        let context = EndsAtHi(["o Hi".into()]);
        decoder.rest_string_stops_in(open, close, true, 0, Some(Box::new(context)));
        let (at, text) = fed(&mut decoder, ids);
        assert_eq!((at, text.as_str()), stopped, "{stop:?}");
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
        (1, &[5005, 2, 1], "", "�"),
        (3, &[5005, 5005, 2, 1], "� � world ", "Hello"),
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

fn scoped_decoder(
    tokenizer: Arc<dyn crate::TokenizerTrait>,
    config: StopSequenceConfig,
    floor: u32,
) -> StopSequenceDecoder {
    let mut decoder = StopSequenceDecoder::new(tokenizer, config, true);
    decoder.rest_string_stops_in("<think>".into(), "</think>".into(), false, floor, None);
    decoder
}

fn window_vocabulary(decoder: serde_json::Value) -> tokenizers::Tokenizer {
    let definition = json!({
        "version": "1.0",
        "model": {"type":"WordLevel", "unk_token":"[UNK]", "vocab":{
            "[UNK]":0, "x":1, "�":2, "[EOS]":3, "<0xEF>":4, "<0xBF>":5, "<0xBD>":6,
            "<0xC3>":7, "<0xA9>":8, "<0x20>":9, " �":10, "a":11, "b":12
        }},
        "added_tokens": [{
            "id":3, "content":"[EOS]", "special":true, "single_word":false,
            "lstrip":false, "rstrip":false, "normalized":false
        }],
        "decoder": decoder
    });
    tokenizers::Tokenizer::from_bytes(definition.to_string()).expect("vocabulary")
}

fn window_tokenizer(decoder: serde_json::Value) -> Arc<dyn crate::TokenizerTrait> {
    Arc::new(HuggingFaceTokenizer::from_tokenizer(window_vocabulary(
        decoder,
    )))
}

fn released(
    tokenizer: &Arc<dyn crate::TokenizerTrait>,
    ids: &[u32],
) -> (String, Vec<(usize, usize)>) {
    let mut sequence = crate::sequence::Sequence::new_with_options(tokenizer.clone(), true);
    let (mut text, mut ends) = (String::new(), Vec::new());
    for (at, &id) in ids.iter().enumerate() {
        sequence.append_token_into(id, &mut text).expect("token");
        ends.push((text.len(), at + 1));
    }
    text.push_str(&sequence.finish().expect("end"));
    ends.push((text.len(), ids.len()));
    (text, ends)
}

#[test]
fn a_stop_counts_at_the_token_whose_step_released_its_last_character() {
    use crate::{
        byte_level::tests::{byte_level_tokenizer, byte_token, SPECIAL},
        CacheConfig, CachedTokenizer,
    };

    let hf = byte_level_tokenizer();
    let id = |token: &str| hf.token_to_id(token).expect("vocabulary token");
    let byte = |byte| id(&byte_token(byte));
    let byte_level: Arc<dyn crate::TokenizerTrait> =
        Arc::new(HuggingFaceTokenizer::from_tokenizer(hf.clone()));
    let replace = |from, to| json!({"type":"Replace", "pattern":{"String":from}, "content":to});
    let [fallback, fuse] = [json!({"type":"ByteFallback"}), json!({"type":"Fuse"})];
    let chain = |stages: Vec<serde_json::Value>| {
        window_tokenizer(json!({"type":"Sequence", "decoders":stages}))
    };
    let plain = chain(vec![fallback.clone(), fuse.clone()]);
    let strip = json!({"type":"Strip", "content":" ", "start":1, "stop":0});
    let fffd = [byte(0xEF), byte(0xBF), byte(0xBD)];
    let cases: Vec<(Arc<dyn crate::TokenizerTrait>, Vec<u32>, &str)> = vec![
        (byte_level.clone(), [&fffd[..], &[byte(b'x')]].concat(), "�"),
        (
            byte_level.clone(),
            vec![id("Ġà"), byte(0xA4), byte(0xBE), byte(b'x')],
            " ",
        ),
        (byte_level.clone(), vec![id("ï¿½"), byte(0xC3)], "�"),
        (
            byte_level.clone(),
            vec![id("ï¿½"), id("ï¿½"), byte(0xC3)],
            "�",
        ),
        (
            byte_level.clone(),
            [&fffd[..], &[id(SPECIAL)], &fffd[..], &[byte(0xC3)]].concat(),
            "�",
        ),
        (
            byte_level,
            vec![id("ï¿½"), byte(0xE2), byte(0x82), byte(b'!')],
            "�",
        ),
        (plain.clone(), vec![7, 8, 8, 1], "�"),
        (plain.clone(), vec![7, 8, 8, 3, 8, 1], "�"),
        (plain.clone(), vec![2, 7, 7, 7, 8, 1], "�"),
        (plain.clone(), vec![7, 8, 4, 5, 6, 4, 3, 5, 6, 4], "�"),
        (plain, vec![2, 8, 7, 8, 7, 8, 1], "x"),
        (
            chain(vec![fuse.clone(), replace("ab", "")]),
            vec![11, 12, 12],
            "b",
        ),
        (
            chain(vec![fallback.clone(), fuse.clone(), replace(" ", "ok�")]),
            vec![1, 9, 7, 8],
            "ok",
        ),
        (
            chain(vec![fallback.clone(), fuse.clone(), replace(" ", "ok")]),
            vec![9, 8, 8, 8, 8],
            "ok�",
        ),
        (
            chain(vec![fallback.clone(), fuse.clone(), replace("��", "")]),
            vec![10, 7, 3, 8],
            "�",
        ),
        (
            chain(vec![fallback.clone(), fuse.clone(), replace("x�", "ok�")]),
            vec![1, 2, 1],
            "ok",
        ),
        (
            chain(vec![
                replace(" �", "<0xC3>"),
                fallback.clone(),
                fuse.clone(),
            ]),
            vec![1, 10, 3, 8, 1],
            "é",
        ),
        (
            chain(vec![
                replace("<0xC3>", "ok�"),
                fallback.clone(),
                fuse.clone(),
            ]),
            vec![1, 7, 1],
            "�",
        ),
        (
            chain(vec![fallback, fuse, strip]),
            vec![7, 8, 8, 10, 1],
            "x",
        ),
        (
            window_tokenizer(json!({"type":"WordPiece", "prefix":"##", "cleanup":false})),
            vec![1, 2, 3, 2, 1],
            "�",
        ),
    ];
    let mut wrong = Vec::new();
    for (tokenizer, ids, stop) in cases {
        let (text, ends) = released(&tokenizer, &ids);
        let cached: Arc<dyn crate::TokenizerTrait> = Arc::new(CachedTokenizer::new(
            tokenizer.clone(),
            CacheConfig::default(),
        ));
        for floor in 0..=ids.len() {
            let ignored = ends
                .iter()
                .filter(|&&(_, token)| token <= floor)
                .map(|&(end, _)| end);
            let ignored = ignored.max().unwrap_or(0);
            let stop_end = (0..text.len())
                .filter(|&at| text.is_char_boundary(at) && text[at..].starts_with(stop))
                .find(|&at| at + stop.len() > ignored);
            let expected = match stop_end {
                Some(at) => {
                    let token = ends.iter().find(|&&(end, _)| end >= at + stop.len());
                    (
                        &text[..at],
                        Some(stop),
                        token.map_or(ids.len(), |&(_, token)| token),
                    )
                }
                None => (text.as_str(), None, ids.len()),
            };
            for tokenizer in [&tokenizer, &cached] {
                let config = StopSequenceConfig::default().with_stop_sequence(stop);
                let mut decoder = scoped_decoder(tokenizer.clone(), config, floor as u32);
                let (_, mut output) = fed(&mut decoder, &ids);
                decoder.finish_into(&mut output).expect("end");
                let actual = (
                    output.as_str(),
                    decoder.matched_stop(),
                    decoder.tokens_resolved(),
                );
                if actual != expected {
                    wrong.push(format!(
                        "{ids:?} {stop:?} after {floor}: {actual:?}, not {expected:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

fn warnings_during(run: impl FnOnce()) -> Vec<String> {
    use std::sync::Mutex;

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

    let warnings = Arc::new(Mutex::new(Vec::new()));
    subscriber::with_default(Warnings(warnings.clone()), run);
    let mut events = warnings.lock().expect("warnings");
    std::mem::take(&mut *events)
}

#[test]
fn a_marker_must_survive_the_streams_special_token_policy() {
    let tokenizer = window_tokenizer(json!({"type":"Fuse"}));
    for (skip, markers, preserved) in [
        (false, ["x", "[EOS]"], true),
        (true, ["x", "[EOS]"], false),
        (true, ["[EOS]", "x"], false),
        (true, ["x", "�"], true),
        (false, ["x", "missing"], false),
    ] {
        let config = StopSequenceConfig::default().with_stop_sequence("x");
        let decoder = StopSequenceDecoder::new(tokenizer.clone(), config, skip);
        assert_eq!(
            decoder.preserved_string_stops(&markers).is_some(),
            preserved,
            "{markers:?} skip={skip}"
        );
    }
}

#[test]
fn only_a_failed_stop_check_warns_once_without_the_stop_text() {
    use tokenizers::models::wordlevel::WordLevel;

    use crate::{MockTokenizer, TokenizerTrait};

    let empty = tokenizers::Tokenizer::new(WordLevel::default());
    let broken: Arc<dyn TokenizerTrait> = Arc::new(HuggingFaceTokenizer::from_tokenizer(empty));
    let mock: Arc<dyn TokenizerTrait> = Arc::new(MockTokenizer::new());
    for (tokenizer, stop, skip, preserved, warnings) in [
        (broken.clone(), "private-stop", true, false, 1),
        (broken, "private-stop", false, true, 0),
        (mock.clone(), "<eos>", true, false, 0),
        (mock, "Hello", true, true, 0),
    ] {
        let config = StopSequenceConfig::default()
            .with_stop_sequence(stop)
            .with_stop_sequence("world");
        let decoder = StopSequenceDecoder::new(tokenizer, config, skip);
        let events = warnings_during(|| {
            assert_eq!(decoder.preserved_string_stops(&[]).is_some(), preserved);
        });
        assert_eq!(events.len(), warnings, "{stop} skip={skip}");
        assert!(events.iter().all(|event| !event.contains(stop)));
    }
}

#[test]
fn a_valid_split_character_does_not_warn_while_matching_stops() {
    let dir = tempfile::tempdir().expect("vocabulary directory");
    let path = dir.path().join("tiktoken.model");
    std::fs::write(&path, "ww== 0\nqQ== 1\n77+9 2\n").expect("byte vocabulary");
    let tokenizer = Arc::new(crate::TiktokenTokenizer::from_file(&path).expect("tiktoken"));
    for (ids, expected) in [(&[0, 1][..], ""), (&[2, 0, 1], "�")] {
        let config = StopSequenceConfig::default().with_stop_sequence("é");
        let mut decoder = scoped_decoder(tokenizer.clone(), config, 1);
        let warnings = warnings_during(|| {
            assert_eq!(
                fed(&mut decoder, ids),
                (Some(ids.len() - 1), expected.into())
            );
        });
        assert!(warnings.is_empty(), "{warnings:?}");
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
