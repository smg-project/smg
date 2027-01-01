use super::*;

fn byte_fallback_tokenizer() -> Arc<dyn Tokenizer> {
    let definition = serde_json::json!({
        "version":"1.0", "added_tokens":[],
        "model":{"type":"WordLevel", "unk_token":"[UNK]", "vocab":{
            "[UNK]":0, "<0x74>":1, "<0xC3>":2, "<0xA9>":3,
            "<0xF2>":4, " suffix":5
        }},
        "decoder":{"type":"Sequence", "decoders":[
            {"type":"ByteFallback"}, {"type":"Fuse"}
        ]}
    });
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), serde_json::to_vec(&definition).unwrap()).unwrap();
    Arc::new(llm_tokenizer::HuggingFaceTokenizer::from_file(file.path().to_str().unwrap()).unwrap())
}

fn choice_decoder(tokenizer: &Arc<dyn Tokenizer>, stop: &str) -> Option<StopSequenceDecoder> {
    RequestStops::new(Some(tokenizer), &[stop.into()], true)
        .unwrap()
        .map(|stops| stops.decoder())
}

#[test]
fn byte_fallback_stop_observation_honors_min_tokens() {
    for cached in [false, true] {
        let native = byte_fallback_tokenizer();
        let tokenizer: Arc<dyn Tokenizer> = if cached {
            Arc::new(llm_tokenizer::CachedTokenizer::new(
                native,
                llm_tokenizer::CacheConfig::default(),
            ))
        } else {
            native
        };
        // "t" ends inside min_tokens. Closing the byte run later must
        // not make that old stop eligible.
        let decoder = choice_decoder(&tokenizer, "t");
        let mut matcher = StopMatcher::new(decoder, 1);
        assert_eq!(
            matcher.feed(&[1, 2, 3, 5]).unwrap(),
            None,
            "cached={cached}"
        );

        let decoder = choice_decoder(&tokenizer, "té");
        let mut matcher = StopMatcher::new(decoder, 1);
        assert_eq!(matcher.feed(&[1, 2]).unwrap(), None);
        assert_eq!(matcher.feed(&[3]).unwrap(), Some("té".into()));
    }
}

#[test]
fn byte_fallback_invalid_byte_after_a_character_does_not_fail_stop_observation() {
    for cached in [false, true] {
        let native = byte_fallback_tokenizer();
        let tokenizer: Arc<dyn Tokenizer> = if cached {
            Arc::new(llm_tokenizer::CachedTokenizer::new(
                native,
                llm_tokenizer::CacheConfig::default(),
            ))
        } else {
            native
        };
        for (stop, expected) in [
            ("t", None),
            ("é", Some("é".to_string())),
            ("suffix", Some("suffix".to_string())),
            ("\u{FFFD} suf", Some("\u{FFFD} suf".to_string())),
        ] {
            let decoder = choice_decoder(&tokenizer, stop);
            let mut matcher = StopMatcher::new(decoder, 0);
            let mut matched = None;
            for &id in &[2, 3, 4, 5] {
                matched = matcher.feed(&[id]).unwrap();
                if matched.is_some() {
                    break;
                }
            }
            assert_eq!(matched, expected, "stop {stop:?} cached={cached}");
        }
    }
}

#[test]
fn empty_stop_strings_without_tokenizer_return_none_and_non_empty_fails() {
    for empty_stops in [
        Vec::<String>::new(),
        vec![String::new()],
        vec![String::new(), String::new()],
    ] {
        assert!(
            RequestStops::new(None, &empty_stops, true)
                .expect("empty stop lists need no tokenizer")
                .is_none(),
            "without tokenizer: {empty_stops:?}"
        );
    }

    for needs_tokenizer in [
        vec!["stop".to_string()],
        vec![String::new(), "stop".to_string()],
    ] {
        let err = RequestStops::new(None, &needs_tokenizer, true)
            .err()
            .expect("non-empty stop without tokenizer must fail");
        assert_eq!(
            err.code(),
            tonic::Code::FailedPrecondition,
            "{needs_tokenizer:?}"
        );
    }
}

#[test]
fn empty_stop_strings_with_tokenizer_return_none_without_building_decoder() {
    let tokenizer = byte_fallback_tokenizer();

    for empty_stops in [
        Vec::<String>::new(),
        vec![String::new()],
        vec![String::new(), String::new()],
    ] {
        let built = RequestStops::new(Some(&tokenizer), &empty_stops, true)
            .expect("empty stop lists succeed with tokenizer");
        assert!(built.is_none(), "with tokenizer: {empty_stops:?}");
        assert_eq!(
            rule_builds(&empty_stops),
            0,
            "empty stop lists must not build stop rules: {empty_stops:?}"
        );

        let mut matcher = StopMatcher::new(built.map(|s| s.decoder()), 0);
        assert!(matcher.decoder.is_none());
        assert_eq!(matcher.feed(&[1, 2, 3, 5]).unwrap(), None);
        assert_eq!(matcher.generated, 4);
    }
}

#[test]
fn mixed_empty_and_non_empty_stop_strings_match_identically() {
    let tokenizer = byte_fallback_tokenizer();

    for (plain, mixed, min_tokens, tokens, expected) in [
        (
            vec!["é".to_string()],
            vec![String::new(), "é".to_string(), String::new()],
            0,
            &[2u32, 3, 4, 5][..],
            Some("é".to_string()),
        ),
        (
            vec!["té".to_string()],
            vec![String::new(), "té".to_string()],
            1,
            &[1u32, 2, 3][..],
            Some("té".to_string()),
        ),
        (
            vec!["t".to_string()],
            vec!["t".to_string(), String::new()],
            1,
            &[1u32, 2, 3, 5][..],
            None,
        ),
    ] {
        let plain_decoder = RequestStops::new(Some(&tokenizer), &plain, true)
            .unwrap()
            .map(|s| s.decoder());
        let mixed_decoder = RequestStops::new(Some(&tokenizer), &mixed, true)
            .unwrap()
            .map(|s| s.decoder());
        assert!(mixed_decoder.is_some(), "mixed={mixed:?}");

        let mut plain_matcher = StopMatcher::new(plain_decoder, min_tokens);
        let mut mixed_matcher = StopMatcher::new(mixed_decoder, min_tokens);
        let mut plain_steps = Vec::new();
        let mut mixed_steps = Vec::new();
        for &id in tokens {
            plain_steps.push(plain_matcher.feed(&[id]).unwrap());
            mixed_steps.push(mixed_matcher.feed(&[id]).unwrap());
        }
        assert_eq!(mixed_steps, plain_steps, "mixed={mixed:?}");
        assert_eq!(
            mixed_steps.into_iter().flatten().next(),
            expected,
            "mixed={mixed:?}"
        );
    }
}
