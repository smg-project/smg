use super::*;

/// One row per decoder shape a review found: raw bytes score a token where the
/// decoder writes them as they are, or where a held release is exactly them.
#[tokio::test]
async fn raw_bytes_score_a_token_only_where_the_decoder_writes_them() {
    let (request, spec) = scoring_request(1);
    let replace = |pattern: &str, content: &str| json!({"type": "Replace", "pattern": {"String": pattern}, "content": content});
    let sequence = |decoders: serde_json::Value| json!({"type": "Sequence", "decoders": decoders});
    let fallback_then = |rule| sequence(json!([{"type": "ByteFallback"}, {"type": "Fuse"}, rule]));
    let byte_level_then = |rule| {
        sequence(json!([{
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
            "use_regex": true
        }, rule]))
    };
    let strip = json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
    let sentencepiece = sequence(json!([
        replace("▁", " "), {"type": "ByteFallback"}, {"type": "Fuse"}, strip
    ]));
    let split =
        json!({"▁Hello": 0, "<0xC3>": 1, "<0xA9>": 2, "▁there": 3, "<0xA8>": 4, "[UNK]": 5});
    let swallowed = json!({"a": 0, "�x": 1, "b": 2, "[UNK]": 3});
    let split_rows = vec![
        (-1.0, b"Hello".as_slice(), b"there".as_slice()),
        (-2.0, b"\xc3", b" there"),
        (-3.0, b"\xa9", b" there"),
    ];
    let mut failed = Vec::new();
    for (case, decoder, vocab, ids, candidate, text, expected) in [
        (
            "Metaspace ahead of ByteFallback",
            sequence(json!([
                {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
                {"type": "ByteFallback"}, {"type": "Fuse"}
            ])),
            split.clone(),
            vec![0, 1, 2],
            3,
            "Helloé",
            Some(split_rows.clone()),
        ),
        (
            "the sentencepiece chain",
            sentencepiece.clone(),
            split.clone(),
            vec![0, 1, 2],
            3,
            "Helloé",
            Some(split_rows),
        ),
        (
            "a byte held under the sentencepiece chain, unchosen",
            sentencepiece.clone(),
            split,
            vec![0, 1, 2],
            4,
            "Helloé",
            Some(vec![
                (-1.0, b"Hello".as_slice(), b"\xa8".as_slice()),
                (-2.0, b"\xc3", b"\xa8"),
                (-3.0, b"\xa9", b"\xa8"),
            ]),
        ),
        (
            "a marker the leading strip takes",
            sentencepiece,
            json!({"▁": 0, "x": 1, "▁there": 2, "[UNK]": 3}),
            vec![0, 0, 1],
            2,
            " x",
            Some(vec![
                (-2.0, b" ".as_slice(), b" there".as_slice()),
                (-3.0, b"x", b" there"),
            ]),
        ),
        (
            "a strip ahead of ByteFallback sees only real pieces",
            sequence(json!([
                {"type": "Strip", "content": "!", "start": 0, "stop": 1},
                {"type": "ByteFallback"}, {"type": "Fuse"}
            ])),
            json!({"Hello!": 0, "x!": 1, "y!": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "Hellox",
            Some(vec![
                (-1.0, b"Hello".as_slice(), b"y".as_slice()),
                (-2.0, b"x", b"y"),
            ]),
        ),
        (
            "a held byte joins an alternative before replacement",
            fallback_then(replace("è", "X")),
            json!({"<0xC3>": 0, "<0xA9>": 1, "<0xA8>": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "é",
            Some(vec![
                (-1.0, b"\xc3".as_slice(), b"\xa8".as_slice()),
                (-2.0, b"\xa9", b"X"),
            ]),
        ),
        (
            "a piece emptied ahead of a leading strip",
            sequence(json!([replace("x", ""), {"type": "Fuse"}, strip])),
            json!({"Hello": 0, "x": 1, " world": 2, "[UNK]": 3}),
            vec![0, 1, 2],
            2,
            "Hello world",
            Some(vec![
                (-1.0, b"Hello".as_slice(), b"world".as_slice()),
                (-3.0, b" world", b" world"),
            ]),
        ),
        (
            "a lone byte rewritten whole",
            fallback_then(replace("�", "…")),
            json!({"a": 0, "<0xE2>": 1, "[UNK]": 2}),
            vec![0, 1],
            1,
            "a…",
            Some(vec![
                (-1.0, b"a".as_slice(), "…".as_bytes()),
                (-2.0, "…".as_bytes(), "…".as_bytes()),
            ]),
        ),
        (
            "a rewrite of an emitted byte, sampled",
            fallback_then(replace("a�", "�")),
            swallowed.clone(),
            vec![0, 1],
            2,
            "ax",
            Some(vec![
                (-1.0, b"a".as_slice(), b"b".as_slice()),
                (-2.0, b"x", b"b"),
            ]),
        ),
        (
            "a rewrite of an emitted byte, unchosen",
            fallback_then(replace("a�", "�")),
            swallowed,
            vec![0, 2],
            1,
            "ab",
            Some(vec![
                (-1.0, b"a".as_slice(), "�x".as_bytes()),
                (-2.0, b"b", b"x"),
            ]),
        ),
        (
            "a character split ahead of a replacement",
            byte_level_then(replace("t", "�")),
            json!({"Ã": 0, "©": 1, "[UNK]": 2}),
            vec![0, 1],
            0,
            "é",
            Some(vec![
                (-1.0, b"\xc3".as_slice(), b"\xc3".as_slice()),
                (-2.0, b"\xa9", b"\xc3"),
            ]),
        ),
        (
            "a length cut ahead of a replacement",
            byte_level_then(replace("t", "�")),
            json!({"h": 0, "Ġà": 1, "[UNK]": 2}),
            vec![0, 1],
            0,
            "h ",
            None,
        ),
        (
            "a length cut through a replacement's first character",
            byte_level_then(replace(" x", "X")),
            json!({"h": 0, "Ġà": 1, "[UNK]": 2}),
            vec![0, 1],
            0,
            "h ",
            None,
        ),
        (
            "a held release a later replacement rewrites",
            sequence(json!([
                {"type": "ByteFallback"}, replace("a", ""), replace("b", "ab"), {"type": "Fuse"}
            ])),
            json!({"a": 0, "b": 1, "[UNK]": 2}),
            vec![0, 1],
            1,
            "ab",
            Some(vec![(-2.0, b"ab".as_slice(), b"ab".as_slice())]),
        ),
    ] {
        let tokenizer = hf_tokenizer(decoder, vocab);
        let choice = choice_with_alternative(&spec, tokenizer, ids, "length", candidate)
            .await
            .expect("a scored choice");
        let output = scored_output(choice, &request);
        let part = &output[0]["content"][0];
        let rows = part
            .get("logprobs")
            .and_then(|rows| rows.as_array())
            .map(|rows| {
                rows.iter()
                    .map(|row| {
                        let candidate = &row["top_logprobs"][0];
                        (
                            row["logprob"].clone(),
                            row["bytes"].clone(),
                            candidate["bytes"].clone(),
                        )
                    })
                    .collect::<Vec<_>>()
            });
        let expected = expected.map(|rows| {
            rows.into_iter()
                .map(|(logprob, sampled, candidate)| {
                    (json!(logprob), json!(sampled), json!(candidate))
                })
                .collect::<Vec<_>>()
        });
        if part["text"] != text || rows != expected {
            failed.push(format!("{case}: {}, {rows:?}", part["text"]));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Every piece boundary here splits an `é`, so the stream holds until its end.
#[tokio::test]
async fn split_characters_under_a_replacement_keep_decode_work_linear() {
    let inner = hf_tokenizer(
        json!({"type": "Sequence", "decoders": [
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
            {"type": "Replace", "pattern": {"String": "t"}, "content": "�"}
        ]}),
        json!({"Ã": 0, "©Ã": 1, "©": 2, "x": 3, "t": 4, "[UNK]": 5}),
    );
    let mut ids = vec![1; 4097];
    ids[0] = 0;
    ids[4096] = 2;
    let source = "é".repeat(4096);
    let sequence = Sequence::new_with_options(inner.clone(), true);
    let (_, _, windows) = token_boundaries(&ids, sequence, &source, source.len())
        .await
        .expect("boundaries");
    let windows = windows.prepare(&inner).await.expect("prepared");
    assert_eq!(
        windows.ranges.iter().map(|range| range.len()).max(),
        Some(2)
    );
    let (request, spec) = scoring_request(1);
    for candidate in [3, 4] {
        let counted = Arc::new(Counted {
            inner: inner.clone(),
            decoded: AtomicUsize::new(0),
            panic_outside: None,
        });
        let choice =
            choice_with_alternative(&spec, counted.clone(), ids.clone(), "length", candidate)
                .await
                .expect("a choice");
        let decoded = counted.decoded.load(Ordering::Relaxed);
        assert!(
            decoded <= 16 * ids.len(),
            "{decoded} IDs decoded for {candidate}"
        );
        let output = scored_output(choice, &request);
        let rows = output[0]["content"][0]["logprobs"]
            .as_array()
            .expect("every token scored");
        assert_eq!(rows.len(), ids.len());
        for position in [1, 2, 4096] {
            let whole =
                decode_at(inner.as_ref(), &ids[..position], candidate, true, &[]).expect("decode");
            let bytes = &rows[position]["top_logprobs"][0]["bytes"];
            assert_eq!(bytes, &json!(whole.as_bytes()), "{candidate} at {position}");
        }
    }
}
