use super::*;

// Measure every scoring step separately from the stop decoder's first read.
pub(super) async fn counted_choice(
    spec: &ChatResponseSpec,
    counted: &Arc<Counted>,
    ids: Vec<u32>,
    candidate: u32,
) -> ChatChoice {
    let scorer: Arc<dyn TokenizerTrait> = counted.clone();
    let complete = scored_completion(ids, "length", candidate);
    read_choice(spec, &counted.inner, &scorer, &complete)
        .await
        .expect("a scored choice")
}

/// A score covers the bytes that token adds at its position in the decoder chain.
#[tokio::test]
async fn raw_bytes_score_a_token_only_where_the_decoder_writes_them() {
    let (request, spec) = scoring_request(1);
    let replace = |pattern: &str, content: &str| json!({"type": "Replace", "pattern": {"String": pattern}, "content": content});
    let regex = |pattern: &str, content: &str| json!({"type": "Replace", "pattern": {"Regex": pattern}, "content": content});
    let sequence = |decoders: serde_json::Value| json!({"type": "Sequence", "decoders": decoders});
    let fallback_then = |rule| sequence(json!([{"type": "ByteFallback"}, {"type": "Fuse"}, rule]));
    let byte_level_then = |rule| {
        sequence(json!([{
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
            "use_regex": true
        }, rule]))
    };
    let strip = json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
    let metaspace =
        json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true});
    let sentencepiece = sequence(json!([
        replace("▁", " "), {"type": "ByteFallback"}, {"type": "Fuse"}, strip
    ]));
    let split =
        json!({"▁Hello": 0, "<0xC3>": 1, "<0xA9>": 2, "▁there": 3, "<0xA8>": 4, "[UNK]": 5});
    let swallowed = json!({"a": 0, "�x": 1, "b": 2, "[UNK]": 3});
    let run =
        json!({"<0x68>": 0, "<0xC3>": 1, "<0xA9>": 2, "t": 3, "T": 4, "<0xA8>": 5, "[UNK]": 6});
    let rewritten = vec![
        (-1.0, b"h".as_slice(), b"T".as_slice()),
        (-2.0, b"\xc3", b"T"),
        (-3.0, b"\xa9", b"T"),
    ];
    let split_rows = vec![
        (-1.0, b"Hello".as_slice(), b"there".as_slice()),
        (-2.0, b"\xc3", b" there"),
        (-3.0, b"\xa9", b" there"),
    ];
    let unchanged_split = vec![
        (-1.0, b"\xc3".as_slice(), b"\xa8".as_slice()),
        (-2.0, b"\xa9", b"\xa8"),
    ];
    let mut failed = Vec::new();
    for (case, decoder, vocab, ids, candidate, text, expected) in [
        (
            "Metaspace ahead of ByteFallback",
            sequence(json!([metaspace, {"type": "ByteFallback"}, {"type": "Fuse"}])),
            split.clone(),
            vec![0, 1, 2],
            3,
            "Helloé",
            Some(split_rows.clone()),
        ),
        (
            "a noninitial Metaspace marker separates a replacement",
            sequence(
                json!([metaspace, {"type": "ByteFallback"}, {"type": "Fuse"}, replace("ab", "X")]),
            ),
            json!({"�": 0, "a▁": 1, "c": 2, "b": 3, "[UNK]": 4}),
            vec![0, 1, 2],
            3,
            "�a c",
            Some(vec![
                (-1.0, "�".as_bytes(), b"b".as_slice()),
                (-2.0, b"a ", b"b"),
                (-3.0, b"c", b"b"),
            ]),
        ),
        (
            "a replacement gets the leading space before Strip",
            sequence(json!([{"type": "ByteFallback"}, {"type": "Fuse"}, replace(" ", "_"), strip])),
            json!({"x": 0, " world": 1, "[UNK]": 2}),
            vec![0, 0],
            1,
            "xx",
            Some(vec![
                (-1.0, b"x".as_slice(), b"_world".as_slice()),
                (-2.0, b"x", b"_world"),
            ]),
        ),
        (
            "Strip gets the leading space before a replacement",
            sequence(json!([{"type": "ByteFallback"}, {"type": "Fuse"}, strip, replace(" ", "_")])),
            json!({"x": 0, " world": 1, "[UNK]": 2}),
            vec![0, 0],
            1,
            "xx",
            Some(vec![
                (-1.0, b"x".as_slice(), b"world".as_slice()),
                (-2.0, b"x", b"_world"),
            ]),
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
            "a replacement interrupts a pending byte after a complete byte",
            fallback_then(replace("t", "T")),
            run.clone(),
            vec![0, 1, 2],
            3,
            "hé",
            Some(rewritten.clone()),
        ),
        (
            "a literal interrupts the same pending byte",
            fallback_then(replace("t", "T")),
            run.clone(),
            vec![0, 1, 2],
            4,
            "hé",
            Some(rewritten),
        ),
        (
            "a replacement completes a pending byte after a complete byte",
            fallback_then(replace("è", "X")),
            run,
            vec![0, 1, 7, 2],
            5,
            "hé",
            Some(vec![
                (-1.0, b"h".as_slice(), b"\xa8".as_slice()),
                (-2.0, b"\xc3", b"\xa8"),
                (-4.0, b"\xa9", b"X"),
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
            "a regex leaves the complete split character alone",
            byte_level_then(regex("t+", "X")),
            json!({"Ã": 0, "©": 1, "¨": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "é",
            Some(unchanged_split.clone()),
        ),
        (
            "a leading strip keeps the bytes of the split character behind it",
            byte_level_then(strip.clone()),
            json!({"ĠÃ": 0, "©": 1, "¨": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "é",
            Some(unchanged_split.clone()),
        ),
        (
            "a trailing strip leaves the bytes of a split character it does not match",
            byte_level_then(json!({"type": "Strip", "content": "!", "start": 0, "stop": 1})),
            json!({"Ã": 0, "©": 1, "¨": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "é",
            Some(unchanged_split.clone()),
        ),
        (
            "a match the next token cancels",
            fallback_then(regex("a$", "X")),
            json!({"a": 0, "b": 1, "c": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "Xab",
            Some(vec![
                (-1.0, b"X".as_slice(), b"c".as_slice()),
                (-2.0, b"ab", b"ac"),
            ]),
        ),
        (
            "a leading strip past a held byte run",
            fallback_then(strip.clone()),
            json!({"p": 0, "<0xEF>": 1, "<0xBF>": 2, "<0xBD>": 3, "t": 4, " there": 5, "[UNK]": 6}),
            vec![0, 1, 2, 3, 4],
            5,
            "p�t",
            Some(vec![
                (-1.0, b"p".as_slice(), b"there".as_slice()),
                (-2.0, b"\xef", b" there"),
                (-3.0, b"\xbf", b" there"),
                (-4.0, b"\xbd", b" there"),
                (-5.0, b"t", b" there"),
            ]),
        ),
        (
            "a regex rewrites only the prefix before a split character",
            byte_level_then(regex("t+", "X")),
            json!({"t": 0, "Ã": 1, "©": 2, "¨": 3, "[UNK]": 4}),
            vec![0, 1, 2],
            3,
            "Xé",
            Some(vec![
                (-1.0, b"X".as_slice(), b"\xa8".as_slice()),
                (-2.0, b"\xc3", b"\xa8"),
                (-3.0, b"\xa9", b"\xa8"),
            ]),
        ),
        (
            "a regex can mention the split character without matching it",
            byte_level_then(regex("^é+t$", "X")),
            json!({"Ã": 0, "©": 1, "¨": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "é",
            Some(unchanged_split),
        ),
        (
            "a regex sees each piece before Fuse",
            sequence(json!([
                {"type": "ByteFallback"}, regex("^a$", ""), regex("^b$", "ab"), {"type": "Fuse"}
            ])),
            json!({"a": 0, "b": 1, "[UNK]": 2}),
            vec![0, 1],
            1,
            "ab",
            Some(vec![(-2.0, b"ab".as_slice(), b"ab".as_slice())]),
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
            "a rewrite cannot hide a cut through the same token",
            byte_level_then(replace("a", "XY")),
            json!({"h": 0, "aà": 1, "[UNK]": 2}),
            vec![0, 1],
            0,
            "hXY",
            None,
        ),
        (
            "a rewritten character sharing only the first byte cannot split",
            fallback_then(replace("é", "ê")),
            json!({"<0xC3>": 0, "<0xA9>": 1, "x": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "ê",
            None,
        ),
        (
            "a rewrite following the continuation leaves the split intact",
            byte_level_then(replace("t", "X")),
            json!({"Ã": 0, "©t": 1, "x": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "éX",
            Some(vec![
                (-1.0, b"\xc3".as_slice(), b"x".as_slice()),
                (-2.0, b"\xa9X", b"x"),
            ]),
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
        (
            "a cut between tokens keeps the complete token before it",
            byte_level_then(replace("t", "�")),
            json!({"t": 0, "à": 1, "x": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "�",
            Some(vec![(-1.0, "�".as_bytes(), b"x".as_slice())]),
        ),
        (
            "a spelling ByteFallback reads as text ends the stream as the reader ends it",
            sequence(json!([replace("<0xc3>", "ok�"), {"type": "ByteFallback"}])),
            json!({"Hello": 0, "<0xc3>": 1, "x": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "Hellook�",
            Some(vec![
                (-1.0, b"Hello".as_slice(), b"x".as_slice()),
                (-2.0, "ok�".as_bytes(), b"x"),
            ]),
        ),
        (
            "a trailing strip takes the bytes of the token it strips",
            byte_level_then(json!({"type": "Strip", "content": "é", "start": 0, "stop": 1})),
            json!({"Ã": 0, "©": 1, "Ã©": 2, "x": 3, "[UNK]": 4}),
            vec![0, 1, 2],
            3,
            "é",
            Some(vec![
                (-1.0, b"\xc3".as_slice(), b"x".as_slice()),
                (-2.0, b"\xa9", b"x"),
            ]),
        ),
        (
            "an append restores what a trailing strip took",
            byte_level_then(json!({"type": "Strip", "content": "!", "start": 0, "stop": 1})),
            json!({"a!": 0, "b": 1, "x": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "a!b",
            Some(vec![
                (-1.0, b"a".as_slice(), b"x".as_slice()),
                (-2.0, b"!b", b"!x"),
            ]),
        ),
        (
            "a regex reads the window with its unfinished character",
            byte_level_then(regex("^a$|z", "X")),
            json!({"aÃ": 0, "©Ã": 1, "©z": 2, "x": 3, "[UNK]": 4}),
            vec![0, 1, 2],
            3,
            "aééX",
            Some(vec![
                (-1.0, b"a\xc3".as_slice(), b"x".as_slice()),
                (-2.0, b"\xa9\xc3", b"x"),
                (-3.0, b"\xa9X", b"x"),
            ]),
        ),
        (
            "a replacement of the U+FFFD ByteFallback writes for a byte",
            sequence(json!([
                {"type": "ByteFallback"}, {"type": "Fuse"}, strip, replace("�", "X")
            ])),
            json!({"<0xFF>": 0, "<0x20>": 1, "x": 2, "[UNK]": 3}),
            vec![0, 1],
            2,
            "XX",
            Some(vec![
                (-1.0, b"X".as_slice(), b"x".as_slice()),
                (-2.0, b"X", b"x"),
            ]),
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

#[tokio::test]
async fn a_replayed_piece_owns_only_its_part_of_a_completed_character() {
    let (request, spec) = scoring_request(1);
    for (prefix, sampled, candidate, pattern, replacement, expected) in [
        ("Ã", "©", "©t", "t", "X", b"\xa9X".as_slice()),
        ("hÃ", "©", "¨t", "t", "X", b"\xa8X"),
        ("â", "Ĥ¬", "Ĥ¬t", "t", "X", b"\x82\xacX"),
        ("ðŁ", "ĺĢ", "ĺĢt", "t", "X", b"\x98\x80X"),
        ("Ã", "©", "¨", "è", "ê", "ê".as_bytes()),
        ("Ã", "©", "t", "t", "é", "é".as_bytes()),
    ] {
        let tokenizer = hf_tokenizer(
            json!({"type": "Sequence", "decoders": [
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
                {"type": "Replace", "pattern": {"String": pattern}, "content": replacement}
            ]}),
            json!({(prefix): 0, (sampled): 1, (candidate): 2, "[UNK]": 3}),
        );
        let choice = choice_with_alternative(&spec, tokenizer, vec![0, 1], "length", 2)
            .await
            .expect("a scored choice");
        let output = scored_output(choice, &request);
        let row = &output[0]["content"][0]["logprobs"][1];
        assert_eq!(
            row["top_logprobs"][0],
            json!({"token": String::from_utf8_lossy(expected), "bytes": expected, "logprob": -0.5}),
            "{prefix} + {candidate} with {pattern} → {replacement}"
        );
    }
}

/// Every piece boundary here splits an `é`, so the stream holds until its end.
#[tokio::test]
async fn split_characters_under_a_later_stage_keep_decode_work_linear() {
    let tokenizer = |rule: &serde_json::Value| {
        hf_tokenizer(
            json!({"type": "Sequence", "decoders": [
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
                rule
            ]}),
            json!({"Ã": 0, "©Ã": 1, "©": 2, "x": 3, "t": 4, "[UNK]": 5}),
        )
    };
    let replace = |pattern| json!({"type": "Replace", "pattern": pattern, "content": "�"});
    let mut ids = vec![1; 4097];
    ids[0] = 0;
    ids[4096] = 2;
    let source = "é".repeat(4096);
    let (request, spec) = scoring_request(1);
    for (rule, t) in [
        (replace(json!({"String": "t"})), "�"),
        (replace(json!({"Regex": "t+"})), "�"),
        (
            json!({"type": "Strip", "content": "!", "start": 0, "stop": 1}),
            "t",
        ),
    ] {
        let counted = Arc::new(Counted {
            inner: tokenizer(&rule),
            decoded: AtomicUsize::new(0),
            panic_outside: None,
        });
        let scorer: Arc<dyn TokenizerTrait> = counted.clone();
        let (text, _, windows) = token_boundaries(&ids, &scorer, true, &source, source.len())
            .await
            .expect("boundaries");
        let decoded = counted.decoded.swap(0, Ordering::Relaxed);
        assert_eq!(text, source);
        assert!(decoded <= 3 * ids.len(), "{decoded} IDs decoded for {rule}");
        assert_eq!(
            windows.ranges.iter().map(|range| range.len()).max(),
            Some(2)
        );
        let chain = decoder_chain(scorer.as_ref()).expect("a decoder chain");
        let reads = Cell::new(0);
        assert_eq!(windows.ranges.len(), ids.len());
        for window in &windows.ranges[1..] {
            let window = windows.context[window.clone()]
                .iter()
                .copied()
                .inspect(|_| reads.set(reads.get() + 1));
            let kept = chain.preserved_range(window, [4], b"\xc3", b"t");
            assert_eq!(kept, (t == "t").then_some(0..1), "{rule}");
        }
        let reads = reads.get();
        assert!(reads <= 3 * ids.len(), "{reads} pieces for {rule}");
        for (candidate, expected) in [(3, "x"), (4, t)] {
            let choice = counted_choice(&spec, &counted, ids.clone(), candidate).await;
            let decoded = counted.decoded.swap(0, Ordering::Relaxed);
            assert!(
                decoded <= 16 * ids.len(),
                "{decoded} IDs decoded for {candidate} under {rule}"
            );
            let output = scored_output(choice, &request);
            let rows = output[0]["content"][0]["logprobs"]
                .as_array()
                .expect("every token scored");
            assert_eq!(rows.len(), ids.len());
            for position in [1, 2, 4096] {
                let bytes = &rows[position]["top_logprobs"][0]["bytes"];
                assert_eq!(
                    bytes,
                    &json!(expected.as_bytes()),
                    "{candidate} at {position} under {rule}"
                );
            }
        }
    }
}

/// The stream holds the whole run of `EF BF BD` bytes, so every window starts at `p`.
#[tokio::test]
async fn a_leading_strip_reads_one_piece_of_a_held_byte_run_per_alternative() {
    let tokenizer = hf_tokenizer(
        json!({"type": "Sequence", "decoders": [
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]}),
        json!({"p": 0, "<0xEF>": 1, "<0xBF>": 2, "<0xBD>": 3, "t": 4, " there": 5, "[UNK]": 6}),
    );
    let counted = Arc::new(Counted {
        inner: tokenizer,
        decoded: AtomicUsize::new(0),
        panic_outside: None,
    });
    let scorer: Arc<dyn TokenizerTrait> = counted.clone();
    let mut ids = vec![0];
    ids.extend([1, 2, 3].repeat(1365));
    ids.push(4);
    let source = format!("p{}t", "�".repeat(1365));
    let mut stream = create_stop_decoder(&scorer, None, None, true, false, false);
    for &id in &ids {
        stream.process_token(id).expect("a decode step");
    }
    stream.finish().expect("the held text");
    let streamed = counted.decoded.swap(0, Ordering::Relaxed);
    let (text, _, windows) = token_boundaries(&ids, &scorer, true, &source, source.len())
        .await
        .expect("boundaries");
    // The stop decoder renders this same held window at every step.
    let replay = counted.decoded.swap(0, Ordering::Relaxed);
    assert!(
        replay <= streamed + 2 * ids.len(),
        "{replay} IDs replayed beside {streamed} streamed"
    );
    assert_eq!(text, source);
    assert_eq!(windows.ranges.len(), ids.len());
    let chain = decoder_chain(scorer.as_ref()).expect("a decoder chain");
    let reads = Cell::new(0);
    // Every token here adds one byte, so position `index` starts at byte `index`.
    for (index, window) in windows.ranges.iter().enumerate().skip(1) {
        let window = windows.context[window.clone()]
            .iter()
            .copied()
            .inspect(|_| reads.set(reads.get() + 1));
        let kept = chain.preserved_range(window, [5], pending_at(&text, index), b" there");
        assert_eq!(kept, Some(0..6), "{index}");
    }
    let reads = reads.get();
    assert!(reads <= 3 * ids.len(), "{reads} pieces");

    let (request, spec) = scoring_request(1);
    let choice = counted_choice(&spec, &counted, ids.clone(), 5).await;
    let decoded = counted.decoded.load(Ordering::Relaxed);
    assert!(
        decoded <= replay + 16 * ids.len(),
        "{decoded} IDs decoded beside a replay of {replay}"
    );
    let output = scored_output(choice, &request);
    let rows = output[0]["content"][0]["logprobs"]
        .as_array()
        .expect("every token scored");
    assert_eq!(rows.len(), ids.len());
    for position in [1, 2, 3, ids.len() - 1] {
        let candidate = &rows[position]["top_logprobs"][0]["bytes"];
        assert_eq!(candidate, &json!(b" there"), "{position}");
    }
}

/// A later replacement that matches nothing leaves every position's raw bytes.
#[tokio::test]
async fn byte_fallback_scores_use_the_decoder_window_at_each_position() {
    let vocab = json!({"<0x74>": 0, "<0xC3>": 1, "<0xA9>": 2, "<0x78>": 3, "[UNK]": 4,
                       "p": 5, "<0xEF>": 6, "<0xBF>": 7, "<0xBD>": 8});
    let (request, spec) = scoring_request(2);
    let mut replacements = [6, 7, 8].repeat(12);
    replacements.push(0);
    let repeated = format!("{}t", "�".repeat(12));
    let unmatched = json!({"type": "Replace", "pattern": {"String": "tx"}, "content": "X"});
    for decoders in [
        json!([{"type": "ByteFallback"}, {"type": "Fuse"}]),
        json!([{"type": "ByteFallback"}, {"type": "Fuse"}, unmatched]),
    ] {
        let decoder = json!({"type": "Sequence", "decoders": decoders});
        let tokenizer = hf_tokenizer(decoder, vocab.clone());
        for (ids, text) in [
            (vec![1, 2, 0], "ét"),
            (vec![1, 2, 3], "éx"),
            (vec![1, 2, 0, 1, 2, 3], "étéx"),
            (vec![1, 9, 2, 0], "ét"),
            (vec![5, 1, 2, 0], "pét"),
            (replacements.clone(), repeated.as_str()),
        ] {
            let choice = scored_choice(&spec, tokenizer.clone(), ids.clone(), "length").await;
            let output = scored_output(choice, &request);
            let part = &output[0]["content"][0];
            assert_eq!(part["text"], text, "{decoders} {ids:?}");
            let rows = part["logprobs"].as_array().expect("all bytes scored");
            assert_eq!(rows.len(), text.len(), "{decoders} {ids:?}");
            let positions = ids.iter().enumerate().filter(|&(_, &id)| id != 9);
            for ((row, byte), (position, _)) in rows.iter().zip(text.bytes()).zip(positions) {
                assert_eq!(row["logprob"], -((position + 1) as f64));
                assert_eq!(row["bytes"], json!([byte]), "{decoders} {ids:?}");
                let [unchosen, sampled] = [0, 1].map(|rank| &row["top_logprobs"][rank]["bytes"]);
                assert_eq!(unchosen, &json!(b"t"), "{decoders} {ids:?}");
                assert_eq!(sampled, &json!([byte]), "{decoders} {ids:?}");
            }
        }
    }
}

/// The replay renders a held piece unless the window already ends in U+FFFD.
#[tokio::test]
async fn a_piece_held_after_a_stripped_one_still_renders() {
    let scorer = hf_tokenizer(
        json!({"type": "Sequence", "decoders": [
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
            {"type": "Strip", "content": "!", "start": 0, "stop": 1},
            {"type": "Replace", "pattern": {"String": "!éx"}, "content": "Z"}
        ]}),
        json!({"!": 0, "Ã": 1, "©": 2, "x": 3, "[UNK]": 4}),
    );
    let source = "!éx";
    let (text, _, _) = token_boundaries(&[0, 1, 2, 3], &scorer, true, source, source.len())
        .await
        .expect("boundaries");
    assert_eq!(text, source);
}

/// Under ByteLevel a candidate with no pattern character keeps its bytes
/// after a window of literal U+FFFD, without reading that window.
#[test]
fn a_replacement_pattern_with_u_fffd_keeps_the_byte_level_shortcut() {
    let tokenizer = hf_tokenizer(
        json!({"type": "Sequence", "decoders": [
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
            {"type": "Replace", "pattern": {"String": "�z"}, "content": "Q"}
        ]}),
        json!({"ï¿½": 0, "x": 1, "z": 2, "[UNK]": 3}),
    );
    let chain = decoder_chain(tokenizer.as_ref()).expect("a decoder chain");
    let reads = Cell::new(0);
    let window = std::iter::repeat_n(0, 4096).inspect(|_| reads.set(reads.get() + 1));
    assert_eq!(chain.preserved_range(window, [1], b"", b"x"), Some(0..1));
    assert_eq!(reads.get(), 0);
}
