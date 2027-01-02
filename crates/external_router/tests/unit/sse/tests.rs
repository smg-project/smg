use super::*;

#[test]
fn test_encode_data_simple() {
    let mut enc = SseEncoder::new();
    let val = serde_json::json!({"type": "ping"});
    let bytes = enc.encode_data(&val).unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.starts_with("data: "));
    assert!(text.ends_with("\n\n"));
    assert!(text.contains("\"type\":\"ping\""));
}

#[test]
fn test_encode_event_with_type() {
    let mut enc = SseEncoder::new();
    let val = serde_json::json!({"index": 0, "delta": "hi"});
    let bytes = enc.encode_event("content_block_delta", &val).unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.starts_with("event: content_block_delta\n"));
    assert!(text.contains("data: "));
    assert!(text.ends_with("\n\n"));
}

#[test]
fn test_encode_done_sentinel() {
    let bytes = SseEncoder::done();
    assert_eq!(&bytes[..], b"data: [DONE]\n\n");
}

#[test]
fn small_frames_are_cut_from_one_block_and_keep_their_bytes() {
    let mut enc = SseEncoder::new();
    let frames: Vec<Bytes> = (0..20)
        .map(|i| enc.encode_data(&serde_json::json!({"i": i})).unwrap())
        .collect();
    let block = frames[0].as_ptr() as usize;
    for (i, frame) in frames.iter().enumerate() {
        let start = frame.as_ptr() as usize;
        assert!(
            start >= block && start + frame.len() <= block + FRAME_BLOCK,
            "frame {i} lies outside the first block"
        );
        assert_eq!(&frame[..], format!("data: {{\"i\":{i}}}\n\n").as_bytes());
    }
}

#[test]
fn a_frame_larger_than_a_block_is_whole() {
    let mut enc = SseEncoder::new();
    let long = "x".repeat(3 * FRAME_BLOCK);
    let big = enc.encode_data(&serde_json::json!({"text": long})).unwrap();
    assert_eq!(
        &big[..],
        format!("data: {{\"text\":\"{long}\"}}\n\n").as_bytes()
    );
    let next = enc.encode_data(&serde_json::json!({"i": 1})).unwrap();
    assert_eq!(&next[..], b"data: {\"i\":1}\n\n");
}

struct FailsMidway;

impl Serialize for FailsMidway {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{Error, SerializeMap};
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("partial", "bytes")?;
        Err(S::Error::custom("boom"))
    }
}

#[test]
fn a_failed_frame_leaves_nothing_in_the_next() {
    let mut enc = SseEncoder::new();
    assert!(enc.encode_data(&FailsMidway).is_err());
    let next = enc.encode_data(&serde_json::json!({"i": 1})).unwrap();
    assert_eq!(&next[..], b"data: {\"i\":1}\n\n");
}

#[test]
fn a_large_frame_sets_the_next_frames_reservation() {
    let mut enc = SseEncoder::new();
    let long = "y".repeat(5 * FRAME_BLOCK);
    let first = enc.encode_data(&serde_json::json!({"text": long})).unwrap();
    assert_eq!(enc.last_len, first.len());
    let second = enc.encode_data(&serde_json::json!({"text": long})).unwrap();
    assert_eq!(&second[..], &first[..]);
    let next = enc.encode_data(&serde_json::json!({"i": 2})).unwrap();
    assert_eq!(&next[..], b"data: {\"i\":2}\n\n");
    assert_eq!(enc.last_len, next.len());
    assert!(enc.last_len <= FRAME_BLOCK);
}

#[test]
fn test_encode_data_matches_format_pattern() {
    let mut enc = SseEncoder::new();
    let val = serde_json::json!({"type":"message_start","message":{"id":"msg_1"}});
    let bytes = enc.encode_data(&val).unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();

    let json_str = serde_json::to_string(&val).unwrap();
    let expected = format!("data: {json_str}\n\n");
    assert_eq!(text, expected);
}

#[test]
fn test_encode_event_matches_format_pattern() {
    let mut enc = SseEncoder::new();
    let val = serde_json::json!({"type":"content_block_start","index":0});
    let bytes = enc.encode_event("content_block_start", &val).unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();

    let json_str = serde_json::to_string(&val).unwrap();
    let expected = format!("event: content_block_start\ndata: {json_str}\n\n");
    assert_eq!(text, expected);
}

#[test]
fn a_responses_error_frame_is_the_typed_event_on_a_data_line() {
    let mut enc = SseEncoder::new();
    let frame = enc.encode_responses_error("stream_error", "Stream error: he said \"bye\"\n", 7);
    assert_eq!(
        frame,
        "data: {\"type\":\"error\",\"code\":\"stream_error\",\"message\":\"Stream error: he \
             said \\\"bye\\\"\\n\",\"param\":null,\"sequence_number\":7}\n\n"
            .as_bytes()
    );
}

#[test]
fn test_decode_single_data_frame() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: {\"type\":\"ping\"}\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.event_type, None);
    assert_eq!(frame.data, "{\"type\":\"ping\"}");
}

#[test]
fn test_decode_event_and_data() {
    let mut dec = SseDecoder::new();
    dec.push(b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n")
        .unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.event_type.as_deref(), Some("message_start"));
    assert_eq!(frame.data, "{\"type\":\"message_start\"}");
}

#[test]
fn test_decode_multiple_frames() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: first\n\ndata: second\n\n").unwrap();

    let f1 = dec.next_frame().unwrap().unwrap();
    assert_eq!(f1.data, "first");

    let f2 = dec.next_frame().unwrap().unwrap();
    assert_eq!(f2.data, "second");

    assert!(dec.next_frame().is_none());
}

#[test]
fn test_decode_split_across_chunks() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: hel").unwrap();
    assert!(dec.next_frame().is_none()); // incomplete
    dec.push(b"lo\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "hello");
}

#[test]
fn test_decode_multiline_data() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: line1\ndata: line2\ndata: line3\n\n")
        .unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "line1\nline2\nline3");
}

#[test]
fn test_decode_crlf_frame_boundary() {
    let mut dec = SseDecoder::new();
    dec.push(b"event: ping\r\ndata: {}\r\n\r\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.event_type.as_deref(), Some("ping"));
    assert_eq!(frame.data, "{}");
}

#[test]
fn test_decode_crlf_within_frame() {
    let mut dec = SseDecoder::new();
    dec.push(b"event: ping\r\ndata: {}\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.event_type.as_deref(), Some("ping"));
    assert_eq!(frame.data, "{}");
}

#[test]
fn test_decode_cr_cr_frame_boundary() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: hello\r\r").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "hello");
}

#[test]
fn test_decode_mixed_eol_frame_boundary() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: mixed\n\r\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "mixed");
}

#[test]
fn test_decode_comments_ignored() {
    let mut dec = SseDecoder::new();
    dec.push(b": this is a comment\ndata: hello\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "hello");
    assert_eq!(frame.event_type, None);
}

#[test]
fn test_decode_event_only_block_skipped() {
    let mut dec = SseDecoder::new();
    dec.push(b"event: ping\n\n").unwrap();
    assert!(dec.next_frame().is_none());
}

#[test]
fn test_decode_empty_data_value() {
    let mut dec = SseDecoder::new();
    dec.push(b"event: ping\ndata:\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.event_type.as_deref(), Some("ping"));
    assert_eq!(frame.data, "");
}

#[test]
fn test_decode_done_sentinel() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: [DONE]\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert!(frame.is_done());
}

#[test]
fn test_decode_json_deserialization() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: {\"value\":42}\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    let val: serde_json::Value = frame.decode_data().unwrap();
    assert_eq!(val["value"], 42);
}

#[test]
fn test_decode_buffer_overflow() {
    let mut dec = SseDecoder::with_max_size(16);
    let result = dec.push(b"data: this is way too long for the buffer\n\n");
    assert!(matches!(result, Err(SseDecodeError::BufferOverflow)));
}

#[test]
fn test_decode_buffer_overflow_auto_compacts() {
    let mut dec = SseDecoder::with_max_size(32);
    dec.push(b"data: first\n\n").unwrap(); // 13 bytes
    let f = dec.next_frame().unwrap().unwrap();
    assert_eq!(f.data, "first");
    dec.push(b"data: second-longer\n\n").unwrap(); // 21 bytes, 13+21=34>32, auto-compacts
    let f = dec.next_frame().unwrap().unwrap();
    assert_eq!(f.data, "second-longer");
}

#[test]
fn a_chunk_over_the_limit_passes_in_parts_and_a_frame_over_it_does_not() {
    let mut dec = SseDecoder::with_max_size(16);
    let mut chunk: &[u8] = b"data: first\n\ndata: second\n\ndata: third\n\ndata: a frame too long";
    let mut data = Vec::new();
    let end = loop {
        if let Err(end) = dec.push_part(&mut chunk) {
            break end;
        }
        while let Some(frame) = dec.next_frame() {
            data.push(frame.unwrap().data.into_owned());
        }
    };
    assert!(matches!(end, SseDecodeError::BufferOverflow));
    assert_eq!(data, ["first", "second", "third"]);
    assert_eq!(dec.buffered_len(), 16);
}

#[test]
fn blank_lines_between_frames_take_no_room_wherever_the_chunks_part() {
    let last = "data: {\"text\":\"ab\"}\n\n";
    let gaps = [
        "\n\n",
        "\r\n\r\n",
        "\r\r",
        "\n\n\n",
        "\r\n\r\n\r\n",
        "\n\n\r\n\n",
    ];
    let heads = ["", "\n", "\r", "\r\n", "\n\n"];
    for (head, one, other) in heads
        .into_iter()
        .flat_map(|head| gaps.map(|one| (head, one)))
        .flat_map(|(head, one)| gaps.map(|other| (head, one, other)))
    {
        let stream = format!("{head}data: a{one}data: b{other}{last}");
        for cut in 0..=stream.len() {
            let mut dec = SseDecoder::with_max_size(last.len());
            let mut data = Vec::new();
            for mut chunk in [&stream.as_bytes()[..cut], &stream.as_bytes()[cut..]] {
                while !chunk.is_empty() {
                    let pushed = dec.push_part(&mut chunk);
                    assert!(pushed.is_ok(), "{stream:?} cut at {cut}");
                    while let Some(frame) = dec.next_frame() {
                        data.push(frame.unwrap().data.into_owned());
                    }
                }
            }
            assert_eq!(
                data,
                ["a", "b", "{\"text\":\"ab\"}"],
                "{stream:?} cut at {cut}"
            );
        }
    }
}

#[test]
fn a_whole_push_drops_the_blank_lines_ahead_of_a_frame() {
    let mut dec = SseDecoder::with_max_size(10);
    let mut data = Vec::new();
    for chunk in [
        "data:{}\n\n\n",
        "\ndata: {}",
        "\n\n",
        "\r",
        "\n",
        "data: {}\n\n",
    ] {
        assert!(dec.push(chunk.as_bytes()).is_ok(), "{chunk:?}");
        while let Some(frame) = dec.next_frame() {
            data.push(frame.unwrap().data.into_owned());
        }
        dec.compact();
    }
    assert_eq!(data, ["{}", "{}", "{}"]);
}

#[test]
fn test_decode_compact() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: first\n\ndata: second\n\npartial").unwrap();

    let f1 = dec.next_frame().unwrap().unwrap();
    assert_eq!(f1.data, "first");

    let f2 = dec.next_frame().unwrap().unwrap();
    assert_eq!(f2.data, "second");

    assert!(dec.next_frame().is_none());
    assert_eq!(dec.buffered_len(), 7); // "partial"

    dec.compact();
    assert_eq!(dec.consumed, 0);
    assert_eq!(dec.buf, b"partial");
}

#[test]
fn test_decode_flush() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: final").unwrap();
    assert!(dec.next_frame().is_none());
    let frame = dec.flush().unwrap().unwrap();
    assert_eq!(frame.data, "final");
}

#[test]
fn test_decode_flush_empty() {
    let mut dec = SseDecoder::new();
    assert!(dec.flush().is_none());
}

#[test]
fn test_decode_flush_whitespace_only() {
    let mut dec = SseDecoder::new();
    dec.push(b"  \n  ").unwrap();
    assert!(dec.flush().is_none());
}

#[test]
fn test_decode_flush_newlines_only() {
    let mut dec = SseDecoder::new();
    dec.push(b"\n\r\n").unwrap();
    assert!(dec.next_frame().is_none());
    assert!(dec.flush().is_none());
}

#[test]
fn test_decode_flush_incomplete() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: a\n\ndata: b\n\n").unwrap();
    let result = dec.flush().unwrap();
    assert!(matches!(result, Err(SseDecodeError::IncompleteFlush)));
}

#[test]
fn test_decode_unknown_fields_ignored() {
    let mut dec = SseDecoder::new();
    dec.push(b"id: 123\nretry: 5000\ndata: hello\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "hello");
    assert_eq!(frame.event_type, None);
}

#[test]
fn test_decode_leading_space_strip() {
    let mut dec = SseDecoder::new();
    dec.push(b"data:  two spaces\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, " two spaces");
}

#[test]
fn test_decode_no_space_after_colon() {
    let mut dec = SseDecoder::new();
    dec.push(b"data:nospace\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "nospace");
}

#[test]
fn test_decode_field_without_colon() {
    let mut dec = SseDecoder::new();
    dec.push(b"data\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "");
}

#[test]
fn test_decode_multi_byte_utf8_split() {
    let mut dec = SseDecoder::new();
    let full = "data: 日本\n\n";
    let bytes = full.as_bytes();
    let mid = 8; // "data: 日" is "data: " (6) + 日 (3 bytes) = 9, split at 8
    dec.push(&bytes[..mid]).unwrap();
    assert!(dec.next_frame().is_none()); // incomplete frame
    dec.push(&bytes[mid..]).unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "日本");
}

#[test]
fn test_decode_empty_lines_between_fields() {
    let mut dec = SseDecoder::new();
    dec.push(b"event: test\n\ndata: value\n\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data, "value");
    assert_eq!(frame.event_type, None);
}

#[test]
fn test_roundtrip_data_only() {
    let mut enc = SseEncoder::new();
    let original = serde_json::json!({"type":"ping","id":42});
    let bytes = enc.encode_data(&original).unwrap();

    let mut dec = SseDecoder::new();
    dec.push(&bytes).unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    let decoded: serde_json::Value = frame.decode_data().unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn test_roundtrip_event_with_type() {
    let mut enc = SseEncoder::new();
    let original = serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}});
    let bytes = enc.encode_event("content_block_delta", &original).unwrap();

    let mut dec = SseDecoder::new();
    dec.push(&bytes).unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.event_type.as_deref(), Some("content_block_delta"));
    let decoded: serde_json::Value = frame.decode_data().unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn test_roundtrip_done() {
    let bytes = SseEncoder::done();
    let mut dec = SseDecoder::new();
    dec.push(&bytes).unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert!(frame.is_done());
}

#[test]
fn test_roundtrip_multiple_events() {
    let mut enc = SseEncoder::new();
    let events = vec![
        ("message_start", serde_json::json!({"type":"message_start"})),
        (
            "content_block_start",
            serde_json::json!({"type":"content_block_start","index":0}),
        ),
        (
            "content_block_delta",
            serde_json::json!({"type":"content_block_delta","index":0,"delta":{"text":"hi"}}),
        ),
        (
            "content_block_stop",
            serde_json::json!({"type":"content_block_stop","index":0}),
        ),
        ("message_stop", serde_json::json!({"type":"message_stop"})),
    ];

    let mut all_bytes = Vec::new();
    for (event_type, val) in &events {
        let bytes = enc.encode_event(event_type, val).unwrap();
        all_bytes.extend_from_slice(&bytes);
    }

    let mut dec = SseDecoder::new();
    dec.push(&all_bytes).unwrap();

    for (expected_type, expected_val) in &events {
        let frame = dec.next_frame().unwrap().unwrap();
        assert_eq!(frame.event_type.as_deref(), Some(*expected_type));
        let decoded: serde_json::Value = frame.decode_data().unwrap();
        assert_eq!(&decoded, expected_val);
    }

    assert!(dec.next_frame().is_none());
}

#[test]
fn test_parse_frame_basic() {
    let frame = parse_frame("event: message_start\ndata: {\"type\":\"message_start\"}").unwrap();
    assert_eq!(frame.event_type.as_deref(), Some("message_start"));
    assert_eq!(frame.data, "{\"type\":\"message_start\"}");
}

#[test]
fn test_parse_frame_data_only() {
    let frame = parse_frame("data: hello").unwrap();
    assert_eq!(frame.event_type, None);
    assert_eq!(frame.data, "hello");
}

#[test]
fn test_parse_frame_empty() {
    assert!(parse_frame("").is_none());
}

#[test]
fn test_parse_frame_multiline_data() {
    let frame = parse_frame("data: line1\ndata: line2").unwrap();
    assert_eq!(frame.data, "line1\nline2");
}

#[test]
fn test_parse_frame_empty_data_lines() {
    let frame = parse_frame("data:\ndata: hello").unwrap();
    assert_eq!(frame.data, "\nhello");

    let frame = parse_frame("data:\ndata:").unwrap();
    assert_eq!(frame.data, "\n");
}

#[test]
fn test_parse_frame_comment_only() {
    assert!(parse_frame(": heartbeat").is_none());
}

#[test]
fn test_parse_frame_field_without_colon() {
    let frame = parse_frame("data").unwrap();
    assert_eq!(frame.data, "");
}

#[test]
fn test_parse_frame_bare_cr_lines() {
    let frame = parse_frame("event: ping\rdata: {}").unwrap();
    assert_eq!(frame.event_type.as_deref(), Some("ping"));
    assert_eq!(frame.data, "{}");
}

#[test]
fn test_split_sse_lines_lf() {
    let lines: Vec<_> = split_sse_lines("a\nb\nc").collect();
    assert_eq!(lines, vec!["a", "b", "c"]);
}

#[test]
fn test_split_sse_lines_crlf() {
    let lines: Vec<_> = split_sse_lines("a\r\nb\r\nc").collect();
    assert_eq!(lines, vec!["a", "b", "c"]);
}

#[test]
fn test_split_sse_lines_bare_cr() {
    let lines: Vec<_> = split_sse_lines("a\rb\rc").collect();
    assert_eq!(lines, vec!["a", "b", "c"]);
}

#[test]
fn test_split_sse_lines_mixed() {
    let lines: Vec<_> = split_sse_lines("a\nb\rc\r\nd").collect();
    assert_eq!(lines, vec!["a", "b", "c", "d"]);
}

#[test]
fn test_find_frame_boundary_lf_lf() {
    assert_eq!(find_frame_boundary(b"data: x\n\n"), Some((7, 2)));
}

#[test]
fn test_find_frame_boundary_crlf_crlf() {
    assert_eq!(find_frame_boundary(b"data: x\r\n\r\n"), Some((7, 4)));
}

#[test]
fn test_find_frame_boundary_cr_cr() {
    assert_eq!(find_frame_boundary(b"data: x\r\r"), Some((7, 2)));
}

#[test]
fn test_find_frame_boundary_lf_crlf() {
    assert_eq!(find_frame_boundary(b"data: x\n\r\n"), Some((7, 3)));
}

#[test]
fn test_find_frame_boundary_crlf_lf() {
    assert_eq!(find_frame_boundary(b"data: x\r\n\n"), Some((7, 3)));
}

#[test]
fn test_find_frame_boundary_crlf_cr() {
    assert_eq!(find_frame_boundary(b"data: x\r\n\r"), Some((7, 3)));
}

#[test]
fn test_find_frame_boundary_cr_lf_not_crlf_pair() {
    assert_eq!(find_frame_boundary(b"data: x\r\n"), None);
}

#[test]
fn test_find_frame_boundary_none() {
    assert_eq!(find_frame_boundary(b"data: x\n"), None);
}

#[test]
fn test_find_frame_boundary_earliest_wins() {
    assert_eq!(find_frame_boundary(b"data: x\n\ndata: y\r\r"), Some((7, 2)));
}

#[test]
fn test_find_frame_boundary_empty() {
    assert_eq!(find_frame_boundary(b""), None);
}

fn boundary_from_the_head(buf: &[u8]) -> Option<(usize, usize)> {
    let eol = |at: usize| match buf.get(at) {
        Some(b'\r') if buf.get(at + 1) == Some(&b'\n') => 2,
        Some(b'\r' | b'\n') => 1,
        _ => 0,
    };
    let mut at = 0;
    while at < buf.len() {
        let first = eol(at);
        if first == 0 {
            at += 1;
            continue;
        }
        let second = eol(at + first);
        if second > 0 {
            return Some((at, first + second));
        }
        at += first;
    }
    None
}

#[test]
fn a_resumed_search_answers_as_a_search_from_the_head() {
    let mut layouts: Vec<Vec<u8>> = vec![Vec::new()];
    for _ in 0..7 {
        layouts = layouts
            .iter()
            .flat_map(|head| {
                (*b"a\r\n").map(|byte| {
                    let mut next = head.clone();
                    next.push(byte);
                    next
                })
            })
            .collect();
        for bytes in &layouts {
            for cuts in 0..1u32 << (bytes.len() - 1) {
                let mut from = 0;
                for end in 1..=bytes.len() {
                    if end < bytes.len() && (cuts >> (end - 1)) & 1 == 0 {
                        continue;
                    }
                    let fed = &bytes[..end];
                    let expected = boundary_from_the_head(fed);
                    assert_eq!(find_frame_boundary(fed), expected, "{fed:?} from the head");
                    let resumed = find_frame_boundary_from(fed, from);
                    assert_eq!(resumed.ok(), expected, "{fed:?} cut {cuts:b} from {from}");
                    match resumed {
                        Ok(_) => break,
                        Err(resume) => from = resume,
                    }
                }
            }
        }
    }
}

#[test]
fn an_unfinished_frame_is_not_searched_from_its_head_again() {
    let mut dec = SseDecoder::new();
    dec.push(b"data: one\n\ndata: {\"partial\":\"").unwrap();
    assert_eq!(dec.next_frame().unwrap().unwrap().data, "one");
    assert!(dec.next_frame().is_none());
    assert_eq!(dec.searched, dec.buffered_len());
    dec.compact();
    assert_eq!(dec.searched, dec.buffered_len());

    for _ in 0..100 {
        dec.push(&[b'a'; 64]).unwrap();
        assert!(dec.next_frame().is_none());
        assert_eq!(dec.searched, dec.buffered_len());
    }

    dec.push(b"\"}\r").unwrap();
    assert!(dec.next_frame().is_none());
    assert_eq!(dec.searched, dec.buffered_len() - 1);
    dec.push(b"\n").unwrap();
    assert!(dec.next_frame().is_none());
    assert_eq!(dec.searched, dec.buffered_len() - 2);

    dec.push(b"\r\ndata: two\n").unwrap();
    let frame = dec.next_frame().unwrap().unwrap();
    assert_eq!(frame.data.len(), "{\"partial\":\"\"}".len() + 100 * 64);
    assert!(dec.next_frame().is_none());
    assert_eq!(dec.searched, dec.buffered_len() - 1);
    dec.push(b"\n").unwrap();
    assert_eq!(dec.next_frame().unwrap().unwrap().data, "two");
    assert_eq!(dec.searched, 0);
    assert!(dec.flush().is_none());
}

#[test]
fn sent_tail_tracks_short_chunks_and_distinguishes_single_crlf_from_blank_line() {
    let mut short = SentTail::default();
    assert!(short.on_frame_boundary(), "empty tail starts on boundary");
    short.note(b"\n");
    assert!(!short.on_frame_boundary(), "one LF is not a blank line");
    short.note(b"\n");
    assert!(
        short.on_frame_boundary(),
        "two 1-byte LF chunks complete a blank line"
    );

    let mut short_text = SentTail::default();
    short_text.note(b"a");
    short_text.note(b"b");
    assert_eq!(short_text.as_slice(), b"ab");
    assert!(!short_text.on_frame_boundary());

    let mut single_crlf = SentTail::default();
    single_crlf.note(b"data: {}\r\n");
    assert!(
        !single_crlf.on_frame_boundary(),
        "lone CRLF is not a blank line"
    );
    single_crlf.note(b"\r\n");
    assert!(
        single_crlf.on_frame_boundary(),
        "double CRLF across chunks completes a blank line"
    );

    let mut byte_by_byte = SentTail::default();
    for b in *b"\r\n\r" {
        byte_by_byte.note(&[b]);
        assert!(!byte_by_byte.on_frame_boundary());
    }
    byte_by_byte.note(b"\n");
    assert!(byte_by_byte.on_frame_boundary());
    byte_by_byte.note(b"");
    assert!(byte_by_byte.on_frame_boundary());
}

#[test]
fn stream_failure_signal_travels_in_response_extensions() {
    let signal = StreamFailureSignal::default();
    assert!(!signal.told());
    let mut response = axum::response::Response::new(Body::empty());
    signal.carry(&mut response);
    let carried = response
        .extensions_mut()
        .remove::<StreamFailureSignal>()
        .expect("signal carried in extensions");
    assert!(!carried.told());
    signal.tell();
    assert!(carried.told());
}
