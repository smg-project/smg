use super::*;
use crate::test_support::counting_alloc;

#[test]
fn test_parse_sse_block_event_and_data() {
    let (event, data) =
        parse_sse_block("event: response.created\ndata: {\"type\":\"response.created\"}");
    assert_eq!(event, Some("response.created"));
    assert_eq!(data, "{\"type\":\"response.created\"}");
}

#[test]
fn test_parse_sse_block_data_only() {
    let (event, data) = parse_sse_block("data: {\"type\":\"response.output_text.delta\"}");
    assert_eq!(event, None);
    assert_eq!(data, "{\"type\":\"response.output_text.delta\"}");
}

#[test]
fn test_parse_sse_block_multiline_data() {
    let (event, data) = parse_sse_block("event: x\ndata: line1\ndata: line2");
    assert_eq!(event, Some("x"));
    assert_eq!(data, "line1\nline2");
}

#[test]
fn test_parse_sse_block_control_only_has_empty_data() {
    let (_event, data) = parse_sse_block(": keep-alive");
    assert!(data.is_empty());

    let (_event, data) = parse_sse_block("event: ping");
    assert!(data.is_empty());
}

fn run_chunks(bytes: &[u8], cuts: &[usize]) -> (Vec<String>, String) {
    let mut cp = ChunkProcessor::new();
    let mut blocks = Vec::new();
    let mut start = 0;
    for &cut in cuts.iter().chain(std::iter::once(&bytes.len())) {
        cp.push_chunk(&bytes[start..cut]);
        while let Some(b) = cp.next_block() {
            blocks.push(b.to_string());
        }
        start = cut;
    }
    let rest = if cp.has_remaining() {
        cp.take_remaining()
    } else {
        String::new()
    };
    (blocks, rest)
}

#[test]
fn test_chunk_processor_multibyte_split_at_every_byte() {
    // "化" is 3 bytes and "😀" is 4: split the stream at every possible
    // position, the decoded block must never contain U+FFFD.
    let text = "热迁移是虚拟化的标志😀能力";
    let event = format!("event: response.output_text.done\ndata: {{\"text\":\"{text}\"}}\n\n");
    let bytes = event.as_bytes();
    for cut in 1..bytes.len() {
        let (blocks, rest) = run_chunks(bytes, &[cut]);
        assert_eq!(blocks.len(), 1, "cut at {cut}");
        assert!(
            !blocks[0].contains('\u{FFFD}'),
            "cut at {cut}: {}",
            blocks[0]
        );
        assert!(blocks[0].contains(text), "cut at {cut}");
        assert!(rest.is_empty(), "cut at {cut}");
    }
}

#[test]
fn test_chunk_processor_one_byte_chunks() {
    let event = "data: {\"delta\":\"云计算架构\"}\n\ndata: {\"text\":\"、与私有子网（\"}\n\n";
    let bytes = event.as_bytes();
    let cuts: Vec<usize> = (1..bytes.len()).collect();
    let (blocks, rest) = run_chunks(bytes, &cuts);
    assert_eq!(
        blocks,
        vec![
            "data: {\"delta\":\"云计算架构\"}".to_string(),
            "data: {\"text\":\"、与私有子网（\"}".to_string()
        ]
    );
    assert!(rest.is_empty());
}

#[test]
fn test_chunk_processor_crlf_split_across_chunks() {
    let bytes = b"event: a\r\ndata: 1\r\n\r\nevent: b\r\ndata: 2\r\n\r\n";
    for cut in 1..bytes.len() {
        let (blocks, rest) = run_chunks(bytes, &[cut]);
        assert_eq!(
            blocks,
            vec![
                "event: a\ndata: 1".to_string(),
                "event: b\ndata: 2".to_string()
            ],
            "cut at {cut}"
        );
        assert!(rest.is_empty(), "cut at {cut}");
    }
}

#[test]
fn test_chunk_processor_invalid_bytes_still_replaced() {
    let (blocks, _) = run_chunks(b"data: a\xffb\n\n", &[]);
    assert_eq!(blocks, vec!["data: a\u{FFFD}b".to_string()]);
}

#[test]
fn test_chunk_processor_truncated_tail_at_end_of_stream() {
    let bytes = "data: 化".as_bytes();
    let (blocks, rest) = run_chunks(&bytes[..bytes.len() - 1], &[]);
    assert!(blocks.is_empty());
    assert_eq!(rest, "data: \u{FFFD}");
}

#[test]
fn test_parse_sse_block_empty_input() {
    let (event, data) = parse_sse_block("");
    assert_eq!(event, None);
    assert!(data.is_empty());
}

#[test]
fn test_chunk_processor_take_remaining_skips_handed_out_blocks() {
    let (blocks, rest) = run_chunks(b"data: 1\n\ndata: 2", &[]);
    assert_eq!(blocks, vec!["data: 1".to_string()]);
    assert_eq!(rest, "data: 2");
}

#[test]
fn a_block_split_across_chunks_after_handed_out_blocks_comes_out_whole() {
    let mut cp = ChunkProcessor::new();
    cp.push_chunk(b"event: a\ndata: 1\n\nevent: b\ndata: 2");
    assert_eq!(cp.next_block(), Some("event: a\ndata: 1"));
    assert_eq!(cp.next_block(), None);
    cp.push_chunk(b"\n\nevent: c\ndata: 3\n\n");
    assert_eq!(cp.pending, "event: b\ndata: 2\n\nevent: c\ndata: 3\n\n");
    assert_eq!(cp.next_block(), Some("event: b\ndata: 2"));
    assert_eq!(cp.next_block(), Some("event: c\ndata: 3"));
    assert_eq!(cp.next_block(), None);
    assert!(!cp.has_remaining());
    assert_eq!(cp.take_remaining(), "");
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "the count a pin reads is printed for the Numbers table"
)]
fn draining_a_chunk_of_ten_blocks_allocates_nothing() {
    let chunk: String = (0..10)
        .map(|i| {
            format!(
                "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"sequence_number\":{i},\"delta\":\"a dozen words of answer text that a model streams per step \"}}\n\n"
            )
        })
        .collect();
    let mut cp = ChunkProcessor::new();
    cp.push_chunk(chunk.as_bytes());

    let before = counting_alloc::calls();
    let mut blocks = 0;
    let mut bytes = 0;
    while let Some(block) = cp.next_block() {
        blocks += 1;
        bytes += block.len();
    }
    let calls = counting_alloc::calls() - before;

    eprintln!("draining a chunk of ten blocks: {calls} allocation calls");
    assert_eq!(blocks, 10);
    assert_eq!(
        bytes,
        chunk.len() - 10 * 2,
        "every block, without its blank line"
    );
    assert!(!cp.has_remaining());
    assert_eq!(
        calls, 0,
        "allocation calls while draining a chunk of ten blocks"
    );
}

#[test]
fn a_block_that_arrives_in_many_chunks_is_searched_once() {
    for (block, chunk) in [
        (1_048_576usize, 1_048_576usize),
        (65_536, 16_384),
        (1_048_576, 16_384),
        (8_388_608, 16_384),
        (1_048_576, 1_024),
        (1_048_576, 256),
        (16_384, 1),
        (65_536, 1),
    ] {
        let text = format!("data: {}\n\n", "a".repeat(block - 8));
        let mut reader = ChunkProcessor::new();
        let mut blocks = 0;
        for piece in text.as_bytes().chunks(chunk) {
            reader.push_chunk(piece);
            while reader.next_block().is_some() {
                blocks += 1;
            }
        }
        assert_eq!(blocks, 1, "block {block}, chunk {chunk}");
        // Each byte once, and one byte again a chunk: the blank line may lie across two chunks.
        let chunks = block.div_ceil(chunk);
        assert!(
            reader.searched_bytes <= block + chunks,
            "one block of {block} bytes in {chunks} chunks: {} bytes searched",
            reader.searched_bytes
        );
    }
}

#[test]
fn a_blank_line_cut_across_two_chunks_still_ends_its_block() {
    let mut reader = ChunkProcessor::new();
    reader.push_chunk(b"data: a\n");
    assert!(reader.next_block().is_none());
    reader.push_chunk(b"\ndata: b\n");
    assert_eq!(reader.next_block(), Some("data: a"));
    assert!(reader.next_block().is_none());
    reader.push_chunk(b"\n");
    assert_eq!(reader.next_block(), Some("data: b"));
    assert!(reader.next_block().is_none());
}

fn push_all_raw(chunks: &[&str]) -> String {
    let mut cp = ChunkProcessor::new();
    for chunk in chunks {
        cp.push_chunk(chunk.as_bytes());
    }
    cp.take_remaining()
}

#[test]
fn push_text_matches_crlf_normalization_across_boundaries_and_edge_cases() {
    let cases: &[&[&str]] = &[
        &[""],
        &["plain\nline\n"],
        &["", "a\r", "", "\nb", ""],
        &["\r", "\n"],
        &["\r", "x"],
        &["\r"],
        &["\r\r"],
        &["\r", "\r"],
        &["\r\r\n"],
        &["\r", "\r\n"],
        &["\r\r", "\n"],
        &["\r", "\r", "\n"],
        &["\r\r", "a"],
        &["\r", "\n\r", "\n"],
        &["foo\rbar"],
        &["a\rb\r\nc\rd"],
        &["\r\n\r\n\r\n"],
        &["\r\nabc"],
        &["a\r\nb"],
        &["a\r\n\r\nb\r\n"],
        &["你好\r\n世界\r", "\n😀\r\n"],
        &["你好\r", "世界\r\r\n"],
    ];
    for &chunks in cases {
        let joined: String = chunks.concat();
        let expected = joined.replace("\r\n", "\n");
        assert_eq!(push_all_raw(chunks), expected, "chunks={chunks:?}");
    }

    let sample = "a\r\nb\r\r\nc\rd\r\n\r\n";
    let expected = sample.replace("\r\n", "\n");
    for i in 0..=sample.len() {
        assert_eq!(
            push_all_raw(&[&sample[..i], &sample[i..]]),
            expected,
            "2-way split at {i}"
        );
        for j in i..=sample.len() {
            assert_eq!(
                push_all_raw(&[&sample[..i], &sample[i..j], &sample[j..]]),
                expected,
                "3-way split at ({i}, {j})"
            );
        }
    }

    let mut cp = ChunkProcessor::new();
    cp.push_chunk(b"data: 1\r\n\r\ndata: 2\r");
    assert_eq!(cp.next_block(), Some("data: 1"));
    assert_eq!(cp.next_block(), None);
    cp.push_chunk(b"\n\r\n");
    assert_eq!(cp.next_block(), Some("data: 2"));
    assert_eq!(cp.next_block(), None);
    assert_eq!(cp.take_remaining(), "");
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "the count a pin reads is printed for the Numbers table"
)]
fn push_chunk_crlf_and_trailing_cr_allocate_nothing_once_buffered() {
    let crlf_chunk: String = (0..10)
        .map(|i| {
            format!(
                "event: response.output_text.delta\r\ndata: {{\"type\":\"response.output_text.delta\",\"sequence_number\":{i},\"delta\":\"a dozen words of answer text that a model streams per step \"}}\r\n\r\n"
            )
        })
        .collect();

    let mut cold = ChunkProcessor::new();
    let calls_before = counting_alloc::calls();
    let bytes_before = counting_alloc::bytes();
    cold.push_chunk(crlf_chunk.as_bytes());
    let cold_calls = counting_alloc::calls() - calls_before;
    let cold_bytes = counting_alloc::bytes() - bytes_before;
    let mut cold_blocks = 0;
    while cold.next_block().is_some() {
        cold_blocks += 1;
    }

    let calls_before = counting_alloc::calls();
    let bytes_before = counting_alloc::bytes();
    cold.push_chunk(crlf_chunk.as_bytes());
    let warm_crlf_calls = counting_alloc::calls() - calls_before;
    let warm_crlf_bytes = counting_alloc::bytes() - bytes_before;
    let mut warm_crlf_blocks = 0;
    while cold.next_block().is_some() {
        warm_crlf_blocks += 1;
    }

    let split_prefix = &crlf_chunk.as_bytes()[..crlf_chunk.len() - 1];
    let split_suffix = &crlf_chunk.as_bytes()[crlf_chunk.len() - 1..];
    let calls_before = counting_alloc::calls();
    let bytes_before = counting_alloc::bytes();
    cold.push_chunk(split_prefix);
    cold.push_chunk(split_suffix);
    let warm_split_calls = counting_alloc::calls() - calls_before;
    let warm_split_bytes = counting_alloc::bytes() - bytes_before;
    let mut warm_split_blocks = 0;
    while cold.next_block().is_some() {
        warm_split_blocks += 1;
    }

    let trailing_cr_plain = format!("data: {}\n\n\r", "x".repeat(1024));
    let calls_before = counting_alloc::calls();
    let bytes_before = counting_alloc::bytes();
    cold.push_chunk(trailing_cr_plain.as_bytes());
    cold.push_chunk(b"data: tail\n\n");
    let warm_trailing_calls = counting_alloc::calls() - calls_before;
    let warm_trailing_bytes = counting_alloc::bytes() - bytes_before;
    assert_eq!(
        cold.next_block(),
        Some(format!("data: {}", "x".repeat(1024)).as_str())
    );
    assert_eq!(cold.next_block(), Some("\rdata: tail"));
    assert_eq!(cold.next_block(), None);

    eprintln!(
        "push_chunk allocs: cold_crlf={cold_calls} calls ({cold_bytes} B), \
         warm_crlf={warm_crlf_calls} calls ({warm_crlf_bytes} B), \
         warm_split_crlf={warm_split_calls} calls ({warm_split_bytes} B), \
         warm_trailing_cr={warm_trailing_calls} calls ({warm_trailing_bytes} B)"
    );

    assert_eq!(cold_blocks, 10);
    assert_eq!(warm_crlf_blocks, 10);
    assert_eq!(warm_split_blocks, 10);
    assert_eq!(cold_calls, 1, "cold 10-block CRLF chunk allocates once");
    assert_eq!(warm_crlf_calls, 0, "warm 10-block CRLF chunk");
    assert_eq!(warm_crlf_bytes, 0, "warm 10-block CRLF chunk bytes");
    assert_eq!(warm_split_calls, 0, "warm 10-block split trailing CR+LF");
    assert_eq!(
        warm_split_bytes, 0,
        "warm 10-block split trailing CR+LF bytes"
    );
    assert_eq!(warm_trailing_calls, 0, "warm plain chunk with trailing CR");
    assert_eq!(
        warm_trailing_bytes, 0,
        "warm plain chunk with trailing CR bytes"
    );
}
