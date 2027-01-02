use futures::StreamExt;

use super::*;

fn bytes_stream(
    chunks: Vec<&str>,
) -> impl Stream<Item = Result<Bytes, reqwest::Error>> + Send + Unpin + 'static {
    let owned: Vec<Result<Bytes, reqwest::Error>> = chunks
        .into_iter()
        .map(|s| Ok(Bytes::from(s.to_string())))
        .collect();
    futures::stream::iter(owned)
}

#[tokio::test]
async fn test_sse_parses_openai_format() {
    let raw = "data: {\"id\":\"1\",\"choices\":[]}\n\ndata: {\"id\":\"2\",\"choices\":[]}\n\ndata: [DONE]\n\n";
    let stream = sse_stream(bytes_stream(vec![raw]));
    let results: Vec<_> = stream.collect().await;
    let events: Vec<SseEvent> = results
        .into_iter()
        .map(|r| r.expect("unexpected SSE parse error"))
        .collect();
    assert_eq!(events.len(), 2);
    assert!(events[0].data.contains("\"id\":\"1\""));
    assert!(events[1].data.contains("\"id\":\"2\""));
    assert!(events[0].event.is_none());
}

#[tokio::test]
async fn test_sse_parses_anthropic_format() {
    let raw = "event: message_start\ndata: {\"message\":{\"id\":\"msg_1\"}}\n\nevent: content_block_delta\ndata: {\"delta\":{\"text\":\"hi\"}}\n\n";
    let stream = sse_stream(bytes_stream(vec![raw]));
    let results: Vec<_> = stream.collect().await;
    let events: Vec<SseEvent> = results
        .into_iter()
        .map(|r| r.expect("unexpected SSE parse error"))
        .collect();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].event.as_deref(), Some("message_start"));
    assert_eq!(events[1].event.as_deref(), Some("content_block_delta"));
}

#[tokio::test]
async fn test_sse_multi_chunk_split() {
    let stream = sse_stream(bytes_stream(vec![
        "data: {\"id\":",
        "\"1\",\"choices\":[]}\n\ndata: [DONE]\n\n",
    ]));
    let results: Vec<_> = stream.collect().await;
    let events: Vec<SseEvent> = results
        .into_iter()
        .map(|r| r.expect("unexpected SSE parse error"))
        .collect();
    assert_eq!(events.len(), 1);
    assert!(events[0].data.contains("\"id\":\"1\""));
}

#[tokio::test]
async fn test_sse_done_terminates_stream() {
    let raw = "data: {\"id\":\"1\"}\n\ndata: [DONE]\n\ndata: {\"id\":\"2\"}\n\n";
    let stream = sse_stream(bytes_stream(vec![raw]));
    let results: Vec<_> = stream.collect().await;
    let events: Vec<SseEvent> = results
        .into_iter()
        .map(|r| r.expect("unexpected SSE parse error"))
        .collect();
    assert_eq!(events.len(), 1);
    assert!(events[0].data.contains("\"id\":\"1\""));
}

#[tokio::test]
async fn test_sse_stale_event_type_not_leaked() {
    let raw = "event: stale\n\ndata: {\"id\":\"1\"}\n\n";
    let stream = sse_stream(bytes_stream(vec![raw]));
    let results: Vec<_> = stream.collect().await;
    let events: Vec<SseEvent> = results
        .into_iter()
        .map(|r| r.expect("unexpected SSE parse error"))
        .collect();
    assert_eq!(events.len(), 1);
    assert!(events[0].data.contains("\"id\":\"1\""));
    assert!(events[0].event.is_none());
}

#[tokio::test]
async fn test_sse_multibyte_utf8_split_across_chunks() {
    let prefix = b"data: {\"text\":\"caf";
    let e_acute_byte1: &[u8] = &[0xC3]; // first byte of 'é'
    let e_acute_byte2: &[u8] = &[0xA9]; // second byte of 'é'
    let suffix = b"\"}\n\ndata: [DONE]\n\n";

    let chunk1: Vec<u8> = [prefix.as_slice(), e_acute_byte1].concat();
    let chunk2: Vec<u8> = [e_acute_byte2, suffix.as_slice()].concat();

    let owned: Vec<Result<Bytes, reqwest::Error>> =
        vec![Ok(Bytes::from(chunk1)), Ok(Bytes::from(chunk2))];
    let byte_stream = futures::stream::iter(owned);
    let stream = sse_stream(byte_stream);
    let results: Vec<_> = stream.collect().await;
    let events: Vec<SseEvent> = results
        .into_iter()
        .map(|r| r.expect("unexpected SSE parse error"))
        .collect();
    assert_eq!(events.len(), 1);
    assert!(events[0].data.contains("café"));
}

fn raw_chunks_stream(
    chunks: Vec<&'static [u8]>,
) -> impl Stream<Item = Result<Bytes, reqwest::Error>> + Send + Unpin + 'static {
    let owned: Vec<Result<Bytes, reqwest::Error>> = chunks
        .into_iter()
        .map(|c| Ok(Bytes::from_static(c)))
        .collect();
    futures::stream::iter(owned)
}

#[tokio::test]
async fn test_sse_invalid_utf8_recovers_without_stalling() {
    let stream = sse_stream(raw_chunks_stream(vec![
        b"data: bad\xff\n\n",
        b"data: next\n\n",
    ]));
    let events: Vec<SseEvent> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(|r| r.expect("unexpected SSE parse error"))
        .collect();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].data, "bad\u{FFFD}");
    assert_eq!(events[1].data, "next");
}

#[tokio::test]
async fn test_sse_invalid_utf8_mixed_with_split_multibyte_and_eof() {
    let stream = sse_stream(raw_chunks_stream(vec![
        b"data: \xf0\x9f",
        b"ok\n\n",
        b"data: a\xff\xfeb\n\n",
        b"data: \xff\xf0\x9f",
        b"\x98\x80\n\n",
        b"data: ",
        b"\xf0",
        b"\x9f",
        b"\x98",
        b"\x80",
        b"\n\n",
        b"data: tail\xe2\x82",
    ]));
    let events: Vec<SseEvent> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(|r| r.expect("unexpected SSE parse error"))
        .collect();
    let payloads: Vec<&str> = events.iter().map(|e| e.data.as_str()).collect();
    assert_eq!(
        payloads,
        vec![
            "\u{FFFD}ok",
            "a\u{FFFD}\u{FFFD}b",
            "\u{FFFD}\u{1F600}",
            "\u{1F600}",
            "tail\u{FFFD}",
        ]
    );
}

#[test]
fn test_append_utf8_chunk_bounds_incomplete_buffer() {
    let mut buffer = String::new();
    let mut incomplete = Vec::new();
    append_utf8_chunk(&mut buffer, &mut incomplete, b"bad\xffok");
    assert_eq!(buffer, "bad\u{FFFD}ok");
    assert!(incomplete.is_empty());

    append_utf8_chunk(&mut buffer, &mut incomplete, b"\xf0\x9f");
    assert_eq!(incomplete, [0xF0, 0x9F]);
    append_utf8_chunk(&mut buffer, &mut incomplete, b"");
    assert_eq!(incomplete, [0xF0, 0x9F]);
    append_utf8_chunk(&mut buffer, &mut incomplete, b"\x98\x80");
    assert_eq!(buffer, "bad\u{FFFD}ok\u{1F600}");
    assert!(incomplete.is_empty());
}
