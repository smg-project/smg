//! The frame buffer of a streamed chat completion: it holds no block while
//! the stream waits for its engine's first message and takes its block of
//! the first size before the stream's first frame, whichever frame that is.
//! The event buffer of a Messages stream: its first frame is `message_start`,
//! written at the open, so it opens on a block of that first size, keeps the
//! one block while its engine paces, and takes a burst's room in one step.

use openai_protocol::{chat::ChatCompletionRequest, validated::Normalizable};

use super::{
    super::*,
    eof::{chunk, complete, dispatch, messages_spec, processor, staged_stream, CharacterTokenizer},
};

/// The spec of a streamed chat request whose client asked for the usage
/// chunk.
fn spec_with_usage() -> ChatResponseSpec {
    let mut request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "frame-buffer-test",
        "messages": [],
        "stream": true,
        "stream_options": { "include_usage": true },
    }))
    .expect("chat request");
    request.normalize();
    ChatResponseSpec::from(&request)
}

/// A chat stream as the driver opens it, before the engine's first message.
fn open_stream<'a>(
    processor: &'a StreamingProcessor,
    dispatch: &'a context::DispatchMetadata,
    spec: &'a ChatResponseSpec,
    tx: &'a SseSender,
    prompt_text: Option<String>,
) -> ChatStream<'a> {
    ChatStream::open(
        processor,
        dispatch,
        Arc::new(CharacterTokenizer::default()),
        (None, None, false, false, false),
        spec,
        tx,
        None,
        Instant::now(),
        None,
        prompt_text,
    )
}

#[tokio::test]
async fn a_chat_stream_holds_no_frame_block_until_its_first_choice_opens() {
    let (processor, dispatch, spec) = (processor(false), dispatch(), spec_with_usage());
    let (tx, _rx) = sse_channel();
    let mut stream = open_stream(&processor, &dispatch, &spec, &tx, None);
    assert_eq!(
        stream.sse_buffer.capacity(),
        0,
        "a stream waiting for its engine holds no frame block"
    );

    stream.open_choice(0).await.expect("the role chunk");
    assert!(!stream.sse_buffer.is_empty(), "the role chunk is written");
    assert_eq!(stream.sse_buffer.capacity(), CHAT_FIRST_BLOCK);
}

#[tokio::test]
async fn an_echoed_prompt_leaves_in_its_own_frame_and_the_block_is_laid_behind_it() {
    let (processor, dispatch, spec) = (processor(false), dispatch(), spec_with_usage());
    let (tx, mut rx) = sse_channel();
    let mut stream = open_stream(
        &processor,
        &dispatch,
        &spec,
        &tx,
        Some("a prompt".to_string()),
    );

    stream.open_choice(0).await.expect("the prompt chunk");
    let frame = rx.recv().await.expect("a frame").expect("its bytes");
    assert!(
        frame.windows(8).any(|window| window == b"a prompt"),
        "the prompt rides the opening chunk"
    );
    assert!(
        stream.sse_buffer.is_empty(),
        "the prompt chunk left in a frame of its own"
    );
    assert_eq!(
        stream.sse_buffer.capacity(),
        CHAT_FIRST_BLOCK,
        "the delta behind the prompt chunk finds the block"
    );
}

#[tokio::test]
async fn the_usage_chunk_of_a_stream_no_choice_opened_finds_the_frame_block() {
    let (processor, dispatch, spec) = (processor(false), dispatch(), spec_with_usage());
    let (tx, _rx) = sse_channel();
    let mut stream = open_stream(&processor, &dispatch, &spec, &tx, None);

    let final_usage = stream.final_usage();
    stream.write_usage_chunk(final_usage.as_ref());
    assert!(
        !stream.sse_buffer.is_empty(),
        "the stream closes with a usage chunk"
    );
    assert_eq!(stream.sse_buffer.capacity(), CHAT_FIRST_BLOCK);
}

/// A Messages stream on the fixtures' processor, waiting for its engine.
fn open_messages_stream<'a>(
    processor: &'a StreamingProcessor,
    dispatch: &'a context::DispatchMetadata,
    spec: &'a MessagesResponseSpec,
    tx: &'a SseSender,
) -> MessagesStream<'a> {
    MessagesStream::open(
        processor,
        dispatch,
        Arc::new(CharacterTokenizer::default()),
        (None, None, false, false, true),
        spec,
        tx,
        None,
        Instant::now(),
        None,
    )
    .expect("the stream opens")
}

#[tokio::test]
async fn a_messages_stream_keeps_one_block_of_the_first_size_while_its_engine_paces() {
    let (processor, dispatch, spec) = (processor(false), dispatch(), messages_spec(false));
    let (tx, mut rx) = sse_channel();
    let mut stream = open_messages_stream(&processor, &dispatch, &spec, &tx);
    assert_eq!(
        stream.sse_buffer.capacity(),
        CHAT_FIRST_BLOCK,
        "a stream waiting for its engine holds a block of the first size"
    );

    stream.send_message_start().await.expect("the start event");
    // Each frame leaves and is dropped before the next write, as a paced
    // engine's does: several blocks' worth of deltas run through the one.
    let mut written = 0;
    while written < 4 * CHAT_FIRST_BLOCK {
        StreamingProcessor::flush_chunks(&tx, &mut stream.sse_buffer)
            .await
            .expect("the frame leaves");
        written += rx.recv().await.expect("a frame").expect("a write").len();
        StreamingProcessor::take_burst_room(&mut stream.sse_buffer);
        StreamingProcessor::write_text_delta(&tx, &mut stream.sse_buffer, 0, "a")
            .await
            .expect("a delta");
        assert!(
            stream.sse_buffer.capacity() <= CHAT_FIRST_BLOCK,
            "a paced stream stays in its first block: {} bytes of room after {written} written",
            stream.sse_buffer.capacity()
        );
    }
}

#[tokio::test]
async fn a_burst_on_a_messages_stream_takes_its_frames_room_in_one_step() {
    let (processor, dispatch, spec) = (processor(false), dispatch(), messages_spec(false));
    let (tx, _rx) = sse_channel();
    let mut stream = open_messages_stream(&processor, &dispatch, &spec, &tx);

    // The engine's messages ready at once: nothing leaves between them.
    while stream.sse_buffer.len() < CHAT_BURST_MARK {
        StreamingProcessor::take_burst_room(&mut stream.sse_buffer);
        assert_eq!(
            stream.sse_buffer.capacity(),
            CHAT_FIRST_BLOCK,
            "under the mark the stream keeps its first block"
        );
        StreamingProcessor::write_text_delta(&tx, &mut stream.sse_buffer, 0, "a")
            .await
            .expect("a delta");
    }
    StreamingProcessor::take_burst_room(&mut stream.sse_buffer);
    assert!(
        stream.sse_buffer.capacity() >= CHAT_BURST_ROOM,
        "a burst's frame has its room: {} bytes",
        stream.sse_buffer.capacity()
    );
}

#[tokio::test]
async fn the_messages_loop_takes_a_bursts_room_while_it_reads_its_engine() {
    // The first token, then a burst behind it: every message of the engine
    // ready at one poll, their frames past the mark and under the flush bound.
    let mut messages: Vec<_> = (0..40).map(|_| chunk(0, "a")).collect();
    messages.push(complete(0, "stop"));
    let (mut engine, server) = staged_stream(vec![(None, messages)], "0").await;
    let (processor, dispatch, spec) = (processor(false), dispatch(), messages_spec(false));
    let (tx, mut rx) = sse_channel();
    let mut stream = open_messages_stream(&processor, &dispatch, &spec, &tx);

    stream.send_message_start().await.expect("the start event");
    stream.read_engine(&mut engine).await.expect("the read");
    server.abort();

    // `message_start`, the first token's frame, then the burst's one frame:
    // the channel still holds all three.
    let mut sizes = Vec::new();
    while let Ok(frame) = rx.try_recv() {
        sizes.push(frame.expect("a write").len());
    }
    assert_eq!(
        sizes.len(),
        3,
        "the start, the first token, the burst: {sizes:?}"
    );
    let burst = sizes[2];
    assert!(
        burst >= CHAT_BURST_MARK,
        "the burst's frame is past the mark: {sizes:?}"
    );
    // The frame was split off the block the loop took at the mark: with what
    // the buffer has left of that block it makes a burst's room. Doubled up
    // from the first block, the two made a smaller block.
    assert!(
        burst + stream.sse_buffer.capacity() >= CHAT_BURST_ROOM,
        "the loop took the burst's room: a frame of {burst} bytes, {} bytes left of its block",
        stream.sse_buffer.capacity()
    );
}
