//! The frame buffer of a streamed chat completion: it holds no block while
//! the stream waits for its engine's first message and takes its block of
//! the first size before the stream's first frame, whichever frame that is.

use openai_protocol::{chat::ChatCompletionRequest, validated::Normalizable};

use super::{
    super::*,
    eof::{dispatch, processor, CharacterTokenizer},
};

/// The size of the block every chat stream's frames are written into.
const FRAME_BLOCK: usize = 4096;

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
    assert_eq!(stream.sse_buffer.capacity(), FRAME_BLOCK);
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
        FRAME_BLOCK,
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
    assert_eq!(stream.sse_buffer.capacity(), FRAME_BLOCK);
}
