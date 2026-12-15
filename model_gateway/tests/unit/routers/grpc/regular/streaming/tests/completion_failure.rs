//! Deliver each prompt's first token to the connection before reading the burst behind it.
//! The body contributes one yield after its first frame, which any first flush can claim,
//! even a finish without tokens. A first token in that frame needs one hand-off yield.
//! Any later first-token frame needs two, as in Messages, whose first frame precedes the token.
//!
//! As in chat, flush buffered chunks before returning a decode failure after the first frame.
//! The same ordering applies if finishing an open choice fails at the engine's end.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use futures::{future::try_join_all, StreamExt as _};
use llm_tokenizer::{
    traits::{Decoder, Encoder, Encoding, TokenIdType, Tokenizer},
    SpecialTokens,
};
use openai_protocol::common::StringOrArray;
use serde_json::{json, Value};
use tokio::{sync::oneshot, task::JoinHandle};

use super::{
    super::*,
    eof::{
        chunk, chunk_of_ids, complete, dispatch, gated_stream, processor, pull, scripted_stream,
        staged_stream, CharacterTokenizer,
    },
};
use crate::routers::common::sse::sse_channel;

/// A one-choice streamed completion of up to 16 tokens, no stop.
fn completion_spec() -> CompletionResponseSpec {
    let request: openai_protocol::completion::CompletionRequest = serde_json::from_value(json!({
        "model": "eof-test", "prompt": "test", "stream": true, "max_tokens": 16
    }))
    .expect("a completion request");
    CompletionResponseSpec::new(&request, Vec::new())
}

fn completion_spec_with_echo() -> CompletionResponseSpec {
    let request: openai_protocol::completion::CompletionRequest = serde_json::from_value(json!({
        "model": "eof-test", "prompt": "test", "stream": true, "max_tokens": 16, "echo": true
    }))
    .expect("a completion request");
    CompletionResponseSpec::new(&request, Vec::new())
}

fn text_of(frames: &[Bytes]) -> String {
    frames
        .iter()
        .flat_map(|frame| {
            std::str::from_utf8(frame)
                .expect("UTF-8 SSE")
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|data| serde_json::from_str::<Value>(data).expect("SSE JSON"))
                .collect::<Vec<Value>>()
        })
        .filter_map(|event| event["choices"][0]["text"].as_str().map(str::to_owned))
        .collect()
}

/// Opening the gate releases the later prompt's first token and its whole burst together.
async fn later_prompt_stream() -> (oneshot::Sender<()>, ProtoStream, JoinHandle<()>) {
    let (later_tx, later) = oneshot::channel();
    let (later_stream, later_server) = staged_stream(
        vec![(
            Some(later),
            vec![
                chunk(0, "x"),
                chunk(0, "y"),
                chunk(0, "z"),
                complete(0, "stop"),
            ],
        )],
        "0",
    )
    .await;
    (later_tx, later_stream, later_server)
}

/// As in batch fan-out, both prompts share the body's first-frame flag.
async fn two_prompt_reading(
    first_stream: ProtoStream,
    first_spec: CompletionResponseSpec,
    prompt_text: String,
    later_stream: ProtoStream,
    tokenizer: Arc<dyn Tokenizer>,
    tx: SseSender,
) -> ReadingEnd {
    let processor = processor();
    let spec = completion_spec();
    let body_first_frame = AtomicBool::new(false);
    let outcomes = try_join_all([
        processor.process_completion_streaming_chunks(
            first_stream,
            dispatch(),
            Arc::clone(&tokenizer),
            (None, None, false, false, false),
            &first_spec,
            &prompt_text,
            0,
            &tx,
            Some(&body_first_frame),
        ),
        processor.process_completion_streaming_chunks(
            later_stream,
            dispatch(),
            tokenizer,
            (None, None, false, false, false),
            &spec,
            "",
            1,
            &tx,
            Some(&body_first_frame),
        ),
    ])
    .await;
    assert!(outcomes.is_ok(), "{:?}", outcomes.err());
    ReadingEnd::Complete
}

/// The second yield leaves a pull pending so the connection can write `x` before the burst.
async fn a_later_prompts_first_token_yields_twice(
    body: &mut DrivenBody,
    gate: oneshot::Sender<()>,
) {
    gate.send(()).expect("the later prompt's gate");
    let later_first = body
        .next()
        .await
        .expect("the body ends only after the later prompt's first token")
        .expect("a write");
    let later_first = String::from_utf8(later_first.to_vec()).expect("text");
    assert!(
        later_first.contains(r#""text":"x""#) && !later_first.contains(r#""text":"y""#),
        "the later prompt's first token leaves alone: {later_first}"
    );
    let next = pull(body).await;
    assert!(
        next.is_pending(),
        "the pull after a later prompt's first-token frame must be pending, not its burst: {next:?}"
    );
    let next = pull(body).await;
    let Poll::Ready(Some(Ok(burst))) = next else {
        panic!("the pull after the pending one is the burst's frame: {next:?}");
    };
    let burst = String::from_utf8(burst.to_vec()).expect("text");
    assert!(
        burst.contains(r#""text":"y""#) && burst.contains(r#""text":"z""#),
        "the chunks ready behind the later prompt's first token share a frame: {burst}"
    );
}

/// A second hand-off yield would leave the pull meant for the burst pending too.
#[tokio::test]
async fn the_first_tokens_frame_is_pending_to_the_connection_before_the_burst_is_read_on_the_completion_stream(
) {
    let (stream, server) = scripted_stream(
        vec![
            chunk(0, "a"),
            chunk(0, "b"),
            chunk(0, "c"),
            chunk(0, "d"),
            complete(0, "stop"),
        ],
        "0",
    )
    .await;
    let (tx, rx) = driven_channel();
    let processor = processor();
    let spec = completion_spec();
    let reading = async move {
        let result = processor
            .process_completion_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                &spec,
                "",
                0,
                &tx,
                None,
            )
            .await;
        assert!(result.is_ok(), "{:?}", result.err());
        ReadingEnd::Complete
    };
    let mut body = DrivenBody::new(Box::pin(reading), rx);
    let first = body
        .next()
        .await
        .expect("the body ends only after the first token")
        .expect("a write");
    let first = String::from_utf8(first.to_vec()).expect("text");
    assert!(
        first.contains(r#""text":"a""#) && !first.contains(r#""text":"b""#),
        "the body's first frame is the first token's, alone: {first}"
    );
    let next = pull(&mut body).await;
    assert!(
        next.is_pending(),
        "the pull after the first token's frame must be pending, not a frame: {next:?}"
    );
    let next = pull(&mut body).await;
    let Poll::Ready(Some(Ok(burst))) = next else {
        panic!("the pull after the pending one is the burst's frame: {next:?}");
    };
    let burst = String::from_utf8(burst.to_vec()).expect("text");
    assert!(
        burst.contains(r#""text":"b""#) && burst.contains(r#""text":"d""#),
        "the chunks ready behind the first token share a frame: {burst}"
    );
    let rest: Vec<_> = body.collect().await;
    assert!(
        rest.iter().all(Result::is_ok),
        "the stream ends without a failed write: {rest:?}"
    );
    server.abort();
}

/// The second chunk must still be buffered when decoding fails, so make both chunks after
/// the first frame ready in the same poll.
#[tokio::test]
async fn a_chunk_that_fails_to_decode_after_the_first_frame_flushes_the_chunks_written_ahead_of_it()
{
    let (gate, gated) = oneshot::channel();
    let (stream, server) = staged_stream(
        vec![
            (None, vec![chunk(0, "hi")]),
            (
                Some(gated),
                vec![
                    chunk(0, " there"),
                    chunk_of_ids(0, vec![0xD800]),
                    complete(0, "stop"),
                ],
            ),
        ],
        "0",
    )
    .await;
    let spec = completion_spec();
    let (tx, mut rx) = sse_channel();
    let processor = processor();
    let reading = async {
        let result = processor
            .process_completion_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                &spec,
                "",
                0,
                &tx,
                None,
            )
            .await;
        drop(tx);
        result
    };
    let reader = async {
        let mut frames = Vec::new();
        frames.push(rx.recv().await.expect("a frame").expect("a write"));
        gate.send(()).expect("the reader waits at the gate");
        while let Some(frame) = rx.recv().await {
            frames.push(frame.expect("a write"));
        }
        frames
    };
    let (result, frames) = tokio::join!(reading, reader);
    server.abort();
    let Err(failure) = result else {
        panic!("the chunk the tokenizer cannot decode fails the stream");
    };
    assert!(
        format!("{failure:?}").contains("decode"),
        "the failure names the decode: {failure:?}"
    );
    assert_eq!(
        text_of(&frames),
        "hi there",
        "every chunk written ahead of the failure reached the client: {frames:?}"
    );
}

/// `CharacterTokenizer` would reject the surrogate while reading. Both plain and eager steps
/// must keep it in the decode window without text or error so only the finish fails.
#[derive(Default)]
struct HoldsAnUndecodableId {
    inner: CharacterTokenizer,
}

impl Encoder for HoldsAnUndecodableId {
    fn encode(&self, text: &str, add_special_tokens: bool) -> anyhow::Result<Encoding> {
        self.inner.encode(text, add_special_tokens)
    }

    fn encode_batch(
        &self,
        texts: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        self.inner.encode_batch(texts, add_special_tokens)
    }
}

impl Decoder for HoldsAnUndecodableId {
    fn decode(&self, ids: &[TokenIdType], skip_special_tokens: bool) -> anyhow::Result<String> {
        self.inner.decode(ids, skip_special_tokens)
    }

    fn decode_step(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> anyhow::Result<Option<String>> {
        if token_id == 0xD800 {
            ids.push(token_id);
            return Ok(None);
        }
        self.inner
            .decode_step(token_id, ids, prefix, prefix_index, skip_special_tokens)
    }

    fn decode_step_eager(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> anyhow::Result<Option<String>> {
        if token_id == 0xD800 {
            ids.push(token_id);
            return Ok(None);
        }
        self.inner
            .decode_step_eager(token_id, ids, prefix, prefix_index, skip_special_tokens)
    }
}

impl Tokenizer for HoldsAnUndecodableId {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        self.inner.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<TokenIdType> {
        self.inner.token_to_id(token)
    }

    fn id_to_token(&self, id: TokenIdType) -> Option<String> {
        self.inner.id_to_token(id)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Without a `Complete`, open choices finish in order. The stop prefix holds `q` until choice 0
/// finishes, leaving it buffered when choice 1 fails.
#[tokio::test]
async fn a_failed_finish_of_a_later_choice_flushes_the_earlier_choice_s_tail_written_ahead_of_it() {
    let (stream, server) = staged_stream(
        vec![(
            None,
            vec![
                chunk(0, "hi"),
                chunk(1, "yo"),
                chunk(0, "q"),
                chunk_of_ids(1, vec![0xD800]),
            ],
        )],
        "0",
    )
    .await;
    let request: openai_protocol::completion::CompletionRequest = serde_json::from_value(json!({
        "model": "eof-test", "prompt": "test", "stream": true, "max_tokens": 16, "n": 2
    }))
    .expect("a two-choice completion request");
    let spec = CompletionResponseSpec::new(&request, Vec::new());
    let (tx, mut rx) = sse_channel();
    let processor = processor();
    let reading = async {
        let result = processor
            .process_completion_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(HoldsAnUndecodableId::default()),
                (
                    Some(StringOrArray::Array(vec!["qzz".to_string()])),
                    None,
                    false,
                    false,
                    false,
                ),
                &spec,
                "",
                0,
                &tx,
                None,
            )
            .await;
        drop(tx);
        result
    };
    let reader = async {
        let mut frames = Vec::new();
        while let Some(frame) = rx.recv().await {
            frames.push(frame.expect("a write"));
        }
        frames
    };
    let (result, frames) = tokio::join!(reading, reader);
    server.abort();
    let Err(failure) = result else {
        panic!("choice 1's failed finish fails the stream");
    };
    assert!(
        failure.to_string().contains("character"),
        "the failure is the held id's decode at the finish: {failure}"
    );
    assert_eq!(
        text_of(&frames),
        "hiyoq",
        "choice 0's held tail (q) reached the client ahead of choice 1's failed finish: {frames:?}"
    );
}

#[tokio::test]
async fn a_later_prompts_first_token_is_pending_to_the_connection_before_its_burst_on_a_batched_completion_stream(
) {
    let (first_end_tx, first_end) = oneshot::channel();
    let (first_stream, first_server) = gated_stream(
        vec![chunk(0, "a")],
        first_end,
        vec![complete(0, "stop")],
        "0",
    )
    .await;
    let (later_tx, later_stream, later_server) = later_prompt_stream().await;
    let (tx, rx) = driven_channel();
    let reading = two_prompt_reading(
        first_stream,
        completion_spec(),
        String::new(),
        later_stream,
        Arc::new(CharacterTokenizer::default()),
        tx,
    );
    let mut body = DrivenBody::new(Box::pin(reading), rx);
    let first = body
        .next()
        .await
        .expect("the body ends only after the first prompt's first token")
        .expect("a write");
    let first = String::from_utf8(first.to_vec()).expect("text");
    assert!(
        first.contains(r#""text":"a""#),
        "the body's first frame is the first prompt's first token: {first}"
    );
    let next = pull(&mut body).await;
    assert!(
        next.is_pending(),
        "the pull after the body's first frame must be pending: {next:?}"
    );
    a_later_prompts_first_token_yields_twice(&mut body, later_tx).await;
    first_end_tx.send(()).expect("the first prompt's end");
    let rest: Vec<_> = body.collect().await;
    assert!(
        rest.iter().all(Result::is_ok),
        "the stream ends without a failed write: {rest:?}"
    );
    first_server.abort();
    later_server.abort();
}

#[tokio::test]
async fn an_earlier_prompts_token_less_finish_is_the_bodys_first_frame_and_a_later_prompts_first_token_yields_twice(
) {
    let (first_stream, first_server) = scripted_stream(vec![complete(0, "stop")], "0").await;
    let (later_tx, later_stream, later_server) = later_prompt_stream().await;
    let (tx, rx) = driven_channel();
    let reading = two_prompt_reading(
        first_stream,
        completion_spec(),
        String::new(),
        later_stream,
        Arc::new(CharacterTokenizer::default()),
        tx,
    );
    let mut body = DrivenBody::new(Box::pin(reading), rx);
    let first = body
        .next()
        .await
        .expect("the body ends only after the first prompt's finish")
        .expect("a write");
    let first = String::from_utf8(first.to_vec()).expect("text");
    assert!(
        first.contains(r#""finish_reason":"stop""#) && !first.contains(r#""text":"x""#),
        "the body's first frame is the first prompt's finish, with no token: {first}"
    );
    let next = pull(&mut body).await;
    assert!(
        next.is_pending(),
        "the pull after the body's first frame must be pending: {next:?}"
    );
    a_later_prompts_first_token_yields_twice(&mut body, later_tx).await;
    let rest: Vec<_> = body.collect().await;
    assert!(
        rest.iter().all(Result::is_ok),
        "the stream ends without a failed write: {rest:?}"
    );
    first_server.abort();
    later_server.abort();
}

/// Read the counters at frame delivery to detect read-ahead. `decoded` includes eager steps.
/// `eager` counts only those steps. `byte_fallback` reports the vocabulary's fallback policy.
#[derive(Default)]
pub(super) struct CountsDecodedTokens {
    inner: CharacterTokenizer,
    pub(super) decoded: AtomicUsize,
    pub(super) eager: AtomicUsize,
    byte_fallback: bool,
}

impl CountsDecodedTokens {
    pub(super) fn with_byte_fallback() -> Self {
        Self {
            byte_fallback: true,
            ..Self::default()
        }
    }
}

impl Encoder for CountsDecodedTokens {
    fn encode(&self, text: &str, add_special_tokens: bool) -> anyhow::Result<Encoding> {
        self.inner.encode(text, add_special_tokens)
    }

    fn encode_batch(
        &self,
        texts: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        self.inner.encode_batch(texts, add_special_tokens)
    }
}

impl Decoder for CountsDecodedTokens {
    fn decode(&self, ids: &[TokenIdType], skip_special_tokens: bool) -> anyhow::Result<String> {
        self.inner.decode(ids, skip_special_tokens)
    }

    fn uses_byte_fallback(&self) -> bool {
        self.byte_fallback
    }

    fn decode_step(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> anyhow::Result<Option<String>> {
        self.decoded.fetch_add(1, Ordering::Relaxed);
        self.inner
            .decode_step(token_id, ids, prefix, prefix_index, skip_special_tokens)
    }

    fn decode_step_eager(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> anyhow::Result<Option<String>> {
        self.decoded.fetch_add(1, Ordering::Relaxed);
        self.eager.fetch_add(1, Ordering::Relaxed);
        self.inner
            .decode_step_eager(token_id, ids, prefix, prefix_index, skip_special_tokens)
    }
}

impl Tokenizer for CountsDecodedTokens {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        self.inner.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<TokenIdType> {
        self.inner.token_to_id(token)
    }

    fn id_to_token(&self, id: TokenIdType) -> Option<String> {
        self.inner.id_to_token(id)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// An oversized echo makes the writer send the first token without a reader flush. The writer
/// must yield there so the next chunk needs no first-token hand-off.
#[tokio::test]
async fn an_earlier_prompts_echo_past_the_flush_size_is_the_bodys_first_frame_and_a_later_prompts_first_token_yields_twice(
) {
    let prompt_text = "p".repeat(CHUNK_FLUSH_BYTES + 1);
    let (first_end_tx, first_end) = oneshot::channel();
    let (first_stream, first_server) = gated_stream(
        vec![chunk(0, "a"), chunk(0, "b"), chunk(0, "c"), chunk(0, "d")],
        first_end,
        vec![complete(0, "stop")],
        "0",
    )
    .await;
    let (later_tx, later_stream, later_server) = later_prompt_stream().await;
    let (tx, rx) = driven_channel();
    let tokenizer = Arc::new(CountsDecodedTokens::default());
    let decoding = Arc::clone(&tokenizer);
    let reading = two_prompt_reading(
        first_stream,
        completion_spec_with_echo(),
        prompt_text,
        later_stream,
        decoding,
        tx,
    );
    let mut body = DrivenBody::new(Box::pin(reading), rx);
    let first = body
        .next()
        .await
        .expect("the body ends only after the first prompt's first chunk")
        .expect("a write");
    let first_len = first.len();
    let first = String::from_utf8(first.to_vec()).expect("text");
    assert!(
        first_len > CHUNK_FLUSH_BYTES
            && first.contains(r#""text":"ppp"#)
            && first.contains(r#"pa""#)
            && !first.contains(r#""text":"b""#),
        "the body's first frame is the first prompt's echo and first token, past the flush size, alone: {first_len} bytes"
    );
    assert_eq!(
        tokenizer.decoded.load(Ordering::Relaxed),
        1,
        "only the first chunk's token is decoded when the body hands the first frame out"
    );
    let next = pull(&mut body).await;
    assert!(
        next.is_pending(),
        "the pull after the body's first frame must be pending: {next:?}"
    );
    let next = pull(&mut body).await;
    let Poll::Ready(Some(Ok(burst))) = next else {
        panic!("the pull after the pending one is the first prompt's burst: {next:?}");
    };
    let burst = String::from_utf8(burst.to_vec()).expect("text");
    assert!(
        burst.contains(r#""text":"b""#)
            && burst.contains(r#""text":"d""#)
            && !burst.contains(r#""text":"x""#),
        "the chunks ready behind the first prompt's first chunk share a frame: {burst}"
    );
    a_later_prompts_first_token_yields_twice(&mut body, later_tx).await;
    first_end_tx.send(()).expect("the first prompt's end");
    let rest: Vec<_> = body.collect().await;
    assert!(
        rest.iter().all(Result::is_ok),
        "the stream ends without a failed write: {rest:?}"
    );
    first_server.abort();
    later_server.abort();
}
