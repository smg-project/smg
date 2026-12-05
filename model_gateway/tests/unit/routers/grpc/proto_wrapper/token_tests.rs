//! The cases of the tokens a worker's stream states to Grand Central
//! ahead of its end: the report layer reads them off the frames it
//! passes, by the rules a request's usage is made by, and adds them
//! through the handle on its request's end.

use std::sync::Arc;

use smg_grpc_client::{
    mlx_proto as mlx, sglang_proto as sglang, tokenspeed_proto as tokenspeed,
    trtllm_proto as trtllm, vllm_proto as vllm,
};
use smg_worker::identity::basic::Worker;

use super::{
    FirstItem, PrefillCachedTokens, ProtoGenerateComplete, ProtoGenerateResponse,
    ProtoResponseVariant, ProtoStream,
};
use crate::routers::{
    common::placement::{
        tests::{heard_pair, heard_request, Heard},
        RequestEnd, SharedEnd,
    },
    grpc::{
        backend_client::BasicWorkerBuilder,
        common::response_formatting::TokenCounts,
        regular::streaming::tests::eof::{chunk, scripted_stream},
    },
};

/// The terminal frame of the choice at `index`, with its two counts.
fn completed(index: u32, prompt_tokens: u32, completion_tokens: u32) -> vllm::GenerateComplete {
    vllm::GenerateComplete {
        index,
        finish_reason: "stop".to_owned(),
        prompt_tokens,
        completion_tokens,
        ..Default::default()
    }
}

/// [`completed`] whose engine says that `cached_tokens` of its prompt came
/// from its cache.
fn hit(
    index: u32,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
) -> vllm::GenerateComplete {
    vllm::GenerateComplete {
        cached_tokens,
        ..completed(index, prompt_tokens, completion_tokens)
    }
}

/// `complete` as the worker's stream carries it.
fn frame(complete: &vllm::GenerateComplete) -> vllm::GenerateResponse {
    let complete = vllm::generate_response::Response::Complete(complete.clone());
    vllm::GenerateResponse {
        response: Some(complete),
    }
}

/// A worker's stream of `frames` that ends with `grpc_status`, telling its
/// end through `end`, read to that end.
async fn read_through(
    end: RequestEnd,
    frames: Vec<vllm::GenerateResponse>,
    grpc_status: &'static str,
) {
    let (mut stream, _server) = scripted_stream(frames, grpc_status).await;
    stream.report_through(end);
    while stream.next().await.is_some() {}
}

/// The ends `heard` holds, in the order the stage heard them.
fn ends(heard: &Heard) -> Vec<String> {
    let heard = heard.lock().expect("the stage heard");
    let ends = heard.iter().filter(|word| word.starts_with("completed"));
    ends.cloned().collect()
}

/// A stream's clean end states its tokens ahead of its report: the
/// prompt's once, the greatest a choice's `Complete` reports, and the
/// choices' outputs summed. An answer read whole is its `Complete` frames
/// alone, and each states its choice's output whole. It is the rule that
/// answer's usage is made by, so the two counts a stage hears are the
/// usage's own.
#[tokio::test]
async fn an_answer_read_whole_states_the_counts_of_its_completes() {
    let completes = [completed(0, 6, 5), completed(1, 7, 4)];
    let frames = completes.iter().map(frame).collect();
    let (heard, guard, end) = heard_request();
    read_through(end, frames, "0").await;
    drop(guard);
    assert_eq!(ends(&heard), ["completed Ok 200 in 7 out 9"]);

    let wrapped = completes.map(|complete| ProtoGenerateComplete::Vllm(Box::new(complete)));
    let usage = TokenCounts::of(&wrapped);
    assert_eq!((usage.prompt, usage.completion), (7, 9));
}

/// A `Delta` stream's chunks are its output's count: each carries the
/// tokens that are new, and the `Complete` behind them states the last
/// chunk's again. So a streamed answer of that shape states the tokens its
/// chunks carried, choice by choice, and no `Complete` adds to them: the
/// rule a streamed answer's usage is made by. The prompt's count is its
/// `Complete` frames', as for an answer read whole.
#[tokio::test]
async fn a_delta_streams_chunks_are_its_outputs_count() {
    let frames = vec![
        chunk(0, "ab"),
        chunk(1, "d"),
        chunk(0, "c"),
        frame(&completed(0, 6, 1)),
        chunk(1, "ef"),
        frame(&completed(1, 7, 2)),
    ];
    let (heard, guard, end) = heard_request();
    read_through(end, frames, "0").await;
    drop(guard);
    assert_eq!(ends(&heard), ["completed Ok 200 in 7 out 6"]);
}

/// The shapes whose chunks the layer counts are the ones a stream's usage
/// accumulates: a chunk states its tokens to the layer exactly where its
/// own accessor answers `Delta`. So the two agree on a shape that comes to
/// carry deltas.
#[test]
fn the_layer_counts_the_chunks_of_the_shapes_the_usage_accumulates() {
    let chunks = [
        ProtoGenerateResponse::Sglang(Box::new(sglang::GenerateResponse {
            response: Some(sglang::generate_response::Response::Chunk(
                Default::default(),
            )),
            ..Default::default()
        })),
        ProtoGenerateResponse::Vllm(Box::new(vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Chunk(Default::default())),
        })),
        ProtoGenerateResponse::Trtllm(Box::new(trtllm::GenerateResponse {
            response: Some(trtllm::generate_response::Response::Chunk(
                Default::default(),
            )),
            ..Default::default()
        })),
        ProtoGenerateResponse::Mlx(Box::new(mlx::GenerateResponse {
            response: Some(mlx::generate_response::Response::Chunk(Default::default())),
        })),
        ProtoGenerateResponse::TokenSpeed(Box::new(tokenspeed::GenerateResponse {
            response: Some(tokenspeed::generate_response::Response::Chunk(
                Default::default(),
            )),
            ..Default::default()
        })),
    ];
    for response in chunks {
        let counted = response.delta_tokens().is_some();
        let ProtoResponseVariant::Chunk(chunk) = response.into_response() else {
            panic!("a chunk");
        };
        assert_eq!(counted, chunk.chunk_semantics().is_delta());
    }
}

/// A stream that fails states none: the failure is told by its status, and
/// the counts of a `Complete` that passed ahead of it are let go.
#[tokio::test]
async fn a_failed_stream_states_no_tokens() {
    let (heard, guard, end) = heard_request();
    read_through(end, vec![frame(&completed(0, 7, 5))], "13").await;
    drop(guard);
    assert_eq!(ends(&heard), ["completed ServerError 500"]);
}

/// The item the tracked layer read ahead of the report layer is counted
/// where the layer is put: the `Complete` that is an answer read whole,
/// and a `Delta` stream's first chunk alike.
#[tokio::test]
async fn an_item_read_ahead_of_the_layer_is_counted_where_the_layer_is_put() {
    let whole = vec![frame(&completed(0, 7, 5))];
    let streamed = vec![chunk(0, "ab"), chunk(0, "c"), frame(&completed(0, 7, 1))];
    let shapes = [
        (whole, "completed Ok 200 in 7 out 5"),
        (streamed, "completed Ok 200 in 7 out 3"),
    ];
    for (frames, said) in shapes {
        let (heard, guard, end) = heard_request();
        let (stream, _server) = scripted_stream(frames, "0").await;
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
        let mut stream = stream.tracked_decode_side(worker);
        assert_eq!(stream.first_response().await, FirstItem::Response);
        stream.report_through(end);
        while stream.next().await.is_some() {}
        drop((stream, guard));
        assert_eq!(ends(&heard), [said]);
    }
}

/// A pair states its tokens on its decode's end alone: the decode's stream
/// reads the answer, and the prefill's end is told with no count.
#[tokio::test]
async fn a_pair_states_its_tokens_on_its_decodes_end_alone() {
    let (heard, pair) = heard_pair();
    let (prefill, decode) = (pair.prefill.guard(None), pair.decode.guard(None));
    RequestEnd::of(&prefill).report(200, || true);
    read_through(
        RequestEnd::of(&decode),
        vec![frame(&completed(0, 7, 5))],
        "0",
    )
    .await;
    drop((prefill, decode, pair));
    let mut ends = ends(&heard);
    ends.sort();
    assert_eq!(
        ends,
        [
            "completed Decode Ok 200 in 7 out 5",
            "completed Prefill Ok 200"
        ]
    );
}

/// The streams of a batch share one end, and each adds its part through
/// it: the prompts of its sub-requests sum, as their outputs do. Where one
/// of them fails, the request's end goes with that failure. A part stated
/// ahead of it rides that end, and a part stated behind it is dropped.
#[tokio::test]
async fn a_batchs_streams_each_add_their_part_through_the_end_they_share() {
    for (second_status, failure_first, end_heard) in [
        ("0", false, "completed Ok 200 in 13 out 9"),
        ("13", true, "completed ServerError 500"),
        ("13", false, "completed ServerError 500 in 6 out 5"),
    ] {
        let (heard, guard, end) = heard_request();
        let shared = SharedEnd::among(end);
        let shares = [shared.reader(), shared.reader()];
        let parts = [
            (completed(0, 6, 5), "0"),
            (completed(0, 7, 4), second_status),
        ];
        let mut streams = Vec::new();
        for ((complete, status), share) in parts.into_iter().zip(shares) {
            let (mut stream, server) = scripted_stream(vec![frame(&complete)], status).await;
            stream.put_report_layer(RequestEnd::default(), Some(share));
            streams.push((stream, server));
        }
        // A failure read first takes the end ahead of the other part.
        if failure_first {
            streams.reverse();
        }
        for (stream, _server) in &mut streams {
            while stream.next().await.is_some() {}
        }
        drop((streams, shared, guard));
        assert_eq!(ends(&heard), [end_heard], "{second_status} {failure_first}");
    }
}

/// A generation its reader's own stop ended states the two counts its
/// reader hands, behind the good end's 200. They take the place of the
/// layer's own, whole. One sample's `Complete` never passes the layer.
/// Of several samples, the `Complete` of one that ended ahead of the
/// stop passed it, and its count is let go for the reader's.
#[tokio::test]
async fn a_generation_its_readers_stop_ended_states_its_readers_counts() {
    let one = vec![chunk(0, "ab"), frame(&completed(0, 7, 5))];
    let several = vec![
        frame(&completed(0, 7, 5)),
        chunk(1, "c"),
        frame(&completed(1, 7, 4)),
    ];
    for (frames, read) in [(one, 1), (several, 2)] {
        let (heard, guard, end) = heard_request();
        let (mut stream, _server) = scripted_stream(frames, "0").await;
        stream.report_through(end);
        for _ in 0..read {
            assert!(matches!(stream.next().await, Some(Ok(_))), "{read}");
        }
        stream.abort_past_stop(|| (7, 3, 0));
        drop(guard);
        assert_eq!(ends(&heard), ["completed Ok 200 in 7 out 3"], "{read}");
    }
}

/// One of a batch's streams that its reader's own stop ended adds its
/// reader's part through the end the batch shares, whatever passed of it.
#[tokio::test]
async fn a_batchs_stream_its_readers_stop_ended_adds_its_readers_part() {
    let (heard, guard, end) = heard_request();
    let shared = SharedEnd::among(end);
    let (whole, stopped) = (shared.reader(), shared.reader());
    let (mut first, _first) = scripted_stream(vec![frame(&completed(0, 6, 5))], "0").await;
    first.put_report_layer(RequestEnd::default(), Some(whole));
    while first.next().await.is_some() {}
    let frames = vec![frame(&completed(0, 7, 4)), chunk(1, "c")];
    let (mut second, _second) = scripted_stream(frames, "0").await;
    second.put_report_layer(RequestEnd::default(), Some(stopped));
    for _ in 0..2 {
        assert!(matches!(second.next().await, Some(Ok(_))));
    }
    second.abort_past_stop(|| (7, 2, 0));
    drop((first, shared, guard));
    assert_eq!(ends(&heard), ["completed Ok 200 in 13 out 7"]);
}

/// A clean end states the cached part of its prompt behind the two
/// counts, where its engine states one: once, the greatest a choice's
/// `Complete` reports, as the prompt is counted and as the answer's usage
/// has it. A `Delta` stream states its `Complete` frames' too. An engine
/// that states none adds no third count, and a stream that fails states
/// none. A part an engine states over its prompt is held to the prompt.
#[tokio::test]
async fn a_clean_end_states_the_cached_part_of_its_prompt() {
    let completes = [hit(0, 7, 5, 3), hit(1, 7, 4, 4)];
    let whole: Vec<_> = completes.iter().map(frame).collect();
    let streamed = vec![chunk(0, "ab"), chunk(0, "c"), frame(&hit(0, 7, 1, 4))];
    let none = vec![frame(&hit(0, 7, 5, 0))];
    let over = vec![frame(&hit(0, 3, 5, 9))];
    for (frames, status, said) in [
        (whole.clone(), "0", "completed Ok 200 in 7 out 9 cached 4"),
        (streamed, "0", "completed Ok 200 in 7 out 3 cached 4"),
        (none, "0", "completed Ok 200 in 7 out 5"),
        (over, "0", "completed Ok 200 in 3 out 5 cached 3"),
        (whole, "13", "completed ServerError 500"),
    ] {
        let (heard, guard, end) = heard_request();
        read_through(end, frames, status).await;
        drop(guard);
        assert_eq!(ends(&heard), [said]);
    }

    let wrapped = completes.map(|complete| ProtoGenerateComplete::Vllm(Box::new(complete)));
    assert_eq!(TokenCounts::of(&wrapped).cached, 4);
}

/// The stamp a pair's reader makes of its prefill: it reads the stream's
/// first item, notes a `Complete`, and stops there.
async fn stamp_read_off(prefill: &mut ProtoStream) -> PrefillCachedTokens {
    let mut stamp = PrefillCachedTokens::default();
    if let Some(Ok(response)) = prefill.next().await {
        if let ProtoResponseVariant::Complete(complete) = response.into_response() {
            stamp.note(&complete);
        }
    }
    stamp
}

/// The end of its decode a pair's stage heard.
fn decode_end(heard: &Heard) -> String {
    let ends = ends(heard);
    let decode = ends
        .iter()
        .find(|word| word.starts_with("completed Decode"));
    decode.cloned().unwrap_or_default()
}

/// A pair states its prefill's cached part on its decode's end, behind
/// the decode's two counts. The prefill's stream notes the count as its
/// `Complete` passes: its reader stops there and drops the stream unread.
/// The decode's own frames state the prefix its engine was handed, and
/// none of them is read, under the stamp its reader lays or under none. A
/// prefill that states zero, or that ends with no `Complete`, leaves none
/// stated. A decode that fails states none. A decode that ends with no
/// `Complete` states no prompt, and no cached part beside nothing.
#[tokio::test]
async fn a_pair_states_its_prefills_cached_part_on_its_decodes_end() {
    // The decode's engine counts the prefix it was handed: six of seven.
    let answered = vec![frame(&hit(0, 7, 5, 6))];
    for (prefill_hit, decode_frames, decode_status, said) in [
        (
            Some(4),
            answered.clone(),
            "0",
            "completed Decode Ok 200 in 7 out 5 cached 4",
        ),
        (
            Some(0),
            answered.clone(),
            "0",
            "completed Decode Ok 200 in 7 out 5",
        ),
        (
            None,
            answered.clone(),
            "0",
            "completed Decode Ok 200 in 7 out 5",
        ),
        (Some(4), answered, "13", "completed Decode ServerError 500"),
        (Some(4), Vec::new(), "0", "completed Decode Ok 200"),
    ] {
        let (heard, pair) = heard_pair();
        let guards = (pair.prefill.guard(None), pair.decode.guard(None));
        let prefill_frames = prefill_hit.map(|cached| frame(&hit(0, 7, 1, cached)));
        let prefill_frames = prefill_frames.into_iter().collect();
        let (mut prefill, _prefill) = scripted_stream(prefill_frames, "0").await;
        let (mut decode, _decode) = scripted_stream(decode_frames, decode_status).await;
        ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
        let stamp = stamp_read_off(&mut prefill).await;
        drop(prefill);
        let mut decode = decode.decode_side(stamp);
        while decode.next().await.is_some() {}
        drop((decode, guards, pair));
        assert_eq!(decode_end(&heard), said, "{prefill_hit:?} {decode_status}");
    }
}

/// A pair's decode side that comes stamped had its prefill drained ahead
/// of the layer. The stamp holds the pair's cached part, the greatest its
/// entries hold, and the decode's end states it. The prefill's stream
/// takes no layer.
#[tokio::test]
async fn a_decode_side_that_comes_stamped_states_its_stamps_cached_part() {
    let (heard, pair) = heard_pair();
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let mut stamp = PrefillCachedTokens::default();
    for complete in [hit(0, 7, 1, 3), hit(1, 7, 1, 4)] {
        stamp.note(&ProtoGenerateComplete::Vllm(Box::new(complete)));
    }
    let (mut prefill, _prefill) = scripted_stream(Vec::new(), "0").await;
    let frames = vec![frame(&hit(0, 7, 5, 6)), frame(&hit(1, 7, 4, 6))];
    let (decode, _decode) = scripted_stream(frames, "0").await;
    let mut decode = decode.decode_side(stamp);
    ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
    assert!(
        !matches!(prefill, ProtoStream::Reported(_)),
        "a drained prefill takes no layer"
    );
    while decode.next().await.is_some() {}
    drop((prefill, decode, guards, pair));
    assert_eq!(
        decode_end(&heard),
        "completed Decode Ok 200 in 7 out 9 cached 4"
    );
}

/// A reader's stop states the cached part its reader hands, behind its two
/// counts. A pair's stop states its prefill's, whatever its reader hands:
/// a decode's reader with no stamp over its stream read the prefix its
/// engine was handed, and a decode that came stamped keeps its stamp's.
#[tokio::test]
async fn a_stop_states_its_readers_cached_part_and_a_pairs_stop_its_prefills() {
    let (heard, guard, end) = heard_request();
    let frames = vec![chunk(0, "ab"), frame(&hit(0, 7, 5, 6))];
    let (mut stream, _server) = scripted_stream(frames.clone(), "0").await;
    stream.report_through(end);
    assert!(matches!(stream.next().await, Some(Ok(_))));
    stream.abort_past_stop(|| (7, 3, 2));
    drop(guard);
    assert_eq!(ends(&heard), ["completed Ok 200 in 7 out 3 cached 2"]);

    for stamped in [false, true] {
        let (heard, pair) = heard_pair();
        let guards = (pair.prefill.guard(None), pair.decode.guard(None));
        let (mut prefill, _prefill) = scripted_stream(vec![frame(&hit(0, 7, 1, 4))], "0").await;
        let (mut decode, _decode) = scripted_stream(frames.clone(), "0").await;
        if stamped {
            decode = decode.decode_side(stamp_read_off(&mut prefill).await);
        }
        ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
        if !stamped {
            assert!(matches!(prefill.next().await, Some(Ok(_))));
        }
        assert!(matches!(decode.next().await, Some(Ok(_))));
        decode.abort_past_stop(|| (7, 3, 6));
        drop((prefill, guards, pair));
        let said = "completed Decode Ok 200 in 7 out 3 cached 4";
        assert_eq!(decode_end(&heard), said, "{stamped}");
    }
}

/// The streams of a batch each add their cached part through the end they
/// share: the parts sum, as their prompts do. A pair of a batch adds its
/// prefill's.
#[tokio::test]
async fn a_batchs_streams_each_add_their_cached_part() {
    let (heard, guard, end) = heard_request();
    let shared = SharedEnd::among(end);
    let (single, of_pair) = (shared.reader(), shared.reader());
    let (mut first, _first) = scripted_stream(vec![frame(&hit(0, 6, 5, 3))], "0").await;
    first.put_report_layer(RequestEnd::default(), Some(single));
    let (mut prefill, _prefill) = scripted_stream(vec![frame(&hit(0, 7, 1, 4))], "0").await;
    let (mut decode, _decode) = scripted_stream(vec![frame(&hit(0, 7, 4, 6))], "0").await;
    let empty = RequestEnd::default();
    ProtoStream::put_pair_layers(&mut prefill, &mut decode, empty, Some(of_pair));
    for stream in [&mut first, &mut prefill, &mut decode] {
        while stream.next().await.is_some() {}
    }
    drop((first, prefill, decode, shared, guard));
    assert_eq!(ends(&heard), ["completed Ok 200 in 13 out 9 cached 7"]);
}

/// A request the classic policies placed pays nothing of this: its
/// stream takes no layer, so no frame of it is looked at, and its guard's
/// handle is empty, so the call adds nothing. A classic pair's two
/// streams take none either.
#[tokio::test]
async fn a_classic_stream_takes_no_layer_and_its_handle_adds_nothing() {
    let (mut stream, _server) = scripted_stream(vec![frame(&completed(0, 7, 5))], "0").await;
    let end = RequestEnd::default();
    assert!(end.is_empty());
    end.add_tokens(7, 5);
    end.add_cached_tokens(4);
    stream.report_through(end);
    assert!(
        !matches!(stream, ProtoStream::Reported(_)),
        "an empty handle puts no layer"
    );
    let (mut prefill, _prefill) = scripted_stream(Vec::new(), "0").await;
    ProtoStream::report_pair_through(&mut prefill, &mut stream, RequestEnd::default());
    for side in [&prefill, &stream] {
        assert!(
            !matches!(side, ProtoStream::Reported(_)),
            "an empty handle puts no layer on a pair's stream"
        );
    }
    let shared = SharedEnd::among(RequestEnd::default());
    shared.reader().add_tokens(7, 5);
    assert!(shared.take(false).is_empty());
}
