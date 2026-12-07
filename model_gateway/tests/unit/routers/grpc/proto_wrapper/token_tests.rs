//! The cases of the tokens a worker's stream states to Grand Central
//! ahead of its end: the report layer reads them off the frames it
//! passes, by the rules a request's usage is made by, and adds them
//! through the handle on its request's end. A limit of tokens settles by
//! the counts that end states: the file's last cases hold it for a
//! request that a single route's own placement step placed, under a
//! budget of every token and under a budget of one kind of them.

use std::sync::Arc;

use axum::http::{header::RETRY_AFTER, StatusCode};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_grpc_client::{
    mlx_proto as mlx, sglang_proto as sglang, tokenspeed_proto as tokenspeed,
    trtllm_proto as trtllm, vllm_proto as vllm,
};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType};

use super::{
    FirstItem, PrefillCachedTokens, ProtoGenerateComplete, ProtoGenerateResponse,
    ProtoResponseVariant, ProtoStream,
};
use crate::{
    config::types::PolicyConfig,
    policies::PolicyRegistry,
    routers::{
        common::{
            placement::{
                hold::limited_spec,
                select_single, single_failure,
                tests::{engine_on, heard_pair, heard_request, Heard, MODEL},
                Placed, PlacementFailure, PlacementInputs, RequestEnd, SharedEnd, Stated,
                POLICY_RATE_LIMIT_CODE,
            },
            snapshot::{RoutingPool, WorkerRegistry},
        },
        error,
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::response_formatting::TokenCounts,
            regular::streaming::tests::eof::{chunk, scripted_stream},
        },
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

/// A gateway of one regular worker whose engine runs the stock single
/// document under one limit of its one admission, in `enforce`: `budget`
/// tokens a minute.
fn limited(budget: u32) -> (WorkerRegistry, PolicyRegistry) {
    limited_in("tokens_per_minute", budget)
}

/// [`limited`] by the field `unit` of a limit: `budget` a minute of every
/// token, or of the one kind of token that the field names.
fn limited_in(unit: &str, budget: u32) -> (WorkerRegistry, PolicyRegistry) {
    let worker = BasicWorkerBuilder::new("grpc://w:30000")
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    let registry = WorkerRegistry::new();
    registry
        .register(Arc::new(worker))
        .expect("worker registers");
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([
        { "by": "admission", unit: budget, "mode": "enforce" }
    ]);
    let spec = AppliedSpec::validate(&limited_spec(document, limits));
    engine_on(&policies, spec.expect("a valid document"));
    (registry, policies)
}

/// What a single route's placement step makes of one request of `gateway`
/// whose body states `tokens`: its placement, or the seconds that the
/// limit's own 429 sends as its `Retry-After`.
fn asked(gateway: &(WorkerRegistry, PolicyRegistry), tokens: u32) -> Result<Placed, u16> {
    let (registry, policies) = gateway;
    let pool = RoutingPool::GrpcPipelineRegular;
    let inputs = PlacementInputs::default();
    let stated = || Stated::nothing().sized(tokens);
    match select_single(registry, policies, MODEL, pool, None, inputs, stated) {
        Ok(placed) => Ok(placed),
        Err(miss) => {
            let verdict = single_failure(registry, MODEL, pool, None, miss);
            let PlacementFailure::Refused(answer) = verdict else {
                panic!("{verdict:?}");
            };
            assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
            let code = error::extract_error_code_from_response(&answer);
            assert_eq!(code, POLICY_RATE_LIMIT_CODE);
            let hint = answer.headers().get(RETRY_AFTER).expect("a hint");
            let secs = hint.to_str().expect("a number").parse::<u16>();
            Err(secs.expect("whole seconds"))
        }
    }
}

/// The answer of `placed` as its route reads it. The worker's stream
/// carries one `Complete` that states a prompt of `counts.0` tokens and an
/// output of `counts.1`, and ends with `grpc_status`. It tells its end
/// through the handle on the request's guard, as the execution stage hands
/// that handle to a request that tells its end.
async fn answered(placed: Placed, counts: (u32, u32), grpc_status: &'static str) {
    assert!(placed.tells_end(), "a limit of tokens takes the end");
    let guard = placed.guard(None);
    let frames = vec![frame(&completed(0, counts.0, counts.1))];
    read_through(RequestEnd::of(&guard), frames, grpc_status).await;
    drop(guard);
}

/// An answer that ran over its request's stated size is charged at the
/// end its route tells, and the next request is refused. The limit takes
/// eight tokens a minute, and a request that states four is charged four.
/// Its answer states a prompt of four and an output of six: ten in all.
/// The stream's clean end states both counts, and the limit takes the six
/// more: ten are spent. A request of one token is answered the limit's
/// 429, and its `Retry-After` holds the ten. The request lacks three
/// tokens, and a token fills again in seven and a half seconds: the hint
/// reads 23 seconds at the most, and 16 at the least while the case runs
/// for under seven seconds. Nine spent would read 15 at the most, and
/// eleven 24 at the least.
///
/// The same answer on a stream that fails states no count
/// (`a_failed_stream_states_no_tokens`): the limit keeps the four it
/// charged and takes nothing more. A request of four passes, and a
/// request of one is then refused: eight are spent.
#[tokio::test]
async fn an_answer_over_its_stated_size_refuses_the_next_request() {
    let gateway = limited(8);
    let first = asked(&gateway, 4).expect("the budget has room for four");
    answered(first, (4, 6), "0").await;
    let Err(secs) = asked(&gateway, 1) else {
        panic!("ten of eight are spent");
    };
    assert!((16..=23).contains(&secs), "{secs}");

    let gateway = limited(8);
    let first = asked(&gateway, 4).expect("the budget has room for four");
    answered(first, (4, 6), "13").await;
    assert!(asked(&gateway, 4).is_ok(), "a failed end takes no more");
    assert!(asked(&gateway, 1).is_err(), "and keeps the four");
}

/// An answer that ran under its request's stated size gives the rest
/// back at the end its route tells, and a request passes where it was
/// refused. The limit takes eight tokens a minute, and a request that
/// states eight takes them all: a request of four is answered the limit's
/// 429, and charges nothing. The first request's answer states a prompt
/// of two and an output of one. The stream's clean end states both
/// counts, and the limit gives five back: three are spent. So the request
/// of four passes, a request of one passes behind it, and a second
/// request of one is refused: eight are spent again.
#[tokio::test]
async fn an_answer_under_its_stated_size_passes_a_request_that_was_refused() {
    let gateway = limited(8);
    let first = asked(&gateway, 8).expect("the budget has room for eight");
    assert!(asked(&gateway, 4).is_err(), "the budget is spent");
    answered(first, (2, 1), "0").await;
    assert!(asked(&gateway, 4).is_ok(), "three of eight are spent");
    assert!(asked(&gateway, 1).is_ok(), "seven of eight are spent");
    assert!(asked(&gateway, 1).is_err(), "eight of eight are spent");
}

/// [`answered`] on a clean end whose `Complete` says that `cached` tokens
/// of the prompt came from the engine's cache.
async fn answered_from_cache(placed: Placed, counts: (u32, u32), cached: u32) {
    assert!(placed.tells_end(), "a budget of one kind takes the end");
    let guard = placed.guard(None);
    let frames = vec![frame(&hit(0, counts.0, counts.1, cached))];
    read_through(RequestEnd::of(&guard), frames, "0").await;
    drop(guard);
}

/// The amount that the limit's 429 names as the one with no room, where a
/// request of `gateway` whose body states `tokens` is refused ([`asked`]
/// reads the same refusal for its hint).
async fn refused_for(gateway: &(WorkerRegistry, PolicyRegistry), tokens: u32) -> String {
    let (registry, policies) = gateway;
    let pool = RoutingPool::GrpcPipelineRegular;
    let inputs = PlacementInputs::default();
    let stated = || Stated::nothing().sized(tokens);
    let placed = select_single(registry, policies, MODEL, pool, None, inputs, stated);
    let Err(miss) = placed else {
        panic!("the budget has room for {tokens}");
    };
    let verdict = single_failure(registry, MODEL, pool, None, miss);
    let PlacementFailure::Refused(answer) = verdict else {
        panic!("{verdict:?}");
    };
    assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
    let body = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
    let body = serde_json::from_slice::<serde_json::Value>(&body.expect("the answer's body"));
    let body = body.expect("an error's body");
    let said = body["error"]["message"].as_str().expect("a message");
    let named = said.rsplit_once("no room in its ");
    let (_, amount) = named.expect("the amount with no room");
    amount.to_owned()
}

/// A gateway alone keeps a budget of uncached input by the part of a
/// prompt that the engine computed. The limit takes eight uncached tokens a
/// minute. A request that states eight is charged them whole: its profile
/// reads no holder, so no part of it is estimated as cached. A request of
/// four is then answered the limit's 429, which names the uncached tokens.
/// The first request's answer states a prompt of eight, six of them from
/// the engine's cache. The stream's clean end states that part, and the
/// limit gives the six back: two are spent. So the request of four passes,
/// a request of two passes behind it, and a request of one is refused:
/// eight are spent again.
///
/// An answer that states no cached part keeps the prompt whole on the
/// budget: a request of one is refused.
#[tokio::test]
async fn a_cached_part_gives_a_budget_of_uncached_input_back() {
    let gateway = limited_in("uncached_tokens_per_minute", 8);
    let first = asked(&gateway, 8).expect("the budget has room for eight");
    assert_eq!(refused_for(&gateway, 4).await, "uncached_tokens");
    answered_from_cache(first, (8, 1), 6).await;
    assert!(asked(&gateway, 4).is_ok(), "two of eight are spent");
    assert!(asked(&gateway, 2).is_ok(), "six of eight are spent");
    assert!(asked(&gateway, 1).is_err(), "eight of eight are spent");

    let gateway = limited_in("uncached_tokens_per_minute", 8);
    let first = asked(&gateway, 8).expect("the budget has room for eight");
    answered_from_cache(first, (8, 1), 0).await;
    assert_eq!(refused_for(&gateway, 1).await, "uncached_tokens");
}

/// A gateway alone takes a prompt's cached part from a budget of cached
/// input, and an answer's output from a budget of output. Each limit takes
/// eight tokens of its kind a minute and charges a request's ask nothing:
/// the profile reads no holder, so no cached part is estimated. An answer
/// whose engine took ten tokens of the prompt from its cache leaves the
/// budget of cached input two in debt, and an answer of ten tokens leaves
/// the budget of output so. The next request is answered the limit's 429,
/// which names the kind in debt. Behind an answer that states no cached
/// part, and behind an answer of one token, the next request passes.
#[tokio::test]
async fn a_cached_part_and_an_output_each_take_the_budget_of_their_kind() {
    let gateway = limited_in("cached_tokens_per_minute", 8);
    let first = asked(&gateway, 12).expect("the ask is charged nothing");
    answered_from_cache(first, (12, 1), 10).await;
    assert_eq!(refused_for(&gateway, 4).await, "cached_tokens");
    let gateway = limited_in("cached_tokens_per_minute", 8);
    let first = asked(&gateway, 12).expect("the ask is charged nothing");
    answered_from_cache(first, (12, 1), 0).await;
    assert!(asked(&gateway, 4).is_ok(), "no token came from a cache");

    let gateway = limited_in("output_tokens_per_minute", 8);
    let first = asked(&gateway, 4).expect("the ask is charged nothing");
    answered(first, (4, 10), "0").await;
    assert_eq!(refused_for(&gateway, 4).await, "output_tokens");
    let gateway = limited_in("output_tokens_per_minute", 8);
    let first = asked(&gateway, 4).expect("the ask is charged nothing");
    answered(first, (4, 1), "0").await;
    assert!(asked(&gateway, 4).is_ok(), "one of eight is spent");
}
