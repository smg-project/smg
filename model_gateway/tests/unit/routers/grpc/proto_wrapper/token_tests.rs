use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::{http::header::RETRY_AFTER, response::Response};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{Candidate, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Outcome},
};
use smg_grpc_client::{
    mlx_proto as mlx, sglang_proto as sglang, tokenspeed_proto as tokenspeed,
    trtllm_proto as trtllm, vllm_proto as vllm,
};
use smg_worker::identity::basic::{
    ConnectionMode, RuntimeType, Worker, WorkerLoadGuard, WorkerType,
};

use super::{
    AheadStream, FanoutStream, FirstItem, PrefillCachedTokens, ProtoGenerateComplete,
    ProtoGenerateResponse, ProtoResponseVariant, ProtoStream,
};
use crate::{
    policies::PolicyRegistry,
    routers::{
        common::{
            placement::{
                hold::{amount_with_no_room, limited_spec, placed_or_limited},
                tests::{engine_on, engine_registry, heard_pair, heard_request, Heard, MODEL},
                Placed, PlacementInputs, RequestEnd, SharedEnd, Stated,
            },
            snapshot::WorkerRegistry,
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::response_formatting::TokenCounts,
            regular::streaming::tests::eof::{chunk, chunk_of_ids, scripted_stream},
        },
    },
};

mod kind_budgets;

fn completed(index: u32, prompt_tokens: u32, completion_tokens: u32) -> vllm::GenerateComplete {
    vllm::GenerateComplete {
        index,
        finish_reason: "stop".to_owned(),
        prompt_tokens,
        completion_tokens,
        ..Default::default()
    }
}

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

fn frame(complete: &vllm::GenerateComplete) -> vllm::GenerateResponse {
    let complete = vllm::generate_response::Response::Complete(complete.clone());
    vllm::GenerateResponse {
        response: Some(complete),
    }
}

async fn read_through(
    end: RequestEnd,
    frames: Vec<vllm::GenerateResponse>,
    grpc_status: &'static str,
) {
    let (mut stream, _server) = scripted_stream(frames, grpc_status).await;
    stream.report_through(end);
    while stream.next().await.is_some() {}
}

fn ends(heard: &Heard) -> Vec<String> {
    let heard = heard.lock().expect("the stage heard");
    let ends = heard.iter().filter(|word| word.starts_with("completed"));
    ends.cloned().collect()
}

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

/// A trailing `Complete` repeats the last chunk's output.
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

/// `frame_counts()` marks a chunk `is_delta` exactly when `chunk_semantics()` says `Delta`.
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
        let frame = response.frame_counts().expect("a chunk");
        assert!(frame.chunk_reported.is_some());
        let ProtoResponseVariant::Chunk(chunk) = response.into_response() else {
            panic!("a chunk");
        };
        assert_eq!(frame.is_delta, chunk.chunk_semantics().is_delta());
    }
}

#[tokio::test]
async fn a_failed_stream_states_gathered_tokens_and_none_when_empty() {
    let (heard, guard, end) = heard_request();
    read_through(end, vec![frame(&completed(0, 7, 5))], "13").await;
    drop(guard);
    assert_eq!(ends(&heard), ["completed ServerError 500 in 7 out 5"]);

    let (heard, guard, end) = heard_request();
    read_through(end, Vec::new(), "13").await;
    drop(guard);
    assert_eq!(ends(&heard), ["completed ServerError 500"]);
}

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
        let mut stream = stream.tracked_decode_side(worker, None);
        assert_eq!(stream.first_response().await, FirstItem::Response);
        stream.report_through(end);
        while stream.next().await.is_some() {}
        drop((stream, guard));
        assert_eq!(ends(&heard), [said]);
    }
}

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

#[tokio::test]
async fn a_batchs_streams_each_add_their_part_through_the_end_they_share() {
    for (second_status, failure_first, end_heard) in [
        ("0", false, "completed Ok 200 in 13 out 9"),
        ("13", true, "completed ServerError 500 in 13 out 9"),
        ("13", false, "completed ServerError 500 in 13 out 9"),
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
        (whole, "13", "completed ServerError 500 in 7 out 9 cached 4"),
    ] {
        let (heard, guard, end) = heard_request();
        read_through(end, frames, status).await;
        drop(guard);
        assert_eq!(ends(&heard), [said]);
    }

    let wrapped = completes.map(|complete| ProtoGenerateComplete::Vllm(Box::new(complete)));
    assert_eq!(TokenCounts::of(&wrapped).cached, 4);
}

/// The reader may drop prefill after the first item, so record a `Complete`'s hit as it passes.
async fn stamp_read_off(prefill: &mut ProtoStream) -> PrefillCachedTokens {
    let mut stamp = PrefillCachedTokens::default();
    if let Some(Ok(response)) = prefill.next().await {
        if let ProtoResponseVariant::Complete(complete) = response.into_response() {
            stamp.note(&complete);
        }
    }
    stamp
}

fn decode_end(heard: &Heard) -> String {
    let ends = ends(heard);
    let decode = ends
        .iter()
        .find(|word| word.starts_with("completed Decode"));
    decode.cloned().unwrap_or_default()
}

#[tokio::test]
async fn a_pair_states_its_prefills_cached_part_on_its_decodes_end() {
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
        (
            Some(4),
            answered,
            "13",
            "completed Decode ServerError 500 in 7 out 5 cached 4",
        ),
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

fn limited(budget: u32) -> (WorkerRegistry, PolicyRegistry) {
    limited_in("tokens_per_minute", budget)
}

fn limited_in(unit: &str, budget: u32) -> (WorkerRegistry, PolicyRegistry) {
    let registry = grpc_registry();
    let policies = engine_registry();
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([
        { "by": "admission", unit: budget, "mode": "enforce" }
    ]);
    let spec = AppliedSpec::validate(&limited_spec(document, limits));
    engine_on(&policies, spec.expect("a valid document"));
    (registry, policies)
}

fn grpc_registry() -> WorkerRegistry {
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
    registry
}

fn placed_or_refused(
    gateway: &(WorkerRegistry, PolicyRegistry),
    tokens: u32,
) -> Result<Placed, Box<Response>> {
    let (registry, policies) = gateway;
    let inputs = PlacementInputs::default();
    placed_or_limited(registry, policies, inputs, || {
        Stated::nothing().sized(tokens)
    })
}

fn asked(gateway: &(WorkerRegistry, PolicyRegistry), tokens: u32) -> Result<Placed, u16> {
    placed_or_refused(gateway, tokens).map_err(|answer| {
        let hint = answer.headers().get(RETRY_AFTER).expect("a hint");
        let secs = hint.to_str().expect("a number").parse::<u16>();
        secs.expect("whole seconds")
    })
}

async fn answered(placed: Placed, counts: (u32, u32), grpc_status: &'static str) {
    assert!(placed.tells_end(), "a limit of tokens takes the end");
    let guard = placed.guard(None);
    let frames = vec![frame(&completed(0, counts.0, counts.1))];
    read_through(RequestEnd::of(&guard), frames, grpc_status).await;
    drop(guard);
}

#[tokio::test]
async fn an_answer_over_its_stated_size_refuses_the_next_request() {
    let gateway = limited(8);
    let first = asked(&gateway, 4).expect("the budget has room for four");
    answered(first, (4, 6), "0").await;
    let Err(secs) = asked(&gateway, 1) else {
        panic!("ten of eight are spent");
    };
    // At eight tokens/minute, the three missing tokens need 3 × 7.5s. For runs under 7s,
    // rounding up gives 16–23s. Spending nine would give at most 15s, eleven at least 24s.
    assert!((16..=23).contains(&secs), "{secs}");

    let gateway = limited(8);
    let first = asked(&gateway, 4).expect("the budget has room for four");
    answered(first, (4, 6), "13").await;
    assert!(
        asked(&gateway, 1).is_err(),
        "a failed end carrying counts charges them"
    );

    let gateway = limited(8);
    let first = asked(&gateway, 4).expect("the budget has room for four");
    let guard = first.guard(None);
    read_through(RequestEnd::of(&guard), Vec::new(), "13").await;
    drop(guard);
    assert!(
        asked(&gateway, 4).is_ok(),
        "an empty failed end takes no more"
    );
    assert!(asked(&gateway, 1).is_err(), "and keeps the four");
}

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

async fn answered_from_cache(placed: Placed, counts: (u32, u32), cached: u32) {
    assert!(placed.tells_end(), "a budget of one kind takes the end");
    let guard = placed.guard(None);
    let frames = vec![frame(&hit(0, counts.0, counts.1, cached))];
    read_through(RequestEnd::of(&guard), frames, "0").await;
    drop(guard);
}

async fn refused_for(gateway: &(WorkerRegistry, PolicyRegistry), tokens: u32) -> String {
    let Err(answer) = placed_or_refused(gateway, tokens) else {
        panic!("the budget has room for {tokens}");
    };
    amount_with_no_room(*answer).await
}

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

type HeardOutcomes = Arc<Mutex<Vec<Outcome>>>;

#[derive(Debug)]
struct HearsFirstTokens(HeardOutcomes);

impl Scorer for HearsFirstTokens {
    fn name(&self) -> &'static str {
        "first_tokens"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

impl Lifecycle for HearsFirstTokens {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_completed(&self, _: &Lease, outcome: &Outcome) {
        let mut heard = self.0.lock().expect("the stage heard");
        heard.push(*outcome);
    }
}

fn placed_hearing_outcomes() -> (HeardOutcomes, WorkerLoadGuard) {
    let heard = HeardOutcomes::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("first_tokens", move || {
            Box::new(HearsFirstTokens(Arc::clone(&kept)))
        })
        .expect("a free name");
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,"profiles":{"p":{"score":["first_tokens"],"pick":"best"}}}"#,
    )
    .expect("a policy document");
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let policies = engine_registry();
    engine_on(&policies, spec.expect("the stages hold the scorer"));
    let registry = grpc_registry();
    let inputs = PlacementInputs::default();
    let placed = placed_or_limited(&registry, &policies, inputs, Stated::nothing);
    let placed = placed.map_err(|answer| answer.status());
    let guard = placed.expect("the engine places the request").guard(None);
    (heard, guard)
}

async fn first_tokens_heard(
    frames: Vec<vllm::GenerateResponse>,
    track: fn(ProtoStream, Arc<dyn Worker>) -> ProtoStream,
    reads: usize,
) -> Vec<u32> {
    let (heard, guard) = placed_hearing_outcomes();
    let (stream, _server) = scripted_stream(frames, "0").await;
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
    let mut stream = track(stream, worker);
    stream.report_through(RequestEnd::of(&guard));
    for _ in 0..reads {
        if stream.next().await.is_none() {
            break;
        }
    }
    drop((stream, guard));
    let heard = heard.lock().expect("the stage heard");
    heard.iter().map(|outcome| outcome.ttft_micros).collect()
}

#[tokio::test]
async fn a_streamed_answers_end_carries_its_time_to_a_first_token() {
    let streamed = || vec![chunk(0, "ab"), frame(&completed(0, 7, 1))];
    let read_through = first_tokens_heard(streamed(), streaming, usize::MAX).await;
    assert!(
        matches!(read_through[..], [ttft] if ttft > 0),
        "heard {read_through:?}"
    );
    let client_left = first_tokens_heard(streamed(), streaming, 1).await;
    assert!(
        matches!(client_left[..], [ttft] if ttft > 0),
        "heard {client_left:?}"
    );
}

#[tokio::test]
async fn an_answer_with_no_streamed_output_token_carries_no_time_to_a_first_token() {
    let ended_by = |finish_reason: &str| vllm::GenerateComplete {
        finish_reason: finish_reason.to_owned(),
        ..completed(0, 7, 3)
    };
    for finish_reason in ["abort", "error"] {
        let no_token = vec![chunk_of_ids(0, Vec::new()), frame(&ended_by(finish_reason))];
        assert_eq!(
            first_tokens_heard(no_token, streaming, usize::MAX).await,
            [0],
            "ended by {finish_reason}"
        );
    }
    let whole = vec![frame(&completed(0, 7, 3))];
    let not_streamed = |stream: ProtoStream, worker| stream.tracked(worker, 0, false);
    assert_eq!(
        first_tokens_heard(whole, not_streamed, usize::MAX).await,
        [0]
    );
}

#[tokio::test]
async fn a_decode_side_times_its_first_token_from_the_dispatch_it_is_handed() {
    let streamed = || vec![chunk(0, "ab"), frame(&completed(0, 7, 1))];
    let a_second_back = |stream: ProtoStream, worker| {
        let dispatched = Instant::now().checked_sub(Duration::from_secs(1));
        stream.tracked_decode_side(worker, Some(dispatched.expect("a second of uptime")))
    };
    let timed = first_tokens_heard(streamed(), a_second_back, usize::MAX).await;
    assert!(
        matches!(timed[..], [ttft] if ttft >= 1_000_000),
        "heard {timed:?}"
    );
    let untimed = |stream: ProtoStream, worker| stream.tracked_decode_side(worker, None);
    assert_eq!(
        first_tokens_heard(streamed(), untimed, usize::MAX).await,
        [0]
    );
}

#[tokio::test]
async fn a_first_token_read_ahead_is_timed_at_its_read_and_not_its_replay() {
    let read_two_ms_in = |stream: ProtoStream, worker| {
        let dispatched = Instant::now().checked_sub(Duration::from_secs(1));
        let dispatched = dispatched.expect("a second of uptime");
        let first = ProtoGenerateResponse::Vllm(Box::new(chunk(0, "ab")));
        let ahead = ProtoStream::Ahead(crate::sync_barrier::SyncBox::new(AheadStream {
            inner: stream,
            first: Some(Ok(first)),
            read_at: dispatched + Duration::from_millis(2),
        }));
        ahead.tracked_decode_side(worker, Some(dispatched))
    };
    let rest = vec![frame(&completed(0, 7, 1))];
    assert_eq!(
        first_tokens_heard(rest, read_two_ms_in, usize::MAX).await,
        [2000]
    );
}

#[tokio::test]
async fn a_fanned_out_pair_times_its_first_token_at_its_fastest_sample() {
    let slow_then_fast = |stream: ProtoStream, worker| {
        let dispatched = Instant::now().checked_sub(Duration::from_secs(1));
        let dispatched = dispatched.expect("a second of uptime");
        let held = |inner, text: &str, read_after: u64| {
            ProtoStream::Ahead(crate::sync_barrier::SyncBox::new(AheadStream {
                inner,
                first: Some(Ok(ProtoGenerateResponse::Vllm(Box::new(chunk(0, text))))),
                read_at: dispatched + Duration::from_millis(read_after),
            }))
        };
        let slow = held(stream, "cd", 900);
        let fast = held(ProtoStream::Fanout(FanoutStream::new(Vec::new())), "ab", 2);
        ProtoStream::Fanout(FanoutStream::new(vec![slow, fast]))
            .tracked_decode_side(worker, Some(dispatched))
    };
    let rest = || vec![frame(&completed(0, 7, 1))];
    assert_eq!(first_tokens_heard(rest(), slow_then_fast, 0).await, [0]);
    assert_eq!(
        first_tokens_heard(rest(), slow_then_fast, 1).await,
        [900_000]
    );
    assert_eq!(
        first_tokens_heard(rest(), slow_then_fast, usize::MAX).await,
        [2000]
    );
    for (reads, expected) in [(0, 0), (1, 900_000), (usize::MAX, 2000)] {
        let (heard, guard) = placed_hearing_outcomes();
        let (stream, _server) = scripted_stream(rest(), "0").await;
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
        let mut stream = slow_then_fast(stream, worker);
        assert_eq!(stream.first_response().await, FirstItem::Response);
        stream.report_through(RequestEnd::of(&guard));
        for _ in 0..reads {
            if stream.next().await.is_none() {
                break;
            }
        }
        drop((stream, guard));
        let ttfts: Vec<_> = heard
            .lock()
            .expect("the stage heard")
            .iter()
            .map(|outcome| outcome.ttft_micros)
            .collect();
        assert_eq!(ttfts, [expected], "first_response reads={reads}");
    }
}

#[tokio::test]
async fn a_first_token_held_ahead_of_the_layer_is_stated_only_at_its_replay() {
    for (reads, expect_timed) in [(usize::MAX, true), (0, false)] {
        let (heard, guard) = placed_hearing_outcomes();
        let frames = vec![chunk(0, "ab"), frame(&completed(0, 7, 1))];
        let (stream, _server) = scripted_stream(frames, "0").await;
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
        let dispatched = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("a second of uptime");
        let mut stream = stream.tracked_decode_side(worker, Some(dispatched));
        assert_eq!(stream.first_response().await, FirstItem::Response);
        stream.report_through(RequestEnd::of(&guard));
        for _ in 0..reads {
            if stream.next().await.is_none() {
                break;
            }
        }
        drop((stream, guard));
        let ttfts: Vec<_> = heard
            .lock()
            .expect("the stage heard")
            .iter()
            .map(|outcome| outcome.ttft_micros)
            .collect();
        if expect_timed {
            assert!(
                matches!(ttfts[..], [ttft] if ttft >= 1_000_000),
                "reads={reads} heard {ttfts:?}"
            );
        } else {
            assert_eq!(ttfts, [0], "reads={reads}");
        }
    }
}

#[tokio::test]
async fn a_held_decode_error_in_a_batch_does_not_erase_a_siblings_held_first_token() {
    use smg_grand_central::tracking::TransportClass;

    use crate::routers::grpc::context::ExecutionResult;

    for (error_first, replay_token) in [(false, true), (true, true), (false, false), (true, false)]
    {
        let (heard, guard) = placed_hearing_outcomes();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
        let dispatched = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("a second of uptime");
        let (token_stream, _token_server) =
            scripted_stream(vec![chunk(0, "ab"), frame(&completed(0, 7, 1))], "0").await;
        let mut token_stream =
            token_stream.tracked_decode_side(Arc::clone(&worker), Some(dispatched));
        assert_eq!(token_stream.first_response().await, FirstItem::Response);

        let (err_stream, _err_server) = scripted_stream(Vec::new(), "13").await;
        let mut err_stream = err_stream.tracked_decode_side(worker, Some(dispatched));
        assert_eq!(err_stream.first_response().await, FirstItem::Failure);

        let unit = |stream| ExecutionResult::Single {
            stream,
            dispatch_start: dispatched,
        };
        let results = if error_first {
            vec![unit(err_stream), unit(token_stream)]
        } else {
            vec![unit(token_stream), unit(err_stream)]
        };
        let mut batch = ExecutionResult::Batch { results };
        batch.report_through(RequestEnd::of(&guard));
        if replay_token {
            let token_index = usize::from(error_first);
            let ExecutionResult::Batch { results } = &mut batch else {
                panic!("a batch");
            };
            let ExecutionResult::Single { stream, .. } = &mut results[token_index] else {
                panic!("a single stream");
            };
            assert!(matches!(stream.next().await, Some(Ok(_))));
        }
        drop((batch, guard));
        let outcomes = heard.lock().expect("the stage heard").clone();
        assert_eq!(
            outcomes.len(),
            1,
            "error_first={error_first} replay={replay_token}"
        );
        let outcome = outcomes[0];
        assert_eq!(
            (outcome.class, outcome.status),
            (TransportClass::ServerError, 500),
            "error_first={error_first} replay={replay_token}"
        );
        if replay_token {
            assert!(
                outcome.ttft_micros >= 1_000_000,
                "error_first={error_first}: heard {}",
                outcome.ttft_micros
            );
        } else {
            assert_eq!(outcome.ttft_micros, 0, "error_first={error_first}");
        }
    }
}

#[tokio::test]
async fn a_failed_batch_keeps_duration_at_or_past_a_siblings_later_live_first_token() {
    use smg_grand_central::tracking::TransportClass;

    use crate::routers::grpc::context::ExecutionResult;

    for error_first in [false, true] {
        let (heard, guard) = placed_hearing_outcomes();
        let dispatched = Instant::now();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
        let (token_stream, _token_server) = scripted_stream(
            vec![
                chunk_of_ids(0, Vec::new()),
                chunk(0, "ab"),
                frame(&completed(0, 7, 1)),
            ],
            "0",
        )
        .await;
        let mut token_stream =
            token_stream.tracked_decode_side(Arc::clone(&worker), Some(dispatched));
        assert_eq!(token_stream.first_response().await, FirstItem::Response);

        let (err_stream, _err_server) = scripted_stream(Vec::new(), "13").await;
        let mut err_stream = err_stream.tracked_decode_side(worker, Some(dispatched));
        assert_eq!(err_stream.first_response().await, FirstItem::Failure);

        let unit = |stream| ExecutionResult::Single {
            stream,
            dispatch_start: dispatched,
        };
        let results = if error_first {
            vec![unit(err_stream), unit(token_stream)]
        } else {
            vec![unit(token_stream), unit(err_stream)]
        };
        let mut batch = ExecutionResult::Batch { results };
        batch.report_through(RequestEnd::of(&guard));
        tokio::time::sleep(Duration::from_millis(20)).await;
        let token_index = usize::from(error_first);
        let ExecutionResult::Batch { results } = &mut batch else {
            panic!("a batch");
        };
        let ExecutionResult::Single { stream, .. } = &mut results[token_index] else {
            panic!("a single stream");
        };
        assert!(matches!(stream.next().await, Some(Ok(_))));
        assert!(matches!(stream.next().await, Some(Ok(_))));
        drop((batch, guard));
        let outcomes = heard.lock().expect("the stage heard").clone();
        assert_eq!(outcomes.len(), 1, "error_first={error_first}");
        let outcome = outcomes[0];
        assert_eq!(
            (outcome.class, outcome.status),
            (TransportClass::ServerError, 500),
            "error_first={error_first}"
        );
        assert!(
            outcome.ttft_micros >= 20_000,
            "error_first={error_first}: ttft {} < 20ms",
            outcome.ttft_micros
        );
        assert!(
            outcome.ttft_micros <= outcome.duration_micros,
            "error_first={error_first}: ttft {} > duration {}",
            outcome.ttft_micros,
            outcome.duration_micros
        );
    }
}

#[tokio::test]
async fn a_held_token_replayed_behind_a_held_batch_error_does_not_extend_duration() {
    use smg_grand_central::tracking::TransportClass;

    use crate::routers::grpc::context::ExecutionResult;

    let before_send = Instant::now();
    let (heard, guard) = placed_hearing_outcomes();
    let dispatched = Instant::now();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
    let (token_stream, _token_server) =
        scripted_stream(vec![chunk(0, "ab"), frame(&completed(0, 7, 1))], "0").await;
    let mut token_stream = token_stream.tracked_decode_side(Arc::clone(&worker), Some(dispatched));
    assert_eq!(token_stream.first_response().await, FirstItem::Response);

    let (err_stream, _err_server) = scripted_stream(Vec::new(), "13").await;
    let mut err_stream = err_stream.tracked_decode_side(worker, Some(dispatched));
    assert_eq!(err_stream.first_response().await, FirstItem::Failure);

    let unit = |stream| ExecutionResult::Single {
        stream,
        dispatch_start: dispatched,
    };
    let mut batch = ExecutionResult::Batch {
        results: vec![unit(err_stream), unit(token_stream)],
    };
    batch.report_through(RequestEnd::of(&guard));
    let pre_install_max = Instant::now().duration_since(before_send);
    tokio::time::sleep(pre_install_max + Duration::from_millis(20)).await;
    let ExecutionResult::Batch { results } = &mut batch else {
        panic!("a batch");
    };
    let ExecutionResult::Single { stream, .. } = &mut results[1] else {
        panic!("a single stream");
    };
    assert!(matches!(stream.next().await, Some(Ok(_))));
    drop((batch, guard));
    let outcomes = heard.lock().expect("the stage heard").clone();
    assert_eq!(outcomes.len(), 1);
    let outcome = outcomes[0];
    assert_eq!(
        (outcome.class, outcome.status),
        (TransportClass::ServerError, 500)
    );
    assert!(outcome.ttft_micros > 0);
    assert!(
        outcome.ttft_micros <= outcome.duration_micros,
        "ttft {} > duration {}",
        outcome.ttft_micros,
        outcome.duration_micros
    );
    assert!(
        u128::from(outcome.duration_micros) <= pre_install_max.as_micros(),
        "duration {} stretched past pre-install span {}",
        outcome.duration_micros,
        pre_install_max.as_micros()
    );
}

fn streaming(stream: ProtoStream, worker: Arc<dyn Worker>) -> ProtoStream {
    stream.tracked(worker, 0, true)
}

fn ahead_sequence(items: Vec<Result<ProtoGenerateResponse, tonic::Status>>) -> ProtoStream {
    let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()));
    let now = Instant::now();
    for item in items.into_iter().rev() {
        stream = ProtoStream::Ahead(crate::sync_barrier::SyncBox::new(AheadStream {
            inner: stream,
            first: Some(item),
            read_at: now,
        }));
    }
    stream
}

fn vllm_chunk(
    index: u32,
    prompt_tokens: u32,
    token_count: usize,
    cached_tokens: u32,
) -> ProtoGenerateResponse {
    ProtoGenerateResponse::Vllm(Box::new(vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Chunk(
            vllm::GenerateStreamChunk {
                index,
                prompt_tokens,
                completion_tokens: token_count as u32,
                cached_tokens,
                token_ids: vec![1; token_count],
                ..Default::default()
            },
        )),
    }))
}

fn sglang_chunk(
    index: u32,
    prompt_tokens: u32,
    token_count: usize,
    completion_tokens: u32,
    cached_tokens: u32,
) -> ProtoGenerateResponse {
    ProtoGenerateResponse::Sglang(Box::new(sglang::GenerateResponse {
        response: Some(sglang::generate_response::Response::Chunk(
            sglang::GenerateStreamChunk {
                index,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                token_ids: vec![1; token_count],
                ..Default::default()
            },
        )),
        ..Default::default()
    }))
}

fn sglang_complete(
    index: u32,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
) -> ProtoGenerateResponse {
    ProtoGenerateResponse::Sglang(Box::new(sglang::GenerateResponse {
        response: Some(sglang::generate_response::Response::Complete(
            sglang::GenerateComplete {
                index,
                finish_reason: "stop".to_owned(),
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                ..Default::default()
            },
        )),
        ..Default::default()
    }))
}

#[tokio::test]
async fn a_cancelled_grpc_stream_charges_gathered_output_tokens_for_delta_and_cumulative_wires() {
    use tokio::sync::oneshot;

    use crate::routers::{
        common::sse::sse_channel, grpc::regular::streaming::tests::eof::gated_stream,
    };

    for (label, chunks) in [
        (
            "vllm delta",
            vec![
                Ok(vllm_chunk(0, 4, 3, 0)),
                Ok(vllm_chunk(0, 4, 4, 0)),
                Ok(vllm_chunk(0, 4, 2, 0)),
            ],
        ),
        (
            "sglang cumulative",
            vec![
                Ok(sglang_chunk(0, 4, 3, 3, 0)),
                Ok(sglang_chunk(0, 4, 4, 7, 0)),
                Ok(sglang_chunk(0, 4, 2, 9, 0)),
            ],
        ),
        (
            "sglang canned cumulative",
            vec![
                Ok(sglang_chunk(0, 4, 3, 1, 0)),
                Ok(sglang_chunk(0, 4, 4, 1, 0)),
                Ok(sglang_chunk(0, 4, 2, 1, 0)),
            ],
        ),
    ] {
        let gateway = limited_in("output_tokens_per_minute", 6);
        let first = asked(&gateway, 4).expect("output budget starts full");
        let guard = first.guard(None);
        let mut stream = ahead_sequence(chunks);
        stream.report_through(RequestEnd::of(&guard));
        assert!(matches!(stream.next().await, Some(Ok(_))), "{label}");
        assert!(matches!(stream.next().await, Some(Ok(_))), "{label}");
        drop((stream, guard));
        assert_eq!(refused_for(&gateway, 4).await, "output_tokens", "{label}");
    }

    let gateway = limited(10);
    let first = asked(&gateway, 4).expect("room for 4");
    let guard = first.guard(None);
    let (_gate_tx, gate_rx) = oneshot::channel();
    let (stream, _server) = gated_stream(
        vec![
            vllm::GenerateResponse {
                response: Some(vllm::generate_response::Response::Chunk(
                    vllm::GenerateStreamChunk {
                        index: 0,
                        prompt_tokens: 4,
                        completion_tokens: 3,
                        token_ids: vec![1, 2, 3],
                        ..Default::default()
                    },
                )),
            },
            vllm::GenerateResponse {
                response: Some(vllm::generate_response::Response::Chunk(
                    vllm::GenerateStreamChunk {
                        index: 0,
                        prompt_tokens: 4,
                        completion_tokens: 4,
                        token_ids: vec![4, 5, 6, 7],
                        ..Default::default()
                    },
                )),
            },
        ],
        gate_rx,
        vec![frame(&completed(0, 4, 1))],
        "0",
    )
    .await;
    let (client, rx) = sse_channel();
    let mut stream = stream;
    stream.report_through(RequestEnd::of(&guard));
    let mut stream = stream.until_client_gone(&client, "req-cancel-charge");
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    drop(rx);
    assert!(stream.next().await.is_none());
    assert!(stream.client_left());
    drop((stream, guard));
    assert!(asked(&gateway, 1).is_err(), "4 input + 7 output = 11 > 10");
}

#[tokio::test]
async fn a_mid_stream_grpc_error_charges_gathered_output_tokens_and_zero_token_failure_keeps_charge(
) {
    let gateway = limited_in("output_tokens_per_minute", 6);
    let first = asked(&gateway, 4).expect("room");
    let guard = first.guard(None);
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 4, 3, 3, 0)),
        Ok(sglang_chunk(0, 4, 4, 7, 0)),
        Err(tonic::Status::internal("mid-stream backend failure")),
    ]);
    stream.report_through(RequestEnd::of(&guard));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(refused_for(&gateway, 1).await, "output_tokens");

    let gateway = limited(10);
    let first = asked(&gateway, 6).expect("room for 6");
    let guard = first.guard(None);
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 2, 1, 1, 0)),
        Err(tonic::Status::internal("shorter prompt then error")),
    ]);
    stream.report_through(RequestEnd::of(&guard));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert!(
        asked(&gateway, 3).is_ok(),
        "6 admission + 1 output = 7 spent"
    );
    assert!(asked(&gateway, 1).is_err(), "10 of 10 spent");

    let gateway = limited(8);
    let first = asked(&gateway, 4).expect("room for 4");
    let guard = first.guard(None);
    read_through(RequestEnd::of(&guard), Vec::new(), "13").await;
    drop(guard);
    assert!(asked(&gateway, 4).is_ok(), "zero-token failure keeps 4");
    assert!(asked(&gateway, 1).is_err(), "8 of 8 spent");
}

#[tokio::test]
async fn a_normal_or_stopped_grpc_stream_never_double_charges_on_drop() {
    let gateway = limited_in("output_tokens_per_minute", 10);
    let first = asked(&gateway, 4).expect("room");
    let guard = first.guard(None);
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 4, 3, 3, 0)),
        Ok(sglang_chunk(0, 4, 3, 6, 0)),
        Ok(sglang_complete(0, 4, 6, 0)),
    ]);
    stream.report_through(RequestEnd::of(&guard));
    while stream.next().await.is_some() {}
    assert!(stream.next().await.is_none());
    drop((stream, guard));
    assert!(asked(&gateway, 4).is_ok(), "6 <= 10, not double-charged 12");

    let gateway = limited_in("output_tokens_per_minute", 10);
    let first = asked(&gateway, 4).expect("room");
    let guard = first.guard(None);
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 4, 3, 3, 0)),
        Ok(sglang_chunk(0, 4, 3, 6, 0)),
    ]);
    stream.report_through(RequestEnd::of(&guard));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    stream.abort_past_stop(|| (4, 6, 0));
    drop(guard);
    assert!(asked(&gateway, 4).is_ok(), "6 <= 10, not double-charged 12");

    let gateway = limited_in("output_tokens_per_minute", 6);
    let first = asked(&gateway, 4).expect("room");
    let guard = first.guard(None);
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 4, 3, 3, 0)),
        Ok(sglang_complete(0, 4, 3, 0)),
        Ok(sglang_chunk(1, 4, 4, 4, 0)),
    ]);
    stream.report_through(RequestEnd::of(&guard));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    drop((stream, guard));
    assert_eq!(refused_for(&gateway, 4).await, "output_tokens");

    let (heard, pair) = heard_pair();
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let (mut prefill, _prefill) = scripted_stream(vec![frame(&hit(0, 7, 1, 4))], "0").await;
    let mut decode = ahead_sequence(vec![
        Ok(sglang_chunk(0, 7, 3, 3, 7)),
        Ok(sglang_chunk(0, 7, 2, 5, 7)),
    ]);
    ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
    assert!(matches!(prefill.next().await, Some(Ok(_))));
    assert!(matches!(decode.next().await, Some(Ok(_))));
    drop((prefill, decode, guards, pair));
    assert_eq!(
        decode_end(&heard),
        "completed Decode Cancelled in 7 out 3 cached 4"
    );

    let (heard, guard, end) = heard_request();
    let shared = SharedEnd::among(end);
    let (first_share, second_share) = (shared.reader(), shared.reader());
    let mut first = ahead_sequence(vec![
        Ok(sglang_chunk(0, 6, 2, 2, 0)),
        Ok(sglang_complete(0, 6, 2, 0)),
    ]);
    first.put_report_layer(RequestEnd::default(), Some(first_share));
    let mut second = ahead_sequence(vec![
        Ok(sglang_chunk(0, 7, 3, 3, 0)),
        Ok(sglang_chunk(0, 7, 4, 7, 0)),
    ]);
    second.put_report_layer(RequestEnd::default(), Some(second_share));
    while first.next().await.is_some() {}
    assert!(matches!(second.next().await, Some(Ok(_))));
    drop((first, second, shared, guard));
    assert_eq!(ends(&heard), ["completed Cancelled in 13 out 5"]);
}

#[tokio::test]
async fn cached_tokens_tracks_latest_snapshot_per_choice_across_retraction() {
    let (heard, guard, end) = heard_request();
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 10, 1, 1, 2)),
        Ok(sglang_chunk(0, 10, 1, 2, 2)),
        Ok(sglang_complete(0, 10, 2, 1)),
    ]);
    stream.report_through(end);
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed Ok 200 in 10 out 2 cached 1"]);

    let gateway = limited_in("uncached_tokens_per_minute", 10);
    let first = asked(&gateway, 10).expect("room for 10");
    let guard = first.guard(None);
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 10, 1, 1, 2)),
        Ok(sglang_complete(0, 10, 1, 1)),
    ]);
    stream.report_through(RequestEnd::of(&guard));
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(refused_for(&gateway, 2).await, "uncached_tokens");
    assert!(asked(&gateway, 1).is_ok(), "9 of 10 uncached spent");

    let (heard, guard, end) = heard_request();
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 10, 1, 1, 4)),
        Ok(sglang_chunk(1, 10, 1, 1, 2)),
        Ok(sglang_complete(0, 10, 1, 1)),
        Ok(sglang_complete(1, 10, 1, 3)),
    ]);
    stream.report_through(end);
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed Ok 200 in 10 out 2 cached 3"]);

    let (heard, guard, end) = heard_request();
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 10, 1, 1, 2)),
        Ok(sglang_chunk(0, 10, 1, 2, 1)),
        Ok(sglang_chunk(0, 10, 1, 3, 1)),
    ]);
    stream.report_through(end);
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed Cancelled in 10 out 2 cached 1"]);

    let (heard, pair) = heard_pair();
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let mut prefill = ahead_sequence(vec![
        Ok(sglang_chunk(0, 10, 0, 0, 4)),
        Ok(sglang_complete(0, 10, 0, 1)),
    ]);
    let mut decode = ahead_sequence(vec![Ok(sglang_complete(0, 10, 2, 7))]);
    ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
    while prefill.next().await.is_some() {}
    while decode.next().await.is_some() {}
    drop((prefill, decode, guards, pair));
    assert_eq!(
        decode_end(&heard),
        "completed Decode Ok 200 in 10 out 2 cached 1"
    );
}

#[tokio::test]
async fn an_engine_error_complete_charges_gathered_tokens_without_duplicating_delta_chunks() {
    let vllm_error = |index: u32, prompt: u32, completion: u32| {
        frame(&vllm::GenerateComplete {
            finish_reason: "error".to_owned(),
            ..completed(index, prompt, completion)
        })
    };

    let (heard, guard, end) = heard_request();
    let (mut stream, _server) = scripted_stream(vec![vllm_error(0, 10, 5)], "0").await;
    stream.report_through(end);
    let Some(Err(err)) = stream.next().await else {
        panic!("an error item");
    };
    assert_eq!(err.code(), tonic::Code::Internal);
    assert_eq!(err.message(), super::ENGINE_ERROR_MESSAGE);
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed ServerError 500 in 10 out 5"]);

    let gateway = limited_in("output_tokens_per_minute", 4);
    let first = asked(&gateway, 10).expect("room");
    let guard = first.guard(None);
    let (mut stream, _server) = scripted_stream(vec![vllm_error(0, 10, 5)], "0").await;
    stream.report_through(RequestEnd::of(&guard));
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(refused_for(&gateway, 1).await, "output_tokens");

    let (heard, guard, end) = heard_request();
    let (mut stream, _server) = scripted_stream(
        vec![chunk(0, "abc"), chunk(0, "de"), vllm_error(0, 10, 5)],
        "0",
    )
    .await;
    stream.report_through(end);
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed ServerError 500 in 10 out 5"]);

    let (heard, guard, end) = heard_request();
    let sglang_error = ProtoGenerateResponse::Sglang(Box::new(sglang::GenerateResponse {
        response: Some(sglang::generate_response::Response::Complete(
            sglang::GenerateComplete {
                index: 0,
                finish_reason: "error".to_owned(),
                prompt_tokens: 10,
                completion_tokens: 5,
                ..Default::default()
            },
        )),
        ..Default::default()
    }));
    let mut stream = ahead_sequence(vec![Ok(sglang_error)]);
    stream.report_through(end);
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed ServerError 500 in 10 out 5"]);

    let (heard, guard, end) = heard_request();
    let sglang_zero_error = ProtoGenerateResponse::Sglang(Box::new(sglang::GenerateResponse {
        response: Some(sglang::generate_response::Response::Complete(
            sglang::GenerateComplete {
                index: 0,
                finish_reason: "error".to_owned(),
                prompt_tokens: 10,
                completion_tokens: 0,
                ..Default::default()
            },
        )),
        ..Default::default()
    }));
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 10, 3, 3, 0)),
        Ok(sglang_chunk(0, 10, 2, 5, 0)),
        Ok(sglang_zero_error),
    ]);
    stream.report_through(end);
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed ServerError 500 in 10 out 5"]);

    let (heard, guard, end) = heard_request();
    let (stream, _server) = scripted_stream(vec![vllm_error(0, 10, 5)], "0").await;
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
    let mut stream = stream.tracked_decode_side(worker, None);
    assert_eq!(stream.first_response().await, FirstItem::Failure);
    stream.report_through(end);
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed ServerError 500 in 10 out 5"]);

    let (heard, guard, end) = heard_request();
    let (child, _server) = scripted_stream(vec![vllm_error(0, 10, 5)], "0").await;
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
    let mut stream = ProtoStream::Fanout(FanoutStream::new(vec![child.tracked(worker, 10, false)]));
    stream.report_through(end);
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed ServerError 500 in 10 out 5"]);
}

#[tokio::test]
async fn complete_frames_past_the_choice_cap_still_accumulate_counts() {
    let completes = [hit(4096, 7, 5, 3), hit(5000, 7, 4, 4)];
    let frames = completes.iter().map(frame).collect();
    let (heard, guard, end) = heard_request();
    read_through(end, frames, "0").await;
    drop(guard);
    assert_eq!(ends(&heard), ["completed Ok 200 in 7 out 9 cached 4"]);
}

#[tokio::test]
async fn repeated_index_zero_finalized_completes_keep_max_cached_tokens_alongside_chunk_retraction()
{
    let (heard, guard, end) = heard_request();
    let mut stream = ahead_sequence(vec![
        Ok(sglang_complete(0, 10, 2, 4)),
        Ok(sglang_complete(0, 10, 3, 1)),
    ]);
    stream.report_through(end);
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed Ok 200 in 10 out 5 cached 4"]);

    let gateway = limited_in("uncached_tokens_per_minute", 10);
    let first = asked(&gateway, 10).expect("room for 10");
    let guard = first.guard(None);
    let mut stream = ahead_sequence(vec![
        Ok(sglang_complete(0, 10, 2, 4)),
        Ok(sglang_complete(0, 10, 3, 1)),
    ]);
    stream.report_through(RequestEnd::of(&guard));
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert!(asked(&gateway, 4).is_ok(), "6 of 10 uncached spent");
    assert_eq!(refused_for(&gateway, 1).await, "uncached_tokens");

    let (heard, guard, end) = heard_request();
    let mut stream = ahead_sequence(vec![
        Ok(sglang_chunk(0, 10, 1, 1, 6)),
        Ok(sglang_chunk(0, 10, 1, 2, 3)),
        Ok(sglang_complete(0, 10, 2, 4)),
        Ok(sglang_complete(0, 10, 3, 1)),
    ]);
    stream.report_through(end);
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed Ok 200 in 10 out 5 cached 4"]);

    let (heard, pair) = heard_pair();
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let mut prefill = ahead_sequence(vec![
        Ok(sglang_complete(0, 10, 0, 4)),
        Ok(sglang_complete(0, 10, 0, 1)),
    ]);
    let mut decode = ahead_sequence(vec![Ok(sglang_complete(0, 10, 2, 7))]);
    ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
    while prefill.next().await.is_some() {}
    while decode.next().await.is_some() {}
    drop((prefill, decode, guards, pair));
    assert_eq!(
        decode_end(&heard),
        "completed Decode Ok 200 in 10 out 2 cached 4"
    );
}

#[tokio::test]
async fn an_empty_delta_chunk_before_an_error_complete_charges_the_completes_tokens() {
    let vllm_error = |index: u32, prompt: u32, completion: u32| {
        frame(&vllm::GenerateComplete {
            finish_reason: "error".to_owned(),
            ..completed(index, prompt, completion)
        })
    };

    let (heard, guard, end) = heard_request();
    let (mut stream, _server) =
        scripted_stream(vec![chunk_of_ids(0, Vec::new()), vllm_error(0, 7, 3)], "0").await;
    stream.report_through(end);
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed ServerError 500 in 7 out 3"]);

    let gateway = limited_in("output_tokens_per_minute", 2);
    let first = asked(&gateway, 7).expect("room");
    let guard = first.guard(None);
    let (mut stream, _server) =
        scripted_stream(vec![chunk_of_ids(0, Vec::new()), vllm_error(0, 7, 3)], "0").await;
    stream.report_through(RequestEnd::of(&guard));
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(refused_for(&gateway, 1).await, "output_tokens");

    let (heard, guard, end) = heard_request();
    let (mut stream, _server) =
        scripted_stream(vec![chunk(0, "ab"), vllm_error(0, 10, 5)], "0").await;
    stream.report_through(end);
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Err(_))));
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed ServerError 500 in 10 out 5"]);

    for complete_tokens in [1, 3, 99] {
        let (heard, guard, end) = heard_request();
        read_through(
            end,
            vec![
                chunk(0, "ab"),
                chunk(0, "c"),
                frame(&completed(0, 7, complete_tokens)),
            ],
            "0",
        )
        .await;
        drop(guard);
        assert_eq!(
            ends(&heard),
            ["completed Ok 200 in 7 out 3"],
            "complete_tokens={complete_tokens}"
        );
    }

    let (heard, guard, end) = heard_request();
    read_through(
        end,
        vec![chunk_of_ids(0, Vec::new()), frame(&completed(0, 7, 3))],
        "0",
    )
    .await;
    drop(guard);
    assert_eq!(ends(&heard), ["completed Ok 200 in 7 out 0"]);

    let (heard, guard, end) = heard_request();
    read_through(end, vec![frame(&completed(0, 7, 3))], "0").await;
    drop(guard);
    assert_eq!(ends(&heard), ["completed Ok 200 in 7 out 3"]);
}

#[tokio::test]
async fn an_engine_error_complete_read_ahead_still_charges_gathered_tokens() {
    let vllm_error = frame(&vllm::GenerateComplete {
        finish_reason: "error".to_owned(),
        ..completed(0, 10, 5)
    });

    let (heard, guard, end) = heard_request();
    let (mut stream, _server) = scripted_stream(vec![vllm_error.clone()], "0").await;
    assert!(
        !matches!(stream.first_item_ahead().await, Some(Ok(r)) if r.is_output()),
        "an engine error is not output handoff"
    );
    stream.report_through(end);
    let Some(Err(err)) = stream.next().await else {
        panic!("an error item");
    };
    assert_eq!(err.code(), tonic::Code::Internal);
    assert_eq!(err.message(), super::ENGINE_ERROR_MESSAGE);
    drop((stream, guard));
    assert_eq!(ends(&heard), ["completed ServerError 500 in 10 out 5"]);

    let (heard, pair) = heard_pair();
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let (mut prefill, _prefill) = scripted_stream(vec![frame(&hit(0, 10, 1, 4))], "0").await;
    let (mut decode, _decode) = scripted_stream(vec![vllm_error.clone()], "0").await;
    assert!(!matches!(decode.first_item_ahead().await, Some(Ok(r)) if r.is_output()));
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
    let mut decode = decode.tracked_decode_side(worker, None);
    ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
    assert!(matches!(prefill.next().await, Some(Ok(_))));
    assert!(matches!(decode.next().await, Some(Err(_))));
    drop((prefill, decode, guards, pair));
    assert_eq!(
        decode_end(&heard),
        "completed Decode ServerError 500 in 10 out 5 cached 4"
    );

    let (mut untracked, _server) = scripted_stream(vec![vllm_error], "0").await;
    assert!(untracked.first_item_ahead().await.is_some());
    let Some(Err(err)) = untracked.next().await else {
        panic!("untracked ahead still rejects engine error");
    };
    assert_eq!(err.code(), tonic::Code::Internal);
    assert_eq!(err.message(), super::ENGINE_ERROR_MESSAGE);
}
