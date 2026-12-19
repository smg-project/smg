use engine_zmq_client::{
    codec::{decode_msgpack, encode_msgpack},
    mock_engine::{tokenspeed_prompt_logprobs, tokenspeed_ready_response},
    protocol::tokenspeed::output::{
        BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, OUTPUT_TOP_LOGPROBS_IDX,
        OUTPUT_TOP_LOGPROBS_VAL,
    },
};
use futures::StreamExt;
use serde_json::json;
use tokenspeed_proto::generate_response::Response;

use super::*;
use crate::test_support::connected_pair_declaring;

#[test]
fn per_position_token_id_lists_require_the_request_prefix_and_one_layout_on_every_rank() {
    let ready = tokenspeed_ready_response();
    let mut moved = ready.clone();
    let mut different = ready.clone();
    let mut missing = ready.clone();
    let request = "TokenizedGenerateReqInput";
    moved
        .positional_layouts
        .get_mut(request)
        .unwrap()
        .swap(29, 30);
    let columns = BATCH_TOKEN_ID_OUT_SLIM_TAG;
    different
        .positional_layouts
        .get_mut(columns)
        .unwrap()
        .swap(16, 17);
    missing.positional_layouts.get_mut(columns).unwrap().pop();
    for middle in [cache_ready(), moved, different, missing] {
        let engines = [ready.clone(), middle, ready.clone()]
            .into_iter()
            .enumerate()
            .map(|(i, ready_response)| ConnectedEngine {
                engine_id: EngineId::from_engine_index(i as u32),
                ready_response,
            })
            .collect::<Vec<_>>();
        let connection = TokenSpeedConnection {
            grid_tensors: GridTensors::Positions,
            max_model_len: engines[0].ready_response.max_model_len,
            ranks: &RankIndices::of(&engines),
            logprobs: LogprobColumns::of(&engines),
            yields: &PinYieldNote::default(),
        };
        let mut req = ts_tokenized_req(Default::default());
        assert!(translate_request_tokenspeed_for(req.clone(), &connection).is_ok());
        req.logprob_start_len = Some(0);
        req.token_ids_logprob_rows = Some(Default::default());
        assert_eq!(
            translate_request_tokenspeed_for(req, &connection).unwrap_err(),
            "token_ids_logprob_rows requires a direct TokenSpeed ZMQ worker with prompt row support."
        );
    }
}

#[tokio::test]
async fn a_zero_token_completion_carries_the_requested_prompt_logprobs_once() {
    let (client, engine, _dir) =
        connected_pair_declaring(RuntimeType::TokenSpeed, tokenspeed_ready_response()).await;
    let (mut input, mut output) = engine.split();
    let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams {
        max_new_tokens: Some(0),
        ..Default::default()
    });
    req.stream = false;
    req.return_logprob = true;
    req.logprob_start_len = Some(0);
    req.token_ids_logprob_rows = Some(tokenspeed_proto::TokenIdRows {
        rows: vec![
            tokenspeed_proto::TokenIdRow {
                token_ids: vec![2, 7],
            },
            Default::default(),
        ],
    });
    let mut stream = client.generate_tokenspeed(req).await.unwrap();
    let frames = input.recv_frames().await.unwrap();
    let wire: TokenizedGenerateReqInput = decode_msgpack(&frames[1]).unwrap();
    assert_eq!(wire.token_ids_logprob_rows, Some(vec![vec![2, 7], vec![]]));
    let batch = tokenspeed_prompt_logprobs(
        &wire,
        &json!([null, -1.25, -0.5]),
        &json!([null, [-1.25, -7.5], null]),
    );
    output
        .send_frames(vec![encode_msgpack(&batch).unwrap().into()])
        .await
        .unwrap();
    let reply = tokio::time::timeout(engine_zmq_client::mock_engine::MOCK_DEADLINE, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let Some(vllm::generate_response::Response::Complete(done)) = reply.response else {
        panic!("expected one completion");
    };
    let prompt = done.input_logprobs.unwrap();
    assert_eq!(prompt.token_ids, [1, 2, 3]);
    let rows = prompt.token_ids_logprobs;
    assert_eq!(rows.len(), 3);
    assert!(rows[0].values.is_empty() && rows[2].values.is_empty());
    assert_eq!(rows[1].values, [-1.25, -7.5]);
    assert!(rows[1].token_ids.is_empty());
    assert!(stream.next().await.is_none());
}

#[test]
fn one_rank_needs_a_prefill_only_request_even_with_top_columns() {
    let prefill = RankIndices::new(vec![0]);
    let decode = RankIndices::decode(vec![0]);
    let translate = |req, ranks, max_model_len| {
        translate_request_tokenspeed_for(
            req,
            &TokenSpeedConnection {
                grid_tensors: GridTensors::Positions,
                max_model_len,
                ranks,
                logprobs: LogprobColumns {
                    prompt: true,
                    top: true,
                    token_id_rows: false,
                },
                yields: &PinYieldNote::default(),
            },
        )
    };
    let wide = default_ready_response().max_model_len;
    // The prompt holds three tokens, so a window of four leaves room for one.
    for (ranks, max_new_tokens, window, stream, score, requested, expected) in [
        (&prefill, Some(1), wide, false, true, 1, 2),
        (&prefill, Some(2), wide, false, true, 1, 0),
        (&prefill, None, wide, false, true, 1, 0),
        (&prefill, None, 4, false, true, 1, 2),
        (&prefill, Some(8), 4, false, true, 1, 2),
        (&prefill, None, 5, false, true, 1, 0),
        (&decode, None, 4, false, true, 1, 0),
        (&decode, Some(1), wide, false, true, 1, 0),
        (&prefill, Some(1), wide, true, true, 1, 0),
        (&prefill, Some(1), wide, false, false, 1, 0),
        (&prefill, Some(1), wide, false, true, 0, 0),
        (&prefill, Some(2), wide, false, true, 5, 5),
    ] {
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams {
            max_new_tokens,
            ..Default::default()
        });
        req.stream = stream;
        req.return_logprob = score;
        req.top_logprobs_num = requested;
        let wire = translate(req, ranks, window).expect("declared columns");
        assert_eq!(wire.return_logprob, score);
        assert_eq!(wire.logprob_start_len, -1);
        assert_eq!(
            wire.top_logprobs_num, expected,
            "{max_new_tokens:?} in {window} for {requested}"
        );
    }
    let mut req = ts_tokenized_req(Default::default());
    req.return_logprob = true;
    req.top_logprobs_num = 5;
    req.logprob_start_len = Some(0);
    let wire = translate(req, &prefill, wide).expect("both columns declared");
    assert_eq!((wire.top_logprobs_num, wire.logprob_start_len), (5, 0));

    let mut req = ts_tokenized_req(Default::default());
    req.token_ids_logprob = vec![1, 2];
    assert!(translate(req, &prefill, wide).is_err());
}

#[test]
fn padding_never_adds_a_rank_to_a_prompt_or_an_output_position() {
    let tick = TokenSpeedOutput {
        input_top_logprobs_idx: vec![None, Some(vec![7, 8])],
        input_top_logprobs_val: vec![None, Some(vec![-0.25, -1.25])],
        output_top_logprobs_idx: vec![vec![10, 11], vec![12]],
        output_top_logprobs_val: vec![vec![-0.5, -1.5], vec![-0.75]],
        ..Default::default()
    };
    for (requested, ranks) in [(0, 0), (1, 1), (2, 2), (5, 2)] {
        let record = slim_record(tick.clone(), requested);
        assert!(record.input_top_logprobs_idx[0].is_empty());
        assert!(record.input_top_logprobs_val[0].is_empty());
        assert_eq!(record.input_top_logprobs_idx[1], [7, 8][..ranks]);
        assert_eq!(record.input_top_logprobs_val[1], [-0.25, -1.25][..ranks]);
        assert_eq!(record.output_top_logprobs_idx[0], [10, 11][..ranks]);
        assert_eq!(record.output_top_logprobs_val[0], [-0.5, -1.5][..ranks]);
        assert_eq!(record.output_top_logprobs_idx[1], [12][..ranks.min(1)]);
        assert_eq!(record.output_top_logprobs_val[1], [-0.75][..ranks.min(1)]);
    }
}

#[test]
fn a_row_whose_columns_differ_in_width_pairs_nothing() {
    let tick = TokenSpeedOutput {
        input_top_logprobs_idx: vec![None, Some(vec![7])],
        input_top_logprobs_val: vec![None, Some(vec![-0.25, -1.25])],
        output_top_logprobs_idx: vec![vec![10, 11], vec![12, 13]],
        output_top_logprobs_val: vec![vec![-1.5], vec![-0.75, -1.75]],
        ..Default::default()
    };
    for requested in [1, 2] {
        let record = slim_record(tick.clone(), requested);
        assert!(record.input_top_logprobs_idx[1].is_empty());
        assert!(record.input_top_logprobs_val[1].is_empty());
        assert!(record.output_top_logprobs_idx[0].is_empty());
        assert!(record.output_top_logprobs_val[0].is_empty());
        assert_eq!(record.output_top_logprobs_idx[1], [12, 13][..requested]);
        assert_eq!(
            record.output_top_logprobs_val[1],
            [-0.75, -1.75][..requested]
        );
    }
}

#[tokio::test]
async fn the_direct_servicer_gets_only_requested_ranks_on_chunks_and_completions() {
    let mut ready = default_ready_response();
    ready.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.to_owned(),
        BASE_COLUMN_NAMES
            .into_iter()
            .chain([OUTPUT_TOP_LOGPROBS_VAL, OUTPUT_TOP_LOGPROBS_IDX])
            .map(str::to_owned)
            .collect(),
    );
    let (client, engine, _dir) = connected_pair_declaring(RuntimeType::TokenSpeed, ready).await;
    let (mut input, mut output) = engine.split();
    for (requested, samples, wire_count) in [
        (1, &[10_u32][..], 2),
        (1, &[12], 2),
        (2, &[10], 2),
        (1, &[10, 11], 0),
    ] {
        let length = samples.len() as u32;
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams {
            max_new_tokens: Some(length),
            ..Default::default()
        });
        req.request_id = format!("r-{requested}-{length}-{}", samples[0]);
        req.stream = false;
        req.return_logprob = true;
        req.top_logprobs_num = requested;
        let mut stream = client
            .generate_tokenspeed_streams(req)
            .await
            .expect("submit")
            .pop()
            .expect("one choice");
        let frames = input.recv_frames().await.expect("request");
        let wire: TokenizedGenerateReqInput = decode_msgpack(&frames[1]).expect("payload");
        assert_eq!(wire.top_logprobs_num, wire_count);
        assert!(wire.return_logprob);
        let values: Vec<f32> = samples
            .iter()
            .map(|&id| if id == 10 { -0.5 } else { -3.0 })
            .collect();
        let mut batch = json!([
            BATCH_TOKEN_ID_OUT_SLIM_TAG,
            [wire.rid],
            [samples],
            ["length"],
            [3],
            [length],
            [0],
            [values],
            [samples],
            0,
            0,
            0,
            4,
            100
        ]);
        if wire_count > 0 {
            batch
                .as_array_mut()
                .expect("batch")
                .extend([json!([[[-0.5, -1.5]]]), json!([[[10, 4]]])]);
        }
        output
            .send_frames(vec![encode_msgpack(&batch).expect("batch").into()])
            .await
            .expect("response");
        for complete in [false, true] {
            let item = stream.next().await.expect("response").expect("success");
            let reply = to_tokenspeed_response(&wire.rid, item);
            let scores = match reply.response.expect("chunk or complete") {
                Response::Chunk(chunk) if !complete => chunk.output_logprobs,
                Response::Complete(done) if complete => done.output_logprobs,
                other => panic!("unexpected reply {other:?}"),
            }
            .expect("sample scores");
            assert_eq!(scores.token_ids, samples);
            assert_eq!(scores.token_logprobs, values);
            if wire_count == 0 {
                assert!(scores.top_logprobs.is_empty());
                continue;
            }
            let [row] = scores.top_logprobs.as_slice() else {
                panic!("one row per token");
            };
            let count = requested as usize;
            assert_eq!(row.token_ids, [10, 4][..count]);
            assert_eq!(row.values, [-0.5, -1.5][..count]);
        }
        assert!(stream.next().await.is_none());
    }
}
