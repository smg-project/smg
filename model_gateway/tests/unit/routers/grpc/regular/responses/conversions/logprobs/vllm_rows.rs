use std::collections::BTreeSet;

use engine_zmq_client::protocol::vllm::{
    logprobs::{Logprobs, PositionLogprobs, TokenLogprob},
    output::{EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs},
};

use super::*;

pub(super) fn engine_batch(request_id: String, sample_rank: u32, filled: u32) -> EngineCoreOutputs {
    let entries = std::iter::once(sample_rank)
        .chain(1..=filled)
        .map(|rank| TokenLogprob {
            token_id: if rank == sample_rank { 100 } else { 100 + rank },
            logprob: -(rank as f32),
            rank,
        })
        .collect();
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        outputs: vec![EngineCoreOutput {
            request_id: request_id.as_str().into(),
            new_token_ids: vec![100],
            new_logprobs: Some(Logprobs {
                positions: vec![PositionLogprobs { entries }],
            }),
            finish_reason: Some(EngineCoreFinishReason::Length),
            ..Default::default()
        }],
        finished_requests: Some(BTreeSet::from([request_id])),
        ..Default::default()
    })
}

pub(super) fn scored_chunk(bytes: &[u8]) -> serde_json::Value {
    let mut chunks = std::str::from_utf8(bytes)
        .expect("chat stream")
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str::<serde_json::Value>(data).expect("chat chunk"))
        .filter(|chunk| chunk["choices"][0]["logprobs"]["content"][0].is_object());
    let chunk = chunks.next().expect("one scored token");
    assert!(chunks.next().is_none(), "the score was repeated");
    chunk
}

#[tracing_test::traced_test]
#[tokio::test]
async fn the_sample_takes_only_its_rank_in_the_alternatives() {
    use smg_grpc_client::vllm_proto::{GenerateComplete, OutputLogProbs, TopLogProbs};

    let tokenizer = letter_tokenizer();
    for (limit, sample, ranks, layout, expected) in [
        (0, -0.5, "", RankLayout::Ranked, ""),
        (1, -0.5, "a", RankLayout::Ranked, "a"),
        (1, -1.5, "b", RankLayout::Ranked, "b"),
        (2, -0.5, "a", RankLayout::Ranked, "a"),
        (2, -1.5, "ba", RankLayout::Ranked, "ba"),
        (2, -3.0, "bc", RankLayout::Ranked, "bc"),
        (2, -3.0, "b", RankLayout::Ranked, "b"),
        (
            20,
            -20.0,
            "bcdefghijklmnopqrsta",
            RankLayout::Ranked,
            "bcdefghijklmnopqrsta",
        ),
        (
            20,
            -25.0,
            "bcdefghijklmnopqrstu",
            RankLayout::Ranked,
            "bcdefghijklmnopqrstu",
        ),
        (1, -5.0, "a", RankLayout::LegacyVllm, ""),
        (2, -0.5, "ab", RankLayout::LegacyVllm, ""),
    ] {
        let (request, spec) = scoring_request(limit);
        let score = |letter: char| match letter {
            'a' => sample,
            _ => -((letter as u8 - b'a') as f32),
        };
        let complete = ProtoGenerateComplete::Vllm(Box::new(GenerateComplete {
            output_ids: vec![100],
            finish_reason: "length".to_string(),
            output_logprobs: Some(OutputLogProbs {
                token_logprobs: vec![sample],
                token_ids: vec![100],
                top_logprobs: vec![TopLogProbs {
                    values: ranks.chars().map(score).collect(),
                    token_ids: ranks
                        .chars()
                        .map(|letter| 100 + u32::from(letter as u8 - b'a'))
                        .collect(),
                }],
            }),
            ..Default::default()
        }));
        let choice = SCORE_LAYOUT
            .scope(
                layout.into(),
                read_choice(&spec, &tokenizer, &tokenizer, &complete),
            )
            .await
            .expect("answer");
        let output = scored_output(choice, &request);
        let row = &output[0]["content"][0]["logprobs"][0];
        assert_eq!(row["logprob"], sample);
        let tokens = row["top_logprobs"]
            .as_array()
            .expect("alternatives")
            .iter()
            .map(|entry| entry["token"].as_str().expect("token"))
            .collect::<String>();
        assert_eq!(tokens, expected, "{row}");
    }
    traced_lines_assert(|lines| log_count(lines, &["WARN", "without ranked output rows"], 2));
}
