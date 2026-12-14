use super::*;

#[tracing_test::traced_test]
#[tokio::test]
async fn the_sample_takes_only_its_rank_in_the_alternatives() {
    use smg_grpc_client::vllm_proto::{GenerateComplete, OutputLogProbs, TopLogProbs};

    let tokenizer = letter_tokenizer();
    for (limit, sample, ranks, layout, expected) in [
        (0, -0.5, "", RankLayout::Ranked, ""),
        (1, -0.5, "a", RankLayout::Ranked, "a"),
        (1, -1.5, "b", RankLayout::Ranked, "b"),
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
            .scope(layout.into(), read_choice(&spec, &tokenizer, &complete))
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
    logs_assert(|lines| log_count(lines, &["WARN", "without ranked output rows"], 2));
}
