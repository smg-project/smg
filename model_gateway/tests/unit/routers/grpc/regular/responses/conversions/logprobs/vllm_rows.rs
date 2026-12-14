use super::*;

#[tracing_test::traced_test]
#[tokio::test]
async fn the_sample_takes_only_its_rank_in_the_alternatives() {
    use smg_grpc_client::vllm_proto::{GenerateComplete, OutputLogProbs, TopLogProbs};

    let tokenizer = letter_tokenizer();
    // After the sample `a`, a row ranks letters scored by their distance from `a`.
    for (limit, sample, ranks, expected) in [
        (0, -0.5, "", ""),
        (1, -0.5, "a", "a"),
        (1, -1.5, "b", "b"),
        (2, -1.5, "ba", "ba"),
        (2, -3.0, "bc", "bc"),
        (20, -1.5, "bcdefghijklmnopqrsta", "bacdefghijklmnopqrst"),
        (20, -20.0, "bcdefghijklmnopqrsta", "bcdefghijklmnopqrsta"),
        (20, -25.0, "bcdefghijklmnopqrstu", "bcdefghijklmnopqrstu"),
        (1, -5.0, "", ""),
        (2, -0.5, "b", ""),
        (2, -3.0, "b", ""),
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
                    values: std::iter::once('a')
                        .chain(ranks.chars())
                        .map(score)
                        .collect(),
                    token_ids: std::iter::once('a')
                        .chain(ranks.chars())
                        .map(|letter| 100 + u32::from(letter as u8 - b'a'))
                        .collect(),
                }],
            }),
            ..Default::default()
        }));
        let choice = read_choice(&spec, &tokenizer, &complete)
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
    logs_assert(|lines| log_count(lines, &["WARN", "predates the sample's slot", "rows=1"], 3));
}
