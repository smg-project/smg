use futures::FutureExt;
use smg_grpc_client::vllm_proto::{GenerateComplete, TopLogProbs};

use super::*;

fn chunk(index: u32, token_ids: &[u32], completion_tokens: u32) -> GenerateResponse {
    let top = |&id: &u32| TopLogProbs {
        values: vec![-0.5, -1.5],
        token_ids: vec![id, id + 100],
    };
    GenerateResponse {
        response: Some(Response::Chunk(GenerateStreamChunk {
            token_ids: token_ids.to_vec(),
            prompt_tokens: 7,
            completion_tokens,
            cached_tokens: 4,
            output_logprobs: Some(OutputLogProbs {
                token_logprobs: token_ids.iter().map(|&id| -(id as f32)).collect(),
                token_ids: token_ids.to_vec(),
                top_logprobs: token_ids.iter().map(top).collect(),
            }),
            input_logprobs: None,
            index,
        })),
    }
}

fn complete(index: u32) -> GenerateResponse {
    GenerateResponse {
        response: Some(Response::Complete(GenerateComplete {
            index,
            ..Default::default()
        })),
    }
}

fn sent(
    interval: usize,
    items: Vec<Result<GenerateResponse, Status>>,
) -> Vec<Result<GenerateResponse, String>> {
    gather(Box::pin(stream::iter(items)), interval)
        .map(|item| item.map_err(|status| status.message().to_string()))
        .collect()
        .now_or_never()
        .expect("every item is ready")
}

#[test]
fn each_choice_gathers_its_own_tokens_logprobs_and_totals_and_ends_alone() {
    let items = vec![
        Ok(chunk(0, &[], 0)),
        Ok(chunk(0, &[1], 1)),
        Ok(chunk(1, &[21], 1)),
        Ok(chunk(1, &[22], 2)),
        Ok(chunk(0, &[2], 2)),
        Ok(complete(0)),
        Ok(chunk(1, &[23, 24], 4)),
        Ok(complete(1)),
    ];
    assert_eq!(
        sent(3, items),
        [
            Ok(chunk(0, &[], 0)),
            Ok(chunk(0, &[1], 1)),
            Ok(chunk(1, &[21], 1)),
            Ok(chunk(0, &[2], 2)),
            Ok(complete(0)),
            Ok(chunk(1, &[22, 23, 24], 4)),
            Ok(complete(1)),
        ]
    );
}

#[test]
fn an_error_sends_every_choices_held_tokens_first() {
    let items = vec![
        Ok(chunk(0, &[1], 1)),
        Ok(chunk(1, &[21], 1)),
        Ok(chunk(1, &[22], 2)),
        Ok(chunk(0, &[2], 2)),
        Err(Status::unavailable("shutting down")),
    ];
    assert_eq!(
        sent(3, items),
        [
            Ok(chunk(0, &[1], 1)),
            Ok(chunk(1, &[21], 1)),
            Ok(chunk(0, &[2], 2)),
            Ok(chunk(1, &[22], 2)),
            Err("shutting down".to_string()),
        ]
    );
}
