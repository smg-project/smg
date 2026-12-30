use std::time::Duration;

use proto::generate_response::Response as GenResp;
use smg_grpc_client::vllm_proto as proto;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use crate::engine_answers::{VllmAnswers, VllmGenerateStream};

pub type GenerateTx = mpsc::Sender<Result<proto::GenerateResponse, Status>>;

pub fn chunk(id: u32) -> proto::GenerateResponse {
    proto::GenerateResponse {
        response: Some(GenResp::Chunk(proto::GenerateStreamChunk {
            token_ids: vec![id],
            prompt_tokens: 1,
            completion_tokens: 1,
            index: 0,
            ..Default::default()
        })),
    }
}

pub fn complete(finish_reason: &str, tokens: u32) -> proto::GenerateResponse {
    complete_with(finish_reason, (1..=tokens).collect())
}

pub fn complete_with(finish_reason: &str, output_ids: Vec<u32>) -> proto::GenerateResponse {
    let completion_tokens = u32::try_from(output_ids.len()).unwrap_or(u32::MAX);
    proto::GenerateResponse {
        response: Some(GenResp::Complete(proto::GenerateComplete {
            output_ids,
            finish_reason: finish_reason.to_string(),
            prompt_tokens: 1,
            completion_tokens,
            index: 0,
            ..Default::default()
        })),
    }
}

/// A `delay` the test never reaches holds the sender and writes nothing.
pub fn produce_after(tx: GenerateTx, delay: Duration, tokens: u32) {
    produce_from(tx, delay, 1, tokens);
}

pub fn produce_from(tx: GenerateTx, delay: Duration, first: u32, tokens: u32) {
    let skip = usize::try_from(first.saturating_sub(1)).unwrap_or(usize::MAX);
    produce_ids(tx, delay, (1..=tokens).collect(), skip);
}

#[expect(
    clippy::disallowed_methods,
    reason = "test mock; the producer task ends with its stream"
)]
pub fn produce_ids(tx: GenerateTx, delay: Duration, ids: Vec<u32>, skip: usize) {
    tokio::spawn(async move {
        tokio::time::sleep(delay).await;
        for &id in &ids[skip.min(ids.len())..] {
            if tx.send(Ok(chunk(id))).await.is_err() {
                return;
            }
        }
        let _ = tx.send(Ok(complete_with("stop", ids))).await;
    });
}

#[derive(Clone, Debug)]
pub struct HeldHeadersEngine {
    pub hold: Duration,
    pub first_chunk_buffered: bool,
    pub in_stream_delay: Duration,
    pub output_tokens: u32,
    pub output_ids: Option<Vec<u32>>,
}

impl HeldHeadersEngine {
    pub fn eager(delay: Duration, output_tokens: u32) -> Self {
        Self {
            hold: Duration::ZERO,
            first_chunk_buffered: false,
            in_stream_delay: delay,
            output_tokens,
            output_ids: None,
        }
    }

    pub fn holding(hold: Duration, output_tokens: u32) -> Self {
        Self {
            hold,
            first_chunk_buffered: false,
            in_stream_delay: Duration::ZERO,
            output_tokens,
            output_ids: None,
        }
    }
}

#[tonic::async_trait]
impl VllmAnswers for HeldHeadersEngine {
    async fn generate(
        &self,
        _request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        let (tx, rx) = mpsc::channel(8);
        if !self.hold.is_zero() {
            tokio::time::sleep(self.hold).await;
        }
        let ids = self
            .output_ids
            .clone()
            .unwrap_or_else(|| (1..=self.output_tokens).collect());
        let mut skip = 0;
        if let (true, Some(&first)) = (self.first_chunk_buffered, ids.first()) {
            tx.send(Ok(chunk(first)))
                .await
                .map_err(|_| Status::cancelled("stream closed"))?;
            skip = 1;
        }
        produce_ids(tx, self.in_stream_delay, ids, skip);
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}
