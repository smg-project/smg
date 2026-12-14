//! The TensorRT-LLM wire (`--grpc-wire trtllm`): the engine's `TrtllmService`
//! over the same canned and scripted answers, realistic engine and ranks as
//! the other wires. A request on this wire names no rank and carries no
//! media here, and the start refuses a role with it, so a worker of this wire
//! answers whole requests alone.

use std::pin::Pin;

use futures::{Stream, StreamExt};
use smg_grpc_client::trtllm_proto as trt;
use tonic::{Request, Response, Status};
use trt::{
    generate_response::Response as GenResp,
    trtllm_service_server::{TrtllmService, TrtllmServiceServer},
};

use super::{
    constraint, Frame, GenerateInput, LogProbs, MockScheduler, Rendezvous, Shaping, TokenizerStream,
};
use crate::{
    admin_ops::Call,
    engine::KvEventStream,
    replay::f32_json,
    script::{self, MatchedStop},
};

const TOKENIZER_CALL: &str = "/trtllm.TrtllmService/GetTokenizer";

pub(super) type Server = TrtllmServiceServer<MockScheduler>;
type GenStream = Pin<Box<dyn Stream<Item = Result<trt::GenerateResponse, Status>> + Send>>;

/// What a scripted call on this wire asked, under the keys every wire writes.
pub(super) fn asked(request: &trt::GenerateRequest) -> serde_json::Value {
    let unset = trt::SamplingConfig::default();
    let sampling = request.sampling_config.as_ref().unwrap_or(&unset);
    let shaping = Shaping {
        min_p: sampling.min_p.unwrap_or(0.0),
        frequency_penalty: sampling.frequency_penalty.unwrap_or(0.0),
        presence_penalty: sampling.presence_penalty.unwrap_or(0.0),
        repetition_penalty: sampling.repetition_penalty.unwrap_or(1.0),
        min_new_tokens: sampling.min_tokens.unwrap_or(0),
        ignore_eos: request.ignore_eos,
        no_stop_trim: request.include_stop_token_in_output,
        logit_bias: Vec::new(),
        score_ids: &[],
    };
    shaping.join(serde_json::json!({
        "stream": request.streaming,
        "max_new_tokens": request.max_tokens,
        "n": sampling.num_return_sequences,
        "temperature": sampling.temperature.map(f32_json),
        "top_p": sampling.top_p.map(f32_json),
        "top_k": sampling.top_k,
        "seed": sampling.seed,
        "stop": request.stop,
        "stop_token_ids": request.stop_token_ids,
        "logprobs": request.output_config.as_ref().and_then(|output| output.logprobs),
        "media": 0,
        "media_ids": [],
        "constraint": request.guided_decoding.as_ref().and_then(guide),
    }))
}

/// The constraint a request's guided decoding names, as the other wires
/// write theirs; an unspecified guide is none.
fn guide(params: &trt::GuidedDecodingParams) -> Option<serde_json::Value> {
    use trt::guided_decoding_params::GuideType;
    let guide = params.guide.as_str();
    match params.guide_type() {
        GuideType::Unspecified => None,
        GuideType::Json => Some(constraint("json_object", true)),
        GuideType::JsonSchema => Some(constraint("json_schema", guide)),
        GuideType::Regex => Some(constraint("regex", guide)),
        GuideType::EbnfGrammar => Some(constraint("ebnf_grammar", guide)),
        GuideType::StructuralTag => Some(constraint("structural_tag", guide)),
    }
}

#[tonic::async_trait]
impl TrtllmService for MockScheduler {
    type GenerateStream = GenStream;
    type GetTokenizerStream = TokenizerStream;
    type SubscribeKvEventsStream = KvEventStream;

    async fn generate(
        &self,
        request: Request<trt::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let traceparent = super::trace_context(request.metadata());
        let req = request.into_inner();
        let asked = script::recorded().then(|| asked(&req));
        let tokenized = req.tokenized.unwrap_or_default();
        let sampling = req.sampling_config.unwrap_or_default();
        let logprobs = req.output_config.and_then(|output| output.logprobs);
        let frames = self
            .generate_frames(GenerateInput {
                request_id: req.request_id.clone(),
                prompt_ids: tokenized.input_token_ids,
                rendered: tokenized.original_text,
                // The engine reads a count left at zero as one sequence.
                choices: usize::try_from(sampling.num_return_sequences.max(1))
                    .unwrap_or(usize::MAX),
                max_new: Some(req.max_tokens),
                stream: req.streaming,
                logprobs: logprobs.map(|top| usize::try_from(top).unwrap_or(0)),
                // This proto carries no scores row for requested token ids.
                score_ids: Vec::new(),
                named_logprobs: logprobs.map(i64::from),
                named_score_ids: Vec::new(),
                pin: None,
                rendezvous: Rendezvous::None,
                encode_items: 0,
                media: Box::new(Vec::new),
                asked,
                traceparent,
            })
            .await?;
        let request_id = req.request_id;
        Ok(Response::new(Box::pin(frames.map(move |item| {
            item.map(|frame| response(&request_id, frame))
        }))))
    }

    async fn embed(
        &self,
        _request: Request<trt::EmbedRequest>,
    ) -> Result<Response<trt::EmbedResponse>, Status> {
        // Neither servicer of the engine serves embeddings on this wire.
        Err(Status::unimplemented("mock-worker"))
    }

    async fn health_check(
        &self,
        _request: Request<trt::HealthCheckRequest>,
    ) -> Result<Response<trt::HealthCheckResponse>, Status> {
        self.ops.record_call(Call::Health);
        // The engine answers `OK` while it serves and names what stops it
        // otherwise: any other status is a failed check to the gateway.
        let (healthy, message) = self.health();
        let status = if healthy { "OK" } else { message };
        Ok(Response::new(trt::HealthCheckResponse {
            status: status.to_string(),
        }))
    }

    async fn abort(
        &self,
        request: Request<trt::AbortRequest>,
    ) -> Result<Response<trt::AbortResponse>, Status> {
        self.abort_everywhere(&request.into_inner().request_id);
        Ok(Response::new(trt::AbortResponse {
            success: true,
            message: String::new(),
        }))
    }

    async fn get_model_info(
        &self,
        _request: Request<trt::GetModelInfoRequest>,
    ) -> Result<Response<trt::GetModelInfoResponse>, Status> {
        self.ops.record_call(Call::GetModelInfo);
        self.overrides.model_info().refusal("model info")?;
        let context = i32::try_from(self.cfg.context_length).unwrap_or(i32::MAX);
        let mut info = trt::GetModelInfoResponse {
            model_id: self.cfg.model_id.clone(),
            max_input_len: context,
            max_seq_len: context,
            vocab_size: 32000,
            ..Default::default()
        };
        // A replay states the bounds of the recorded engine, whichever wire
        // recorded them; this answer has no entry for the rest.
        if let Some(model) = super::recorded_model() {
            info.max_input_len = model.max_req_input_len;
            info.max_seq_len = model.max_context_length;
            info.vocab_size = model.vocab_size;
        }
        Ok(Response::new(info))
    }

    async fn get_server_info(
        &self,
        _request: Request<trt::GetServerInfoRequest>,
    ) -> Result<Response<trt::GetServerInfoResponse>, Status> {
        self.ops.record_call(Call::GetServerInfo);
        self.overrides.server_info().refusal("server info")?;
        Ok(Response::new(trt::GetServerInfoResponse {
            version: "mock".to_string(),
            backend: "pytorch".to_string(),
            tensor_parallel_size: 1,
            pipeline_parallel_size: 1,
            context_parallel_size: 1,
            world_size: 1,
            ..Default::default()
        }))
    }

    async fn get_loads(
        &self,
        request: Request<trt::GetLoadsRequest>,
    ) -> Result<Response<trt::GetLoadsResponse>, Status> {
        self.ops.record_call(Call::GetLoads);
        let loads: Vec<trt::SchedulerLoad> = self
            .load_rows(request.into_inner().dp_rank)?
            .into_iter()
            .map(|(dp_rank, s, _)| trt::SchedulerLoad {
                dp_rank,
                num_running_reqs: s.num_running_reqs,
                num_waiting_reqs: s.num_waiting_reqs,
                num_total_reqs: s.num_running_reqs.saturating_add(s.num_waiting_reqs),
                num_used_tokens: s.num_used_tokens,
                max_total_num_tokens: s.max_total_num_tokens,
                token_usage: s.token_usage,
                gen_throughput: s.gen_throughput,
                cache_hit_rate: s.cache_hit_rate,
                utilization: s.token_usage,
                max_running_requests: s.max_running_requests,
                num_waiting_uncached_tokens: s.num_waiting_uncached_tokens,
                prefill_throughput: s.prefill_throughput,
            })
            .collect();
        Ok(Response::new(trt::GetLoadsResponse {
            timestamp: String::new(),
            version: "mock".to_string(),
            dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
            loads,
        }))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<smg_grpc_client::common_proto::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        self.ops.record_call(Call::GetTokenizer);
        // A replay hands back the fetch its record holds; the mock has no
        // tokenizer artifacts of its own to serve.
        match super::recorded_tokenizer(&self.cfg, TOKENIZER_CALL)? {
            Some(chunks) => Ok(Response::new(chunks)),
            None => Err(Status::unimplemented("mock-worker")),
        }
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<smg_grpc_client::common_proto::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.ops.record_call(Call::SubscribeKvEvents);
        // The engine relays no KV events on this wire; its servicer streams
        // the load records alone, to a `loads_only` subscription.
        let request = request.into_inner();
        if !request.loads_only {
            return Err(Status::unimplemented("mock-worker"));
        }
        Ok(Response::new(self.kv_events(request)?))
    }
}

/// A frame in this wire's shape: a chunk carries its new ids and the running
/// counts, a completion the whole output under its sequence index.
fn response(request_id: &str, frame: Frame) -> trt::GenerateResponse {
    let response = match frame {
        Frame::Chunk(chunk) => GenResp::Chunk(trt::GenerateStreamChunk {
            token_ids: chunk.token_ids,
            sequence_index: chunk.index,
            prompt_tokens: chunk.prompt_tokens,
            completion_tokens: chunk.completion_tokens,
            cached_tokens: chunk.cached_tokens,
            logprobs: chunk.logprobs.map(logprobs).unwrap_or_default(),
        }),
        Frame::Complete(complete) => GenResp::Complete(trt::GenerateComplete {
            output_token_ids: complete.output_ids,
            sequence_index: complete.index,
            finish_reason: complete.finish_reason,
            matched_stop: complete.matched_stop.map(|stop| match stop {
                MatchedStop::Token(id) => trt::generate_complete::MatchedStop::MatchedTokenId(id),
                MatchedStop::Text(text) => {
                    trt::generate_complete::MatchedStop::MatchedStopStr(text)
                }
            }),
            prompt_tokens: complete.prompt_tokens,
            completion_tokens: complete.completion_tokens,
            cached_tokens: complete.cached_tokens,
            logprobs: complete.logprobs.map(logprobs).unwrap_or_default(),
            ..Default::default()
        }),
    };
    trt::GenerateResponse {
        request_id: request_id.to_string(),
        response: Some(response),
    }
}

/// The frame's logprobs in this wire's shape: one entry per token, its
/// alternatives inside it.
fn logprobs(logprobs: LogProbs) -> Vec<trt::TokenLogprob> {
    let mut top = logprobs.top.into_iter();
    logprobs
        .token_ids
        .into_iter()
        .zip(logprobs.token_logprobs)
        .map(|(token_id, logprob)| trt::TokenLogprob {
            token_id,
            logprob,
            top_logprobs: top
                .next()
                .map(|position| {
                    (position.ids.into_iter().zip(position.values))
                        .map(|(token_id, logprob)| trt::TopLogprob { token_id, logprob })
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use serde_json::json;
    use smg_grpc_client::tokenspeed_proto as ts;
    use tonic::{transport::Channel, Code};
    use tonic_health::pb::{
        health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
    };
    use trt::trtllm_service_client::TrtllmServiceClient;

    use super::*;
    use crate::{
        config::{Config, SchedulerWire},
        script::Answer,
    };

    fn request(id: &str, input_ids: &[u32], streaming: bool) -> trt::GenerateRequest {
        trt::GenerateRequest {
            request_id: id.to_string(),
            tokenized: Some(trt::TokenizedInput {
                input_token_ids: input_ids.to_vec(),
                ..Default::default()
            }),
            max_tokens: 16,
            streaming,
            ..Default::default()
        }
    }

    async fn read_frames(service: &MockScheduler, req: trt::GenerateRequest) -> Vec<GenResp> {
        let mut stream = service
            .generate(Request::new(req))
            .await
            .expect("accepted")
            .into_inner();
        let mut frames = Vec::new();
        while let Some(item) = stream.next().await {
            frames.push(item.expect("a frame").response.expect("a response"));
        }
        frames
    }

    /// A scripted call keeps the `traceparent` its metadata carries.
    #[tokio::test]
    async fn a_scripted_call_keeps_its_trace_context() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_525);
        script::enqueue(
            &service.name,
            vec![Answer::parse(&json!({"output_ids": [11]})).expect("an answer")],
        )
        .expect("a registered worker");
        let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
        let mut call = Request::new(request("tw-trace", &[7, 8], false));
        call.metadata_mut()
            .insert("traceparent", traceparent.parse().expect("an ASCII value"));
        let mut stream = service.generate(call).await.expect("accepted").into_inner();
        while let Some(item) = stream.next().await {
            item.expect("a frame");
        }
        let asked = script::asked(&service.name).expect("a registered worker");
        assert_eq!(asked.len(), 1, "one scripted call");
        assert_eq!(asked[0]["traceparent"], traceparent, "TensorRT-LLM");
    }

    /// A scripted answer streams as this wire's chunks (one per token, the
    /// running counts on each) and ends with its completion; each token's
    /// logprob carries the alternatives the output config asks for, and the
    /// matched stop text comes back in the proto's `oneof`.
    #[tokio::test]
    async fn a_scripted_answer_takes_this_wires_shape() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_521);
        script::enqueue(
            &service.name,
            vec![Answer::parse(&json!({
                "output_ids": [7, 8, 9], "logprobs": [-0.1, -0.2, -0.3],
                "finish_reason": "stop", "matched_stop": "</s>", "cached_tokens": 2
            }))
            .expect("an answer")],
        )
        .expect("a registered worker");
        let mut req = request("tw-script", &[1, 2, 3, 4], true);
        req.output_config = Some(trt::OutputConfig {
            logprobs: Some(2),
            ..Default::default()
        });
        let frames = read_frames(&service, req).await;
        assert_eq!(frames.len(), 4, "three chunks and the completion");
        let chunk = match &frames[1] {
            GenResp::Chunk(chunk) => chunk,
            other @ GenResp::Complete(_) => panic!("not a chunk: {other:?}"),
        };
        assert_eq!(chunk.token_ids, vec![8]);
        assert_eq!((chunk.prompt_tokens, chunk.completion_tokens), (4, 2));
        assert_eq!(chunk.logprobs.len(), 1, "one entry for the one new token");
        assert_eq!(chunk.logprobs[0].token_id, 8);
        assert_eq!(chunk.logprobs[0].top_logprobs.len(), 2, "two alternatives");
        match &frames[3] {
            GenResp::Complete(complete) => {
                assert_eq!(complete.output_token_ids, vec![7, 8, 9]);
                assert_eq!(complete.finish_reason, "stop");
                assert_eq!(
                    (
                        complete.prompt_tokens,
                        complete.completion_tokens,
                        complete.cached_tokens
                    ),
                    (4, 3, 2)
                );
                assert_eq!(
                    complete.matched_stop,
                    Some(trt::generate_complete::MatchedStop::MatchedStopStr(
                        "</s>".to_string()
                    ))
                );
            }
            other @ GenResp::Chunk(_) => panic!("not the completion: {other:?}"),
        }
    }

    /// A request for several sequences completes each under its own index,
    /// each with the answer scripted for it.
    #[tokio::test]
    async fn a_request_for_several_sequences_completes_each_under_its_index() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_522);
        script::enqueue(
            &service.name,
            vec![
                Answer::parse(&json!({"output_ids": [11]})).expect("an answer"),
                Answer::parse(&json!({"output_ids": [12, 13]})).expect("an answer"),
            ],
        )
        .expect("a registered worker");
        let mut req = request("tw-n", &[5], false);
        req.sampling_config = Some(trt::SamplingConfig {
            num_return_sequences: 2,
            ..Default::default()
        });
        let completions: Vec<(u32, Vec<u32>)> = read_frames(&service, req)
            .await
            .into_iter()
            .map(|frame| match frame {
                GenResp::Complete(complete) => (complete.sequence_index, complete.output_token_ids),
                other @ GenResp::Chunk(_) => {
                    panic!("a request that does not stream reads completions only: {other:?}")
                }
            })
            .collect();
        assert_eq!(completions, vec![(0, vec![11]), (1, vec![12, 13])]);
    }

    /// The info answers name the model and its bounds, one width of each
    /// parallel kind, and a load row for the worker's one rank; `Embed` is
    /// refused, as the engine refuses it.
    #[tokio::test]
    async fn the_info_loads_and_embed_answers_take_this_wires_shape() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_523);
        let model = service
            .get_model_info(Request::new(trt::GetModelInfoRequest {}))
            .await
            .expect("model info")
            .into_inner();
        assert_eq!(model.model_id, Config::default().model_id);
        assert!(model.max_seq_len > 0 && model.max_input_len == model.max_seq_len);
        let server = service
            .get_server_info(Request::new(trt::GetServerInfoRequest {}))
            .await
            .expect("server info")
            .into_inner();
        assert_eq!(
            (
                server.tensor_parallel_size,
                server.pipeline_parallel_size,
                server.world_size
            ),
            (1, 1, 1)
        );
        let loads = service
            .get_loads(Request::new(trt::GetLoadsRequest::default()))
            .await
            .expect("loads")
            .into_inner();
        assert_eq!(loads.dp_rank_count, 1);
        assert_eq!(loads.loads[0].dp_rank, 0);
        let refused = service
            .embed(Request::new(trt::EmbedRequest {
                request_id: "tw-embed".to_string(),
                tokenized: Some(trt::TokenizedInput {
                    input_token_ids: vec![3, 4, 5],
                    ..Default::default()
                }),
            }))
            .await
            .expect_err("no embedding on this wire");
        assert_eq!(refused.code(), Code::Unimplemented);
    }

    /// An event subscription is refused, as the engine relays no KV events
    /// on this wire; a `loads_only` one streams the load records alone.
    #[tokio::test]
    async fn a_loads_only_subscription_streams_the_load_records_alone() {
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_wire: SchedulerWire::Trtllm,
                ..Default::default()
            },
            65_524,
        );
        let subscribe = |loads_only| {
            service.subscribe_kv_events(Request::new(
                smg_grpc_client::common_proto::SubscribeKvEventsRequest {
                    loads_only,
                    ..Default::default()
                },
            ))
        };
        let refused = subscribe(false)
            .await
            .err()
            .expect("an event subscription is refused");
        assert_eq!(refused.code(), Code::Unimplemented);
        let mut records = subscribe(true).await.expect("subscribed").into_inner();
        let batch = tokio::time::timeout(Duration::from_secs(2), records.next())
            .await
            .expect("a record at the first tick")
            .expect("an item")
            .expect("a batch");
        assert!(batch.load.is_some_and(|load| load.load_only));
        assert!(batch.events.is_empty());
    }

    /// The served worker answers this wire's health check with the status
    /// the gateway reads as healthy and names its service on the standard
    /// health service; another wire's check is unimplemented there, which is
    /// how the gateway tells the runtime.
    #[tokio::test]
    async fn the_served_worker_answers_this_wires_health_check_alone() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local addr");
        #[expect(
            clippy::disallowed_methods,
            reason = "the server serves until the test process exits"
        )]
        let _server = tokio::spawn(super::super::serve_with_listener(
            Arc::new(Config {
                grpc_wire: SchedulerWire::Trtllm,
                ..Config::default()
            }),
            listener,
        ));
        let channel = Channel::from_shared(format!("http://{addr}"))
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        let answer = TrtllmServiceClient::new(channel.clone())
            .health_check(trt::HealthCheckRequest {})
            .await
            .expect("this wire's health check")
            .into_inner();
        assert_eq!(answer.status, "OK");
        let other =
            ts::token_speed_scheduler_client::TokenSpeedSchedulerClient::new(channel.clone())
                .health_check(ts::HealthCheckRequest {})
                .await
                .expect_err("another wire's health check");
        assert_eq!(other.code(), Code::Unimplemented);
        let mut health = HealthClient::new(channel);
        let served = health
            .check(HealthCheckRequest {
                service: super::super::service_name(SchedulerWire::Trtllm).to_string(),
            })
            .await
            .expect("the served service")
            .into_inner();
        assert_eq!(served.status(), ServingStatus::Serving);
        let unknown = health
            .check(HealthCheckRequest {
                service: super::super::service_name(SchedulerWire::Vllm).to_string(),
            })
            .await
            .expect_err("a service the worker does not serve");
        assert_eq!(unknown.code(), Code::NotFound);
    }
}
