//! Vertex AI's gRPC chat method on the whole gateway, over a connection: each call beside the same
//! request over HTTP, on one engine.

use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::Duration,
};

use futures::{stream, StreamExt};
use http::uri::PathAndQuery;
use llm_tokenizer::{traits::Tokenizer, TokenizerRegistry};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use serde_json::{json, Value};
use smg::{
    config::{RouterConfig, RoutingMode},
    routers::{grpc::backend_client::BasicWorkerBuilder, RouterFactory},
    server::{
        http_client,
        vertex_grpc::{ChatCompletionsRequest, HttpBody},
    },
};
use smg_grpc_client::tokenspeed_scheduler::tokenspeed_proto as ts;
use smg_test_harness::engine_answers::{TokenSpeedAnswers, TokenSpeedGenerateStream};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};
use tokio::{net::TcpListener, sync::Notify, task::JoinHandle, time::timeout};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{
    client::Grpc,
    transport::{Channel, Server},
    Code, Request, Response, Status, Streaming,
};
use tonic_prost::ProstCodec;
use tonic_types::StatusExt;
use ts::generate_response::Response as GenResp;

use crate::{
    common::{self, test_app::create_test_app_with_context},
    scripted_tokenizer::ScriptedTokenizer,
    scripted_worker::ScriptedWorker,
};

const METHOD: &str = "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions";
const KEY: &str = "Bearer the-key";
const BOUND: Duration = Duration::from_secs(10);

struct Gateway {
    address: SocketAddr,
    tasks: Vec<JoinHandle<()>>,
    prompts: Arc<Mutex<Vec<String>>>,
}

impl Drop for Gateway {
    fn drop(&mut self) {
        self.tasks.iter().for_each(JoinHandle::abort);
    }
}

#[expect(clippy::unwrap_used, clippy::expect_used, reason = "test helper")]
impl Gateway {
    /// The gateway in front of `engine`, which serves `model` at the listener it is given.
    #[expect(
        clippy::disallowed_methods,
        reason = "the servers are aborted when the gateway is dropped"
    )]
    async fn start<E>(model: &str, engine: impl FnOnce(TcpListener) -> E) -> Self
    where
        E: std::future::Future<Output = ()> + Send + 'static,
    {
        let engine_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let engine_address = engine_listener.local_addr().unwrap();
        let mut config = RouterConfig::builder()
            .mode(RoutingMode::Regular {
                worker_urls: vec![],
            })
            .grpc_connection()
            .random_policy()
            .api_key(KEY.trim_start_matches("Bearer "))
            .build_unchecked();
        config.health_check.disable_health_check = true;
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let chunks = ["Hello", " there"].map(str::to_owned).to_vec();
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(
            ScriptedTokenizer::from_chunks(chunks).recording_prompts(Arc::clone(&prompts)),
        );
        let tokenizers = Arc::new(TokenizerRegistry::new());
        tokenizers
            .load(model, model, "test", || async move { Ok(tokenizer) })
            .await
            .unwrap();
        let context = common::create_test_context_with_tokenizer_registry(config, tokenizers).await;
        let worker = BasicWorkerBuilder::new(format!("grpc://{engine_address}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        context.worker_registry.register(Arc::new(worker)).unwrap();
        let router = RouterFactory::create_router(&context).await.unwrap();
        let app = create_test_app_with_context(Arc::from(router), context);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = async move { axum::serve(listener, app).await.unwrap() };
        let tasks = vec![tokio::spawn(engine(engine_listener)), tokio::spawn(serving)];
        Self {
            address,
            tasks,
            prompts,
        }
    }

    async fn over_http(&self, body: &Value) -> (u16, String) {
        let response = http_client()
            .post(format!("http://{}/v1/chat/completions", self.address))
            .header("authorization", KEY)
            .json(body)
            .send()
            .await
            .unwrap();
        (response.status().as_u16(), response.text().await.unwrap())
    }

    async fn call(&self, body: &Value, key: &str) -> Result<Streaming<HttpBody>, Status> {
        let address = format!("http://{}", self.address);
        let channel = Channel::from_shared(address).unwrap().connect().await;
        let mut client = Grpc::new(channel.unwrap());
        client.ready().await.unwrap();
        let mut call = Request::new(ChatCompletionsRequest {
            endpoint: "projects/p/locations/l/endpoints/e".to_owned(),
            http_body: Some(HttpBody {
                content_type: "application/json".into(),
                data: body.to_string().into(),
            }),
        });
        call.metadata_mut()
            .insert("authorization", key.parse().unwrap());
        let path = PathAndQuery::from_static(METHOD);
        let codec = ProstCodec::<_, HttpBody>::default();
        let answer = client.server_streaming(call, path, codec).await?;
        Ok(answer.into_inner())
    }

    async fn over_grpc(&self, body: &Value) -> Result<String, Status> {
        let mut messages = self.call(body, KEY).await?;
        let mut answer = String::new();
        while let Some(message) = messages.message().await? {
            answer.push_str(std::str::from_utf8(&message.data).unwrap());
        }
        Ok(answer)
    }

    fn prompts(&self) -> Vec<String> {
        std::mem::take(&mut self.prompts.lock().expect("the prompts"))
    }
}

/// The JSON of an answer or of its events, without what differs from one request to the next.
#[expect(clippy::expect_used, reason = "test helper")]
fn read(answer: &str) -> Vec<Value> {
    let events = answer
        .lines()
        .filter_map(|line| line.strip_prefix("data: "));
    let mut data: Vec<&str> = events.filter(|data| *data != "[DONE]").collect();
    if data.is_empty() {
        data.push(answer);
    }
    let read = data.into_iter().map(|data| {
        let mut value: Value = serde_json::from_str(data).expect("JSON");
        let fields = value.as_object_mut().expect("an object");
        fields.remove("id");
        fields.remove("created");
        value
    });
    read.collect()
}

#[tokio::test]
async fn a_call_gets_what_the_same_request_gets_over_http() {
    let user = json!({"role": "user", "content": "hi"});
    let tool = json!({"type": "function", "function": {
        "name": "look", "parameters": {"type": "object", "properties": {}},
    }});
    let declares = json!({"role": "system", "content": "", "tools": [tool]});
    let root = json!({"role": "root", "content": "be brief"});
    for (model, fields, status) in [
        ("meta-llama/Llama-3.1-8B", json!({}), 200),
        ("meta-llama/Llama-3.1-8B", json!({"stream": true}), 200),
        ("meta-llama/Llama-3.1-8B", json!({"n": 0}), 400),
        ("moonshotai/Kimi-K3", json!({"stream": true}), 200),
        ("moonshotai/Kimi-K3", json!({"temperature": 0.3}), 400),
        (
            "moonshotai/Kimi-K3",
            json!({"messages": [declares, user]}),
            200,
        ),
        (
            "MiniMaxAI/MiniMax-M2",
            json!({"messages": [root, user]}),
            200,
        ),
        ("zai-org/GLM-5.3", json!({"reasoning_effort": "none"}), 400),
        (
            "deepseek-ai/DeepSeek-V4-Pro",
            json!({"reasoning_effort": "ultra"}),
            200,
        ),
    ] {
        let engine = ScriptedWorker {
            output_tokens: 2,
            finish_reasons: vec!["stop"],
            generation: Default::default(),
            requests: Default::default(),
        };
        let gateway = Gateway::start(model, |listener| engine.serve(listener)).await;
        let mut body = json!({"model": model, "messages": [user], "max_tokens": 8});
        for (name, value) in fields.as_object().unwrap() {
            body[name] = value.clone();
        }
        let over_http = gateway.over_http(&body).await;
        let prompts = gateway.prompts();
        assert_eq!(over_http.0, status, "{model} {fields}: {}", over_http.1);

        let mut unnamed = body.clone();
        unnamed["model"] = json!("");
        for body in [body, unnamed] {
            match gateway.over_grpc(&body).await {
                Ok(answer) => {
                    assert_eq!(status, 200, "{model} {fields}");
                    assert_eq!(read(&answer), read(&over_http.1), "{model} {fields}");
                }
                Err(refused) => {
                    let error = &read(&over_http.1)[0]["error"];
                    assert_eq!(refused.code(), Code::InvalidArgument, "{refused}");
                    assert_eq!(refused.message(), error["message"], "{model} {fields}");
                    let details = refused.get_error_details();
                    let info = details.error_info().unwrap();
                    for field in ["code", "type", "param"] {
                        let told = info.metadata.get(field).map(String::as_str);
                        assert_eq!(told, error[field].as_str(), "{model} {fields}");
                    }
                }
            }
            assert_eq!(gateway.prompts(), prompts, "{model} {fields}");
        }
    }
}

#[tokio::test]
async fn a_call_without_the_gateways_key_is_unauthenticated() {
    let gateway = Gateway::start("m", |_| std::future::pending()).await;
    let body = json!({"model": "m", "messages": []});
    let refused = gateway.call(&body, "Bearer another").await;
    let refused = refused.expect_err("the wrong key is refused");
    assert_eq!(refused.code(), Code::Unauthenticated, "{refused}");
}

/// An engine that says one token and holds the rest of its answer. It tells when it is asked to
/// abort.
struct Holds(Arc<Notify>);

#[tonic::async_trait]
impl TokenSpeedAnswers for Holds {
    async fn generate(
        &self,
        request: Request<ts::GenerateRequest>,
    ) -> Result<Response<TokenSpeedGenerateStream>, Status> {
        let first = ts::GenerateResponse {
            request_id: request.into_inner().request_id,
            response: Some(GenResp::Chunk(ts::GenerateStreamChunk {
                token_ids: vec![100],
                prompt_tokens: 1,
                completion_tokens: 1,
                ..Default::default()
            })),
        };
        let answer = stream::iter([Ok(first)]).chain(stream::pending());
        Ok(Response::new(Box::pin(answer)))
    }

    async fn abort(
        &self,
        _: Request<ts::AbortRequest>,
    ) -> Result<Response<ts::AbortResponse>, Status> {
        self.0.notify_one();
        Ok(Response::new(ts::AbortResponse::default()))
    }
}

#[tokio::test]
async fn a_dropped_call_ends_the_engines_work() {
    let aborted = Arc::new(Notify::new());
    let engine = Holds(Arc::clone(&aborted)).into_server();
    let gateway = Gateway::start("m", |listener| async move {
        let served = Server::builder().add_service(engine);
        let served = served.serve_with_incoming(TcpListenerStream::new(listener));
        served.await.expect("the engine serves");
    })
    .await;
    let user = json!({"role": "user", "content": "hi"});
    let body = json!({"model": "m", "messages": [user], "stream": true});
    let mut messages = gateway.call(&body, KEY).await.expect("a stream");
    let first = messages.message().await.expect("no failure yet");
    assert!(first.is_some());
    drop(messages);
    timeout(BOUND, aborted.notified())
        .await
        .expect("the engine is asked to abort once the call is dropped");
}
