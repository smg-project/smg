use std::{
    collections::HashMap,
    convert::Infallible,
    sync::Arc,
    task::{Context, Poll},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt as _};
use parking_lot::Mutex;
use tokio::sync::Notify;
use tonic::{
    body::Body,
    codegen::{http, BoxFuture, Service},
    server::ServerStreamingService,
    Request, Response, Status, Streaming,
};
use tonic_prost::ProstCodec;

use super::{no_engine, no_health_check, BasicWorkerBuilder};
use crate::{
    common_proto::{KvEventBatch, SubscribeKvEventsRequest},
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    identity::basic::{ConnectionMode, Worker},
    worker::{ProfileOptions, RuntimeType, WorkerLoadResponse, WorkerType},
};

#[derive(Clone, Debug)]
pub enum Script {
    Hang,
    Refuse(Status),
    Stream(Vec<Result<KvEventBatch, Status>>),
    StreamOpen(Vec<Result<KvEventBatch, Status>>),
    Open,
    Split {
        events: Box<Script>,
        loads: Box<Script>,
    },
    Sequence(Vec<Script>),
}

#[derive(Clone, Debug)]
pub struct ScriptedEngine(Arc<Scripted>);

#[derive(Debug)]
struct Scripted {
    script: Script,
    calls: Mutex<Vec<(SubscribeKvEventsRequest, Instant)>>,
    called: Notify,
}

impl ScriptedEngine {
    pub fn new(script: Script) -> Self {
        Self(Arc::new(Scripted {
            script,
            calls: Mutex::default(),
            called: Notify::new(),
        }))
    }

    pub fn worker(&self, url: &str) -> Arc<dyn Worker> {
        Arc::new(self.builder(url).build())
    }

    pub fn rank_worker(&self, url: &str, rank: usize, size: usize) -> Arc<dyn Worker> {
        Arc::new(self.builder(url).dp_config(rank, size).build())
    }

    fn builder(&self, url: &str) -> BasicWorkerBuilder {
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .engine_connector(Arc::new(self.clone()))
    }

    pub fn calls(&self) -> Vec<(SubscribeKvEventsRequest, Instant)> {
        self.0.calls.lock().clone()
    }

    pub async fn wait_calls(&self, count: usize) -> Vec<SubscribeKvEventsRequest> {
        loop {
            let notified = self.0.called.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let calls = self.0.calls.lock();
                if calls.len() >= count {
                    return calls.iter().map(|(request, _)| *request).collect();
                }
            }
            notified.await;
        }
    }

    async fn subscribe(
        &self,
        request: SubscribeKvEventsRequest,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        let path = http::uri::PathAndQuery::from_static("/scripted.Engine/SubscribeKvEvents");
        let codec = ProstCodec::<SubscribeKvEventsRequest, KvEventBatch>::default();
        tonic::client::Grpc::new(Joined(Arc::clone(&self.0)))
            .server_streaming(Request::new(request), path, codec)
            .await
            .map(Response::into_inner)
    }
}

#[derive(Clone)]
struct Joined(Arc<Scripted>);

impl Service<http::Request<Body>> for Joined {
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<Body>) -> Self::Future {
        let answer = Answer(Arc::clone(&self.0));
        Box::pin(async move {
            let codec = ProstCodec::<KvEventBatch, SubscribeKvEventsRequest>::default();
            Ok(tonic::server::Grpc::new(codec)
                .server_streaming(answer, request)
                .await)
        })
    }
}

struct Answer(Arc<Scripted>);

impl ServerStreamingService<SubscribeKvEventsRequest> for Answer {
    type Response = KvEventBatch;
    type ResponseStream = BoxStream<'static, Result<KvEventBatch, Status>>;
    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;

    fn call(&mut self, request: Request<SubscribeKvEventsRequest>) -> Self::Future {
        let engine = Arc::clone(&self.0);
        Box::pin(async move {
            let request = request.into_inner();
            let loads_only = request.loads_only;
            let call_index = {
                let mut calls = engine.calls.lock();
                let index = calls.len();
                calls.push((request, Instant::now()));
                index
            };
            engine.called.notify_waiters();
            let mut active = &engine.script;
            let batches: Self::ResponseStream = loop {
                match active {
                    Script::Split { events, loads } => {
                        active = if loads_only { loads } else { events };
                    }
                    Script::Sequence(scripts) => {
                        let Some(next) = scripts.get(call_index).or_else(|| scripts.last()) else {
                            return Err(Status::internal("empty Script::Sequence"));
                        };
                        active = next;
                    }
                    Script::Hang => std::future::pending().await,
                    Script::Refuse(status) => return Err(status.clone()),
                    Script::Stream(items) => break Box::pin(stream::iter(items.clone())),
                    Script::StreamOpen(items) => {
                        break Box::pin(stream::iter(items.clone()).chain(stream::pending()));
                    }
                    Script::Open => break Box::pin(stream::pending()),
                }
            };
            Ok(Response::new(batches))
        })
    }
}

#[async_trait]
impl EngineConnection for ScriptedEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        no_engine()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        no_engine()
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, Status> {
        no_engine()
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        no_engine()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        no_engine()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        no_engine()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        no_engine()
    }

    async fn subscribe_kv_events(&self, start_seq: u64) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_at(start_seq, 0).await
    }

    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe(SubscribeKvEventsRequest {
            start_sequence_number: start_seq,
            publisher_incarnation,
            ..Default::default()
        })
        .await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        self.subscribe(SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .map(|stream| Box::pin(stream) as _)
    }
}

#[async_trait]
impl EngineConnector for ScriptedEngine {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
        Ok(Arc::new(self.clone()))
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}
