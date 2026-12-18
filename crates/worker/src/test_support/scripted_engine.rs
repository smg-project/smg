//! An engine whose two pushed streams follow a script, for the cases of the
//! KV event collector: tonic's client half and server half joined in
//! process, so a case reads tonic's own stream with no socket and no
//! generated service.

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

/// What a [`ScriptedEngine`] does with a subscribe call.
#[derive(Clone, Debug)]
pub enum Script {
    /// Accepts the call and never answers it, as an engine still starting
    /// behind an open port does.
    Hang,
    /// Refuses the call with this status.
    Refuse(Status),
    /// Answers at once with a stream that yields the items, then ends.
    Stream(Vec<Result<KvEventBatch, Status>>),
    /// Answers at once with a stream that yields the items, then stays open.
    StreamOpen(Vec<Result<KvEventBatch, Status>>),
    /// Answers at once with a stream that yields nothing and never ends.
    Open,
    /// Answers events (`loads_only == false`) and loads-only (`loads_only == true`)
    /// subscribe calls with separate scripts.
    Split {
        events: Box<Script>,
        loads: Box<Script>,
    },
    /// Answers successive subscribe calls by zero-based call index, repeating
    /// the last entry once exhausted.
    Sequence(Vec<Script>),
}

/// An engine connection whose two pushed streams follow a [`Script`]: each
/// subscribe call is noted with its request and its arrival, then answered
/// as the script says, with tonic's own stream. Every other call is refused
/// as unavailable. It is the connector of the workers built over it and
/// their one connection.
#[derive(Clone, Debug)]
pub struct ScriptedEngine(Arc<Scripted>);

#[derive(Debug)]
struct Scripted {
    script: Script,
    calls: Mutex<Vec<(SubscribeKvEventsRequest, Instant)>>,
    called: Notify,
}

impl ScriptedEngine {
    /// An engine that answers every subscribe call as `script` says.
    pub fn new(script: Script) -> Self {
        Self(Arc::new(Scripted {
            script,
            calls: Mutex::default(),
            called: Notify::new(),
        }))
    }

    /// A gRPC worker at `url` connected to this engine, with no health
    /// checker behind it.
    pub fn worker(&self, url: &str) -> Arc<dyn Worker> {
        Arc::new(self.builder(url).build())
    }

    /// A rank worker connected to this engine: rank `rank` of the `size`
    /// ranks of the data-parallel engine at `url`.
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

    /// The subscribe calls the engine got so far: each request with its
    /// arrival.
    pub fn calls(&self) -> Vec<(SubscribeKvEventsRequest, Instant)> {
        self.0.calls.lock().clone()
    }

    /// Wait until the engine has received at least `count` subscribe calls,
    /// then return all requests received so far.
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

    /// One subscribe call through tonic's client half.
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

/// The two halves joined: what the client half sends is handed to tonic's
/// server half as it stands, and its answer handed back.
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

/// The engine's answer to one subscribe call: the call noted, then the
/// script.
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
        self.subscribe(SubscribeKvEventsRequest {
            start_sequence_number: start_seq,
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
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}
