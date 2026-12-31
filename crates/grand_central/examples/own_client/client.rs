//! A client of a made-up protocol: a caller opens a TCP connection, writes one word and a line end,
//! and reads one line back.

use std::{collections::HashMap, io, sync::Arc, time::Duration};

use async_trait::async_trait;
use smg_worker::{
    common_proto::KvEventBatch,
    connection::engine::{
        AdminAnswer, EngineConnectError, EngineConnection, EngineConnector, HealthAnswer,
        LoadRecordStream, ZmqLink,
    },
    worker::{ProfileOptions, RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse},
};
use tokio::{
    io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader},
    net::TcpStream,
    time::timeout,
};
use tonic::{Status, Streaming};

/// The connector of the made-up protocol, in place of the engine clients' own.
#[derive(Debug, Clone, Copy, Default)]
pub struct Lines;

#[async_trait]
impl EngineConnector for Lines {
    async fn connect_grpc(
        &self,
        base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        Ok(Arc::new(Line {
            address: address_of(base_url).to_owned(),
        }))
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("the made-up protocol runs over TCP alone".to_owned())
    }

    async fn dial_grpc(&self, base_url: &str, bound: Duration) -> Result<(), String> {
        match timeout(bound, TcpStream::connect(address_of(base_url))).await {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(error)) => Err(error.to_string()),
            Err(_) => Err("the dial timed out".to_owned()),
        }
    }
}

fn address_of(base_url: &str) -> &str {
    let address = base_url
        .split_once("://")
        .map_or(base_url, |(_, rest)| rest);
    address.trim_end_matches('/')
}

/// A connection to one worker of the made-up protocol.
#[derive(Debug)]
pub struct Line {
    address: String,
}

impl Line {
    async fn ask(&self, word: &str) -> Result<String, Status> {
        let call = async {
            let mut stream = BufReader::new(TcpStream::connect(&self.address).await?);
            let asked = format!("{word}\n");
            stream.get_mut().write_all(asked.as_bytes()).await?;
            let mut line = String::new();
            stream.read_line(&mut line).await?;
            Ok::<_, io::Error>(line)
        };
        let address = &self.address;
        match call.await {
            Ok(line) if line.ends_with('\n') => Ok(line.trim_end().to_owned()),
            Ok(_) => Err(Status::unavailable(format!(
                "{address} answered no line to `{word}`"
            ))),
            Err(error) => Err(Status::unavailable(format!("{address}: {error}"))),
        }
    }
}

/// A controller takes this as it takes it of an engine that offers no such call.
fn no_word_for(call: &str) -> Status {
    Status::unimplemented(format!("the made-up protocol has no word for {call}"))
}

#[async_trait]
impl EngineConnection for Line {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        let said = self.ask("health").await?;
        Ok(HealthAnswer {
            healthy: said == "ok",
            message: said,
        })
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        let said = self.ask("load").await?;
        let mut numbers = said.split(' ').map(str::parse::<i32>);
        let read = (numbers.next(), numbers.next(), numbers.next());
        let (Some(Ok(running)), Some(Ok(waiting)), None) = read else {
            return Err(Status::data_loss(format!("not a load line: {said}")));
        };
        let rank = SchedulerLoadSnapshot {
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            ..SchedulerLoadSnapshot::default()
        };
        Ok(WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![rank],
            ..WorkerLoadResponse::default()
        })
    }

    /// The model the worker serves, under the label a registration reads a worker's model from.
    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        let model = self.ask("model").await?;
        Ok(HashMap::from([("served_model_name".to_owned(), model)]))
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        Err(no_word_for("server info"))
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, Status> {
        Err(no_word_for("a cache flush"))
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        Err(no_word_for("a profile"))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        Err(no_word_for("a profile"))
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        Err(no_word_for("KV cache events"))
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        Err(no_word_for("load records"))
    }
}
