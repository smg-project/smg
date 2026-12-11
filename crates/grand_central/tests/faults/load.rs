//! A load on the gateways, and what its client saw.

use std::{
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    task::JoinSet,
};

use crate::{bed::PACE, replicas::ROOM};

pub(crate) const MODEL: &str = "mock-model";

/// A request unanswered this long has failed: one may wait out a takeover.
const REQUEST_WAIT: Duration = Duration::from_secs(60);

/// One request, as its client saw it.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The answer's status, or why there was none.
    status: Result<u16, String>,
    /// The worker the gateway named in its answer.
    worker: Option<String>,
}

/// One chat request every `1 / rate` seconds, sent to the gateways in
/// turn, each with no wait for the ones before. The rate may change while
/// the load runs.
pub struct Load {
    outcomes: Arc<Mutex<Vec<Outcome>>>,
    rate: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    driver: JoinSet<()>,
}

impl Load {
    pub fn start(gateways: Vec<SocketAddr>, rate: u32) -> Self {
        let outcomes = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let rate = Arc::new(AtomicU32::new(rate));
        let mut driver = JoinSet::new();
        let (kept, stopped, paced) = (Arc::clone(&outcomes), Arc::clone(&stop), Arc::clone(&rate));
        driver.spawn(async move {
            let mut sends = JoinSet::new();
            let mut next = tokio::time::Instant::now();
            for gateway in gateways.iter().cycle() {
                next += Duration::from_secs(1) / paced.load(Ordering::Relaxed);
                tokio::time::sleep_until(next).await;
                if stopped.load(Ordering::Relaxed) {
                    break;
                }
                let (gateway, kept) = (*gateway, Arc::clone(&kept));
                sends.spawn(async move {
                    let answer = tokio::time::timeout(REQUEST_WAIT, chat(gateway))
                        .await
                        .unwrap_or_else(|_| Err(format!("no answer in {REQUEST_WAIT:?}")));
                    let (status, worker) = match answer {
                        Ok((status, worker)) => (Ok(status), worker),
                        Err(error) => (Err(error), None),
                    };
                    kept.lock().push(Outcome { status, worker });
                });
                while sends.try_join_next().is_some() {}
            }
            while sends.join_next().await.is_some() {}
        });
        Self {
            outcomes,
            rate,
            stop,
            driver,
        }
    }

    pub fn set_rate(&self, rate: u32) {
        self.rate.store(rate, Ordering::Relaxed);
    }

    fn answered(&self) -> usize {
        self.outcomes.lock().len()
    }

    /// Waits until `count` more requests than now have been answered.
    pub async fn until_answered(&self, count: usize) -> Result<(), String> {
        let target = self.answered() + count;
        let started = Instant::now();
        while self.answered() < target {
            if started.elapsed() > ROOM {
                return Err(format!(
                    "{} of {target} requests answered in {ROOM:?}",
                    self.answered()
                ));
            }
            tokio::time::sleep(PACE).await;
        }
        Ok(())
    }

    /// Sends no more, waits for the requests in flight, and returns every
    /// request's outcome.
    pub async fn stop(mut self) -> Outcomes {
        self.stop.store(true, Ordering::Relaxed);
        while self.driver.join_next().await.is_some() {}
        Outcomes(std::mem::take(&mut *self.outcomes.lock()))
    }
}

/// Every request of a load.
pub struct Outcomes(Vec<Outcome>);

impl Outcomes {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The requests that got no answer, or one other than 200.
    pub fn failed(&self) -> Vec<&Outcome> {
        self.0
            .iter()
            .filter(|outcome| outcome.status != Ok(200))
            .collect()
    }

    /// The answers of 200 that name no worker of `fleet`.
    pub fn unnamed(&self, fleet: &[&str]) -> Vec<&Outcome> {
        self.0
            .iter()
            .filter(|outcome| outcome.status == Ok(200))
            .filter(|outcome| !fleet.contains(&outcome.worker.as_deref().unwrap_or_default()))
            .collect()
    }
}

/// One chat request to `gateway` over a connection of its own: the
/// answer's status and the worker its debug header names.
async fn chat(gateway: SocketAddr) -> Result<(u16, Option<String>), String> {
    let body = format!(
        r#"{{"model":"{MODEL}","max_tokens":4,"messages":[{{"role":"user","content":"hello"}}]}}"#
    );
    let mut stream = TcpStream::connect(gateway)
        .await
        .map_err(|error| format!("connect {gateway}: {error}"))?;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {gateway}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(request.as_bytes())
        .await
        .map_err(|error| error.to_string())?;
    let mut response = Vec::new();
    stream
        .read_to_end(&mut response)
        .await
        .map_err(|error| error.to_string())?;
    let text = String::from_utf8_lossy(&response);
    let head = text.split("\r\n\r\n").next().unwrap_or_default();
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| format!("no status line in {head:?}"))?;
    let worker = head.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("x-smg-routed-worker-id")
            .then(|| value.trim().trim_end_matches('/').to_owned())
    });
    Ok((status, worker))
}
