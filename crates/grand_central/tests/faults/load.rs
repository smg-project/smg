//! A load on the gateways, and what its client saw.

use std::{
    collections::HashMap,
    future::{ready, Future},
    net::SocketAddr,
    ops::RangeInclusive,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc,
    },
    time::Duration,
};

use openai_protocol::chat::ChatCompletionResponse;
use parking_lot::Mutex;
use tokio::{
    io::{AsyncReadExt, AsyncWrite, AsyncWriteExt},
    net::TcpStream,
    task::{JoinError, JoinSet},
    time::{self, Instant},
};

use crate::{bed::PACE, by_deadline, net::loopback, replicas::ROOM};

pub(crate) const MODEL: &str = "mock-model";
pub(crate) const REPLY: &str = "mock";

/// A request unanswered this long has failed: one may wait out a takeover.
pub(crate) const REQUEST_WAIT: Duration = Duration::from_secs(60);

pub type WriteTimes = RangeInclusive<std::time::Instant>;

pub fn gateway_index(id: usize) -> usize {
    id % 2
}

/// One request, as its client saw it.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The answer's status, or why there was none.
    status: Result<u16, String>,
    route: Option<(usize, SocketAddr, String, WriteTimes)>,
}

fn record_join_failure(outcomes: &Mutex<Vec<Outcome>>, result: Result<(), JoinError>) {
    if let Err(error) = result {
        outcomes.lock().push(Outcome {
            status: Err(format!("request task failed: {error}")),
            route: None,
        });
    }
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
    pub fn start(gateways: [SocketAddr; 2], rate: u32) -> Self {
        Self::drive(gateways, rate, |gateway, id| chat(gateway, Some(id)))
    }

    pub fn through(proxy: SocketAddr, rate: u32) -> Self {
        Self::drive([proxy; 2], rate, |gateway, _| chat(gateway, None))
    }

    fn drive<F>(
        gateways: [SocketAddr; 2],
        rate: u32,
        send: impl Fn(SocketAddr, usize) -> F + Send + 'static,
    ) -> Self
    where
        F: Future<Output = Result<(u16, Option<String>, WriteTimes), String>> + Send + 'static,
    {
        let outcomes = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let rate = Arc::new(AtomicU32::new(rate));
        let mut driver = JoinSet::new();
        let (kept, stopped, paced) = (Arc::clone(&outcomes), Arc::clone(&stop), Arc::clone(&rate));
        driver.spawn(async move {
            let mut sends = JoinSet::new();
            let mut next = Instant::now();
            for id in 0.. {
                let period = Duration::from_secs(1) / paced.load(Ordering::Relaxed);
                next += period;
                time::sleep_until(next).await;
                if stopped.load(Ordering::Relaxed) {
                    break;
                }
                let gateway = gateways[gateway_index(id)];
                let now = Instant::now();
                if now >= next + period {
                    next = now;
                }
                let deadline = now + REQUEST_WAIT;
                let request = send(gateway, id);
                let replies = Arc::clone(&kept);
                sends.spawn(async move {
                    let answer = by_deadline(deadline, request).await.unwrap_or_else(|| {
                        Err(format!(
                            "request {id} at {gateway} had no answer in {REQUEST_WAIT:?}"
                        ))
                    });
                    let (status, route) = match answer {
                        Ok((200, None, _)) => (
                            Err(format!("{gateway} named no worker for request {id}")),
                            None,
                        ),
                        Ok((status, worker, write)) => (
                            Ok(status),
                            worker.map(|worker| (id, gateway, worker, write)),
                        ),
                        Err(error) => (Err(error), None),
                    };
                    // A phase can start before the driver dispatches again.
                    replies.lock().push(Outcome { status, route });
                });
                while let Some(sent) = sends.try_join_next() {
                    record_join_failure(&kept, sent);
                }
            }
            while let Some(sent) = sends.join_next().await {
                record_join_failure(&kept, sent);
            }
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
            time::sleep(PACE).await;
        }
        Ok(())
    }

    pub async fn stop_after(self, count: usize) -> Result<Outcomes, String> {
        self.until_answered(count).await?;
        Ok(self.stop().await)
    }

    /// Stop sending and return every outcome once all outstanding requests finish.
    pub async fn stop(mut self) -> Outcomes {
        self.stop.store(true, Ordering::Relaxed);
        while let Some(result) = self.driver.join_next().await {
            result.expect("the load driver completed");
        }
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

    pub fn unnamed(&self, fleet: &[&str]) -> Vec<&Outcome> {
        self.0
            .iter()
            .filter(|outcome| outcome.status == Ok(200))
            .filter(|outcome| {
                outcome
                    .route
                    .as_ref()
                    .is_none_or(|(_, _, worker, _)| !fleet.contains(&worker.as_str()))
            })
            .collect()
    }

    pub fn routes(&self) -> HashMap<usize, (SocketAddr, &str, WriteTimes)> {
        self.0
            .iter()
            .map(|outcome| {
                let (id, gateway, worker, write) = outcome.route.as_ref().expect("a named worker");
                (*id, (*gateway, worker.as_str(), write.clone()))
            })
            .collect()
    }
}

/// The requests `admission` holds on the controller's metrics `page`, and an error for
/// none: the driver skips sends it misses, so only a held request shows overload.
pub fn held_over_room(page: &str, admission: &str) -> Result<u32, String> {
    let gauge = format!("smg_policy_admission_held{{admission=\"{admission}\"}} ");
    let held = page
        .lines()
        .find_map(|line| line.strip_prefix(gauge.as_str()))
        .ok_or_else(|| format!("the leader reported no held gauge for {admission}"))?;
    match held.parse::<u32>() {
        Ok(0) => Err(format!("the leader held no request for {admission}")),
        Ok(count) => Ok(count),
        Err(_) => Err(format!("invalid held count for {admission}: {held:?}")),
    }
}

/// A connection can predate the leader's death even when the request does not.
async fn write_request(
    writer: &mut (impl AsyncWrite + Unpin),
    request: &[u8],
) -> Result<WriteTimes, String> {
    let started = Instant::now().into_std();
    writer
        .write_all(request)
        .await
        .map_err(|error| error.to_string())?;
    Ok(started..=Instant::now().into_std())
}

async fn chat(
    gateway: SocketAddr,
    request_id: Option<usize>,
) -> Result<(u16, Option<String>, WriteTimes), String> {
    let body = format!(
        r#"{{"model":"{MODEL}","max_tokens":4,"messages":[{{"role":"user","content":"hello"}}]}}"#
    );
    let mut stream = TcpStream::connect(gateway)
        .await
        .map_err(|error| format!("connect {gateway}: {error}"))?;
    let request_header =
        request_id.map_or_else(String::new, |id| format!("X-Request-Id: {id}\r\n"));
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {gateway}\r\n{request_header}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let write = write_request(&mut stream, request.as_bytes()).await?;
    let mut response = Vec::new();
    stream
        .read_to_end(&mut response)
        .await
        .map_err(|error| error.to_string())?;
    let (status, worker) = answer_of(&response, request_id)?;
    Ok((status, worker, write))
}

/// A 200 needs the whole framed assistant reply and must match a supplied request ID.
fn answer_of(response: &[u8], request_id: Option<usize>) -> Result<(u16, Option<String>), String> {
    let split = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or("an answer with no end to its head")?;
    let head = String::from_utf8_lossy(&response[..split]);
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| format!("no status line in {head:?}"))?;
    let worker =
        header(&head, "x-smg-routed-worker-id").map(|value| value.trim_end_matches('/').to_owned());
    if status == 200 {
        let body = framed_body(&head, &response[split + 4..])?;
        let chat: ChatCompletionResponse = serde_json::from_slice(&body)
            .map_err(|error| format!("a 200 with no chat completion: {error}"))?;
        if let Some(id) = request_id.filter(|id| chat.id != format!("chatcmpl-{id}")) {
            return Err(format!("request {id} got completion {}", chat.id));
        }
        let answered = chat.object == "chat.completion"
            && !chat.choices.is_empty()
            && chat.choices.iter().all(|choice| {
                choice.finish_reason.as_deref() == Some("stop")
                    && choice.message.role == "assistant"
                    && choice.message.content.as_deref() == Some(REPLY)
            });
        if !answered {
            return Err(format!("a 200 with no complete assistant reply: {chat:?}"));
        }
    }
    Ok((status, worker))
}

fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

/// The body as `Content-Length` or chunks frame it: an error where it ends
/// short. With neither, the connection's close ends it.
fn framed_body(head: &str, rest: &[u8]) -> Result<Vec<u8>, String> {
    if let Some(length) = header(head, "content-length") {
        let length: usize = length
            .parse()
            .map_err(|_| format!("a content length of {length:?}"))?;
        return match rest.get(..length) {
            Some(body) => Ok(body.to_vec()),
            None => Err(format!("{} of {length} body bytes", rest.len())),
        };
    }
    if !header(head, "transfer-encoding").is_some_and(|coding| coding.contains("chunked")) {
        return Ok(rest.to_vec());
    }
    let mut body = Vec::new();
    let mut at = 0;
    loop {
        let line = line_at(rest, at).ok_or("a chunked body cut before its end")?;
        at += line.len() + 2;
        let line = String::from_utf8_lossy(line);
        let size = line.split(';').next().unwrap_or_default().trim();
        let size =
            usize::from_str_radix(size, 16).map_err(|_| format!("a chunk size of {size:?}"))?;
        if size == 0 {
            // The trailers, if any, end at an empty line.
            loop {
                let trailer = line_at(rest, at).ok_or("a chunked body cut before its end")?;
                if trailer.is_empty() {
                    return Ok(body);
                }
                at += trailer.len() + 2;
            }
        }
        let chunk = rest
            .get(at..)
            .and_then(|remaining| remaining.get(..size))
            .ok_or("a chunked body cut inside a chunk")?;
        body.extend_from_slice(chunk);
        at += chunk.len();
        if rest.get(at..at + 2) != Some(&b"\r\n"[..]) {
            return Err("a chunk with no line end after its data".to_owned());
        }
        at += 2;
    }
}

/// The bytes from `at` up to the next line end, or none where no line ends.
fn line_at(rest: &[u8], at: usize) -> Option<&[u8]> {
    let from = rest.get(at..)?;
    let end = from.windows(2).position(|window| window == b"\r\n")?;
    from.get(..end)
}

#[test]
fn only_a_whole_chat_answer_for_the_request_is_a_success() {
    const HEAD: &str = "HTTP/1.1 200 OK\r\nx-smg-routed-worker-id: http://127.0.0.1:9/\r\n";
    const CHAT: &str = r#"{"id":"chatcmpl-7","object":"chat.completion","created":0,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"mock"},"finish_reason":"stop"}]}"#;
    const TEXT: &str = r#"{"id":"chatcmpl-7","object":"text_completion","created":0,"model":"m","choices":[{"index":0,"text":"hi","finish_reason":"stop"}]}"#;
    let chunked = format!("{:x}\r\n{CHAT}\r\n0\r\n\r\n", CHAT.len());
    let another_id = CHAT.replace("chatcmpl-7", "chatcmpl-8");
    let another_reply = format!(
        "{HEAD}content-length: {}\r\n\r\n{another_id}",
        another_id.len()
    );
    assert_eq!(
        answer_of(another_reply.as_bytes(), None),
        Ok((200, Some("http://127.0.0.1:9".to_owned())))
    );
    let rows = [
        (
            format!("{HEAD}content-length: {}\r\n\r\n{CHAT}", CHAT.len()),
            Some(200),
        ),
        (another_reply, None),
        (
            format!(
                "{HEAD}content-length: {}\r\n\r\n{}",
                CHAT.len(),
                &CHAT[..20]
            ),
            None,
        ),
        (
            format!("{HEAD}transfer-encoding: chunked\r\n\r\n{chunked}"),
            Some(200),
        ),
        (
            format!(
                "{HEAD}transfer-encoding: chunked\r\n\r\n{:x}\r\n",
                usize::MAX
            ),
            None,
        ),
        (
            format!("{HEAD}transfer-encoding: chunked\r\n\r\n4\r\nabc"),
            None,
        ),
        (
            format!(
                "{HEAD}transfer-encoding: chunked\r\n\r\n{}",
                &chunked[..chunked.len() - 5]
            ),
            None,
        ),
        (
            format!("{HEAD}content-length: {}\r\n\r\n{TEXT}", TEXT.len()),
            None,
        ),
        (
            format!(
                "{HEAD}transfer-encoding: chunked\r\n\r\n{}",
                &chunked[..chunked.len() - 2]
            ),
            None,
        ),
        (format!("{HEAD}content-length: 2\r\n\r\n{{}}"), None),
        (format!("{HEAD}\r\n{}", &CHAT[..20]), None),
        (
            "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 40\r\n\r\nbusy".to_owned(),
            Some(503),
        ),
    ];
    assert_eq!(
        answer_of(rows[0].0.as_bytes(), Some(7)).map(|(_, worker)| worker),
        Ok(Some("http://127.0.0.1:9".to_owned()))
    );
    for (field, replacement) in [
        ("stop", r#""error""#),
        ("stop", r#""abort""#),
        ("stop", r#""failed""#),
        ("stop", "null"),
        ("assistant", r#""user""#),
        ("mock", r#""""#),
        ("mock", r#""different""#),
        ("mock", "null"),
    ] {
        let body = CHAT.replace(&format!(r#""{field}""#), replacement);
        let response = format!("{HEAD}content-length: {}\r\n\r\n{body}", body.len());
        assert!(answer_of(response.as_bytes(), Some(7)).is_err(), "{body}");
    }
    for (response, expected) in rows {
        let counted = answer_of(response.as_bytes(), Some(7))
            .ok()
            .map(|(status, _)| status);
        assert_eq!(counted, expected, "{response:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_worker_receives_the_chat_id_and_returns_a_complete_reply() {
    use std::time::UNIX_EPOCH;

    use crate::bed::{Decisions, Fleet, Recovery};

    let dir = tempfile::tempdir().expect("worker logs");
    let fleet = Fleet::start(1, Duration::from_millis(400), dir.path())
        .await
        .expect("an HTTP worker");
    let url = fleet.urls()[0].to_owned();
    let addr = url
        .strip_prefix("http://")
        .expect("an HTTP URL")
        .parse()
        .expect("the worker address");
    let started = Instant::now().into_std();
    let (status, worker, write) = chat(addr, Some(42)).await.expect("a complete reply");
    assert_eq!((status, worker), (200, None));
    let ended = Instant::now().into_std();
    assert!((started..ended).contains(write.start()));
    assert!((*write.start()..ended).contains(write.end()));
    let routes = HashMap::from([(42, (addr, url.as_str(), write))]);
    let empty = Decisions::default();
    let mut recovery = [Recovery::new(ended, empty, empty); 2];
    let usage = fleet
        .usage(routes, ended, UNIX_EPOCH, ended..ended, &mut recovery)
        .expect("the worker received request 42");
    assert_eq!(usage.peaks(started..ended, 1), Ok((1, 1)));
}

#[tokio::test(start_paused = true)]
async fn a_stalled_write_keeps_both_ends_of_the_wait() {
    let (mut writer, mut reader) = tokio::io::duplex(1);
    let started = Instant::now().into_std();
    let read = async {
        time::advance(PACE).await;
        let mut bytes = [0; 2];
        reader.read_exact(&mut bytes).await.expect("both bytes");
        assert_eq!(&bytes, b"ab");
    };
    let (write, ()) = tokio::join!(biased; write_request(&mut writer, b"ab"), read);
    assert_eq!(write.expect("both bytes"), started..=started + PACE);
}

#[tokio::test(start_paused = true)]
async fn the_driver_skips_sends_missed_during_a_stall() {
    use tokio::sync::mpsc;

    let period = Duration::from_millis(100);
    for periods in [2, 4, 10] {
        let (sent, mut times) = mpsc::unbounded_channel();
        let load = Load::drive([loopback(); 2], 10, move |_, _| {
            let now = Instant::now();
            sent.send(now).expect("a dispatch");
            let at = now.into_std();
            ready(Ok((200, Some("worker".to_owned()), at..=at)))
        });
        let first = times.recv().await.expect("the first send");
        time::advance(period * periods).await;
        let resumed = times.recv().await.expect("the driver resumed");
        let next = times.recv().await.expect("a paced send");
        assert!(resumed >= first + period * periods);
        assert!(
            next >= resumed + period,
            "replayed a send after {periods} periods"
        );
        load.stop().await;
    }
}

#[test]
fn only_a_request_the_admission_holds_shows_a_load_beyond_the_room() {
    use std::fmt::Write as _;

    for (gauge, expected) in [
        (Some("1"), Some(1)),
        (Some("42"), Some(42)),
        (Some("0"), None),
        (Some("-1"), None),
        (Some("unknown"), None),
        (None, None),
    ] {
        let mut page = String::from(
            "smg_policy_admission_held{admission=\"other\"} 4\n\
             smg_policy_admission_requests_total{admission=\"gate\",band=\"0\",result=\"held\"} 80\n",
        );
        if let Some(gauge) = gauge {
            writeln!(
                page,
                "smg_policy_admission_held{{admission=\"gate\"}} {gauge}"
            )
            .expect("write the gauge");
        }
        assert_eq!(held_over_room(&page, "gate").ok(), expected, "{page}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_ready_200_only_counts_through_the_request_deadline() {
    use tokio::sync::Notify;

    for (elapsed, failed) in [
        (REQUEST_WAIT - PACE, 0),
        (REQUEST_WAIT, 0),
        (REQUEST_WAIT + PACE, 1),
    ] {
        let started = Arc::new(Notify::new());
        let notice = Arc::clone(&started);
        let load = Load::drive([loopback(); 2], 1, move |_, _| {
            let notice = Arc::clone(&notice);
            async move {
                let at = Instant::now().into_std();
                notice.notify_one();
                time::sleep(PACE).await;
                Ok((200, Some("worker".to_owned()), at..=at))
            }
        });
        started.notified().await;
        // Resume the client once, with the reply ready even when the timer has expired.
        let (outcomes, ()) = tokio::join!(biased; load.stop(), time::advance(elapsed));
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes.failed().len(), failed, "reply after {elapsed:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn each_reply_counts_before_the_next_dispatch_and_only_once() {
    let sent = Instant::now().into_std();
    let write = sent..=sent + PACE;
    for (reply, failed) in [
        (Ok((200, Some("worker".to_owned()), write.clone())), 0),
        (Ok((200, None, write.clone())), 3),
        (Ok((503, None, write.clone())), 3),
        (Err("connection closed".to_owned()), 3),
    ] {
        let gateways = [1, 2].map(|port| SocketAddr::from(([127, 0, 0, 1], port)));
        let load = Load::drive(gateways, 1, move |_, _| ready(reply.clone()));
        for phase in 1..=2 {
            time::timeout(Duration::from_millis(1_500), load.until_answered(1))
                .await
                .expect("the reply counts before the next dispatch")
                .expect("one reply");
            assert_eq!(load.answered(), phase);
        }
        let outcomes = load
            .stop_after(1)
            .await
            .expect("one more reply before draining");
        assert_eq!(outcomes.len(), 3);
        assert_eq!(outcomes.failed().len(), failed);
        if failed == 0 {
            let routes = [0, 1, 2].map(|id| (id, (gateways[id % 2], "worker", write.clone())));
            assert_eq!(outcomes.routes(), HashMap::from(routes));
        }
    }
}

#[tokio::test]
async fn a_cancelled_request_counts_as_a_failure() {
    let mut sends = JoinSet::new();
    sends.spawn(std::future::pending()).abort();
    let sent = sends.join_next().await.expect("one request");
    let kept = Mutex::default();
    record_join_failure(&kept, sent);
    let outcomes = Outcomes(kept.into_inner());
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes.failed().len(), 1);
}

#[tokio::test]
#[should_panic(expected = "the load driver")]
async fn a_cancelled_load_driver_fails_the_case() {
    let mut load = Load::start([loopback(); 2], 1);
    load.driver.abort_all();
    load.stop().await;
}
