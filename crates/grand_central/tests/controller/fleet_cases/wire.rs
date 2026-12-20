//! What crosses the link between a gateway and its controller: bytes and HTTP/2 frames each
//! way, counted by a TCP proxy between the two. The measurements run by name:
//! `cargo test -p smg-grand-central --features follower,controller --test fleet wire:: -- --ignored --nocapture --test-threads=1`.

use std::{
    future::Future,
    io::{self, Write},
    net::{Ipv4Addr, SocketAddr},
    ops::Sub,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use openai_protocol::worker::RuntimeType;
use smg_grand_central::{
    engine::{HashSeeds, InProcess, Phase, Request, RequestFacts, Role},
    service::client::{Link, KEEPALIVE},
    tracking::{DecisionGuard, Outcome, Side, TransportClass},
    Draw,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{
        tcp::{OwnedReadHalf, OwnedWriteHalf},
        TcpListener, TcpStream,
    },
    task::JoinSet,
};
use tonic::transport::Endpoint;

use crate::{
    fleet::{within, Harness, Shape, ROOM},
    FLEET, MODEL,
};

/// What a client sends before its first frame (RFC 9113, section 3.4).
const PREFACE: usize = 24;

const FRAME_HEADER: usize = 9;

const DATA: u8 = 0x0;

const HEADERS: u8 = 0x1;

/// Each measured case's bound.
const CASE: Duration = Duration::from_secs(60);

/// A request's bytes above this mean the proxy counted something twice.
const MOST_A_REQUEST: u64 = 64 * 1024;

const ASKER: &str = "wire-gateway";

const PAIRED: &str = "wire-paired-model";

const PAIR_FLEET: [Shape; 2] = [
    Shape {
        model: PAIRED,
        role: Role::Prefill,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
    Shape {
        model: PAIRED,
        role: Role::Decode,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
];

const PAIR_PLAN: &str = r#"{
  "apiVersion": "smg.policy/v1",
  "profiles": { "side": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" } },
  "bindings": [ { "plan": "pd-pair", "profile": { "prefill": "side", "decode": "side" } } ]
}"#;

/// 1,024 prompt tokens at 16 tokens a block.
const PROMPT_TOKENS: u32 = 1_024;

const BLOCK_TOKENS: u32 = 16;

const OUTPUT_TOKENS: u32 = 128;

const DURATION_MICROS: u32 = 100_000;

/// One direction's bytes and its frames by type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    bytes: u64,
    data: u64,
    headers: u64,
    other: u64,
}

impl Counts {
    const fn frames(self) -> u64 {
        self.data + self.headers + self.other
    }
}

impl Sub for Counts {
    type Output = Self;

    fn sub(self, earlier: Self) -> Self {
        Self {
            bytes: self.bytes - earlier.bytes,
            data: self.data - earlier.data,
            headers: self.headers - earlier.headers,
            other: self.other - earlier.other,
        }
    }
}

/// One direction's counters, shared by every connection through the proxy.
#[derive(Debug, Default)]
struct Tally {
    bytes: AtomicU64,
    data: AtomicU64,
    headers: AtomicU64,
    other: AtomicU64,
}

impl Tally {
    fn frame(&self, kind: u8) {
        let counter = match kind {
            DATA => &self.data,
            HEADERS => &self.headers,
            _ => &self.other,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn counts(&self) -> Counts {
        Counts {
            bytes: self.bytes.load(Ordering::Relaxed),
            data: self.data.load(Ordering::Relaxed),
            headers: self.headers.load(Ordering::Relaxed),
            other: self.other.load(Ordering::Relaxed),
        }
    }
}

/// Finds each frame's header in one direction's bytes, wherever the reads cut them.
#[derive(Debug)]
struct FrameReader {
    /// Preface bytes still to pass.
    preface: usize,
    header: [u8; FRAME_HEADER],
    filled: usize,
    /// Payload bytes still to pass.
    payload: usize,
}

impl FrameReader {
    const fn of_gateway() -> Self {
        Self::after(PREFACE)
    }

    const fn of_controller() -> Self {
        Self::after(0)
    }

    const fn after(preface: usize) -> Self {
        Self {
            preface,
            header: [0; FRAME_HEADER],
            filled: 0,
            payload: 0,
        }
    }

    fn read(&mut self, mut bytes: &[u8], tally: &Tally) {
        tally.bytes.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        while !bytes.is_empty() {
            let passed = if self.preface > 0 {
                let passed = self.preface.min(bytes.len());
                self.preface -= passed;
                passed
            } else if self.payload > 0 {
                let passed = self.payload.min(bytes.len());
                self.payload -= passed;
                passed
            } else {
                let passed = (FRAME_HEADER - self.filled).min(bytes.len());
                self.header[self.filled..self.filled + passed].copy_from_slice(&bytes[..passed]);
                self.filled += passed;
                if self.filled == FRAME_HEADER {
                    let [high, middle, low, kind, ..] = self.header;
                    self.payload =
                        usize::from(high) << 16 | usize::from(middle) << 8 | usize::from(low);
                    self.filled = 0;
                    tally.frame(kind);
                }
                passed
            };
            bytes = &bytes[passed..];
        }
    }
}

/// Forwards each connection made to `address` to the controller's gateway listener, counting
/// what the gateway sent and what it was told. Its drop ends every connection.
struct Proxy {
    address: SocketAddr,
    sent: Arc<Tally>,
    told: Arc<Tally>,
    serving: JoinSet<io::Result<()>>,
}

impl Proxy {
    async fn before(controller: SocketAddr) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let address = listener.local_addr()?;
        let (sent, told) = (Arc::new(Tally::default()), Arc::new(Tally::default()));
        let mut serving = JoinSet::new();
        serving.spawn(accept(
            listener,
            controller,
            Arc::clone(&sent),
            Arc::clone(&told),
        ));
        Ok(Self {
            address,
            sent,
            told,
            serving,
        })
    }

    /// Each way's counts, or why they no longer hold all the link's traffic.
    fn counts(&mut self) -> Result<(Counts, Counts), String> {
        match self.serving.try_join_next() {
            None => Ok((self.sent.counts(), self.told.counts())),
            Some(stopped) => Err(format!("the proxy stopped: {stopped:?}")),
        }
    }

    async fn link(&self) -> Result<Link, String> {
        let endpoint = Endpoint::from_shared(format!("http://{}", self.address))
            .map_err(|error| error.to_string())?;
        Box::pin(Link::connect(endpoint, ASKER))
            .await
            .map_err(|error| error.to_string())
    }
}

/// Serves until a connection ends, since the counts then miss what that connection would carry.
async fn accept(
    listener: TcpListener,
    controller: SocketAddr,
    sent: Arc<Tally>,
    told: Arc<Tally>,
) -> io::Result<()> {
    let mut pumps = JoinSet::new();
    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let gateway = accepted?.0;
                let upstream = TcpStream::connect(controller).await?;
                // As the link's and the controller's own sockets, so no write waits for an ack.
                for socket in [&gateway, &upstream] {
                    socket.set_nodelay(true)?;
                }
                let (from_gateway, to_gateway) = gateway.into_split();
                let (from_controller, to_controller) = upstream.into_split();
                pumps.spawn(pump(
                    from_gateway,
                    to_controller,
                    FrameReader::of_gateway(),
                    Arc::clone(&sent),
                ));
                pumps.spawn(pump(
                    from_controller,
                    to_gateway,
                    FrameReader::of_controller(),
                    Arc::clone(&told),
                ));
            }
            Some(ended) = pumps.join_next() => {
                ended??;
                return Err(io::Error::other("a connection through the proxy ended"));
            }
        }
    }
}

/// Counts each read before it is written on, so a reader that saw the bytes finds them counted.
async fn pump(
    mut from: OwnedReadHalf,
    mut to: OwnedWriteHalf,
    mut frames: FrameReader,
    tally: Arc<Tally>,
) -> io::Result<()> {
    let mut buffer = vec![0; 64 * 1024];
    loop {
        let read = from.read(&mut buffer).await?;
        let Some(bytes) = buffer.get(..read).filter(|bytes| !bytes.is_empty()) else {
            return to.shutdown().await;
        };
        frames.read(bytes, &tally);
        to.write_all(bytes).await?;
    }
}

/// The asks before the first count and before the second; `WIRE_FAST=1` asks fewer.
fn asks() -> (u64, u64, &'static str) {
    if std::env::var("WIRE_FAST").is_ok_and(|fast| fast == "1") {
        (50, 250, "fast")
    } else {
        (200, 1_200, "full")
    }
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    RoundRobin,
    CacheAware,
    Pair,
}

impl Kind {
    const fn name(self) -> &'static str {
        match self {
            Self::RoundRobin => "round_robin",
            Self::CacheAware => "cache_aware",
            Self::Pair => "pair",
        }
    }
}

/// A harness whose workers are healthy, and a link to its controller through a proxy.
async fn proxied(kind: Kind) -> Result<(Harness, Proxy, Link), String> {
    let mut harness = Harness::start().await?;
    let (shapes, sides): (&[Shape], &[(&str, Role)]) = match kind {
        Kind::RoundRobin | Kind::CacheAware => (&FLEET[..2], &[(MODEL, Role::Single)]),
        Kind::Pair => (
            &PAIR_FLEET,
            &[(PAIRED, Role::Prefill), (PAIRED, Role::Decode)],
        ),
    };
    match kind {
        Kind::RoundRobin | Kind::CacheAware => harness.apply(kind.name())?,
        Kind::Pair => harness
            .apply_document(serde_json::from_str(PAIR_PLAN).map_err(|error| error.to_string())?)?,
    }
    harness.register(shapes).await?;
    harness.feed();
    within("the workers are ready", ROOM, || {
        sides.iter().all(|&(model, role)| {
            harness
                .pool(model, role)
                .is_ok_and(|pool| !pool.is_empty() && pool.iter().all(|row| row.healthy))
        })
    })
    .await?;
    let proxy = Proxy::before(harness.gateway())
        .await
        .map_err(|error| error.to_string())?;
    let link = proxy.link().await?;
    Ok((harness, proxy, link))
}

/// What the gateway's placing call states of the `n`th request of a prompt of [`PROMPT_TOKENS`]
/// tokens: a seed, the prompt's size and partition, and the hashes and their block size under a
/// document that reads them.
fn facts(kind: Kind, n: u64, hashes: &[u64]) -> RequestFacts<'_> {
    let mut facts = RequestFacts::default();
    facts.budget_micros = 5_000_000;
    facts.seed = Draw::new(n).next_u64();
    facts.prompt_tokens = PROMPT_TOKENS;
    facts.namespace_seed = HashSeeds::PLAIN.partition;
    match kind {
        Kind::RoundRobin => facts.model = MODEL,
        Kind::CacheAware => {
            facts.model = MODEL;
            facts.block_hashes = hashes;
            facts.block_size = BLOCK_TOKENS;
        }
        Kind::Pair => {
            facts.model = PAIRED;
            facts.phase = Phase::Prefill;
        }
    }
    facts
}

/// Polls `check` until it holds before `started + span`, or fails naming `what`.
async fn before_expiry(
    what: &str,
    started: Instant,
    span: Duration,
    mut check: impl FnMut() -> bool,
) -> Result<(), String> {
    while !check() {
        if started.elapsed() >= span {
            return Err(format!("{what}: not within {span:?}"));
        }
        tokio::time::sleep(Duration::from_micros(200)).await;
    }
    if started.elapsed() >= span {
        return Err(format!("{what}: reached after {span:?}"));
    }
    Ok(())
}

/// One request's whole exchange as the gateway has it: its decision, its dispatch (waited on so
/// the end crosses in its own frame, as behind a worker) and its end with representative usage.
async fn request(
    harness: &Harness,
    link: &Link,
    kind: Kind,
    n: u64,
    hashes: &[u64],
) -> Result<(), String> {
    let id = format!("wire-{n}");
    let asked = Request::of(id.as_bytes(), facts(kind, n, hashes));
    let started = Instant::now();
    let span = Duration::from_millis(u64::from(link.welcome().dispatch_ttl_ms));
    let mut handle = Box::pin(DecisionGuard::<&InProcess>::asked(
        link, &asked, started, ROOM,
    ))
    .await
    .map_err(|why| format!("no decision for {id}: {why:?}"))?;
    let lease = handle.lease().ok_or("a decision with no lease")?.lease.id.0;
    let target = handle.take(0).ok_or("a decision with no target")?;
    let now = Instant::now();
    handle.dispatched(now);
    if target.pair.is_some() {
        handle.dispatched_decode(now);
    }
    before_expiry("the dispatch reaches the controller", started, span, || {
        harness.dispatched(ASKER, lease)
    })
    .await?;
    let mut ended = Outcome::reported(200, TransportClass::Ok);
    ended.duration_micros = DURATION_MICROS;
    let mut generated = ended;
    generated.tokens_in = PROMPT_TOKENS;
    generated.tokens_out = OUTPUT_TOKENS;
    let done = Instant::now();
    match target.pair {
        None => handle.completed(&generated.with_served(Side::Single, target.id), done),
        Some(pair) => {
            handle.completed(&generated.with_served(Side::Decode, pair.decode_id), done);
            handle.completed(&ended.with_served(Side::Prefill, target.id), done);
        }
    }
    before_expiry("each end reaches the controller", started, span, || {
        harness.leases(ASKER) == 0
    })
    .await
}

/// Each way's counts once `asks` requests ended and their ends reached the controller.
async fn after_asks(
    harness: &Harness,
    proxy: &mut Proxy,
    link: &Link,
    kind: Kind,
    asks: std::ops::Range<u64>,
) -> Result<(Counts, Counts), String> {
    let blocks = PROMPT_TOKENS / BLOCK_TOKENS;
    let hashes: Vec<u64> = (1..=u64::from(blocks)).collect();
    for n in asks {
        request(harness, link, kind, n, &hashes).await?;
    }
    proxy.counts()
}

/// Each way's counts over the requests between the first and the second count.
async fn a_request(kind: Kind) -> Result<(Counts, Counts), String> {
    let (first, second, _) = asks();
    let (harness, mut proxy, link) = Box::pin(proxied(kind)).await?;
    let before = after_asks(&harness, &mut proxy, &link, kind, 0..first).await?;
    let after = after_asks(&harness, &mut proxy, &link, kind, first..second).await?;
    let window = (after.0 - before.0, after.1 - before.1);
    let bytes = (window.0.bytes + window.1.bytes) / (second - first);
    if bytes > MOST_A_REQUEST {
        return Err(format!("{bytes} bytes a request: counted twice"));
    }
    drop(link);
    harness.stop().await?;
    Ok(window)
}

/// Each way's counts over one keepalive interval with the link standing and nothing asked. Both
/// ends ping, the link's channel and the controller's listener, each an interval after the last
/// bytes it read. So a window opened half an interval after the link's setup holds two pings and
/// their two answers (four 17-byte frames), far from both edges.
async fn idle() -> Result<(Counts, Counts), String> {
    let (harness, mut proxy, link) = Box::pin(proxied(Kind::RoundRobin)).await?;
    tokio::time::sleep(KEEPALIVE / 2).await;
    let before = proxy.counts()?;
    tokio::time::sleep(KEEPALIVE).await;
    let after = proxy.counts()?;
    drop(link);
    harness.stop().await?;
    Ok((after.0 - before.0, after.1 - before.1))
}

/// A figure measured twice, each run a total over `per`.
#[derive(Clone, Copy, Debug)]
struct Figure {
    runs: [u64; 2],
    per: u64,
}

impl Figure {
    /// The smaller run, and the larger minus the smaller, each over `per` to the hundredth.
    fn value_and_spread(self) -> (String, String) {
        let [one, two] = self.runs;
        (self.each(one.min(two)), self.each(one.abs_diff(two)))
    }

    fn each(self, total: u64) -> String {
        let hundredths = total * 100 / self.per;
        format!("{}.{:02}", hundredths / 100, hundredths % 100)
    }
}

/// Writes each figure's `RESULT` line, and the table of `rows` to a file whose path it writes.
fn report(
    out: &mut impl Write,
    figures: &[(&str, &str, Figure)],
    name: &str,
    rows: &[(&str, [(Counts, Counts); 2])],
) -> io::Result<()> {
    for &(metric, unit, figure) in figures {
        let (value, spread) = figure.value_and_spread();
        writeln!(
            out,
            "RESULT metric=gc_wire_{metric} value={value} unit={unit} spread={spread}"
        )?;
    }
    let path = table(name, rows)?;
    writeln!(out, "TABLE path={}", path.display())
}

/// Writes each run's counts over its window by direction and frame type to a new file, and
/// returns the file's path.
fn table(name: &str, rows: &[(&str, [(Counts, Counts); 2])]) -> io::Result<PathBuf> {
    let (mut file, path) = tempfile::Builder::new()
        .prefix(&format!("gc-wire-{name}-"))
        .suffix(".log")
        .tempfile()?
        .keep()?;
    writeln!(file, "case run direction bytes frames data headers other")?;
    for (case, runs) in rows {
        for (run, (sent, told)) in runs.iter().enumerate() {
            for (direction, counts) in [("to_controller", sent), ("to_gateway", told)] {
                let Counts {
                    bytes,
                    data,
                    headers,
                    other,
                } = *counts;
                let frames = counts.frames();
                writeln!(
                    file,
                    "{case} {run} {direction} {bytes} {frames} {data} {headers} {other}"
                )?;
            }
        }
    }
    Ok(path)
}

/// Each run's bytes both ways, and its frames both ways.
fn both_ways(runs: [(Counts, Counts); 2]) -> ([u64; 2], [u64; 2]) {
    let bytes = runs.map(|(sent, told)| sent.bytes + told.bytes);
    let frames = runs.map(|(sent, told)| sent.frames() + told.frames());
    (bytes, frames)
}

/// Each run's total under one policy plus the same run's under the other.
fn plus(one: [u64; 2], other: [u64; 2]) -> [u64; 2] {
    let ([first, second], [other_first, other_second]) = (one, other);
    [first + other_first, second + other_second]
}

async fn twice<F: Future<Output = Result<(Counts, Counts), String>>>(
    case: &str,
    run: impl Fn() -> F,
) -> Result<[(Counts, Counts); 2], String> {
    let mut runs = [(Counts::default(), Counts::default()); 2];
    for each in &mut runs {
        *each = tokio::time::timeout(CASE, run())
            .await
            .unwrap_or_else(|_| Err(format!("not within {CASE:?}")))
            .map_err(|why| format!("{case}: {why}"))?;
    }
    Ok(runs)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement of the link's wire, run by name"]
async fn the_bytes_and_frames_a_request_sends_each_way() -> Result<(), String> {
    let (first, second, mode) = asks();
    let mut out = io::stdout();
    writeln!(out, "WIRE mode={mode} asks={first}..{second}").map_err(|error| error.to_string())?;
    let round_robin = twice("round_robin", || a_request(Kind::RoundRobin)).await?;
    let cache_aware = twice("cache_aware", || a_request(Kind::CacheAware)).await?;
    let pair = twice("pair", || a_request(Kind::Pair)).await?;
    let quiet = twice("idle", idle).await?;

    let (round_robin_bytes, round_robin_frames) = both_ways(round_robin);
    let (cache_aware_bytes, cache_aware_frames) = both_ways(cache_aware);
    let (pair_bytes, _) = both_ways(pair);
    let (idle_bytes, _) = both_ways(quiet);
    let a_request = |runs| Figure {
        runs,
        per: second - first,
    };
    // The goals' two figures are each one request under each policy, summed.
    let figures = [
        (
            "bytes_a_request",
            "bytes",
            a_request(plus(round_robin_bytes, cache_aware_bytes)),
        ),
        (
            "bytes_a_request_round_robin",
            "bytes",
            a_request(round_robin_bytes),
        ),
        (
            "bytes_a_request_cache_aware",
            "bytes",
            a_request(cache_aware_bytes),
        ),
        ("bytes_a_request_pair", "bytes", a_request(pair_bytes)),
        (
            "frames_a_request",
            "frames",
            a_request(plus(round_robin_frames, cache_aware_frames)),
        ),
        (
            "bytes_idle_a_keepalive",
            "bytes",
            Figure {
                runs: idle_bytes,
                per: 1,
            },
        ),
    ];
    let rows = [
        ("round_robin", round_robin),
        ("cache_aware", cache_aware),
        ("pair", pair),
        ("idle_a_keepalive", quiet),
    ];
    report(&mut out, &figures, "requests", &rows).map_err(|error| error.to_string())
}

#[cfg(feature = "wasm")]
mod changes {
    use std::{
        io::{self, Write},
        sync::Arc,
    };

    use smg_grand_central::{
        engine::WorkerId,
        service::watcher::{WatchStream, Watcher},
        stages::StageRegistry,
        store::MemoryStore,
        worker_host::{Members, Objects},
    };
    use smg_worker::{registry::WorkerRegistry, worker::WorkerStatus};

    use super::{report, Counts, Figure, Proxy, CASE};
    use crate::{
        fleet::{Harness, Shape, ROOM},
        MODEL,
    };

    const JOINING: Shape = Shape {
        model: MODEL,
        role: smg_grand_central::engine::Role::Single,
        ranks: 1,
        runtime: openai_protocol::worker::RuntimeType::Vllm,
    };

    const JOINS: u64 = 10;

    /// Two documents that differ in one profile's picker.
    fn spec(pick: &str) -> String {
        format!(
            r#"{{ "apiVersion": "smg.policy/v1",
  "profiles": {{
    "spread": {{ "filter": ["healthy"], "score": ["least-load"], "pick": "{pick}" }}
  }},
  "bindings": [ {{ "profile": "spread" }} ] }}"#
        )
    }

    fn ready(watcher: &Watcher<Members>, id: WorkerId) -> bool {
        let objects = watcher.objects();
        objects
            .object(id)
            .and_then(|object| objects.registry().get(&object))
            .is_some_and(|worker| matches!(worker.status(), WorkerStatus::Ready))
    }

    async fn follows(
        stream: &mut WatchStream<'_, Members>,
        mut stands: impl FnMut(&Watcher<Members>) -> bool,
    ) -> Result<(), String> {
        while !stands(stream.watcher()) {
            let taken = tokio::time::timeout(ROOM, stream.next())
                .await
                .map_err(|_| "the watch told nothing inside its room".to_owned())?
                .map_err(|ended| format!("the watch ended: {ended:?}"))?;
            if !taken {
                return Err("the watch ended".to_owned());
            }
        }
        Ok(())
    }

    /// What a worker that joins and turns ready, and then a spec push, tell a gateway that
    /// stands with a watch open: each way's counts, a join's and the push's.
    async fn told() -> Result<[(Counts, Counts); 2], String> {
        let folder = tempfile::tempdir().map_err(|error| error.to_string())?;
        let file = folder.path().join("policy.json");
        std::fs::write(&file, spec("best")).map_err(|error| error.to_string())?;
        let mut harness = Box::pin(Harness::start_hosting(StageRegistry::builtin(), &file)).await?;
        let mut proxy = Proxy::before(harness.gateway())
            .await
            .map_err(|error| error.to_string())?;
        let link = proxy.link().await?;
        let mut pushes = link.spec_pushes();
        tokio::time::timeout(ROOM, pushes.next())
            .await
            .map_err(|_| "no first push")?
            .ok_or("the link ended")?;
        let objects = Objects::new(Arc::new(WorkerRegistry::new()));
        let mut watcher = Watcher::new(Arc::new(MemoryStore::new()), Arc::new(objects));
        let mut stream = watcher
            .open_on(&link)
            .await
            .map_err(|error| error.to_string())?;
        follows(&mut stream, |held| held.at().is_some()).await?;

        let before = proxy.counts()?;
        for _ in 0..JOINS {
            for engine in harness.register(&[JOINING]).await? {
                let id = harness.worker(engine)?;
                follows(&mut stream, |held| ready(held, id)).await?;
            }
        }
        let after = proxy.counts()?;
        let joins = (after.0 - before.0, after.1 - before.1);

        let before = proxy.counts()?;
        std::fs::write(&file, spec("random")).map_err(|error| error.to_string())?;
        tokio::time::timeout(ROOM, pushes.next())
            .await
            .map_err(|_| "no push of the changed spec")?
            .ok_or("the link ended")?;
        let after = proxy.counts()?;
        let push = (after.0 - before.0, after.1 - before.1);

        drop(stream);
        drop(link);
        harness.stop().await?;
        Ok([joins, push])
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "a measurement of the link's wire, run by name"]
    async fn the_bytes_a_worker_join_and_a_spec_push_tell_a_gateway() -> Result<(), String> {
        let mut out = io::stdout();
        writeln!(out, "WIRE joins={JOINS}").map_err(|error| error.to_string())?;
        let mut runs = [[(Counts::default(), Counts::default()); 2]; 2];
        for each in &mut runs {
            *each = tokio::time::timeout(CASE + CASE, told())
                .await
                .unwrap_or_else(|_| Err(format!("not within {:?}", CASE + CASE)))?;
        }
        let [[joins_one, push_one], [joins_two, push_two]] = runs;
        let figures = [
            (
                "bytes_a_worker_join",
                "bytes",
                Figure {
                    runs: [joins_one.1.bytes, joins_two.1.bytes],
                    per: JOINS,
                },
            ),
            (
                "bytes_a_spec_push",
                "bytes",
                Figure {
                    runs: [push_one.1.bytes, push_two.1.bytes],
                    per: 1,
                },
            ),
        ];
        let rows = [
            ("worker_joins", [joins_one, joins_two]),
            ("spec_push", [push_one, push_two]),
        ];
        report(&mut out, &figures, "changes", &rows).map_err(|error| error.to_string())
    }
}

/// The reader finds each frame whatever the reads cut: a read of every size from one byte, so
/// inside the preface, a header and a payload, to the whole.
#[test]
fn the_frame_reader_counts_frames_cut_across_reads() {
    const PRISM: &[u8; PREFACE] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
    let mut wire = PRISM.to_vec();
    wire.extend_from_slice(&[0, 0, 3, HEADERS, 0x4, 0, 0, 0, 1, 7, 7, 7]);
    wire.extend_from_slice(&[0, 0, 5, DATA, 0x1, 0, 0, 0, 1, 1, 2, 3, 4, 5]);
    wire.extend_from_slice(&[0, 0, 0, 0x4, 0x1, 0, 0, 0, 0]);
    let counts = Counts {
        bytes: wire.len() as u64,
        data: 1,
        headers: 1,
        other: 1,
    };
    for size in 1..=wire.len() {
        let tally = Tally::default();
        let mut reader = FrameReader::of_gateway();
        for read in wire.chunks(size) {
            reader.read(read, &tally);
        }
        assert_eq!(tally.counts(), counts, "reads of {size} bytes");
    }
}

#[test]
fn a_figure_keeps_the_hundredths_its_division_leaves() {
    let figure = Figure {
        runs: [3_900, 3_100],
        per: 1_000,
    };
    assert_eq!(
        figure.value_and_spread(),
        ("3.10".to_owned(), "0.80".to_owned())
    );
}
