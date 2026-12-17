//! One [`AdminOps`] per registered worker name in the process. `GET /admin/ops/{worker}`
//! reports the effects of the gateway's `/flush_cache`, `/start_profile` and `/stop_profile`.

use std::{
    collections::{HashMap, VecDeque},
    fs, io,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, LazyLock, Mutex, MutexGuard, PoisonError,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    config::Role,
    engine::{Engine, EngineParams, RECORD_CAPACITY},
    overrides::{for_port, fresh_for_port, WorkerOverrides},
};

/// `POST /start_profile` JSON or gRPC `StartProfileRequest`. Omitted activities default
/// to an empty list and `profile_by_stage` to false. Other fields are optional.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ProfileOptions {
    pub output_dir: Option<String>,
    pub start_step: Option<i32>,
    pub num_steps: Option<i32>,
    #[serde(default)]
    pub activities: Vec<String>,
    pub with_stack: Option<bool>,
    pub record_shapes: Option<bool>,
    #[serde(default)]
    pub profile_by_stage: bool,
}

struct ProfileRun {
    options: ProfileOptions,
    started_unix_ms: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Media {
    Image,
    Video,
    Audio,
}

/// `calls` counts worker data calls by method on arrival, including refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    GetLoads,
    GetTokenizer,
    GetModelInfo,
    GetServerInfo,
    /// The wire's `HealthCheck`, or a `grpc.health.v1` check or watch.
    Health,
    SubscribeKvEvents,
    HttpHealth,
    HttpLoad,
    HttpServerInfo,
    HttpModelInfo,
}

impl Call {
    const ALL: [Self; 10] = [
        Self::GetLoads,
        Self::GetTokenizer,
        Self::GetModelInfo,
        Self::GetServerInfo,
        Self::Health,
        Self::SubscribeKvEvents,
        Self::HttpHealth,
        Self::HttpLoad,
        Self::HttpServerInfo,
        Self::HttpModelInfo,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::GetLoads => "get_loads",
            Self::GetTokenizer => "get_tokenizer",
            Self::GetModelInfo => "get_model_info",
            Self::GetServerInfo => "get_server_info",
            Self::Health => "health",
            Self::SubscribeKvEvents => "subscribe_kv_events",
            Self::HttpHealth => "http_health",
            Self::HttpLoad => "http_load",
            Self::HttpServerInfo => "http_server_info",
            Self::HttpModelInfo => "http_model_info",
        }
    }
}

/// One generation request received before admission (`GET /admin/received/{worker}`).
#[derive(Clone, Serialize)]
pub(crate) struct Receipt {
    /// Arrival order across workers in this process, starting at 1.
    pub seq: u64,
    /// Compare Unix nanoseconds to order prefill and decode receipts across processes.
    arrived_unix_ns: u64,
    worker: String,
    /// The worker's role; `None` on a regular worker.
    role: Option<&'static str>,
    /// gRPC ID with its pair suffix, or HTTP body `rid` (empty if absent).
    request_id: String,
    /// The HTTP `x-request-id` header; `None` where none came and on gRPC.
    x_request_id: Option<String>,
}

/// Keep the newest [`RECORD_CAPACITY`] receipts process-wide, oldest first.
static RECEIVED: Mutex<VecDeque<Receipt>> = Mutex::new(VecDeque::new());

const ABORT_ID_CAPACITY: usize = 256;

#[derive(Default, Serialize)]
struct Aborts {
    count: u64,
    request_ids: VecDeque<String>,
}

#[derive(Default)]
struct HttpListeners {
    current: Option<Arc<HttpConcurrency>>,
    // The fleet still exposes the earlier engines' caches after a port is reused.
    engines: Vec<Engine>,
}

#[derive(Default)]
pub(crate) struct HttpConcurrency {
    // Reset and admission must agree on both counts. The low half counts live requests.
    counts: AtomicU64,
}

impl HttpConcurrency {
    fn unpack(word: u64) -> (u32, u32) {
        (word as u32, (word >> u32::BITS) as u32)
    }

    fn read(&self) -> (u32, u32) {
        Self::unpack(self.counts.load(Ordering::Acquire))
    }

    fn update(&self, change: impl Fn(u32, u32) -> (u32, u32)) {
        self.counts
            .update(Ordering::Release, Ordering::Relaxed, |word| {
                let (current, peak) = Self::unpack(word);
                let (current, peak) = change(current, peak);
                u64::from(current) | (u64::from(peak) << u32::BITS)
            });
    }

    pub(crate) fn in_flight(&self) -> usize {
        self.read().0 as usize
    }

    pub(crate) fn admit(&self) {
        self.update(|current, peak| {
            let next = current + 1;
            (next, peak.max(next))
        });
    }

    pub(crate) fn finish(&self) {
        self.counts.fetch_sub(1, Ordering::Relaxed);
    }

    fn reset_peak(&self) {
        self.update(|current, _| (current, current));
    }
}

fn keep_latest<T>(entries: &mut VecDeque<T>, entry: T, capacity: usize) {
    if entries.len() == capacity {
        entries.pop_front();
    }
    entries.push_back(entry);
}

/// Canned workers have no engine to count generation requests. Encodes bypass the engine
/// and script, so tests read their counts here too.
pub struct AdminOps {
    name: String,
    requests: AtomicU64,
    http: Mutex<HttpListeners>,
    aborts: Mutex<Aborts>,
    flushes: AtomicU64,
    profiles_started: AtomicU64,
    profiles_stopped: AtomicU64,
    encodes: AtomicU64,
    /// The media references the encodes took, by [`Media`] in its order.
    encoded: [AtomicU64; 3],
    /// The calls the worker received, by [`Call`] in its order.
    calls: [AtomicU64; Call::ALL.len()],
    running: Mutex<Option<ProfileRun>>,
    last_trace: Mutex<Option<PathBuf>>,
}

#[derive(Default)]
struct Registry {
    workers: Vec<Arc<AdminOps>>,
    by_name: HashMap<String, usize>,
}

impl Registry {
    fn find(&self, name: &str) -> Option<Arc<AdminOps>> {
        self.by_name
            .get(name)
            .map(|&i| Arc::clone(&self.workers[i]))
    }

    fn register(&mut self, name: &str) -> Arc<AdminOps> {
        if let Some(ops) = self.find(name) {
            return ops;
        }
        let ops = Arc::new(AdminOps {
            name: name.to_string(),
            requests: AtomicU64::new(0),
            http: Mutex::default(),
            aborts: Mutex::default(),
            flushes: AtomicU64::new(0),
            profiles_started: AtomicU64::new(0),
            profiles_stopped: AtomicU64::new(0),
            encodes: AtomicU64::new(0),
            encoded: Default::default(),
            calls: Default::default(),
            running: Mutex::new(None),
            last_trace: Mutex::new(None),
        });
        self.by_name.insert(name.to_string(), self.workers.len());
        self.workers.push(Arc::clone(&ops));
        ops
    }
}

fn registry() -> MutexGuard<'static, Registry> {
    static OPS: LazyLock<Mutex<Registry>> = LazyLock::new(Mutex::default);
    OPS.lock().unwrap_or_else(PoisonError::into_inner)
}

fn since_epoch() -> Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}

impl AdminOps {
    /// Restarting a worker under the same name preserves its cumulative counts.
    pub fn register(name: &str) -> Arc<Self> {
        registry().register(name)
    }

    // Only the first listener inherits a pending health override. Publish fresh counts
    // with the name on every bind so a draining listener finishes on its own counter.
    pub(crate) fn register_http(
        port: u16,
    ) -> (Arc<Self>, Arc<HttpConcurrency>, Arc<WorkerOverrides>) {
        let name = format!("http:{port}");
        let mut all = registry();
        let overrides = if all.by_name.contains_key(&name)
            || all.by_name.contains_key(&format!("grpc:{port}"))
        {
            fresh_for_port(port)
        } else {
            for_port(port)
        };
        let ops = all.register(&name);
        let concurrency = ops.start_http_listener();
        (ops, concurrency, overrides)
    }

    pub(crate) fn start_http_listener(&self) -> Arc<HttpConcurrency> {
        let concurrency = Arc::new(HttpConcurrency::default());
        self.listeners().current = Some(Arc::clone(&concurrency));
        concurrency
    }

    pub fn find(name: &str) -> Option<Arc<Self>> {
        registry().find(name)
    }

    pub fn all() -> Vec<Arc<Self>> {
        registry().workers.clone()
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    fn listeners(&self) -> MutexGuard<'_, HttpListeners> {
        self.http.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn start_http_engine(&self, params: EngineParams) -> Engine {
        let mut listeners = self.listeners();
        let engine = Engine::spawn_named(params, self.name.clone(), true);
        listeners.engines.push(engine.clone());
        engine
    }

    // A replacement must not split a reset between one listener's engines and another's peak.
    pub(crate) fn reset_http(&self) -> Option<&str> {
        let listeners = self.listeners();
        let concurrency = listeners.current.as_ref()?;
        for engine in &listeners.engines {
            engine.reset();
        }
        concurrency.reset_peak();
        Some(self.name())
    }

    /// Count requests that reach generation, including rendezvous refusals and injected
    /// failures. Exclude messages the wire rejects and bodies over the size limit.
    /// See [`Self::file_receipt`] for the TokenSpeed exception.
    pub(crate) fn record_request(
        &self,
        role: Option<Role>,
        request_id: &str,
        x_request_id: Option<&str>,
    ) {
        self.file_receipt(role, request_id, x_request_id);
        self.count_request();
    }

    /// One request more in `requests`, where its receipt is filed already.
    pub(crate) fn count_request(&self) {
        self.requests.fetch_add(1, Ordering::Relaxed);
    }

    /// File on arrival to preserve order. Count at the same point except when TokenSpeed
    /// prefill waits for encode. Count only after the wait succeeds. A request that ends
    /// during the wait has a receipt but no count.
    pub(crate) fn file_receipt(
        &self,
        role: Option<Role>,
        request_id: &str,
        x_request_id: Option<&str>,
    ) {
        let mut receipt = Receipt {
            seq: 0,
            arrived_unix_ns: 0,
            worker: self.name.clone(),
            role: role.map(Role::as_str),
            request_id: request_id.to_string(),
            x_request_id: x_request_id.map(str::to_string),
        };
        // Assign both under the same lock so sequence and timestamp order agree.
        let mut records = RECEIVED.lock().unwrap_or_else(PoisonError::into_inner);
        receipt.seq = records.back().map_or(1, |last| last.seq + 1);
        receipt.arrived_unix_ns = u64::try_from(since_epoch().as_nanos()).unwrap_or(u64::MAX);
        keep_latest(&mut records, receipt, RECORD_CAPACITY);
    }

    /// Up to `limit` receipts with `seq > since`, oldest first (`all` includes all workers).
    pub(crate) fn received(worker: &str, since: u64, limit: usize) -> Vec<Receipt> {
        let records = RECEIVED.lock().unwrap_or_else(PoisonError::into_inner);
        let first = records.partition_point(|r| r.seq <= since);
        records
            .range(first..)
            .filter(|r| worker == "all" || r.worker == worker)
            .take(limit)
            .cloned()
            .collect()
    }

    /// Count each gRPC `Abort` ID and each HTTP request the client drops before the reply ends.
    /// Keep only the newest `ABORT_ID_CAPACITY` IDs, oldest first.
    pub(crate) fn record_abort(&self, request_id: &str) {
        let mut aborts = self.aborts.lock().unwrap_or_else(PoisonError::into_inner);
        aborts.count += 1;
        keep_latest(
            &mut aborts.request_ids,
            request_id.to_string(),
            ABORT_ID_CAPACITY,
        );
    }

    pub(crate) fn requests(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    /// Count vLLM encoder completions and TokenSpeed or SGLang `Encode` calls here.
    /// The gateway's per-worker request count excludes encodes.
    pub fn record_encode(&self) {
        self.encodes.fetch_add(1, Ordering::Relaxed);
    }

    /// Count media references only for admitted encodes. A fault refusal takes none.
    pub(crate) fn record_encoded(&self, media: Media, references: usize) {
        let references = u64::try_from(references).unwrap_or(u64::MAX);
        self.encoded[media as usize].fetch_add(references, Ordering::Relaxed);
    }

    pub(crate) fn record_call(&self, call: Call) {
        self.calls[call as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Request a cache reset and `AllBlocksCleared` from each engine without waiting for
    /// in-flight requests. The reply counts engines (zero for a canned worker without a cache).
    pub fn flush<'a>(&self, engines: impl IntoIterator<Item = &'a Engine>) -> String {
        let cleared = engines.into_iter().map(Engine::reset).count();
        self.flushes.fetch_add(1, Ordering::Relaxed);
        format!("{}: cache cleared on {cleared} engine(s)", self.name)
    }

    /// Reject a second start while a profile is running.
    pub fn start_profile(&self, options: ProfileOptions) -> Result<String, String> {
        let mut running = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        if running.is_some() {
            return Err(format!(
                "{}: a profiling run is already in progress",
                self.name
            ));
        }
        let message = format!(
            "{}: profiling started, traces go to {}",
            self.name,
            Self::output_dir(&options).display()
        );
        *running = Some(ProfileRun {
            options,
            started_unix_ms: since_epoch().as_millis(),
        });
        self.profiles_started.fetch_add(1, Ordering::Relaxed);
        Ok(message)
    }

    /// Reject a stop without an active run. Otherwise try to write one trace with the run's
    /// options and time span, creating the output directory if needed.
    pub fn stop_profile(&self) -> Result<String, String> {
        let run = self
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or_else(|| format!("{}: no profiling run in progress", self.name))?;
        let stopped_unix_ms = since_epoch().as_millis();
        let dir = Self::output_dir(&run.options);
        let path = dir.join(format!(
            "mock-worker-{}-{stopped_unix_ms}.trace.json",
            self.name.replace(':', "-")
        ));
        let trace = json!({
            "worker": self.name,
            "started_unix_ms": run.started_unix_ms,
            "stopped_unix_ms": stopped_unix_ms,
            "options": run.options,
            "traceEvents": [],
        });
        let write = || -> io::Result<()> {
            fs::create_dir_all(&dir)?;
            fs::write(&path, serde_json::to_vec_pretty(&trace).unwrap_or_default())
        };
        write().map_err(|e| format!("{}: trace file {}: {e}", self.name, path.display()))?;
        self.profiles_stopped.fetch_add(1, Ordering::Relaxed);
        *self
            .last_trace
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(path.clone());
        Ok(format!(
            "{}: trace written to {}",
            self.name,
            path.display()
        ))
    }

    /// Default to `mock-worker-profiles` under the process's temporary directory.
    fn output_dir(options: &ProfileOptions) -> PathBuf {
        options
            .output_dir
            .as_deref()
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("mock-worker-profiles"))
    }

    pub fn status(&self) -> Value {
        let running = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        let last_trace = self
            .last_trace
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let calls: serde_json::Map<String, Value> = Call::ALL
            .into_iter()
            .map(|call| {
                let count = self.calls[call as usize].load(Ordering::Relaxed);
                (call.name().to_string(), json!(count))
            })
            .collect();
        let mut status = json!({
            "worker": self.name,
            "aborts": *self.aborts.lock().unwrap_or_else(PoisonError::into_inner),
            "flushes": self.flushes.load(Ordering::Relaxed),
            "profiles_started": self.profiles_started.load(Ordering::Relaxed),
            "profiles_stopped": self.profiles_stopped.load(Ordering::Relaxed),
            "encodes": self.encodes.load(Ordering::Relaxed),
            "encode_references": {
                "image": self.encoded[Media::Image as usize].load(Ordering::Relaxed),
                "video": self.encoded[Media::Video as usize].load(Ordering::Relaxed),
                "audio": self.encoded[Media::Audio as usize].load(Ordering::Relaxed),
            },
            "calls": calls,
            "profiling": running.is_some(),
            "last_trace": last_trace.as_ref().map(|p| p.display().to_string()),
        });
        // Admission publishes its arrival. Read the peak first so it cannot exceed the total.
        let counts = self
            .listeners()
            .current
            .as_deref()
            .map(HttpConcurrency::read);
        status["requests"] = json!(self.requests());
        if let Some((current, peak)) = counts {
            status["in_flight"] = json!(current);
            status["peak_in_flight"] = json!(peak);
        }
        status
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_unused_port_keeps_its_pending_health_setting() {
        let _grpc = AdminOps::register("grpc:18103");
        for (port, serving) in [(18_102, false), (18_102, true), (18_103, true)] {
            let previous = for_port(port);
            previous.set_serving(false);
            let (_, _, current) = AdminOps::register_http(port);
            assert_eq!(current.serving(), serving, "port {port}");
            assert!(Arc::ptr_eq(&current, &for_port(port)));
            assert!(!previous.serving(), "a draining listener keeps its answer");
        }
    }

    #[test]
    fn aborts_count_every_stop_and_keep_the_newest_ids_in_order() {
        let ops = AdminOps::register("test:abort-bound");
        let ids: Vec<_> = (0..ABORT_ID_CAPACITY + 2).map(|n| n.to_string()).collect();
        for id in &ids {
            ops.record_abort(id);
        }
        assert_eq!(
            ops.status()["aborts"],
            json!({
                "count": ids.len(), "request_ids": &ids[2..],
            })
        );
    }

    #[test]
    fn evicted_receipts_still_count_and_the_sequence_keeps_growing() {
        let ops = AdminOps::register("test:receipt-bound");
        ops.record_request(None, "oldest", None);
        let first = AdminOps::received(ops.name(), 0, 1)[0].seq;
        for _ in 0..RECORD_CAPACITY {
            ops.record_request(None, "", None);
        }
        let records = RECEIVED.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(records.len(), RECORD_CAPACITY);
        let oldest = records.front().expect("oldest receipt").seq;
        let newest = records.back().expect("newest receipt").seq;
        assert!(oldest > first);
        assert_eq!(newest - oldest + 1, RECORD_CAPACITY as u64);
        assert_eq!(ops.requests(), RECORD_CAPACITY as u64 + 1);
    }

    #[test]
    fn a_profiling_run_writes_one_trace_file_into_its_output_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ops = AdminOps::register("test:1");
        let options = ProfileOptions {
            output_dir: Some(dir.path().join("traces").display().to_string()),
            num_steps: Some(3),
            ..Default::default()
        };
        assert!(ops.start_profile(options.clone()).is_ok());
        assert_eq!(ops.status()["profiling"], true);
        assert!(
            ops.start_profile(options).is_err(),
            "a second start while one runs is refused"
        );
        let message = ops.stop_profile().expect("stopped");
        let files: Vec<PathBuf> = fs::read_dir(dir.path().join("traces"))
            .expect("the output directory was created")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(files.len(), 1, "{message}");
        let trace: Value =
            serde_json::from_slice(&fs::read(&files[0]).expect("trace")).expect("json");
        assert_eq!(trace["worker"], "test:1");
        assert_eq!(trace["options"]["num_steps"], 3);
        assert!(trace["traceEvents"].is_array());
        let status = ops.status();
        assert_eq!(status["profiles_started"], 1);
        assert_eq!(status["profiles_stopped"], 1);
        assert_eq!(status["profiling"], false);
        assert_eq!(status["last_trace"], files[0].display().to_string());
        assert!(
            ops.stop_profile().is_err(),
            "a stop with no run in progress is refused"
        );
    }

    #[test]
    fn a_flush_counts_and_names_the_engines_it_cleared() {
        let ops = AdminOps::register("test:2");
        assert_eq!(ops.flush([]), "test:2: cache cleared on 0 engine(s)");
        assert_eq!(ops.status()["flushes"], 1);
        assert!(AdminOps::find("test:2").is_some());
        assert!(AdminOps::find("test:none").is_none());
        assert!(
            Arc::ptr_eq(&ops, &AdminOps::register("test:2")),
            "a worker registered again keeps its counts"
        );
    }
}
