//! Workers join, leave and restart under more load than the fleet can serve.
//! Receipts must show each change, and the remote controller must keep each
//! worker within its limit. Retries are off so a request cut by the change fails.

use std::{
    collections::{BTreeMap, HashSet},
    future::Future,
    io::{self, Write},
    net::SocketAddr,
    ops::Range,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{body::Bytes, http::StatusCode, routing::post, Router};
use openai_protocol::chat::ChatCompletionResponse;
use serde_json::Value;
use smg_grand_central::{
    engine::WorkerId,
    service::proto::{decision::Outcome, DecisionRecord},
};
use smg_worker::connection::client_factory::worker_client_builder;
use tokio::{
    net::TcpListener,
    sync::{oneshot, watch},
};

use crate::{
    bed::{
        decision_not_kept, gateway_for, Controllers, CountedWorker, Explanations, Gateway, History,
        LoadClient, Programs, Receipt, Replication, Retries,
    },
    load::{Load, MODEL},
    net::loopback,
    replicas::ROOM,
};

/// What happens to one worker of the fleet while the load runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Churn {
    /// A worker registers.
    Joins,
    /// A worker is deregistered at once and its process keeps serving.
    Removed,
    /// A worker is drained until it runs nothing, removed, its process
    /// ended and started again on its address, and it registers again.
    Restarted,
}

/// The controller's limit per worker in both the filter and the admission
/// that queues the remaining requests.
const LIMIT: usize = 4;
/// The fleet at its largest; it starts one short where a worker joins.
const WORKERS: usize = 4;
const GATEWAYS: usize = 2;
/// The fleet answers `LIMIT * WORKERS / HOLD`, 40 a second: the load sends
/// half that, then one and a quarter times it around the change.
const HOLD: Duration = Duration::from_millis(400);
const STEADY_RATE: u32 = 20;
const OVER_RATE: u32 = 50;

const STEADY: usize = 2 * STEADY_RATE as usize;
/// Answers above the fleet's room: two seconds' worth before the change,
/// three after it.
const OVER_BEFORE: usize = 100;
const OVER_AFTER: usize = 150;

/// A queue that holds every request of the backlog.
const HELD: usize = 2000;
const HELD_WAIT_MS: u64 = 60_000;

const CASE: Duration = Duration::from_secs(180);

fn spec_text() -> String {
    format!(
        r#"apiVersion: smg.policy/v1
explain: {{ sample: 1 }}
view:
  max_report_age_ms: 5000
profiles:
  default:
    filter:
      - healthy
      - not-overloaded
      - has-room:
          used: {{ candidate.in_flight: 1 }}
          capacity_per_worker: {LIMIT}
    score: [least-requests]
    pick: best
admissions:
  gate:
    load_limits:
      single:
        - limit: {LIMIT}
          metrics: [{{ name: load.running }}, {{ name: sent.requests }}]
    scheduler:
      mode: enforce
      retry_after_s: {{ min: 1, max: 5 }}
      queues:
        - size: {HELD}
          timeout_ms: {HELD_WAIT_MS}
bindings:
  - match: {{ model: "*" }}
    profile: default
    admission: gate
    overload: {{ enabled: true, shed_when_all_vetoed: false }}
"#
    )
}

/// The join loses no request and the controller respects the joiner's limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_worker_that_joins_under_load_holds_its_limit_from_its_first_request() {
    churned_under_load(Churn::Joins).await;
}

/// The removal cuts none of the worker's requests, and none comes after them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_worker_removed_under_load_finishes_its_requests_and_takes_no_more() {
    churned_under_load(Churn::Removed).await;
}

/// The drain loses no request and the new process serves under the same controller limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_worker_drained_and_restarted_under_load_loses_no_request() {
    churned_under_load(Churn::Restarted).await;
}

async fn churned_under_load(churn: Churn) {
    let case = async {
        let programs = Programs::find().expect("the programs");
        let dir = tempfile::tempdir().expect("a temp dir");
        let log = |name: &str| -> PathBuf { dir.path().join(format!("{name}.log")) };
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, spec_text()).expect("the spec file");

        let controllers = Controllers::start(&spec, Replication::Copying)
            .await
            .expect("the controllers start");
        let mut workers = Vec::with_capacity(WORKERS);
        for n in 0..WORKERS {
            let worker = CountedWorker::start(&programs, HOLD, &log(&format!("worker-{n}")))
                .await
                .expect("a mock worker");
            workers.push(worker);
        }
        let urls: Vec<_> = workers
            .iter()
            .map(|worker| worker.url().to_owned())
            .collect();
        let fleet: Vec<_> = urls.iter().map(String::as_str).collect();
        let mut changing = workers.pop().expect("the worker that changes");
        let staying = &fleet[..workers.len()];
        let first = if churn == Churn::Joins {
            staying
        } else {
            &fleet
        };
        let mut registrations = Vec::with_capacity(WORKERS + 1);
        for (worker, &url) in workers.iter_mut().chain([&mut changing]).zip(first) {
            let (id, at) = controllers
                .register_counted(worker)
                .await
                .expect("a registration");
            registrations.push(Registration::new(url, id, at));
        }
        let ids: Vec<_> = registrations.iter().map(|row| row.id).collect();
        controllers
            .caught_up(&ids)
            .await
            .expect("the standby holds the fleet");
        let mut gateways = Vec::with_capacity(GATEWAYS);
        for n in 0..GATEWAYS {
            let at = controllers.standby_address();
            let gateway = Gateway::start(
                &programs,
                at,
                first,
                Retries::Off,
                &log(&format!("gateway-{n}")),
            )
            .await
            .expect("a gateway");
            gateways.push(gateway);
        }
        let explanations = controllers
            .explanations(&mut gateways)
            .await
            .expect("the gateways keep local picks");
        let addresses: Vec<_> = gateways.iter().map(Gateway::address).collect();
        let run = async |load: Load, next: &AtomicUsize, placements: &Placements| {
            let mut answers = placements.records.subscribe();
            load.until_answered(STEADY).await.expect("the steady load");
            for worker in workers.iter().chain([&changing]) {
                worker.begin_overload();
            }
            let over_from = next.load(Ordering::SeqCst);
            load.set_rate(OVER_RATE);
            load.until_answered(OVER_BEFORE)
                .await
                .expect("the load above the fleet's room");
            let controller_before = until_both(&mut answers, over_from, &registrations)
                .await
                .expect("both gateways use the controller before the change");
            for worker in workers.iter().chain([&changing]) {
                worker.begin_change();
            }

            let mut old_life = None;
            if matches!(churn, Churn::Removed | Churn::Restarted) {
                let drain = churn == Churn::Restarted;
                let row = &registrations[staying.len()];
                let id = row.id;
                // With all slots held, no earlier dispatch to this worker is still on its way.
                let active = placements
                    .until_placed(&changing, row, &registrations, Receipt::Held(LIMIT))
                    .await
                    .expect("a full worker");
                controllers
                    .leave_under_load(&changing, id, drain, active, placements, async |at| {
                        registrations[staying.len()].eligible.end = at;
                        until_both(&mut answers, next.load(Ordering::SeqCst), &registrations)
                            .await
                            .map(|_| ())
                    })
                    .await
                    .expect("a busy worker leaves and empties");
                for gateway in &mut gateways {
                    gateway
                        .until_workers(staying)
                        .await
                        .expect("the gateway drops the worker");
                }
                if drain {
                    let (new, old) = changing
                        .restart(&programs, &log("worker-restarted"), placements)
                        .await
                        .expect("the worker starts again");
                    changing = new;
                    old_life = Some(old);
                }
            }
            if churn != Churn::Removed {
                let (id, at) = controllers
                    .register_counted(&mut changing)
                    .await
                    .expect("the new registration");
                assert!(
                    registrations.iter().all(|row| row.id != id),
                    "a new registration needs a new id"
                );
                let joined = Registration::new(fleet[staying.len()], id, at);
                registrations.push(joined);
                for gateway in &mut gateways {
                    gateway
                        .until_workers(&fleet)
                        .await
                        .expect("the gateway lists the new worker");
                }
                let first = changing.listed(next);
                placements
                    .until_placed(
                        &changing,
                        registrations.last().expect("new registration"),
                        &registrations,
                        Receipt::FirstSince(first),
                    )
                    .await
                    .expect("the registered worker takes a new controller request");
            }
            let after = next.load(Ordering::SeqCst);
            load.until_answered(OVER_AFTER)
                .await
                .expect("the load after the change");
            let controller_after = until_both(&mut answers, after, &registrations)
                .await
                .expect("both gateways use the controller while the load still runs");
            let outcomes = load.stop().await;
            let failed = outcomes.failed();
            assert!(
                failed.is_empty(),
                "{} requests failed with the gateways' retries off: {:?}",
                failed.len(),
                &failed[..failed.len().min(5)]
            );
            assert!(
                outcomes.unnamed(&fleet).is_empty(),
                "every answer names a worker"
            );
            let mut lives = Vec::with_capacity(registrations.len());
            for worker in workers {
                lives.push(
                    worker
                        .finish(placements)
                        .await
                        .expect("the worker's receipts and answers"),
                );
            }
            lives.extend(old_life);
            lives.push(
                changing
                    .finish(placements)
                    .await
                    .expect("the changed worker's receipts and answers"),
            );
            let local = placements.local_requests(&lives, &registrations, outcomes.len());
            check_counters(&gateways, &local, outcomes.len()).await;
            let peaks: Vec<_> = lives
                .iter()
                .zip(&registrations)
                .map(|(life, row)| {
                    life.peaks(&local)
                        .map_err(|e| format!("{} ({}): {e}", row.url, row.id))
                })
                .collect::<Result<_, _>>()
                .expect("each worker receives only the requests its membership permits");

            writeln!(
                io::stdout().lock(),
                "WORKER_CHURN churn={churn:?} requests={} failed={} local={} \
                 controller_before={controller_before:?} controller_after={controller_after:?} \
                 controller_peaks_unpaused_and_overall={peaks:?}",
                outcomes.len(),
                failed.len(),
                local.len(),
            )
            .expect("stdout");
            check_peaks(&peaks).expect("the controller places the load within the limit");
            outcomes.len()
        };
        with_request_ids(addresses, explanations, run).await;
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

// The id links a receipt to /policy/explain. The gateway can cut the body
// after sending a 200, so the client reads the complete chat before reporting success.
fn numbered_chats<F>(
    gateways: Vec<SocketAddr>,
    ids: Arc<AtomicUsize>,
    record: impl Fn(usize, String) -> F + Clone + Send + Sync + 'static,
) -> Router
where
    F: Future<Output = ()> + Send + 'static,
{
    const ROUTED: &str = "x-smg-routed-worker-id";
    const ID: &str = "x-request-id";
    let client = worker_client_builder()
        .no_proxy()
        .build()
        .expect("the gateway client");
    let forward = move |body: Bytes| {
        let number = ids.fetch_add(1, Ordering::SeqCst);
        let gateway = gateways[gateway_for(number, gateways.len())];
        let id = number.to_string();
        let record = record.clone();
        let chat = client
            .post(format!("http://{gateway}/v1/chat/completions"))
            .header(ID, id.as_str())
            .header("content-type", "application/json")
            .body(body);
        async move {
            let answer = chat.send().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
            if answer.status() != StatusCode::OK {
                return Err(answer.status());
            }
            if answer
                .headers()
                .get(ID)
                .is_none_or(|echo| echo != id.as_str())
            {
                return Err(StatusCode::BAD_GATEWAY);
            }
            let worker = answer
                .headers()
                .get(ROUTED)
                .cloned()
                .ok_or(StatusCode::BAD_GATEWAY)?;
            let body = answer.bytes().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
            let chat: ChatCompletionResponse =
                serde_json::from_slice(&body).map_err(|_| StatusCode::BAD_GATEWAY)?;
            if chat.object != "chat.completion"
                || chat.model != MODEL
                || !matches!(chat.choices.as_slice(), [choice]
                    if choice.message.role == "assistant"
                        && choice.message.content.as_deref() == Some("mock")
                        && choice.finish_reason.as_deref() == Some("stop"))
            {
                return Err(StatusCode::BAD_GATEWAY);
            }
            let url = worker
                .to_str()
                .map_err(|_| StatusCode::BAD_GATEWAY)?
                .trim_end_matches('/');
            record(number, url.to_owned()).await;
            Ok(([(ROUTED, worker)], body))
        }
    };
    Router::new().route("/v1/chat/completions", post(forward))
}

async fn with_request_ids(
    gateways: Vec<SocketAddr>,
    explanations: Explanations,
    run: impl AsyncFnOnce(Load, &AtomicUsize, &Placements) -> usize,
) {
    let listener = TcpListener::bind(loopback())
        .await
        .expect("the load listener");
    let address = listener.local_addr().expect("the load address");
    let next = Arc::new(AtomicUsize::new(0));
    let placements = Arc::new(Placements {
        explanations,
        records: watch::Sender::new(Ok(BTreeMap::new())),
    });
    let observed = Arc::clone(&placements);
    let app = numbered_chats(gateways, Arc::clone(&next), move |id, url| {
        let observed = Arc::clone(&observed);
        async move {
            observed.record(id, url).await;
        }
    });
    let (stop, stopped) = oneshot::channel();
    let serve = async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stopped.await;
            })
            .await
    };
    let exercise = async {
        let answered = run(Load::start(vec![address], STEADY_RATE), &next, &placements).await;
        stop.send(()).expect("the load listener");
        answered
    };
    let (answered, served) = tokio::join!(exercise, serve);
    served.expect("the numbered load");
    assert_eq!(
        next.load(Ordering::SeqCst),
        answered,
        "every numbered request has an answer"
    );
}

struct Registration<'a> {
    url: &'a str,
    id: u64,
    eligible: Range<i64>,
}

impl<'a> Registration<'a> {
    fn new(url: &'a str, id: u64, published: i64) -> Self {
        Self {
            url,
            id,
            eligible: published..i64::MAX,
        }
    }
}

#[derive(Debug)]
struct ControllerPick {
    at_micros: i64,
    targets: Vec<u64>,
}

impl ControllerPick {
    fn from_record(record: DecisionRecord) -> Result<Self, String> {
        let at_micros = record.at_unix_micros;
        match record.decision.and_then(|decision| decision.outcome) {
            Some(Outcome::Pick(pick)) if at_micros > 0 && !pick.targets.is_empty() => Ok(Self {
                at_micros,
                targets: pick.targets.iter().map(|target| target.id).collect(),
            }),
            other => Err(format!(
                "expected a dated controller pick, got {other:?} at {at_micros}"
            )),
        }
    }
}

fn local_pick(status: u16, page: &Value, url: &str) -> Result<Option<i64>, String> {
    if decision_not_kept(status, page) {
        return Ok(None);
    }
    // The gateway can skip a target it cannot use. Only the id survives removal from its view.
    let worker = WorkerId::from_address(url);
    let targets = page["decision"]["pick"]["targets"].as_array();
    if status == 200
        && targets.is_some_and(|targets| {
            targets.iter().any(|target| {
                target["id"]
                    .as_str()
                    .and_then(|id| id.parse().ok())
                    .map(WorkerId)
                    == Some(worker)
            })
        })
    {
        return page["at_unix_micros"]
            .as_str()
            .and_then(|time| time.parse::<i64>().ok())
            .filter(|time| *time > 0)
            .map(Some)
            .ok_or_else(|| format!("undated local pick for {url}: {page}"));
    }
    Err(format!("unexpected explanation for {url}: {status} {page}"))
}

struct Placement {
    url: String,
    local_at: Option<i64>,
    controller: Option<ControllerPick>,
}

impl Placement {
    // Admission can delay a pick across a membership change. Check every controller
    // target at decision time, including alternatives the gateway never dispatches.
    fn by_controller(
        &self,
        id: usize,
        served: &Registration<'_>,
        registrations: &[Registration<'_>],
    ) -> Result<bool, String> {
        if let Some(pick) = &self.controller {
            for &target in &pick.targets {
                if !registrations
                    .iter()
                    .any(|row| row.id == target && row.eligible.contains(&pick.at_micros))
                {
                    return Err(format!(
                        "controller named ineligible worker {target} for request {id} at {}",
                        pick.at_micros
                    ));
                }
            }
        }
        if self.url != served.url {
            return Err(format!(
                "request {id} answered by {}, received at {}",
                self.url, served.url
            ));
        }
        if let Some(at) = self.local_at {
            if at < served.eligible.start {
                return Err(format!(
                    "request {id} placed locally at {at} before registration of {} at {}",
                    served.id, served.eligible.start
                ));
            }
            return Ok(false);
        }
        if self
            .controller
            .as_ref()
            .is_some_and(|pick| pick.targets.contains(&served.id))
        {
            return Ok(true);
        }
        Err(format!(
            "request {id} reached {} outside controller pick {:?}",
            served.id, self.controller
        ))
    }
}

type Answers = Result<BTreeMap<usize, Placement>, String>;

struct Placements {
    explanations: Explanations,
    records: watch::Sender<Answers>,
}

impl LoadClient for Placements {
    fn gateway(&self, request: usize) -> &str {
        self.explanations.gateway(request)
    }

    fn received(&self, request: usize, worker: &str) -> bool {
        self.records
            .borrow()
            .as_ref()
            .expect("the gateway and controller decisions")
            .get(&request)
            .is_some_and(|pick| pick.url == worker)
    }
}

impl Placements {
    async fn read(&self, id: usize, url: String) -> Result<Placement, String> {
        let ((status, page), record) = tokio::try_join!(
            self.explanations.local(id),
            self.explanations.controller(id)
        )?;
        let local_at =
            local_pick(status, &page, &url).map_err(|error| format!("request {id}: {error}"))?;
        Ok(Placement {
            url,
            local_at,
            controller: record
                .map(ControllerPick::from_record)
                .transpose()
                .map_err(|error| format!("request {id}: {error}"))?,
        })
    }

    async fn until_placed(
        &self,
        worker: &CountedWorker,
        registration: &Registration<'_>,
        registrations: &[Registration<'_>],
        receipt: Receipt,
    ) -> Result<usize, String> {
        worker
            .until_placed(receipt, async |id| {
                self.read(id, worker.url().to_owned()).await?.by_controller(
                    id,
                    registration,
                    registrations,
                )
            })
            .await
    }

    // Read both samples at the answer, before later traffic can evict them.
    async fn record(&self, id: usize, url: String) {
        let pick = self.read(id, url).await;
        self.records.send_modify(|records| {
            if let Ok(picks) = records {
                match pick {
                    Ok(pick) => {
                        picks.insert(id, pick);
                    }
                    Err(error) => *records = Err(error),
                }
            }
        });
    }

    fn local_requests(
        &self,
        lives: &[History],
        registrations: &[Registration<'_>],
        answered: usize,
    ) -> HashSet<usize> {
        let records = self.records.borrow();
        let picks = records
            .as_ref()
            .expect("the gateway and controller decisions");
        let mut seen = vec![false; answered];
        let mut local = HashSet::new();
        assert_eq!(
            lives.len(),
            registrations.len(),
            "one history per registration"
        );
        assert_eq!(picks.len(), answered, "one placement per answer");
        for (life, worker) in lives.iter().zip(registrations) {
            for id in life.request_ids() {
                assert!(!seen[id], "two receipts for request {id}");
                seen[id] = true;
                let pick = &picks[&id];
                let remote = pick
                    .by_controller(id, worker, registrations)
                    .expect("the controller names a live worker");
                if !remote {
                    local.insert(id);
                }
            }
        }
        assert!(
            seen.iter().all(|received| *received),
            "one receipt per successful answer"
        );
        local
    }
}

// An answer proves controller use only if the request started and finished in this phase.
async fn until_both(
    answers: &mut watch::Receiver<Answers>,
    first: usize,
    registrations: &[Registration<'_>],
) -> Result<[u64; GATEWAYS], String> {
    let mut counts = [0; GATEWAYS];
    let ready = async {
        loop {
            {
                let records = answers.borrow_and_update();
                counts = controller_counts(
                    records.as_ref().map_err(Clone::clone)?,
                    first,
                    registrations,
                )?;
            }
            if !counts.contains(&0) {
                return Ok(counts);
            }
            answers.changed().await.map_err(|error| error.to_string())?;
        }
    };
    tokio::time::timeout(ROOM, ready).await.map_err(|_| {
        format!("both gateways need controller answers from request {first}, got {counts:?}")
    })?
}

fn controller_counts(
    picks: &BTreeMap<usize, Placement>,
    first: usize,
    registrations: &[Registration<'_>],
) -> Result<[u64; GATEWAYS], String> {
    let mut counts = [0; GATEWAYS];
    for (&id, pick) in picks.range(first..) {
        let worker = registrations
            .iter()
            .rev()
            .find(|row| row.url == pick.url)
            .ok_or_else(|| format!("request {id} reached unknown worker {}", pick.url))?;
        if pick.by_controller(id, worker, registrations)? {
            counts[gateway_for(id, GATEWAYS)] += 1;
        }
    }
    Ok(counts)
}

async fn check_counters(gateways: &[Gateway], local: &HashSet<usize>, answered: usize) {
    let mut counts = [0u64; GATEWAYS];
    let mut controller = [0u64; GATEWAYS];
    for id in 0..answered {
        let gateway = gateway_for(id, GATEWAYS);
        if local.contains(&id) {
            counts[gateway] += 1;
        } else {
            controller[gateway] += 1;
        }
    }
    for (n, gateway) in gateways.iter().enumerate() {
        let total = gateway.decisions().await.expect("a gateway's metrics");
        assert_eq!(
            (counts[n], controller[n]),
            (total.alone(), total.by_controller()),
            "gateway {n}'s local and controller picks match its counters"
        );
    }
}

fn check_peaks(peaks: &[(usize, usize)]) -> Result<(), String> {
    if peaks.iter().any(|&(_, remote)| remote > LIMIT) {
        return Err(format!(
            "a worker holds more than {LIMIT} controller picks: {peaks:?}"
        ));
    }
    if !peaks.iter().any(|&(unpaused, _)| unpaused >= LIMIT) {
        return Err(format!(
            "some worker reaches {LIMIT} controller requests under unpaused overload: {peaks:?}"
        ));
    }
    Ok(())
}

fn decision(at_micros: i64, targets: &[u64]) -> DecisionRecord {
    use smg_grand_central::service::proto::{Decision, Pick, Target};

    let mut pick = Pick::default();
    for &id in targets {
        let mut target = Target::default();
        target.id = id;
        pick.targets.push(target);
    }
    let mut decided = Decision::default();
    decided.outcome = Some(Outcome::Pick(pick));
    let mut record = DecisionRecord::default();
    record.at_unix_micros = at_micros;
    record.decision = Some(decided);
    record
}

fn placement(url: &str, local: bool, at_micros: i64, targets: &[u64]) -> Placement {
    Placement {
        url: url.to_owned(),
        local_at: local.then_some(at_micros),
        controller: (!targets.is_empty()).then(|| {
            ControllerPick::from_record(decision(at_micros, targets)).expect("a controller pick")
        }),
    }
}

#[test]
fn a_local_pick_must_name_the_worker_on_the_receipt() {
    use serde_json::json;
    use smg_grand_central::engine::fingerprint;

    let url = "http://127.0.0.1:12345";
    let id = fingerprint(url.as_bytes());
    let undated = json!({"decision": {"pick": {"targets": [{"id": id.to_string()}]}}});
    let picked = json!({"at_unix_micros": "123", "decision": undated["decision"]});
    let alternate = json!({"at_unix_micros": "124", "decision": {"pick": {"targets": [
        {"id": "7"}, {"id": id.to_string()}
    ]}}});
    let empty = json!({"decision": {"pick": {"targets": []}}});
    let missing = json!({"code": "DECISION_NOT_KEPT"});
    let disabled = json!({"code": "EXPLAIN_SAMPLE_OFF"});
    for (status, page, worker, expected) in [
        (200, &undated, url, None),
        (200, &picked, url, Some(Some(123))),
        (200, &alternate, url, Some(Some(124))),
        (200, &alternate, "http://127.0.0.1:23456", None),
        (200, &empty, url, None),
        (200, &picked, "http://127.0.0.1:23456", None),
        (404, &missing, url, Some(None)),
        (404, &disabled, url, None),
        (200, &missing, url, None),
        (503, &missing, url, None),
    ] {
        assert_eq!(local_pick(status, page, worker).ok(), expected, "{page}");
    }
}

#[test]
fn a_controller_record_needs_a_decision_time_and_targets() {
    for record in [
        decision(0, &[7]),
        decision(-1, &[7]),
        decision(1, &[]),
        DecisionRecord::default(),
    ] {
        assert!(ControllerPick::from_record(record).is_err());
    }
}

#[test]
fn a_receipt_proves_a_controller_pick_only_on_the_named_registration() {
    let rows = [
        Registration::new("worker", 7, 1),
        Registration::new("another", 8, 1),
    ];
    for (local, targets, expected) in [
        (false, vec![7], Some(true)),
        (false, vec![8, 7], Some(true)),
        (false, vec![8], None),
        (false, vec![], None),
        (true, vec![], Some(false)),
        (true, vec![7], Some(false)),
    ] {
        let pick = placement("worker", local, 1, &targets);
        assert_eq!(pick.by_controller(1, &rows[0], &rows).ok(), expected);
    }
}

#[test]
fn every_controller_target_must_be_eligible_at_the_pick_even_before_a_fallback() {
    let mut old = Registration::new("same", 7, 1);
    old.eligible.end = 100;
    let rows = [
        old,
        Registration::new("a", 8, 1),
        Registration::new("b", 9, 1),
        Registration::new("same", 10, 101),
    ];
    for (case, at, local, targets, served, expected) in [
        ("earlier pick", 99, false, vec![7], 7, true),
        ("earlier fallback", 99, true, vec![7], 8, true),
        ("earlier unused alternate", 99, false, vec![8, 7], 8, true),
        ("at the write", 100, false, vec![8, 7], 8, false),
        (
            "queued then stale alternate",
            101,
            false,
            vec![8, 7],
            8,
            false,
        ),
        ("queued then fallback", 101, true, vec![8, 7], 9, false),
        ("last of four", 101, false, vec![8, 9, 10, 7], 8, false),
        ("stale pick", 101, false, vec![7], 7, false),
        ("fallback to survivor", 101, true, vec![7], 8, false),
        (
            "unknown alternate at stop",
            101,
            false,
            vec![8, 11],
            8,
            false,
        ),
        ("unknown before fallback", 101, true, vec![11, 8], 9, false),
        ("unknown before departure", 99, false, vec![8, 11], 8, false),
        ("future alternate", 99, false, vec![8, 10], 8, false),
        ("during restart", 100, false, vec![10], 10, false),
        ("survivor", 101, false, vec![8], 8, true),
        ("surviving alternate", 101, false, vec![8, 9], 9, true),
        ("replacement", 101, false, vec![10], 10, true),
        ("old id at the same URL", 101, false, vec![7], 10, false),
        ("other receipt", 101, false, vec![8], 9, false),
        ("missing pick", 101, false, vec![], 8, false),
        ("gateway alone", 101, true, vec![], 8, true),
        ("local after a live pick", 101, true, vec![8], 9, true),
    ] {
        let worker = rows.iter().find(|row| row.id == served).expect("a receipt");
        let pick = placement(worker.url, local, at, &targets);
        for id in [0, 1_000] {
            assert_eq!(
                pick.by_controller(id, worker, &rows).is_ok(),
                expected,
                "{case}, request {id}"
            );
        }
    }
}

#[test]
fn a_local_dispatch_to_the_reused_address_must_follow_publication() {
    let replacement = Registration::new("same", 10, 101);
    for (at, expected) in [(99, false), (100, false), (101, true), (102, true)] {
        let picked = placement("same", true, at, &[]);
        let result = picked.by_controller(2, &replacement, std::slice::from_ref(&replacement));
        assert_eq!(
            result == Ok(false),
            expected,
            "local decision at {at}: {result:?}"
        );
    }
}

#[test]
fn fresh_controller_picks_on_survivors_are_required_while_draining() {
    let mut old = Registration::new("old", 7, 1);
    old.eligible.end = 100;
    let live = &[
        old,
        Registration::new("a", 8, 1),
        Registration::new("b", 9, 1),
    ];
    for (case, url, local, targets, expected) in [
        ("one local", "b", true, vec![9], Some([1, 0])),
        ("local only", "old", true, vec![], Some([1, 0])),
        ("one draining", "old", false, vec![7], None),
        ("stale alternate", "a", false, vec![8, 7], None),
        ("stale then local", "b", true, vec![8, 7], None),
        ("wrong registration", "a", false, vec![9], None),
        ("no pick", "a", false, vec![], None),
        ("both fresh", "b", false, vec![9], Some([1, 1])),
        ("live alternate", "b", false, vec![8, 9], Some([1, 1])),
    ] {
        let picks = BTreeMap::from([
            (4, placement("a", false, 100, &[8])),
            (5, placement(url, local, 101, &targets)),
        ]);
        assert_eq!(controller_counts(&picks, 4, live).ok(), expected, "{case}");
    }
}

#[test]
fn answers_while_stopping_cannot_prove_controller_use_under_load() {
    let first = 4;
    for (case, completed_under_load, expected) in [
        ("no answers", vec![], [0, 0]),
        ("only old answers", vec![2, 3], [0, 0]),
        ("second gateway still queued", vec![4, 5, 6], [2, 0]),
        ("first gateway still queued", vec![5, 7], [0, 1]),
        ("out of order", vec![7, 4], [1, 1]),
        ("all answered", vec![4, 5, 6, 7], [2, 1]),
    ] {
        let answers = completed_under_load
            .into_iter()
            .map(|id| (id, placement("a", id == 5, 100, &[8])))
            .collect();
        let counts = controller_counts(&answers, first, &[Registration::new("a", 8, 1)])
            .expect("live picks");
        assert_eq!(counts, expected, "{case}");
    }
}

#[tokio::test(start_paused = true)]
async fn both_gateways_need_controller_placements_for_requests_sent_after_the_change() {
    let live = &[Registration::new("a", 8, 1)];
    for (case, local, later, expected) in [
        ("both already answered", vec![], vec![], [2, 2]),
        ("first still local", vec![4, 6], vec![8], [1, 2]),
        ("second still local", vec![5, 7], vec![9], [2, 1]),
        ("both still local", vec![4, 5, 6, 7], vec![9, 8], [1, 1]),
        ("earlier local placement", vec![3], vec![], [2, 2]),
    ] {
        let picks = (0..8)
            .map(|id| (id, placement("a", local.contains(&id), 100, &[8])))
            .collect();
        let (records, mut answers) = watch::channel::<Answers>(Ok(picks));
        let more = async {
            records.send_modify(|records| {
                let picks = records.as_mut().expect("completed answers");
                for id in later {
                    picks.insert(id, placement("a", false, 101, &[8]));
                }
            });
        };
        let (observed, ()) = tokio::join!(biased; until_both(&mut answers, 4, live), more);
        assert_eq!(observed, Ok(expected), "{case}");
    }
}

#[test]
fn unpaused_load_must_reach_the_controller_limit_and_no_load_may_exceed_it() {
    for (case, peaks, expected) in [
        ("at the limit", [(4, 4), (3, 3)], true),
        ("only held replies reach four", [(3, 4), (3, 4)], false),
        ("a later excess", [(4, 4), (3, 5)], false),
        ("below the limit", [(3, 3), (3, 3)], false),
    ] {
        assert_eq!(check_peaks(&peaks).is_ok(), expected, "{case}");
    }
}

#[tokio::test]
async fn only_a_complete_chat_from_the_gateway_counts_as_an_answer() -> io::Result<()> {
    use axum::{
        body::{to_bytes, Body},
        http::Request,
    };
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tower::ServiceExt;

    let chat = r#"{"id":"chatcmpl-mock","object":"chat.completion","created":0,"model":"mock-model",
        "choices":[{"index":0,"message":{"role":"assistant","content":"mock"},"finish_reason":"stop"}]}"#;
    let sized = |body: &str| format!("Content-Length: {}\r\n\r\n{body}", body.len());
    let chunk = format!(
        "Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{chat}\r\n",
        chat.len()
    );
    for (case, id, reply, valid) in [
        ("whole", 42, sized(chat), true),
        ("chunked", 42, format!("{chunk}0\r\n\r\n"), true),
        ("another request", 43, sized(chat), false),
        (
            "headers alone",
            42,
            "Content-Length: 7\r\n\r\n".to_owned(),
            false,
        ),
        (
            "short frame",
            42,
            format!("Content-Length: {}\r\n\r\n{chat}", chat.len() + 1),
            false,
        ),
        ("last chunk missing", 42, chunk, false),
        ("cut JSON", 42, sized(&chat[..chat.len() - 1]), false),
        ("other JSON", 42, sized("{}"), false),
        (
            "unfinished choice",
            42,
            sized(&chat.replace("\"stop\"", "null")),
            false,
        ),
        (
            "wrong answer",
            42,
            sized(&chat.replace("\"mock\"", "\"other\"")),
            false,
        ),
    ] {
        let listener = TcpListener::bind(loopback()).await?;
        let delivered = Arc::new(AtomicUsize::new(0));
        let received = Arc::clone(&delivered);
        let route = numbered_chats(
            vec![listener.local_addr()?],
            Arc::new(AtomicUsize::new(42)),
            move |id, url| {
                let received = Arc::clone(&received);
                async move {
                    assert_eq!(id, 42);
                    assert_eq!(url, "worker");
                    received.fetch_add(1, Ordering::SeqCst);
                }
            },
        );
        let request = Request::post("/v1/chat/completions")
            .body(Body::from("hello"))
            .expect("a chat request");
        let serve = async {
            let (socket, _) = listener.accept().await?;
            let mut sent = BufReader::new(socket);
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert_ne!(sent.read_line(&mut head).await?, 0);
            }
            assert!(head.to_ascii_lowercase().contains("x-request-id: 42\r\n"));
            let mut body = [0; 5];
            sent.read_exact(&mut body).await?;
            assert_eq!(&body, b"hello");
            let response = format!(
                "HTTP/1.1 200 OK\r\nx-smg-routed-worker-id: worker\r\n\
                 x-request-id: {id}\r\nConnection: close\r\n{reply}"
            );
            sent.get_mut().write_all(response.as_bytes()).await
        };
        let (answer, sent) =
            tokio::time::timeout(ROOM, async { tokio::join!(route.oneshot(request), serve) })
                .await
                .expect("the gateway closed the connection");
        sent?;
        let answer = answer.expect("the load's answer");
        assert_eq!(answer.status() == StatusCode::OK, valid, "{case}");
        assert_eq!(
            delivered.load(Ordering::SeqCst),
            usize::from(valid),
            "{case}"
        );
        if valid {
            assert_eq!(answer.headers()["x-smg-routed-worker-id"], "worker");
            let body = to_bytes(answer.into_body(), 1024)
                .await
                .expect("a chat body");
            assert_eq!(body, chat);
        }
    }
    Ok(())
}
