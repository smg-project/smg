//! The controller opens its own stream of worker cache events and indexes stored blocks.
//! In the binding test it uses that index to estimate uncached tokens for gRPC generations.
//! A holder table can stay current for up to a second, so a lookup may miss a new entry.

use smg_grand_central::{engine::WorkerId, store::Signals, worker_host::KvTables};
use smg_worker::identity::basic::RuntimeType;

use super::*;
use crate::routers::grpc::{mode::Mode, router::GrpcRouter};

mod left_to_prefill;

/// Tokens per block. The mock must match the gateway's frame when the spec omits the size.
const BLOCK: usize = 16;
/// Tokens in the cached prefix.
const HELD: usize = 4 * BLOCK;
/// Minimum uncached tokens for the first binding.
const BOUND: usize = 2 * BLOCK;

/// The realistic mock stores computed prompt blocks and streams cache events over gRPC.
/// It produces one output token by default.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn caching_engine() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let port = listener.local_addr().expect("the port's address").port();
    let config = mock_worker::config::Config {
        admin_port: None,
        host: "127.0.0.1".to_owned(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        zmq_count: 0,
        model_id: MODEL.to_owned(),
        tokenizer_path: MODEL.to_owned(),
        output_tokens: 1,
        realistic: true,
        ..mock_worker::config::Config::default()
    };
    mock_worker::overrides::fresh_for_port(port);
    tokio::spawn(mock_worker::grpc::serve_with_listener(
        Arc::new(config),
        listener,
    ));
    format!("grpc://127.0.0.1:{port}")
}

/// `signals.events` makes the controller index this row and open the engine's cache-event
/// stream. Mark the row ready as registration would, with probes off.
fn tell_heard(store: &MemoryStore, holder: &Objects<worker_host::Members>, url: &str) -> WorkerId {
    let stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        engine_kind: RuntimeType::TokenSpeed.as_str().to_owned(),
        kv_block_size: u32::try_from(BLOCK).ok(),
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let told = holder.upsert(store, stated, Registrant::Control);
    let id = told.expect("the controller's store takes the row").id();
    let revision = holder.read_row(id).expect("the row stands").revision;
    holder.connect_row(store, id, revision);
    id
}

/// The controller's view of one worker and the gateway's regular gRPC router.
struct Heard {
    /// Controller metrics.
    admin: SocketAddr,
    /// The test reads leases by name as the operator on this listener.
    control: SocketAddr,
    tables: Arc<KvTables>,
    row: WorkerId,
    router: GrpcRouter,
}

/// In `decided_so`, the first counter must rise and the second must stay unchanged.
type Counted<'a> = (&'a [&'a str], &'a [&'a str]);

impl Heard {
    /// Two equal block counts 100 ms apart are the test's signal that earlier events have arrived.
    async fn indexed(&self) -> usize {
        loop {
            let blocks = self.tables.indexed_blocks(self.row, 0);
            tokio::time::sleep(Duration::from_millis(100)).await;
            if self.tables.indexed_blocks(self.row, 0) == blocks {
                break blocks;
            }
        }
    }

    async fn generated(&self, prompt: &[u32]) {
        self.generated_writing(prompt, None).await;
    }

    /// The engine writes one token per pass, so a long answer keeps the request in flight.
    async fn generated_writing(&self, prompt: &[u32], tokens: Option<u32>) {
        let mut written = serde_json::json!({ "model": MODEL, "input_ids": prompt });
        if let Some(tokens) = tokens {
            written["sampling_params"] = serde_json::json!({ "max_new_tokens": tokens });
        }
        let generation: GenerateRequest =
            serde_json::from_value(written).expect("a generate request");
        let tenant = RouteRequestMeta::new(TenantKey::new("auth:acme"));
        let router = &self.router;
        let answer = router
            .route_generate(None, &tenant, generation, MODEL)
            .await;
        let status = answer.status();
        let read = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
        read.expect("the answer is read to its end");
        assert_eq!(status, StatusCode::OK, "a prompt of {} ids", prompt.len());
    }

    async fn metrics(&self) -> String {
        let client = crate::server::http_client_builder().no_proxy().build();
        let page = client
            .expect("a client")
            .get(format!("http://{}/metrics", self.admin));
        let page = page.send().await.expect("the admin listener answers");
        page.text().await.expect("the page's text")
    }

    async fn counted(&self, family: &str, labels: &[&str]) -> u64 {
        let page = self.metrics().await;
        let held = |row: &&str| labels.iter().all(|label| row.contains(*label));
        let rows = page
            .lines()
            .filter(|row| row.starts_with(family))
            .filter(held);
        let count = |row: &str| -> u64 {
            let count = row.rsplit(' ').next().and_then(|count| count.parse().ok());
            count.expect("a series row ends in its count")
        };
        rows.map(count).sum()
    }

    /// The prompt must add its whole blocks to the controller's existing index.
    async fn stored(&self, prompt: &[u32]) {
        let held = self.indexed().await;
        let blocks = prompt.len() / BLOCK;
        self.generated(prompt).await;
        let learned = async {
            while self.tables.indexed_blocks(self.row, 0) < held + blocks {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        let learned = tokio::time::timeout(WITHIN, learned).await;
        let indexed = self.tables.indexed_blocks(self.row, 0);
        assert!(
            learned.is_ok(),
            "the controller's index learns the prompt's {blocks} blocks: {indexed} beside {held}"
        );
    }

    /// The gateway decides locally if the controller answers late. Treat unchanged
    /// controller counters as a local decision and retry with another prompt.
    async fn decided_so(
        &self,
        family: &str,
        counted: Counted<'_>,
        fresh: impl Fn(u32) -> Vec<u32>,
    ) {
        let (so, otherwise) = counted;
        for try_ in 0..8 {
            let before = (
                self.counted(family, so).await,
                self.counted(family, otherwise).await,
            );
            self.generated(&fresh(try_)).await;
            let moved = self.counted(family, otherwise).await;
            assert_eq!(moved, before.1, "decided otherwise: {otherwise:?}");
            if self.counted(family, so).await > before.0 {
                return;
            }
        }
        panic!("every try came late: the gateway's own engine decided each behind the route's wait")
    }

    /// Retry the same prompt here because the holder table may still show no match.
    async fn decided_at_last(&self, family: &str, so: &[&str], prompt: &[u32]) {
        let before = self.counted(family, so).await;
        let read = async {
            loop {
                self.generated(prompt).await;
                if self.counted(family, so).await > before {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        };
        let read = tokio::time::timeout(WITHIN, read).await;
        assert!(read.is_ok(), "the held prompt is read as held: {so:?}");
    }
}

async fn beside_a_controller_that_hears<Case, Read>(spec: PolicySpec, case: Case) -> Read::Output
where
    Case: FnOnce(Heard) -> Read,
    Read: std::future::Future,
{
    let (mut controller, [address, admin], _file) = controller_limiting(&spec).await;
    controller
        .identity_as_told("control")
        .expect("a listener of the configuration");
    let control = controller.addresses().of(Scope::Control);
    let control = control.expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let tables = controller.kv_tables();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let read = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let url = caching_engine().await;
        let row = tell_heard(&store, &holder, &url);
        let (app, _http) = gateway_under_the_limit(address, &url).await;
        let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> =
            Arc::new(llm_tokenizer::mock::MockTokenizer::new());
        let loaded =
            app.tokenizer_registry
                .load(MODEL, MODEL, "mock", || async move { Ok(tokenizer) });
        loaded.await.expect("the model's tokenizer");
        let router = GrpcRouter::new(&app, Mode::Regular).expect("the gRPC router");
        let heard = Heard {
            admin,
            control,
            tables,
            row,
            router,
        };
        let read = case(heard).await;
        stop.send(()).expect("the controller still serves");
        read
    };
    let (served, read) = tokio::join!(served, read);
    served.expect("the controller stops clean");
    read
}

/// Each id must be a token in the mock tokenizer.
fn held_with(tail: u32, more: usize) -> Vec<u32> {
    let mut prompt = vec![1; HELD];
    prompt.resize(HELD + more, tail);
    prompt
}

/// Pass labels for estimates at or above `BOUND` first, then for those below it.
/// The one-block and two-block tails must share no block beyond the cached prefix.
async fn by_the_part_its_worker_does_not_hold(heard: Heard, family: &str, counted: Counted<'_>) {
    let (over, under) = counted;
    let unheld = |try_: u32| vec![2 + try_; HELD];
    heard.decided_so(family, (over, under), unheld).await;

    let held = held_with(1, 0);
    heard.stored(&held).await;
    heard.decided_at_last(family, under, &held).await;
    let one_more = |try_: u32| held_with(2 + try_ % 4, BLOCK);
    heard.decided_so(family, (under, over), one_more).await;
    // With four ids left, vary the second token too after four tries. Reusing a computed
    // prompt would make the whole prompt a cache hit and move the `under` counter.
    let two_more = |try_: u32| {
        let mut prompt = held_with(6 + try_ % 4, BOUND);
        prompt[HELD + 1] = 6 + try_ / 4;
        prompt
    };
    heard.decided_so(family, (over, under), two_more).await;
}

/// The count-only limits reveal which binding matched without refusing requests.
fn told_apart_by_the_estimate() -> PolicySpec {
    let counting = r#"{"rate_limits":
        [{"by":"admission","requests_per_minute":100000,"mode":"count-only"}]}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"cold":{counting},"warm":{counting}}},
            "bindings":[
                {{"match":{{"model":"*","uncached_tokens":{{"min":{BOUND}}}}},
                  "profile":"p","admission":"cold"}},
                {{"match":{{"model":"*"}},"profile":"p","admission":"warm"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

#[tokio::test]
async fn a_controller_takes_a_grpc_generation_by_the_binding_its_estimate_finds() {
    let family = "smg_policy_admission_rate_limit_requests_total{";
    let cold: &[&str] = &[r#"admission="cold""#, r#"result="passed""#];
    let warm: &[&str] = &[r#"admission="warm""#, r#"result="passed""#];
    let case = |heard| by_the_part_its_worker_does_not_hold(heard, family, (cold, warm));
    let spec = told_apart_by_the_estimate();
    Box::pin(beside_a_controller_that_hears(spec, case)).await;
}
