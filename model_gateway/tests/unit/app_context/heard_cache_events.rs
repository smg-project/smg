//! What a controller makes of a prompt that one of its workers holds, for
//! the generations of a gateway's regular gRPC router. The controller hears
//! the worker's cache events over a stream of its own, and its index learns
//! the blocks that the worker stored. A binding that matches by a request's
//! estimated uncached tokens then takes a generation by the part of its
//! prompt that the worker does not hold.

use smg_grand_central::{engine::WorkerId, store::Signals, worker_host::KvTables};
use smg_worker::identity::basic::RuntimeType;

use super::*;
use crate::routers::grpc::{mode::Mode, router::GrpcRouter};

mod left_to_prefill;

/// The tokens of a cache block: the mock engine's, and the size that a
/// gateway's frame states under a spec that names none.
const BLOCK: usize = 16;
/// The tokens of the prompt that the case's worker comes to hold: four
/// blocks.
const HELD: usize = 4 * BLOCK;
/// The uncached tokens from which the case's first binding takes a
/// request: two blocks.
const BOUND: usize = 2 * BLOCK;

/// A mock engine that keeps a prefix cache and serves its cache events over
/// gRPC: `test_engine::mock_engine` in its realistic form. It stores the
/// blocks of each prompt it computes, sixteen tokens a block, and writes one
/// token of output. Its address is the one a gateway dials a gRPC worker at.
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
    // A port an earlier case's engine served on keeps that engine's
    // overrides; this engine starts from fresh ones.
    mock_worker::overrides::fresh_for_port(port);
    tokio::spawn(mock_worker::grpc::serve_with_listener(
        Arc::new(config),
        listener,
    ));
    format!("grpc://127.0.0.1:{port}")
}

/// Tells the controller the engine at `url` as a single worker of [`MODEL`]
/// over the gRPC wire whose row asks for its cache events, and makes the
/// row ready there as a registration makes one. Nobody probes it. The
/// controller's own feed opens the engine's stream of events for such a
/// row. Answers the row's id.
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

/// A controller that hears the cache events of its one worker, as a case
/// reads it, and the regular gRPC router of the gateway under it.
struct Heard {
    /// The controller's admin listener, whose page tells the series its
    /// engine keeps.
    admin: SocketAddr,
    /// The controller's control listener, where its operator reads the
    /// leases it holds.
    control: SocketAddr,
    /// The controller's tables of cache events, which a case reads alone.
    tables: Arc<KvTables>,
    /// The controller's row of the worker.
    row: WorkerId,
    router: GrpcRouter,
}

/// The labels of a series row that a case counts, and those of the row it
/// must not move.
type Counted<'a> = (&'a [&'a str], &'a [&'a str]);

impl Heard {
    /// The blocks that the controller's index holds for the worker, once
    /// two reads a tenth of a second apart agree: the events of the prompts
    /// generated so far are in.
    async fn indexed(&self) -> usize {
        loop {
            let blocks = self.tables.indexed_blocks(self.row, 0);
            tokio::time::sleep(Duration::from_millis(100)).await;
            if self.tables.indexed_blocks(self.row, 0) == blocks {
                break blocks;
            }
        }
    }

    /// One generation of `prompt`, a prompt of token ids, through the
    /// gateway's router, read to its end: every generation is answered 200,
    /// whoever decided it. The engine writes one token of output.
    async fn generated(&self, prompt: &[u32]) {
        self.generated_writing(prompt, None).await;
    }

    /// [`Self::generated`], whose request asks for `tokens` tokens of
    /// output where it states them. The engine writes them one a pass, so a
    /// long answer keeps its request in flight while a case asks others.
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

    /// One read of the controller's admin page: the sum of the rows of the
    /// series family `family` that hold every label of `labels`.
    async fn counted(&self, family: &str, labels: &[&str]) -> u64 {
        let client = crate::server::http_client_builder().no_proxy().build();
        let page = client
            .expect("a client")
            .get(format!("http://{}/metrics", self.admin));
        let page = page.send().await.expect("the admin listener answers");
        let page = page.text().await.expect("the page's text");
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

    /// Generates `prompt` and waits until the controller's index holds its
    /// whole blocks beside the ones it held: the engine stored them, and
    /// the controller heard the events.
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

    /// Generates the prompts that `fresh` makes, one a try, until the
    /// controller's page counts one more request under the first labels of
    /// `counted`, in the family `family`: the controller decided that try
    /// so. A try that it counts under the other labels fails the case. A
    /// request whose answer came behind the route's wait is decided by the
    /// gateway's own engine, and the controller counts nothing of it: the
    /// next try is another prompt of `fresh`. Eight tries that the
    /// controller decided none of fail the case.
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

    /// Generates `prompt` again and again until the controller's page
    /// counts one more request under `so`, in the family `family`,
    /// [`WITHIN`] at the most. The controller's engine reads a list's
    /// holders off a table that stands for a second, so a prompt that the
    /// index just learned may be read as held nowhere once more.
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

/// Serves a controller under `spec`, tells it a mock engine whose cache
/// events it hears ([`caching_engine`], [`tell_heard`]), runs `case` beside
/// it over the gRPC router of a gateway under it, and stops it: what `case`
/// answered. The gateway decodes an answer by the mock tokenizer.
async fn beside_a_controller_that_hears<Case, Read>(spec: PolicySpec, case: Case) -> Read::Output
where
    Case: FnOnce(Heard) -> Read,
    Read: std::future::Future,
{
    let (mut controller, [address, admin], _file) = controller_limiting(&spec).await;
    // A case reads the controller's leases as its operator does, by name.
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

/// The prompt that the case's worker comes to hold: [`HELD`] tokens of the
/// id 1, with `more` tokens of the id `tail` behind them. Each id is a
/// token of the case's tokenizer.
fn held_with(tail: u32, more: usize) -> Vec<u32> {
    let mut prompt = vec![1; HELD];
    prompt.resize(HELD + more, tail);
    prompt
}

/// The steps of the case. `over` and `under` are the labels that the
/// controller's page counts a request under, in the family `family`, where
/// its uncached tokens stand at [`BOUND`] or more and where they stand
/// under it.
///
/// A prompt of four blocks that the worker holds nothing of counts whole,
/// `over`. The worker then computes the prompt of [`held_with`] and stores
/// its four blocks, and the controller's index learns them. That prompt now
/// counts nothing, `under`. So does that prompt with one block more, which
/// leaves one block uncached. With two blocks more it leaves two, and
/// counts `over` again. The prompts of two steps share no block past the
/// held four.
async fn by_the_part_its_worker_does_not_hold(heard: Heard, family: &str, counted: Counted<'_>) {
    let (over, under) = counted;
    let unheld = |try_: u32| vec![2 + try_; HELD];
    heard.decided_so(family, (over, under), unheld).await;

    let held = held_with(1, 0);
    heard.stored(&held).await;
    heard.decided_at_last(family, under, &held).await;
    let one_more = |try_: u32| held_with(2 + try_ % 4, BLOCK);
    heard.decided_so(family, (under, over), one_more).await;
    // Four ids are left for this tail, so a try past the fourth turns the
    // tail's second token too. No try repeats a prompt that the worker
    // computed for an earlier one: it would hold that prompt whole, and
    // the controller would count it `under`.
    let two_more = |try_: u32| {
        let mut prompt = held_with(6 + try_ % 4, BOUND);
        prompt[HELD + 1] = 6 + try_ / 4;
        prompt
    };
    heard.decided_so(family, (over, under), two_more).await;
}

/// A spec of two bindings that the estimate of a prompt's uncached tokens
/// tells apart. A request estimated at [`BOUND`] tokens or more takes the
/// first, under the admission `cold`, and every other request the second,
/// under the admission `warm`. Each has room for every request in the
/// case. Their counts show which binding took a request.
///
/// Each admission writes the whole `share`. Under `auto` a gateway's own
/// engine keeps every request out of a rate limit until it has heard a
/// first count of gateways, and a controller that was just elected states
/// none for a while. A request that the gateway decides alone in that time
/// would be refused.
fn told_apart_by_the_estimate() -> PolicySpec {
    let counting = r#"{"share":1.0,"rate_limits":[{"requests_per_minute":100000}]}"#;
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

/// A controller takes a gRPC generation by the binding that its own
/// estimate finds. Its spec tells two bindings apart by a prompt's uncached
/// tokens, at two blocks ([`told_apart_by_the_estimate`]), and the gateway
/// takes that spec. The controller hears its worker's cache events, and the
/// binding that takes a generation follows the part of its prompt that the
/// worker does not hold ([`by_the_part_its_worker_does_not_hold`]).
#[tokio::test]
async fn a_controller_takes_a_grpc_generation_by_the_binding_its_estimate_finds() {
    let family = "smg_policy_admission_rate_limit_requests_total{";
    let cold: &[&str] = &[r#"admission="cold""#, r#"result="passed""#];
    let warm: &[&str] = &[r#"admission="warm""#, r#"result="passed""#];
    let case = |heard| by_the_part_its_worker_does_not_hold(heard, family, (cold, warm));
    let spec = told_apart_by_the_estimate();
    Box::pin(beside_a_controller_that_hears(spec, case)).await;
}
