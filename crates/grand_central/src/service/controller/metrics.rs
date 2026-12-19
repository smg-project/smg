//! The controller's process series: its state, its start time, the load
//! monitor's counts, the decide call's, the store's and the holder's count
//! of the members outside a list, and the engine's
//! families of the panics it held and of its shadow decisions and the
//! worker crate's count of health probes, each as a gateway names it.
//! All but the decision histogram live on a
//! recorder of the controller's own, not the process global, so a gateway
//! that embeds the controller keeps its recorder and two controllers in
//! one test process keep theirs; the admin listener renders it in the
//! Prometheus text form. The monitor's counts are read from the worker
//! crate at each render, the probes' from the prober, the decide call's
//! from their atomics, the store's from the store and the members outside
//! a list from the holder of the worker objects, so none carries a
//! recorder handle and a decision writes no series. The engine's shadow
//! counts are read from the store's engine at each render too, and each
//! series is added what its count grew by. Each held worker's load, the
//! overloaded count and the open circuit breakers are read from the objects
//! and the load snapshot at each render, onto a recorder of that render's
//! own. The election's failed steps and what a `Hello`'s pages restored are
//! read from atomics too: the election's thread writes the first at a step,
//! a session the second at its `Welcome`.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    sync::{Arc, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use metrics::{Counter, Gauge, Key, KeyName, Label, Level, Metadata, Recorder};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle, PrometheusRecorder};
use parking_lot::Mutex;
use smg_worker::{
    health::circuit_breaker::CircuitState,
    identity::basic::{BasicWorker, Worker},
    kv_events::{
        port::ResyncReason, KvBatchDisposition, KvGapOutcome, KV_RESYNC_REASONS, KV_STREAM_ERRORS,
    },
    load::{
        counts::{FailureTotals, PollTotals},
        state::LoadReceiver,
    },
    metrics::{intern_model_label, writers::registered_engine_role},
    metrics_labels::{CB_FAILURE, CB_SUCCESS},
    registry::{WorkerId as ObjectId, WorkerRegistry},
    worker::WorkerType,
};
use tokio::task::{self, JoinHandle};

use super::{
    decision_slots::{
        DecideCounter, DecideStats, ANSWER_TIME_BOUNDS, MATCH_RATIO_BUCKETS, MATCH_RATIO_SCALE,
    },
    hello_pages::RestoreCounts,
    policy::generations::Generations,
    readiness::{Sample, State},
    replication::election::{FailedStep, StepFailures},
    settings::Mismatches,
};
use crate::{
    document::operator::SerialTurn,
    engine::{
        explain::shadow::{ShadowCount, ShadowsRead, POLICY_SHADOW_DECISIONS_HELP},
        POLICY_FAULTS_HELP, POLICY_FAULT_KINDS,
    },
    store::{MemoryStore, StoreStats},
    worker_host::{Members, Objects},
};

/// `1` for the controller's state (`starting`, `leader`, `syncing`,
/// `follower`, `draining`), `0` for the other four. The admin listener sets it from the
/// readiness at each render, so the role is the fence's at the scrape, and
/// one scrape's sample is one write: two scrapes never mix theirs.
pub(crate) const STATE: &str = "smg_grand_central_state";
/// The controller's start, in seconds since the Unix epoch.
pub(crate) const START_TIME_SECONDS: &str = "smg_grand_central_start_time_seconds";
/// `1` while this replica does not lead and its standby is synced with its
/// leader, `0` otherwise: a leader's is `0`.
pub(crate) const REPLICATION_SYNCED: &str = "smg_grand_central_replication_synced";
/// `1` on a replica under a shared lease that follows no leader, so copies
/// nothing from it; `0` on one that follows and on one alone over its own
/// lease. Set once, at the serve's start.
pub(crate) const REPLICATION_OFF: &str = "smg_grand_central_replication_off";
const SETTINGS_MISMATCHES: &str = "smg_grand_central_settings_mismatches";
/// The age in seconds of the last frame that left this replica at its
/// leader's head. `0` while it leads and before any such frame, where
/// [`REPLICATION_SYNCED`] is `0` too.
pub(crate) const REPLICATION_LAG_SECONDS: &str = "smg_grand_central_replication_lag_seconds";
/// How many times this replica asked its leader to be restored from a
/// snapshot: an event of the leader's did not land on its tables or its
/// log. The leader cannot tell such an ask from a place it does not hold,
/// so the count is the standby's.
pub(crate) const REPLICATION_RESTORES_ASKED_TOTAL: &str =
    "smg_grand_central_replication_restores_asked_total";
/// This replica's takes of a lease another replica wrote, by `synced`: its
/// standby's sync as of first seeing that record or its loss, read at the take.
/// A replica that runs no standby counts as not synced. A take of a lease nobody held, or of its own, is not counted.
pub(crate) const LEASE_TAKEOVERS_TOTAL: &str = "smg_grand_central_lease_takeovers_total";
/// Steps of this replica's election that failed, by `kind` ([`FailedStep`]).
/// Each such step counts, where the log writes one line a streak.
pub(crate) const ELECTION_STEP_FAILURES_TOTAL: &str =
    "smg_grand_central_election_step_failures_total";
/// `1` while this replica leads and its list of workers is unproven
/// ([`MemoryStore::list_unproven`]), `0` otherwise and on every other replica.
pub(crate) const WORKER_LIST_UNPROVEN: &str = "smg_grand_central_worker_list_unproven";
/// The leases the pages of welcomed `Hello`s listed, by `result` (`restored`,
/// `not_restored`). A pair's side counts as one, as its page lists it.
pub(crate) const HELLO_LEASES_TOTAL: &str = "smg_grand_central_hello_leases_total";
/// The session pins those pages listed, by the same `result`.
pub(crate) const HELLO_PINS_TOTAL: &str = "smg_grand_central_hello_pins_total";
/// Load polls by the arbitration's decision (`mode`: `poll`, `fallback`,
/// `suppressed`; a suppressed one made no call): one for each worker on a
/// connection, each time the arbitration decides for it. That can be more
/// or less than once a poll interval. Each group of workers (a model, a
/// worker type and a connection mode) has a loop. A loop can decide for a
/// worker at a beat, when a worker of the same engine joins between two
/// beats, and when a fetch of that engine ends late. It decides for no
/// worker while a fetch of its own to the worker's engine is open. Each
/// rank that is a worker of its own counts, and a worker that serves two
/// models counts in both groups.
pub(crate) const LOAD_POLLS_TOTAL: &str = "smg_grand_central_load_polls_total";
/// Load polls over a connection that produced no report, by `reason`.
pub(crate) const LOAD_POLL_FAILURES_TOTAL: &str = "smg_grand_central_load_poll_failures_total";
/// Load reads over HTTP that produced the engine's report.
pub(crate) const LOAD_SCRAPES_TOTAL: &str = "smg_grand_central_load_scrapes_total";
/// Load reads over HTTP that produced no report, by `reason`.
pub(crate) const LOAD_SCRAPE_FAILURES_TOTAL: &str = "smg_grand_central_load_scrape_failures_total";
/// Rank rows of polled answers the load monitor published.
pub(crate) const LOAD_ROWS_TOTAL: &str = "smg_grand_central_load_rows_total";
/// Named values the bounds took out of the load monitor's polled answers.
pub(crate) const LOAD_VALUES_DROPPED_TOTAL: &str = "smg_grand_central_load_values_dropped_total";
/// The generation of the policy spec the controller runs. Rendered by a
/// controller with a spec source, from its first document on.
pub(crate) const SPEC_GENERATION: &str = "smg_policy_spec_generation";
/// Policy spec documents a running source handed over, by `result`:
/// `applied` as a new generation, or `rejected` with the running generation
/// kept. A document that is the standing one counts as neither. Rendered
/// with [`SPEC_GENERATION`].
pub(crate) const SPEC_APPLY_TOTAL: &str = "smg_policy_spec_apply_total";
/// `1` while this replica's standby is synced, no restore that stated no generation
/// stands, and its spec file would not stand as the generation it runs: another
/// digest, or another `generation` line.
pub(crate) const SPEC_FILE_DIFFERS: &str = "smg_grand_central_spec_file_differs";
/// Generations on file above the one the controller runs: ones its start
/// refused, until a write runs above them. 0 without a spec store.
pub(crate) const SPEC_STORE_REFUSED: &str = "smg_grand_central_spec_store_refused";
/// Decide requests answered `Busy`, by the `reason` the answer carries
/// (`unspecified`, `queue_depth`, `no_credit`, `budget_gone_on_arrival`,
/// `not_leader`): each is one the gateway decided locally. A refused
/// decode call counts under a reason of its own (`decode_no_lease`,
/// `decode_not_chosen`, `decode_prefill_not_held`, `decode_stands`): its
/// gateway sends the decode its first pick named.
pub(crate) const DECIDE_BUSY_TOTAL: &str = "smg_grand_central_decide_busy_total";
/// Decide requests this build had no decision for, by `cause` (`fault`,
/// `pair_side`, `prompt_text`, `decider_gone`, `lease_ids_spent`,
/// `document_awaited`, `no_member`): the `Busy` answers with no reason,
/// each under what took its decision. `document_awaited` is a request
/// under no document: the controller holds none, or the start's document
/// of a replica under a shared lease has not landed yet. Its gateway
/// decides such a request. `no_member` is a side issued on a worker that is no
/// member of the store: neither the decision's world nor the store's own
/// lookup lists it, and the side got no lease. A request that a leader
/// answers so while its list of workers is unproven is none of these: the
/// `unspecified` reason of [`DECIDE_BUSY_TOTAL`] alone counts it.
pub(crate) const DECIDE_NO_DECISION_TOTAL: &str = "smg_grand_central_decide_no_decision_total";
/// Decide requests that carried more block hashes than their generation
/// reads of them: decided over the first ones, the rest hashed for nothing.
pub(crate) const DECIDE_HASHES_CUT_TOTAL: &str = "smg_grand_central_decide_hashes_cut_total";
/// Answers no decide stream took, by `cause`: `stream_gone` for a stream
/// that had ended, before the answer was made or with it still in the
/// stream's queue, `queue_full` for one whose queue had no place, which a
/// stream's window rules out.
pub(crate) const DECIDE_ANSWERS_DROPPED_TOTAL: &str =
    "smg_grand_central_decide_answers_dropped_total";
/// Decide requests their gateway said it asked again, holding no answer to
/// the first ask, by what became of the lease that ask was issued
/// (`earlier_lease`): `ended` where it still waited for a dispatch, `none`
/// where no lease of the request waited.
pub(crate) const DECIDE_ASKED_AGAIN_TOTAL: &str = "smg_grand_central_decide_asked_again_total";
/// Candidates a gateway's wires took from its decisions: members that
/// share no wire with the gateway that asked.
pub(crate) const DECIDE_CANDIDATES_UNDIALED_TOTAL: &str =
    "smg_grand_central_decide_candidates_undialed_total";
/// Decisions cut at their last read, with under a microsecond of the budget
/// or under a millisecond of the lease's dispatch span left: each is
/// answered `Busy` under `budget_gone_on_arrival`, and counted here apart
/// from a request that arrived late and from a pick whose span ended while
/// it waited to be sent.
pub(crate) const DECIDE_BUDGET_OUTLASTED_TOTAL: &str =
    "smg_grand_central_decide_budget_outlasted_total";
/// A histogram of the time from a decide request's receipt to its decider's
/// last clock read before the answer, by `outcome` (`decision`, `busy`). A
/// request answered before it reaches a decider is not in it.
pub(crate) const DECIDE_SECONDS: &str = "smg_grand_central_decide_seconds";
/// A histogram of the chosen worker's cached prefix overlap ratio (`0..1`) for
/// decisions that state one, matching the gateway's series. Absent until the
/// first decision states an overlap.
pub(crate) const CACHE_AWARE_MATCH_RATIO: &str = "smg_cache_aware_match_ratio";
/// Members whose engine family or zone the standing generation's list does
/// not name, by `list` (`engines`, `zones`). Such a member is admitted and
/// reads position 0 in that field. A generation with no list counts none.
pub(crate) const MEMBERS_OUTSIDE_LIST: &str = "smg_grand_central_members_outside_list";
/// Overload verdicts of a worker that changed, either way: the load
/// monitor's own, a lead's end that takes each one off among them.
pub(crate) const OVERLOAD_FLIPS_TOTAL: &str = "smg_grand_central_overload_flips_total";
/// Lifecycle calls that panicked as a lease's event was applied (a
/// dispatch, a completion, a release a frame brings, a dispatch
/// deadline's end, a decode call's issue): each is held there, so it ends
/// no thread. A call that unwinds the decision it was made in (the issue
/// of a single request's lease or a pair's, the release of a lease the
/// decision gives up) counts with the requests that got no decision.
pub(crate) const LIFECYCLE_FAULTS_TOTAL: &str = "smg_grand_central_lifecycle_faults_total";
/// Panics the store's one engine held under its own catches, by
/// `kind`: `decision` (a whole decision, a shadow's
/// beside a live decision among them), `event` (a stage at a word the
/// engine tells it) and `upkeep` (a step of the engine's upkeep). It is a
/// gateway's family of that name, with one definition in both processes:
/// each page takes the kinds and the description from the engine's
/// constants ([`POLICY_FAULT_KINDS`], [`POLICY_FAULTS_HELP`]). The name
/// stays a literal here, as every series this module declares (the
/// metrics page's guard reads them), and a case holds it to the engine's. It
/// never starts again at a new document.
///
/// On a controller `upkeep` is a run of the upkeep at the presence sweep's
/// tick, or a read of a load snapshot for an admission's load limits. There
/// `event` is a stage's panic at a change of membership: the one
/// word a store says under the engine's catch. A stage's panic at a
/// lease's word is held by the controller: it counts with the requests
/// that got no decision where it unwinds the decision that told the word,
/// and in [`LIFECYCLE_FAULTS_TOTAL`] at every other word, a decode call's
/// issue among them. A live decision's panic also counts as a request
/// with no decision ([`DECIDE_NO_DECISION_TOTAL`], `fault`).
pub(crate) const POLICY_FAULTS_TOTAL: &str = "smg_policy_faults_total";
/// Shadow decisions of the store's one engine beside live ones, by the
/// `binding`'s place in the policy document, by the `side` the shadow is
/// asked beside and by `kind`. It is a gateway's family of that name: the
/// labels' texts and the description are the engine's, and the name stays
/// a literal here, as every series this module declares. A case holds the
/// series' text to the one a gateway's endpoint shows.
///
/// The counts are read from the engine at each scrape, and each series is
/// added what its count grew by since the scrape before. A count read
/// under another policy document is added whole: a document starts its
/// counts at zero. Every binding that names a shadow has its series from
/// the first scrape under its document, at zero too. The counts are this
/// replica's own: a standby decides no request and counts none.
pub(crate) const POLICY_SHADOW_DECISIONS_TOTAL: &str = "smg_policy_shadow_decisions_total";
/// Health probes that completed, by `worker_type` and `result`: the worker
/// crate's own series, under its name and its labels, as a gateway
/// renders it. A replica counts the probes of the terms it leads. A pair
/// of labels joins the render at its first probe, as it does on a gateway.
pub(crate) const WORKER_HEALTH_CHECKS_TOTAL: &str = "smg_worker_health_checks_total";
/// Running requests by rank from the registered worker's own report.
pub(crate) const ENGINE_RUNNING_REQUESTS: &str = "smg_engine_running_requests";
/// Waiting requests, as [`ENGINE_RUNNING_REQUESTS`] renders running ones.
pub(crate) const ENGINE_WAITING_REQUESTS: &str = "smg_engine_waiting_requests";
/// KV token usage ratio by rank from the registered worker's own report.
pub(crate) const ENGINE_TOKEN_USAGE: &str = "smg_engine_token_usage";
/// Prefix cache hit rate by rank from the registered worker's own report.
pub(crate) const ENGINE_CACHE_HIT_RATE: &str = "smg_engine_cache_hit_rate";
/// KV cache capacity in tokens by rank when reported positive.
pub(crate) const ENGINE_KV_CAPACITY_TOKENS: &str = "smg_engine_kv_capacity_tokens";
/// Overloaded workers per model label, including zero, even without a load report.
pub(crate) const WORKERS_OVERLOADED: &str = "smg_workers_overloaded";
/// Workers a circuit breaker of this controller holds back: it is open and
/// inside its timeout, so a decision picks none of them.
pub(crate) const CIRCUIT_BREAKERS_OPEN: &str = "smg_grand_central_circuit_breakers_open";
/// Blocks the controller's KV index holds for each indexed worker.
pub(crate) const KV_INDEX_BLOCKS: &str = "smg_kv_index_blocks";
/// Distinct blocks the controller's KV index holds per model.
pub(crate) const KV_INDEX_ENTRIES: &str = "smg_kv_index_entries";
/// KV event batches processed for each worker, by disposition.
pub(crate) const KV_EVENT_BATCHES_TOTAL: &str = "smg_kv_event_batches_total";
/// KV event rank resyncs for each worker, by reason.
pub(crate) const KV_EVENT_RESYNCS_TOTAL: &str = "smg_kv_event_resyncs_total";
/// KV event sequence gaps for each worker, by outcome.
pub(crate) const KV_EVENT_GAPS_TOTAL: &str = "smg_kv_event_gaps_total";
/// KV event batches skipped and not replayed, per worker.
pub(crate) const KV_EVENT_MISSED_BATCHES_TOTAL: &str = "smg_kv_event_missed_batches_total";
/// KV event stream failures after connect, by worker and gRPC status code.
pub(crate) const KV_EVENT_STREAM_ERRORS_TOTAL: &str = "smg_kv_event_stream_errors_total";
/// Degraded KV event ranks per indexed worker.
pub(crate) const KV_EVENT_DEGRADED_RANKS: &str = "smg_kv_event_degraded_ranks";
/// 1 while a worker's backend answers UNIMPLEMENTED to SubscribeKvEvents.
pub(crate) const KV_EVENTS_UNAVAILABLE: &str = "smg_kv_events_unavailable";

const SCRAPES_WAITING: usize = 32;

/// The controller's series and the handle that renders them.
pub(crate) struct Metrics {
    handle: PrometheusHandle,
    /// One gauge per [`State::ALL`] entry, in that order.
    state: [Gauge; 5],
    /// The standby's sync and its lag, from the same sample as the state.
    synced: Gauge,
    lag: Gauge,
    /// Whether this replica copies nothing from a leader, set at the
    /// serve's start.
    off: Gauge,
    mismatches: Mismatches,
    mismatch_gauge: Gauge,
    /// The restores this replica asked of its leader, from that sample too.
    restores: Counter,
    /// The lease's takeovers, `synced="false"` first, from that sample too.
    takeovers: [Counter; 2],
    /// In the order of [`FailedStep::KINDS`], once the election runs.
    step_failures: [Counter; 3],
    election: OnceLock<Arc<StepFailures>>,
    list_unproven: Gauge,
    /// The leases restored and not restored, then the pins.
    hello: [[Counter; 2]; 2],
    hello_restores: RestoreCounts,
    loads: LoadCounters,
    /// The health probes by worker type and result, in the order of
    /// [`ProbeTotals`]. Each joins the recorder at its first count, so a
    /// pair that never counted renders no series.
    probes: [[OnceLock<Counter>; 2]; 4],
    decides: DecideCounters,
    /// The members outside a list: `engines`, then `zones`.
    outside: [Gauge; 2],
    overload_flips: Counter,
    lifecycle_faults: Counter,
    /// The panics the store's engine held: `decision`, `event`, `upkeep`.
    policy_faults: [Counter; 3],
    render_queue: SerialTurn,
    /// Held from a scrape's sample of the state to the end of its render:
    /// the gauges are written from one sample and read back whole. It
    /// holds the engine's shadow counts as the scrape before read them, so
    /// one scrape reads a count and adds its growth in one turn.
    scrape: Mutex<ShadowsRead>,
    /// The recorder itself: the spec's series is registered on it when a
    /// spec source is bound, so a controller with none renders none.
    recorder: PrometheusRecorder,
    /// The spec's series and the generations it reads, once bound.
    spec: OnceLock<SpecSeries>,
    held_loads: OnceLock<HeldLoads>,
    held_kv: OnceLock<HeldKv>,
}

struct HeldLoads {
    registry: Arc<WorkerRegistry<Members>>,
    loads: LoadReceiver,
}

impl HeldLoads {
    fn render(&self, page: &mut String) {
        let recorder = PrometheusBuilder::new().build_recorder();
        let descriptions = [
            (
                ENGINE_RUNNING_REQUESTS,
                "Engine-reported running requests by worker, model, dp_rank, role",
            ),
            (
                ENGINE_WAITING_REQUESTS,
                "Engine-reported waiting requests by worker, model, dp_rank, role",
            ),
            (
                ENGINE_TOKEN_USAGE,
                "Engine-reported KV token usage ratio (0.0-1.0) by worker, model, dp_rank, role",
            ),
            (
                ENGINE_CACHE_HIT_RATE,
                "Engine-reported prefix cache hit rate (0.0-1.0) by worker, model, dp_rank, role",
            ),
            (
                ENGINE_KV_CAPACITY_TOKENS,
                "Engine-reported KV cache capacity in tokens by worker, model, dp_rank, role: the denominator of smg_engine_token_usage; absent while the engine has not reported it (a record that carries only the core figures keeps the last reported value); divided by smg_kv_block_size_tokens it is the engine's total KV blocks",
            ),
            (
                WORKERS_OVERLOADED,
                "Workers currently flagged overloaded and excluded from routing, by model",
            ),
            (
                CIRCUIT_BREAKERS_OPEN,
                "Workers whose circuit breaker on this controller is open and inside its timeout: a decision picks none of them",
            ),
        ];
        for (name, description) in descriptions {
            recorder.describe_gauge(KeyName::from_const_str(name), None, description.into());
        }
        let metadata = Metadata::new(module_path!(), Level::INFO, Some(module_path!()));
        self.for_each_sample(|key, value| {
            recorder.register_gauge(&key, &metadata).set(value);
        });
        let workers = self.registry.get_all();
        let open = workers.iter().filter(|held| held_back(held)).count();
        recorder
            .register_gauge(&Key::from_name(CIRCUIT_BREAKERS_OPEN), &metadata)
            .set(open as f64);
        page.push_str(&recorder.handle().render());
    }

    /// Count each worker once per model label. Aggregate backends sharing a gateway rank,
    /// skipping ranks the report excludes.
    fn for_each_sample(&self, mut sample: impl FnMut(Key, f64)) {
        let workers = self.registry.get_all_with_ids();
        let loads = Arc::clone(&self.loads.borrow());
        let mut overloaded = BTreeMap::<Label, u32>::new();
        for (id, worker) in workers {
            let models = model_labels(worker.as_ref());
            let flagged = u32::from(worker.is_overloaded());
            for model in &models {
                *overloaded.entry(model.clone()).or_default() += flagged;
            }
            let Some(report) = loads.report_or_kept_for(&worker) else {
                continue;
            };
            let address = worker_label(&id, worker.as_ref());
            let role =
                Label::from_static_parts("role", registered_engine_role(*worker.worker_type()));
            for (rank, agg) in report.rank_load_metrics() {
                let rank = Label::new("dp_rank", Arc::<str>::from(rank.to_string()));
                for model in &models {
                    let labels = vec![address.clone(), model.clone(), rank.clone(), role.clone()];
                    sample(
                        Key::from_parts(ENGINE_RUNNING_REQUESTS, labels.clone()),
                        agg.num_running_reqs as f64,
                    );
                    sample(
                        Key::from_parts(ENGINE_WAITING_REQUESTS, labels.clone()),
                        agg.num_waiting_reqs as f64,
                    );
                    sample(
                        Key::from_parts(ENGINE_TOKEN_USAGE, labels.clone()),
                        agg.token_usage,
                    );
                    sample(
                        Key::from_parts(ENGINE_CACHE_HIT_RATE, labels.clone()),
                        agg.cache_hit_rate,
                    );
                    if let Some(capacity) = agg.kv_capacity_tokens {
                        sample(
                            Key::from_parts(ENGINE_KV_CAPACITY_TOKENS, labels),
                            capacity as f64,
                        );
                    }
                }
            }
        }
        for (model, count) in overloaded {
            sample(
                Key::from_parts(WORKERS_OVERLOADED, vec![model]),
                f64::from(count),
            );
        }
    }
}

struct HeldKv {
    objects: Arc<Objects<Members>>,
}

impl HeldKv {
    fn render(&self, page: &mut String) {
        let recorder = PrometheusBuilder::new().build_recorder();
        let gauges = [
            (
                KV_INDEX_BLOCKS,
                "Blocks the index holds for a worker, as the index counts them; set when a KV event batch is applied, when the worker's state is reset and when the worker is removed",
            ),
            (
                KV_INDEX_ENTRIES,
                "Distinct entries in the KV index, by model: distinct blocks on a chain",
            ),
            (
                KV_EVENT_DEGRADED_RANKS,
                "KV event ranks whose index may be stale after an unreplayed gap, by worker",
            ),
            (
                KV_EVENTS_UNAVAILABLE,
                "1 while a worker's backend serves no KV events (SubscribeKvEvents answered UNIMPLEMENTED or FAILED_PRECONDITION: the engine's publisher is off or its relay failed to connect), 0 once events connect again or the worker leaves, by worker. Cache-aware routing is blind to such a worker's cache",
            ),
        ];
        for (name, description) in gauges {
            recorder.describe_gauge(KeyName::from_const_str(name), None, description.into());
        }
        let counters = [
            (
                KV_EVENT_BATCHES_TOTAL,
                "KV event batches by worker and disposition (applied, stale, snapshot, load_only, other_rank, not_indexed: a batch of events on a stream opened for load records alone, or one whose rank fits no rank)",
            ),
            (
                KV_EVENT_RESYNCS_TOTAL,
                "KV event rank resyncs by worker and reason (out_of_range, data_loss, publisher_restart, gap_cleared, snapshot)",
            ),
            (
                KV_EVENT_GAPS_TOTAL,
                "KV event sequence gaps by worker and outcome (replay_requested, unrecovered_kept, unrecovered_cleared)",
            ),
            (
                KV_EVENT_MISSED_BATCHES_TOTAL,
                "KV event batches the publisher skipped and could not replay, by worker",
            ),
            (
                KV_EVENT_STREAM_ERRORS_TOTAL,
                "KV event streams that failed after connecting, by worker and error (the gRPC status code: out_of_range, unavailable, data_loss, ...)",
            ),
        ];
        for (name, description) in counters {
            recorder.describe_counter(KeyName::from_const_str(name), None, description.into());
        }
        let metadata = Metadata::new(module_path!(), Level::INFO, Some(module_path!()));
        let set_gauge = |name: &'static str, labels: Vec<Label>, value: f64| {
            recorder
                .register_gauge(&Key::from_parts(name, labels), &metadata)
                .set(value);
        };
        let set_counter = |name: &'static str, labels: Vec<Label>, value: u64| {
            recorder
                .register_counter(&Key::from_parts(name, labels), &metadata)
                .absolute(value);
        };
        let lanes = self.objects.kv_tables().map(|tables| {
            let mut entries = BTreeMap::<Label, usize>::new();
            for (model, count) in tables.index_entries() {
                let label = literal_label("model", intern_model_label(&model));
                *entries.entry(label).or_default() += count;
            }
            for (model, count) in entries {
                set_gauge(KV_INDEX_ENTRIES, vec![model], count as f64);
            }
            tables.lane_metrics()
        });
        for (id, worker) in self.objects.registry().get_all_with_ids() {
            let lane = lanes.as_ref().and_then(|lanes| {
                let standing = self.objects.standing_of(&id, &worker)?;
                lanes.get(&standing.row).copied()
            });
            let totals = worker.runtime_state().and_then(|rt| rt.kv_event_totals());
            if lane.is_none() && totals.is_none() {
                continue;
            }
            let address = worker_label(&id, worker.as_ref());
            if let Some((blocks, degraded)) = lane {
                set_gauge(KV_INDEX_BLOCKS, vec![address.clone()], blocks as f64);
                set_gauge(
                    KV_EVENT_DEGRADED_RANKS,
                    vec![address.clone()],
                    f64::from(u8::from(degraded)),
                );
            }
            let Some(totals) = totals else {
                continue;
            };
            let seeded = totals.events_subscribed;
            if seeded || totals.unavailable {
                set_gauge(
                    KV_EVENTS_UNAVAILABLE,
                    vec![address.clone()],
                    f64::from(u8::from(totals.unavailable)),
                );
            }
            for (disposition, count) in KvBatchDisposition::ALL.into_iter().zip(totals.batches) {
                if count > 0 {
                    set_counter(
                        KV_EVENT_BATCHES_TOTAL,
                        vec![
                            address.clone(),
                            Label::from_static_parts("disposition", disposition.as_str()),
                        ],
                        count,
                    );
                }
            }
            for (reason, count) in KV_RESYNC_REASONS.into_iter().zip(totals.resyncs) {
                if count > 0 || (seeded && reason != ResyncReason::SnapshotAbandoned) {
                    set_counter(
                        KV_EVENT_RESYNCS_TOTAL,
                        vec![
                            address.clone(),
                            Label::from_static_parts("reason", reason.as_str()),
                        ],
                        count,
                    );
                }
            }
            for (outcome, count) in KvGapOutcome::ALL.into_iter().zip(totals.gaps) {
                if count > 0 || seeded {
                    set_counter(
                        KV_EVENT_GAPS_TOTAL,
                        vec![
                            address.clone(),
                            Label::from_static_parts("outcome", outcome.as_str()),
                        ],
                        count,
                    );
                }
            }
            if totals.missed_batches > 0 || seeded {
                set_counter(
                    KV_EVENT_MISSED_BATCHES_TOTAL,
                    vec![address.clone()],
                    totals.missed_batches,
                );
            }
            for (error, count) in KV_STREAM_ERRORS.into_iter().zip(totals.stream_errors) {
                if count > 0 {
                    set_counter(
                        KV_EVENT_STREAM_ERRORS_TOTAL,
                        vec![address.clone(), Label::from_static_parts("error", error)],
                        count,
                    );
                }
            }
        }
        page.push_str(&recorder.handle().render());
    }
}

/// Whether the circuit breaker of `worker` holds it back now: open, inside its timeout. The
/// read moves no breaker. An object that is not a [`BasicWorker`] states no breaker.
fn held_back(worker: &Arc<dyn Worker>) -> bool {
    let Some(object) = worker.as_any().downcast_ref::<BasicWorker>() else {
        return false;
    };
    let breaker = object.circuit_breaker.load();
    matches!(breaker.peek_state(), CircuitState::Open)
        && breaker.time_since_last_state_change() < breaker.config().timeout_duration
}

fn worker_label(id: &ObjectId, worker: &dyn Worker) -> Label {
    // Redaction can give distinct registrations the same address.
    let url = worker.redacted_url();
    let address: Arc<str> = if url == worker.url() {
        url.into()
    } else {
        format!("{url} [{}]", id.as_str()).into()
    };
    literal_label("worker", address)
}

fn model_labels(worker: &dyn Worker) -> BTreeSet<Label> {
    let label = |model: &str| literal_label("model", intern_model_label(model));
    let mut labels = BTreeSet::new();
    worker.any_model(&mut |card| {
        labels.insert(label(&card.id));
        false
    });
    if labels.is_empty() {
        labels.insert(label(worker.model_id()));
    }
    labels
}

// The exporter treats a backslash before another backslash or a quote as an escape.
fn literal_label(name: &'static str, mut value: Arc<str>) -> Label {
    if value.contains('\\') {
        value = value.replace('\\', r"\\").into();
    }
    Label::new(name, value)
}

/// The spec's series, set from the generations at each render.
struct SpecSeries {
    generations: Arc<Generations>,
    generation: Gauge,
    applied: Counter,
    rejected: Counter,
    file_differs: Gauge,
    store_refused: Gauge,
}

/// What the load monitor's polls did, how often an overload verdict of a
/// worker changed and how the health probes ended: one read of the counts
/// kept beside the worker objects, for a render.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoadTotals {
    /// The monitor's polls, as its one read answers them.
    pub(crate) polls: PollTotals,
    /// The overload verdicts that changed, as the monitor's registry counts
    /// its edges.
    pub(crate) overload_flips: u64,
    /// The health probes that completed, as the prober counts them.
    pub(crate) probes: ProbeTotals,
}

/// The health probes that completed on this replica, by the worker type of
/// the object probed and by result: one read of the prober's count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProbeTotals {
    /// In the order of [`Self::TYPES`], then failed and passed.
    pub(crate) counts: [[u64; 2]; 4],
}

impl ProbeTotals {
    /// The worker types, in the order of the counts.
    pub(crate) const TYPES: [WorkerType; 4] = [
        WorkerType::Regular,
        WorkerType::Prefill,
        WorkerType::Decode,
        WorkerType::Encode,
    ];
    /// The `result` label of a failed probe and of a passed one, in the
    /// order of the counts: the worker crate's own words.
    const RESULTS: [&str; 2] = [CB_FAILURE, CB_SUCCESS];

    /// The place of `worker_type` in the counts.
    pub(crate) const fn slot(worker_type: WorkerType) -> usize {
        match worker_type {
            WorkerType::Regular => 0,
            WorkerType::Prefill => 1,
            WorkerType::Decode => 2,
            WorkerType::Encode => 3,
        }
    }
}

/// The `reason` labels of a failed poll or read, in the order of
/// [`by_reason`].
const REASONS: [&str; 6] = [
    "transport",
    "answer",
    "deadline",
    "no_load",
    "unsupported",
    "client",
];

/// The failures of `totals`, in the order of [`REASONS`].
fn by_reason(totals: &FailureTotals) -> [u64; 6] {
    [
        totals.transport,
        totals.answer,
        totals.deadline,
        totals.no_load,
        totals.unsupported,
        totals.client,
    ]
}

/// The load monitor's counts as the recorder's counters, set absolute from
/// one read of them at each render.
struct LoadCounters {
    /// `poll`, `fallback`, `suppressed`.
    polls: [Counter; 3],
    /// In the order of [`REASONS`].
    poll_failures: [Counter; 6],
    scrapes: Counter,
    /// In the order of [`REASONS`].
    scrape_failures: [Counter; 6],
    rows: Counter,
    values_dropped: Counter,
}

/// The decide call's counts as the recorder's counters, set absolute from
/// the deciders' and the streams' atomics at each render.
struct DecideCounters {
    /// In the order of [`DecideStats::BUSY`].
    busy: [Counter; 9],
    /// `fault`, `pair_side`, `prompt_text`, `decider_gone`,
    /// `lease_ids_spent`, `document_awaited`, `no_member`.
    no_decision: [Counter; 7],
    hashes_cut: Counter,
    /// `queue_full`, `stream_gone`.
    dropped: [Counter; 2],
    /// `none`, `ended`.
    again: [Counter; 2],
    undialed: Counter,
    outlasted: Counter,
}

/// What one scrape reads of the store: its counts, and the members outside
/// the standing generation's lists, `engines` then `zones`, as the holder
/// of the rows counts them at the scrape. The store's counts alone state
/// no member outside a list.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Scraped<'a> {
    pub(crate) store: StoreStats,
    pub(crate) outside: [u32; 2],
    /// [`MemoryStore::list_unproven`] at the scrape.
    pub(crate) list_unproven: bool,
    /// The store whose engine counted the shadow decisions this scrape
    /// shows ([`POLICY_SHADOW_DECISIONS_TOTAL`]). The render reads them of
    /// it under the scrape's lock. With none, the family is not written.
    pub(crate) shadows: Option<&'a MemoryStore>,
}

impl Metrics {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::observing(Mismatches::default(), RestoreCounts::default())
    }

    /// A recorder with the series registered and the start time set.
    ///
    /// No histogram lives on the recorder, so it needs no upkeep task:
    /// [`DECIDE_SECONDS`] is written beside its render.
    pub(super) fn observing(mismatches: Mismatches, hello_restores: RestoreCounts) -> Self {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let metadata = Metadata::new(module_path!(), Level::INFO, Some(module_path!()));
        recorder.describe_gauge(
            KeyName::from_const_str(STATE),
            None,
            "1 for the controller's state (starting, leader, syncing, follower, draining), 0 for the others"
                .into(),
        );
        recorder.describe_gauge(
            KeyName::from_const_str(START_TIME_SECONDS),
            None,
            "The controller's start, in seconds since the Unix epoch".into(),
        );
        recorder.describe_gauge(
            KeyName::from_const_str(REPLICATION_SYNCED),
            None,
            "1 while this replica does not lead and its standby is synced with its leader, 0 otherwise".into(),
        );
        recorder.describe_gauge(
            KeyName::from_const_str(REPLICATION_OFF),
            None,
            "1 on a replica under a shared lease that follows no leader and copies nothing from it, 0 otherwise".into(),
        );
        recorder.describe_gauge(
            KeyName::from_const_str(SETTINGS_MISMATCHES),
            None,
            "Open gateway and replication streams whose hello reported different settings".into(),
        );
        recorder.describe_gauge(
            KeyName::from_const_str(REPLICATION_LAG_SECONDS),
            None,
            "Seconds since the last frame that left this replica at its leader's head, 0 while this replica leads and before any such frame".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(REPLICATION_RESTORES_ASKED_TOTAL),
            None,
            "Restores from a snapshot this replica asked of its leader after an event that did not land".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(LEASE_TAKEOVERS_TOTAL),
            None,
            "Takes of the lease from another replica by this replica, by its standby's sync as of first seeing that replica's record or its loss, read at the take; a replica that runs no standby counts as not synced; a take of a lease nobody held, or of its own, is not counted".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(ELECTION_STEP_FAILURES_TOTAL),
            None,
            "Steps of this replica's election that failed, by kind: renew (a step of the lease's holder returned an error), renew_late (a renewal landed on a fence that had closed), take (a step of a replica that held no lease returned an error)".into(),
        );
        recorder.describe_gauge(
            KeyName::from_const_str(WORKER_LIST_UNPROVEN),
            None,
            "1 while this replica leads and its list of workers is unproven, 0 otherwise".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(HELLO_LEASES_TOTAL),
            None,
            "Leases the pages of welcomed Hellos listed, by result (restored, not_restored); a pair's side counts as one".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(HELLO_PINS_TOTAL),
            None,
            "Session pins the pages of welcomed Hellos listed, by result (restored, not_restored)"
                .into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(LOAD_POLLS_TOTAL),
            None,
            "Load polls by the arbitration's decision (poll, fallback, suppressed), one for each worker on a connection each time the arbitration decides for it".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(LOAD_POLL_FAILURES_TOTAL),
            None,
            "Load polls over a connection that produced no report, by reason".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(LOAD_SCRAPES_TOTAL),
            None,
            "Load reads over HTTP that produced the engine's report".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(LOAD_SCRAPE_FAILURES_TOTAL),
            None,
            "Load reads over HTTP that produced no report, by reason".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(LOAD_ROWS_TOTAL),
            None,
            "Rank rows of polled answers the load monitor published".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(LOAD_VALUES_DROPPED_TOTAL),
            None,
            "Named values the bounds took out of the load monitor's polled answers".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(DECIDE_BUSY_TOTAL),
            None,
            "Decide requests answered Busy, by the reason the answer carries".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(DECIDE_NO_DECISION_TOTAL),
            None,
            "Decide requests this build had no decision for, by cause".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(DECIDE_HASHES_CUT_TOTAL),
            None,
            "Decide requests that carried more block hashes than their generation reads".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(DECIDE_ANSWERS_DROPPED_TOTAL),
            None,
            "Answers no decide stream took, by cause".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(DECIDE_ASKED_AGAIN_TOTAL),
            None,
            "Decide requests asked again, by what became of the earlier lease".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(DECIDE_CANDIDATES_UNDIALED_TOTAL),
            None,
            "Candidates a gateway's wires took from its decisions".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(DECIDE_BUDGET_OUTLASTED_TOTAL),
            None,
            "Decisions cut at their last read with under a microsecond of budget or under a millisecond of the lease's dispatch span left, of the Busy answers under budget_gone_on_arrival"
                .into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(LIFECYCLE_FAULTS_TOTAL),
            None,
            "Lifecycle calls that panicked as a lease's event was applied, each held there".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(POLICY_FAULTS_TOTAL),
            None,
            POLICY_FAULTS_HELP.into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(POLICY_SHADOW_DECISIONS_TOTAL),
            None,
            POLICY_SHADOW_DECISIONS_HELP.into(),
        );
        recorder.describe_gauge(
            KeyName::from_const_str(MEMBERS_OUTSIDE_LIST),
            None,
            "Members whose engine family or zone the policy document's list does not name, by list (engines, zones)".into(),
        );
        recorder.describe_counter(
            KeyName::from_const_str(OVERLOAD_FLIPS_TOTAL),
            None,
            "Overload verdicts of a worker that changed, either way".into(),
        );
        let state = State::ALL.map(|state| {
            let key = Key::from_parts(STATE, vec![Label::new("state", state.as_str())]);
            recorder.register_gauge(&key, &metadata)
        });
        let start = recorder.register_gauge(&Key::from_name(START_TIME_SECONDS), &metadata);
        let synced = recorder.register_gauge(&Key::from_name(REPLICATION_SYNCED), &metadata);
        let off = recorder.register_gauge(&Key::from_name(REPLICATION_OFF), &metadata);
        let mismatch_gauge =
            recorder.register_gauge(&Key::from_name(SETTINGS_MISMATCHES), &metadata);
        let lag = recorder.register_gauge(&Key::from_name(REPLICATION_LAG_SECONDS), &metadata);
        let restores =
            recorder.register_counter(&Key::from_name(REPLICATION_RESTORES_ASKED_TOTAL), &metadata);
        let counter = |name: &'static str, label: &'static str, value: &'static str| {
            recorder.register_counter(
                &Key::from_parts(name, vec![Label::new(label, value)]),
                &metadata,
            )
        };
        let takeovers =
            ["false", "true"].map(|synced| counter(LEASE_TAKEOVERS_TOTAL, "synced", synced));
        let step_failures =
            FailedStep::KINDS.map(|kind| counter(ELECTION_STEP_FAILURES_TOTAL, "kind", kind));
        let list_unproven =
            recorder.register_gauge(&Key::from_name(WORKER_LIST_UNPROVEN), &metadata);
        let hello = [HELLO_LEASES_TOTAL, HELLO_PINS_TOTAL]
            .map(|name| ["restored", "not_restored"].map(|result| counter(name, "result", result)));
        let loads = LoadCounters {
            polls: ["poll", "fallback", "suppressed"]
                .map(|mode| counter(LOAD_POLLS_TOTAL, "mode", mode)),
            poll_failures: REASONS
                .map(|reason| counter(LOAD_POLL_FAILURES_TOTAL, "reason", reason)),
            scrapes: recorder.register_counter(&Key::from_name(LOAD_SCRAPES_TOTAL), &metadata),
            scrape_failures: REASONS
                .map(|reason| counter(LOAD_SCRAPE_FAILURES_TOTAL, "reason", reason)),
            rows: recorder.register_counter(&Key::from_name(LOAD_ROWS_TOTAL), &metadata),
            values_dropped: recorder
                .register_counter(&Key::from_name(LOAD_VALUES_DROPPED_TOTAL), &metadata),
        };
        let decides = DecideCounters {
            busy: DecideStats::BUSY.map(|reason| counter(DECIDE_BUSY_TOTAL, "reason", reason)),
            no_decision: [
                "fault",
                "pair_side",
                "prompt_text",
                "decider_gone",
                "lease_ids_spent",
                "document_awaited",
                "no_member",
            ]
            .map(|cause| counter(DECIDE_NO_DECISION_TOTAL, "cause", cause)),
            hashes_cut: recorder
                .register_counter(&Key::from_name(DECIDE_HASHES_CUT_TOTAL), &metadata),
            dropped: ["queue_full", "stream_gone"]
                .map(|cause| counter(DECIDE_ANSWERS_DROPPED_TOTAL, "cause", cause)),
            again: ["none", "ended"]
                .map(|lease| counter(DECIDE_ASKED_AGAIN_TOTAL, "earlier_lease", lease)),
            undialed: recorder
                .register_counter(&Key::from_name(DECIDE_CANDIDATES_UNDIALED_TOTAL), &metadata),
            outlasted: recorder
                .register_counter(&Key::from_name(DECIDE_BUDGET_OUTLASTED_TOTAL), &metadata),
        };
        let outside = ["engines", "zones"].map(|list| {
            let key = Key::from_parts(MEMBERS_OUTSIDE_LIST, vec![Label::new("list", list)]);
            recorder.register_gauge(&key, &metadata)
        });
        let overload_flips =
            recorder.register_counter(&Key::from_name(OVERLOAD_FLIPS_TOTAL), &metadata);
        let lifecycle_faults =
            recorder.register_counter(&Key::from_name(LIFECYCLE_FAULTS_TOTAL), &metadata);
        let policy_faults =
            POLICY_FAULT_KINDS.map(|kind| counter(POLICY_FAULTS_TOTAL, "kind", kind));
        start.set(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or(Duration::ZERO)
                .as_secs_f64(),
        );
        let metrics = Self {
            handle,
            state,
            synced,
            lag,
            off,
            mismatches,
            mismatch_gauge,
            restores,
            takeovers,
            step_failures,
            election: OnceLock::new(),
            list_unproven,
            hello,
            hello_restores,
            loads,
            probes: Default::default(),
            decides,
            outside,
            overload_flips,
            lifecycle_faults,
            policy_faults,
            render_queue: SerialTurn::new(SCRAPES_WAITING),
            scrape: Mutex::new(ShadowsRead::default()),
            recorder,
            spec: OnceLock::new(),
            held_loads: OnceLock::new(),
            held_kv: OnceLock::new(),
        };
        metrics.set_state(State::Starting);
        metrics
    }

    /// Renders the generation `generations` runs and its apply counter by
    /// result from here on. Bound once, when a spec source has applied its
    /// first document; a controller with no source renders no spec series.
    pub(crate) fn spec(&self, generations: Arc<Generations>) {
        self.spec.get_or_init(|| {
            let metadata = Metadata::new(module_path!(), Level::INFO, Some(module_path!()));
            self.recorder.describe_gauge(
                KeyName::from_const_str(SPEC_GENERATION),
                None,
                "The generation of the policy spec the controller runs".into(),
            );
            self.recorder.describe_counter(
                KeyName::from_const_str(SPEC_APPLY_TOTAL),
                None,
                "Policy spec documents a source handed over, by result (applied, rejected)".into(),
            );
            self.recorder.describe_gauge(
                KeyName::from_const_str(SPEC_FILE_DIFFERS),
                None,
                "1 while this replica's standby is synced, no restore that stated no generation stands, and its spec file would not stand as the generation it runs (another digest or generation line), 0 otherwise".into(),
            );
            self.recorder.describe_gauge(
                KeyName::from_const_str(SPEC_STORE_REFUSED),
                None,
                "Generations on file above the one the controller runs: ones its start refused, until a write runs above them".into(),
            );
            let result = |result: &'static str| {
                self.recorder.register_counter(
                    &Key::from_parts(SPEC_APPLY_TOTAL, vec![Label::new("result", result)]),
                    &metadata,
                )
            };
            SpecSeries {
                generation: self
                    .recorder
                    .register_gauge(&Key::from_name(SPEC_GENERATION), &metadata),
                applied: result("applied"),
                rejected: result("rejected"),
                file_differs: self
                    .recorder
                    .register_gauge(&Key::from_name(SPEC_FILE_DIFFERS), &metadata),
                store_refused: self
                    .recorder
                    .register_gauge(&Key::from_name(SPEC_STORE_REFUSED), &metadata),
                generations,
            }
        });
    }

    /// Renders the election's failed steps from `failed`, its loop's counts.
    pub(super) fn election(&self, failed: Arc<StepFailures>) {
        let _ = self.election.set(failed);
    }

    pub(super) fn worker_loads(&self, registry: Arc<WorkerRegistry<Members>>, loads: LoadReceiver) {
        let _ = self.held_loads.set(HeldLoads { registry, loads });
    }

    pub(super) fn worker_kv(&self, objects: Arc<Objects<Members>>) {
        let _ = self.held_kv.set(HeldKv { objects });
    }

    /// Sets [`REPLICATION_OFF`]: `off` where this replica is under a shared
    /// lease and follows no leader. Written once, at the serve's start.
    pub(crate) fn replication_off(&self, off: bool) {
        self.off.set(if off { 1.0 } else { 0.0 });
    }

    pub(super) fn settings_mismatches(&self) -> u64 {
        self.mismatches.count()
    }

    /// Wait before taking a blocking thread. The render keeps its turn after a disconnect.
    pub(super) async fn start_scrape(
        self: &Arc<Self>,
        render: impl FnOnce(&Self) -> String + Send + 'static,
    ) -> Option<JoinHandle<String>> {
        let turn = self.render_queue.take().await?;
        let metrics = Arc::clone(self);
        Some(task::spawn_blocking(move || {
            let _turn = turn;
            render(&metrics)
        }))
    }

    /// One scrape's text form: the state and the standby's lag sampled once
    /// by `sample` and their gauges written, the load monitor's counts, the
    /// decide call's and the store's read, and the render, with no other
    /// scrape between the sample and the render. Two scrapes across a change
    /// of role each render one state, their own, and a shadow count's
    /// growth is added by one of them.
    pub(crate) fn render<'a, S: Into<Sample>, C: Into<Scraped<'a>>>(
        &self,
        sample: impl FnOnce() -> S,
        loads: &LoadTotals,
        decides: &DecideStats,
        store: impl FnOnce() -> C,
    ) -> String {
        let mut one = self.scrape.lock();
        let sample = sample().into();
        self.set_state(sample.state);
        self.mismatch_gauge.set(self.settings_mismatches() as f64);
        self.synced.set(if sample.synced { 1.0 } else { 0.0 });
        self.lag
            .set(sample.lag.map_or(0.0, |lag| lag.as_secs_f64()));
        self.restores.absolute(sample.restores);
        for (counter, count) in self.takeovers.iter().zip(sample.takeovers) {
            counter.absolute(count);
        }
        if let Some(failed) = self.election.get() {
            for (counter, count) in self.step_failures.iter().zip(failed.read()) {
                counter.absolute(count);
            }
        }
        for (counters, counts) in self.hello.iter().zip(self.hello_restores.read()) {
            for (counter, count) in counters.iter().zip(counts) {
                counter.absolute(count);
            }
        }
        self.observe_loads(loads);
        self.observe_probes(&loads.probes);
        if let Some(spec) = self.spec.get() {
            let counts = spec.generations.apply_counts();
            spec.generation.set(spec.generations.generation() as f64);
            spec.applied.absolute(counts.applied);
            spec.rejected.absolute(counts.rejected);
            let differs = spec.generations.file_differs(sample.synced);
            spec.file_differs.set(if differs { 1.0 } else { 0.0 });
            spec.store_refused
                .set(spec.generations.refused_above_standing() as f64);
        }
        self.observe_decides(decides);
        self.observe_store(store().into(), sample.state == State::Leader, &mut one);
        let mut page = self.handle.render();
        write_decide_seconds(decides, &mut page);
        write_match_ratio(decides, &mut page);
        if let Some(held) = self.held_loads.get() {
            held.render(&mut page);
        }
        if let Some(held) = self.held_kv.get() {
            held.render(&mut page);
        }
        page
    }

    /// Sets the decide counters from the deciders' and the streams' atomics.
    fn observe_decides(&self, counts: &DecideStats) {
        let counters = &self.decides;
        counts.observe(|key, value| {
            let counter = match key {
                DecideCounter::Busy(reason) => &counters.busy[reason],
                DecideCounter::Fault => &counters.no_decision[0],
                DecideCounter::PairSide => &counters.no_decision[1],
                DecideCounter::PromptText => &counters.no_decision[2],
                DecideCounter::DeciderGone => &counters.no_decision[3],
                DecideCounter::LeaseIdsSpent => &counters.no_decision[4],
                DecideCounter::DocumentAwaited => &counters.no_decision[5],
                DecideCounter::NoMember => &counters.no_decision[6],
                DecideCounter::HashesCut => &counters.hashes_cut,
                DecideCounter::QueueFull => &counters.dropped[0],
                DecideCounter::StreamGone => &counters.dropped[1],
                DecideCounter::AskedAgain(lease) => &counters.again[lease],
                DecideCounter::Undialed => &counters.undialed,
                DecideCounter::BudgetOutlasted => &counters.outlasted,
            };
            counter.absolute(value);
        });
    }

    /// Sets the store's series from one read of its counts, the lifecycle
    /// calls that panicked and the panics its engine held, by kind, and
    /// the members outside a list as the scrape counted them. An unproven
    /// list is told of a replica that `leads` alone. Then it adds
    /// the growth of the engine's shadow counts since `last` read them
    /// ([`Self::observe_shadows`]).
    fn observe_store(
        &self,
        Scraped {
            store: counts,
            outside,
            list_unproven,
            shadows,
        }: Scraped<'_>,
        leads: bool,
        last: &mut ShadowsRead,
    ) {
        for (gauge, count) in self.outside.iter().zip(outside) {
            gauge.set(f64::from(count));
        }
        let unproven = leads && list_unproven;
        self.list_unproven.set(if unproven { 1.0 } else { 0.0 });
        self.lifecycle_faults.absolute(counts.lifecycle_faults);
        // The engine's counts stand for the store's life, whichever
        // document each rose under: each series is set to its count as read.
        let held = counts.engine_faults;
        let read = [held.decisions, held.events, held.upkeep];
        for (counter, count) in self.policy_faults.iter().zip(read) {
            counter.absolute(count);
        }
        if let Some(store) = shadows {
            self.observe_shadows(store, last);
        }
    }

    /// Adds each shadow count of `store`'s engine what it grew by since
    /// `last` read it, under [`POLICY_SHADOW_DECISIONS_TOTAL`]: the
    /// engine's own rule of a count's growth (`Loaded::shadow_growth`).
    /// A count is told at zero too, so its series stands from the first
    /// scrape under its document. A series is registered where its count
    /// is first told and found again at each scrape behind it: a scrape's
    /// work, and none of a decision's.
    fn observe_shadows(&self, store: &MemoryStore, last: &mut ShadowsRead) {
        let metadata = Metadata::new(module_path!(), Level::INFO, Some(module_path!()));
        store.shadow_growth(last, |count: ShadowCount, grew| {
            let labels = vec![
                Label::new("binding", count.binding.to_string()),
                Label::new("side", count.side.as_str()),
                Label::new("kind", count.kind.as_str()),
            ];
            let key = Key::from_parts(POLICY_SHADOW_DECISIONS_TOTAL, labels);
            self.recorder
                .register_counter(&key, &metadata)
                .increment(grew);
        });
    }

    /// Sets the load counters and the overload flips from one read of the
    /// load monitor's counts.
    fn observe_loads(&self, totals: &LoadTotals) {
        let (loads, polled) = (&self.loads, &totals.polls);
        let polls = [polled.polls, polled.fallbacks, polled.suppressed];
        for (counter, count) in loads.polls.iter().zip(polls) {
            counter.absolute(count);
        }
        let failures = by_reason(&polled.poll_failures);
        for (counter, count) in loads.poll_failures.iter().zip(failures) {
            counter.absolute(count);
        }
        loads.scrapes.absolute(polled.scrapes);
        let failures = by_reason(&polled.scrape_failures);
        for (counter, count) in loads.scrape_failures.iter().zip(failures) {
            counter.absolute(count);
        }
        loads.rows.absolute(polled.rows);
        loads.values_dropped.absolute(polled.values_dropped);
        self.overload_flips.absolute(totals.overload_flips);
    }

    /// Sets the health probes' counters from one read of the prober's
    /// count. A counter joins the recorder at its first count: a worker
    /// type and result that never counted render no series, as on a
    /// gateway, whose series the worker crate writes at a probe.
    fn observe_probes(&self, totals: &ProbeTotals) {
        let types = self.probes.iter().zip(totals.counts);
        for ((cells, counts), worker_type) in types.zip(ProbeTotals::TYPES) {
            let results = cells.iter().zip(counts).zip(ProbeTotals::RESULTS);
            for ((cell, count), result) in results {
                if count > 0 {
                    cell.get_or_init(|| self.probe_counter(worker_type, result))
                        .absolute(count);
                }
            }
        }
    }

    /// The counter of the probes of `worker_type` that ended in `result`,
    /// registered under the worker crate's name, description and labels: a
    /// case holds the three against that crate's own write.
    fn probe_counter(&self, worker_type: WorkerType, result: &'static str) -> Counter {
        self.recorder.describe_counter(
            KeyName::from_const_str(WORKER_HEALTH_CHECKS_TOTAL),
            None,
            "Health check results by worker_type and result".into(),
        );
        let labels = vec![
            Label::new("worker_type", worker_type.as_str()),
            Label::new("result", result),
        ];
        let metadata = Metadata::new(module_path!(), Level::INFO, Some(module_path!()));
        self.recorder.register_counter(
            &Key::from_parts(WORKER_HEALTH_CHECKS_TOTAL, labels),
            &metadata,
        )
    }

    /// Moves the state gauge: `1` on `now`, `0` on the others.
    fn set_state(&self, now: State) {
        for (gauge, state) in self.state.iter().zip(State::ALL) {
            gauge.set(if state == now { 1.0 } else { 0.0 });
        }
    }
}

const DECIDE_BOUNDS: [&str; ANSWER_TIME_BOUNDS.len()] = [
    "0.00001", "0.000025", "0.00005", "0.0001", "0.00025", "0.0005", "0.001", "0.0025", "0.005",
    "0.01", "0.025", "0.05", "0.1",
];

/// Each outcome's count is its cumulative `+Inf` bucket.
fn write_decide_seconds(counts: &DecideStats, page: &mut String) {
    let name = DECIDE_SECONDS;
    let help = "Time from receipt to the decider's last clock read before answering, by the decider's outcome";
    let _ = writeln!(page, "# HELP {name} {help}\n# TYPE {name} histogram");
    for (index, outcome) in DecideStats::OUTCOMES.iter().enumerate() {
        let (buckets, nanos) = counts.answer_times(index);
        let bounds = DECIDE_BOUNDS.iter().copied().chain(["+Inf"]);
        let mut under = 0_u64;
        for (bound, count) in bounds.zip(buckets) {
            under += count;
            let _ = writeln!(
                page,
                "{name}_bucket{{outcome=\"{outcome}\",le=\"{bound}\"}} {under}"
            );
        }
        let seconds = nanos as f64 / 1_000_000_000.0;
        let _ = writeln!(page, "{name}_sum{{outcome=\"{outcome}\"}} {seconds}");
        let _ = writeln!(page, "{name}_count{{outcome=\"{outcome}\"}} {under}");
    }
}

const MATCH_RATIO_BOUNDS: [&str; MATCH_RATIO_BUCKETS - 1] = [
    "0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1",
];

/// Emits `smg_cache_aware_match_ratio` once at least one decision states an overlap.
fn write_match_ratio(counts: &DecideStats, page: &mut String) {
    let (buckets, scaled) = counts.match_ratios();
    if buckets.iter().sum::<u64>() == 0 {
        return;
    }
    let name = CACHE_AWARE_MATCH_RATIO;
    let help = "Share of the request's blocks that the policy engine's pick states the chosen worker holds (0..1), one observation per decision that states a share, under selection=\"engine\"";
    let _ = writeln!(page, "\n# HELP {name} {help}\n# TYPE {name} histogram");
    let bounds = MATCH_RATIO_BOUNDS.iter().copied().chain(["+Inf"]);
    let mut under = 0_u64;
    for (bound, count) in bounds.zip(buckets) {
        under += count;
        let _ = writeln!(
            page,
            "{name}_bucket{{selection=\"engine\",le=\"{bound}\"}} {under}"
        );
    }
    let sum = scaled as f64 / MATCH_RATIO_SCALE as f64;
    let _ = writeln!(page, "{name}_sum{{selection=\"engine\"}} {sum}");
    let _ = writeln!(page, "{name}_count{{selection=\"engine\"}} {under}");
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/metrics/tests.rs"]
pub(super) mod tests;
