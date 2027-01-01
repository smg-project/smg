//! The controller's process series, on a recorder of its own (the histograms written beside its
//! render) rather than the process global, so an embedding gateway and two controllers in one test
//! keep theirs.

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
        CacheAwareBranch, SelectionOutcome, POLICY_FAULTS_HELP, POLICY_FAULT_KINDS,
    },
    store::{EngineFaults, MemoryStore, StoreStats},
    worker_host::{Members, Objects},
};

pub(crate) const STATE: &str = "smg_grand_central_state";
pub(crate) const START_TIME_SECONDS: &str = "smg_grand_central_start_time_seconds";
pub(crate) const REPLICATION_SYNCED: &str = "smg_grand_central_replication_synced";
pub(crate) const REPLICATION_OFF: &str = "smg_grand_central_replication_off";
const SETTINGS_MISMATCHES: &str = "smg_grand_central_settings_mismatches";
/// `0` while this replica leads and before any frame left it at its leader's head, where
/// [`REPLICATION_SYNCED`] is `0` too.
pub(crate) const REPLICATION_LAG_SECONDS: &str = "smg_grand_central_replication_lag_seconds";
pub(crate) const REPLICATION_RESTORES_ASKED_TOTAL: &str =
    "smg_grand_central_replication_restores_asked_total";
pub(crate) const LEASE_TAKEOVERS_TOTAL: &str = "smg_grand_central_lease_takeovers_total";
pub(crate) const ELECTION_STEP_FAILURES_TOTAL: &str =
    "smg_grand_central_election_step_failures_total";
pub(crate) const WORKER_LIST_UNPROVEN: &str = "smg_grand_central_worker_list_unproven";
pub(crate) const HELLO_LEASES_TOTAL: &str = "smg_grand_central_hello_leases_total";
pub(crate) const HELLO_PINS_TOTAL: &str = "smg_grand_central_hello_pins_total";
pub(crate) const LOAD_POLLS_TOTAL: &str = "smg_grand_central_load_polls_total";
pub(crate) const LOAD_POLL_FAILURES_TOTAL: &str = "smg_grand_central_load_poll_failures_total";
pub(crate) const LOAD_SCRAPES_TOTAL: &str = "smg_grand_central_load_scrapes_total";
pub(crate) const LOAD_SCRAPE_FAILURES_TOTAL: &str = "smg_grand_central_load_scrape_failures_total";
pub(crate) const LOAD_ROWS_TOTAL: &str = "smg_grand_central_load_rows_total";
pub(crate) const LOAD_VALUES_DROPPED_TOTAL: &str = "smg_grand_central_load_values_dropped_total";
pub(crate) const SPEC_GENERATION: &str = "smg_policy_spec_generation";
pub(crate) const SPEC_APPLY_TOTAL: &str = "smg_policy_spec_apply_total";
pub(crate) const SPEC_FILE_DIFFERS: &str = "smg_grand_central_spec_file_differs";
pub(crate) const SPEC_FILE_FAULT: &str = "smg_grand_central_spec_file_fault";
pub(crate) const DECIDE_BUSY_TOTAL: &str = "smg_grand_central_decide_busy_total";
pub(crate) const DECIDE_NO_DECISION_TOTAL: &str = "smg_grand_central_decide_no_decision_total";
pub(crate) const DECIDE_HASHES_CUT_TOTAL: &str = "smg_grand_central_decide_hashes_cut_total";
pub(crate) const DECIDE_ANSWERS_DROPPED_TOTAL: &str =
    "smg_grand_central_decide_answers_dropped_total";
pub(crate) const DECIDE_ASKED_AGAIN_TOTAL: &str = "smg_grand_central_decide_asked_again_total";
pub(crate) const DECIDE_CANDIDATES_UNDIALED_TOTAL: &str =
    "smg_grand_central_decide_candidates_undialed_total";
pub(crate) const DECIDE_BUDGET_OUTLASTED_TOTAL: &str =
    "smg_grand_central_decide_budget_outlasted_total";
pub(crate) const DECIDE_SECONDS: &str = "smg_grand_central_decide_seconds";
pub(crate) const CACHE_AWARE_MATCH_RATIO: &str = "smg_cache_aware_match_ratio";
pub(crate) const CACHE_AWARE_POLICY_BRANCH_TOTAL: &str = "smg_cache_aware_policy_branch_total";
pub(crate) const SELECTION_DECISIONS_TOTAL: &str = "smg_selection_decisions_total";
pub(crate) const MEMBERS_OUTSIDE_LIST: &str = "smg_grand_central_members_outside_list";
pub(crate) const OVERLOAD_FLIPS_TOTAL: &str = "smg_grand_central_overload_flips_total";
pub(crate) const LIFECYCLE_FAULTS_TOTAL: &str = "smg_grand_central_lifecycle_faults_total";
/// The name stays a literal here, as every series this module declares, because the metrics page's
/// guard reads them; a case holds it to the engine's.
pub(crate) const POLICY_FAULTS_TOTAL: &str = "smg_policy_faults_total";
pub(crate) const POLICY_COPIES_FAULTS_TOTAL: &str = "smg_policy_copies_faults_total";
/// A scrape adds what each count grew by; one read under another policy document is added whole, as
/// a document starts its counts at zero.
pub(crate) const POLICY_SHADOW_DECISIONS_TOTAL: &str = "smg_policy_compare_decisions_total";
pub(crate) const WORKER_HEALTH_CHECKS_TOTAL: &str = "smg_worker_health_checks_total";
pub(crate) const ENGINE_RUNNING_REQUESTS: &str = "smg_engine_running_requests";
pub(crate) const ENGINE_WAITING_REQUESTS: &str = "smg_engine_waiting_requests";
pub(crate) const ENGINE_TOKEN_USAGE: &str = "smg_engine_token_usage";
pub(crate) const ENGINE_CACHE_HIT_RATE: &str = "smg_engine_cache_hit_rate";
pub(crate) const ENGINE_KV_CAPACITY_TOKENS: &str = "smg_engine_kv_capacity_tokens";
pub(crate) const WORKERS_OVERLOADED: &str = "smg_workers_overloaded";
pub(crate) const WORKER_STALLED: &str = "smg_worker_stalled";
pub(crate) const CIRCUIT_BREAKERS_OPEN: &str = "smg_grand_central_circuit_breakers_open";
pub(crate) const KV_INDEX_BLOCKS: &str = "smg_kv_index_blocks";
pub(crate) const KV_INDEX_ENTRIES: &str = "smg_kv_index_entries";
pub(crate) const KV_EVENT_BATCHES_TOTAL: &str = "smg_kv_event_batches_total";
pub(crate) const KV_EVENT_RESYNCS_TOTAL: &str = "smg_kv_event_resyncs_total";
pub(crate) const KV_EVENT_GAPS_TOTAL: &str = "smg_kv_event_gaps_total";
pub(crate) const KV_EVENT_MISSED_BATCHES_TOTAL: &str = "smg_kv_event_missed_batches_total";
pub(crate) const KV_EVENT_STREAM_ERRORS_TOTAL: &str = "smg_kv_event_stream_errors_total";
pub(crate) const KV_EVENT_SUBSCRIPTION_FAILURES_TOTAL: &str =
    "smg_kv_event_subscription_failures_total";
pub(crate) const KV_EVENT_DEGRADED_RANKS: &str = "smg_kv_event_degraded_ranks";
pub(crate) const KV_EVENTS_UNAVAILABLE: &str = "smg_kv_events_unavailable";

const SCRAPES_WAITING: usize = 32;

pub(crate) struct Metrics {
    handle: PrometheusHandle,
    state: [Gauge; 5],
    synced: Gauge,
    lag: Gauge,
    off: Gauge,
    mismatches: Mismatches,
    mismatch_gauge: Gauge,
    restores: Counter,
    /// The lease's takeovers, `synced="false"` first, from the state's sample.
    takeovers: [Counter; 2],
    step_failures: [Counter; FailedStep::KINDS.len()],
    election: OnceLock<Arc<StepFailures>>,
    list_unproven: Gauge,
    hello: [[Counter; 2]; 2],
    hello_restores: RestoreCounts,
    loads: LoadCounters,
    probes: [[OnceLock<Counter>; 2]; 4],
    decides: DecideCounters,
    outside: [Gauge; 2],
    overload_flips: Counter,
    lifecycle_faults: Counter,
    policy_faults: [Counter; 3],
    policy_copies_faults: [Counter; 3],
    render_queue: SerialTurn,
    /// Held from a scrape's sample of the state to the end of its render, so no other scrape writes
    /// the gauges between, and one scrape reads a shadow count and adds its growth in one turn.
    scrape: Mutex<ShadowsRead>,
    recorder: PrometheusRecorder,
    spec: OnceLock<SpecSeries>,
    held_loads: OnceLock<HeldLoads>,
    held_kv: OnceLock<HeldKv>,
}

struct HeldLoads {
    registry: Arc<WorkerRegistry<Members>>,
    loads: LoadReceiver,
}

impl HeldLoads {
    fn render(&self, page: &mut String, leads: bool) {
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
                WORKER_STALLED,
                "Liveness veto on a worker: 1 while routing skips it, by worker and reason",
            ),
            (
                CIRCUIT_BREAKERS_OPEN,
                "Workers whose circuit breaker on this controller is open and inside its timeout: a filter that reads the breaker, such as healthy, keeps them out of a decision",
            ),
        ];
        for (name, description) in descriptions {
            recorder.describe_gauge(KeyName::from_const_str(name), None, description.into());
        }
        let metadata = Metadata::new(module_path!(), Level::INFO, Some(module_path!()));
        let open = self.for_each_sample(leads, |key, value| {
            recorder.register_gauge(&key, &metadata).set(value);
        });
        recorder
            .register_gauge(&Key::from_name(CIRCUIT_BREAKERS_OPEN), &metadata)
            .set(f64::from(open));
        page.push_str(&recorder.handle().render());
    }

    /// Returns the count of open breakers ([`breaker_open`]).
    fn for_each_sample(&self, leads: bool, mut sample: impl FnMut(Key, f64)) -> u32 {
        let workers = self.registry.get_all_with_ids();
        let loads = Arc::clone(&self.loads.borrow());
        let mut overloaded = BTreeMap::<Label, u32>::new();
        let mut open = 0;
        for (id, worker) in workers {
            open += u32::from(breaker_open(worker.as_ref()));
            let models = model_labels(worker.as_ref());
            let flagged = u32::from(worker.is_overloaded());
            for model in &models {
                *overloaded.entry(model.clone()).or_default() += flagged;
            }
            let stall = worker.stall_reason().filter(|_| leads);
            let report = loads.report_or_kept_for(&worker);
            if stall.is_none() && report.is_none() {
                continue;
            }
            let address = worker_label(&id, worker.as_ref());
            if let Some(reason) = stall {
                sample(
                    Key::from_parts(
                        WORKER_STALLED,
                        vec![
                            address.clone(),
                            Label::from_static_parts("reason", reason.as_str()),
                        ],
                    ),
                    1.0,
                );
            }
            let Some(report) = report else {
                continue;
            };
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
        open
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
                "KV event ranks whose index may be stale after an unreplayed gap or a partial relay snapshot, or, on the controller, whose row the model's KV index refused, by worker",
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
                "KV event batches by worker and disposition (applied, stale, snapshot, load_only, other_rank, not_indexed: a batch of events on a stream opened for load records alone, one whose rank fits no rank, or, on the controller, one for a row the model's KV index refused)",
            ),
            (
                KV_EVENT_RESYNCS_TOTAL,
                "KV event rank resyncs by worker and reason (out_of_range, data_loss, publisher_restart, gap_cleared, snapshot, member_joined)",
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
            (
                KV_EVENT_SUBSCRIPTION_FAILURES_TOTAL,
                "KV event subscription failures by worker and reason: a failed task (panic, join_error) or a row the model's KV index refused (intern_failed); a refused retry counts again",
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
        let rows = self.objects.kv_tables().map(|tables| {
            let mut entries = BTreeMap::<Label, usize>::new();
            for (model, count) in tables.index_entries() {
                let label = literal_label("model", intern_model_label(&model));
                *entries.entry(label).or_default() += count;
            }
            for (model, count) in entries {
                set_gauge(KV_INDEX_ENTRIES, vec![model], count as f64);
            }
            // The refusals first: a row that takes a lane between the reads shows its lane.
            let refused = tables.refused_rows();
            (tables.lane_metrics(), refused)
        });
        for (id, worker) in self.objects.registry().get_all_with_ids() {
            let of_row = rows.as_ref().and_then(|(lanes, refused)| {
                let row = self.objects.standing_of(&id, &worker)?.row;
                let (stands, refusals) = refused.get(&row).copied().unwrap_or_default();
                let lane = lanes.get(&row).copied();
                let lane = lane.or_else(|| stands.then_some((0, true)));
                Some((lane, refusals))
            });
            let (lane, refusals) = of_row.unwrap_or_default();
            let totals = worker.runtime_state().and_then(|rt| rt.kv_event_totals());
            if lane.is_none() && refusals == 0 && totals.is_none() {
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
            if refusals > 0 {
                set_counter(
                    KV_EVENT_SUBSCRIPTION_FAILURES_TOTAL,
                    vec![
                        address.clone(),
                        Label::from_static_parts("reason", "intern_failed"),
                    ],
                    refusals,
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
            // Seeded for parity with `init_kv_event_counters`: nothing here resyncs in place (the
            // controller's sink has no `take_resync`) and `KvEventTotals` has no slot to count it.
            if seeded {
                set_counter(
                    KV_EVENT_RESYNCS_TOTAL,
                    vec![
                        address.clone(),
                        Label::from_static_parts("reason", "member_joined"),
                    ],
                    0,
                );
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

/// An object that is not a [`BasicWorker`] states no breaker.
fn breaker_open(worker: &dyn Worker) -> bool {
    let object = worker.as_any().downcast_ref::<BasicWorker>();
    object.is_some_and(|object| object.circuit_breaker.load().open_window_left().is_some())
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

struct SpecSeries {
    generations: Arc<Generations>,
    generation: Gauge,
    applied: Counter,
    rejected: Counter,
    file_differs: Gauge,
    file_fault: Gauge,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoadTotals {
    pub(crate) polls: PollTotals,
    pub(crate) overload_flips: u64,
    pub(crate) probes: ProbeTotals,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProbeTotals {
    pub(crate) counts: [[u64; 2]; 4],
}

impl ProbeTotals {
    pub(crate) const TYPES: [WorkerType; 4] = [
        WorkerType::Regular,
        WorkerType::Prefill,
        WorkerType::Decode,
        WorkerType::Encode,
    ];
    const RESULTS: [&str; 2] = [CB_FAILURE, CB_SUCCESS];

    pub(crate) const fn slot(worker_type: WorkerType) -> usize {
        match worker_type {
            WorkerType::Regular => 0,
            WorkerType::Prefill => 1,
            WorkerType::Decode => 2,
            WorkerType::Encode => 3,
        }
    }
}

const REASONS: [&str; 6] = [
    "transport",
    "answer",
    "deadline",
    "no_load",
    "unsupported",
    "client",
];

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

struct LoadCounters {
    polls: [Counter; 3],
    poll_failures: [Counter; 6],
    scrapes: Counter,
    scrape_failures: [Counter; 6],
    rows: Counter,
    values_dropped: Counter,
}

struct DecideCounters {
    busy: [Counter; 9],
    no_decision: [Counter; 7],
    hashes_cut: Counter,
    dropped: [Counter; 2],
    /// `none`, `ended`.
    again: [Counter; 2],
    undialed: Counter,
    outlasted: Counter,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Scraped<'a> {
    pub(crate) store: StoreStats,
    pub(crate) copies_faults: EngineFaults,
    pub(crate) outside: [u32; 2],
    pub(crate) list_unproven: bool,
    pub(crate) shadows: Option<&'a MemoryStore>,
}

impl Metrics {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::observing(Mismatches::default(), RestoreCounts::default())
    }

    /// No histogram lives on the recorder, so it needs no upkeep task: [`DECIDE_SECONDS`] is
    /// written beside its render.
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
            "Steps of this replica's election that failed, by kind: renew (a step or a release of the lease's holder returned an error), renew_late (a renewal landed on a fence that had closed), take (a step of a replica that held no lease, or its write of a term it was told, returned an error)".into(),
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
            KeyName::from_const_str(POLICY_COPIES_FAULTS_TOTAL),
            None,
            "Panics the controller's copies engine held under its own catches, by kind: decision (a copy decision that panicked), event (a stage at a word Grand Central told it), upkeep (a step of the copies engine's upkeep)"
                .into(),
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
        let policy_copies_faults =
            POLICY_FAULT_KINDS.map(|kind| counter(POLICY_COPIES_FAULTS_TOTAL, "kind", kind));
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
            policy_copies_faults,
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
                KeyName::from_const_str(SPEC_FILE_FAULT),
                None,
                "1 from a failed or refused reading of this replica's spec file until one passes, 0 otherwise: a refusal for its generation line alone reads 0".into(),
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
                file_fault: self
                    .recorder
                    .register_gauge(&Key::from_name(SPEC_FILE_FAULT), &metadata),
                generations,
            }
        });
    }

    pub(super) fn election(&self, failed: Arc<StepFailures>) {
        let _ = self.election.set(failed);
    }

    pub(super) fn worker_loads(&self, registry: Arc<WorkerRegistry<Members>>, loads: LoadReceiver) {
        let _ = self.held_loads.set(HeldLoads { registry, loads });
    }

    pub(super) fn worker_kv(&self, objects: Arc<Objects<Members>>) {
        let _ = self.held_kv.set(HeldKv { objects });
    }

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
            // A reading between the two may move the file: a fault then hides a difference.
            let fault = spec.generations.file_faulted();
            let differs = !fault && spec.generations.file_differs(sample.synced);
            spec.file_differs.set(if differs { 1.0 } else { 0.0 });
            spec.file_fault.set(if fault { 1.0 } else { 0.0 });
        }
        self.observe_decides(decides);
        self.observe_store(store().into(), sample.leads, &mut one);
        let mut page = self.handle.render();
        write_decide_seconds(decides, &mut page);
        write_match_ratio(decides, &mut page);
        write_selection_series(decides, &mut page);
        if let Some(held) = self.held_loads.get() {
            held.render(&mut page, sample.leads);
        }
        if let Some(held) = self.held_kv.get() {
            held.render(&mut page);
        }
        page
    }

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

    fn observe_store(
        &self,
        Scraped {
            store: counts,
            copies_faults,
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
        // Both engines' counts stand for the store's life, whichever document
        // each rose under: each series is set to its count as read.
        let held = counts.engine_faults;
        let read = [held.decisions, held.events, held.upkeep];
        for (counter, count) in self.policy_faults.iter().zip(read) {
            counter.absolute(count);
        }
        let copies = [
            copies_faults.decisions,
            copies_faults.events,
            copies_faults.upkeep,
        ];
        for (counter, count) in self.policy_copies_faults.iter().zip(copies) {
            counter.absolute(count);
        }
        if let Some(store) = shadows {
            self.observe_shadows(store, last);
        }
    }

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

fn write_selection_series(counts: &DecideStats, page: &mut String) {
    let branches = counts.selection_branches();
    if branches.iter().any(|&count| count != 0) {
        let name = CACHE_AWARE_POLICY_BRANCH_TOTAL;
        let help =
            "Cache-aware selection branch of the policy engine's picks under selection=\"engine\"";
        let _ = writeln!(page, "\n# HELP {name} {help}\n# TYPE {name} counter");
        for (branch, count) in CacheAwareBranch::ALL.into_iter().zip(branches) {
            if count != 0 {
                let branch = branch.as_str();
                let _ = writeln!(
                    page,
                    "{name}{{selection=\"engine\",branch=\"{branch}\"}} {count}"
                );
            }
        }
    }
    let outcomes = counts.selection_outcomes();
    if outcomes.iter().any(|&count| count != 0) {
        let name = SELECTION_DECISIONS_TOTAL;
        let help =
            "Cache-aware picks of the policy engine by prefix outcome under selection=\"engine\"";
        let _ = writeln!(page, "\n# HELP {name} {help}\n# TYPE {name} counter");
        for (outcome, count) in SelectionOutcome::ALL.into_iter().zip(outcomes) {
            if count != 0 {
                let outcome = outcome.as_str();
                let _ = writeln!(
                    page,
                    "{name}{{selection=\"engine\",outcome=\"{outcome}\"}} {count}"
                );
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/metrics/tests.rs"]
pub(super) mod tests;
