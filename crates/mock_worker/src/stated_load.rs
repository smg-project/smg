//! The load a test states for a worker through the admin API
//! (`POST /admin/load/{worker}`). The fields it names are reported in the
//! place of the worker's own counts on every road a load report leaves by:
//! the HTTP `/v1/loads` answer, a gRPC `GetLoads` answer, a pushed load
//! record and a ZMQ rank's stats. A field it does not name keeps the
//! worker's own count. The statement stands until a later one replaces it
//! or `DELETE` clears it.
//!
//! The admin API finds a worker's statement by name. A gRPC stream keeps
//! the same source from its [`Registration`] to avoid a fleet lookup on
//! each tick. Each report takes one [`Current`] for all its ranks.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock, PoisonError, RwLock,
    },
};

use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use smg_grpc_client::common_proto::NamedValue;

use crate::engine::LoadSnapshot;

/// The fields of one statement, for a worker or for one rank of it. A field
/// is `None` where the test named none: the worker's own count stands.
#[derive(Clone, Default)]
pub(crate) struct Fields {
    pub(crate) num_running_reqs: Option<i32>,
    pub(crate) num_waiting_reqs: Option<i32>,
    num_waiting_uncached_tokens: Option<i32>,
    pub(crate) num_used_tokens: Option<i32>,
    pub(crate) max_total_num_tokens: Option<i32>,
    max_running_requests: Option<i32>,
    pub(crate) token_usage: Option<f64>,
    /// A test can state that an optional figure is absent (`null`), even on a
    /// rank that counts it.
    pub(crate) num_resident_tokens: Option<Option<i64>>,
    pub(crate) active_token_usage: Option<Option<f64>>,
    pub(crate) values: Option<Arc<Vec<NamedValue>>>,
}

fn read<T: DeserializeOwned>(field: &str, value: &Value) -> Result<T, String> {
    T::deserialize(value).map_err(|e| format!("{field}: {e}"))
}

/// A count as a statement gives it: not negative, since a pushed record and
/// a ZMQ rank's stats carry it unsigned, and one statement reads the same on
/// every road.
fn count<T>(field: &str, value: &Value) -> Result<T, String>
where
    T: DeserializeOwned + Default + PartialOrd + std::fmt::Display,
{
    let count: T = read(field, value)?;
    if count < T::default() {
        return Err(format!("{field}: a count is not negative, got {count}"));
    }
    Ok(count)
}

fn named_value(item: &Value) -> Result<NamedValue, String> {
    let object = item.as_object().ok_or("expected a named value object")?;
    let mut named = NamedValue::default();
    for (key, value) in object {
        match key.as_str() {
            "name" => named.name = read(key, value)?,
            "value" => named.value = read(key, value)?,
            "unit" => named.unit = read(key, value)?,
            "age_ms" => named.age_ms = read(key, value)?,
            _ => return Err(format!("unknown field {key}")),
        }
    }
    for key in ["name", "value"] {
        if !object.contains_key(key) {
            return Err(format!("missing field {key}"));
        }
    }
    Ok(named)
}

impl Fields {
    fn set(&mut self, key: &str, value: &Value) -> Result<(), String> {
        match key {
            "num_running_reqs" => self.num_running_reqs = Some(count(key, value)?),
            "num_waiting_reqs" => self.num_waiting_reqs = Some(count(key, value)?),
            "num_waiting_uncached_tokens" => {
                self.num_waiting_uncached_tokens = Some(count(key, value)?);
            }
            "num_used_tokens" => self.num_used_tokens = Some(count(key, value)?),
            "max_total_num_tokens" => self.max_total_num_tokens = Some(count(key, value)?),
            "max_running_requests" => self.max_running_requests = Some(count(key, value)?),
            "token_usage" => self.token_usage = Some(read(key, value)?),
            "num_resident_tokens" => {
                self.num_resident_tokens = Some(if value.is_null() {
                    None
                } else {
                    Some(count(key, value)?)
                });
            }
            "active_token_usage" => self.active_token_usage = Some(read(key, value)?),
            "values" => {
                let items = value.as_array().ok_or("values: expected an array")?;
                self.values = Some(Arc::new(
                    items
                        .iter()
                        .enumerate()
                        .map(|(i, item)| {
                            named_value(item).map_err(|why| format!("values[{i}]: {why}"))
                        })
                        .collect::<Result<_, _>>()?,
                ));
            }
            _ => return Err(format!("unknown field {key}")),
        }
        Ok(())
    }

    /// The named values a report carries: the stated ones, else the worker's
    /// own ([`Current::overlay`] fills them in), else none.
    pub(crate) fn into_values(self) -> Vec<NamedValue> {
        self.values.map(Arc::unwrap_or_clone).unwrap_or_default()
    }
}

/// One statement: the posted body, which `GET` answers with, and its fields
/// as each report reads them, for the worker and by rank.
struct StatedLoad {
    body: Value,
    fields: Fields,
    ranks: Option<Vec<Fields>>,
}

struct Worker {
    ranks: usize,
    source: Arc<Source>,
}

/// A stream keeps its registration's source even if another worker takes the port.
#[derive(Default)]
pub(crate) struct Source {
    load: OnceLock<RwLock<Current>>,
}

impl Source {
    pub(crate) fn current(&self) -> Current {
        self.load.get().map_or_else(Current::default, |load| {
            load.read().unwrap_or_else(PoisonError::into_inner).clone()
        })
    }

    fn replace(&self, stated: Option<Arc<StatedLoad>>) {
        let mut load = self
            .load
            .get_or_init(RwLock::default)
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        load.once |= stated.is_some();
        load.stated = stated;
    }
}

type Workers = HashMap<String, Worker>;

fn registry() -> &'static RwLock<Workers> {
    static WORKERS: OnceLock<RwLock<Workers>> = OnceLock::new();
    WORKERS.get_or_init(RwLock::default)
}

/// Reports that look up a worker by name can skip the registry until the first POST.
static EVER_STATED: AtomicBool = AtomicBool::new(false);

/// A worker's place in the registry, held while the worker serves. Its end
/// takes the worker out: the load routes answer a stopped worker's name as
/// unknown, and its ranks bind no later statement of the fleet. A later
/// registration under the same name takes the entry, and the end of the
/// earlier one then leaves it alone.
#[must_use = "the worker leaves the registry where this is dropped"]
pub(crate) struct Registration {
    worker: String,
    source: Arc<Source>,
}

impl Registration {
    pub(crate) fn source(&self) -> Arc<Source> {
        Arc::clone(&self.source)
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut workers = registry().write().unwrap_or_else(PoisonError::into_inner);
        if workers
            .get(&self.worker)
            .is_some_and(|entry| Arc::ptr_eq(&entry.source, &self.source))
        {
            workers.remove(&self.worker);
        }
    }
}

/// A worker that starts, by name, with the number of ranks it reports by:
/// the load routes accept the name while the answer is held. The name starts
/// clean, as its script does ([`crate::script::register`]): a port a stopped
/// worker of this process had, bound again, hands its successor no stated
/// load. Registered ahead of the script's name, which lists the worker in
/// the fleet: a test that finds the worker there can state its load.
pub(crate) fn register(worker: &str, ranks: usize) -> Registration {
    let source = Arc::new(Source::default());
    let entry = Worker {
        ranks,
        source: Arc::clone(&source),
    };
    registry()
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(worker.to_string(), entry);
    Registration {
        worker: worker.to_string(),
        source,
    }
}

/// The answer of the load routes: the worker's name with the body stated for
/// it, `null` where none is, and under `all` every worker's. `None` for a
/// name no worker of the process has.
fn answer(workers: &Workers, name: &str) -> Option<Value> {
    let row = |name: &str, worker: &Worker| {
        let load = worker.source.current();
        let stated = load.stated.as_ref().map(|stated| &stated.body);
        json!({ "worker": name, "stated": stated })
    };
    if name == "all" {
        let mut entries: Vec<_> = workers.iter().collect();
        entries.sort_unstable_by_key(|&(name, _)| name);
        let rows: Vec<_> = entries
            .into_iter()
            .map(|(name, worker)| row(name, worker))
            .collect();
        Some(json!({ "workers": rows }))
    } else {
        workers.get(name).map(|worker| row(name, worker))
    }
}

/// What is stated for `worker` now (`GET /admin/load/{worker}`).
pub(crate) fn status(worker: &str) -> Option<Value> {
    answer(
        &registry().read().unwrap_or_else(PoisonError::into_inner),
        worker,
    )
}

/// Replaces what is stated for `name` (`all`: for every worker) with `body`,
/// or clears it with `None`, and answers as [`status`] does. A body that
/// does not parse, or whose `ranks` do not count the ranks of a worker it
/// addresses, is refused with the reason, and what was stated stands.
pub(crate) fn replace(name: &str, body: Option<Value>) -> Result<Option<Value>, String> {
    let stated = body.map(StatedLoad::parse).transpose()?.map(Arc::new);
    let mut workers = registry().write().unwrap_or_else(PoisonError::into_inner);
    if let Some(ranks) = stated.as_ref().and_then(|load| load.ranks.as_ref()) {
        let mismatch = if name == "all" {
            workers
                .iter()
                .filter(|(_, entry)| entry.ranks != ranks.len())
                .min_by_key(|&(worker, _)| worker)
        } else {
            workers
                .get_key_value(name)
                .filter(|(_, entry)| entry.ranks != ranks.len())
        };
        if let Some((worker, entry)) = mismatch {
            return Err(format!(
                "ranks: {worker} reports {} ranks, got {}",
                entry.ranks,
                ranks.len()
            ));
        }
    }
    if name == "all" {
        for entry in workers.values_mut() {
            entry.source.replace(stated.clone());
        }
    } else {
        let Some(entry) = workers.get_mut(name) else {
            return Ok(None);
        };
        entry.source.replace(stated.clone());
    }
    if stated.is_some() {
        EVER_STATED.store(true, Ordering::SeqCst);
    }
    Ok(answer(&workers, name))
}

/// What is stated for a worker at the moment a report is made.
#[derive(Clone, Default)]
pub(crate) struct Current {
    stated: Option<Arc<StatedLoad>>,
    once: bool,
}

/// What is stated for `worker`, read once for a report: a poll of several
/// ranks lays one statement over all its rows.
pub(crate) fn current(worker: &str) -> Current {
    if !EVER_STATED.load(Ordering::SeqCst) {
        return Current::default();
    }
    registry()
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .get(worker)
        .map_or_else(Current::default, |entry| entry.source.current())
}

impl Current {
    /// Whether a test stated a load for the worker since it started, cleared
    /// since or not: a road that pushes a report only with a request's
    /// outputs (a ZMQ rank) reports from then on, so that what a gateway
    /// holds follows a clear as it follows a statement.
    pub(crate) fn stated_once(&self) -> bool {
        self.once
    }

    /// Lays the fields stated for `rank` over the snapshot its wire is about
    /// to report, and hands back what a snapshot does not hold: the active
    /// KV usage and the named values, which are the worker's own
    /// (`own_values`) where the test stated none.
    pub(crate) fn overlay(
        &self,
        rank: usize,
        load: &mut LoadSnapshot,
        own_values: impl FnOnce() -> Vec<NamedValue>,
    ) -> Fields {
        let mut fields = self
            .stated
            .as_ref()
            .map_or_else(Fields::default, |stated| stated.over(rank, load));
        if fields.values.is_none() {
            let values = own_values();
            fields.values = (!values.is_empty()).then(|| Arc::new(values));
        }
        fields
    }
}

impl StatedLoad {
    fn parse(body: Value) -> Result<Self, String> {
        let object = body.as_object().ok_or("body: expected a load object")?;
        let mut fields = Fields::default();
        for (key, value) in object {
            if key != "ranks" {
                fields.set(key, value)?;
            }
        }
        let ranks = if let Some(ranks) = object.get("ranks") {
            let ranks = ranks.as_array().ok_or("ranks: expected an array")?;
            let mut rows = Vec::with_capacity(ranks.len());
            for (index, rank) in ranks.iter().enumerate() {
                let object = rank
                    .as_object()
                    .ok_or_else(|| format!("ranks[{index}]: expected a load object"))?;
                let mut row = fields.clone();
                for (key, value) in object {
                    row.set(key, value)
                        .map_err(|why| format!("ranks[{index}]: {why}"))?;
                }
                rows.push(row);
            }
            Some(rows)
        } else {
            None
        };
        Ok(Self {
            body,
            fields,
            ranks,
        })
    }

    /// The fields stated for `rank` (the worker's, where no list of ranks is
    /// stated), with those a snapshot holds laid over `load`.
    fn over(&self, rank: usize, load: &mut LoadSnapshot) -> Fields {
        let fields = self
            .ranks
            .as_ref()
            .and_then(|rows| rows.get(rank))
            .unwrap_or(&self.fields)
            .clone();
        load.num_running_reqs = fields.num_running_reqs.unwrap_or(load.num_running_reqs);
        load.num_waiting_reqs = fields.num_waiting_reqs.unwrap_or(load.num_waiting_reqs);
        load.num_waiting_uncached_tokens = fields
            .num_waiting_uncached_tokens
            .unwrap_or(load.num_waiting_uncached_tokens);
        load.num_used_tokens = fields.num_used_tokens.unwrap_or(load.num_used_tokens);
        load.max_total_num_tokens = fields
            .max_total_num_tokens
            .unwrap_or(load.max_total_num_tokens);
        load.max_running_requests = fields
            .max_running_requests
            .unwrap_or(load.max_running_requests);
        load.token_usage = fields.token_usage.unwrap_or(load.token_usage);
        load.num_resident_tokens = fields
            .num_resident_tokens
            .unwrap_or(load.num_resident_tokens);
        fields
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_statement_changes_only_the_named_fields_of_each_snapshot() {
        let worker = "overlay:counts";
        let _serving = register(worker, 1);
        let body = json!({
            "num_waiting_reqs": 4, "num_waiting_uncached_tokens": 25,
            "num_used_tokens": 0, "max_total_num_tokens": 250,
            "max_running_requests": 8, "num_resident_tokens": 5,
            "token_usage": 0.75, "active_token_usage": 0.5
        });
        replace(worker, Some(body))
            .unwrap()
            .expect("registered worker");
        for running in [2, 7] {
            let own = LoadSnapshot {
                num_used_tokens: 14,
                gen_throughput: 22.5,
                prefill_throughput: Some(150.0),
                ..LoadSnapshot::canned(running)
            };
            let mut report = own.clone();
            let fields = current(worker).overlay(0, &mut report, || {
                vec![NamedValue {
                    name: "from-flag".into(),
                    ..Default::default()
                }]
            });
            assert_eq!(
                report,
                LoadSnapshot {
                    num_waiting_reqs: 4,
                    num_waiting_uncached_tokens: 25,
                    num_used_tokens: 0,
                    max_total_num_tokens: 250,
                    max_running_requests: 8,
                    num_resident_tokens: Some(5),
                    token_usage: 0.75,
                    ..own
                }
            );
            assert_eq!(fields.active_token_usage, Some(Some(0.5)));
            assert_eq!(fields.into_values()[0].name, "from-flag");
        }
    }

    #[test]
    fn a_rank_can_state_zero_no_resident_count_and_an_empty_list() {
        let worker = "overlay:ranks";
        let _serving = register(worker, 2);
        let body = json!({
            "num_running_reqs": 5, "num_resident_tokens": 17,
            "values": [{"name": "delay", "value": 7}],
            "ranks": [{}, {"num_running_reqs": 0, "num_resident_tokens": null, "values": []}]
        });
        replace(worker, Some(body))
            .unwrap()
            .expect("registered worker");
        let mut snapshot = LoadSnapshot::canned(1);
        let first = current(worker).overlay(0, &mut snapshot, Vec::new);
        assert_eq!(
            (snapshot.num_running_reqs, snapshot.num_resident_tokens),
            (5, Some(17))
        );
        assert_eq!(
            first.into_values(),
            [NamedValue {
                name: "delay".into(),
                value: 7.0,
                unit: String::new(),
                age_ms: None
            }]
        );
        let second = current(worker).overlay(1, &mut snapshot, || vec![NamedValue::default()]);
        assert_eq!(
            (snapshot.num_running_reqs, snapshot.num_resident_tokens),
            (0, None)
        );
        assert!(second.values.is_some_and(|values| values.is_empty()));
    }

    #[test]
    fn a_name_registered_again_starts_with_nothing_stated() {
        let worker = "overlay:again";
        let first = register(worker, 1);
        let old_source = first.source();
        replace(worker, Some(json!({"num_running_reqs": 3})))
            .unwrap()
            .expect("registered worker");
        assert!(current(worker).stated_once());
        let second = register(worker, 1);
        let clean = Some(json!({"worker": worker, "stated": null}));
        assert_eq!(status(worker), clean);
        let mut snapshot = LoadSnapshot::canned(1);
        let now = current(worker);
        let fields = now.overlay(0, &mut snapshot, Vec::new);
        assert_eq!(snapshot.num_running_reqs, 1);
        assert!(fields.num_running_reqs.is_none());
        assert!(!now.stated_once());

        // The end of the earlier registration leaves its successor's entry,
        // and the end of that one takes the name out.
        drop(first);
        assert_eq!(status(worker), clean);
        replace(worker, Some(json!({"num_running_reqs": 5})))
            .expect("valid statement")
            .expect("registered worker");
        old_source.current().overlay(0, &mut snapshot, Vec::new);
        assert_eq!(snapshot.num_running_reqs, 3);
        second
            .source()
            .current()
            .overlay(0, &mut snapshot, Vec::new);
        assert_eq!(snapshot.num_running_reqs, 5);
        drop(second);
        assert_eq!(status(worker), None);
        assert_eq!(replace(worker, Some(json!({}))), Ok(None));
    }

    #[test]
    fn a_stopped_workers_ranks_bind_no_statement_of_the_fleet() {
        // Two names of this case alone: the fleet's other workers take a
        // list of one rank or refuse it by their own count.
        let (two, one) = ("fleet:two-ranks", "fleet:one-rank");
        let stopped = register(two, 2);
        let _serving = register(one, 1);
        let ranks = json!({"ranks": [{"num_running_reqs": 1}]});
        let refused = replace(two, Some(ranks.clone())).expect_err("two ranks, a list of one");
        assert!(refused.contains(two), "{refused}");
        drop(stopped);
        assert_eq!(replace(two, Some(ranks.clone())), Ok(None));
        assert_eq!(
            replace(one, Some(ranks.clone())),
            Ok(Some(json!({"worker": one, "stated": ranks})))
        );
    }

    #[test]
    fn a_negative_count_is_refused_by_name() {
        let worker = "overlay:negative";
        let _serving = register(worker, 1);
        for field in [
            "num_running_reqs",
            "num_waiting_reqs",
            "num_waiting_uncached_tokens",
            "num_used_tokens",
            "max_total_num_tokens",
            "max_running_requests",
            "num_resident_tokens",
        ] {
            let refused = replace(worker, Some(json!({field: -1}))).expect_err(field);
            assert!(refused.contains(field), "{refused}");
        }
        assert_eq!(
            status(worker),
            Some(json!({"worker": worker, "stated": null}))
        );
    }
}
