//! The engine load record read as the per-rank snapshot of a load report and as the record the
//! worker's load report and liveness read.

use std::{sync::Arc, time::Duration};

use crate::{
    common_proto as common,
    value_bounds::{stands, MAX_VALUES},
    worker::{
        EngineMemoryMetricsSnapshot, EngineQueueMetricsSnapshot, LoadRecord, LoadTelemetry,
        NamedValue, SchedulerLoadSnapshot,
    },
};

fn read_values(values: &[common::NamedValue]) -> Vec<NamedValue> {
    let mut named: Vec<NamedValue> = Vec::with_capacity(values.len().min(MAX_VALUES));
    for sample in values.iter().take(MAX_VALUES) {
        if stands(&sample.name, &sample.unit, sample.value, &named) {
            named.push(NamedValue::from(sample));
        }
    }
    named
}

impl From<&common::NamedValue> for NamedValue {
    fn from(stated: &common::NamedValue) -> Self {
        Self {
            name: Arc::from(stated.name.as_str()),
            unit: Arc::from(stated.unit.as_str()),
            value: stated.value,
            age_ms: stated.age_ms,
        }
    }
}

fn active_usage_is_finite(record: &common::EngineLoad) -> bool {
    record
        .active_token_usage
        .unwrap_or(record.token_usage)
        .is_finite()
}

/// A part the record left out is at the type's default and bears no mark; a reader of named values
/// takes the record's entry from [`LoadRecord::snapshot`], which marks it.
impl From<&common::EngineLoad> for SchedulerLoadSnapshot {
    fn from(record: &common::EngineLoad) -> Self {
        let values = read_values(&record.values);
        let signed = |value: u32| i32::try_from(value).unwrap_or(i32::MAX);
        let f0 = |v: f64| if v.is_finite() { v } else { 0.0 };
        let opt = |v: Option<f64>| v.filter(|x| x.is_finite());
        // Non-finite usage reads as full so unknown pressure never looks idle.
        let usage = |v: f64| if v.is_finite() { v } else { 1.0 };
        let disagg = record.disaggregation.as_ref();
        let token_usage = usage(record.token_usage);
        Self {
            is_placeholder: record.dp_rank_count == Some(0),
            active_token_usage: record.active_token_usage.map(usage),
            kept: if active_usage_is_finite(record) {
                LoadTelemetry::empty()
            } else {
                LoadTelemetry::UNVERIFIED_ACTIVE_USAGE
            },
            num_resident_tokens: record
                .num_resident_tokens
                .map(|tokens| i64::try_from(tokens).unwrap_or(i64::MAX)),
            num_running_reqs: signed(record.running_requests),
            num_waiting_reqs: signed(record.waiting_requests),
            num_waiting_uncached_tokens: record.waiting_uncached_tokens.map_or(0, signed),
            prefill_pending_tokens: record.prefill_pending_tokens,
            num_total_reqs: signed(
                record
                    .running_requests
                    .saturating_add(record.waiting_requests),
            ),
            num_used_tokens: record.num_used_tokens.unwrap_or(0),
            max_total_num_tokens: record.max_total_num_tokens.unwrap_or(0),
            token_usage,
            gen_throughput: f0(record.gen_throughput),
            prefill_throughput: opt(record.prefill_throughput),
            estimated_running_prefill_tokens: opt(record.estimated_running_prefill_tokens),
            estimated_prefill_token_rate: opt(record.estimated_prefill_token_rate),
            cache_hit_rate: opt(record.cache_hit_rate).unwrap_or(0.0),
            utilization: token_usage,
            max_running_requests: signed(record.max_running_requests),
            memory: record
                .memory
                .as_ref()
                .map(|memory| EngineMemoryMetricsSnapshot {
                    weight_gb: f0(memory.weight_gb),
                    kv_cache_gb: f0(memory.kv_cache_gb),
                    graph_gb: f0(memory.graph_gb),
                    token_capacity: memory.token_capacity,
                }),
            queues: record
                .queues
                .as_ref()
                .map(|queues| EngineQueueMetricsSnapshot {
                    waiting: queues.waiting,
                    grammar: queues.grammar,
                    paused: queues.paused,
                    retracted: queues.retracted,
                }),
            kv_transfer_latency_ms: opt(disagg.map(|d| d.kv_transfer_latency_ms)),
            kv_transfer_speed_gb_s: opt(disagg.map(|d| d.kv_transfer_speed_gb_s)),
            prefill_queue_reqs: disagg.map(|d| {
                d.prefill_prealloc_queue_reqs
                    .saturating_add(d.prefill_inflight_queue_reqs)
            }),
            decode_queue_reqs: disagg.map(|d| {
                d.decode_prealloc_queue_reqs
                    .saturating_add(d.decode_transfer_queue_reqs)
                    .saturating_add(d.decode_retracted_queue_reqs)
            }),
            disagg_mode: disagg.map(|d| d.mode.clone()),
            values,
            ..Default::default()
        }
    }
}

/// Readers are named apart from the record's fields: a generated accessor of a field's name would
/// shadow the trait's method and answer the field's default where the trait says absent.
impl LoadRecord for common::EngineLoad {
    #[inline]
    fn age(&self) -> Duration {
        Duration::from_millis(u64::from(self.age_ms))
    }

    #[inline]
    fn telemetry(&self) -> LoadTelemetry {
        let mut carried = LoadTelemetry::empty();
        carried.set(
            LoadTelemetry::CACHE_HIT_RATE,
            self.cache_hit_rate.is_some_and(f64::is_finite),
        );
        carried.set(LoadTelemetry::USED_TOKENS, self.num_used_tokens.is_some());
        carried.set(
            LoadTelemetry::TOTAL_TOKENS,
            self.max_total_num_tokens.is_some(),
        );
        carried.set(LoadTelemetry::MEMORY, self.memory.is_some());
        carried.set(LoadTelemetry::QUEUES, self.queues.is_some());
        carried.set(LoadTelemetry::DISAGGREGATION, self.disaggregation.is_some());
        carried
    }

    #[inline]
    fn fields(&self) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot::from(self)
    }

    #[inline]
    fn values_sent(&self) -> usize {
        self.values.len()
    }

    #[inline]
    fn engine_silence(&self) -> Option<Duration> {
        self.engine_silence_ms
            .map(|ms| Duration::from_millis(u64::from(ms)))
    }

    #[inline]
    fn reports_every_step(&self) -> bool {
        self.engine_reports_steps.unwrap_or(false)
    }

    #[inline]
    fn prefill_pending(&self) -> Option<u64> {
        self.prefill_pending_tokens.map(u64::from)
    }

    #[inline]
    fn dp_rank_count(&self) -> Option<u32> {
        self.dp_rank_count
    }

    #[inline]
    fn managed_rank_mask(&self) -> Option<u64> {
        self.dp_rank_mask
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;

    use super::*;

    #[test]
    fn a_pushed_record_carries_each_named_value_with_its_own_age() {
        let wire = b"\xc2\x01\x1a\x0a\x09queue_age\x12\x02ms\x19\x00\x00\x00\x00\x00\x00\x1a\x40\x20\x25\
                     \xc2\x01\x1d\x0a\x09read_rate\x12\x07items/s\x19\x00\x00\x00\x00\x00\x00\xc0\x3f";
        let record = common::EngineLoad::decode(wire.as_slice()).unwrap();
        assert_eq!(record.encode_to_vec().as_slice(), wire);
        let snapshot = record.snapshot();
        assert_eq!(
            snapshot.values,
            [
                NamedValue {
                    name: "queue_age".into(),
                    unit: "ms".into(),
                    value: 6.5,
                    age_ms: Some(37),
                },
                NamedValue {
                    name: "read_rate".into(),
                    unit: "items/s".into(),
                    value: 0.125,
                    age_ms: None,
                },
            ]
        );
        let json = serde_json::to_value(snapshot).unwrap();
        assert_eq!(json["values"][0]["age_ms"], 37);
        assert!(json["values"][1].get("age_ms").is_none());
    }

    #[test]
    fn an_unnamed_record_keeps_the_old_snapshot_json() {
        let record = common::EngineLoad {
            running_requests: 13,
            num_used_tokens: Some(493),
            max_total_num_tokens: Some(8_317),
            ..Default::default()
        };
        let legacy = concat!(
            r#"{"dp_rank":0,"num_running_reqs":13,"num_waiting_reqs":0,"num_waiting_uncached_tokens":0,"#,
            r#""num_total_reqs":13,"num_used_tokens":493,"max_total_num_tokens":8317,"token_usage":0.0,"#,
            r#""gen_throughput":0.0,"cache_hit_rate":0.0,"utilization":0.0,"max_running_requests":0}"#,
        );
        let snapshot = record.snapshot();
        assert!(snapshot.values.is_empty());
        assert_eq!(serde_json::to_string(&snapshot).unwrap(), legacy);
        let decoded: SchedulerLoadSnapshot = serde_json::from_str(legacy).unwrap();
        assert!(decoded.values.is_empty());
    }

    #[test]
    fn a_records_snapshot_is_marked_with_what_the_record_did_not_state() {
        let offered = |snapshot: &SchedulerLoadSnapshot| -> Vec<(String, f64)> {
            snapshot
                .named_values()
                .map(|value| (value.name.to_string(), value.value))
                .collect()
        };
        let record = |held: Option<i32>, capacity: Option<i32>| common::EngineLoad {
            running_requests: 2,
            num_used_tokens: held,
            max_total_num_tokens: capacity,
            ..Default::default()
        };
        let capacity = ("kv_tokens_capacity".to_owned(), 8_192.0);
        let idle = record(Some(0), Some(8_192)).snapshot();
        assert_eq!(
            offered(&idle),
            [("kv_tokens_used".to_owned(), 0.0), capacity.clone()]
        );
        assert!(idle
            .kept
            .contains(LoadTelemetry::MEMORY | LoadTelemetry::QUEUES));
        let core = record(None, Some(8_192)).snapshot();
        assert_eq!(offered(&core), [capacity]);
        for (held, capacity) in [
            (Some(0), Some(0)),
            (Some(211), Some(-1)),
            (Some(211), None),
            (None, None),
        ] {
            let snapshot = record(held, capacity).snapshot();
            assert!(offered(&snapshot).is_empty(), "{held:?} {capacity:?}");
        }
    }

    #[test]
    fn prefill_pending_tokens_copies_directly_from_engine_load() {
        for tokens in [None, Some(0), Some(6_000), Some(u32::MAX)] {
            let rec = common::EngineLoad {
                prefill_pending_tokens: tokens,
                ..Default::default()
            };
            assert_eq!(rec.prefill_pending(), tokens.map(u64::from));
            assert_eq!(rec.snapshot().prefill_pending_tokens, tokens);
        }
    }

    fn sample(name: &str, unit: &str, value: f64) -> common::NamedValue {
        common::NamedValue {
            name: name.into(),
            unit: unit.into(),
            value,
            age_ms: None,
        }
    }

    #[test]
    fn a_pushed_record_drops_and_counts_each_nonfinite_value() {
        for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let values = [
                sample("invalid", "items", nonfinite),
                sample("finite", "items", -3.25),
            ];
            let kept = read_values(&values);
            assert_eq!(kept.len(), 1);
            assert_eq!((kept[0].name.as_ref(), kept[0].value), ("finite", -3.25));
            let record = common::EngineLoad {
                values: values.into(),
                ..Default::default()
            };
            assert_eq!(record.snapshot().values, kept);
            assert_eq!(record.values_sent() - kept.len(), 1);
        }
    }

    #[test]
    fn a_pushed_record_drops_and_counts_values_past_each_bound() {
        let dropped = |values: &[common::NamedValue]| values.len() - read_values(values).len();
        let mut values: Vec<_> = (0..=64)
            .map(|index| sample(&format!("ready_{index}"), "items", f64::from(index)))
            .collect();
        let kept = read_values(&values);
        assert_eq!(kept.len(), 64);
        assert_eq!(kept.last().unwrap().value, 63.0);
        assert_eq!(dropped(&values), 1);
        // An entry dropped among the first 64 gives no later one its place.
        values[0].value = f64::NAN;
        assert_eq!(read_values(&values).len(), 63);
        assert_eq!(dropped(&values), 2);

        let name = "é".repeat(31) + "e";
        let unit = "ø".repeat(15) + "o";
        let values = [
            sample(&"é".repeat(32), "items", 19.0),
            sample("ready", &"ø".repeat(16), 23.0),
            sample(&name, &unit, 27.0),
        ];
        let kept = read_values(&values);
        assert_eq!(kept.len(), 1);
        assert_eq!(
            (kept[0].name.as_ref(), kept[0].unit.as_ref()),
            (name.as_str(), unit.as_str())
        );
        assert_eq!(dropped(&values), 2);

        let record = common::EngineLoad {
            running_requests: 17,
            values: values.to_vec(),
            ..Default::default()
        };
        let snapshot = record.snapshot();
        assert_eq!(snapshot.num_running_reqs, 17);
        assert_eq!(snapshot.values, kept);
        assert_eq!(record.values_sent() - snapshot.values.len(), 2);
    }

    #[test]
    fn a_pushed_record_drops_an_empty_name_and_a_name_it_states_again() {
        let values = [
            sample("", "items", 1.0),
            sample("depth", "items", 2.0),
            sample("depth", "items", 3.0),
            sample("rate", "items/s", 4.0),
        ];
        let kept = read_values(&values);
        let read: Vec<_> = kept
            .iter()
            .map(|value| (value.name.as_ref(), value.value))
            .collect();
        assert_eq!(read, [("depth", 2.0), ("rate", 4.0)]);
        // An entry dropped at a bound keeps no name: the next of its name stands.
        let values = [
            sample("depth", "items", f64::NAN),
            sample("depth", "items", 5.0),
        ];
        let kept = read_values(&values);
        assert_eq!((kept.len(), kept[0].value), (1, 5.0));
    }

    #[test]
    fn a_polled_list_keeps_what_a_pushed_record_of_its_entries_keeps() {
        let mut values: Vec<_> = (0..70)
            .map(|index| sample(&format!("ready_{index}"), "items", f64::from(index)))
            .collect();
        values[3] = sample("", "items", 1.0);
        values[5] = sample("ready_4", "items", 2.0);
        values[7] = sample("ready_7", "items", f64::INFINITY);
        values[9] = sample(&"n".repeat(64), "items", 3.0);
        values[11] = sample("ready_11", &"u".repeat(32), 4.0);
        let pushed = read_values(&values);
        assert_eq!(pushed.len(), 59);
        let mut polled = SchedulerLoadSnapshot {
            values: values
                .iter()
                .map(|value| NamedValue {
                    name: value.name.as_str().into(),
                    unit: value.unit.as_str().into(),
                    value: value.value,
                    age_ms: value.age_ms,
                })
                .collect(),
            ..Default::default()
        };
        assert_eq!(polled.bound_values(), values.len() - pushed.len());
        assert_eq!(polled.values, pushed);
    }

    #[test]
    fn a_pushed_record_round_trips_dp_rank_mask_and_leaves_absent_as_none() {
        struct Unstated;
        impl LoadRecord for Unstated {
            fn age(&self) -> Duration {
                Duration::ZERO
            }
            fn telemetry(&self) -> LoadTelemetry {
                LoadTelemetry::empty()
            }
            fn fields(&self) -> SchedulerLoadSnapshot {
                SchedulerLoadSnapshot::default()
            }
            fn values_sent(&self) -> usize {
                0
            }
            fn engine_silence(&self) -> Option<Duration> {
                None
            }
            fn reports_every_step(&self) -> bool {
                false
            }
            fn prefill_pending(&self) -> Option<u64> {
                None
            }
        }

        let stated = common::EngineLoad {
            dp_rank_count: Some(2),
            dp_rank_mask: Some((1 << 4) | (1 << 5)),
            ..Default::default()
        };
        let wire = stated.encode_to_vec();
        let decoded = common::EngineLoad::decode(wire.as_slice()).unwrap();
        assert_eq!(decoded.managed_rank_mask(), Some((1 << 4) | (1 << 5)));

        let zero = common::EngineLoad {
            dp_rank_mask: Some(0),
            ..Default::default()
        };
        let zero_wire = zero.encode_to_vec();
        assert_eq!(zero_wire, [0xe0, 0x01, 0x00]);
        let decoded_zero = common::EngineLoad::decode(zero_wire.as_slice()).unwrap();
        assert_eq!(decoded_zero.managed_rank_mask(), Some(0));

        let older = common::EngineLoad::decode([].as_slice()).unwrap();
        assert_eq!(older.managed_rank_mask(), None);
        assert_eq!(Unstated.managed_rank_mask(), None);
    }

    #[test]
    fn a_pushed_record_sanitizes_nonfinite_floats_and_round_trips_through_json() {
        let raw = common::EngineLoad {
            running_requests: 3,
            token_usage: f64::NAN,
            active_token_usage: Some(f64::INFINITY),
            gen_throughput: f64::NEG_INFINITY,
            prefill_throughput: Some(f64::NAN),
            estimated_running_prefill_tokens: Some(f64::INFINITY),
            estimated_prefill_token_rate: Some(f64::NEG_INFINITY),
            cache_hit_rate: Some(f64::NAN),
            dp_rank_count: Some(2),
            memory: Some(common::EngineMemory {
                weight_gb: f64::NAN,
                kv_cache_gb: f64::INFINITY,
                graph_gb: f64::NEG_INFINITY,
                token_capacity: 4_096,
            }),
            disaggregation: Some(common::EngineDisaggregation {
                kv_transfer_latency_ms: f64::NAN,
                kv_transfer_speed_gb_s: f64::INFINITY,
                prefill_prealloc_queue_reqs: 2,
                decode_retracted_queue_reqs: 1,
                mode: "decode".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let wire = raw.encode_to_vec();
        let record = common::EngineLoad::decode(wire.as_slice()).unwrap();
        let snapshot = record.snapshot();

        assert_eq!(snapshot.token_usage, 1.0);
        assert_eq!(snapshot.utilization, 1.0);
        assert_eq!(snapshot.active_token_usage, Some(1.0));
        assert_eq!(snapshot.gen_throughput, 0.0);
        assert_eq!(snapshot.prefill_throughput, None);
        assert_eq!(snapshot.estimated_running_prefill_tokens, None);
        assert_eq!(snapshot.estimated_prefill_token_rate, None);
        assert_eq!(snapshot.cache_hit_rate, 0.0);
        assert!(!record.telemetry().contains(LoadTelemetry::CACHE_HIT_RATE));
        let mem = snapshot.memory.as_ref().expect("memory present");
        assert_eq!(
            (
                mem.weight_gb,
                mem.kv_cache_gb,
                mem.graph_gb,
                mem.token_capacity
            ),
            (0.0, 0.0, 0.0, 4_096)
        );
        assert_eq!(snapshot.kv_transfer_latency_ms, None);
        assert_eq!(snapshot.kv_transfer_speed_gb_s, None);
        assert_eq!(snapshot.prefill_queue_reqs, Some(2));
        assert_eq!(snapshot.decode_queue_reqs, Some(1));
        assert!(!snapshot.is_placeholder);
        assert_eq!(snapshot.active_kv_tokens(), None);
        assert_eq!(LoadRecord::dp_rank_count(&record), Some(2));

        let json = serde_json::to_string(&snapshot).expect("serialize snapshot");
        let round_trip: SchedulerLoadSnapshot =
            serde_json::from_str(&json).expect("finite snapshot must round-trip through JSON");
        assert_eq!(round_trip.token_usage, 1.0);
        assert_eq!(round_trip.active_token_usage, Some(1.0));
    }

    #[test]
    fn nonfinite_usage_preserves_overload_veto_without_poisoning_peers_or_certifying_active_kv() {
        use crate::{
            health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING},
            worker::WorkerLoadResponse,
        };

        let healthy = common::EngineLoad {
            token_usage: 0.9,
            dp_rank_count: Some(2),
            ..Default::default()
        };
        let nan_rank = common::EngineLoad {
            token_usage: f64::NAN,
            dp_rank_count: Some(2),
            ..Default::default()
        };
        let multi = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![healthy.snapshot(), nan_rank.snapshot()],
            ..Default::default()
        };
        let pressure = multi.effective_kv_pressure();
        assert!(pressure.is_finite() && (pressure - 0.95).abs() < 1e-12);
        let default_veto = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        assert!(default_veto.is_overloaded(&multi));

        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let bad_rank = common::EngineLoad {
                running_requests: 2,
                max_total_num_tokens: Some(1_000),
                token_usage: bad,
                dp_rank_count: Some(1),
                ..Default::default()
            };
            let snap = bad_rank.snapshot();
            assert_eq!((snap.token_usage, snap.utilization), (1.0, 1.0));
            assert_eq!(snap.active_kv_tokens(), None);
            assert_eq!(
                SchedulerLoadSnapshot::from(&bad_rank).active_kv_tokens(),
                None
            );
            assert!(!snap.is_placeholder);
            assert_eq!(LoadRecord::dp_rank_count(&bad_rank), Some(1));
            let resp = WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![snap],
                ..Default::default()
            };
            assert!(default_veto.is_overloaded(&resp));
            assert_eq!(resp.total_active_kv_tokens(), None);
        }

        let full_finite = common::EngineLoad {
            running_requests: 2,
            max_total_num_tokens: Some(1_000),
            token_usage: 1.0,
            dp_rank_count: Some(1),
            ..Default::default()
        };
        assert_eq!(full_finite.snapshot().active_kv_tokens(), Some(1_000));

        for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            let rec = common::EngineLoad {
                max_total_num_tokens: Some(1_000),
                token_usage: 0.5,
                active_token_usage: Some(bad),
                dp_rank_count: Some(1),
                ..Default::default()
            };
            let snap = rec.snapshot();
            assert_eq!(snap.active_token_usage, Some(1.0));
            assert_eq!(snap.token_usage, 0.5);
            assert_eq!(snap.active_kv_tokens(), None);
            assert!(!snap.is_placeholder);
            assert_eq!(LoadRecord::dp_rank_count(&rec), Some(1));
        }

        for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            let explicit_active = common::EngineLoad {
                running_requests: 0,
                max_total_num_tokens: Some(1_000),
                token_usage: bad,
                active_token_usage: Some(0.0),
                dp_rank_count: Some(1),
                ..Default::default()
            };
            let snap = explicit_active.snapshot();
            assert_eq!((snap.token_usage, snap.utilization), (1.0, 1.0));
            assert_eq!(snap.active_token_usage, Some(0.0));
            assert_eq!(snap.active_kv_tokens(), Some(0));
            assert!(!snap.is_placeholder);
            assert_eq!(LoadRecord::dp_rank_count(&explicit_active), Some(1));
            let resp = WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![snap],
                ..Default::default()
            };
            assert_eq!(resp.total_active_kv_tokens(), Some(0));
        }
        let legacy = common::EngineLoad {
            max_total_num_tokens: Some(1_000),
            token_usage: f64::NEG_INFINITY,
            dp_rank_count: None,
            ..Default::default()
        };
        assert_eq!(legacy.snapshot().token_usage, 1.0);
        assert_eq!(legacy.snapshot().active_kv_tokens(), None);
        assert!(!legacy.snapshot().is_placeholder);
        assert_eq!(LoadRecord::dp_rank_count(&legacy), None);

        // Genuine finite values pass through unchanged with intact telemetry and rank count.
        let good = common::EngineLoad {
            token_usage: 0.42,
            active_token_usage: Some(0.35),
            gen_throughput: 128.5,
            prefill_throughput: Some(512.25),
            estimated_running_prefill_tokens: Some(64.0),
            estimated_prefill_token_rate: Some(256.0),
            cache_hit_rate: Some(0.75),
            dp_rank_count: Some(2),
            memory: Some(common::EngineMemory {
                weight_gb: 14.5,
                kv_cache_gb: 32.25,
                graph_gb: 1.75,
                token_capacity: 8_192,
            }),
            queues: Some(common::EngineQueues {
                waiting: 3,
                grammar: 1,
                paused: 2,
                retracted: 4,
            }),
            disaggregation: Some(common::EngineDisaggregation {
                kv_transfer_latency_ms: 4.5,
                kv_transfer_speed_gb_s: 12.25,
                ..Default::default()
            }),
            ..Default::default()
        };
        let snap = good.snapshot();
        assert_eq!(snap.token_usage, 0.42);
        assert_eq!(snap.utilization, 0.42);
        assert_eq!(snap.active_token_usage, Some(0.35));
        assert_eq!(snap.gen_throughput, 128.5);
        assert_eq!(snap.prefill_throughput, Some(512.25));
        assert_eq!(snap.estimated_running_prefill_tokens, Some(64.0));
        assert_eq!(snap.estimated_prefill_token_rate, Some(256.0));
        assert_eq!(snap.cache_hit_rate, 0.75);
        assert!(good.telemetry().contains(LoadTelemetry::CACHE_HIT_RATE));
        let mem = snap.memory.as_ref().expect("memory");
        assert_eq!(
            (mem.weight_gb, mem.kv_cache_gb, mem.graph_gb),
            (14.5, 32.25, 1.75)
        );
        let q = snap.queues.as_ref().expect("queues");
        assert_eq!((q.waiting, q.grammar, q.paused, q.retracted), (3, 1, 2, 4));
        assert_eq!(snap.kv_transfer_latency_ms, Some(4.5));
        assert_eq!(snap.kv_transfer_speed_gb_s, Some(12.25));
        assert!(!snap.is_placeholder);
        assert_eq!(LoadRecord::dp_rank_count(&good), Some(2));

        // Explicit placeholder with finite usage keeps is_placeholder = true.
        let placeholder = common::EngineLoad {
            dp_rank_count: Some(0),
            ..Default::default()
        };
        assert!(placeholder.snapshot().is_placeholder);
        assert_eq!(LoadRecord::dp_rank_count(&placeholder), Some(0));
    }
}
