//! The KV-transfer samples a connector-equipped engine piggybacks on its scheduler stats, folded
//! per rank between stats ticks.

use std::{collections::BTreeMap, time::Instant};

use crate::codec::OpaqueValue;

const MIB: f64 = 1024.0 * 1024.0;

/// What a KV connector recorded since its last report: sample lists keyed as the connector keys
/// them or, for an engine that stacks connectors, each named connector's own stats.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KvTransferStats {
    series: BTreeMap<String, KvTransferSeries>,
}

/// One keyed entry of [`KvTransferStats`].
#[derive(Debug, Clone, PartialEq)]
pub enum KvTransferSeries {
    Samples(Vec<f64>),
    Connector(KvTransferStats),
}

/// Per-rank engine step telemetry (cumulative snapshot or drained delta).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepTelemetry {
    pub preemptions: u64,
    pub eager_steps: u64,
    pub kv_transfer_bytes: u64,
    pub kv_transfer_failures: u64,
    pub kv_transfer_expired: u64,
    pub last_step_eager: Option<(bool, Instant)>,
    pub saw_kv_transfer: bool,
    pub last_kv_transfer_latency_ms: Option<(f64, Instant)>,
}

/// Pending per-rank step telemetry, duration samples, and drop count since the last drain.
#[derive(Debug, Default, PartialEq)]
pub struct StepMetrics {
    pub telemetry: StepTelemetry,
    pub durations: Vec<f64>,
    pub dropped_durations: u64,
}

impl StepTelemetry {
    pub(crate) fn merge(&mut self, o: Self) {
        let add = |d: &mut u64, s| *d = d.saturating_add(s);
        add(&mut self.preemptions, o.preemptions);
        add(&mut self.eager_steps, o.eager_steps);
        add(&mut self.kv_transfer_bytes, o.kv_transfer_bytes);
        add(&mut self.kv_transfer_failures, o.kv_transfer_failures);
        add(&mut self.kv_transfer_expired, o.kv_transfer_expired);
        self.saw_kv_transfer |= o.saw_kv_transfer;
        self.last_step_eager = o.last_step_eager.or(self.last_step_eager);
        self.last_kv_transfer_latency_ms = o
            .last_kv_transfer_latency_ms
            .or(self.last_kv_transfer_latency_ms);
    }
}

impl KvTransferStats {
    /// The stats as the engine sent them: a map of sample lists (a lone number counts as one
    /// sample) or of named connectors' maps; any value but a map reads as empty. Non-finite
    /// or negative samples are dropped; `transfer_duration`/`bytes_transferred` stay paired
    /// (an invalid entry in either drops both, and bytes past the last duration are dropped).
    pub fn from_wire(value: &OpaqueValue) -> Self {
        let OpaqueValue::Map(entries) = value else {
            return Self::default();
        };
        let mut series: BTreeMap<String, KvTransferSeries> = entries
            .iter()
            .filter_map(|(key, value)| {
                let key = key.as_str()?.to_string();
                let series = match value {
                    OpaqueValue::Array(items) => {
                        KvTransferSeries::Samples(items.iter().filter_map(as_sample).collect())
                    }
                    OpaqueValue::Map(_) => {
                        KvTransferSeries::Connector(Self::from_wire(unwrap_data(value)))
                    }
                    scalar => KvTransferSeries::Samples(vec![as_sample(scalar)?]),
                };
                Some((key, series))
            })
            .collect();
        let raw = |name| {
            let nan = |v| as_sample(v).unwrap_or(f64::NAN);
            let (_, val) = entries
                .iter()
                .rev()
                .find(|(k, _)| k.as_str() == Some(name))?;
            match val {
                OpaqueValue::Array(xs) => Some(xs.iter().map(nan).collect::<Vec<_>>()),
                OpaqueValue::Map(_) => None,
                v => Some(vec![nan(v)]),
            }
        };
        if let Some(b) = raw("bytes_transferred") {
            let d = raw("transfer_duration");
            let (durs, bytes) = pair_finite_transfers(d.as_deref().unwrap_or(&[]), &b);
            if d.is_some() {
                series.insert("transfer_duration".into(), KvTransferSeries::Samples(durs));
            }
            series.insert("bytes_transferred".into(), KvTransferSeries::Samples(bytes));
        }
        Self { series }
    }

    /// The inverse of [`Self::from_wire`]: the stats in the engine's wire shape, as a mock engine
    /// puts them under `kv_connector_stats`.
    pub fn to_wire(&self) -> OpaqueValue {
        OpaqueValue::Map(
            self.series
                .iter()
                .map(|(key, series)| {
                    let value = match series {
                        KvTransferSeries::Samples(samples) => OpaqueValue::Array(
                            samples.iter().copied().map(OpaqueValue::from).collect(),
                        ),
                        KvTransferSeries::Connector(inner) => inner.to_wire(),
                    };
                    (OpaqueValue::from(key.as_str()), value)
                })
                .collect(),
        )
    }

    /// Sets the sample list under `key`, in the order recorded, replacing what the key held.
    pub fn with_samples(mut self, key: &str, samples: Vec<f64>) -> Self {
        self.series
            .insert(key.to_string(), KvTransferSeries::Samples(samples));
        self
    }

    /// Sets a stacked connector's stats under `name`, replacing what the key held.
    pub fn with_connector(mut self, name: &str, stats: Self) -> Self {
        self.series
            .insert(name.to_string(), KvTransferSeries::Connector(stats));
        self
    }

    /// As the engine's own `is_empty`, a report of empty lists is empty.
    pub fn is_empty(&self) -> bool {
        self.series.values().all(|series| match series {
            KvTransferSeries::Samples(samples) => samples.is_empty(),
            KvTransferSeries::Connector(inner) => inner.is_empty(),
        })
    }

    /// A key whose shape changed between the reports takes the later shape.
    pub fn merge(&mut self, later: Self) {
        for (key, series) in later.series {
            match (self.series.get_mut(&key), series) {
                (Some(KvTransferSeries::Samples(mine)), KvTransferSeries::Samples(theirs)) => {
                    mine.extend(theirs);
                }
                (Some(KvTransferSeries::Connector(mine)), KvTransferSeries::Connector(theirs)) => {
                    mine.merge(theirs);
                }
                (_, series) => {
                    self.series.insert(key, series);
                }
            }
        }
    }

    /// The samples under `key`, when the key holds a sample list.
    pub fn samples(&self, key: &str) -> Option<&[f64]> {
        match self.series.get(key)? {
            KvTransferSeries::Samples(samples) => Some(samples),
            KvTransferSeries::Connector(_) => None,
        }
    }

    /// Fold flat and stacked connector series into `t`; returns durations dropped at `sink`'s cap.
    pub fn fold_into(
        &self,
        t: &mut StepTelemetry,
        at: Instant,
        sink: Option<(&mut Vec<f64>, usize)>,
    ) -> u64 {
        fn walk(stats: &KvTransferStats, durs: &mut Vec<f64>, t: &mut StepTelemetry) {
            let raw_b = stats.samples("bytes_transferred").unwrap_or(&[]);
            let raw_d = stats.samples("transfer_duration").unwrap_or(&[]);
            for (i, &d) in raw_d.iter().enumerate() {
                let b = raw_b.get(i).copied();
                if d.is_finite() && d >= 0.0 && b.is_none_or(|v| v.is_finite() && v >= 0.0) {
                    let bytes = b.map_or(0, |v| v.round() as u64);
                    t.kv_transfer_bytes = t.kv_transfer_bytes.saturating_add(bytes);
                    durs.push(if d == 0.0 { 0.0 } else { d });
                }
            }
            let ok = |xs: &[f64]| xs.iter().filter(|v| v.is_finite() && **v >= 0.0).count() as u64;
            for (k, s) in &stats.series {
                match s {
                    KvTransferSeries::Connector(inner) => walk(inner, durs, t),
                    KvTransferSeries::Samples(xs) if k.starts_with("num_failed_") => {
                        t.kv_transfer_failures = t.kv_transfer_failures.saturating_add(ok(xs));
                    }
                    KvTransferSeries::Samples(xs) if k == "num_kv_expired_reqs" => {
                        t.kv_transfer_expired = t.kv_transfer_expired.saturating_add(ok(xs));
                    }
                    KvTransferSeries::Samples(_) => {}
                }
            }
        }
        let mut durs = Vec::new();
        t.saw_kv_transfer = true;
        walk(self, &mut durs, t);
        if !durs.is_empty() {
            let ms = mean(&durs) * 1e3;
            if ms.is_finite() {
                t.last_kv_transfer_latency_ms = Some((if ms == 0.0 { 0.0 } else { ms }, at));
            }
        }
        let Some((out, cap)) = sink else { return 0 };
        let keep = cap.saturating_sub(out.len()).min(durs.len());
        out.extend_from_slice(&durs[..keep]);
        (durs.len() - keep) as u64
    }

    /// One connector's line mirrors the engine frontend's after `KV Transfer metrics: `; the
    /// failure count sums every `num_failed_*` series, the expiry count stands apart.
    pub fn summary(&self) -> String {
        let stacked: Vec<String> = self
            .series
            .iter()
            .filter_map(|(name, series)| match series {
                KvTransferSeries::Connector(inner) => {
                    Some(format!("{name}={{{}}}", inner.summary()))
                }
                KvTransferSeries::Samples(_) => None,
            })
            .collect();
        if !stacked.is_empty() {
            return stacked.join(", ");
        }
        let (durations, bytes) = pair_finite_transfers(
            self.samples("transfer_duration").unwrap_or(&[]),
            self.samples("bytes_transferred").unwrap_or(&[]),
        );
        let durations = &durations;
        let failed: usize = self
            .series
            .iter()
            .filter(|(key, _)| key.starts_with("num_failed_"))
            .map(|(_, series)| match series {
                KvTransferSeries::Samples(samples) => samples.len(),
                KvTransferSeries::Connector(_) => 0,
            })
            .sum();
        let expired = self.samples("num_kv_expired_reqs").map_or(0, <[f64]>::len);
        let successful = durations.len();
        if successful == 0 {
            return format!(
                "Num successful transfers=0, Avg xfer time (ms)=0, P90 xfer time (ms)=0, \
                 Avg MB per transfer=0, Throughput (MB/s)=0, Avg number of descriptors=0, \
                 Num failed transfers={failed}, Num KV expired reqs={expired}"
            );
        }
        let total_seconds: f64 = durations.iter().sum();
        let total_mib: f64 = bytes.iter().map(|bytes| bytes / MIB).sum();
        let throughput = if total_seconds > 0.0 {
            total_mib / total_seconds
        } else {
            0.0
        };
        let descriptors = self.samples("num_descriptors").unwrap_or(&[]);
        format!(
            "Num successful transfers={successful}, Avg xfer time (ms)={}, \
             P90 xfer time (ms)={}, Avg MB per transfer={}, Throughput (MB/s)={}, \
             Avg number of descriptors={}, Num failed transfers={failed}, \
             Num KV expired reqs={expired}",
            rounded(mean(durations) * 1e3, 3),
            rounded(percentile_90(durations) * 1e3, 3),
            rounded(total_mib / successful as f64, 3),
            rounded(throughput, 3),
            rounded(mean(descriptors), 1),
        )
    }
}

/// From an engine that sends the stats dataclass itself, the stacked connector's map is the one
/// `data` entry.
fn unwrap_data(value: &OpaqueValue) -> &OpaqueValue {
    if let OpaqueValue::Map(entries) = value {
        if let [(key, inner @ OpaqueValue::Map(_))] = entries.as_slice() {
            if key.as_str() == Some("data") {
                return inner;
            }
        }
    }
    value
}

fn pair_finite_transfers(durations: &[f64], bytes: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut durs, mut xfer) = (Vec::with_capacity(durations.len()), Vec::new());
    for (i, &dur) in durations.iter().enumerate() {
        if dur.is_finite() && bytes.get(i).is_none_or(|b| b.is_finite()) {
            durs.push(dur);
            xfer.extend(bytes.get(i).copied());
        }
    }
    (durs, xfer)
}

fn as_sample(value: &OpaqueValue) -> Option<f64> {
    match value {
        OpaqueValue::Integer(integer) => integer.as_f64(),
        OpaqueValue::F32(float) => Some(f64::from(*float)),
        OpaqueValue::F64(float) => Some(*float),
        _ => None,
    }
    .filter(|sample| sample.is_finite() && *sample >= 0.0)
}

fn mean(samples: &[f64]) -> f64 {
    let finite = || samples.iter().copied().filter(|v| v.is_finite());
    let (count, sum) = finite().fold((0usize, 0.0), |(n, s), v| (n + 1, s + v));
    match count {
        0 => 0.0,
        n if sum.is_finite() => sum / n as f64,
        n => {
            let max = finite().map(f64::abs).fold(0.0_f64, f64::max);
            (finite().map(|v| v / max).sum::<f64>() / n as f64) * max
        }
    }
}

/// Linear interpolation between the two nearest ranks, as the engine's `percentile` default.
fn percentile_90(samples: &[f64]) -> f64 {
    let mut sorted: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(f64::total_cmp);
    let rank = 0.9 * (sorted.len() - 1) as f64;
    let (low, high) = (rank.floor() as usize, rank.ceil() as usize);
    let weight = rank - low as f64;
    match sorted[high] - sorted[low] {
        diff if diff.is_finite() => sorted[low] + diff * weight,
        _ => sorted[low] * (1.0 - weight) + sorted[high] * weight,
    }
}

/// A zero is written unsigned, as the engine's frontend sums start from an unsigned zero (an empty
/// `f64` sum here is `-0.0`).
fn rounded(value: f64, places: i32) -> String {
    if !value.is_finite() {
        return "0.0".to_string();
    }
    let scale = 10f64.powi(places);
    let figure = match value * scale {
        scaled if scaled.is_finite() => scaled.round() / scale,
        _ => value.round(),
    };
    format!("{:?}", if figure == 0.0 { 0.0 } else { figure })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: Vec<(&str, OpaqueValue)>) -> OpaqueValue {
        OpaqueValue::Map(
            pairs
                .into_iter()
                .map(|(key, value)| (OpaqueValue::from(key), value))
                .collect(),
        )
    }

    fn numbers(values: &[f64]) -> OpaqueValue {
        OpaqueValue::Array(values.iter().copied().map(OpaqueValue::from).collect())
    }

    #[test]
    fn the_wire_map_becomes_series_as_the_connector_keyed_them() {
        let wire = map(vec![
            ("transfer_duration", numbers(&[0.1, 0.3])),
            (
                "bytes_transferred",
                OpaqueValue::Array(vec![OpaqueValue::from(1024u64), OpaqueValue::from(2048i64)]),
            ),
            ("num_failed_transfers", OpaqueValue::Array(vec![])),
            ("a_count", OpaqueValue::from(7u64)),
            ("a_label", OpaqueValue::from("not a sample")),
            (
                "OtherConnector",
                map(vec![("transfer_duration", numbers(&[0.5]))]),
            ),
        ]);
        let stats = KvTransferStats::from_wire(&wire);
        assert_eq!(stats.samples("transfer_duration"), Some(&[0.1, 0.3][..]));
        assert_eq!(
            stats.samples("bytes_transferred"),
            Some(&[1024.0, 2048.0][..])
        );
        assert_eq!(stats.samples("num_failed_transfers"), Some(&[][..]));
        assert_eq!(stats.samples("a_count"), Some(&[7.0][..]));
        assert_eq!(stats.samples("a_label"), None, "dropped");
        assert_eq!(
            stats.series.get("OtherConnector"),
            Some(&KvTransferSeries::Connector(
                KvTransferStats::default().with_samples("transfer_duration", vec![0.5])
            ))
        );
        assert_eq!(
            KvTransferStats::from_wire(&stats.to_wire()),
            stats,
            "round trip"
        );
        assert_eq!(
            KvTransferStats::from_wire(&OpaqueValue::from(3u64)),
            KvTransferStats::default(),
            "no map, no series"
        );
    }

    #[test]
    fn a_stack_sent_as_dataclasses_reads_as_the_series_maps() {
        let series = map(vec![("transfer_duration", numbers(&[0.5]))]);
        let as_maps = map(vec![("NixlConnector", series.clone())]);
        let as_dataclasses = map(vec![("NixlConnector", map(vec![("data", series)]))]);
        assert_eq!(
            KvTransferStats::from_wire(&as_dataclasses),
            KvTransferStats::from_wire(&as_maps)
        );
        assert_eq!(
            KvTransferStats::from_wire(&as_maps).summary(),
            "NixlConnector={Num successful transfers=1, Avg xfer time (ms)=500.0, \
             P90 xfer time (ms)=500.0, Avg MB per transfer=0.0, Throughput (MB/s)=0.0, \
             Avg number of descriptors=0.0, Num failed transfers=0, Num KV expired reqs=0}"
        );
    }

    #[test]
    fn a_report_of_empty_lists_is_empty() {
        assert!(KvTransferStats::default().is_empty());
        assert!(KvTransferStats::default()
            .with_samples("transfer_duration", vec![])
            .with_connector(
                "Stacked",
                KvTransferStats::default().with_samples("num_failed_transfers", vec![])
            )
            .is_empty());
        assert!(!KvTransferStats::default()
            .with_samples("num_failed_transfers", vec![1.0])
            .is_empty());
    }

    #[test]
    fn merge_appends_samples_and_folds_stacked_connectors() {
        let mut stats = KvTransferStats::default()
            .with_samples("transfer_duration", vec![0.1])
            .with_connector(
                "Stacked",
                KvTransferStats::default().with_samples("num_descriptors", vec![2.0]),
            )
            .with_samples("reshaped", vec![1.0]);
        stats.merge(
            KvTransferStats::default()
                .with_samples("transfer_duration", vec![0.3])
                .with_samples("bytes_transferred", vec![4096.0])
                .with_connector(
                    "Stacked",
                    KvTransferStats::default().with_samples("num_descriptors", vec![4.0]),
                )
                .with_connector("reshaped", KvTransferStats::default()),
        );
        assert_eq!(stats.samples("transfer_duration"), Some(&[0.1, 0.3][..]));
        assert_eq!(stats.samples("bytes_transferred"), Some(&[4096.0][..]));
        assert_eq!(
            stats.series.get("Stacked"),
            Some(&KvTransferSeries::Connector(
                KvTransferStats::default().with_samples("num_descriptors", vec![2.0, 4.0])
            ))
        );
        assert_eq!(
            stats.series.get("reshaped"),
            Some(&KvTransferSeries::Connector(KvTransferStats::default())),
            "the later shape wins"
        );
    }

    #[test]
    fn the_summary_spells_the_engines_line() {
        let stats = KvTransferStats::default()
            .with_samples("transfer_duration", vec![0.1, 0.3])
            .with_samples("bytes_transferred", vec![MIB, 3.0 * MIB])
            .with_samples("num_descriptors", vec![2.0, 4.0])
            .with_samples("num_failed_transfers", vec![1.0])
            .with_samples("num_failed_handshakes", vec![1.0, 1.0])
            .with_samples("num_kv_expired_reqs", vec![])
            .with_samples("post_duration", vec![0.01, 0.02]);
        assert_eq!(
            stats.summary(),
            "Num successful transfers=2, Avg xfer time (ms)=200.0, P90 xfer time (ms)=280.0, \
             Avg MB per transfer=2.0, Throughput (MB/s)=10.0, Avg number of descriptors=3.0, \
             Num failed transfers=3, Num KV expired reqs=0"
        );
    }

    #[test]
    fn a_report_without_a_successful_transfer_counts_the_failures() {
        let stats = KvTransferStats::default()
            .with_samples("transfer_duration", vec![])
            .with_samples("num_failed_transfers", vec![1.0, 1.0])
            .with_samples("num_kv_expired_reqs", vec![1.0]);
        assert_eq!(
            stats.summary(),
            "Num successful transfers=0, Avg xfer time (ms)=0, P90 xfer time (ms)=0, \
             Avg MB per transfer=0, Throughput (MB/s)=0, Avg number of descriptors=0, \
             Num failed transfers=2, Num KV expired reqs=1"
        );
    }

    #[test]
    fn a_stack_of_connectors_is_written_one_per_name() {
        let stats = KvTransferStats::default()
            .with_connector(
                "NixlConnector",
                KvTransferStats::default()
                    .with_samples("transfer_duration", vec![0.2])
                    .with_samples("bytes_transferred", vec![2.0 * MIB])
                    .with_samples("num_descriptors", vec![1.0]),
            )
            .with_connector(
                "SharedStorageConnector",
                KvTransferStats::default().with_samples("num_failed_transfers", vec![1.0]),
            );
        assert_eq!(
            stats.summary(),
            "NixlConnector={Num successful transfers=1, Avg xfer time (ms)=200.0, \
             P90 xfer time (ms)=200.0, Avg MB per transfer=2.0, Throughput (MB/s)=10.0, \
             Avg number of descriptors=1.0, Num failed transfers=0, Num KV expired reqs=0}, \
             SharedStorageConnector={Num successful transfers=0, Avg xfer time (ms)=0, \
             P90 xfer time (ms)=0, Avg MB per transfer=0, Throughput (MB/s)=0, \
             Avg number of descriptors=0, Num failed transfers=1, Num KV expired reqs=0}"
        );
    }

    #[test]
    fn the_figures_round_as_the_engine_rounds() {
        assert_eq!(rounded(200.00000000000003, 3), "200.0");
        assert_eq!(rounded(1.0 / 3.0, 3), "0.333");
        assert_eq!(rounded(2.96, 1), "3.0");
        assert_eq!(rounded(-0.0, 3), "0.0", "an empty sum's zero is unsigned");
        assert_eq!(
            rounded(Vec::<f64>::new().iter().sum::<f64>() / 2.0, 3),
            "0.0"
        );
        assert_eq!(percentile_90(&[0.3, 0.1]), 0.1 + 0.2 * 0.9);
        assert_eq!(percentile_90(&[5.0]), 5.0);
        assert_eq!(mean(&[]), 0.0);
    }

    #[test]
    fn wire_non_finite_samples_are_dropped_preserving_transfer_pairing() {
        let wire = map(vec![
            (
                "transfer_duration",
                OpaqueValue::Array(vec![
                    OpaqueValue::F64(f64::NAN),
                    OpaqueValue::F32(f32::INFINITY),
                    OpaqueValue::F64(0.1),
                    OpaqueValue::F32(f32::NEG_INFINITY),
                    OpaqueValue::F32(f32::NAN),
                    OpaqueValue::F64(0.3),
                    OpaqueValue::F64(f64::INFINITY),
                    OpaqueValue::F64(f64::NEG_INFINITY),
                ]),
            ),
            (
                "bytes_transferred",
                OpaqueValue::Array(vec![
                    OpaqueValue::F64(f64::INFINITY),
                    OpaqueValue::F64(9.0 * MIB),
                    OpaqueValue::F64(MIB),
                    OpaqueValue::F64(f64::NAN),
                    OpaqueValue::F64(9.0 * MIB),
                    OpaqueValue::F64(3.0 * MIB),
                    OpaqueValue::F64(9.0 * MIB),
                    OpaqueValue::F64(9.0 * MIB),
                ]),
            ),
            (
                "num_descriptors",
                OpaqueValue::Array(vec![OpaqueValue::F32(f32::NAN), OpaqueValue::from(4u64)]),
            ),
            ("scalar_nan", OpaqueValue::F64(f64::NAN)),
            ("scalar_inf", OpaqueValue::F32(f32::INFINITY)),
            ("scalar_ok", OpaqueValue::F32(2.5)),
        ]);
        let stats = KvTransferStats::from_wire(&wire);
        assert_eq!(stats.samples("transfer_duration"), Some(&[0.1, 0.3][..]));
        assert_eq!(
            stats.samples("bytes_transferred"),
            Some(&[MIB, 3.0 * MIB][..])
        );
        assert_eq!(stats.samples("num_descriptors"), Some(&[4.0][..]));
        assert_eq!(stats.samples("scalar_nan"), None);
        assert_eq!(stats.samples("scalar_inf"), None);
        assert_eq!(stats.samples("scalar_ok"), Some(&[2.5][..]));
        let line = stats.summary();
        assert!(!line.contains("NaN") && !line.contains("inf"), "{line}");
        assert_eq!(
            line,
            "Num successful transfers=2, Avg xfer time (ms)=200.0, P90 xfer time (ms)=280.0, \
             Avg MB per transfer=2.0, Throughput (MB/s)=10.0, Avg number of descriptors=4.0, \
             Num failed transfers=0, Num KV expired reqs=0"
        );
    }

    #[test]
    fn invalid_duration_or_bytes_discards_paired_entry_before_merge_and_summary() {
        let dur_bad = KvTransferStats::from_wire(&map(vec![
            ("transfer_duration", numbers(&[1.0, f64::NAN])),
            ("bytes_transferred", numbers(&[MIB, MIB])),
        ]));
        assert_eq!(dur_bad.samples("transfer_duration"), Some(&[1.0][..]));
        assert_eq!(dur_bad.samples("bytes_transferred"), Some(&[MIB][..]));
        assert_eq!(
            dur_bad.summary(),
            "Num successful transfers=1, Avg xfer time (ms)=1000.0, P90 xfer time (ms)=1000.0, \
             Avg MB per transfer=1.0, Throughput (MB/s)=1.0, Avg number of descriptors=0.0, \
             Num failed transfers=0, Num KV expired reqs=0"
        );

        let mut merged = dur_bad;
        merged.merge(KvTransferStats::from_wire(&map(vec![
            ("transfer_duration", numbers(&[0.5])),
            ("bytes_transferred", numbers(&[2.0 * MIB])),
        ])));
        assert_eq!(
            merged.summary(),
            "Num successful transfers=2, Avg xfer time (ms)=750.0, P90 xfer time (ms)=950.0, \
             Avg MB per transfer=1.5, Throughput (MB/s)=2.0, Avg number of descriptors=0.0, \
             Num failed transfers=0, Num KV expired reqs=0"
        );

        let bytes_bad = KvTransferStats::from_wire(&map(vec![
            ("transfer_duration", numbers(&[1.0, 0.5])),
            ("bytes_transferred", numbers(&[MIB, f64::NAN])),
        ]));
        assert_eq!(bytes_bad.samples("transfer_duration"), Some(&[1.0][..]));
        assert_eq!(bytes_bad.samples("bytes_transferred"), Some(&[MIB][..]));

        let mismatched = KvTransferStats::from_wire(&map(vec![
            (
                "transfer_duration",
                OpaqueValue::Array(vec![OpaqueValue::F64(1.0), OpaqueValue::from("bad")]),
            ),
            ("bytes_transferred", numbers(&[MIB, MIB, 5.0 * MIB])),
        ]));
        assert_eq!(mismatched.samples("transfer_duration"), Some(&[1.0][..]));
        assert_eq!(mismatched.samples("bytes_transferred"), Some(&[MIB][..]));

        let shorter_bytes = KvTransferStats::from_wire(&map(vec![
            ("transfer_duration", numbers(&[1.0, 0.5])),
            ("bytes_transferred", numbers(&[MIB])),
        ]));
        assert_eq!(
            shorter_bytes.samples("transfer_duration"),
            Some(&[1.0, 0.5][..])
        );
        assert_eq!(shorter_bytes.samples("bytes_transferred"), Some(&[MIB][..]));

        let scalar_bad = KvTransferStats::from_wire(&map(vec![
            ("transfer_duration", OpaqueValue::F64(f64::NAN)),
            ("bytes_transferred", OpaqueValue::F64(MIB)),
        ]));
        assert!(scalar_bad.is_empty());

        let direct = KvTransferStats::default()
            .with_samples("transfer_duration", vec![1.0, f64::NAN])
            .with_samples("bytes_transferred", vec![MIB, MIB]);
        assert_eq!(
            direct.summary(),
            "Num successful transfers=1, Avg xfer time (ms)=1000.0, P90 xfer time (ms)=1000.0, \
             Avg MB per transfer=1.0, Throughput (MB/s)=1.0, Avg number of descriptors=0.0, \
             Num failed transfers=0, Num KV expired reqs=0"
        );

        let bytes_only =
            KvTransferStats::from_wire(&map(vec![("bytes_transferred", numbers(&[0.0]))]));
        assert_eq!(bytes_only.samples("transfer_duration"), None);
        assert_eq!(bytes_only.samples("bytes_transferred"), Some(&[][..]));
        let valid_report = KvTransferStats::from_wire(&map(vec![
            ("transfer_duration", numbers(&[1.0])),
            ("bytes_transferred", numbers(&[MIB])),
        ]));
        let expected_merged = "Num successful transfers=1, Avg xfer time (ms)=1000.0, \
                               P90 xfer time (ms)=1000.0, Avg MB per transfer=1.0, \
                               Throughput (MB/s)=1.0, Avg number of descriptors=0.0, \
                               Num failed transfers=0, Num KV expired reqs=0";
        let mut bytes_first = bytes_only.clone();
        bytes_first.merge(valid_report.clone());
        assert_eq!(bytes_first.summary(), expected_merged);
        let mut valid_first = valid_report;
        valid_first.merge(bytes_only);
        assert_eq!(valid_first.summary(), expected_merged);
    }

    #[test]
    fn mean_is_order_independent_for_finite_sums_and_overflow_safe() {
        let mut twos_first = vec![2.0; 9];
        twos_first.extend([1.0; 3]);
        let mut ones_first = vec![1.0; 3];
        ones_first.extend([2.0; 9]);

        assert_eq!(mean(&twos_first), 1.75);
        assert_eq!(mean(&ones_first), 1.75);
        assert_eq!(rounded(mean(&twos_first), 1), "1.8");
        assert_eq!(rounded(mean(&ones_first), 1), "1.8");

        let s1 = KvTransferStats::default()
            .with_samples("transfer_duration", vec![1.0])
            .with_samples("num_descriptors", twos_first);
        let s2 = KvTransferStats::default()
            .with_samples("transfer_duration", vec![1.0])
            .with_samples("num_descriptors", ones_first);
        assert!(s1.summary().contains("Avg number of descriptors=1.8"));
        assert_eq!(s1.summary(), s2.summary());

        assert_eq!(mean(&[0.0]), 0.0);
        assert_eq!(mean(&[3.0, 1.0, 1.0]), 5.0 / 3.0);
        assert_eq!(mean(&[f64::MAX, f64::MAX]), f64::MAX);
        assert_eq!(mean(&[f64::MAX, f64::NAN, f64::MAX]), f64::MAX);
        assert_eq!(mean(&[f64::MAX; 3]), f64::MAX);
        assert_eq!(mean(&[-f64::MAX; 3]), -f64::MAX);
        assert_eq!(mean(&[f64::MAX, f64::MAX, 0.0]), (2.0 / 3.0) * f64::MAX);
        assert_eq!(mean(&[-f64::MAX, -f64::MAX, 1.0]), (-2.0 / 3.0) * f64::MAX);
        assert_eq!(mean(&[1e308, 1e308]), 1e308);
    }

    #[test]
    fn non_finite_and_extreme_samples_never_poison_stats_or_rounding() {
        let mixed = KvTransferStats::default()
            .with_samples("transfer_duration", vec![f64::NAN, 0.2, f64::INFINITY])
            .with_samples("bytes_transferred", vec![f64::NEG_INFINITY, 2.0 * MIB])
            .with_samples("num_descriptors", vec![f64::NAN, 3.0]);
        assert_eq!(
            mixed.summary(),
            "Num successful transfers=1, Avg xfer time (ms)=200.0, P90 xfer time (ms)=200.0, \
             Avg MB per transfer=2.0, Throughput (MB/s)=10.0, Avg number of descriptors=3.0, \
             Num failed transfers=0, Num KV expired reqs=0"
        );

        let all_bad = KvTransferStats::default()
            .with_samples("transfer_duration", vec![f64::NAN, f64::INFINITY])
            .with_samples("num_failed_transfers", vec![1.0]);
        assert_eq!(
            all_bad.summary(),
            "Num successful transfers=0, Avg xfer time (ms)=0, P90 xfer time (ms)=0, \
             Avg MB per transfer=0, Throughput (MB/s)=0, Avg number of descriptors=0, \
             Num failed transfers=1, Num KV expired reqs=0"
        );

        let overflow = KvTransferStats::default()
            .with_samples("transfer_duration", vec![1e308, 1e308])
            .with_samples("bytes_transferred", vec![1e308, 1e308]);
        let line = overflow.summary();
        assert!(!line.contains("NaN") && !line.contains("inf"), "{line}");

        assert_eq!(mean(&[f64::NAN, f64::INFINITY]), 0.0);
        assert_eq!(percentile_90(&[f64::NAN, f64::NEG_INFINITY]), 0.0);
        assert_eq!(percentile_90(&[3.9, 3.9]), 3.9);
        assert!((percentile_90(&[1.0, 2.0, 3.0]) - 2.8).abs() < 1e-12);
        let extreme_p90 = percentile_90(&[-1e308, 1e308]);
        assert!(extreme_p90.is_finite() && (extreme_p90 - 0.8e308).abs() <= 1e294);
        assert_eq!(rounded(1e308, 3), "1e308");
        assert_eq!(rounded(-1e308, 3), "-1e308");
        assert_eq!(rounded(f64::NAN, 3), "0.0");
        assert_eq!(rounded(f64::INFINITY, 3), "0.0");
        assert_eq!(rounded(f64::NEG_INFINITY, 3), "0.0");
    }

    #[test]
    fn fold_into_handles_flat_stacked_partial_negative_extreme_and_capped_samples() {
        let at1 = Instant::now();
        let flat = KvTransferStats::default()
            .with_samples("transfer_duration", vec![0.01, -0.5, f64::NAN, 0.03])
            .with_samples("bytes_transferred", vec![1024.0, 9999.0, 9999.0, 3072.0])
            .with_samples("num_failed_transfers", vec![-1.0, 1.0])
            .with_samples("num_failed_handshakes", vec![f64::NAN, -2.0, 1.0, 1.0])
            .with_samples("num_kv_expired_reqs", vec![-3.0, f64::INFINITY, 1.0]);
        let mut t = StepTelemetry::default();
        let mut durs = Vec::new();
        assert_eq!(flat.fold_into(&mut t, at1, Some((&mut durs, 16))), 0);
        assert!(t.saw_kv_transfer);
        assert_eq!(
            (
                t.preemptions,
                t.eager_steps,
                t.kv_transfer_bytes,
                t.kv_transfer_failures,
                t.kv_transfer_expired
            ),
            (0, 0, 4096, 3, 1)
        );
        assert_eq!(durs, vec![0.01, 0.03]);
        let (ms, observed) = t.last_kv_transfer_latency_ms.unwrap();
        assert!((ms - 20.0).abs() < 1e-9);
        assert_eq!(observed, at1);

        let neg_bytes = KvTransferStats::default()
            .with_samples("transfer_duration", vec![0.02, 0.04])
            .with_samples("bytes_transferred", vec![-100.0, 2048.0]);
        let mut t_neg = StepTelemetry::default();
        let mut d_neg = Vec::new();
        assert_eq!(
            neg_bytes.fold_into(&mut t_neg, at1, Some((&mut d_neg, 16))),
            0
        );
        assert_eq!(t_neg.kv_transfer_bytes, 2048);
        assert_eq!(d_neg, vec![0.04]);

        let no_bytes = KvTransferStats::default().with_samples("transfer_duration", vec![0.05]);
        let mut t_nb = StepTelemetry::default();
        assert_eq!(no_bytes.fold_into(&mut t_nb, at1, None), 0);
        assert_eq!(t_nb.kv_transfer_bytes, 0);
        assert!((t_nb.last_kv_transfer_latency_ms.unwrap().0 - 50.0).abs() < 1e-9);

        let neg_zero = KvTransferStats::default().with_samples("transfer_duration", vec![-0.0]);
        let mut t_nz = StepTelemetry::default();
        let mut d_nz = Vec::new();
        assert_eq!(neg_zero.fold_into(&mut t_nz, at1, Some((&mut d_nz, 4))), 0);
        assert!(d_nz[0].is_sign_positive() && d_nz[0] == 0.0);
        assert!(t_nz
            .last_kv_transfer_latency_ms
            .unwrap()
            .0
            .is_sign_positive());

        let extreme = KvTransferStats::default().with_samples("transfer_duration", vec![1e308]);
        let mut t_ext = StepTelemetry::default();
        let mut d_ext = Vec::new();
        assert_eq!(
            extreme.fold_into(&mut t_ext, at1, Some((&mut d_ext, 16))),
            0
        );
        assert_eq!(d_ext, vec![1e308]);
        assert_eq!(t_ext.last_kv_transfer_latency_ms, None);

        let at2 = at1 + std::time::Duration::from_secs(5);
        let fail_only = KvTransferStats::default()
            .with_samples("num_failed_transfers", vec![1.0, 1.0])
            .with_samples("num_kv_expired_reqs", vec![1.0]);
        let mut t_fail = StepTelemetry::default();
        assert_eq!(fail_only.fold_into(&mut t_fail, at2, None), 0);
        assert!(t_fail.saw_kv_transfer);
        assert_eq!(t_fail.last_kv_transfer_latency_ms, None);
        t.merge(t_fail);
        assert_eq!(
            (
                t.kv_transfer_bytes,
                t.kv_transfer_failures,
                t.kv_transfer_expired
            ),
            (4096, 5, 2)
        );
        assert_eq!(t.last_kv_transfer_latency_ms.unwrap().1, at1);

        let stacked = KvTransferStats::from_wire(&map(vec![
            (
                "NixlConnector",
                map(vec![(
                    "data",
                    map(vec![
                        ("transfer_duration", numbers(&[0.01, 0.02, 0.03])),
                        ("bytes_transferred", numbers(&[100.0, 200.0, 300.0])),
                    ]),
                )]),
            ),
            (
                "SharedStorageConnector",
                map(vec![
                    ("transfer_duration", numbers(&[0.04])),
                    ("num_failed_transfers", numbers(&[1.0])),
                ]),
            ),
        ]));
        let mut t_stack = StepTelemetry::default();
        let mut capped = Vec::new();
        assert_eq!(
            stacked.fold_into(&mut t_stack, at2, Some((&mut capped, 2))),
            2
        );
        assert_eq!(
            (
                t_stack.kv_transfer_bytes,
                t_stack.kv_transfer_failures,
                t_stack.kv_transfer_expired
            ),
            (600, 1, 0)
        );
        assert_eq!(capped.len(), 2);
        let (ms_stack, obs_stack) = t_stack.last_kv_transfer_latency_ms.unwrap();
        assert!((ms_stack - 25.0).abs() < 1e-9);
        assert_eq!(obs_stack, at2);
    }

    #[test]
    fn fold_into_ignores_negative_failure_and_expiration_samples() {
        let wire = KvTransferStats::from_wire(&map(vec![
            ("transfer_duration", numbers(&[0.01, -0.5, 0.02, 0.03])),
            (
                "bytes_transferred",
                numbers(&[MIB, 9.0 * MIB, -MIB, 3.0 * MIB]),
            ),
            ("num_failed_transfers", numbers(&[-1.0, 1.0])),
            ("num_failed_handshakes", numbers(&[-3.0, 0.0, 2.0])),
            ("num_kv_expired_reqs", numbers(&[-2.0, 1.0, 1.0])),
            ("scalar_neg", OpaqueValue::F64(-1.0)),
        ]));
        assert_eq!(wire.samples("transfer_duration"), Some(&[0.01, 0.03][..]));
        assert_eq!(
            wire.samples("bytes_transferred"),
            Some(&[MIB, 3.0 * MIB][..])
        );
        assert_eq!(wire.samples("num_failed_transfers"), Some(&[1.0][..]));
        assert_eq!(wire.samples("num_failed_handshakes"), Some(&[0.0, 2.0][..]));
        assert_eq!(wire.samples("num_kv_expired_reqs"), Some(&[1.0, 1.0][..]));
        assert_eq!(wire.samples("scalar_neg"), None);
        let mut t = StepTelemetry::default();
        let mut durs = Vec::new();
        assert_eq!(
            wire.fold_into(&mut t, Instant::now(), Some((&mut durs, 16))),
            0
        );
        assert_eq!(t.kv_transfer_bytes, (4.0 * MIB) as u64);
        assert_eq!(t.kv_transfer_failures, 3);
        assert_eq!(t.kv_transfer_expired, 2);
        assert_eq!(durs, vec![0.01, 0.03]);
        assert_eq!(
            wire.summary(),
            "Num successful transfers=2, Avg xfer time (ms)=20.0, P90 xfer time (ms)=28.0, \
             Avg MB per transfer=2.0, Throughput (MB/s)=100.0, Avg number of descriptors=0.0, \
             Num failed transfers=3, Num KV expired reqs=2"
        );
    }
}
