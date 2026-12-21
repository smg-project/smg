//! Per-worker series kept apart from the Prometheus exporter, which cannot delete a series
//! (metrics-rs/metrics#653), so a removed worker's series leave `/metrics`.

use std::{
    borrow::Cow,
    cell::Cell,
    collections::{BTreeMap, HashMap},
    fmt::{Display, Write as _},
    ops::Range,
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
        Arc, OnceLock, Weak,
    },
};

use metrics::{
    atomics::AtomicU64, Counter, Gauge, Histogram, HistogramFn, Key, KeyName, Metadata, Recorder,
    SharedString, Unit,
};
use metrics_exporter_prometheus::{
    formatting::{
        sanitize_label_key, sanitize_label_value, sanitize_metric_name, write_help_line,
        write_type_line,
    },
    Distribution, DistributionBuilder,
};
use metrics_util::{
    registry::{Registry, Storage},
    storage::AtomicBucket,
};
use parking_lot::{Mutex, RwLock};
use quanta::Instant;

use crate::identity::basic::Worker;

const WORKER_LABEL: &str = "worker";

static INSTALLED: OnceLock<Arc<WorkerSeries>> = OnceLock::new();

/// Installs the store the global recorder routes to; a call after the first is ignored.
pub fn install(series: Arc<WorkerSeries>) {
    let _ = INSTALLED.set(series);
}

pub(crate) fn installed() -> Option<&'static Arc<WorkerSeries>> {
    INSTALLED.get()
}

/// The installed store, a default one (the exporter's quantiles, no buckets) installed first when
/// the process has none: what a test of the registry's handoff to the store reads.
#[cfg(any(test, feature = "test-util"))]
pub fn installed_or_default() -> &'static Arc<WorkerSeries> {
    INSTALLED.get_or_init(|| Arc::new(WorkerSeries::with_exporter_quantiles()))
}

#[cfg(any(test, feature = "test-util"))]
impl WorkerSeries {
    pub(crate) fn with_exporter_quantiles() -> Self {
        Self::new(DistributionBuilder::new(
            metrics_util::parse_quantiles(&[0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0]),
            None,
            None,
            None,
            None,
            None,
        ))
    }
}

/// Append the installed store's series to a scrape.
pub fn render_into(out: &mut String) {
    if let Some(series) = INSTALLED.get() {
        series.render_into(out);
    }
}

/// Moves the bucketed histogram families with no `worker` label to the store, rendered by
/// [`render_into`] alone, so only a host that appends it to the exporter's text calls this. It
/// takes only while no series of such a family has registered with the exporter; `false` leaves
/// them all there.
#[must_use]
pub fn keep_histograms() -> bool {
    INSTALLED
        .get()
        .is_some_and(|series| series.keep_histograms())
}

/// Fold the installed store's histogram samples, as the exporter's upkeep does.
pub fn run_upkeep() {
    if let Some(series) = INSTALLED.get() {
        series.run_upkeep();
    }
}

/// What the store keeps of an address besides its series: the workers that
/// served it and may still write for it, and whether its registration was
/// removed.
#[derive(Default)]
struct Address {
    retired: bool,
    writers: Vec<Weak<dyn Worker>>,
}

/// The per-worker series of the process, keyed by the worker URL.
pub struct WorkerSeries {
    /// Handle creation holds the read side, retirement the write side, so no series is created for
    /// an address between its retirement and the drop of its series.
    addresses: RwLock<HashMap<String, Address>>,
    /// The upkeep forgot a retired address since the last registration: a
    /// thread may still keep a no-op handle it built for that address.
    forgot_retired: AtomicBool,
    registry: Registry<Key, WorkerStorage>,
    descriptions: RwLock<HashMap<String, SharedString>>,
    distribution_builder: Arc<DistributionBuilder>,
    distributions: Mutex<HashMap<Key, Distribution>>,
    bucketed: RwLock<HashMap<String, bool>>,
    unkeyed_histograms: AtomicU8,
}

const UNSETTLED: u8 = 0;
const WITH_EXPORTER: u8 = 1;
const IN_CELLS: u8 = 2;

impl WorkerSeries {
    /// A store whose histograms take the exporter's bucket configuration.
    pub fn new(distribution_builder: DistributionBuilder) -> Self {
        let distribution_builder = Arc::new(distribution_builder);
        Self {
            addresses: RwLock::new(HashMap::new()),
            forgot_retired: AtomicBool::new(false),
            registry: Registry::new(WorkerStorage(Arc::clone(&distribution_builder))),
            descriptions: RwLock::new(HashMap::new()),
            distribution_builder,
            distributions: Mutex::new(HashMap::new()),
            bucketed: RwLock::new(HashMap::new()),
            unkeyed_histograms: AtomicU8::new(UNSETTLED),
        }
    }

    /// Returns whether a kept handle may be a no-op one, built while an address was retired: this
    /// address until now, or one the upkeep forgot since the last registration.
    pub(crate) fn activate(&self, url: &str) -> bool {
        let mut addresses = self.addresses.write();
        let mut noop_kept = self.forgot_retired.swap(false, Ordering::AcqRel);
        let Some(address) = addresses.get_mut(url) else {
            return noop_kept;
        };
        noop_kept |= std::mem::take(&mut address.retired);
        let nothing_to_keep = address.writers.is_empty();
        if nothing_to_keep {
            addresses.remove(url);
        }
        noop_kept
    }

    pub(crate) fn replaced(&self, url: &str, worker: Weak<dyn Worker>) {
        let mut addresses = self.addresses.write();
        let address = addresses.entry(url.to_owned()).or_default();
        address.writers.retain(|writer| writer.strong_count() > 0);
        address.writers.push(worker);
    }

    /// Drops the series at `url`, whose registration was removed, and its later writes until the
    /// address registers again or no handle holds `worker` or an instance replaced before it.
    pub fn retire(&self, url: &str, worker: Weak<dyn Worker>) {
        let mut addresses = self.addresses.write();
        let address = addresses.entry(url.to_owned()).or_default();
        address.retired = true;
        address.writers.push(worker);
        self.registry.retain_counters(|key, _| !keyed_to(key, url));
        self.registry.retain_gauges(|key, _| !keyed_to(key, url));
        self.registry
            .retain_histograms(|key, _| !keyed_to(key, url));
        self.distributions
            .lock()
            .retain(|key, _| !keyed_to(key, url));
    }

    /// Drops gauge series named `name` keyed to `url`.
    pub fn remove_gauge(&self, name: &str, url: &str) {
        self.registry
            .retain_gauges(|key, _| !(key.name() == name && keyed_to(key, url)));
    }

    fn describe(&self, name: &KeyName, description: &SharedString) {
        self.descriptions
            .write()
            .entry(sanitize_metric_name(name.as_str()))
            .or_insert_with(|| description.clone());
    }

    fn counter(&self, key: &Key, url: &str) -> Counter {
        let addresses = self.addresses.read();
        if addresses.get(url).is_some_and(|address| address.retired) {
            return Counter::noop();
        }
        self.registry
            .get_or_create_counter(key, |counter| Counter::from_arc(Arc::clone(counter)))
    }

    fn gauge(&self, key: &Key, url: &str) -> Gauge {
        let addresses = self.addresses.read();
        if addresses.get(url).is_some_and(|address| address.retired) {
            return Gauge::noop();
        }
        self.registry
            .get_or_create_gauge(key, |gauge| Gauge::from_arc(Arc::clone(gauge)))
    }

    fn histogram(&self, key: &Key, url: &str) -> Histogram {
        let addresses = self.addresses.read();
        if addresses.get(url).is_some_and(|address| address.retired) {
            return Histogram::noop();
        }
        self.registry.get_or_create_histogram(key, Samples::handle)
    }

    fn keep_histograms(&self) -> bool {
        let settled = self.unkeyed_histograms.compare_exchange(
            UNSETTLED,
            IN_CELLS,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        settled.is_ok() || settled == Err(IN_CELLS)
    }

    /// `None` for a family that stays with the exporter: every one until the host asks, every one
    /// for good once a series registered before the host asked, and one rendered as a summary.
    fn bucketed(&self, key: &Key) -> Option<Histogram> {
        match self.unkeyed_histograms.load(Ordering::Relaxed) {
            IN_CELLS => {}
            WITH_EXPORTER => return None,
            _ => {
                // The first series to register settles it for them all.
                let settled = self.unkeyed_histograms.compare_exchange(
                    UNSETTLED,
                    WITH_EXPORTER,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                if settled != Err(IN_CELLS) {
                    return None;
                }
            }
        }
        let known = self.bucketed.read().get(key.name()).copied();
        let bucketed = known.unwrap_or_else(|| {
            let kind = self
                .distribution_builder
                .get_distribution_type(&sanitize_metric_name(key.name()));
            let bucketed = kind == "histogram";
            self.bucketed
                .write()
                .insert(key.name().to_owned(), bucketed);
            bucketed
        });
        bucketed.then(|| self.registry.get_or_create_histogram(key, Samples::handle))
    }

    /// The number of retired addresses, for the tests.
    #[cfg(any(test, feature = "test-util"))]
    pub fn retired_len(&self) -> usize {
        self.addresses
            .read()
            .values()
            .filter(|address| address.retired)
            .count()
    }

    /// Whether `worker_url` is retired, for the tests.
    #[cfg(any(test, feature = "test-util"))]
    pub fn is_retired(&self, worker_url: &str) -> bool {
        self.addresses
            .read()
            .get(worker_url)
            .is_some_and(|address| address.retired)
    }

    /// A writer that keys by the URL alone must hold the worker through its write, so the retired
    /// set stays bounded by the removed and replaced workers still referenced.
    pub fn run_upkeep(&self) {
        self.addresses.write().retain(|_, address| {
            address.writers.retain(|writer| writer.strong_count() > 0);
            let referenced = !address.writers.is_empty();
            if address.retired && !referenced {
                self.forgot_retired.store(true, Ordering::Release);
            }
            referenced
        });
        let mut distributions = self.distributions.lock();
        self.registry.visit_histograms(|key, samples| {
            let Samples::Timed(samples) = samples else {
                return;
            };
            let distribution = distributions.entry(key.clone()).or_insert_with(|| {
                self.distribution_builder
                    .get_distribution(&sanitize_metric_name(key.name()))
            });
            samples
                .0
                .clear_with(|batch| distribution.record_samples(batch));
        });
    }

    /// Append the stored series to `out` in the exposition format: one family per metric name, the
    /// samples in label order.
    pub fn render_into(&self, out: &mut String) {
        let descriptions = self.descriptions.read();

        let mut bytes = 0;
        self.registry
            .visit_counters(|key, _| bytes += label_bytes(key));
        let mut counters = Families::sized(bytes);
        self.registry
            .visit_counters(|key, counter| counters.add(key, counter.load(Ordering::Acquire)));
        counters.write_into(out, "counter", &descriptions);

        let mut bytes = 0;
        self.registry
            .visit_gauges(|key, _| bytes += label_bytes(key));
        let mut gauges = Families::sized(bytes);
        self.registry.visit_gauges(|key, gauge| {
            gauges.add(key, f64::from_bits(gauge.load(Ordering::Acquire)));
        });
        gauges.write_into(out, "gauge", &descriptions);

        self.run_upkeep();
        let distributions = self.distributions.lock();
        let mut bytes = distributions.keys().map(label_bytes).sum();
        self.registry.visit_histograms(|key, samples| {
            if matches!(samples, Samples::Cells(_)) {
                bytes += label_bytes(key);
            }
        });
        let mut families = Families::sized(bytes);
        for (key, distribution) in distributions.iter() {
            families.add(key, Folded::Kept(distribution));
        }
        self.registry.visit_histograms(|key, samples| {
            if let Samples::Cells(cells) = samples {
                families.add(key, Folded::Cells(Arc::clone(cells)));
            }
        });
        let label_text = families.label_text;
        for (name, mut series) in families.by_name {
            let kind = self.distribution_builder.get_distribution_type(&name);
            if kind == "native_histogram" {
                // Only the protobuf exposition carries native histograms.
                continue;
            }
            series.sort_by_key(|(labels, _)| &label_text[labels.clone()]);
            write_family(out, &name, kind, descriptions.get(&name));
            let mut series = series.into_iter().peekable();
            while let Some((labels, folded)) = series.next() {
                let labels = &label_text[labels];
                let (sum, count) = match folded {
                    Folded::Cells(cells) => {
                        // The keys that clean to this family and these labels are one series, as
                        // the exporter folds them: their cells add up.
                        let mut alike = Vec::new();
                        while let Some((_, Folded::Cells(more))) = series.next_if(|(next, more)| {
                            label_text[next.clone()] == *labels && matches!(more, Folded::Cells(_))
                        }) {
                            alike.push(more);
                        }
                        let in_cell = |cell: usize| {
                            cells.count(cell)
                                + alike.iter().map(|more| more.count(cell)).sum::<u64>()
                        };
                        let mut count = 0_u64;
                        for (cell, le) in cells.bounds.iter().enumerate() {
                            count += in_cell(cell);
                            write_sample(
                                out,
                                &name,
                                Some("bucket"),
                                labels,
                                Some(("le", le)),
                                &count,
                            );
                        }
                        count += in_cell(cells.bounds.len());
                        write_sample(
                            out,
                            &name,
                            Some("bucket"),
                            labels,
                            Some(("le", &"+Inf")),
                            &count,
                        );
                        let sum = cells.sum() + alike.iter().map(|more| more.sum()).sum::<f64>();
                        (sum, count)
                    }
                    Folded::Kept(Distribution::Summary(summary, quantiles, sum)) => {
                        let snapshot = summary.snapshot(Instant::now());
                        for quantile in quantiles.iter() {
                            let value = snapshot.quantile(quantile.value()).unwrap_or(0.0);
                            let quantile = quantile.value();
                            write_sample(
                                out,
                                &name,
                                None,
                                labels,
                                Some(("quantile", &quantile)),
                                &value,
                            );
                        }
                        (*sum, u64::try_from(summary.count()).unwrap_or(u64::MAX))
                    }
                    Folded::Kept(Distribution::Histogram(histogram)) => {
                        for (le, count) in histogram.buckets() {
                            write_sample(
                                out,
                                &name,
                                Some("bucket"),
                                labels,
                                Some(("le", &le)),
                                &count,
                            );
                        }
                        write_sample(
                            out,
                            &name,
                            Some("bucket"),
                            labels,
                            Some(("le", &"+Inf")),
                            &histogram.count(),
                        );
                        (histogram.sum(), histogram.count())
                    }
                    Folded::Kept(Distribution::NativeHistogram(_)) => continue,
                };
                write_sample(out, &name, Some("sum"), labels, None, &sum);
                write_sample(out, &name, Some("count"), labels, None, &count);
            }
            out.push('\n');
        }
    }
}

/// The gateway's recorder: series labelled `worker` go to the store, as do the bucketed histograms
/// without that label after [`keep_histograms`]; the rest go to the Prometheus exporter.
pub struct WorkerSeriesRecorder<R> {
    inner: R,
    series: Arc<WorkerSeries>,
}

impl<R> WorkerSeriesRecorder<R> {
    pub fn new(inner: R, series: Arc<WorkerSeries>) -> Self {
        Self { inner, series }
    }
}

impl<R: Recorder> Recorder for WorkerSeriesRecorder<R> {
    fn describe_counter(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
        self.series.describe(&key, &description);
        self.inner.describe_counter(key, unit, description);
    }

    fn describe_gauge(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
        self.series.describe(&key, &description);
        self.inner.describe_gauge(key, unit, description);
    }

    fn describe_histogram(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
        self.series.describe(&key, &description);
        self.inner.describe_histogram(key, unit, description);
    }

    fn register_counter(&self, key: &Key, metadata: &Metadata<'_>) -> Counter {
        match worker_url(key) {
            Some(url) => self.series.counter(key, url),
            None => self.inner.register_counter(key, metadata),
        }
    }

    fn register_gauge(&self, key: &Key, metadata: &Metadata<'_>) -> Gauge {
        match worker_url(key) {
            Some(url) => self.series.gauge(key, url),
            None => self.inner.register_gauge(key, metadata),
        }
    }

    fn register_histogram(&self, key: &Key, metadata: &Metadata<'_>) -> Histogram {
        match worker_url(key) {
            Some(url) => self.series.histogram(key, url),
            None => match self.series.bucketed(key) {
                Some(histogram) => histogram,
                None => self.inner.register_histogram(key, metadata),
            },
        }
    }
}

#[derive(Debug)]
struct WorkerStorage(Arc<DistributionBuilder>);

impl Storage<Key> for WorkerStorage {
    type Counter = Arc<AtomicU64>;
    type Gauge = Arc<AtomicU64>;
    type Histogram = Samples;

    fn counter(&self, _: &Key) -> Self::Counter {
        Arc::new(AtomicU64::new(0))
    }

    fn gauge(&self, _: &Key) -> Self::Gauge {
        Arc::new(AtomicU64::new(0))
    }

    fn histogram(&self, key: &Key) -> Self::Histogram {
        match self.0.get_distribution(&sanitize_metric_name(key.name())) {
            Distribution::Histogram(histogram) => Samples::Cells(Arc::new(BucketCells::new(
                histogram.buckets().into_iter().map(|(bound, _)| bound),
                STRIPES,
            ))),
            Distribution::Summary(..) | Distribution::NativeHistogram(_) => {
                Samples::Timed(Arc::new(TimedSamples(AtomicBucket::new())))
            }
        }
    }
}

#[derive(Clone, Debug)]
enum Samples {
    Timed(Arc<TimedSamples>),
    Cells(Arc<BucketCells>),
}

impl Samples {
    fn handle(&self) -> Histogram {
        match self {
            Self::Timed(samples) => Histogram::from_arc(Arc::clone(samples)),
            Self::Cells(cells) => Histogram::from_arc(Arc::clone(cells)),
        }
    }
}

/// No record takes this road: every handle comes from [`Samples::handle`].
impl HistogramFn for Samples {
    fn record(&self, value: f64) {
        match self {
            Self::Timed(samples) => samples.record(value),
            Self::Cells(cells) => cells.record(value),
        }
    }
}

enum Folded<'d> {
    Kept(&'d Distribution),
    Cells(Arc<BucketCells>),
}

#[derive(Debug)]
struct TimedSamples(AtomicBucket<(f64, Instant)>);

impl HistogramFn for TimedSamples {
    fn record(&self, value: f64) {
        self.0.push((value, Instant::now()));
    }
}

const STRIPES: usize = 8;

/// A sample over the ninth of more than nine ascending bounds halves the rest instead of scanning.
const SCANNED_BOUNDS: usize = 9;

const LINE_WORDS: usize = 8;

thread_local! {
    /// `usize::MAX` until the thread takes a number.
    static THREAD_NUMBER: Cell<usize> = const { Cell::new(usize::MAX) };
}

static THREADS: AtomicUsize = AtomicUsize::new(0);

fn thread_number() -> usize {
    THREAD_NUMBER
        .try_with(|number| {
            if number.get() == usize::MAX {
                number.set(THREADS.fetch_add(1, Ordering::Relaxed));
            }
            number.get()
        })
        .unwrap_or(0)
}

/// A sample counts in the cell of the first bound, in configured order, that it is no greater than;
/// a sample over every bound, and a NaN, counts in the last cell.
#[derive(Debug)]
struct BucketCells {
    bounds: Box<[f64]>,
    halve_above: f64,
    /// From `first_word` on, each stripe fills whole 64-byte lines: first the sum of its samples,
    /// as the bits of an `f64`, then one count a bound and one for samples over every bound.
    words: Box<[AtomicU64]>,
    first_word: usize,
    stripe_words: usize,
    last_stripe: usize,
}

impl BucketCells {
    fn new(bounds: impl Iterator<Item = f64>, stripes: usize) -> Self {
        let bounds: Box<[f64]> = bounds.collect();
        let halve_above = match bounds.get(SCANNED_BOUNDS - 1) {
            Some(&ninth) if bounds.len() > SCANNED_BOUNDS && bounds.is_sorted() => ninth,
            _ => f64::INFINITY,
        };
        let stripes = stripes.max(1).next_power_of_two();
        let stripe_words = (bounds.len() + 2).next_multiple_of(LINE_WORDS);
        let words: Box<[AtomicU64]> = (0..stripes * stripe_words + LINE_WORDS - 1)
            .map(|_| AtomicU64::new(0))
            .collect();
        let start = words.as_ptr().addr();
        let line_bytes = LINE_WORDS * size_of::<AtomicU64>();
        let first_word = (start.next_multiple_of(line_bytes) - start) / size_of::<AtomicU64>();
        Self {
            bounds,
            halve_above,
            words,
            first_word,
            stripe_words,
            last_stripe: stripes - 1,
        }
    }

    fn word(&self, stripe: usize, word: usize) -> Option<&AtomicU64> {
        self.words
            .get(self.first_word + stripe * self.stripe_words + word)
    }

    fn count(&self, cell: usize) -> u64 {
        (0..=self.last_stripe)
            .filter_map(|stripe| self.word(stripe, 1 + cell))
            .map(|count| count.load(Ordering::Relaxed))
            .sum()
    }

    fn sum(&self) -> f64 {
        (0..=self.last_stripe)
            .filter_map(|stripe| self.word(stripe, 0))
            .map(|sum| f64::from_bits(sum.load(Ordering::Relaxed)))
            .fold(0.0, |sum, stripe| sum + stripe)
    }
}

impl HistogramFn for BucketCells {
    fn record(&self, value: f64) {
        let cell = if value > self.halve_above {
            SCANNED_BOUNDS + self.bounds[SCANNED_BOUNDS..].partition_point(|bound| *bound < value)
        } else {
            self.bounds
                .iter()
                .position(|bound| value <= *bound)
                .unwrap_or(self.bounds.len())
        };
        let stripe = thread_number() & self.last_stripe;
        if let Some(count) = self.word(stripe, 1 + cell) {
            count.fetch_add(1, Ordering::Relaxed);
        }
        let Some(sum) = self.word(stripe, 0) else {
            return;
        };
        let mut seen = sum.load(Ordering::Relaxed);
        loop {
            let next = (f64::from_bits(seen) + value).to_bits();
            match sum.compare_exchange_weak(seen, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(now) => seen = now,
            }
        }
    }
}

fn worker_url(key: &Key) -> Option<&str> {
    key.labels()
        .find(|label| label.key() == WORKER_LABEL)
        .map(|label| label.value())
}

fn keyed_to(key: &Key, url: &str) -> bool {
    worker_url(key) == Some(url)
}

fn cleaned<'t>(
    text: &'t str,
    valid: impl Fn(usize, char) -> bool,
    clean: impl FnOnce(&str) -> String,
) -> Cow<'t, str> {
    if text.chars().enumerate().all(|(i, c)| valid(i, c)) {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(clean(text))
    }
}

/// The three rules repeat the exporter's own (`metrics_exporter_prometheus::formatting`), which are
/// private to it.
fn metric_name_char(i: usize, c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || c == ':' || (i != 0 && c.is_ascii_digit())
}

fn label_key_char(i: usize, c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || (i != 0 && c.is_ascii_digit())
}

fn label_value_char(_: usize, c: char) -> bool {
    !matches!(c, '\n' | '"' | '\\')
}

/// The samples of one kind, by family. Their label texts stand in one buffer.
struct Families<V> {
    label_text: String,
    by_name: BTreeMap<String, Vec<(Range<usize>, V)>>,
}

impl<V> Families<V> {
    /// Takes the sum of [`label_bytes`] over the keys to come, so the buffer is allocated once.
    fn sized(label_bytes: usize) -> Self {
        Self {
            label_text: String::with_capacity(label_bytes),
            by_name: BTreeMap::new(),
        }
    }

    fn add(&mut self, key: &Key, value: V) {
        let sample = (push_labels(&mut self.label_text, key), value);
        let name = cleaned(key.name(), metric_name_char, sanitize_metric_name);
        match self.by_name.get_mut(name.as_ref()) {
            Some(family) => family.push(sample),
            None => {
                self.by_name.insert(name.into_owned(), vec![sample]);
            }
        }
    }
}

impl<V: Display> Families<V> {
    fn write_into(
        self,
        out: &mut String,
        kind: &str,
        descriptions: &HashMap<String, SharedString>,
    ) {
        for (name, mut series) in self.by_name {
            series.sort_by_key(|(labels, _)| &self.label_text[labels.clone()]);
            write_family(out, &name, kind, descriptions.get(&name));
            for (labels, value) in &series {
                let labels = &self.label_text[labels.clone()];
                write_sample(out, &name, None, labels, None, value);
            }
            out.push('\n');
        }
    }
}

/// At least what [`push_labels`] writes for `key`, as long as no label needs cleaning.
fn label_bytes(key: &Key) -> usize {
    key.labels()
        .map(|label| label.key().len() + label.value().len() + 4)
        .sum()
}

/// Appends the labels of `key` and gives their range. A cleaned pair ends with its closing quote
/// and quotes inside values are escaped, so samples sort by this text as by their list of pairs.
fn push_labels(text: &mut String, key: &Key) -> Range<usize> {
    let start = text.len();
    for label in key.labels() {
        if text.len() > start {
            text.push(',');
        }
        text.push_str(&cleaned(label.key(), label_key_char, sanitize_label_key));
        text.push_str("=\"");
        text.push_str(&cleaned(
            label.value(),
            label_value_char,
            sanitize_label_value,
        ));
        text.push('"');
    }
    start..text.len()
}

fn write_family(out: &mut String, name: &str, kind: &str, description: Option<&SharedString>) {
    if let Some(description) = description {
        write_help_line(out, name, None, None, description);
    }
    write_type_line(out, name, None, None, kind);
}

fn write_sample(
    out: &mut String,
    name: &str,
    suffix: Option<&str>,
    labels: &str,
    extra: Option<(&str, &dyn Display)>,
    value: &dyn Display,
) {
    out.push_str(name);
    if let Some(suffix) = suffix {
        out.push('_');
        out.push_str(suffix);
    }
    if !labels.is_empty() || extra.is_some() {
        out.push('{');
        out.push_str(labels);
        if let Some((key, value)) = extra {
            if !labels.is_empty() {
                out.push(',');
            }
            let _ = write!(out, "{key}=\"{value}\"");
        }
        out.push('}');
    }
    let _ = writeln!(out, " {value}");
}

#[cfg(test)]
mod tests {
    use metrics::{counter, describe_counter, gauge, histogram, Label};
    use metrics_exporter_prometheus::{Matcher, PrometheusBuilder, PrometheusHandle};
    use metrics_util::parse_quantiles;

    use super::*;
    use crate::identity::basic::BasicWorker;

    const WORKER_A: &str = "grpc://[fd00::a]:50051";
    const WORKER_B: &str = "grpc://[fd00::b]:50051";

    /// The gateway's default bounds of a `*_duration_seconds` family.
    const DURATION_BOUNDS: [f64; 29] = [
        0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 45.0,
        60.0, 90.0, 120.0, 180.0, 240.0, 300.0, 480.0, 900.0, 1200.0, 1800.0, 2700.0, 3600.0,
        5400.0, 7200.0,
    ];

    fn store() -> Arc<WorkerSeries> {
        let overrides = HashMap::from([
            (
                Matcher::Full(String::from("apply_seconds")),
                vec![0.001, 0.01],
            ),
            (
                Matcher::Full(String::from("apply_duration_seconds")),
                DURATION_BOUNDS.to_vec(),
            ),
        ]);
        Arc::new(WorkerSeries::new(DistributionBuilder::new(
            parse_quantiles(&[0.5, 1.0]),
            None,
            None,
            None,
            Some(overrides),
            None,
        )))
    }

    fn scrape(series: &Arc<WorkerSeries>, f: impl FnOnce()) -> (String, String) {
        let recorder =
            WorkerSeriesRecorder::new(PrometheusBuilder::new().build_recorder(), series.clone());
        let handle: PrometheusHandle = recorder.inner.handle();
        metrics::with_local_recorder(&recorder, f);
        let mut workers = String::new();
        series.render_into(&mut workers);
        (handle.render(), workers)
    }

    fn line<'a>(rendered: &'a str, prefix: &str) -> Option<&'a str> {
        rendered.lines().find(|line| line.starts_with(prefix))
    }

    #[test]
    fn worker_series_go_to_the_store_and_the_rest_to_the_exporter() {
        let series = store();
        let (exporter, workers) = scrape(&series, || {
            describe_counter!("requests_total", "Requests by worker");
            counter!("requests_total", "worker" => WORKER_A, "model" => "m").increment(2);
            gauge!("pool_size", "model" => "m").set(3.0);
        });

        assert!(exporter.contains("pool_size{model=\"m\"} 3"), "{exporter}");
        assert!(!exporter.contains("requests_total"), "{exporter}");
        assert!(!workers.contains("pool_size"), "{workers}");
        assert!(
            workers.contains(
                "# HELP requests_total Requests by worker\n# TYPE requests_total counter\n"
            ),
            "{workers}"
        );
        assert_eq!(
            line(&workers, "requests_total{"),
            Some(format!("requests_total{{worker=\"{WORKER_A}\",model=\"m\"}} 2").as_str()),
            "{workers}"
        );
    }

    #[test]
    fn retiring_a_worker_drops_its_series_and_the_writes_that_follow() {
        let series = store();
        let (_, workers) = scrape(&series, || {
            for worker in [WORKER_A, WORKER_B] {
                gauge!("health", "worker" => worker).set(1.0);
                counter!("transitions_total", "worker" => worker, "to" => "open").increment(1);
                histogram!("apply_seconds", "worker" => worker).record(0.005);
                histogram!("lag_seconds", "worker" => worker).record(0.5);
            }
        });
        assert!(
            workers.contains(WORKER_A) && workers.contains(WORKER_B),
            "{workers}"
        );

        // A dead witness: the test's late writes race the removal, before any upkeep.
        series.retire(WORKER_A, Weak::<BasicWorker>::new());
        let (_, workers) = scrape(&series, || {
            gauge!("health", "worker" => WORKER_A).set(0.0);
            counter!("transitions_total", "worker" => WORKER_A, "to" => "open").increment(1);
            histogram!("apply_seconds", "worker" => WORKER_A).record(0.005);
        });
        assert!(!workers.contains(WORKER_A), "{workers}");
        assert_eq!(
            line(&workers, "health{"),
            Some(format!("health{{worker=\"{WORKER_B}\"}} 1").as_str()),
            "{workers}"
        );
        assert!(
            workers.contains(&format!("apply_seconds_count{{worker=\"{WORKER_B}\"}} 1")),
            "{workers}"
        );

        series.activate(WORKER_A);
        let (_, workers) = scrape(&series, || {
            counter!("transitions_total", "worker" => WORKER_A, "to" => "open").increment(1);
        });
        assert_eq!(
            line(
                &workers,
                &format!("transitions_total{{worker=\"{WORKER_A}\"")
            ),
            Some(format!("transitions_total{{worker=\"{WORKER_A}\",to=\"open\"}} 1").as_str()),
            "{workers}"
        );
    }

    #[test]
    fn remove_gauge_drops_only_the_named_gauge_for_that_worker() {
        let series = store();
        let (_, workers) = scrape(&series, || {
            for worker in [WORKER_A, WORKER_B] {
                gauge!("smg_pd_admission_window", "worker" => worker).set(64.0);
                gauge!("health", "worker" => worker).set(1.0);
            }
        });
        assert!(
            workers.contains(&format!(
                "smg_pd_admission_window{{worker=\"{WORKER_A}\"}} 64"
            )),
            "{workers}"
        );

        series.remove_gauge("smg_pd_admission_window", WORKER_A);
        let (_, workers) = scrape(&series, || {});
        assert!(
            !workers.contains(&format!("smg_pd_admission_window{{worker=\"{WORKER_A}\"}}")),
            "{workers}"
        );
        assert!(
            workers.contains(&format!("health{{worker=\"{WORKER_A}\"}} 1")),
            "{workers}"
        );
        assert!(
            workers.contains(&format!(
                "smg_pd_admission_window{{worker=\"{WORKER_B}\"}} 64"
            )),
            "{workers}"
        );
        assert!(
            workers.contains(&format!("health{{worker=\"{WORKER_B}\"}} 1")),
            "{workers}"
        );
    }

    #[test]
    fn histograms_and_summaries_render_like_the_exporter() {
        let series = store();
        let (_, workers) = scrape(&series, || {
            histogram!("apply_seconds", "worker" => WORKER_A).record(0.005);
            histogram!("apply_seconds", "worker" => WORKER_A).record(0.5);
            histogram!("lag_seconds", "worker" => WORKER_A).record(2.0);
        });

        let expected_histogram = format!(
            "# TYPE apply_seconds histogram\n\
             apply_seconds_bucket{{worker=\"{WORKER_A}\",le=\"0.001\"}} 0\n\
             apply_seconds_bucket{{worker=\"{WORKER_A}\",le=\"0.01\"}} 1\n\
             apply_seconds_bucket{{worker=\"{WORKER_A}\",le=\"+Inf\"}} 2\n\
             apply_seconds_sum{{worker=\"{WORKER_A}\"}} 0.505\n\
             apply_seconds_count{{worker=\"{WORKER_A}\"}} 2\n"
        );
        assert!(workers.contains(&expected_histogram), "{workers}");
        assert!(
            workers.contains("# TYPE lag_seconds summary\n"),
            "{workers}"
        );
        let median = line(
            &workers,
            &format!("lag_seconds{{worker=\"{WORKER_A}\",quantile=\"0.5\"}} "),
        )
        .and_then(|l| l.rsplit(' ').next())
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or_else(|| panic!("median missing: {workers}"));
        assert!((median - 2.0).abs() < 0.01, "{workers}");
        for expected in [
            format!("lag_seconds{{worker=\"{WORKER_A}\",quantile=\"1\"}} 2\n"),
            format!("lag_seconds_sum{{worker=\"{WORKER_A}\"}} 2\n"),
            format!("lag_seconds_count{{worker=\"{WORKER_A}\"}} 1\n"),
        ] {
            assert!(workers.contains(&expected), "{expected} missing: {workers}");
        }
    }

    #[test]
    fn label_values_are_escaped() {
        let series = store();
        let (_, workers) = scrape(&series, || {
            gauge!("health", "worker" => "http://w\"1\\", "note" => "a\nb").set(1.0);
        });
        assert_eq!(
            line(&workers, "health{"),
            Some("health{worker=\"http://w\\\"1\\\\\",note=\"a\\nb\"} 1"),
            "{workers}"
        );
    }

    #[test]
    fn the_label_text_of_a_scrape_is_allocated_once() {
        let keys: Vec<Key> = (0..500)
            .map(|i| {
                let worker = Label::new(WORKER_LABEL, format!("http://10.0.0.{i}:8000"));
                Key::from_parts("requests_total", vec![worker, Label::new("model", "m")])
            })
            .collect();
        let bytes = keys.iter().map(label_bytes).sum();
        let mut families = Families::sized(bytes);
        let allocated = families.label_text.capacity();
        for key in &keys {
            families.add(key, 1_u64);
        }
        assert_eq!(families.label_text.capacity(), allocated, "no growth");
        let spare = bytes - families.label_text.len();
        assert_eq!(spare, keys.len(), "the comma no first label has");
    }

    #[test]
    fn a_scrape_reads_as_the_exporters_cleaners_write_and_order_it() {
        assert!(matches!(
            cleaned("requests_total", metric_name_char, sanitize_metric_name),
            Cow::Borrowed(_)
        ));
        assert!(matches!(
            cleaned(WORKER_LABEL, label_key_char, sanitize_label_key),
            Cow::Borrowed(_)
        ));
        assert!(matches!(
            cleaned(WORKER_A, label_value_char, sanitize_label_value),
            Cow::Borrowed(WORKER_A)
        ));

        let texts: Vec<String> = (0..=0x7f_u8)
            .map(char::from)
            .chain(['é'])
            .flat_map(|c| [format!("{c}"), format!("a{c}"), format!("\\{c}")])
            .collect();
        let series = store();
        let (_, workers) = scrape(&series, || {
            gauge!("labels", "worker" => "a").set(1.0);
            for text in &texts {
                counter!(text.clone(), "worker" => "w").increment(1);
                let labels = vec![
                    Label::new("worker", text.clone()),
                    Label::new(text.clone(), "v"),
                ];
                gauge!("labels", labels).set(1.0);
            }
        });

        let mut families: BTreeMap<String, usize> = BTreeMap::new();
        for text in &texts {
            *families.entry(sanitize_metric_name(text)).or_default() += 1;
        }
        let mut expected = String::new();
        for (name, samples) in families {
            expected.push_str(&format!("# TYPE {name} counter\n"));
            expected.push_str(&format!("{name}{{worker=\"w\"}} 1\n").repeat(samples));
            expected.push('\n');
        }
        let mut pairs: Vec<Vec<String>> = texts
            .iter()
            .map(|text| {
                vec![
                    format!("worker=\"{}\"", sanitize_label_value(text)),
                    format!("{}=\"v\"", sanitize_label_key(text)),
                ]
            })
            .collect();
        pairs.push(vec![String::from("worker=\"a\"")]);
        pairs.sort();
        expected.push_str("# TYPE labels gauge\n");
        for pairs in pairs {
            expected.push_str(&format!("labels{{{}}} 1\n", pairs.join(",")));
        }
        expected.push('\n');
        assert_eq!(workers, expected);
    }

    fn family<'t>(rendered: &'t str, name: &str) -> Vec<&'t str> {
        rendered
            .lines()
            .filter(|line| {
                let line = line
                    .strip_prefix("# HELP ")
                    .or_else(|| line.strip_prefix("# TYPE "))
                    .unwrap_or(line);
                line.strip_prefix(name)
                    .is_some_and(|rest| rest.starts_with(['_', '{', ' ']))
            })
            .collect()
    }

    fn exporter_alone(name: &'static str, samples: &[f64]) -> String {
        let recorder = PrometheusBuilder::new()
            .set_buckets_for_metric(Matcher::Full(String::from("apply_seconds")), &[0.001, 0.01])
            .and_then(|builder| {
                builder.set_buckets_for_metric(
                    Matcher::Full(String::from("apply_duration_seconds")),
                    &DURATION_BOUNDS,
                )
            })
            .unwrap_or_else(|error| panic!("the buckets: {error}"))
            .build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            metrics::describe_histogram!(name, "Time of an apply");
            let series = histogram!(name, "model" => "m");
            for sample in samples {
                series.record(*sample);
            }
        });
        handle.render()
    }

    #[test]
    fn a_bucketed_family_reads_in_the_store_as_the_exporter_writes_it() {
        let lists: [&[f64]; 5] = [
            &[0.0005, 0.001, 0.005, 0.01, 0.5, 2.0],
            &[0.25, f64::NAN, 0.001],
            &[f64::INFINITY, 0.01],
            &[f64::NEG_INFINITY, -1.0],
            &[],
        ];
        for samples in lists {
            let series = store();
            assert!(series.keep_histograms());
            let (exporter, stored) = scrape(&series, || {
                metrics::describe_histogram!("apply_seconds", "Time of an apply");
                let series = histogram!("apply_seconds", "model" => "m");
                for sample in samples {
                    series.record(*sample);
                }
            });
            assert!(!exporter.contains("apply_seconds"), "{exporter}");
            let alone = exporter_alone("apply_seconds", samples);
            assert_eq!(
                family(&stored, "apply_seconds"),
                family(&alone, "apply_seconds"),
                "{samples:?}"
            );
            assert_eq!(
                family(&stored, "apply_seconds").len(),
                7,
                "{samples:?}: {stored}"
            );
        }
    }

    #[test]
    fn two_names_that_clean_to_one_family_read_as_one_series() {
        // Sums of powers of two: exact in whatever order they are added.
        let (under, between, over) = (0.000_244_140_625, 0.007_812_5, 0.5);
        let series = store();
        assert!(series.keep_histograms());
        let (exporter, stored) = scrape(&series, || {
            metrics::describe_histogram!("apply_seconds", "Time of an apply");
            histogram!("apply.seconds", "model" => "m").record(under);
            let cleaned = histogram!("apply_seconds", "model" => "m");
            cleaned.record(between);
            cleaned.record(over);
        });
        assert!(!exporter.contains("apply_seconds"), "{exporter}");
        assert_eq!(
            family(&stored, "apply_seconds"),
            family(
                &exporter_alone("apply_seconds", &[under, between, over]),
                "apply_seconds"
            ),
            "{stored}"
        );
        assert_eq!(
            line(&stored, "apply_seconds_count"),
            Some("apply_seconds_count{model=\"m\"} 3")
        );
    }

    #[test]
    fn two_names_under_one_worker_label_read_as_one_series() {
        let series = store();
        let (_, stored) = scrape(&series, || {
            histogram!("apply.seconds", "worker" => WORKER_A).record(0.007_812_5);
            let cleaned = histogram!("apply_seconds", "worker" => WORKER_A);
            cleaned.record(0.007_812_5);
            cleaned.record(0.5);
        });
        let expected = format!(
            "# TYPE apply_seconds histogram\n\
             apply_seconds_bucket{{worker=\"{WORKER_A}\",le=\"0.001\"}} 0\n\
             apply_seconds_bucket{{worker=\"{WORKER_A}\",le=\"0.01\"}} 2\n\
             apply_seconds_bucket{{worker=\"{WORKER_A}\",le=\"+Inf\"}} 3\n\
             apply_seconds_sum{{worker=\"{WORKER_A}\"}} 0.515625\n\
             apply_seconds_count{{worker=\"{WORKER_A}\"}} 3"
        );
        assert_eq!(
            family(&stored, "apply_seconds"),
            expected.lines().collect::<Vec<_>>(),
            "{stored}"
        );
    }

    #[test]
    fn a_family_with_no_worker_label_stays_with_the_exporter_until_the_host_asks() {
        let series = store();
        let (exporter, stored) = scrape(&series, || {
            let series = histogram!("apply_seconds", "model" => "m");
            for sample in [0.0005, 0.005, 0.5] {
                series.record(sample);
            }
        });
        assert!(!stored.contains("apply_seconds"), "{stored}");
        let count = "apply_seconds_count{model=\"m\"} 3";
        assert!(exporter.lines().any(|line| line == count), "{exporter}");
    }

    #[test]
    fn asking_after_a_series_reached_the_exporter_moves_no_family() {
        let series = store();
        let (exporter, stored) = scrape(&series, || {
            histogram!("apply_seconds", "model" => "m").record(0.005);
            assert!(!series.keep_histograms());
            histogram!("apply_seconds", "model" => "n").record(0.005);
        });
        assert!(!stored.contains("apply_seconds"), "{stored}");
        for count in [
            "apply_seconds_count{model=\"m\"} 1",
            "apply_seconds_count{model=\"n\"} 1",
        ] {
            assert!(exporter.lines().any(|line| line == count), "{exporter}");
        }
    }

    #[test]
    fn a_summary_that_registered_first_leaves_every_family_with_the_exporter() {
        let series = store();
        let (exporter, stored) = scrape(&series, || {
            histogram!("lag_seconds").record(0.005);
            assert!(!series.keep_histograms());
            histogram!("apply_seconds", "model" => "m").record(0.005);
        });
        assert!(!stored.contains("apply_seconds"), "{stored}");
        let count = "apply_seconds_count{model=\"m\"} 1";
        assert!(exporter.lines().any(|line| line == count), "{exporter}");
    }

    #[test]
    fn a_summary_with_no_worker_label_stays_with_the_exporter_when_the_host_asked() {
        let series = store();
        assert!(series.keep_histograms());
        let (exporter, stored) = scrape(&series, || {
            histogram!("lag_seconds").record(0.005);
        });
        assert!(!stored.contains("lag_seconds"), "{stored}");
        let count = "lag_seconds_count 1";
        assert!(exporter.lines().any(|line| line == count), "{exporter}");
    }

    #[test]
    fn the_samples_of_many_threads_add_up_in_a_scrape() {
        let samples = [0.000_976_562_5, 0.007_812_5, 0.5];
        // More threads than a series has stripes, so some share one.
        let threads = 3 * STRIPES;
        let series = store();
        assert!(series.keep_histograms());
        let (_, stored) = scrape(&series, || {
            metrics::describe_histogram!("apply_seconds", "Time of an apply");
            let histogram = histogram!("apply_seconds", "model" => "m");
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        for sample in samples {
                            histogram.record(sample);
                        }
                    });
                }
            });
        });
        let alone = exporter_alone("apply_seconds", &samples.repeat(threads));
        assert_eq!(
            family(&stored, "apply_seconds"),
            family(&alone, "apply_seconds"),
            "{stored}"
        );
        let count = format!("apply_seconds_count{{model=\"m\"}} {}", 3 * threads);
        assert!(stored.lines().any(|line| line == count), "{stored}");
    }

    /// Halving or scanning, each sample counts in the cell a scan of the bounds in order gives.
    #[test]
    fn each_sample_counts_at_the_first_bound_it_is_no_greater_than() {
        let mut shuffled = DURATION_BOUNDS;
        shuffled.swap(10, 20);
        for bounds in [
            &DURATION_BOUNDS[..],
            &shuffled,
            &DURATION_BOUNDS[..10],
            &[0.001, 0.01],
        ] {
            let samples = bounds
                .iter()
                .flat_map(|bound| [bound.next_down(), *bound, bound.next_up()])
                .chain([f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.0, 1e9]);
            for sample in samples {
                let cells = BucketCells::new(bounds.iter().copied(), 1);
                cells.record(sample);
                let first = bounds.iter().position(|bound| sample <= *bound);
                let cell = first.unwrap_or(bounds.len());
                assert_eq!(cells.count(cell), 1, "{sample} in {bounds:?}");
            }
        }
    }

    /// A stripe's sum starts a 64-byte line; its last cell stands before the next stripe. Run it
    /// with `cargo test -p smg-worker --features runtime --lib every_stripe_of_the_cells`.
    #[test]
    fn every_stripe_of_the_cells_starts_a_64_byte_line_and_holds_every_cell() {
        for bounds in 0..20 {
            let cells = BucketCells::new(std::iter::repeat_n(1.0, bounds), STRIPES);
            for stripe in 0..STRIPES {
                let sum = cells
                    .word(stripe, 0)
                    .map(|sum| std::ptr::from_ref(sum).addr() % 64);
                assert_eq!(sum, Some(0), "{bounds} bounds, stripe {stripe}");
                let over = cells.word(stripe, 1 + bounds).map(std::ptr::from_ref);
                let next = cells.word(stripe + 1, 0).map(std::ptr::from_ref);
                assert!(over.is_some(), "{bounds} bounds, stripe {stripe}");
                assert!(
                    next.is_none() || over < next,
                    "{bounds} bounds, stripe {stripe}"
                );
            }
        }
    }

    /// The cells read as the exporter writes at the default duration bounds. Under callgrind in the
    /// release profile, each road's outermost `HistogramFn::record`, inclusive, over its 256 calls
    /// is one record.
    #[test]
    fn one_thread_at_the_default_duration_bounds_reads_as_the_exporter_writes() {
        // One sample between bounds, two on a bound, one over every bound; every partial sum is exact.
        let samples = [0.015_625, 1.0, 60.0, 8_192.0].repeat(64);
        let series = store();
        assert!(series.keep_histograms());
        let (_, stored) = scrape(&series, || {
            metrics::describe_histogram!("apply_duration_seconds", "Time of an apply");
            let histogram = histogram!("apply_duration_seconds", "model" => "m");
            for sample in &samples {
                histogram.record(*sample);
            }
        });
        let alone = exporter_alone("apply_duration_seconds", &samples);
        assert_eq!(
            family(&stored, "apply_duration_seconds"),
            family(&alone, "apply_duration_seconds"),
            "{stored}"
        );
    }
}
