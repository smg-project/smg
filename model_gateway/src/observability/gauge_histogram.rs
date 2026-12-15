//! Emit non-cumulative counts for Grafana heatmaps. Prometheus histogram `le` buckets are
//! cumulative. Labels describe `(gt, le]` except that the first bucket also counts zero.

use metrics::{gauge, Label};

/// `N` inclusive upper bounds define `N + 1` buckets, ending in `+Inf`.
#[derive(Debug)]
pub struct BucketBounds<const N: usize> {
    bounds: [u64; N],
}

impl<const N: usize> BucketBounds<N> {
    /// # Panics
    ///
    /// Panics at compile time (in const context) or runtime if bounds are not
    /// strictly ascending.
    #[must_use]
    pub const fn new(bounds: [u64; N]) -> Self {
        let mut i = 1;
        while i < N {
            assert!(
                bounds[i] > bounds[i - 1],
                "bucket bounds must be strictly ascending"
            );
            i += 1;
        }
        Self { bounds }
    }

    #[inline]
    #[must_use]
    #[expect(
        clippy::unused_self,
        reason = "method uses const generic N, takes &self for API consistency"
    )]
    pub const fn bucket_count(&self) -> usize {
        N + 1
    }

    #[inline]
    #[must_use]
    #[expect(
        clippy::unused_self,
        reason = "method uses const generic N, takes &self for API consistency"
    )]
    pub const fn bound_count(&self) -> usize {
        N
    }

    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> &[u64; N] {
        &self.bounds
    }

    /// Find the bucket index for a value. O(log N).
    #[inline]
    #[must_use]
    pub fn bucket_index(&self, value: u64) -> usize {
        self.bounds.partition_point(|&bound| bound < value)
    }

    /// Get the upper bound for a bucket index, or None for the +Inf bucket.
    #[inline]
    #[must_use]
    pub const fn upper_bound(&self, idx: usize) -> Option<u64> {
        if idx < N {
            Some(self.bounds[idx])
        } else {
            None
        }
    }

    /// Get the lower bound for a bucket index (0 for the first bucket).
    #[inline]
    #[must_use]
    pub const fn lower_bound(&self, idx: usize) -> u64 {
        if idx == 0 {
            0
        } else {
            self.bounds[idx - 1]
        }
    }

    /// Compute bucket counts into a pre-allocated buffer. **Zero allocation.**
    ///
    /// # Panics
    ///
    /// Panics if `counts.len() < bucket_count()`.
    #[inline]
    pub fn compute_counts_into(&self, counts: &mut [usize], observations: &[u64]) {
        debug_assert!(
            counts.len() >= self.bucket_count(),
            "counts buffer too small"
        );
        counts[..self.bucket_count()].fill(0);
        for &value in observations {
            let idx = self.bucket_index(value);
            counts[idx] += 1;
        }
    }

    /// Prefer [`Self::compute_counts_into`] on hot paths to avoid allocation.
    #[must_use]
    pub fn compute_counts(&self, observations: &[u64]) -> Vec<usize> {
        let mut counts = vec![0usize; self.bucket_count()];
        self.compute_counts_into(&mut counts, observations);
        counts
    }
}

/// Pre-registered gauge handles for a histogram with specific labels.
#[derive(Clone)]
pub struct GaugeHistogramHandle {
    gauges: Vec<metrics::Gauge>,
}

impl GaugeHistogramHandle {
    /// Supply one count per bucket. Each update uses one atomic `set` per bucket without
    /// key lookups or allocation.
    #[inline]
    pub fn set_counts(&self, counts: &[usize]) {
        debug_assert_eq!(
            counts.len(),
            self.gauges.len(),
            "counts length must match bucket count"
        );
        for (gauge, &count) in self.gauges.iter().zip(counts.iter()) {
            gauge.set(count as f64);
        }
    }

    #[inline]
    pub fn bucket_count(&self) -> usize {
        self.gauges.len()
    }
}

/// Define a static factory and call [`Self::register`] for each label combination.
#[derive(Debug)]
pub struct GaugeHistogramVec<const N: usize> {
    name: &'static str,
    bounds: &'static BucketBounds<N>,
}

impl<const N: usize> GaugeHistogramVec<N> {
    /// Stores the name and bounds without allocating or registering gauges.
    #[must_use]
    pub const fn new(name: &'static str, bounds: &'static BucketBounds<N>) -> Self {
        Self { name, bounds }
    }

    #[inline]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    #[inline]
    pub const fn bounds(&self) -> &BucketBounds<N> {
        self.bounds
    }

    /// Register once per label combination at startup or first use. Cloning the handle
    /// shares the registered gauges through `Arc` clones.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let handle = HISTOGRAM.register(&[("router", "round_robin"), ("model", "llama")]);
    /// ```
    pub fn register(&self, labels: &[(&'static str, &str)]) -> GaugeHistogramHandle {
        let bucket_count = self.bounds.bucket_count();
        let mut gauges = Vec::with_capacity(bucket_count);

        for i in 0..bucket_count {
            let gt_str = self.bounds.lower_bound(i).to_string();
            let le_str = self
                .bounds
                .upper_bound(i)
                .map_or_else(|| "+Inf".to_string(), |bound| bound.to_string());

            let mut all_labels: Vec<Label> = Vec::with_capacity(labels.len() + 2);
            for &(k, v) in labels {
                all_labels.push(Label::new(k, v.to_string()));
            }
            all_labels.push(Label::new("gt", gt_str));
            all_labels.push(Label::new("le", le_str));

            let g = gauge!(self.name, all_labels);
            gauges.push(g);
        }

        GaugeHistogramHandle { gauges }
    }

    /// Register with no additional labels (just gt/le).
    pub fn register_no_labels(&self) -> GaugeHistogramHandle {
        self.register(&[])
    }
}

pub static REQUEST_COUNT_BOUNDS: BucketBounds<10> =
    BucketBounds::new([1, 2, 3, 5, 7, 10, 20, 50, 100, 200]);

#[cfg(test)]
#[path = "../../tests/unit/observability/gauge_histogram/tests.rs"]
mod tests;
