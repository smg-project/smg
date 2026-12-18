//! Spans of time counted by size: what gives a bench's run its middle and
//! its 99th percentile without keeping every span. A span under 32
//! nanoseconds is counted at its own size. Above that, each power of two is
//! cut into sixteen sizes, so a size read back stands within a thirty-second
//! of every span counted at it. The sizes are allocated once, where the
//! count is made, and counting a span takes no lock: each caller of a run
//! keeps its own count, and they are added up behind the run.

/// The bits of a span under its top bit that name its size.
const CUT: u32 = 4;

/// The sizes: sixteen for the spans under 16, then sixteen for each power
/// of two up to the largest span a `u64` holds.
const SIZES: usize = ((u64::BITS - CUT + 1) as usize) << CUT;

/// Spans counted by size.
pub struct Spans {
    /// How many spans were counted at each size.
    counted: Box<[u64; SIZES]>,
    /// How many spans were counted.
    spans: u64,
}

impl Spans {
    /// A count of no span.
    pub fn new() -> Self {
        Self {
            counted: Box::new([0; SIZES]),
            spans: 0,
        }
    }

    /// The size a span of `nanos` is counted at.
    const fn size(nanos: u64) -> usize {
        if nanos < 1 << CUT {
            return nanos as usize;
        }
        // The top bit names the power of two, and the four bits under it
        // the size inside that power.
        let under = u64::BITS - 1 - nanos.leading_zeros() - CUT;
        let inside = (nanos >> under) as usize & ((1 << CUT) - 1);
        ((under as usize + 1) << CUT) | inside
    }

    /// The middle of the spans counted at `size`.
    const fn middle(size: usize) -> u64 {
        let (power, inside) = (size >> CUT, (size & ((1 << CUT) - 1)) as u64);
        if power == 0 {
            return inside;
        }
        let under = power as u32 - 1;
        let lowest = ((1 << CUT) + inside) << under;
        lowest + ((1_u64 << under) >> 1)
    }

    /// Counts one span of `nanos`.
    #[inline]
    pub fn count(&mut self, nanos: u64) {
        if let Some(counted) = self.counted.get_mut(Self::size(nanos)) {
            *counted += 1;
            self.spans += 1;
        }
    }

    /// Adds the spans `other` counted.
    pub fn add(&mut self, other: &Self) {
        for (counted, more) in self.counted.iter_mut().zip(other.counted.iter()) {
            *counted += more;
        }
        self.spans += other.spans;
    }

    /// How many spans were counted.
    pub const fn spans(&self) -> u64 {
        self.spans
    }

    /// The span that `share` of the counted spans do not pass: 0.5 for the
    /// middle, 0.99 for the 99th percentile. It is the middle of that
    /// span's size, and 0 where no span was counted.
    pub fn at(&self, share: f64) -> u64 {
        let rank = ((self.spans as f64 * share).ceil() as u64).clamp(1, self.spans.max(1));
        let mut passed = 0;
        for (size, counted) in self.counted.iter().enumerate() {
            passed += counted;
            if passed >= rank {
                return Self::middle(size);
            }
        }
        0
    }
}

impl Default for Spans {
    fn default() -> Self {
        Self::new()
    }
}
