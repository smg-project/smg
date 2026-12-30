//! Spans of time counted by size, giving a run its middle and 99th percentile without keeping every
//! span.

const CUT: u32 = 4;

const SIZES: usize = ((u64::BITS - CUT + 1) as usize) << CUT;

pub struct Spans {
    counted: Box<[u64; SIZES]>,
    spans: u64,
}

impl Spans {
    pub fn new() -> Self {
        Self {
            counted: Box::new([0; SIZES]),
            spans: 0,
        }
    }

    const fn size(nanos: u64) -> usize {
        if nanos < 1 << CUT {
            return nanos as usize;
        }
        let under = u64::BITS - 1 - nanos.leading_zeros() - CUT;
        let inside = (nanos >> under) as usize & ((1 << CUT) - 1);
        ((under as usize + 1) << CUT) | inside
    }

    const fn middle(size: usize) -> u64 {
        let (power, inside) = (size >> CUT, (size & ((1 << CUT) - 1)) as u64);
        if power == 0 {
            return inside;
        }
        let under = power as u32 - 1;
        let lowest = ((1 << CUT) + inside) << under;
        lowest + ((1_u64 << under) >> 1)
    }

    #[inline]
    pub fn count(&mut self, nanos: u64) {
        if let Some(counted) = self.counted.get_mut(Self::size(nanos)) {
            *counted += 1;
            self.spans += 1;
        }
    }

    pub fn add(&mut self, other: &Self) {
        for (counted, more) in self.counted.iter_mut().zip(other.counted.iter()) {
            *counted += more;
        }
        self.spans += other.spans;
    }

    pub const fn spans(&self) -> u64 {
        self.spans
    }

    /// 0 where no span was counted.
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
