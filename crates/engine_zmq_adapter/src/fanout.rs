//! `n > 1` fan-out shared by the dialects: the wire has no per-sample
//! demux, so each sample is its own engine request.

/// Shared n>1 fan-out scaffolding: the `n` subs of a request, each cloned
/// from it as it is taken and handed to `per_sub` for the engine-specific
/// rid suffix and sampling tweaks. An `n <= 1` request passes through
/// untouched. The last sub reuses `req` itself, so a multimodal payload is
/// copied `n - 1` times, not `n`, and a dispatch that sends each sub before
/// it takes the next holds the request and one sub, not `n` copies at once.
pub(crate) fn fan_out_n<R: Clone>(
    req: R,
    n: u32,
    per_sub: impl FnMut(&mut R, u32),
) -> impl ExactSizeIterator<Item = R> {
    FanOut {
        req: Some(req),
        next: 0,
        n,
        per_sub,
    }
}

/// The subs [`fan_out_n`] hands out, each built as it is taken.
struct FanOut<R, F> {
    /// What each sub is cloned from, until the last sub takes it.
    req: Option<R>,
    /// The index of the next sub.
    next: u32,
    n: u32,
    per_sub: F,
}

impl<R: Clone, F: FnMut(&mut R, u32)> Iterator for FanOut<R, F> {
    type Item = R;

    fn next(&mut self) -> Option<R> {
        if self.n <= 1 {
            return self.req.take();
        }
        let index = self.next;
        let mut sub = if index < self.n - 1 {
            self.req.clone()?
        } else {
            self.req.take()?
        };
        self.next = index + 1;
        (self.per_sub)(&mut sub, index);
        Some(sub)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = match self.req {
            Some(_) => (self.n.max(1) - self.next) as usize,
            None => 0,
        };
        (left, Some(left))
    }
}

impl<R: Clone, F: FnMut(&mut R, u32)> ExactSizeIterator for FanOut<R, F> {}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, rc::Rc};

    use super::fan_out_n;

    /// A request that counts its copies alive and the clones made of it.
    struct Probe {
        live: Rc<Cell<usize>>,
        clones: Rc<Cell<usize>>,
        index: Option<u32>,
    }

    impl Probe {
        fn new(live: &Rc<Cell<usize>>, clones: &Rc<Cell<usize>>) -> Self {
            live.set(live.get() + 1);
            Self {
                live: Rc::clone(live),
                clones: Rc::clone(clones),
                index: None,
            }
        }
    }

    impl Clone for Probe {
        fn clone(&self) -> Self {
            self.clones.set(self.clones.get() + 1);
            let mut copy = Self::new(&self.live, &self.clones);
            copy.index = self.index;
            copy
        }
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            self.live.set(self.live.get() - 1);
        }
    }

    /// A dispatch that sends each sub before it takes the next holds the
    /// request and the sub in hand, not one copy a sample: each sub is built
    /// as it is taken, in order, through `per_sub` once, with one clone
    /// fewer than the samples; `n <= 1` passes the request through untouched.
    #[test]
    fn a_fan_out_builds_each_sub_as_the_dispatch_takes_it() {
        let live = Rc::new(Cell::new(0));
        let clones = Rc::new(Cell::new(0));
        let mut peak = 0;
        let mut indexes = Vec::new();
        for sub in fan_out_n(Probe::new(&live, &clones), 128, |sub, i| {
            sub.index = Some(i);
        }) {
            peak = peak.max(live.get());
            indexes.push(sub.index);
        }
        assert_eq!(peak, 2, "copies alive at once while the subs are taken");
        assert_eq!(indexes, (0..128).map(Some).collect::<Vec<_>>());
        assert_eq!(clones.get(), 127);
        assert_eq!(live.get(), 0);

        for n in [0, 1] {
            let mut subs = Vec::new();
            subs.extend(fan_out_n(Probe::new(&live, &clones), n, |sub, i| {
                sub.index = Some(i);
            }));
            assert_eq!(subs.len(), 1);
            assert_eq!(subs[0].index, None, "n = {n} passes through untouched");
        }
        assert_eq!(clones.get(), 127);
    }
}
