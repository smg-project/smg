use super::*;

#[derive(Default)]
pub(super) struct RunMeta {
    pub(super) dead: bool,
}

/// Lookup-hot fields of a run's window.
#[derive(Clone, Copy)]
pub(super) struct ReadWindow {
    pub(super) block: u32,
    pub(super) base: u32,
    pub(super) len: u32,
    pub(super) children: u32,
    pub(super) partials: u32,
}

#[derive(Clone, Copy)]
pub(super) struct Window {
    pub(super) block: u32,
    pub(super) base: u32,
    pub(super) engine: u32,
    pub(super) len: u32,
    pub(super) children: u32,
    pub(super) partials: u32,
    /// A block at `offset >= at` before a split lives in that split's suffix at `offset - at`; a
    /// `GONE` suffix means nobody holds it. Split points decrease along the records: a run with
    /// records never grows.
    pub(super) forwards: u32,
}

/// Reader-hot run header, kept separate from writer locks and fields.
pub(super) struct Run {
    /// Generation in the high half, seqlock in the low half: odd while an update is in flight.
    pub(super) version: AtomicU64,
    pub(super) start: AtomicU32,
    pub(super) block: AtomicU32,
    pub(super) base: AtomicU32,
    pub(super) len: AtomicU32,
    pub(super) children: AtomicU32,
    /// A worker is either in the coverage bitset (whole run) or here, never both.
    pub(super) partials: AtomicU32,
}

/// Writer-side run state, stored in a separate array of [`RunArrays`] from [`Run`].
pub(super) struct RunWriter {
    /// Run id of the parent (the root's parent is itself).
    pub(super) parent: AtomicU32,
    pub(super) engine: AtomicU32,
    pub(super) forwards: AtomicU32,
    /// A writer that replaces the child table or hands it to a suffix waits for this to drain
    /// inside its version step.
    pub(super) inflight: AtomicU16,
    pub(super) meta: Mutex<RunMeta>,
}

const _: () = assert!(MAX_WORDS * 64 <= u16::MAX as usize);
const _: () = assert!(size_of::<Run>() == 32);
const _: () = assert!(size_of::<RunWriter>() == 16);

#[repr(C, align(64))]
pub(super) struct RootRun {
    pub(super) run: Run,
    /// Holds the single child of a root that has no child table yet; cleared on promotion and
    /// stays zero until the root empties.
    pub(super) single_key: AtomicU64,
    pub(super) single_val: AtomicU64,
}

impl RootRun {
    #[inline]
    pub(super) fn find_single(&self, key: u64) -> Option<(u32, u32)> {
        (self.single_key.load(Ordering::Relaxed) == key).then(|| {
            let entry = self.single_val.load(Ordering::Relaxed);
            (entry as u32, (entry >> 32) as u32)
        })
    }
}

#[repr(C, align(64))]
pub(super) struct RootWriter(pub(super) RunWriter);

/// Dedicated root shard with reader and writer lines separated in one 128-byte padded slot.
#[repr(C)]
pub(super) struct RootSlot {
    pub(super) run: RootRun,
    pub(super) writer: RootWriter,
}

const _: () = assert!(size_of::<RootRun>() == 64);
const _: () = assert!(size_of::<RootSlot>() == 128);
const _: () = assert!(size_of::<CachePadded<RootSlot>>() == 128);

impl RootSlot {
    pub(super) fn new(parent: u32) -> Self {
        let writer = RunWriter::blank();
        writer.parent.store(parent, Ordering::Relaxed);
        Self {
            run: RootRun {
                run: Run::blank(),
                single_key: AtomicU64::new(0),
                single_val: AtomicU64::new(0),
            },
            writer: RootWriter(writer),
        }
    }
}

impl RunWriter {
    pub(super) fn blank() -> Self {
        Self {
            parent: AtomicU32::new(ROOT),
            engine: AtomicU32::new(NONE),
            forwards: AtomicU32::new(NONE),
            inflight: AtomicU16::new(0),
            meta: Mutex::new(RunMeta::default()),
        }
    }

    /// Called inside a version step, so no new insert starts meanwhile.
    pub(super) fn wait_inflight(&self) {
        while self.inflight.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
    }
}

impl Run {
    pub(super) fn blank() -> Self {
        Self {
            version: AtomicU64::new(0),
            start: AtomicU32::new(0),
            block: AtomicU32::new(NONE),
            base: AtomicU32::new(0),
            len: AtomicU32::new(0),
            children: AtomicU32::new(NONE),
            partials: AtomicU32::new(NONE),
        }
    }

    #[inline]
    pub(super) fn start(&self) -> usize {
        self.start.load(Ordering::Relaxed) as usize
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len.load(Ordering::Acquire) as usize
    }

    #[inline]
    pub(super) fn generation(&self) -> u32 {
        (self.version.load(Ordering::Relaxed) >> 32) as u32
    }

    #[inline(always)]
    fn read_stable<T>(&self, read: impl Fn() -> T) -> (T, u64) {
        loop {
            let before = self.version.load(Ordering::Acquire);
            if before & 1 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let value = read();
            fence(Ordering::Acquire);
            if self.version.load(Ordering::Relaxed) == before {
                return (value, before);
            }
        }
    }

    /// An in-place append only grows `len`, published by release after its hashes, and needs no
    /// version; every other window change goes through `begin_update`.
    #[inline]
    pub(super) fn snapshot(&self) -> (ReadWindow, u64) {
        self.read_stable(|| ReadWindow {
            block: self.block.load(Ordering::Relaxed),
            base: self.base.load(Ordering::Relaxed),
            len: self.len.load(Ordering::Acquire),
            children: self.children.load(Ordering::Relaxed),
            partials: self.partials.load(Ordering::Relaxed),
        })
    }

    /// Snapshot only while `self` stays in `expected_gen`; rejects a reincarnated generation
    /// before spinning on an odd version so an in-flight child claim cannot deadlock a split cycle.
    #[inline]
    pub(super) fn snapshot_at_gen(&self, expected_gen: u32) -> Option<(ReadWindow, u64)> {
        loop {
            let before = self.version.load(Ordering::Acquire);
            if (before >> 32) as u32 != expected_gen {
                return None;
            }
            if before & 1 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let window = ReadWindow {
                block: self.block.load(Ordering::Relaxed),
                base: self.base.load(Ordering::Relaxed),
                len: self.len.load(Ordering::Acquire),
                children: self.children.load(Ordering::Relaxed),
                partials: self.partials.load(Ordering::Relaxed),
            };
            if self.confirm(before) {
                return Some((window, before));
            }
        }
    }

    /// Full window including writer-side `engine` and `forwards`, under this run's seqlock.
    #[inline]
    pub(super) fn snapshot_full(&self, writer: &RunWriter) -> (Window, u64) {
        self.read_stable(|| Window {
            block: self.block.load(Ordering::Relaxed),
            base: self.base.load(Ordering::Relaxed),
            engine: writer.engine.load(Ordering::Relaxed),
            len: self.len.load(Ordering::Acquire),
            children: self.children.load(Ordering::Relaxed),
            partials: self.partials.load(Ordering::Relaxed),
            forwards: writer.forwards.load(Ordering::Relaxed),
        })
    }

    #[inline]
    pub(super) fn confirm(&self, version: u64) -> bool {
        fence(Ordering::Acquire);
        self.version.load(Ordering::Relaxed) == version
    }

    pub(super) fn begin_update(&self) {
        // SeqCst against the inserters' `inflight` increment: either they see the odd version and
        // back off, or the writer sees their count and waits (see `wait_inflight`).
        let v = self.version.load(Ordering::Relaxed);
        debug_assert!(v & 1 == 0, "a version step opened inside another");
        let lo = v as u32;
        let next = v
            .wrapping_sub(u64::from(lo))
            .wrapping_add(u64::from(lo.wrapping_add(1)));
        self.version.store(next, Ordering::SeqCst);
        // A release fence ahead of every store of the step, so a reader that sees one of them fails
        // its version check; the increment alone orders nothing for that reader.
        fence(Ordering::Release);
    }

    pub(super) fn end_update(&self) {
        let v = self.version.load(Ordering::Relaxed);
        let lo = v as u32;
        let next = v
            .wrapping_sub(u64::from(lo))
            .wrapping_add(u64::from(lo.wrapping_add(1)));
        self.version.store(next, Ordering::Release);
    }

    pub(super) fn reincarnate(
        &self,
        writer: &RunWriter,
        start: usize,
        parent: u32,
        window: Window,
        init: impl FnOnce(),
    ) {
        self.version.fetch_add((1 << 32) | 1, Ordering::Acquire);
        fence(Ordering::Release);
        self.start.store(start as u32, Ordering::Relaxed);
        writer.parent.store(parent, Ordering::Relaxed);
        self.block.store(window.block, Ordering::Relaxed);
        self.base.store(window.base, Ordering::Relaxed);
        writer.engine.store(window.engine, Ordering::Relaxed);
        self.len.store(window.len, Ordering::Relaxed);
        self.children.store(window.children, Ordering::Relaxed);
        self.partials.store(window.partials, Ordering::Relaxed);
        writer.forwards.store(window.forwards, Ordering::Relaxed);
        init();
        self.end_update();
    }
}

/// Co-allocated reader and writer arrays behind one 64-byte-aligned allocation in [`RunChunk`].
#[repr(C, align(64))]
pub(super) struct RunArrays {
    pub(super) runs: [Run; RUN_CHUNK],
    pub(super) writers: [RunWriter; RUN_CHUNK],
}

const _: () = assert!(align_of::<RunArrays>() >= 64);
const _: () = assert!(size_of::<RunArrays>() == RUN_CHUNK * 48);

pub(super) struct RunChunk {
    pub(super) arrays: Box<RunArrays>,
    base: Box<[AtomicU64]>,
    side: Box<OnceLock<Box<[AtomicU64]>>>,
}

#[derive(Clone, Copy)]
pub(super) struct Coverage<'a> {
    chunk: &'a RunChunk,
    slot: usize,
    words: usize,
}

impl<'a> Coverage<'a> {
    #[inline]
    pub(super) fn words(self) -> usize {
        self.words
    }

    #[inline]
    pub(super) fn word(self, index: usize) -> u64 {
        self.cell(index)
            .map_or(0, |word| word.load(Ordering::Relaxed))
    }

    /// The words laid with the chunk, then those of its further block, which is looked up once.
    #[inline(always)]
    fn read_or(self, out: &mut [u64], mut apply: impl FnMut(&mut u64, u64)) {
        debug_assert!(out.len() <= self.words);
        let Some((first, rest)) = out.split_first_mut() else {
            return;
        };
        let base = self.chunk.base.len() >> RUN_CHUNK_BITS;
        let base_start = self.slot * base;
        apply(first, self.chunk.base[base_start].load(Ordering::Relaxed));
        if !rest.is_empty() {
            let (head, tail) = rest.split_at_mut(rest.len().min(base - 1));
            for (index, dst) in head.iter_mut().enumerate() {
                apply(
                    dst,
                    self.chunk.base[base_start + 1 + index].load(Ordering::Relaxed),
                );
            }
            if !tail.is_empty() {
                if let Some(words) = self.chunk.side.get() {
                    let side_start = self.slot * (self.words - base);
                    for (index, dst) in tail.iter_mut().enumerate() {
                        apply(dst, words[side_start + index].load(Ordering::Relaxed));
                    }
                } else {
                    for dst in tail {
                        apply(dst, 0);
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub(super) fn read_into(self, out: &mut [u64]) {
        self.read_or(out, |dst, word| *dst = word);
    }

    #[inline(always)]
    pub(super) fn or_into(self, out: &mut [u64]) {
        self.read_or(out, |dst, word| *dst |= word);
    }

    #[inline]
    fn cell(self, index: usize) -> Option<&'a AtomicU64> {
        debug_assert!(index < self.words);
        let base = self.chunk.base.len() >> RUN_CHUNK_BITS;
        if index < base {
            return Some(&self.chunk.base[self.slot * base + index]);
        }
        let rest = self.words - base;
        self.chunk
            .side
            .get()
            .map(|words| &words[self.slot * rest + (index - base)])
    }

    #[inline]
    fn cell_or_make(self, index: usize) -> &'a AtomicU64 {
        debug_assert!(index < self.words);
        let base = self.chunk.base.len() >> RUN_CHUNK_BITS;
        if index < base {
            return &self.chunk.base[self.slot * base + index];
        }
        let rest = self.words - base;
        let words = self
            .chunk
            .side
            .get_or_init(|| zeroed_words(RUN_CHUNK * rest));
        &words[self.slot * rest + (index - base)]
    }

    pub(super) fn to_words(self) -> Vec<u64> {
        (0..self.words()).map(|index| self.word(index)).collect()
    }

    /// Store into `to`, a run not yet in the tree.
    pub(super) fn copy_into(self, to: Coverage<'_>, words: usize) {
        for index in 0..words {
            let value = self.word(index);
            if value != 0 {
                to.cell_or_make(index).store(value, Ordering::Relaxed);
            } else if let Some(word) = to.cell(index) {
                word.store(0, Ordering::Relaxed);
            }
        }
    }
}

fn zeroed_words(len: usize) -> Box<[AtomicU64]> {
    (0..len).map(|_| AtomicU64::new(0)).collect()
}

const DIR_BLOCK: usize = 1 << 10;
const _: () = assert!(RUN_DIR.is_multiple_of(DIR_BLOCK));

type DirBlock = Box<[OnceLock<RunChunk>]>;

#[repr(C)]
pub(super) struct RunSlab {
    pub(super) free: SegQueue<u32>,
    pub(super) next: CachePadded<AtomicU32>,
    pub(super) first: DirBlock,
    pub(super) dir: Box<[OnceLock<DirBlock>]>,
    pub(super) words: usize,
    pub(super) live_words: AtomicUsize,
}

impl RunSlab {
    pub(super) fn new(words: usize) -> Self {
        Self {
            free: SegQueue::new(),
            next: CachePadded::new(AtomicU32::new(0)),
            first: (0..DIR_BLOCK).map(|_| OnceLock::new()).collect(),
            dir: (0..RUN_DIR / DIR_BLOCK).map(|_| OnceLock::new()).collect(),
            words,
            live_words: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(super) fn chunk(&self, index: usize) -> &RunChunk {
        if let Some(chunk) = self.first.get(index).and_then(OnceLock::get) {
            return chunk;
        }
        self.chunk_slow(index)
    }

    #[cold]
    #[inline(never)]
    fn chunk_slow(&self, index: usize) -> &RunChunk {
        let slot = match self.first.get(index) {
            Some(slot) => slot,
            None => {
                let block = self.dir[index / DIR_BLOCK]
                    .get_or_init(|| (0..DIR_BLOCK).map(|_| OnceLock::new()).collect());
                &block[index % DIR_BLOCK]
            }
        };
        slot.get_or_init(|| {
            let base =
                (self.live_words.load(Ordering::Acquire) & !COLLISION_BIT).clamp(1, self.words);
            RunChunk {
                arrays: Box::new(RunArrays {
                    runs: std::array::from_fn(|_| Run::blank()),
                    writers: std::array::from_fn(|_| RunWriter::blank()),
                }),
                base: zeroed_words(RUN_CHUNK * base),
                side: Box::new(OnceLock::new()),
            }
        })
    }

    #[inline]
    pub(super) fn run(&self, id: u32) -> &Run {
        let id = id as usize;
        &self.chunk(id >> RUN_CHUNK_BITS).arrays.runs[id & (RUN_CHUNK - 1)]
    }

    #[inline]
    pub(super) fn writer(&self, id: u32) -> &RunWriter {
        let id = id as usize;
        &self.chunk(id >> RUN_CHUNK_BITS).arrays.writers[id & (RUN_CHUNK - 1)]
    }

    #[inline]
    pub(super) fn run_and_writer(&self, id: u32) -> (&Run, &RunWriter) {
        let id = id as usize;
        let arrays = &*self.chunk(id >> RUN_CHUNK_BITS).arrays;
        let slot = id & (RUN_CHUNK - 1);
        (&arrays.runs[slot], &arrays.writers[slot])
    }

    #[inline]
    pub(super) fn coverage(&self, id: u32) -> Coverage<'_> {
        let id = id as usize;
        Coverage {
            chunk: self.chunk(id >> RUN_CHUNK_BITS),
            slot: id & (RUN_CHUNK - 1),
            words: self.words,
        }
    }

    #[inline]
    pub(super) fn run_and_coverage(&self, id: u32) -> (&Run, Coverage<'_>) {
        let id = id as usize;
        let chunk = self.chunk(id >> RUN_CHUNK_BITS);
        let slot = id & (RUN_CHUNK - 1);
        let coverage = Coverage {
            chunk,
            slot,
            words: self.words,
        };
        (&chunk.arrays.runs[slot], coverage)
    }

    #[inline]
    pub(super) fn run_writer_and_coverage(&self, id: u32) -> (&Run, &RunWriter, Coverage<'_>) {
        let id = id as usize;
        let chunk = self.chunk(id >> RUN_CHUNK_BITS);
        let slot = id & (RUN_CHUNK - 1);
        let arrays = &*chunk.arrays;
        let coverage = Coverage {
            chunk,
            slot,
            words: self.words,
        };
        (&arrays.runs[slot], &arrays.writers[slot], coverage)
    }

    pub(super) fn alloc(&self, start: usize, parent: u32, window: Window) -> Option<u32> {
        self.alloc_with(start, parent, window, |_| {})
    }

    /// Allocates a slot; on reuse, `init_coverage` runs under the slot's lock inside `reincarnate`.
    pub(super) fn alloc_with(
        &self,
        start: usize,
        parent: u32,
        window: Window,
        init_coverage: impl FnOnce(Coverage<'_>),
    ) -> Option<u32> {
        if let Some(id) = self.free.pop() {
            let (run, writer, coverage) = self.run_writer_and_coverage(id);
            let mut meta = writer.meta.lock();
            debug_assert!(meta.dead && coverage_is_empty(coverage, self.words));
            run.reincarnate(writer, start, parent, window, || init_coverage(coverage));
            meta.dead = false;
            return Some(id);
        }
        let id = self
            .next
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| {
                ((id as usize) < RUN_DIR * RUN_CHUNK).then_some(id + 1)
            })
            .ok()?;
        let (run, writer, coverage) = self.run_writer_and_coverage(id);
        run.start.store(start as u32, Ordering::Relaxed);
        writer.parent.store(parent, Ordering::Relaxed);
        run.block.store(window.block, Ordering::Relaxed);
        run.base.store(window.base, Ordering::Relaxed);
        writer.engine.store(window.engine, Ordering::Relaxed);
        run.len.store(window.len, Ordering::Relaxed);
        run.children.store(window.children, Ordering::Relaxed);
        run.partials.store(window.partials, Ordering::Relaxed);
        writer.forwards.store(window.forwards, Ordering::Relaxed);
        init_coverage(coverage);
        Some(id)
    }

    pub(super) fn allocated(&self) -> usize {
        self.next.load(Ordering::Relaxed) as usize
    }

    pub(super) fn chunk_bytes(&self) -> usize {
        self.first
            .iter()
            .chain(
                self.dir
                    .iter()
                    .filter_map(OnceLock::get)
                    .flat_map(|block| block.iter()),
            )
            .filter_map(OnceLock::get)
            .map(|chunk| {
                let words = chunk.base.len() + chunk.side.get().map_or(0, |words| words.len());
                size_of::<RunArrays>()
                    + words * size_of::<AtomicU64>()
                    + size_of::<OnceLock<Box<[AtomicU64]>>>()
            })
            .sum()
    }
}

#[inline]
pub(super) fn has(coverage: Coverage<'_>, worker: u32) -> bool {
    coverage.word((worker / 64) as usize) & (1u64 << (worker % 64)) != 0
}

/// By release: a later holder writes a word of a run it did not make, and a reader still holding
/// the run from the life before then sees the ending step in its version check.
pub(super) fn set(coverage: Coverage<'_>, worker: u32) {
    coverage
        .cell_or_make((worker / 64) as usize)
        .fetch_or(1u64 << (worker % 64), Ordering::Release);
}

pub(super) fn clear(coverage: Coverage<'_>, worker: u32) {
    if let Some(word) = coverage.cell((worker / 64) as usize) {
        word.fetch_and(!(1u64 << (worker % 64)), Ordering::Release);
    }
}

pub(super) fn coverage_is_empty(coverage: Coverage<'_>, words: usize) -> bool {
    (0..words).all(|index| coverage.word(index) == 0)
}

pub(super) fn covered_only_by(coverage: Coverage<'_>, worker: u32, words: usize) -> bool {
    let word = (worker / 64) as usize;
    let bit = 1u64 << (worker % 64);
    word < words
        && (0..words).all(|index| {
            let value = coverage.word(index);
            if index == word {
                value == bit
            } else {
                value == 0
            }
        })
}

pub(super) fn workers(coverage: Coverage<'_>) -> Vec<u32> {
    (0..coverage.words())
        .flat_map(|index| {
            let value = coverage.word(index);
            (0..64)
                .filter(move |bit| value & (1u64 << bit) != 0)
                .map(move |bit| (index * 64 + bit) as u32)
        })
        .collect()
}
