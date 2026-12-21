#[cfg(feature = "runtime")]
pub mod series;
#[cfg(feature = "runtime")]
pub mod writers;

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, LazyLock,
};

use dashmap::{mapref::entry::Entry, DashMap};

use crate::metrics_labels::MODEL_OTHER;

const BOUNDED_LABEL_SENTINEL: &str = MODEL_OTHER;

const MAX_MODEL_LABELS: usize = 1024;

/// The longest value, in bytes, a label set admits; a longer value maps to the sentinel and takes
/// no slot.
const MAX_LABEL_BYTES: usize = 256;

static MODEL_LABELS: LazyLock<BoundedLabels> =
    LazyLock::new(|| BoundedLabels::new(MAX_MODEL_LABELS));
static BOUNDED_LABEL_SENTINEL_ARC: LazyLock<Arc<str>> =
    LazyLock::new(|| Arc::from(BOUNDED_LABEL_SENTINEL));

/// Admitted values are never evicted, since re-admitting would mint new series; admission reserves
/// a slot before touching the map so a burst cannot overshoot the cap.
pub struct BoundedLabels {
    map: DashMap<String, Arc<str>>,
    admitted: AtomicUsize,
    cap: usize,
}

impl BoundedLabels {
    /// A set that admits `cap` distinct values.
    pub fn new(cap: usize) -> Self {
        Self {
            map: DashMap::new(),
            admitted: AtomicUsize::new(0),
            cap,
        }
    }

    /// `s` as the label value: its own interned copy while the set has room, the sentinel `other`
    /// once it has none or where `s` is longer than `MAX_LABEL_BYTES`.
    pub fn intern(&self, s: &str) -> Arc<str> {
        if let Some(entry) = self.map.get(s) {
            return Arc::clone(entry.value());
        }
        // Behind the hit: an admitted value is never too long.
        if s.len() > MAX_LABEL_BYTES {
            return Arc::clone(&BOUNDED_LABEL_SENTINEL_ARC);
        }
        let mut admitted = self.admitted.load(Ordering::Relaxed);
        loop {
            if self.is_full(admitted) {
                return Arc::clone(&BOUNDED_LABEL_SENTINEL_ARC);
            }
            match self.admitted.compare_exchange_weak(
                admitted,
                admitted + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(now) => admitted = now,
            }
        }
        match self.map.entry(s.to_string()) {
            Entry::Occupied(entry) => {
                // Someone else admitted this label first; give the slot back.
                self.admitted.fetch_sub(1, Ordering::AcqRel);
                Arc::clone(entry.get())
            }
            Entry::Vacant(entry) => Arc::clone(&*entry.insert(Arc::from(s))),
        }
    }

    fn is_full(&self, admitted: usize) -> bool {
        #[cfg(test)]
        if labels_full::on_this_thread() {
            return true;
        }
        admitted >= self.cap
    }
}

/// The `model` label for a client's `model_id`: its interned copy, or the sentinel `other` once
/// `MAX_MODEL_LABELS` names are admitted or where the name is too long.
pub fn intern_model_label(model_id: &str) -> Arc<str> {
    MODEL_LABELS.intern(model_id)
}

#[cfg(test)]
pub(crate) mod labels_full {
    use std::cell::Cell;

    thread_local! {
        static FULL: Cell<bool> = const { Cell::new(false) };
    }

    #[must_use = "the say ends when the guard drops"]
    pub(crate) struct Full(());

    impl Drop for Full {
        fn drop(&mut self) {
            FULL.set(false);
        }
    }

    pub(crate) fn hold_on_this_thread() -> Full {
        FULL.set(true);
        Full(())
    }

    pub(super) fn on_this_thread() -> bool {
        FULL.get()
    }
}

/// Per-thread caches of the handles the per-request records go through.
pub mod handles {
    use std::{
        cell::Cell,
        collections::HashMap,
        hash::BuildHasher,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
    };

    use rustc_hash::FxHashMap;

    use super::{intern_model_label, BOUNDED_LABEL_SENTINEL_ARC, MAX_MODEL_LABELS};

    static RECORDER_INSTALLED: AtomicBool = AtomicBool::new(false);

    /// The most handles one map keeps: the model labels the interner admits and its sentinel (other
    /// dynamic labels are far fewer).
    pub const MAX_KEPT_PER_MAP: usize = MAX_MODEL_LABELS + 1;

    /// With no recorder installed, a kept handle is the no-op recorder's and writes nowhere, so
    /// records keep handles only after this is called.
    pub fn recorder_installed() {
        RECORDER_INSTALLED.store(true, Ordering::Release);
    }

    /// Whether a record on this thread keeps the handle it builds.
    pub fn keep_handles() -> bool {
        FORCED
            .get()
            .unwrap_or_else(|| RECORDER_INSTALLED.load(Ordering::Acquire))
    }

    /// A handle kept under a test's local recorder belongs to that recorder, so a test that forces
    /// keeping stays on its own thread.
    pub fn force_on_this_thread(keep: Option<bool>) {
        FORCED.set(keep);
    }

    /// The static level hashes with FxHash (keys are the gateway's own constants); the model level
    /// keeps SipHash, its key is the client's.
    pub type ByLabels<L, H> = FxHashMap<L, HashMap<Arc<str>, H>>;

    thread_local! {
        static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
    }

    /// Uses the handle under `key`, building it on first sight and keeping it while the map is
    /// under [`MAX_KEPT_PER_MAP`].
    pub fn with_handle<H, S: BuildHasher>(
        map: &mut HashMap<String, H, S>,
        key: &str,
        build: impl FnOnce() -> H,
        use_handle: impl FnOnce(&H),
    ) {
        if let Some(handle) = map.get(key) {
            use_handle(handle);
            return;
        }
        let handle = build();
        use_handle(&handle);
        if map.len() < MAX_KEPT_PER_MAP {
            map.insert(key.to_owned(), handle);
        }
    }

    /// Whether `label` is the sentinel the interner gives a name past its cap (or refused in a race
    /// at the cap).
    pub fn is_sentinel(label: &Arc<str>) -> bool {
        Arc::ptr_eq(label, &BOUNDED_LABEL_SENTINEL_ARC)
    }

    /// Never kept for the sentinel, so a flood of distinct names grows no map and a name refused in
    /// a race does not pin the sentinel's series under its own spelling.
    pub fn kept(len: usize, label: &Arc<str>) -> bool {
        len < MAX_KEPT_PER_MAP && !is_sentinel(label)
    }

    /// Byte equality that calls no `memcmp` up to 64 bytes: it compares words from the start and
    /// from the end, which overlap to cover every byte.
    #[inline(always)]
    fn label_eq(label: &str, model_id: &str) -> bool {
        let (a, b) = (label.as_bytes(), model_id.as_bytes());
        let n = a.len();
        if n != b.len() {
            return false;
        }
        if n > 64 {
            return a == b;
        }
        let differ = |at: usize| {
            let word = |s: &[u8]| s[at..].first_chunk().map_or(0, |w| u128::from_ne_bytes(*w));
            word(a) ^ word(b)
        };
        if n >= 32 {
            return differ(0) | differ(16) | differ(n - 32) | differ(n - 16) == 0;
        }
        if n >= 16 {
            return differ(0) | differ(n - 16) == 0;
        }
        if n >= 8 {
            return ends_eq(a, b, u64::from_ne_bytes);
        }
        if n >= 4 {
            return ends_eq(a, b, u32::from_ne_bytes);
        }
        if n >= 2 {
            return ends_eq(a, b, u16::from_ne_bytes);
        }
        n == 0 || a[0] == b[0]
    }

    /// Whether `a` and `b`, of `N` bytes or more, agree in their first and last `N` bytes.
    #[inline(always)]
    fn ends_eq<const N: usize, W: PartialEq>(a: &[u8], b: &[u8], word: fn([u8; N]) -> W) -> bool {
        let ends = |s: &[u8]| Some((word(*s.first_chunk()?), word(*s.last_chunk()?)));
        ends(a) == ends(b)
    }

    fn find_model_handle<'a, H, S: BuildHasher>(
        map: &'a HashMap<Arc<str>, H, S>,
        model_id: &str,
    ) -> Option<&'a H> {
        if map.len() == 1 {
            map.iter()
                .next()
                .filter(|&(label, _)| label_eq(label, model_id))
                .map(|(_, handle)| handle)
        } else {
            map.get(model_id)
        }
    }

    /// Uses the handle under `model_id`'s interned label, building it on first sight and keeping it
    /// under that interned `Arc<str>` when [`kept`] says so.
    pub fn with_model_handle<H>(
        map: &mut HashMap<Arc<str>, H>,
        model_id: &str,
        build: impl FnOnce(Arc<str>) -> H,
        use_handle: impl FnOnce(&H),
    ) {
        if let Some(handle) = find_model_handle(map, model_id) {
            use_handle(handle);
            return;
        }
        let label = intern_model_label(model_id);
        let keep = kept(map.len(), &label);
        let handle = build(Arc::clone(&label));
        use_handle(&handle);
        if keep {
            map.insert(label, handle);
        }
    }

    /// The inner map under `key`, created on first sight; the key is only allocated for a new
    /// entry.
    #[expect(
        clippy::expect_used,
        reason = "the key is inserted just above when missing"
    )]
    pub fn nested<'m, V: Default, S: BuildHasher>(
        map: &'m mut HashMap<String, V, S>,
        key: &str,
    ) -> &'m mut V {
        if !map.contains_key(key) {
            map.insert(key.to_owned(), V::default());
        }
        map.get_mut(key).expect("inserted above")
    }

    #[cfg(test)]
    mod tests {
        use std::{cell::Cell, collections::hash_map::DefaultHasher, hash::BuildHasher, rc::Rc};

        use super::*;

        #[derive(Clone)]
        struct CountingBuildHasher(Rc<Cell<usize>>);

        impl BuildHasher for CountingBuildHasher {
            type Hasher = DefaultHasher;

            fn build_hasher(&self) -> Self::Hasher {
                self.0.set(self.0.get() + 1);
                DefaultHasher::new()
            }
        }

        #[test]
        fn a_handle_is_built_once_per_key_and_used_every_time() {
            let mut map: HashMap<String, usize> = HashMap::new();
            let builds = Cell::new(0);
            let mut used = Vec::new();
            for key in ["/a", "/a", "/b", "/a"] {
                with_handle(
                    &mut map,
                    key,
                    || {
                        builds.set(builds.get() + 1);
                        key.len() * 10
                    },
                    |handle| used.push(*handle),
                );
            }
            assert_eq!(builds.get(), 2);
            assert_eq!(map.len(), 2);
            assert_eq!(used, [20, 20, 20, 20]);
        }

        #[test]
        fn a_full_map_uses_a_new_handle_without_keeping_it() {
            let mut map: HashMap<String, usize> = HashMap::new();
            for i in 0..MAX_KEPT_PER_MAP {
                with_handle(&mut map, &format!("m{i}"), || i, |_| {});
            }
            assert_eq!(map.len(), MAX_KEPT_PER_MAP);
            let mut used = None;
            with_handle(
                &mut map,
                "one-too-many",
                || 7,
                |handle| used = Some(*handle),
            );
            assert_eq!(used, Some(7));
            assert_eq!(map.len(), MAX_KEPT_PER_MAP);
            assert!(!map.contains_key("one-too-many"));
            with_handle(&mut map, "m3", || 99, |handle| used = Some(*handle));
            assert_eq!(used, Some(3));
        }

        #[test]
        fn a_nested_map_is_created_once() {
            let mut map: HashMap<String, Vec<u8>> = HashMap::new();
            nested(&mut map, "/a").push(1);
            nested(&mut map, "/a").push(2);
            assert_eq!(map.len(), 1);
            assert_eq!(map["/a"], [1, 2]);
        }

        #[test]
        fn a_kept_model_handle_is_keyed_by_the_interners_label() {
            let mut map: HashMap<Arc<str>, usize> = HashMap::new();
            let mut built = None;
            with_model_handle(
                &mut map,
                "kept-model",
                |label| {
                    built = Some(Arc::clone(&label));
                    label.len()
                },
                |_| {},
            );
            let key = map.keys().next().expect("kept");
            assert!(Arc::ptr_eq(key, &intern_model_label("kept-model")));
            assert!(Arc::ptr_eq(key, built.as_ref().expect("built once")));
            let mut used = None;
            with_model_handle(&mut map, "kept-model", |_| 0, |handle| used = Some(*handle));
            assert_eq!(used, Some("kept-model".len()), "found by its text");
            assert_eq!(map.len(), 1);
        }

        #[test]
        fn one_model_lookup_skips_hashing_but_two_model_lookup_does_not() {
            let hashes = Rc::new(Cell::new(0));
            let mut map = HashMap::with_hasher(CountingBuildHasher(Rc::clone(&hashes)));
            map.insert(Arc::from("model-a"), 70);
            hashes.set(0);

            assert_eq!(find_model_handle(&map, "model-a"), Some(&70));
            assert_eq!(hashes.get(), 0);
            assert_eq!(find_model_handle(&map, "model-b"), None);
            assert_eq!(hashes.get(), 0);

            map.insert(Arc::from("model-b"), 71);
            hashes.set(0);
            assert_eq!(find_model_handle(&map, "model-a"), Some(&70));
            assert!(hashes.get() > 0);
        }

        #[test]
        fn a_map_of_one_model_finds_that_model_and_no_other() {
            let mut map: HashMap<Arc<str>, usize> = HashMap::new();
            let builds = Cell::new(0);
            let mut used = Vec::new();
            for model in ["model-a", "model-a", "model-b", "model-a", "model-b"] {
                with_model_handle(
                    &mut map,
                    model,
                    |label| {
                        builds.set(builds.get() + 1);
                        label.len() * 10 + usize::from(label.ends_with('b'))
                    },
                    |handle| used.push(*handle),
                );
            }
            assert_eq!(builds.get(), 2);
            assert_eq!(map.len(), 2);
            assert_eq!(used, [70, 70, 71, 70, 71]);
        }

        /// Ids of 0 to 70 bytes take every branch of the one-model compare, and each misses an id
        /// one byte longer or one byte changed. Run:
        /// `cargo test -p smg-worker --features metrics one_model_lookup`.
        #[test]
        fn one_model_lookup_misses_an_id_one_byte_off_or_one_byte_longer() {
            for len in 0..=70 {
                let id: Vec<u8> = (0..len).map(|i| b"abcdefghij"[i % 10]).collect();
                let id = String::from_utf8(id).expect("ascii");
                let map = HashMap::from([(Arc::<str>::from(id.as_str()), len)]);
                assert_eq!(find_model_handle(&map, &id), Some(&len), "{len} bytes");
                assert_eq!(
                    find_model_handle(&map, &format!("{id}a")),
                    None,
                    "{len} + 1"
                );
                for at in 0..len {
                    let mut off = id.clone().into_bytes();
                    off[at] = b'_';
                    let off = String::from_utf8(off).expect("ascii");
                    assert_eq!(
                        find_model_handle(&map, &off),
                        None,
                        "{len} bytes, byte {at}"
                    );
                }
            }
        }

        #[test]
        fn the_sentinel_is_used_but_never_kept() {
            let sentinel = Arc::clone(&BOUNDED_LABEL_SENTINEL_ARC);
            assert!(is_sentinel(&sentinel));
            assert!(!kept(0, &sentinel));
            let admitted = intern_model_label("an-admitted-model");
            assert!(!is_sentinel(&admitted));
            assert!(kept(0, &admitted));
            assert!(!kept(MAX_KEPT_PER_MAP, &admitted));
        }

        #[test]
        fn the_forced_say_of_a_thread_outranks_the_installed_flag() {
            assert!(!keep_handles());
            force_on_this_thread(Some(true));
            assert!(keep_handles());
            force_on_this_thread(Some(false));
            assert!(!keep_handles());
            force_on_this_thread(None);
            assert!(!keep_handles());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_labels_cap_cardinality_with_a_sentinel() {
        let labels = BoundedLabels::new(2);

        let a = labels.intern("m1");
        let b = labels.intern("m2");
        assert_eq!(labels.map.len(), 2);

        let a2 = labels.intern("m1");
        assert!(Arc::ptr_eq(&a, &a2));
        assert_eq!(labels.map.len(), 2);

        let c = labels.intern("m3");
        assert_eq!(&*c, BOUNDED_LABEL_SENTINEL);
        assert_eq!(labels.map.len(), 2);

        let b2 = labels.intern("m2");
        assert!(Arc::ptr_eq(&b, &b2));
        assert_ne!(&*a, BOUNDED_LABEL_SENTINEL);
    }

    #[test]
    fn a_value_longer_than_the_bound_is_the_sentinel_and_takes_no_slot() {
        let labels = BoundedLabels::new(2);

        let too_long = "m".repeat(MAX_LABEL_BYTES + 1);
        assert_eq!(&*labels.intern(&too_long), BOUNDED_LABEL_SENTINEL);
        assert_eq!(labels.map.len(), 0);
        assert_eq!(labels.admitted.load(Ordering::Relaxed), 0);

        let at_bound = "m".repeat(MAX_LABEL_BYTES);
        assert_eq!(&*labels.intern(&at_bound), at_bound.as_str());
        assert_eq!(&*labels.intern("m1"), "m1");
        assert_eq!(labels.map.len(), 2);
    }

    #[test]
    fn a_thread_reads_the_label_sets_as_full_until_the_say_drops() {
        let admitted = intern_model_label("a-model-admitted-ahead");
        {
            let _full = labels_full::hold_on_this_thread();
            let again = intern_model_label("a-model-admitted-ahead");
            assert!(Arc::ptr_eq(&again, &admitted));
            let met = intern_model_label("a-model-met-while-full");
            assert_eq!(&*met, BOUNDED_LABEL_SENTINEL);
        }
        let met = intern_model_label("a-model-met-while-full");
        assert_eq!(&*met, "a-model-met-while-full");
    }
}
