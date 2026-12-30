//! Direct reads of tagged lists: `ChatCompletionRequest` messages by `role`,
//! `ResponsesRequest` content parts and reasoning elements by `type`, and
//! `InputContent`/`DocumentContent`/`ToolResultContent` blocks by `type`. While a [`DirectGuard`]
//! from [`enter_direct`] is live, object items read straight into their variant
//! (buffering pre-tag keys) and sequence items read their leading tag directly.
//! Reads outside a guard use the derived read; both accept and refuse the same
//! bodies, parse ignored values before dropping them, and keep derived errors.

use std::{borrow::Cow, cell::Cell, fmt, marker::PhantomData};

use serde::{
    de::{
        self,
        value::{
            BorrowedStrDeserializer, MapAccessDeserializer, MapDeserializer, SeqAccessDeserializer,
            SeqDeserializer, StrDeserializer,
        },
        DeserializeSeed, EnumAccess, IntoDeserializer, MapAccess, SeqAccess, VariantAccess,
        Visitor,
    },
    Deserialize, Deserializer,
};

thread_local! {
    static DIRECT: Cell<bool> = const { Cell::new(false) };
}

/// Restores the direct-read switch on drop, including on unwind. Not `Send`:
/// the switch is per thread, so the guard drops on the thread that set it.
#[cfg(feature = "axum")]
#[must_use = "the direct read is switched back as soon as the guard drops"]
pub(crate) struct DirectGuard(bool, PhantomData<*const ()>);

#[cfg(feature = "axum")]
impl Drop for DirectGuard {
    #[inline]
    fn drop(&mut self) {
        DIRECT.set(self.0);
    }
}

/// Enables direct reading for `ChatCompletionRequest`, `ResponsesRequest`,
/// `CreateMessageRequest`, `CountMessageTokensRequest`, `DecisionsRequest`, and
/// `SystemOneRequest` (off for other types), restoring the prior state on drop
/// without moving `T` across a closure. On refusal, re-parse outside the guard for
/// full error paths; other types disable it because nested requests may not retry.
#[cfg(feature = "axum")]
#[inline]
pub(crate) fn enter_direct<T: 'static>() -> DirectGuard {
    let id = std::any::TypeId::of::<T>();
    let on = id == std::any::TypeId::of::<crate::chat::ChatCompletionRequest>()
        || id == std::any::TypeId::of::<crate::responses::ResponsesRequest>()
        || id == std::any::TypeId::of::<crate::messages::CreateMessageRequest>()
        || id == std::any::TypeId::of::<crate::messages::CountMessageTokensRequest>()
        || id == std::any::TypeId::of::<crate::decisions::DecisionsRequest>()
        || id == std::any::TypeId::of::<crate::systemone::SystemOneRequest>();
    DirectGuard(DIRECT.replace(on), PhantomData)
}

/// The closure form of [`enter_direct`], for the tests that compare the two reads.
#[cfg(all(feature = "axum", test))]
fn direct<T: 'static, R>(f: impl FnOnce() -> R) -> R {
    let _restore = enter_direct::<T>();
    f()
}

pub(crate) fn is_direct() -> bool {
    DIRECT.get()
}

#[cold]
#[inline(never)]
fn list_fallback<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    Vec::deserialize(deserializer)
}

#[inline]
pub(crate) fn list<'de, T: ByKind + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    if DIRECT.get() {
        deserializer.deserialize_seq(List::<T, Outer>(None, PhantomData))
    } else {
        list_fallback(deserializer)
    }
}

#[cfg(feature = "axum")]
pub(crate) fn list_from<'de, T: ByKind + Deserialize<'de>, D: Deserializer<'de>>(
    d: D,
    p: Vec<T>,
) -> Result<Vec<T>, D::Error> {
    d.deserialize_seq(List::<T, Outer>((!p.is_empty()).then_some(p), PhantomData))
}

#[cfg(feature = "axum")]
pub(crate) fn one<'de, T: ByKind + Deserialize<'de>, D: Deserializer<'de>>(
    d: D,
) -> Result<T, D::Error> {
    let (mut s, mut b) = (FirstSlot(None), None);
    let (items, before, of) = (&mut s, &mut b, PhantomData);
    Item::<T, Outer, _> { items, before, of }.deserialize(d)?;
    s.0.ok_or_else(|| de::Error::missing_field(T::KEY))
}

#[inline]
pub(crate) fn list_nested<'de, T: ByKind + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    if DIRECT.get() {
        deserializer.deserialize_seq(List::<T, Nested>(None, PhantomData))
    } else {
        list_fallback(deserializer)
    }
}

pub(crate) fn list_or_null<'de, T: ByKind + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    struct Wrap<T>(Vec<T>);
    impl<'de, T: ByKind + Deserialize<'de>> Deserialize<'de> for Wrap<T> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            list(deserializer).map(Self)
        }
    }
    Ok(Option::<Wrap<T>>::deserialize(deserializer)?.map_or_else(Vec::new, |w| w.0))
}

/// Reads an already-parsed slice through [`ByKind`] with one shared pre-tag
/// scratch buffer, reserving the output vector only after element 0 succeeds.
pub(crate) fn slice<'de, T, I, E>(items: &'de [I]) -> Result<Vec<T>, E>
where
    T: ByKind + Deserialize<'de>,
    &'de I: Deserializer<'de, Error = E>,
    E: de::Error,
{
    let Some((first, rest)) = items.split_first() else {
        return Ok(Vec::new());
    };
    let mut before = ScratchBefore(None);
    let mut first_slot = FirstSlot(None);
    Item::<T, Outer, _> {
        items: &mut first_slot,
        before: &mut before.0,
        of: PhantomData,
    }
    .deserialize(first)?;
    let mut read = Vec::with_capacity(cautious_capacity::<T>(Some(items.len())));
    if let Some(first_item) = first_slot.0 {
        read.push(first_item);
    }
    for item in rest {
        Item::<T, Outer, _> {
            items: &mut read,
            before: &mut before.0,
            of: PhantomData,
        }
        .deserialize(item)?;
    }
    Ok(read)
}

pub(crate) trait Sink<T> {
    type Target: Sink<T>;

    /// Call after the item's last fallible step with the list's `fit`, then push with `false`.
    fn ensure_vec(&mut self, fit: bool) -> &mut Self::Target;
    fn push(&mut self, value: T, fit: bool);
}

impl<T> Sink<T> for Vec<T> {
    type Target = Self;

    #[inline]
    fn ensure_vec(&mut self, fit: bool) -> &mut Self {
        if fit && self.is_empty() {
            self.reserve_exact(1);
        }
        self
    }

    #[inline]
    fn push(&mut self, value: T, fit: bool) {
        if fit && self.is_empty() {
            self.reserve_exact(1);
        }
        Vec::push(self, value);
    }
}

struct FirstSlot<T>(Option<T>);

impl<T> Sink<T> for FirstSlot<T> {
    type Target = Self;

    #[inline]
    fn ensure_vec(&mut self, _fit: bool) -> &mut Self {
        self
    }

    #[inline]
    fn push(&mut self, value: T, _fit: bool) {
        self.0 = Some(value);
    }
}

/// Matches std's `RawVec` `MIN_NON_ZERO_CAP`, the capacity `Vec::push` picks for element 0.
const fn min_non_zero_cap<T>() -> usize {
    let size = size_of::<T>();
    if size == 0 {
        0
    } else if size == 1 {
        8
    } else if size <= 1024 {
        4
    } else {
        1
    }
}

/// Defers initial `Vec` allocation until the first element succeeds so empty
/// arrays and element-0 refusals allocate nothing while avoiding `RawVec::grow_one`.
enum LazyVec<T> {
    Hint(usize),
    Ready(Vec<T>),
}

impl<T> LazyVec<T> {
    #[inline]
    fn new(hint: usize) -> Self {
        Self::Hint(hint)
    }

    #[inline]
    fn into_vec(self) -> Vec<T> {
        match self {
            Self::Ready(vec) => vec,
            Self::Hint(_) => Vec::new(),
        }
    }
}

#[cold]
#[inline(never)]
fn init_lazy_vec<T, const FIT: bool>(slot: &mut LazyVec<T>) -> &mut Vec<T> {
    let hint = match *slot {
        LazyVec::Hint(hint) => hint,
        LazyVec::Ready(ref mut vec) => return vec,
    };
    let vec = if hint == 0 {
        Vec::with_capacity(if FIT { 1 } else { min_non_zero_cap::<T>() })
    } else {
        Vec::with_capacity(hint)
    };
    *slot = LazyVec::Ready(vec);
    match slot {
        LazyVec::Ready(vec) => vec,
        LazyVec::Hint(_) => init_lazy_vec::<T, FIT>(slot),
    }
}

impl<T> Sink<T> for LazyVec<T> {
    type Target = Vec<T>;

    #[inline]
    fn ensure_vec(&mut self, fit: bool) -> &mut Vec<T> {
        if let Self::Ready(ref mut vec) = self {
            return vec;
        }
        if fit {
            init_lazy_vec::<T, true>(self)
        } else {
            init_lazy_vec::<T, false>(self)
        }
    }

    #[inline]
    fn push(&mut self, value: T, fit: bool) {
        Sink::push(self.ensure_vec(fit), value, false);
    }
}

pub(crate) trait ByKind: Sized {
    const KEY: &'static str;
    const EXPECTING: &'static str;
    type Kind: for<'de> Deserialize<'de>;
    fn push_of_kind<'de, D: Deserializer<'de>, S: Sink<Self>>(
        kind: Self::Kind,
        rest: D,
        out: &mut S,
        fit: bool,
    ) -> Result<(), D::Error>;
}

pub(crate) type Before<'de> = Vec<(Cow<'de, str>, Held<'de>)>;

/// Keeps `Before` drop glue out of hot `List::visit_seq` / `slice` frames when
/// no item needed a pre-tag spill buffer.
struct ScratchBefore<'de>(Option<Before<'de>>);

impl Drop for ScratchBefore<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(buf) = self.0.take() {
            drop_before(buf);
        }
    }
}

#[cold]
#[inline(never)]
fn drop_before<'de>(buf: Before<'de>) {
    drop(buf);
}

/// Bounds capacity preallocation from an untrusted `size_hint` at 1 MiB,
/// matching serde's cautious preallocation cap.
const MAX_PREALLOC_BYTES: usize = 1024 * 1024;

pub(crate) fn cautious_capacity<T>(hint: Option<usize>) -> usize {
    if size_of::<T>() == 0 {
        0
    } else {
        hint.unwrap_or(0).min(MAX_PREALLOC_BYTES / size_of::<T>())
    }
}

/// Wraps post-tag values in [`Strict`] at the outer boundary and keeps nested
/// recursive reads inside the same deserializer type to avoid unbounded
/// monomorphization.
trait Pass<'de> {
    const FIT: bool;
    fn val<A: MapAccess<'de>, V: DeserializeSeed<'de>>(
        m: &mut A,
        s: V,
    ) -> Result<V::Value, A::Error>;
    fn push_seq<T: ByKind, A: SeqAccess<'de>, S: Sink<T>>(
        kind: T::Kind,
        seq: &mut A,
        out: &mut S,
    ) -> Result<(), A::Error>;
}

struct Outer;
impl<'de> Pass<'de> for Outer {
    const FIT: bool = false;
    #[inline]
    fn val<A: MapAccess<'de>, V: DeserializeSeed<'de>>(
        m: &mut A,
        s: V,
    ) -> Result<V::Value, A::Error> {
        m.next_value_seed(Strict(s))
    }
    fn push_seq<T: ByKind, A: SeqAccess<'de>, S: Sink<T>>(
        kind: T::Kind,
        seq: &mut A,
        out: &mut S,
    ) -> Result<(), A::Error> {
        T::push_of_kind(kind, Strict(SeqAccessDeserializer::new(seq)), out, false)
    }
}

struct Nested;
impl<'de> Pass<'de> for Nested {
    const FIT: bool = true;
    #[inline]
    fn val<A: MapAccess<'de>, V: DeserializeSeed<'de>>(
        m: &mut A,
        s: V,
    ) -> Result<V::Value, A::Error> {
        m.next_value_seed(s)
    }
    fn push_seq<T: ByKind, A: SeqAccess<'de>, S: Sink<T>>(
        kind: T::Kind,
        seq: &mut A,
        out: &mut S,
    ) -> Result<(), A::Error> {
        T::push_of_kind(kind, SeqAccessDeserializer::new(seq), out, false)
    }
}

struct List<T, P>(Option<Vec<T>>, PhantomData<P>);

impl<'de, T: ByKind + Deserialize<'de>, P: Pass<'de>> List<T, P> {
    #[inline(always)]
    fn visit_seq_into<A: SeqAccess<'de>>(
        mut seq: A,
        items: &mut LazyVec<T>,
    ) -> Result<(), A::Error> {
        let mut before = ScratchBefore(None);
        while seq
            .next_element_seed(Item::<T, P, _> {
                items,
                before: &mut before.0,
                of: PhantomData,
            })?
            .is_some()
        {}
        Ok(())
    }
}

#[cold]
fn skip_prefix<'de, T, A: SeqAccess<'de>>(seq: &mut A, p: Vec<T>) -> Result<LazyVec<T>, A::Error> {
    (0..p.len()).try_for_each(|_| seq.next_element::<de::IgnoredAny>().map(|_| ()))?;
    Ok(LazyVec::Ready(p))
}

impl<'de, T: ByKind + Deserialize<'de>, P: Pass<'de>> Visitor<'de> for List<T, P> {
    type Value = Vec<T>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = match self.0 {
            Some(p) => skip_prefix(&mut seq, p)?,
            None => LazyVec::new(cautious_capacity::<T>(seq.size_hint())),
        };
        Self::visit_seq_into(seq, &mut items)?;
        let mut items = items.into_vec();
        if P::FIT {
            items.shrink_to_fit();
        }
        Ok(items)
    }
}

struct Item<'a, 'de, T, P = Outer, S = LazyVec<T>> {
    items: &'a mut S,
    before: &'a mut Option<Before<'de>>,
    of: PhantomData<(T, P)>,
}

const MAX_RETAINED_SCRATCH_ENTRIES: usize = 4096 / size_of::<(Cow<'static, str>, Held<'static>)>();

impl<'de, T: ByKind + Deserialize<'de>, P: Pass<'de>, S: Sink<T>> DeserializeSeed<'de>
    for Item<'_, 'de, T, P, S>
{
    type Value = ();

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        if P::FIT {
            deserializer.deserialize_newtype_struct(T::KEY, self)
        } else {
            deserializer.deserialize_any(self)
        }
    }
}

fn reserve_spill<'de>(buf: &mut Before<'de>, hint: Option<usize>) {
    let want = cautious_capacity::<(Cow<'de, str>, Held<'de>)>(hint.map(|h| h.saturating_add(3)));
    if buf.capacity() < want {
        buf.reserve_exact(want.saturating_sub(buf.len()));
    }
}

#[cold]
#[inline(never)]
fn visit_late_tag_map<'de, T: ByKind, P: Pass<'de>, S: Sink<T>, A: MapAccess<'de>>(
    first: Cow<'de, str>,
    before_slot: &mut Option<Before<'de>>,
    items: &mut S,
    mut map: A,
) -> Result<(), A::Error> {
    let out = (|| {
        let mut slots: [(Cow<'de, str>, Held<'de>); 3] =
            std::array::from_fn(|_| (Cow::Borrowed(""), Held::Null));
        let (mut key, mut n) = (Some(first), 0usize);
        while let Some(k) = key {
            if k == T::KEY {
                let before = if n > 3 {
                    before_slot.as_deref_mut().unwrap_or(&mut [])
                } else {
                    &mut slots[..n]
                };
                let kind = map.next_value_seed(TagSeed::<T::Kind>(PhantomData))?;
                return T::push_of_kind(
                    kind,
                    MapAccessDeserializer::new(Rest::<_, T, P> {
                        before,
                        at: 0,
                        held: false,
                        of: PhantomData,
                        map,
                    }),
                    items,
                    P::FIT,
                );
            }
            let entry = (k, map.next_value_seed(Hold)?);
            if n < 3 {
                slots[n] = entry;
            } else {
                let buf = before_slot.get_or_insert_with(Vec::new);
                if n == 3 {
                    reserve_spill(buf, map.size_hint());
                    buf.extend(slots.iter_mut().map(std::mem::take));
                }
                buf.push(entry);
            }
            n += 1;
            key = map.next_key_seed(KEY)?;
        }
        Err(de::Error::missing_field(T::KEY))
    })();
    if let Some(buf) = before_slot.as_mut() {
        if buf.capacity() > MAX_RETAINED_SCRATCH_ENTRIES {
            *before_slot = None;
        } else {
            buf.clear();
        }
    }
    out
}

#[inline(never)]
pub(crate) fn push_fast_rest<'de, T: ByKind, S: Sink<T>, A: MapAccess<'de>>(
    kind: T::Kind,
    map: A,
    out: &mut S,
) -> Result<(), A::Error> {
    T::push_of_kind(
        kind,
        MapAccessDeserializer::new(FastRest::<_, T, Outer>(map, PhantomData)),
        out,
        false,
    )
}

#[cold]
#[inline(never)]
pub(crate) fn push_late_tag<'de, T: ByKind, S: Sink<T>, A: MapAccess<'de>>(
    first: Cow<'de, str>,
    before: &mut Option<Before<'de>>,
    out: &mut S,
    map: A,
) -> Result<(), A::Error> {
    let res = visit_late_tag_map::<T, Outer, S, A>(first, before, out, map);
    if let Some(buf) = before.as_mut() {
        buf.clear();
    }
    res
}

#[cold]
fn push_seq_with<'de, T: ByKind, P: Pass<'de>, S: Sink<T>, A: SeqAccess<'de>>(
    mut seq: A,
    out: &mut S,
) -> Result<(), A::Error> {
    let kind = seq
        .next_element_seed(TagSeed::<T::Kind>(PhantomData))?
        .ok_or_else(|| de::Error::missing_field(T::KEY))?;
    let mut slot = FirstSlot(None);
    P::push_seq(kind, &mut seq, &mut slot)?;
    if seq.next_element_seed(Checked)?.is_some() {
        return Err(other_kind());
    }
    if let Some(item) = slot.0 {
        out.push(item, P::FIT);
    }
    Ok(())
}

#[cold]
#[inline(never)]
pub(crate) fn push_seq_item<'de, T: ByKind, S: Sink<T>, A: SeqAccess<'de>>(
    seq: A,
    out: &mut S,
) -> Result<(), A::Error> {
    push_seq_with::<T, Outer, S, A>(seq, out)
}

impl<'de, T: ByKind + Deserialize<'de>, P: Pass<'de>, S: Sink<T>> Visitor<'de>
    for Item<'_, 'de, T, P, S>
{
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(T::EXPECTING)
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }

    // Sequence-form items are rare; keeping this arm cold keeps the map fast
    // path inlined, and reading the tag through `TagSeed` avoids adding a
    // second caller to `T::Kind::deserialize` while preserving tag strictness.
    #[cold]
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<(), A::Error> {
        push_seq_with::<T, P, S, A>(seq, self.items)
    }

    #[inline]
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let first = if matches!(T::KEY.as_bytes(), b"role") {
            map.next_key_seed(FirstKey::<true>(T::KEY))?
        } else {
            map.next_key_seed(FirstKey::<false>(T::KEY))?
        };
        match first {
            Some(FirstKeyMatch::Tag) => {}
            Some(FirstKeyMatch::Other(first_key)) => {
                return visit_late_tag_map::<T, P, S, A>(first_key, self.before, self.items, map);
            }
            None => return Err(de::Error::missing_field(T::KEY)),
        }
        let kind = map.next_value_seed(PhantomData::<T::Kind>)?;
        T::push_of_kind(
            kind,
            MapAccessDeserializer::new(FastRest::<_, T, P>(map, PhantomData)),
            self.items,
            P::FIT,
        )
    }
}

enum FirstKeyMatch<'de> {
    Tag,
    Other(Cow<'de, str>),
}

/// Checks whether an item's first key is `T::KEY` without leaving a `Cow` live
/// across the tag-first body.
struct FirstKey<const ROLE: bool>(&'static str);

impl<'de, const ROLE: bool> DeserializeSeed<'de> for FirstKey<ROLE> {
    type Value = FirstKeyMatch<'de>;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<FirstKeyMatch<'de>, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de, const ROLE: bool> Visitor<'de> for FirstKey<ROLE> {
    type Value = FirstKeyMatch<'de>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string key")
    }

    #[inline]
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<FirstKeyMatch<'de>, E> {
        if (ROLE && v == "role") || (!ROLE && v == self.0) {
            Ok(FirstKeyMatch::Tag)
        } else {
            Ok(FirstKeyMatch::Other(Cow::Borrowed(v)))
        }
    }

    #[cold]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<FirstKeyMatch<'de>, E> {
        if (ROLE && v == "role") || (!ROLE && v == self.0) {
            Ok(FirstKeyMatch::Tag)
        } else {
            Ok(FirstKeyMatch::Other(Cow::Owned(v.to_owned())))
        }
    }

    #[cold]
    fn visit_string<E: de::Error>(self, v: String) -> Result<FirstKeyMatch<'de>, E> {
        if (ROLE && v == "role") || (!ROLE && v == self.0) {
            Ok(FirstKeyMatch::Tag)
        } else {
            Ok(FirstKeyMatch::Other(Cow::Owned(v)))
        }
    }
}

/// Rejects a duplicate `T::KEY` and hands every other key straight to `K`
/// without allocating or wrapping in `Cow`.
struct RejectKey<K, T>(K, PhantomData<T>);

impl<'de, K: DeserializeSeed<'de>, T: ByKind> DeserializeSeed<'de> for RejectKey<K, T> {
    type Value = K::Value;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<K::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de, K: DeserializeSeed<'de>, T: ByKind> Visitor<'de> for RejectKey<K, T> {
    type Value = K::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string key")
    }

    #[inline]
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<K::Value, E> {
        if v == T::KEY {
            return Err(de::Error::duplicate_field(T::KEY));
        }
        self.0.deserialize(BorrowedStrDeserializer::new(v))
    }

    #[cold]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<K::Value, E> {
        if v == T::KEY {
            return Err(de::Error::duplicate_field(T::KEY));
        }
        self.0.deserialize(StrDeserializer::new(v))
    }
}

/// Reads a cold-path kind tag without relaxing `deserialize_identifier` and
/// with a distinct `Deserializer` type so `Item::visit_map` keeps its
/// single-caller inline of `T::Kind::deserialize`.
struct TagSeed<K>(PhantomData<K>);

impl<'de, K: Deserialize<'de>> DeserializeSeed<'de> for TagSeed<K> {
    type Value = K;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<K, D::Error> {
        K::deserialize(TagOnly(deserializer))
    }
}

struct TagOnly<D>(D);

impl<'de, D: Deserializer<'de>> Deserializer<'de> for TagOnly<D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(visitor)
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_identifier(Strict(visitor))
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum ignored_any
    }
}

/// A key of an item, borrowed from the body where it holds no escape.
pub(crate) struct Key<T = ()>(PhantomData<T>);

pub(crate) const KEY: Key = Key(PhantomData);

impl<'de, T> DeserializeSeed<'de> for Key<T> {
    type Value = Cow<'de, str>;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de, T> Visitor<'de> for Key<T> {
    type Value = Cow<'de, str>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string key")
    }

    #[inline]
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        Ok(Cow::Borrowed(v))
    }

    #[cold]
    #[inline(never)]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(match v {
            "type" => Cow::Borrowed("type"),
            "role" => Cow::Borrowed("role"),
            _ => Cow::Owned(v.to_owned()),
        })
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(Cow::Owned(v))
    }
}

/// Fast tag-first map pass with no pre-tag buffer; a second kind key is refused.
struct FastRest<A, T, P>(A, PhantomData<(T, P)>);

impl<'de, A: MapAccess<'de>, T: ByKind, P: Pass<'de>> MapAccess<'de> for FastRest<A, T, P> {
    type Error = A::Error;

    #[inline]
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        self.0.next_key_seed(RejectKey::<K, T>(seed, PhantomData))
    }

    #[inline]
    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, A::Error> {
        P::val(&mut self.0, seed)
    }
}

/// A second kind key is refused as the derived read refuses it.
struct Rest<'a, 'de, A, T, P> {
    before: &'a mut [(Cow<'de, str>, Held<'de>)],
    at: usize,
    held: bool,
    of: PhantomData<(T, P)>,
    map: A,
}

impl<'de, A: MapAccess<'de>, T: ByKind, P: Pass<'de>> MapAccess<'de> for Rest<'_, 'de, A, T, P> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        if let Some((key, _)) = self.before.get(self.at) {
            self.held = true;
            return match *key {
                Cow::Borrowed(key) => seed.deserialize(BorrowedStrDeserializer::new(key)),
                Cow::Owned(ref key) => seed.deserialize(StrDeserializer::new(key)),
            }
            .map(Some);
        }
        self.map.next_key_seed(RejectKey::<K, T>(seed, PhantomData))
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, A::Error> {
        if !self.held {
            return P::val(&mut self.map, seed);
        }
        self.held = false;
        let value = self
            .before
            .get_mut(self.at)
            .map(|(_, value)| std::mem::take(value));
        self.at += 1;
        seed.deserialize(Replayed(value.unwrap_or_default(), PhantomData))
    }
}

#[derive(Default)]
pub(crate) enum Held<'de> {
    #[default]
    Null,
    Bool(bool),
    U64(u64),
    I64(i64),
    F64(f64),
    Str(Cow<'de, str>),
    Seq(Vec<Held<'de>>),
    Map(Vec<(Cow<'de, str>, Held<'de>)>),
}

pub(crate) struct Hold;

impl<'de> DeserializeSeed<'de> for Hold {
    type Value = Held<'de>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Held<'de>, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Hold {
    type Value = Held<'de>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Held<'de>, E> {
        Ok(Held::Null)
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Held<'de>, E> {
        Ok(Held::Bool(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Held<'de>, E> {
        Ok(Held::U64(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Held<'de>, E> {
        Ok(Held::I64(v))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Held<'de>, E> {
        Ok(Held::F64(v))
    }

    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Held<'de>, E> {
        Ok(Held::Str(Cow::Borrowed(v)))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Held<'de>, E> {
        Ok(Held::Str(Cow::Owned(v.to_owned())))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Held<'de>, E> {
        Ok(Held::Str(Cow::Owned(v)))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Held<'de>, A::Error> {
        let mut items = Vec::with_capacity(cautious_capacity::<Held<'de>>(seq.size_hint()));
        while let Some(item) = seq.next_element_seed(Hold)? {
            items.push(item);
        }
        Ok(Held::Seq(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Held<'de>, A::Error> {
        let mut entries = Vec::with_capacity(cautious_capacity::<(Cow<'de, str>, Held<'de>)>(
            map.size_hint(),
        ));
        while let Some(key) = map.next_key_seed(KEY)? {
            entries.push((key, map.next_value_seed(Hold)?));
        }
        Ok(Held::Map(entries))
    }
}

/// Each hint takes the kinds the JSON parser takes for it; every other hint and kind is refused,
/// and a refused body is read again by the derived read.
pub(crate) struct Replayed<'de, E>(Held<'de>, PhantomData<E>);

impl<'de, E: de::Error> IntoDeserializer<'de, E> for Held<'de> {
    type Deserializer = Replayed<'de, E>;

    fn into_deserializer(self) -> Replayed<'de, E> {
        Replayed(self, PhantomData)
    }
}

fn other_kind<E: de::Error>() -> E {
    E::custom("a value of another kind")
}

macro_rules! kinds {
    ($($method:ident: $($kind:ident)|+;)*) => {$(
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
            match self.0 {
                $(Held::$kind { .. })|+ => self.deserialize_any(visitor),
                _ => Err(other_kind()),
            }
        }
    )*};
}

macro_rules! refused {
    ($($method:ident)*) => {$(
        fn $method<V: Visitor<'de>>(self, _: V) -> Result<V::Value, E> {
            Err(other_kind())
        }
    )*};
}

impl<'de, E: de::Error> Deserializer<'de> for Replayed<'de, E> {
    type Error = E;

    kinds! {
        deserialize_bool: Bool;
        deserialize_i8: U64 | I64 | F64;
        deserialize_i16: U64 | I64 | F64;
        deserialize_i32: U64 | I64 | F64;
        deserialize_i64: U64 | I64 | F64;
        deserialize_u8: U64 | I64 | F64;
        deserialize_u16: U64 | I64 | F64;
        deserialize_u32: U64 | I64 | F64;
        deserialize_u64: U64 | I64 | F64;
        deserialize_f32: U64 | I64 | F64;
        deserialize_f64: U64 | I64 | F64;
        deserialize_str: Str;
        deserialize_string: Str;
        deserialize_identifier: Str | U64;
        deserialize_seq: Seq;
        deserialize_map: Map;
    }

    refused! {
        deserialize_i128 deserialize_u128 deserialize_char deserialize_bytes
        deserialize_byte_buf
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        match self.0 {
            Held::Null => visitor.visit_unit(),
            Held::Map(ref entries) if entries.is_empty() => visitor.visit_unit(),
            _ => Err(other_kind()),
        }
    }

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        match self.0 {
            Held::Null => visitor.visit_unit(),
            Held::Bool(v) => visitor.visit_bool(v),
            Held::U64(v) => visitor.visit_u64(v),
            Held::I64(v) => visitor.visit_i64(v),
            Held::F64(v) => visitor.visit_f64(v),
            Held::Str(Cow::Borrowed(v)) => visitor.visit_borrowed_str(v),
            Held::Str(Cow::Owned(v)) => visitor.visit_string(v),
            Held::Seq(items) => {
                let mut items = SeqDeserializer::<_, E>::new(items.into_iter());
                let value = visitor.visit_seq(&mut items)?;
                items.end()?;
                Ok(value)
            }
            Held::Map(entries) => {
                let mut entries = MapDeserializer::<_, E>::new(
                    entries.into_iter().map(|(k, v)| (Held::Str(k), v)),
                );
                let value = visitor.visit_map(&mut entries)?;
                entries.end()?;
                Ok(value)
            }
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        match self.0 {
            Held::Null => visitor.visit_none(),
            _ => visitor.visit_some(self),
        }
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        visitor: V,
    ) -> Result<V::Value, E> {
        self.deserialize_unit(visitor)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        mut self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, E> {
        if name == HELD_LOGPROBS_TOKEN {
            return visitor.visit_seq(TwoShot(Some(self.0), false, PhantomData));
        }
        if let (true, Held::Map(entries)) = (matches!(name, "type" | "role"), &mut self.0) {
            if let Some(i) = entries.iter().position(|(k, _)| k == name) {
                if entries[i + 1..].iter().any(|(k, _)| k == name) {
                    return Err(de::Error::duplicate_field(name));
                }
                entries[..=i].rotate_right(usize::from(i > 0));
            }
        }
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_tuple<V: Visitor<'de>>(self, _: usize, _: V) -> Result<V::Value, E> {
        Err(other_kind())
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: usize,
        _: V,
    ) -> Result<V::Value, E> {
        Err(other_kind())
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, E> {
        match self.0 {
            Held::Seq(_) | Held::Map(_) => self.deserialize_any(visitor),
            _ => Err(other_kind()),
        }
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, E> {
        match self.0 {
            Held::Str(Cow::Borrowed(v)) => visitor.visit_enum(BorrowedStrDeserializer::new(v)),
            Held::Str(Cow::Owned(v)) => visitor.visit_enum(v.into_deserializer()),
            Held::Map(entries) if entries.len() == 1 => {
                let mut entries = MapDeserializer::<_, E>::new(
                    entries.into_iter().map(|(k, v)| (Held::Str(k), v)),
                );
                let value = visitor.visit_enum(MapAccessDeserializer::new(&mut entries))?;
                entries.end()?;
                Ok(value)
            }
            _ => Err(other_kind()),
        }
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        visitor.visit_unit()
    }
}

/// Borrowed view of a [`Held`] tree for [`TwoShot`]'s first attempt so a
/// structured variant can be tried without cloning or double-buffering.
pub(crate) struct RefHeld<'a, 'de, E>(&'a Held<'de>, PhantomData<E>);

impl<'a, 'de, E: de::Error> IntoDeserializer<'de, E> for &'a Held<'de> {
    type Deserializer = RefHeld<'a, 'de, E>;

    fn into_deserializer(self) -> Self::Deserializer {
        RefHeld(self, PhantomData)
    }
}

impl<'de, E: de::Error> Deserializer<'de> for RefHeld<'_, 'de, E> {
    type Error = E;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        match self.0 {
            Held::Null => visitor.visit_unit(),
            &Held::Bool(v) => visitor.visit_bool(v),
            &Held::U64(v) => visitor.visit_u64(v),
            &Held::I64(v) => visitor.visit_i64(v),
            &Held::F64(v) => visitor.visit_f64(v),
            &Held::Str(Cow::Borrowed(v)) => visitor.visit_borrowed_str(v),
            Held::Str(Cow::Owned(v)) => visitor.visit_str(v),
            Held::Seq(items) => {
                let mut items = SeqDeserializer::<_, E>::new(items.iter());
                let value = visitor.visit_seq(&mut items)?;
                items.end()?;
                Ok(value)
            }
            Held::Map(entries) => {
                let mut entries =
                    MapDeserializer::<_, E>::new(entries.iter().map(|(k, v)| (k.as_ref(), v)));
                let value = visitor.visit_map(&mut entries)?;
                entries.end()?;
                Ok(value)
            }
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        if matches!(self.0, Held::Null) {
            visitor.visit_none()
        } else {
            visitor.visit_some(self)
        }
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        visitor.visit_unit()
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct newtype_struct seq tuple tuple_struct
        map struct enum identifier
    }
}

const HELD_LOGPROBS_TOKEN: &str = "$kind_read::held_logprobs";

/// Keeps `Option`'s missing-field and sequence-length rules for
/// `Option<ChatLogProbs>` while avoiding double-buffering pre-tag [`Held`].
pub(crate) struct DirectLogProbs(pub(crate) crate::common::ChatLogProbs);

impl<'de> Deserialize<'de> for DirectLogProbs {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_newtype_struct(HELD_LOGPROBS_TOKEN, LogProbsVisitor)
    }
}

pub(crate) trait UnwrapField<T> {
    fn unwrap_field(self) -> T;
}

impl<T> UnwrapField<T> for T {
    fn unwrap_field(self) -> T {
        self
    }
}

impl UnwrapField<Option<crate::common::ChatLogProbs>> for Option<DirectLogProbs> {
    fn unwrap_field(self) -> Option<crate::common::ChatLogProbs> {
        self.map(|v| v.0)
    }
}

/// `ChatLogProbs::Detailed`'s fields and serde attributes, read from a held
/// map; an attribute change on either side must be made on both.
#[derive(Deserialize)]
struct DetailedLogProbs {
    #[serde(default)]
    content: Option<Vec<crate::common::ChatLogProbsContent>>,
    #[serde(default)]
    refusal: Option<Vec<crate::common::ChatLogProbsContent>>,
}

struct LogProbsVisitor;

impl<'de> Visitor<'de> for LogProbsVisitor {
    type Value = DirectLogProbs;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("chat logprobs")
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        crate::common::ChatLogProbs::deserialize(d).map(DirectLogProbs)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        if let Some(d) = seq.next_element::<DetailedLogProbs>()? {
            return Ok(DirectLogProbs(crate::common::ChatLogProbs::Detailed {
                content: d.content,
                refusal: d.refusal,
            }));
        }
        let raw = seq
            .next_element::<serde_json::Value>()?
            .ok_or_else(other_kind)?;
        Ok(DirectLogProbs(crate::common::ChatLogProbs::Raw(raw)))
    }
}

struct TwoShot<'de, E>(Option<Held<'de>>, bool, PhantomData<E>);

impl<'de, E: de::Error> SeqAccess<'de> for TwoShot<'de, E> {
    type Error = E;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, E> {
        let Some(held) = self.0.as_ref() else {
            return Ok(None);
        };
        if !self.1 {
            self.1 = true;
            // `ChatLogProbs::Detailed` is an untagged struct variant, which
            // serde matches only on maps (arrays fall through to `Raw`).
            if !matches!(held, Held::Map(_)) {
                return Ok(None);
            }
            return match seed.deserialize(RefHeld(held, PhantomData::<E>)) {
                Ok(value) => {
                    self.0 = None;
                    Ok(Some(value))
                }
                Err(_) => Ok(None),
            };
        }
        seed.deserialize(Replayed(self.0.take().unwrap_or_default(), PhantomData))
            .map(Some)
    }
}

/// Hands a value on as it is. A value the reader ignores is parsed before it
/// is dropped, as the derived read parses it, where the JSON parser skips it.
pub(crate) struct Strict<T>(pub(crate) T);

impl<'de, T: DeserializeSeed<'de>> DeserializeSeed<'de> for Strict<T> {
    type Value = T::Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<T::Value, D::Error> {
        self.0.deserialize(Strict(deserializer))
    }
}

macro_rules! hints {
    ($($method:ident)*) => {$(
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
            self.0.$method(Strict(visitor))
        }
    )*};
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for Strict<D> {
    type Error = D::Error;

    hints! {
        deserialize_any deserialize_bool deserialize_i8 deserialize_i16 deserialize_i32
        deserialize_i64 deserialize_i128 deserialize_u8 deserialize_u16 deserialize_u32
        deserialize_u64 deserialize_u128 deserialize_f32 deserialize_f64 deserialize_char
        deserialize_str deserialize_string deserialize_bytes deserialize_byte_buf
        deserialize_option deserialize_seq deserialize_map
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(UnitOrEmptyMap)?;
        visitor.visit_unit()
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(StrictIdentifier(Strict(visitor)))
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_unit_struct(name, Strict(visitor))
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_newtype_struct(name, Strict(visitor))
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_tuple(len, Strict(visitor))
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_tuple_struct(name, len, Strict(visitor))
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_struct(name, fields, Strict(visitor))
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(StrictEnum(visitor))
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(Checked)?;
        visitor.visit_unit()
    }

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

macro_rules! visits {
    ($($method:ident: $kind:ty;)*) => {$(
        fn $method<E: de::Error>(self, v: $kind) -> Result<V::Value, E> {
            self.0.$method(v)
        }
    )*};
}

impl<'de, V: Visitor<'de>> Visitor<'de> for Strict<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.expecting(f)
    }

    visits! {
        visit_bool: bool;
        visit_i8: i8;
        visit_i16: i16;
        visit_i32: i32;
        visit_i64: i64;
        visit_i128: i128;
        visit_u8: u8;
        visit_u16: u16;
        visit_u32: u32;
        visit_u64: u64;
        visit_u128: u128;
        visit_f32: f32;
        visit_f64: f64;
        visit_char: char;
        visit_str: &str;
        visit_borrowed_str: &'de str;
        visit_string: String;
        visit_bytes: &[u8];
        visit_borrowed_bytes: &'de [u8];
        visit_byte_buf: Vec<u8>;
    }

    fn visit_none<E: de::Error>(self) -> Result<V::Value, E> {
        self.0.visit_none()
    }

    fn visit_unit<E: de::Error>(self) -> Result<V::Value, E> {
        self.0.visit_unit()
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<V::Value, D::Error> {
        self.0.visit_some(Strict(deserializer))
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<V::Value, D::Error> {
        self.0.visit_newtype_struct(Strict(deserializer))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<V::Value, A::Error> {
        self.0.visit_seq(Strict(seq))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<V::Value, A::Error> {
        self.0.visit_map(Strict(map))
    }

    fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> Result<V::Value, A::Error> {
        self.0.visit_enum(Strict(data))
    }
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for Strict<A> {
    type Error = A::Error;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, A::Error> {
        self.0.next_element_seed(Strict(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for Strict<A> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        self.0.next_key_seed(seed)
    }

    fn next_value_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> Result<T::Value, A::Error> {
        self.0.next_value_seed(Strict(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: EnumAccess<'de>> EnumAccess<'de> for Strict<A> {
    type Error = A::Error;
    type Variant = Strict<A::Variant>;

    fn variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<(T::Value, Self::Variant), A::Error> {
        let (value, variant) = self.0.variant_seed(seed)?;
        Ok((value, Strict(variant)))
    }
}

impl<'de, A: VariantAccess<'de>> VariantAccess<'de> for Strict<A> {
    type Error = A::Error;

    fn unit_variant(self) -> Result<(), A::Error> {
        self.0.unit_variant()
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> Result<T::Value, A::Error> {
        self.0.newtype_variant_seed(Strict(seed))
    }

    fn tuple_variant<V: Visitor<'de>>(self, len: usize, visitor: V) -> Result<V::Value, A::Error> {
        self.0.tuple_variant(len, Strict(visitor))
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, A::Error> {
        self.0.struct_variant(fields, Strict(visitor))
    }
}

/// Accepts string or `u64` identifiers inside an internally tagged variant,
/// matching serde's `ContentDeserializer::deserialize_identifier`.
struct StrictIdentifier<V>(V);

impl<'de, V: Visitor<'de>> Visitor<'de> for StrictIdentifier<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.expecting(f)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<V::Value, E> {
        self.0.visit_str(v)
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<V::Value, E> {
        self.0.visit_u64(v)
    }
}

/// Reads an externally tagged enum from strings or single-entry maps, accepting
/// `{}` beside `null` for a unit variant as serde's `ContentDeserializer` does.
struct StrictEnum<V>(V);

impl<'de, V: Visitor<'de>> Visitor<'de> for StrictEnum<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.expecting(f)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<V::Value, E> {
        self.0.visit_enum(StrDeserializer::new(v))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<V::Value, A::Error> {
        let value = self
            .0
            .visit_enum(MapAccessDeserializer::new(Strict(&mut map)))?;
        if map.next_key::<de::IgnoredAny>()?.is_some() {
            return Err(other_kind());
        }
        Ok(value)
    }
}

/// Accepts `null` or `{}` for a unit variant inside an internally tagged enum.
struct UnitOrEmptyMap;

impl<'de> Visitor<'de> for UnitOrEmptyMap {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("unit")
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        if map.next_key::<de::IgnoredAny>()?.is_some() {
            return Err(de::Error::invalid_type(de::Unexpected::Map, &self));
        }
        Ok(())
    }
}

/// A value that is parsed and dropped.
pub(crate) struct Checked;

impl<'de> DeserializeSeed<'de> for Checked {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Checked {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<(), E> {
        Ok(())
    }

    fn visit_i128<E: de::Error>(self, _: i128) -> Result<(), E> {
        Ok(())
    }

    fn visit_u128<E: de::Error>(self, _: u128) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(Checked)
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(Checked)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Checked)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_key_seed(Checked)?.is_some() {
            map.next_value_seed(Checked)?;
        }
        Ok(())
    }
}

/// Read from the text a list grows by doubling, where the derived read sizes it from its tree.
pub(crate) struct Fitted<T>(pub(crate) PhantomData<T>);

impl<'de, T: Deserialize<'de>> DeserializeSeed<'de> for Fitted<T> {
    type Value = Option<Vec<T>>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_option(self)
    }
}

pub(crate) fn fitted<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<T>>, D::Error> {
    deserializer.deserialize_option(Fitted(PhantomData))
}

pub(crate) fn fitted_vec<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    deserializer
        .deserialize_seq(Fitted(PhantomData))
        .map(Option::unwrap_or_default)
}

impl<'de, T: Deserialize<'de>> Visitor<'de> for Fitted<T> {
    type Value = Option<Vec<T>>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a sequence")
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_seq(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        // A replayed list names its length, the text of a body names none. The
        // hint is a claim of the source: room for a mebibyte of items at most.
        let mut items = Vec::with_capacity(cautious_capacity::<T>(seq.size_hint()));
        while let Some(item) = seq.next_element()? {
            if items.is_empty() {
                items.reserve_exact(1);
            }
            items.push(item);
        }
        items.shrink_to_fit();
        Ok(Some(items))
    }
}

pub(crate) struct MapOnly<T>(pub(crate) T);

impl<'de, D: Deserializer<'de>> Deserializer<'de> for MapOnly<D> {
    type Error = D::Error;

    #[inline]
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(MapOnly(visitor))
    }

    #[inline]
    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

impl<'de, V: Visitor<'de>> Visitor<'de> for MapOnly<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.expecting(f)
    }

    #[inline]
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<V::Value, A::Error> {
        self.0.visit_map(map)
    }
}

/// Wraps an internally tagged enum (`#[serde(tag = "...")]`, optional `rename_all`) for named or
/// single-field tuple variants. Field attributes may not stand behind `cfg_attr` or come from
/// another macro, since either could hide a serde attribute; `Self` in a field type means the
/// per-variant struct. A variant's `#[kind_read(via = <fn>)]` (at most one) skips the generated
/// struct for `<fn>(MapOnly(rest))` (map form only), leaving field parity and [`fitted`] to `<fn>`.
macro_rules! by_kind {
    (@key #[serde(tag = $key:literal $(, rename_all = $rename_all:literal)?)] $($more:tt)*) => { $key };
    (@key #[$($other:tt)*] $($more:tt)*) => { $crate::kind_read::by_kind!(@key $($more)*) };
    (@known #[doc = $doc:literal] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[derive($($derive:tt)*)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde_with::skip_serializing_none] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde(tag = $key:literal $(, rename_all = $rename_all:literal)?)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde(rename_all = $case:literal)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde(rename = $name:literal)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known) => {};
    (@vknown #[doc = $doc:literal] $($more:tt)*) => { $crate::kind_read::by_kind!(@vknown $($more)*); };
    (@vknown #[serde(rename = $name:literal)] $($more:tt)*) => { $crate::kind_read::by_kind!(@vknown $($more)*); };
    (@vknown) => {};
    (@kind [$($kattr:tt)*] [$($variants:tt)*] #[serde(tag = $t:literal, rename_all = $case:literal)] $($more:tt)*) => {
        $crate::kind_read::by_kind!(@kind [$($kattr)* #[serde(rename_all = $case)]] [$($variants)*] $($more)*);
    };
    (@kind [$($kattr:tt)*] [$($variants:tt)*] #[serde(rename_all = $case:literal)] $($more:tt)*) => {
        $crate::kind_read::by_kind!(@kind [$($kattr)* #[serde(rename_all = $case)]] [$($variants)*] $($more)*);
    };
    (@kind [$($kattr:tt)*] [$($variants:tt)*] #[$($other:tt)*] $($more:tt)*) => {
        $crate::kind_read::by_kind!(@kind [$($kattr)*] [$($variants)*] $($more)*);
    };
    (@kind [$($kattr:tt)*] [$($variants:tt)*]) => {
        #[derive(serde::Deserialize)]
        #[serde(variant_identifier)]
        $($kattr)*
        pub(crate) enum __ByKindKind {
            $($variants)*
        }
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[serde $s:tt] $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx [$($done)*] [$($names)*] [$($keep)* #[serde $s]] $($more)*)
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[cfg_attr $($no:tt)*] $($more:tt)*) => {
        compile_error!("by_kind! does not read a field attribute behind cfg_attr")
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[cfg $($no:tt)*] $($more:tt)*) => {
        compile_error!("by_kind! does not read a field behind cfg")
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[$attr:ident $($args:tt)*] $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx [$($done)*] [$($names)*] [$($keep)*] $($more)*)
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[$($no:tt)*] $($more:tt)*) => {
        compile_error!("by_kind! does not read a field attribute whose name it cannot see")
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [] $field:ident : Option<Vec<$item:ty>>, $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx
            [$($done)* #[serde(default, deserialize_with = "crate::kind_read::fitted")] $field: Option<Vec<$item>>,]
            [$($names)* $field] [] $($more)*)
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] $field:ident : Option<ChatLogProbs>, $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx
            [$($done)* $($keep)* $field: Option<crate::kind_read::DirectLogProbs>,]
            [$($names)* $field] [] $($more)*)
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] $field:ident : $fty:ty, $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx [$($done)* $($keep)* $field: $fty,] [$($names)* $field] [] $($more)*)
    };
    (@f ($name:ident $variant:ident $rest:ident $out:ident $fit:ident) [$($done:tt)*] [$($names:ident)*] []) => {{
        #[derive(serde::Deserialize)]
        struct __ByKindFields {
            $($done)*
        }
        let fields = <__ByKindFields as serde::Deserialize>::deserialize($rest)?;
        let out = $crate::kind_read::Sink::ensure_vec($out, $fit);
        $crate::kind_read::Sink::push(out, $name::$variant { $($names: $crate::kind_read::UnwrapField::unwrap_field(fields.$names)),* }, false);
        Ok(())
    }};
    (@v $emeta:tt $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$($vcheck:tt)*] [$($arms:tt)*]
    ) => {
        $crate::kind_read::by_kind!(@emit $emeta $vis $name [$($ev)*] [$($kv)*] [$($vcheck)*] [$($arms)*]);
    };
    (@v $emeta:tt $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$($vcheck:tt)*] [$($arms:tt)*]
        $(#[$($vmeta:tt)*])* $variant:ident { $($body:tt)* } $(, $($more:tt)*)?
    ) => {
        $crate::kind_read::by_kind!(@vm $emeta $vis $name
            [$($ev)*] [$($kv)*] [$($vcheck)*] [$($arms)*]
            $variant { $($body)* } [] [] [$(#[$($vmeta)*])*] [$($($more)*)?]
        );
    };
    (@vm $emeta:tt $vis:vis $name:ident
        $ev:tt $kv:tt $vcheck:tt $arms:tt
        $variant:ident $body:tt [$($kept:tt)*] []
        [#[kind_read(via = $reader:path)] $($rest:tt)*] $more:tt
    ) => {
        $crate::kind_read::by_kind!(@vm $emeta $vis $name
            $ev $kv $vcheck $arms
            $variant $body [$($kept)*] [$reader] [$($rest)*] $more
        );
    };
    (@vm $emeta:tt $vis:vis $name:ident
        $ev:tt $kv:tt $vcheck:tt $arms:tt
        $variant:ident $body:tt [$($kept:tt)*] $via:tt
        [#[$($attr:tt)*] $($rest:tt)*] $more:tt
    ) => {
        $crate::kind_read::by_kind!(@vm $emeta $vis $name
            $ev $kv $vcheck $arms
            $variant $body [$($kept)* #[$($attr)*]] $via [$($rest)*] $more
        );
    };
    (@vm $emeta:tt $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$($vcheck:tt)*] [$($arms:tt)*]
        $variant:ident { $($body:tt)* } [$($kept:tt)*] [$reader:path] [] [$($more:tt)*]
    ) => {
        $crate::kind_read::by_kind!(@v $emeta $vis $name
            [$($ev)* $($kept)* $variant { $($body)* },]
            [$($kv)* $($kept)* $variant,]
            [$($vcheck)* [$($kept)*]]
            [$($arms)* (via $variant $reader)]
            $($more)*
        );
    };
    (@vm $emeta:tt $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$($vcheck:tt)*] [$($arms:tt)*]
        $variant:ident { $($body:tt)* } [$($kept:tt)*] [] [] [$($more:tt)*]
    ) => {
        $crate::kind_read::by_kind!(@v $emeta $vis $name
            [$($ev)* $($kept)* $variant { $($body)* },]
            [$($kv)* $($kept)* $variant,]
            [$($vcheck)* [$($kept)*]]
            [$($arms)* (gen $variant { $($body)* })]
            $($more)*
        );
    };
    (@arm $name:ident $rest:ident $out:ident $fit:ident (via $variant:ident $reader:path)) => {{
        let item = $reader($crate::kind_read::MapOnly($rest))?;
        $crate::kind_read::Sink::push($out, item, $fit);
        Ok(())
    }};
    (@arm $name:ident $rest:ident $out:ident $fit:ident (gen $variant:ident { $($body:tt)* })) => {
        $crate::kind_read::by_kind!(@f ($name $variant $rest $out $fit) [] [] [] $($body)*)
    };
    (@emit [$(#[$($emeta:tt)*])*] $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$([$($vcheck:tt)*])*] [$(($kind:ident $av:ident $($adata:tt)*))*]
    ) => {
        #[derive(serde::Deserialize)]
        $(#[$($emeta)*])*
        $vis enum $name {
            $($ev)*
        }

        const _: () = {
            $crate::kind_read::by_kind!(@known $(#[$($emeta)*])*);
            $( $crate::kind_read::by_kind!(@vknown $($vcheck)*); )*

            // A field's type is named again inside `push_of_kind`, where these items
            // are in scope too: they carry names no type of a caller has.
            $crate::kind_read::by_kind!(@kind [] [$($kv)*] $(#[$($emeta)*])*);

            impl $crate::kind_read::ByKind for $name {
                const KEY: &'static str = $crate::kind_read::by_kind!(@key $(#[$($emeta)*])*);
                const EXPECTING: &'static str = concat!("internally tagged enum ", stringify!($name));
                type Kind = __ByKindKind;

                fn push_of_kind<'de, __D: serde::Deserializer<'de>, __S: $crate::kind_read::Sink<Self>>(
                    kind: __ByKindKind,
                    rest: __D,
                    out: &mut __S,
                    fit: bool,
                ) -> ::std::result::Result<(), __D::Error> {
                    match kind {
                        $( __ByKindKind::$av => $crate::kind_read::by_kind!(@arm $name rest out fit ($kind $av $($adata)*)), )*
                    }
                }
            }
        };
    };
    ($(#[$($emeta:tt)*])* $vis:vis enum $name:ident { $( $(#[$($vmeta:tt)*])* $variant:ident ( $inner:ty ) ),* $(,)? }) => {
        #[derive(serde::Deserialize)] $(#[$($emeta)*])* $vis enum $name { $( $(#[$($vmeta)*])* $variant($inner) ),* }
        const _: () = {
            $crate::kind_read::by_kind!(@known $(#[$($emeta)*])*);
            $( $crate::kind_read::by_kind!(@vknown $(#[$($vmeta)*])*); )*
            $crate::kind_read::by_kind!(@kind [] [$( $(#[$($vmeta)*])* $variant ),*] $(#[$($emeta)*])*);
            impl $crate::kind_read::ByKind for $name {
                const KEY: &'static str = $crate::kind_read::by_kind!(@key $(#[$($emeta)*])*);
                const EXPECTING: &'static str = concat!("internally tagged enum ", stringify!($name));
                type Kind = __ByKindKind;
                fn push_of_kind<'de, __D: serde::Deserializer<'de>, __S: $crate::kind_read::Sink<Self>>(
                    kind: __ByKindKind,
                    rest: __D,
                    out: &mut __S,
                    fit: bool,
                ) -> ::std::result::Result<(), __D::Error> {
                    match kind {
                        $( __ByKindKind::$variant => { let inner = <$inner as serde::Deserialize>::deserialize(rest)?; let out = $crate::kind_read::Sink::ensure_vec(out, fit); $crate::kind_read::Sink::push(out, $name::$variant(inner), false); Ok(()) } )*
                    }
                }
            }
        };
    };
    (
        $(#[$($emeta:tt)*])*
        $vis:vis enum $name:ident {
            $($variants:tt)*
        }
    ) => {
        $crate::kind_read::by_kind!(@v [$(#[$($emeta)*])*] $vis $name [] [] [] [] $($variants)*);
    };
}
pub(crate) use by_kind;

#[cfg(all(test, feature = "axum"))]
mod tests {
    use super::direct;
    use crate::chat::ChatCompletionRequest;

    /// The texts of two refusals may differ in place: the parse that words a refusal for a client
    /// runs the derived road.
    #[test]
    fn a_message_is_read_as_the_derive_reads_it() {
        let good = [
            r#"{"role":"user","content":[{"type":"nothing"}]}"#,
            r#"{"role":"system","content":"x","tools":7}"#,
            r#"{"role":"\u0075ser","content":"an escaped role"}"#,
            r#"{ "role" : "user" , "content" : "spaces" }"#,
            r#"{"role":"user","content":"x","zz":1,"zz":2}"#,
            r#"{"role":"user","content":"x","tools":[{"type":"function"}]}"#,
            r#"{"role":"assistant","content":"a","reasoning":"why","reasoning_content":"why"}"#,
            r#"{"role":"assistant","content":null,"audio":{"id":"a1"},"function_call":{"name":"f","arguments":"{}"},"tools":{"k":1}}"#,
            r#"{"role":"developer","content":"rules","name":"d","zz":null}"#,
            r#"{"role":"tool","content":[{"type":"text","text":"part"}],"tool_call_id":"c1","extra":true}"#,
            r#"{"role":"system","content":"be brief"}"#,
            r#"{"role":"system"}"#,
            r#"{"role":"system","name":null,"content":"x","partial":true,"zz":[1,{"a":2}]}"#,
            r#"{"role":"user","content":"hello \"there\"\n"}"#,
            r#"{"content":"role last","role":"user"}"#,
            r#"{"tools":7,"role":"system","content":"x"}"#,
            r#"{"tools":[{"type":"function"}],"role":"user","content":"x"}"#,
            r#"{"reasoning":"why","reasoning_content":"why","role":"assistant","content":"a"}"#,
            r#"{"audio":{"id":"a1"},"content":null,"role":"assistant"}"#,
            r#"{"name":"n","role":"user","content":"role in the middle"}"#,
            r#"{"\u0072ole":"user","content":"an escaped key"}"#,
            r#"{"content":"x","\u006eame":"n","role":"user"}"#,
            r#"{"content":[{"type":"text","text":"a part"}],"name":"n","role":"user"}"#,
            r#"{"content":null,"refusal":null,"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}"#,
            r#"{"zz":{"a":[1,{"b":null}]},"content":"x","role":"tool","tool_call_id":"c1"}"#,
            r#"{"partial":true,"zz":1.5,"content":"x","role":"assistant"}"#,
            r#"{"function_call":{"name":"f","arguments":"{}"},"content":null,"role":"assistant"}"#,
            r#"{"content":"a \"quoted\" text","refusal":"no","role":"assistant"}"#,
            r#"{"role":"user","content":[{"type":"text","text":"a part"}],"name":"n"}"#,
            r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}],"reasoning_content":"why","other":1.5}"#,
            r#"{"role":"assistant","content":"answer","refusal":null,"name":"a"}"#,
            r#"{"role":"assistant"}"#,
            r#"{"role":"tool","content":"result","tool_call_id":"c1"}"#,
            r#"{"tool_call_id":"c1","content":"result","role":"tool"}"#,
            r#"{"role":"function","content":null,"name":"f"}"#,
            r#"{"role":"developer","content":"rules"}"#,
            r#"{"role":"root","content":"r","name":null}"#,
            r#"{"role":"assistant","tool_calls":null}"#,
            r#"{"tool_calls":[],"role":"assistant"}"#,
            r#"{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"},"zz":1}]}"#,
            r#"{"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}],"content":null,"role":"assistant"}"#,
            r#"["tool","result","c1"]"#,
            r#"["function","text","f"]"#,
            r#"["root","r","n"]"#,
            r#"{"role":"system","content":"x","tools":[{"type":"function","function":{"name":"f"}}],"zz":1}"#,
            r#"{"tools":[{"type":"function","function":{"name":"f"}}],"role":"system","content":"x"}"#,
            r#"{"role":"system","content":"x","tools":null}"#,
            r#"{"role":"user","content":"x","tools":null,"zz":1}"#,
            r#"{"role":"developer","content":"rules","tools":[{"type":"function","function":{"name":"f"}}]}"#,
            r#"{"tools":7,"role":"developer","content":"rules"}"#,
            r#"{"role":"developer","content":"rules","tools":null}"#,
            r#"{"role":"assistant","reasoning_content":"why"}"#,
            r#"{"role":"assistant","reasoning":"why"}"#,
            r#"{"role":"assistant","reasoning_content":"","reasoning":"why"}"#,
            r#"{"role":"assistant","reasoning_content":"why","reasoning":""}"#,
            r#"{"role":"assistant","reasoning_content":null,"reasoning":"why"}"#,
            r#"{"role":"assistant","reasoning_content":"why","reasoning":null}"#,
            r#"{"role":"assistant","reasoning_content":"","reasoning":""}"#,
            r#"{"role":"assistant","reasoning_content":null,"reasoning":null,"tools":null}"#,
            r#"{"reasoning_content":"why","tools":{"k":1},"zz":2,"role":"assistant","content":"a"}"#,
        ];
        let bad = [
            r#"{"role":"nobody","content":"x"}"#,
            r#"{"content":"x","role":"nobody"}"#,
            r#"{"content":"x"}"#,
            r"{}",
            r#"{"role":1,"content":"x"}"#,
            r#"{"role":null,"content":"x"}"#,
            r#"{"role":"user"}"#,
            r#"{"role":"user","content":5}"#,
            r#"{"role":"user","content":"a","content":"b"}"#,
            r#"{"role":"user","role":"user","content":"x"}"#,
            r#"{"role":"user","content":"x","role":"user"}"#,
            r#"{"content":"x","role":"user","role":"user"}"#,
            r#"{"content":"a","content":"b","role":"user"}"#,
            r#"{"content":5,"role":"user"}"#,
            r#"{"content":"x" "role":"user"}"#,
            r#"{"tool_calls":"none","role":"assistant"}"#,
            r#"{"audio":{},"content":null,"role":"assistant"}"#,
            r#"{"name":5,"content":"x","role":"user"}"#,
            r#"{"role":"tool","content":"x"}"#,
            r#"{"role":"tool","content":"x","tool_call_id":7}"#,
            r#"{"role":"function","content":"x"}"#,
            r#"{"role":"assistant","tool_calls":"none"}"#,
            r#"{"role":"assistant","audio":{}}"#,
            r#"{"role":"user","content":"x""#,
            r#""user""#,
            r"7",
            r#"["nobody","x"]"#,
            r#"["user","x"]"#,
            r"[]",
            r"null",
            r#"{"role":"assistant","reasoning":"a","reasoning_content":"b"}"#,
            r#"{"reasoning":"a","reasoning_content":"b","role":"assistant"}"#,
            r#"{"role":"tool","content":"a","content":"b","tool_call_id":"c"}"#,
            r#"{"role":"user","content":"x","name":5}"#,
            r#"{"role":"assistant","tool_calls":[{}]}"#,
            r#"["tool","result"]"#,
            r#"["tool","result","c1","more"]"#,
            r#"{"role":"user","content":"x",}"#,
            r#"{"role":"user" "content":"x"}"#,
            r#"{"role":"us\u0000er","content":"x"}"#,
            r#"{"role":"tool","content":"x","tool_call_id":"c1","zz":"\udc00"}"#,
            r#"{"role":"assistant","tool_calls":{"a":1}}"#,
            r#"{"role":"assistant","tool_calls":[],"tool_calls":[]}"#,
            r#"{"tool_calls":5,"role":"assistant"}"#,
            r#"{"tool_calls":[7],"role":"assistant"}"#,
            r#"{"role":"system","content":"x","tools":1,"tools":2}"#,
            r#"{"role":"user","content":"x","tools":1,"tools":2}"#,
            r#"{"role":"user","content":"x","tools":null,"tools":1}"#,
            r#"{"role":"developer","content":"x","tools":1,"tools":2}"#,
            r#"{"role":"assistant","tools":1,"tools":2}"#,
            r#"{"role":"assistant","reasoning_content":"a","reasoning_content":"a"}"#,
            r#"{"role":"assistant","reasoning_content":null,"reasoning_content":"a"}"#,
            r#"{"role":"assistant","reasoning":"a","reasoning":"a"}"#,
            r#"{"role":"assistant","reasoning_content":5}"#,
            r#"{"role":"assistant","reasoning":5}"#,
            r#"{"role":"user","content":"x","zz":"\udc00"}"#,
            r#"{"role":"system","content":"x","zz":"\udc00"}"#,
            r#"{"role":"assistant","content":"x","zz":"\udc00"}"#,
            r#"["system","x"]"#,
            r#"["system","hi",null]"#,
            r#"["system","hi",null,null]"#,
            r#"["system","",null,[{"type":"function","function":{"name":"f"}}]]"#,
            r#"["user","hi",null,null]"#,
            r#"["assistant","x"]"#,
            r#"["assistant","hi",null,null,null,null]"#,
            r#"["assistant","hi",null,null,null,null,null,null,null,null]"#,
            r#"["developer","x"]"#,
            r#"["developer","hi",null]"#,
            r#"["developer","hi",null,null]"#,
            r#"{"role":"assistant","content":"a","content":"b"}"#,
            r#"{"role":"assistant","refusal":"a","refusal":null}"#,
            r#"{"name":"a","role":"assistant","name":"b"}"#,
            r#"{"role":"assistant","audio":{"id":"a"},"audio":{"id":"b"}}"#,
            r#"{"function_call":{"name":"f","arguments":"{}"},"role":"assistant","function_call":null}"#,
        ];
        let read = |message: &str, direct_road: bool| {
            let body = format!(
                r#"{{"model":"m","messages":[{message},{{"role":"user","content":"end"}}]}}"#
            );
            let parse = || serde_json::from_str::<ChatCompletionRequest>(&body);
            let parsed = if direct_road {
                direct::<ChatCompletionRequest, _>(parse)
            } else {
                parse()
            };
            parsed
                .map(|request| format!("{:?}", request.messages))
                .map_err(|e| e.to_string())
        };
        let mut misplaced = Vec::new();
        for message in good {
            let (direct, derived) = (read(message, true), read(message, false));
            if derived.is_err() {
                misplaced.push(format!("the derive refuses {message}: {derived:?}"));
            }
            assert_eq!(direct, derived, "{message}");
        }
        for message in bad {
            let (direct, derived) = (read(message, true), read(message, false));
            if derived.is_ok() {
                misplaced.push(format!("the derive accepts {message}"));
            }
            assert_eq!(direct.is_ok(), derived.is_ok(), "{message}");
        }
        assert!(misplaced.is_empty(), "in the wrong list: {misplaced:#?}");
    }

    /// `InputContentBlock` variants and malformed shapes, read by both roads:
    /// the same serialized value or a refusal by both. Refusals for clients
    /// are worded by the derived road when `ValidatedJson` retries outside
    /// [`direct`].
    #[test]
    fn a_messages_content_block_is_read_as_the_derive_reads_it() {
        use crate::messages::CreateMessageRequest;

        let good = [
            // text: leading, middle, trailing type, escapes, spaces, ignored keys, cache_control, citations
            r#"{"type":"text","text":"hello"}"#,
            r#"{"text":"type last","type":"text"}"#,
            r#"{ "type" : "text" , "text" : "spaces" }"#,
            r#"{"type":"\u0074ext","text":"escaped value"}"#,
            r#"{"\u0074ype":"text","text":"escaped tag key"}"#,
            r#"{"\u0074ext":"escaped key","type":"text"}"#,
            r#"{"type":"text","text":"x","zz":1,"zz":2}"#,
            r#"{"zz":{"a":[1,{"b":null}]},"text":"x","type":"text"}"#,
            r#"{"cache_control":{"type":"ephemeral"},"text":"cached","type":"text"}"#,
            r#"{"type":"text","text":"numeric nested cache","cache_control":{"type":0}}"#,
            r#"{"cache_control":{"type":0},"text":"numeric nested cache sorted","type":"text"}"#,
            r#"{"type":"image","source":{"type":1,"url":"https://example.com/a.png"}}"#,
            r#"{"type":"document","source":{"type":1,"data":"plain"}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":{"type":0}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":{"type":1,"tool_id":"t1"}}"#,
            r#"{"type":"text","text":"cited","citations":[{"type":"char_location","cited_text":"c","document_index":0,"document_title":null,"start_char_index":0,"end_char_index":1}]}"#,
            r#"{"citations":[{"cited_text":"c","document_index":0,"document_title":"doc","end_page_number":2,"start_page_number":1,"type":"page_location"}],"text":"cited","type":"text"}"#,
            // image: base64, url, file
            r#"{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}}"#,
            r#"{"source":{"type":"url","url":"https://example.com/a.png"},"type":"image"}"#,
            r#"{"cache_control":null,"source":{"file_id":"file_1","type":"file"},"type":"image"}"#,
            // document: base64, text, url, file, string content, nested InputContentBlock array
            r#"{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"AA=="},"title":"t","context":"c","citations":{"enabled":true}}"#,
            r#"{"citations":{"enabled":false},"context":"c","source":{"data":"plain","type":"text"},"title":"t","type":"document"}"#,
            r#"{"type":"document","source":{"type":"url","url":"https://example.com/a.pdf"}}"#,
            r#"{"type":"document","source":{"type":"file","file_id":"file_2"}}"#,
            r#"{"type":"document","source":{"type":"content","content":"doc text"}}"#,
            r#"{"type":"document","source":{"type":"content","content":[{"type":"text","text":"nested"},{"text":"nested last","type":"text"}]}}"#,
            r#"{"source":{"content":[{"text":"nested sorted","type":"text"}],"type":"content"},"type":"document"}"#,
            // tool_use, server_tool_use, mcp_tool_use
            r#"{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"location":"Boston","n":1,"neg":-2,"f":1.5,"ok":true,"nil":null,"arr":[1,{"k":"v"}]}}"#,
            r#"{"id":"toolu_1","input":{"a":1,"a":2},"name":"get_weather","type":"tool_use"}"#,
            r#"{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"weather"}}"#,
            r#"{"id":"srvtoolu_1","input":{},"name":"web_search","type":"server_tool_use"}"#,
            r#"{"type":"mcp_tool_use","id":"mcptoolu_1","name":"list","server_name":"srv","input":{"k":"v"}}"#,
            r#"{"id":"mcptoolu_1","input":{},"name":"list","server_name":"srv","type":"mcp_tool_use"}"#,
            // tool_result, mcp_tool_result
            r#"{"type":"tool_result","tool_use_id":"toolu_1","content":"ok","is_error":false}"#,
            r#"{"content":[{"type":"text","text":"r"},{"type":"tool_reference","tool_name":"calc"}],"is_error":true,"tool_use_id":"toolu_1","type":"tool_result"}"#,
            r#"{"type":"tool_result","tool_use_id":"toolu_1"}"#,
            r#"{"content":null,"type":"tool_result","tool_use_id":"toolu_1"}"#,
            r#"{"type":"mcp_tool_result","tool_use_id":"mcptoolu_1","content":"ok"}"#,
            r#"{"content":[{"type":"text","text":"m"}],"is_error":false,"tool_use_id":"mcptoolu_1","type":"mcp_tool_result"}"#,
            // thinking, redacted_thinking
            r#"{"type":"thinking","thinking":"step 1","signature":"sig"}"#,
            r#"{"thinking":"no sig","type":"thinking"}"#,
            r#"{"signature":null,"thinking":"null sig","type":"thinking"}"#,
            r#"{"type":"thinking","thinking":"null sig after","signature":null}"#,
            r#"{"type":"redacted_thinking","data":"enc"}"#,
            r#"{"data":"enc","type":"redacted_thinking"}"#,
            // search_result
            r#"{"type":"search_result","source":"https://example.com","title":"T","content":[{"type":"text","text":"body"}]}"#,
            r#"{"content":[{"text":"body","type":"text"}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"content":[{"text":"body","type":"\u0074ext"}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"content":[{"text":"body","type":{"text":null}}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"content":[{"text":"untyped"}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            // web_search_tool_result, tool_search_tool_result
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":[{"type":"web_search_result","title":"T","url":"https://example.com","encrypted_content":"e","page_age":null}]}"#,
            r#"{"content":{"error_code":"unavailable","type":"web_search_tool_result_error"},"tool_use_id":"s1","type":"web_search_tool_result"}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_search_result","tool_references":[{"type":"tool_reference","tool_name":"f","cache_control":{"type":"ephemeral"}}]}}"#,
            r#"{"content":{"error_code":"too_many_requests","error_message":"slow down","type":"tool_search_tool_result_error"},"tool_use_id":"s2","type":"tool_search_tool_result"}"#,
            // server tool results (all four variants + caller shapes)
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":{"url":"https://example.com"},"caller":{"type":"direct"}}"#,
            r#"{"caller":{"tool_id":"t1","type":"code_execution_20250825"},"content":"ok","tool_use_id":"s3","type":"web_fetch_tool_result"}"#,
            r#"{"caller":{"extra":1,"type":"future_caller"},"content":null,"tool_use_id":"s3","type":"code_execution_tool_result"}"#,
            r#"{"caller":null,"content":[1,2],"tool_use_id":"s4","type":"bash_code_execution_tool_result"}"#,
            r#"{"type":"text_editor_code_execution_tool_result","tool_use_id":"s5","content":"done"}"#,
            // container_upload
            r#"{"type":"container_upload","file_id":"file_3"}"#,
            r#"{"cache_control":{"type":"ephemeral"},"file_id":"file_3","type":"container_upload"}"#,
            // sequence form read directly through Item::visit_seq
            r#"["text","seq text",null,null]"#,
            r#"["tool_reference","tool_reference","get_weather",null,null]"#,
            // adversarial ToolUseCaller / DocumentSource / ToolSearch / WebSearch shapes
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":{"a":1,"type":"code_execution_20250825","tool_id":"t1"}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":{"type":"code_execution_20250825"}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":42}"#,
            r#"{"type":"document","source":{"url":123,"type":"text","data":"hello"}}"#,
            r#"{"type":"document","source":{"content":[123],"type":"text","data":"hello"}}"#,
            r#"{"type":"document","source":{"content":[{"bad":1}],"type":"url","url":"https://example.com/a.pdf"}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_search_result","error_code":"bad","tool_references":[]}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":"bad","error_code":"unavailable"}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_search_result","tool_references":[["tool_reference","a","details",null]]}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":[123],"error_code":"unavailable"}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":[{"type":"tool_reference"}],"error_code":"unavailable"}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":[{"type":"tool_reference","tool_name":"a"},{"type":"tool_reference"},{"type":"tool_reference","tool_name":"b"}],"error_code":"unavailable","error_message":"down"}}"#,
            r#"{"type":"document","source":["base64","application/pdf","AA=="]}"#,
            r#"{"type":"document","source":["text","hello"]}"#,
            r#"{"type":"document","source":["url","https://example.com/a.pdf"]}"#,
            r#"{"type":"document","source":["file","file_2"]}"#,
            r#"{"type":"document","source":["content","doc text"]}"#,
            r#"{"type":"document","source":[1,"plain"]}"#,
            r#"{"source":["content",[{"source":["content",[{"text":"leaf","type":"text"}]],"type":"document"}]],"type":"document"}"#,
            r#"{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"ok"},{"text":"late","type":"text"},{"type":"tool_reference","tool_name":"get_weather"},{"type":"document","source":{"content":[{"type":"tool_result","tool_use_id":"t2","content":[{"type":"text","text":"leaf"}]}],"type":"content"}}]}"#,
            r#"{"content":[{"source":{"content":[{"content":[{"text":"leaf","type":"text"}],"tool_use_id":"t2","type":"tool_result"}],"type":"content"},"type":"document"}],"tool_use_id":"t1","type":"tool_result"}"#,
            r#"{"type":"mcp_tool_result","tool_use_id":"m1","content":[{"type":"document","source":{"content":[{"type":"mcp_tool_result","tool_use_id":"m2","content":[{"type":"text","text":"leaf"}]}],"type":"content"}}]}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":["direct"]}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":["code_execution_20250825","t1"]}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":[1,"x",{"a":2}]}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":["web_search_tool_result_error","unavailable"]}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":{"type":"web_search_tool_result_error","error_code":{"unavailable":null}}}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":["web_search_tool_result_error",{"unavailable":null}]}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","error_code":{"unavailable":null}}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":{"type":"future_caller","a":1,"a":2,"a":3}}"#,
            r#"{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a","cache_control":{"type":0}},{"type":"document","source":{"type":1,"data":"plain"}}]}"#,
            r#"{"text":"ok","type":"text","extra":[0,0,0]}"#,
            r#"["document",{"type":"text","data":"ok","extra":[0,0,0]},null,null,null,null]"#,
        ];
        let bad = [
            r#"{"type":"unknown","text":"x"}"#,
            r#"{"text":"ok","type":"text","extra":1e400}"#,
            r#"{"text":"ok","type":"text","extra":"\udc00"}"#,
            r#"["document",{"type":"text","data":"ok","extra":1e400},null,null,null,null]"#,
            r#"{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a","extra":1e400}]}"#,
            r#"{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a","extra":"\udc00"}]}"#,
            r#"{"text":"x","type":"unknown"}"#,
            r#"{"text":"x"}"#,
            r"{}",
            r#"{"type":0,"text":"x"}"#,
            r#"{"type":1,"text":"x"}"#,
            r#"{"type":null,"text":"x"}"#,
            r#"{"type":{},"text":"x"}"#,
            r#"{"type":"text"}"#,
            r#"{"type":"text","text":5}"#,
            r#"{"text":5,"type":"text"}"#,
            r#"{"type":"text","text":"a","text":"b"}"#,
            r#"{"text":"a","text":"b","type":"text"}"#,
            r#"{"text":"a","type":"text","text":"b"}"#,
            r#"{"type":"text","type":"text","text":"x"}"#,
            r#"{"type":"text","text":"x","type":"text"}"#,
            r#"{"text":"x","type":"text","type":"text"}"#,
            r#"{"type":"tool_use","id":"1","name":"f"}"#,
            r#"{"type":"tool_result"}"#,
            r#"{"type":"image","source":{"type":"unknown"}}"#,
            r#"{"type":"tool_reference","tool_name":"get_weather"}"#,
            r#"{"type":"text","text":"x","zz":"\udc00"}"#,
            r#"{"zz":"\udc00","text":"x","type":"text"}"#,
            r#"{"type":"document","source":{"type":"content","content":[{"type":"unknown"}]}}"#,
            r#"{"content":[{"text":"body","type":{"text":null,"extra":1}}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"content":[{"text":"body","type":{}}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"type":"text","text":"x""#,
            r#"{"type":"text","text":"x",}"#,
            r#"{"text":"x" "type":"text"}"#,
            r#""text""#,
            r"7",
            r"true",
            r"null",
            r"[]",
            r#"["unknown","x"]"#,
            r#"["text"]"#,
            r#"["text","hello",null]"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":{"type":"web_search_tool_result_error","error_code":{"unavailable":{}}}}"#,
            r#"{"content":{"error_code":{"unavailable":{}},"type":"web_search_tool_result_error"},"tool_use_id":"s1","type":"web_search_tool_result"}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":["web_search_tool_result_error",{"unavailable":{}}]}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":["web_search_tool_result_error","unavailable","extra"]}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":{"type":"web_search_tool_result_error","error_code":{"unavailable":null,"extra":null}}}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":{"type":"web_search_tool_result_error","error_code":{}}}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":{"type":"web_search_tool_result_error","error_code":0}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","error_code":{"unavailable":{}}}}"#,
            r#"{"content":{"error_code":{"unavailable":{}},"type":"tool_search_tool_result_error"},"tool_use_id":"s2","type":"tool_search_tool_result"}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","error_code":{"unavailable":null,"extra":null}}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","error_code":{}}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","error_code":0}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":[{"type":"tool_reference","tool_name":"a"},{"type":"tool_reference"},"\udc00"],"error_code":"unavailable"}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":[["tool_reference","a",null,null,"extra","\udc00"]],"error_code":"unavailable"}}"#,
            r#"{"type":"document","source":[]}"#,
            r#"{"type":"document","source":["unknown","x"]}"#,
            r#"{"type":"document","source":["base64","application/pdf"]}"#,
            r#"{"type":"document","source":["base64","application/pdf","AA==","extra"]}"#,
            r#"{"type":"document","source":["text","hello","\udc00"]}"#,
            r#"{"type":"document","source":["content","doc text","extra"]}"#,
            r#"{"type":"tool_result","tool_use_id":"t1","content":[{"type":"unknown"}]}"#,
            r#"{"type":"tool_result","tool_use_id":"t1","content":[{"text":"a","type":"text","type":"text"}]}"#,
        ];
        let read = |block: &str, direct_road: bool| {
            let body = format!(
                r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":[{block},{{"type":"text","text":"end"}}]}}]}}"#
            );
            let parse = || serde_json::from_str::<CreateMessageRequest>(&body);
            let parsed = if direct_road {
                direct::<CreateMessageRequest, _>(parse)
            } else {
                parse()
            };
            parsed
                .map(|request| serde_json::to_value(&request).expect("request serializes"))
                .map_err(|e| e.to_string())
        };
        for cache in [
            r#"{"ttl":"2h","type":"ephemeral"}"#,
            r#"{"type":"ephemeral","ttl":"2h"}"#,
            r#"{"ttl":"5m","ttl":"1h","type":"ephemeral"}"#,
            r#"{"ttl":"1h","type":"ephemeral"}"#,
            r#"{"type":"ephemeral","ttl":"1h"}"#,
        ] {
            let block = r#"{"type":"tool_search_tool_result","tool_use_id":"t","content":{"type":"tool_search_tool_search_result","tool_references":[{"type":"tool_reference","tool_name":"f","cache_control":CACHE}]}}"#.replace("CACHE",cache);
            assert_eq!(read(&block, true).ok(), read(&block, false).ok(), "{cache}");
        }
        let mut misplaced = Vec::new();
        for block in good {
            let (direct, derived) = (read(block, true), read(block, false));
            if derived.is_err() {
                misplaced.push(format!("the derive refuses {block}: {derived:?}"));
            }
            assert_eq!(direct, derived, "{block}");
        }
        for block in bad {
            let (direct, derived) = (read(block, true), read(block, false));
            if derived.is_ok() {
                misplaced.push(format!("the derive accepts {block}"));
            }
            assert_eq!(direct.is_ok(), derived.is_ok(), "{block}");
        }
        assert!(misplaced.is_empty(), "in the wrong list: {misplaced:#?}");

        let drained_body = r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":[{"type":"tool_reference","tool_name":"a"},{"type":"tool_reference"},{"type":"tool_reference","tool_name":"b"}],"error_code":"unavailable","error_message":"down"}}]}]}"#;
        let drained = direct::<CreateMessageRequest, _>(|| {
            serde_json::from_str::<CreateMessageRequest>(drained_body)
        })
        .expect("draining valid-invalid-valid tool_references preserves error fallback");
        assert!(matches!(
            &drained.messages[0].content,
            crate::messages::InputContent::Blocks(blocks)
                if matches!(
                    blocks.as_slice(),
                    [crate::messages::InputContentBlock::ToolSearchToolResult(
                        crate::messages::ToolSearchToolResultBlock {
                            content: crate::messages::ToolSearchToolResultContent::Error(
                                crate::messages::ToolSearchToolResultError {
                                    error_type,
                                    error_code: crate::messages::ToolSearchToolResultErrorCode::Unavailable,
                                    error_message: Some(msg),
                                }
                            ),
                            ..
                        }
                    )] if error_type == "tool_search_tool_result_error" && msg == "down"
                )
        ));

        let pos_body = r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_search_result","tool_references":[["tool_reference","a","details",null]]}}]}]}"#;
        let pos = direct::<CreateMessageRequest, _>(|| {
            serde_json::from_str::<CreateMessageRequest>(pos_body)
        })
        .expect("positional tool_references reads directly into Results");
        assert!(matches!(
            &pos.messages[0].content,
            crate::messages::InputContent::Blocks(blocks)
                if matches!(
                    blocks.as_slice(),
                    [crate::messages::InputContentBlock::ToolSearchToolResult(
                        crate::messages::ToolSearchToolResultBlock {
                            content: crate::messages::ToolSearchToolResultContent::Results(
                                crate::messages::ToolSearchResultContent { tool_references, .. }
                            ),
                            ..
                        }
                    )] if matches!(
                        tool_references.as_slice(),
                        [crate::messages::ToolReferenceBlock {
                            tool_name,
                            description: Some(desc),
                            ..
                        }] if tool_name == "a" && desc == "details"
                    )
                )
        ));
    }

    /// Through `ValidatedJson`, accepted and refused `InputContentBlock` bodies
    /// produce the same answer under `application/json` (the direct road) as
    /// under `application/vnd.api+json` (the derived road): same serialized
    /// value when accepted, same status, `RejectionCode`, error type, code,
    /// param and message when refused.
    #[tokio::test]
    async fn a_messages_entry_check_answer_matches_the_derived_read() {
        use axum::{
            body::{to_bytes, Body},
            extract::FromRequest,
            http::{Request, StatusCode},
        };
        use serde_json::Value;

        use crate::{
            messages::CreateMessageRequest,
            validated::{RejectionCode, ValidatedJson},
        };

        async fn extract(
            content_type: &str,
            body: Vec<u8>,
        ) -> Result<Value, (StatusCode, Option<RejectionCode>, Value)> {
            let req = Request::builder()
                .method("POST")
                .header("content-type", content_type)
                .body(Body::from(body))
                .expect("request builds");
            match ValidatedJson::<CreateMessageRequest>::from_request(req, &()).await {
                Ok(ValidatedJson(parsed)) => Ok(serde_json::to_value(&parsed).expect("serializes")),
                Err(resp) => {
                    let status = resp.status();
                    let code = resp.extensions().get::<RejectionCode>().cloned();
                    let bytes = to_bytes(resp.into_body(), usize::MAX)
                        .await
                        .expect("refusal body reads");
                    let envelope: Value =
                        serde_json::from_slice(&bytes).expect("refusal is JSON envelope");
                    Err((status, code, envelope))
                }
            }
        }

        let accepted = [
            r#"{"type":"text","text":"hello"}"#,
            r#"{"cache_control":{"type":"ephemeral"},"text":"sorted","type":"text"}"#,
            r#"{"\u0074ype":"text","\u0074ext":"escaped"}"#,
            // Derived ContentDeserializer accepts a numeric variant index on nested
            // internally tagged enums; the direct road accepts it in one pass too.
            r#"{"type":"text","text":"numeric nested tag","cache_control":{"type":0}}"#,
            r#"{"cache_control":{"type":0},"text":"numeric nested tag sorted","type":"text"}"#,
            r#"{"type":"image","source":{"type":1,"url":"https://example.com/a.png"}}"#,
        ];
        for block in accepted {
            let body = format!(
                r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":[{block}]}}]}}"#
            )
            .into_bytes();
            let direct = extract("application/json", body.clone()).await;
            let derived = extract("application/vnd.api+json", body).await;
            assert!(direct.is_ok(), "expected accepted: {block}: {direct:?}");
            assert_eq!(direct, derived, "{block}");
        }

        // Non-UTF-8 byte inside an ignored field falls back to the derived read.
        let non_utf8 = b"{\"model\":\"m\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"ok\",\"extra\":\"\xff\"}]}]}".to_vec();
        let direct = extract("application/json", non_utf8.clone()).await;
        let derived = extract("application/vnd.api+json", non_utf8).await;
        assert_eq!(direct, derived, "non-UTF-8 ignored field");

        let refused = [
            r#"{"text":"missing type"}"#,
            r#"{"type":"bogus","text":"x"}"#,
            r#"{"type":1,"text":"x"}"#,
            r#"{"type":"text","type":"text","text":"x"}"#,
            r#"{"type":"text"}"#,
            r#"{"type":"text","text":5}"#,
            r#"{"text":5,"type":"text"}"#,
            r#"{"text":"a","text":"b","type":"text"}"#,
            r#"{"type":"text","text":"x","zz":"\udc00"}"#,
            r#"{"type":"tool_reference","tool_name":"get_weather"}"#,
            r#"{"type":"document","source":{"type":"content","content":[{"type":"bogus"}]}}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":{"type":"web_search_tool_result_error","error_code":{"unavailable":{}}}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","error_code":{"unavailable":{}}}}"#,
            r"7",
            r#"{"type":"text","text":"unterminated""#,
        ];
        for block in refused {
            let body = format!(
                r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":[{block}]}}]}}"#
            )
            .into_bytes();
            let direct = extract("application/json", body.clone()).await;
            let derived = extract("application/vnd.api+json", body).await;
            let Err((status, ref code, ref envelope)) = direct else {
                panic!("expected refusal for {block}");
            };
            assert_eq!(status, StatusCode::BAD_REQUEST, "{block}: {envelope}");
            assert!(code.is_some(), "expected RejectionCode for {block}");
            assert_eq!(direct, derived, "{block}");
        }
    }

    #[tokio::test]
    async fn chat_via_array_forms_are_refused_as_the_derive_refuses_them() {
        use axum::{body::Body, extract::FromRequest, http::Request};

        use crate::validated::ValidatedJson;

        let array_messages = [
            r#"["system","hi",null]"#,
            r#"["system","hi",null,null]"#,
            r#"["system","",null,[{"type":"function","function":{"name":"f"}}]]"#,
            r#"["user","hi",null,null]"#,
            r#"["developer","hi",null]"#,
            r#"["developer","hi",null,null]"#,
            r#"["assistant","hi",null,null,null,null]"#,
            r#"["assistant","hi",null,null,null,null,null,null,null,null]"#,
        ];

        let extract = |body: String, content_type: &'static str| async move {
            let request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", content_type)
                .body(Body::from(body))
                .expect("request builds");
            match ValidatedJson::<ChatCompletionRequest>::from_request(request, &()).await {
                Ok(_) => Ok(()),
                Err(response) => {
                    let status = response.status();
                    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .expect("error body reads");
                    Err((status, bytes.to_vec()))
                }
            }
        };

        for message in array_messages {
            let body = format!(r#"{{"model":"m","messages":[{message}]}}"#);
            assert!(
                serde_json::from_str::<ChatCompletionRequest>(&body).is_err(),
                "derived ChatMessage should refuse {message}"
            );
            assert!(
                direct::<ChatCompletionRequest, _>(|| {
                    serde_json::from_str::<ChatCompletionRequest>(&body)
                })
                .is_err(),
                "direct road should refuse {message}"
            );
            let via_direct = extract(body.clone(), "application/json").await;
            let via_stock = extract(body.clone(), "application/problem+json").await;
            assert!(via_stock.is_err(), "stock road should refuse {message}");
            assert_eq!(
                via_direct, via_stock,
                "entry-check refusal differs: {message}"
            );
        }
    }

    crate::kind_read::by_kind! {
    #[derive(Debug, PartialEq)]
    #[serde(tag = "kind")]
    #[serde(rename_all = "snake_case")]
    enum Wrapped {
        #[serde(rename = "numbers")]
        Numbers {
            #[serde{alias = "ids"}]
            list: Vec<u32>,
        },
        SnakeCase {
            value: String,
        },
    }
    }

    #[test]
    fn a_wrapped_type_is_read_by_its_kind() {
        use serde::de::DeserializeSeed;

        let body = r#"{"ids":[1,2],"kind":"numbers"}"#;
        let mut items: Vec<Wrapped> = Vec::new();
        let mut before = None;
        let read = super::Item::<_, super::Outer, _> {
            items: &mut items,
            before: &mut before,
            of: std::marker::PhantomData,
        }
        .deserialize(&mut serde_json::Deserializer::from_str(body));
        assert!(read.is_ok());
        assert_eq!(items, vec![Wrapped::Numbers { list: vec![1, 2] }]);

        let snake = r#"{"value":"ok","kind":"snake_case"}"#;
        let mut snake_items: Vec<Wrapped> = Vec::new();
        let read = super::Item::<_, super::Outer, _> {
            items: &mut snake_items,
            before: &mut before,
            of: std::marker::PhantomData,
        }
        .deserialize(&mut serde_json::Deserializer::from_str(snake));
        assert!(read.is_ok());
        assert_eq!(
            snake_items,
            vec![Wrapped::SnakeCase {
                value: "ok".to_string()
            }]
        );
    }

    /// Mixed kind-first, kind-late, escaped-key, and empty lists match the
    /// derived read when the lazy `before` buffer is reused across items.
    #[test]
    fn mixed_order_and_escaped_keys_match_derived_read() {
        let cases = [
            (r#"{"model":"m","messages":[]}"#, true),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"a"},{"content":"b","role":"assistant"},{"role":"user","\u0063ontent":"c"},{"\u0063ontent":"d","\u0072ole":"user"}]}"#,
                true,
            ),
            (
                r#"{"model":"m","messages":[{"\u0072ole":"user","content":"a"},{"role":"user","content":"b","\u0072ole":"user"}]}"#,
                false,
            ),
            (
                r#"{"model":"m","messages":[{"content":"a","role":"user","role":"user"}]}"#,
                false,
            ),
        ];
        for (body, accepted) in cases {
            let direct_res = direct::<ChatCompletionRequest, _>(|| {
                serde_json::from_str::<ChatCompletionRequest>(body)
            });
            let derived_res = serde_json::from_str::<ChatCompletionRequest>(body);
            assert_eq!(derived_res.is_ok(), accepted, "{body}");
            assert_eq!(direct_res.is_ok(), accepted, "{body}");
            if let (Ok(d), Ok(s)) = (direct_res, derived_res) {
                assert_eq!(format!("{:?}", d.messages), format!("{:?}", s.messages));
            }
        }
    }

    /// Responses content-part and reasoning-element shapes, read by both
    /// roads: the same value in one direct pass on accepted bodies, and the
    /// same entry-check status and error envelope on every refused body.
    #[tokio::test]
    async fn responses_parts_and_reasoning_read_as_the_derive_reads_them() {
        use axum::{body::Body, extract::FromRequest, http::Request};

        use crate::{responses::ResponsesRequest, validated::ValidatedJson};

        let good_parts = [
            r#"{"type":"input_text","text":"hi"}"#,
            r#"{"text":"hi","type":"input_text"}"#,
            r#"{"\u0074ype":"\u0069nput_text","\u0074ext":"hi"}"#,
            r#"{"type":"input_text","text":"hi","extra":[1,{"k":true}]}"#,
            r#"{"extra":{"a":null},"text":"hi","type":"input_text"}"#,
            r#"["input_text","hi"]"#,
            r#"{"type":"output_text","text":"done"}"#,
            r#"{"type":"output_text","text":"done","annotations":[{"type":"file_citation","file_id":"f1","filename":"a.txt","index":0},{"type":"url_citation","url":"https://example.com","title":"t","start_index":0,"end_index":4},{"type":"container_file_citation","container_id":"c1","file_id":"f2","filename":"b.txt","start_index":0,"end_index":1},{"type":"file_path","file_id":"f3","index":2}],"logprobs":{"content":[{"token":"a","logprob":-0.5,"bytes":[97],"top_logprobs":[{"token":"a","logprob":-0.5,"bytes":null}]}]}}"#,
            r#"{"annotations":[{"type":"file_path","file_id":"f3","index":2}],"logprobs":{"content":[{"token":"a","logprob":-0.5,"bytes":[97],"top_logprobs":[]}]},"text":"done","type":"output_text"}"#,
            r#"{"type":"output_text","text":"done","annotations":[{"type":0,"file_id":"f1","filename":"a.txt","index":0},{"type":1,"url":"https://example.com","title":"t","start_index":0,"end_index":4},{"type":2,"container_id":"c1","file_id":"f2","filename":"b.txt","start_index":0,"end_index":1},{"type":3,"file_id":"f3","index":2}]}"#,
            r#"{"annotations":[{"file_id":"f1","filename":"a.txt","index":0,"type":0},{"file_id":"f3","index":2,"type":3}],"text":"done","type":"output_text"}"#,
            r#"{"type":"output_text","text":"done","annotations":[[3,"f1",2]]}"#,
            r#"{"annotations":[[3,"f1",2]],"text":"done","type":"output_text"}"#,
            r#"["output_text","done",[{"type":3,"file_id":"f1","index":2}],null]"#,
            r#"{"logprobs":{"content":[["a",-0.5,null,[]]]},"text":"seq_lp","type":"output_text"}"#,
            r#"{"logprobs":{"content":"not_a_list","n":18446744073709551615,"neg":-9223372036854775808,"f":-0.0},"text":"raw_obj","type":"output_text"}"#,
            r#"{"logprobs":{"\u0063ontent":[]},"text":"esc_lp","type":"output_text"}"#,
            r#"{"logprobs":[1,2,3],"text":"raw","type":"output_text"}"#,
            r#"{"logprobs":[],"text":"raw_empty","type":"output_text"}"#,
            r#"{"logprobs":[null],"text":"raw_null","type":"output_text"}"#,
            r#"{"logprobs":[null,null],"text":"raw_nulls","type":"output_text"}"#,
            r#"{"logprobs":[[],[]],"text":"raw_nested","type":"output_text"}"#,
            r#"{"logprobs":[[["a",-0.5,[97],[["b",-1.0,null]]]],null],"text":"raw_tuple","type":"output_text"}"#,
            r#"{"logprobs":null,"text":"none","type":"output_text"}"#,
            r#"["output_text","done",[],null]"#,
            r#"{"type":"input_image"}"#,
            r#"{"type":"input_image","image_url":"https://example.com/a.png","detail":"auto"}"#,
            r#"{"detail":"original","file_id":"file_1","image_url":null,"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{"low":null}}"#,
            r#"{"detail":{"high":null},"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{"auto":{}}}"#,
            r#"{"detail":{"\u0061uto":{}},"type":"input_image"}"#,
            r#"{"detail":null,"type":"input_image"}"#,
            r#"["input_image","low",null,"https://example.com/a.png"]"#,
            r#"{"type":"input_file"}"#,
            r#"{"type":"input_file","detail":"high","file_data":"AA==","file_id":"f1","file_url":"https://example.com/f.pdf","filename":"f.pdf"}"#,
            r#"{"detail":"low","filename":"f.pdf","type":"input_file"}"#,
            r#"{"type":"input_file","detail":{"auto":{}}}"#,
            r#"{"detail":{"high":{}},"type":"input_file"}"#,
            r#"{"detail":null,"type":"input_file"}"#,
            r#"{"type":"refusal","refusal":"cannot comply"}"#,
            r#"{"refusal":"cannot comply","type":"refusal"}"#,
            r#"["refusal","cannot comply"]"#,
        ];
        let bad_parts = [
            r"{}",
            r#"{"text":"hi"}"#,
            r#"{"type":"input_video","text":"hi"}"#,
            r#"{"text":"hi","type":"input_video"}"#,
            r#"{"type":null,"text":"hi"}"#,
            r#"{"type":7,"text":"hi"}"#,
            r#"{"type":"input_text"}"#,
            r#"{"type":"input_text","text":5}"#,
            r#"{"text":5,"type":"input_text"}"#,
            r#"{"type":"input_text","text":"a","text":"b"}"#,
            r#"{"type":"input_text","type":"input_image","text":"a"}"#,
            r#"{"type":"output_text"}"#,
            r#"{"type":"output_text","text":"hi","annotations":null}"#,
            r#"{"annotations":null,"text":"hi","type":"output_text"}"#,
            r#"{"type":"output_text","text":"hi","annotations":[{"type":"file_citation","index":0}]}"#,
            r#"{"annotations":[{"type":"file_citation","index":0}],"text":"hi","type":"output_text"}"#,
            r#"{"type":"input_image","detail":"LOW"}"#,
            r#"{"detail":"LOW","type":"input_image"}"#,
            r#"{"type":"input_image","detail":0}"#,
            r#"{"detail":0,"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{}}"#,
            r#"{"detail":{},"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{"auto":{"x":1}}}"#,
            r#"{"detail":{"auto":{"x":1}},"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{"auto":null,"low":null}}"#,
            r#"{"detail":{"auto":null,"low":null},"type":"input_image"}"#,
            r#"{"type":"input_file","detail":"original"}"#,
            r#"{"detail":"original","type":"input_file"}"#,
            r#"{"type":"refusal"}"#,
            r#"{"type":"refusal","refusal":5}"#,
            r"5",
            r#""hi""#,
            r"null",
            r"[]",
            r#"["input_text"]"#,
            r#"["output_text","done"]"#,
        ];

        let mut good_bodies: Vec<String> = Vec::new();
        let mut bad_bodies: Vec<String> = Vec::new();
        for part in good_parts {
            // SimpleInputMessage (content_parts), TaggedItem::Message (list),
            // untagged fallback SimpleInputMessage and FunctionCallOutput (StringOrContentParts).
            good_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{part}]}}]}}"#
            ));
            good_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","id":"msg_1","role":"assistant","content":[{part}]}}]}}"#
            ));
            good_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","id":1,"role":"user","content":[{part}]}}]}}"#
            ));
            good_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"function_call_output","call_id":"c1","output":[{part}]}}]}}"#
            ));
        }
        for part in bad_parts {
            bad_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{part}]}}]}}"#
            ));
            bad_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","id":"msg_1","role":"assistant","content":[{part}]}}]}}"#
            ));
            bad_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"function_call_output","call_id":"c1","output":[{part}]}}]}}"#
            ));
        }
        for item in [
            r#"{"type":"reasoning","summary":[{"type":"summary_text","text":"s"}],"content":[{"type":"reasoning_text","text":"r"}]}"#,
            r#"{"type":"reasoning","summary":[{"text":"s","type":"summary_text","extra":1}],"content":[{"text":"r","type":"reasoning_text","extra":2}]}"#,
            r#"{"type":"reasoning","summary":[["summary_text","s"]],"content":[["reasoning_text","r"]]}"#,
            r#"{"type":"reasoning","summary":null,"content":null}"#,
            r#"{"type":"reasoning","summary":[],"content":[]}"#,
            r#"{"type":"reasoning"}"#,
            // Items that fall through into serde's Content buffer accept variant index 0.
            r#"{"type":"function_call_output","call_id":"c1","output":[{"type":0,"text":"ok"}]}"#,
            r#"{"type":"function_call_output","call_id":"c1","output":[{"text":"ok","type":0}]}"#,
            r#"{"type":"message","id":"msg_1","role":"assistant","content":[{"type":0,"text":"ok"}]}"#,
            r#"{"type":"message","id":1,"role":"user","content":[{"type":0,"text":"ok"}]}"#,
        ] {
            good_bodies.push(format!(r#"{{"model":"m","input":[{item}]}}"#));
        }
        for item in [
            r#"{"type":"message","role":"user","content":[{"type":0,"text":"ok"}]}"#,
            r#"{"type":"message","role":"user","content":[[0,"ok",[],null]]}"#,
            r#"{"type":"message","role":"user","content":[["input_text"]]}"#,
            r#"{"type":"reasoning","summary":[["summary_text"]]}"#,
            r#"{"type":"reasoning","content":[["reasoning_text"]]}"#,
            r#"{"type":"message","role":"user","content":[{"type":"output_text","text":"hi","annotations":[{"type":9,"file_id":"f1","index":0}]}]}"#,
            r#"{"type":"reasoning","summary":[{}]}"#,
            r#"{"type":"reasoning","summary":[{"type":"other","text":"s"}]}"#,
            r#"{"type":"reasoning","summary":[{"type":"summary_text"}]}"#,
            r#"{"type":"reasoning","summary":[{"text":5,"type":"summary_text"}]}"#,
            r#"{"type":"reasoning","summary":"bad"}"#,
            r#"{"type":"reasoning","content":[{}]}"#,
            r#"{"type":"reasoning","content":[{"type":"other","text":"r"}]}"#,
            r#"{"type":"reasoning","content":[{"type":"reasoning_text"}]}"#,
            r#"{"type":"reasoning","content":[{"text":5,"type":"reasoning_text"}]}"#,
            r#"{"type":"reasoning","content":5}"#,
        ] {
            bad_bodies.push(format!(r#"{{"model":"m","input":[{item}]}}"#));
        }

        let read = |body: &str, direct_road: bool| {
            let parse = || serde_json::from_str::<ResponsesRequest>(body);
            let parsed = if direct_road {
                direct::<ResponsesRequest, _>(parse)
            } else {
                parse()
            };
            parsed
                .map(|request| format!("{:?}", request.input))
                .map_err(|e| e.to_string())
        };
        let extract = |body: String, content_type: &'static str| async move {
            let request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", content_type)
                .body(Body::from(body))
                .expect("request builds");
            match ValidatedJson::<ResponsesRequest>::from_request(request, &()).await {
                Ok(ValidatedJson(req)) => Ok(format!("{:?}", req.input)),
                Err(response) => {
                    let status = response.status();
                    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .expect("error body reads");
                    Err((status, bytes.to_vec()))
                }
            }
        };

        let mut misplaced = Vec::new();
        for body in &good_bodies {
            let (direct_res, derived_res) = (read(body, true), read(body, false));
            if derived_res.is_err() {
                misplaced.push(format!("the derive refuses {body}: {derived_res:?}"));
            }
            assert_eq!(direct_res, derived_res, "{body}");
        }
        for body in &bad_bodies {
            let (direct_res, derived_res) = (read(body, true), read(body, false));
            if derived_res.is_ok() {
                misplaced.push(format!("the derive accepts {body}"));
            }
            assert_eq!(direct_res.is_ok(), derived_res.is_ok(), "{body}");
            let via_direct = extract(body.clone(), "application/json").await;
            let via_stock = extract(body.clone(), "application/problem+json").await;
            assert_eq!(via_direct, via_stock, "entry-check refusal differs: {body}");
        }
        assert!(misplaced.is_empty(), "in the wrong list: {misplaced:#?}");
    }

    #[tokio::test]
    async fn slice_preallocates_exact_capacity_for_short_and_multi_part_inputs() {
        use axum::{body::Body, extract::FromRequest, http::Request};

        use crate::{
            responses::{
                ResponseContentPart, ResponseInput, ResponseInputOutputItem, ResponsesRequest,
                StringOrContentParts,
            },
            validated::ValidatedJson,
        };

        for count in [1usize, 2, 3, 5, 16, 128] {
            let values: Vec<serde_json::Value> = (0..count)
                .map(|i| {
                    if i == 0 {
                        serde_json::json!(["input_text", "p0"])
                    } else {
                        serde_json::json!({"type": "input_text", "text": format!("p{i}")})
                    }
                })
                .collect();
            let direct_parts: Vec<ResponseContentPart> =
                super::slice(&values).expect("slice parses");
            assert_eq!(direct_parts.len(), count);
            assert_eq!(
                direct_parts.capacity(),
                count,
                "slice capacity should be exact for {count} parts"
            );

            let parts_json = serde_json::to_string(&values).expect("parts serialize");
            let body = format!(
                r#"{{"model":"m","input":[{{"type":"message","role":"user","content":{parts_json}}}]}}"#
            );
            let request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .expect("request builds");
            let ValidatedJson(req) = ValidatedJson::<ResponsesRequest>::from_request(request, &())
                .await
                .expect("validated request parses");
            let ResponseInput::Items(items) = req.input else {
                panic!("expected items");
            };
            let [ResponseInputOutputItem::SimpleInputMessage {
                content: StringOrContentParts::Array(parts),
                ..
            }] = items.as_slice()
            else {
                panic!("expected SimpleInputMessage::Array");
            };
            assert_eq!(parts.len(), count);
            assert_eq!(
                parts.capacity(),
                count,
                "ValidatedJson SimpleInputMessage capacity should be exact for {count} parts"
            );
        }
    }

    #[test]
    fn collect_before_caps_preallocation_at_cautious_capacity() {
        use std::borrow::Cow;

        use serde::de::{
            value::{Error as ValError, StrDeserializer},
            DeserializeSeed, MapAccess, Visitor,
        };

        let mut buf = Vec::new();
        super::reserve_spill(&mut buf, Some(usize::MAX));
        let max_cap = super::cautious_capacity::<(Cow<'_, str>, super::Held<'_>)>(Some(usize::MAX));
        assert_eq!(
            buf.capacity(),
            max_cap,
            "reserve_spill must cap preallocation at cautious_capacity, not want + 1"
        );

        struct OversizedHintMap {
            step: u8,
        }

        impl<'de> MapAccess<'de> for OversizedHintMap {
            type Error = ValError;

            fn size_hint(&self) -> Option<usize> {
                Some(usize::MAX)
            }

            fn next_key_seed<K: DeserializeSeed<'de>>(
                &mut self,
                seed: K,
            ) -> Result<Option<K::Value>, Self::Error> {
                let key = match self.step {
                    0 => "k0",
                    1 => "k1",
                    2 => "k2",
                    3 => "value",
                    4 => "kind",
                    _ => return Ok(None),
                };
                self.step += 1;
                seed.deserialize(StrDeserializer::new(key)).map(Some)
            }

            fn next_value_seed<V: DeserializeSeed<'de>>(
                &mut self,
                seed: V,
            ) -> Result<V::Value, Self::Error> {
                let value = match self.step {
                    1..=3 => "ignored",
                    4 => "ok",
                    5 => "snake_case",
                    _ => return Err(serde::de::Error::custom("unexpected value step")),
                };
                seed.deserialize(StrDeserializer::new(value))
            }
        }

        let mut items: Vec<Wrapped> = Vec::new();
        let mut before = None;
        super::Item::<_, super::Outer, _> {
            items: &mut items,
            before: &mut before,
            of: std::marker::PhantomData,
        }
        .visit_map(OversizedHintMap { step: 0 })
        .expect("map with oversized hint parses");
        assert_eq!(
            items,
            vec![Wrapped::SnakeCase {
                value: "ok".to_string()
            }]
        );
        assert!(
            before.is_none(),
            "oversized spilled scratch buffer must be released after item"
        );
    }

    #[derive(Debug, PartialEq, serde::Deserialize)]
    struct WrappedPayload {
        value: u32,
    }

    crate::kind_read::by_kind! {
    #[derive(Debug, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum WrappedNewtype {
        NumberValue(WrappedPayload),
    }
    }

    /// A newtype-variant enum wrapped in `by_kind!` applies `rename_all` to
    /// its kind tag and reads the inner type directly with keys before or
    /// after the tag.
    #[test]
    fn a_wrapped_newtype_enum_is_read_by_its_kind() {
        use serde::de::DeserializeSeed;

        for body in [
            r#"{"kind":"number_value","value":7}"#,
            r#"{"value":7,"kind":"number_value"}"#,
        ] {
            let mut items: Vec<WrappedNewtype> = Vec::new();
            let mut before = None;
            let read = super::Item::<_, super::Outer, _> {
                items: &mut items,
                before: &mut before,
                of: std::marker::PhantomData,
            }
            .deserialize(&mut serde_json::Deserializer::from_str(body));
            assert!(read.is_ok(), "{body}");
            assert_eq!(
                items,
                vec![WrappedNewtype::NumberValue(WrappedPayload { value: 7 })],
                "{body}"
            );
        }
    }

    crate::kind_read::by_kind! {
    #[derive(Debug, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum WrappedNamed {
        NumberValue {
            value: u32,
        },
    }
    }

    /// A named-field enum wrapped in `by_kind!` applies `rename_all` to its
    /// kind tag just as the derived read does.
    #[test]
    fn a_wrapped_named_enum_applies_rename_all() {
        use serde::de::DeserializeSeed;

        for body in [
            r#"{"kind":"number_value","value":7}"#,
            r#"{"value":7,"kind":"number_value"}"#,
        ] {
            let mut items: Vec<WrappedNamed> = Vec::new();
            let mut before = None;
            let direct_read = super::Item::<_, super::Outer, _> {
                items: &mut items,
                before: &mut before,
                of: std::marker::PhantomData,
            }
            .deserialize(&mut serde_json::Deserializer::from_str(body));
            assert!(direct_read.is_ok(), "{body}");
            assert_eq!(
                items,
                vec![WrappedNamed::NumberValue { value: 7 }],
                "{body}"
            );
            assert_eq!(
                serde_json::from_str::<WrappedNamed>(body).ok(),
                Some(WrappedNamed::NumberValue { value: 7 }),
                "{body}"
            );
        }

        let wrong_case = r#"{"kind":"NumberValue","value":7}"#;
        let mut items: Vec<WrappedNamed> = Vec::new();
        let mut before = None;
        let direct_wrong = super::Item::<_, super::Outer, _> {
            items: &mut items,
            before: &mut before,
            of: std::marker::PhantomData,
        }
        .deserialize(&mut serde_json::Deserializer::from_str(wrong_case));
        assert!(direct_wrong.is_err());
        assert!(serde_json::from_str::<WrappedNamed>(wrong_case).is_err());
    }

    /// `DirectGuard` turns direct reading on for `ChatCompletionRequest` and
    /// `ResponsesRequest`, turns it off for nested other types, and restores
    /// the prior setting on both normal drop and panic unwind.
    #[test]
    fn direct_guard_restores_switch_on_drop_nesting_and_unwind() {
        assert!(!super::DIRECT.get());
        {
            let guard = super::enter_direct::<crate::responses::ResponsesRequest>();
            assert!(super::DIRECT.get());
            drop(guard);
        }
        assert!(!super::DIRECT.get());
        {
            let outer = super::enter_direct::<ChatCompletionRequest>();
            assert!(super::DIRECT.get());
            {
                let inner = super::enter_direct::<String>();
                assert!(!super::DIRECT.get());
                drop(inner);
            }
            assert!(super::DIRECT.get());
            let nested_unwind = std::panic::catch_unwind(|| {
                let _inner = super::enter_direct::<String>();
                assert!(!super::DIRECT.get());
                panic!("unwind inside nested guard");
            });
            let Err(payload) = nested_unwind;
            assert_eq!(
                payload.downcast_ref::<&str>(),
                Some(&"unwind inside nested guard"),
                "closure must reach its planned panic so the inner assertion held"
            );
            assert!(super::DIRECT.get());
            drop(outer);
        }
        assert!(!super::DIRECT.get());

        let unwind = std::panic::catch_unwind(|| {
            let _guard = super::enter_direct::<ChatCompletionRequest>();
            assert!(super::DIRECT.get());
            panic!("unwind inside chat guard");
        });
        let Err(payload) = unwind;
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"unwind inside chat guard"),
            "closure must reach its planned panic so the inner assertion held"
        );
        assert!(!super::DIRECT.get());
    }

    #[test]
    fn rejected_sequence_item_with_trailing_elements_does_not_grow_output_vec() {
        use std::marker::PhantomData;

        use serde::de::DeserializeSeed;

        use crate::chat::ChatMessage;

        let mut items: Vec<ChatMessage> = Vec::new();
        let mut before = None;
        let mut de = serde_json::Deserializer::from_str(r#"["tool","result","c1","more"]"#);
        let err = super::Item::<_, super::Outer, _> {
            items: &mut items,
            before: &mut before,
            of: PhantomData,
        }
        .deserialize(&mut de)
        .expect_err("trailing sequence element must be refused");
        assert!(!err.to_string().is_empty());
        assert!(items.is_empty());
        assert_eq!(items.capacity(), 0);
    }

    #[cfg(feature = "axum")]
    #[test]
    fn nested_duplicate_late_discriminator_refuses_without_rebuilding_subtree() {
        use std::marker::PhantomData;

        use serde::de::DeserializeSeed;

        use crate::messages::{CreateMessageRequest, InputContentBlock};

        let held_dup_with_bad_source = super::Held::Map(vec![
            (std::borrow::Cow::Borrowed("a"), super::Held::U64(1)),
            (std::borrow::Cow::Borrowed("b"), super::Held::U64(2)),
            (std::borrow::Cow::Borrowed("c"), super::Held::U64(3)),
            (
                std::borrow::Cow::Borrowed("source"),
                super::Held::Str(std::borrow::Cow::Borrowed("not_a_source_map")),
            ),
            (
                std::borrow::Cow::Borrowed("type"),
                super::Held::Str(std::borrow::Cow::Borrowed("document")),
            ),
            (
                std::borrow::Cow::Borrowed("type"),
                super::Held::Str(std::borrow::Cow::Borrowed("text")),
            ),
        ]);
        let mut items: Vec<InputContentBlock> = Vec::new();
        let mut before = None;
        let err = super::Item::<InputContentBlock, super::Nested, _> {
            items: &mut items,
            before: &mut before,
            of: PhantomData,
        }
        .deserialize(super::Replayed::<serde_json::Error>(
            held_dup_with_bad_source,
            PhantomData,
        ))
        .expect_err("duplicate late discriminator must refuse before replaying source");
        assert!(
            err.to_string().contains("duplicate field `type`"),
            "unexpected error: {err}"
        );
        assert!(before.is_none());

        let mut nested = r#"{"type":"text","text":"leaf"}"#.to_string();
        for _ in 0..16 {
            nested = format!(
                r#"{{"source":{{"type":"content","content":[{nested}]}},"type":"document","type":"text"}}"#
            );
        }
        let body = format!(
            r#"{{"model":"claude-3-5-sonnet","max_tokens":16,"messages":[{{"role":"user","content":[{nested}]}}]}}"#
        );
        let direct_err = direct::<CreateMessageRequest, _>(|| {
            serde_json::from_str::<CreateMessageRequest>(&body)
        })
        .expect_err("direct read must refuse nested duplicate late discriminator");
        let stock_err = serde_json::from_str::<CreateMessageRequest>(&body)
            .expect_err("stock read must refuse nested duplicate late discriminator");
        assert!(direct_err.to_string().contains("duplicate field `type`"));
        assert!(stock_err.to_string().contains("duplicate field `type`"));
    }

    #[cfg(feature = "axum")]
    #[test]
    fn oversized_pre_tag_scratch_buffer_is_released_after_item_while_small_buffer_reuses() {
        use std::{fmt::Write, marker::PhantomData};

        use serde::de::DeserializeSeed;

        use crate::messages::{CreateMessageRequest, InputContentBlock};

        let make_block = |ignored: usize| {
            let mut s = String::from("{");
            for i in 0..ignored {
                let _ = write!(s, r#""k{i}":{i},"#);
            }
            s.push_str(r#""type":"text","text":"ok"}"#);
            s
        };

        let small_json = make_block(6);
        let huge_json = make_block(100);
        let mut items: Vec<InputContentBlock> = Vec::new();
        let mut before = None;
        direct::<CreateMessageRequest, _>(|| {
            super::Item::<InputContentBlock, super::Outer, _> {
                items: &mut items,
                before: &mut before,
                of: PhantomData,
            }
            .deserialize(&mut serde_json::Deserializer::from_str(&small_json))
            .expect("small pre-tag block parses");
            assert!(matches!(items.as_slice(), [InputContentBlock::Text(_)]));
            let small_cap = before.as_ref().map_or(0, Vec::capacity);
            assert!(small_cap > 0 && small_cap <= super::MAX_RETAINED_SCRATCH_ENTRIES);

            super::Item::<InputContentBlock, super::Outer, _> {
                items: &mut items,
                before: &mut before,
                of: PhantomData,
            }
            .deserialize(&mut serde_json::Deserializer::from_str(&huge_json))
            .expect("oversized pre-tag block parses");
            assert!(matches!(
                items.as_slice(),
                [InputContentBlock::Text(_), InputContentBlock::Text(_)]
            ));
            assert!(before.is_none());
        });
    }

    #[cfg(feature = "axum")]
    #[test]
    fn late_tag_clears_scratch_on_exit_and_lazy_vec_defers_allocation() {
        use std::{borrow::Cow, marker::PhantomData};

        use serde::de::{value::SeqDeserializer, DeserializeSeed, SeqAccess};

        use crate::{
            chat::{ChatMessage, MessageContent},
            messages::{CreateMessageRequest, DocumentSource, InputContentBlock},
        };

        // Spilling late-tag items clear `before` on exit (both `Ok` and `Err`) while
        // retaining small capacity for reuse across subsequent elements.
        let spill_ok = r#"{"a":1,"b":2,"c":3,"d":4,"content":"m1","role":"user"}"#;
        let spill_err = r#"{"a":1,"b":2,"c":3,"d":4,"role":"user","content":"m1","role":"user"}"#;
        assert_eq!(
            size_of::<super::LazyVec<ChatMessage>>(),
            size_of::<Vec<ChatMessage>>()
        );
        let mut before = None;
        let mut lazy = super::LazyVec::<ChatMessage>::new(0);
        direct::<ChatCompletionRequest, _>(|| {
            super::Item::<ChatMessage, super::Outer, _> {
                items: &mut lazy,
                before: &mut before,
                of: PhantomData,
            }
            .deserialize(&mut serde_json::Deserializer::from_str(spill_err))
            .expect_err("duplicate role after spill must refuse");
            assert!(
                matches!(lazy, super::LazyVec::Hint(0)),
                "element-0 refusal after valid tag must not allocate output Vec"
            );
            assert!(before.as_ref().is_some_and(Vec::is_empty));

            super::Item::<ChatMessage, super::Outer, _> {
                items: &mut lazy,
                before: &mut before,
                of: PhantomData,
            }
            .deserialize(&mut serde_json::Deserializer::from_str(spill_ok))
            .expect("reused scratch parses spilling late-tag message");
            assert!(matches!(lazy, super::LazyVec::Ready(ref v) if v.len() == 1));
            assert!(before.as_ref().is_some_and(Vec::is_empty));

            let hinted_fail = SeqDeserializer::<_, serde_json::Error>::new(
                vec![super::Held::Map(Vec::new())].into_iter(),
            );
            let mut hinted_items =
                super::LazyVec::<InputContentBlock>::new(super::cautious_capacity::<
                    InputContentBlock,
                >(hinted_fail.size_hint()));
            let hinted_res = super::List::<InputContentBlock, super::Nested>::visit_seq_into(
                hinted_fail,
                &mut hinted_items,
            );
            assert!(hinted_res.is_err());
            assert!(matches!(hinted_items, super::LazyVec::Hint(1)));

            let hinted_ok_elems: Vec<_> = (0..5)
                .map(|_| {
                    super::Held::Map(vec![
                        (
                            Cow::Borrowed("type"),
                            super::Held::Str(Cow::Borrowed("text")),
                        ),
                        (Cow::Borrowed("text"), super::Held::Str(Cow::Borrowed("hi"))),
                    ])
                })
                .collect();
            let hinted_ok =
                SeqDeserializer::<_, serde_json::Error>::new(hinted_ok_elems.into_iter());
            let mut ok_items =
                super::LazyVec::<InputContentBlock>::new(super::cautious_capacity::<
                    InputContentBlock,
                >(hinted_ok.size_hint()));
            let ok_res = super::List::<InputContentBlock, super::Outer>::visit_seq_into(
                hinted_ok,
                &mut ok_items,
            );
            assert!(ok_res.is_ok());
            assert!(
                matches!(ok_items, super::LazyVec::Ready(ref v) if v.capacity() == 5 && v.len() == 5)
            );

            let mut fit_vec = Vec::<ChatMessage>::new();
            let ensured = super::Sink::ensure_vec(&mut fit_vec, true);
            super::Sink::push(
                ensured,
                ChatMessage::System {
                    content: MessageContent::Text(String::new()),
                    name: None,
                    ext: Default::default(),
                },
                false,
            );
            assert_eq!(fit_vec.capacity(), 1);
        });

        let bad_doc = r#"{"content":[{}],"type":"content"}"#;
        assert!(direct::<CreateMessageRequest, _>(|| {
            serde_json::from_str::<DocumentSource>(bad_doc)
        })
        .is_err());

        // Direct and non-direct list reads agree on spilling multi-item lists and empty lists.
        let multi = r#"{"model":"m","messages":[{"a":1,"b":2,"c":3,"d":4,"content":"m1","role":"user"},{"a":5,"b":6,"c":7,"d":8,"content":"m2","role":"system"},{"role":"user","content":"m3"}]}"#;
        let direct_multi = direct::<ChatCompletionRequest, _>(|| {
            serde_json::from_str::<ChatCompletionRequest>(multi).expect("direct multi parses")
        });
        let stock_multi =
            serde_json::from_str::<ChatCompletionRequest>(multi).expect("stock multi parses");
        assert_eq!(
            serde_json::to_string(&direct_multi).expect("serialize direct"),
            serde_json::to_string(&stock_multi).expect("serialize stock")
        );

        let empty = r#"{"model":"m","messages":[]}"#;
        let direct_empty = direct::<ChatCompletionRequest, _>(|| {
            serde_json::from_str::<ChatCompletionRequest>(empty).expect("direct empty parses")
        });
        let stock_empty =
            serde_json::from_str::<ChatCompletionRequest>(empty).expect("stock empty parses");
        assert!(direct_empty.messages.is_empty());
        assert_eq!(direct_empty.messages.capacity(), 0);
        assert!(stock_empty.messages.is_empty());
    }
}
