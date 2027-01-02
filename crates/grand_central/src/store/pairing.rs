//! The pair classes: which decodes a prefill may hand its KV blocks to; on a runtime-specific wire
//! a pair with an unknown runtime goes behind every first pair.

use std::{
    collections::hash_map::Entry,
    fmt,
    hash::{BuildHasher, Hash},
};

use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::{
    document::spec::Pairing,
    engine::{
        framework::{FirstPartners, PairTable},
        view::{WireModes, WorkerId},
        PartnerClasses,
    },
};

#[cfg(test)]
#[path = "../../tests/unit/store/pairing/tests.rs"]
mod tests;

/// The KV layout facts a descriptor may report, in the order compared: the short name a pairing key
/// spells, then the name a mismatch reports.
pub const LAYOUT_FACTS: [(&str, &str); 4] = [
    ("dtype", "kv_cache_dtype"),
    ("page", "page_size"),
    ("attn", "attention_backend"),
    ("model", "model_dtype"),
];

/// A field left `None` is one the worker does not report; a blank value is no report either, and
/// the rule expects a normalized descriptor ([`PairingDescriptor::normalize`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct PairingDescriptor {
    pub protocol: Option<String>,
    /// The prepared-input contract, if any; a deriving host sets it from its worker, not the row.
    /// In every mode, workers pair only where both state the same one or neither does.
    pub prepared_input: Option<String>,
    pub transport: Option<String>,
    pub version: Option<String>,
    /// The KV layout facts, in the order of [`LAYOUT_FACTS`].
    pub kv_layout: [Option<String>; 4],
}

impl PairingDescriptor {
    /// Normalizes the descriptor in place, as the pairing rule expects: trims each value and drops
    /// each that is blank.
    pub fn normalize(&mut self) {
        normalize(&mut self.protocol);
        normalize(&mut self.prepared_input);
        normalize(&mut self.transport);
        normalize(&mut self.version);
        self.kv_layout.iter_mut().for_each(normalize);
    }

    pub(super) fn is_normalized(&self) -> bool {
        let stated = [
            &self.protocol,
            &self.prepared_input,
            &self.transport,
            &self.version,
        ];
        stated
            .into_iter()
            .chain(&self.kv_layout)
            .flatten()
            .all(|value| !value.is_empty() && value.trim().len() == value.len())
    }
}

pub(super) fn normalize(value: &mut Option<String>) {
    let Some(text) = value else {
        return;
    };
    let read = text.trim();
    if read.is_empty() {
        *value = None;
    } else if read.len() != text.len() {
        *text = read.to_string();
    }
}

static NO_DESCRIPTOR: PairingDescriptor = PairingDescriptor {
    protocol: None,
    prepared_input: None,
    transport: None,
    version: None,
    kv_layout: [None, None, None, None],
};

/// One prefill or decode worker as the pairing rule reads it.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Member<'a> {
    pub id: WorkerId,
    pub wires: WireModes,
    /// The worker's runtime; empty when it is unknown.
    pub runtime: &'a str,
    pub descriptor: &'a PairingDescriptor,
}

type Offer<'a> = (bool, Option<&'a str>, &'a PairingDescriptor);

/// Two unknown runtimes are never compared as strings: the C library's compare of two empty strings
/// that hold no buffer takes a slow path.
pub(crate) fn known(runtime: &str) -> Option<&str> {
    (!runtime.is_empty()).then_some(runtime)
}

impl<'a> Member<'a> {
    /// A member from its row's facts; `descriptor` must be normalized, and `None` reads as a
    /// descriptor that reports nothing.
    pub fn new(
        id: WorkerId,
        wires: WireModes,
        runtime: &'a str,
        descriptor: Option<&'a PairingDescriptor>,
    ) -> Self {
        let descriptor = descriptor.unwrap_or(&NO_DESCRIPTOR);
        debug_assert!(
            descriptor.is_normalized(),
            "a descriptor reaches the rule normalized"
        );
        Self {
            id,
            wires,
            runtime,
            descriptor,
        }
    }

    fn known_runtime(&self) -> Option<&'a str> {
        known(self.runtime)
    }

    fn nixl_push(&self) -> bool {
        self.runtime == "vllm"
            && self
                .descriptor
                .transport
                .as_deref()
                .is_some_and(|transport| {
                    transport == "nixl-push" || transport.starts_with("nixl-push-tp")
                })
    }

    fn offer(&self) -> Offer<'a> {
        (
            runtime_specific(self.wires),
            self.known_runtime(),
            self.descriptor,
        )
    }
}

/// The component two workers cannot pair on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Mismatch {
    Runtime,
    Explicit,
    Transport,
    Version,
    KvLayout(&'static str),
    PreparedInput,
    Unknown(&'static str),
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime => f.write_str("runtime"),
            Self::Explicit => f.write_str("pairing_protocol"),
            Self::Transport => f.write_str("transport"),
            Self::Version => f.write_str("version"),
            Self::KvLayout(fact) => f.write_str(fact),
            Self::PreparedInput => f.write_str("prepared_input"),
            Self::Unknown(component) => write!(f, "unknown {component}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Agreement {
    Agree,
    Differ,
    OneSided,
    Unreported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unreported {
    Unknown,
    NotAFact,
}

impl Agreement {
    fn of(mine: Option<&str>, theirs: Option<&str>) -> Self {
        match (mine, theirs) {
            (Some(a), Some(b)) if a == b => Self::Agree,
            (Some(_), Some(_)) => Self::Differ,
            (None, None) => Self::Unreported,
            _ => Self::OneSided,
        }
    }

    fn hard_fact(
        self,
        differ: Mismatch,
        name: &'static str,
        strict: bool,
        unreported: Unreported,
    ) -> Option<Mismatch> {
        let unknown = strict.then_some(Mismatch::Unknown(name));
        match self {
            Self::Differ => Some(differ),
            Self::OneSided => unknown,
            Self::Unreported if unreported == Unreported::Unknown => unknown,
            Self::Agree | Self::Unreported => None,
        }
    }
}

fn runtimes(prefill: &Member<'_>, decode: &Member<'_>) -> Agreement {
    Agreement::of(prefill.known_runtime(), decode.known_runtime())
}

/// The version counts under strict alone and only where both report one: workers report it unevenly
/// and a rolling upgrade mixes versions.
pub fn mismatch(prefill: &Member<'_>, decode: &Member<'_>, mode: Pairing) -> Option<Mismatch> {
    let (mine, theirs) = (prefill.descriptor, decode.descriptor);
    if mine.prepared_input != theirs.prepared_input {
        return Some(Mismatch::PreparedInput);
    }
    // The worker's normalized Push transport carries the tensor width. The handshake
    // must agree before a shared protocol or disabled pairing can admit a pair.
    let push = prefill.nixl_push();
    if push != decode.nixl_push() || (push && mine.transport != theirs.transport) {
        return Some(Mismatch::Transport);
    }
    if mode == Pairing::Off {
        return None;
    }
    let strict = mode == Pairing::Strict;
    if let Some(mismatch) = runtimes(prefill, decode).hard_fact(
        Mismatch::Runtime,
        "runtime",
        strict,
        Unreported::Unknown,
    ) {
        return Some(mismatch);
    }
    match Agreement::of(mine.protocol.as_deref(), theirs.protocol.as_deref()) {
        Agreement::Agree => return None,
        Agreement::Differ => return Some(Mismatch::Explicit),
        Agreement::OneSided if strict => return Some(Mismatch::Unknown("pairing_protocol")),
        Agreement::OneSided | Agreement::Unreported => {}
    }
    if let Some(mismatch) = Agreement::of(mine.transport.as_deref(), theirs.transport.as_deref())
        .hard_fact(
            Mismatch::Transport,
            "transport",
            strict,
            Unreported::Unknown,
        )
    {
        return Some(mismatch);
    }
    let facts = mine.kv_layout.iter().zip(&theirs.kv_layout);
    for (&(_, name), (mine, theirs)) in LAYOUT_FACTS.iter().zip(facts) {
        if let Some(mismatch) = Agreement::of(mine.as_deref(), theirs.as_deref()).hard_fact(
            Mismatch::KvLayout(name),
            name,
            strict,
            Unreported::NotAFact,
        ) {
            return Some(mismatch);
        }
    }
    let versions = Agreement::of(mine.version.as_deref(), theirs.version.as_deref());
    (strict && versions == Agreement::Differ).then_some(Mismatch::Version)
}

/// The HTTP wire forwards one body to both sides; every other wire builds a pair's requests in one
/// runtime's message type, so any set but HTTP alone, the empty one too, is runtime-specific.
pub const fn runtime_specific(wires: WireModes) -> bool {
    wires.bits() != WireModes::HTTP.bits()
}

/// A known runtime difference on a runtime-specific wire is the wire's fact, not the handoff's, so
/// no mode switches it off.
pub fn wire_mismatch(prefill: &Member<'_>, decode: &Member<'_>, mode: Pairing) -> Option<Mismatch> {
    if runtime_specific(prefill.wires) && runtimes(prefill, decode) == Agreement::Differ {
        return Some(Mismatch::Runtime);
    }
    mismatch(prefill, decode, mode)
}

/// The key is text for a report only: two workers of one key whose contracts differ past the first
/// twelve bytes do not pair, because the rule compares contracts whole.
pub fn key(member: &Member<'_>) -> String {
    let descriptor = member.descriptor;
    let mut key = if let Some(protocol) = &descriptor.protocol {
        protocol.clone()
    } else {
        let layout: Vec<String> = LAYOUT_FACTS
            .iter()
            .zip(&descriptor.kv_layout)
            .filter_map(|(&(short, _), value)| {
                value.as_ref().map(|value| format!("{short}={value}"))
            })
            .collect();
        format!(
            "{}/{}/{}",
            member.known_runtime().unwrap_or("unspecified"),
            descriptor.transport.as_deref().unwrap_or("?"),
            if layout.is_empty() {
                "?".to_string()
            } else {
                layout.join(",")
            },
        )
    };
    if let Some(contract) = &descriptor.prepared_input {
        key.push_str("+prepared=");
        key.push_str(&contract[..contract.floor_char_boundary(12)]);
    }
    key
}

/// The pair classes of one model's prefill and decode pools, which of them pair, and which of those
/// first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairClasses {
    prefills: Box<[(WorkerId, u32)]>,
    decodes: Box<[(WorkerId, u32)]>,
    /// Where prefill class `k`'s list ends in `listed`, at `k - 1`.
    ends: Box<[u32]>,
    /// The lists one after another: the decode classes each prefill class pairs with, ascending.
    listed: Box<[u32]>,
    /// Where prefill class `k`'s first partners end in `first_listed`, at
    /// `k - 1`. Empty where no pair goes ahead of another.
    first_ends: Box<[u32]>,
    first_listed: Box<[u32]>,
}

impl PairClasses {
    /// Each side's classes are numbered from `1` in the order their first worker is given; a worker
    /// that pairs with nobody is class `0`.
    pub fn derive(prefills: &[Member<'_>], decodes: &[Member<'_>], mode: Pairing) -> Self {
        Derivation::default().whole(prefills, decodes, mode)
    }

    /// Each flag says whether the worker at that place was among the members derived, which stand
    /// in the lists' order; any other place takes class `0`.
    #[must_use]
    pub fn by_place(
        self,
        prefills: impl IntoIterator<Item = bool>,
        decodes: impl IntoIterator<Item = bool>,
    ) -> PartnerClasses {
        fn side(derived: &[(WorkerId, u32)], given: impl IntoIterator<Item = bool>) -> Box<[u32]> {
            let mut derived = derived.iter();
            let mut next = || {
                let member = derived.next();
                debug_assert!(member.is_some(), "a member derived for every place given");
                member.map_or(0, |&(_, class)| class)
            };
            let class = |given: bool| if given { next() } else { 0 };
            let classes = given.into_iter().map(class).collect();
            let left = derived.as_slice();
            debug_assert!(left.is_empty(), "a place given for every member derived");
            classes
        }
        PartnerClasses::derived(
            side(&self.prefills, prefills),
            side(&self.decodes, decodes),
            [self.ends, self.listed],
            [self.first_ends, self.first_listed],
        )
    }

    /// Each prefill with its class, in the order given: `0` for a prefill no decode pairs with,
    /// else a class numbered from `1`.
    pub fn prefills(&self) -> &[(WorkerId, u32)] {
        &self.prefills
    }

    /// Each decode with its class, in the order given: `0` for a decode no prefill pairs with, else
    /// a class numbered from `1`.
    pub fn decodes(&self) -> &[(WorkerId, u32)] {
        &self.decodes
    }

    /// How many prefill classes there are: the distinct partner lists.
    pub fn classes(&self) -> u32 {
        self.ends.len() as u32
    }

    /// How many entries the lists hold together: with the classes' count, the table's size.
    pub fn entries(&self) -> usize {
        self.listed.len()
    }

    /// Which classes pair, as a pair decision reads it beside its rows.
    pub fn table(&self) -> PairTable<'_> {
        PairTable::new(&self.ends, &self.listed)
    }

    /// The partner list of prefill class `class`: the decodes of the classes it pairs with, as
    /// indexes into the decodes given, in that order; empty for class `0` and for a class past the
    /// last.
    pub fn list(&self, class: u32) -> Vec<u32> {
        let listed = self.table().of(&class);
        let partner = |&(_, &(_, decode)): &(u32, &(WorkerId, u32))| {
            decode != 0 && listed.binary_search(&decode).is_ok()
        };
        let partners = (0u32..).zip(self.decodes.iter()).filter(partner);
        partners.map(|(at, _)| at).collect()
    }

    /// How many pairs the classes hold: for each prefill, the decodes of its list.
    pub fn pairs(&self) -> usize {
        self.prefills
            .iter()
            .map(|&(_, class)| self.list(class).len())
            .sum()
    }
}

fn hash(thing: impl Hash) -> u64 {
    FxBuildHasher.hash_one(thing)
}

const STEP: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Default)]
struct Numbering {
    taken: FxHashMap<u64, u32>,
}

impl Numbering {
    fn clear(&mut self) {
        self.taken.clear();
    }

    fn number(&mut self, mut hash: u64, next: u32, same: impl Fn(u32) -> bool) -> (u32, bool) {
        loop {
            match self.taken.entry(hash) {
                Entry::Vacant(vacant) => {
                    vacant.insert(next);
                    return (next, true);
                }
                Entry::Occupied(taken) if same(*taken.get()) => return (*taken.get(), false),
                Entry::Occupied(_) => hash = hash.wrapping_add(STEP),
            }
        }
    }
}

fn numbered(
    lists: &[Vec<u32>],
    numbering: &mut Numbering,
    of: &mut Vec<u32>,
    firsts: &mut Vec<usize>,
) {
    numbering.clear();
    of.clear();
    firsts.clear();
    for (at, list) in lists.iter().enumerate() {
        if list.is_empty() {
            of.push(0);
            continue;
        }
        let same = |number: u32| lists[firsts[number as usize]] == *list;
        let (number, new) = numbering.number(hash(list), firsts.len() as u32, same);
        if new {
            firsts.push(at);
        }
        of.push(number + 1);
    }
}

#[derive(Clone, Copy)]
struct Slot {
    first: usize,
}

#[derive(Default)]
struct Offered {
    of: Vec<u32>,
    slots: Vec<Slot>,
}

impl Offered {
    fn first<'a>(&self, pool: &[Member<'a>], slot: u32) -> Member<'a> {
        pool[self.slots[slot as usize].first]
    }

    fn number<'a>(&mut self, pool: &[Member<'a>], numbering: &mut Numbering) {
        numbering.clear();
        let mut before: Option<(Offer<'a>, u32)> = None;
        for (at, member) in pool.iter().enumerate() {
            let offer = member.offer();
            let slot = match before {
                Some((same, slot)) if same == offer => slot,
                _ => {
                    let same = |slot| self.first(pool, slot).offer() == offer;
                    let next = self.slots.len() as u32;
                    let (slot, new) = numbering.number(hash(offer), next, same);
                    if new {
                        self.slots.push(Slot { first: at });
                    }
                    before = Some((offer, slot));
                    slot
                }
            };
            self.of.push(slot);
        }
    }
}

#[derive(Default)]
struct Work {
    numbering: Numbering,
    rows: Vec<Vec<u32>>,
    columns: Vec<Vec<u32>>,
    row_class: Vec<u32>,
    row_firsts: Vec<usize>,
    column_class: Vec<u32>,
    column_firsts: Vec<usize>,
    list: Vec<u32>,
    ends: Vec<u32>,
    listed: Vec<u32>,
    first_ends: Vec<u32>,
    first_listed: Vec<u32>,
}

/// Two rows are one class only where they pair first alike.
fn named(at: u32, first: bool) -> u32 {
    at << 1 | u32::from(first)
}

#[derive(Default)]
struct Derivation {
    sides: [Offered; 2],
    verdicts: Vec<Vec<Verdict>>,
    work: Work,
}

impl Derivation {
    fn whole<'a>(
        mut self,
        prefills: &[Member<'a>],
        decodes: &[Member<'a>],
        mode: Pairing,
    ) -> PairClasses {
        let Self {
            sides: [prefill, decode],
            verdicts,
            work,
        } = &mut self;
        prefill.number(prefills, &mut work.numbering);
        decode.number(decodes, &mut work.numbering);
        let (rows, columns) = (prefill.slots.len(), decode.slots.len());
        verdicts.resize_with(rows, Vec::new);
        let firsts: Vec<Member<'a>> = (0..columns as u32)
            .map(|slot| decode.first(decodes, slot))
            .collect();
        for (row, slot) in verdicts.iter_mut().zip(0..rows as u32) {
            let offer = prefill.first(prefills, slot);
            let judged = |beside: &Member<'a>| Verdict::of(&offer, beside, mode);
            row.extend(firsts.iter().map(judged));
        }
        self.class();
        self.classes(prefills, decodes)
    }

    fn class(&mut self) {
        let Self {
            sides: [prefill, decode],
            verdicts,
            work,
        } = self;
        let rows = &mut work.rows;
        rows.resize_with(prefill.slots.len(), Vec::new);
        for (row, verdicts) in rows.iter_mut().zip(&*verdicts) {
            let paired = |(at, verdict): (u32, &Verdict)| match verdict {
                Verdict::Pairs => Some(named(at, true)),
                Verdict::Behind => Some(named(at, false)),
                Verdict::Apart => None,
            };
            row.extend((0u32..).zip(verdicts).filter_map(paired));
        }
        let numbering = &mut work.numbering;
        numbered(rows, numbering, &mut work.row_class, &mut work.row_firsts);
        let columns = &mut work.columns;
        columns.resize_with(decode.slots.len(), Vec::new);
        for (class, &first) in (1u32..).zip(&work.row_firsts) {
            for &offer in &rows[first] {
                columns[(offer >> 1) as usize].push(named(class, offer & 1 != 0));
            }
        }
        let firsts = &mut work.column_firsts;
        numbered(columns, numbering, &mut work.column_class, firsts);
        let list = &mut work.list;
        let class_of = |offer: &u32| work.column_class[(offer >> 1) as usize];
        let tables = [
            (&mut work.ends, &mut work.listed, false),
            (&mut work.first_ends, &mut work.first_listed, true),
        ];
        for (ends, listed, first_alone) in tables {
            for &first in &work.row_firsts {
                let offers = rows[first].iter();
                let offers = offers.filter(|&&offer| !first_alone || offer & 1 != 0);
                list.clear();
                list.extend(offers.map(class_of));
                list.sort_unstable();
                list.dedup();
                listed.extend_from_slice(list);
                ends.push(listed.len() as u32);
            }
        }
        if work.first_listed.is_empty() || work.first_listed == work.listed {
            work.first_ends.clear();
            work.first_listed.clear();
        }
        let table = PairTable::new(&work.ends, &work.listed);
        debug_assert_eq!(table.validate(), Ok(()));
        let partners = FirstPartners::new(&work.first_ends, &work.first_listed);
        debug_assert_eq!(partners.within(&table), Ok(()));
    }

    fn classes(&self, prefills: &[Member<'_>], decodes: &[Member<'_>]) -> PairClasses {
        let work = &self.work;
        let classed = |offered: &Offered, classes: &[u32], pool: &[Member<'_>]| {
            let of = |(at, &slot): (usize, &u32)| (pool[at].id, classes[slot as usize]);
            offered.of.iter().enumerate().map(of).collect()
        };
        PairClasses {
            prefills: classed(&self.sides[0], &work.row_class, prefills),
            decodes: classed(&self.sides[1], &work.column_class, decodes),
            ends: work.ends.as_slice().into(),
            listed: work.listed.as_slice().into(),
            first_ends: work.first_ends.as_slice().into(),
            first_listed: work.first_listed.as_slice().into(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Pairs,
    Behind,
    Apart,
}

impl Verdict {
    fn of(prefill: &Member<'_>, decode: &Member<'_>, mode: Pairing) -> Self {
        let specific = runtime_specific(prefill.wires);
        if specific != runtime_specific(decode.wires) {
            return Self::Apart;
        }
        // On the runtime-specific side the wire's fact has already refused two known runtimes
        // that differ, so a pair that stands there goes behind where either runtime is unknown.
        let unknown = || prefill.known_runtime().is_none() || decode.known_runtime().is_none();
        match wire_mismatch(prefill, decode, mode) {
            Some(_) => Self::Apart,
            None if specific && unknown() => Self::Behind,
            None => Self::Pairs,
        }
    }
}
