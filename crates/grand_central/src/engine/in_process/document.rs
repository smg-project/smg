use std::{
    cell::Cell,
    num::NonZeroU16,
    ops::Deref,
    rc::Rc,
    sync::{atomic::Ordering, Arc, OnceLock},
    time::Instant,
};

use parking_lot::Mutex;
use tracing::{info, warn};

use super::{first_ask::FirstAsk, labels, loaded::Loaded, next_applied, InProcess};
use crate::{
    document::spec::{AppliedSpec, Pairing},
    engine::{
        decision::{Decision, PairSide, ShadowKind},
        explain::{
            shadow::{ShadowCount, ShadowCounts, ShadowSide, Shadowed, ShadowsRead, SHADOW_ROWS},
            DecisionRecord, Samples,
        },
        framework::{
            admission::{DeferredPayloads, LoadDefer},
            ShadowRows, Stood, CANARIES, SHADOWS,
        },
        sticky_sessions::SessionVerdict,
        view::{fingerprint, Phase},
    },
    names::{numbered, ProfileCollapses},
    stages::Lifecycle,
    store::{GatewayId, StaleGeneration},
    tracking::{
        lease::{EventKind, EventSet, Membership},
        placement::Told,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PairBeside {
    Nothing,
    Shadows,
    Judges,
    Holds,
}

#[derive(Debug)]
pub(in crate::engine) struct InForce {
    pub(super) spec: AppliedSpec,
    pub(in crate::engine) applied: u64,
    hears: EventSet,
    hears_beside_table: EventSet,
    pub(super) leases_or_samples: bool,
    pub(super) owes_sends_alone: bool,
    pub(super) single_first: SingleFirst,
    pub(super) first_ask: FirstAsk,
    labels: Box<[(&'static str, Told)]>,
    pub(super) signals: bool,
    pub(super) labels_road: bool,
    pub(super) holds_labels: bool,
    pub(super) picks_labelled: bool,
    pub(super) matches_requests: bool,
    pub(super) picks_retries: bool,
    pub(super) asks_ahead: bool,
    pub(super) keepers_read_signals: bool,
    pub(super) reads_loads: bool,
    pub(super) any_shadow: bool,
    pub(super) pair_beside: PairBeside,
    held_bands: (i32, i32),
    pub(super) cuts_bands: bool,
    pub(super) least_cap: i32,
    pub(super) settles: bool,
    pub(super) lists: bool,
    pub(super) settles_alone: bool,
    pub(super) counts_ended: bool,
    tells_ends: bool,
    tells_in_line: u64,
    tells_own: u64,
    unborne: Option<u64>,
    pub(super) any_second: bool,
    pub(super) admits: bool,
    pub(super) charges: bool,
    pub(super) limits_estimate: bool,
    pub(super) sizes: bool,
    pub(super) sizes_encode: bool,
    pub(super) load_limits_encoders: bool,
    pub(super) fronts_first_asks: bool,
    pub(super) samples: bool,
    kept: Mutex<Samples>,
    shadow_tables: OnceLock<Box<ShadowCounts>>,
    named: Box<[Named]>,
    pub(super) thread_keeps_under: u64,
    /// What a placement owing its send under no lease takes of the document counting it: zero (no
    /// end), or under an admission's load limit one above [`Self::applied`] while a `u32` holds it.
    pub(super) ends_unleased: u32,
}

#[derive(Debug)]
struct Named {
    binding: u32,
    name: Box<str>,
    number: Option<NonZeroU16>,
    document: Option<crate::sync_barrier::SyncBox<InForce>>,
}

pub(super) type Nameable<'d> = (Option<&'d InForce>, Option<NonZeroU16>);

#[derive(Debug)]
pub(super) struct NoSuchProfile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SingleFirst {
    Decision,
    Place,
    Target,
    Key,
    Drawn,
    Owing,
}

const PAIRING: u8 = 0b11;
const OFF: u8 = 0;
const LENIENT: u8 = 1;
const STRICT: u8 = 2;
const SAMPLES: u8 = 0b100;
const ISSUES: u8 = 0b1000;

pub(super) const fn pairing_of(words: u8) -> Pairing {
    match words & PAIRING {
        OFF => Pairing::Off,
        STRICT => Pairing::Strict,
        _ => Pairing::Lenient,
    }
}

const NAMES: u8 = 0b1_0000;

pub(super) const fn samples_of(words: u8) -> bool {
    words & SAMPLES != 0
}

pub(super) const fn issues_of(words: u8) -> bool {
    words & ISSUES != 0
}

pub(super) const fn names_of(words: u8) -> bool {
    words & NAMES != 0
}

#[cfg(feature = "follower")]
const HOLDS: u8 = 0b10_0000;

#[cfg(feature = "follower")]
pub(super) const fn holds_of(words: u8) -> bool {
    words & HOLDS != 0
}

const RINGS: u8 = 0b100_0000;

pub(super) const fn rings_of(words: u8) -> bool {
    words & RINGS != 0
}

const PUTS_OUT: u8 = 0b1000_0000;

pub(super) const fn puts_out_of(words: u8) -> bool {
    words & PUTS_OUT != 0
}

const ESTIMATE_DEPTH_WARNED: usize = 256;

impl InForce {
    fn warn_of_estimate_depth(spec: &AppliedSpec) {
        let depth_blocks = spec.max_block_hashes();
        let engine = spec.engine();
        let by_match = engine.matches_by_estimate();
        let by_line = engine.admitted().is_some_and(|admitted| admitted.sized());
        if (by_match || by_line) && depth_blocks <= ESTIMATE_DEPTH_WARNED {
            warn!(
                generation = spec.generation(),
                depth_blocks,
                by_match,
                by_line,
                "a binding's match or an admission's load limit reads a request's estimated uncached tokens, and a hashed source of that estimate reads no deeper than `view.max_block_hashes` blocks of a prompt: what a worker holds past that depth counts as uncached there"
            );
        }
    }

    fn warn_of_keyless_rings(spec: &AppliedSpec) {
        let places = spec.keyless_rings();
        if places.is_empty() {
            return;
        }
        let places: Vec<String> = places.iter().map(u32::to_string).collect();
        warn!(
            generation = spec.generation(),
            bindings = %places.join(", "),
            "a binding reads no source of a routing key, and a profile it names scores by a consistent-hash stage with no prefix_tokens: no request of the binding carries a key, and that stage scores every worker 0 for a request with none"
        );
    }

    fn warn_of_unordering_scorers(spec: &AppliedSpec) {
        let profiles = spec.engine().profiles();
        let mut bucket = Vec::new();
        let mut other = Vec::new();
        for hit in spec.unordering_scorers() {
            let Some(profile) = profiles.get(usize::from(hit.profile)) else {
                continue;
            };
            let (at, side, profile) = (hit.binding, hit.phase.name(), profile.name.as_str());
            let tag = if hit.by_override { ", override" } else { "" };
            if hit.scorer == "bucket" && hit.phase != Phase::Prefill {
                bucket.push(format!("{at} ({side}{tag}, profile {profile})"));
            } else {
                let scorer = hit.scorer;
                other.push(format!(
                    "{at} ({side}{tag}, profile {profile}, scorer {scorer})"
                ));
            }
        }
        if !bucket.is_empty() {
            warn!(
                generation = spec.generation(),
                bindings = %bucket.join(", "),
                "a non-prefill binding or side can run a `bucket` scorer, which only scores `prefill` and returns `0.0` for every worker outside `prefill` (degrading to random routing when it is the sole scorer under `best`)"
            );
        }
        if !other.is_empty() {
            warn!(
                generation = spec.generation(),
                bindings = %other.join(", "),
                "a binding or side can run a scorer whose `orders_at` is false for that phase, so it returns an equal score for every worker on that side (degrading to random routing when it is the sole scorer under `best`)"
            );
        }
    }

    fn warn_of_unclaimed_priorities(spec: &AppliedSpec) {
        let unclaimed: Vec<String> = spec
            .engine()
            .unclaimed_priorities()
            .map(|(value, at)| format!("{value} ({at})"))
            .collect();
        if unclaimed.is_empty() {
            return;
        }
        warn!(
            generation = spec.generation(),
            values = %unclaimed.join(", "),
            "no request can claim these values of `view.priority`, which stand above every tenant's cap, so a request that carries one is cut to its tenant's cap: write a `max_priority` under `tenants`, for the tenants that may claim them or for `\"*\"`"
        );
    }

    fn warn_of_unreferenced_priority_header(spec: &AppliedSpec) {
        let Some((index, header)) = spec.unreferenced_priority_header() else {
            return;
        };
        warn!(
            generation = spec.generation(),
            path = %format!("view.headers[{index}]"),
            header = %header,
            "the priority header is listed in `view.headers` with no binding match, canary, routing key, header-reading custom stage, or plugin exposing it: `view.priority` reads it directly from the request, so this entry has no effect on priority and can be removed"
        );
    }

    fn warn_of_unreached_queues(spec: &AppliedSpec) {
        if spec.host_warns_unreached_queues()
            || !spec
                .engine()
                .admitted()
                .is_some_and(|on| on.queues_requests())
        {
            return;
        }
        let (highest, cut) =
            spec.engine()
                .queues_out_of_reach(0, std::iter::empty::<&str>(), |_| Some(0));
        let admissions: Vec<&str> = cut.collect();
        if admissions.is_empty() {
            return;
        }
        warn!(
            generation = spec.generation(),
            highest,
            admissions = %admissions.join(", "),
            "a scheduler queue sits above the highest priority reachable under `view.priority` and `tenants`: check `view.priority` and `tenants.*.max_priority`, or lower the priority of the queue that takes band {highest}"
        );
    }

    fn warn_of_unreached_preemptible(spec: &AppliedSpec) {
        let paths = spec.unreached_preemptible();
        if paths.is_empty() {
            return;
        }
        warn!(
            generation = spec.generation(),
            queues = %paths.join(", "),
            "a queue writes `preemptible`, and no queue over it writes `can_preempt: true`: nothing evicts a request of the queue, so the word has no effect"
        );
    }

    fn say_of_one_host_alone(spec: &AppliedSpec) {
        let admitted = spec.engine().admitted();
        if admitted.is_some_and(|admitted| admitted.alone()) {
            info!(
                generation = spec.generation(),
                "an admission's `share` is `auto` and this host states no count of hosts: it is one host alone, and takes the whole of each load limit and each rate limit"
            );
        }
    }

    fn warn_of_pairs_behind_singles(spec: &AppliedSpec) {
        let behind = spec.engine().pairs_behind_singles();
        if behind.is_empty() {
            return;
        }
        let places: Vec<String> = behind
            .iter()
            .map(|(pair, single)| format!("{pair} behind {single}"))
            .collect();
        warn!(
            generation = spec.generation(),
            bindings = %places.join(", "),
            "a binding of pd-pair or epd stands behind a binding of the single plan that shares a model with it: a pair's request that the single binding matches is declined, so write the pair's bindings first"
        );
    }

    fn warn_of_hidden_bindings(spec: &AppliedSpec) {
        let hidden = spec.engine().hidden_bindings();
        if hidden.is_empty() {
            return;
        }
        let places: Vec<String> = hidden
            .iter()
            .map(|(binding, first)| format!("{binding} behind {first}"))
            .collect();
        warn!(
            generation = spec.generation(),
            bindings = %places.join(", "),
            "a binding stands behind one of its plan that asks nothing of a request and matches every model it matches: that one takes each of its requests, so write it first or remove it"
        );
    }

    pub(super) fn of(spec: AppliedSpec) -> Self {
        let generation = spec.generation();
        let mut collapses = ProfileCollapses::default();
        let document = Self::build(spec, None, &mut collapses);
        collapses.warn(generation);
        document
    }

    fn build(mut spec: AppliedSpec, base: Option<u64>, collapses: &mut ProfileCollapses) -> Self {
        let applied = next_applied();
        let thread_keeps_under = base.unwrap_or(applied);
        spec.hold_under(applied, thread_keeps_under);
        let ends_unleased = match u32::try_from(applied) {
            Ok(number) if spec.engine().ends_sends() => number.checked_add(1).unwrap_or(0),
            _ => 0,
        };
        let named = spec.take_named().into_iter().map(|named| Named {
            binding: named.binding,
            number: numbered(&named.name),
            name: named.name,
            document: named.spec.map(|spec| {
                crate::sync_barrier::SyncBox::new(Self::build(
                    spec.into_inner(),
                    Some(thread_keeps_under),
                    collapses,
                ))
            }),
        });
        let named = named.collect();
        let samples = spec.engine().explain_sample() != 0;
        // `tells_ends` reads the whole set, the true-up's words included, unlike
        // [`InForce::hears`]: a limit's true-up takes the end of a lease.
        let hears = spec.engine().hears_untrued();
        let hears_beside_table = spec.engine().hears_beside_table();
        let tells_ends = spec.engine().hears().contains(EventKind::Completed);
        let counts_ended = spec.engine().counting_ended().next().is_some();
        let needs = spec.needs();
        let seat_flags = spec.engine().seat_flags();
        let any_shadow = seat_flags & SHADOWS != 0;
        let any_second = seat_flags & (SHADOWS | CANARIES) != 0
            || (spec.engine().matches_requests() && needs.affinity);
        let engine = spec.engine();
        let held_bands = engine.admitted().and_then(|admitted| admitted.held_bands());
        let cuts_bands = engine.cuts_bands();
        let least_cap = engine.least_cap();
        let on = engine.admitted();
        let settles = on.is_some_and(|on| on.trues_up());
        let lists = on.is_some_and(|on| on.puts_out());
        let admits = on.is_some();
        let charges = on.is_some_and(|on| on.has_limits());
        let sizes = on.is_some_and(|on| on.sized());
        let sizes_encode = sizes && engine.sizes_epd();
        let load_limits_encoders = on.is_some_and(|on| on.reads_encoders());
        let holds_labels = engine.holds_labels();
        // Not under a shadow: its profile decides on the same borrow of the thread's buffers.
        let fronts_first_asks = engine.fronts_by_rank()
            && !any_shadow
            && !samples
            && !hears.contains(EventKind::Issued);
        let leases_or_samples = hears.intersects(EventSet::LEASE) || samples;
        let owes_sends_alone = engine.owes_sends_alone();
        let told = |at| Told::of(tells_ends, !engine.placed_by_rule(at));
        let labels = labels::of(&spec, collapses);
        let labels = labels.iter().zip(0u16..);
        let labels = labels.map(|(label, at)| (*label, told(at))).collect();
        let (first_ask, single_first) = FirstAsk::of(
            &spec,
            hears_beside_table,
            leases_or_samples,
            samples,
            owes_sends_alone,
        );
        Self {
            hears,
            hears_beside_table,
            leases_or_samples,
            owes_sends_alone,
            single_first,
            first_ask,
            labels,
            signals: needs.signal_cells,
            labels_road: holds_labels || admits,
            holds_labels,
            picks_labelled: !leases_or_samples && engine.picks_labelled(),
            matches_requests: engine.matches_requests(),
            picks_retries: !leases_or_samples && engine.some_retry_alone(),
            asks_ahead: needs.signal_cells || holds_labels || admits,
            keepers_read_signals: engine.keepers_read_signals(),
            reads_loads: engine.reads_decision_loads() || needs.signal_cells,
            any_shadow,
            pair_beside: match (held_bands, admits, any_shadow) {
                (Some(_), _, _) => PairBeside::Holds,
                (None, true, _) => PairBeside::Judges,
                (None, false, true) => PairBeside::Shadows,
                (None, false, false) => PairBeside::Nothing,
            },
            held_bands: held_bands.unwrap_or((1, 0)),
            cuts_bands,
            least_cap,
            settles,
            lists,
            settles_alone: settles && !lists,
            counts_ended,
            tells_ends,
            tells_in_line: spec.generation(),
            tells_own: spec.generation(),
            unborne: None,
            any_second,
            admits,
            charges,
            limits_estimate: on.is_some_and(|on| on.takes_estimates()),
            sizes,
            sizes_encode,
            load_limits_encoders,
            fronts_first_asks,
            samples,
            kept: Mutex::default(),
            spec,
            applied,
            shadow_tables: OnceLock::new(),
            named,
            thread_keeps_under,
            ends_unleased,
        }
    }

    /// The number apart is the one above the document's own, and the apply of the document bearing
    /// it stores the engine's number first: must agree with `number_first`.
    pub(super) fn behind(mut self, standing: Option<&Self>) -> Self {
        let own = self.spec.generation();
        self.unborne = match standing {
            None => own.checked_sub(1),
            Some(stood) => {
                let below = own.checked_sub(1);
                let between = below.filter(|below| *below > stood.spec.generation());
                stood.unborne.or(between)
            }
        };
        let unborne = self.unborne;
        let apart = |own: u64| own.checked_add(1).or(unborne).unwrap_or(own);
        if self.pair_beside == PairBeside::Holds || self.settles || self.lists {
            self.tells_in_line = apart(own);
        }
        if self.settles || self.lists {
            self.tells_own = self.tells_in_line;
        }
        let named = self.named.iter_mut();
        for named in named.filter_map(|named| named.document.as_deref_mut()) {
            if named.pair_beside == PairBeside::Holds || named.settles || named.lists {
                named.tells_in_line = apart(named.spec.generation());
            }
            if named.settles || named.lists {
                named.tells_own = named.tells_in_line;
            }
        }
        self
    }

    #[inline(always)]
    pub(super) const fn tells_in_line(&self) -> u64 {
        self.tells_in_line
    }

    #[inline(always)]
    pub(super) const fn tells_own(&self) -> u64 {
        self.tells_own
    }

    pub(super) fn words(&self) -> u8 {
        let pairing = match self.spec.pairing() {
            Pairing::Off => OFF,
            Pairing::Lenient => LENIENT,
            Pairing::Strict => STRICT,
        };
        let samples = if self.samples { SAMPLES } else { 0 };
        let issues = if self.spec.issues_session_ids() {
            ISSUES
        } else {
            0
        };
        let names = if self.spec.engine().names_any() {
            NAMES
        } else {
            0
        };
        let rings = if self.spec.needs().ring { RINGS } else { 0 };
        let words = pairing | samples | issues | names | rings;
        let words = words | if self.lists { PUTS_OUT } else { 0 };
        #[cfg(feature = "follower")]
        {
            let engine = self.spec.engine();
            let admitted = engine.admitted();
            if engine.host_holds() && admitted.is_some_and(|held| held.enforces()) {
                return words | HOLDS;
            }
        }
        words
    }

    pub(super) fn named(
        &self,
        binding: u32,
        name: &[u8],
    ) -> Result<Option<Nameable<'_>>, NoSuchProfile> {
        let by_name = |named: &Named| named.name.as_bytes().cmp(name);
        let found = self.nameable(binding, |allowed| allowed.binary_search_by(by_name).ok())?;
        Ok(found.map(|named| (named.document.as_deref(), named.number)))
    }

    pub(super) fn kept(
        &self,
        binding: u32,
        number: NonZeroU16,
    ) -> Result<Option<&Self>, NoSuchProfile> {
        let by_number = |named: &Named| named.number == Some(number);
        let found = self.nameable(binding, |allowed| allowed.iter().position(by_number))?;
        Ok(found.and_then(|named| named.document.as_deref()))
    }

    #[cfg(feature = "follower")]
    pub(super) fn name_of(&self, number: NonZeroU16) -> Option<&str> {
        let mut kept = self.named.iter();
        let kept = kept.find(|named| named.number == Some(number))?;
        Some(&kept.name)
    }

    #[cfg(feature = "follower")]
    pub(super) fn number_for(
        &self,
        mut places: impl Iterator<Item = usize>,
        name: &[u8],
    ) -> Option<NonZeroU16> {
        places.find_map(|at| {
            let binding = u32::try_from(at).ok()?;
            self.named(binding, name).ok().flatten()?.1
        })
    }

    fn nameable(
        &self,
        binding: u32,
        find: impl FnOnce(&[Named]) -> Option<usize>,
    ) -> Result<Option<&Named>, NoSuchProfile> {
        let from = self.named.partition_point(|named| named.binding < binding);
        let upto = self.named.partition_point(|named| named.binding <= binding);
        let allowed = &self.named[from..upto];
        if allowed.is_empty() {
            let says = self.spec.engine().lets_name(binding);
            return if says { Err(NoSuchProfile) } else { Ok(None) };
        }
        let at = find(allowed).ok_or(NoSuchProfile)?;
        Ok(Some(&allowed[at]))
    }

    fn named_documents(&self) -> impl Iterator<Item = &Self> {
        self.named
            .iter()
            .filter_map(|named| named.document.as_deref())
    }

    #[inline]
    pub(super) fn takes(&self, kind: EventKind) -> bool {
        self.hears.contains(kind)
    }

    #[inline]
    pub(super) fn reads_best_rows(&self) -> bool {
        self.samples || self.takes(EventKind::Issued)
    }

    #[inline]
    pub(super) fn hears_leases(&self) -> bool {
        self.hears.intersects(EventSet::LEASE)
    }

    #[inline]
    pub(super) fn hears_leases_of(&self, verdict: SessionVerdict) -> bool {
        let hears = match verdict {
            SessionVerdict::None => self.hears_beside_table,
            _ => self.hears,
        };
        hears.intersects(EventSet::LEASE)
    }

    #[inline]
    pub(super) fn hears_leases_of_pair(&self, keyed: bool) -> bool {
        self.hears_beside_table.intersects(EventSet::LEASE)
            || (keyed && self.hears.intersects(EventSet::LEASE))
    }

    #[inline]
    pub(super) const fn holds_band(&self, priority: i32) -> bool {
        self.held_bands.0 <= priority && priority <= self.held_bands.1
    }

    #[inline]
    pub(super) fn label_at(&self, position: u16) -> &'static str {
        let label = self.labels.get(usize::from(position));
        label.map_or("", |(label, _)| *label)
    }

    #[inline]
    pub(super) fn told_at(&self, position: u16) -> (&'static str, Told) {
        let told = self.labels.get(usize::from(position));
        told.copied()
            .unwrap_or_else(|| ("", Told::of(self.tells_ends, true)))
    }

    /// Asked the document's own generation or one above it, it answers every stage the document
    /// kept: a caller that may hold such a lease tests the number first.
    #[inline]
    pub(super) fn stood_at(&self, generation: u64) -> Stood<'_> {
        self.spec.engine().stood_by(generation)
    }

    #[cfg(feature = "controller")]
    fn hearing(&self, generation: u64) -> Option<Stood<'_>> {
        match generation.cmp(&self.spec.generation()) {
            std::cmp::Ordering::Equal => Some(self.spec.engine().stands()),
            std::cmp::Ordering::Less => Some(self.stood_at(generation)),
            std::cmp::Ordering::Greater => None,
        }
    }

    pub(super) fn keep_sample(
        &self,
        id: &[u8],
        binding: Option<u32>,
        at: Instant,
        decision: &Decision,
        shadow: Option<Shadowed>,
    ) {
        let taken = (at, GatewayId::LOCAL, id);
        let mut kept = self.kept.lock();
        kept.push(self.applied, binding, taken, decision, shadow, [None; 2]);
    }

    pub(super) fn kept_sample(&self, request_id: &[u8]) -> Option<DecisionRecord> {
        let own = {
            let kept = self.kept.lock();
            kept.find(self.applied, GatewayId::LOCAL, fingerprint(request_id))
        };
        let named = self.named_documents();
        let named = named.filter_map(|document| document.kept_sample(request_id));
        own.into_iter().chain(named).max_by_key(|record| record.at)
    }

    pub(super) fn count_shadow(&self, said: Shadowed, asked: ShadowSide) {
        let counts = self.shadow_tables.get_or_init(Box::<ShadowCounts>::default);
        let count = counts.of(said.binding, asked, said.kind);
        count.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn shadow_counts(&self, mut each: impl FnMut(ShadowCount)) -> u64 {
        let (engine, counts) = (self.spec.engine(), self.shadow_tables.get());
        let mut due = [[false; ShadowSide::COUNT]; SHADOW_ROWS];
        for at in (0..).take_while(|&at| engine.binding_at(at).is_some()) {
            let word = engine.shadow_at(at);
            let single = word.is_some_and(|(_, rows)| rows != ShadowRows::Sides);
            let [prefill, decode] = PairSide::BOTH.map(|side| engine.shadows_side(at, side));
            let row = &mut due[(at as usize).min(SHADOW_ROWS - 1)];
            for side in ShadowSide::ALL {
                row[side.index()] |= match side {
                    ShadowSide::Single => single,
                    ShadowSide::Prefill => prefill,
                    ShadowSide::Decode | ShadowSide::DecodeAgain => decode,
                };
            }
        }
        for (binding, due) in (0..).zip(due) {
            for side in ShadowSide::ALL.into_iter().filter(|side| due[side.index()]) {
                for kind in ShadowKind::ALL {
                    let cell = counts.map(|counts| counts.of(binding, side, kind));
                    let own = cell.map_or(0, |cell| cell.load(Ordering::Relaxed));
                    let named = self.named_documents();
                    let named = named.filter_map(|document| document.shadow_tables.get());
                    let named = named.map(|counts| counts.of(binding, side, kind));
                    let count = own + named.map(|cell| cell.load(Ordering::Relaxed)).sum::<u64>();
                    each(ShadowCount {
                        binding,
                        side,
                        kind,
                        count,
                    });
                }
            }
        }
        self.applied
    }

    pub(super) fn shadow_growth(
        &self,
        last: &mut ShadowsRead,
        mut each: impl FnMut(ShadowCount, u64),
    ) {
        last.under(self.applied);
        self.shadow_counts(|count| each(count, last.grew(count)));
    }
}

/// Each copy is one counted reference that keeps the document alive: a caller lets a handle go with
/// the work it asked it for.
#[derive(Clone, Debug)]
pub struct SpecHandle(pub(super) Arc<InForce>);

impl Deref for SpecHandle {
    type Target = AppliedSpec;

    fn deref(&self) -> &AppliedSpec {
        &self.0.spec
    }
}

impl SpecHandle {
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a store's world asks it for a deciding thread")
    )]
    pub(crate) fn under<'a>(&'a self, engine: &'a InProcess) -> Loaded<'a, 'a> {
        engine.under(&self.0)
    }
}

thread_local! {
    static KEPT: Cell<Option<Rc<Kept>>> = const { Cell::new(None) };
}

#[derive(Debug)]
struct Kept(Arc<InForce>);

/// Neither `Send` nor `Sync`: a future holding it across an await could run on no work-stealing
/// runtime, so every entry and the engine's task read the document in plain functions.
#[derive(Debug)]
pub(in crate::engine) struct AtEntry(Rc<Kept>);

impl Deref for AtEntry {
    type Target = InForce;

    #[inline(always)]
    fn deref(&self) -> &InForce {
        let Kept(document) = &*self.0;
        document
    }
}

impl<'d> Loaded<'_, 'd> {
    #[inline]
    pub(crate) fn told_at(self, position: u16) -> (&'static str, Told) {
        self.document.told_at(position)
    }

    /// `None` for a lease of a generation above that document's.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn hearing(self, generation: u64) -> Option<Stood<'d>> {
        self.document.hearing(generation)
    }
}

impl InProcess {
    /// Logs what an engine logs of `spec` where it takes a document. An engine logs it itself, so a
    /// host that runs one does not call this; a host that checks a document and starts no engine
    /// calls it behind its own check, so a document it refuses logs its refusal alone.
    pub fn warn_of_start(spec: &AppliedSpec) {
        InForce::warn_of_estimate_depth(spec);
        InForce::warn_of_keyless_rings(spec);
        InForce::warn_of_unordering_scorers(spec);
        InForce::warn_of_pairs_behind_singles(spec);
        InForce::warn_of_hidden_bindings(spec);
        InForce::warn_of_unclaimed_priorities(spec);
        InForce::warn_of_unreferenced_priority_header(spec);
        InForce::warn_of_unreached_queues(spec);
        InForce::warn_of_unreached_preemptible(spec);
        InForce::say_of_one_host_alone(spec);
    }

    /// A host must publish each worker list again with a fresh `ListCell` after `apply`; otherwise
    /// each apply adds a value to the list's cell chain that stays allocated until republished.
    pub fn apply(&self, mut spec: AppliedSpec) -> Result<(), StaleGeneration> {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        let held = self.telling.lock();
        let standing = self.document.load_full();
        let (stood, offered) = (standing.spec.generation(), spec.generation());
        if offered <= stood {
            self.spec_rejected();
            return Err(StaleGeneration {
                standing: stood,
                offered,
            });
        }
        // The program is asked of its workers ahead of the first change: a
        // panic of its code leaves the engine as the call found it.
        let ids = self.members.standing_ids();
        spec.share_sessions(Arc::clone(&self.sessions));
        spec.keep_from(&standing.spec);
        let next = Arc::new(InForce::of(spec).behind(Some(&*standing)));
        if let Some(admitted) = next.spec.engine().admitted() {
            admitted.share_active(Arc::clone(self.bookings.get_or_init(Arc::default)));
            if admitted.reads_in_flight() {
                admitted.share_in_flight_wake(
                    self.in_flight_wake_id(),
                    Arc::clone(&self.in_flight_wake.0),
                );
            }
        }
        Self::warn_of_start(&next.spec);
        // The stages built new hear the standing workers as joined before a decision reads them,
        // then the list; a count built new takes over between the two.
        let new = next.spec.engine().hearing(|made| made == offered);
        for id in ids.as_deref().unwrap_or_default() {
            let joined = Membership::Added(*id);
            self.hears(&new, &joined, |new, _| {
                self.word_caught(|| new.membership_stages_at(&joined, &|| 0));
            });
        }
        next.spec.engine().succeed(standing.spec.engine());
        if let Some(ids) = &ids {
            self.told(&new, &Membership::Snapshot(ids));
        }
        // One instant serves the settle and the follow behind it; at a later instant the follow
        // would drop the refill between.
        let turned = Instant::now();
        // The standing document's limits settle their counters as the last step ahead of the swap,
        // so each document's amounts pay only their own time.
        if standing.charges {
            if let Some(admitted) = standing.spec.engine().admitted() {
                admitted.settle(&self.clock, turned);
            }
        }
        // Behind the take-over and the settle: a limit writes its budget under the counters' locks,
        // which the old amounts paid.
        self.follow_hosts(&next, turned);
        let (number, words) = (next.applied, next.words());
        // Where the standing document set this number apart ([`InForce::behind`]), the number is
        // stored first, else a thread that kept it could meet this document's lease in line.
        let number_first = standing.tells_in_line() == offered;
        if number_first {
            self.applied.store(number, Ordering::Release);
        }
        // Under a load limit the counts take over once more, last before the store, and new ones
        // hear the list again.
        let list = ids.as_deref().map(Membership::Snapshot);
        let engine = next.spec.engine();
        engine.succeed_again(standing.spec.engine(), list.as_ref());
        // Told before the store, else a decision could file a ticket no turn comes for.
        if self.asks.load(Ordering::Acquire) {
            Self::hear_no_report(engine);
        }
        // The file of tickets is held from the store to the push; lock order: `telling`, then the
        // file, then the load limits' `kept` or the `feed`.
        let push = self.tickets.pushing();
        push.tells(&*next);
        // The digest a hello states is held from ahead of the store to behind it: a hello between
        // would state the standing document's digest with the new one in force.
        #[cfg(feature = "follower")]
        let mut digest = self.digest.0.lock();
        #[cfg(feature = "follower")]
        {
            *digest = next.spec.digest();
        }
        let reads_in_flight = next
            .spec
            .engine()
            .admitted()
            .is_some_and(|admitted| admitted.reads_in_flight());
        if reads_in_flight {
            self.reads_in_flight.store(true, Ordering::Release);
        }
        self.keep_bookings(&next);
        self.document.store(next);
        // A case's step runs here, behind the store.
        #[cfg(test)]
        tests::run_behind_the_store();
        #[cfg(feature = "follower")]
        drop(digest);
        // Unless stored first above, the number follows the document, so an entry that reads the
        // new number finds the new document.
        if !number_first {
            self.applied.store(number, Ordering::Release);
        }
        self.reads_in_flight
            .store(reads_in_flight, Ordering::Release);
        // The words are stored behind the number, so an entry made behind a read of the next word
        // finds the next document.
        self.words.store(words, Ordering::Release);
        self.members.owe_read();
        self.loads.handed_again();
        // A ticket stays with the admission of its name: the document
        // that stands now says whether it still waits. The push ends the
        // hold of the file that the store began.
        let wakes = push.applied(&*self.document.load_full(), Instant::now());
        self.spec_applied();
        drop(held);
        drop(wakes);
        Ok(())
    }

    #[inline(always)]
    pub(in crate::engine) fn in_force(&self) -> AtEntry {
        let applied = self.applied.load(Ordering::Acquire);
        let kept = KEPT.try_with(|slot| {
            let kept = match slot.take() {
                Some(kept) if kept.0.applied == applied => kept,
                _ => self.read_anew(),
            };
            slot.set(Some(Rc::clone(&kept)));
            kept
        });
        AtEntry(kept.unwrap_or_else(|_| self.read_anew()))
    }

    /// A thread keeps the standing document between an apply's two stores; a lease of the newer
    /// generation must still be decided and counted in the cell's document, where it booked.
    #[inline(always)]
    pub(in crate::engine) fn in_force_for(&self, generation: u64) -> AtEntry {
        let doc = self.in_force();
        if generation > doc.spec.generation() {
            AtEntry(self.read_anew())
        } else {
            doc
        }
    }

    #[cold]
    #[inline(never)]
    fn read_anew(&self) -> Rc<Kept> {
        Rc::new(Kept(self.document.load_full()))
    }

    #[inline(always)]
    pub(in crate::engine) fn under<'d>(&self, document: &'d InForce) -> Loaded<'_, 'd> {
        Loaded {
            object: self,
            document,
            reserved: None,
            #[cfg(feature = "controller")]
            list_revision: None,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/document/tests.rs"]
pub(super) mod tests;
