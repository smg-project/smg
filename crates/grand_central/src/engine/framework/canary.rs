//! A binding's canary: a second profile whose answer serves a share of the binding's requests,
//! unlike a shadow's, which is only counted.

use super::{
    live_sides, placed_by, side_reads_another_column, slot, Engine, HeadPlaces, HeaderAsked, Marks,
    Plan, ShadowRows, Tenant, CANARIES, PAIR_CANARIES, PHASES,
};
#[cfg(feature = "in-process")]
use super::{rest_under, ByBinding, Drawn, DrawnPair, Scratch, DRAW_FROM};
#[cfg(feature = "in-process")]
use crate::engine::{
    decision::Decision,
    view::{Candidate, Constraints, PoolFacts},
};
use crate::{
    document::spec::{Assignment, Needs},
    engine::{
        decision::PairSide,
        view::{Phase, RequestFacts},
    },
    Draw,
};

/// Each is printed by the validator before "is not in this build".
const ROWS_ANOTHER_WAY: &str =
    "a canary profile that reads affinity rows another way than its binding's profile (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";
const ROWS_BESIDE_A_MATCH: &str = "a canary profile that reads affinity rows of its own in a document that matches by a fact of the request";
const ROWS_BESIDE_A_SHADOW: &str =
    "a canary profile that reads affinity rows of its own beside a compare profile";
const ROWS_ON_A_SIDE: &str =
    "a canary profile that reads affinity rows of its own on a pair's side";
const RING_OF_ITS_OWN: &str = "a canary profile that reads a hash ring by a place of its own";

/// `CANARY` parameter of [`Engine::decide_as`]: the binding's own profile decides.
pub(super) const OWN: u8 = 0;
pub(super) const TAKEN: u8 = 1;
pub(super) const ASKED: u8 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CanaryBy {
    Share(u8),
    Tenants(Box<[Tenant]>),
    Header(HeaderAsked),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Canary {
    pub(super) profile: u16,
    /// `Some` on every pair's canary: `canary_at` reads `None` as a single's.
    pub(super) decode: Option<u16>,
    /// `None`: the binding's own encode profile picks the encoders.
    pub(super) encode: Option<u16>,
    by: CanaryBy,
    pub(super) placing: Assignment,
    pub(super) unnamed: bool,
    ring_apart: bool,
    holds: bool,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) enum NumberHolds<'e> {
    No,
    Every,
    Taken(&'e Canary),
}

impl Canary {
    pub(super) fn at(&self) -> usize {
        usize::from(self.profile)
    }

    /// A host then reads its holders table by the canary profile's cap, ruling and record; a
    /// request the canary leaves is named no holder.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn holds_alone(&self) -> bool {
        self.holds
    }

    /// `None` for a canary whose profile reads what is stated for the binding's own; otherwise a
    /// request the canary takes states this profile's places.
    #[cfg(feature = "in-process")]
    pub(crate) fn ring_of_its_own(&self) -> Option<u16> {
        self.ring_apart.then_some(self.profile)
    }

    pub(super) fn sides(&self) -> [u16; 2] {
        [self.profile, self.decode.unwrap_or(self.profile)]
    }

    pub(super) const fn by_tenants(&self) -> bool {
        matches!(self.by, CanaryBy::Tenants(_))
    }

    #[cfg(feature = "in-process")]
    pub(super) const fn told_by_request(&self) -> bool {
        !matches!(self.by, CanaryBy::Share(_))
    }

    /// By a share: the first value of the canary's own stream, modulo 100, is below the share; the
    /// stream is seeded by the session key's fingerprint, or the request's seed without a key.
    #[inline]
    pub(crate) fn takes(&self, facts: &RequestFacts<'_>) -> bool {
        match &self.by {
            CanaryBy::Share(percent) => {
                let key = facts.session_key.hash;
                let opened = if key == 0 { facts.seed } else { key };
                Draw::for_stage(opened, "canary").next_u64() % 100 < u64::from(*percent)
            }
            CanaryBy::Tenants(tenants) => tenants.iter().any(|tenant| tenant.is(facts.tenant)),
            CanaryBy::Header(header) => header.carried_by(facts),
        }
    }

    /// An encode request is the canary's on all three sides or on none.
    #[inline]
    pub(super) fn encode_of(&self, facts: &RequestFacts<'_>) -> Option<u16> {
        self.encode.filter(|_| self.takes(facts))
    }

    /// A keyless request under a share was drawn by its first decision's seed; with `None` the
    /// binding's own profile decides, since a second draw would put a pair on both sides.
    #[inline]
    pub(super) fn takes_again(&self, facts: &RequestFacts<'_>, first_seed: Option<u64>) -> bool {
        let unkeyed_share = matches!(self.by, CanaryBy::Share(_)) && facts.session_key.hash == 0;
        match first_seed {
            _ if !unkeyed_share => self.takes(facts),
            Some(seed) => self.takes(&RequestFacts { seed, ..*facts }),
            None => false,
        }
    }
}

impl Engine {
    /// Call after `places_by_key` and `match_requests`: its checks read the marks and whether the
    /// document matches requests. Errors: what this build does not support, as the validator prints
    /// it before "is not in this build"; the engine is left unchanged.
    pub(crate) fn decides_a_share(
        &mut self,
        at: usize,
        profile: u16,
        share: CanaryBy,
        places_apart: bool,
    ) -> Result<(), &'static str> {
        let entry = self.bindings.get(at);
        debug_assert!(
            entry.is_some_and(|entry| entry.binding.plan == Plan::Single),
            "binding {at} is not a built binding of one profile"
        );
        let Some(binding) = entry.map(|entry| &entry.binding) else {
            return Ok(());
        };
        let (live, second) = (usize::from(binding.profile), usize::from(profile));
        let marks = |at: usize| self.marks.get(at).copied().unwrap_or_default();
        let mut as_shadow = binding.clone();
        as_shadow.shadow = Some(profile);
        let rows = ShadowRows::of(&as_shadow, &self.named_by, &self.profile_needs, || true);
        let by = |at: usize| self.named_by.get(at);
        let named = by(live).is_some_and(|by| by.cap != 0);
        let held = by(live)
            .zip(by(second))
            .is_some_and(|(own, by)| own.held.same_test(by.held));
        let alike = held && marks(live).keyed() == marks(second).keyed();
        let alone = self.only_canary_reads_holders(live, second);
        let (unnamed, holds) = match rows {
            ShadowRows::Unnamed => (true, false),
            _ if alone && self.matches_requests() => return Err(ROWS_BESIDE_A_MATCH),
            ShadowRows::Same if !named || alike => (false, false),
            _ if alone && by(second).is_some_and(|by| by.cap != 0) => {
                if binding.shadow.is_some() || self.record_kept_for_a_shadow(binding, second) {
                    return Err(ROWS_BESIDE_A_SHADOW);
                }
                (false, true)
            }
            _ => return Err(ROWS_ANOTHER_WAY),
        };
        let ring_apart = self.rings_apart(live, second);
        if ring_apart && !places_apart {
            return Err(RING_OF_ITS_OWN);
        }
        let declared = binding
            .sessions
            .map_or(Assignment::Delegate, |rule| rule.assignment);
        let placing = placed_by(declared, marks(second).by_assignment());
        let covered = PHASES.map(|phase| binding.covers(phase));
        let mut needs = self.profile_needs.get(second).copied().unwrap_or_default();
        needs.headers |= matches!(share, CanaryBy::Header(_));
        for (phase, _) in PHASES
            .into_iter()
            .zip(covered)
            .filter(|(_, covers)| *covers)
        {
            let fed = &mut self.phase_needs[slot(phase)];
            *fed = fed.or(needs);
        }
        if let Some(entry) = self.bindings.get_mut(at) {
            if holds {
                entry.holders_by = profile;
            }
            entry.canary = Some(Canary {
                profile,
                decode: None,
                encode: None,
                by: share,
                placing,
                unnamed,
                ring_apart,
                holds,
            });
            self.seat_flags |= CANARIES;
            self.canary_places_apart |= ring_apart;
        }
        Ok(())
    }

    fn only_canary_reads_holders(&self, live: usize, second: usize) -> bool {
        let reads = |at: usize| {
            self.profile_needs
                .get(at)
                .is_some_and(|needs| needs.affinity)
        };
        reads(second) && !reads(live)
    }

    fn record_kept_for_a_shadow(&self, own: &super::Binding, second: usize) -> bool {
        let sent = |at: usize| self.named_by.get(at).is_some_and(|by| by.sent);
        if !sent(second) {
            return false;
        }
        let mut shadows = self.bindings.iter().zip(&self.shadow_rows[..]);
        shadows.any(|(entry, rows)| {
            let other = &entry.binding;
            let kept = other
                .single_shadow()
                .is_some_and(|shadow| sent(usize::from(shadow)));
            *rows == ShadowRows::Own
                && kept
                && !sent(usize::from(other.profile))
                && own.shares_a_model(other)
        })
    }

    #[inline]
    pub(crate) const fn canary_places_apart(&self) -> bool {
        self.canary_places_apart
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn canary_ring_of(&self, facts: &RequestFacts<'_>) -> Option<u16> {
        let (entry, ..) = self.resolve_lent(facts)?;
        let canary = entry
            .canary
            .as_ref()
            .filter(|canary| canary.decode.is_none())?;
        let profile = canary.ring_of_its_own()?;
        canary.takes(facts).then_some(profile)
    }

    fn rings_apart(&self, live: usize, second: usize) -> bool {
        let marks = |at: usize| self.marks.get(at).copied().unwrap_or_default();
        let reads = |at: usize| self.profile_needs.get(at).is_some_and(|needs| needs.ring);
        let heads = |at: usize| {
            self.head_places
                .get(at)
                .filter(|own| **own != HeadPlaces::Unread)
        };
        let cut = matches!((heads(second), heads(live)), (Some(own), Some(live)) if own != live);
        reads(second) && (!reads(live) || cut || marks(second).ring_apart(marks(live)))
    }

    /// Call after `places_by_key` and `match_requests`, as `decides_a_share`. Errors: the side (`0`
    /// prefill, `1` decode, `2` encode) and what this build does not support; the engine is left
    /// unchanged.
    pub(crate) fn decides_a_pairs_share(
        &mut self,
        at: usize,
        sides: [Option<u16>; 3],
        share: CanaryBy,
    ) -> Result<(), (usize, &'static str)> {
        let entry = self.bindings.get(at);
        debug_assert!(
            entry.is_some_and(|entry| entry.binding.plan != Plan::Single),
            "binding {at} is not a built binding of a prefill and a decode"
        );
        let Some(binding) = entry.map(|entry| &entry.binding) else {
            return Ok(());
        };
        let lives = live_sides(binding);
        let marks = |at: u16| self.marks.get(usize::from(at)).copied();
        let check = |side, live, second| {
            let by = &self.named_by;
            if side_reads_another_column(live, second, by, &self.profile_needs)
                || accounts_apart(by, live, second)
            {
                return Err((side, ROWS_ON_A_SIDE));
            }
            let (live, second) = (usize::from(live), usize::from(second));
            if self.matches_requests() && self.only_canary_reads_holders(live, second) {
                return Err((side, ROWS_BESIDE_A_MATCH));
            }
            if self.rings_apart(live, second) {
                return Err((side, RING_OF_ITS_OWN));
            }
            Ok(())
        };
        let mut placed = false;
        for (side, second) in [PairSide::Prefill, PairSide::Decode].into_iter().zip(sides) {
            let Some(second) = second else {
                continue;
            };
            check(side.index(), lives[side.index()], second)?;
            placed |= marks(second).unwrap_or_default().by_assignment();
        }
        let own_encode = match binding.plan {
            Plan::Epd { encode } => Some(encode),
            Plan::Single | Plan::PdPair => None,
        };
        debug_assert!(
            sides[2].is_none() || own_encode.is_some(),
            "binding {at} is not a built binding with an encode side"
        );
        let encode = sides[2].filter(|_| own_encode.is_some());
        if let (Some(second), Some(live)) = (encode, own_encode) {
            check(2, live, second)?;
        }
        let decided = [sides[0].unwrap_or(lives[0]), sides[1].unwrap_or(lives[1])];
        let phases = [Phase::Prefill, Phase::Decode].into_iter().zip(decided);
        let encodes = encode.map(|second| (Phase::Encode, second));
        for (phase, profile) in phases.chain(encodes) {
            let needs = self.profile_needs.get(usize::from(profile));
            let mut needs = needs.copied().unwrap_or_default();
            needs.headers |= matches!(share, CanaryBy::Header(_));
            let fed = &mut self.phase_needs[slot(phase)];
            *fed = fed.or(needs);
        }
        #[cfg(feature = "in-process")]
        let rests = {
            let declared = binding
                .sessions
                .map_or(Assignment::Delegate, |rule| rule.assignment);
            let assigned = |at: &u16| marks(*at).is_some_and(|marks| marks.by_assignment());
            let placing = placed_by(declared, decided.iter().any(assigned));
            rest_under(&self.reads_no_count, decided.map(usize::from), [placing])
        };
        // The encode pass holds a prepared input's key to encoders under its own load bound reading
        // their requests in flight, so an encode side holds only with no scorer.
        #[cfg(feature = "in-process")]
        let encode_rests = encode.map(usize::from).is_none_or(|at| {
            let profile = self.profiles.get(at);
            let unscored = profile.is_some_and(|profile| profile.scorers.is_empty());
            unscored && self.reads_no_count.get(at) == Some(&true)
        });
        if let Some(entry) = self.bindings.get_mut(at) {
            entry.sides_placed |= placed;
            // A pair its canary may take is asked by no draw of its sides: a draw is the binding's
            // own profiles'.
            #[cfg(feature = "in-process")]
            {
                entry.pair_drawn = DrawnPair::No;
                let [pair, laid] = entry.stands;
                entry.stands = [pair && rests, laid && rests && encode_rests];
            }
            entry.canary = Some(Canary {
                profile: decided[0],
                decode: Some(decided[1]),
                encode,
                by: share,
                placing: Assignment::Delegate,
                unnamed: false,
                ring_apart: false,
                holds: false,
            });
            self.seat_flags |= PAIR_CANARIES;
        }
        #[cfg(feature = "in-process")]
        {
            self.rows_stand &= encode_rests;
            if !self.rows_stand && !(rests && encode_rests) {
                let pairs = self.bindings.iter();
                let pairs = pairs.filter(|entry| entry.binding.plan != Plan::Single);
                let (some, every) = pairs.fold(([false; 2], true), |(some, every), entry| {
                    let [pair, laid] = entry.stands;
                    ([some[0] | pair, some[1] | laid], every && pair)
                });
                self.some_stand = some;
                self.by_binding = match some {
                    [false, false] => ByBinding::None,
                    _ if every => ByBinding::Pairs,
                    _ => ByBinding::Asked,
                };
            }
        }
        #[cfg(feature = "in-process")]
        if self.pairs_drawn {
            let drawn = |kind| self.bindings.iter().any(|entry| entry.pair_drawn == kind);
            self.pairs_drawn_in = [drawn(DrawnPair::Two), drawn(DrawnPair::ItsPass)];
            self.pairs_drawn = self.pairs_drawn_in != [false; 2];
        }
        Ok(())
    }

    /// A pair the canary decides asks no shadows.
    #[cfg(feature = "in-process")]
    pub(crate) fn pair_canary_takes(&self, at: u32, facts: &RequestFacts<'_>) -> bool {
        let entry = self.bindings.get(at as usize);
        let canary = entry.and_then(|entry| entry.canary.as_ref());
        canary.is_some_and(|canary| canary.takes(facts))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn pair_names_a_canary(&self, at: u32) -> bool {
        let entry = self.bindings.get(at as usize);
        entry.is_some_and(|entry| entry.canary.is_some())
    }

    /// A pair's canary decides only its pairs, so a pair binding reads none here.
    pub(crate) fn canary_at(&self, at: u32) -> Option<&Canary> {
        let canary = self.bindings.get(at as usize)?.canary.as_ref();
        canary.filter(|canary| canary.decode.is_none())
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn left_by(&self, canary: &Canary, at: u32) -> Option<(u32, ShadowRows)> {
        if canary.holds_alone() {
            return Some(Self::BY_REQUEST);
        }
        self.shadow_at(at)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn canary_holds_alone_for(&self, model: &str, phase: Phase) -> bool {
        if self.seat_flags & CANARIES == 0 {
            return false;
        }
        let found = self.resolve(model, phase);
        let canary = found.and_then(|(entry, ..)| entry.canary.as_ref());
        canary.is_some_and(Canary::holds_alone)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decode(&self, model: &str) -> Option<u16> {
        let entry = super::paired(self.first_decoder::<true>(model)?)?;
        match entry.canary.as_ref() {
            Some(canary) => Some(canary.sides()[1]),
            None => Some(own_decode(&entry.binding)),
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decode_by(&self, facts: &RequestFacts<'_>) -> Option<u16> {
        let entry = self.asked_decode_binding(facts)?;
        let canary = entry.canary.as_ref();
        Some(canary.map_or_else(|| live_sides(&entry.binding), Canary::sides)[1])
    }

    #[inline]
    pub(super) fn with_canary_needs(&self, canary: Option<&Canary>, needs: Needs) -> Needs {
        let Some(canary) = canary else {
            return needs;
        };
        let of = |at: usize| self.profile_needs.get(at).copied().unwrap_or_default();
        let mut needs = needs.or(of(canary.at()));
        for side in [canary.decode, canary.encode].into_iter().flatten() {
            needs = needs.or(of(usize::from(side)));
        }
        needs.headers |= matches!(canary.by, CanaryBy::Header(_));
        needs
    }

    /// A host that writes rows for one profile of a place writes them for each, and one that
    /// applies gateway reports late applies them first for every request of the binding.
    #[inline]
    pub(super) fn with_canary_reads(
        &self,
        canary: Option<&Canary>,
        phase: Phase,
        (needs, marks): (Needs, Marks),
    ) -> (Needs, Marks) {
        let Some(canary) = canary else {
            return (needs, marks);
        };
        let of = |at: usize| self.marks.get(at).copied().unwrap_or_default();
        let own = of(canary.at());
        let marks = marks.with_scope_of(own).with_reports_of(own);
        let sides = [
            (canary.decode, Phase::Decode),
            (canary.encode, Phase::Encode),
        ];
        let marks = sides.into_iter().fold(marks, |marks, (side, shown_at)| {
            let Some(side) = side.map(|side| of(usize::from(side))) else {
                return marks;
            };
            let marks = marks.with_reports_of(side);
            if phase == shown_at {
                marks.with_scope_of(side)
            } else {
                marks
            }
        });
        (self.with_canary_needs(Some(canary), needs), marks)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn decide_by_canary(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_as::<false, TAKEN, true>(facts, pool, candidates, cx, scratch)
    }

    #[cfg(all(test, feature = "in-process"))]
    #[inline(always)]
    pub(crate) fn drawn_for_canary(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<(Drawn, bool)> {
        self.drawn_for_canary_with(facts, pool, rows, false)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn drawn_for_canary_with(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
        hard: bool,
    ) -> Option<(Drawn, bool)> {
        if rows < DRAW_FROM || !facts.affinity.is_empty() {
            return None;
        }
        let (entry, own_index, _) = self.resolve_lent(facts)?;
        let (index, placing, unnamed) = match entry.canary.as_ref() {
            Some(canary) if self.profiles.get(canary.at()).is_some() => {
                (canary.profile, canary.placing, canary.unnamed)
            }
            _ => (own_index, entry.placing, false),
        };
        let binding = &entry.binding;
        if matches!(
            (binding.plan, facts.phase),
            (Plan::Epd { .. }, Phase::Encode)
        ) || !self.profile_draws(index, facts, pool, rows, unnamed, hard)
        {
            return None;
        }
        let keyed = binding.sessions.is_some()
            && binding.plan == Plan::Single
            && !facts.session_key.is_none();
        let at = usize::from(index);
        if keyed
            && !(self.marks[at].turns()
                && placing == Assignment::Delegate
                && self.row_tests[at].is_some())
        {
            return None;
        }
        Some((
            Drawn {
                index,
                vetoed: entry.vetoed,
                claims: keyed,
            },
            unnamed,
        ))
    }

    /// A request its binding's canary takes gets no draw: its host writes every record and calls
    /// [`Self::decide_by_request`].
    #[cfg(feature = "in-process")]
    pub(crate) fn drawn_by_request(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<Drawn> {
        self.drawn_as::<true>(facts, pool, rows)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn decide_by_request(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_as::<false, ASKED, true>(facts, pool, candidates, cx, scratch)
    }

    /// The found binding's place is kept only where its own profile decided; an earlier decision's
    /// place is cleared first.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_keeping_by_request(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        scratch.sessions_found.forget();
        scratch.found = None;
        self.decide_as::<true, ASKED, true>(facts, pool, candidates, cx, scratch)
    }
}

#[cold]
#[inline(never)]
#[cfg(feature = "in-process")]
fn own_decode(binding: &super::Binding) -> u16 {
    live_sides(binding)[1]
}

fn accounts_apart(named_by: &[super::NamedBy], live: u16, second: u16) -> bool {
    let sent = |at: u16| {
        named_by
            .get(usize::from(at))
            .and_then(super::NamedBy::sent_prefixes)
    };
    matches!((sent(live), sent(second)), (Some((_, own)), Some((_, other))) if own != other)
}
