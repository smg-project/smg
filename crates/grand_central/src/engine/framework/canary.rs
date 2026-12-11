//! A binding's canary: a second profile that decides a share of the
//! binding's requests.
//!
//! A shadow's answer is only counted; a canary's serves the request. Its
//! decision is live, made under the canary's profile in place of the
//! binding's own ([`Engine::decide_by_canary`]). The binding's sessions
//! rule, its pins and its setting for a pool the overload veto empties
//! apply to both profiles. A canary decides for its own binding only.
//!
//! - **Beside a shadow.** A binding may name both. Its shadow is asked only
//!   beside requests the binding's own profile decides: a shadow's counts
//!   compare against one live profile.
//! - **Beside a request match.** When the spec matches by a fact of the
//!   request, a host knows no binding ahead of a request. The canary is
//!   then read off the binding the engine's own lookup finds
//!   ([`Engine::drawn_by_request`], [`Engine::decide_by_request`]). Where
//!   a binding of the model names a shadow, that decision keeps the found
//!   place for the shadow ([`Engine::decide_keeping_by_request`]).
//! - **Rows of its own.** A canary profile may read who holds a prompt
//!   behind a binding's own profile that reads none
//!   ([`Canary::holds_alone`]). A request the canary takes is then named
//!   its holders; one it leaves, none.
//! - **Pairs.** A pair's canary is asked at the pair's first decision. A
//!   decode decided again follows its pair's answer where its caller holds
//!   the pair; the engine's two entries that hold none ask the canary of
//!   the binding their request finds. A pair a canary takes runs the decode
//!   profile of the canary of the binding it finds, or that binding's own
//!   where it names none.
//!
//! The supported shapes are listed on [`Engine::decides_a_share`] and
//! [`Engine::decides_a_pairs_share`]; the validator refuses every other
//! canary, at the canary's path.

use super::{
    live_sides, placed_by, side_reads_another_column, slot, Engine, HeadPlaces, HeaderAsked, Marks,
    Plan, ShadowRows, Tenant, CANARIES, PAIR_CANARIES, PHASES,
};
#[cfg(feature = "in-process")]
use super::{rest_under, ByBinding, Drawn, DrawnPair, Scratch};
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

/// What a canary profile may not read, as the validator prints each before
/// "is not in this build". It reads affinity rows of its own only behind a
/// binding's own profile that reads none ([`Canary::holds_alone`]): not
/// where both profiles read rows named apart, not when the spec matches by
/// a fact of the request, not beside a shadow, not on a pair's side. Nor
/// does it read a ring by a place of its own where no request states it.
const ROWS_ANOTHER_WAY: &str =
    "a canary profile that reads affinity rows another way than its binding's profile (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";
const ROWS_BESIDE_A_MATCH: &str = "a canary profile that reads affinity rows of its own in a document that matches by a fact of the request";
const ROWS_BESIDE_A_SHADOW: &str =
    "a canary profile that reads affinity rows of its own beside a shadow";
const ROWS_ON_A_SIDE: &str =
    "a canary profile that reads affinity rows of its own on a pair's side";
const RING_OF_ITS_OWN: &str = "a canary profile that reads a hash ring by a place of its own";

/// What a decision entry reads of its binding's canary, as the `CANARY`
/// parameter of [`Engine::decide_as`]: nothing; the own profile decides.
pub(super) const OWN: u8 = 0;
/// The canary's profile decides: the entry's caller found that the canary
/// takes the request ([`Engine::decide_by_canary`]).
pub(super) const TAKEN: u8 = 1;
/// The decision asks the canary where it finds the binding, and the canary
/// decides the request it takes ([`Engine::decide_by_request`]); the
/// keeping form too ([`Engine::decide_keeping_by_request`]).
pub(super) const ASKED: u8 = 2;

/// Which requests a canary decides: the one form its spec writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CanaryBy {
    /// A share of the binding's requests, in percent (`percent`).
    Share(u8),
    /// The requests of the tenants listed (`tenants`).
    Tenants(Box<[Tenant]>),
    /// The requests that carry a header (`header`).
    Header(HeaderAsked),
}

/// A binding's canary as the engine holds it: the profile, the requests it
/// decides, and what the build derived for its decisions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Canary {
    /// The canary profile's position. On a pair's binding, the prefill
    /// side's profile for a pair the canary takes: the binding's own where
    /// the canary names none for that side.
    pub(super) profile: u16,
    /// On a pair's binding, the decode side's profile, by the same rule.
    /// `None` on a single-profile binding.
    pub(super) decode: Option<u16>,
    /// On an `epd` binding, the profile that picks each item's encoder of
    /// an encode request the canary takes ([`Self::encode_of`]). `None`
    /// where the canary names none: the binding's own encode profile then
    /// decides every request's items.
    pub(super) encode: Option<u16>,
    /// The requests of the binding it decides.
    by: CanaryBy,
    /// The assignment that places a request the canary decides
    /// ([`placed_by`]): the binding's rule as the canary's picker reads it.
    pub(super) placing: Assignment,
    /// Whether the canary profile reads no affinity column: it decides
    /// without the rows named for the binding's own profile
    /// ([`ShadowRows::Unnamed`]), which would turn its pick to a draw.
    pub(super) unnamed: bool,
    /// Whether the canary profile reads a hash ring by another place than
    /// the binding's own profile states on it ([`Engine::rings_apart`]). A
    /// request the canary takes then states that profile's places on a
    /// ring its caller lends ([`Self::ring_of_its_own`]). Never on a pair.
    ring_apart: bool,
    /// Whether only the canary profile reads who holds a prompt at the
    /// binding's place ([`Self::holds_alone`]). Never on a pair.
    holds: bool,
}

/// Which requests, of those a binding decides alone, the spec's target
/// source holds to the worker each names
/// ([`Engine::names_worker_alone_at`]).
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) enum NumberHolds<'e> {
    /// No request: the header each carries has no effect.
    No,
    /// Every request of the binding.
    Every,
    /// The requests that this canary of the binding takes
    /// ([`Canary::takes`]), and no other.
    Taken(&'e Canary),
}

impl Canary {
    /// The canary profile's place among the engine's profiles.
    pub(super) fn at(&self) -> usize {
        usize::from(self.profile)
    }

    /// Whether only the canary profile reads who holds a prompt at the
    /// binding's place: it is named rows, and the binding's own profile
    /// reads no affinity column. A host then reads its one holders table by
    /// the canary profile's cap, ruling and record ([`Engine::holders`]). A
    /// request the canary takes is named its holders from it; one it leaves
    /// is named no holder, and nothing is kept of it.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn holds_alone(&self) -> bool {
        self.holds
    }

    /// The canary profile's position, where that profile reads a hash ring
    /// by a place of its own: another place than the binding's own profile
    /// states on a lent ring, or any place beside an own profile that reads
    /// no ring. `None` for every other canary, whose profile reads what is
    /// stated for the binding's own.
    ///
    /// A host whose requests the engine's own call builds asks it for a
    /// request the canary takes ([`Self::takes`]); the request then states
    /// this profile's places instead of the binding's own, asked of the
    /// ring's lender as a shadow profile's are. The canary is asked once, of
    /// the built request, so the places stated are the deciding profile's.
    #[cfg(feature = "in-process")]
    pub(crate) fn ring_of_its_own(&self) -> Option<u16> {
        self.ring_apart.then_some(self.profile)
    }

    /// The profiles that decide the two sides of a pair the canary takes:
    /// the prefill's, then the decode's.
    pub(super) fn sides(&self) -> [u16; 2] {
        [self.profile, self.decode.unwrap_or(self.profile)]
    }

    /// Whether the canary picks its requests by tenant: it reads each
    /// request's tenant, as a binding's `match.tenant` does.
    pub(super) const fn by_tenants(&self) -> bool {
        matches!(self.by, CanaryBy::Tenants(_))
    }

    /// Whether each request itself says whether the canary takes it: by its
    /// tenant or a header, which are the same before the request's decision
    /// as in it ([`Self::takes`]). A share is drawn inside the decision, by
    /// the request's routing key or its seed.
    #[cfg(feature = "in-process")]
    pub(super) const fn told_by_request(&self) -> bool {
        !matches!(self.by, CanaryBy::Share(_))
    }

    /// Whether the canary decides the request of `facts`.
    ///
    /// By a share: the first value of the canary's own stream, modulo 100,
    /// is below the share. The stream is opened under a name no stage uses
    /// ([`Draw::for_stage`]), seeded by the session key's fingerprint where
    /// the request carries a key and by the request's seed where it carries
    /// none. So the share is one of the binding's keys, and of its requests
    /// that carry none.
    ///
    /// By tenants: the request states one of the listed tenants; one that
    /// states no tenant is the binding's own profile's. By a header: the
    /// request carries the header, with one of the values where the canary
    /// names any, read as a binding's `match.header` reads it.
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

    /// The profile that picks each item's encoder of the encode request of
    /// `facts`: the canary's encode-side profile, where it takes the
    /// request ([`Self::takes`]). `None` for a request it leaves, and under
    /// a canary that names none, which is then not asked.
    ///
    /// The facts are the ones the request's pair decision asks the canary
    /// by ([`Engine::decide_pair`]), so an encode request is the canary's on
    /// all three sides or on none.
    #[inline]
    pub(super) fn encode_of(&self, facts: &RequestFacts<'_>) -> Option<u16> {
        self.encode.filter(|_| self.takes(facts))
    }

    /// Whether the canary decides a decode decided again at one of the
    /// engine's two entries that hold no pair. The canary is asked again,
    /// of this call's request ([`Self::takes`]), whose key, tenant and
    /// header this call states. A keyless request under a share was drawn
    /// by its first decision's seed, `first_seed`, which seeds the canary's
    /// stream here and no other draw of this call. A caller with no first
    /// decision passes `None`, and the binding's own profile decides such a
    /// request: a second draw would put a pair on both sides. A path that
    /// holds the pair does not ask here; it follows the pair
    /// ([`super::pair::FollowsBy`]).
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
    /// Makes the profile at `profile` the canary of the binding at `at`,
    /// both in spec order: it decides the binding's requests that `share`
    /// names ([`Canary::takes`]). The validator calls it for a
    /// single-profile binding whose spec names a canary, after setting the
    /// marks ([`Self::places_by_key`]). A host that builds its own bindings
    /// cannot name a canary yet.
    ///
    /// The canary profile decides over what a decision of the binding's
    /// own profile is handed live, so it is accepted where it reads the
    /// affinity rows named for the own profile, or no affinity column, as
    /// the binding's shadow would ([`ShadowRows`]). It reads the pool's one
    /// warming ruling and one record of sent prefixes, the own profile's
    /// where that profile reads who holds a prompt. A canary profile that
    /// shows its rows to a plugin is named no row; a stage of it that reads
    /// the column is handed it whole and rules its warming rows by its own
    /// numbers. One that reads the record by another
    /// source than the own profile would read another column
    /// ([`ShadowRows::Apart`]). Where rows are named, both profiles hold a
    /// naming to one test, and both are under the key's mark or neither is
    /// ([`Self::shadow_held_alike`] holds a shadow in a lent placement map
    /// to the same).
    ///
    /// A canary profile that is named rows, behind an own profile that
    /// reads no affinity column, reads rows of its own and is accepted too.
    /// The place's holders, ruling and record are then the canary
    /// profile's ([`Canary::holds_alone`], [`Self::holders`]); no second
    /// table is kept, and a request the canary leaves is named no holder.
    /// Such a canary is refused:
    /// - beside a shadow on its own binding, which is asked by a form that
    ///   names every request its holders;
    /// - where it reads the record of sent prefixes that another binding of
    ///   the model keeps for its shadow alone: a model keeps one record under
    ///   one bound ([`Self::record_kept_for_a_shadow`]);
    /// - when the spec matches by a fact of the request, named rows or not
    ///   (any canary profile that reads who holds a prompt behind an own
    ///   profile that reads none): the binding's own profile then names a
    ///   request's holders ([`Self::names_holders`]), and the canary would
    ///   decide over no column.
    ///
    /// A canary profile that reads a hash ring by a place of its own
    /// ([`Self::rings_apart`]) is accepted only where `places_apart`, the
    /// host's capability flag, says a request the canary takes is placed by
    /// that profile's places ([`Canary::ring_of_its_own`]), and the spec
    /// does not match by a fact of the request: there a model's place on a
    /// lent ring is answered for the binding's own profile
    /// ([`Self::ring_profiles`]).
    ///
    /// The needs of the canary's stages join the needs of the binding's
    /// place ([`Self::needs_for`]), and so do a request's headers where the
    /// canary matches by a header.
    ///
    /// # Errors
    ///
    /// What this build does not support, as the validator prints it after
    /// the canary's path and before "is not in this build". The engine is
    /// left unchanged.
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
        // The one shape in which a canary reads rows of its own.
        let holders = |at: usize| {
            let needs = self.profile_needs.get(at);
            needs.is_some_and(|needs| needs.affinity)
        };
        let alone = holders(second) && !holders(live);
        let (unnamed, holds) = match rows {
            ShadowRows::Unnamed => (true, false),
            // When the spec matches by a fact of the request, the binding's
            // own profile names a request's holders.
            _ if alone && self.matches_requests() => return Err(ROWS_BESIDE_A_MATCH),
            ShadowRows::Same if !named || alike => (false, false),
            // Named rows behind a profile that reads none: the place's
            // holders are the canary profile's, where no shadow is beside it.
            _ if alone && by(second).is_some_and(|by| by.cap != 0) => {
                if binding.shadow.is_some() || self.record_kept_for_a_shadow(binding, second) {
                    return Err(ROWS_BESIDE_A_SHADOW);
                }
                (false, true)
            }
            _ => return Err(ROWS_ANOTHER_WAY),
        };
        let ring_apart = self.rings_apart(live, second);
        if ring_apart && (!places_apart || self.matches_requests()) {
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
                // The place's holders are the canary profile's from here.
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
        }
        Ok(())
    }

    /// Whether the canary profile at `second` reads the record of sent
    /// prefixes while another binding that shares a model with `own`
    /// keeps that record for its shadow alone ([`Self::pool_record_for`]).
    /// A model keeps one record under one bound, and each shadow's setting
    /// was read at build time against the bindings' own profiles
    /// ([`super::live_reader_beside`]). A canary that holds alone is one
    /// more live reader that no shadow's setting was read against: its
    /// sends would sit under the same bound as the shadow's entries.
    ///
    /// The answer is per spec, from the bindings' patterns alone: yes for
    /// every phase the two bindings cover. Asked once, where such a canary
    /// is accepted.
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

    /// Whether any canary of the generation reads a hash ring by a place of
    /// its own ([`Canary::ring_of_its_own`]). A request such a canary takes
    /// states other places than the binding's own profile's, or none, so
    /// the generation's flag that a lent ring keys every request it places
    /// is read with this one
    /// ([`AppliedSpec::hashes_keyed_on_rings_alone`](crate::document::AppliedSpec::hashes_keyed_on_rings_alone)).
    /// Asked once, when a spec is put in force.
    pub(crate) fn canary_places_apart(&self) -> bool {
        let mut canaries = self
            .bindings
            .iter()
            .filter_map(|entry| entry.canary.as_ref());
        canaries.any(|canary| canary.ring_apart)
    }

    /// Whether the profile at `second` reads a hash ring by another place
    /// than the profile at `live` states on it: a canary's profile beside
    /// the binding's own, which states the request's place. A `live` that
    /// reads no ring states none.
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

    /// Makes the profiles at `sides` the canary of the binding of several
    /// sides at `at` (`pd-pair` or `epd`): the prefill, decode and, under
    /// `epd`, encode profiles, each `None` where the canary leaves that side
    /// to the binding's own profile. The canary decides the binding's pairs
    /// that `share` names ([`Canary::takes`]), asked once, at a pair's first
    /// decision ([`Self::decide_pair`]). Both sides are decided there, and
    /// so is the decode side decided again for a caller that holds the
    /// pair. The engine's own two decode entries hold no pair and ask again
    /// ([`Self::decide_decode_held`]). The validator calls it.
    ///
    /// An encode request's pair is such a pair
    /// ([`Self::decide_encode_pair`]). Where the canary names an
    /// encode-side profile, that profile picks each item's encoder of a
    /// request the canary takes; the pass asks the canary by the facts the
    /// pair's decision asks by ([`Canary::encode_of`]), so the two answers
    /// agree. Where it names none, the binding's own encode profile picks
    /// them, whichever profile decides the pair.
    ///
    /// Each side's canary profile is held to the single-profile tests,
    /// against that side's own profile: it reads the side's one column or
    /// none, as the side's shadow would ([`side_reads_another_column`],
    /// [`super::reads_another_column`]), and a hash ring only by the place
    /// the side's own profile states. On the encode side the ring test is
    /// stricter than the pass needs, so that one rule covers the three
    /// sides. It may show its rows to a plugin ([`Self::with_canary_reads`]);
    /// the encode pass declines such an encode-side profile for a request
    /// with items, as it declines the binding's own. Each decision of a pair
    /// the canary takes opens that profile's scope over its side's list
    /// ([`Self::decide_pair`], [`Self::decode_again`]). Its needs join its
    /// side's phase's, and a prefill or decode profile whose picker leaves
    /// placement to an assignment places its side ([`Self::places_side`]).
    ///
    /// An encode-side profile that breaks the encode side's rule (no scorer,
    /// under a picker that reads no count) clears the binding's flag that
    /// an encode request's rows need no read of a worker object
    /// ([`super::Entry::stands`]), and the spec's `rows_stand` with it. Each
    /// profile's own flag was read for a pair's side, where one scorer
    /// passes ([`rest_under`]).
    ///
    /// # Errors
    ///
    /// The side (`0` prefill, `1` decode, `2` encode) and what this build
    /// does not support of its profile, which the validator prints after
    /// that side's path. The engine is left unchanged.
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
        let mut placed = false;
        for (side, second) in [PairSide::Prefill, PairSide::Decode].into_iter().zip(sides) {
            let Some(second) = second else {
                continue;
            };
            let own = marks(second).unwrap_or_default();
            let (needs, named) = (&self.profile_needs, &self.named_by);
            let live = usize::from(lives[side.index()]);
            if side_reads_another_column(binding, side, second, named, needs) {
                return Err((side.index(), ROWS_ON_A_SIDE));
            }
            if self.rings_apart(live, usize::from(second)) {
                return Err((side.index(), RING_OF_ITS_OWN));
            }
            placed |= own.by_assignment();
        }
        // The encode side's, under `epd`: held to the same two tests,
        // against the binding's own encode profile.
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
            let (needs, named) = (&self.profile_needs, &self.named_by);
            if super::reads_another_column(live, second, named, needs) {
                return Err((2, ROWS_ON_A_SIDE));
            }
            if self.rings_apart(usize::from(live), usize::from(second)) {
                return Err((2, RING_OF_ITS_OWN));
            }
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
        // The profiles of a pair the canary takes join the binding's rows
        // flag ([`Self::rows_stand_under`]): such a pair reads what they read,
        // placed as the binding's rule places by their pickers.
        #[cfg(feature = "in-process")]
        let rests = {
            let declared = binding
                .sessions
                .map_or(Assignment::Delegate, |rule| rule.assignment);
            let assigned = |at: &u16| marks(*at).is_some_and(|marks| marks.by_assignment());
            let placing = placed_by(declared, decided.iter().any(assigned));
            rest_under(&self.reads_no_count, decided.map(usize::from), [placing])
        };
        // The encode side's rule. The encode pass holds a prepared input's
        // key to the encoders under a load bound of its own, which reads
        // their requests in flight, so an encode side holds only with no
        // scorer.
        #[cfg(feature = "in-process")]
        let encode_rests = encode.map(usize::from).is_none_or(|at| {
            let profile = self.profiles.get(at);
            let unscored = profile.is_some_and(|profile| profile.scorers.is_empty());
            unscored && self.reads_no_count.get(at) == Some(&true)
        });
        if let Some(entry) = self.bindings.get_mut(at) {
            entry.sides_placed |= placed;
            // The binding's pair flags were written for its own profiles. A
            // pair its canary may take is asked by no draw of its sides: a
            // draw is the binding's own profiles'.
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
        // The spec's flags for its pair bindings were read before this one
        // named a canary. Where the canary's profiles cleared the binding's
        // flag, they are read again: under a spec where every pair held, no
        // pair is asked its binding, and a pair of this one would rely on
        // the others' flag. `rows_stand` covers every profile as a pair's
        // side, the canary's among them, but on an encode side only the
        // bindings' own encode profiles: where the canary's encode profile
        // does not hold there, `rows_stand` is cleared and the bindings
        // answer, each pair's own flag as it was read.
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
                // Every pair holds, or the pairs differ, or none holds.
                self.some_stand = some;
                self.by_binding = match some {
                    [false, false] => ByBinding::None,
                    _ if every => ByBinding::Pairs,
                    _ => ByBinding::Asked,
                };
            }
        }
        // So were its flags of drawn pairs, per kind: read again without
        // this binding's.
        #[cfg(feature = "in-process")]
        if self.pairs_drawn {
            let drawn = |kind| self.bindings.iter().any(|entry| entry.pair_drawn == kind);
            self.pairs_drawn_in = [drawn(DrawnPair::Two), drawn(DrawnPair::ItsPass)];
            self.pairs_drawn = self.pairs_drawn_in != [false; 2];
        }
        Ok(())
    }

    /// Whether the canary of the pair's binding at `at` (spec order) decides
    /// the pair of `facts`, as [`Self::decide_pair`] asks it at the pair's
    /// first decision. A host asks it for that decision's shadows: a pair
    /// the canary decides asks none, as a single request its canary decides
    /// asks none.
    #[cfg(feature = "in-process")]
    pub(crate) fn pair_canary_takes(&self, at: u32, facts: &RequestFacts<'_>) -> bool {
        let entry = self.bindings.get(at as usize);
        let canary = entry.and_then(|entry| entry.canary.as_ref());
        canary.is_some_and(|canary| canary.takes(facts))
    }

    /// Whether the pair's binding at `at` (spec order) names a canary. A
    /// host asks it for the shadow of a decode decided again, beside what
    /// the held pair says: that decode is the canary's where the pair is and
    /// the spec in force names one ([`Self::decode_again`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn pair_names_a_canary(&self, at: u32) -> bool {
        let entry = self.bindings.get(at as usize);
        entry.is_some_and(|entry| entry.canary.is_some())
    }

    /// The canary of the binding at `at` (spec order), where the binding
    /// has one profile; `None` where it names none. A host reads it with the
    /// binding's shadow setting ([`Self::shadow_at`]), by one lookup. A
    /// pair's canary decides only its pairs ([`Self::decide_pair`]): a
    /// request of one side asked by itself reads none here.
    pub(crate) fn canary_at(&self, at: u32) -> Option<&Canary> {
        let canary = self.bindings.get(at as usize)?.canary.as_ref();
        canary.filter(|canary| canary.decode.is_none())
    }

    /// The setting for the requests that `canary`, the canary of the
    /// binding at `at`, leaves, which a list keeps in place of a shadow's:
    /// the binding's shadow setting ([`Self::shadow_at`]), where it names a
    /// shadow beside the canary. Under a canary whose profile alone reads
    /// who holds a prompt ([`Canary::holds_alone`]) it is
    /// [`Self::BY_REQUEST`]. The binding's own profile decides such a
    /// request and reads no holder, so the request is named none and
    /// nothing is kept of where its prompt went
    /// ([`Self::reads_holders_itself`]). Such a binding names no shadow.
    #[cfg(feature = "in-process")]
    pub(crate) fn left_by(&self, canary: &Canary, at: u32) -> Option<(u32, ShadowRows)> {
        if canary.holds_alone() {
            return Some(Self::BY_REQUEST);
        }
        self.shadow_at(at)
    }

    /// Whether the canary of the binding that takes `model` at `phase`
    /// alone reads who holds a prompt there ([`Canary::holds_alone`]). The
    /// lookup that names holders asks it at its own entry
    /// ([`overlap::decide`](crate::engine::overlap::decide)), whose caller
    /// brings its whole decision. Such a decision asks no canary
    /// ([`Self::decide`]): the binding's own profile decides every request
    /// of the place, so none is named its holders there. A spec where no
    /// single-profile binding names a canary pays one flag test and no
    /// lookup.
    #[cfg(feature = "in-process")]
    pub(crate) fn canary_holds_alone_for(&self, model: &str, phase: Phase) -> bool {
        if self.seat_flags & CANARIES == 0 {
            return false;
        }
        let found = self.resolve(model, phase);
        let canary = found.and_then(|(entry, ..)| entry.canary.as_ref());
        canary.is_some_and(Canary::holds_alone)
    }

    /// The profile, by position, that runs the decode side of a pair a
    /// canary of the pair bindings of `model` decides: the canary's decode
    /// profile of the first binding the model's requests can take
    /// ([`Self::first_decoder`]), or that binding's own where it names no
    /// canary, as a decode decided again runs. A label names a model and no
    /// request, so it finds no binding of its own; a host labels the decode
    /// side of such a pair by this
    /// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
    ///
    /// Where a request's facts choose among the model's pair bindings, the
    /// first of them answers where those name one decode profile for such
    /// a pair. Under a spec two of whose bindings each name one for one
    /// request ([`Self::canary_decode_by_request`]), the model is answered
    /// as a model-only question is ([`Self::pair_entry`]): `None` where its
    /// first binding asks a fact of a request, and the pair's request then
    /// says which canary took it ([`Self::canary_decode_by`]). `None` where
    /// no pair binding names the model.
    ///
    /// The lookup finds a binding as every model question does, and only a
    /// miss reads the spec's flag. A binding that names a canary then
    /// answers by one load, and one that names none out of line
    /// ([`own_decode`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decode(&self, model: &str) -> Option<u16> {
        let entry = super::paired(self.first_decoder::<true>(model)?)?;
        match entry.canary.as_ref() {
            Some(canary) => Some(canary.sides()[1]),
            None => Some(own_decode(&entry.binding)),
        }
    }

    /// [`Self::canary_decode`] by a pair's request, where no one binding
    /// answers for its model: the canary's decode profile of the binding
    /// the request of `facts` takes at its prefill, whose canary took the
    /// pair ([`Self::asked_decode_binding`]), or that binding's own where it
    /// names no canary. `None` where no binding names the model.
    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decode_by(&self, facts: &RequestFacts<'_>) -> Option<u16> {
        let entry = self.asked_decode_binding(facts)?;
        let canary = entry.canary.as_ref();
        Some(canary.map_or_else(|| live_sides(&entry.binding), Canary::sides)[1])
    }

    /// `needs` joined with the needs of `canary`'s profile: a decision of
    /// the binding's place may be that profile's. Under a pair's canary it
    /// may be any side's, the encode side's too where an `epd` binding's
    /// canary names one. A canary by a header reads the request's headers
    /// too. One test where the binding names no canary.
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

    /// What a decision of a binding's place reads ([`Self::reads_for`]),
    /// joined with the reads of `canary`'s profile: its needs
    /// ([`Self::with_canary_needs`]), whether it shows its rows to a
    /// plugin, and whether a stage of it may refuse by a report of leases.
    /// A decision of the place may be that profile's, so a host that writes
    /// its rows for one profile of a place writes them for each, and a host
    /// that applies its gateways' reports late applies them first for every
    /// request of the binding, whichever profile decides it. One test where
    /// the binding names no canary.
    ///
    /// `phase` is the place's. A pair's canary holds a decode-side profile,
    /// shown only the decodes: its scope joins the decode phase's flags and
    /// no other. An `epd` binding's canary may hold an encode-side profile,
    /// by the same rule at the encode phase.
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
        // A pair's canary holds a profile per side, and each may show its
        // rows (`decides_a_pairs_share`): the decode's and the encode's
        // each add their late-report flag, and their scope at their phase.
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

    /// [`Self::decide`] for a request its binding's canary decides
    /// ([`Canary::takes`]): the same whole decision, under the canary's
    /// profile and the assignment that places by it, in place of the
    /// binding's own profile. The binding's sessions rule, its pins and its
    /// setting for a pool the overload veto empties are read as
    /// [`Self::decide`] reads them. The trace names the canary profile's
    /// position. A canary profile that reads no affinity column decides
    /// without the rows named for the binding's own. Under a binding that
    /// names no canary it is [`Self::decide`].
    ///
    /// The decision is live: its host issues its lease, and every stage of
    /// the spec that takes lease events is notified of this lease's,
    /// whichever profile decided.
    ///
    /// Inlined in each caller: the decision under no veto and the one
    /// behind a written veto each hold their own copy.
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
        self.decide_as::<false, TAKEN>(facts, pool, candidates, cx, scratch)
    }

    /// [`Self::drawn_for`] for a request whose binding's canary is asked
    /// by the request ([`Self::decide_by_request`]). The draw is the
    /// binding's own profile's, so a request its binding's canary takes
    /// gets no draw: its host writes every record and calls
    /// [`Self::decide_by_request`]. The canary is read off the binding this
    /// lookup finds, and asked last.
    #[cfg(feature = "in-process")]
    pub(crate) fn drawn_by_request(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<Drawn> {
        self.drawn_as::<true>(facts, pool, rows)
    }

    /// [`Self::decide`] for a request whose host knows no binding of it
    /// ahead: the spec matches by a fact of the request, a model's requests
    /// are taken by several bindings, and one of them names a canary
    /// ([`Self::SECOND_BY_REQUEST`]). The decision finds the request's
    /// binding as [`Self::decide`] does and asks that binding's canary
    /// there ([`Canary::takes`]). A request the canary takes is decided as
    /// [`Self::decide_by_canary`] decides it; every other, a request of a
    /// binding that names no canary among them, as [`Self::decide`] does.
    /// No separate walk names the binding.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_by_request(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_as::<false, ASKED>(facts, pool, candidates, cx, scratch)
    }

    /// [`Self::decide_by_request`] for a request whose own binding's shadow
    /// may be asked after it: a binding the model's requests can take
    /// names a shadow ([`Self::SHADOW_BY_REQUEST`]). It makes the same
    /// decision and, as the keeping entry does ([`Self::decide_keeping`]),
    /// under a sessions rule the scratch keeps what the decision learned of
    /// the request's key.
    ///
    /// The scratch also keeps the place of the binding this decision's
    /// lookup found, where that binding's own profile decided. The
    /// request's shadow is asked of that place ([`Self::shadow_found`],
    /// [`Self::shadow_kept`]), so the binding is found once per request and
    /// its canary and shadow read the same result. No place is kept where
    /// the canary took the request, where no binding took it, or where the
    /// decision answered before its lookup. A place an earlier decision
    /// left is cleared first.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_keeping_by_request(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        // What an earlier decision left says nothing of this request.
        scratch.sessions_found.forget();
        scratch.found = None;
        self.decide_as::<true, ASKED>(facts, pool, candidates, cx, scratch)
    }
}

/// The decode profile, by position, of `binding`, a pair binding that
/// names no canary ([`live_sides`]): the label of a pair another binding's
/// canary took, where `binding` answers for the model
/// ([`Engine::canary_decode`]).
///
/// Cold and out of line: under every other spec the binding that answers
/// for a model names the canary, and the label is one load.
#[cold]
#[inline(never)]
#[cfg(feature = "in-process")]
fn own_decode(binding: &super::Binding) -> u16 {
    live_sides(binding)[1]
}
