//! A binding's canary: a second profile that decides a share of the
//! binding's requests.
//!
//! A shadow profile decides beside the live one and its answer is only
//! counted. A canary's answer serves the request: its decision is a live
//! decision, made under the canary's profile in the place of the
//! binding's own ([`Engine::decide_by_canary`]). The binding's sessions
//! rule, its pins and its word for a pool the overload veto empties stand
//! for both profiles.
//!
//! **Beside a shadow.** A binding may name both. Its shadow is asked beside
//! the requests the binding's own profile decides, and a request the
//! canary decides asks none: a shadow's kinds are an answer against one
//! live profile. A host's own road holds that rule where it draws.
//!
//! **Beside a request match.** Under a document that matches by a fact of
//! the request, several bindings take a model's requests. A host knows no
//! binding ahead of a request. The canary is then read off the binding the
//! engine's own lookup finds: where a request's draw is asked
//! ([`Engine::drawn_by_request`]) and where it is decided
//! ([`Engine::decide_by_request`]). A canary decides for its own binding
//! alone. Where a binding of the model names a shadow, that decision keeps
//! the place of the binding it found
//! ([`Engine::decide_keeping_by_request`]): the binding's shadow reads the
//! same find.
//!
//! **Rows of its own.** A canary profile may read who holds a prompt
//! behind a binding's own profile that reads none
//! ([`Canary::holds_alone`]). A host keeps one table of holders a list,
//! and reads it by the canary profile's words there
//! ([`Engine::holders`]). A request the canary takes is named its
//! holders, and a request it leaves is named none.
//!
//! A pair's canary decides for its own binding alone too, at the pair's
//! first decision. A decode decided again follows its pair for the
//! canary's word, and reads the canary of the binding its own request
//! finds. A model's pair bindings may name a decode profile each, their
//! canaries' and their own. Such a pair runs the canary's of the binding it
//! finds, and that binding's own where it names none. The engine's two
//! entries that hold no pair ask the canary of the binding their call's
//! request finds.
//!
//! **What this build decides.** A canary of a binding of one profile whose
//! canary profile decides over what a decision of the binding's own
//! profile is handed, or reads rows of its own behind an own profile that
//! reads none ([`Engine::decides_a_share`]). And a canary of a binding of
//! a plan of several sides, a side at a time by the first of those tests.
//! It decides the binding's pairs, an encode request's pair among them
//! ([`Engine::decides_a_pairs_share`]). Under `epd` it may name a profile
//! for the encode side too, which then decides each item's encoder of an
//! encode request the canary takes ([`Canary::encode_of`]). The validator
//! refuses every other, by the canary's path.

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

/// What a canary profile may not read, as the validator prints each ahead
/// of "is not in this build". It reads affinity rows of its own behind a
/// binding's own profile that reads none ([`Canary::holds_alone`]), and in
/// no other shape. Not where both profiles read rows and are named them
/// apart, nor under a document that matches by a fact of the request, nor
/// beside a shadow, nor on a side of a pair's binding. Nor does it read a
/// ring by a place of its own where no request states that place.
const ROWS_ANOTHER_WAY: &str =
    "a canary profile that reads affinity rows another way than its binding's profile (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";
const ROWS_BESIDE_A_MATCH: &str = "a canary profile that reads affinity rows of its own in a document that matches by a fact of the request";
const ROWS_BESIDE_A_SHADOW: &str =
    "a canary profile that reads affinity rows of its own beside a shadow";
const ROWS_ON_A_SIDE: &str =
    "a canary profile that reads affinity rows of its own on a pair's side";
const RING_OF_ITS_OWN: &str = "a canary profile that reads a hash ring by a place of its own";

/// What a decision's entry reads of its binding's canary, as the form of
/// the entries' body ([`Engine::decide_as`]): nothing here, and the
/// binding's own profile decides.
pub(super) const OWN: u8 = 0;
/// The canary's profile decides: the entry's caller found that the canary
/// takes the request ([`Engine::decide_by_canary`]).
pub(super) const TAKEN: u8 = 1;
/// The canary is asked of the request where the decision finds its
/// binding, and decides the request it takes
/// ([`Engine::decide_by_request`]). The entries' body names the word for
/// its keeping form ([`Engine::decide_keeping_by_request`]).
pub(super) const ASKED: u8 = 2;

/// The requests a canary decides, by the one form its document writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CanaryBy {
    /// A share of the binding's requests, in a hundred (`percent`).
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
    /// The canary profile's position. Of a pair's binding, the profile
    /// that decides the prefill side of a pair the canary takes: the
    /// binding's own where the canary names none for that side.
    pub(super) profile: u16,
    /// Of a pair's binding, the profile that decides the decode side of a
    /// pair the canary takes, by the same rule. `None` under a binding of
    /// one profile.
    pub(super) decode: Option<u16>,
    /// Of an `epd` binding, the profile that decides each item's encoder
    /// of an encode request the canary takes ([`Self::encode_of`]). `None`
    /// where the canary names none: the binding's own encode profile
    /// decides every request's items.
    pub(super) encode: Option<u16>,
    /// The requests of the binding it decides.
    by: CanaryBy,
    /// The assignment that places a request the canary decides
    /// ([`placed_by`]): the binding's rule as the canary's picker reads it.
    pub(super) placing: Assignment,
    /// Whether the canary profile reads no affinity column: it decides
    /// less the rows named for the binding's own profile
    /// ([`ShadowRows::Unnamed`]), which would turn its pick to a draw.
    pub(super) unnamed: bool,
    /// Whether the canary profile reads a hash ring by another place than
    /// the binding's own profile states on it ([`Engine::rings_apart`]). A
    /// request the canary takes is then stated that profile's places on a
    /// ring its caller lends ([`Self::ring_of_its_own`]). Never under a
    /// pair's canary.
    ring_apart: bool,
    /// Whether the canary profile alone reads who holds a prompt at the
    /// binding's place ([`Self::holds_alone`]). Never under a pair's
    /// canary.
    holds: bool,
}

/// Which requests that a binding decides alone the spec's target source
/// holds to the worker each names ([`Engine::names_worker_alone_at`]).
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) enum NumberHolds<'e> {
    /// No request: each carries the header for nothing.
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

    /// Whether the canary profile alone reads who holds a prompt at the
    /// binding's place: it is named rows, and the binding's own profile reads
    /// no affinity column. The place's holders are then the canary profile's
    /// ([`Engine::holders`]): a host reads its one table of them by that
    /// profile's cap, ruling and record. A request the canary takes is named
    /// its holders from it. One it leaves is the binding's own profile's,
    /// which reads none: it is named no holder and nothing is kept of it.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn holds_alone(&self) -> bool {
        self.holds
    }

    /// The canary profile's position, where that profile reads a hash ring
    /// by a place of its own. That is another place than the binding's own
    /// profile states on a lent ring, or a place beside an own profile that
    /// reads no ring. `None` under every other canary, whose profile reads
    /// what the binding's own is stated.
    ///
    /// A host whose requests the engine's own call makes asks it of a
    /// request the canary takes, where it asks the canary
    /// ([`Self::takes`]). The request then states this profile's places in
    /// the place of the binding's own, asked of the ring's lender as a
    /// shadow profile's are. The canary is asked once, of the made request,
    /// so the places stated are the deciding profile's.
    #[cfg(feature = "in-process")]
    pub(crate) fn ring_of_its_own(&self) -> Option<u16> {
        self.ring_apart.then_some(self.profile)
    }

    /// The profiles that decide the two sides of a pair the canary takes:
    /// the prefill's, then the decode's.
    pub(super) fn sides(&self) -> [u16; 2] {
        [self.profile, self.decode.unwrap_or(self.profile)]
    }

    /// Whether the canary names its requests by their tenants: a reader of
    /// each request's tenant, as a binding's `match.tenant` is.
    pub(super) const fn by_tenants(&self) -> bool {
        matches!(self.by, CanaryBy::Tenants(_))
    }

    /// Whether each request itself says that the canary takes it: by its
    /// tenant or by a header, which stand ahead of the request's decision
    /// as they stand in it ([`Self::takes`]). A share is drawn inside the
    /// decision, by the request's routing key or by the seed of its
    /// making.
    #[cfg(feature = "in-process")]
    pub(super) const fn told_by_request(&self) -> bool {
        !matches!(self.by, CanaryBy::Share(_))
    }

    /// Whether the canary decides the request of `facts`.
    ///
    /// By a share: the first value of the canary's stream, in a hundred,
    /// stands under the share. The stream is the canary's own, opened by a
    /// name no stage answers by ([`Draw::for_stage`]). It is opened under
    /// the session key's fingerprint where the request carries a key, and
    /// under the request's seed where it carries none. The share is so one
    /// of the binding's keys, and of its requests that carry none.
    ///
    /// By tenants: the request states one of the tenants listed. A request
    /// that states no tenant is the binding's own profile's. By a header:
    /// the request carries the header, with one of the values where the
    /// canary names any, as a binding's `match.header` reads it.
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

    /// The profile that decides each item's encoder of the encode request
    /// of `facts`: the one the canary names for the encode side, where it
    /// takes the request ([`Self::takes`]). `None` for a request it leaves,
    /// and under a canary that names none, which is asked nothing here.
    ///
    /// The facts are the request's own, the ones its pair's decision asks
    /// the canary by ([`Engine::decide_pair`]). So an encode request is
    /// the canary's on its three sides or on none.
    #[inline]
    pub(super) fn encode_of(&self, facts: &RequestFacts<'_>) -> Option<u16> {
        self.encode.filter(|_| self.takes(facts))
    }

    /// Whether the canary decides a decode decided again at one of the
    /// engine's own two entries, which hold no pair: the canary is asked
    /// again, of this call's request ([`Self::takes`]). A key, a tenant
    /// and a header are what this call states. A request with no key fell
    /// to a share by its first decision's seed: `first_seed`, which opens
    /// the canary's stream here and no other draw of this call. A caller
    /// that holds no first decision hands none, and the binding's own
    /// profile decides such a request: a second draw would put a pair on
    /// both sides. A road that holds the pair asks nothing here and
    /// follows what the pair says ([`super::pair::FollowsBy`]).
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
    /// both in the spec's order: it decides the requests of the binding
    /// that `share` names ([`Canary::takes`]). The validator calls it for a
    /// binding of one profile whose document names a canary, behind the
    /// marks it sets ([`Self::places_by_key`]). A host that builds its
    /// bindings itself has no door to a canary yet.
    ///
    /// The canary profile decides over what a decision of the binding's
    /// own profile is handed, so it is taken where that is what it would
    /// be handed live. It reads the affinity rows named for the binding's
    /// own profile, or no affinity column, as the binding's shadow would
    /// ([`ShadowRows`]). A pool keeps one ruling of its warming rows and
    /// one record of sent prefixes: the binding's own profile's, where
    /// that profile reads who holds a prompt, and the canary reads those.
    /// A canary profile that shows its rows to a plugin is named no row.
    /// Where a stage of it reads the column, it is handed the column
    /// whole: beside a profile that is named rows it would read rows of
    /// its own. Over the column it rules its warming rows by its own
    /// numbers, as it does as a binding's own profile. The record of sent
    /// prefixes it reads there as the pool keeps it. One that reads the
    /// record by another source than the binding's own profile would read
    /// another column ([`ShadowRows::Apart`]).
    ///
    /// A canary profile that is named rows behind a binding's own profile
    /// that reads no affinity column reads rows of its own, and is taken
    /// too. The place's holders are then the canary profile's
    /// ([`Canary::holds_alone`], [`Self::holders`]), and so are the pool's
    /// ruling and its record. No second table is kept: the binding's own
    /// profile reads none, so the list's one table is read by the canary
    /// profile's words, and a request the canary leaves is named no
    /// holder. Such a canary is refused beside a shadow.
    /// On its own binding the shadow is asked beside a request the canary
    /// leaves, by a form that names every request its holders. And a model
    /// keeps one record of sent prefixes under one bound: where another
    /// binding of the model keeps it for its shadow alone, that shadow's
    /// entries would stand beside the canary's live ones
    /// ([`Self::record_kept_for_a_shadow`]).
    ///
    /// Under a document that matches by a fact of the request, a request
    /// is named its holders by the word of its binding's own profile
    /// ([`Self::names_holders`]). A canary profile that reads who holds
    /// a prompt would decide over no column behind an own profile that
    /// reads none. So it is refused there, in words of its own.
    ///
    /// Where rows are named, both profiles hold a naming to one test, and
    /// both stand under the key's mark or neither does. A shadow inside a
    /// lent placement map is held so too ([`Self::shadow_held_alike`]). The
    /// needs of its stages join the needs of the binding's place
    /// ([`Self::needs_for`]), and so does a request's headers where the
    /// canary asks one.
    ///
    /// A canary profile may read a hash ring by a place of its own
    /// ([`Self::rings_apart`]). `places_apart` says whether a request the
    /// canary takes is placed by that profile's own word. It is the host's
    /// word, which the validator reads off the catalog. Either no request
    /// is lent a ring, and each ring stage places by its own ring. Or what
    /// makes the host's requests states the canary profile's places for a
    /// request the canary takes ([`Canary::ring_of_its_own`]). Under any
    /// other host a request states one list of places, and such a canary
    /// is refused. Such a host is a lender with a maker of its own, whose
    /// list is its binding's own profile's, or a controller, whose frame's
    /// list is the deciding profile's, the binding's own or a named one's.
    /// It is refused under a document that matches by a fact of the
    /// request too, whatever the host. What answers there for a model's
    /// place on a lent ring answers for a binding's own profile
    /// ([`Self::ring_profiles`]).
    ///
    /// # Errors
    ///
    /// What this build does not decide, as the validator prints it behind
    /// the canary's path and ahead of "is not in this build". The engine
    /// is left as it was.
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
        // The canary profile reads who holds a prompt and the binding's own
        // reads none: the one shape in which a canary reads rows of its
        // own.
        let holders = |at: usize| {
            let needs = self.profile_needs.get(at);
            needs.is_some_and(|needs| needs.affinity)
        };
        let alone = holders(second) && !holders(live);
        let (unnamed, holds) = match rows {
            ShadowRows::Unnamed => (true, false),
            // A request of a document that matches by a fact of the request
            // is named its holders by its binding's own profile's word.
            _ if alone && self.matches_requests() => return Err(ROWS_BESIDE_A_MATCH),
            ShadowRows::Same if !named || alike => (false, false),
            // Named rows behind a profile that reads none: the place's
            // holders are the canary profile's, where no shadow stands
            // beside it.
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
    /// A model keeps one record under one bound. Each shadow's word was
    /// read at the build, beside the bindings' own profiles
    /// ([`super::live_reader_beside`]). A canary that holds alone is one more
    /// live reader of the record, which no shadow's word was read beside:
    /// its sends would stand under the bound the shadow's entries stand
    /// under.
    ///
    /// The answer is of the document, by the bindings' patterns alone: it
    /// says yes for every phase the two bindings cover. Asked once, where
    /// such a canary is taken.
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

    /// Whether a canary of the generation reads a hash ring by a place of
    /// its own ([`Canary::ring_of_its_own`]). A request such a canary takes
    /// is stated other places than the binding's own profile's, or none. So
    /// the generation's word that a lent ring keys every request it places
    /// is read with this one
    /// ([`AppliedSpec::hashes_keyed_on_rings_alone`](crate::document::AppliedSpec::hashes_keyed_on_rings_alone)).
    /// Asked once, where a document is put in force.
    pub(crate) fn canary_places_apart(&self) -> bool {
        let mut canaries = self
            .bindings
            .iter()
            .filter_map(|entry| entry.canary.as_ref());
        canaries.any(|canary| canary.ring_apart)
    }

    /// Whether the profile at `second` reads a hash ring by another place
    /// than the profile at `live` states on it. That is a canary's profile
    /// beside the binding's own, which states the request's place. A `live`
    /// that reads no ring states none.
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

    /// Makes the profiles at `sides` the canary of the binding of a plan
    /// of several sides at `at`, a `pd-pair` binding or an `epd` one. They
    /// are the prefill side's, the decode side's and, under `epd`, the
    /// encode side's, each `None` where the canary leaves that side to the
    /// binding's own profile. It decides the pairs of the binding that
    /// `share` names ([`Canary::takes`]), asked once, at a pair's first
    /// decision ([`Self::decide_pair`]). Both sides are decided there, and
    /// the decode side decided again for a caller that holds the pair. The
    /// engine's own two decode entries hold none and ask again
    /// ([`Self::decide_decode_held`]). The validator calls it, as it calls
    /// [`Self::decides_a_share`] for a binding of one profile.
    ///
    /// An encode request's pair is such a pair. Its pass decides it by the
    /// pair's own decision ([`Self::decide_encode_pair`]), which asks the
    /// canary of the request, and its decode decided again follows as a
    /// pair's does. Where the canary names a profile for the encode side,
    /// that profile decides each item's encoder of a request the canary
    /// takes. The pass asks the canary at its start for it, by the facts
    /// its pair's decision asks by ([`Canary::encode_of`]). An encode
    /// request is so asked twice, by one test, and falls on one side. Where
    /// the canary names none, each item's encoder runs the binding's own
    /// encode profile, whichever profile decides the pair.
    ///
    /// The encode side's profile is held to the tests of the pair's two
    /// sides, against the binding's own encode profile. It reads the
    /// encoders' affinity column by that profile's ruling, or none
    /// ([`super::reads_another_column`]), and a hash ring by that profile's
    /// place alone. The pass states each key its place on a lent ring by the
    /// deciding profile's own word. So the ring's test holds more than the
    /// pass needs: one rule stands for the three sides. Its needs join the
    /// encode phase's. One that shows its rows to a plugin is declined by
    /// the pass for a request with items, as the binding's own is.
    ///
    /// The binding's word that an encode request's rows rest
    /// ([`super::Entry::stands`]) holds that profile to the encode side's
    /// rule: no scorer, under a picker that reads no count. The profiles'
    /// own words were read with the bindings' own encode sides
    /// ([`rest_under`]), and a profile of one scorer says yes as a pair's
    /// side. So a document that stood whole stands whole no more where
    /// this profile holds a scorer, and its bindings answer.
    ///
    /// A side's canary profile decides over what the binding's own profile
    /// of that side is handed, by the tests of a binding of one profile, a
    /// side at a time. It may show its rows to a plugin. Each decision of a
    /// pair the canary takes opens that profile's scope over its side's
    /// list, as it opens the scope of the binding's own profile
    /// ([`Self::decide_pair`], [`Self::decode_again`]). The binding's word
    /// of rows written for a decision carries it
    /// ([`Self::with_canary_reads`]). A pair names no rows, and a side's
    /// pool carries one column, its live profile's: the canary's reads that
    /// column or none, as the side's shadow would
    /// ([`side_reads_another_column`]). And it reads a hash ring only by
    /// the place its side's own profile states. The needs of its stages
    /// join the needs of its side's phase, and a picker of it that leaves
    /// the placement to an assignment places its side
    /// ([`Self::places_side`]).
    ///
    /// # Errors
    ///
    /// The side, `0` the prefill's, `1` the decode's and `2` the encode's,
    /// with what this build does not decide of its profile. The validator
    /// prints it behind that side's path. The engine is left as it was.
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
        // The profiles of a pair the canary takes join the binding's word
        // of its rows ([`Self::rows_stand_under`]): such a pair reads what
        // they read, placed as the binding's rule places by their pickers.
        #[cfg(feature = "in-process")]
        let rests = {
            let declared = binding
                .sessions
                .map_or(Assignment::Delegate, |rule| rule.assignment);
            let assigned = |at: &u16| marks(*at).is_some_and(|marks| marks.by_assignment());
            let placing = placed_by(declared, decided.iter().any(assigned));
            rest_under(&self.reads_no_count, decided.map(usize::from), [placing])
        };
        // The canary's encode profile joins the word of a request the
        // encode side lays its pass for, by the encode side's rule: no
        // scorer, under a picker that reads no count. A profile's own word
        // says yes to one scorer that reads no count where no binding runs
        // the profile as its own encode side. An encode side rests under
        // no scorer: the pass holds a key of a prepared input to the
        // encoders under a load bound of its own, which reads their
        // requests in flight.
        #[cfg(feature = "in-process")]
        let encode_rests = encode.map(usize::from).is_none_or(|at| {
            let profile = self.profiles.get(at);
            let unscored = profile.is_some_and(|profile| profile.scorers.is_empty());
            unscored && self.reads_no_count.get(at) == Some(&true)
        });
        if let Some(entry) = self.bindings.get_mut(at) {
            entry.sides_placed |= placed;
            // The binding's words of its own pair were written of its own
            // profiles. A pair its canary may take is asked by no draw of
            // its sides: a draw is the binding's own profiles'.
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
        // The document's word of its pair bindings was read before this
        // one named a canary. Where the canary's profiles took the
        // binding's rest away it is read again: under a document every
        // pair of which stood no pair is asked its binding, and a pair of
        // this one would rest on the others' word. A document that stands
        // whole says so of every profile as a pair's side, the canary's
        // among them. Of an encode side it says so of the bindings' own
        // encode profiles alone: where the canary's encode profile does
        // not rest there, the document stands whole no more and its
        // bindings answer, each pair's own word standing as it was read.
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
                // Every pair stands as it did, or the pairs differ, or none
                // stands.
                self.some_stand = some;
                self.by_binding = match some {
                    [false, false] => ByBinding::None,
                    _ if every => ByBinding::Pairs,
                    _ => ByBinding::Asked,
                };
            }
        }
        // So was its word of the pairs asked by their draws, of each kind:
        // it is read again less this binding's.
        #[cfg(feature = "in-process")]
        if self.pairs_drawn {
            let drawn = |kind| self.bindings.iter().any(|entry| entry.pair_drawn == kind);
            self.pairs_drawn_in = [drawn(DrawnPair::Two), drawn(DrawnPair::ItsPass)];
            self.pairs_drawn = self.pairs_drawn_in != [false; 2];
        }
        Ok(())
    }

    /// Whether the canary of the pair's binding at `at`, in the spec's
    /// order, decides the pair of `facts`: as [`Self::decide_pair`] asks it
    /// at the pair's first decision. A host asks it for that decision's
    /// shadows: a pair the canary decides asks none, as a single request
    /// its canary decides asks none.
    #[cfg(feature = "in-process")]
    pub(crate) fn pair_canary_takes(&self, at: u32, facts: &RequestFacts<'_>) -> bool {
        let entry = self.bindings.get(at as usize);
        let canary = entry.and_then(|entry| entry.canary.as_ref());
        canary.is_some_and(|canary| canary.takes(facts))
    }

    /// Whether the pair's binding at `at`, in the spec's order, names a
    /// canary. A host asks it for the shadow of a decode decided again,
    /// beside what the held pair says. That decode is its canary's where
    /// the pair is and the spec in force names one
    /// ([`Self::decode_again`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn pair_names_a_canary(&self, at: u32) -> bool {
        let entry = self.bindings.get(at as usize);
        entry.is_some_and(|entry| entry.canary.is_some())
    }

    /// The canary of the binding at `at`, in the spec's order, where it is
    /// one of a binding of one profile: `None` where the binding names
    /// none. A host reads it where it reads the binding's shadow word
    /// ([`Self::shadow_at`]), by the one lookup of the binding. A pair's
    /// canary decides its pairs alone ([`Self::decide_pair`]): a request of
    /// one side that is asked by itself reads none here.
    pub(crate) fn canary_at(&self, at: u32) -> Option<&Canary> {
        let canary = self.bindings.get(at as usize)?.canary.as_ref();
        canary.filter(|canary| canary.decode.is_none())
    }

    /// The word of the requests that `canary`, the canary of the binding at
    /// `at`, leaves, as a list keeps it in the place of a shadow's word:
    /// the binding's shadow word ([`Self::shadow_at`]), where it names a
    /// shadow beside the canary. Under a canary whose profile alone reads
    /// who holds a prompt ([`Canary::holds_alone`]) it is the word of a
    /// request that is named its holders by the request
    /// ([`Self::BY_REQUEST`]). The binding's own profile decides such a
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
    /// of the place, so none is named its holders there. A document none
    /// of whose bindings of one profile names a canary pays one test of
    /// its flags, and no lookup.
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
    /// canary of the pair bindings of `model` decides. It is the canary's
    /// decode profile of the first binding the model's requests can take
    /// ([`Self::first_decoder`]). It is that binding's own where it names
    /// no canary, as a decode decided again runs. A label names a model and
    /// no request, so it finds no binding of its own. A host labels the
    /// decode side of such a pair by it
    /// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
    ///
    /// Where a request's facts choose among the model's pair bindings, the
    /// first of them answers where those name one decode profile for such
    /// a pair. Under a document two of whose bindings name one each for
    /// one request ([`Self::canary_decode_by_request`]), a model is
    /// answered as a question of a model alone is ([`Self::pair_entry`]).
    /// That is `None` where its first binding asks a fact of a request, and
    /// the pair's request says which canary took it
    /// ([`Self::canary_decode_by`]). `None` where no pair binding names the
    /// model.
    ///
    /// The lookup finds a binding as every question of a model does, and
    /// only its miss reads the document's word. A binding that names a
    /// canary then answers by one load, and one that names none out of
    /// line ([`own_decode`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decode(&self, model: &str) -> Option<u16> {
        let entry = super::paired(self.first_decoder::<true>(model)?)?;
        match entry.canary.as_ref() {
            Some(canary) => Some(canary.sides()[1]),
            None => Some(own_decode(&entry.binding)),
        }
    }

    /// [`Self::canary_decode`] by a pair's request, where no one binding
    /// answers for its model. It is the canary's decode profile of the
    /// binding the request of `facts` takes at its prefill, whose canary
    /// took the pair ([`Self::asked_decode_binding`]). It is that binding's
    /// own where it names no canary. `None` where no binding names the
    /// model.
    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decode_by(&self, facts: &RequestFacts<'_>) -> Option<u16> {
        let entry = self.asked_decode_binding(facts)?;
        let canary = entry.canary.as_ref();
        Some(canary.map_or_else(|| live_sides(&entry.binding), Canary::sides)[1])
    }

    /// `needs` with the needs of the profile of `canary`, a binding's: a
    /// decision of the binding's place may be that profile's. Under a
    /// pair's canary it may be any side's: the encode side's too, where an
    /// `epd` binding's canary names one. A canary by a header reads the
    /// request's headers too. One test under a binding that names none.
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
    /// with the reads of the profile of `canary`, the binding's. Those are
    /// its needs ([`Self::with_canary_needs`]), its word that it shows its
    /// rows to a plugin, and its word of a stage that may refuse by a
    /// report of leases. A decision of the place may be that profile's. So
    /// a host that writes its rows for one profile of a place writes them
    /// for each. A host that applies its gateways' reports late applies
    /// them first for every request of the binding, whichever profile
    /// decides it. One test under a binding that names none.
    ///
    /// `phase` is the place's. A pair's canary holds a second profile,
    /// its decode side's, which is shown the decodes alone: its scope
    /// joins the word of the decode's phase and of no other. An `epd`
    /// binding's canary may hold a third, its encode side's, by the same
    /// rule at the encode's phase.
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
        // A pair's canary holds a profile a side, and each may show its
        // rows ([`Self::decides_a_pairs_share`]): the decode's and the
        // encode's each add their word of a late report, and their scope
        // at their own phase.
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
    /// ([`Canary::takes`]). It is the same whole decision, under the
    /// canary's profile and the assignment that places by it, in the place
    /// of the binding's own profile. The binding's sessions rule, its pins
    /// and its word for a pool the overload veto empties are read as
    /// [`Self::decide`] reads them. The decision's trace names the canary
    /// profile's position. A canary profile that reads no affinity column
    /// decides less the rows named for the binding's own. Under a binding
    /// that names no canary it is [`Self::decide`].
    ///
    /// The decision is a live one: its host issues its lease. The lease's
    /// words are told as every lease's are, to every stage of the document
    /// that takes them, whichever profile decided.
    ///
    /// In line in each caller: the decision under no veto and the one
    /// behind a written veto each hold their own.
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
    /// by the request ([`Self::decide_by_request`]). The draw it names is
    /// the binding's own profile's, so a request the canary of its binding
    /// takes is no draw: its host writes every record and asks
    /// [`Self::decide_by_request`]. The canary is read off the binding
    /// this lookup finds, and asked last.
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
    /// ahead. Under a document that matches by a fact of the request, a
    /// model's requests are taken by several bindings, and one of them
    /// names a canary ([`Self::SECOND_BY_REQUEST`]). The decision finds the
    /// request's binding, as [`Self::decide`] does, and asks that binding's
    /// canary there ([`Canary::takes`]). A request the canary takes is
    /// decided as [`Self::decide_by_canary`] decides it. Every other is
    /// decided as [`Self::decide`] does, a request of a binding that names
    /// no canary among them. The canary is read off the binding the
    /// decision's own lookup finds: no walk beside it names the binding.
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
    /// may be asked behind it: a binding the model's requests can take
    /// names a shadow ([`Self::SHADOW_BY_REQUEST`]). It makes the same
    /// decision, as the keeping entry makes its own
    /// ([`Self::decide_keeping`]): under a sessions rule the scratch keeps
    /// what the decision learned of the request's key.
    ///
    /// The scratch keeps one thing more: the place of the binding this
    /// decision's lookup found, where that binding's own profile decided.
    /// The request's shadow is asked of that place
    /// ([`Self::shadow_found`], [`Self::shadow_kept`]), so the binding is
    /// found once a request, and its canary and its shadow read that one
    /// find. No place is kept where the canary took the request, where no
    /// binding took it, and where the decision answered ahead of its
    /// lookup. A place an earlier decision left is forgotten first.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_keeping_by_request(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        // No reading and no place yet: what an earlier decision left is no
        // word of this request.
        scratch.sessions_found.forget();
        scratch.found = None;
        self.decide_as::<true, ASKED>(facts, pool, candidates, cx, scratch)
    }
}

/// The decode profile of `binding`, a pair's that names no canary, by
/// position ([`live_sides`]): what labels a pair another binding's canary
/// took, where `binding` answers for the model
/// ([`Engine::canary_decode`]).
///
/// Cold and out of line: under every other document the binding that
/// answers for a model names the canary, and the label is one load.
#[cold]
#[inline(never)]
#[cfg(feature = "in-process")]
fn own_decode(binding: &super::Binding) -> u16 {
    live_sides(binding)[1]
}
