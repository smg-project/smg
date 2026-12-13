//! The bindings of a document that share a request: what a document's
//! check asks of two bindings at a time.
//!
//! A binding that asks a fact of the request leaves the requests it does
//! not take to the bindings behind it ([`RequestMatch`]). So two bindings
//! of one document can take requests of one model at one phase, and a
//! host reads some things of a model alone. A document's check holds such
//! bindings to state those things alike: [`BesideAPair`] answers for a
//! list's holders, a pair's plan, a request's key and a hash ring's
//! places, and [`OfOneModel`] for an admission's words. Both find the
//! binding that takes a binding's requests first once ([`Takers`]).

use std::cell::Cell;

// `Engine` is named only by doc links of this module.
#[cfg(doc)]
use super::Engine;
use super::{
    profile_index, slot, Binding, HeadPlaces, NamedBy, Plan, Profile, RequestMatch, RowTests,
    PHASES,
};
use crate::engine::view::Phase;

/// Which bindings can share a request at a given phase ([`Self::share_at`]).
///
/// They must agree on what the host reads by model alone, such as a pair's plan
/// ([`Self::share`]), key sources ([`Self::share_a_request`]) or ring positions
/// ([`Self::second_ring`]). With one holder table per list, the validator rejects the spec
/// if [`Self::second_holders`] finds a conflict. For hosts that read holders by profile,
/// `rows_apart` numbers the row sets of `single` profiles instead.
/// [`Takers`] caches the first taker for each binding and phase.
pub(crate) struct BesideAPair<'a> {
    bindings: &'a [Binding],
    /// What each binding asks of a request, place for place.
    asked: &'a [RequestMatch],
    /// The binding that takes each binding's requests first.
    takers: Takers<'a>,
}

impl<'a> BesideAPair<'a> {
    /// The question over `bindings`, where `asked` is what each asks of a
    /// request, place for place.
    pub(crate) fn of(bindings: &'a [Binding], asked: &'a [RequestMatch]) -> Self {
        Self {
            bindings,
            asked,
            takers: Takers::over(bindings, asked),
        }
    }

    /// Whether the binding at `at` asks a fact of the request.
    pub(crate) fn asks(&self, at: usize) -> bool {
        let asked = self.asked.get(at);
        asked.is_some_and(|asks| !asks.asks_nothing())
    }

    /// The last place a binding can stand at and share a request with the
    /// one at `first`: behind the bindings that take the requests of both
    /// of a pair's phases first, the binding at `first` shares none.
    pub(crate) fn reach(&self, first: usize) -> usize {
        let decode = self.takers.taker(first, Phase::Decode);
        self.takers.taker(first, Phase::Prefill).max(decode)
    }

    /// Whether one request can be taken by the binding at `first` and by
    /// the one at `second`, a later place, where a plan of several sides
    /// stands among the two: at one of a pair's two phases.
    ///
    /// A host asks what a pair's plan decides of a model alone, ahead of a
    /// request's facts, and a decode decided after its prefill may state a
    /// request that another of the model's bindings takes, or none of them.
    /// So two that share here state those words alike
    /// ([`Engine::first_taker`]).
    pub(crate) fn share(&self, first: usize, second: usize) -> bool {
        let (earlier, later) = (&self.bindings[first], &self.bindings[second]);
        let pairs = |binding: &Binding| matches!(binding.plan, Plan::PdPair | Plan::Epd { .. });
        (pairs(earlier) || pairs(later))
            && [Phase::Prefill, Phase::Decode]
                .into_iter()
                .any(|phase| self.share_at(first, second, phase))
    }

    /// Whether two bindings of a plan of several sides that one request
    /// can be taken by ([`Self::share`]) name a decode profile each. Under
    /// a document where none do, the first binding a model's requests can
    /// take names the decode profile of each of them, and the engine
    /// answers for a model by it ([`Engine::decode_profile_of`]). The
    /// engine is told behind its build ([`Engine::decode_by_request`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn decodes_apart(&self) -> bool {
        let own = |binding: &Binding, _| binding.decode_profile.unwrap_or(binding.profile);
        self.pairs_apart(own, |one, other| one != other)
    }

    /// [`Self::decodes_apart`] of the decode profile a pair a canary took
    /// runs: whether two such bindings name one each, where one of the two
    /// names a canary. Two that name no canary hold no canary's pair: the
    /// decode profiles of their own are the other word's. `canarys` says
    /// of the binding at a place what a built binding does not hold:
    /// whether it names a canary, and the decode profile a canary's pair
    /// runs under it, which is its own where it names no canary. Under a
    /// document where none do, the first binding a model's requests can
    /// take names that profile for each of them
    /// ([`Engine::canary_decode`]). The engine is told behind its build
    /// ([`Engine::canary_decode_by_request`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decodes_apart<K: PartialEq>(
        &self,
        canarys: impl Fn(usize) -> (bool, K),
    ) -> bool {
        let apart = |one: &(bool, K), other: &(bool, K)| (one.0 || other.0) && one.1 != other.1;
        self.pairs_apart(|_, at| canarys(at), apart)
    }

    /// Whether two bindings of a plan of several sides that one request
    /// can be taken by ([`Self::share`]) are `apart` in what `named` reads
    /// of a binding and its place.
    #[cfg(feature = "in-process")]
    fn pairs_apart<K>(
        &self,
        named: impl Fn(&Binding, usize) -> K,
        apart: impl Fn(&K, &K) -> bool,
    ) -> bool {
        let stated = |at: usize| {
            let binding = &self.bindings[at];
            let pairs = matches!(binding.plan, Plan::PdPair | Plan::Epd { .. });
            pairs.then(|| named(binding, at))
        };
        (0..self.bindings.len()).any(|first| {
            let Some(own) = stated(first).filter(|_| self.asks(first)) else {
                return false;
            };
            // No binding behind `last` shares a request with this one.
            let last = self.reach(first).min(self.bindings.len() - 1);
            (first + 1..=last).any(|second| {
                let unlike = stated(second).is_some_and(|other| apart(&own, &other));
                unlike && self.share(first, second)
            })
        })
    }

    /// Whether one request of `phase` can be taken by the binding at
    /// `first` and by the one at `second`, a later place: their patterns
    /// share a model, both cover the phase, and the earlier asks a fact of
    /// the request, so a request it does not take goes on to the later. A
    /// binding ahead of the later that asks nothing, covers the phase and
    /// names every model of either takes each such request first: the two
    /// then share none there.
    pub(crate) fn share_at(&self, first: usize, second: usize, phase: Phase) -> bool {
        let (earlier, later) = (&self.bindings[first], &self.bindings[second]);
        self.asks(first)
            && earlier.shares_a_model(later)
            && earlier.covers(phase)
            && later.covers(phase)
            && self.takers.taker(first, phase) >= second
            && self.takers.taker(second, phase) >= second
    }

    /// [`Self::reach`] at every phase: the last place a binding of any
    /// plan can stand at and share a request with the one at `first`.
    pub(crate) fn reach_of_a_request(&self, first: usize) -> usize {
        let takers = PHASES.iter().map(|&phase| self.takers.taker(first, phase));
        takers.max().unwrap_or(usize::MAX)
    }

    /// Whether one request can be taken by the binding at `first` and by
    /// the one at `second`, a later place, whatever their plans: at any
    /// phase. A question a host asks of a model alone at each phase is
    /// held alike over two such bindings (a request's key sources:
    /// `AppliedSpec::key_sources_for`).
    pub(crate) fn share_a_request(&self, first: usize, second: usize) -> bool {
        let shared = |&phase: &Phase| self.share_at(first, second, phase);
        PHASES.iter().any(shared)
    }

    /// Whether a request that the binding at `first` does not take may be
    /// taken by no binding at all: at a phase that binding covers, no
    /// binding asks nothing, covers the phase and names every model of it
    /// ([`Takers::taker`]). A host that reads a fact at two ends, apart,
    /// holds what such a binding states to a request that no binding took.
    pub(crate) fn leaves_to_none(&self, first: usize) -> bool {
        let own = &self.bindings[first];
        let untaken =
            |&phase: &Phase| own.covers(phase) && self.takers.taker(first, phase) == usize::MAX;
        PHASES.iter().any(untaken)
    }

    /// The first binding that needs different rows from an earlier one, and their shared phase.
    /// `named` describes the rows by profile index, with `None` for profiles that read no holders.
    ///
    /// With one holder table per list, the first taker for that model and phase whose profile
    /// reads holders names the shared rows ([`Engine::asked_holders`]). A canary's profile is not
    /// counted: when matching on request facts, it may read only its binding's profile's rows
    /// ([`Engine::decides_a_share`]). Unbound profiles do not count either. An override
    /// ([`Engine::allow_override`]) is checked with the requested profile on the binding and
    /// refused if it creates a conflict.
    pub(crate) fn second_holders(
        &self,
        named: &[Option<HoldersNamed>],
        by_profile: bool,
    ) -> Option<(usize, Phase)> {
        self.bindings
            .iter()
            .enumerate()
            .find_map(|(second, binding)| {
                if by_profile && binding.plan == Plan::Single {
                    return None;
                }
                let later = |&phase: &Phase| self.later_at(named, second, phase).is_some();
                PHASES.into_iter().find(later).map(|phase| (second, phase))
            })
    }

    /// The profile the binding at `second` names for `phase`, by its
    /// place, where it is the later of two that read who holds a prompt
    /// by rows of their own: a binding ahead that shares a request of the
    /// phase with it ([`Self::share_at`]) names another such profile, and
    /// the two are not named alike ([`HoldersNamed`]).
    fn later_at(&self, named: &[Option<HoldersNamed>], second: usize, phase: Phase) -> Option<u16> {
        // The profile the binding at `at` resolves `phase` to, by its
        // place, with its words: where it reads holders.
        let reads = |at: usize| {
            let index = profile_index(&self.bindings[at], phase)?;
            let by = named.get(usize::from(index))?.as_ref()?;
            Some((index, by))
        };
        let (other, as_named) = reads(second)?;
        // Two profiles at the phase, each reads holders, by rows of its own.
        let apart = |first: usize| {
            reads(first).is_some_and(|(own, by)| own != other && !by.alike(as_named))
        };
        let shared = |first: usize| apart(first) && self.share_at(first, second, phase);
        (0..second).any(shared).then_some(other)
    }

    /// The set of rows each profile reads, by the profile's place, for an
    /// engine whose host keeps a table of holders by the profile
    /// ([`Engine::rows_apart`]): zero for a profile that reads the table a
    /// list keeps by its model, and a set's number, from one, for each
    /// later profile of two that read rows of their own
    /// ([`Self::later_at`]); later profiles named alike share a set.
    ///
    /// A profile left at zero reads the list's own table rightly. Each
    /// binding ahead of its own that shares a request with it names that
    /// profile, one named alike, or one that reads no holder. And the
    /// first of a model's bindings whose profile reads holders names the
    /// list's table ([`Engine::asked_holders`]).
    pub(crate) fn rows_apart(&self, named: &[Option<HoldersNamed>]) -> Vec<u16> {
        let mut sets = vec![0; named.len()];
        // The first profile of each set, by the set's place.
        let mut firsts: Vec<u16> = Vec::new();
        let words = |at: u16| named.get(usize::from(at)).and_then(Option::as_ref);
        for (second, binding) in self.bindings.iter().enumerate() {
            if binding.plan != Plan::Single {
                continue;
            }
            for &phase in &PHASES {
                let Some(later) = self.later_at(named, second, phase) else {
                    continue;
                };
                let alike = |first: &u16| {
                    let two = words(*first).zip(words(later));
                    *first == later || two.is_some_and(|(first, by)| first.alike(by))
                };
                let set = firsts.iter().position(alike).unwrap_or_else(|| {
                    firsts.push(later);
                    firsts.len() - 1
                });
                sets[usize::from(later)] = u16::try_from(set + 1).unwrap_or(u16::MAX);
            }
        }
        sets
    }

    /// The first profile, by place, that is the later of two reading a hash ring by two
    /// rules ([`RingRead::alike`]) where one binding's requests reach both, its canary's
    /// aside, or two bindings' that share a request ([`Self::share_a_request`]) do;
    /// `None` where none is. `read` holds each profile's word, `counted` what each
    /// binding's requests reach ([`CountedRings`]), `canary` each binding's canary
    /// profiles' places. A host that states a request's places on a lent ring by its
    /// model alone ([`Engine::asked_ring`]) has the validator refuse that profile; under
    /// a host that states the deciding profile's places the walk refuses nothing and
    /// the engine is told the answer (`Engine::rings_by_request`). A canary is not
    /// held against its own binding's profiles ([`Engine::decides_a_share`] holds
    /// it), only against another binding's reach. A profile no binding reaches counts for
    /// no model. If either ring reader is unreachable, an earlier check rejects the later one.
    pub(crate) fn second_ring(
        &self,
        read: &[Option<RingRead>],
        counted: &[CountedRings],
        canary: &[Vec<u16>],
    ) -> Option<u16> {
        // Each profile that reads a ring, in the profiles' order, with its word as
        // a number: the place of the first profile that reads the ring alike, its
        // own where none ahead does. `firsts` holds the document's words, each once.
        let mut firsts: Vec<(u16, &RingRead)> = Vec::new();
        let mut ring: Vec<(u16, u16)> = Vec::new();
        for (at, word) in read.iter().enumerate() {
            let (Ok(place), Some(word)) = (u16::try_from(at), word) else {
                continue;
            };
            let known = firsts.iter().find(|(_, first)| word.alike(first));
            let number = known.map_or(place, |&(first, _)| first);
            if known.is_none() {
                firsts.push((place, word));
            }
            ring.push((place, number));
        }
        // The profiles at `places` that read a ring, each with its number.
        let numbered = |places: &[u16]| -> Vec<(u16, u16)> {
            let found = |place: &u16| ring.binary_search_by_key(place, |&(at, _)| at).ok();
            places.iter().filter_map(found).map(|at| ring[at]).collect()
        };
        // The document's own two words: what a binding whose request may
        // name any profile reaches, beside its canary's and with them.
        let every = TwoWords::in_order(&ring);
        let words = |at: usize, with_canary: bool| match counted.get(at) {
            Some(CountedRings::Every) => every,
            Some(CountedRings::Named(places)) => {
                let mut reached = numbered(places);
                let canary = canary.get(at).filter(|_| with_canary);
                reached.extend(numbered(canary.map_or(&[][..], Vec::as_slice)));
                TwoWords::of(reached)
            }
            None => TwoWords::default(),
        };
        let count = self.bindings.len();
        // Within one binding, beside its canary's: its second word.
        let own = (0..count).filter_map(|at| words(at, false).second);
        let mut later = own.map(|(place, _)| place).min();
        // Over two bindings that share a request, their canaries' among
        // what each reaches.
        let all: Vec<TwoWords> = (0..count).map(|at| words(at, true)).collect();
        let beside = |first: usize, second: usize| all[first].later_beside(&all[second]);
        for first in 0..count {
            let last = self.reach_of_a_request(first).min(count - 1);
            for second in first + 1..=last {
                let Some(found) = beside(first, second) else {
                    continue;
                };
                let ahead = later.is_none_or(|later| found < later);
                if ahead && self.share_a_request(first, second) {
                    later = Some(found);
                }
            }
        }
        later
    }
}

/// The first two words a list of profiles reads a hash ring by, in the
/// order of the profiles' places: each as the first of its places in the
/// list, with the word's number ([`BesideAPair::second_ring`]). The two
/// answer for the whole list: the later of two profiles of two words, in
/// one list or over two, stands among the first two words of each.
#[derive(Clone, Copy, Default)]
struct TwoWords {
    first: Option<(u16, u16)>,
    second: Option<(u16, u16)>,
}

impl TwoWords {
    /// Over `reached`, each a profile's place with its word's number.
    fn of(mut reached: Vec<(u16, u16)>) -> Self {
        reached.sort_unstable();
        Self::in_order(&reached)
    }

    /// [`Self::of`] over profiles in the order of their places.
    fn in_order(reached: &[(u16, u16)]) -> Self {
        let first = reached.first().copied();
        let other = |(_, word): (u16, u16)| reached.iter().copied().find(|&(_, own)| own != word);
        Self {
            first,
            second: first.and_then(other),
        }
    }

    /// The later of two profiles of two words, one of this list and one of
    /// `other`: of the pairs that stand so, the one whose later profile
    /// stands first. `None` where the two lists read by one word, or
    /// either holds no profile.
    fn later_beside(&self, other: &Self) -> Option<u16> {
        let ((own, word), (theirs, their_word)) = (self.first?, other.first?);
        if word != their_word {
            return Some(own.max(theirs));
        }
        // One first word in both: the second word of either stands beside
        // the other list's first.
        let mine = self.second.map(|(place, _)| place.max(theirs));
        let yours = other.second.map(|(place, _)| place.max(own));
        mine.into_iter().chain(yours).min()
    }
}

/// For each of a document's bindings and each phase, the binding that
/// takes its requests first ([`Self::taker`]): found once a binding and a
/// phase, and kept.
struct Takers<'a> {
    bindings: &'a [Binding],
    /// The places of the bindings that ask nothing, in the document's order.
    unasking: Vec<usize>,
    /// [`Self::taker`]'s answer for each binding at each phase, by the
    /// phase's slot, once it is asked.
    kept: Vec<[Cell<Option<usize>>; PHASES.len()]>,
}

impl<'a> Takers<'a> {
    /// The takers over `bindings`, where `asked` is what each asks of a
    /// request, place for place.
    fn over(bindings: &'a [Binding], asked: &[RequestMatch]) -> Self {
        let asks = |at: &usize| asked.get(*at).is_some_and(|asks| !asks.asks_nothing());
        Self {
            bindings,
            unasking: (0..bindings.len()).filter(|at| !asks(at)).collect(),
            kept: vec![Default::default(); bindings.len()],
        }
    }

    /// The place of the first binding that asks nothing, covers `phase`
    /// and names every model of the binding at `at`: it takes each request
    /// of the phase that binding would, so a binding behind it shares none
    /// of them. `usize::MAX` where no binding does. Found once and kept.
    fn taker(&self, at: usize, phase: Phase) -> usize {
        let kept = &self.kept[at][slot(phase)];
        if let Some(found) = kept.get() {
            return found;
        }
        let own = &self.bindings[at];
        let takes = |ahead: &&usize| {
            let ahead = &self.bindings[**ahead];
            ahead.covers(phase) && ahead.names_every_model_of(own)
        };
        let found = self.unasking.iter().find(takes).copied();
        let found = found.unwrap_or(usize::MAX);
        kept.set(Some(found));
        found
    }
}

/// What a host names the rows of a profile that reads who holds a prompt
/// by, said ahead of the engine's build: the words the engine keeps of the
/// profile once it is built ([`NamedBy`]), under the accounting time the
/// validator tells it ([`Engine::accounts_within`]), and whether the
/// validator marks the profile as one a key places
/// ([`Engine::places_by_key`]).
pub(crate) struct HoldersNamed {
    by: NamedBy,
    keyed: bool,
}

impl HoldersNamed {
    /// The words of `profile`, under the accounting time `within`, and
    /// under the key's mark where `keyed`.
    pub(crate) fn of(profile: &Profile, within: u32, keyed: bool) -> Self {
        let mut by = profile.named_by(RowTests::of(&profile.filters));
        by.accounting = within;
        Self { by, keyed }
    }

    /// Whether the two profiles are named the same rows of a list
    /// ([`NamedBy::names_as`]), are held to one test of a row under any
    /// cap, and stand under the key's mark both or neither.
    ///
    /// A host that holds a naming to its profile's test under any cap
    /// hands a request the first taker's test of a row
    /// ([`Engine::keeps_for`]), and that test answers nothing under the
    /// key's mark. With one of the three apart, a request the second
    /// profile decides would be named its holders by the first's filters.
    pub(super) fn alike(&self, other: &Self) -> bool {
        self.by.names_as(&other.by)
            && self.by.held.same_test(other.by.held)
            && self.keyed == other.keyed
    }
}

/// How a profile reads a lent hash ring, determined before the engine is built.
///
/// Two profiles agree ([`Self::alike`]) if both cut heads by the same rule ([`HeadPlaces`])
/// or both use key text ([`Scorer::places_by_key_text`](super::Scorer::places_by_key_text)).
/// A request's ring positions are set once, at creation. In specs that match on request facts,
/// positions set by model require agreement among the ring readers that model's requests
/// reach ([`BesideAPair::second_ring`]). Even with the deciding profile's positions, distinct
/// ring-reading profiles on the sides of one binding must agree.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RingRead {
    /// Every scorer of the profile that reads a ring places by heads cut
    /// by this one rule: its depth, and the view's boundaries.
    Heads(u32, Box<[u32]>),
    /// Every scorer of the profile that reads a ring places by the
    /// routing value's own text: one place, whichever profile reads it.
    Key,
    /// No one statement is the profile's: two rules of heads, a head's
    /// place beside the text's, or a ring read by another stage.
    Apart,
}

impl RingRead {
    /// The word of `profile`, a profile that reads a ring.
    pub(crate) fn of(profile: &Profile) -> Self {
        match HeadPlaces::of(profile) {
            HeadPlaces::Rule(depth, boundaries) => Self::Heads(depth, boundaries),
            HeadPlaces::Unread => Self::Apart,
            HeadPlaces::Apart => {
                let stages = profile.scorers.iter();
                let mut rings = stages.filter(|stage| stage.scorer.needs().ring);
                if rings.all(|stage| stage.scorer.places_by_key_text()) {
                    Self::Key
                } else {
                    Self::Apart
                }
            }
        }
    }

    /// Whether a request states one list of places for the two profiles:
    /// both cut its heads by one rule, or both read its key's own text.
    pub(crate) fn alike(&self, other: &Self) -> bool {
        *self != Self::Apart && self == other
    }
}

/// The profiles that read a ring among those one binding's requests can
/// be decided or asked by beside its canary's
/// ([`BesideAPair::second_ring`]).
pub(crate) enum CountedRings {
    /// The binding's own and its shadow's, by their places.
    Named(Vec<u16>),
    /// Every profile of the document: a request may name the one that
    /// decides it ([`Engine::allow_override`]).
    Every,
}

/// Whether two bindings can take requests for one model across plans and phases ([`Self::share`]).
///
/// Their patterns must overlap. Each must cover a phase with no earlier binding that covers
/// it, asks nothing of the request and names every model of either binding ([`Takers`]).
///
/// Only admissions with load limits keep an order per model. For two bindings naming
/// such admissions, the same plan requires the same admission. A shared admission
/// requires the same labels and matching send tallies on common sides.
pub(crate) struct OfOneModel<'a> {
    bindings: &'a [Binding],
    /// The binding that takes each binding's requests first.
    takers: Takers<'a>,
}

impl<'a> OfOneModel<'a> {
    /// The question over `bindings`, where `asked` is what each asks of a
    /// request, place for place.
    pub(crate) fn of(bindings: &'a [Binding], asked: &[RequestMatch]) -> Self {
        Self {
            bindings,
            takers: Takers::over(bindings, asked),
        }
    }

    /// Whether the binding at `first` and the one at `second`, a later
    /// place, each take a request of one model.
    pub(crate) fn share(&self, first: usize, second: usize) -> bool {
        self.bindings[first].shares_a_model(&self.bindings[second])
            && self.takes(first, first, second)
            && self.takes(second, first, second)
    }

    /// Whether the binding at `at`, one of the two at `first` and
    /// `second`, takes a request of a model the two share: at a phase it
    /// covers, no binding ahead of it takes every request of either's
    /// models.
    fn takes(&self, at: usize, first: usize, second: usize) -> bool {
        PHASES.into_iter().any(|phase| {
            self.bindings[at].covers(phase)
                && self.takers.taker(first, phase) >= at
                && self.takers.taker(second, phase) >= at
        })
    }
}
