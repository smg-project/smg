//! A binding that asks a fact of the request leaves requests it does not take to the bindings
//! behind it, so a document's check holds bindings that share a request to state alike what a host
//! reads by model.

use std::cell::Cell;

#[cfg(doc)]
use super::Engine;
use super::{
    profile_index, slot, Binding, HeadPlaces, NamedBy, Plan, Profile, RequestMatch, RowTests,
    PHASES,
};
use crate::engine::view::Phase;

pub(crate) struct BesideAPair<'a> {
    bindings: &'a [Binding],
    asked: &'a [RequestMatch],
    takers: Takers<'a>,
}

impl<'a> BesideAPair<'a> {
    pub(crate) fn of(bindings: &'a [Binding], asked: &'a [RequestMatch]) -> Self {
        Self {
            bindings,
            asked,
            takers: Takers::over(bindings, asked),
        }
    }

    pub(crate) fn asks(&self, at: usize) -> bool {
        let asked = self.asked.get(at);
        asked.is_some_and(|asks| !asks.asks_nothing())
    }

    pub(crate) fn reach(&self, first: usize) -> usize {
        let decode = self.takers.taker(first, Phase::Decode);
        self.takers.taker(first, Phase::Prefill).max(decode)
    }

    /// A host asks what a pair's plan decides of a model alone, ahead of a request's facts, so two
    /// bindings that share here must state those words alike.
    pub(crate) fn share(&self, first: usize, second: usize) -> bool {
        let (earlier, later) = (&self.bindings[first], &self.bindings[second]);
        let pairs = |binding: &Binding| matches!(binding.plan, Plan::PdPair | Plan::Epd { .. });
        (pairs(earlier) || pairs(later))
            && [Phase::Prefill, Phase::Decode]
                .into_iter()
                .any(|phase| self.share_at(first, second, phase))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn decodes_apart(&self) -> bool {
        let own = |binding: &Binding, _| binding.decode_profile.unwrap_or(binding.profile);
        self.pairs_apart(own, |one, other| one != other)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decodes_apart<K: PartialEq>(
        &self,
        canarys: impl Fn(usize) -> (bool, K),
    ) -> bool {
        let apart = |one: &(bool, K), other: &(bool, K)| (one.0 || other.0) && one.1 != other.1;
        self.pairs_apart(|_, at| canarys(at), apart)
    }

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

    pub(crate) fn share_at(&self, first: usize, second: usize, phase: Phase) -> bool {
        let (earlier, later) = (&self.bindings[first], &self.bindings[second]);
        self.asks(first)
            && earlier.shares_a_model(later)
            && earlier.covers(phase)
            && later.covers(phase)
            && self.takers.taker(first, phase) >= second
            && self.takers.taker(second, phase) >= second
    }

    pub(crate) fn reach_of_a_request(&self, first: usize) -> usize {
        let takers = PHASES.iter().map(|&phase| self.takers.taker(first, phase));
        takers.max().unwrap_or(usize::MAX)
    }

    pub(crate) fn share_a_request(&self, first: usize, second: usize) -> bool {
        let shared = |&phase: &Phase| self.share_at(first, second, phase);
        PHASES.iter().any(shared)
    }

    /// Whether a request that the binding at `first` does not take may be taken by no binding at
    /// all.
    pub(crate) fn leaves_to_none(&self, first: usize) -> bool {
        let own = &self.bindings[first];
        let untaken =
            |&phase: &Phase| own.covers(phase) && self.takers.taker(first, phase) == usize::MAX;
        PHASES.iter().any(untaken)
    }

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

    fn later_at(&self, named: &[Option<HoldersNamed>], second: usize, phase: Phase) -> Option<u16> {
        let reads = |at: usize| {
            let index = profile_index(&self.bindings[at], phase)?;
            let by = named.get(usize::from(index))?.as_ref()?;
            Some((index, by))
        };
        let (other, as_named) = reads(second)?;
        let apart = |first: usize| {
            reads(first).is_some_and(|(own, by)| own != other && !by.alike(as_named))
        };
        let shared = |first: usize| apart(first) && self.share_at(first, second, phase);
        (0..second).any(shared).then_some(other)
    }

    /// Zero means the profile reads the table a list keeps by its model; otherwise the value is a
    /// set's number, counted from one.
    pub(crate) fn rows_apart(&self, named: &[Option<HoldersNamed>]) -> Vec<u16> {
        let mut sets = vec![0; named.len()];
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

    pub(crate) fn second_ring(
        &self,
        read: &[Option<RingRead>],
        counted: &[CountedRings],
        canary: &[Vec<u16>],
    ) -> Option<u16> {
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
        let numbered = |places: &[u16]| -> Vec<(u16, u16)> {
            let found = |place: &u16| ring.binary_search_by_key(place, |&(at, _)| at).ok();
            places.iter().filter_map(found).map(|at| ring[at]).collect()
        };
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
        let own = (0..count).filter_map(|at| words(at, false).second);
        let mut later = own.map(|(place, _)| place).min();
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

#[derive(Clone, Copy, Default)]
struct TwoWords {
    first: Option<(u16, u16)>,
    second: Option<(u16, u16)>,
}

impl TwoWords {
    fn of(mut reached: Vec<(u16, u16)>) -> Self {
        reached.sort_unstable();
        Self::in_order(&reached)
    }

    fn in_order(reached: &[(u16, u16)]) -> Self {
        let first = reached.first().copied();
        let other = |(_, word): (u16, u16)| reached.iter().copied().find(|&(_, own)| own != word);
        Self {
            first,
            second: first.and_then(other),
        }
    }

    /// `None` where the two lists read by one word, or either holds no profile.
    fn later_beside(&self, other: &Self) -> Option<u16> {
        let ((own, word), (theirs, their_word)) = (self.first?, other.first?);
        if word != their_word {
            return Some(own.max(theirs));
        }
        let mine = self.second.map(|(place, _)| place.max(theirs));
        let yours = other.second.map(|(place, _)| place.max(own));
        mine.into_iter().chain(yours).min()
    }
}

struct Takers<'a> {
    bindings: &'a [Binding],
    unasking: Vec<usize>,
    kept: Vec<[Cell<Option<usize>>; PHASES.len()]>,
}

impl<'a> Takers<'a> {
    fn over(bindings: &'a [Binding], asked: &[RequestMatch]) -> Self {
        let asks = |at: &usize| asked.get(*at).is_some_and(|asks| !asks.asks_nothing());
        Self {
            bindings,
            unasking: (0..bindings.len()).filter(|at| !asks(at)).collect(),
            kept: vec![Default::default(); bindings.len()],
        }
    }

    /// The first binding that asks nothing, covers `phase` and names every model of the binding at
    /// `at`; `usize::MAX` where no binding does.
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

pub(crate) struct HoldersNamed {
    by: NamedBy,
    keyed: bool,
}

impl HoldersNamed {
    pub(crate) fn of(profile: &Profile, within: u32, keyed: bool) -> Self {
        let mut by = profile.named_by(RowTests::of(&profile.filters));
        by.accounting = within;
        Self { by, keyed }
    }

    /// A host hands a request the first taker's row test, which answers nothing under the key's
    /// mark; with one of the three apart, the second profile's request gets the first's holders.
    pub(super) fn alike(&self, other: &Self) -> bool {
        self.by.names_as(&other.by)
            && self.by.held.same_test(other.by.held)
            && self.keyed == other.keyed
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RingRead {
    Heads(u32, Box<[u32]>),
    Key,
    Apart,
}

impl RingRead {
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

    pub(crate) fn alike(&self, other: &Self) -> bool {
        *self != Self::Apart && self == other
    }
}

pub(crate) enum CountedRings {
    Named(Vec<u16>),
    Every,
}

pub(crate) struct OfOneModel<'a> {
    bindings: &'a [Binding],
    takers: Takers<'a>,
}

impl<'a> OfOneModel<'a> {
    pub(crate) fn of(bindings: &'a [Binding], asked: &[RequestMatch]) -> Self {
        Self {
            bindings,
            takers: Takers::over(bindings, asked),
        }
    }

    pub(crate) fn share(&self, first: usize, second: usize) -> bool {
        self.bindings[first].shares_a_model(&self.bindings[second])
            && self.takes(first, first, second)
            && self.takes(second, first, second)
    }

    fn takes(&self, at: usize, first: usize, second: usize) -> bool {
        PHASES.into_iter().any(|phase| {
            self.bindings[at].covers(phase)
                && self.takers.taker(first, phase) >= at
                && self.takers.taker(second, phase) >= at
        })
    }
}
