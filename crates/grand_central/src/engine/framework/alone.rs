//! Which places of a document one pick of a picker decides.

use std::fmt;

use super::{profile_index, Binding, Engine, Marks, PairSide, Plan, Profile};
#[cfg(feature = "in-process")]
use super::{NumberHolds, RequestMatch};
#[cfg(feature = "in-process")]
use crate::engine::view::{Header, Identity, Session, WorkerId};
use crate::{
    document::spec::{Assignment, Needs},
    engine::view::Phase,
    stages::filters::RowTests,
};

/// A profile whose whole decision is one pick of its picker ([`Engine::place_for`]), by its place
/// in the document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AloneProfile(pub(crate) u16);

#[cfg(feature = "in-process")]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ModelTakers {
    takers: Box<[ModelTaker]>,
    /// The place a lent word states where none of them takes a request:
    /// the one past the document's last binding.
    past: usize,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModelTaker {
    /// The closed range of the prompt sizes the binding takes: every size where it asks none.
    sizes: (u32, u32),
    /// The closed range of the priority bands the binding takes: every band where it asks none.
    bands: (i32, i32),
    at: u32,
    profile: Option<AloneProfile>,
}

#[cfg(feature = "in-process")]
impl ModelTakers {
    #[inline(always)]
    pub(crate) fn found(
        &self,
        facts: &super::super::view::RequestFacts<'_>,
    ) -> (Option<AloneProfile>, Option<usize>) {
        let (size, band) = (facts.prompt_size(), facts.priority);
        for taker in &*self.takers {
            let ((least, most), (lowest, highest)) = (taker.sizes, taker.bands);
            if least <= size && size <= most && lowest <= band && band <= highest {
                return (taker.profile, Some(taker.at as usize));
            }
        }
        (None, Some(self.past))
    }

    #[cfg(test)]
    pub(crate) fn places(&self) -> Vec<u32> {
        self.takers.iter().map(|taker| taker.at).collect()
    }
}

/// `(binding_index, short_path_word)`.
#[cfg(feature = "in-process")]
pub(crate) type MatchedTaker = (u32, Option<(AloneProfile, AloneAsks)>);

#[cfg(feature = "in-process")]
#[derive(Debug)]
pub(crate) struct SingleTakers {
    takers: Box<[(RequestMatch, MatchedTaker)]>,
    past: usize,
    reads_headers: bool,
}

#[cfg(feature = "in-process")]
impl SingleTakers {
    #[inline]
    pub(crate) const fn reads_headers(&self) -> bool {
        self.reads_headers
    }

    #[inline]
    pub(crate) fn find<'r>(
        &self,
        prompt_size: impl Fn() -> u32,
        band: impl Fn() -> i32,
        tenant: impl Fn() -> Identity<'r>,
        headers: &[Header<'_>],
    ) -> (Option<MatchedTaker>, usize) {
        let found = self.takers.iter().find_map(|(asks, matched)| {
            asks.matches_direct(&prompt_size, &band, &tenant, headers)
                .then_some(*matched)
        });
        (found, found.map_or(self.past, |(at, _)| at as usize))
    }
}

/// What a document holds for one place a caller builds a policy for: a model and a phase
/// ([`Engine::place_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Place<'a> {
    Unbound,
    Alone(AloneProfile),
    NotAlone {
        profile: &'a str,
        in_the_way: InTheWay,
    },
}

/// A place a binding of a document names that asks more of a decision than one pick of its
/// profile's picker ([`Engine::not_alone`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct NotAlone<'a> {
    pub model: &'a str,
    pub phase: Phase,
    pub profile: &'a str,
    pub in_the_way: InTheWay,
}

/// What keeps a place from a pick its profile's picker makes alone: a stage of the profile or a
/// filter it lacks, by name, or what the place's binding states beside its profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InTheWay {
    Filter(&'static str),
    NoFilter(&'static str),
    Scorer(&'static str),
    Picker(&'static str),
    Sessions,
    Shadow,
    RequestMatch,
    Canary,
    Labels,
    Admission,
}

impl fmt::Display for InTheWay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Filter(name) => write!(f, "the filter `{name}`"),
            Self::NoFilter(name) => write!(f, "no `{name}` filter"),
            Self::Scorer(name) => write!(f, "the scorer `{name}`"),
            Self::Picker(name) => write!(f, "the picker `{name}`"),
            Self::Sessions => f.write_str("the binding's sessions rule"),
            Self::Shadow => f.write_str("the binding's compare profile"),
            Self::RequestMatch => f.write_str("the binding's match on a fact of the request"),
            Self::Canary => f.write_str("the binding's canary"),
            Self::Labels => f.write_str("the binding's match on labels"),
            Self::Admission => f.write_str("the binding's admission"),
        }
    }
}

#[derive(Clone, Copy)]
enum OnePick {
    Every,
    NoKey(InTheWay),
    NoKeyByPicker(InTheWay),
    NoRingKey(InTheWay),
    Unread(InTheWay),
    UnreadCharged(InTheWay),
    Labelled(InTheWay),
    Charged(InTheWay),
    No(InTheWay),
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AloneAsks {
    SessionKey,
    SessionKeyByPicker,
    RingKey,
    Nothing,
    /// The whole decision reads only the request's seed and instant: it may run on bare facts.
    Bare,
    Charged,
}

#[derive(Clone, Copy)]
struct Named<'a> {
    at: u32,
    binding: &'a Binding,
    phase: Phase,
    index: u16,
    profile: &'a Profile,
}

impl Engine {
    /// What the document holds for the place of `model` and `phase`: no binding, or the profile it
    /// resolves to and whether one pick of its picker alone (`Picker::pick_alone`) decides it.
    #[must_use]
    pub fn place_for(&self, model: &str, phase: Phase) -> Place<'_> {
        let place = match self.named(model, phase) {
            Ok(place) => place,
            Err(none) => return none,
        };
        match self.in_the_way(place) {
            None => Place::Alone(AloneProfile(place.index)),
            Some(in_the_way) => Place::NotAlone {
                profile: &place.profile.name,
                in_the_way,
            },
        }
    }

    fn named(&self, model: &str, phase: Phase) -> Result<Named<'_>, Place<'_>> {
        let found = self.binding_position(model, phase);
        let Some((at, binding)) = found.and_then(|at| Some((at, self.binding_at(at)?))) else {
            return Err(self.place_no_one_binding_names(model, phase));
        };
        let index = profile_index(binding, phase);
        let held = index.and_then(|index| Some((index, self.profiles.get(usize::from(index))?)));
        let Some((index, profile)) = held else {
            return Err(Place::Unbound);
        };
        Ok(Named {
            at,
            binding,
            phase,
            index,
            profile,
        })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn alone_for(&self, model: &str, phase: Phase) -> Option<(AloneProfile, AloneAsks)> {
        let place = self.named(model, phase).ok()?;
        let profile = AloneProfile(place.index);
        match self.one_pick(place) {
            OnePick::Every => Some((profile, AloneAsks::Nothing)),
            OnePick::NoKey(_) => Some((profile, AloneAsks::SessionKey)),
            OnePick::NoKeyByPicker(_) => Some((profile, AloneAsks::SessionKeyByPicker)),
            OnePick::NoRingKey(_) => Some((profile, AloneAsks::RingKey)),
            OnePick::Unread(_) => Some((profile, AloneAsks::Bare)),
            OnePick::Charged(_) if self.trues_at(place.at) => None,
            OnePick::Charged(_) => Some((profile, AloneAsks::Charged)),
            OnePick::Labelled(_) | OnePick::UnreadCharged(_) | OnePick::No(_) => None,
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn labelled_for(
        &self,
        model: &str,
        phase: Phase,
    ) -> Option<(AloneProfile, u8, super::OwnPicker, bool)> {
        let place = self.named(model, phase).ok()?;
        let OnePick::Labelled(way) = self.one_pick(place) else {
            return None;
        };
        let by = self.own_picker(place.index)?;
        let at = self.mask_place(self.labels_at(place.at));
        let charged = matches!(way, InTheWay::Admission);
        if charged && self.trues_at(place.at) {
            return None;
        }
        Some((
            AloneProfile(place.index),
            u8::try_from(at).ok()?,
            by,
            charged,
        ))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn drawn_charged_for(&self, model: &str, phase: Phase) -> Option<AloneProfile> {
        let place = self.named(model, phase).ok()?;
        let OnePick::UnreadCharged(_) = self.one_pick(place) else {
            return None;
        };
        let draws = super::DRAWS_TWO.contains(&place.profile.picker.name());
        (draws && !self.trues_at(place.at)).then_some(AloneProfile(place.index))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn follows_settled(&self) -> bool {
        let uncapped = |binding: &Binding| {
            let rule = binding.sessions.as_ref();
            rule.is_some_and(|rule| rule.inflight_cap == 0)
        };
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .any(|place| {
                matches!(self.one_pick(place), OnePick::NoKey(_)) && uncapped(place.binding)
            })
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn follow_settled(
        &self,
        at: u32,
        key: Session,
        now_micros: impl FnOnce() -> u64,
        eligible: impl Fn(WorkerId) -> Option<u32>,
    ) -> Option<(u32, WorkerId, u64)> {
        let rule = self.binding_at(at)?.sessions.as_ref()?;
        if rule.inflight_cap != 0 {
            return None;
        }
        let pins = self.sessions.pins_settled(key);
        let (pin, place) = pins
            .iter()
            .filter(|pin| **pin != WorkerId(0))
            .find_map(|pin| Some((*pin, eligible(*pin)?)))?;
        let now_micros = now_micros();
        if !self.sessions.renew_followed(key, now_micros, rule, pins) {
            return None;
        }
        self.sessions.sweep_owed(now_micros);
        Some((place, pin, now_micros))
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn random_assignment(&self) -> &dyn super::Picker {
        &self.assignment.random
    }

    fn place_no_one_binding_names(&self, model: &str, phase: Phase) -> Place<'_> {
        let Some(entry) = self.asking_first(model, phase) else {
            return Place::Unbound;
        };
        let index = profile_index(&entry.binding, phase);
        match index.and_then(|index| self.profiles.get(usize::from(index))) {
            Some(profile) => Place::NotAlone {
                profile: &profile.name,
                in_the_way: InTheWay::RequestMatch,
            },
            None => Place::Unbound,
        }
    }

    /// The first place, by the document's binding order, that one pick of its profile's picker
    /// alone does not decide ([`Self::place_for`]); `None` where every place is so decided.
    #[must_use]
    pub fn not_alone(&self) -> Option<NotAlone<'_>> {
        self.places().find_map(|place| {
            let in_the_way = self.in_the_way(place)?;
            Some(NotAlone {
                model: &place.binding.model,
                phase: place.phase,
                profile: &place.profile.name,
                in_the_way,
            })
        })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn singles_alone(&self) -> bool {
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .all(|place| matches!(self.one_pick(place), OnePick::Every | OnePick::Charged(_)))
    }

    /// A charged place (`OnePick::Charged`) answers no: a pick under a request's binding charges
    /// nothing, so its request is asked a decision first.
    #[cfg(feature = "in-process")]
    pub(crate) fn singles_alone_by_request(&self) -> bool {
        let mut by_match = false;
        let mut singles = self.places().filter(|place| place.phase == Phase::Single);
        let picked = singles.all(|place| match self.one_pick(place) {
            OnePick::Every => true,
            OnePick::No(InTheWay::RequestMatch) => {
                by_match = true;
                true
            }
            OnePick::NoKey(_)
            | OnePick::NoKeyByPicker(_)
            | OnePick::NoRingKey(_)
            | OnePick::Unread(_)
            | OnePick::UnreadCharged(_)
            | OnePick::Labelled(_)
            | OnePick::Charged(_)
            | OnePick::No(_) => false,
        });
        picked && by_match
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn singles_alone_or_made(&self) -> bool {
        if self.matches_requests() {
            return false;
        }
        let mut alone = false;
        let mut singles = self.places().filter(|place| place.phase == Phase::Single);
        let fits = singles.all(|place| match self.one_pick(place) {
            OnePick::Every => {
                alone = true;
                true
            }
            OnePick::Labelled(_)
            | OnePick::UnreadCharged(_)
            | OnePick::Charged(_)
            | OnePick::No(_) => true,
            OnePick::NoKey(_)
            | OnePick::NoKeyByPicker(_)
            | OnePick::NoRingKey(_)
            | OnePick::Unread(_) => false,
        });
        fits && alone
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn picks_labelled(&self) -> bool {
        let labelled = |place: Named<'_>| match self.one_pick(place) {
            OnePick::Labelled(InTheWay::Admission) => !self.trues_at(place.at),
            OnePick::Labelled(_) => true,
            _ => false,
        };
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .any(labelled)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn charges_labelled(&self) -> bool {
        let charged = |place: Named<'_>| {
            matches!(self.one_pick(place), OnePick::Labelled(InTheWay::Admission))
        };
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .any(|place| charged(place) && !self.trues_at(place.at))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn picks_charged(&self) -> bool {
        let charged = |place: Named<'_>| matches!(self.one_pick(place), OnePick::Charged(_));
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .any(|place| charged(place) && !self.trues_at(place.at))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn singles_drawn(&self) -> bool {
        let drawn = |place: Named<'_>| {
            let unread = matches!(
                self.one_pick(place),
                OnePick::Unread(_) | OnePick::UnreadCharged(_)
            );
            unread && super::DRAWS_TWO.contains(&place.profile.picker.name())
        };
        let singles = || self.places().filter(|place| place.phase == Phase::Single);
        // Of no single place `all` says yes, and so does this word.
        let trued = singles().next().is_some() && singles().all(|place| self.trues_at(place.at));
        !trued && singles().all(drawn)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn draws_charged(&self) -> bool {
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .any(|place| {
                matches!(self.one_pick(place), OnePick::UnreadCharged(_))
                    && super::DRAWS_TWO.contains(&place.profile.picker.name())
                    && !self.trues_at(place.at)
            })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn singles_drawn_by_request(&self) -> bool {
        let drawn = |place: Named<'_>| {
            let unread = match self.one_pick(place) {
                OnePick::Unread(_) => true,
                OnePick::No(stage) => {
                    self.unread_behind(place, stage) && self.asks_the_profile_and_its_match(place)
                }
                // A charge beside a match is a whole decision's: the
                // document that draws by the request charges none.
                OnePick::Every
                | OnePick::NoKey(_)
                | OnePick::NoKeyByPicker(_)
                | OnePick::NoRingKey(_)
                | OnePick::UnreadCharged(_)
                | OnePick::Labelled(_)
                | OnePick::Charged(_) => false,
            };
            unread && super::DRAWS_TWO.contains(&place.profile.picker.name())
        };
        let mut singles = self.places().filter(|place| place.phase == Phase::Single);
        self.matches_requests() && singles.all(drawn)
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn drawn_profile_of(
        &self,
        facts: &super::super::view::RequestFacts<'_>,
    ) -> (Option<AloneProfile>, Option<usize>) {
        let (entry, lent) = self.lend_of(facts, facts.phase);
        (self.drawn_under(entry, facts.phase), lent)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn drawn_under(&self, entry: Option<&super::Entry>, phase: Phase) -> Option<AloneProfile> {
        let index = entry.and_then(|entry| profile_index(&entry.binding, phase));
        let held = |index: &u16| self.profiles.get(usize::from(*index)).is_some();
        index.filter(held).map(AloneProfile)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn takers_of(&self, model: &str, phase: Phase) -> Option<ModelTakers> {
        let kept = |at, entry: &super::Entry, sizes, bands| ModelTaker {
            sizes,
            bands,
            at,
            profile: self.drawn_under(Some(entry), phase),
        };
        let (takers, past) = self.takers_at(model, phase, kept)?;
        Some(ModelTakers {
            takers: takers.into(),
            past,
        })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn single_takers_of(
        &self,
        model: &str,
        keyed: impl Fn(u32) -> bool,
    ) -> Option<SingleTakers> {
        let (takers, past) = self.request_takers_at(model, Phase::Single, |at, entry, asks| {
            let word = self.alone_for_matched(at, entry, keyed(at));
            (asks.clone(), (at, word))
        })?;
        let reads_headers = takers.iter().any(|(asks, _)| asks.header.is_some());
        Some(SingleTakers {
            takers: takers.into(),
            past,
            reads_headers,
        })
    }

    /// Keyed bindings keep the whole pass (`SessionKeyByPicker`) so placements still set
    /// `routing_key` and any lease's session.
    #[cfg(feature = "in-process")]
    fn alone_for_matched(
        &self,
        at: u32,
        entry: &super::Entry,
        keyed: bool,
    ) -> Option<(AloneProfile, AloneAsks)> {
        let index = profile_index(&entry.binding, Phase::Single)?;
        let profile = self.profiles.get(usize::from(index))?;
        let place = Named {
            at,
            binding: &entry.binding,
            phase: Phase::Single,
            index,
            profile,
        };
        let asks = match self.one_pick(place) {
            OnePick::Every | OnePick::No(InTheWay::RequestMatch) if keyed => {
                AloneAsks::SessionKeyByPicker
            }
            OnePick::Every | OnePick::No(InTheWay::RequestMatch) => AloneAsks::Nothing,
            OnePick::NoKey(_) => AloneAsks::SessionKey,
            OnePick::NoKeyByPicker(_) => AloneAsks::SessionKeyByPicker,
            OnePick::NoRingKey(_) => AloneAsks::RingKey,
            _ => return None,
        };
        Some((AloneProfile(index), asks))
    }

    /// Callers rely on `spec.names_target()` and on all bindings sharing the spec-wide
    /// `view.routing_key` target header.
    #[cfg(feature = "in-process")]
    pub(crate) fn every_single_target(&self) -> Option<u32> {
        let mut first = None;
        for (at, entry) in (0_u32..).zip(&self.bindings) {
            if !entry.covers(Phase::Single) {
                continue;
            }
            if !matches!(
                self.names_worker_alone_at(at, Phase::Single),
                NumberHolds::Every
            ) {
                return None;
            }
            first.get_or_insert(at);
            if entry.binding.model == "*" && !self.asks_at(at) {
                return first;
            }
        }
        None
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn singles_alone_unkeyed(&self) -> bool {
        let unkeyed = |place: Named<'_>| {
            matches!(
                self.one_pick(place),
                OnePick::Every | OnePick::NoKey(_) | OnePick::NoKeyByPicker(_)
            )
        };
        let mut singles = self.places().filter(|place| place.phase == Phase::Single);
        singles.all(unkeyed)
    }

    /// `None` for a handle whose position is past this document's profiles: one that another
    /// document answered.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn alone_picker(&self, profile: AloneProfile) -> Option<&dyn super::Picker> {
        Some(self.profiles.get(usize::from(profile.0))?.picker.as_ref())
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn draws_turn(&self, profile: AloneProfile) -> bool {
        self.marks
            .get(usize::from(profile.0))
            .is_some_and(|marks| marks.turns())
    }

    fn places(&self) -> impl Iterator<Item = Named<'_>> {
        const PHASES: [Phase; 4] = [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode];
        let bindings = (0_u32..).zip(&self.bindings);
        bindings.flat_map(move |(at, entry)| {
            let binding = &entry.binding;
            PHASES.into_iter().filter_map(move |phase| {
                if !binding.covers(phase) {
                    return None;
                }
                let index = profile_index(binding, phase)?;
                let profile = self.profiles.get(usize::from(index))?;
                Some(Named {
                    at,
                    binding,
                    phase,
                    index,
                    profile,
                })
            })
        })
    }

    /// Whether every request of the document is a single request that a host which feeds `fed` has
    /// decided whole in its own process.
    #[must_use]
    pub fn single_and_fed(&self, fed: Needs) -> bool {
        let single = |entry: &super::Entry| {
            entry.binding.plan == Plan::Single && entry.binding.sessions.is_none()
        };
        let decided = |place: Named<'_>| {
            if self.in_the_way(place).is_none() {
                return true;
            }
            let own = self.profile_needs.get(usize::from(place.index));
            let shadow = if self.shadowed(place) {
                self.shadow_needs(place.binding, place.phase)
            } else {
                Needs::default()
            };
            let asked = self.asked_needs_at(place.at, place.phase);
            let canary = self.canary_at(place.at);
            let needs = |own: &Needs| self.with_canary_needs(canary, own.or(shadow).or(asked));
            own.is_some_and(|own| needs(own).within(fed))
        };
        self.bindings.iter().all(single) && self.places().all(decided)
    }

    fn in_the_way(&self, place: Named<'_>) -> Option<InTheWay> {
        match self.one_pick(place) {
            OnePick::Every => None,
            OnePick::NoKey(in_the_way)
            | OnePick::NoKeyByPicker(in_the_way)
            | OnePick::NoRingKey(in_the_way)
            | OnePick::Unread(in_the_way)
            | OnePick::UnreadCharged(in_the_way)
            | OnePick::Labelled(in_the_way)
            | OnePick::Charged(in_the_way)
            | OnePick::No(in_the_way) => Some(in_the_way),
        }
    }

    fn one_pick(&self, place: Named<'_>) -> OnePick {
        if let Some(stage) = self.stage_in_the_way(place.index, place.profile, place.phase) {
            let marks = self.marks.get(usize::from(place.index));
            let by_assignment = matches!(stage, InTheWay::Picker(_))
                && marks.is_some_and(|marks| marks.0 == Marks::BY_ASSIGNMENT);
            if by_assignment && self.assigned_at_random(place) {
                return OnePick::NoKey(stage);
            }
            // A zero-temperature picker also takes the best score, but cannot draw alone.
            let by_ring = marks.is_some_and(|marks| marks.owns() && marks.key_place())
                && matches!(stage, InTheWay::Scorer("consistent-hash"))
                && self.own_picker(place.index) == Some(super::OwnPicker::Draws);
            if by_ring && self.keyed_by_its_ring_alone(place) {
                return OnePick::NoRingKey(stage);
            }
            let unread = self.unread_behind(place, stage);
            return if unread && self.asks_the_profile_alone(place) {
                OnePick::Unread(stage)
            } else if unread && self.asks_the_profile_and_its_charge(place) {
                OnePick::UnreadCharged(stage)
            } else {
                OnePick::No(stage)
            };
        }
        let binding = place.binding;
        if let (Plan::Single, Some(rule)) = (binding.plan, &binding.sessions) {
            // Named ahead of a shadow, a canary and labels; the `match` goes unasked because
            // `alone_for` reads model-only places and `alone_for_matched` runs only after
            // `SingleTakers::find` matched.
            let more = self.asks_more_of_a_keyless_request(place);
            return if !more && !rule.places_a_request_with_no_key() {
                OnePick::NoKeyByPicker(InTheWay::Sessions)
            } else {
                OnePick::No(InTheWay::Sessions)
            };
        }
        if self.shadowed(place) {
            return OnePick::No(InTheWay::Shadow);
        }
        if self.canary_at(place.at).is_some() {
            return OnePick::No(InTheWay::Canary);
        }
        if self.admitted_at(place.at) {
            let charged = binding.plan == Plan::Single
                && self.limits_alone_at(place.at)
                && !self.asks_at(place.at);
            let labelled = self.labels_at(place.at) != 0;
            return if charged && !labelled {
                OnePick::Charged(InTheWay::Admission)
            } else if charged && self.own_picker(place.index).is_some() {
                OnePick::Labelled(InTheWay::Admission)
            } else {
                OnePick::No(InTheWay::Admission)
            };
        }
        if self.labels_at(place.at) != 0 {
            let alone = binding.plan == Plan::Single && !self.asks_at(place.at);
            return if alone && self.own_picker(place.index).is_some() {
                OnePick::Labelled(InTheWay::Labels)
            } else {
                OnePick::No(InTheWay::Labels)
            };
        }
        if self.asks_at(place.at) {
            OnePick::No(InTheWay::RequestMatch)
        } else {
            OnePick::Every
        }
    }

    fn asks_the_profile_alone(&self, place: Named<'_>) -> bool {
        self.asks_the_profile_and_its_match(place) && !self.asks_at(place.at)
    }

    fn asks_the_profile_and_its_match(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        #[cfg(feature = "in-process")]
        let admitted = self.admitted_at(place.at) && !self.drawn_by_reports_at(place.at);
        #[cfg(not(feature = "in-process"))]
        let admitted = false;
        binding.plan == Plan::Single
            && binding.sessions.is_none()
            && !self.asks_more_beside_an_admission(place)
            && !admitted
    }

    /// The draw itself asks whether a report puts a worker over a limit. An engine that ends no
    /// send under its load limits draws at each of its places.
    #[cfg(feature = "in-process")]
    fn drawn_by_reports_at(&self, at: u32) -> bool {
        let admitted = self.admitted.as_ref();
        !self.ends_sends() && admitted.is_some_and(|admitted| admitted.reads_reports_alone_at(at))
    }

    fn asks_the_profile_and_its_charge(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        binding.plan == Plan::Single
            && binding.sessions.is_none()
            && !self.asks_more_beside_an_admission(place)
            && !self.asks_at(place.at)
            && self.admitted_at(place.at)
            && self.limits_alone_at(place.at)
    }

    fn unread_behind(&self, place: Named<'_>, stage: InTheWay) -> bool {
        let by_stage = matches!(stage, InTheWay::Scorer(_) | InTheWay::Picker(_));
        let table = self.reads_no_request.get(usize::from(place.index));
        by_stage && table.is_some_and(|&unread| unread)
    }

    /// A rule that issues a session id places no keyless request: the request issued one states the
    /// id as its key.
    fn assigned_at_random(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        let random = binding.sessions.as_ref().is_some_and(|rule| {
            rule.assignment == Assignment::Random && !rule.places_a_request_with_no_key()
        });
        binding.plan == Plan::Single && random && !self.asks_more_of_a_keyless_request(place)
    }

    /// A lone plain ring ranks no row without a session or client key, regardless of
    /// `session_key_keeps_overloaded_owner`.
    fn keyed_by_its_ring_alone(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        let scoped = self
            .marks
            .get(usize::from(place.index))
            .is_none_or(|marks| marks.scoped());
        binding.plan == Plan::Single
            && binding.sessions.is_none()
            && !scoped
            && !self.asks_more_of_a_keyless_request(place)
    }

    /// The one list every keyless test reads, so a new thing a binding can ask is added here once.
    fn asks_more_of_a_keyless_request(&self, place: Named<'_>) -> bool {
        self.asks_more_beside_an_admission(place) || self.admitted_at(place.at)
    }

    fn asks_more_beside_an_admission(&self, place: Named<'_>) -> bool {
        self.shadowed(place) || self.canary_at(place.at).is_some() || self.labels_at(place.at) != 0
    }

    #[cfg(feature = "in-process")]
    fn admitted_at(&self, at: u32) -> bool {
        let admitted = self.admitted.as_ref();
        admitted.is_some_and(|admitted| admitted.named_at(at))
    }

    #[cfg(not(feature = "in-process"))]
    #[expect(
        clippy::unused_self,
        reason = "the form of the build that turns one on"
    )]
    const fn admitted_at(&self, _: u32) -> bool {
        false
    }

    #[cfg(feature = "in-process")]
    fn limits_alone_at(&self, at: u32) -> bool {
        let admitted = self.admitted.as_ref();
        admitted.is_some_and(|admitted| {
            admitted.of_binding(at).is_none() && !admitted.limits_of(at).is_empty()
        })
    }

    #[cfg(not(feature = "in-process"))]
    #[expect(
        clippy::unused_self,
        reason = "the form of the build that turns one on"
    )]
    const fn limits_alone_at(&self, _: u32) -> bool {
        false
    }

    /// A charge of tokens is kept until the lease's end and a pick or draw ahead of a making takes
    /// no lease, so the placing call does not charge and then pick or draw at that place.
    #[cfg(feature = "in-process")]
    fn trues_at(&self, at: u32) -> bool {
        let admitted = self.admitted.as_ref();
        admitted.is_some_and(|admitted| admitted.trues_at(at))
    }

    fn shadowed(&self, place: Named<'_>) -> bool {
        match (place.binding.plan, place.phase) {
            (Plan::Single, _) => self.shadow_at(place.at).is_some(),
            (_, Phase::Prefill) => self.shadows_side(place.at, PairSide::Prefill),
            (_, Phase::Decode) => self.shadows_side(place.at, PairSide::Decode),
            (_, Phase::Single | Phase::Encode) => false,
        }
    }

    fn stage_in_the_way(&self, index: u16, profile: &Profile, phase: Phase) -> Option<InTheWay> {
        let held = RowTests::held_by_a_pass(phase);
        let mut tests = RowTests::none();
        for filter in &profile.filters {
            match RowTests::of(std::slice::from_ref(filter)) {
                Some(test) if test.health_or(held) => tests = tests.with(test),
                _ => return Some(InTheWay::Filter(filter.name())),
            }
        }
        if let Some(name) = tests.health_test_left_out() {
            return Some(InTheWay::NoFilter(name));
        }
        // A scorer's word that it orders no row, and scorers left unasked, count only at a single
        // request's place; elsewhere any scorer is in the way.
        let word_taken = phase == Phase::Single;
        let unasked = word_taken && self.scorers_unasked(index);
        let ordering = profile
            .scorers
            .iter()
            .find(|stage| !unasked && (!word_taken || stage.scorer.orders_at(phase)));
        if let Some(stage) = ordering {
            return Some(InTheWay::Scorer(stage.scorer.name()));
        }
        let asks_more = self
            .marks
            .get(usize::from(index))
            .is_none_or(|marks| marks.0 & !(Marks::DRAWS_FIRST | Marks::TURNS) != 0);
        if asks_more || !profile.picker.picks_alone() {
            return Some(InTheWay::Picker(profile.picker.name()));
        }
        None
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/alone/tests.rs"]
mod tests;
