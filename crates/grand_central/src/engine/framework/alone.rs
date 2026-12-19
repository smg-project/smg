//! Which places of a document one pick of a picker decides.
//!
//! A caller that holds every rule of a placement itself (a gateway's own
//! placement pass) builds one policy for each place it places for: a model
//! and a phase. [`Engine::place_for`] says what the document holds for such a
//! place, found once where that policy is built and never at a request.
//!
//! The engine of a gateway's own process asks the same test for its short
//! path, and one thing more of it (`Engine::alone_for`, under the
//! `in-process` feature): a place whose profile leaves the placement to a
//! sessions rule of assignment `random` is decided by one pick too, for a
//! request that states no key of the rule, and so is a place whose one
//! scorer is the hash ring keyed by a key's own text, for a request that
//! states no key the ring places by. A place that one pick decides under
//! no rule is decided so under a sessions rule too, for a request that
//! states no key of the rule: the rule places no such request. That
//! answer is the engine's own: a caller that asks [`Engine::place_for`] is
//! answered as before.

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

/// A profile whose whole decision is one pick of its picker
/// ([`Engine::place_for`]), by its place in the document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AloneProfile(pub(crate) u16);

/// The bindings that a model's single requests can take under a document
/// that states a request field, as a host's list of that model's workers
/// keeps them ([`Engine::takers_of`]), in the document's order. A plain
/// request of that model is found its profile among them by its prompt's
/// size and its priority band ([`Self::found`]): no binding of another
/// model is read, no name is compared, and the engine is asked nothing.
#[cfg(feature = "in-process")]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ModelTakers {
    /// The bindings, in the document's order.
    takers: Box<[ModelTaker]>,
    /// The place a lent word states where none of them takes a request:
    /// the one past the document's last binding.
    past: usize,
}

/// One binding of [`ModelTakers`].
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModelTaker {
    /// The closed range of the prompt sizes the binding takes: every size
    /// where it asks none.
    sizes: (u32, u32),
    /// The closed range of the priority bands the binding takes: every
    /// band where it asks none.
    bands: (i32, i32),
    /// The binding's place in the document's order.
    at: u32,
    /// The profile an ask ahead of a making runs under the binding, where
    /// it names one for the phase.
    profile: Option<AloneProfile>,
}

#[cfg(feature = "in-process")]
impl ModelTakers {
    /// What [`Engine::drawn_profile_of`] answers for `facts`, a request of
    /// the model these bindings were found for: the profile of the first
    /// of them that takes the request's size and band, and the place to
    /// lend the decision behind the ask. No binding of another model
    /// takes the request, so the first of these that holds is the first
    /// of the document's that does: the lookup's own answer. Where none
    /// holds, the place past the last binding is lent, as the lookup's
    /// miss lends it.
    ///
    /// Read inside its caller: a walk of a few ranges that calls nothing.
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

    /// The places of the bindings, in the document's order.
    #[cfg(test)]
    pub(crate) fn places(&self) -> Vec<u32> {
        self.takers.iter().map(|taker| taker.at).collect()
    }
}

/// `(binding_index, short_path_word)`.
#[cfg(feature = "in-process")]
pub(crate) type MatchedTaker = (u32, Option<(AloneProfile, AloneAsks)>);

/// Single-phase bindings for one model evaluated directly against request facts and a header snapshot.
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

/// What a document holds for one place a caller builds a policy for: a
/// model and a phase ([`Engine::place_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Place<'a> {
    /// No binding takes a request of the model at the phase: none names the model, or the plan
    /// of each that names it has no side for the phase.
    Unbound,
    /// The place's profile is decided by one pick of its picker over the
    /// workers the caller hands: the caller asks that pick and nothing else.
    Alone(AloneProfile),
    /// The place asks more of a decision than that pick gives.
    NotAlone {
        /// The profile's name.
        profile: &'a str,
        /// What asks more: the first such stage of the profile, else the
        /// binding's sessions rule, its shadow or its canary.
        in_the_way: InTheWay,
    },
}

/// A place a binding of a document names that asks more of a decision than
/// one pick of its profile's picker ([`Engine::not_alone`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct NotAlone<'a> {
    /// The model pattern of the binding that names the place.
    pub model: &'a str,
    /// The place's phase.
    pub phase: Phase,
    /// The profile the binding resolves the phase to.
    pub profile: &'a str,
    /// What asks more: the first such stage of the profile, else the
    /// binding's sessions rule, its shadow or its canary.
    pub in_the_way: InTheWay,
}

/// What stands between a place and a pick its profile's picker makes alone:
/// a stage of the profile, by the stage's name, or what the binding that
/// names the place states beside its profile: a sessions rule, a shadow, a
/// canary, labels or a fact of the request in its `match`. The list grows
/// with what a binding can state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InTheWay {
    /// A filter that is neither a test of a worker's health nor a test the
    /// caller's own pass holds for the place.
    Filter(&'static str),
    /// A worker-health test missing from the profile's filters, by that filter's name: the pick
    /// tests a worker's health whole, so it would add the test.
    NoFilter(&'static str),
    /// A scorer: the profile's first, but at a single request's place the first that orders its
    /// rows ([`Scorer::orders_at`](super::Scorer::orders_at)), and none if they go unasked there.
    Scorer(&'static str),
    /// The picker: it does not place over a pool by itself, or its pick
    /// reads a fact of the request.
    Picker(&'static str),
    /// The binding's sessions rule: it pins a keyed request ahead of the
    /// profile, which one pick would step past.
    Sessions,
    /// The binding's shadow: its profile runs beside a whole decision, over
    /// that decision's records, and one pick would make none.
    Shadow,
    /// The binding's `match` states a fact of the request beside the model (`prompt_tokens`,
    /// `tenant`): which binding takes a request is read off the request, and one pick reads none.
    RequestMatch,
    /// The binding's canary: a second profile decides a share of its requests, drawn by a fact
    /// of the request, and one pick reads no fact of one.
    Canary,
    /// The binding lists `labels`: its requests are placed among the workers that carry them,
    /// and one pick is made over every worker its caller hands.
    Labels,
    /// The binding's admission, where on: ahead of the decision it judges a request of a band it
    /// holds against its load limits, and charges a request in its limits; one pick does neither.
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
            Self::Shadow => f.write_str("the binding's shadow"),
            Self::RequestMatch => f.write_str("the binding's match on a fact of the request"),
            Self::Canary => f.write_str("the binding's canary"),
            Self::Labels => f.write_str("the binding's match on labels"),
            Self::Admission => f.write_str("the binding's admission"),
        }
    }
}

/// How far one pick decides a place ([`Engine::one_pick`]): which requests it decides. Each
/// variant but `Every` carries what stands in the way of every other request, and of a caller
/// that asks for picks of a picker alone.
#[derive(Clone, Copy)]
enum OnePick {
    /// Every request: nothing stands in the way.
    Every,
    /// A request that states no key of the binding's sessions rule: the rule's assignment
    /// `random` draws it among the rows the filters keep. The picker leaves placement to the rule.
    NoKey(InTheWay),
    /// A request that states no key of the binding's sessions rule, which places no such request:
    /// the profile's own picker picks it, and nothing but the rule stands in the way.
    NoKeyByPicker(InTheWay),
    /// A request with no key a hash ring places by (no session key, no client value): the one
    /// scorer, a ring keyed by a key's text, ranks no row, and the picker draws among kept rows.
    NoRingKey(InTheWay),
    /// No request: no stage reads a request beyond its seed and the decision's instant and the
    /// binding asks nothing beside the profile, so no request is made for its whole decision.
    Unread(InTheWay),
    /// As [`Self::Unread`], but the binding also names an admission of a rate limit and no load
    /// limit: the call that places a request charges it ahead of the decision.
    UnreadCharged(InTheWay),
    /// Every request, among the labelled workers, under an [`super::OwnPicker`]: nothing but the
    /// labels, or they and an admission of a rate limit and no load limit, stands in the way.
    Labelled(InTheWay),
    /// Every request, charged ahead of its pick by the binding's admission, which states a rate
    /// limit and no load limit and is all that stands in the way.
    Charged(InTheWay),
    /// No request: what stands in the way.
    No(InTheWay),
}

/// What the short path asks a request's maker ahead of the one pick that
/// decides a place ([`Engine::alone_for`]). The two answers that ask of a
/// key stand first: the short path tells their arm from the rest by one
/// compare.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AloneAsks {
    /// Whether the request states a key of the place's sessions rule: the
    /// pick is a request's that states none, by the rule's assignment.
    SessionKey,
    /// Whether the request states a key of the place's sessions rule, which places no keyless
    /// request: the pick is a keyless request's, and the profile's picker's.
    SessionKeyByPicker,
    /// Whether the request states a key a hash ring places by (a session's, else a client's):
    /// the pick is a request's that states neither.
    RingKey,
    /// Nothing: the pick is every request's, and the profile's picker's.
    Nothing,
    /// Nothing, and no pick decides: the whole decision reads only a request's seed and instant,
    /// so it may run over a plain request's bare facts with no request made.
    Bare,
    /// Nothing, and the binding's admission charges the request ahead of the pick
    /// ([`OnePick::Charged`]): the short path picks nothing; the placing call charges, then picks.
    Charged,
}

/// One place a binding names: the binding with its position in the
/// document, the phase, and the profile the binding resolves the phase to
/// with that profile's position.
#[derive(Clone, Copy)]
struct Named<'a> {
    at: u32,
    binding: &'a Binding,
    phase: Phase,
    index: u16,
    profile: &'a Profile,
}

impl Engine {
    /// What the document holds for the place of `model` and `phase`: the profile the first matching
    /// binding resolves the phase to ([`Self::profile_for`]), and whether one pick of that
    /// profile's picker over a pool ([`Picker::pick_alone`]) is the place's whole decision. It is
    /// where the picker says so, the filters are the two worker-health tests and at most those the
    /// caller's own pass holds (it skips the workers a retry tried and keeps prefills with a free
    /// window slot, decodes with a free room), no scorer is in the way (at a single request's place
    /// alone, its word that it orders no row, [`Scorer::orders_at`], or `Engine::scorers_unasked`
    /// counts), and the binding asks nothing beside the profile. Else it names what is in the way
    /// and the profile (a `match`'s first binding's).
    ///
    /// [`Picker::pick_alone`]: super::Picker::pick_alone
    /// [`Scorer::orders_at`]: super::Scorer::orders_at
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

    /// The place of `model` and `phase` as the document names it: the first matching binding
    /// and the profile it resolves the phase to (the lookup passes over a binding whose plan has
    /// no side for the phase). Else [`Self::place_no_one_binding_names`]'s answer.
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

    /// The profile of the place of `model` and `phase`, and what the short path of an engine in a
    /// gateway's own process asks a request's maker there ([`AloneAsks`], by [`Self::one_pick`]).
    /// Beyond [`Self::place_for`] it may ask whether a request states a key: a keyless one is
    /// drawn by [`Self::random_assignment`] under a sessions rule of assignment `random`
    /// ([`AloneAsks::SessionKey`]) or a ring keyed by a key's text ([`AloneAsks::RingKey`]), and
    /// picked by the profile's picker under a rule that places no keyless request
    /// ([`AloneAsks::SessionKeyByPicker`]); a keyed one stays the rule's or the ring's.
    /// [`AloneAsks::Bare`] answers an [`OnePick::Unread`] place, [`AloneAsks::Charged`] an
    /// [`OnePick::Charged`] one.
    ///
    /// `None` for any other place (see [`Self::labelled_for`], [`Self::drawn_charged_for`]), and
    /// for a charged place whose admission states a limit of tokens ([`Self::trues_at`]).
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

    /// For a place of `model` and `phase` that only its binding's labels, and perhaps its
    /// admission's charge, keep from one pick ([`OnePick::Labelled`]): the profile, the place of
    /// the binding's mask among the document's masks ([`Self::label_masks`]), which is the order
    /// a list keeps its cuts in, the picker's kind, and whether the request is charged ahead of
    /// the pick. `None` for any other place, for a mask past the 256th, and for a charge under a
    /// limit of tokens ([`Self::trues_at`]): the request is made.
    ///
    /// The mask's place is one search ([`Self::mask_place`]), with no list of masks made: a
    /// request of a list's second model asks at each call.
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

    /// The profile of the place of `model` and `phase` where nothing but
    /// the charge of its binding's admission stands between it and its
    /// picker's draw of two rows ([`OnePick::UnreadCharged`], under one of
    /// the crate's two pickers that draw two, [`super::DRAWS_TWO`]). The
    /// call that places a request charges a request it states itself and
    /// draws such a place for it. `None` for any other place.
    #[cfg(feature = "in-process")]
    pub(crate) fn drawn_charged_for(&self, model: &str, phase: Phase) -> Option<AloneProfile> {
        let place = self.named(model, phase).ok()?;
        let OnePick::UnreadCharged(_) = self.one_pick(place) else {
            return None;
        };
        let draws = super::DRAWS_TWO.contains(&place.profile.picker.name());
        (draws && !self.trues_at(place.at)).then_some(AloneProfile(place.index))
    }

    /// Whether a single place the document names lets a request that
    /// states a key follow its key's settled pin with no request made
    /// ([`Self::follow_settled`]): a place where a sessions rule's
    /// assignment decides a request with no key ([`OnePick::NoKey`]),
    /// under a rule that holds no cap of a key's requests. The engine of a
    /// gateway's own process asks it once, where a document is put in
    /// force: under a document that names no such place the call that
    /// places a request asks no follow.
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

    /// The list place, worker and renewal instant of the pin a plain keyed request follows with no
    /// request made, under the binding at `at` of an [`AloneAsks::SessionKey`] place: the first
    /// pin of the settled `key` that `eligible` finds fit, the pin [`Self::decide_keyed`] follows.
    /// A followed pin renews the key, and only then, and the owed sweep runs; `now_micros` is read
    /// once a fit pin is found. The request's send reports its dispatch with that pin and instant
    /// ([`SessionTable::followed_sent`]).
    ///
    /// `None`, with nothing written, under a rule that caps a key's requests, or where the key is
    /// not settled, has no fit pin, is past its end, or another call wrote it between the reads.
    ///
    /// [`SessionTable::followed_sent`]: crate::engine::sticky_sessions::SessionTable::followed_sent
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

    /// The picker of the assignment `random`: a sessions rule of that
    /// assignment places a request by its pick ([`Self::place`]), and the
    /// one pick of a request with no key is its draws, at a place of such
    /// a rule and at a place of a hash ring keyed by a key's own text
    /// ([`Self::alone_for`]).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn random_assignment(&self) -> &dyn super::Picker {
        &self.assignment.random
    }

    /// [`Self::place_for`]'s answer for a place no one binding answers
    /// for: [`Place::Unbound`] where no binding names the model for the
    /// phase, and the place of the first binding that names them where
    /// that binding asks a fact of the request
    /// ([`Self::asking_first`]).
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

    /// The first place a binding of the document names that is not decided
    /// by one pick of its profile's picker ([`Self::place_for`]): each
    /// binding in the document's order, at each phase its plan has a
    /// profile for. `None` where every such place is picked so. A
    /// caller that asks the engine for picks alone refuses a document that
    /// holds such a place, by what this names.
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

    /// Whether one pick of its profile's picker decides every single place the document names
    /// ([`OnePick::Every`], or [`OnePick::Charged`] with the request charged ahead of the pick);
    /// yes where it names none. Under such a document the engine of a gateway's own process asks
    /// a plain single request's place ahead of the request's maker. A single place whose binding
    /// states a request fact in its `match` answers no ([`Self::singles_alone_by_request`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn singles_alone(&self) -> bool {
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .all(|place| matches!(self.one_pick(place), OnePick::Every | OnePick::Charged(_)))
    }

    /// Whether every single place is one pick's for every request ([`OnePick::Every`]) or has
    /// nothing in the way but its binding's request `match` ([`Self::one_pick`] asks it last),
    /// with one place at least of the second kind. Under such a document a plain single request
    /// finds its binding by its facts with no request made, and one pick of that binding's
    /// profile ([`Self::drawn_profile_of`]) is its whole answer.
    ///
    /// Never true with [`Self::singles_alone`]. A charged place ([`OnePick::Charged`]) answers no:
    /// a pick under a request's binding charges nothing, so its request is asked a decision first.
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

    /// Whether some single place is one pick's for every request ([`OnePick::Every`]) and every
    /// other single place's request is made. The engine of a gateway's own process asks it of a
    /// document whose send counts alone take a lease's word, then asks a plain single request's
    /// place ahead of its maker, and the placement owes its send.
    ///
    /// A place the decision's pass answers by its list's word counts against the document: one
    /// that asks a key ([`OnePick::NoKey`], [`OnePick::NoKeyByPicker`], [`OnePick::NoRingKey`])
    /// or runs over bare facts ([`OnePick::Unread`]). Labelled and charged places count as made:
    /// a pick leaves no record, and such a document takes a lease's word ([`Self::picks_labelled`],
    /// [`Self::picks_charged`]). A document with a request `match` answers no
    /// ([`Self::matches_requests`]): such a model's list has no word to name the place by.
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

    /// Whether one pick decides a single place the document names among
    /// the workers that carry its binding's labels: nothing but the labels
    /// stands in the way, under one of the crate's own pickers that pick
    /// among a part of a list
    /// ([`OnePick::Labelled`], [`Self::labelled_for`]). The engine of a
    /// gateway's own process asks it once, where a document is put in
    /// force: under a document that names no such place the call that
    /// places a request asks no labelled pick. A labelled place that is
    /// charged ahead of its pick counts ([`Self::charges_labelled`]), but
    /// for one whose admission states a limit of tokens: no pick decides
    /// that place ([`Self::trues_at`]).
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

    /// Whether a single place the document names is one pick's among the
    /// workers that carry its binding's labels but for the charge of its
    /// admission ([`OnePick::Labelled`] with [`InTheWay::Admission`]).
    /// Asked once, where a document is put in force: under a document
    /// that names no such place a labelled pick that names nobody is asked
    /// no charge. A place whose admission states a limit of tokens is none
    /// ([`Self::trues_at`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn charges_labelled(&self) -> bool {
        let charged = |place: Named<'_>| {
            matches!(self.one_pick(place), OnePick::Labelled(InTheWay::Admission))
        };
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .any(|place| charged(place) && !self.trues_at(place.at))
    }

    /// Whether one pick decides a single place the document names but for
    /// the charge of its binding's admission, which states a rate limit and no
    /// load limit ([`OnePick::Charged`], [`Self::alone_for`]). The
    /// engine of a gateway's own process asks it once, where a document
    /// is put in force: under a document that names no such place the call
    /// that places a request asks no charged pick. A place whose admission
    /// states a limit of tokens is none ([`Self::trues_at`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn picks_charged(&self) -> bool {
        let charged = |place: Named<'_>| matches!(self.one_pick(place), OnePick::Charged(_));
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .any(|place| charged(place) && !self.trues_at(place.at))
    }

    /// Whether its picker's draw of two rows ([`super::DRAWS_TWO`]) decides every single place
    /// ([`OnePick::Unread`], or [`OnePick::UnreadCharged`] with the request charged ahead of the
    /// draw, [`Self::draws_charged`]); yes where the document names none. With every row kept,
    /// that draw's pick of a seed is its whole pass's at any pool size; a picker that takes turns
    /// draws its list's own turn, which its pass does not. Under such a document the engine of a
    /// gateway's own process asks a plain single request's draw ahead of its maker.
    ///
    /// A document with a single place of another kind answers no, a request `match` included
    /// ([`Self::singles_drawn_by_request`]). A place whose admission states a limit of tokens
    /// ([`Self::trues_at`]) counts, though no call draws it: its request is asked the draw and
    /// then its whole decision. A document whose every single place is such a place answers no.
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

    /// Whether its picker's draw of two rows decides a single place the
    /// document names but for the charge of its binding's admission, which
    /// states a rate limit and no load limit
    /// ([`OnePick::UnreadCharged`], [`Self::drawn_charged_for`]). The
    /// engine of a gateway's own process asks it once, where a document is
    /// put in force: under a document that names no such place the call
    /// that draws a request's place charges none. A place whose admission
    /// states a limit of tokens is none ([`Self::trues_at`]).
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

    /// Whether, under a document with a request `match` ([`Self::matches_requests`]), the draw of
    /// two rows ([`super::DRAWS_TWO`]) decides every single place but for its match: each is
    /// [`OnePick::Unread`], or reads no request beyond seed and instant with nothing in the way
    /// but its binding's `match` ([`Self::asks_the_profile_and_its_match`]). A plain single
    /// request then finds its binding by its facts with no request made, and that binding's draw
    /// ([`Self::drawn_profile_of`]) is its whole decision.
    #[cfg(feature = "in-process")]
    pub(crate) fn singles_drawn_by_request(&self) -> bool {
        let drawn = |place: Named<'_>| {
            let unread = match self.one_pick(place) {
                OnePick::Unread(_) => true,
                // Nothing but the binding's `match` stands between the
                // place and the draw.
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

    /// The profile of the binding the request of `facts` finds, by the engine's own lookup at the
    /// request's phase (`Engine::lend_of`, the binding a decision of those facts runs under), and
    /// the place that lookup lends; no profile for a request no binding takes. Its draw or pick
    /// decides the place under [`Self::singles_drawn_by_request`] or
    /// [`Self::singles_alone_by_request`]; the decision asked behind it is handed the lent place
    /// and runs no lookup.
    ///
    /// Out of line: the draw or pick ahead of a model's one profile holds none of this lookup.
    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn drawn_profile_of(
        &self,
        facts: &super::super::view::RequestFacts<'_>,
    ) -> (Option<AloneProfile>, Option<usize>) {
        let (entry, lent) = self.lend_of(facts, facts.phase);
        (self.drawn_under(entry, facts.phase), lent)
    }

    /// The profile an ask ahead of a making runs under `entry`, the
    /// binding its request's facts found, at `phase`: the one statement of
    /// it, for the lookup of every binding ([`Self::drawn_profile_of`])
    /// and for the bindings a list keeps ([`Self::takers_of`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn drawn_under(&self, entry: Option<&super::Entry>, phase: Phase) -> Option<AloneProfile> {
        let index = entry.and_then(|entry| profile_index(&entry.binding, phase));
        // The handle names a profile of this document, as a decision's
        // lookup answers one.
        let held = |index: &u16| self.profiles.get(usize::from(*index)).is_some();
        index.filter(held).map(AloneProfile)
    }

    /// The bindings a request of `model` can take at `phase` under a
    /// document that states a request field, as a host's list of that
    /// model's workers keeps them ([`ModelTakers`]): each with its place, the
    /// sizes and the bands it takes, and the profile an ask ahead of a
    /// making runs under it ([`Self::drawn_under`]). `None` under every
    /// other document, and where one of those bindings asks more of a
    /// request than its size and its band (`Engine::takers_at`): the
    /// lookup of every binding then answers each request
    /// ([`Self::drawn_profile_of`]).
    ///
    /// A list asks it once, at its first single request, and keeps the
    /// answer beside its word of that model.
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

    /// Precomputes non-estimate single-phase bindings for `model` with each binding's short-path word.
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

    /// Short-path word for a binding already resolved by [`SingleTakers::find`].
    /// Keyed bindings keep the whole pass (`SessionKeyByPicker`) so placements still set `routing_key`
    /// and any lease's session.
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

    /// First single-phase binding index when every single-phase binding up to a catch-all `*`
    /// binding that asks nothing honors the target ([`NumberHolds::Every`]). Returns `None` unless
    /// such a catch-all ends the scan. Callers rely on `spec.names_target()` and on all bindings
    /// sharing the spec-wide `view.routing_key` target header.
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

    /// Whether one pick decides every single place for a request that states no key of its
    /// place's sessions rule: each is [`OnePick::Every`], [`OnePick::NoKey`] or
    /// [`OnePick::NoKeyByPicker`]; yes where the document names none. Under such a document the
    /// engine of a gateway's own process asks a plain single request whether it states a key
    /// ahead of its maker, and picks the place of one that states none. A ring's place
    /// ([`OnePick::NoRingKey`]) answers no: it also asks for a client's value.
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

    /// The picker of `profile`, an alone place this document answered
    /// ([`Self::place_for`]). `None` for a handle whose position is past
    /// this document's profiles: one that another document answered.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn alone_picker(&self, profile: AloneProfile) -> Option<&dyn super::Picker> {
        Some(self.profiles.get(usize::from(profile.0))?.picker.as_ref())
    }

    /// Whether a whole decision under `profile` draws its list's own turn
    /// first: the profile draws for every request and its picker takes
    /// turns ([`super::Picker::takes_turns`]). No for a handle whose
    /// position is past this document's profiles.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn draws_turn(&self, profile: AloneProfile) -> bool {
        self.marks
            .get(usize::from(profile.0))
            .is_some_and(|marks| marks.turns())
    }

    /// Every place a binding of the document names: each binding in the
    /// document's order, at each phase its plan has a profile for.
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

    /// Whether every request of the document is a single request that a host which feeds `fed`
    /// has decided whole in its own process. Each binding plans single requests alone with no
    /// sessions rule, and each place is one pick's ([`Self::not_alone`]) or its stages declare
    /// nothing a host must feed outside `fed` ([`Needs::within`]): the whole pass of a gateway's
    /// own process decides it over records written from the gateway's own data. A shadow the
    /// place asks runs in that pass, so its profile's stages are held to `fed` too.
    ///
    /// A host that feeds nothing has still decided whole a place whose stages read a worker's
    /// record and nothing more.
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
            // A fact of the request the binding's `match` reads is fed too.
            let asked = self.asked_needs_at(place.at);
            // A canary's profile decides a share of the place's requests
            // in that pass, over the same records.
            let canary = self.canary_at(place.at);
            let needs = |own: &Needs| self.with_canary_needs(canary, own.or(shadow).or(asked));
            own.is_some_and(|own| needs(own).within(fed))
        };
        self.bindings.iter().all(single) && self.places().all(decided)
    }

    /// What stands between `place` and one pick, for [`Self::place_for`] and [`Self::not_alone`]:
    /// the profile's first stage that asks more ([`Self::stage_in_the_way`]), else in order a
    /// single plan's sessions rule, the shadow, the canary, an admission that is on, labels, a
    /// request `match`; `None` where nothing does. It names the way of a keyless-request-only place
    /// too: these callers cannot tell whether a request states a key.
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

    /// How far one pick decides `place`: the one test behind [`Self::in_the_way`] and the short
    /// path (`Self::alone_for`). Each [`OnePick`] variant states its condition. The profile's
    /// stages are asked first ([`Self::stage_in_the_way`]), then the binding in a fixed order. A
    /// binding that lists labels gets none of the keyless or unread answers: one pick, or a
    /// decision with no request made, would step past them.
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
            // Named ahead of a shadow, a canary and labels. The `match` goes unasked: `alone_for`
            // reads model-only places, and `alone_for_matched` runs only after `SingleTakers::find`
            // matched request facts; any other caller is named the rule.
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
            // An admission of rate limits alone holds no request: where the binding asks nothing
            // else, the placing call charges the request as its whole decision would, then picks
            // (among the labelled workers, under one of the crate's own pickers, if labelled).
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
            // The placing call picks among the labelled workers by the own picker's kind, as a
            // whole decision held to them names its worker.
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

    /// Whether the binding of `place` asks nothing of a request beside its profile's stages: the
    /// single plan, and no sessions rule, shadow, canary, admission that is on, label or request
    /// `match`. Each of those needs the request: a rule reads its key, a shadow and labels act on
    /// the request made, a canary and a `match` read its facts.
    fn asks_the_profile_alone(&self, place: Named<'_>) -> bool {
        self.asks_the_profile_and_its_match(place) && !self.asks_at(place.at)
    }

    /// [`Self::asks_the_profile_alone`] but for the binding's own `match`: a request such a
    /// binding takes is found by what its `match` reads, with no request made, and is then the
    /// profile's alone.
    fn asks_the_profile_and_its_match(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        binding.plan == Plan::Single
            && binding.sessions.is_none()
            && !self.asks_more_of_a_keyless_request(place)
    }

    /// [`Self::asks_the_profile_alone`] but for the charge of an admission that is on and states a
    /// rate limit and no load limit ([`Self::limits_alone_at`]), which the binding must name. Such
    /// an admission holds no request: it charges one by the tenant and size the request states,
    /// which a request states with none made.
    fn asks_the_profile_and_its_charge(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        binding.plan == Plan::Single
            && binding.sessions.is_none()
            && !self.asks_more_beside_an_admission(place)
            && !self.asks_at(place.at)
            && self.admitted_at(place.at)
            && self.limits_alone_at(place.at)
    }

    /// Whether `stage`, in the way of one pick at `place`, is a scorer or the picker of a profile
    /// no stage of which reads a fact of a request beside its seed and the decision's instant:
    /// the stages' half of [`OnePick::Unread`]. A filter in the way reads what the short path's
    /// tests do not hold.
    fn unread_behind(&self, place: Named<'_>, stage: InTheWay) -> bool {
        let by_stage = matches!(stage, InTheWay::Scorer(_) | InTheWay::Picker(_));
        let table = self.reads_no_request.get(usize::from(place.index));
        by_stage && table.is_some_and(|&unread| unread)
    }

    /// Whether the binding of `place`, of the single plan, hands a keyless request to a sessions
    /// rule's assignment `random` and asks nothing more of it
    /// ([`Self::asks_more_of_a_keyless_request`]). `min_load` and `min_group` read every kept row,
    /// and `delegate` or no rule places as `min_load`: one pick does neither. A rule that issues a
    /// session id places no keyless request: the request issued one states the id as its key.
    fn assigned_at_random(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        let random = binding.sessions.as_ref().is_some_and(|rule| {
            rule.assignment == Assignment::Random && !rule.places_a_request_with_no_key()
        });
        binding.plan == Plan::Single && random && !self.asks_more_of_a_keyless_request(place)
    }

    /// A lone plain ring ranks no row without a session or client key, regardless of
    /// `session_key_keeps_overloaded_owner`. Only a `single` binding without a sessions
    /// rule can leave that draw to the picker. Opening a scope needs a whole decision.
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

    /// Whether the binding of `place` asks more of a keyless request than its profile's stages and
    /// its sessions rule do: it names a shadow, a canary or an admission that is on, or lists
    /// labels. One pick does none of these ([`InTheWay`] says why for each). The one list every
    /// keyless test reads, so a new thing a binding can ask is added here once.
    fn asks_more_of_a_keyless_request(&self, place: Named<'_>) -> bool {
        self.asks_more_beside_an_admission(place) || self.admitted_at(place.at)
    }

    /// [`Self::asks_more_of_a_keyless_request`] but for the admission: a
    /// shadow, a canary or labels. The test of a place whose request is
    /// charged ahead of its decision reads the list here
    /// ([`Self::asks_the_profile_and_its_charge`]), so it stays written
    /// once.
    fn asks_more_beside_an_admission(&self, place: Named<'_>) -> bool {
        self.shadowed(place) || self.canary_at(place.at).is_some() || self.labels_at(place.at) != 0
    }

    /// Whether the binding at `at`, in the document's order, names an
    /// admission that is on ([`Self::admit`]).
    #[cfg(feature = "in-process")]
    fn admitted_at(&self, at: u32) -> bool {
        let admitted = self.admitted.as_ref();
        admitted.is_some_and(|admitted| admitted.named_at(at))
    }

    /// No build without the engine over worker lists turns an admission
    /// on.
    #[cfg(not(feature = "in-process"))]
    #[expect(
        clippy::unused_self,
        reason = "the form of the build that turns one on"
    )]
    const fn admitted_at(&self, _: u32) -> bool {
        false
    }

    /// Whether the admission that the binding at `at` names, which is on,
    /// states a rate limit and no load limit: it charges a request and holds
    /// none.
    #[cfg(feature = "in-process")]
    fn limits_alone_at(&self, at: u32) -> bool {
        let admitted = self.admitted.as_ref();
        admitted.is_some_and(|admitted| {
            admitted.of_binding(at).is_none() && !admitted.limits_of(at).is_empty()
        })
    }

    /// No build without the engine over worker lists turns an admission
    /// on.
    #[cfg(not(feature = "in-process"))]
    #[expect(
        clippy::unused_self,
        reason = "the form of the build that turns one on"
    )]
    const fn limits_alone_at(&self, _: u32) -> bool {
        false
    }

    /// Whether the admission that the binding at `at` names, which is on, states a limit of tokens
    /// ([`Admitted::trues_at`](super::admission::Admitted::trues_at)). Such a charge is kept until
    /// the lease's end and a pick or draw ahead of a making takes no lease, so the placing call
    /// does not charge and then pick or draw at that place: its request is made for its whole
    /// decision.
    #[cfg(feature = "in-process")]
    fn trues_at(&self, at: u32) -> bool {
        let admitted = self.admitted.as_ref();
        admitted.is_some_and(|admitted| admitted.trues_at(at))
    }

    /// Whether a decision of `place` asks its binding's shadow: a single's
    /// by the binding's word ([`Self::shadow_at`]), a pair's by the side of
    /// the place's phase ([`Self::shadows_side`]). One read under a
    /// document that names no shadow.
    fn shadowed(&self, place: Named<'_>) -> bool {
        match (place.binding.plan, place.phase) {
            (Plan::Single, _) => self.shadow_at(place.at).is_some(),
            (_, Phase::Prefill) => self.shadows_side(place.at, PairSide::Prefill),
            (_, Phase::Decode) => self.shadows_side(place.at, PairSide::Decode),
            (_, Phase::Single | Phase::Encode) => false,
        }
    }

    /// The first stage of `profile`, which stands at `index`, that asks
    /// more of a decision than one pick of its picker at a place of
    /// `phase`. `None` where no stage does.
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
        // A scorer's word that it orders no row, and the build's leaving scorers unasked, count
        // at a single request's place alone, where the short path's pick takes a whole pass's
        // lease (a stage that books by it still books). Elsewhere any scorer is in the way.
        let word_taken = phase == Phase::Single;
        let unasked = word_taken && self.scorers_unasked(index);
        let ordering = profile
            .scorers
            .iter()
            .find(|stage| !unasked && (!word_taken || stage.scorer.orders_at(phase)));
        if let Some(stage) = ordering {
            return Some(InTheWay::Scorer(stage.scorer.name()));
        }
        // The turns' mark says how the picker's draw picks: it asks no
        // more of a decision than the draw's mark it stands beside.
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
