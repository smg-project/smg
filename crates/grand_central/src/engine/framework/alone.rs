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
use crate::engine::view::{Session, WorkerId};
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

/// What a document holds for one place a caller builds a policy for: a
/// model and a phase ([`Engine::place_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Place<'a> {
    /// No binding names the model for the phase.
    Unbound,
    /// A binding names the model for the phase, and its plan has no side
    /// for it: a single request under a pair's plan, an encode request
    /// under a plan that names no encode side. A caller that places
    /// requests of that phase for the model has no profile for them.
    NoSide,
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
    /// One of the two tests of a worker's health is not among the profile's
    /// filters, by that filter's name. The pick tests a worker's health
    /// whole, so it would add the test.
    NoFilter(&'static str),
    /// A scorer: at a single request's place the first of the profile that
    /// orders such a request's rows
    /// ([`Scorer::orders_at`](super::Scorer::orders_at)), and at any other place
    /// the profile's first. None is named at a single request's place
    /// whose scorers the engine leaves unasked ([`Engine::place_for`]).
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
    /// The binding's `match` states a fact of the request beside the model
    /// and the phase, as `prompt_tokens` and `tenant` do: which binding
    /// takes a request is read off the request, and one pick reads none.
    RequestMatch,
    /// The binding's canary: a share of its requests is decided by a
    /// second profile, drawn by a fact of the request, and one pick reads
    /// no fact of one.
    Canary,
    /// The binding's `match` lists labels (`match.labels`): its requests
    /// are placed among the workers that carry them, and one pick is made
    /// over every worker its caller hands.
    Labels,
    /// The binding's admission, where it is on: a request of a band it
    /// holds is judged against its load limits ahead of its decision,
    /// and one pick reads no band. A request is charged in the
    /// admission's limits there too, and one pick charges none.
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

/// How far one pick decides a place ([`Engine::one_pick`]).
#[derive(Clone, Copy)]
enum OnePick {
    /// Every request: nothing stands in the way.
    Every,
    /// A request that states no key of the binding's sessions rule, by the
    /// rule's assignment `random`. The profile's picker, which leaves the
    /// placement to that rule, stands in the way of every other request,
    /// and of a caller that asks for picks of a picker alone.
    NoKey(InTheWay),
    /// A request that states no key of the binding's sessions rule, by the
    /// profile's own picker. Nothing but the rule stands in the way, and
    /// the rule places no request that states no key of it
    /// (`SessionRule::places_a_request_with_no_key`). The rule stands in
    /// the way of every other request, and of a caller that asks for picks
    /// of a picker alone.
    NoKeyByPicker(InTheWay),
    /// A request that states no key a hash ring places by: no key of a
    /// session and no client's value. The profile's one scorer, the ring
    /// keyed by a key's own text, ranks no row for such a request, and
    /// its picker draws among the rows the filters keep. The scorer stands
    /// in the way of every other request, and of a caller that asks for
    /// picks of a picker alone.
    NoRingKey(InTheWay),
    /// No request, and no request is made for the whole decision that
    /// decides the place: the scorer or the picker that stands in the way
    /// of one pick. No stage of the profile reads a fact of a request
    /// beside its seed and the decision's instant
    /// (`Engine::reads_no_request`), and the binding asks nothing beside
    /// the profile: no sessions rule, no shadow, no canary, no label and
    /// no fact of the request in its `match`.
    Unread(InTheWay),
    /// No request, as [`Self::Unread`], but for the charge of the
    /// binding's admission: the same scorer or picker stands in the way,
    /// and the binding asks nothing beside the profile and an admission
    /// that states a rate limit and no load limit, so it holds no request.
    /// The call that places a request charges the request it states
    /// itself, ahead of the decision that decides the place.
    UnreadCharged(InTheWay),
    /// Every request, among the workers that carry the binding's labels:
    /// nothing but the labels stands in the way, and the profile's picker
    /// is one of the crate's own that pick among a part of a list as
    /// among a list ([`super::OwnPicker`]). The call that places a
    /// request cuts its list to those workers first and picks among them
    /// by the picker's kind, ahead of the request's making. The labels
    /// stand in the way of a caller that asks for picks of a picker
    /// alone: its pick is made over every worker it hands.
    ///
    /// Or nothing but the labels and the charge of the binding's
    /// admission, which states a rate limit and no load limit: that call
    /// charges the request ahead of the pick, and the admission is what
    /// stands in such a caller's way ([`InTheWay::Admission`]).
    Labelled(InTheWay),
    /// Every request, charged in the rate limits of the binding's admission
    /// ahead of its pick: nothing but the admission stands in the way, and
    /// it states a rate limit and no load limit, so it holds no request.
    /// The call that places a request charges the request and picks its
    /// place ahead of the request's making. The admission stands in the
    /// way of a caller that asks for picks of a picker alone: its pick
    /// charges none.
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
    /// Whether the request states a key of the place's sessions rule,
    /// which places no request that states none: the pick is such a
    /// request's, and the profile's picker's.
    SessionKeyByPicker,
    /// Whether the request states a key a hash ring places by, a
    /// session's or else a client's: the pick is a request's that states
    /// neither.
    RingKey,
    /// Nothing: the pick is every request's, and the profile's picker's.
    Nothing,
    /// Nothing, and no pick decides the place. Its whole decision reads of
    /// a request its seed and the instant alone, so that decision may run
    /// over the bare facts of a plain request, with no request made.
    Bare,
    /// Nothing, and the request is charged ahead of the pick in the limits
    /// of the binding's admission ([`OnePick::Charged`]). The short path
    /// picks nothing there: the call that places a request charges a
    /// request it states itself, and then asks the profile's picker.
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
    /// What the document holds for the place of `model` and `phase`: the
    /// profile the first matching binding resolves the phase to
    /// ([`Self::profile_for`]), and whether one pick of that profile's
    /// picker over a pool's workers is the place's whole decision
    /// ([`Picker::pick_alone`]).
    ///
    /// It is, where the picker says so, no scorer of the profile stands in
    /// the way, and its filters are the two tests of a worker's health
    /// with no other but the tests the caller's own pass holds for the
    /// place. That pass
    /// tests a worker as the worker tests itself for routing, which is the
    /// two health tests. It steps past the workers a retry tried by its own
    /// rule at every place. At a prefill place it has narrowed the
    /// candidates to the prefills with a free slot of their window, and at
    /// a decode place to the decodes with a free room, before it asks: both
    /// are bits a host supplies, and that pass is the host. Any other
    /// filter is one the pick would drop, so a profile that holds one is
    /// not picked so, and the answer names it.
    ///
    /// A scorer stands in the way at every place but one: a single
    /// request's, where the scorer says it orders no row of such a request
    /// ([`Scorer::orders_at`]). A profile is picked so there where each of its
    /// scorers says that, and the answer names the first that does not.
    ///
    /// No scorer stands in the way there either under round robin,
    /// `random` or `passthrough` of the stock catalog, where each scorer
    /// of the profile is that catalog's `least-cost` and no term of it
    /// names a send or a signal. Those pickers read no score, and such a
    /// scorer only scores: the engine leaves it unasked for a request one
    /// pick decides. A whole decision asks it, as before. This is said of
    /// an engine a document's build made, and of no stage of a host's own:
    /// a host's scorer beside such a picker stands in the way unless it
    /// says that it orders no row.
    ///
    /// The binding is asked too, behind the profile's stages. A sessions
    /// rule pins a keyed request ahead of the profile, a shadow profile
    /// runs beside a whole decision, and a canary profile decides the
    /// requests a fact of each draws: one pick would do none of the three,
    /// so a place under one is not picked so, and the answer names which
    /// ([`InTheWay::Sessions`], [`InTheWay::Shadow`], [`InTheWay::Canary`]).
    /// A binding that lists labels in its `match` holds its requests to
    /// the workers that carry them, and one pick is made over every worker
    /// its caller hands: its place is not picked so either
    /// ([`InTheWay::Labels`]).
    ///
    /// A place whose first binding states a fact of the request in its
    /// `match` is not picked so either: the requests of the place are
    /// decided by more bindings than one, each found by the request
    /// ([`InTheWay::RequestMatch`]). The answer names that first binding's
    /// profile.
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

    /// The place of `model` and `phase` as the document names it: the
    /// first matching binding and the profile it resolves the phase to.
    /// Else what [`Self::place_for`] answers of a place no one binding
    /// answers for ([`Self::place_no_one_binding_names`]) or the binding's
    /// plan has no side for.
    fn named(&self, model: &str, phase: Phase) -> Result<Named<'_>, Place<'_>> {
        let found = self.binding_position(model, phase);
        let Some((at, binding)) = found.and_then(|at| Some((at, self.binding_at(at)?))) else {
            return Err(self.place_no_one_binding_names(model, phase));
        };
        let Some(index) = profile_index(binding, phase) else {
            return Err(Place::NoSide);
        };
        let Some(profile) = self.profiles.get(usize::from(index)) else {
            return Err(Place::NoSide);
        };
        Ok(Named {
            at,
            binding,
            phase,
            index,
            profile,
        })
    }

    /// What one pick decides of the place of `model` and `phase`, by the
    /// test [`Self::place_for`] answers by ([`Self::one_pick`]), for the
    /// short path of an engine in a gateway's own process: the place's
    /// profile, and what that path asks a request's maker ahead of the
    /// pick ([`AloneAsks`]). `None` where the place's decision asks more
    /// than one pick of a request and reads more of it than its seed and
    /// the decision's instant.
    ///
    /// That path asks one thing more than a caller of [`Self::place_for`]
    /// can: whether a request states a key. So it is answered three kinds
    /// of place more. One is the place of a sessions rule whose assignment
    /// `random` decides a request with no key ([`AloneAsks::SessionKey`]):
    /// a request that states a key stays the rule's. One is the place of
    /// a hash ring keyed by a key's own text, which ranks no row for a
    /// request that states no key it places by ([`AloneAsks::RingKey`]): a
    /// request that states one stays the ring's. At both the pick is the
    /// `random` picker's draws ([`Self::random_assignment`]): the full
    /// path draws such a request a worker among the ones its filters keep
    /// too. The third is a place that one pick of its picker decides
    /// under no rule, under a sessions rule that places no request
    /// without a key ([`AloneAsks::SessionKeyByPicker`]): a request that
    /// states none is the profile's alone on the full path too, so the
    /// pick is the profile's picker's, and a request that states a key
    /// stays the rule's. With [`AloneAsks::Nothing`] the pick is the
    /// profile's picker's, for every request the short path takes
    /// ([`Place::Alone`]).
    ///
    /// A third place is answered where no pick decides
    /// ([`AloneAsks::Bare`]): no stage of its profile reads a fact of a
    /// request beside its seed and the decision's instant, and its binding
    /// asks nothing beside the profile ([`OnePick::Unread`]). The place's
    /// whole decision stays what decides it. That path makes no request
    /// for it.
    ///
    /// A place where the binding's labels alone stand in the way, under
    /// one of the crate's own pickers that pick among a part of a list
    /// ([`OnePick::Labelled`]), is answered apart
    /// ([`Self::labelled_for`]): it reads `None` here, as before, so the
    /// short path is the one it was. So is a place whose decision reads no
    /// request but for the charge of the binding's admission
    /// ([`OnePick::UnreadCharged`], [`Self::drawn_charged_for`]): a request
    /// of it is charged, and no decision over its bare facts charges one.
    ///
    /// A place where the charge of the binding's admission alone stands in
    /// the way is answered here, with its profile
    /// ([`OnePick::Charged`], [`AloneAsks::Charged`]). So a request of any
    /// other place reads no second word for it. The short path picks
    /// nothing at such a place: the call that places a request charges a
    /// request it states itself, and then asks the profile's picker.
    ///
    /// A place whose admission states a limit of tokens is answered none
    /// of the three charged words, here or below ([`Self::trues_at`]): a
    /// request that such a limit charges keeps the word of its charge
    /// until its lease's end, so it is made and takes its whole decision.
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

    /// The place of `model` and `phase` where nothing but its binding's
    /// labels stands between it and one pick, under one of the crate's own
    /// pickers that pick among a part of a list ([`OnePick::Labelled`]):
    /// the place's profile, the place of the binding's mask among the
    /// document's masks ([`Self::label_masks`]), the order a list keeps
    /// its cuts in, and the kind of the picker. The call that places a
    /// request picks by that kind among the workers of that cut, for a
    /// request it states itself. `None` for any other place, and for a
    /// mask past the 256th of a document: the request is made.
    ///
    /// The last word says whether the charge of the binding's admission
    /// stands there beside the labels: that call charges such a request
    /// ahead of the pick.
    ///
    /// The mask's place is one search of the masks the engine keeps
    /// ([`Self::mask_place`]): no list of the masks is made here, where a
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

    /// The place in its list of the worker a plain keyed request follows
    /// with no request made, under the binding at `at`: the first of the
    /// pins of `key` that `eligible` finds in the list and fit to route to,
    /// where the key stands settled ([`SessionTable::pins_settled`]). Its
    /// caller asks at a place where the rule's assignment decides a request
    /// with no key ([`AloneAsks::SessionKey`]), and `at` is that place's
    /// binding in the document's order. It is the pin the keyed entry
    /// follows for the request made ([`Self::decide_keyed`]): no filter of
    /// such a place asks more of a row than a worker's own test for
    /// routing, and the pins are read in one order. The picker of such a
    /// place runs no scorer, so nothing is kept of where a prompt went.
    ///
    /// `None` under a rule that holds a cap of a key's requests: a cap
    /// counts them under their leases, and each is made.
    ///
    /// The key is renewed where a pin is followed, and nowhere else, as
    /// that entry renews it ([`SessionTable::renew_followed`]), and the
    /// sweep that read owes runs behind it. `now_micros` reads the
    /// decision's clock for the renewal: it is asked once a pin is found
    /// fit, so a key that holds no pin costs no clock read. Nothing else
    /// is written here, and the follow asks no lease of a document whose
    /// session table alone takes a word of one. The answer names the pin
    /// and the renewal's instant beside the place: the request's send
    /// tells the table its dispatch by them, as a lease's would
    /// ([`SessionTable::followed_sent`]). That dispatch writes nothing
    /// while the key stands settled, and puts the pin back where a claim
    /// took its place between the follow and the send.
    ///
    /// `None` too where the key is not settled, none of its pins is fit,
    /// the key is past its end, or another call wrote the key between the
    /// two reads: nothing is written, and the request is made and decided
    /// whole.
    ///
    /// [`SessionTable::pins_settled`]: crate::engine::sticky_sessions::SessionTable::pins_settled
    /// [`SessionTable::renew_followed`]: crate::engine::sticky_sessions::SessionTable::renew_followed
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
            None => Place::NoSide,
        }
    }

    /// The first place a binding of the document names that is not decided
    /// by one pick of its profile's picker ([`Self::place_for`]): each
    /// binding in the document's order, at each phase it covers and its
    /// plan has a side for. `None` where every such place is picked so. A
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

    /// Whether one pick of its profile's picker decides every single place
    /// a binding of the document names ([`Self::place_for`]): each binding
    /// that covers the single phase and whose plan has a side for it. A
    /// document that names no single place answers yes. The engine of a
    /// gateway's own process asks it once, where a document is put in
    /// force: under such a document it asks a plain single request's place
    /// ahead of the request's maker. A single place whose binding states
    /// a fact of the request in its `match` is not picked so: a document
    /// that names one answers no here, and is asked its own word
    /// ([`Self::singles_alone_by_request`]).
    ///
    /// A place that one pick decides but for the charge of its binding's
    /// admission counts as one ([`OnePick::Charged`]): that call picks it
    /// too, and charges the request ahead of the pick.
    #[cfg(feature = "in-process")]
    pub(crate) fn singles_alone(&self) -> bool {
        self.places()
            .filter(|place| place.phase == Phase::Single)
            .all(|place| matches!(self.one_pick(place), OnePick::Every | OnePick::Charged(_)))
    }

    /// Whether one pick of its profile's picker decides every single place
    /// a binding of the document names, each for the requests its binding
    /// takes, under a document a single place of which is found by a fact
    /// of the request its binding states in its `match`. Each single
    /// place is one pick's for every request ([`OnePick::Every`]), or one
    /// where nothing but its binding's `match` stands between the place
    /// and that, and one place at least is of the second kind. The match
    /// is the last thing [`Self::one_pick`] asks of a place, behind its
    /// profile's stages and everything else its binding asks, so a place
    /// it names by the match alone asks nothing more. A request of such a
    /// document is found its binding by what a match reads of it, with no
    /// request made, and one pick of that binding's profile is its
    /// place's whole answer.
    ///
    /// A document every single place of which is one pick's for every
    /// request answers no, whatever a pair's binding states of a request:
    /// its word is [`Self::singles_alone`], and no request of it is found
    /// a binding by its facts ahead of a decision. So the two words never
    /// both hold.
    ///
    /// A place that one pick decides but for the charge of its binding's
    /// admission ([`OnePick::Charged`]) answers no here: the pick under a
    /// request's binding charges nothing. A document that holds such a
    /// place beside a matched one is asked a decision first, which charges
    /// the request.
    ///
    /// The engine of a gateway's own process asks it once, where a
    /// document is put in force, beside [`Self::singles_alone`]: under
    /// this word a plain single request's place is asked ahead of the
    /// request's maker of the profile of the binding its own facts find
    /// ([`Self::drawn_profile_of`]).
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

    /// Whether one pick of its profile's picker decides a single place a
    /// binding of the document names for every request
    /// ([`OnePick::Every`]), and the request of every other single place
    /// is made. A document that names no place of the first kind answers
    /// no: none of its requests has a pick to be asked.
    ///
    /// The engine of a gateway's own process asks it once, where a
    /// document is put in force whose counts of sends are all that take a
    /// word of a lease. Under such a document it asks a plain single
    /// request's place ahead of the request's maker, and the placement
    /// owes its send. A request of another place is told so by its list's
    /// word, and its decision asks that word no second time. So a place
    /// whose request the decision's pass answers by that word counts
    /// against the document: one that asks a key ([`OnePick::NoKey`],
    /// [`OnePick::NoKeyByPicker`], [`OnePick::NoRingKey`]), and one whose
    /// decision runs over a request's bare facts ([`OnePick::Unread`]).
    ///
    /// A labelled place and a charged one count as made: a pick leaves no
    /// record, and such a document takes a word on a lease
    /// ([`Self::picks_labelled`], [`Self::picks_charged`]).
    ///
    /// A document a binding of which states a fact of the request in its
    /// `match` answers no ([`Self::matches_requests`]): a model whose
    /// requests find their bindings by their own facts has no word of its
    /// list, so a place one pick decides behind such a binding is no
    /// list's to name.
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

    /// Whether its picker's draw of two rows decides every single place a
    /// binding of the document names. A document that names no single
    /// place answers yes, as it does of one pick ([`Self::singles_alone`]):
    /// no request of it has a place to be asked of. Each is a place
    /// whose decision reads of a request its seed and the instant alone
    /// ([`OnePick::Unread`]): such a profile draws for every request,
    /// holds no scope and leaves no placement to an assignment. And its
    /// picker is one of the crate's two that draw two rows
    /// ([`super::DRAWS_TWO`]): with every row kept, that draw's pick of a
    /// seed is its whole pass's at any size of pool. A picker that takes
    /// turns draws its list's own turn, which its pass does not.
    ///
    /// The engine of a gateway's own process asks it once, where a
    /// document is put in force: under such a document it asks a plain
    /// single request's draw ahead of the request's maker. A document that
    /// names a single place of another kind beside one answers no: none of
    /// its requests is asked a draw that its place does not take. A
    /// single place whose binding states a fact of the request in its
    /// `match` is another kind too: a document that names one answers no
    /// here, and is asked its own word
    /// ([`Self::singles_drawn_by_request`]).
    ///
    /// A place that draw decides but for the charge of its binding's
    /// admission counts as one ([`OnePick::UnreadCharged`]): that call
    /// draws it too, and charges the request ahead of the draw
    /// ([`Self::draws_charged`]).
    ///
    /// A place whose admission states a limit of tokens counts beside a
    /// place that the call draws, and no call draws it
    /// ([`Self::trues_at`]): its request is asked the draw and then its
    /// whole decision. A document whose every single place is such a place
    /// answers no: none of its requests has a draw to be asked, and each
    /// is asked its decision first.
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

    /// Whether its picker's draw of two rows decides every single place a
    /// binding of the document names, each for the requests its binding
    /// takes, under a document a binding of which states a fact of the
    /// request in its `match` ([`Self::matches_requests`]). Each single
    /// place is drawn but for its match: one that draw decides for every
    /// request ([`OnePick::Unread`]), or one where nothing but the
    /// binding's `match` stands between the place and that
    /// ([`Self::asks_the_profile_and_its_match`]). A request of such a
    /// document is found its binding by what a match reads of it, with no
    /// request made, and that binding's draw is its place's whole
    /// decision.
    ///
    /// The engine of a gateway's own process asks it once, where a
    /// document is put in force, beside [`Self::singles_drawn`], which
    /// answers no where the binding of a single place states such a fact:
    /// under this word a plain single request's draw is asked ahead of the
    /// request's maker by the profile of the binding its own facts find
    /// ([`Self::drawn_profile_of`]).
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

    /// The profile whose draw decides the place of the request of `facts`,
    /// under a document every single place of which is drawn but for its
    /// match ([`Self::singles_drawn_by_request`]): the profile of the
    /// binding the facts find. The lookup is the engine's own at a
    /// request's phase (`Engine::lend_of`), which finds the binding a
    /// decision of those facts runs under (`Engine::resolve_of`). It is
    /// read in this frame: the table's answer stands in none of its own.
    /// No profile for a request no binding takes. Beside it stands the
    /// place that lookup lends, as it answered it: the decision a call
    /// asks behind this ask is stated it, and runs no lookup.
    /// Under a document every single place of which one pick decides but
    /// for its match ([`Self::singles_alone_by_request`]) it is the
    /// profile whose pick decides the place.
    ///
    /// Out of line: the draw ahead of a model's one profile holds none of
    /// this lookup, and neither does the pick.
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

    /// Whether one pick decides every single place a binding of the
    /// document names for a request that states no key of its place's
    /// sessions rule. A document that names no single place answers yes,
    /// as it does of one pick ([`Self::singles_alone`]). Each is a place
    /// one pick decides for every request ([`OnePick::Every`]), or one
    /// where a sessions rule alone stands in the way: its assignment draws
    /// for a request with no key ([`OnePick::NoKey`]), or it places no such
    /// request and the profile's picker picks ([`OnePick::NoKeyByPicker`]).
    /// A request that states a key stays its rule's at both.
    ///
    /// The engine of a gateway's own process asks it once, where a
    /// document is put in force: under such a document it asks a plain
    /// single request whether it states a key ahead of the request's
    /// maker, and picks the place of one that states none there. A ring's
    /// place asks for a client's value behind a session's key
    /// ([`OnePick::NoRingKey`]) and answers no.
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
    /// document's order, at each phase it covers and its plan has a side
    /// for.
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

    /// Whether every request of the document is a single request that a
    /// host which feeds `fed` has decided whole in its own process. Each
    /// binding plans single requests alone and states no sessions rule,
    /// and each place of it is one of two:
    ///
    /// - one pick of its picker decides it ([`Self::not_alone`]), which
    ///   asks nothing of the host;
    /// - its stages declare nothing a host must feed outside `fed`
    ///   ([`Needs::within`]): the whole pass of a gateway's own process
    ///   decides it over records written from the gateway's own data. A
    ///   shadow the place asks runs in that pass, over the same records,
    ///   so its profile's stages are held to `fed` too.
    ///
    /// A host that feeds nothing still has decided whole a place whose
    /// stages read a worker's record and nothing more. The set of places
    /// grows with what a host feeds a whole decision.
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

    /// What stands between `place` and one pick of its profile's picker:
    /// the first stage of the profile that asks more
    /// ([`Self::stage_in_the_way`]), else the binding's sessions rule, else
    /// its shadow, else its canary, else its admission where it is on,
    /// else the labels or a fact of the request in its `match`. `None`
    /// where nothing does. [`Self::place_for`] and
    /// [`Self::not_alone`] answer by it. A place one pick decides for a
    /// request with no key alone ([`OnePick::NoKey`],
    /// [`OnePick::NoKeyByPicker`], [`OnePick::NoRingKey`]) is not picked
    /// so by a caller of theirs, which cannot say whether a request
    /// states one: the picker that leaves the placement to the rule is
    /// named, or the rule, or the ring's scorer.
    ///
    /// A stage is named ahead of the binding, so a place that named a
    /// stage before the binding was asked names the same stage.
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

    /// How far one pick decides `place`. The one function that says so:
    /// [`Self::in_the_way`] answers a caller by it, and the engine of a
    /// gateway's own process its short path (`Self::alone_for`).
    ///
    /// Nothing stands in the way of a place whose profile's stages ask no
    /// more than one pick of its picker ([`Self::stage_in_the_way`]) under
    /// a binding that states no sessions rule, no shadow, no canary, and
    /// no label and no fact of the request in its `match`
    /// ([`Self::labels_at`], [`Self::asks_at`]). A profile
    /// whose picker leaves the placement to its binding's sessions rule
    /// asks more of every request by that picker. Where nothing else of it
    /// does and the rule's assignment is `random`
    /// ([`Self::assigned_at_random`]), a request that states no key of the
    /// rule is still one pick's: the rule pins nothing for it, and its
    /// assignment draws a worker among the ones the filters keep, which
    /// are the filters one pick holds.
    ///
    /// A profile whose one scorer is the hash ring keyed by a key's own
    /// text, under the picker that takes the best score, asks more of
    /// every request by that scorer. The validator marks that one shape
    /// ([`Self::places_by_key`]). Where nothing else of the place asks
    /// more ([`Self::keyed_by_its_ring_alone`]), a request that states no
    /// key the ring places by is one pick's too: the ring ranks no row
    /// for it, and the picker draws a worker among the ones the filters
    /// keep.
    ///
    /// A profile no stage of which reads a fact of a request beside its
    /// seed and the decision's instant (`Engine::reads_no_request`) asks a
    /// whole decision by its scorer or its picker, and that decision reads
    /// no other fact of the request. Where the binding asks nothing beside
    /// the profile ([`Self::asks_the_profile_alone`]) the place says so
    /// ([`OnePick::Unread`]): one pick decides no request of it. Where it
    /// asks the charge of its admission beside the profile and nothing
    /// more ([`Self::asks_the_profile_and_its_charge`]) the place says
    /// that ([`OnePick::UnreadCharged`]). The same stage stands in the
    /// way of both, so a caller is named what it was named.
    ///
    /// A binding of the single plan that states a sessions rule asks more
    /// of every request that states a key of it: the rule pins such a
    /// request ahead of the profile. Where nothing else of the binding
    /// asks more and the rule places no request without a key
    /// (`SessionRule::places_a_request_with_no_key`), a request that
    /// states none is one pick's of the profile's own picker: its whole
    /// decision runs the profile and asks the rule nothing.
    ///
    /// None of those four is answered of a binding that lists labels: a
    /// request of it is held to the workers that carry them as a request
    /// made, and one pick, or a decision of no request made, would step
    /// past them ([`Self::asks_more_of_a_keyless_request`]).
    ///
    /// A binding that asks nothing but its labels is answered apart
    /// ([`OnePick::Labelled`]), under one of the crate's own pickers that
    /// pick among a part of a list as among a list: the rotation, the one
    /// that picks in a list's order, and one that draws. The builder that
    /// made the pickers says which kind a profile's is, in one word
    /// ([`Self::own_picker`]), and says none of a host's own picker. One
    /// pick of a caller's own is still made over every worker it hands, so
    /// the labels stand in its way. The call that places a request cuts the
    /// list to the labelled workers first and picks among them by the
    /// kind: the next turn of their rotation, the first of them that
    /// passes, or a draw among those that pass. A whole decision held to
    /// them names its worker by the same rule. A host's own maker makes
    /// its request, as before.
    ///
    /// A binding that asks nothing but the charge of its admission is
    /// answered apart too ([`OnePick::Charged`]): the admission is on and
    /// states a rate limit and no load limit, so it holds no request, and
    /// the binding is of the single plan and states no label and no fact
    /// of the request. The call that places a request charges the request
    /// as its whole decision charges it, and picks the place by the
    /// profile's own picker. One pick of a caller's own charges none, so
    /// the admission stands in its way. A host's own maker makes its
    /// request, as before. A binding that lists labels beside such an
    /// admission is a labelled place under one of those pickers: its
    /// request is charged, and then picked among the labelled workers.
    fn one_pick(&self, place: Named<'_>) -> OnePick {
        if let Some(stage) = self.stage_in_the_way(place.index, place.profile, place.phase) {
            let marks = self.marks.get(usize::from(place.index));
            let by_assignment = matches!(stage, InTheWay::Picker(_))
                && marks.is_some_and(|marks| marks.0 == Marks::BY_ASSIGNMENT);
            if by_assignment && self.assigned_at_random(place) {
                return OnePick::NoKey(stage);
            }
            let by_ring =
                matches!(stage, InTheWay::Scorer(_)) && marks.is_some_and(|marks| marks.keyed());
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
            // The rule is named ahead of a shadow, a canary and a
            // binding's labels, as before: each of them asks more of a
            // request with no key too.
            // A rule may stand on a binding that matches by a fact of the
            // request, and this arm asks nothing of that match. The short
            // path reads its answer of the place a model names alone
            // (`Self::alone_for`), and a model names a place only where
            // its first binding asks no such fact: that place is every
            // request's of the model. Any other caller is named the rule.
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
            // An admission of limits alone holds no request: where the
            // binding asks nothing else, the placing call charges the
            // request and picks its place. Where the binding lists labels
            // too, under one of the crate's own pickers, that call picks
            // among the labelled workers behind the charge.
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
            // One word says whether the profile's picker is one of the
            // crate's own that pick among a part of a list, and which
            // kind: the placing call picks by it among the labelled
            // workers, as a whole decision held to them names its worker.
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

    /// Whether the binding of `place` asks nothing of a request beside its
    /// profile's stages: the single plan, no sessions rule, no shadow, no
    /// canary, no label and no fact of the request in its `match`. A rule
    /// places by a key the request made states, a shadow runs beside a
    /// decision of the request made, a canary draws its requests by a fact
    /// of each, labels hold the request made to the workers that carry
    /// them, and a `match` reads the request to find its binding.
    fn asks_the_profile_alone(&self, place: Named<'_>) -> bool {
        self.asks_the_profile_and_its_match(place) && !self.asks_at(place.at)
    }

    /// [`Self::asks_the_profile_alone`] but for the binding's own `match`:
    /// whether the binding of `place` asks nothing of a request beside its
    /// profile's stages and the facts that find it. The single plan, no
    /// sessions rule, no shadow, no canary, no label and no admission that
    /// is on. A request such a binding takes is found by what its `match`
    /// reads, with no request made, and is then the profile's alone.
    fn asks_the_profile_and_its_match(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        binding.plan == Plan::Single
            && binding.sessions.is_none()
            && !self.asks_more_of_a_keyless_request(place)
    }

    /// [`Self::asks_the_profile_alone`] but for the charge of the
    /// binding's admission: whether the binding of `place` asks nothing of
    /// a request beside its profile's stages and that charge. The single
    /// plan, no sessions rule, no shadow, no canary, no label, no fact of
    /// the request in its `match`, and an admission that is on and states
    /// a rate limit and no load limit ([`Self::limits_alone_at`]). Such an
    /// admission holds no request: it charges one by the tenant and the
    /// size that the request states, which a request states with none
    /// made.
    fn asks_the_profile_and_its_charge(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        binding.plan == Plan::Single
            && binding.sessions.is_none()
            && !self.asks_more_beside_an_admission(place)
            && !self.asks_at(place.at)
            && self.admitted_at(place.at)
            && self.limits_alone_at(place.at)
    }

    /// Whether `stage`, which stands in the way of one pick at `place`, is
    /// a scorer or the picker of a profile no stage of which reads a fact
    /// of a request beside its seed and the decision's instant
    /// (`Engine::reads_no_request`): the stages' half of
    /// [`OnePick::Unread`]. A scorer or the picker asks a whole decision,
    /// and no stage of the profile reads the request it is made for. A
    /// filter in the way reads what the short path's tests do not hold.
    fn unread_behind(&self, place: Named<'_>, stage: InTheWay) -> bool {
        let by_stage = matches!(stage, InTheWay::Scorer(_) | InTheWay::Picker(_));
        let table = self.reads_no_request.get(usize::from(place.index));
        by_stage && table.is_some_and(|&unread| unread)
    }

    /// Whether the binding of `place` hands a request with no key to a
    /// sessions rule's assignment `random` and asks nothing beside it: the
    /// single plan, a rule of that assignment, no shadow, no canary and no
    /// label.
    /// Under `min_load` and `min_group` the assignment reads every row the
    /// filters keep, under `delegate` and under no rule such a picker's
    /// request is placed as under `min_load`, a shadow runs beside a whole
    /// decision, a canary decides the requests a fact of each draws, and
    /// labels hold a request to the workers that carry them: one pick does
    /// none of these. A rule that placed a request that states no key
    /// would say so (`SessionRule::places_a_request_with_no_key`): no rule
    /// of this build does. A rule that issues a session id places none:
    /// the request it issues one to states the id as its key.
    fn assigned_at_random(&self, place: Named<'_>) -> bool {
        let binding = place.binding;
        let random = binding.sessions.as_ref().is_some_and(|rule| {
            rule.assignment == Assignment::Random && !rule.places_a_request_with_no_key()
        });
        binding.plan == Plan::Single && random && !self.asks_more_of_a_keyless_request(place)
    }

    /// Whether the binding of `place` leaves a request with no key to the
    /// profile's stages and asks nothing beside them: the single plan, no
    /// sessions rule, no shadow, no canary and no label. A sessions rule
    /// places such a request by its assignment, a shadow runs beside a
    /// whole decision, a canary decides the requests a fact of each draws,
    /// and labels hold a request to the workers that carry them: one pick
    /// does none of these. The profile is the one the validator marked as
    /// the ring's alone, and a scope a stage of it opens is opened by a
    /// whole decision: a profile that holds one is not picked so.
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

    /// Whether the binding of `place` asks more of a request that states
    /// no key than its profile's stages and its sessions rule do: it names
    /// a shadow, a canary or an admission that is on, or lists labels. A
    /// shadow runs beside a whole decision, a canary decides the requests
    /// a fact of each draws, labels hold a request made to the workers
    /// that carry them, and an admission judges a request of a band it
    /// holds ahead of its decision: one pick does none of these.
    ///
    /// The one list of them. Each test of a place one pick may decide for
    /// such a request reads it: the arm of [`Self::one_pick`] for a
    /// sessions rule, [`Self::assigned_at_random`],
    /// [`Self::keyed_by_its_ring_alone`] and
    /// [`Self::asks_the_profile_and_its_match`], which
    /// [`Self::asks_the_profile_alone`] asks. So a thing a binding comes
    /// to ask is written here once. [`Self::one_pick`] names which of them
    /// stands in the way, in its own order.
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

    /// Whether the admission that the binding at `at` names, which is on,
    /// states a limit of tokens
    /// ([`Admitted::trues_at`](super::admission::Admitted::trues_at)). A
    /// request that such a limit charges keeps the word of its charge until
    /// its lease's end, and a pick or a draw ahead of a making takes no
    /// lease. So the place is none that the placing call charges and then
    /// picks or draws: its request is made, and takes its whole decision.
    /// A place of any other admission keeps its charged pick, its charged
    /// draw and its charge among labelled workers beside it.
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
        // Every scorer is asked, and the first that orders the place's rows
        // is named. A scorer's word that it orders none ([`Scorer::orders_at`])
        // is taken at a single request's place alone. The engine's short
        // path asks this test of that place and of no other, and its pick
        // there takes the lease a whole pass takes, so a stage that books
        // by the lease books as before. At a pair's side and at an encode
        // request's place a scorer stays in the way whatever it says.
        //
        // The build's word is taken at that one place too: under a picker
        // that reads no score, scorers that only score order no pick, and
        // none of them is asked there ([`Self::scorers_unasked`]).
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
