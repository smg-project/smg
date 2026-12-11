//! What one ask of a call hands on to the next ([`Call`]): the workers the
//! call could not send to, the budget it has left, and the workers of its
//! pair it is held to ahead of its first ask ([`Named`]).
//!
//! A call asks as often as [`ASKS`] says, and one bit of its count says
//! that it has asked again ([`ASKED_AGAIN`]). The placing call owns the
//! value and lends it to each request it makes.

use std::{
    cell::{Cell, OnceCell},
    time::Instant,
};

use super::{request::PlaceRequest, unplaced::Unplaced};
use crate::{
    engine::{
        decision::{PairSide, ShedReason, BUDGET, MAX_TARGETS},
        prompt_hashes::PromptHashes,
        records::HeldPlaces,
        view::WorkerId,
    },
    tracking::Placement,
};

/// The asks of one call: the first, and two more that leave out the
/// workers the call could not send to. An ask is one decision of the call
/// and the walk of its targets. The two later asks of a request that
/// states a rule are made among the workers the rule takes
/// (`hold_to_rule`). A first ask that was named fewer than four targets
/// under its request's word is none of them: three asks follow the workers
/// it names ([`Call::alone`]).
pub(super) const ASKS: usize = 3;

/// The bit of [`Call::spent`] that says the call has asked again
/// ([`Call::again`]): the highest, above every count of asks. A write of
/// the whole field clears the word. The two that stand are made ahead of
/// a call's first ask, for a request that names its worker ([`target`]):
/// the word is clear there.
///
/// A charged pick that kept nobody sets it too (`behind_pick`,
/// `charged_then`), and so does one that the pass could not note
/// ([`unnoted`]): the decision behind that pick charges nothing more
/// ([`first_ask`]). So that decision is not read as its call's first, and
/// it names four targets where a first ask may be named fewer
/// ([`Made::reads_first_target_alone`]).
///
/// [`target`]: super::place::target
/// [`unnoted`]: super::place::unnoted
/// [`first_ask`]: super::made::first_ask
/// [`Made::reads_first_target_alone`]: super::made::Made::reads_first_target_alone
pub(super) const ASKED_AGAIN: usize = 1 << (usize::BITS - 1);

/// The workers of its pair a call is held to ahead of its first ask: at
/// the places its request's number reached (`target::pair`, and an
/// encode request's pair by `target::encode`), or the workers its
/// route's rule takes of both lists (`pair::Ahead`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Named {
    /// Neither worker: the call of a request that names no worker and is
    /// held to none by its rule, of a single request, and of a pair that
    /// names its decode alone ([`Call::named_decode`]).
    #[default]
    Neither,
    /// Its prefill alone: the decode is each decision's pick. The pair is
    /// held to that worker's place, and its call asks again as any pair's
    /// does. Where the route's rule then takes no worker of a list, the
    /// call's shed names that list's side, the named prefill's first
    /// (`pair::again`).
    Prefill,
    /// Both workers. Such a pair stands on one pair of places: a decision
    /// of it books the decode with its prefill under every document, and
    /// no ask follows one a side of the pair could not be sent to
    /// (`pair`). The workers a request names are that pair's, so no
    /// later decision moves them. An encode request's call asks again
    /// behind an encoder alone ([`Call::past_encoder`]), held to the same
    /// two workers.
    Both,
    /// The workers its route's rule takes of both lists: the call of a
    /// pair or of an encode request that names no worker, where a picker
    /// that may decide a side of its pair takes turns, whose rule was asked
    /// of each list ahead of its first ask and takes a worker of each
    /// (`pair::Ahead`). Every decision of such a call judges the rule's
    /// workers alone. So an ask's shed or wait answers the call: the
    /// routine behind an ask returns a shed as it is, and asks the rule
    /// of no list again behind a shed (`pair::again`).
    ByRule,
}

/// What one ask of a call hands on to the next.
///
/// A call is one placing call's own: made in it, and gone at its end. So
/// it may borrow of the list that call is lent, for `'l`: the places a
/// list's records lend it stand in no list of its own
/// ([`Self::admitted`]).
#[derive(Default)]
pub(super) struct Call<'l> {
    /// The workers the call's asks named that could not be sent to, each
    /// once, by the id the list's records name it by: a single request's
    /// targets, and each side of a pair's by its own. The next ask's
    /// decision excludes them ([`Constraints::excluded`]): the profile's
    /// `not-tried` filter passes them over while another worker remains.
    ///
    /// [`Constraints::excluded`]: crate::engine::view::Constraints::excluded
    pub(super) missed: Vec<WorkerId>,
    /// What the call's first making states of the prompt's blocks: their
    /// hashes, or their count alone where the making left the list to the
    /// lookup (`whole`) or no stage reads the list
    /// ([`Made::keyed_by_no_block`]). A prompt is hashed once a call at
    /// most, however many asks the call takes.
    ///
    /// [`Made::keyed_by_no_block`]: super::made::Made::keyed_by_no_block
    pub(super) hashes: OnceCell<PromptHashes>,
    /// The side of a pair that the call's last walk with no target could
    /// not send to, written by that walk ([`walk_naming_side`]): the
    /// decode side where a target of the walk lost its decode alone, its
    /// prefill being one that could be sent to, and the prefill side
    /// otherwise. A pair that names its worker and ends with no worker
    /// for its asks is shed on it ([`target`]).
    ///
    /// The order is that of the gateway's own pair selection, which asks
    /// the prefill first. Its hash policy reads the health of the worker
    /// at a named place once more at its pick, and one that is not
    /// healthy and eligible then is that policy's miss: the pair is
    /// declined for the prefill's role, and no decode is picked
    /// (`target_among` in
    /// `model_gateway/src/policies/consistent_hashing.rs`, and the prefill
    /// policy's decline in `pair_pass`,
    /// `model_gateway/src/routers/common/placement.rs`). Behind the
    /// prefill's pick that selection reads the pick's partners a second
    /// time: nobody open there is the decode's role, and so is a number
    /// that reaches none of them (`pair_pass`: its read of the pick's
    /// open partners, and the decode policy's decline behind it).
    ///
    /// `None` ahead of such a walk, and for the call of a single request
    /// and of an encode request that carries items: their walks write
    /// none.
    ///
    /// [`target`]: super::place::target
    /// [`walk_naming_side`]: super::place::walk_naming_side
    pub(super) unsent: Option<PairSide>,
    /// The prompt's whole list of block hashes, where the call's making
    /// left the list to the lookup that reads it ([`Made::hashed_whole`]):
    /// made where that lookup first asks, once a call, and `None` under a
    /// document that reads no block.
    ///
    /// [`Made::hashed_whole`]: super::made::Made::hashed_whole
    pub(super) whole: OnceCell<Option<PromptHashes>>,
    /// The asks of the call that took no target, and above their count
    /// the word that the call has asked again ([`ASKED_AGAIN`], set by
    /// [`Self::again`]). An ask behind the first decides the same
    /// request, and a request is judged against its admission once a
    /// call ([`first_ask`]). The count does not say it: a request that
    /// names its worker spends asks ahead of its one decision
    /// ([`target`]), and is judged at that one. The word stands in this
    /// field, which a call's start writes already: as a field of its own
    /// it cost every placing call one instruction, counted with
    /// Callgrind. A charged pick that kept nobody sets the word too
    /// (`behind_pick`). The field is a cell for the one that stands
    /// inside the decision's pass, which holds the call as its request
    /// lends it (`charged_then`).
    ///
    /// [`target`]: super::place::target
    /// [`first_ask`]: super::made::first_ask
    pub(super) spent: Cell<usize>,
    /// Whether the call's first ask may be named fewer targets than four:
    /// written by that ask's request, where a ring's walk is named its
    /// first target alone and where a rank may leave rows in front, down
    /// to one ([`Made::names_first_target_alone`]). Where that ask took no
    /// target and named fewer than four workers, it is none of the call's
    /// asks ([`Self::again`]): the call reaches no fewer workers than
    /// three asks of four do.
    ///
    /// [`Made::names_first_target_alone`]: super::made::Made::names_first_target_alone
    pub(super) alone: Cell<bool>,
    /// The places of the list whose worker the route's rule takes
    /// ([`PlaceRequest::admits`]), ascending, each once: from the first
    /// decision none of whose targets could be sent to
    /// (`hold_to_rule`), or from ahead of the first ask, as below. The
    /// call's asks behind them are held to them
    /// ([`Constraints::places`]). `None` until then, and for a
    /// request with no rule but one: a first attempt whose hard demand a
    /// worker of its list fails is held to the places of the workers that
    /// meet it, under the crate's own rotation, from ahead of the first
    /// ask (`held_to_demand`). For a request that names its worker they are
    /// that worker's one place, from ahead of the call's first ask
    /// ([`target`]), and the rule is not asked of the list again. Under a
    /// picker that takes turns, and under a scorer that orders by its
    /// rows, they stand from ahead of the first ask too,
    /// where the rule refuses a worker of the list and takes another
    /// (`hold_ahead`). A
    /// single request's alone: the places of a pair's two lists stand
    /// beside its later asks (`pair`).
    ///
    /// They are a list of the call's own, or one kind's places lent by the
    /// list's records where that kind alone meets a held request's demand
    /// ([`HeldPlaces`]): such a hold allocates nothing, copies no place
    /// and writes nothing of the list's.
    ///
    /// [`target`]: super::place::target
    /// [`Constraints::places`]: crate::engine::view::Constraints::places
    pub(super) admitted: Option<HeldPlaces<'l>>,
    /// Whether [`Self::admitted`] stands by the hold of the crate's own
    /// rotation, ahead of the call's first ask (`hold_ahead` for a rule's
    /// workers, `held_to_demand` for the ones that meet a demand). That
    /// ask's request is then picked among those places by the short path,
    /// where it is plain but for them ([`Made::held`]). Under a host's own
    /// picker that takes turns, and under a scorer that orders by its
    /// rows, the places stand the same and this mark
    /// does not: every ask of its call is a whole decision among them.
    ///
    /// [`Made::held`]: super::made::Made::held
    pub(super) held_by_rotation: bool,
    /// Whether the call's requests are made with no routing value and no
    /// client's value: a request that names its worker over a list none of
    /// whose workers can be sent to ([`target`]). The worker a request
    /// names outranks its routing value, so that value keeps no worker
    /// over a veto.
    ///
    /// [`target`]: super::place::target
    pub(super) unkeyed: bool,
    /// The workers of its pair the call is held to ([`Named`]): one word
    /// of four, written once. A pair that names its worker is held at the
    /// places its request's number reached, where its call is made
    /// ([`target`]). One that names none is held to the workers its
    /// route's rule takes of both lists, by the hold ahead of its first
    /// ask (`pair::Ahead`). A decode named alone is
    /// [`Self::named_decode`]'s to say.
    ///
    /// [`target`]: super::place::target
    pub(super) named: Named,
    /// Whether the call's last ask was given up for an encoder alone: a
    /// target's two sides could be sent to, and an item's encoder could
    /// not. An encode request's ask says it (`encode::ask`), and the call
    /// of a pair held on both sides reads it: the number names no encoder,
    /// so that call asks again past one, and what it answers for its
    /// encoders is no miss of the pair (`target::encode`).
    pub(super) past_encoder: bool,
    /// The number the call's pair names its decode by, where the decode's
    /// side alone reads the request's target source ([`target`]): the
    /// prefill is each decision's own pick, so each ask of the call states
    /// the number beside the decodes' places, and its decision counts it
    /// behind the prefill it picks ([`Constraints::target_worker`]). A text
    /// that is no number is stated as one that reaches no decode. `None`
    /// for every other call. Each of its decisions books the decode with
    /// its prefill under every document, as a pair held on both sides
    /// does: a decode asked again would count no number.
    ///
    /// [`target`]: super::place::target
    /// [`Constraints::target_worker`]: crate::engine::view::Constraints::target_worker
    pub(super) named_decode: Option<u32>,
    /// The instant of the call's first ask, or of what the call does
    /// ahead of it ([`Call::begin`]), for a request that states a budget:
    /// the budget is counted from it ([`Call::left`]). `None` for a
    /// request that states no budget: no clock is read for its budget.
    pub(super) began: Option<Instant>,
}

impl Call<'_> {
    /// Starts the count of the request's budget ahead of the call's first
    /// decision, for what the call does ahead of it: a rule asked of the
    /// list there spends the request's time (`hold_ahead`), and so does
    /// one asked of a pair's two lists (`pair::Ahead::of`), and the
    /// facts that find a ruled request's binding where its model names
    /// none (`hold_by_request`). The first decision is then given what is
    /// left ([`Self::left`]), and a second start keeps the first one's
    /// instant. No clock is read for a request that states no budget.
    pub(super) fn begin(&mut self, request: &PlaceRequest<'_>) {
        if request.budget_micros != 0 && self.began.is_none() {
            self.began = Some(Instant::now());
        }
    }

    /// What the call's next decision is given of the request's budget, in
    /// microseconds: all of it for the first decision, whose instant is
    /// kept, and the budget less the time since that instant for a later
    /// one, and for a first one behind a hold ([`Self::begin`]). A
    /// request that states no budget (`0`) is given none, and no clock is
    /// read for its budget.
    ///
    /// # Errors
    ///
    /// The shed of a request none of whose budget is left
    /// ([`ShedReason::Deadline`], under `budget`): no further decision is
    /// made.
    pub(super) fn left(&mut self, request: &PlaceRequest<'_>) -> Result<u32, Unplaced> {
        let budget = request.budget_micros;
        if budget == 0 {
            return Ok(0);
        }
        let Some(began) = self.began else {
            self.began = Some(Instant::now());
            return Ok(budget);
        };
        let spent = u32::try_from(began.elapsed().as_micros()).unwrap_or(u32::MAX);
        match budget.saturating_sub(spent) {
            0 => Err(Unplaced::Shed {
                reason: ShedReason::Deadline,
                emptied_by: BUDGET,
                retry_after_secs: 1,
                side: None,
            }),
            left => Ok(left),
        }
    }

    /// The count the call took for its request's estimated uncached tokens
    /// ([`Made::held_blocks`]), as the call's value of the prompt's hashes
    /// keeps it: zero where no statement of the request took one. A pair's
    /// ask reads it for the pair's lease (`pair::ask`), and so does an
    /// encode request's (`encode::ask`). Out of line and cold: a call under
    /// a document no binding of which matches by the estimate runs none of
    /// it.
    ///
    /// [`Made::held_blocks`]: super::made::Made::held_blocks
    #[cold]
    #[inline(never)]
    pub(super) fn held_taken(&self) -> u16 {
        let taken = self.hashes.get().and_then(PromptHashes::held_blocks);
        taken.unwrap_or(0)
    }

    /// What an ask answers where no target of its decision can be sent to:
    /// the answer of `ask`, the call's next ask, while the call has an ask
    /// left, and no worker for the request ([`Unplaced::NoWorkers`]) behind
    /// its last: [`ASKS`] asks a call. The next ask answers in this one's
    /// place, and a request whose first ask takes a target pays for no
    /// other.
    ///
    /// A first ask that was named fewer than four targets under its
    /// request's word ([`Self::alone`]) is none of those asks: [`ASKS`]
    /// asks follow the workers it named, a ring's first or the one to
    /// three a rank left in front. That is one ask more, and fifteen
    /// workers a call at most. Where the walk so named left its request
    /// to the whole decision, or a rank left four rows in front or none,
    /// that decision named four, and the ask is one of the call's. A
    /// whole decision that named fewer than four workers, every row it
    /// had, is none of them either: the asks behind it have no other
    /// worker to name.
    #[cold]
    pub(super) fn again<'a>(
        &mut self,
        ask: impl FnOnce(&mut Self) -> Result<Placement<'a>, Unplaced>,
    ) -> Result<Placement<'a>, Unplaced> {
        // Behind its first ask a call has missed the targets that ask
        // named, and no other worker.
        if self.spent.get() == 0 && self.missed.len() >= MAX_TARGETS {
            self.alone.set(false);
        }
        let spent = self.spent.get() + 1;
        self.spent.set(spent);
        if (spent & !ASKED_AGAIN) < ASKS + usize::from(self.alone.get()) {
            self.spent.set(spent | ASKED_AGAIN);
            ask(self)
        } else {
            Err(Unplaced::NoWorkers)
        }
    }
}
