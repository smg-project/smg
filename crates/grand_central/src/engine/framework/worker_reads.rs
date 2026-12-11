//! What a request reads of its model's workers, by profile.
//!
//! Over a large pool the engine decides many requests without a pass over
//! every worker, and only where each stage of the request's profile says
//! that it may. [`Engine::worker_reads`] says which of the two a request
//! takes: one row for each profile at each place a binding names it for,
//! and one more for a profile that costs a served controller a step. A row
//! that says "every worker" names what causes the pass, a stage by its name
//! in the profile and the method it answers by, and what would spare it.
//!
//! What a profile's stages allow is the engine's own word of the profile,
//! read once at its build: its marks ([`Marks`]), how far one pick decides
//! a place ([`Engine::one_pick`]), a binding's labels and a pair binding's
//! one byte. Three of those words are "no stage says no". The test behind
//! each stands here, as the first stage that says no
//! ([`Profile::off_the_draw`], [`Profile::off_the_ring`],
//! [`Profile::by_reports`]): the build reads that there is none, and a row
//! names the stage.
//!
//! One thing is read here beside its other reader. A pair's draws ask of
//! the document that no profile reads listed workers or a signal's cells,
//! and the engine keeps no word of that. The call that places a pair in a
//! host's own process asks it at a request, and [`Engine::pair_whole`]
//! reads the same needs: a case at that call holds the two to one answer.
//!
//! A row speaks of a request that its host holds to no part of its list
//! and that no sessions rule pins, at a place whose binding names the
//! profile as its own. A profile that a binding names as its shadow or its
//! canary alone has no row: the step that a stage of a canary's profile
//! costs a served controller is said by none. A request of another phase
//! that a `single` binding decides has no row either: the call that places
//! a request in a host's own process asks a single request's place alone,
//! so no row of such a request could be held to that call.

use std::fmt;

use super::{
    alone::{InTheWay, Named, OnePick},
    Engine, Marks, Plan, Profile, WeightedScorer, DRAW_FROM,
};
#[cfg(feature = "in-process")]
use super::{DrawnPair, DRAWS_BY_ITS_TEST, WRITTEN_PAIR_FROM};
use crate::engine::view::Phase;
#[cfg(feature = "in-process")]
use crate::tracking::lease::EventSet;

/// A stage of a profile, by its kind and its name there. `{:#}` writes it
/// at the head of a sentence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    Filter(&'static str),
    Scorer(&'static str),
    Picker(&'static str),
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let the = if f.alternate() { "The" } else { "the" };
        match self {
            Self::Filter(name) => write!(f, "{the} filter `{name}`"),
            Self::Scorer(name) => write!(f, "{the} scorer `{name}`"),
            Self::Picker(name) => write!(f, "{the} picker `{name}`"),
        }
    }
}

impl Stage {
    /// The trait that a stage of this kind answers by, as a row names a
    /// method of it.
    const fn kind(self) -> &'static str {
        match self {
            Self::Filter(_) => "Filter",
            Self::Scorer(_) => "Scorer",
            Self::Picker(_) => "Picker",
        }
    }
}

/// A stage that keeps its profile off one of the engine's shorter roads,
/// and the answer it keeps it off by. It prints as a row's clause of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kept {
    stage: Stage,
    by: By,
}

/// The answer of a stage that closes one of the engine's shorter roads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum By {
    /// `Filter::row_wise` or `Scorer::row_wise` answers no, its default.
    RowWise,
    /// `Scorer::weighs_every_holder` answers yes.
    EveryHolder,
    /// `Picker::takes_best` answers no, its default.
    TakesBest,
}

impl fmt::Display for Kept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.stage.fmt(f)?;
        f.write_str(match (self.by, self.stage) {
            (By::RowWise, Stage::Filter(_)) => {
                " does not say that it keeps or drops a worker by that worker alone \
                 (its `Filter::row_wise` answers no, the default)"
            }
            (By::RowWise, Stage::Scorer(_) | Stage::Picker(_)) => {
                " does not say that it scores a worker from that worker alone \
                 (its `Scorer::row_wise` answers no, the default)"
            }
            (By::EveryHolder, _) => {
                " weighs every worker that holds a request's prefix \
                 (its `Scorer::weighs_every_holder` answers yes)"
            }
            (By::TakesBest, _) => {
                " does not say that it takes the best scores of every worker \
                 (its `Picker::takes_best` answers no, the default)"
            }
        })
    }
}

impl Profile {
    /// The first stage that keeps a picker that draws first off its draw
    /// ([`super::draws_first`]): a filter or a scorer that does not answer
    /// row by row, else a scorer that weighs every holder under a picker
    /// the rows named do not join. `None` where every stage lets such a
    /// picker draw.
    pub(super) fn off_the_draw(&self) -> Option<Kept> {
        let by = By::RowWise;
        if let Some(filter) = self.filters.iter().find(|filter| !filter.row_wise()) {
            let stage = Stage::Filter(filter.name());
            return Some(Kept { stage, by });
        }
        let mut scorers = self.scorers.iter();
        if let Some(scorer) = scorers.find(|stage| !stage.scorer.row_wise()) {
            let stage = Stage::Scorer(scorer.scorer.name());
            return Some(Kept { stage, by });
        }
        if self.picker.joined_by_named() {
            return None;
        }
        let mut scorers = self.scorers.iter();
        let weighs = scorers.find(|stage| stage.scorer.weighs_every_holder())?;
        Some(Kept {
            stage: Stage::Scorer(weighs.scorer.name()),
            by: By::EveryHolder,
        })
    }

    /// The first stage that keeps a profile's one scorer from placing a
    /// keyed request by itself ([`Marks::OWNS`]): a filter that does not
    /// answer row by row, else the picker where it does not take the best
    /// scores of every row. `None` where no stage does.
    pub(super) fn off_the_ring(&self) -> Option<Kept> {
        if let Some(filter) = self.filters.iter().find(|filter| !filter.row_wise()) {
            return Some(Kept {
                stage: Stage::Filter(filter.name()),
                by: By::RowWise,
            });
        }
        (!self.picker.takes_best()).then(|| Kept {
            stage: Stage::Picker(self.picker.name()),
            by: By::TakesBest,
        })
    }

    /// The first stage that may refuse a request by a report of leases
    /// ([`super::Filter::refuses_by_reports`]): a filter, else a scorer,
    /// else the picker. `None` where no stage may.
    pub(super) fn by_reports(&self) -> Option<Stage> {
        let mut filters = self.filters.iter();
        if let Some(filter) = filters.find(|filter| filter.refuses_by_reports()) {
            return Some(Stage::Filter(filter.name()));
        }
        let mut scorers = self.scorers.iter();
        if let Some(scorer) = scorers.find(|stage| stage.scorer.refuses_by_reports()) {
            return Some(Stage::Scorer(scorer.scorer.name()));
        }
        let picker = &self.picker;
        picker
            .refuses_by_reports()
            .then(|| Stage::Picker(picker.name()))
    }

    /// The first stage that holds a decision scope to open
    /// ([`super::Filter::scope`]): a filter, else a scorer, else the
    /// picker. `None` where no stage holds one ([`Profile::scoped`]).
    fn scoped_by(&self) -> Option<Stage> {
        let mut filters = self.filters.iter();
        if let Some(filter) = filters.find(|filter| filter.scope().is_some()) {
            return Some(Stage::Filter(filter.name()));
        }
        let mut scorers = self.scorers.iter();
        if let Some(scorer) = scorers.find(|stage| stage.scorer.scope().is_some()) {
            return Some(Stage::Scorer(scorer.scorer.name()));
        }
        let scoped = self.picker.scope().is_some();
        scoped.then(|| Stage::Picker(self.picker.name()))
    }

    /// The first scorer that reads who holds a request's prefix, by name:
    /// one that declares the affinity column
    /// ([`Needs::affinity`](crate::document::spec::Needs::affinity)), as
    /// `prefix-affinity` does. `None` where no scorer does.
    fn scores_holders(&self) -> Option<&'static str> {
        let mut scorers = self.scorers.iter();
        let reads = scorers.find(|stage| stage.scorer.needs().affinity);
        reads.map(|stage| stage.scorer.name())
    }
}

/// The road of a single decision under a profile, by the profile's marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Road {
    /// The picker draws for every request ([`Marks::DRAWS_FIRST`] alone).
    Draws,
    /// The picker draws for a request that is handed the rows its host
    /// names, which join the draw ([`Marks::JOINED`]). `sampled` where it
    /// draws within its sample alone ([`Marks::EVERY_HOLDER`]).
    Named { sampled: bool },
    /// The profile's one scorer, by name, places a keyed request by itself
    /// ([`Marks::OWNS`]).
    Ring(&'static str),
    /// The whole pass, and what causes it.
    Whole(Cause),
}

/// What causes a profile's pass over every worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cause {
    /// The picker leaves the placement to its binding's sessions rule.
    Assigned,
    /// A stage holds a decision scope: it is opened over every row, ahead
    /// of whatever the profile's other stages allow, and a host that
    /// writes its rows writes every one.
    Scoped(Stage),
    /// The picker draws first and is none of the crate's own: the engine
    /// over a host's worker lists asks no draw of it ahead of its records
    /// (`Engine::drawn_for`), and writes every one. Its scorer places no
    /// keyed request by itself ([`Marks::OWNS`]).
    OwnDraw,
    /// The picker draws beside the rows its host names, and the profile is
    /// named none ([`Profile::named_cap`]).
    NamedNone,
    /// A stage keeps the profile's one scorer, which is named, from
    /// placing a keyed request by itself.
    OffTheRing(&'static str, Kept),
    /// A stage keeps a picker that draws first off its draw.
    OffTheDraw(Kept),
    /// A second scorer stands beside one that places a keyed request by
    /// itself as a profile's one scorer: the two, by name.
    BesideTheRing(&'static str, &'static str),
    /// The picker draws nothing first. Beside it, the first stage that
    /// would keep a picker that does off its draw.
    Picker(Option<Kept>),
}

/// A row's first words for a pass over every worker.
const EVERY: &str = "every worker.";

/// A row's last words for a pass whose scorers are asked by rank
/// ([`Marks::RANKED`]).
const BY_RANK: &str = "Where each worker holds a load report its scorers are asked by rank: a \
                       later scorer scores only the workers that the ranks ahead of it leave in \
                       front.";

/// A row's first words for the pass over one side of a pair.
const EVERY_OF_A_SIDE: &str = "every worker of its side.";

impl Engine {
    /// What a request reads of its model's workers, by profile: whether it
    /// is decided without a pass over every worker, and where it is not,
    /// the stage that causes the pass.
    ///
    /// The answer prints as rows, one a line. There is one row for each
    /// profile at each place a binding names it for: a `single` request,
    /// each side of a pair, an `encode` request. Equal rows print once.
    /// One more row stands for a profile under which a served controller
    /// applies its gateways' late reports ahead of each decision.
    ///
    /// A row says what a request reads. A row of a pass then names its
    /// cause, a stage by its name in the profile and the method it answers
    /// by, and what would spare the pass. A stage's answer is read as it
    /// stands: one that keeps a default and one that answers the same read
    /// alike. A row of a draw says one thing more under a scorer that reads
    /// who holds a request's prefix: the scorer scores the workers drawn
    /// alone, a holder among them or none.
    ///
    /// A row speaks of a request that its host holds to no part of its
    /// list and that no sessions rule pins, decided by the engine over a
    /// host's worker lists. A host that hands the engine rows of its own
    /// and lists no engines beside them has a keyed request of a hash
    /// ring's profile decided over every row. No row says what a binding's
    /// admission reads ahead of a decision.
    ///
    /// The rows are read off the engine as built: no stage is asked at a
    /// request for them. A profile that a binding names as its shadow or
    /// its canary alone has no row: the step that a stage of a canary's
    /// profile costs a served controller is said by none. A request of
    /// another phase that a `single` binding decides has no row either.
    #[must_use]
    pub fn worker_reads(&self) -> WorkerReads<'_> {
        WorkerReads(self)
    }

    /// The marks of the profile at `index`: none for a position past the
    /// document's profiles.
    fn marks_at(&self, index: u16) -> Marks {
        let marks = self.marks.get(usize::from(index));
        marks.copied().unwrap_or_default()
    }

    /// The road of a single decision under `profile`, which stands at
    /// `index`: what its marks say, and for the whole pass its cause.
    fn road(&self, index: u16, profile: &Profile) -> Road {
        let marks = self.marks_at(index);
        if marks.by_assignment() {
            return Road::Whole(Cause::Assigned);
        }
        // A scope is opened over every worker of a list, ahead of whatever
        // the profile's other stages allow.
        if let Some(stage) = profile.scoped_by() {
            return Road::Whole(Cause::Scoped(stage));
        }
        // The engine over a host's worker lists asks a draw ahead of the
        // records that it writes only of the crate's own pickers, whose
        // draw reads a row through the test it is handed alone
        // (`Engine::drawn_for`): a host's own picker that draws first is
        // handed every record written. No other build writes a record. A
        // profile whose one scorer places a keyed request by itself keeps
        // the row of its ring.
        #[cfg(feature = "in-process")]
        let own = {
            let picker = &profile.picker;
            picker.draws_first() && !DRAWS_BY_ITS_TEST.contains(&picker.name())
        };
        #[cfg(not(feature = "in-process"))]
        let own = false;
        let owning = |stage: &&WeightedScorer| stage.scorer.owns();
        let ring = profile.scorers.iter().find(owning);
        let ring = ring.map(|stage| stage.scorer.name());
        if own && !marks.owns() {
            // A sole ring that the picker keeps off is spared by a picker
            // that takes the best scores, not by one that draws.
            let sole_ring = ring.filter(|_| profile.scorers.len() == 1);
            let kept = sole_ring.zip(profile.off_the_ring());
            let cause = kept.map_or(Cause::OwnDraw, |(ring, kept)| Cause::OffTheRing(ring, kept));
            return Road::Whole(cause);
        }
        let ahead = marks.ahead();
        if ahead == Marks::DRAWS_FIRST {
            return Road::Draws;
        }
        if ahead & (Marks::JOINED | Marks::EVERY_HOLDER) != 0 {
            return if profile.named_cap() == 0 {
                Road::Whole(Cause::NamedNone)
            } else {
                Road::Named {
                    sampled: ahead & Marks::EVERY_HOLDER != 0,
                }
            };
        }
        if let (Some(ring), [_]) = (ring, &profile.scorers[..]) {
            if marks.owns() {
                return Road::Ring(ring);
            }
            if let Some(kept) = profile.off_the_ring() {
                return Road::Whole(Cause::OffTheRing(ring, kept));
            }
        }
        let kept = profile.off_the_draw();
        match (kept, ring) {
            (Some(kept), _) if profile.picker.draws_first() => Road::Whole(Cause::OffTheDraw(kept)),
            (_, Some(ring)) if profile.scorers.len() > 1 => {
                let beside = |stage: &&WeightedScorer| !stage.scorer.owns();
                let beside = profile.scorers.iter().find(beside);
                let beside = beside.map_or(ring, |stage| stage.scorer.name());
                Road::Whole(Cause::BesideTheRing(ring, beside))
            }
            _ => Road::Whole(Cause::Picker(kept)),
        }
    }

    /// What a `single` request reads at `place`, whose binding plans
    /// single requests.
    fn single_reads(&self, place: Named<'_>) -> String {
        let profile = place.profile;
        let picker = profile.picker.name();
        // The call that places a request in a host's own process asks a
        // single request's place its one pick (`Engine::alone_for`), and
        // no other build of the engine holds that call. A caller that
        // holds every rule of a placement itself asks any place whose
        // every request one pick decides (`Engine::place_for`).
        let asked = cfg!(feature = "in-process");
        // That call charges a request and then picks only under an
        // admission that states no limit of tokens, and in a document that
        // keeps no sample: a request that such a limit charges is made, and
        // takes its whole decision. It picks a labelled place only in a
        // document that takes no word on a lease and keeps no sample, and
        // names its workers by one byte: the request of a mask past the
        // 256th of a document is made too (`Engine::alone_for`,
        // `Engine::labelled_for`, `InForce::leases_or_samples`).
        #[cfg(feature = "in-process")]
        let (charged, cut) = {
            let samples = self.explain_sample() != 0;
            let leases = self.hears_untrued().intersects(EventSet::LEASE);
            let one_byte = u8::try_from(self.mask_place(self.labels_at(place.at))).is_ok();
            (
                !self.trues_at(place.at) && !samples,
                !leases && !samples && one_byte,
            )
        };
        #[cfg(not(feature = "in-process"))]
        let (charged, cut) = (false, false);
        let mut no_ring_key = false;
        match self.one_pick(place) {
            OnePick::Every => return one_pick(picker),
            OnePick::Charged(_) if charged => return one_pick(picker),
            OnePick::Labelled(InTheWay::Admission) if !charged => {}
            OnePick::Labelled(_) if asked && cut => {
                return format!(
                    "one pick of the picker `{picker}` among the workers that carry its \
                     binding's labels, with no pass over every worker."
                );
            }
            OnePick::NoKey(_) | OnePick::NoKeyByPicker(_) if asked => {
                return "one pick for a request that states no session key, with no pass over \
                        every worker. Its binding's sessions rule places a request that states \
                        one."
                    .to_owned();
            }
            OnePick::NoRingKey(_) if asked => no_ring_key = true,
            _ => {}
        }
        let road = self.road(place.index, profile);
        // A request held to the workers that carry its binding's labels is
        // decided by no draw, and no scorer places it by itself.
        if self.labels_at(place.at) != 0 && !matches!(road, Road::Whole(_)) {
            return "every worker that carries its binding's labels (`labels`): a request \
                    held to those workers takes a pass over them, whatever its stages say. \
                    Under a binding that lists no label, this profile's stages spare the pass."
                .to_owned();
        }
        match road {
            Road::Draws => {
                let draws = format!(
                    "the workers that the picker `{picker}` draws, in a list of {DRAW_FROM} \
                     workers or more: each filter and scorer of the profile reads a worker by \
                     that worker alone."
                );
                // The workers that a host lists for a request join no draw
                // of such a picker: a scorer that reads who holds the
                // request's prefix is handed the workers drawn, a holder
                // among them or none.
                match profile.scores_holders() {
                    Some(scorer) => format!(
                        "{draws} The scorer `{scorer}` then scores only the workers drawn: a \
                         request returns to a worker that holds its prefix only where the draw \
                         lands on one. Under `best` with a `sample` the holders join the draw."
                    ),
                    None => draws,
                }
            }
            Road::Named { sampled } => {
                let longer = if sampled {
                    ", or one longer than the picker's sample,"
                } else {
                    ""
                };
                format!(
                    "the workers that the picker `{picker}` draws and the workers that its \
                     host lists for the request, in a list of {DRAW_FROM} workers or more that \
                     the picker draws over. The host lists the workers that hold the request's \
                     prefix: a request handed no such list{longer} reads every worker."
                )
            }
            Road::Ring(ring) => {
                let unkeyed = if no_ring_key {
                    "takes one pick"
                } else {
                    "reads every worker"
                };
                format!(
                    "the worker that the hash ring names, for a request with a routing key: \
                     the scorer `{ring}` places it by itself, with no pass over every worker. \
                     A request with no key {unkeyed}."
                )
            }
            Road::Whole(cause) => {
                let pass = whole(profile, cause, EVERY, false);
                if self.marks_at(place.index).ranked() {
                    format!("{pass} {BY_RANK}")
                } else {
                    pass
                }
            }
        }
    }

    /// What a request reads of one side of its pair, where `place` is that
    /// side of a binding that plans a pair.
    fn side_reads(&self, place: Named<'_>) -> String {
        let profile = place.profile;
        let picker = profile.picker.name();
        let decided_whole = match self.pair_whole(place.at) {
            Ok(from) => {
                return format!(
                    "the workers that the picker `{picker}` draws, in lists of {from} workers \
                     or more: its pair's other side draws too."
                );
            }
            Err(decided_whole) => decided_whole,
        };
        let every = EVERY_OF_A_SIDE;
        let both = "A pair is decided by its sides' draws only where each side's picker draws \
                    for every request";
        let own = self.road(place.index, profile);
        if let Road::Whole(cause) = own {
            return whole(profile, cause, every, true);
        }
        if own != Road::Draws {
            return format!("{every} {both}, and the picker `{picker}` does not.");
        }
        let binding = place.binding;
        let decode = binding.decode_profile.unwrap_or(binding.profile);
        let (side, at) = match place.phase {
            Phase::Prefill => ("decode", decode),
            Phase::Single | Phase::Decode | Phase::Encode => ("prefill", binding.profile),
        };
        let other = self.profiles.get(usize::from(at));
        match other {
            Some(other) if self.road(at, other) != Road::Draws => format!(
                "{every} {both}, and its pair's {side} side, under the profile `{}`, does not.",
                other.name
            ),
            _ => format!("{every} {decided_whole}"),
        }
    }

    /// The floor of rows from which each side of the pair of the binding at
    /// `at` is asked by its draw: the binding's own byte says that its
    /// sides may ([`super::Entry::pair_drawn`]), and the document's needs
    /// that a pair's request carries nothing but its two lists. Else why
    /// the pair is decided whole, as a row says it.
    ///
    /// The call that places a pair in a host's own process asks the same
    /// words of the document ahead of a pair's draws.
    #[cfg(feature = "in-process")]
    fn pair_whole(&self, at: u32) -> Result<usize, &'static str> {
        let entry = self.bindings.get(at as usize);
        let drawn = entry.is_some_and(|entry| entry.pair_drawn != DrawnPair::No);
        let reads = |phase| self.needs_for_phase(phase).affinity;
        let lists = reads(Phase::Prefill) || reads(Phase::Decode) || self.needs().signal_cells;
        match entry {
            Some(_) if drawn && !lists => Ok(WRITTEN_PAIR_FROM),
            Some(_) if drawn => Err(
                "A profile of this spec reads the workers that a host lists for a request, or \
                 a signal's cells, and a pair of such a spec is decided over its two lists \
                 whole.",
            ),
            Some(entry) if entry.labels != 0 => Err(
                "Its binding lists labels (`labels`), and a pair held to the workers \
                 that carry them is decided by no draw.",
            ),
            Some(entry) if entry.canary.is_some() => Err(
                "Its binding names a canary, and a pair that a second profile may decide is \
                 asked by no draw.",
            ),
            _ => Err(
                "A pair is decided by its sides' draws where both sides pick of two, as \
                 `power-of-two` does, or both pick by `random` or `passthrough` with no \
                 scorer, under stock filters alone.",
            ),
        }
    }

    /// No build without the engine over worker lists asks a pair by its
    /// sides' draws.
    #[cfg(not(feature = "in-process"))]
    #[expect(
        clippy::unused_self,
        reason = "the form of the build that draws a pair"
    )]
    const fn pair_whole(&self, _: u32) -> Result<usize, &'static str> {
        Err("This build of the engine decides every pair over its two lists whole.")
    }

    /// What a request of `place` reads, as a row's words behind its label.
    fn reads_at(&self, place: Named<'_>) -> String {
        match (place.binding.plan, place.phase) {
            (Plan::Single, _) => self.single_reads(place),
            (Plan::Epd { .. }, Phase::Encode) => {
                "every encoder: each item of an encode request is decided by a pass of its \
                 own, and none by a draw."
                    .to_owned()
            }
            (Plan::PdPair | Plan::Epd { .. }, _) => self.side_reads(place),
        }
    }

    /// The rows of [`Self::worker_reads`], in the document's order of its
    /// profiles and, under a profile, of the bindings that name it.
    fn reads_rows(&self) -> Vec<String> {
        let mut rows: Vec<String> = Vec::new();
        for (index, profile) in (0_u16..).zip(&self.profiles) {
            let name = &profile.name;
            let from = rows.len();
            let mut named = false;
            for place in self.places().filter(|place| place.index == index) {
                named = true;
                // A `single` binding has a row for its single request
                // alone: the call that places a request in a host's own
                // process asks no place of another phase under it.
                if place.binding.plan == Plan::Single && place.phase != Phase::Single {
                    continue;
                }
                let phase = place.phase.name();
                let row = format!("{name}, {phase}: {}", self.reads_at(place));
                if !rows[from..].contains(&row) {
                    rows.push(row);
                }
            }
            // A profile that no binding names as its own decides at no
            // place: it has no row, a served controller's among them.
            if !named {
                continue;
            }
            if let Some(stage) = profile.by_reports() {
                let method = stage.kind();
                rows.push(format!(
                    "{name}, on a served controller: the controller applies its gateways' late \
                     reports ahead of each decision. {stage:#} does not say that it refuses by \
                     nothing its gateways report (its `{method}::refuses_by_reports` answers \
                     yes, the default). Once every stage answers no, the controller skips that \
                     step."
                ));
            }
        }
        rows
    }
}

/// A row's words for a place that one pick of `picker` decides.
fn one_pick(picker: &str) -> String {
    format!(
        "one pick of the picker `{picker}`, with no pass over every worker: no scorer of the \
         profile orders the workers of such a request."
    )
}

/// A row's words for a pass over every worker under `profile`, behind its
/// first words `every`: the pass's `cause`, and what would spare it. `side`
/// says that the pass is over one side of a pair, which a draw decides only
/// where its pair's other side draws too.
fn whole(profile: &Profile, cause: Cause, every: &str, side: bool) -> String {
    let picker = profile.picker.name();
    // What a request reads where the profile's own picker draws, and where
    // another picker does.
    let (spared, drawn) = if side {
        let decided = "its side can be decided by its picker's draw";
        (decided.to_owned(), decided)
    } else {
        (
            format!("a request reads only the workers that the picker `{picker}` draws"),
            "a request reads only the workers drawn",
        )
    };
    match cause {
        Cause::Assigned => format!(
            "{every} The picker `{picker}` leaves the placement to its binding's sessions rule, \
             whose assignment places a request among the workers that the filters keep."
        ),
        // The two rows of a host's own stage say what must change, and
        // promise nothing of the profile's other stages.
        Cause::Scoped(stage) => format!(
            "{every} {stage:#} holds a decision scope (its `{}::scope` answers one), and a \
             scope is opened over every worker of the list. A request reads fewer workers \
             only once no stage of the profile holds a scope.",
            stage.kind()
        ),
        Cause::OwnDraw => format!(
            "{every} The picker `{picker}` draws first (its `Picker::draws_first` answers \
             yes), but it is none of the crate's own pickers: in a host's own process it is \
             handed every worker of the list. A request reads fewer workers only under one of \
             the crate's own pickers that draw first, as `power-of-two` does."
        ),
        Cause::NamedNone => format!(
            "{every} The picker `{picker}` draws only beside the workers that its host lists \
             for a request, and its host lists none for this profile. Where a stage of the \
             profile reads such a list, as `prefix-affinity` does, a request reads only the \
             workers drawn and listed."
        ),
        Cause::OffTheRing(ring, kept) => format!(
            "{every} The scorer `{ring}` places a request with a routing key by itself as its \
             profile's one scorer, but {kept}. Once each filter and the picker say so, as the \
             picker `best` does, such a request takes no pass over every worker."
        ),
        Cause::OffTheDraw(kept) if kept.by == By::EveryHolder => format!(
            "{every} {kept:#}, and the picker `{picker}` hands a scorer only the workers that \
             it draws. Once no scorer does, {spared}."
        ),
        Cause::OffTheDraw(kept) => format!(
            "{every} {kept:#}. Once every filter and scorer of the profile says so, {spared}."
        ),
        Cause::BesideTheRing(ring, beside) => format!(
            "{every} The scorer `{ring}` places a request with a routing key by itself only as \
             its profile's one scorer: the scorer `{beside}` beside it ends that, whatever its \
             method answers."
        ),
        Cause::Picker(kept) => {
            let kind = if profile.picker.takes_best() {
                format!(
                    "The picker `{picker}` takes the best scores of every worker that the \
                     filters keep: it does not draw first."
                )
            } else {
                format!(
                    "The picker `{picker}` does not draw first (its `Picker::draws_first` \
                     answers no, the default): it is handed every worker that the filters keep."
                )
            };
            match kept {
                // The workers that a host lists join the draw of a picker
                // that says so, and its scorers are then handed every
                // holder. No such draw decides a pair's side.
                Some(kept) if kept.by == By::EveryHolder && !side => format!(
                    "{every} {kind} A picker that draws first spares the pass only where the \
                     workers that its host lists join its draw, as `best` with a `sample` does: \
                     {kept}."
                ),
                Some(kept) => format!(
                    "{every} {kind} A picker that draws first would not spare the pass either: \
                     {kept}."
                ),
                None => format!(
                    "{every} {kind} Each filter and scorer of the profile reads a worker by \
                     that worker alone: under a picker that draws first, as `power-of-two` \
                     does, {drawn}."
                ),
            }
        }
    }
}

/// What a request reads of its model's workers, by profile
/// ([`Engine::worker_reads`]). It prints as rows, one a line, each a list
/// item: `- <profile>, <place>: <what a request reads>`.
#[derive(Clone, Copy, Debug)]
pub struct WorkerReads<'a>(&'a Engine);

impl fmt::Display for WorkerReads<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows = self.0.reads_rows();
        for (at, row) in rows.iter().enumerate() {
            let end = if at + 1 == rows.len() { "" } else { "\n" };
            write!(f, "- {row}{end}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/worker_reads/tests.rs"]
mod tests;
