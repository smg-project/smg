//! What a request reads of its model's workers, by profile.
//!
//! The engine build and the rows ask the same three questions. The build needs only
//! whether a stage blocks a draw or a ring walk, or may refuse by a late report.
//! A row needs the first such stage and the method that decided it.
//!
//! The gateway can rule out a shortcut before a profile runs. Check the
//! document and binding first, then say which stage requires a full pass.

use std::fmt;

use super::{
    alone::{Named, OnePick},
    Engine, Marks, Plan, Profile, DRAW_FROM,
};
#[cfg(feature = "in-process")]
use super::{DrawnPair, DRAWS_BY_ITS_TEST, SHADOWS, WRITTEN_PAIR_FROM};
use crate::engine::view::Phase;

/// Use `{:#}` at the start of a sentence.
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
    const fn kind(self) -> &'static str {
        match self {
            Self::Filter(_) => "Filter",
            Self::Scorer(_) => "Scorer",
            Self::Picker(_) => "Picker",
        }
    }
}

/// The first stage that blocks a shortcut and the answer it gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kept {
    stage: Stage,
    by: By,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum By {
    RowWise,
    EveryHolder,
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
    /// A scorer that weighs every holder needs a draw that includes the host's list.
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

    /// A ring walk asks filters one worker at a time and relies on the picker taking the best scores.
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

    /// First stage that may refuse a request based on a lease report, in decision order.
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

    /// A scorer requests the affinity column to learn which workers hold the prefix.
    fn scores_holders(&self) -> Option<&'static str> {
        let mut scorers = self.scorers.iter();
        let reads = scorers.find(|stage| stage.scorer.needs().affinity);
        reads.map(|stage| stage.scorer.name())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Road {
    Draws,
    /// The host's list joins the draw. A sampled draw cannot take a list larger than its sample.
    Named {
        sampled: bool,
    },
    Ring(&'static str),
    Whole(Cause),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cause {
    Assigned,
    Scoped(Stage),
    OwnDraw(Option<Kept>),
    NamedNone,
    OffTheRing(&'static str, Kept),
    LabelledRing(&'static str),
    OffTheDraw(Kept),
    BesideTheRing(&'static str, &'static str),
    Picker(Option<Kept>),
}

const EVERY: &str = "every worker.";

const BY_RANK: &str = "Where each worker holds a load report its scorers are asked by rank: a \
                       later scorer scores only the workers that the ranks ahead of it leave in \
                       front.";

const EVERY_OF_A_SIDE: &str = "every worker of its side.";

#[derive(Clone, Copy, Default)]
struct SingleReads {
    charged: bool,
    picked_by_request: bool,
    draws_first: bool,
}

impl Engine {
    /// What a request reads of its model's workers under each profile.
    ///
    /// Assumes no view headers or routing key sources. For a gateway's view
    /// use `AppliedSpec::worker_reads` under the `in-process` feature.
    ///
    /// Each row describes a single request, a side of a pair or an encode request.
    /// Equal rows print once, in profile order and then binding order. When a stage
    /// requires a full pass, the row names the stage and what would spare the pass.
    /// A default and the same answer given explicitly read alike. A draw says
    /// whether a scorer that reads prefix holders sees only the workers drawn.
    ///
    /// A separate row names the first stage that makes a served controller apply
    /// late reports before each decision. Profiles named only as shadows or
    /// canaries have no rows, even when a canary costs the controller that step.
    ///
    /// The rows assume an unpinned request over the host's worker lists, with no
    /// further restriction by the host. They exclude admission reads before a
    /// decision. A host that supplies its own rows without listing engines reads
    /// every row for a keyed request under a hash ring.
    #[must_use]
    pub fn worker_reads(&self) -> WorkerReads {
        #[cfg(feature = "in-process")]
        {
            self.worker_reads_for_view(false, false, false)
        }
        #[cfg(not(feature = "in-process"))]
        {
            WorkerReads(self.reads_rows(SingleReads::default()))
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn worker_reads_for_view(
        &self,
        headers: bool,
        key_source: bool,
        target: bool,
    ) -> WorkerReads {
        let (picked_by_request, drawn_by_request) =
            self.pick_or_draw_by_request(headers, key_source);
        let draws_first =
            !target && self.asks_draw_first(self.owes_sends_alone(), key_source, drawn_by_request);
        let charged = self.explain_sample() == 0 && !self.asks_owing_first(target);
        WorkerReads(self.reads_rows(SingleReads {
            charged,
            picked_by_request,
            draws_first,
        }))
    }

    fn marks_at(&self, index: u16) -> Marks {
        let marks = self.marks.get(usize::from(index));
        marks.copied().unwrap_or_default()
    }

    fn road(&self, place: Named<'_>) -> Road {
        let profile = place.profile;
        let marks = self.marks_at(place.index);
        if marks.by_assignment() {
            return Road::Whole(Cause::Assigned);
        }
        // A scope opens over every worker before the other stages run.
        if let Some(stage) = profile.scoped_by() {
            return Road::Whole(Cause::Scoped(stage));
        }
        // Only the built-in pickers can draw before the host writes worker records.
        #[cfg(feature = "in-process")]
        let own = {
            let picker = &profile.picker;
            picker.draws_first() && !DRAWS_BY_ITS_TEST.contains(&picker.name())
        };
        #[cfg(not(feature = "in-process"))]
        let own = false;
        let ahead = if own { 0 } else { marks.ahead() };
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
        // Only a single request can walk the ring. A pair needs both sides to draw.
        let ring = if place.binding.plan == Plan::Single {
            let owning = profile.scorers.iter().find(|stage| stage.scorer.owns());
            owning.map(|stage| stage.scorer.name())
        } else {
            None
        };
        if let Some(ring) = ring {
            if self.labels_at(place.at) != 0 {
                return Road::Whole(Cause::LabelledRing(ring));
            }
            if marks.owns() {
                return Road::Ring(ring);
            }
            if let ([_], Some(kept)) = (&profile.scorers[..], profile.off_the_ring()) {
                return Road::Whole(Cause::OffTheRing(ring, kept));
            }
        }
        let kept = profile.off_the_draw();
        match (kept, ring) {
            _ if own => Road::Whole(Cause::OwnDraw(kept)),
            (Some(kept), _) if profile.picker.draws_first() => Road::Whole(Cause::OffTheDraw(kept)),
            (_, Some(ring)) if profile.scorers.len() > 1 => {
                let beside = profile.scorers.iter().find(|stage| !stage.scorer.owns());
                let beside = beside.map_or(ring, |stage| stage.scorer.name());
                Road::Whole(Cause::BesideTheRing(ring, beside))
            }
            _ => Road::Whole(Cause::Picker(kept)),
        }
    }

    fn single_reads(&self, place: Named<'_>, single: SingleReads) -> String {
        if self.shadowed(place) {
            return "every worker. The binding's shadow needs the full list before either profile runs."
                .to_owned();
        }
        if single.picked_by_request {
            return one_pick(place.profile.picker.name());
        }
        let by_model = || self.single_profile(place, single, true);
        if !self.matches_requests() {
            return by_model();
        }

        // The list cannot name a fallback by model when an earlier binding tests the request.
        let asks = self.asks_at(place.at);
        let mut model_alone = !asks;
        let mut matched = asks;
        let mut shadow = false;
        for other in self.places().filter(|other| other.phase == place.phase) {
            if other.at == place.at || !other.binding.shares_a_model(place.binding) {
                continue;
            }
            let earlier = other.at < place.at;
            let other_asks = self.asks_at(other.at);
            if earlier && !other_asks {
                continue;
            }
            if !earlier && !asks {
                break;
            }
            let all = other.binding.names_every_model_of(place.binding);
            if earlier {
                matched = true;
                model_alone &= !all;
            }
            if self.shadowed(other) {
                if all {
                    return "every worker. A binding for the same model names a shadow, so the \
                            gateway writes the full list before matching the request."
                        .to_owned();
                }
                shadow = true;
            }
            if !earlier && all && !other_asks {
                break;
            }
        }
        if !matched {
            return by_model();
        }
        let mut reads = self.single_profile(place, single, false);
        if model_alone {
            let direct = by_model();
            if direct != reads {
                reads = format!(
                    "{direct} This applies when the model alone selects the binding. \
                     When an earlier binding tests the request, the gateway reads {reads}"
                );
            }
        }
        if shadow {
            reads.push_str(" If a binding for the same model can run a shadow, the request reads every worker.");
        }
        reads
    }

    fn single_profile(&self, place: Named<'_>, single: SingleReads, by_model: bool) -> String {
        let profile = place.profile;
        let picker = profile.picker.name();
        // Only the in-process call asks for charged, labelled and keyless picks.
        // Other hosts can still ask for a place decided by one pick for every request.
        let asked = by_model && cfg!(feature = "in-process");
        #[cfg(feature = "in-process")]
        let single = if self.trues_at(place.at) {
            SingleReads::default()
        } else {
            single
        };
        let mut no_ring_key = false;
        match self.one_pick(place) {
            OnePick::Every if by_model => return one_pick(picker),
            OnePick::Charged(_) if by_model && single.charged => return one_pick(picker),
            #[cfg(feature = "in-process")]
            OnePick::Labelled(way)
                if by_model
                    && !self.leases_or_samples()
                    && self.labelled_mask(place.at, way).is_some() =>
            {
                return format!(
                    "one pick of the picker `{picker}` among the workers that carry its \
                     binding's labels, with no pass over every worker."
                );
            }
            OnePick::NoKey(_) | OnePick::NoKeyByPicker(_) if asked => {
                return self
                    .with_sessions(place, "one pick with no pass over every worker.".to_owned());
            }
            OnePick::NoRingKey(_) if asked => no_ring_key = true,
            _ => {}
        }
        let road = self.road(place);
        // A draw or ring walk would bypass the binding's labels.
        if self.labels_at(place.at) != 0 && !matches!(road, Road::Whole(_)) {
            return "every worker that carries its binding's labels (`labels`): a request \
                    held to those workers takes a pass over them, whatever its stages say. \
                    Under a binding that lists no label, this profile's stages spare the pass."
                .to_owned();
        }
        #[cfg(feature = "in-process")]
        let from = self.draw_from(usize::from(place.index));
        #[cfg(not(feature = "in-process"))]
        let from = DRAW_FROM;
        let reads = match road {
            Road::Draws => {
                let mut draws = format!(
                    "the workers that the picker `{picker}` draws, in a list of {from} \
                     workers or more: each filter and scorer of the profile reads a worker by \
                     that worker alone."
                );
                if from < DRAW_FROM {
                    draws = format!(
                        "{draws} Below {DRAW_FROM} workers the list must be ready and without ranks, \
                         and the request must have no session key."
                    );
                }
                if single.draws_first {
                    draws.push_str(" For a plain request the gateway can draw first from 2 ready workers without ranks.");
                }
                // The host's list cannot add holders to this draw.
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
                     host lists for the request, in a list of {from} workers or more that \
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
                let mut pass = whole(profile, cause, EVERY, false);
                if self.marks_at(place.index).ranked() {
                    pass.push(' ');
                    pass.push_str(BY_RANK);
                }
                // A different picker can spare a pass only outside the sessions rule.
                if matches!(
                    cause,
                    Cause::Assigned | Cause::Scoped(_) | Cause::LabelledRing(_)
                ) {
                    return pass;
                }
                pass
            }
        };
        self.with_sessions(place, reads)
    }

    fn with_sessions(&self, place: Named<'_>, reads: String) -> String {
        let entry = &self.bindings[place.at as usize];
        if entry.binding.sessions.is_none() {
            return reads;
        }
        let unkeyed = format!("{reads} This applies to requests with no session key.");
        #[cfg(feature = "in-process")]
        {
            let at = usize::from(place.index);
            let from = self.draw_from(at);
            if from != usize::MAX && self.draws_new_key(entry, at) {
                return format!(
                    "{unkeyed} With a new session key the binding's sessions rule delegates to the \
                     list's turn, which can draw from {from} workers."
                );
            }
        }
        format!(
            "{unkeyed} A request with a new session key reads every worker under the \
             binding's sessions rule."
        )
    }

    #[cfg(feature = "in-process")]
    fn side_reads(&self, place: Named<'_>) -> String {
        let entry = &self.bindings[place.at as usize];
        let every = EVERY_OF_A_SIDE;
        // The gateway supplies shadow storage for every pair if any binding needs it.
        if self.seat_flags() & SHADOWS != 0 {
            return format!(
                "{every} A binding in this spec names a shadow, so every pair needs both lists in full."
            );
        }
        if entry.labels != 0 {
            return format!(
                "{every} The binding's labels (`labels`) restrict the pair to matching workers."
            );
        }
        if entry.canary.is_some() {
            return format!(
                "{every} The binding names a canary, so a second profile may decide the pair."
            );
        }
        let reads = |phase| self.needs_for_phase(phase).affinity;
        if reads(Phase::Prefill) || reads(Phase::Decode) || self.needs().signal_cells {
            return format!(
                "{every} A profile of this spec reads prefix holders or signal cells, \
                 so the gateway needs both lists in full."
            );
        }
        if entry.pair_drawn == DrawnPair::No {
            return self.side_without_draws(place);
        }
        let picker = place.profile.picker.name();
        let draws = format!(
            "the workers that the picker `{picker}` draws, in lists of {WRITTEN_PAIR_FROM} workers \
             or more: its pair's other side draws too."
        );
        if matches!(place.binding.plan, Plan::Epd { .. }) {
            format!(
                "{draws} This applies to requests without encode items. A request \
                 with encode items reads every worker of its side."
            )
        } else {
            draws
        }
    }

    #[cfg(feature = "in-process")]
    fn side_without_draws(&self, place: Named<'_>) -> String {
        let profile = place.profile;
        let picker = profile.picker.name();
        let every = EVERY_OF_A_SIDE;
        let both = "A pair is decided by its sides' draws only where each side's picker draws \
                    for every request";
        let own = self.road(place);
        if let Road::Whole(cause) = own {
            return whole(profile, cause, every, true);
        }
        if own != Road::Draws {
            return format!("{every} {both}, and the picker `{picker}` does not.");
        }
        let binding = place.binding;
        let decode = binding.decode_profile.unwrap_or(binding.profile);
        let (phase, index) = match place.phase {
            Phase::Prefill => (Phase::Decode, decode),
            Phase::Single | Phase::Decode | Phase::Encode => (Phase::Prefill, binding.profile),
        };
        if let Some(profile) = self.profiles.get(usize::from(index)) {
            let other = Named {
                phase,
                index,
                profile,
                ..place
            };
            if self.road(other) != Road::Draws {
                return format!(
                    "{every} {both}, and its pair's {} side, under the profile `{}`, does not.",
                    phase.name(),
                    profile.name
                );
            }
        }
        format!(
            "{every} A pair is decided by its sides' draws where both sides pick of two, as \
             `power-of-two` does, or both pick by `random` or `passthrough` with no \
             scorer, under stock filters alone."
        )
    }

    fn reads_at(&self, place: Named<'_>, single: SingleReads) -> String {
        match (place.binding.plan, place.phase) {
            (Plan::Single, _) => self.single_reads(place, single),
            (Plan::Epd { .. }, Phase::Encode) => {
                "every encoder for a request with encode items. Prepared input can group \
                 several items into a chunk. The first item of each chunk supplies its placement key."
                    .to_owned()
            }
            #[cfg(feature = "in-process")]
            (Plan::PdPair | Plan::Epd { .. }, _) => self.side_reads(place),
            #[cfg(not(feature = "in-process"))]
            (Plan::PdPair | Plan::Epd { .. }, _) => format!(
                "{EVERY_OF_A_SIDE} This build of the engine decides every pair over both full lists."
            ),
        }
    }

    fn reads_rows(&self, single: SingleReads) -> Vec<String> {
        let mut rows: Vec<String> = Vec::new();
        for (index, profile) in (0_u16..).zip(&self.profiles) {
            let name = &profile.name;
            let from = rows.len();
            let mut named = false;
            for place in self.places().filter(|place| place.index == index) {
                named = true;
                // The in-process call asks a single binding for its single phase alone.
                if place.binding.plan == Plan::Single && place.phase != Phase::Single {
                    continue;
                }
                let phase = place.phase.name();
                let row = format!("{name}, {phase}: {}", self.reads_at(place, single));
                if !rows[from..].contains(&row) {
                    rows.push(row);
                }
            }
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

fn one_pick(picker: &str) -> String {
    format!(
        "one pick of the picker `{picker}`, with no pass over every worker: no scorer of the \
         profile orders the workers of such a request."
    )
}

fn whole(profile: &Profile, cause: Cause, every: &str, side: bool) -> String {
    let picker = profile.picker.name();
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
        // A host's stage can block a draw even after the other stages change.
        Cause::Scoped(stage) => format!(
            "{every} {stage:#} holds a decision scope (its `{}::scope` answers one), and a \
             scope is opened over every worker of the list. A request reads fewer workers \
             only once no stage of the profile holds a scope.",
            stage.kind()
        ),
        Cause::OwnDraw(kept) => {
            let change = match kept {
                Some(kept) => {
                    format!("Changing the picker alone cannot enable a draw of two because {kept}.")
                }
                None => "A request reads fewer workers only under one of the crate's own pickers \
                         that draw first, as `power-of-two` does."
                    .to_owned(),
            };
            format!(
                "{every} The picker `{picker}` draws first (its `Picker::draws_first` answers \
                 yes), but it is none of the crate's own pickers: in a host's own process it is \
                 handed every worker of the list. {change}"
            )
        }
        Cause::NamedNone => format!(
            "{every} The picker `{picker}` draws only beside the workers that its host lists \
             for a request, and its host lists none for this profile. Where a stage of the \
             profile reads such a list, as `prefix-affinity` does, a request reads only the \
             workers drawn and listed."
        ),
        Cause::LabelledRing(ring) => format!(
            "every worker that carries its binding's labels (`labels`). The scorer `{ring}` \
             can walk the ring only where the binding lets it use the whole pool."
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
                // No pair draw includes a list of prefix holders.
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

/// Rows from [`Engine::worker_reads`], each printed as `- <profile>, <place>: <what a request reads>`.
#[derive(Clone, Debug)]
pub struct WorkerReads(Vec<String>);

impl fmt::Display for WorkerReads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (at, row) in self.0.iter().enumerate() {
            let end = if at + 1 == self.0.len() { "" } else { "\n" };
            write!(f, "- {row}{end}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/worker_reads/tests.rs"]
mod tests;
