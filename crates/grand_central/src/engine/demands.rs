//! A request's hard demands: what it must have of the worker that takes it.
//!
//! A hard demand is the request's ([`Demands`]) and its fact is the row's
//! ([`DemandFacts`]). The door keeps the demands before any stage runs, in
//! the pass that keeps its gateway's wires. A row that fails one is no
//! candidate, and no stage, no rule and no plugin is shown it. No document
//! writes a filter for a demand, so none can leave one out. A route's own
//! rule is its caller's and stands outside the door. The call that places
//! a request in a host's own process may ask it of a worker that fails a
//! demand (`PlaceRequest::admits`).
//!
//! A worker's facts are stated by its registration. Whether it takes images
//! is the bit its row carries
//! ([`WorkerFacts::vision`](crate::store::WorkerFacts::vision)), as the
//! host that lends the worker says it: a host that holds a decode of some
//! runtime to no such bit says of that decode that it takes images. The
//! rest
//! ([`WorkerFacts::demand_facts`](crate::store::WorkerFacts::demand_facts))
//! stand in a column beside its pool's rows. The engine compares what the
//! two sides state and derives nothing: it names no label and no runtime.
//!
//! A request that demands nothing reads no column and pays one test.
//!
//! A pool the demands leave nobody is shed with no endpoint, under the
//! stage of one demand ([`UnmetDemand::stage`]). A row is judged by the
//! demand it fails first, in the order a host answers for them
//! ([`UnmetDemand`]), and the pool is shed under the last of those. Where
//! a host cuts a pool one demand after another, that is the demand that
//! took its last worker.
//!
//! No code of this file names another module of the engine:
//! [`Demands::held_by`] is written beside `Role` in `engine/view.rs`, and
//! [`UnmetDemand::stage`] beside the stage names it answers in
//! `engine/decision.rs`.

/// Where a request's media by reference may be processed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum References {
    /// The request carries no media by reference.
    #[default]
    None,
    /// By a worker that processes media by reference, whichever pipeline
    /// it runs.
    Any,
    /// By a worker that processes it by the pipeline of the caller that
    /// registered it, and by no other.
    Caller,
    /// By a worker that processes it by a pipeline of its own, and by no
    /// other.
    Worker,
}

/// What a request demands of the worker that takes it. The default demands
/// nothing. Further demands add their fields: a host starts from
/// `Demands::default()` and assigns the demands it states, since no literal
/// of the record builds outside this crate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Demands {
    /// The runtime the request stays on: a retry states the number its
    /// first attempt's worker registered ([`DemandFacts::runtime`]), and
    /// only a worker that registered the same number takes it. `0` demands
    /// none. A host under a controller states its own number here too. Its
    /// ask goes out under the one number the controller reads those
    /// workers' rows by, in every list it reads for the request, a pair's
    /// two lists among them. A host's numbers are below 16,777,216:
    /// the numbers from there up are a controller's
    /// ([`WorkerFacts::wire_number`](crate::store::WorkerFacts::wire_number)).
    pub runtime: u32,
    /// Whether the request needs vision: its media holds pixels, and only a
    /// worker that takes images
    /// ([`WorkerFacts::vision`](crate::store::WorkerFacts::vision)) takes
    /// the request.
    pub vision: bool,
    /// Where the request's media by reference may be processed.
    pub references: References,
    /// The context window the request's input needs, in tokens: the count
    /// of its prompt, and one more where the request scores the position
    /// behind it. Only a worker whose window is as wide
    /// ([`DemandFacts::window`]), or that states none, takes the request.
    /// `0` demands none.
    pub input_window: u32,
    /// The context window the request's completion needs, in tokens: its
    /// budget. It is held against a worker's window alone, as the input
    /// is. A prefill worker is not held to it ([`Self::held_by`]): a host
    /// states it whatever the request's phase. `0` demands none.
    pub output_window: u32,
    /// How the request's constraint was decided: a retry states the number
    /// of its first attempt's worker ([`DemandFacts::decoding`]), and only
    /// a worker that states the same number takes it. A prefill worker is
    /// not held to it ([`Self::held_by`]). `0` demands none.
    pub decoding: u8,
    /// Whether the request is a realtime session's set-up: only a worker
    /// that takes such a session ([`DemandFacts::realtime`]) takes it,
    /// whatever its role ([`Self::held_by`]). An encode pass's test of an
    /// encoder reads none of it. Nor does a controller built before the
    /// demand: a host that asks one checks the worker it is answered.
    pub realtime: bool,
}

impl Demands {
    /// Whether the request demands nothing: its door reads no fact then.
    #[must_use]
    pub const fn is_none(self) -> bool {
        // Every field by its name and no rest: a demand added later does
        // not build until this test reads it.
        let Self {
            runtime,
            vision,
            references,
            input_window,
            output_window,
            decoding,
            realtime,
        } = self;
        // One compare for the numbers, one for the two bits and the byte.
        (runtime | input_window | output_window) == 0
            && (vision as u8 | decoding | realtime as u8) == 0
            && matches!(references, References::None)
    }

    /// The demand a worker fails first, in the order of [`UnmetDemand`]:
    /// `vision` is whether it takes images, the bit its row carries, and
    /// `facts` what it states beside its row. `None` where it meets every
    /// demand.
    #[must_use]
    pub const fn unmet_by(self, vision: bool, facts: DemandFacts) -> Option<UnmetDemand> {
        if !self.on_runtime(facts) {
            return Some(UnmetDemand::Runtime);
        }
        if self.vision && !vision {
            return Some(UnmetDemand::Vision);
        }
        if let Some(unmet) = self.references_unmet_by(facts) {
            return Some(unmet);
        }
        // A window that is stated holds each bound alone.
        let held = facts.window == 0
            || (self.input_window <= facts.window && self.output_window <= facts.window);
        if !held {
            return Some(UnmetDemand::Window);
        }
        if self.decoding != 0 && self.decoding != facts.decoding {
            return Some(UnmetDemand::Decoding);
        }
        if self.realtime && !facts.realtime {
            return Some(UnmetDemand::Realtime);
        }
        None
    }

    /// Whether a worker is on the runtime the request stays on, the first
    /// test of [`Self::unmet_by`] alone. An encode pass reads it beside the
    /// wires its request states: a runtime is the rest of a request's wire.
    #[must_use]
    pub(crate) const fn on_runtime(self, facts: DemandFacts) -> bool {
        self.runtime == 0 || self.runtime == facts.runtime
    }

    /// The demand for media by reference a worker fails, alone:
    /// [`UnmetDemand::References`] where it processes none,
    /// [`UnmetDemand::Pipeline`] where it processes them by the other
    /// pipeline than the request names. `None` where it meets the demand,
    /// and where the request names none.
    #[must_use]
    pub(crate) const fn references_unmet_by(self, facts: DemandFacts) -> Option<UnmetDemand> {
        let host = match self.references {
            References::None => return None,
            References::Any => facts.host_pipeline,
            References::Caller => true,
            References::Worker => false,
        };
        if !facts.references {
            return Some(UnmetDemand::References);
        }
        if facts.host_pipeline != host {
            return Some(UnmetDemand::Pipeline);
        }
        None
    }

    /// What an encoder is held to where a pair takes the request beside
    /// it: these demands less both windows and the way the constraint was
    /// decided. Such an encoder runs neither the input nor the completion:
    /// it takes the request's media, and the pair's two workers hold the
    /// rest ([`Self::beside_encoders`]). An encode request that stands
    /// alone has no pair beside it, and its one list is held as its role
    /// is ([`Self::held_by`]).
    #[must_use]
    pub const fn beside_pair(self) -> Self {
        Self {
            input_window: 0,
            output_window: 0,
            decoding: 0,
            ..self
        }
    }

    /// What a side of a pair is held to where an encoder takes the
    /// request's media: these demands less the media's. Whether the request
    /// needs vision and where its references may be processed are the
    /// encoders' to meet ([`Self::beside_pair`]): the pair's two workers
    /// take what the encoders hand on.
    #[must_use]
    pub const fn beside_encoders(self) -> Self {
        Self {
            vision: false,
            references: References::None,
            ..self
        }
    }

    /// Whether a worker meets every demand ([`Self::unmet_by`]).
    #[must_use]
    pub const fn met_by(self, vision: bool, facts: DemandFacts) -> bool {
        self.unmet_by(vision, facts).is_none()
    }
}

/// What a worker states for the hard demands of a request beside its row,
/// by its registration: one entry a row, in a column beside the rows. The
/// default states nothing: it meets no demand for media by reference or
/// for a way to decide a constraint, and it holds a request of any size.
/// It meets no demand for a runtime in a host's own process, and at a
/// controller it meets one by the controller's number of its row
/// ([`Self::runtime`]).
/// Whether the worker takes
/// images is no entry of the column: its row carries that bit
/// ([`WorkerFacts::vision`](crate::store::WorkerFacts::vision)). Further
/// demands add their fields: a host starts from the default and assigns
/// what it knows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DemandFacts {
    /// The worker's runtime as a number its registering host names: equal
    /// numbers are one runtime, and the crate reads no more of it. A host
    /// may give one number to each runtime and transport it dials: a
    /// retry's demand ([`Demands::runtime`]) then holds the request to
    /// both. `0` states none, and meets no demand for one in a host's own
    /// process. A controller reads a row that states none by its own number
    /// of the row's runtime over its transport
    /// ([`WorkerFacts::wire_number`](crate::store::WorkerFacts::wire_number)).
    /// Those numbers are 16,777,216 and above, so a host numbers its
    /// runtimes under that.
    pub runtime: u32,
    /// Whether the worker processes media by reference.
    pub references: bool,
    /// Whether it processes that media by its registering host's own
    /// pipeline, and not by one of its own. Read only beside
    /// [`Self::references`].
    pub host_pipeline: bool,
    /// The worker's context window in tokens, where its registering host
    /// holds a request to it. `0` states none, and the worker takes a
    /// request of any size.
    pub window: u32,
    /// How the worker decides a request's constraint, as a number its
    /// registering host names: equal numbers decide a constraint alike,
    /// and the crate reads no more of it. `0` states none, and meets no
    /// demand for one.
    pub decoding: u8,
    /// Whether the worker takes a realtime session. No block of a
    /// registration states it: a host states it of the worker's object,
    /// where it states a row's fixed facts. `false` meets no demand for
    /// one ([`Demands::realtime`]).
    pub realtime: bool,
}

/// What every worker of a list states at the least for a request's hard
/// demands: whether each of them takes images, and the facts each of them
/// states beside its row. A demand this entry meets is met by every worker
/// of the list ([`Demands::met_by`]), so the list is judged once by it,
/// with no walk of its rows. The reverse does not hold: where two workers
/// state different things the entry keeps the lesser, and a demand it
/// fails may still be met by each of them. A list's records keep it, so
/// it stands where the engine over worker lists is built.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LeastStated {
    /// Whether every worker of the list takes images.
    pub(crate) vision: bool,
    /// What every worker of the list states, at the least.
    pub(crate) facts: DemandFacts,
}

#[cfg(feature = "in-process")]
impl LeastStated {
    /// The entry of a list whose workers state `stated`, each its vision
    /// bit and its facts. A list of no worker states nothing.
    pub(crate) fn of(stated: impl IntoIterator<Item = (bool, DemandFacts)>) -> Self {
        let mut stated = stated.into_iter();
        let Some((vision, facts)) = stated.next() else {
            return Self::default();
        };
        stated.fold(Self { vision, facts }, Self::with)
    }

    /// The entry of a list that holds this entry's workers and one more,
    /// which takes images where `vision` says so and states `facts`.
    ///
    /// A number that two workers state differently, a runtime's or a
    /// decoding's, is kept as none stated, which meets no demand for one.
    /// Media by reference is kept where both process it by one pipeline:
    /// a demand names a pipeline or takes either, and one entry states
    /// one. A window is the narrower of two stated: a worker that states
    /// none takes a request of any size, and leaves the other's.
    fn with(self, (vision, facts): (bool, DemandFacts)) -> Self {
        // Every field by its name and no rest: a fact added later does not
        // build until this entry keeps it.
        let DemandFacts {
            runtime,
            references,
            host_pipeline,
            window,
            decoding,
            realtime,
        } = self.facts;
        let one_pipeline = host_pipeline == facts.host_pipeline;
        Self {
            vision: self.vision && vision,
            facts: DemandFacts {
                runtime: if runtime == facts.runtime { runtime } else { 0 },
                references: references && facts.references && one_pipeline,
                host_pipeline,
                window: match (window, facts.window) {
                    (0, stated) | (stated, 0) => stated,
                    (one, other) => one.min(other),
                },
                decoding: if decoding == facts.decoding {
                    decoding
                } else {
                    0
                },
                realtime: realtime && facts.realtime,
            },
        }
    }
}

/// The demand a worker fails first. The order of the cases is the order a
/// host answers for them: a pool is cut to one demand after another, to
/// its request's runtime first. Further demands add their cases: a host's
/// match keeps an arm for the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum UnmetDemand {
    /// Another runtime than the request stays on, or none stated.
    Runtime,
    /// The worker takes no images.
    Vision,
    /// The worker processes no media by reference.
    References,
    /// The worker processes media by reference by the other pipeline.
    Pipeline,
    /// The worker's context window holds less than the request's input or
    /// its completion needs.
    Window,
    /// The worker decides a constraint another way than the request's was
    /// decided, or states no way.
    Decoding,
    /// The worker takes no realtime session.
    Realtime,
}

#[cfg(test)]
#[path = "../../tests/unit/engine/demands/tests.rs"]
mod tests;
