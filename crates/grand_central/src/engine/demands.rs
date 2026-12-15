//! A request's hard demands ([`Demands`]): what it must have of the worker
//! that takes it, against what the worker states ([`DemandFacts`]).
//!
//! The door keeps the demands before any stage runs, in the pass that keeps
//! its gateway's wires. A row that fails one is no candidate: no stage, rule
//! or plugin is shown it, and as no spec writes a filter for a demand, none
//! can leave one out. A route's own rule is its caller's and stands outside
//! the door: the call that places a request in a host's own process may ask
//! it of a worker that fails a demand (`PlaceRequest::admits`).
//!
//! A worker's facts are stated by its registration: whether it takes images
//! is a bit on its row, as its host states it
//! ([`WorkerFacts::vision`](crate::store::WorkerFacts::vision)), and the rest
//! ([`WorkerFacts::demand_facts`](crate::store::WorkerFacts::demand_facts))
//! stand in a column beside its pool's rows. The engine compares the two
//! sides and derives nothing: it names no label and no runtime. A request
//! that demands nothing reads no column and pays one test.
//!
//! A pool the demands leave nobody is shed with no endpoint. Each row is
//! judged by the first demand it fails, in [`UnmetDemand`]'s order, and the
//! pool is shed under the stage ([`UnmetDemand::stage`]) of the last of
//! those: where a host cuts a pool one demand after another, the demand that
//! took its last worker.
//!
//! [`Demands::held_by`] lives in `engine/view.rs`, [`UnmetDemand::stage`] in `engine/decision.rs`.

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

/// What a request demands of the worker that takes it; the default demands
/// nothing, and a host assigns the demands it states onto `Demands::default()`.
/// A host under a controller states its own [`Self::runtime`] number: its ask
/// goes out under the one number the controller reads those workers' rows by,
/// in every list it reads for the request, a pair's two lists among them
/// ([`WorkerFacts::wire_number`](crate::store::WorkerFacts::wire_number)). A
/// controller built before [`Self::realtime`] does not read that demand: a
/// host that asks it checks the worker it is answered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Demands {
    /// The runtime the request stays on, such as a retry's first worker's: only a worker
    /// that registered the same number ([`DemandFacts::runtime`]) takes it. `0` demands none.
    pub runtime: u32,
    /// Whether the request's media holds pixels: only a worker that takes images
    /// ([`WorkerFacts::vision`](crate::store::WorkerFacts::vision)) takes it.
    pub vision: bool,
    /// Where the request's media by reference may be processed.
    pub references: References,
    /// Context tokens the input needs: the prompt, plus one where the request scores the
    /// position behind it. Met by a [`DemandFacts::window`] as wide, or none. `0` demands none.
    pub input_window: u32,
    /// Context tokens the completion needs (its budget), held against the window alone, as the
    /// input is. `0` demands none. Stated in any phase; a prefill is exempt ([`Self::held_by`]).
    pub output_window: u32,
    /// How the request's constraint was decided, as a retry's first worker states it: only a worker
    /// of that number ([`DemandFacts::decoding`]) takes it; a prefill is exempt. `0` demands none.
    pub decoding: u8,
    /// Whether the request sets up a realtime session: in any role, only a worker that takes one
    /// ([`DemandFacts::realtime`]) takes it. An encode pass's test of an encoder reads none of it.
    pub realtime: bool,
    /// The worker must pass the cache salt to its engine.
    pub cache_salt: bool,
    /// The worker must pass the extra cache key to its engine.
    pub extra_key: bool,
    /// The prefill alone must take images ([`Self::vision`] holds every side).
    pub prefill_vision: bool,
    /// [`Self::references`] for every worker but a decode that takes the prefill's media
    /// identity. A frame states one of the two.
    pub references_unless_stripped: References,
    /// Forwarded references carry a pixel limit or a frame rate.
    pub media_hints: bool,
    /// Forwarded references specify image detail.
    pub media_detail: bool,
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
            cache_salt,
            extra_key,
            prefill_vision,
            references_unless_stripped,
            media_hints: _,
            media_detail: _,
        } = self;
        (runtime | input_window | output_window) == 0
            && (vision as u8 | prefill_vision as u8 | decoding | realtime as u8) == 0
            && (cache_salt as u8 | extra_key as u8) == 0
            && matches!(references, References::None)
            && matches!(references_unless_stripped, References::None)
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
        if (self.cache_salt && !facts.support.cache_salt)
            || (self.extra_key && !facts.support.extra_key)
        {
            return Some(UnmetDemand::CachePartition);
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

    /// A worker processing references must support the requested pipeline
    /// and options. A stripped decode receives no references.
    #[must_use]
    pub(crate) const fn references_unmet_by(self, facts: DemandFacts) -> Option<UnmetDemand> {
        let references = match self.references {
            References::None if facts.support.stripped_decode => return None,
            References::None => self.references_unless_stripped,
            stated => stated,
        };
        let host = match references {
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
        if (self.media_hints && !facts.support.media_hints)
            || (self.media_detail && !facts.support.media_detail)
        {
            return Some(UnmetDemand::References);
        }
        None
    }

    /// An encoder beside a pair takes the media. The pair holds the
    /// windows, cache fields and constraint ([`Self::beside_encoders`]).
    /// A standalone encoder keeps its role's demands ([`Self::held_by`]).
    /// An encoder is no stripped decode, so it is held to the references
    /// either field states.
    #[must_use]
    pub const fn beside_pair(self) -> Self {
        let references = match self.references {
            References::None => self.references_unless_stripped,
            stated => stated,
        };
        Self {
            references,
            references_unless_stripped: References::None,
            input_window: 0,
            output_window: 0,
            decoding: 0,
            cache_salt: false,
            extra_key: false,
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
            prefill_vision: false,
            references_unless_stripped: References::None,
            media_hints: false,
            media_detail: false,
            ..self
        }
    }

    /// Whether a worker meets every demand ([`Self::unmet_by`]).
    #[must_use]
    pub const fn met_by(self, vision: bool, facts: DemandFacts) -> bool {
        self.unmet_by(vision, facts).is_none()
    }
}

/// What a worker offers. The default accepts any window and states no runtime.
/// A controller supplies its own runtime number where the row states none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DemandFacts<Support = RouteSupport> {
    /// The runtime as its host numbers it, such as one per runtime and transport, below 16,777,216
    /// where a controller's numbers start. Only equality is read; `0` states none.
    pub runtime: u32,
    /// Whether the worker processes media by reference.
    pub references: bool,
    /// Whether it processes that media by its registering host's own pipeline, not one of its
    /// own. Read only beside [`Self::references`].
    pub host_pipeline: bool,
    /// The worker's context window in tokens, where its host holds a request to it. `0` states
    /// none, and the worker takes a request of any size.
    pub window: u32,
    /// How the worker decides a request's constraint, as a number its host names; only equality
    /// is read. `0` states none, and meets no demand for one.
    pub decoding: u8,
    /// Whether the worker takes a realtime session; `false` meets no demand for one. A host states
    /// it of the worker's object, with a row's fixed facts: no registration block states it.
    pub realtime: bool,
    /// A worker list reads these capabilities once. The store uses `DemandFacts<()>`
    /// because the row already holds the labels they come from.
    pub support: Support,
}

/// Capabilities derived from the worker's labels and wire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RouteSupport {
    pub cache_salt: bool,
    pub extra_key: bool,
    pub stripped_decode: bool,
    pub media_hints: bool,
    pub media_detail: bool,
}

#[cfg(feature = "in-process")]
impl RouteSupport {
    fn shared(self, other: Self) -> Self {
        Self {
            cache_salt: self.cache_salt && other.cache_salt,
            extra_key: self.extra_key && other.extra_key,
            stripped_decode: self.stripped_decode && other.stripped_decode,
            media_hints: self.media_hints && other.media_hints,
            media_detail: self.media_detail && other.media_detail,
        }
    }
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

    /// This entry with one more worker. A runtime or decoding number two workers
    /// state differently becomes none, which meets no demand for one. Media by
    /// reference is kept only where both process it by one pipeline, as an entry
    /// states one. The window is the narrower of two stated; a worker that
    /// states none takes any size, and leaves the other's.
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
            support,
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
                support: support.shared(facts.support),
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
    /// The worker cannot process the references with the requested options.
    References,
    /// The worker processes media by reference by the other pipeline.
    Pipeline,
    /// The worker drops a required cache partition field.
    CachePartition,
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
