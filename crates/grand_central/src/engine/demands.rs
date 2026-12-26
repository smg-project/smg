/// Where a request's media by reference may be processed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum References {
    #[default]
    None,
    Any,
    Caller,
    Worker,
}

/// A controller built before [`Self::realtime`] does not read that demand: a host that asks it
/// checks the worker it is answered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Demands {
    pub runtime: u32,
    pub vision: bool,
    pub references: References,
    /// The prompt, plus one where the request scores the position behind it. `0` demands none.
    pub input_window: u32,
    /// Context tokens the completion needs (its budget), held against the window alone, as the
    /// input is. `0` demands none. Stated in any phase; a prefill is exempt ([`Self::held_by`]).
    pub output_window: u32,
    pub decoding: u8,
    pub realtime: bool,
    pub cache_salt: bool,
    pub extra_key: bool,
    pub prefill_vision: bool,
    pub references_unless_stripped: References,
    pub media_hints: bool,
    pub media_detail: bool,
    /// Require a gRPC worker advertising native realtime support for the current protocol and rank.
    pub native_realtime: bool,
    /// Optional exact DP rank pin for native realtime placement.
    pub dp_rank: Option<u16>,
}

impl Demands {
    /// Whether the request demands nothing, so no worker fact needs reading.
    #[must_use]
    pub const fn is_none(self) -> bool {
        // Every field by name, no rest: a demand added later does not build until read here.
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
            native_realtime,
            dp_rank,
        } = self;
        (runtime | input_window | output_window) == 0
            && (vision as u8
                | prefill_vision as u8
                | decoding
                | realtime as u8
                | native_realtime as u8)
                == 0
            && (cache_salt as u8 | extra_key as u8) == 0
            && dp_rank.is_none()
            && matches!(references, References::None)
            && matches!(references_unless_stripped, References::None)
    }

    /// The demand a worker fails first, in the order of [`UnmetDemand`]: `vision` is the bit its
    /// row carries, whether it takes images, and `facts` what it states beside its row.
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
        if self.native_realtime && !facts.support.native_realtime {
            return Some(UnmetDemand::Realtime);
        }
        if let Some(rank) = self.dp_rank {
            if !facts.support.dp_rank.matches(rank) {
                return Some(UnmetDemand::Realtime);
            }
        }
        None
    }

    #[must_use]
    pub(crate) const fn on_runtime(self, facts: DemandFacts) -> bool {
        self.runtime == 0 || self.runtime == facts.runtime
    }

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

    /// What an encoder beside a pair is held to: these demands without windows, decoding or cache
    /// keys.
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

    /// What a side of a pair is held to where an encoder takes the request's media: these demands
    /// without the media's.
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

/// What a worker offers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DemandFacts<Support = RouteSupport> {
    /// The runtime as its host numbers it, such as one per runtime and transport, below 16,777,216
    /// where a controller's numbers start. Only equality is read; `0` states none.
    pub runtime: u32,
    pub references: bool,
    pub host_pipeline: bool,
    /// The worker's context window in tokens, where its host holds a request to it. `0` states
    /// none, and the worker takes a request of any size.
    pub window: u32,
    pub decoding: u8,
    pub realtime: bool,
    pub support: Support,
}

/// Native realtime DP-rank eligibility carried on [`RouteSupport`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DpRankSupport {
    #[default]
    None,
    /// Unranked multi-rank native realtime worker; caller locally verifies advertised ranks.
    Any,
    /// Worker bound to one DP rank.
    Rank(u16),
}

impl DpRankSupport {
    #[must_use]
    pub const fn matches(self, rank: u16) -> bool {
        match self {
            Self::None => false,
            Self::Any => true,
            Self::Rank(own) => own == rank,
        }
    }

    #[cfg(feature = "in-process")]
    const fn shared(self, other: Self) -> Self {
        match (self, other) {
            (Self::Any, Self::Any) => Self::Any,
            (Self::Rank(a), Self::Rank(b)) if a == b => Self::Rank(a),
            _ => Self::None,
        }
    }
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
    /// Whether the worker advertises native gRPC realtime support for the gateway's wire version.
    pub native_realtime: bool,
    /// Native realtime DP-rank eligibility (`None` for non-realtime workers to keep `Kinds` flat).
    pub dp_rank: DpRankSupport,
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
            native_realtime: self.native_realtime && other.native_realtime,
            dp_rank: self.dp_rank.shared(other.dp_rank),
        }
    }
}

/// A demand this entry meets is met by every worker of the list, so the list is judged once by it.
/// The reverse does not hold: where two workers state different things the entry keeps the lesser,
/// and a demand it fails may still be met by each of them.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LeastStated {
    pub(crate) vision: bool,
    pub(crate) facts: DemandFacts,
}

#[cfg(feature = "in-process")]
impl LeastStated {
    pub(crate) fn of(stated: impl IntoIterator<Item = (bool, DemandFacts)>) -> Self {
        let mut stated = stated.into_iter();
        let Some((vision, facts)) = stated.next() else {
            return Self::default();
        };
        stated.fold(Self { vision, facts }, Self::with)
    }

    fn with(self, (vision, facts): (bool, DemandFacts)) -> Self {
        // Every field by name, no rest: a fact added later does not build until kept here.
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

/// A demand a worker fails; [`Demands::unmet_by`] names the first in variant order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum UnmetDemand {
    Runtime,
    Vision,
    References,
    Pipeline,
    CachePartition,
    Window,
    Decoding,
    Realtime,
}

#[cfg(test)]
#[path = "../../tests/unit/engine/demands/tests.rs"]
mod tests;
