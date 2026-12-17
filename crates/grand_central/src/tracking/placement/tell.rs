//! The tell of a placement the host's own engine made under a controller.
//! Its link, the id it tells under, the controller's rows and the frame it
//! says are this module's own: a placement hands them in once and names a
//! side's end alone.

use std::fmt;

use crate::{
    engine::view::WorkerId,
    service::client::{wire, Link},
    tracking::lease::{LeaseId, Outcome, Said, Side},
};

/// The tell of a placement the host's own engine made under a controller:
/// each side's end, said once over the host's link as a completion under
/// an id of the host's own ([`Link::tell`]). It rides the pointer of the
/// placement's encoders ([`Encoders`](super::Encoders)).
pub(super) struct Tell {
    link: Link,
    /// The id every side is told under: the placement's own lease's, or
    /// one of the engine's count where it holds no lease.
    lease: LeaseId,
    /// The controller's rows of the worker and of a pair's decode whose
    /// end is still to tell. A worker the host's holder has no row for is
    /// told nothing of, nor one whose object it laid another in the place
    /// of.
    rows: [Option<WorkerId>; 2],
    /// Whether the placement is a pair's, read where it was made: its host
    /// may take the decode worker out.
    pair: bool,
}

impl fmt::Debug for Tell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut tell = f.debug_struct("Tell");
        tell.field("lease", &self.lease).field("rows", &self.rows);
        tell.finish_non_exhaustive()
    }
}

impl Tell {
    /// The tell of a placement whose sides' ends are told over `link`,
    /// under `lease`, where the controller holds `rows` of its worker and
    /// of a pair's decode. `pair` is whether the placement is a pair's.
    pub(super) fn new(
        link: &Link,
        lease: LeaseId,
        rows: [Option<WorkerId>; 2],
        pair: bool,
    ) -> Self {
        Self {
            link: link.clone(),
            lease,
            rows,
            pair,
        }
    }

    /// The controller's row of the pair's decode whose end is still to
    /// tell: `None` for a decode taken again, whose end is told nobody.
    pub(super) fn names_decode(&mut self, row: Option<WorkerId>) {
        self.rows[1] = row;
    }

    /// Whether a side's end is still to tell: a row not taken out.
    pub(super) fn owes(&self) -> bool {
        self.rows != [None, None]
    }

    /// The end of `side`, with the `outcome` its host said or with none.
    /// An outcome is told the controller, once: a completion that names
    /// the controller's row of the worker that served, under the
    /// placement's one id. The link's door takes it or drops it
    /// ([`Link::tell`]). No dispatch is said: a dispatch names no worker,
    /// and the controller holds no decision to read one against. An end
    /// with no outcome tells nothing, and ends what the placement owes of
    /// the side. An encode side ends no side of the request. It stands out
    /// of line: a placement that tells nothing pays one test.
    #[inline(never)]
    pub(super) fn ended(&mut self, side: Side, outcome: Option<&Outcome>) {
        let at = match side {
            Side::Encode => return,
            Side::Decode if self.pair => 1,
            Side::Single | Side::Prefill | Side::Decode => 0,
        };
        // Taken out: a side's end is told once, and the end of a worker
        // with no row never.
        let (Some(served), Some(outcome)) = (self.rows[at].take(), outcome) else {
            return;
        };
        let outcome = Outcome {
            side,
            served,
            ..*outcome
        };
        self.link
            .tell(wire::frame(self.lease, side, Said::Completed(outcome)));
    }
}
