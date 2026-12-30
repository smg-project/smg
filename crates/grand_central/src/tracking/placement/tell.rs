use std::fmt;

use crate::{
    engine::view::WorkerId,
    service::client::{wire, Link},
    tracking::lease::{LeaseId, Outcome, Said, Side},
};

pub(super) struct Tell {
    link: Link,
    lease: LeaseId,
    rows: [Option<WorkerId>; 2],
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

    /// `None` for a decode taken again, whose end is told nobody.
    pub(super) fn names_decode(&mut self, row: Option<WorkerId>) {
        self.rows[1] = row;
    }

    pub(super) fn owes(&self) -> bool {
        self.rows != [None, None]
    }

    /// No dispatch is said: a dispatch names no worker, and the controller holds no decision to
    /// read one against.
    #[inline(never)]
    pub(super) fn ended(&mut self, side: Side, outcome: Option<&Outcome>) {
        let at = match side {
            Side::Encode => return,
            Side::Decode if self.pair => 1,
            Side::Single | Side::Prefill | Side::Decode => 0,
        };
        // Taken out: a side's end is told once, and the end of a worker with no row never.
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
