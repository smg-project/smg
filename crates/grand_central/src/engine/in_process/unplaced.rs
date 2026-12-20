use std::num::NonZeroU16;

use super::request::Ticket;
use crate::engine::{
    decision::{
        PairSide, ShedReason, ADMISSION, ADMISSION_CLOSED, ADMISSION_LIMIT, ADMISSION_PREEMPTED,
        BINDING, PROFILE_OVERRIDE, TARGET_WORKER,
    },
    decision_engine::DecisionRefused,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GivenUp {
    PastDeadline,
    NoTargetHeld,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Turn {
    Now,
    Waited {
        retry_after_secs: u16,
    },
    Closed {
        /// The seconds after which a retry may find room.
        retry_after_secs: u16,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unplaced {
    Shed {
        reason: ShedReason,
        emptied_by: &'static str,
        /// Under `admission-limit` it counts from the limit's budget, and zero says no retry helps:
        /// the request asks more than its limit states.
        retry_after_secs: u16,
        side: Option<PairSide>,
    },
    Queued,
    Held(Ticket),
    /// The request is not refused: its caller waits for a prefill's room and places it again.
    PrefillsFull,
    NoWorkers,
    Refused(DecisionRefused),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refusal {
    Limit {
        /// `None` where no retry helps, which the engine says as a hint of zero under this name.
        retry_after: Option<NonZeroU16>,
    },
    Full {
        retry_after: Option<NonZeroU16>,
    },
    Closed {
        retry_after: Option<NonZeroU16>,
    },
    Preempted {
        retry_after: Option<NonZeroU16>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Declined {
    Unbound,
    Profile,
    By(&'static str),
}

impl Unplaced {
    /// The name alone decides: a shed for the same reason under another name answers `None`, and
    /// its caller answers by the reason.
    #[must_use]
    pub fn refusal(&self) -> Option<Refusal> {
        let Self::Shed {
            emptied_by,
            retry_after_secs,
            ..
        } = *self
        else {
            return None;
        };
        let retry_after = NonZeroU16::new(retry_after_secs);
        match emptied_by {
            ADMISSION_LIMIT => Some(Refusal::Limit { retry_after }),
            ADMISSION => Some(Refusal::Full { retry_after }),
            ADMISSION_CLOSED => Some(Refusal::Closed { retry_after }),
            ADMISSION_PREEMPTED => Some(Refusal::Preempted { retry_after }),
            _ => None,
        }
    }

    #[must_use]
    pub fn declined(&self) -> Option<Declined> {
        if self.refusal().is_some() {
            return None;
        }
        match *self {
            Self::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: BINDING,
                side: None,
                ..
            } => Some(Declined::Unbound),
            Self::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: PROFILE_OVERRIDE,
                ..
            } => Some(Declined::Profile),
            Self::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by,
                ..
            }
            | Self::Shed {
                emptied_by: emptied_by @ TARGET_WORKER,
                ..
            } => Some(Declined::By(emptied_by)),
            _ => None,
        }
    }
}
