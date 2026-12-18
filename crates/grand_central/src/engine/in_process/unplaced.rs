//! Why a request has no worker, and how a held request's wait ended.
//!
//! - [`Unplaced`]: what the placing call answers in a worker's stead.
//! - [`Refusal`], [`Declined`]: typed reads of a shed, by the name it was shed under.
//! - [`Turn`]: how a ticket's wait ended.
//! - [`GivenUp`]: why a call gave a controller's answer up.
//!
//! The placing call, a pair's decode call and a ticket's turn make these values, and a host
//! reads them: nothing here decides.

use std::num::NonZeroU16;

use super::request::Ticket;
use crate::engine::{
    decision::{
        PairSide, ShedReason, ADMISSION, ADMISSION_CLOSED, ADMISSION_LIMIT, ADMISSION_PREEMPTED,
        BINDING, PROFILE_OVERRIDE, TARGET_WORKER,
    },
    decision_engine::DecisionRefused,
};

/// Why a call gave a controller's answer up: it picked an answer and did not take it.
///
/// - A placing call says it ([`InProcess::place_by`](super::InProcess::place_by), and
///   `Asked::place_saying` under the feature `follower`): the host's own engine decided anyway.
/// - A pair's decode call says it under `follower` (`Placement::decode_placed_saying` and the
///   same on a pair's decode side): the side the call issued was given up, and the first
///   decision's decode is sent. A call refused by name says no word, though what its answer
///   issued is given back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GivenUp {
    /// The answer was held past its lease's dispatch deadline, and the lease was given up as
    /// abandoned. For a decode call both are the issued side's, the deadline read at the second
    /// half.
    PastDeadline,
    /// None of the answer's targets held at the call, by the rule `Asked::place` reads: for a
    /// pair, both its workers and what its host states beside the lists; for an encode
    /// request, its encoders too (none also holds where its tables turned across the wait). A
    /// lease the answer carried was given up as a commit that failed. For a decode call the
    /// decodes are judged by `Placement::decode_placed`'s rule, and the issued side was given
    /// up the same way.
    NoTargetHeld,
}

/// How a ticket's wait ended ([`InProcess::turn`]).
///
/// [`InProcess::turn`]: super::InProcess::turn
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Turn {
    /// The ticket's turn came, or a list-ask wake needs a worker list: its host places the request
    /// again with the ticket (returning `Unplaced::Held` on the same ticket if staffing finds no
    /// room).
    Now,
    /// The ticket's longest wait passed: its host refuses the request, with the retry hint.
    Waited {
        /// The seconds after which a retry may find room.
        retry_after_secs: u16,
    },
    /// The step was closed, at the host's shutdown: the host refuses the request, with the
    /// retry hint.
    Closed {
        /// The seconds after which a retry may find room.
        retry_after_secs: u16,
    },
}

/// Why a request has no worker. The engine says why, and its caller answers its client by it:
/// a status and its words are the caller's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unplaced {
    /// The engine shed the request. A caller answers by `reason`: the model's workers are
    /// overloaded ([`ShedReason::Saturated`]), it has no worker for the request
    /// ([`ShedReason::NoEndpoints`]), a queue is at its limit or, under the name
    /// `admission-limit`, a rate limit's budget has no room ([`ShedReason::FlowLimit`]), the
    /// decision's time passed ([`ShedReason::Deadline`]), or the policy declined the request
    /// ([`ShedReason::PolicyDeclined`]).
    Shed {
        /// Why.
        reason: ShedReason,
        /// The stage that left no worker, or what of the request the engine does not decide or
        /// what ended its call: `admits` (the route's rule takes no worker of the list),
        /// `budget` (the call's earlier decisions used the budget up), `target-worker` (a worker
        /// the request names cannot take it).
        ///
        /// Under [`ShedReason::PolicyDeclined`], `binding` says the spec in force binds no plan
        /// of the request's kind for its model: no retry changes it. Two sheds of a pair over
        /// whole lists name a stage by the list judged, which may differ from the one that ended
        /// a pass ([`Shed::emptied_by`](crate::engine::decision::Shed::emptied_by)).
        ///
        /// A caller reads three names as constants, through [`Unplaced::declined`]:
        /// [`BINDING`], [`PROFILE_OVERRIDE`] for a named profile its binding cannot take, and
        /// [`TARGET_WORKER`], under which a shed is a decline whatever its reason. Four are read
        /// as a type ([`Unplaced::refusal`]): a limit's refusal, a full hold's, a closed step's,
        /// and that of a request an arrival put out. A caller's refusal line can name it.
        emptied_by: &'static str,
        /// The seconds after which a retry may find room: a caller's retry hint. Under
        /// `admission-limit` the engine counts it from the limit's budget, and zero says that no
        /// retry helps: the request asks more than its limit states
        /// ([`Shed::retry_after_secs`](crate::engine::decision::Shed::retry_after_secs)).
        retry_after_secs: u16,
        /// The side of a pair this refusal is for: a pair's caller answers for that role. A
        /// decision's own side passes as it is; the other cases follow
        /// [`Shed::side`](crate::engine::decision::Shed::side), which owns the definition.
        /// `None` for a single request, for a pair refused before either side was read, for a
        /// refusal behind the route's rule that no one list of its caller makes (`admits`, and
        /// a first decision's shed with no endpoint where the rule takes no worker of a list),
        /// under `budget`, for an encode request shed under `target-worker` where its encode
        /// pass refused the place the number reached or no pair its call named could be sent to,
        /// and for what the call does not place.
        side: Option<PairSide>,
    },
    /// The engine queued the request. A caller that holds no request answers as for overloaded
    /// workers.
    Queued,
    /// An admission of the spec in force holds the request, on the ticket it carries.
    ///
    /// A host that said it holds requests
    /// ([`StageRegistry::holding_requests`](crate::stages::StageRegistry::holding_requests))
    /// keeps the request and its connection, waits for the ticket's turn
    /// ([`InProcess::turn`]) and places the request again with the ticket
    /// ([`PlaceRequest::ticket`]). The ticket is this engine's admission's, or its controller's
    /// where the host asks one (`InProcess::place_asked`): the same calls take both. A host
    /// that holds no request reads a controller's queue as [`Self::Queued`].
    ///
    /// [`InProcess::turn`]: super::InProcess::turn
    /// [`PlaceRequest::ticket`]: super::request::PlaceRequest::ticket
    Held(Ticket),
    /// The caller's admission limit alone left a pair's request no prefill
    /// ([`PairAdmission::has_capacity`](crate::engine::PairAdmission::has_capacity)): a prefill
    /// with an open partner stands but for its limit, and none is under its limit. The request
    /// is not refused: its caller waits for a prefill's room and places it again.
    ///
    /// - A partner is open where the decode side's hard filters keep it, and where the
    ///   binding's all-vetoed rule lifts the overload veto for a decode pool that is over its
    ///   thresholds whole.
    /// - The pair's default answers this too, where the one prefill it took by load is at its
    ///   limit. Outside that default, a prefill at its limit with no open partner makes no
    ///   request wait: a request with no other prefill is answered its shed.
    /// - A rule the request states is asked before the call answers this: at the count of a
    ///   request that names its worker, and else behind the call's first decision.
    /// - A document with no capacity filter never answers this.
    PrefillsFull,
    /// The call's decisions named workers and none of their targets could be sent to when the
    /// call came to it: a target holds where its worker, and a pair's decode beside it, is
    /// ready, let through by its circuit breaker and admitted by its route's rule. A caller
    /// answers that it has no worker for the request.
    ///
    /// For a single request, a pair and an encode request's pair, a rule that answers each
    /// worker one way within a call is not the cause: a request whose rule takes no worker of
    /// a list is shed under `admits`, by its first decision's shed where that stands, or by a
    /// pair's one decision more over the rule's prefills; one whose rule takes some is decided
    /// among them. Under a profile that filters by health a list with no ready worker is shed
    /// by that filter. So this answer is left for a worker that stopped being ready between a
    /// decision's read of it and the send, for a profile that lists no such filter, and for a
    /// rule that refused as a pick a worker it took when it was asked of the list.
    ///
    /// An encode request has no worker also where each decision of its call named an encoder
    /// that could not be sent to.
    NoWorkers,
    /// The engine refused the call's last decision, for the reason it carries: it made none in
    /// its place. Where the call decided again, the decisions it gave up stand behind this one.
    /// The fault is the deciding side's and not the fleet's state: a caller answers that the
    /// decision failed, and gives no retry hint.
    Refused(DecisionRefused),
}

/// What a caller answers by where the name a request was shed under says more than its reason
/// ([`Unplaced::refusal`]). A caller that reads this type reads no name itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refusal {
    /// A limit of the spec in force refused the request: shed under [`ADMISSION_LIMIT`]. A
    /// caller answers that the request is over a rate limit.
    Limit {
        /// The seconds after which a retry may pass the limit: a caller's retry hint. `None`
        /// where no retry helps, which the engine says as a hint of zero under this name.
        retry_after: Option<NonZeroU16>,
    },
    /// An admission of the spec in force holds as many tickets as its cap, and the request
    /// would have taken one: shed under [`ADMISSION`]. A caller answers that the hold is full.
    Full {
        /// The seconds after which a retry may find a ticket: a caller's retry hint, and `None`
        /// where the engine stated none.
        retry_after: Option<NonZeroU16>,
    },
    /// The admission step is closed, at its host's shutdown
    /// ([`InProcess::close_admission`]): shed under [`ADMISSION_CLOSED`]. A caller answers that
    /// it is shutting down.
    ///
    /// [`InProcess::close_admission`]: super::InProcess::close_admission
    Closed {
        /// The seconds after which a retry may find the step open again: a caller's retry hint,
        /// and `None` where the engine stated none.
        retry_after: Option<NonZeroU16>,
    },
    /// An arrival put the request out, and it is not put back: a queue of its admission's
    /// scheduler gives the arrival's priority that right (`can_preempt`), and the request's own
    /// queue lets it be put out (`preemptible`). The request was placed, and its host hears
    /// this where it waits for it
    /// ([`Preemptible::preempted`](super::put_out::Preemptible::preempted)): the wait ends with
    /// a shed under [`ADMISSION_PREEMPTED`], for a request put out behind the first byte of its
    /// answer and for one that its controller's answer placed. A caller answers that the
    /// request was preempted.
    Preempted {
        /// The seconds after which a retry may find room: a caller's retry hint, one second.
        retry_after: Option<NonZeroU16>,
    },
}

/// What the engine declined a request by name for ([`Unplaced::declined`]): the answers a host
/// gives where a decline is no shed of load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Declined {
    /// The policy spec in force binds no plan of the request's kind for its model: the engine's
    /// decline under [`BINDING`], for no side. No worker's state caused it and no retry changes
    /// it: a host answers that the model has no such plan, and gives no retry hint.
    Unbound,
    /// The request names a profile that its binding cannot take: the engine's decline under
    /// [`PROFILE_OVERRIDE`], for any side. The request's own fault and no state of the fleet: a
    /// host answers that it cannot take the name, and gives no retry hint.
    Profile,
    /// Any other decline, with the name the engine declined the request under: a stage, a
    /// picker or a rule that picked nobody, a part of the request the engine does not place, or
    /// the worker the request names that cannot take it ([`TARGET_WORKER`]). A host answers as
    /// it does where a policy of its own declines a request, and its refusal can name what
    /// declined.
    By(&'static str),
}

impl Unplaced {
    /// The engine's typed word of this refusal, where the name the request was shed under has
    /// one: a limit's, a full hold's, a closed step's, or that of a request an arrival put out.
    /// The name alone decides: a shed for the same reason under another name answers `None`,
    /// and its caller answers by the reason.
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

    /// Whether the engine declined the request by name ([`ShedReason::PolicyDeclined`]), and
    /// under which name: the one read of the three names a host answers by ([`BINDING`],
    /// [`PROFILE_OVERRIDE`], [`TARGET_WORKER`]). `None` for a shed of another reason under any
    /// other name, and for an answer that is no shed.
    ///
    /// - `binding` is declined ahead of either side, so it names none ([`Declined::Unbound`]).
    ///   No policy spec that names a stage of that name validates; a stage that answers the
    ///   name all the same, which only a host's own code can put in a plan, reads as the
    ///   engine's own where it declines for no side, and as any other decline where it names
    ///   one.
    /// - `profile-override` is declined whichever side the request names ([`Declined::Profile`]).
    /// - `target-worker` is a decline whatever its reason ([`Declined::By`]): a host's own pass
    ///   answers a target that its policy finds nowhere as that policy's decline.
    ///
    /// The two typed reads share no shed: a shed [`Unplaced::refusal`] reads is no decline here,
    /// whatever its reason. So a host asks them in either order.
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
