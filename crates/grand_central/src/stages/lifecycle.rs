//! The lifecycle of a stage: the calls that tell a stateful stage what became
//! of a decision, of the membership and of a worker's signals. Every call has
//! a default, so a stateless stage writes none.
//!
//! What a call carries (the lease, the outcome, the membership change, the
//! signal) is in `tracking`.

use crate::{
    engine::decision::{Decision, Target},
    tracking::lease::{EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal},
};

/// The lifecycle a stateful stage implements. Every hook defaults to a
/// no-op, so a stateless stage implements nothing.
///
/// A served controller tells a lease's issue, its dispatch, its completion
/// and its release while it holds the turn of the lease's file, and the
/// release of a decode call's issue its decision takes back right after
/// that turn: those hooks are bounded, and call no door of the leases'
/// store. A hook that panics at a dispatch, a completion or a release that
/// a frame brings, at a dispatch deadline's end, or at the release of a
/// lease its decision gives up, is held there: the lease's
/// event stands as applied, and so does one that panics at the issue a
/// dispatch or a decode call brings: that call still hands its host the
/// pick on file. One that panics at another decision's issue, or at the
/// release of a decode call's issue its decision takes back, costs that
/// request its decision.
///
/// The engine of a gateway's own process tells every word of a lease
/// under a catch, the issue of a first decision among them. A hook that
/// panics at one is held and counted, the stages behind it do not hear
/// that word, and the request keeps its decision and its lease. A stage
/// may so hear a lease's dispatch and its end with no issue ahead of them:
/// it matches them by the lease's id, as below.
///
/// Under a sessions rule that says so (`rule_placed: untold`), a stage
/// hears neither the issue nor the dispatch of a single request the rule
/// placed alone: a pin of the request's key followed, or the rule's own
/// assignment. No stage placed that request, as a gateway's sticky map
/// keeps a request it places from the gateway's policy. Its completion and
/// its release are told as any request's, so a stage hears an end whose
/// issue and dispatch it did not hear: a stage matches an end by the
/// lease's id ([`Lease::id`]), and moves no count by an end it cannot
/// match. It is so in a gateway's own process and behind a controller,
/// which keeps the rule's word on the lease it files. A side of a pair
/// the rule placed alone is kept from its stages in the same way, each
/// side by its own decision, in a gateway's own process: a controller
/// takes `told` alone under `pd-pair`.
pub trait Lifecycle: Send + Sync {
    /// The engine issued `decision` under `lease`. Its host filed the
    /// lease as it issued it, in process as behind a served controller:
    /// the lease books its first target from here.
    ///
    /// A pair's decode side whose request asked for it later is not issued
    /// with the pair, and no call here names it then. A decode call issues
    /// it and is told here, where the lease's generation still stands. A
    /// side no call issued goes out as the first pick's, and its dispatch
    /// is its issue: a store that files leases tells it here just ahead of
    /// that dispatch's own word. The decision told then is the pair's pick
    /// as the lease's record keeps it: every target's workers and ranks,
    /// with no trace. The record keeps no position, and each target bears
    /// the default one, 0, as the target of a dispatch's word does: a
    /// stage reads the worker by its id. The lease names the target the
    /// dispatch took.
    ///
    /// A lease told here bears the instant its side was filed, on the
    /// clock of every `issued_micros`. A later decode's is the instant of
    /// its decode call, or the instant its dispatch was told: never the
    /// pair's first decision, and never the date a gateway gives the
    /// dispatch. In process the host states that instant with its call.
    /// The lease's later words keep the instant of the pair's first
    /// decision.
    fn on_decision_issued(&self, _lease: &Lease, _decision: &Decision) {}

    /// The host dispatched to `target` (one of the decision's targets), on
    /// `side`, `since_decision_micros` after the decision on the host's clock
    /// (the wire's own field): a credit dates from the dispatch, not from a
    /// decision a queue may have held. The untaken targets are released by
    /// the host's commit. The lease told names the target the dispatch
    /// took: its `target_index` is that target's index in the pick, and its
    /// [`Lease::booked`] is still the worker its issue booked. A decode
    /// side no call issued was told issued just ahead of this word, on the
    /// target it names ([`Self::on_decision_issued`]). That word was dated
    /// at its telling. This one, and every later word of the lease, keeps
    /// the decision's `issued_micros`, so `issued_micros +
    /// since_decision_micros` still dates the dispatch.
    fn on_dispatched(
        &self,
        _lease: &Lease,
        _target: &Target,
        _side: Side,
        _since_decision_micros: u32,
    ) {
    }

    /// A dispatched side finished, whatever the status.
    fn on_completed(&self, _lease: &Lease, _outcome: &Outcome) {}

    /// The host gave the lease up before its completion. The lease told
    /// names the worker the stages last heard the side on
    /// ([`Lease::booked`]): the one its issue booked, or behind a dispatch
    /// the one the side went to. A stage undoes what it holds of the lease
    /// by that worker. A stage reads no index off a release: behind a
    /// dispatch a single's names the target its dispatch took, and a
    /// pair's decode side is told under index 0, whichever target its
    /// dispatch took. That side states its claim
    /// ([`Lease::session_verdict`]) where it stands on the worker it
    /// claimed, and none behind a dispatch on another worker.
    fn on_released(&self, _lease: &Lease, _reason: ReleaseReason) {}

    /// The host's membership changed. A host may call this under its own
    /// membership lock, as the policy store does: a stage that calls from
    /// here a door of the host that takes that lock waits on itself. A read
    /// that takes no lock does not.
    fn on_membership(&self, _change: &Membership<'_>) {}

    /// A signal about one worker: a load row, a health change or a
    /// gateway's veto. A load row lends its report's named values for
    /// this call alone ([`Signal::Load`]): a stage copies out what it
    /// keeps, and a cell is `Copy`. The values it was lent end with the
    /// call.
    fn on_signal(&self, _signal: &Signal<'_>) {}

    /// Whether the stage keeps a number of each rank's report, which a host
    /// tells it ([`Signal::Load`] with the report's sample instant, and with
    /// the report's named values where the host states them). The engine
    /// over a host's worker lists tells a report that is new before it keeps
    /// the report's snapshot for its decisions, and its own doc names the
    /// reports a decision can read first. `false` by default: a host tells
    /// no report to an engine none of whose stages keeps one, and such a
    /// stage decides the same untold. The engine lists the stage by its
    /// answer at the engine's build: that answer is the stage's for the
    /// engine's life, and a later engine may ask again. A host may tell
    /// such a stage under its own locks: a stage that calls from that word a
    /// door of the host that takes one of them waits on itself.
    fn keeps_loads(&self) -> bool {
        false
    }

    /// Whether the stage decides wrong under a host that makes none of
    /// these calls: `true` for one whose state the calls keep, as the
    /// workers it lists or the bookings it learns from. The standalone
    /// controller makes the membership call and tells a stage of a lease's
    /// issue, of its dispatch, completion and release at its gateway's word,
    /// and of its end at the dispatch deadline, where its answer does not
    /// leave and where its gateway is let go. A host that embeds the engine
    /// makes every call, and under a sessions rule that says so it leaves
    /// out the two the trait's own note names. `false` by
    /// default: a stage that takes a call to shed state early decides the
    /// same without it.
    fn needs_lifecycle(&self) -> bool {
        false
    }

    /// The kinds of event the stage takes ([`EventSet`]). By default a
    /// stage that says it needs the lifecycle's calls
    /// ([`Self::needs_lifecycle`]) takes every word on a lease
    /// ([`EventSet::LEASE`]: the issue, the dispatch, the completion and
    /// the release), and any other stage takes none.
    ///
    /// The engine tells a stage a word on a lease only where the stage
    /// names the word's kind here, whichever host tells the engine. It
    /// cannot see an overridden method: it lists at its build the stages
    /// that take each word, and a word it tells the stages walks that
    /// list. So a stage that implements [`Self::on_decision_issued`],
    /// [`Self::on_dispatched`], [`Self::on_completed`] or
    /// [`Self::on_released`] and declares no need names that call's kind
    /// here, or the engine does not tell it. A stage that declares the
    /// need may name the kinds it takes: each kind left out is a word its
    /// requests do not pay for. A host that decides in its own process
    /// keeps nothing for a word nobody takes: a document none of whose
    /// stages takes one costs a request no lease. The engine lists the
    /// stage by its answer at the engine's build: that answer is the
    /// stage's for the engine's life, and a stage whose answer moves
    /// later is told by the first. A later engine may ask again, and keeps
    /// the stage only where the stage its own build made in that place
    /// named the same words, and answered [`Self::keeps_loads`] the
    /// same: a stage kept is told by its first answers still.
    ///
    /// A change of membership and a signal are told to every stage,
    /// whatever it answers here: no host reads those two kinds of the
    /// answer yet. A load report is a signal apart: the engine over a
    /// host's worker lists tells it to the stages that keep reports and to
    /// no other ([`Self::keeps_loads`]).
    ///
    /// A plugin's stage answers its fallback stage's kinds, and the kinds it
    /// forwards to its plugin. Of the stages made through one binder, the
    /// first scorer or picker forwards every kind the plugin observes, and
    /// the others none. A plugin's stage hands each word it is told on to
    /// its fallback, behind its plugin's call where it makes one, whatever
    /// the fallback names: a fallback may hear a word it does not name, and
    /// none at which that call panics. A plugin's stage answers
    /// [`Self::keeps_loads`] as its fallback answered where the stage was
    /// made, and no where it has none. Where it answers yes, a load report
    /// ([`Signal::Load`]) is its fallback's alone: it makes no plugin's
    /// call for that one word.
    ///
    /// The two answers part for a stage that takes a word only to drop
    /// state early: it decides the same without the call and declares no
    /// need, and it still names the word. Untold, it would keep that
    /// state.
    fn hears(&self) -> EventSet {
        if self.needs_lifecycle() {
            EventSet::LEASE
        } else {
            EventSet::NONE
        }
    }

    /// The part of the stage that hears for something that outlives the
    /// stage, where the stage has one: none by default. A stage holds what
    /// it keeps of a lease, and one a later document's build made anew
    /// holds nothing of a lease issued before it: the engine tells it no
    /// word of that lease. A stage that hands a lease's words on to
    /// something its later build hands them on to as well answers here
    /// the part that hands them on. A plugin's stage does, for its plugin.
    ///
    /// A later document's engine may build anew the profile such a stage
    /// stood in. A stage of the same name it builds in a profile built
    /// anew then hears on in that one's place. The engine tells the part
    /// that stage answers here the later words of each lease the standing
    /// stage of its name heard issued, and of each lease that stage heard
    /// on for in the same way. It tells the part nothing of a lease issued
    /// while no stage of that name stood. A lease's word reaches the stage
    /// whole or its part, and never both.
    ///
    /// The stages are matched by name, one for one in the engine's order,
    /// over one stage table that took no stage between the two builds:
    /// there one name is one stage, and nothing is carried otherwise. Of
    /// the stages of one build that hear for one thing, one answers a
    /// part: a plugin's binder gives its lifecycle to one stage of a
    /// build. The engine tells the part each word of a kind the stage
    /// names ([`Self::hears`]) and asks the part nothing: a part lets a
    /// word it does not take go by. A part takes what the stage's own
    /// hooks would hand on and nothing else of the stage: a plugin's stage
    /// answers no part of its fallback stage. A stage that only wraps
    /// another, and forwards every hook to it, forwards this call too.
    ///
    /// A later document that builds no stage of the name ends the
    /// hearing: what the stage heard for hears no more of the leases in
    /// flight, though a document after it names the stage again. So what
    /// counts by lease bounds the life of a count.
    fn lasting_part(&self) -> Option<&dyn Lifecycle> {
        None
    }
}

/// A boxed stage forwards to the stage it holds.
impl<T: Lifecycle + ?Sized> Lifecycle for Box<T> {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        (**self).on_decision_issued(lease, decision);
    }

    fn on_dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
    ) {
        (**self).on_dispatched(lease, target, side, since_decision_micros);
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        (**self).on_completed(lease, outcome);
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        (**self).on_released(lease, reason);
    }

    fn on_membership(&self, change: &Membership<'_>) {
        (**self).on_membership(change);
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        (**self).on_signal(signal);
    }

    fn keeps_loads(&self) -> bool {
        (**self).keeps_loads()
    }

    fn needs_lifecycle(&self) -> bool {
        (**self).needs_lifecycle()
    }

    fn hears(&self) -> EventSet {
        (**self).hears()
    }

    fn lasting_part(&self) -> Option<&dyn Lifecycle> {
        (**self).lasting_part()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/lifecycle/tests.rs"]
mod tests;
