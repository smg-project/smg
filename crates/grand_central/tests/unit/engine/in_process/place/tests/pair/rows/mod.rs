//! The rows of a pair's request under a document that sheds a list wholly
//! over its thresholds: what the call answers where its first decision
//! sheds the request, as saturated or with no endpoint, or picks workers
//! the rule refuses, and the route's rule takes all, some or none of a
//! list ([`again`]).
//!
//! A row is a prefill list and a decode list. A worker is written by its
//! state and by the rule's word of it. `o` is ready and under its
//! thresholds, `v` is ready and over them, and `u` is not ready. `s` and
//! `m` are ready, under their thresholds and under a liveness doubt: the
//! worker's own for `s`, and a standing veto of its host beside the list
//! for `m`. `w` is ready, over its thresholds and under a doubt of its
//! own. `h` is ready and under its thresholds, under a hold of its host
//! beside the list, which no rule lifts, and `k` is such a worker over its
//! thresholds. `+` says that the rule takes the worker, and `-` that it
//! refuses it. A worker marked `x` pairs with nobody, and every other
//! prefill pairs with every other decode.
//!
//! The gateway's own pair selection judges one list where it finds no pair
//! (`pair_pass`, `model_gateway/src/routers/common/placement.rs:2763`, on
//! main `56773d28d`): the prefills where no prefill the rule takes can take
//! the request (`:2866-2884`), and else the decodes (`:2909-2936`). It
//! judges that list over the rule's workers of it, and whole where the rule
//! takes none of it (`admitted_pool`, `:1831-1852`). Under its shed option
//! it answers its overload shed where the ready workers it judged are all
//! over their thresholds, and that it has no worker else (`failure_from`,
//! `:1710-1722`). A worker under a liveness doubt is ready in that count,
//! and cannot take a request
//! (`model_gateway/src/routers/common/overload.rs:58-97`,
//! `crates/worker/src/identity/basic.rs:444-449`). One behind an open
//! breaker is not ready there, as one under a hold is not here. It holds
//! the prefills that pair with a decode and no other
//! (`model_gateway/src/routers/common/pair_index.rs:158-161`).
//! Each row's answer here is that selection's by its kind: a shed as
//! saturated for its overload shed, and a shed with no endpoint for no
//! worker.
//!
//!
//! The rows run under a document none of whose profiles holds a pair
//! (`in_no_order`): the rule is then asked behind the call's first
//! decision, which is what they hold. Under a profile that holds a pair
//! it is asked of both lists ahead of that decision ([`Ahead`]): the
//! rows' second document holds one by its pickers' turns. One case holds
//! every row's answer there against this document's
//! ([`every_row_is_answered_alike_where_the_rule_is_asked_ahead`]), and
//! one the calls of the rule that the hold adds
//! ([`the_hold_asks_each_list_ahead_and_a_held_calls_shed_asks_no_more`]).
//!
//! [`again`]: super::super::super::pair::again
//! [`Ahead`]: super::super::super::pair::Ahead

use smg_worker::runtime::StallReason;

use super::*;
use crate::engine::in_process::pair::BUFFERS;

mod demands;

/// A shed's reason and the stage it names.
pub(in super::super) type Answer = (ShedReason, &'static str);

/// A list wholly over its thresholds: the first decision's shed, or the
/// shed of a decision held to the rule's workers.
pub(in super::super) const SATURATED: Answer = (ShedReason::Saturated, "not-overloaded");
/// The rule takes no worker of a list.
pub(in super::super) const ADMITS: Answer = (ShedReason::NoEndpoints, "admits");
/// The workers a decision's pass was left are not ready, or the worker
/// with room of the list it judged is under a liveness doubt that nothing
/// lifts for it.
pub(in super::super) const HEALTHY: Answer = (ShedReason::NoEndpoints, "healthy");
/// No prefill that stands pairs with a decode at the request's places, or
/// the worker with room of the list a decision judged pairs with nobody
/// that stands.
pub(in super::super) const PARTNERED: Answer = (ShedReason::NoEndpoints, "partnered");

/// What a row shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Kind {
    /// The rule takes no worker of a list, and the first decision's shed
    /// as saturated is the call's answer.
    Stands,
    /// The rule takes no worker of a list, behind a first decision that
    /// picked or whose shed as saturated does not stand: the request is
    /// shed under the rule's name.
    Told,
    /// The rule takes no worker of a list, and the first decision's shed
    /// with no endpoint is the call's answer.
    Keeps,
    /// The rule takes a worker of each list, and a decision among them
    /// answers.
    Among,
    /// The rule takes only prefills over their thresholds and no decode,
    /// behind a first decision that picked or that shed the request with
    /// no endpoint: one decision more, held to the rule's prefills, sheds
    /// the request as saturated.
    Judged,
    /// The request states no rule.
    Unruled,
}

/// One row: its two lists, whether the request states a rule, the call's
/// answer, and the times the rule is asked.
#[derive(Debug)]
pub(in super::super) struct Row {
    pub(in super::super) name: &'static str,
    pub(in super::super) prefills: &'static str,
    pub(in super::super) decodes: &'static str,
    pub(in super::super) kind: Kind,
    pub(in super::super) answer: Answer,
    pub(in super::super) asked: usize,
}

/// A row: its answer is the gateway's own selection's by its kind.
const fn row(
    name: &'static str,
    prefills: &'static str,
    decodes: &'static str,
    kind: Kind,
    answer: Answer,
    asked: usize,
) -> Row {
    Row {
        name,
        prefills,
        decodes,
        kind,
        answer,
        asked,
    }
}

/// The rows. The gateway's own selection answers by the row's kind in
/// each. Each of its answers was run, by a run of that selection over the
/// row's state which this crate holds no case of: a worker `m` is an `s`
/// there, since that selection has one liveness doubt, the worker's own.
/// It was read and not run for the four rows that state a hold, which
/// say so.
pub(in super::super) const ROWS: [Row; 58] = [
    // The first decision sheds over the prefills.
    row(
        "the prefills over; one of each taken",
        "v+ v-",
        "o+",
        Kind::Among,
        SATURATED,
        3,
    ),
    row(
        "the prefills over; no prefill taken",
        "v- v-",
        "o+",
        Kind::Stands,
        SATURATED,
        2,
    ),
    row(
        "the prefills over; a prefill, no decode",
        "v+ v-",
        "o-",
        Kind::Stands,
        SATURATED,
        3,
    ),
    row(
        "the prefills over; nobody taken",
        "v- v-",
        "o-",
        Kind::Stands,
        SATURATED,
        2,
    ),
    row(
        "the prefills over; a prefill that is not ready alone, no decode",
        "u+ v-",
        "o-",
        Kind::Told,
        ADMITS,
        3,
    ),
    row(
        "the prefills over; a prefill that is not ready alone, and a decode",
        "u+ v-",
        "o+",
        Kind::Among,
        HEALTHY,
        3,
    ),
    // The first decision sheds over the decodes.
    row(
        "the decodes over; one of each taken",
        "o+",
        "v+ v-",
        Kind::Among,
        SATURATED,
        3,
    ),
    row(
        "the decodes over; no prefill taken",
        "o-",
        "v+",
        Kind::Told,
        ADMITS,
        1,
    ),
    row(
        "the decodes over; an open prefill, no decode",
        "o+",
        "v- v-",
        Kind::Stands,
        SATURATED,
        3,
    ),
    row(
        "the decodes over; an over prefill alone, no decode",
        "o- v+",
        "v-",
        Kind::Stands,
        SATURATED,
        3,
    ),
    row(
        "the decodes over; a prefill that is not ready alone, no decode",
        "o- u+",
        "v-",
        Kind::Told,
        ADMITS,
        3,
    ),
    // The first decision picks, and the rule refuses its picks. Where the
    // rule takes only a prefill over its thresholds and no decode, no
    // decision judged the rule's prefills: one more does.
    row(
        "a pick refused; an over prefill alone, no decode",
        "o- v+",
        "o-",
        Kind::Judged,
        SATURATED,
        5,
    ),
    row(
        "a pick refused; an over prefill alone, and a decode",
        "o- v+",
        "o+",
        Kind::Among,
        SATURATED,
        5,
    ),
    row(
        "a pick refused; an open prefill, no decode",
        "o+",
        "o-",
        Kind::Told,
        ADMITS,
        4,
    ),
    row(
        "a pick refused; no prefill taken",
        "o-",
        "o+",
        Kind::Told,
        ADMITS,
        3,
    ),
    // Both lists are over their thresholds: the shed is the prefills'.
    row(
        "both over; no prefill taken",
        "v-",
        "v+",
        Kind::Stands,
        SATURATED,
        1,
    ),
    row(
        "both over; a prefill, no decode",
        "v+",
        "v-",
        Kind::Stands,
        SATURATED,
        2,
    ),
    row(
        "the decodes over; no rule",
        "o+",
        "v+",
        Kind::Unruled,
        SATURATED,
        0,
    ),
    row(
        "the prefills over; no rule",
        "v+",
        "o+",
        Kind::Unruled,
        SATURATED,
        0,
    ),
    // The partners of the one prefill are over their thresholds beside an
    // idle decode that pairs with no prefill: the decode list is not wholly
    // over its thresholds, and the request has no endpoint.
    row(
        "the partners over beside an idle decode apart; no rule",
        "o+",
        "v+ o+x",
        Kind::Unruled,
        PARTNERED,
        0,
    ),
    row(
        "the partners over beside an idle decode apart; the prefill, no decode",
        "o+",
        "v- o-x",
        Kind::Keeps,
        PARTNERED,
        3,
    ),
    row(
        "the partners over beside an idle decode apart; the prefill and the partner",
        "o+",
        "v+ o-x",
        Kind::Among,
        SATURATED,
        3,
    ),
    row(
        "the decodes over; an open prefill and a decode that is not ready alone",
        "o+",
        "v- u+",
        Kind::Among,
        HEALTHY,
        3,
    ),
    row(
        "the prefills over; an over prefill and a decode that is not ready alone",
        "v+",
        "o- u+",
        Kind::Among,
        SATURATED,
        3,
    ),
    row(
        "both over; one of each taken",
        "v+",
        "v+",
        Kind::Among,
        SATURATED,
        2,
    ),
    row(
        "both over; no rule",
        "v+",
        "v+",
        Kind::Unruled,
        SATURATED,
        0,
    ),
    // A worker under a liveness doubt is under its thresholds: its list is
    // not wholly over them, and the request has no endpoint, under the
    // health stage.
    row(
        "the partners over beside a decode under a doubt apart; the prefill, no decode",
        "o+",
        "v- s-x",
        Kind::Keeps,
        HEALTHY,
        3,
    ),
    row(
        "the partners over beside a decode under its host's veto apart; the prefill, no decode",
        "o+",
        "v- m-x",
        Kind::Keeps,
        HEALTHY,
        3,
    ),
    row(
        "the prefills over beside one under a doubt; no prefill taken",
        "v- s-",
        "u+",
        Kind::Keeps,
        HEALTHY,
        2,
    ),
    // A prefill that pairs with no decode is no part of the prefills'
    // count, and no prefill of the rule's: a rule that takes only such
    // prefills is answered as one that takes none, and behind a shed over
    // the prefills its decodes are not asked.
    row(
        "the one prefill over pairs with no decode; no prefill taken",
        "u- v-x",
        "o+",
        Kind::Keeps,
        HEALTHY,
        2,
    ),
    row(
        "the decodes over; the rule's one prefill pairs with no decode",
        "o- o+x",
        "v-",
        Kind::Told,
        ADMITS,
        3,
    ),
    row(
        "the prefills over; the rule's one prefill pairs with no decode",
        "v- v+x",
        "o-",
        Kind::Stands,
        SATURATED,
        2,
    ),
    row(
        "the prefills over; the rule's one prefill pairs with no decode, and a decode",
        "v- v+x",
        "o+",
        Kind::Stands,
        SATURATED,
        2,
    ),
    // The rule's prefills, where it takes no decode.
    row(
        "the decodes over; the rule's one prefill is under a doubt",
        "o- s+",
        "v-",
        Kind::Told,
        ADMITS,
        3,
    ),
    row(
        "the decodes over; the rule's one prefill is under its host's veto",
        "o- m+",
        "v-",
        Kind::Told,
        ADMITS,
        3,
    ),
    row(
        "the prefills over; the rule's second prefill is the ready one, no decode",
        "u+ v+",
        "o-",
        Kind::Stands,
        SATURATED,
        3,
    ),
    row(
        "the decodes over; one of the rule's two prefills is under a doubt",
        "o+ s+",
        "v-",
        Kind::Stands,
        SATURATED,
        3,
    ),
    row(
        "the decodes over; the rule's one prefill is over its thresholds and under a doubt",
        "o- w+",
        "v-",
        Kind::Stands,
        SATURATED,
        3,
    ),
    // A worker under a hold of its host is not ready: no part of a
    // list's count, no prefill of the rule's that could let a shed
    // stand, and none that keeps the rule's prefills from being wholly
    // over their thresholds. The gateway's own selection has no hold,
    // and a gateway hands the engine none. Its answer for these four
    // rows was read and not run: what it answers where that worker is
    // not ready, as one behind an open breaker is not.
    row(
        "the partners over beside a decode under its host's hold apart; the prefill, no decode",
        "o+",
        "v- h-x",
        Kind::Stands,
        SATURATED,
        3,
    ),
    row(
        "the decodes over; the rule's one prefill is under its host's hold",
        "o- h+",
        "v-",
        Kind::Told,
        ADMITS,
        3,
    ),
    // Over its thresholds too, a held prefill is not ready: the hold is
    // read ahead of the thresholds, so the rule's prefills hold no ready
    // worker, and no shed stands by them.
    row(
        "the decodes over; the rule's one prefill is under its host's hold and over its thresholds",
        "o- k+",
        "v-",
        Kind::Told,
        ADMITS,
        3,
    ),
    // The held prefill is under its thresholds and the rule's other one
    // is over them: the hold leaves the second as the rule's one ready
    // prefill, so the rule's prefills are wholly over their thresholds.
    row(
        "the prefills over; the rule's first prefill is under its host's hold, no decode",
        "h+ v+",
        "o-",
        Kind::Stands,
        SATURATED,
        3,
    ),
    // Under no rule the first decision's shed is the answer. A worker
    // under its thresholds keeps the list judged from being wholly over
    // them, one under a doubt and one that is not judged for a pair too.
    row(
        "the partners over beside a decode under a doubt apart; no rule",
        "o+",
        "v+ s+x",
        Kind::Unruled,
        HEALTHY,
        0,
    ),
    row(
        "the prefills over beside one under a doubt; no rule",
        "v+ s+",
        "u+",
        Kind::Unruled,
        HEALTHY,
        0,
    ),
    row(
        "the one prefill over pairs with no decode; no rule",
        "u+ v+x",
        "o+",
        Kind::Unruled,
        HEALTHY,
        0,
    ),
    row(
        "no prefill pairs with a decode, and the prefill is over; no rule",
        "v+",
        "o+x",
        Kind::Unruled,
        PARTNERED,
        0,
    ),
    // A worker over its thresholds and under a doubt is ready in the
    // count, and a prefill that pairs with no decode is no part of it: the
    // list judged is wholly over its thresholds.
    row(
        "the one decode is over and under a doubt; no rule",
        "o+",
        "w+",
        Kind::Unruled,
        SATURATED,
        0,
    ),
    row(
        "the one prefill is over and under a doubt; no rule",
        "w+",
        "o+",
        Kind::Unruled,
        SATURATED,
        0,
    ),
    row(
        "the paired prefill over beside an open one that pairs with no decode; no rule",
        "v+ o+x",
        "o+",
        Kind::Unruled,
        SATURATED,
        0,
    ),
    // Behind a first decision that shed with no endpoint, as behind one
    // that picked: no decision judged the rule's prefills, and one more
    // does.
    row(
        "the partners over beside an idle decode apart; an over prefill alone, no decode",
        "o- v+",
        "v- o-x",
        Kind::Judged,
        SATURATED,
        4,
    ),
    // A decision among the rule's workers of each list asks the one
    // question a first decision asks, over those workers.
    row(
        "the partners over beside an idle decode apart; the prefill and both decodes",
        "o+",
        "v+ o+x",
        Kind::Among,
        PARTNERED,
        3,
    ),
    row(
        "the prefills over beside one under a doubt; one of each taken",
        "v+ s+",
        "u+",
        Kind::Among,
        HEALTHY,
        3,
    ),
    row(
        "a pick refused; the rule's one decode is over and pairs with no prefill",
        "o+",
        "o- v+x",
        Kind::Among,
        SATURATED,
        5,
    ),
    // A first decision that sheds with no endpoint has the rule asked:
    // the rule's workers may be wholly over their thresholds where the
    // whole lists are not.
    row(
        "the one decode is not ready; one of each taken",
        "o+",
        "u+",
        Kind::Among,
        HEALTHY,
        2,
    ),
    row(
        "the one decode is not ready; an over prefill alone, and the decode",
        "o- v+",
        "u+",
        Kind::Among,
        SATURATED,
        3,
    ),
    // A first decision's shed over a list whose one ready worker is under
    // a doubt too, or beside a prefill that pairs with no decode, stands
    // as any.
    row(
        "the one prefill is over and under a doubt; no prefill taken",
        "w-",
        "o+",
        Kind::Stands,
        SATURATED,
        1,
    ),
    row(
        "the one decode is over and under a doubt; the prefill, no decode",
        "o+",
        "w-",
        Kind::Stands,
        SATURATED,
        2,
    ),
    row(
        "the paired prefill over beside an open one that pairs with no decode; no prefill taken",
        "v- o-x",
        "o+",
        Kind::Stands,
        SATURATED,
        2,
    ),
];

/// One worker of a row.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct Stated {
    /// `o`, `v`, `u`, `s`, `m`, `w`, `h` or `k`.
    state: char,
    /// Whether the route's rule takes the worker.
    pub(in super::super) taken: bool,
    /// Whether the worker pairs with nobody.
    pub(in super::super) apart: bool,
}

impl Stated {
    /// Puts `worker` in the row's state for it. A standing veto of its
    /// host is no state of the worker, and nor is its hold: they stand
    /// beside the list ([`masked`], [`holds`]).
    pub(in super::super) fn set(self, worker: &dyn Worker) {
        if matches!(self.state, 'v' | 'w' | 'k') {
            worker.set_overloaded(true);
        }
        if self.state == 'u' {
            worker.set_status(WorkerStatus::NotReady);
        }
        if matches!(self.state, 's' | 'w') {
            worker.set_stall(Some(StallReason::Wedged));
        }
    }
}

/// The workers one list of a row states, in the list's order.
pub(in super::super) fn stated(list: &str) -> Vec<Stated> {
    let worker = |token: &str| {
        let mut chars = token.chars();
        let (state, rule, apart) = (chars.next(), chars.next(), chars.next());
        assert!(
            matches!(state, Some('o' | 'v' | 'u' | 's' | 'm' | 'w' | 'h' | 'k'))
                && matches!(rule, Some('+' | '-'))
                && matches!(apart, None | Some('x'))
                && chars.next().is_none(),
            "a worker of a row: {token}"
        );
        Stated {
            state: state.unwrap_or('o'),
            taken: rule == Some('+'),
            apart: apart.is_some(),
        }
    };
    list.split_whitespace().map(worker).collect()
}

/// The pair classes of a row's two lists: every prefill that pairs pairs
/// with every decode that pairs, and a worker apart pairs with nobody.
pub(in super::super) fn partners(prefills: &[Stated], decodes: &[Stated]) -> PartnerClasses {
    let paired = (0..).zip(decodes).filter(|(_, decode)| !decode.apart);
    let paired: Vec<u32> = paired.map(|(place, _)| place).collect();
    let of = |prefill: &Stated| if prefill.apart { &[][..] } else { &paired[..] };
    PartnerClasses::number(decodes.len(), prefills.iter().map(of))
}

/// The places of a list's workers that a standing veto of their host
/// masks, as the host states them beside the list: a row its hold stands
/// on is a row of the mask too.
pub(in super::super) fn masked(list: &[Stated]) -> Vec<u32> {
    let masked = (0..)
        .zip(list)
        .filter(|(_, worker)| matches!(worker.state, 'm' | 'h' | 'k'));
    masked.map(|(place, _)| place).collect()
}

/// The places of a list's workers that a hold of their host stands on, as
/// the host states them beside the list.
pub(in super::super) fn holds(list: &[Stated]) -> Vec<u32> {
    let held = (0..)
        .zip(list)
        .filter(|(_, worker)| matches!(worker.state, 'h' | 'k'));
    held.map(|(place, _)| place).collect()
}

/// The stock pair document of `power_of_two` on both sides: neither
/// picker takes turns, and each draws two rows, so no scorer holds a pair
/// either. A rule is asked behind the call's first decision. Under a
/// binding that sheds a list wholly over its thresholds where `sheds`,
/// and steers to it else.
fn in_no_order(sheds: bool) -> &'static InProcess {
    stock("power_of_two", sheds)
}

/// The stock pair document of `round_robin` on both sides, as
/// [`in_no_order`]'s is: both pickers take turns, so a rule is asked of
/// both lists ahead of the call's first decision.
fn round_robin(sheds: bool) -> &'static InProcess {
    stock("round_robin", sheds)
}

/// The stock pair document of the preset `picks` on both sides, under a
/// binding that sheds a list wholly over its thresholds where `sheds`, and
/// steers to it else.
fn stock(picks: &str, sheds: bool) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets(picks, picks).expect("presets");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: sheds,
        ..OverloadSpec::default()
    });
    hosted(engine_of(&document))
}

/// The shed `engine` answers a pair's request over a row's two lists, and
/// the times the request's rule was asked.
fn asked_under(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
) -> (Answer, usize) {
    let (unplaced, asked) = unplaced_under(engine, prefills, decodes, ruled);
    (shed_of(Err(unplaced)), asked)
}

/// [`asked_under`] with the call's whole answer, which says the shed's
/// side too.
fn unplaced_under(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
) -> (Unplaced, usize) {
    let (answer, asked) = answered_under(engine, prefills, decodes, ruled);
    (answer.expect_err("no placement"), asked)
}

/// What `engine` answers a pair's request over a row's two lists, and the
/// times the request's rule was asked: the places of the pair it is
/// placed on, or the call's whole answer.
fn answered_under(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
) -> (Result<(usize, usize), Unplaced>, usize) {
    answered_lending(engine, prefills, decodes, ruled, None)
}

/// [`answered_under`] for a request that lends `cell` beside its rule,
/// where it has one.
fn answered_lending(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    cell: Option<&RuleCell>,
) -> (Result<(usize, usize), Unplaced>, usize) {
    answered_by(engine, prefills, decodes, ruled, None, &Open, cell)
}

/// [`answered_lending`] for a host that admits by `admission` and holds
/// the list of the side `no_place` to no place: it states an empty list of
/// places beside that list ([`PairLists::prefill_places`],
/// [`PairLists::decode_places`]).
fn answered_by(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    no_place: Option<PairSide>,
    admission: &dyn PairAdmission,
    cell: Option<&RuleCell>,
) -> (Result<(usize, usize), Unplaced>, usize) {
    let (prefills, decodes) = (stated(prefills), stated(decodes));
    let lists = Lists::of(prefills.len(), decodes.len());
    let classes = partners(&prefills, &decodes);
    let (prefill_stalled, decode_stalled) = (masked(&prefills), masked(&decodes));
    let (prefill_held, decode_held) = (holds(&prefills), holds(&decodes));
    let none = |side| (no_place == Some(side)).then_some(&[][..]);
    let pair = PairLists {
        prefill_stalled: &prefill_stalled,
        prefill_held: &prefill_held,
        prefill_places: none(PairSide::Prefill),
        decode_stalled: &decode_stalled,
        decode_held: &decode_held,
        decode_places: none(PairSide::Decode),
        ..lists.under(&classes, admission)
    };
    let mut taken = Vec::new();
    for (at, worker) in prefills.iter().enumerate() {
        worker.set(lists.prefills[at].as_ref());
        if worker.taken {
            taken.push(lists.prefill_id(at));
        }
    }
    for (at, worker) in decodes.iter().enumerate() {
        worker.set(lists.decodes[at].as_ref());
        if worker.taken {
            taken.push(lists.decode_id(at));
        }
    }
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        taken.contains(&worker_id(worker))
    };
    let request = PlaceRequest {
        admits: if ruled { Some(&admits) } else { None },
        admits_kept: cell,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placed = engine.place(&request);
    let answer = placed.map(|placement| lists.places(&placement));
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    (answer, asked.get())
}

/// The shed a call answered.
pub(in super::super) fn shed_of(placed: Result<Placement<'_>, Unplaced>) -> Answer {
    match placed.err() {
        Some(Unplaced::Shed {
            reason, emptied_by, ..
        }) => (reason, emptied_by),
        other => panic!("a shed, and not {other:?}"),
    }
}

/// The rows of `kind` that `asked` answers otherwise than the row says,
/// each with what it answered: none, where the rows hold.
pub(in super::super) fn failing(
    kind: Kind,
    asked: impl Fn(&Row, bool) -> (Answer, usize),
) -> Vec<String> {
    let mut rows = ROWS.iter().filter(|row| row.kind == kind).peekable();
    assert!(rows.peek().is_some(), "a row of {kind:?}");
    let failed = rows.filter_map(|row| {
        let answered = asked(row, row.kind != Kind::Unruled);
        let said = (row.answer, row.asked);
        (answered != said).then(|| format!("{}: {answered:?}, and not {said:?}", row.name))
    });
    failed.collect()
}

/// Holds every row of `kind` as a pair's request under a binding that
/// sheds: one engine answers them all, each over lists of its own.
fn held(kind: Kind) {
    let engine = in_no_order(true);
    let asked = |row: &Row, ruled| asked_under(engine, row.prefills, row.decodes, ruled);
    let failed = failing(kind, asked);
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Under a picker that takes turns the rule is asked of both lists ahead
/// of the call's first decision, and every row keeps its whole answer,
/// the shed's side too: the one it has under a document neither of whose
/// pickers takes turns, under either word of the binding. Where the rule
/// takes no worker of a list, or no prefill that pairs with a decode,
/// the hold keeps nothing and the call goes on as it did. Where it takes
/// a worker of each, the call's first decision is the one held to them,
/// which was its second: where it sheds the request, that shed answers
/// the call, and no decision more is made.
#[test]
fn every_row_is_answered_alike_where_the_rule_is_asked_ahead() {
    for sheds in [true, false] {
        let (turns, keeps) = (round_robin(sheds), in_no_order(sheds));
        for row in &ROWS {
            let ruled = row.kind != Kind::Unruled;
            let (answered, _) = answered_under(turns, row.prefills, row.decodes, ruled);
            let (said, _) = answered_under(keeps, row.prefills, row.decodes, ruled);
            // A shed is held whole. A row a binding that steers places
            // is placed under both: each picker picks its own pair.
            assert_eq!(answered.err(), said.err(), "{}; sheds: {sheds}", row.name);
        }
    }
}

/// With a cell lent beside its rule every ruled row keeps its whole
/// answer, at the request that fills the cell and at the one that reads
/// it: what the hold tests of the places a rule takes, it tests of the
/// kept ones. Each request lays the row's lists anew, at the same places.
#[test]
fn every_row_is_answered_alike_with_a_cell_lent() {
    for sheds in [true, false] {
        let turns = round_robin(sheds);
        for row in ROWS.iter().filter(|row| row.kind != Kind::Unruled) {
            let (said, _) = answered_under(turns, row.prefills, row.decodes, true);
            let cell = RuleCell::new();
            for request in ["fills", "reads"] {
                let (answered, _) =
                    answered_lending(turns, row.prefills, row.decodes, true, Some(&cell));
                let row = format!("{}; sheds: {sheds}; the request that {request}", row.name);
                assert_eq!(answered.err(), said.err(), "{row}");
            }
        }
    }
}

/// What the hold costs a request in calls of its rule, under a picker
/// that takes turns. Ahead of the first decision the rule is asked of
/// each prefill once, and of each decode once where a prefill it takes
/// pairs with a decode. Where it takes a worker of each list, the first
/// decision judged the rule's workers alone, and its shed answers the
/// call: the rule is asked no more, whether the hold kept places or the
/// rule refused no worker. Where nothing could be held the call asks as
/// it did: behind a first decision that sheds the request the routine
/// asks the rule once more, of both lists whole. Five rows, each with the
/// calls its row counts behind a first decision.
#[test]
fn the_hold_asks_each_list_ahead_and_a_held_calls_shed_asks_no_more() {
    let engine = round_robin(true);
    let ahead = |prefills, decodes| asked_under(engine, prefills, decodes, true);
    // No prefill taken: the two prefills ahead, and no decode.
    assert_eq!(ahead("v- v-", "o+"), (SATURATED, 2 + 2));
    // The one prefill taken pairs with no decode: no decode is asked.
    assert_eq!(ahead("v- v+x", "o+"), (SATURATED, 2 + 2));
    // A prefill and no decode: the three workers ahead.
    assert_eq!(ahead("v+ v-", "o-"), (SATURATED, 3 + 3));
    // No worker refused: the two ahead, and the held decision's shed
    // stands with no ask more.
    assert_eq!(ahead("v+", "v+"), (SATURATED, 2));
    // One of each taken beside a prefill refused: the three ahead, and
    // the shed of the decision held to the kept prefill stands so too.
    assert_eq!(ahead("v+ v-", "o+"), (SATURATED, 3));
}

/// A request that lends a cell beside its rule is marked held to the
/// rule's workers by the cell's word of the two lists, as one that lends
/// none is by the rule's own: its first decision's shed answers the call,
/// and the rule is asked no more. The two held rows of the case above,
/// each by the request that fills its cell and by one that reads it. The
/// first asks the rule of both lists ahead, as with no cell. The second
/// asks it of no worker, but in a build with debug assertions, whose own
/// check of the cell asks both lists again.
#[test]
fn a_held_call_that_lends_a_cell_keeps_its_first_shed() {
    let engine = round_robin(true);
    for (prefills, decodes, ahead) in [("v+", "v+", 2), ("v+ v-", "o+", 3)] {
        let cell = RuleCell::new();
        let lending = || {
            let (answer, asked) = answered_lending(engine, prefills, decodes, true, Some(&cell));
            (shed_of(Err(answer.expect_err("no placement"))), asked)
        };
        let looks = if cfg!(debug_assertions) { ahead } else { 0 };
        let row = format!("{prefills} | {decodes}");
        assert_eq!(lending(), (SATURATED, ahead), "{row}: fills");
        assert_eq!(lending(), (SATURATED, looks), "{row}: reads");
    }
}

/// A first decision's shed as saturated stands where the rule takes no
/// worker of a list, in two cases, and in both that decision said a list.
/// The rule takes no prefill that pairs with a decode, and the shed was
/// made over the prefills. Or the rule takes such a prefill and no decode,
/// and its prefills let the shed stand: one of them can take the request
/// and the shed was made over the decodes, or none can, one is ready and
/// every ready one is over its thresholds. No decision among the rule's
/// workers can be made there. The rule is asked of the prefills alone in
/// the first case, and of both lists in the second.
///
/// The gateway's own selection answers its overload shed in each of these
/// rows (`model_gateway/src/routers/common/placement.rs`, on main
/// `56773d28d`). Where the rule takes no prefill that pairs with a decode
/// it judges the prefill list whole (`:2866-2884`, `admitted_pool` at
/// `:1831-1852`), and the list is wholly over its thresholds. Where no
/// prefill the rule takes can take the request it judges the rule's
/// prefills (`:2866-2884`), one under a liveness doubt among them. Where
/// one can and the rule takes no decode it judges the decode list whole
/// (`:2909-2936`), and that list is wholly over its thresholds. The shed
/// is its answer under its shed option (`failure_from`, `:1710-1722`;
/// `model_gateway/src/routers/common/overload.rs:58-97`).
#[test]
fn a_saturated_shed_stands_where_the_rule_takes_no_worker_of_a_list() {
    held(Kind::Stands);
}

/// A shed that stands names the side of the list the gateway's own
/// selection judges in its row, which is the role it refuses the pair for
/// (`pair_pass` in `model_gateway/src/routers/common/placement.rs`): the
/// prefill's where the rule takes no prefill that pairs with a decode and
/// where no prefill it takes can take the request, and the decode's where
/// one can and the rule takes no decode. The four rows named here stand
/// for the decodes, and every other for the prefills.
///
/// In two of those the decision itself shed over the decodes: the rule's
/// one prefill is over its thresholds beside an idle prefill it refuses.
/// The shed stands for the prefills there, whichever list the decision
/// said ([`stands`](super::super::super::pair::stands)).
#[test]
fn a_shed_that_stands_names_the_side_of_the_list_it_stands_for() {
    const FOR_THE_DECODES: [&str; 4] = [
        "the decodes over; an open prefill, no decode",
        "the decodes over; one of the rule's two prefills is under a doubt",
        "the partners over beside a decode under its host's hold apart; the prefill, no decode",
        "the one decode is over and under a doubt; the prefill, no decode",
    ];
    const TURNED: [&str; 2] = [
        "the decodes over; an over prefill alone, no decode",
        "the decodes over; the rule's one prefill is over its thresholds and under a doubt",
    ];
    let engine = in_no_order(true);
    let side_of = |row: &Row, ruled| match unplaced_under(engine, row.prefills, row.decodes, ruled)
    {
        (Unplaced::Shed { side, .. }, _) => side,
        other => panic!("{}: a shed, and not {other:?}", row.name),
    };
    let mut named = 0;
    for row in ROWS.iter().filter(|row| row.kind == Kind::Stands) {
        let decodes = FOR_THE_DECODES.contains(&row.name);
        named += usize::from(decodes) + usize::from(TURNED.contains(&row.name));
        let held = if decodes {
            PairSide::Decode
        } else {
            PairSide::Prefill
        };
        assert_eq!(side_of(row, true), Some(held), "{}", row.name);
        // With no rule the decision's own shed is the answer, with the
        // side the decision names.
        let own = if TURNED.contains(&row.name) {
            PairSide::Decode
        } else {
            held
        };
        assert_eq!(side_of(row, false), Some(own), "{}: no rule", row.name);
    }
    assert_eq!(named, 6, "each row named here is a row that stands");
}

/// A rule that takes no worker of a list is told by name where no shed of
/// the first decision is the answer: the request is shed with no endpoint,
/// under `admits`. So it is behind a first decision that picked. So it is
/// behind a shed as saturated that does not stand: one made over the
/// decodes where the rule takes no prefill that pairs, and one of either
/// list where the rule takes no decode and its prefills do not let it
/// stand, since none of them is ready, or one is under its thresholds and
/// under a liveness doubt.
///
/// The gateway's own selection answers that it has no worker in these
/// rows.
#[test]
fn a_rule_that_takes_no_worker_of_a_list_is_told_where_no_shed_stands() {
    held(Kind::Told);
}

/// A first decision's shed with no endpoint stands where the rule takes
/// no worker of a list: the rule is asked, of the prefills alone where it
/// takes none of them and of both lists else, and no decision can be made
/// among its workers. The shed names the stage that decision named: the
/// health stage where the worker with room of the list it judged is under
/// a liveness doubt or is not ready, and `partnered` where that worker is
/// an idle decode that pairs with no prefill.
///
/// The gateway's own selection answers that it has no worker in these
/// rows.
#[test]
fn a_shed_with_no_endpoint_stands_where_the_rule_takes_no_worker_of_a_list() {
    held(Kind::Keeps);
}

/// A first decision's shed with no endpoint made where no prefill of the
/// lists pairs with a decode answers the call as it is: the rule is not
/// asked, whatever it would take, and the shed keeps its stage and its
/// side, as under no rule. No rule changes that the lists pair nowhere,
/// and no decision among a rule's workers could pair. So it is for a
/// list that holds no worker, and under either word of the binding. So
/// it is under a picker that takes turns too: no rule is asked ahead of
/// a decision over such lists.
///
/// The gateway's own pair selection asks three tests of its lists whole,
/// in this order, ahead of any judgment its filter narrows: a prefill
/// list with no worker is refused for the prefill's role, a decode list
/// with no worker for the decode's, and lists where no prefill pairs
/// with a decode for the decode's too (`pair_pass` in
/// `model_gateway/src/routers/common/placement.rs`).
#[test]
fn a_shed_made_where_no_prefill_pairs_answers_ahead_of_the_rule() {
    const LISTS: [(&str, &str, PairSide); 8] = [
        ("o+", "o+x", PairSide::Decode),
        ("o-", "o-x", PairSide::Decode),
        ("v+ s-", "u+x o-x", PairSide::Decode),
        ("o+x u-x", "o+ v-", PairSide::Decode),
        ("o+", "", PairSide::Decode),
        ("o-", "", PairSide::Decode),
        ("", "o+", PairSide::Prefill),
        ("", "o-", PairSide::Prefill),
    ];
    let engines = [
        in_no_order(true),
        in_no_order(false),
        round_robin(true),
        round_robin(false),
    ];
    for engine in engines {
        for (prefills, decodes, side) in LISTS {
            let (unruled, _) = unplaced_under(engine, prefills, decodes, false);
            let ruled = unplaced_under(engine, prefills, decodes, true);
            assert_eq!(ruled, (unruled, 0), "{prefills} | {decodes}");
            let named = match unruled {
                Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    side,
                    ..
                } => side,
                other => panic!("a shed with no endpoint, and not {other:?}"),
            };
            assert_eq!(named, Some(side), "{prefills} | {decodes}");
        }
    }
}

/// A decode list that holds no worker answers ahead of the rule by the
/// list's own test, whatever the classes say. The host numbered its
/// classes for a decode list of one worker, which the prefill pairs with,
/// and lends a decode list of none. The prefill's class is then of one
/// that pairs, and nothing pairs among the lists lent. The shed keeps
/// the decode's side, and the rule is not asked, under either word of
/// the binding.
#[test]
fn an_empty_decode_list_answers_ahead_of_the_rule_whatever_its_classes_say() {
    let engines = [
        in_no_order(true),
        in_no_order(false),
        round_robin(true),
        round_robin(false),
    ];
    for engine in engines {
        let lists = Lists::of(1, 0);
        let classes = PartnerClasses::number(1, [&[0_u32][..]]);
        let asked = Cell::new(0);
        let admits = |_: &dyn Worker| {
            asked.set(asked.get() + 1);
            true
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placed = engine.place(&request);
        assert!(
            matches!(
                placed,
                Err(Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    side: Some(PairSide::Decode),
                    ..
                })
            ),
            "{placed:?}"
        );
        assert_eq!(asked.get(), 0, "the rule is not asked");
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// A rule that takes only prefills over their thresholds and no decode
/// is judged by one decision more, where no decision judged the rule's
/// prefills: the first picked workers the rule refuses, or shed the
/// request with no endpoint over the lists whole. The call holds one
/// decision to the rule's prefills, with no decode lent: under a binding
/// that sheds it sheds the request as saturated over the prefills, and
/// that shed is the answer, for the prefill side. The rule is asked no
/// more for it.
///
/// The gateway's own selection judges the rule's prefills first where
/// none of them can take the request, and answers its overload shed for
/// the prefill's role (`pair_pass` in
/// `model_gateway/src/routers/common/placement.rs`, where no prefill is
/// eligible).
#[test]
fn a_rule_of_prefills_over_their_thresholds_alone_is_judged_by_one_decision_more() {
    held(Kind::Judged);
    let engine = in_no_order(true);
    for row in ROWS.iter().filter(|row| row.kind == Kind::Judged) {
        let (unplaced, _) = unplaced_under(engine, row.prefills, row.decodes, true);
        let side = match unplaced {
            Unplaced::Shed { side, .. } => side,
            other => panic!("{}: a shed, and not {other:?}", row.name),
        };
        assert_eq!(side, Some(PairSide::Prefill), "{}", row.name);
    }
}

/// Under a binding that steers, the decision held to the rule's prefills
/// sheds no request as saturated, and the answer stays what it was: the
/// shed under the rule's name behind a first decision that picked, and
/// the first decision's own shed behind one that shed the request with no
/// endpoint. The gateway's own selection sheds for overload under its shed
/// option alone.
#[test]
fn a_rule_of_prefills_over_their_thresholds_alone_keeps_its_answer_under_a_binding_that_steers() {
    let engine = in_no_order(false);
    assert_eq!(asked_under(engine, "o- v+", "o-", true), (ADMITS, 5));
    assert_eq!(asked_under(engine, "o- v+", "v- o-x", true), (PARTNERED, 4));
}

/// A rule that takes a worker of each list is answered by the call's next
/// decision, made among them, by the one question a first decision asks:
/// its shed as saturated where the list judged among them is wholly over
/// its thresholds, and its shed with no endpoint else. So it is behind a
/// first decision that shed the request with no endpoint too: the rule's
/// workers may be wholly over their thresholds where the whole lists are
/// not.
#[test]
fn a_rule_that_takes_a_worker_of_each_list_is_answered_by_the_next_decision() {
    held(Kind::Among);
}

/// A pair that states no rule keeps its first decision's shed: as
/// saturated where the one list judged is wholly over its thresholds, and
/// with no endpoint else.
#[test]
fn a_pair_with_no_rule_keeps_the_shed_of_its_first_decision() {
    held(Kind::Unruled);
}

/// A first decision that sheds the request with no endpoint has the rule
/// asked, and the call's next decision is made among the rule's workers.
/// The one partner is under a liveness doubt beside an idle decode that
/// pairs with no prefill. Over the whole lists the decode list is not
/// refused on every worker, so the pair's default crosses no doubt, and
/// the first decision sheds the request under the health stage: under no
/// rule that shed is the answer. The rule takes the prefill and the
/// partner. Among those alone the default crosses the doubt, and the
/// request is placed on the two.
///
/// The gateway's own pair selection narrows its lists by the route's
/// filter ahead of every judgment of a worker, and its fallback pairs the two
/// (`pair_pass` and `relaxed_pair` in
/// `model_gateway/src/routers/common/placement.rs`).
#[test]
fn a_rule_asked_behind_a_shed_with_no_endpoint_pairs_across_a_doubt() {
    let engine = in_no_order(true);
    let placed = answered_under(engine, "o+", "s+ o-x", true);
    assert_eq!(placed, (Ok((0, 0)), 5));
    assert_eq!(asked_under(engine, "o+", "s+ o-x", false), (HEALTHY, 0));
}

/// The decision made among the rule's workers behind such a shed may
/// answer that the prefills are full, on which a host waits for room.
/// The lists are the ones above, and the one prefill is at its host's
/// admission limit. Under no rule the first decision's shed is the
/// answer, for the decode side. The rule takes the prefill and its
/// partner. Among those alone the default crosses the doubt, the pair is
/// the prefill's at its limit, and the request waits.
///
/// The gateway's own pair selection waits for such a prefill too. It
/// narrows its lists by the route's filter first, its fallback pairs the
/// two, and it asks the prefill's limit behind the pair (`pair_pass` and
/// `relaxed_pair` in `model_gateway/src/routers/common/placement.rs`).
/// That is read from those lines and not run.
#[test]
fn a_rule_asked_behind_a_shed_with_no_endpoint_may_find_its_prefills_full() {
    let engine = in_no_order(true);
    let answered = |ruled: bool| {
        let (prefills, decodes) = (stated("o+"), stated("s+ o-x"));
        let lists = Lists::of(prefills.len(), decodes.len());
        let classes = partners(&prefills, &decodes);
        for (at, worker) in decodes.iter().enumerate() {
            worker.set(lists.decodes[at].as_ref());
        }
        let taken = [lists.prefill_id(0), lists.decode_id(0)];
        let admits = |worker: &dyn Worker| taken.contains(&worker_id(worker));
        let full = Gates(|_| false, |_| true);
        let request = PlaceRequest {
            admits: if ruled { Some(&admits) } else { None },
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &full)))
        };
        engine.place(&request).err()
    };
    assert_eq!(answered(true), Some(Unplaced::PrefillsFull));
    let unruled = answered(false);
    assert!(
        matches!(
            unruled,
            Some(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                emptied_by: "healthy",
                side: Some(PairSide::Decode),
                ..
            })
        ),
        "{unruled:?}"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Under a binding that steers to a list wholly over its thresholds, no
/// shed of a pair is saturated, and a decision says no list. The one
/// prefill is over its thresholds and the one decode is not ready, so the
/// binding has no pair to steer to: the first decision sheds the request
/// with no endpoint, under `partnered`, since the prefill has room to be
/// steered to and pairs with nobody that stands. The rule takes no
/// prefill, and that shed is the answer. Under a binding that sheds the
/// same request is shed as saturated, and that shed stands.
///
/// The gateway's own selection sheds for overload under its shed option
/// alone (`failure_from`,
/// `model_gateway/src/routers/common/placement.rs:1710-1722`, on main
/// `56773d28d`).
#[test]
fn a_binding_that_steers_sheds_no_pair_as_saturated() {
    assert_eq!(
        asked_under(in_no_order(false), "v-", "u+", true),
        (PARTNERED, 1)
    );
    assert_eq!(
        asked_under(in_no_order(true), "v-", "u+", true),
        (SATURATED, 1)
    );
}

/// A decision's word of the list it shed over is that decision's alone. A
/// first call's decision sheds over the prefills, and that shed stands. A
/// second call on the same thread sheds over its decodes, and its rule
/// takes no prefill: the request is shed under the rule's name. With the
/// word of the call before, which named the prefills, it would keep its
/// shed.
#[test]
fn a_decisions_word_of_its_shed_is_not_read_by_the_next_call() {
    let engine = in_no_order(true);
    assert_eq!(asked_under(engine, "v- v-", "o+", true), (SATURATED, 2));
    assert_eq!(asked_under(engine, "o-", "v+", true), (ADMITS, 1));
}

/// The call reads its decision's word of the shed ahead of the rule. The
/// rule here places another pair on the calling thread while it is asked
/// of the first prefill, and that pair's decision picks: it says no list.
/// The first call's shed over its prefills stands all the same.
#[test]
fn the_decisions_word_is_read_ahead_of_the_rule() {
    let engine = in_no_order(true);
    let lists = Lists::of(2, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    for prefill in lists.prefills.iter() {
        prefill.set_overloaded(true);
    }
    let other = Lists::of(1, 1);
    let other_classes = other.every();
    let placed = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        if placed.get() == 0 {
            let pair = other.under(&other_classes, &Open);
            let request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
            let placement = engine.place(&request).expect("an open pair");
            assert_eq!(other.places(&placement), (0, 0));
        }
        placed.set(placed.get() + 1);
        worker_id(worker) == lists.decode_id(0)
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    assert_eq!(shed_of(engine.place(&request)), SATURATED);
    assert_eq!(placed.get(), 2, "the two prefills, and no decode");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The routine reads the rule's prefills behind the decision, and a prefill
/// that came under its thresholds in between keeps no shed over the
/// prefills. The rule takes the one prefill and no decode, and frees that
/// prefill while it is asked of it. The decision shed over the prefills,
/// and the prefill can take the request by the routine's read: the
/// gateway's own selection would then judge the decodes
/// (`model_gateway/src/routers/common/placement.rs:2909-2936`, on main
/// `56773d28d`), which that decision did not count. The request is shed
/// under the rule's name. A rule that leaves the prefill over its
/// thresholds keeps the decision's shed.
#[test]
fn a_prefill_that_comes_free_behind_the_decision_keeps_no_shed_over_the_prefills() {
    let engine = in_no_order(true);
    let asked = |frees: bool| {
        let lists = Lists::of(1, 1);
        let classes = lists.every();
        let pair = lists.under(&classes, &Open);
        lists.prefills[0].set_overloaded(true);
        let admits = |worker: &dyn Worker| {
            let prefill = worker_id(worker) == lists.prefill_id(0);
            if prefill && frees {
                lists.prefills[0].set_overloaded(false);
            }
            prefill
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        shed_of(engine.place(&request))
    };
    assert_eq!(asked(true), ADMITS);
    assert_eq!(asked(false), SATURATED);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The decision's count of a list is not read again behind the rule. The
/// rule takes no prefill, and frees the one prefill while it is asked of
/// it: the decision shed over the prefills as it counted them, and that
/// shed stands. The rule's own prefills are the one read that is fresh
/// ([`a_prefill_that_comes_free_behind_the_decision_keeps_no_shed_over_the_prefills`]).
///
/// The gateway's own selection asks its filter first and judges the list
/// behind it
/// (`model_gateway/src/routers/common/placement.rs:2866-2884`, on main
/// `56773d28d`): over the prefill as the rule left it, it would answer
/// that it has no worker. That is read from its lines and not run. Over
/// one state of the lists the two answer alike ([`ROWS`]).
///
/// Under a picker that takes turns the rule is asked ahead of the
/// decision, as that selection asks its filter. The decision then counts
/// the prefill as the rule left it and picks, the rule refuses the pick,
/// and the request is shed under the rule's name.
#[test]
fn the_decisions_count_of_a_list_is_not_read_again_behind_the_rule() {
    for (engine, said) in [(in_no_order(true), SATURATED), (round_robin(true), ADMITS)] {
        let lists = Lists::of(1, 1);
        let classes = lists.every();
        let pair = lists.under(&classes, &Open);
        lists.prefills[0].set_overloaded(true);
        let admits = |worker: &dyn Worker| {
            if worker_id(worker) == lists.prefill_id(0) {
                lists.prefills[0].set_overloaded(false);
            }
            false
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        assert_eq!(shed_of(engine.place(&request)), said);
        assert!(!lists.prefills[0].routing_state().overloaded);
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// A list its host holds to no place is a list the rule takes no worker
/// of: the host states an empty list of places beside it, where the rule
/// refuses no worker and takes none. No call is marked held to the rule's
/// workers over such lists ([`Ahead`](super::super::super::pair::Ahead)).
/// Its first decision's shed goes to the routine behind an ask under
/// either picker, and that routine finds no worker of the list. A shed
/// with no endpoint then answers the call with no side, and a shed as
/// saturated gives way to the shed under the rule's name. Six states
/// under a binding that sheds, each with the answer it had before a held
/// call's shed stood, and with the rule's calls: under a picker that
/// takes turns, then under one that keeps no order.
///
/// The prefills held to no place, in two states. The decision finds no
/// prefill and names no stage, whatever the decodes are. Under a picker
/// that takes turns the rule is asked of the decodes ahead, and of no
/// worker behind the decision. Under one that keeps no order it is asked
/// of nobody.
///
/// The decodes held to no place, in four. An open prefill pairs with
/// nobody that stands, so the decision sheds the request under
/// `partnered`, ahead of the prefills' limit too: such a request does not
/// wait. Prefills over their thresholds are shed over as saturated, and
/// the request is then shed under the rule's name. The rule is asked of
/// the prefills ahead where a picker takes turns, and of them once more
/// behind the decision under both.
///
/// The hold keeps the places the rule takes of the other list, as it did
/// before: the last state's rule takes a prefill over its thresholds and
/// refuses an open one. Under a picker that takes turns the decision is
/// made among the rule's prefills and sheds as saturated, so the request
/// is shed under the rule's name. Under one that keeps no order the
/// decision judges both prefills, and its shed under `partnered` answers.
///
/// The gateway's own selection states no places.
#[test]
fn a_list_held_to_no_place_is_one_the_rule_takes_no_worker_of() {
    const PREFILLS: PairSide = PairSide::Prefill;
    const DECODES: PairSide = PairSide::Decode;
    // No stage emptied a list its host holds to no place.
    let none: Answer = (ShedReason::NoEndpoints, "none");
    // The two lists, the side held to no place, whether every prefill
    // stands at its limit, then the call's shed and the rule's calls
    // under each picker.
    let states = [
        ("o+", "o+", PREFILLS, false, (none, 1), (none, 0)),
        ("o+", "v+ o-", PREFILLS, false, (none, 2), (none, 0)),
        ("o+", "o+", DECODES, false, (PARTNERED, 2), (PARTNERED, 1)),
        ("o+", "o+", DECODES, true, (PARTNERED, 2), (PARTNERED, 1)),
        ("v+", "o+", DECODES, false, (ADMITS, 2), (ADMITS, 1)),
        ("v+ o-", "o+", DECODES, false, (ADMITS, 3), (PARTNERED, 2)),
    ];
    let (turns, keeps) = (round_robin(true), in_no_order(true));
    let mut failed = Vec::new();
    for (prefills, decodes, side, full, turning, keeping) in states {
        let room: fn(usize) -> bool = if full { |_| false } else { |_| true };
        for (picker, engine, said) in [("turns", turns, turning), ("no order", keeps, keeping)] {
            let gates = Gates(room, |_| true);
            let (answered, asked) =
                answered_by(engine, prefills, decodes, true, Some(side), &gates, None);
            // The call's shed names no side.
            let shed = match answered {
                Err(Unplaced::Shed {
                    reason,
                    emptied_by,
                    side: None,
                    ..
                }) => Some((reason, emptied_by)),
                _ => None,
            };
            if (shed, asked) != (Some(said.0), said.1) {
                failed.push(format!(
                    "{prefills} | {decodes}, no {side:?}, {picker}: {answered:?} and {asked} \
                     calls, not {said:?}"
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The rule's prefills are read to the first that can take the request:
/// here three that are not ready stand ahead of one that is open, beside
/// a decode over its thresholds that the rule refuses. The decision shed
/// over the decodes, and the shed stands by the fourth prefill. Where the
/// rule refuses that one, no prefill of the rule's is ready, and the
/// request is shed under the rule's name.
#[test]
fn the_rules_fourth_prefill_lets_the_shed_stand() {
    let engine = in_no_order(true);
    let asked = |prefills| asked_under(engine, prefills, "v-", true);
    assert_eq!(asked("u+ u+ u+ o+"), (SATURATED, 5));
    assert_eq!(asked("u+ u+ u+ o-"), (ADMITS, 5));
}

/// Asks `inner` from inside a pair's decision of this thread, and answers
/// what it said each time, with whether the thread's buffers were lent
/// then. Under the `cache_aware` presets a decision that stores where its
/// prompt went asks the rule itself: the rule here is `inner`. One of the
/// times at least is from inside that decision.
pub(in super::super) fn asked_inside<T>(inner: impl Fn() -> T) -> Vec<(bool, T)> {
    let mut document = PolicySpec::pair_presets("cache_aware", "cache_aware").expect("presets");
    document.generation = 1;
    let outer = hosted(engine_of(&document));
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let tokens: Vec<u32> = (1_000..5_096).collect();
    let inside = RefCell::new(Vec::new());
    let admits = |_: &dyn Worker| {
        // Whether the rule is asked from inside a decision of this thread:
        // the thread's buffers are then lent.
        let lent = BUFFERS.with(|buffers| buffers.try_borrow_mut().is_err());
        inside.borrow_mut().push((lent, inner()));
        true
    };
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = outer.place(&request).expect("the open pair");
    assert_eq!(lists.places(&placement), (0, 0));
    drop(placement);
    assert_eq!((outer.faults(), outer.unheard()), (0, 0));
    let inside = inside.into_inner();
    assert!(
        inside.iter().any(|(lent, _)| *lent),
        "the rule is asked from inside the decision"
    );
    inside
}

/// A decision made from inside another of its thread takes buffers of its
/// own, and its word of a shed is kept for its call. The rule of a pair's
/// request places a second pair from inside that pair's decision
/// ([`asked_inside`]). The second pair's prefills are over their
/// thresholds under a binding that sheds and its rule takes none of them:
/// that request keeps its decision's shed, though the thread's buffers
/// were lent when it was made. So does one whose decodes are over their
/// thresholds and whose rule takes its open prefill and no decode: the
/// word kept is the decision's own, of whichever list.
#[test]
fn a_decision_inside_another_keeps_its_word_of_a_shed() {
    let inner = in_no_order(true);
    for (lent, answered) in asked_inside(|| asked_under(inner, "v- v-", "o+", true)) {
        assert_eq!(answered, (SATURATED, 2), "inside a decision: {lent}");
    }
    for (lent, answered) in asked_inside(|| asked_under(inner, "o+", "v-", true)) {
        assert_eq!(answered, (SATURATED, 2), "the decodes; inside: {lent}");
    }
}
