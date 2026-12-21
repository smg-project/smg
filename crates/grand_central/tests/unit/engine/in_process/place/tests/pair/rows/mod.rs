//! Worker tokens: o under thresholds, v over, u unready, s/w liveness doubt (under/over), m host
//! veto, h/k host hold (under/over). Suffix + accepted, - refused, x excludes all partners.

use smg_worker::runtime::StallReason;

use super::*;
use crate::engine::in_process::pair::BUFFERS;

mod demands;

pub(in super::super) type Answer = (ShedReason, &'static str);

pub(in super::super) const SATURATED: Answer = (ShedReason::Saturated, "not-overloaded");
pub(in super::super) const ADMITS: Answer = (ShedReason::NoEndpoints, "admits");
pub(in super::super) const HEALTHY: Answer = (ShedReason::NoEndpoints, "healthy");
pub(in super::super) const PARTNERED: Answer = (ShedReason::NoEndpoints, "partnered");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Kind {
    Stands,
    Told,
    Keeps,
    Among,
    Judged,
    Unruled,
}

#[derive(Debug)]
pub(in super::super) struct Row {
    pub(in super::super) name: &'static str,
    pub(in super::super) prefills: &'static str,
    pub(in super::super) decodes: &'static str,
    pub(in super::super) kind: Kind,
    pub(in super::super) answer: Answer,
    pub(in super::super) asked: usize,
}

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

/// The gateway comparison uses `s` for `m`. For the four host holds it is inferred
/// from unready workers, since the gateway supplies no holds.
pub(in super::super) const ROWS: [Row; 58] = [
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
    row(
        "the decodes over; the rule's one prefill is under its host's hold and over its thresholds",
        "o- k+",
        "v-",
        Kind::Told,
        ADMITS,
        3,
    ),
    row(
        "the prefills over; the rule's first prefill is under its host's hold, no decode",
        "h+ v+",
        "o-",
        Kind::Stands,
        SATURATED,
        3,
    ),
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
    row(
        "the partners over beside an idle decode apart; an over prefill alone, no decode",
        "o- v+",
        "v- o-x",
        Kind::Judged,
        SATURATED,
        4,
    ),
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

#[derive(Clone, Copy, Debug)]
pub(in super::super) struct Stated {
    state: char,
    pub(in super::super) taken: bool,
    pub(in super::super) apart: bool,
}

impl Stated {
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

pub(in super::super) fn partners(prefills: &[Stated], decodes: &[Stated]) -> PartnerClasses {
    let paired = (0..).zip(decodes).filter(|(_, decode)| !decode.apart);
    let paired: Vec<u32> = paired.map(|(place, _)| place).collect();
    let of = |prefill: &Stated| if prefill.apart { &[][..] } else { &paired[..] };
    PartnerClasses::number(decodes.len(), prefills.iter().map(of))
}

/// Every host hold must also appear in the mask.
pub(in super::super) fn masked(list: &[Stated]) -> Vec<u32> {
    let masked = (0..)
        .zip(list)
        .filter(|(_, worker)| matches!(worker.state, 'm' | 'h' | 'k'));
    masked.map(|(place, _)| place).collect()
}

pub(in super::super) fn holds(list: &[Stated]) -> Vec<u32> {
    let held = (0..)
        .zip(list)
        .filter(|(_, worker)| matches!(worker.state, 'h' | 'k'));
    held.map(|(place, _)| place).collect()
}

fn in_no_order(sheds: bool) -> &'static InProcess {
    stock("power_of_two", sheds)
}

fn round_robin(sheds: bool) -> &'static InProcess {
    stock("round_robin", sheds)
}

fn stock(picks: &str, sheds: bool) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets(picks, picks).expect("presets");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: sheds,
        ..OverloadSpec::default()
    });
    hosted(engine_of(&document))
}

fn asked_under(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
) -> (Answer, usize) {
    let (unplaced, asked) = unplaced_under(engine, prefills, decodes, ruled);
    (shed_of(Err(unplaced)), asked)
}

fn unplaced_under(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
) -> (Unplaced, usize) {
    let (answer, asked) = answered_under(engine, prefills, decodes, ruled);
    (answer.expect_err("no placement"), asked)
}

fn answered_under(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
) -> (Result<(usize, usize), Unplaced>, usize) {
    answered_lending(engine, prefills, decodes, ruled, None)
}

fn answered_lending(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    cell: Option<&RuleCell>,
) -> (Result<(usize, usize), Unplaced>, usize) {
    answered_by(engine, prefills, decodes, ruled, None, &Open, cell)
}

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

pub(in super::super) fn shed_of(placed: Result<Placement<'_>, Unplaced>) -> Answer {
    match placed.err() {
        Some(Unplaced::Shed {
            reason, emptied_by, ..
        }) => (reason, emptied_by),
        other => panic!("a shed, and not {other:?}"),
    }
}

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

fn held(kind: Kind) {
    let engine = in_no_order(true);
    let asked = |row: &Row, ruled| asked_under(engine, row.prefills, row.decodes, ruled);
    let failed = failing(kind, asked);
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn every_row_is_answered_alike_where_the_rule_is_asked_ahead() {
    for sheds in [true, false] {
        let (turns, keeps) = (round_robin(sheds), in_no_order(sheds));
        for row in &ROWS {
            let ruled = row.kind != Kind::Unruled;
            let (answered, _) = answered_under(turns, row.prefills, row.decodes, ruled);
            let (said, _) = answered_under(keeps, row.prefills, row.decodes, ruled);
            assert_eq!(answered.err(), said.err(), "{}; sheds: {sheds}", row.name);
        }
    }
}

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

#[test]
fn the_hold_asks_each_list_ahead_and_a_held_calls_shed_asks_no_more() {
    let engine = round_robin(true);
    let ahead = |prefills, decodes| asked_under(engine, prefills, decodes, true);
    assert_eq!(ahead("v- v-", "o+"), (SATURATED, 2 + 2));
    assert_eq!(ahead("v- v+x", "o+"), (SATURATED, 2 + 2));
    assert_eq!(ahead("v+ v-", "o-"), (SATURATED, 3 + 3));
    assert_eq!(ahead("v+", "v+"), (SATURATED, 2));
    assert_eq!(ahead("v+ v-", "o+"), (SATURATED, 3));
}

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

#[test]
fn a_saturated_shed_stands_where_the_rule_takes_no_worker_of_a_list() {
    held(Kind::Stands);
}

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
        let own = if TURNED.contains(&row.name) {
            PairSide::Decode
        } else {
            held
        };
        assert_eq!(side_of(row, false), Some(own), "{}: no rule", row.name);
    }
    assert_eq!(named, 6, "each row named here is a row that stands");
}

#[test]
fn a_rule_that_takes_no_worker_of_a_list_is_told_where_no_shed_stands() {
    held(Kind::Told);
}

#[test]
fn a_shed_with_no_endpoint_stands_where_the_rule_takes_no_worker_of_a_list() {
    held(Kind::Keeps);
}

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

#[test]
fn a_rule_of_prefills_over_their_thresholds_alone_keeps_its_answer_under_a_binding_that_steers() {
    let engine = in_no_order(false);
    assert_eq!(asked_under(engine, "o- v+", "o-", true), (ADMITS, 5));
    assert_eq!(asked_under(engine, "o- v+", "v- o-x", true), (PARTNERED, 4));
}

#[test]
fn a_rule_that_takes_a_worker_of_each_list_is_answered_by_the_next_decision() {
    held(Kind::Among);
}

#[test]
fn a_pair_with_no_rule_keeps_the_shed_of_its_first_decision() {
    held(Kind::Unruled);
}

#[test]
fn a_rule_asked_behind_a_shed_with_no_endpoint_pairs_across_a_doubt() {
    let engine = in_no_order(true);
    let placed = answered_under(engine, "o+", "s+ o-x", true);
    assert_eq!(placed, (Ok((0, 0)), 5));
    assert_eq!(asked_under(engine, "o+", "s+ o-x", false), (HEALTHY, 0));
}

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

#[test]
fn a_decisions_word_of_its_shed_is_not_read_by_the_next_call() {
    let engine = in_no_order(true);
    assert_eq!(asked_under(engine, "v- v-", "o+", true), (SATURATED, 2));
    assert_eq!(asked_under(engine, "o-", "v+", true), (ADMITS, 1));
}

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

#[test]
fn a_list_held_to_no_place_is_one_the_rule_takes_no_worker_of() {
    const PREFILLS: PairSide = PairSide::Prefill;
    const DECODES: PairSide = PairSide::Decode;
    let none: Answer = (ShedReason::NoEndpoints, "none");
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

/// The check must reach the first open accepted prefill even after three unready ones.
#[test]
fn the_rules_fourth_prefill_lets_the_shed_stand() {
    let engine = in_no_order(true);
    let asked = |prefills| asked_under(engine, prefills, "v-", true);
    assert_eq!(asked("u+ u+ u+ o+"), (SATURATED, 5));
    assert_eq!(asked("u+ u+ u+ o-"), (ADMITS, 5));
}

/// A true flag means the thread's buffers were already borrowed when the rule called `inner`.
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

#[test]
fn a_reentrant_explain_id_header_read_during_sampling_keeps_outer_pair_shed_over() {
    struct ExplainRead<'a>(&'a dyn Fn());

    impl HeaderRead for ExplainRead<'_> {
        fn header(&self, name: &str) -> Option<&[u8]> {
            if name == "x-explain-id" {
                (self.0)();
                return Some(b"outer-explain");
            }
            None
        }
    }

    let mut document = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    document.explain.sample = 1;
    let engine = hosted(engine_of(&document));
    let inner = Lists::of(1, 1);
    let inner_classes = inner.every();

    let run = |prefills: &str, decodes: &str, panics: bool| {
        let (prefills, decodes) = (stated(prefills), stated(decodes));
        let lists = Lists::of(prefills.len(), decodes.len());
        let classes = partners(&prefills, &decodes);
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
        let admits = |worker: &dyn Worker| taken.contains(&worker_id(worker));
        let fired = Cell::new(0_u32);
        let nested = || {
            fired.set(fired.get() + 1);
            let req =
                PlaceRequest::of(MODEL, WorkerLists::Pair(inner.under(&inner_classes, &Open)));
            let placed = engine.place(&req).expect("nested pair placement");
            assert_eq!(inner.places(&placed), (0, 0));
            assert!(!panics, "explain-id header callback unwind");
        };
        let headers = ExplainRead(&nested);
        let before_faults = engine.faults();
        let request = PlaceRequest {
            headers: &headers,
            explain_id_header: Some("x-explain-id"),
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let err = engine.place(&request).expect_err("outer pair sheds");
        assert!(fired.get() >= 1, "explain-id header callback ran");
        let expected_faults = before_faults + u64::from(panics) * u64::from(fired.get());
        assert_eq!(engine.faults(), expected_faults);
        if !panics {
            assert!(engine.explained(b"outer-explain").is_some());
        }
        match err {
            Unplaced::Shed {
                reason,
                emptied_by,
                side,
                ..
            } => ((reason, emptied_by), side),
            other => panic!("expected shed, got {other:?}"),
        }
    };

    assert_eq!(
        run("v- v-", "o+", false),
        (SATURATED, Some(PairSide::Prefill)),
        "outer prefill saturation shed"
    );
    assert_eq!(
        run("o+", "v-", false),
        (SATURATED, Some(PairSide::Decode)),
        "outer decode saturation shed"
    );
    assert_eq!(
        run("v- v-", "o+", true),
        (SATURATED, Some(PairSide::Prefill)),
        "outer prefill saturation shed after callback panic"
    );
    for (lent, answered) in asked_inside(|| run("v- v-", "o+", false)) {
        assert_eq!(
            answered,
            (SATURATED, Some(PairSide::Prefill)),
            "nested inside borrowed buffers: {lent}"
        );
    }
}
