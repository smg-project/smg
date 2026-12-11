//! The cases of a pair's rule under a scorer that orders a side of the
//! pair by a figure it takes over that side's rows
//! ([`Scorer::orders_by_its_rows`](crate::engine::Scorer::orders_by_its_rows)):
//! the rule is asked of the pair's two lists ahead of the call's first
//! decision ([`Ahead`]), as under a picker that takes turns, and that
//! decision is made among the workers the rule takes. The scorer's figure
//! then counts no worker the pair cannot be sent to.
//!
//! The gateway's classic pair selection narrows each list by the route's
//! filter ahead of that side's policy (`pair_pass` in
//! `model_gateway/src/routers/common/placement.rs`): its policy is handed
//! the filter's workers alone.

use super::{
    turns::{calls_of, id_at, placed_by},
    *,
};
use crate::policies::power_of_two::PowerOfTwoMetric;

/// A fresh engine under the stock pair document of the presets `prefill`
/// and `decode`.
fn paired_under(prefill: &str, decode: &str) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets");
    document.generation = 1;
    hosted(engine_of(&document))
}

/// The place, on one list of a pair under `least_load` on both sides, that
/// a pair is sent to: the prefills' list (`0`) or the decodes' (`1`), of
/// three workers. The list's first worker reports a long queue, and its
/// third an empty one. Its second reports nothing and holds four requests.
/// Where `ruled`, the pair's rule refuses the third worker of the list.
/// Else the list holds its first two workers alone. The other list holds
/// three workers that report nothing.
async fn silent_sent_to(list: usize, ruled: bool) -> usize {
    let engine = paired_under("least_load", "least_load");
    let mut counts = [3, 3];
    if !ruled {
        counts[list] = 2;
    }
    let lists = Lists::of(counts[0], counts[1]);
    let side = ["prefill", "decode"][list];
    let reports: HashMap<_, _> = [(0, 90_000), (2, 0)]
        .into_iter()
        .map(|(at, queued)| {
            let url = format!("grpc://{side}-{at}:9000");
            (url, one_rank_load(queued, 0.1, 1_000.0))
        })
        .collect();
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish(&reports);
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    // The task's first step takes the channel and keeps its snapshot.
    sleep(Duration::from_millis(1)).await;
    let silent = if list == 0 {
        &lists.prefills[1]
    } else {
        &lists.decodes[1]
    };
    for _ in 0..4 {
        silent.increment_load();
    }
    let refused = ruled.then(|| id_at(&lists, list, 2));
    let admits = |worker: &dyn Worker| Some(worker_id(worker)) != refused;
    let rule: Option<WorkerRule<'_>> = if ruled { Some(&admits) } else { None };
    let placed = placed_by(engine, &lists, rule);
    task.abort();
    placed[list]
}

/// Under `least_load` a worker with no report costs the least cost among
/// the workers that report, and its own requests in flight on top. For a
/// pair whose route's rule refuses a worker of a list, that least cost is
/// the one among the workers the rule takes of that list: the pair goes
/// where it goes over a list of those workers alone. So it is on the
/// prefills' list and on the decodes'.
///
/// The first worker reports a long queue, the second nothing with four
/// requests in flight, and the refused third an empty queue. Over the
/// rule's two the silent worker costs the first worker's long wait and its
/// own four requests more, and the first worker takes the pair. Counted
/// in, the refused worker's empty queue is the least cost: the silent
/// worker costs its four requests alone, and leads the first.
///
/// With no hold the decodes would go wrong so: the refused decode would
/// lead, the rule would refuse that target, and the decision's next
/// target would name the silent decode. The prefills would end at the
/// same worker by one decision more: every target of a pair's decision
/// names its one prefill, so none would hold and the call would decide
/// again among the rule's workers.
#[tokio::test(start_paused = true)]
async fn a_silent_worker_of_a_pair_is_costed_over_the_workers_a_routes_rule_takes() {
    for list in 0..2 {
        let alone = silent_sent_to(list, false).await;
        let ruled = silent_sent_to(list, true).await;
        assert_eq!((alone, ruled), (0, 0), "list {list}: (alone, ruled)");
    }
}

/// Under `bucket` a prefill is led by its size's owner, or by the least
/// booked worker where the most booked stands too far ahead of it. For a
/// pair whose route's rule refuses a prefill, the most and the least are
/// taken over the prefills the rule takes, as the classic policy takes
/// them over the workers it is offered (`offered_loads` in
/// `model_gateway/src/policies/bucket.rs`).
///
/// Three prefills are booked 300, 100 and 140 tokens. A pair of 3,000
/// tokens, the third prefill's size, states a rule that refuses the
/// first. Over the rule's two the booked tokens stand 40 apart, under the
/// preset's 64: the pair goes to its size's owner, the third. Counted in,
/// the first prefill stands 200 over the second, and the second would
/// lead.
#[test]
fn the_bucket_weighs_the_prefills_a_routes_rule_takes() {
    let engine = paired_under("bucket", "bucket");
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let prefills: Vec<WorkerId> = (0..3).map(|at| lists.prefill_id(at)).collect();
    // The prefill a pair of `tokens` is sent to, under a rule that takes
    // every decode and the prefills `takes` names.
    let sent = |tokens: u32, takes: &dyn Fn(usize) -> bool| {
        let ids: Vec<u32> = (0..tokens).collect();
        let admits = |worker: &dyn Worker| {
            let id = worker_id(worker);
            let place = prefills.iter().position(|prefill| *prefill == id);
            place.is_none_or(takes)
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        lists.places(&placement).0
    };
    for (at, booked) in [300, 100, 140].into_iter().enumerate() {
        assert_eq!(sent(booked, &|place| place == at), at, "booked on {at}");
    }
    assert_eq!(sent(3_000, &|place| place != 0), 2, "the size's owner");
}

/// Under a scorer that orders a side by its rows a pair's rule is asked
/// of every prefill and then of every decode ahead of the first decision,
/// each in its list's order, and of the pick's two workers behind it:
/// whichever side's profile holds the scorer. Under profiles that hold no
/// such scorer and whose pickers keep no order, it is asked of the pick's
/// two workers alone. So it is under `power_of_two` on both sides, whose
/// scorer orders by its rows and whose picker draws two rows.
#[test]
fn a_pairs_rule_is_asked_of_both_lists_ahead_under_a_scorer_that_orders_a_side_by_its_rows() {
    let asked_under = |prefill: &str, decode: &str| {
        let engine = paired_under(prefill, decode);
        let lists = Lists::of(3, 3);
        let asked = RefCell::new(Vec::new());
        let rule = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            true
        };
        let at = placed_by(engine, &lists, Some(&rule));
        let pick = vec![id_at(&lists, 0, at[0]), id_at(&lists, 1, at[1])];
        let held = calls_of(&lists, 3, at);
        (asked.into_inner(), held, pick)
    };
    let sides = [
        ("least_load", "random"),
        ("random", "least_load"),
        ("bucket", "random"),
    ];
    for (prefill, decode) in sides {
        let (asked, held, _) = asked_under(prefill, decode);
        assert_eq!(
            asked, held,
            "{prefill}, {decode}: both lists, then the pick"
        );
    }
    for preset in ["random", "power_of_two"] {
        let (asked, _, pick) = asked_under(preset, preset);
        assert_eq!(asked, pick, "{preset} on both sides: the pick alone");
    }
}

/// A cell lent beside the rule is read where a scorer holds the pair, as
/// where a picker's turns do ([`RuleCell`]). Under `least_load` on both
/// sides, over three prefills and three decodes, the first request asks
/// its rule of the two lists and of its pick's two workers: eight calls.
/// The cell then keeps the rule's word of both lists, and the next
/// request asks the rule of its pick alone. A build with debug assertions
/// asks both lists again ahead of it.
#[test]
fn a_cell_is_read_under_a_scorer_that_orders_a_side_by_its_rows() {
    let engine = paired_under("least_load", "least_load");
    let (lists, cell) = (Lists::of(3, 3), RuleCell::new());
    let classes = lists.every();
    let asked = Cell::new(0);
    let every = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    let mut calls = Vec::new();
    for _ in 0..2 {
        asked.set(0);
        let request = PlaceRequest {
            admits: Some(&every),
            admits_kept: Some(&cell),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        engine.place(&request).expect("a placement");
        calls.push(asked.get());
    }
    let next = if cfg!(debug_assertions) { 8 } else { 2 };
    assert_eq!(
        calls,
        [8, next],
        "the two lists and the pick, then the pick"
    );
    let kept = format!("{cell:?}");
    assert_eq!(
        kept,
        "RuleCell { prefills: Some(None), decodes: Some(None) }"
    );
}

/// Which stock presets hold a pair that states a route's rule to its
/// rule's workers, as the profile of each side
/// ([`Engine::pair_held_for`](crate::engine::Engine::pair_held_for)).
/// `round_robin` holds it by its picker's turns. Three hold it on either
/// side by a scorer that orders by its rows. `bucket` orders a prefill's
/// rows alone, so it holds a pair as its prefills' profile and not as its
/// decodes'. `power_of_two` holds none, though its scorer orders by its
/// rows: its picker draws two rows. The others hold none.
///
/// `power_of_two` reads every worker in two of its forms
/// ([`PowerOfTwoMetric`]): by the fewest requests in flight, and by
/// resident work. Neither draws two rows, and each keeps a scorer that
/// orders by its rows: both hold a pair, as the two forms that draw two
/// rows do not.
#[test]
fn the_stock_presets_say_which_side_of_a_pair_they_hold_to_its_rule() {
    let held_under = |mut document: PolicySpec| {
        document.generation = 1;
        let engine = hosted(engine_of(&document));
        engine.spec().engine().pair_held_for(MODEL)
    };
    let held = |prefill: &str, decode: &str| {
        held_under(PolicySpec::pair_presets(prefill, decode).expect("presets"))
    };
    let presets = [
        ("round_robin", true, true),
        ("cache_aware", true, true),
        ("least_load", true, true),
        ("prefix_hash", true, true),
        ("bucket", true, false),
        ("power_of_two", false, false),
        ("consistent_hashing", false, false),
        ("random", false, false),
        ("passthrough", false, false),
    ];
    for (name, prefills, decodes) in presets {
        assert_eq!(held(name, "random"), prefills, "{name} on the prefills");
        assert_eq!(held("random", name), decodes, "{name} on the decodes");
    }
    // Each form of `power_of_two` as the prefills' profile beside `random`
    // decodes: its scorers and its picker, as the preset writes the form.
    let form = |metric: PowerOfTwoMetric| {
        let single = PolicySpec::power_of_two(metric).expect("the preset's form");
        let written = single.profiles.get("power_of_two").expect("the form");
        let mut document = PolicySpec::pair_presets("power_of_two", "random").expect("presets");
        let prefill = document.profiles.get_mut("prefill");
        let prefill = prefill.expect("the side's profile");
        prefill.score.clone_from(&written.score);
        prefill.pick.clone_from(&written.pick);
        held_under(document)
    };
    let forms = [
        (PowerOfTwoMetric::ExpectedWait, false),
        (PowerOfTwoMetric::Requests, false),
        (PowerOfTwoMetric::LeastRequests, true),
        (
            PowerOfTwoMetric::ResidentTokens {
                request_tokens: 512,
            },
            true,
        ),
    ];
    for (metric, holds) in forms {
        assert_eq!(form(metric), holds, "{metric:?}");
    }
}
