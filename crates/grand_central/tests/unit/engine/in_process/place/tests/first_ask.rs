use kv_index::TokenTree;

use super::{
    prompt_entry::{stating, Entry},
    *,
};
use crate::{
    engine::{
        framework::ScoreSpread,
        in_process::single::tests::{lending, lent, Also},
    },
    tracking::lease::EventKind,
};

type Releases = Arc<Mutex<Vec<(u64, String, WorkerId)>>>;

#[derive(Debug)]
struct Notes {
    heard: Releases,
    issue: bool,
}

impl Lifecycle for Notes {
    fn hears(&self) -> EventSet {
        let released = EventSet::NONE.with(EventKind::Released);
        if self.issue {
            released.with(EventKind::Issued)
        } else {
            released
        }
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        let heard = (lease.id.0, format!("{reason:?}"), lease.booked);
        self.heard.lock().push(heard);
    }
}

impl Scorer for Notes {
    fn name(&self) -> &'static str {
        "notes"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand(0.0)
    }

    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Alike
    }
}

fn noting(issue: bool, healthy: bool) -> ((InProcess, Arc<TokenTree>), Releases) {
    let heard = Releases::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("notes", move || {
        Box::new(Notes {
            heard: Arc::clone(&kept),
            issue,
        })
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    profile.score.push("notes".into());
    if !healthy {
        profile
            .filter
            .retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    (lending(spec.expect("the stages hold the scorer")), heard)
}

struct Reporting {
    engine: &'static InProcess,
    list: Arc<[Arc<dyn Worker>]>,
    members: PublishedList,
    task: tokio::task::JoinHandle<()>,
    _feed: TestFeed,
}

impl Reporting {
    async fn over((engine, _tree): (InProcess, Arc<TokenTree>), workers: usize) -> Self {
        let engine = hosted(engine);
        let list = pool(workers);
        let reports: HashMap<_, _> = (0..workers)
            .map(|at| {
                let url = format!("http://worker-{at}:8000");
                (url, one_rank_load(1_000 * at as i32, 0.1, 1_000.0))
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
        sleep(Duration::from_millis(1)).await;
        Self {
            engine,
            members: PublishedList::new(Arc::clone(&list)),
            list,
            task,
            _feed: feed,
        }
    }

    fn place_of(&self, worker: &Arc<dyn Worker>) -> u32 {
        let at = self.list.iter().position(|held| Arc::ptr_eq(held, worker));
        at.expect("a worker of the list") as u32
    }

    fn hold(&self, tokens: &[u32]) {
        let entry = Entry::of(tokens);
        let request = stating(&self.members, &entry, None);
        let placed = self.engine.place(&request).expect("a placement");
        assert_eq!(self.place_of(&placed.worker), 0, "the least loaded");
    }
}

impl Drop for Reporting {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn places(decision: &Decision) -> Vec<u32> {
    let pick = decision.pick().expect("a pick");
    let targets = pick.targets.iter();
    targets.map(|target| target.position).collect()
}

fn named(engine: &'static InProcess, request: &PlaceRequest<'_>, spent: usize) -> Vec<u32> {
    let call = Call {
        spent: Cell::new(spent),
        ..Call::default()
    };
    let made = Made::asked(engine.loaded(), request, &call);
    let mut whole = None;
    let decided = decide(engine.loaded(), &made, made.plain(), &mut whole);
    assert!(matches!(decided, Ok((None, _))), "a whole decision");
    let (outcome, later) = whole.expect("the decision");
    let named = places(&outcome.decision);
    give_up(engine, &outcome, later, Instant::now());
    named
}

fn prompt() -> Vec<u32> {
    (0..256).collect()
}

/// A prompt one worker holds is named that worker alone on the first ask of the engine's own call;
/// every other caller is named four.
#[tokio::test(start_paused = true)]
async fn a_held_prompts_first_ask_is_named_its_holder_alone() {
    let host = Reporting::over(lent("cache_aware", Also::Nothing), 8).await;
    let engine = host.engine;
    let tokens = prompt();
    host.hold(&tokens);
    let entry = Entry::of(&tokens);
    let request = stating(&host.members, &entry, None);
    let four = vec![0, 1, 2, 3];
    assert_eq!(named(engine, &request, 0), four[..1], "the first ask");
    assert_eq!(named(engine, &request, 1), four, "behind a miss");
    let every = |_: &dyn Worker| true;
    let ruled = PlaceRequest {
        admits: Some(&every),
        made: Default::default(),
        ..request
    };
    assert_eq!(named(engine, &ruled, 0), four, "under a rule");

    let made = Made::new(engine, &request, &[]);
    let handed = engine.decide_at(&made, Instant::now);
    let (handed, later) = handed
        .ok()
        .and_then(Decided::whole)
        .expect("a whole decision");
    assert_eq!(places(&handed.decision), four, "a host's maker");
    give_up(engine, &handed, later, Instant::now());
    let made = Made::new(engine, &request, &[]);
    let unleased = engine.loaded().decide_without_lease(&made, Instant::now());
    let (unleased, _) = unleased.expect("a decision");
    assert_eq!(places(&unleased), four, "the entry that issues no lease");

    let other: Vec<u32> = (1_000..1_256).collect();
    let unheld = Entry::of(&other);
    let miss = stating(&host.members, &unheld, None);
    assert_eq!(named(engine, &miss, 0), four, "nobody holds it");

    let placed = engine.place(&request).expect("a placement");
    assert_eq!(host.place_of(&placed.worker), 0, "placed on the holder");
}

#[tokio::test(start_paused = true)]
async fn a_document_that_reads_its_decisions_keeps_the_first_asks_four() {
    let mut sampled = PolicySpec::preset("cache_aware").expect("a built-in preset");
    sampled.generation = 1;
    sampled.explain.sample = 1;
    let sampled = AppliedSpec::validate(&sampled).expect("the document validates");
    let read = [
        ("a shadow", lent("cache_aware", Also::Shadow)),
        ("a sample", lending(sampled)),
        ("a stage that takes the issue", noting(true, true).0),
    ];
    let tokens = prompt();
    for (reader, engine) in read {
        let host = Reporting::over(engine, 8).await;
        host.hold(&tokens);
        let entry = Entry::of(&tokens);
        let request = stating(&host.members, &entry, None);
        assert_eq!(named(host.engine, &request, 0), [0, 1, 2, 3], "{reader}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_request_a_canary_decides_keeps_the_first_asks_four() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let twin = document.profiles["cache_aware"].clone();
    document.profiles.insert("next".into(), twin);
    let canary = r#"{"profile":"next","percent":100}"#;
    document.bindings[0].canary = Some(serde_json::from_str(canary).expect("a canary"));
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let host = Reporting::over(lending(spec), 8).await;
    let tokens = prompt();
    host.hold(&tokens);
    let entry = Entry::of(&tokens);
    let request = stating(&host.members, &entry, None);
    assert_eq!(named(host.engine, &request, 0), [0, 1, 2, 3]);
    let placed = host.engine.place(&request).expect("a placement");
    assert_eq!(host.place_of(&placed.worker), 0, "the holder");
}

fn by_size(canary: Option<&str>) -> (InProcess, Arc<TokenTree>) {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let by_load = PolicySpec::preset("least_load").expect("a built-in preset");
    let next = by_load.profiles.values().next().expect("its profile");
    document.profiles.insert("next".into(), next.clone());
    let mut document = serde_json::to_value(&document).expect("a document");
    document["profiles"]["plain"] = serde_json::json!({ "pick": "random" });
    let bindings = &mut document["bindings"];
    bindings[0]["match"]["prompt_tokens"] = serde_json::json!({ "min": 100 });
    if let Some(profile) = canary {
        bindings[0]["canary"] = serde_json::json!({ "profile": profile, "percent": 100 });
    }
    let behind = serde_json::json!({ "match": { "model": "*" }, "profile": "plain" });
    bindings.as_array_mut().expect("the bindings").push(behind);
    let document: PolicySpec = serde_json::from_value(document).expect("a document");
    lending(AppliedSpec::validate(&document).expect("the document validates"))
}

#[tokio::test(start_paused = true)]
async fn a_request_a_canary_decides_beside_a_request_match_keeps_the_first_asks_four() {
    let tokens = prompt();
    let four = [0_u32, 1, 2, 3];
    for (canary, first) in [(None, &four[..1]), (Some("cache_aware"), &four[..])] {
        let host = Reporting::over(by_size(canary), 8).await;
        host.hold(&tokens);
        let entry = Entry::of(&tokens);
        let request = stating(&host.members, &entry, None);
        assert_eq!(named(host.engine, &request, 0), first, "{canary:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_held_prompt_a_canary_decides_beside_a_request_match_is_kept_for_its_worker() {
    let (engine, tree) = by_size(Some("next"));
    let host = Reporting::over((engine, Arc::clone(&tree)), 8).await;
    let tokens = prompt();
    host.hold(&tokens);
    let held = tree.get_tenant_token_counts();
    assert!(held.contains_key("http://worker-0:8000"), "{held:?}");
    let entry = Entry::of(&tokens);
    let request = stating(&host.members, &entry, None);
    assert_eq!(named(host.engine, &request, 0), [0, 1, 2, 3], "by load");
    let under = |request: &PlaceRequest<'_>| {
        let made = Made::new(host.engine, request, &[]);
        let handed = host.engine.decide_at(&made, Instant::now);
        let whole = handed.ok().and_then(Decided::whole);
        let (handed, later) = whole.expect("a whole decision");
        let under = handed.decision.trace().made_under();
        give_up(host.engine, &handed, later, Instant::now());
        under
    };
    assert_eq!(under(&request), Some(1), "the canary's profile");
    // A prompt of one page is under the first binding's size.
    let page: Vec<u32> = (2_000..2_016).collect();
    let short = Entry::of(&page);
    let short = stating(&host.members, &short, None);
    assert_eq!(under(&short), Some(2), "the binding behind");
    let placed = host.engine.place(&short).expect("a placement");
    let kept = tree.get_tenant_token_counts();
    assert_eq!(kept, held, "worker {}", host.place_of(&placed.worker));
}

type Took = (u32, Vec<u32>, usize, Result<u32, Unplaced>);

async fn called_behind(down: usize, ruled: bool) -> Took {
    called_of(1, down, ruled).await
}

async fn called_of(holders: usize, down: usize, ruled: bool) -> Took {
    let (engine, heard) = noting(false, false);
    let tree = Arc::clone(&engine.1);
    let host = Reporting::over(engine, 16).await;
    let tokens = prompt();
    host.hold(&tokens);
    for at in 1..holders {
        tree.insert_tokens(&tokens, &format!("http://worker-{at}:8000"));
    }
    for worker in &host.list[..down] {
        worker.set_status(WorkerStatus::NotReady);
    }
    heard.lock().clear();
    let entry = Entry::of(&tokens);
    let every = |_: &dyn Worker| true;
    let admits: Option<WorkerRule<'_>> = if ruled { Some(&every) } else { None };
    let request = stating(&host.members, &entry, admits);
    let ended = host
        .engine
        .place(&request)
        .map(|placed| host.place_of(&placed.worker));
    let heard = heard.lock();
    let place_of = |id: WorkerId| {
        let at = host
            .list
            .iter()
            .position(|worker| worker_id(worker.as_ref()) == id);
        at.expect("a worker of the list") as u32
    };
    let failed = heard
        .iter()
        .filter(|(_, reason, _)| reason == "CommitFailed")
        .map(|&(_, _, booked)| place_of(booked))
        .collect();
    let ids: Vec<u64> = heard.iter().map(|&(id, ..)| id).collect();
    assert!(ids.windows(2).all(|pair| pair[1] == pair[0] + 1), "{ids:?}");
    (entry.asked.get(), failed, ids.len(), ended)
}

#[tokio::test(start_paused = true)]
async fn a_holder_the_call_cannot_send_to_costs_one_decision_more() {
    assert_eq!(called_behind(1, false).await, (2, vec![0], 2, Ok(1)));
    assert_eq!(called_behind(1, true).await, (1, vec![], 1, Ok(1)));
}

#[tokio::test(start_paused = true)]
async fn a_call_reaches_thirteen_workers_where_its_first_ask_is_named_one() {
    assert_eq!(called_behind(8, false).await, (3, vec![0, 1], 3, Ok(8)));
    assert_eq!(called_behind(8, true).await, (3, vec![0, 4], 3, Ok(8)));
    assert_eq!(called_behind(9, false).await, (4, vec![0, 1, 5], 4, Ok(9)));
    assert_eq!(called_behind(9, true).await, (3, vec![0, 4], 3, Ok(9)));
    let thirteenth = (4, vec![0, 1, 5], 4, Ok(12));
    assert_eq!(called_behind(12, false).await, thirteenth);
    let ruled = (3, vec![0, 4, 8], 3, Err(Unplaced::NoWorkers));
    assert_eq!(called_behind(12, true).await, ruled);
    let unplaced = (4, vec![0, 1, 5, 9], 4, Err(Unplaced::NoWorkers));
    assert_eq!(called_behind(13, false).await, unplaced);
}

#[tokio::test(start_paused = true)]
async fn a_call_reaches_no_fewer_workers_behind_two_or_three_holders() {
    let none = || Err(Unplaced::NoWorkers);
    assert_eq!(called_of(2, 10, false).await, (4, vec![0, 2, 6], 4, Ok(10)));
    assert_eq!(called_of(2, 10, true).await, (3, vec![0, 4], 3, Ok(10)));
    assert_eq!(called_of(2, 13, false).await, (4, vec![0, 2, 6], 4, Ok(13)));
    let unplaced = (4, vec![0, 2, 6, 10], 4, none());
    assert_eq!(called_of(2, 14, false).await, unplaced);
    assert_eq!(called_of(3, 11, false).await, (4, vec![0, 3, 7], 4, Ok(11)));
    assert_eq!(called_of(3, 11, true).await, (3, vec![0, 4], 3, Ok(11)));
    assert_eq!(called_of(3, 14, false).await, (4, vec![0, 3, 7], 4, Ok(14)));
    let unplaced = (4, vec![0, 3, 7, 11], 4, none());
    assert_eq!(called_of(3, 15, false).await, unplaced);
    assert_eq!(called_of(4, 11, false).await, (3, vec![0, 4], 3, Ok(11)));
    assert_eq!(called_of(4, 12, false).await, (3, vec![0, 4, 8], 3, none()));
}

#[test]
fn a_first_ask_that_named_fewer_than_four_is_none_of_the_calls_three() {
    fn miss<'a>(call: &mut Call, asks: &Cell<usize>) -> Result<Placement<'a>, Unplaced> {
        asks.set(asks.get() + 1);
        call.again(|call| miss(call, asks))
    }
    let asks = |alone: bool, missed: u64| {
        let mut call = Call::default();
        call.alone.set(alone);
        call.missed.extend((1..=missed).map(WorkerId));
        let asks = Cell::new(0);
        let ended = miss(&mut call, &asks);
        assert!(matches!(ended, Err(Unplaced::NoWorkers)), "no worker");
        asks.get()
    };
    // Such an ask may have named every worker its list had, on a ring's road too: the three asks
    // behind it then name the same workers, one decision more than the call took.
    for missed in 1..=3 {
        assert_eq!(asks(true, missed), 4, "{missed} missed under the word");
        assert_eq!(asks(false, missed), 3, "{missed} missed under no word");
    }
    assert_eq!(asks(true, 4), 3, "four missed: one of the call's three");
    assert_eq!(asks(false, 4), 3, "four missed under no word");
}
