use smg_worker::{
    identity::{basic::ConnectionMode, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    test_support::no_health_check,
    worker::WorkerType,
};

use super::{
    overriding::went,
    target::{MISSED, TARGET},
    *,
};
use crate::engine::{
    framework::{DecisionScope, Scratch},
    in_process::{binding_labels as labels_road, single::Unstepped},
    view::{Constraints, PoolFacts},
};

const GOLD: &str = "gold-1";

const ZONED: &str = "zoned-1";

const fn shed_under(emptied_by: &'static str) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by,
        retry_after_secs: 1,
        side: None,
    }
}

const NONE_CARRIES: Unplaced = shed_under("binding-labels");

fn carrying(place: usize, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
    let mut made = <BasicWorkerBuilder>::new(format!("http://worker-{place}:8000"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check());
    for &(name, value) in labels {
        made = made.label(name, value);
    }
    let worker = made.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

pub(super) fn six() -> Arc<[Arc<dyn Worker>]> {
    let labels: [&[(&str, &str)]; 6] = [
        &[("tier", "gold"), ("zone", "a")],
        &[("tier", "gold")],
        &[("tier", "silver"), ("zone", "b")],
        &[],
        &[("tier", "gold"), ("zone", "c")],
        &[("zone", "a")],
    ];
    let workers = (0..).zip(labels);
    workers
        .map(|(place, labels)| carrying(place, labels))
        .collect()
}

pub(super) fn holding(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().holding_labels().naming_profiles();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

fn labelled() -> &'static InProcess {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"labels":["tier=gold","zone"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "zoned":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "rest":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"gold-*"},"labels":["tier=gold"],"profile":"gold"},
          {"match":{"model":"zoned-*"},"labels":["zone","tier=gold"],"profile":"zoned"},
          {"match":{"model":"*"},"profile":"rest"}]}"#;
    holding(&serde_json::from_str(text).expect("a well-formed document"))
}

fn long_held() -> &'static InProcess {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"pick":"round-robin"},
          "short":{"filter":["healthy","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"labels":["tier=gold"],
           "profile":"long"},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    holding(&serde_json::from_str(text).expect("a well-formed document"))
}

fn with_second(labels: &str, second: &str) -> &'static InProcess {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":["tier=gold","zone=c"]}},
            "profiles":{{
              "live":{{"filter":["healthy","not-tried"],"pick":"round-robin"}},
              "next":{{"filter":["healthy","not-tried"],"score":["least-requests"],
                       "pick":"best"}}}},
            "bindings":[
              {{"match":{{"model":"*"}},"labels":{labels},"profile":"live",{second}}}]}}"#
    );
    holding(&serde_json::from_str(&text).expect("a well-formed document"))
}

#[test]
fn a_list_asks_a_request_ahead_where_its_model_can_take_a_labelled_binding() {
    let engine = labelled();
    let published = PublishedList::new(six());
    let members = engine.members_of(published.lent());
    let spec = engine.standing_spec();
    for (model, asked) in [
        (GOLD, true),
        ("other-1", false),
        (ZONED, true),
        (GOLD, true),
    ] {
        let asks = members.asks_ahead(spec, model, Phase::Single);
        assert_eq!(asks, asked, "{model}");
        assert!(!members.reads_signal(spec, model, Phase::Single), "{model}");
    }

    let sized = long_held();
    let published = PublishedList::new(six());
    let members = sized.members_of(published.lent());
    assert!(members.asks_ahead(sized.standing_spec(), MODEL, Phase::Single));

    let plain = hosted(preset("round_robin"));
    let published = PublishedList::new(six());
    let members = plain.members_of(published.lent());
    assert!(!members.asks_ahead(plain.standing_spec(), GOLD, Phase::Single));
}

#[test]
fn a_labelled_bindings_requests_go_to_the_workers_that_carry_its_labels() {
    let engine = labelled();
    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let taken = |model: &'static str| {
        let (mut shares, mut named) = ([0; 6], BTreeSet::new());
        for turn in 0..12 {
            let id = format!("{model}-{turn}");
            let request = PlaceRequest {
                request_id: Some(id.as_str()),
                ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
            };
            let (at, profile) = went(&list, engine.place(&request));
            shares[at] += 1;
            let record = engine.explained(id.as_bytes());
            named.insert((profile, record.expect("the decision is kept").binding));
        }
        (shares, Vec::from_iter(named))
    };
    assert_eq!(taken(GOLD), ([4, 4, 0, 0, 4, 0], vec![("gold", Some(0))]));
    let (shares, named) = taken(ZONED);
    assert_eq!(shares[0] + shares[4], 12, "{shares:?}");
    assert_eq!(named, [("zoned", Some(1))]);
    assert_eq!(taken(MODEL), ([2; 6], vec![("rest", Some(2))]));
}

#[test]
fn a_request_none_of_whose_workers_carries_the_labels_is_shed_under_their_name() {
    let engine = labelled();
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    for model in [GOLD, ZONED] {
        let shed = engine.place(&PlaceRequest::of(model, lists)).err();
        assert_eq!(shed, Some(NONE_CARRIES), "{model}");
    }
    let rest = engine.place(&PlaceRequest::of(MODEL, lists));
    assert_eq!(went(&list, rest).1, "rest");

    let joined = carrying(4, &[("tier", "gold")]);
    let list: Arc<[Arc<dyn Worker>]> = list.iter().cloned().chain([joined]).collect();
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let gold = engine.place(&PlaceRequest::of(GOLD, lists));
    assert_eq!(went(&list, gold), (4, "gold"));
    let zoned = engine.place(&PlaceRequest::of(ZONED, lists)).err();
    assert_eq!(zoned, Some(NONE_CARRIES));
}

#[test]
fn the_engine_of_the_copies_places_on_the_shadows_workers_alone() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold","tier=silver"]},
        "profiles":{"live":{"filter":["healthy","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"gold-*"},"labels":["tier=gold"],"profile":"live"},
          {"labels":["tier=gold"],"profile":"live","shadow":[{"labels":["tier=silver"]}]}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = holding(
        &document
            .for_copies()
            .next()
            .expect("a binding has a shadow"),
    );
    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    for model in [MODEL, GOLD] {
        let placed = engine.place(&PlaceRequest::of(model, lists));
        assert_eq!(went(&list, placed), (2, "live"), "{model}");
    }
    let live: Arc<[Arc<dyn Worker>]> = list.iter().take(2).cloned().collect();
    let members = PublishedList::new(live);
    let lists = WorkerLists::Single(members.lent());
    let shed = engine.place(&PlaceRequest::of(MODEL, lists)).err();
    assert_eq!(shed, Some(NONE_CARRIES), "no live worker stands in");
}

#[test]
fn a_copy_that_names_a_live_worker_is_refused() {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned(), "tier=silver".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    let shadow = r#"[{"labels":["tier=silver"]}]"#;
    document.bindings[0].shadow = serde_json::from_str(shadow).expect("a shadow");
    let engine = holding(
        &document
            .for_copies()
            .next()
            .expect("a binding has a shadow"),
    );
    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let copy = |number: &str| {
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine
            .place(&request)
            .map(|placed| went(&list, Ok(placed)).0)
    };
    for live in ["0", "1", "4"] {
        assert_eq!(copy(live), Err(MISSED), "{live}");
    }
    assert_eq!(copy("2"), Ok(2), "the shadow's own worker");
}

#[test]
fn a_labelled_binding_takes_the_requests_its_other_fields_take() {
    let engine = long_held();
    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let taken = |tokens: &[u32]| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let (mut shares, mut profiles) = ([0; 6], BTreeSet::new());
        for _ in 0..12 {
            let (at, profile) = went(&list, engine.place(&request));
            shares[at] += 1;
            profiles.insert(profile);
        }
        (shares, Vec::from_iter(profiles))
    };
    assert_eq!(taken(&[7; 8]), ([4, 4, 0, 0, 4, 0], vec!["long"]));
    assert_eq!(taken(&[7; 7]), ([2; 6], vec!["short"]));
}

#[test]
fn a_request_beside_a_request_field_is_decided_by_the_binding_its_facts_choose() {
    let engine = long_held();
    for (size, every) in [(8, 1), (8, 3), (64, 1), (64, 3)] {
        let carries = |place: usize| place.is_multiple_of(every);
        let list: Arc<[Arc<dyn Worker>]> = (0..size)
            .map(|place| {
                let labels: &[(&str, &str)] = if carries(place) {
                    &[("tier", "gold")]
                } else {
                    &[]
                };
                carrying(place, labels)
            })
            .collect();
        let members = PublishedList::new(Arc::clone(&list));
        let tried = [worker_id(list[0].as_ref())];
        let taken = |tokens: &[u32], retried: bool| {
            let prompt = Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            };
            let request = PlaceRequest {
                prompt,
                attempt: u8::from(retried),
                tried: if retried { &tried[..] } else { &[] },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let (mut reached, mut profiles) = (BTreeSet::new(), BTreeSet::new());
            for _ in 0..2 * size {
                let (at, profile) = went(&list, engine.place(&request));
                reached.insert(at);
                profiles.insert(profile);
            }
            (reached, Vec::from_iter(profiles))
        };
        let said = format!("{size} workers, the label on every {every}");
        let gold = BTreeSet::from_iter((0..size).filter(|&place| carries(place)));
        let all = BTreeSet::from_iter(0..size);
        let less_first = |places: &BTreeSet<usize>| {
            let mut places = places.clone();
            places.remove(&0);
            places
        };
        assert_eq!(
            taken(&[7; 8], false),
            (gold.clone(), vec!["long"]),
            "{said}"
        );
        assert_eq!(
            taken(&[7; 7], false),
            (all.clone(), vec!["short"]),
            "{said}"
        );
        assert_eq!(
            taken(&[7; 8], true),
            (less_first(&gold), vec!["long"]),
            "{said}, a retry"
        );
        assert_eq!(
            taken(&[7; 7], true),
            (less_first(&all), vec!["short"]),
            "{said}, a retry"
        );
    }
}

#[derive(Debug)]
struct AsksAgain {
    host: Arc<OnceLock<&'static InProcess>>,
    said: Arc<Mutex<Vec<String>>>,
    inside: Mutex<bool>,
}

impl DecisionScope for AsksAgain {
    fn open(&self, facts: &RequestFacts<'_>, rows: &[Candidate], pool: &PoolFacts<'_>) {
        let Some(host) = self.host.get() else {
            return;
        };
        if std::mem::replace(&mut *self.inside.lock(), true) {
            self.said.lock().push("inside".to_owned());
            return;
        }
        let spec = host.spec();
        let engine = spec.engine();
        let mut copy = *facts;
        copy.prompt_tokens = 1;
        let (cx, mut scratch) = (Constraints::default(), Scratch::default());
        let decided = engine.decide(&copy, pool, rows, &cx, &mut scratch);
        let profile = decided.pick().map(|pick| usize::from(pick.trace.profile));
        let name = profile.and_then(|index| engine.profile_names().nth(index));
        self.said.lock().push(name.unwrap_or("none").to_owned());
        *self.inside.lock() = false;
    }

    fn close(&self) {}
}

impl Filter for AsksAgain {
    fn name(&self) -> &'static str {
        "asks-again"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn needs(&self) -> Needs {
        Needs::default()
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

#[test]
fn a_copy_of_the_facts_a_stage_is_shown_is_decided_by_its_own_binding() {
    let host = Arc::new(OnceLock::new());
    let said = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin().holding_labels().naming_profiles();
    let (its_host, its_said) = (Arc::clone(&host), Arc::clone(&said));
    let added = catalog.filter("asks-again", move || {
        Box::new(AsksAgain {
            host: Arc::clone(&its_host),
            said: Arc::clone(&its_said),
            inside: Mutex::new(false),
        })
    });
    added.expect("a free name");
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{
          "long":{"filter":["healthy","not-tried","asks-again"],"pick":"round-robin"},
          "short":{"filter":["healthy","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"labels":["tier=gold"],
           "profile":"long"},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let document = serde_json::from_str(text).expect("a well-formed document");
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(applied.expect("the document validates")));
    assert!(host.set(engine).is_ok(), "the host is stated once");
    for size in [8, 64] {
        let list: Arc<[Arc<dyn Worker>]> = (0..size)
            .map(|place| carrying(place, &[("tier", "gold")]))
            .collect();
        let members = PublishedList::new(Arc::clone(&list));
        let prompt = Prompt {
            tokens: Some(&[7; 8]),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        said.lock().clear();
        let (_, profile) = went(&list, engine.place(&request));
        assert_eq!(profile, "long", "{size} workers");
        assert_eq!(*said.lock(), ["short"], "{size} workers: the copy");
    }
}

#[test]
fn a_ruled_request_is_held_to_the_meet_of_its_labels_and_its_rule() {
    let engine = labelled();
    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let shares = |model: &'static str, refused: &[usize]| -> Result<[u32; 6], Unplaced> {
        let refused = refused.iter().map(|&at| worker_id(list[at].as_ref()));
        let refused = Vec::from_iter(refused);
        let admits = |worker: &dyn Worker| !refused.contains(&worker_id(worker));
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
        };
        let mut shares = [0_u32; 6];
        for _ in 0..8 {
            shares[went(&list, Ok(engine.place(&request)?)).0] += 1;
        }
        Ok(shares)
    };
    assert_eq!(shares(GOLD, &[0, 3]), Ok([0, 4, 0, 0, 4, 0]));
    assert_eq!(shares(GOLD, &[0, 1, 4]), Err(NONE_CARRIES));
    assert_eq!(shares(ZONED, &[0]), Ok([0, 0, 0, 0, 8, 0]));
    assert_eq!(shares(ZONED, &[0, 4]), Err(NONE_CARRIES));
}

#[test]
fn a_labelled_bindings_request_is_given_back_as_it_was_made() {
    let engine = labelled();
    let published = PublishedList::new(six());
    let members = engine.members_of(published.lent());
    let document = engine.in_force();
    let own = engine.under(&document);
    let now = Instant::now();
    let asked = |seed| {
        let facts = RequestFacts {
            model: GOLD,
            seed,
            ..RequestFacts::default()
        };
        Request::of(b"labelled", facts)
    };
    let first = |decision: Decision| {
        let pick = decision.pick().expect("a worker carries the labels");
        pick.targets
            .as_slice()
            .first()
            .map(|target| target.position)
    };
    let stated = [1, 2, 3];
    for seed in 0..6 {
        let maker = asked(seed);
        let (mut request, mut said) = (asked(seed), None);
        let decision = labels_road::decide(
            own,
            &mut request,
            members,
            &maker,
            None,
            None,
            now,
            &mut said,
            Unstepped,
        );
        let at = first(decision);
        assert!(matches!(at, Some(0 | 1 | 4)), "{at:?}");
        assert_eq!(request.constraints.places, None);

        request.constraints.places = Some(&stated);
        let decision = labels_road::decide(
            own,
            &mut request,
            members,
            &maker,
            None,
            None,
            now,
            &mut said,
            Unstepped,
        );
        assert_eq!(first(decision), Some(1));
        assert_eq!(request.constraints.places, Some(&stated[..]));
    }
}

#[test]
fn a_request_with_no_key_is_drawn_among_the_workers_that_carry_the_labels() {
    for preset in ["manual", "consistent_hashing"] {
        let mut document = PolicySpec::preset(preset).expect("a built-in preset");
        document.generation = 1;
        document.view.labels = vec!["tier=gold".to_owned()];
        document.bindings[0].labels = vec!["tier=gold".to_owned()];
        let engine = holding(&document);
        let list = six();
        let members = PublishedList::new(Arc::clone(&list));
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        let took = (0..64).map(|_| went(&list, engine.place(&request)).0);
        let took = BTreeSet::from_iter(took);
        let carry = BTreeSet::from([0, 1, 4]);
        assert!(
            took.len() > 1 && took.is_subset(&carry),
            "{preset}: {took:?}"
        );
    }
}

#[test]
fn a_canary_a_shadow_and_a_named_profile_decide_among_the_labelled_workers() {
    let busy = |places: &[usize]| {
        let list = six();
        for &at in places {
            (0..5).for_each(|_| list[at].increment_load());
        }
        let members = PublishedList::new(Arc::clone(&list));
        (list, members)
    };
    let gold = r#"["tier=gold"]"#;

    let canary = with_second(gold, r#""canary":{"profile":"next","percent":100}"#);
    let (list, members) = busy(&[0, 1]);
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    for _ in 0..8 {
        assert_eq!(went(&list, canary.place(&request)), (4, "next"));
    }

    let named = with_second(gold, r#""override":"allowed""#);
    let (list, members) = busy(&[0, 1]);
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    for _ in 0..8 {
        let placed = named.place_overriding(&request, b"next");
        assert_eq!(went(&list, placed), (4, "next"));
    }

    let shadowed = with_second(r#"["tier=gold","zone=c"]"#, r#""compare":"next""#);
    let (list, members) = busy(&[4]);
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    for _ in 0..8 {
        assert_eq!(went(&list, shadowed.place(&request)), (4, "live"));
    }
    assert_eq!(shadowed.shadow_kinds(0), [8, 0, 0, 0], "the shadow agrees");
}

#[test]
fn a_demand_is_met_among_the_workers_that_carry_the_labels() {
    let engine = labelled();
    let list = six();
    let taking = |pixels: &'static [usize]| {
        PublishedList::with_facts(Arc::clone(&list), |worker| {
            let at = list.iter().position(|held| Arc::ptr_eq(held, worker));
            FixedFacts {
                vision: at.is_some_and(|at| pixels.contains(&at)),
                ..FixedFacts::default()
            }
        })
    };
    let placed = |members: &PublishedList| -> Result<usize, Unplaced> {
        let request = PlaceRequest {
            demands: Demands {
                vision: true,
                ..Demands::default()
            },
            ..PlaceRequest::of(GOLD, WorkerLists::Single(members.lent()))
        };
        Ok(went(&list, Ok(engine.place(&request)?)).0)
    };
    let members = taking(&[1, 2, 3]);
    for _ in 0..4 {
        assert_eq!(placed(&members), Ok(1));
    }
    let members = taking(&[2, 3, 5]);
    assert_eq!(placed(&members), Err(shed_under("vision")));
}

#[test]
fn a_number_counts_the_workers_a_bindings_labels_leave_out() {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    let engine = holding(&document);
    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let named = |number: usize| -> Result<usize, Unplaced> {
        let number = number.to_string();
        let headers = [(TARGET, number.as_str())];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        Ok(went(&list, Ok(engine.place(&request)?)).0)
    };
    for carries in [0, 1, 4] {
        assert_eq!(named(carries), Ok(carries));
    }
    for left_out in [2, 3, 5] {
        assert_eq!(named(left_out), Err(MISSED));
    }
}

#[test]
fn a_request_whose_labelled_workers_are_all_over_their_thresholds_is_shed_as_saturated() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    let binding = &mut document.bindings[0];
    binding.labels = vec!["tier=gold".to_owned()];
    let mut overload = binding.overload.take().unwrap_or_default();
    overload.shed_when_all_vetoed = true;
    binding.overload = Some(overload);
    let engine = holding(&document);
    let list = six();
    for carries in [0, 1, 4] {
        assert!(list[carries].set_overloaded(true));
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let saturated = Unplaced::Shed {
        reason: ShedReason::Saturated,
        emptied_by: "not-overloaded",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(saturated));
}

#[test]
fn a_ruled_requests_saturated_shed_is_judged_again_among_its_rules_workers() {
    const SATURATED: Unplaced = Unplaced::Shed {
        reason: ShedReason::Saturated,
        emptied_by: "not-overloaded",
        retry_after_secs: 1,
        side: None,
    };
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"random"}},
        "bindings":[{"match":{"model":"*"},"labels":["tier=gold"],"profile":"gold",
                     "overload":{"shed_when_all_vetoed":true}}]}"#;
    let engine = holding(&serde_json::from_str(text).expect("a well-formed document"));
    let list = six();
    list[0].set_status(WorkerStatus::NotReady);
    for over in [1, 4] {
        assert!(list[over].set_overloaded(true));
    }
    let members = PublishedList::new(Arc::clone(&list));
    let shed = |taken: &[usize]| {
        let taken = Vec::from_iter(taken.iter().map(|&at| worker_id(list[at].as_ref())));
        let admits = |worker: &dyn Worker| taken.contains(&worker_id(worker));
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).err()
    };
    assert_eq!(shed(&[0, 1, 2, 3, 4, 5]), Some(SATURATED));
    assert_eq!(shed(&[1, 2]), Some(SATURATED));
    assert_eq!(shed(&[0, 2, 3, 5]), Some(shed_under("healthy")));
    assert_eq!(shed(&[]), Some(shed_under("admits")));
}

#[test]
fn the_declines_and_a_list_of_no_worker_stand_ahead_of_the_labels_shed() {
    use crate::engine::in_process::single::tests::{decided, request, Asks};

    let engine = labelled();
    let nobody: Arc<[Arc<dyn Worker>]> = Vec::new().into();
    let (nobody, bare) = (PublishedList::new(nobody), PublishedList::new(pool(4)));
    let carried = PublishedList::new(six());
    let said = |model: &'static str, list: &PublishedList, states: fn(&mut Constraints<'_>)| {
        let mut made = request();
        made.facts.model = model;
        states(&mut made.constraints);
        let answer = decided(engine, &Asks::of(made, Some(list)));
        match answer.decision {
            Decision::Shed(shed) => (shed.reason, shed.emptied_by),
            other => panic!("a shed, not {other:?}"),
        }
    };
    let nothing: fn(&mut Constraints<'_>) = |_| {};
    let hinted: fn(&mut Constraints<'_>) = |cx| cx.subset_hint = Some(2);
    // Every worker of the three lists is dialed over HTTP.
    let wired: fn(&mut Constraints<'_>) = |cx| cx.wire_modes = WireModes::GRPC;

    let declined = |stage| (ShedReason::PolicyDeclined, stage);
    for list in [&carried, &bare] {
        assert_eq!(said(GOLD, list, hinted), declined("subset-hint"));
        assert_eq!(said(GOLD, list, wired), declined("wires"));
    }
    assert_eq!(
        said(GOLD, &bare, nothing),
        (ShedReason::NoEndpoints, "binding-labels")
    );

    let unlabelled = (ShedReason::NoEndpoints, "none");
    assert_eq!(said(MODEL, &nobody, nothing), unlabelled);
    for states in [nothing, hinted, wired] {
        assert_eq!(said(GOLD, &nobody, states), said(MODEL, &nobody, states));
    }
}

#[test]
fn a_keyless_request_under_a_rule_is_decided_among_the_labelled_workers() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    document.set_rule(0, manual.rule(0).cloned());
    document.generation = 1;
    let whole_list = holding(&document);
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    let held = holding(&document);

    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let shares = |engine: &'static InProcess| {
        let mut shares = [0_u32; 6];
        for _ in 0..12 {
            let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
            shares[went(&list, engine.place(&request)).0] += 1;
        }
        shares
    };
    assert_eq!(shares(whole_list), [2; 6]);
    assert_eq!(shares(held), [4, 4, 0, 0, 4, 0]);
}

pub(super) fn turned_among_gold(sampled: bool) -> &'static InProcess {
    holding(&gold_turns(sampled))
}

fn gold_turns(sampled: bool) -> PolicySpec {
    let explain = if sampled {
        r#""explain":{"sample":1},"#
    } else {
        ""
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,{explain}
            "view":{{"labels":["tier=gold","zone"]}},
            "profiles":{{"live":{{"filter":["healthy","not-overloaded","not-tried"],
                                  "pick":"round-robin"}}}},
            "bindings":[
              {{"match":{{"model":"zoned-*"}},"labels":["zone","tier=gold"],"profile":"live"}},
              {{"match":{{"model":"*"}},"labels":["tier=gold"],"profile":"live"}}]}}"#
    );
    serde_json::from_str(&text).expect("a well-formed document")
}

fn costed_among_gold() -> &'static InProcess {
    let mut document = gold_turns(false);
    let cost = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1},
        "unreported":"missing-as-zero"}}"#;
    let live = document.profiles.get_mut("live");
    live.expect("the live profile").score = vec![serde_json::from_str(cost).expect("a scorer")];
    holding(&document)
}

fn labelled_over(engine: &'static InProcess, members: &PublishedList, model: &str) -> Option<u8> {
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    let spec = &loaded.document.spec;
    let labelled = own.labelled(spec, model);
    assert!(labelled.is_none() || own.alone(spec, model).is_none());
    labelled.map(|(_, at, _)| at)
}

#[test]
fn a_labelled_place_under_the_rotation_takes_one_pick_among_its_workers() {
    one_pick_among_gold(turned_among_gold(false));
}

#[test]
fn a_labelled_place_under_a_scorer_left_unasked_takes_one_pick_among_its_workers() {
    use crate::engine::framework::{InTheWay, Place};

    let engine = costed_among_gold();
    let rules = engine.standing_spec().engine();
    let place = rules.place_for(MODEL, Phase::Single);
    let labels = Place::NotAlone {
        profile: "live",
        in_the_way: InTheWay::Labels,
    };
    assert!(place == labels, "{place:?}");
    assert!(engine.loaded().document.picks_labelled);
    one_pick_among_gold(engine);
}

fn one_pick_among_gold(engine: &'static InProcess) {
    use crate::engine::decision::Overlap;

    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let labelled = |model| labelled_over(engine, &members, model);
    assert_eq!(labelled(MODEL), Some(0));
    assert_eq!(labelled(ZONED), Some(1));

    let lists = WorkerLists::Single(members.lent());
    let mut took = Vec::new();
    let mut zoned = Vec::new();
    for turn in 0..12_u8 {
        let id = format!("turn-{turn}");
        let request = PlaceRequest {
            request_id: Some(id.as_str()),
            attempt: turn % 2,
            ..PlaceRequest::of(MODEL, lists)
        };
        let both = PlaceRequest {
            attempt: turn % 2,
            ..PlaceRequest::of(ZONED, lists)
        };
        zoned.push(went(&list, engine.place(&both)).0);
        let placed = engine.place(&request).expect("a placement");
        assert_eq!(placed.profile, "live", "{id}");
        assert_eq!(
            (placed.routing_key, placed.overlap),
            (None, Overlap::NONE),
            "{id}"
        );
        assert!(placed.decode.is_none() && placed.decode_profile.is_none());
        assert!(!placed.owes_events(), "{id}");
        assert!(engine.explained(id.as_bytes()).is_none(), "{id}");
        let at = list
            .iter()
            .position(|worker| Arc::ptr_eq(worker, &placed.worker));
        took.push(at.expect("a worker of the list"));
    }
    for turns in took.chunks(3) {
        let turns = BTreeSet::from_iter(turns.iter().copied());
        assert_eq!(turns, BTreeSet::from([0, 1, 4]), "{took:?}");
    }
    for turns in zoned.chunks(2) {
        let turns = BTreeSet::from_iter(turns.iter().copied());
        assert_eq!(turns, BTreeSet::from([0, 4]), "{zoned:?}");
    }
    let plain = PlaceRequest::of(MODEL, lists);
    let handed = engine.decide_at(&Made::new(engine, &plain, &[]), Instant::now);
    let (handed, _) = handed
        .ok()
        .and_then(Decided::whole)
        .expect("a whole decision");
    let pick = handed.decision.pick().expect("a pick");
    let first = pick.targets.first().map(|target| target.position);
    assert!(matches!(first, Some(0 | 1 | 4)), "{first:?}");
}

#[test]
fn a_turn_that_lands_on_a_labelled_worker_out_of_service_is_passed_on() {
    a_missed_turn_among_gold(|| turned_among_gold(false));
}

#[test]
fn a_missed_turn_is_passed_on_among_labelled_workers_under_a_scorer_left_unasked() {
    a_missed_turn_among_gold(costed_among_gold);
}

fn a_missed_turn_among_gold(fresh: fn() -> &'static InProcess) {
    let order = |attempts: [u8; 2], requests: u8| {
        let engine = fresh();
        let list = six();
        list[1].set_status(WorkerStatus::NotReady);
        let members = PublishedList::new(Arc::clone(&list));
        let lists = WorkerLists::Single(members.lent());
        let went_to = |turn: u8| {
            let request = PlaceRequest {
                attempt: attempts[usize::from(turn % 2)],
                ..PlaceRequest::of(MODEL, lists)
            };
            went(&list, engine.place(&request)).0
        };
        (0..requests).map(went_to).collect::<Vec<_>>()
    };
    let shares = |order: &[usize]| {
        let mut shares = [0_u32; 6];
        for &at in order {
            shares[at] += 1;
        }
        shares
    };
    let (picked, mixed) = (order([0, 0], 6), order([0, 1], 12));
    for order in [&picked, &mixed] {
        let shares = shares(order);
        assert_eq!([shares[1], shares[2], shares[3], shares[5]], [0; 4]);
    }
    assert_eq!(shares(&picked), [3, 0, 0, 0, 3, 0]);
    assert_eq!(shares(&mixed), [6, 0, 0, 0, 6, 0]);
    let twice = |order: &[usize]| order.windows(2).any(|pair| pair[0] == pair[1]);
    assert!(twice(&picked), "six picks: {picked:?}");
    let made = order([1, 1], 6);
    assert!(!twice(&made), "six requests made: {made:?}");

    let engine = fresh();
    let list = six();
    list[1].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    let spec = &loaded.document.spec;
    let (profile, at, _) = own.labelled(spec, MODEL).expect("a labelled place");
    let (cut, _) = own
        .records(spec, &loaded.clock)
        .cut_at(at)
        .expect("its cut");
    let made = PlaceRequest {
        attempt: 1,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    for _ in 0..4 {
        let passed = loaded.pick_held(profile, own, cut, |state| state.eligible());
        let both = [
            passed.expect("a survivor"),
            went(&list, engine.place(&made)).0,
        ];
        assert_eq!(BTreeSet::from(both), BTreeSet::from([0, 4]));
    }

    let plain = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let handed = |_| {
        let handed = engine.decide_at(&Made::new(engine, &plain, &[]), Instant::now);
        let (handed, _) = handed
            .ok()
            .and_then(Decided::whole)
            .expect("a whole decision");
        let pick = handed.decision.pick().expect("a pick");
        pick.targets.first().map(|target| target.position)
    };
    let turns: Vec<_> = (0..4).map(handed).collect();
    let first = BTreeSet::from_iter(turns.iter().take(2).copied());
    assert_eq!(first, BTreeSet::from([Some(0), Some(4)]), "{turns:?}");
    assert_eq!(turns[..2], turns[2..], "{turns:?}");
}

#[test]
fn one_pick_of_a_labelled_place_leaves_the_made_road_its_sheds_and_its_records() {
    let (picked, made) = (turned_among_gold(false), turned_among_gold(true));

    let bare = PublishedList::new(pool(4));
    let lists = WorkerLists::Single(bare.lent());
    for engine in [picked, made] {
        let shed = engine.place(&PlaceRequest::of(MODEL, lists)).err();
        assert_eq!(shed, Some(NONE_CARRIES));
    }

    let list = six();
    for at in [0, 1, 4] {
        list[at].set_status(WorkerStatus::NotReady);
    }
    let down = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(down.lent());
    let by_pick = picked.place(&PlaceRequest::of(MODEL, lists)).err();
    let by_making = made.place(&PlaceRequest::of(MODEL, lists)).err();
    assert!(by_pick.is_some(), "no labelled worker is ready");
    assert_eq!(by_pick, by_making);

    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let rules = made.standing_spec().engine();
    let kept = |id: &'static str, input_window: u32| {
        let request = PlaceRequest {
            request_id: Some(id),
            demands: Demands {
                input_window,
                ..Demands::default()
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let (at, profile) = went(&list, made.place(&request));
        assert!([0, 1, 4].contains(&at) && profile == "live", "{id}");
        let record = made.explained(id.as_bytes());
        let record = record.expect("the decision is kept");
        let pick = record.decision.pick().expect("a pick");
        let trace = pick.trace;
        (
            (record.binding, record.shadow, record.shadow_target),
            (record.decode_shadow, record.decode_shadow_target),
            (trace.made_under(), trace.survivors.get(), trace.generation),
            (trace.lifted, trace.top_len, pick.targets.len()),
            (pick.session_verdict, pick.overlap(), pick.placed_by()),
            record.names(rules),
        )
    };
    let (plain, asked) = (kept("kept-plain", 0), kept("kept-asked", 1));
    assert_eq!(plain, asked);
    assert_eq!((plain.0 .0, plain.2 .1), (Some(1), Some(3)));
    let names = plain.5.expect("the generation's names");
    assert_eq!(
        (names.profile.as_str(), names.picker.as_str()),
        ("live", "round-robin")
    );

    let refused = worker_id(list[0].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut shares = [0_u32; 6];
    for _ in 0..8 {
        shares[went(&list, picked.place(&request)).0] += 1;
    }
    assert_eq!(shares, [0, 4, 0, 0, 4, 0]);
}

fn picked_among_gold(pick: &str, sampled: bool) -> &'static InProcess {
    let explain = if sampled {
        r#""explain":{"sample":1},"#
    } else {
        ""
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,{explain}
            "view":{{"labels":["tier=gold"],"headers":["x-shown"]}},
            "profiles":{{"live":{{"filter":["healthy","not-overloaded","not-tried"],
                                  "pick":"{pick}"}}}},
            "bindings":[
              {{"match":{{"model":"*"}},"labels":["tier=gold"],"profile":"live"}}]}}"#
    );
    holding(&serde_json::from_str(&text).expect("a well-formed document"))
}

const DRAWN_OR_IN_ORDER: [&str; 3] = ["random", "best", "passthrough"];

#[test]
fn a_labelled_place_under_a_draw_or_an_order_takes_one_pick_among_its_workers() {
    use crate::engine::decision::Overlap;

    for pick in DRAWN_OR_IN_ORDER {
        let engine = picked_among_gold(pick, false);
        let list = six();
        let members = PublishedList::new(Arc::clone(&list));
        assert_eq!(labelled_over(engine, &members, MODEL), Some(0), "{pick}");
        assert!(engine.loaded().document.picks_labelled, "{pick}");

        let lists = WorkerLists::Single(members.lent());
        let mut took = BTreeSet::new();
        // 48 picks reach each of the three, missing one about once in 10^8 runs.
        for turn in 0..48_u8 {
            let (id, shown) = (format!("{pick}-{turn}"), target::Counted::of(&[]));
            let request = PlaceRequest {
                request_id: Some(id.as_str()),
                headers: &shown,
                ..PlaceRequest::of(MODEL, lists)
            };
            let placed = engine.place(&request).expect("a placement");
            assert_eq!(shown.every.get(), 0, "{id}: no request is made");
            assert_eq!(placed.profile, "live", "{id}");
            assert_eq!(
                (placed.routing_key, placed.overlap),
                (None, Overlap::NONE),
                "{id}"
            );
            assert!(placed.decode.is_none() && placed.decode_profile.is_none());
            assert!(!placed.owes_events(), "{id}");
            assert!(engine.explained(id.as_bytes()).is_none(), "{id}");
            let at = list
                .iter()
                .position(|worker| Arc::ptr_eq(worker, &placed.worker));
            took.insert(at.expect("a worker of the list"));
        }
        let reached: &[usize] = if pick == "passthrough" {
            &[0]
        } else {
            &[0, 1, 4]
        };
        assert_eq!(took, BTreeSet::from_iter(reached.iter().copied()), "{pick}");

        let shown = target::Counted::of(&[]);
        let later = PlaceRequest {
            attempt: 1,
            headers: &shown,
            ..PlaceRequest::of(MODEL, lists)
        };
        let (at, _) = went(&list, engine.place(&later));
        assert!([0, 1, 4].contains(&at), "{pick}: {at}");
        assert!(shown.every.get() > 0, "{pick}: a later attempt is made");

        let plain = PlaceRequest::of(MODEL, lists);
        let handed = engine.decide_at(&Made::new(engine, &plain, &[]), Instant::now);
        let (handed, _) = handed
            .ok()
            .and_then(Decided::whole)
            .expect("a whole decision");
        let named = handed.decision.pick().expect("a pick");
        let first = named.targets.first().map(|target| target.position);
        assert!(matches!(first, Some(0 | 1 | 4)), "{pick}: {first:?}");
    }
}

const DRAWS: u32 = 4_096;

/// The most an eligible worker's share may stand off the even share of two workers over [`DRAWS`]
/// requests: six standard deviations of a fair draw (32 requests there).
const OFF_EVEN: u32 = 192;

#[test]
fn a_draw_among_labelled_workers_is_even_over_the_eligible_ones_on_both_roads() {
    for pick in ["random", "best"] {
        let engine = picked_among_gold(pick, false);
        let list = six();
        list[1].set_status(WorkerStatus::NotReady);
        let members = PublishedList::new(Arc::clone(&list));
        let lists = WorkerLists::Single(members.lent());
        for attempt in [0, 1] {
            let (mut shares, mut made) = ([0_u32; 6], 0_u32);
            for _ in 0..DRAWS {
                let shown = target::Counted::of(&[]);
                let request = PlaceRequest {
                    attempt,
                    headers: &shown,
                    ..PlaceRequest::of(MODEL, lists)
                };
                shares[went(&list, engine.place(&request)).0] += 1;
                made += u32::from(shown.every.get() != 0);
            }
            let under = format!("{pick}, attempt {attempt}: {shares:?}, {made} made");
            assert_eq!(
                [shares[1], shares[2], shares[3], shares[5]],
                [0; 4],
                "{under}"
            );
            for share in [shares[0], shares[4]] {
                assert!(share.abs_diff(DRAWS / 2) <= OFF_EVEN, "{under}");
            }
            if attempt == 0 {
                assert!(made <= 8, "{under}");
            } else {
                assert_eq!(made, DRAWS, "{under}");
            }
        }
    }
}

#[test]
fn a_pick_in_order_takes_the_first_labelled_worker_that_is_eligible() {
    let picked = picked_among_gold("passthrough", false);
    let list = six();
    for first in [0, 1, 4] {
        let members = PublishedList::new(Arc::clone(&list));
        let lists = WorkerLists::Single(members.lent());
        for attempt in [0, 1] {
            let shown = target::Counted::of(&[]);
            let request = PlaceRequest {
                attempt,
                headers: &shown,
                ..PlaceRequest::of(MODEL, lists)
            };
            let at = went(&list, picked.place(&request)).0;
            assert_eq!(at, first, "attempt {attempt}");
            let made = shown.every.get() != 0;
            assert_eq!(made, attempt != 0, "the first attempt is a pick's");
        }
        list[first].set_status(WorkerStatus::NotReady);
    }
    let down = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(down.lent()));
    let by_pick = picked.place(&request).err();
    assert!(by_pick.is_some(), "no labelled worker is ready");
    let made = picked_among_gold("passthrough", true);
    assert_eq!(by_pick, made.place(&request).err());
}

#[test]
fn a_pick_under_a_draw_or_an_order_leaves_the_made_road_its_sheds_and_its_records() {
    for pick in DRAWN_OR_IN_ORDER {
        let (picked, made) = (
            picked_among_gold(pick, false),
            picked_among_gold(pick, true),
        );
        let bare = PublishedList::new(pool(4));
        let lists = WorkerLists::Single(bare.lent());
        for engine in [picked, made] {
            let shed = engine.place(&PlaceRequest::of(MODEL, lists)).err();
            assert_eq!(shed, Some(NONE_CARRIES), "{pick}");
        }

        let list = six();
        for at in [0, 1, 4] {
            list[at].set_status(WorkerStatus::NotReady);
        }
        let down = PublishedList::new(Arc::clone(&list));
        let lists = WorkerLists::Single(down.lent());
        let by_pick = picked.place(&PlaceRequest::of(MODEL, lists)).err();
        let by_making = made.place(&PlaceRequest::of(MODEL, lists)).err();
        assert!(by_pick.is_some(), "{pick}: no labelled worker is ready");
        assert_eq!(by_pick, by_making, "{pick}");

        let rules = made.standing_spec().engine();
        assert!(rules.picks_labelled(), "{pick}");
        assert!(!made.loaded().document.picks_labelled, "{pick}");
        let list = six();
        let members = PublishedList::new(Arc::clone(&list));
        let shown = target::Counted::of(&[]);
        let request = PlaceRequest {
            request_id: Some("kept"),
            headers: &shown,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let (at, profile) = went(&list, made.place(&request));
        assert!([0, 1, 4].contains(&at) && profile == "live", "{pick}");
        assert!(shown.every.get() > 0, "{pick}: the request is made");
        let record = made.explained(b"kept").expect("the decision is kept");
        let names = record.names(rules).expect("the generation's names");
        assert_eq!(
            (names.profile.as_str(), names.picker.as_str()),
            ("live", pick),
            "{pick}"
        );
    }
}

#[test]
fn the_labels_still_stand_in_the_way_of_a_callers_own_pick() {
    use crate::engine::framework::{InTheWay, Place};

    let engine = turned_among_gold(false);
    let rules = engine.standing_spec().engine();
    let place = rules.place_for(MODEL, Phase::Single);
    assert!(
        matches!(
            place,
            Place::NotAlone {
                profile: "live",
                in_the_way: InTheWay::Labels
            }
        ),
        "{place:?}"
    );
    let named = rules.not_alone().expect("the labelled place is named");
    assert_eq!(
        (named.profile, named.in_the_way),
        ("live", InTheWay::Labels)
    );
    assert!(!rules.singles_alone());
    assert!(rules.picks_labelled() && engine.loaded().document.picks_labelled);
    let sampled = turned_among_gold(true);
    assert!(sampled.standing_spec().engine().picks_labelled());
    assert!(!sampled.loaded().document.picks_labelled);

    for pick in DRAWN_OR_IN_ORDER {
        let rules = picked_among_gold(pick, false).standing_spec().engine();
        let place = rules.place_for(MODEL, Phase::Single);
        let named = Place::NotAlone {
            profile: "live",
            in_the_way: InTheWay::Labels,
        };
        assert!(place == named, "{pick}: {place:?}");
        assert!(!rules.singles_alone() && rules.picks_labelled(), "{pick}");
    }

    let mut two = PolicySpec::preset("power_of_two").expect("a built-in preset");
    two.generation = 1;
    two.view.labels = vec!["tier=gold".to_owned()];
    two.bindings[0].labels = vec!["tier=gold".to_owned()];
    let two = holding(&two);
    let members = PublishedList::new(six());
    assert_eq!(labelled_over(two, &members, MODEL), None);
    assert!(!two.standing_spec().engine().picks_labelled());
    assert!(!two.loaded().document.picks_labelled);
}

#[test]
fn a_rule_that_refuses_a_labelled_pick_is_not_asked_on_past_the_labels() {
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    let in_order = holding(&document);
    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    assert_eq!(labelled_over(in_order, &members, MODEL), Some(0));

    let refused = [0, 1].map(|at| worker_id(list[at].as_ref()));
    let admits = |worker: &dyn Worker| !refused.contains(&worker_id(worker));
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let drawn = ["random", "best"].map(|pick| picked_among_gold(pick, false));
    for engine in [in_order, drawn[0], drawn[1], turned_among_gold(false)] {
        for _ in 0..8 {
            assert_eq!(went(&list, engine.place(&request)).0, 4);
        }
    }
}

#[test]
fn a_labelled_bindings_requests_keep_to_its_workers_from_the_draws_floor_up() {
    for preset in ["round_robin", "passthrough", "random", "power_of_two"] {
        for size in [DRAW_FROM, 4 * DRAW_FROM] {
            let mut document = PolicySpec::preset(preset).expect("a built-in preset");
            document.generation = 1;
            document.view.labels = vec!["tier=gold".to_owned()];
            document.bindings[0].labels = vec!["tier=gold".to_owned()];
            let engine = holding(&document);
            let carries = |place: usize| place % 3 == 1;
            let list: Arc<[Arc<dyn Worker>]> = (0..size)
                .map(|place| {
                    let labels: &[(&str, &str)] = if carries(place) {
                        &[("tier", "gold")]
                    } else {
                        &[]
                    };
                    carrying(place, labels)
                })
                .collect();
            let members = PublishedList::new(Arc::clone(&list));
            let gold = BTreeSet::from_iter((0..size).filter(|&place| carries(place)));
            let said = format!("{preset}, {size} workers");

            let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
            let took = (0..4 * size).map(|_| went(&list, engine.place(&request)).0);
            let took = BTreeSet::from_iter(took);
            assert!(took.is_subset(&gold), "{said}: {took:?}");
            match preset {
                "round_robin" => assert_eq!(took, gold, "{said}: the turns"),
                "passthrough" => assert_eq!(took, BTreeSet::from([1]), "{said}"),
                _ => assert!(took.len() > 1, "{said}: {took:?}"),
            }

            let tried = [worker_id(list[1].as_ref())];
            let retry = PlaceRequest {
                attempt: 1,
                tried: &tried,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let took = (0..4 * size).map(|_| went(&list, engine.place(&retry)).0);
            let took = BTreeSet::from_iter(took);
            assert!(
                took.is_subset(&gold) && !took.contains(&1),
                "{said}, a retry: {took:?}"
            );
        }
    }
}

#[test]
fn the_count_of_a_models_labelled_workers_is_the_workers_its_placements_reach() {
    let engine = labelled();
    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    for (model, carry) in [(GOLD, [0, 1, 4].as_slice()), (ZONED, [0, 4].as_slice())] {
        let count = engine.labelled_count(model, Phase::Single, members.lent());
        assert_eq!(count, Some(carry.len()), "{model}");
        let request = PlaceRequest::of(model, WorkerLists::Single(members.lent()));
        let reached = (0..24).map(|_| went(&list, engine.place(&request)).0);
        let reached = BTreeSet::from_iter(reached);
        assert!(reached.is_subset(&BTreeSet::from_iter(carry.iter().copied())));
        if model == GOLD {
            assert_eq!(reached.len(), carry.len(), "the turns reach every one");
        }
    }
    trip(&list[1]);
    let count = engine.labelled_count(GOLD, Phase::Single, members.lent());
    assert_eq!(count, Some(3), "a worker out of service is counted");

    let none = PublishedList::new(pool(4));
    for model in [GOLD, ZONED] {
        let count = engine.labelled_count(model, Phase::Single, none.lent());
        assert_eq!(count, Some(0), "{model}");
        let lists = WorkerLists::Single(none.lent());
        let shed = engine.place(&PlaceRequest::of(model, lists)).err();
        assert_eq!(shed, Some(NONE_CARRIES), "{model}");
    }
}

#[test]
fn the_count_answers_nothing_where_no_one_binding_holds_every_request_to_labels() {
    let published = PublishedList::new(six());
    let count = |engine: &InProcess, model: &str, phase: Phase| {
        engine.labelled_count(model, phase, published.lent())
    };

    let plain = hosted(preset("round_robin"));
    assert_eq!(
        count(plain, GOLD, Phase::Single),
        None,
        "no labelled binding"
    );

    let engine = labelled();
    assert_eq!(count(engine, "other-1", Phase::Single), None);
    assert_eq!(count(engine, GOLD, Phase::Single), Some(3));
    assert_eq!(
        count(engine, GOLD, Phase::Prefill),
        None,
        "no plan of the phase"
    );

    assert_eq!(count(long_held(), MODEL, Phase::Single), None);
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"turns":{"filter":["healthy","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"turns"},
          {"match":{"model":"*"},"labels":["tier=gold"],"profile":"turns"}]}"#;
    let asked_first = holding(&serde_json::from_str(text).expect("a well-formed document"));
    assert_eq!(count(asked_first, MODEL, Phase::Single), None);

    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"turns":{"filter":["healthy","not-tried"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"gold-*"},"labels":["tier=gold"],"profile":"turns"}]}"#;
    let named_alone = holding(&serde_json::from_str(text).expect("a well-formed document"));
    assert_eq!(count(named_alone, GOLD, Phase::Single), Some(3));
    assert_eq!(
        count(named_alone, "other-1", Phase::Single),
        None,
        "no binding names it"
    );
}

#[test]
fn the_plans_word_answers_for_the_request_a_hosts_route_makes() {
    use crate::engine::framework::Place;

    let planned = |plan: &str| {
        let turns = r#"{"filter":["healthy","not-tried"],"pick":"round-robin"}"#;
        let encode = if plan == "epd" {
            r#""encode":"items","#
        } else {
            ""
        };
        let sides = if plan == "single" {
            r#""profile":"first""#.to_owned()
        } else {
            format!(r#""plan":"{plan}","profile":{{{encode}"prefill":"first","decode":"later"}}"#)
        };
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"items":{turns},"first":{turns},"later":{turns}}},
                "bindings":[{{"match":{{"model":"gold-*"}},{sides}}}]}}"#
        );
        holding(&serde_json::from_str(&text).expect("a well-formed document"))
    };
    let phases = [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode];
    for (plan, places) in [
        ("single", [true, false, false, false]),
        ("pd-pair", [false, true, true, false]),
        ("epd", [false, true, true, true]),
    ] {
        let engine = planned(plan);
        let said = phases.map(|phase| engine.plan_places(GOLD, phase));
        assert_eq!(said, places, "{plan}");
        let unnamed = phases.map(|phase| engine.plan_places("other-1", phase));
        assert_eq!(unnamed, [false; 4], "{plan}: no binding names the model");
    }

    let handle = planned("single").spec();
    let lone = handle.place_for(GOLD, Phase::Prefill);
    assert_ne!(
        lone,
        Place::Unbound,
        "a lone prefill under a plan of one profile"
    );

    let asked_first = long_held();
    assert!(asked_first.plan_places(MODEL, Phase::Single));
    assert!(!asked_first.plan_places(MODEL, Phase::Prefill));

    let turns = r#"{"filter":["healthy","not-tried"],"pick":"round-robin"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"first":{turns},"later":{turns}}},
            "bindings":[
              {{"match":{{"model":"gold-*"}},"plan":"pd-pair",
                "profile":{{"prefill":"first","decode":"later"}}}},
              {{"match":{{"model":"gold-*","prompt_tokens":{{"min":8}}}},"profile":"first"}}]}}"#
    );
    let by_size = holding(&serde_json::from_str(&text).expect("a well-formed document"));
    let said = phases.map(|phase| by_size.plan_places(GOLD, phase));
    assert_eq!(
        said,
        [true, true, true, false],
        "a size selects single requests"
    );
}
