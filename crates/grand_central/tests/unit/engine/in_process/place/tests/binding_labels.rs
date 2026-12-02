//! The cases of a request placed under a document one of whose bindings
//! holds its workers to labels (`match.labels`). The call that places a
//! request answers a worker that carries every label of the request's
//! binding, on each way its decision runs, and sheds the request under the
//! engine's own name for it where no worker it may take carries them.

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

/// A model of the binding held to `tier=gold`.
const GOLD: &str = "gold-1";

/// A model of the binding held to `tier=gold` and to a `zone`.
const ZONED: &str = "zoned-1";

/// A single request's shed with no endpoint under the name `emptied_by`.
const fn shed_under(emptied_by: &'static str) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by,
        retry_after_secs: 1,
        side: None,
    }
}

/// The shed of a request none of whose workers carries its binding's
/// labels.
const NONE_CARRIES: Unplaced = shed_under("binding-labels");

/// A ready worker at `place` of a case's list whose registration carries
/// `labels`.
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

/// Six workers. Those at 0, 1 and 4 carry `tier=gold`, and those at 0, 2,
/// 4 and 5 a `zone`: the one at 4 the zone `c`.
fn six() -> Arc<[Arc<dyn Worker>]> {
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

/// The engine of `document` under a host that holds a binding's labels
/// and hands the engine the profile a request names, as its catalog says.
fn holding(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().holding_labels().naming_profiles();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// Three bindings, each under a profile of its own name. The requests of
/// `gold-*` are held to the workers that carry `tier=gold`, those of
/// `zoned-*` to the workers that carry `tier=gold` and a `zone`, and every
/// other request to none. `gold` and `rest` take turns, and `zoned` ranks
/// its workers by their requests. The last binding's `match` takes every
/// model. Every decision is kept as a sample.
fn labelled() -> &'static InProcess {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"labels":["tier=gold","zone"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "zoned":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "rest":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"gold-*","labels":["tier=gold"]},"profile":"gold"},
          {"match":{"model":"zoned-*","labels":["zone","tier=gold"]},"profile":"zoned"},
          {"match":{"model":"*"},"profile":"rest"}]}"#;
    holding(&serde_json::from_str(text).expect("a well-formed document"))
}

/// Two bindings of every model. The first asks a prompt of eight tokens or
/// more and holds its workers to `tier=gold`, under the rotation `long`.
/// The second takes every other request, under the rotation `short`.
fn long_held() -> &'static InProcess {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"pick":"round-robin"},
          "short":{"filter":["healthy","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8},"labels":["tier=gold"]},
           "profile":"long"},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    holding(&serde_json::from_str(text).expect("a well-formed document"))
}

/// One binding of every model that lists `labels`, under the rotation
/// `live`, with `second` as the rest of its text. `next` ranks its
/// workers by their requests.
fn with_second(labels: &str, second: &str) -> &'static InProcess {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":["tier=gold","zone=c"]}},
            "profiles":{{
              "live":{{"filter":["healthy","not-tried"],"pick":"round-robin"}},
              "next":{{"filter":["healthy","not-tried"],"score":["least-requests"],
                       "pick":"best"}}}},
            "bindings":[
              {{"match":{{"model":"*","labels":{labels}}},"profile":"live",{second}}}]}}"#
    );
    holding(&serde_json::from_str(&text).expect("a well-formed document"))
}

/// Under a document a binding of which lists a label, a list's word asks
/// a request ahead of its decision where a binding its model's requests
/// can take lists one: a request of the model the list was first asked
/// for, and one of another labelled binding's model. A request of the
/// binding that lists none is asked nothing. Where a prompt's size chooses
/// between a labelled binding and the next, every request of the model is
/// asked. No profile of the documents reads a signal, and the list's other
/// word says so of each. Under a document that lists no label the list
/// asks no request ahead.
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

/// A labelled binding's requests go to the workers that carry every label
/// it lists and to no other, under a picker that takes turns and under one
/// that ranks: the turns go round those workers alone. The requests of a
/// binding that lists none go round the whole list. The record kept of a
/// decision names the request's binding.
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

/// Where no worker of a request's list carries its binding's labels, the
/// request is shed with no endpoint under the engine's own name for it. It
/// is handed to no later binding: the document's last takes every model
/// and holds its requests to no label, and a request of another model is
/// placed under it over the same list. A worker that joins the list with
/// the labels takes the next request.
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
    // It states no zone: the binding that asks one has no worker still.
    let zoned = engine.place(&PlaceRequest::of(ZONED, lists)).err();
    assert_eq!(zoned, Some(NONE_CARRIES));
}

/// A labelled binding takes the requests its other fields take, and its
/// labels choose none. Here its `match` asks a prompt of eight tokens or
/// more beside a label. A prompt of that size is held to the workers that
/// carry the label. A shorter one is the next binding's, and its requests
/// go round the whole list.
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

/// A request that states its route's rule is held to the workers that
/// carry its binding's labels and that the rule takes. Under a picker that
/// takes turns the workers the rule takes are the call's places ahead of
/// its first decision, and that decision is held to the meet of the two.
/// Under a picker that ranks, the rule is asked of the decision's targets,
/// which carry the labels, and then of the list. A rule that takes none of
/// the workers that carry the labels leaves the request no worker: it is
/// shed under the labels' name.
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
    // `tier=gold` stands at 0, 1 and 4, and a zone beside it at 0 and 4.
    assert_eq!(shares(GOLD, &[0, 3]), Ok([0, 4, 0, 0, 4, 0]));
    assert_eq!(shares(GOLD, &[0, 1, 4]), Err(NONE_CARRIES));
    assert_eq!(shares(ZONED, &[0]), Ok([0, 0, 0, 0, 8, 0]));
    assert_eq!(shares(ZONED, &[0, 4]), Err(NONE_CARRIES));
}

/// A request with no key under a labelled binding whose profile leaves it
/// to a draw: under a sessions rule of the assignment `random`, and under
/// the plain hash ring. Under a binding that lists no label one pick over
/// the whole list decides such a request. Under one that lists some the
/// request is decided whole, held to the workers that carry them: 64
/// requests land on those three alone, and on more than one of them.
#[test]
fn a_request_with_no_key_is_drawn_among_the_workers_that_carry_the_labels() {
    for preset in ["manual", "consistent_hashing"] {
        let mut document = PolicySpec::preset(preset).expect("a built-in preset");
        document.generation = 1;
        document.view.labels = vec!["tier=gold".to_owned()];
        document.bindings[0].matcher.labels = vec!["tier=gold".to_owned()];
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

/// A canary's decision, a shadow's and a named profile's are made among
/// the workers that carry the binding's labels, as the live profile's is.
/// Three workers carry `tier=gold` and two of the three are busy. A canary
/// that takes every request and ranks by its workers' requests sends each
/// one to the third, past the idle workers the labels leave out, and so
/// does that profile where a request names it. A shadow that ranks so,
/// beside a rotation over the one worker that carries both labels, agrees
/// with it every time, though that worker is the busy one.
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

    let shadowed = with_second(r#"["tier=gold","zone=c"]"#, r#""shadow":"next""#);
    let (list, members) = busy(&[4]);
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    for _ in 0..8 {
        assert_eq!(went(&list, shadowed.place(&request)), (4, "live"));
    }
    assert_eq!(shadowed.shadow_kinds(0), [8, 0, 0, 0], "the shadow agrees");
}

/// A request that states a hard demand beside its binding's labels is held
/// to the workers that carry the labels and meet the demand. Where workers
/// meet the demand and none of them carries the labels, the request is
/// shed under the demand's name: among the workers that carry the labels,
/// the demand took the last.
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
    // `tier=gold` stands at 0, 1 and 4.
    let members = taking(&[1, 2, 3]);
    for _ in 0..4 {
        assert_eq!(placed(&members), Ok(1));
    }
    let members = taking(&[2, 3, 5]);
    assert_eq!(placed(&members), Err(shed_under("vision")));
}

/// A limit of record. A request that names its worker by a number counts
/// the workers it can be sent to, and its binding's labels are no part of
/// that count: the number reaches the workers the labels leave out too. A
/// number that reaches a worker that carries the labels takes the request
/// there. One that reaches any other worker is shed as a request whose
/// named worker cannot take it: its decision, held to that worker's
/// place, is left no worker by the labels.
#[test]
fn a_number_counts_the_workers_a_bindings_labels_leave_out() {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].matcher.labels = vec!["tier=gold".to_owned()];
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

/// What the decision declines ahead of a request's rows stands ahead of
/// the labels' shed, and a list of no worker is shed as under any binding.
///
/// A labelled binding's request that states a subset hint, or wires its
/// list does not hold, is declined under that stage's name: over a list
/// where workers carry the labels and over one where none does. So a
/// request's own word is answered the same whatever workers its list
/// holds. Over a list of no worker such a request reads what a request of
/// an unlabelled binding reads there, each of the three ways: no stage
/// emptied that list. The labels' own shed stands where the list holds
/// workers and none carries them.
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

/// A labelled binding under a sessions rule decides a request that states
/// no key of the rule whole, among the workers that carry its labels. The
/// rule places no request without a key, so under a binding that lists no
/// label one pick of the profile's picker places such a request, over the
/// whole list. One pick would step past the labels: the turns of a
/// labelled binding go round its three workers alone.
#[test]
fn a_keyless_request_under_a_rule_is_decided_among_the_labelled_workers() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    document.bindings[0]
        .sessions
        .clone_from(&manual.bindings[0].sessions);
    document.generation = 1;
    let whole_list = holding(&document);
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].matcher.labels = vec!["tier=gold".to_owned()];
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
    // `tier=gold` stands at 0, 1 and 4.
    assert_eq!(shares(held), [4, 4, 0, 0, 4, 0]);
}
