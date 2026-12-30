use super::*;
use crate::stages::registry::StageRegistry;

#[test]
fn a_registration_is_laid_over_what_it_expects() {
    check_expectations(local_door);
}

#[test]
fn a_found_row_states_its_event_signal() {
    check_event_signal(local_door);
}

#[test]
fn a_found_row_states_its_event_signal_under_an_uncached_tokens_match() {
    let applied = |bindings: &str| {
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {{
                "warm": {{ "filter": ["healthy"], "score": ["least-load"], "pick": "best" }},
                "cold": {{ "filter": ["healthy"], "pick": "round-robin" }},
                "side": {{ "filter": ["healthy"], "pick": "round-robin" }}
              }},
              "bindings": [{bindings}]
            }}"#
        );
        let spec: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        let catalog = StageRegistry::builtin().estimating_uncached_tokens();
        AppliedSpec::validate_in(&spec, &catalog, &[]).expect("the document validates")
    };
    type Row = (&'static str, Role, WireModes, bool);
    let cases: [(&str, &[Row]); 3] = [
        (
            r#"{ "match": { "model": "chat/*", "uncached_tokens": { "max": 32 } }, "profile": "warm" },
               { "match": { "model": "chat/*" }, "profile": "cold" }"#,
            &[
                ("chat/x", Role::Single, WireModes::GRPC, true),
                ("chat/x", Role::Prefill, WireModes::GRPC, true),
                ("chat/x", Role::Decode, WireModes::GRPC, false),
                ("chat/x", Role::Encode, WireModes::GRPC, false),
                ("chat/x", Role::Single, WireModes::HTTP, false),
                ("other", Role::Single, WireModes::GRPC, false),
            ],
        ),
        (
            r#"{ "match": { "model": "pd/*", "uncached_tokens": { "max": 32 } },
                 "plan": "pd-pair", "profile": { "prefill": "warm", "decode": "side" } },
               { "match": { "model": "pd/*" },
                 "plan": "pd-pair", "profile": { "prefill": "cold", "decode": "side" } }"#,
            &[
                ("pd/x", Role::Prefill, WireModes::GRPC, true),
                ("pd/x", Role::Decode, WireModes::GRPC, false),
                ("pd/x", Role::Single, WireModes::GRPC, false),
                ("pd/x", Role::Prefill, WireModes::HTTP, false),
                ("other", Role::Prefill, WireModes::GRPC, false),
            ],
        ),
        (
            r#"{ "match": { "model": "epd/*", "uncached_tokens": { "max": 32 } },
                 "plan": "epd", "profile": { "encode": "side", "prefill": "warm", "decode": "side" } },
               { "match": { "model": "epd/*" },
                 "plan": "epd", "profile": { "encode": "side", "prefill": "cold", "decode": "side" } }"#,
            &[
                ("epd/x", Role::Prefill, WireModes::GRPC, true),
                ("epd/x", Role::Decode, WireModes::GRPC, false),
                ("epd/x", Role::Encode, WireModes::GRPC, false),
                ("epd/x", Role::Single, WireModes::GRPC, false),
                ("other", Role::Prefill, WireModes::GRPC, false),
            ],
        ),
    ];
    for (bindings, rows) in cases {
        for &(model, role, wire_modes, asked) in rows {
            let (store, door) = local_door();
            store.apply(applied(bindings)).expect("the spec applies");
            let found = WorkerFacts {
                models: vec![model.to_owned()],
                role,
                wire_modes,
                signals: Signals {
                    events: !asked,
                    ..Signals::default()
                },
                ..stated()
            };
            door.found_one_over(&Registrant::Control, Precondition::Absent, URL, &|_| {
                found.clone()
            })
            .expect("registered");
            let row = door.read_under(URL).expect("the found row");
            assert_eq!(
                row.facts.signals.events, asked,
                "{model} {role:?} {wire_modes:?}"
            );
            assert_eq!(
                indexed_under(&row).is_some(),
                asked,
                "{model} {role:?} {wire_modes:?}"
            );
        }
    }
}

fn prefill_reads_the_index() -> AppliedSpec {
    let text = r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": {
            "default": { "filter": ["healthy"], "pick": "round-robin" },
            "prefill": { "filter": ["healthy"], "score": ["prefix-affinity"], "pick": "best" },
            "decode": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" }
          },
          "bindings": [
            { "match": { "model": "pd/*" }, "plan": "pd-pair",
              "profile": { "prefill": "prefill", "decode": "decode" } },
            { "match": { "model": "*" }, "profile": "default" }
          ]
        }"#;
    let mut spec: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    spec.generation = 1;
    AppliedSpec::validate(&spec).expect("the document validates")
}

pub(crate) fn check_event_signal(open: impl Fn() -> (Arc<MemoryStore>, Box<dyn Rows>)) {
    const PAIRED: &str = "pd/x";
    let rows = [
        (PAIRED, Role::Prefill, WireModes::GRPC, false, true),
        (PAIRED, Role::Decode, WireModes::GRPC, true, false),
        (PAIRED, Role::Single, WireModes::GRPC, true, false),
        (PAIRED, Role::Prefill, WireModes::HTTP, true, false),
        ("other", Role::Prefill, WireModes::GRPC, true, false),
    ];
    for (model, role, wire_modes, events, asked) in rows {
        let (store, door) = open();
        store
            .apply(prefill_reads_the_index())
            .expect("the first generation");
        let found = WorkerFacts {
            models: vec![model.to_owned()],
            role,
            wire_modes,
            signals: Signals {
                events,
                ..Signals::default()
            },
            ..stated()
        };
        door.found_one_over(&Registrant::Control, Precondition::Absent, URL, &|_| {
            found.clone()
        })
        .expect("registered");
        let row = door.read_under(URL).expect("the found row");
        assert_eq!(
            row.facts.signals.events, asked,
            "{model} {role:?} {wire_modes:?}"
        );
        assert_eq!(indexed_under(&row).is_some(), asked);

        let mut later = PolicySpec::preset("cache_aware").expect("the preset");
        later.generation = 2;
        store
            .apply(AppliedSpec::validate(&later).expect("the preset validates"))
            .expect("the second generation");
        door.found_one(&Registrant::Control, URL, &|_| found.clone())
            .expect("laid again");
        let row = door.read_under(URL).expect("the row laid again");
        assert_eq!(
            row.facts.signals.events,
            wire_modes == WireModes::GRPC,
            "{model} {role:?} {wire_modes:?} under the later generation"
        );
    }
}

pub(crate) fn check_expectations(open: Open) {
    let (store, door) = open();
    let control = Registrant::Control;
    let pool = Registrant::provider("pool", "private/key").expect("a maker");
    let unstated = |_: Option<&WorkerFacts>| -> WorkerFacts { panic!("no fact is stated") };

    let added = door.found_one_over(&control, Precondition::Absent, URL, &|_| stated());
    let row = door.read_under(URL).expect("the added row");
    assert_eq!(added, Ok(MembershipWriteOutcome::Registered(row.id)));
    let epoch = store.epoch();
    for maker in [&control, &pool] {
        assert_eq!(
            door.found_one_over(maker, Precondition::Absent, URL, &unstated),
            Err(MembershipWriteRefused::Stands)
        );
    }

    let seen = Precondition::AtRevision(standing(&row));
    assert_eq!(
        door.found_one_over(&control, seen, URL, &|_| stated()),
        Ok(MembershipWriteOutcome::Unmoved(row.id))
    );
    assert_eq!(
        door.found_one_over(&pool, seen, URL, &unstated),
        Err(MembershipWriteRefused::NotRegistrant(
            "the row was made by a control call: its maker alone changes it".to_owned()
        ))
    );
    assert_eq!(store.epoch(), epoch);

    let relabelled = |_: Option<&WorkerFacts>| WorkerFacts {
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        ..stated()
    };
    assert_eq!(
        door.found_one_over(&control, seen, URL, &relabelled),
        Ok(MembershipWriteOutcome::InPlace(row.id))
    );
    assert_eq!(
        door.found_one_over(&control, seen, URL, &unstated),
        Err(MembershipWriteRefused::Moved)
    );

    let moved = door.read_under(URL).expect("the relabelled row");
    let other = |_: Option<&WorkerFacts>| WorkerFacts {
        models: vec!["other".to_owned()],
        ..stated()
    };
    let wrote = door.found_one_over(
        &control,
        Precondition::AtRevision(standing(&moved)),
        URL,
        &other,
    );
    let next = door.read_under(URL).expect("the next life");
    assert_eq!(
        wrote,
        Ok(MembershipWriteOutcome::Another {
            old: row.id,
            new: next.id
        })
    );

    let seen = standing(&next);
    assert_eq!(
        door.drained(Remover::Registrant(&control), URL, seen),
        Ok(MembershipWriteOutcome::Draining(next.id))
    );
    assert_eq!(
        door.found_one_over(&control, Precondition::AtRevision(seen), URL, &unstated),
        Err(MembershipWriteRefused::Draining)
    );
    assert!(matches!(
        door.found_one_over(&pool, Precondition::AtRevision(seen), URL, &unstated),
        Err(MembershipWriteRefused::NotRegistrant(_))
    ));
    assert_eq!(
        door.read_under(URL).map(|row| (row.id, row.status)),
        Some((next.id, WorkerStatus::Draining))
    );

    assert_eq!(
        door.gone(Remover::Registrant(&control), URL, seen),
        Ok(MembershipWriteOutcome::Removed(next.id))
    );
    assert_eq!(
        door.found_one_over(&control, Precondition::AtRevision(seen), URL, &unstated),
        Err(MembershipWriteRefused::Absent)
    );
    assert_eq!(door.read_under(URL), None);

    let (store, door) = open();
    let two = ranked(2);
    let gold = WorkerFacts {
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        ..two[1].clone()
    };
    find_rows(&*door, &control, &[two[0].clone(), gold]).expect("two ranks");
    let first = door.read_under(&two[0].key).expect("rank zero");
    door.gone(Remover::Registrant(&control), &two[0].key, standing(&first))
        .expect("rank zero removed");
    let epoch = store.epoch();
    assert_eq!(
        find_rows_over(&*door, &control, Precondition::Absent, &two),
        Err(MembershipWriteRefused::Stands)
    );
    assert_eq!(store.epoch(), epoch);

    let (store, door) = open();
    let add = |facts: &[WorkerFacts]| find_rows_over(&*door, &control, Precondition::Absent, facts);
    let ranks = add(&two).expect("two ranks added");
    assert!(matches!(
        ranks[..],
        [
            MembershipWriteOutcome::Registered(_),
            MembershipWriteOutcome::Registered(_)
        ]
    ));
    let epoch = store.epoch();
    assert_eq!(add(&[stated()]), Err(MembershipWriteRefused::Stands));
    let rank = door.read_under(&two[0].key).expect("rank zero");
    assert!(matches!(
        find_rows_over(
            &*door,
            &control,
            Precondition::AtRevision(standing(&rank)),
            &two
        ),
        Err(MembershipWriteRefused::Past(FactPastBound {
            fact: "rows",
            ..
        }))
    ));
    assert_eq!(store.epoch(), epoch);
    find_rows(&*door, &control, &[stated()]).expect("plain again");
    let epoch = store.epoch();
    assert_eq!(add(&two), Err(MembershipWriteRefused::Stands));
    assert_eq!(store.epoch(), epoch);
}
