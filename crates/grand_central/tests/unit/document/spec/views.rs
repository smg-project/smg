//! Cases of a spec's view and its counts: the headers, the block sizes
//! and the lists a view takes, the index map and its keys, the source a
//! stage reads, and the count of sends that profiles share or a later
//! spec takes over.

use super::*;

#[test]
fn the_view_refuses_denied_duplicate_and_malformed_headers() {
    assert_eq!(
        bad_field(&spec_with_view(r#"{"headers":["Authorization"]}"#)),
        "view.headers[0]"
    );
    assert_eq!(
        spec_with_view(r#"{"headers":["x-a","cookie"]}"#)
            .validate()
            .err(),
        Some(SpecError::DeniedHeader {
            path: "view.headers[1]".into(),
            name: "cookie".into()
        })
    );
    assert_eq!(
        spec_with_view(r#"{"headers":["x-a","x-a"]}"#)
            .validate()
            .err(),
        Some(SpecError::Duplicate {
            path: "view.headers".into(),
            name: "x-a".into()
        })
    );
    let tenant = spec_with_view(r#"{"headers":["x-smg-tenant-id"]}"#);
    assert!(tenant.validate().is_ok());
    assert_eq!(
        tenant.validate_with(&["X-SMG-Tenant-Id"]).err(),
        Some(SpecError::DeniedHeader {
            path: "view.headers[0]".into(),
            name: "x-smg-tenant-id".into()
        })
    );
    let engine = spec_with_view(r#"{"headers":["x-session-id"]}"#)
        .validate()
        .expect("an allow-listed header");
    assert!(engine.needs().headers);
}

#[test]
fn the_view_lists_at_most_256_headers() {
    let with_headers = |count: usize| {
        let names: Vec<String> = (0..count).map(|i| format!("\"x-h{i}\"")).collect();
        spec_with_view(&format!(r#"{{"headers":[{}]}}"#, names.join(",")))
    };
    let engine = with_headers(MAX_HEADERS)
        .validate()
        .expect("256 headers fill the byte of positions");
    assert!(engine.needs().headers);
    assert_eq!(
        with_headers(MAX_HEADERS + 1).validate().err(),
        Some(SpecError::TooManyHeaders {
            count: 257,
            max: 256
        })
    );
}

#[test]
fn an_omitted_priority_table_reads_the_stock_header_values_and_default() {
    let priority = spec_with_view("{}").view.priority;
    assert_eq!(priority.header, "x-smg-priority");
    assert_eq!(
        priority.values,
        BTreeMap::from([
            ("system".to_owned(), 200),
            ("interactive".to_owned(), 100),
            ("default".to_owned(), 0),
            ("bulk".to_owned(), -100),
        ])
    );
    assert_eq!(priority.default, 0);
}

#[test]
fn a_priority_header_alone_keeps_the_stock_values_and_default() {
    let spec = spec_with_view(r#"{"priority":{"header":"x-importance"}}"#);
    assert_eq!(
        spec.view.priority,
        PrioritySpec {
            header: "x-importance".to_owned(),
            ..PrioritySpec::default()
        }
    );
    // A build without the engine over worker lists holds no table.
    assert_eq!(spec.validate().is_ok(), cfg!(feature = "in-process"));
}

/// The first change is none: the unwritten table. Each other moves one field of it.
#[test]
fn a_priority_table_is_default_exactly_where_it_equals_a_built_default() {
    let changes: [fn(&mut PrioritySpec); 7] = [
        |_| {},
        |table| table.header = "x-importance".to_owned(),
        |table| table.default = 1,
        |table| _ = table.values.insert("system".to_owned(), 201),
        |table| _ = table.values.remove("bulk"),
        |table| _ = table.values.insert("urgent".to_owned(), 300),
        |table| {
            table.values.remove("bulk");
            table.values.insert("urgent".to_owned(), -100);
        },
    ];
    for (at, change) in changes.into_iter().enumerate() {
        let mut table = PrioritySpec::default();
        change(&mut table);
        let built = table == PrioritySpec::default();
        assert_eq!(table.is_default(), built, "change {at}");
        assert_eq!(built, at == 0, "change {at}");
    }
}

#[test]
fn a_written_priority_table_and_tenant_priority_round_trip_through_yaml_and_json() {
    let yaml = "apiVersion: smg.policy/v1\n\
                view: {priority: {header: x-importance, values: {' Rush ': 25, low: -9}, default: -3}}\n\
                tenants: {acme: {priority: -5}, other: {}}\n\
                profiles: {p: {pick: best}}";
    let spec: PolicySpec = serde_yaml::from_str(yaml).expect("a YAML document");
    let json = serde_json::to_value(&spec).expect("the document writes as JSON");
    assert_eq!(
        json["view"]["priority"],
        serde_json::json!({
            "header": "x-importance",
            "values": {" Rush ": 25, "low": -9},
            "default": -3
        })
    );
    assert_eq!(
        json["tenants"],
        serde_json::json!({"acme": {"priority": -5}, "other": {}})
    );
    let read: PolicySpec = serde_json::from_value(json).expect("the JSON reads back");
    assert_eq!(read, spec);
    let written = serde_yaml::to_string(&read).expect("the document writes as YAML");
    assert_eq!(
        serde_yaml::from_str::<PolicySpec>(&written).expect("the YAML reads back"),
        spec
    );
}

#[test]
fn the_priority_block_refuses_an_unknown_key() {
    let yaml =
        "apiVersion: smg.policy/v1\nview: {priority: {headers: []}}\nprofiles: {p: {pick: best}}";
    let refused = serde_yaml::from_str::<PolicySpec>(yaml).expect_err("an unknown key");
    let message = refused.to_string();
    assert!(
        message.contains("view.priority") && message.contains("unknown field `headers`"),
        "{message}"
    );
}

#[test]
fn the_priority_header_must_be_a_header_name() {
    for header in ["", "x importance"] {
        let spec = spec_with_view(&format!(r#"{{"priority":{{"header":"{header}"}}}}"#));
        assert_eq!(bad_field(&spec), "view.priority.header");
    }
}

#[test]
fn the_priority_header_must_be_lowercase() {
    let spec = spec_with_view(r#"{"priority":{"header":"X-Importance"}}"#);
    assert_eq!(bad_field(&spec), "view.priority.header");
}

#[test]
fn the_priority_header_refuses_a_stock_denied_name() {
    let spec = spec_with_view(r#"{"priority":{"header":"cookie"}}"#);
    assert_eq!(
        spec.validate().err(),
        Some(SpecError::DeniedHeader {
            path: "view.priority.header".into(),
            name: "cookie".into(),
        })
    );
}

/// A written table is read, so its header is held to the names that the
/// host keeps to itself: the engine over worker lists reads it.
#[cfg(feature = "in-process")]
#[test]
fn the_priority_header_refuses_a_host_denied_name() {
    let spec = spec_with_view(r#"{"priority":{"header":"x-importance"}}"#);
    assert_eq!(
        spec.validate_with(&["X-Importance"]).err(),
        Some(SpecError::DeniedHeader {
            path: "view.priority.header".into(),
            name: "x-importance".into(),
        })
    );
}

/// A host may keep the unwritten priority header to itself. A document
/// that reads no priority is taken there: nothing reads the header. One
/// that states a priority or reads one is refused by the header's path.
#[cfg(feature = "in-process")]
#[test]
fn a_host_denied_priority_header_is_refused_where_a_document_reads_it() {
    let plain = spec_with_view("{}");
    assert_eq!(plain.validate_with(&["X-SMG-Priority"]).err(), None);
    let mut reading = spec_with_view("{}");
    let capped = serde_json::from_str(r#"{"max_priority":10}"#).expect("an entry");
    reading.tenants.insert("*".to_owned(), capped);
    assert_eq!(
        reading.validate_with(&["X-SMG-Priority"]).err(),
        Some(SpecError::DeniedHeader {
            path: "view.priority.header".into(),
            name: "x-smg-priority".into(),
        })
    );
}

/// A build without the engine over worker lists holds no table of
/// priorities, so it refuses the words that the table serves: a written
/// `view.priority`, and a binding's match by priority.
#[cfg(not(feature = "in-process"))]
#[test]
fn a_build_without_the_placing_engine_refuses_the_priority_words() {
    let written = spec_with_view(r#"{"priority":{"default":-10}}"#);
    assert_eq!(
        written.validate().err(),
        Some(SpecError::NotInBuild {
            path: "view.priority".into(),
            what: "a request's priority",
        })
    );
    let mut matched = spec_with_view("{}");
    let binding = r#"{"match":{"model":"*","priority":{"min":1}},"profile":"p"}"#;
    matched.bindings = vec![serde_json::from_str(binding).expect("a binding")];
    assert!(matches!(
        matched.validate().err(),
        Some(SpecError::NotInBuild {
            what: "the priority matcher",
            ..
        })
    ));
}

#[test]
fn a_priority_table_takes_64_names_and_refuses_a_65th() {
    let mut spec = spec_with_view("{}");
    spec.view.priority.values = (0..64).map(|i| (format!("v{i}"), i)).collect();
    assert_eq!(spec.validate().is_ok(), cfg!(feature = "in-process"));
    spec.view.priority.values.insert("one-more".into(), 0);
    assert_eq!(
        spec.validate().err(),
        Some(SpecError::TooManyListed {
            path: "view.priority.values",
            count: 65,
            max: 64,
        })
    );
}

#[test]
fn a_priority_value_name_must_have_text_after_trimming() {
    let spec = spec_with_view(r#"{"priority":{"values":{" \t ":1}}}"#);
    assert_eq!(bad_field(&spec), "view.priority.values");
}

#[test]
fn priority_value_names_must_be_distinct_after_trimming_and_folding_ascii_case() {
    let spec = spec_with_view(r#"{"priority":{"values":{" Rush ":1,"rush":2}}}"#);
    assert_eq!(
        spec.validate().err(),
        Some(SpecError::Duplicate {
            path: "view.priority.values".into(),
            name: "rush".into(),
        })
    );
    let distinct = spec_with_view(r#"{"priority":{"values":{"É":1,"é":1}}}"#);
    assert_eq!(distinct.validate().is_ok(), cfg!(feature = "in-process"));
}

#[test]
fn a_priority_value_written_twice_is_refused_while_reading_the_map() {
    let json = r#"{"apiVersion":"smg.policy/v1","view":{"priority":{"values":{"rush":1,"rush":2}}},"profiles":{"p":{"pick":"best"}}}"#;
    let repeated = "the key `rush` is written twice";
    assert!(parse_error(json).contains(repeated));
    let refused = serde_yaml::from_str::<PolicySpec>(json).expect_err("a repeated key");
    let message = refused.to_string();
    assert!(
        message.contains("view.priority.values") && message.contains(repeated),
        "{message}"
    );
}

#[test]
fn the_view_checks_block_size_boundaries_and_the_hash_cap() {
    assert_eq!(
        bad_field(&spec_with_view(r#"{"block_size":0}"#)),
        "view.block_size"
    );
    assert_eq!(
        bad_field(&spec_with_view(r#"{"boundaries":[0,16]}"#)),
        "view.boundaries[0]"
    );
    for boundaries in ["[256,128]", "[256,256]", "[16,0]"] {
        assert_eq!(
            bad_field(&spec_with_view(&format!(
                r#"{{"boundaries":{boundaries}}}"#
            ))),
            "view.boundaries[1]",
            "{boundaries}"
        );
    }
    assert_eq!(
        bad_field(&spec_with_view(r#"{"max_block_hashes":0}"#)),
        "view.max_block_hashes"
    );
    // One frame of the Decide call carries 8,190 hashes: that cap is
    // taken, and one above it is refused by the field's name.
    let cap = |hashes: u32| spec_with_view(&format!(r#"{{"max_block_hashes":{hashes}}}"#));
    assert!(cap(MAX_BLOCK_HASHES).validate().is_ok());
    let refused = cap(MAX_BLOCK_HASHES + 1)
        .validate()
        .expect_err("a cap one frame cannot carry");
    assert_eq!(
        refused.to_string(),
        "view.max_block_hashes = 8191 is not at most 8190, the hashes one Decide frame carries"
    );
    let spec = spec_with_view(r#"{"block_size":128,"boundaries":[256,1024,4096]}"#);
    assert!(spec.validate().is_ok());
    assert_eq!(spec.view.max_block_hashes, 4_096);
}

#[test]
fn the_view_lists_are_capped_named_and_listed_once() {
    let list = |count: usize| {
        let names: Vec<String> = (0..count).map(|n| format!("\"n{n}\"")).collect();
        format!("[{}]", names.join(","))
    };
    // Each list under a key a document writes it by, and the name a
    // refusal says: the runtime list is `view.runtimes` under both its keys.
    let caps = [
        ("labels", "labels", MAX_LABELS),
        ("zones", "zones", MAX_ZONES),
        ("runtimes", "runtimes", MAX_ENGINES),
        ("engines", "runtimes", MAX_ENGINES),
    ];
    for (field, told, max) in caps {
        let at_cap = spec_with_view(&format!(r#"{{"{field}":{}}}"#, list(max)));
        assert!(at_cap.validate().is_ok(), "{field}");
        let over = spec_with_view(&format!(r#"{{"{field}":{}}}"#, list(max + 1)));
        assert!(
            matches!(
                over.validate(),
                Err(SpecError::TooManyListed { path, count, max: cap })
                    if path == format!("view.{told}") && count == max + 1 && cap == max
            ),
            "{field}"
        );
        let unnamed = spec_with_view(&format!(r#"{{"{field}":["a",""]}}"#));
        assert_eq!(bad_field(&unnamed), format!("view.{told}[1]"), "{field}");
        let twice = spec_with_view(&format!(r#"{{"{field}":["a","b","a"]}}"#));
        assert!(
            matches!(
                twice.validate(),
                Err(SpecError::Duplicate { path, name })
                    if path == format!("view.{told}") && name == "a"
            ),
            "{field}"
        );
    }
    // A label is a key, or a key and a value split at the first `=`:
    // neither side is empty, and the value may hold a `=` of its own.
    for label in ["=gold", "tier="] {
        let empty = spec_with_view(&format!(r#"{{"labels":["tier","{label}"]}}"#));
        assert_eq!(bad_field(&empty), "view.labels[1]", "{label}");
    }
    let spec = spec_with_view(r#"{"labels":["tier","tier=gold","note=a=b"]}"#);
    assert!(spec.validate().is_ok());
}

#[test]
fn a_view_that_declares_no_list_is_written_as_before() {
    let written = serde_json::to_string(&ViewSpec::default()).expect("the view serializes");
    for field in ["labels", "zones", "runtimes", "engines"] {
        assert!(!written.contains(field), "{written}");
    }
    let spec = spec_with_view(r#"{"labels":["tier=gold"],"zones":["east"],"runtimes":["alpha"]}"#);
    let written = serde_json::to_string(&spec.view).expect("the view serializes");
    let read: ViewSpec = serde_json::from_str(&written).expect("the view reads back");
    assert_eq!(read, spec.view);
    assert_eq!(
        (read.labels.len(), read.zones.len(), read.engines.len()),
        (1, 1, 1)
    );
}

/// The runtime list's key is `runtimes`. The key's first name, `engines`,
/// is still read, as the same field: the two documents are one document,
/// and each validates into the lists of the other. The view writes the
/// list back under `runtimes`, whichever key it was read under.
#[test]
fn the_runtime_list_reads_under_both_of_its_keys_and_is_written_under_runtimes() {
    let named = spec_with_view(r#"{"runtimes":["alpha","beta"]}"#);
    let first = spec_with_view(r#"{"engines":["alpha","beta"]}"#);
    assert_eq!(named.view.engines, ["alpha", "beta"]);
    assert_eq!(first, named);
    let lists = |spec: &PolicySpec| {
        let applied = AppliedSpec::validate(spec).expect("the document validates");
        let read = |family| applied.lists().positions(family, None, &BTreeMap::new());
        ["alpha", "beta", "gamma"].map(|family| read(family).engine_kind)
    };
    assert_eq!(lists(&named), [1, 2, 0]);
    assert_eq!(lists(&first), lists(&named));
    for spec in [&named, &first] {
        let written = serde_json::to_string(&spec.view).expect("the view serializes");
        assert!(
            written.contains(r#""runtimes":["alpha","beta"]"#),
            "{written}"
        );
        assert!(!written.contains("engines"), "{written}");
    }
}

/// A view that writes the list under both of its keys is refused by the
/// typed read as a field written twice, whichever key comes first and
/// whether the two lists are one or not.
#[test]
fn a_view_that_writes_the_runtime_list_under_both_keys_is_refused() {
    for view in [
        r#"{"runtimes":["alpha"],"engines":["alpha"]}"#,
        r#"{"engines":["alpha"],"runtimes":["beta"]}"#,
    ] {
        let refused = serde_json::from_str::<ViewSpec>(view).expect_err("a field written twice");
        assert!(
            refused.to_string().contains("duplicate field `runtimes`"),
            "{view}: {refused}"
        );
    }
}

#[test]
fn the_index_map_is_per_model_glob_and_a_hash_index_needs_boundaries() {
    let with_index = |index: &str, view: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{view},"index":{index},"profiles":{{"p":{{"pick":"best"}}}}}}"#
        ))
    };
    assert_eq!(bad_field(&with_index(r#"{"a*b":{}}"#, "{}")), "index.a*b");
    // Each count is above zero, refused by its own name, the first
    // written in the type's order where two are zero.
    for count in ["ttl_s", "max_size", "sweep_s"] {
        let index = format!(r#"{{"*":{{"{count}":0}}}}"#);
        assert_eq!(
            bad_field(&with_index(&index, "{}")),
            format!("index.*.{count}")
        );
    }
    assert_eq!(
        bad_field(&with_index(r#"{"*":{"sweep_s":0,"ttl_s":0}}"#, "{}")),
        "index.*.ttl_s"
    );
    assert_eq!(
        with_index(r#"{"*":{"kind":"hash"}}"#, "{}")
            .validate()
            .err(),
        Some(SpecError::HashIndexNeedsBoundaries { model: "*".into() })
    );
    let hashed = with_index(
        r#"{"*":{"kind":"hash","ttl_s":300},"chat-*":{"max_size":1024}}"#,
        r#"{"boundaries":[512,2048]}"#,
    );
    assert!(hashed.validate().is_ok());
    assert_eq!(hashed.index["chat-*"].sweep_s, 120);
}

/// A zero count of an index key is refused whole: by its path, its
/// value and its reason.
#[test]
fn a_zero_count_of_an_index_key_is_refused_by_path_value_and_reason() {
    for count in ["ttl_s", "max_size", "sweep_s"] {
        let spec = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","index":{{"*":{{"{count}":0}}}},"profiles":{{"p":{{"pick":"best"}}}}}}"#
        ));
        assert_eq!(
            spec.validate().err(),
            Some(SpecError::BadField {
                path: format!("index.*.{count}"),
                value: "0".to_owned(),
                reason: "above zero",
            })
        );
    }
}

/// A document that names no source reads each worker by what it has:
/// its stage asks a host for cache events and for the prefixes sent.
#[test]
fn a_source_left_out_reads_cache_events_and_sent_prefixes() {
    let needs = |score: &str| spec_with_score(score).validate().expect(score).needs();
    let left_out = needs(r#"{"prefix-affinity":{}}"#);
    assert_eq!(
        left_out,
        needs(r#"{"prefix-affinity":{"source":"merged"}}"#)
    );
    assert!(left_out.events && left_out.sent_prefixes);
    let index = needs(r#"{"prefix-affinity":{"source":"index"}}"#);
    assert!(index.events && !index.sent_prefixes);
}

/// Only a `sent.` term makes the profile's count of sends, and a time
/// limit on the sends needs one where `least-cost` is the only scorer.
#[test]
fn least_cost_keeps_a_count_of_sends_only_for_a_sent_term() {
    for (term, limit, want) in [
        ("candidate.in_flight", None, Ok(0)),
        ("sent.tokens", None, Ok(1)),
        ("sent.requests", Some(43), Ok(1)),
        (
            "candidate.in_flight",
            Some(43),
            Err("profiles.p.sent_ttl_ms"),
        ),
    ] {
        let mut spec = spec_with_score(&format!(r#"{{"least-cost":{{"terms":{{"{term}":7}}}}}}"#));
        spec.profiles.get_mut("p").expect("the profile").sent_ttl_ms = limit;
        let counts = match spec.validate() {
            Ok(engine) => Ok(engine.sent_credits.len()),
            Err(SpecError::BadField { path, .. }) => Err(path),
            Err(other) => panic!("{term} under {limit:?}: {other:?}"),
        };
        assert_eq!(
            counts,
            want.map_err(str::to_owned),
            "{term} under {limit:?}"
        );
    }
}

/// Profiles under one time limit and one report delay read one count
/// of sends. A profile under another limit or another delay keeps a
/// count of its own.
#[test]
fn profiles_under_one_sent_setting_read_one_count_of_sends() {
    for (sent, want) in [
        ((None, None), 1),
        ((Some(43), None), 2),
        ((None, Some(5)), 2),
    ] {
        let mut spec = doc(
            r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["least-load"],"pick":"best"},"q":{"score":["least-load"],"pick":"best"}},"bindings":[{"match":{"model":"m"},"profile":"p"},{"match":{"model":"*"},"profile":"q"}]}"#,
        );
        let q = spec.profiles.get_mut("q").expect("the profile");
        (q.sent_ttl_ms, q.sent_report_delay_ms) = sent;
        let engine = spec.validate().expect("a valid document");
        assert_eq!(engine.sent_credits.len(), want, "q under {sent:?}");
        // Both scorers hold a count of the list, the ones the engine
        // feeds: the list holds each count once beside its readers.
        let readers = engine
            .sent_credits
            .iter()
            .map(|count| Arc::strong_count(count) - 1);
        assert_eq!(readers.sum::<usize>(), 2, "q under {sent:?}");
    }
}

/// A later document's count takes over the standing count under its
/// two settings, whichever profile reads that one, and shares its
/// entries. Where none stands under them it takes a copy of the sends
/// the standing counts hold, and shares no entry.
#[test]
fn a_later_count_shares_the_standing_one_under_its_settings_or_takes_a_copy() {
    let both = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["least-load"],"pick":"best"},"q":{"score":["least-load"],"pick":"best"}},"bindings":[{"match":{"model":"m"},"profile":"p"},{"match":{"model":"*"},"profile":"q"}]}"#;
    let q_alone = r#"{"apiVersion":"smg.policy/v1","profiles":{"q":{"score":["least-load"],"pick":"best"}},"bindings":[{"match":{"model":"*"},"profile":"q"}]}"#;
    let worker = crate::engine::WorkerId(7);
    let target = crate::engine::Target {
        id: worker,
        ..Default::default()
    };
    // A document with the limits its `p` and its `q` set.
    let built = |document: &str, limits: [Option<u32>; 2]| {
        let mut spec = doc(document);
        for (name, limit) in ["p", "q"].into_iter().zip(limits) {
            if let Some(profile) = spec.profiles.get_mut(name) {
                profile.sent_ttl_ms = limit;
            }
        }
        spec.validate().expect("a valid document")
    };
    // The entries a count holds: the map itself, told by its address.
    let entries = |count: &Arc<DispatchCredit>| count.credits().tally.load_full();
    // The limits of the standing `p` and `q`, the later document and
    // its limits, and of each later count, in the order its engine
    // holds them, the sends it holds and whether it shares a standing
    // count's entries. The send is in every standing count.
    let (shared, copied) = ((1, true), (1, false));
    for (was, later, limits, want) in [
        // The same document again.
        ([None, None], both, [None, None], vec![shared]),
        // `p` read the shared count first and leaves: `q` keeps it.
        ([None, None], q_alone, [None, None], vec![shared]),
        // Both under a new limit: their one count takes a copy.
        ([None, None], both, [Some(43), Some(43)], vec![copied]),
        // `p` leaves the shared count for a limit of its own: `q`
        // keeps the count, and `p` takes a copy of its send.
        ([None, None], both, [Some(43), None], vec![copied, shared]),
        // `p` takes the limit `q` had and `q` a new one: `p` shares
        // the count under its limit, and `q` takes a copy.
        (
            [Some(1), Some(9)],
            both,
            [Some(9), Some(43)],
            vec![shared, copied],
        ),
    ] {
        let standing = built(both, was);
        standing.on_dispatched(
            &crate::tracking::Lease::default(),
            &target,
            crate::tracking::Side::Single,
            0,
        );
        let next = built(later, limits);
        next.succeed(&standing);
        let stood: Vec<_> = standing.sent_credits.iter().map(entries).collect();
        let of = |count: &Arc<DispatchCredit>| {
            let own = entries(count);
            let shares = stood.iter().any(|stood| Arc::ptr_eq(stood, &own));
            (count.credits().held(worker), shares)
        };
        let held: Vec<_> = next.sent_credits.iter().map(of).collect();
        assert_eq!(held, want, "{was:?}, then {later} under {limits:?}");
    }
}

/// A later count holds the sends its own time limit still counts,
/// whichever standing count let them go. A standing count under a
/// shorter limit has let go what one under a longer limit still
/// holds. So where `p` takes the limit `q` had and `q` a longer one,
/// both later counts hold a send that is inside both limits, though
/// the count `p` made has let it go.
#[test]
fn a_later_count_keeps_the_sends_its_own_limit_still_counts() {
    const SENT: u64 = 91_300;
    let both = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["least-load"],"pick":"best"},"q":{"score":["least-load"],"pick":"best"}},"bindings":[{"match":{"model":"m"},"profile":"p"},{"match":{"model":"*"},"profile":"q"}]}"#;
    let worker = crate::engine::WorkerId(7);
    let target = crate::engine::Target {
        id: worker,
        ..Default::default()
    };
    let row = Candidate {
        id: worker,
        ..Default::default()
    };
    // The document with the limits its `p` and its `q` set.
    let built = |limits: [Option<u32>; 2]| {
        let mut spec = doc(both);
        for (name, limit) in ["p", "q"].into_iter().zip(limits) {
            let profile = spec.profiles.get_mut(name).expect("the profile");
            profile.sent_ttl_ms = limit;
        }
        spec.validate().expect("a valid document")
    };
    // The sends the count under the time limit `limit` holds at `now`,
    // as a decision under a profile of that limit reads them.
    let read = |engine: &Engine, limit: u32, now_micros: u64| {
        let facts = RequestFacts {
            now_micros,
            ..Default::default()
        };
        let mut counts = engine.sent_credits.iter();
        let count = counts.find(|count| count.settings.ttl_ms == Some(limit));
        let count = count.expect("a count under the limit");
        count.read(&facts, &row).requests
    };
    // `p` counts a send for one millisecond, and `q` for nine.
    let standing = built([Some(1), Some(9)]);
    let lease = crate::tracking::Lease {
        issued_micros: SENT,
        ..Default::default()
    };
    standing.on_dispatched(&lease, &target, crate::tracking::Side::Single, 0);
    // Two milliseconds on, a decision under each profile reads its
    // count: the send is past `p`'s limit and inside `q`'s.
    let now = SENT + 2_000;
    assert_eq!(read(&standing, 1, now), 0, "past one millisecond");
    assert_eq!(read(&standing, 9, now), 1, "inside nine");
    // `p` takes the limit `q` had, and `q` a longer one: the send is
    // inside both.
    let next = built([Some(9), Some(43)]);
    next.succeed(&standing);
    let held = [9, 43].map(|limit| read(&next, limit, now));
    assert_eq!(held, [1, 1], "under the limit `q` had and a longer one");
}
